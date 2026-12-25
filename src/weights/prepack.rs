//! 持久化预转换 TP4 权重包。
//!
//! 把“ConvRot 还原 + FP16 转换 + 分片重排”的结果（[`RankWeights`]，主机侧
//! 每卡 FP16 缓冲）落盘为紧凑格式，避免每次启动重走 37 GB 级源文件解码：
//!
//! - 每 rank 一个 `.bin`：本卡全部 Weight 角色张量连续排列（16 字节对齐
//!   偏移，顺序与 `ShardPlan::shards` 一致，量化辅助张量不入包）；
//! - 一个 `manifest.json`：格式版本、内容哈希（源文件完整指纹，复用
//!   `lora::fingerprint` 的 FNV-128，只读引用）、分片方案指纹、rank 号、
//!   每张量 key/shape/offset/bytes；
//! - 磁盘配额（可配上限）：`bin + manifest` 超限在写任何文件前报错；
//! - 原子发布：先写 `.tmp` 再 `rename`，`.bin` 先于 `manifest.json`
//!   发布；加载端只认 manifest 完整且哈希匹配的包（manifest 缺失或损坏
//!   时包整体不可用，残留 `.bin` 不会被误读）。
//!
//! 约束：
//! - 纯主机侧（无 GPU 符号）；包是只读缓存产物，加载端不修改包内文件；
//! - 内容哈希是源文件完整内容的 FNV-128（非密码学，区分版本与检测变化）；
//!   源文件任何一字节变化都会使包被 `PrepackReader::open` 拒绝；
//! - 分片方案指纹覆盖规格维度与每分片 key/字节/分片方式/角色，方案一变
//!   包失效（加载端可与当前 plan 复核）；
//! - 只登记 ConvRot 还原已完成或本就非 ConvRot 的来源（`RankWeights`
//!   即“可安全缓存”的产物；ConvRot 源在 B 组对照前不入包）；
//! - 禁止把包当权重本体提交进仓库（构建产物纪律）。

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::lora::fingerprint::{Fingerprint, Fnv128, fingerprint_file};
use crate::weights::load::RankWeights;
use crate::weights::shard::{ShardKind, ShardPlan, TensorRole};

/// 预转换包格式版本（加载端只认当前版本）。
pub const PREPACK_FORMAT_VERSION: u32 = 1;

/// manifest 文件名（包的可用性以它为准）。
pub const PREPACK_MANIFEST_NAME: &str = "manifest.json";

/// rank 包文件名：`rank{rank}.bin`。
pub fn prepack_bin_name(rank: usize) -> String {
    format!("rank{rank}.bin")
}

/// 分片方案指纹（FNV-128，确定性序列化）。
///
/// 覆盖：规格维度（hidden/inner/ffn/层数/头数）、rank 数、每分片
/// key/每卡字节/分片方式标记（`r` 复制、`c` 列、`s{n}` 段行）/角色标记
/// （`w` 权重、`d` 量化描述、`q` 量化 scale）/融合来源数、每卡权重总字节。
/// 方案任何一项变化都会改变指纹。
pub fn shard_plan_fingerprint(plan: &ShardPlan) -> Fingerprint {
    let mut state = Fnv128::new();
    let put = |state: &mut Fnv128, bytes: &[u8]| state.update(bytes);
    for dim in [
        plan.spec.hidden as u64,
        plan.spec.inner as u64,
        plan.spec.ffn as u64,
        plan.spec.layers as u64,
        plan.spec.refiner_layers as u64,
        plan.spec.heads as u64,
    ] {
        put(&mut state, &dim.to_le_bytes());
    }
    put(&mut state, &(plan.ranks as u64).to_le_bytes());
    for shard in &plan.shards {
        put(&mut state, shard.key.as_bytes());
        put(&mut state, b"|");
        put(&mut state, &(shard.per_rank_bytes as u64).to_le_bytes());
        put(&mut state, b"|");
        match shard.kind {
            ShardKind::Replicate => put(&mut state, b"r"),
            ShardKind::Columns => put(&mut state, b"c"),
            ShardKind::SegmentedRows { segments } => {
                put(&mut state, format!("s{segments}").as_bytes())
            }
        }
        put(&mut state, b"|");
        match shard.role {
            TensorRole::Weight => put(&mut state, b"w"),
            TensorRole::QuantDescription => put(&mut state, b"d"),
            TensorRole::QuantScale => put(&mut state, b"q"),
        }
        put(&mut state, b"|");
        put(&mut state, &(shard.fuse_from.len() as u64).to_le_bytes());
        put(&mut state, b"\n");
    }
    put(
        &mut state,
        &(plan.per_rank_weight_bytes as u64).to_le_bytes(),
    );
    state.finish()
}

/// 指纹 → 32 位小写 hex（manifest 序列化用）。
pub fn fingerprint_hex(fingerprint: Fingerprint) -> String {
    let mut text = String::with_capacity(32);
    for byte in fingerprint {
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

/// 32 位 hex → 指纹。
///
/// 错误条件：长度不是 32 或含非 hex 字符（Header，带原文）。
pub fn fingerprint_from_hex(text: &str) -> Result<Fingerprint> {
    if text.len() != 32 {
        return Err(Error::header(format!(
            "指纹 hex 长度 {} 应为 32（{text}）",
            text.len()
        )));
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        let byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16)
            .map_err(|_| Error::header(format!("指纹 hex 非 16 进制（{text}，位置 {i}）")))?;
        out[i] = byte;
    }
    Ok(out)
}

/// 包内一张量（Weight 角色，FP16、16 字节对齐）。
#[derive(Clone, Debug, PartialEq)]
pub struct PrepackTensor {
    /// 全局键（与 `ShardPlan::shards` 一致）。
    pub key: String,
    /// 每卡逻辑形状，行主序。
    pub shape: Vec<usize>,
    /// 在 `.bin` 内的字节偏移（16 字节对齐）。
    pub offset: usize,
    /// 字节数（== `TensorShard::per_rank_bytes`）。
    pub bytes: usize,
}

/// 预转换包 manifest（`manifest.json` 的内存表示）。
#[derive(Clone, Debug, PartialEq)]
pub struct PrepackManifest {
    /// 格式版本（必须等于 [`PREPACK_FORMAT_VERSION`]）。
    pub format_version: u32,
    /// 源权重文件完整内容指纹（FNV-128）。
    pub source_fingerprint: Fingerprint,
    /// 分片方案指纹（[`shard_plan_fingerprint`]）。
    pub shard_plan_fingerprint: Fingerprint,
    /// 包所属 rank（0..ranks）。
    pub rank: usize,
    /// `.bin` 总字节数（各张量 bytes 之和，16 字节对齐）。
    pub total_bytes: usize,
    /// 张量清单（`.bin` 内顺序）。
    pub tensors: Vec<PrepackTensor>,
}

/// JSON 字符串转义（manifest 手写序列化用）。
fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// manifest → JSON 文本（字段顺序固定，便于 diff 与确定性发布）。
pub fn manifest_to_json(manifest: &PrepackManifest) -> String {
    let mut text = String::with_capacity(512 + manifest.tensors.len() * 96);
    text.push_str("{");
    text.push_str(&format!("\"format_version\":{}", manifest.format_version));
    text.push_str(&format!(
        ",\"source_fingerprint\":\"{}\"",
        fingerprint_hex(manifest.source_fingerprint)
    ));
    text.push_str(&format!(
        ",\"shard_plan_fingerprint\":\"{}\"",
        fingerprint_hex(manifest.shard_plan_fingerprint)
    ));
    text.push_str(&format!(",\"rank\":{}", manifest.rank));
    text.push_str(&format!(",\"total_bytes\":{}", manifest.total_bytes));
    text.push_str(",\"tensors\":[");
    for (i, tensor) in manifest.tensors.iter().enumerate() {
        if i > 0 {
            text.push(',');
        }
        let dims = tensor
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        text.push_str(&format!(
            "{{\"key\":\"{}\",\"shape\":[{dims}],\"offset\":{},\"bytes\":{}}}",
            json_escape(&tensor.key),
            tensor.offset,
            tensor.bytes
        ));
    }
    text.push_str("]}");
    text
}

/// JSON 文本 → manifest（加载端校验入口，只做结构解析；一致性由
/// [`PrepackReader::open`] 复核）。
///
/// 错误条件（Header）：顶层不是对象；缺字段；字段类型不符；hex 非法；
/// 张量 entries 缺 key/shape/offset/bytes。
fn manifest_member<'a>(
    members: &'a [(String, crate::json::Value)],
    name: &str,
    path: &str,
) -> Result<&'a crate::json::Value> {
    members
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value)
        .ok_or_else(|| Error::header(format!("manifest 缺字段 {name}")).with_path(path.to_owned()))
}

pub fn manifest_from_json(text: &str) -> Result<PrepackManifest> {
    let path = PREPACK_MANIFEST_NAME.to_owned();
    let value = crate::json::parse(text).map_err(|error| {
        Error::header(format!("manifest JSON 损坏: {error}")).with_path(path.clone())
    })?;
    let members = value
        .as_object()
        .ok_or_else(|| Error::header("manifest 顶层不是对象").with_path(path.clone()))?;
    let format_version = manifest_member(members, "format_version", &path)?
        .as_u64()
        .ok_or_else(|| {
            Error::header("format_version 不是整数".to_owned()).with_path(path.clone())
        })? as u32;
    let source_fingerprint = fingerprint_from_hex(
        manifest_member(members, "source_fingerprint", &path)?
            .as_str()
            .unwrap_or(""),
    )?;
    let shard_plan_fingerprint = fingerprint_from_hex(
        manifest_member(members, "shard_plan_fingerprint", &path)?
            .as_str()
            .unwrap_or(""),
    )?;
    let rank = manifest_member(members, "rank", &path)?
        .as_u64()
        .ok_or_else(|| Error::header("rank 不是整数".to_owned()).with_path(path.clone()))?
        as usize;
    let total_bytes = manifest_member(members, "total_bytes", &path)?
        .as_u64()
        .ok_or_else(|| Error::header("total_bytes 不是整数".to_owned()).with_path(path.clone()))?
        as usize;
    let tensor_value = manifest_member(members, "tensors", &path)?;
    let tensor_list = tensor_value
        .as_array()
        .ok_or_else(|| Error::header("tensors 不是数组".to_owned()).with_path(path.clone()))?;
    let mut tensors = Vec::with_capacity(tensor_list.len());
    for entry in tensor_list {
        let obj = entry
            .as_object()
            .ok_or_else(|| Error::header("张量条目不是对象".to_owned()).with_path(path.clone()))?;
        let field =
            |name: &str| -> Result<&crate::json::Value> { manifest_member(obj, name, &path) };
        let key = field("key")?
            .as_str()
            .ok_or_else(|| Error::header("张量 key 不是字符串".to_owned()).with_path(path.clone()))?
            .to_owned();
        let shape_list = field("shape")?.as_array().ok_or_else(|| {
            Error::header(format!("{key}: shape 不是数组")).with_path(path.clone())
        })?;
        let mut shape = Vec::with_capacity(shape_list.len());
        for dim in shape_list {
            shape.push(dim.as_u64().ok_or_else(|| {
                Error::header(format!("{key}: shape 维度不是整数")).with_path(path.clone())
            })? as usize);
        }
        let offset = field("offset")?.as_u64().ok_or_else(|| {
            Error::header(format!("{key}: offset 不是整数")).with_path(path.clone())
        })? as usize;
        let bytes = field("bytes")?.as_u64().ok_or_else(|| {
            Error::header(format!("{key}: bytes 不是整数")).with_path(path.clone())
        })? as usize;
        tensors.push(PrepackTensor {
            key,
            shape,
            offset,
            bytes,
        });
    }
    Ok(PrepackManifest {
        format_version,
        source_fingerprint,
        shard_plan_fingerprint,
        rank,
        total_bytes,
        tensors,
    })
}

/// 已发布的预转换包（目录视图）。
#[derive(Clone, Debug, PartialEq)]
pub struct Prepack {
    pub dir: PathBuf,
    pub rank: usize,
    pub manifest: PrepackManifest,
}

impl Prepack {
    pub fn bin_path(&self) -> PathBuf {
        self.dir.join(prepack_bin_name(self.rank))
    }

    pub fn manifest_path(&self) -> PathBuf {
        self.dir.join(PREPACK_MANIFEST_NAME)
    }
}

/// 原子写一个文件：`.tmp-{name}` → sync → `rename(name)`；失败清 tmp。
fn atomic_write(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let final_path = dir.join(name);
    let tmp_path = dir.join(format!(".tmp-{name}"));
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| Error::io(e.to_string()).with_path(tmp_path.display().to_string()))?;
        file.write_all(bytes)
            .map_err(|e| Error::io(e.to_string()).with_path(tmp_path.display().to_string()))?;
        file.sync_data()
            .map_err(|e| Error::io(e.to_string()).with_path(tmp_path.display().to_string()))
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(error);
    }
    std::fs::rename(&tmp_path, &final_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        Error::io(e.to_string()).with_path(final_path.display().to_string())
    })
}

/// 把一个 rank 的预转换权重发布为包。
///
/// 形状/布局：`.bin` 中张量顺序 = `plan.shards` 中 Weight 角色且
/// `per_rank_bytes > 0` 的张量顺序；偏移连续、16 字节对齐。单位：字节。
/// 所有权：`dir` 由调用方提供（不存在则创建）；成功后 `dir` 内含
/// `rank{rank}.bin` 与 `manifest.json`。
/// 错误条件（全部在写任何文件前判定，失败不落盘）：
/// - rank 越界（Spec，带本次申请 rank 与 ranks）；
/// - `weights` 缓冲键序与 plan 不符（Spec，带键与位置）；
/// - 某 Weight 张量缓冲字节与 `per_rank_bytes` 不符（Shape，带键）；
/// - `bin + manifest` 超过 `quota_bytes` 磁盘配额（Device，带本次申请
///   量与配额）；
/// - 源文件指纹失败 / I/O 失败（Io，带路径）。
pub fn write_prepack(
    dir: &Path,
    rank: usize,
    plan: &ShardPlan,
    weights: &RankWeights,
    source_path: &Path,
    quota_bytes: usize,
) -> Result<Prepack> {
    if rank >= plan.ranks {
        return Err(Error::spec(format!(
            "预转换包 rank {rank} 越界（plan ranks = {}）",
            plan.ranks
        ))
        .with_rank(rank));
    }
    if weights.buffers.len() != plan.shards.len() {
        return Err(Error::spec(format!(
            "RankWeights 缓冲数 {} 与 plan 分片数 {} 不符",
            weights.buffers.len(),
            plan.shards.len()
        )));
    }
    // 入包张量（Weight 角色、非空），顺序与 plan 一致；只记 plan 下标，
    // 数据在发布阶段从 weights 缓冲流式写。
    let mut picked: Vec<(usize, usize)> = Vec::new(); // (plan 下标, bytes)
    let mut bin_bytes = 0usize;
    for (i, shard) in plan.shards.iter().enumerate() {
        if shard.role != TensorRole::Weight {
            continue;
        }
        let (key, buffer) = &weights.buffers[i];
        if key != &shard.key {
            return Err(Error::spec(format!(
                "位置 {i} 缓冲键 {key} 与 plan 键 {} 不符（RankWeights 顺序必须与 plan 一致）",
                shard.key
            )));
        }
        let bytes = buffer.len() * 2;
        if bytes != shard.per_rank_bytes {
            return Err(Error::shape(format!(
                "{key}: RankWeights 缓冲 {} 字节与固定值 {} 不符",
                bytes, shard.per_rank_bytes
            ))
            .with_key(shard.key.clone()));
        }
        if shard.per_rank_bytes == 0 {
            continue; // 空权重不入包（保持 manifest 与 bin 对齐）
        }
        bin_bytes += shard.per_rank_bytes;
        picked.push((i, shard.per_rank_bytes));
    }
    let source_fingerprint = fingerprint_file(source_path).map_err(|error| {
        Error::io(format!("源文件指纹失败: {error}")).with_path(source_path.display().to_string())
    })?;
    let mut tensors: Vec<PrepackTensor> = Vec::with_capacity(picked.len());
    let mut offset = 0usize;
    for &(i, bytes) in &picked {
        let shard = &plan.shards[i];
        tensors.push(PrepackTensor {
            key: shard.key.clone(),
            shape: shard.per_rank_shape.clone(),
            offset,
            bytes,
        });
        offset += bytes;
    }
    let manifest = PrepackManifest {
        format_version: PREPACK_FORMAT_VERSION,
        source_fingerprint,
        shard_plan_fingerprint: shard_plan_fingerprint(plan),
        rank,
        total_bytes: bin_bytes,
        tensors,
    };
    let manifest_json = manifest_to_json(&manifest);
    // 磁盘配额：bin + manifest 超配额即拒（不写任何文件，调用方自决降级
    // 方案；禁止静默截断张量）。
    let requested = bin_bytes + manifest_json.len();
    if requested > quota_bytes {
        return Err(Error::device(format!(
            "预转换包磁盘配额不足：本次申请 {requested} 字节（bin {bin_bytes} + manifest {}），配额 {quota_bytes} 字节；拒绝落盘",
            manifest_json.len()
        ))
        .with_path(dir.display().to_string()));
    }

    // bin 内容（u16 小端，顺序 = tensors）。
    let mut bin = Vec::with_capacity(bin_bytes);
    for &(i, _) in &picked {
        let buffer = &weights.buffers[i].1;
        for j in 0..buffer.len() {
            bin.extend_from_slice(&buffer[j].to_le_bytes());
        }
    }

    std::fs::create_dir_all(dir)
        .map_err(|e| Error::io(e.to_string()).with_path(dir.display().to_string()))?;
    // 原子发布：bin 先，manifest 后（加载端只认 manifest 完整的包）。
    atomic_write(dir, &prepack_bin_name(rank), &bin)?;
    atomic_write(dir, PREPACK_MANIFEST_NAME, manifest_json.as_bytes())?;
    Ok(Prepack {
        dir: dir.to_owned(),
        rank,
        manifest,
    })
}

/// 预转换包只读视图。
///
/// 打开时完成全部一致性校验（版本、源指纹、bin 长度、张量偏移连续
/// 且 16 字节对齐）；此后只读（区间读），不修改包内文件。
#[derive(Debug)]
pub struct PrepackReader {
    dir: PathBuf,
    rank: usize,
    manifest: PrepackManifest,
    file: File,
}

impl PrepackReader {
    /// 打开并校验一个包。
    ///
    /// 形状/布局：`dir` 内须含 `manifest.json` 与 `rank{rank}.bin`。
    /// 单位：字节。所有权：独占 `dir` 内 bin 的只读文件句柄。
    /// 错误条件（包不可用，全部带路径）：
    /// - `manifest.json` 缺失或 JSON 损坏（Header）——残留 `.bin` 不
    ///   构成可用包；
    /// - 格式版本 != [`PREPACK_FORMAT_VERSION`]（Spec）；
    /// - `expected_source_fingerprint` 为 `Some` 且与 manifest 不符
    ///   （Spec：源文件已变化，包内容不可信）；
    /// - `.bin` 实际字节 != `total_bytes`（Header：截断或错包）；
    /// - 张量偏移非升序/未 16 字节对齐/不连续/越界/键重复（Header）。
    pub fn open(dir: &Path, expected_source_fingerprint: Option<Fingerprint>) -> Result<Self> {
        let manifest_path = dir.join(PREPACK_MANIFEST_NAME);
        let manifest_text = std::fs::read_to_string(&manifest_path).map_err(|error| {
            Error::header(format!(
                "manifest 缺失或不可读，包不可用（{error}；残留 bin 不读取）"
            ))
            .with_path(manifest_path.display().to_string())
        })?;
        let manifest = manifest_from_json(&manifest_text)?;
        if manifest.format_version != PREPACK_FORMAT_VERSION {
            return Err(Error::spec(format!(
                "预转换包格式版本 {} 与当前 {} 不符，拒绝加载",
                manifest.format_version, PREPACK_FORMAT_VERSION
            ))
            .with_path(manifest_path.display().to_string()));
        }
        if let Some(expected) = expected_source_fingerprint {
            if expected != manifest.source_fingerprint {
                return Err(Error::spec(format!(
                    "源文件指纹不符（manifest {}，期望 {}）：源权重已变化，包内容不可信",
                    fingerprint_hex(manifest.source_fingerprint),
                    fingerprint_hex(expected)
                ))
                .with_path(manifest_path.display().to_string()));
            }
        }
        let bin_path = dir.join(prepack_bin_name(manifest.rank));
        let file = File::open(&bin_path).map_err(|error| {
            Error::header(format!("bin 缺失或不可读，包不可用（{error})"))
                .with_path(bin_path.display().to_string())
        })?;
        let size: usize = file
            .metadata()
            .map_err(|error| {
                Error::io(error.to_string()).with_path(bin_path.display().to_string())
            })?
            .len()
            .try_into()
            .map_err(|_| {
                Error::io("bin 大小超出地址空间").with_path(bin_path.display().to_string())
            })?;
        if size != manifest.total_bytes {
            return Err(Error::header(format!(
                "bin 实际 {size} 字节与 manifest total_bytes {} 不符（截断或错包）",
                manifest.total_bytes
            ))
            .with_path(bin_path.display().to_string()));
        }
        // 张量布局：升序、16B 对齐、连续、不越界、键不重复。
        let mut next_offset = 0usize;
        let mut seen: Vec<&str> = Vec::with_capacity(manifest.tensors.len());
        for tensor in &manifest.tensors {
            if tensor.offset != next_offset {
                return Err(Error::header(format!(
                    "{}: 偏移 {} 与连续排布期望 {next_offset} 不符",
                    tensor.key, tensor.offset
                ))
                .with_path(bin_path.display().to_string()));
            }
            if tensor.offset % 16 != 0 || tensor.bytes % 16 != 0 {
                return Err(Error::header(format!(
                    "{}: 偏移/字节未 16 字节对齐（offset {}, bytes {}）",
                    tensor.key, tensor.offset, tensor.bytes
                ))
                .with_path(bin_path.display().to_string()));
            }
            if tensor.offset + tensor.bytes > manifest.total_bytes {
                return Err(Error::header(format!(
                    "{}: 区间 [{}..{}) 越出 bin 总长 {}",
                    tensor.key,
                    tensor.offset,
                    tensor.offset + tensor.bytes,
                    manifest.total_bytes
                ))
                .with_path(bin_path.display().to_string()));
            }
            if seen.iter().any(|key| *key == tensor.key) {
                return Err(Error::header(format!("张量键 {} 重复", tensor.key))
                    .with_path(bin_path.display().to_string()));
            }
            seen.push(&tensor.key);
            next_offset = tensor.offset + tensor.bytes;
        }
        Ok(Self {
            dir: dir.to_owned(),
            rank: manifest.rank,
            manifest,
            file,
        })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn manifest(&self) -> &PrepackManifest {
        &self.manifest
    }

    pub fn bin_path(&self) -> PathBuf {
        self.dir.join(prepack_bin_name(self.rank))
    }

    /// 按 key 取张量条目。
    pub fn tensor(&self, key: &str) -> Option<&PrepackTensor> {
        self.manifest.tensors.iter().find(|t| t.key == key)
    }

    /// 按 key 取 bin 内字节区间。
    pub fn tensor_range(&self, key: &str) -> Option<Range<usize>> {
        let tensor = self.tensor(key)?;
        Some(tensor.offset..tensor.offset + tensor.bytes)
    }

    /// 区间读一张量（seek + read_exact，不整包读入）。
    ///
    /// 错误条件：键不在 manifest（MissingKey）；读失败（Io，带路径）。
    pub fn read_tensor(&mut self, key: &str) -> Result<Vec<u8>> {
        let range = self
            .tensor_range(key)
            .ok_or_else(|| Error::missing_key(key.to_owned()))?;
        self.file
            .seek(SeekFrom::Start(range.start as u64))
            .map_err(|error| {
                Error::io(error.to_string()).with_path(self.bin_path().display().to_string())
            })?;
        let mut bytes = vec![0u8; range.len()];
        self.file.read_exact(&mut bytes).map_err(|error| {
            Error::io(error.to_string()).with_path(self.bin_path().display().to_string())
        })?;
        Ok(bytes)
    }
}
