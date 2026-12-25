//! LoRA 从磁盘到张量（LoRA 规则 第 1–3 条）。
//!
//! 配对规则：
//! - 仅移除已知前缀 `diffusion_model.`（若存在），按完整目标名配对
//!   `lora_A.weight` 与 `lora_B.weight`；
//! - 目标集合固定为主干 `blocks.0..49` 与 `token_refiner.blocks.0..1` 的
//!   qkv_proj / out_proj / fc1 / fc2，共 208 个；拒绝孤儿（只有 A 或只有
//!   B）、重复目标、未知层名与未登记键；
//! - 行主序：A 为 `[r, K]`、B 为 `[N, r]`；rank r 取当前矩阵 A 的行数，
//!   禁止取文件名中的平均 rank；已转换的 ComfyUI QKV 与 SwiGLU 顺序不再交换。
//!
//! 缩放约定只由 catalog 的 `scale_mode` 决定（baked / alpha_over_rank），
//! 禁止凭 alpha 缺失与否推断；未知约定报错。baked 取直接强度，禁止重复
//! training_scale；alpha_over_rank 读每个目标的 F32 alpha 标量（形状 [] 或
//! [1]），$g = s\alpha/r$。
//!
//! 覆盖核对：与 catalog 的 `rank_by_target`（208 对，含 token_refiner
//! blocks.0/1）逐项比对，缺对或 rank 不符给出带目标名与期望/实际 rank 的
//! 诊断。非有限值在 f32 解码后检查（`Reader::read_f32`）。
//!
//! 所有权与读取：`AdapterMeta` 只保存头级登记（A/B 张量区间、rank、alpha
//! 标量）与完整内容指纹，不保存大矩阵数据；大矩阵由 `Reader` 按目标区间读，
//! 禁止整文件读入。

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::json;
use crate::lora::fingerprint::{Fingerprint, fingerprint_file};
use crate::lora::fuse::ShardSpec;
use crate::lora::{Scaling, Turbo};
use crate::pipeline::Family;
use crate::weights::header::{DType, Index, TensorInfo};
use crate::weights::load::f16_to_f32_bits;

/// 已知键前缀，仅它可被移除；其他前缀一律按未知层名拒绝。
pub const LORA_PREFIX: &str = "diffusion_model.";
const A_SUFFIX: &str = ".lora_A.weight";
const B_SUFFIX: &str = ".lora_B.weight";
const ALPHA_SUFFIX: &str = ".alpha";

/// 主干块数（blocks.0..49）。
pub const MAIN_BLOCKS: usize = 50;
/// 文本 refiner 块数（token_refiner.blocks.0..1）。
pub const REFINER_BLOCKS: usize = 2;
/// 目标矩阵总数：(50 + 2) × 4。
pub const TARGET_COUNT: usize = (MAIN_BLOCKS + REFINER_BLOCKS) * 4;

/// 块内四类大矩阵。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Proj {
    QkvProj,
    OutProj,
    Fc1,
    Fc2,
}

fn proj_index(proj: Proj) -> usize {
    match proj {
        Proj::QkvProj => 0,
        Proj::OutProj => 1,
        Proj::Fc1 => 2,
        Proj::Fc2 => 3,
    }
}

/// 一个 LoRA 目标矩阵（块 + 矩阵类型）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Target {
    /// false 为主干 blocks，true 为 token_refiner.blocks。
    pub refiner: bool,
    pub block: usize,
    pub proj: Proj,
}

/// 规范目标顺序：主干块 0..49，每块 qkv/out/fc1/fc2，随后 refiner 块 0..1。
pub const fn all_targets() -> [Target; TARGET_COUNT] {
    let mut out = [Target {
        refiner: false,
        block: 0,
        proj: Proj::QkvProj,
    }; TARGET_COUNT];
    let mut i = 0;
    while i < TARGET_COUNT {
        let block = i / 4;
        let proj = match i % 4 {
            0 => Proj::QkvProj,
            1 => Proj::OutProj,
            2 => Proj::Fc1,
            _ => Proj::Fc2,
        };
        out[i] = if block < MAIN_BLOCKS {
            Target {
                refiner: false,
                block,
                proj,
            }
        } else {
            Target {
                refiner: true,
                block: block - MAIN_BLOCKS,
                proj,
            }
        };
        i += 1;
    }
    out
}

impl Target {
    /// 主干目标；块号越界返回 None。
    pub fn main(block: usize, proj: Proj) -> Option<Self> {
        (block < MAIN_BLOCKS).then_some(Self {
            refiner: false,
            block,
            proj,
        })
    }

    /// refiner 目标；块号越界返回 None。
    pub fn refiner(block: usize, proj: Proj) -> Option<Self> {
        (block < REFINER_BLOCKS).then_some(Self {
            refiner: true,
            block,
            proj,
        })
    }

    /// 完整目标名，如 `blocks.3.attn.qkv_proj` 或
    /// `token_refiner.blocks.1.mlp.fc2`（不含 `diffusion_model.` 前缀）。
    pub fn name(&self) -> String {
        let proj = match self.proj {
            Proj::QkvProj => "attn.qkv_proj",
            Proj::OutProj => "attn.out_proj",
            Proj::Fc1 => "mlp.fc1",
            Proj::Fc2 => "mlp.fc2",
        };
        if self.refiner {
            format!("token_refiner.blocks.{}.{}", self.block, proj)
        } else {
            format!("blocks.{}.{}", self.block, proj)
        }
    }

    /// 由完整目标名解析；未知层名（块号越界、矩阵类型不符、多余后缀）
    /// 返回 None。
    pub fn from_name(name: &str) -> Option<Self> {
        let (rest, refiner) = match name.strip_prefix("token_refiner.") {
            Some(inner) => (inner, true),
            None => (name, false),
        };
        let rest = rest.strip_prefix("blocks.")?;
        let dot = rest.find('.')?;
        let block_text = &rest[..dot];
        if block_text.is_empty() || !block_text.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let block: usize = block_text.parse().ok()?;
        let proj = match &rest[dot + 1..] {
            "attn.qkv_proj" => Proj::QkvProj,
            "attn.out_proj" => Proj::OutProj,
            "mlp.fc1" => Proj::Fc1,
            "mlp.fc2" => Proj::Fc2,
            _ => return None,
        };
        if refiner {
            Self::refiner(block, proj)
        } else {
            Self::main(block, proj)
        }
    }

    /// 在 `all_targets()` 规范顺序中的位置。
    pub fn index(&self) -> usize {
        let block = if self.refiner {
            MAIN_BLOCKS + self.block
        } else {
            self.block
        };
        block * 4 + proj_index(self.proj)
    }
}

/// 缩放约定（catalog `scale_mode`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleMode {
    /// 已预合入 B，取直接强度；baked_scale 不再参与乘法。
    Baked,
    /// 每目标 F32 alpha 标量，$g = s\alpha/r$。
    AlphaOverRank,
}

impl ScaleMode {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "baked" => Self::Baked,
            "alpha_over_rank" => Self::AlphaOverRank,
            _ => return None,
        })
    }
}

/// 一份登记的 LoRA 文件（catalog `files[]` 中带 `rank_by_target` 的条目）。
#[derive(Clone, Debug)]
pub struct CatalogEntry {
    /// catalog 内相对路径（识别用，不是磁盘绝对路径）。
    pub path: String,
    pub scale_mode: ScaleMode,
    pub family: Family,
    pub steps: usize,
    /// 每目标期望 rank，按 `all_targets()` 顺序，长度 `TARGET_COUNT`。
    ranks: Vec<usize>,
}

impl CatalogEntry {
    pub fn rank(&self, target: &Target) -> usize {
        self.ranks[target.index()]
    }

    /// 全部目标与其期望 rank，按 `all_targets()` 顺序。
    pub fn rank_by_target(&self) -> impl Iterator<Item = (Target, usize)> + '_ {
        all_targets()
            .into_iter()
            .map(|target| (target, self.ranks[target.index()]))
    }
}

/// 机器可读权重清单（catalog/v100.json）中的 LoRA 条目。
#[derive(Debug)]
pub struct Catalog {
    root: String,
    entries: Vec<CatalogEntry>,
}

impl Catalog {
    /// 读入并校验 catalog 中全部 LoRA 条目。
    ///
    /// 错误条件：文件不可读；JSON 损坏或不是对象；缺 `root` 或 `files` 数组；
    /// LoRA 条目缺 `path`/`scale_mode`/`family`/`steps`；未知缩放约定；
    /// 未知家族；`rank_by_target` 含未知目标名、重复目标或缺目标（须恰好
    /// 208 对，含 token_refiner.blocks.0/1）。
    pub fn load(path: &Path) -> Result<Self> {
        let path_text = path.display().to_string();
        let text = std::fs::read_to_string(path)
            .map_err(|error| Error::io(error.to_string()).with_path(path_text.clone()))?;
        let value = json::parse(&text).map_err(|error| {
            Error::header(format!("catalog JSON 损坏: {error}")).with_path(path_text.clone())
        })?;
        let members = value
            .as_object()
            .ok_or_else(|| Error::header("catalog 顶层不是对象").with_path(path_text.clone()))?;
        let root = members
            .iter()
            .find(|(key, _)| key == "root")
            .and_then(|(_, value)| value.as_str())
            .ok_or_else(|| Error::header("catalog 缺少 root").with_path(path_text.clone()))?
            .to_owned();
        let files = members
            .iter()
            .find(|(key, _)| key == "files")
            .and_then(|(_, value)| value.as_array())
            .ok_or_else(|| Error::header("catalog 缺少 files 数组").with_path(path_text.clone()))?;

        let mut entries = Vec::new();
        for file in files {
            let object = file.as_object().ok_or_else(|| {
                Error::header("catalog files 条目不是对象").with_path(path_text.clone())
            })?;
            // 非 LoRA 条目（底模、VAE 等）没有 rank_by_target，跳过。
            let Some(rank_member) = object.iter().find(|(key, _)| key == "rank_by_target") else {
                continue;
            };
            let rank_value = &rank_member.1;
            let member = |name: &str| -> Option<&json::Value> {
                object
                    .iter()
                    .find(|(key, _)| key == name)
                    .map(|(_, value)| value)
            };
            let entry_path = member("path")
                .and_then(json::Value::as_str)
                .ok_or_else(|| Error::header("LoRA 条目缺少 path").with_path(path_text.clone()))?
                .to_owned();
            let scale_mode = member("scale_mode")
                .and_then(json::Value::as_str)
                .and_then(ScaleMode::from_name)
                .ok_or_else(|| {
                    let shown = member("scale_mode")
                        .and_then(json::Value::as_str)
                        .unwrap_or("<缺失>")
                        .to_owned();
                    Error::spec(format!(
                        "未知缩放约定 {shown}（{entry_path}），只支持 baked 与 alpha_over_rank"
                    ))
                    .with_path(path_text.clone())
                })?;
            let family = member("family")
                .and_then(json::Value::as_str)
                .and_then(Self::family_from_name)
                .ok_or_else(|| {
                    Error::spec(format!("LoRA 条目家族缺失或未知（{entry_path}）"))
                        .with_path(path_text.clone())
                })?;
            let steps = member("steps")
                .and_then(json::Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| {
                    Error::spec(format!("LoRA 条目 steps 缺失或非正整数（{entry_path}）"))
                        .with_path(path_text.clone())
                })?;

            let mut ranks = vec![0usize; TARGET_COUNT];
            let mut seen = vec![false; TARGET_COUNT];
            for (key, value) in rank_value.as_object().ok_or_else(|| {
                Error::header("rank_by_target 不是对象").with_path(path_text.clone())
            })? {
                let target = Target::from_name(key).ok_or_else(|| {
                    Error::spec(format!(
                        "catalog rank_by_target 含未知目标名 {key}（{entry_path}）"
                    ))
                    .with_key(key.clone())
                    .with_path(path_text.clone())
                })?;
                let position = target.index();
                if seen[position] {
                    return Err(Error::spec(format!(
                        "catalog rank_by_target 重复目标 {}",
                        target.name()
                    ))
                    .with_key(target.name())
                    .with_path(path_text.clone()));
                }
                let rank = value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| {
                        Error::spec(format!(
                            "catalog rank_by_target[{}] 不是非负整数",
                            target.name()
                        ))
                        .with_key(target.name())
                        .with_path(path_text.clone())
                    })?;
                if rank == 0 {
                    return Err(Error::spec(format!(
                        "catalog rank_by_target[{}] rank 必须为正",
                        target.name()
                    ))
                    .with_key(target.name())
                    .with_path(path_text.clone()));
                }
                ranks[position] = rank;
                seen[position] = true;
            }
            let missing: Vec<String> = seen
                .iter()
                .enumerate()
                .filter(|(position, _)| !seen[*position])
                .map(|(position, _)| all_targets()[position].name())
                .collect();
            if !missing.is_empty() {
                let shown = missing
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("、");
                return Err(Error::spec(format!(
                    "catalog rank_by_target 缺 {} 个目标（应有 {TARGET_COUNT} 对，现有 {}），例如：{shown}",
                    missing.len(),
                    seen.iter().filter(|&&found| found).count()
                ))
                .with_path(path_text));
            }

            entries.push(CatalogEntry {
                path: entry_path,
                scale_mode,
                family,
                steps,
                ranks,
            });
        }

        Ok(Self { root, entries })
    }

    fn family_from_name(name: &str) -> Option<Family> {
        Some(match name {
            "fl2va" => Family::Fl2va,
            "ref2va" => Family::Ref2va,
            _ => return None,
        })
    }

    /// catalog 的模型根目录（展示用）。
    pub fn root(&self) -> &str {
        &self.root
    }

    /// 按 catalog 内相对路径查条目。
    pub fn entry(&self, rel_path: &str) -> Option<&CatalogEntry> {
        self.entries.iter().find(|entry| entry.path == rel_path)
    }

    /// 全部 LoRA 条目。
    pub fn entries(&self) -> &[CatalogEntry] {
        &self.entries
    }
}

/// 已核对的 LoRA 适配器元数据（头级登记 + 完整内容指纹）。
///
/// 形状约定：行主序，A 为 `[r, K]`、B 为 `[N, r]`；rank 为当前矩阵 A 的行数
/// （已核对等于 catalog 期望 rank）。`rank`/`alpha` 按 `all_targets()` 顺序。
#[derive(Clone, Debug)]
pub struct AdapterMeta {
    pub path: PathBuf,
    pub entry: CatalogEntry,
    /// 适配器文件完整内容指纹（不是文件名）。
    pub fingerprint: Fingerprint,
    /// 每目标实际 rank（A 行数），长度 `TARGET_COUNT`。
    pub rank: Vec<usize>,
    /// 每目标 alpha（仅 alpha_over_rank 模式），长度 `TARGET_COUNT`；
    /// baked 模式为空。
    pub alpha: Vec<f32>,
    a: Vec<TensorInfo>,
    b: Vec<TensorInfo>,
}

impl AdapterMeta {
    /// 打开 LoRA 文件（只读头部）并与 catalog 逐项核对。
    ///
    /// `rel_path` 为 catalog 内相对路径，用于识别哪份登记文件；`spec` 为
    /// 底模四大矩阵维度（核对 A/B 全局形状）。
    ///
    /// 错误条件：适配器未在 catalog 登记；未登记键；未知层名；重复目标；
    /// 孤儿（缺 A 或 B）；rank 与 catalog 不符；A/B 形状与底模不符；
    /// alpha 模式缺 alpha 标量或 alpha 形状不是 []/[1]；alpha 非有限。
    pub fn open(
        index: &Index,
        catalog: &Catalog,
        rel_path: &str,
        spec: &ShardSpec,
    ) -> Result<Self> {
        let path = index.path().to_owned();
        let path_text = path.display().to_string();
        let entry = catalog.entry(rel_path).ok_or_else(|| {
            Error::spec(format!("适配器未在 catalog 登记：{rel_path}")).with_path(path_text.clone())
        })?;

        let mut a: Vec<Option<TensorInfo>> = vec![None; TARGET_COUNT];
        let mut b: Vec<Option<TensorInfo>> = vec![None; TARGET_COUNT];
        let mut alpha_tensors: Vec<Option<TensorInfo>> = vec![None; TARGET_COUNT];
        let mut unknown: Vec<String> = Vec::new();

        for info in index.tensors() {
            // 仅移除已知前缀 diffusion_model.，其余前缀不剥离。
            let name = info.name.strip_prefix(LORA_PREFIX).unwrap_or(&info.name);
            if let Some(stem) = name.strip_suffix(A_SUFFIX) {
                Self::classify(&mut a, &stem, info, "lora_A.weight")?;
            } else if let Some(stem) = name.strip_suffix(B_SUFFIX) {
                Self::classify(&mut b, &stem, info, "lora_B.weight")?;
            } else if entry.scale_mode == ScaleMode::AlphaOverRank
                && info.dtype == DType::F32
                && info.element_count() == 1
            {
                match name.strip_suffix(ALPHA_SUFFIX) {
                    Some(stem) => Self::classify(&mut alpha_tensors, &stem, info, "alpha")?,
                    None => unknown.push(info.name.clone()),
                }
            } else {
                unknown.push(info.name.clone());
            }
        }
        if !unknown.is_empty() {
            let shown = unknown
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join("、");
            return Err(Error::tensor(
                unknown[0].clone(),
                format!("含 {} 个未登记键（前几个：{shown}）", unknown.len()),
            )
            .with_path(path_text));
        }

        let mut rank = vec![0usize; TARGET_COUNT];
        for (position, target) in all_targets().iter().enumerate() {
            let name = target.name();
            let a_info = a[position].clone().ok_or_else(|| {
                Error::spec(format!(
                    "缺 LoRA 对（只有 B，缺 lora_A.weight）：{name}，期望 rank {}",
                    entry.rank(target)
                ))
                .with_key(name.clone())
                .with_path(path_text.clone())
            })?;
            let b_info = b[position].clone().ok_or_else(|| {
                Error::spec(format!(
                    "缺 LoRA 对（只有 A，缺 lora_B.weight）：{name}，期望 rank {}",
                    entry.rank(target)
                ))
                .with_key(name.clone())
                .with_path(path_text.clone())
            })?;

            if !matches!(a_info.dtype, DType::F32 | DType::F16 | DType::BF16) {
                return Err(Error::tensor(
                    name.clone(),
                    format!(
                        "lora_A.weight 精度 {:?} 不受支持（只支持 F32/F16/BF16）",
                        a_info.dtype
                    ),
                )
                .with_path(path_text.clone()));
            }
            if !matches!(b_info.dtype, DType::F32 | DType::F16 | DType::BF16) {
                return Err(Error::tensor(
                    name.clone(),
                    format!(
                        "lora_B.weight 精度 {:?} 不受支持（只支持 F32/F16/BF16）",
                        b_info.dtype
                    ),
                )
                .with_path(path_text.clone()));
            }

            let (n, k) = spec.global(target);
            if a_info.shape.len() != 2 || b_info.shape.len() != 2 {
                return Err(
                    Error::shape(format!("{name} 的 A/B 应为二维 [r,K] 与 [N,r]"))
                        .with_key(name)
                        .with_path(path_text.clone()),
                );
            }
            let (a_rows, a_cols) = (a_info.shape[0], a_info.shape[1]);
            let (b_rows, b_cols) = (b_info.shape[0], b_info.shape[1]);
            if a_cols != k {
                return Err(
                    Error::shape(format!("{name} 的 A 输入维 {a_cols} 与底模 K={k} 不符"))
                        .with_key(name)
                        .with_shape(a_info.shape.clone())
                        .with_path(path_text.clone()),
                );
            }
            if b_rows != n {
                return Err(
                    Error::shape(format!("{name} 的 B 输出维 {b_rows} 与底模 N={n} 不符"))
                        .with_key(name)
                        .with_shape(b_info.shape.clone())
                        .with_path(path_text.clone()),
                );
            }
            if b_cols != a_rows {
                return Err(Error::shape(format!(
                    "{name} 的 B 第二维 {b_cols} 与 A 行数 {a_rows} 不符"
                ))
                .with_key(name)
                .with_path(path_text.clone()));
            }
            let expected = entry.rank(target);
            if a_rows != expected {
                return Err(Error::spec(format!(
                    "rank 不符：{name} 期望 rank {expected}（catalog），实际 A 行数 {a_rows}"
                ))
                .with_key(name)
                .with_path(path_text.clone()));
            }
            rank[position] = a_rows;
        }

        // alpha 标量：读数据区（每个 4 字节），f32 解码后查非有限。
        let mut alpha_values = vec![0.0f32; TARGET_COUNT];
        if entry.scale_mode == ScaleMode::AlphaOverRank {
            let mut file = File::open(&path)
                .map_err(|error| Error::io(error.to_string()).with_path(path_text.clone()))?;
            for (position, target) in all_targets().iter().enumerate() {
                let info = alpha_tensors[position].clone().ok_or_else(|| {
                    Error::spec(format!(
                        "缺 alpha 标量：{name}（期望键：{name} 或 diffusion_model.{name}.alpha）",
                        name = target.name()
                    ))
                    .with_key(target.name())
                    .with_path(path_text.clone())
                })?;
                if info.shape.len() > 1 {
                    return Err(Error::shape(format!(
                        "{} 的 alpha 形状 {:?} 应为 [] 或 [1]",
                        target.name(),
                        info.shape
                    ))
                    .with_key(target.name())
                    .with_path(path_text.clone()));
                }
                let start = index.data_offset() + info.data_range.start;
                file.seek(SeekFrom::Start(start as u64)).map_err(|error| {
                    Error::io(error.to_string())
                        .with_key(target.name())
                        .with_path(path_text.clone())
                })?;
                let mut bytes = [0u8; 4];
                file.read_exact(&mut bytes).map_err(|error| {
                    Error::io(format!("alpha 数据区读取失败: {error}"))
                        .with_key(target.name())
                        .with_path(path_text.clone())
                })?;
                let value = f32::from_le_bytes(bytes);
                if !value.is_finite() {
                    return Err(Error::tensor(
                        target.name(),
                        format!("alpha 不是有限数 ({value})"),
                    )
                    .with_path(path_text.clone()));
                }
                alpha_values[position] = value;
            }
        }

        let fingerprint = fingerprint_file(&path)?;
        let alpha = if entry.scale_mode == ScaleMode::AlphaOverRank {
            alpha_values
        } else {
            Vec::new()
        };

        let a = a
            .into_iter()
            .map(|slot| slot.expect("上面已核对每个目标 A/B 齐全"))
            .collect();
        let b = b
            .into_iter()
            .map(|slot| slot.expect("上面已核对每个目标 A/B 齐全"))
            .collect();

        Ok(Self {
            path,
            entry: entry.clone(),
            fingerprint,
            rank,
            alpha,
            a,
            b,
        })
    }

    fn classify(
        slots: &mut [Option<TensorInfo>],
        stem: &str,
        info: &TensorInfo,
        label: &str,
    ) -> Result<()> {
        let target = Target::from_name(stem).ok_or_else(|| {
            Error::tensor(
                info.name.clone(),
                format!(
                    "未知层名 {stem}（{label}），不在主干 blocks.0..49 与 token_refiner.blocks.0..1 的 qkv_proj/out_proj/fc1/fc2 集合内"
                ),
            )
        })?;
        let position = target.index();
        if slots[position].is_some() {
            return Err(Error::tensor(
                target.name(),
                format!("重复目标（{label} 出现多次）"),
            ));
        }
        slots[position] = Some(info.clone());
        Ok(())
    }

    pub fn family(&self) -> Family {
        self.entry.family
    }

    pub fn steps(&self) -> usize {
        self.entry.steps
    }

    pub fn scale_mode(&self) -> ScaleMode {
        self.entry.scale_mode
    }

    /// 每目标实际 rank（A 行数）。
    pub fn rank_for(&self, target: &Target) -> usize {
        self.rank[target.index()]
    }

    /// 每目标 alpha；baked 模式为 None。
    pub fn alpha_for(&self, target: &Target) -> Option<f32> {
        (self.scale_mode() == ScaleMode::AlphaOverRank).then(|| self.alpha[target.index()])
    }

    /// 本目标的缩放取值（baked → 直接强度；alpha → 每目标 alpha）。
    pub fn scaling_for(&self, target: &Target) -> Scaling {
        match self.alpha_for(target) {
            Some(alpha) => Scaling::Alpha(alpha),
            None => Scaling::Baked,
        }
    }

    /// 核对适配器与底模家族、Turbo 预设（家族与步数）一致。
    ///
    /// 错误条件：适配器家族与底模家族不一致（如 fl2va 适配器配 ref2va
    /// 底模）；Turbo 与家族/步数不匹配。
    pub fn validate(&self, base_family: Family, turbo: Turbo) -> Result<()> {
        if self.entry.family != base_family {
            return Err(Error::spec(format!(
                "适配器与底模家族不符：适配器为 {:?}，底模为 {:?}（{}）",
                self.entry.family, base_family, self.entry.path
            ))
            .with_path(self.path.display().to_string()));
        }
        turbo.validate(self.entry.family, self.entry.steps)
    }
}

/// 适配器数据区区间读（禁止整文件读入）。
///
/// 所有权：持有文件句柄；`load_matrices` 返回的 f32 向量归调用方。
/// 错误条件：文件打开/读取失败；登记字节超出文件实际大小；非有限值
/// （f32 解码后检查，带张量名与计数）。
pub struct Reader {
    file: File,
    path: PathBuf,
    data_offset: usize,
}

impl Reader {
    pub fn new(index: &Index) -> Result<Self> {
        let path = index.path().to_owned();
        let file = File::open(&path)
            .map_err(|error| Error::io(error.to_string()).with_path(path.display().to_string()))?;
        Ok(Self {
            file,
            path,
            data_offset: index.data_offset(),
        })
    }

    /// 读一个张量数据区并解码为 f32（行主序）。
    ///
    /// 源精度只支持 F32/F16/BF16；FP32 解码属内部数值处理。
    /// 错误条件：登记字节超出文件实际大小（禁止截断）；非有限值计数 > 0。
    pub fn read_f32(&mut self, info: &TensorInfo) -> Result<Vec<f32>> {
        let path_text = self.path.display().to_string();
        let bytes = info.byte_count();
        let start = self.data_offset + info.data_range.start;
        let end = start + bytes;
        let file_size = self
            .file
            .metadata()
            .map_err(|error| Error::io(error.to_string()).with_path(path_text.clone()))?
            .len()
            .try_into()
            .map_err(|_| Error::io("文件大小超出地址空间").with_path(path_text.clone()))?;
        if end > file_size {
            return Err(Error::io(format!(
                "登记 {bytes} 字节数据（文件偏移 {start}..{end}），文件实际只有 {file_size} 字节，禁止截断"
            ))
            .with_key(info.name.clone())
            .with_path(path_text.clone()));
        }
        if bytes > 0 {
            self.file
                .seek(SeekFrom::Start(start as u64))
                .map_err(|error| {
                    Error::io(error.to_string())
                        .with_key(info.name.clone())
                        .with_path(path_text.clone())
                })?;
        }
        let mut staging = vec![0u8; bytes];
        if bytes > 0 {
            self.file.read_exact(&mut staging).map_err(|error| {
                Error::io(format!("数据区读取失败: {error}"))
                    .with_key(info.name.clone())
                    .with_path(path_text.clone())
            })?;
        }
        Self::decode_to_f32(&staging, info.dtype, &info.name, &path_text)
    }

    /// 读一个目标的 A `[r, K]` 与 B `[N, r]`（f32，行主序）。
    ///
    /// 形状与非有限值核对在 `read_f32` 内完成；rank 在 meta 阶段已核对。
    pub fn load_matrices(
        &mut self,
        meta: &AdapterMeta,
        target: &Target,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let position = target.index();
        let a_info = meta.a[position].clone();
        let b_info = meta.b[position].clone();
        let a = self.read_f32(&a_info)?;
        let b = self.read_f32(&b_info)?;
        Ok((a, b))
    }

    fn decode_to_f32(bytes: &[u8], dtype: DType, name: &str, path_text: &str) -> Result<Vec<f32>> {
        let mut non_finite = 0usize;
        let out = match dtype {
            DType::F32 => {
                let mut values = Vec::with_capacity(bytes.len() / 4);
                for chunk in bytes.chunks_exact(4) {
                    let value = f32::from_le_bytes(chunk.try_into().unwrap());
                    if !value.is_finite() {
                        non_finite += 1;
                    }
                    values.push(value);
                }
                values
            }
            DType::F16 => {
                let mut values = Vec::with_capacity(bytes.len() / 2);
                for chunk in bytes.chunks_exact(2) {
                    let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                    let value = f32::from_bits(f16_to_f32_bits(bits));
                    if !value.is_finite() {
                        non_finite += 1;
                    }
                    values.push(value);
                }
                values
            }
            DType::BF16 => {
                let mut values = Vec::with_capacity(bytes.len() / 2);
                for chunk in bytes.chunks_exact(2) {
                    let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                    let value = f32::from_bits((bits as u32) << 16);
                    if !value.is_finite() {
                        non_finite += 1;
                    }
                    values.push(value);
                }
                values
            }
            other => {
                return Err(Error::tensor(
                    name.to_owned(),
                    format!("精度 {other:?} 不受支持（LoRA 只支持 F32/F16/BF16）"),
                )
                .with_path(path_text.to_owned()));
            }
        };
        if non_finite > 0 {
            return Err(Error::tensor(
                name.to_owned(),
                format!("非有限值（NaN/Inf）{non_finite} 个，LoRA 权重必须有限"),
            )
            .with_path(path_text.to_owned()));
        }
        Ok(out)
    }
}
