//! 持久化预转换 TP4 权重包的集成测试
//! 打包 → 加载 → 逐字节一致、内容哈希/格式版本/磁盘配额/原子发布
//! 的拒绝例、manifest 缺失时包不可用。

mod common;
use common::*;

use std::path::{Path, PathBuf};

use v100h3rt::error::Kind;
use v100h3rt::lora::fingerprint::fingerprint_file;
use v100h3rt::weights::header::Index;
use v100h3rt::weights::load::{Loader, RankWeights};
use v100h3rt::weights::prepack::{
    PREPACK_FORMAT_VERSION, PREPACK_MANIFEST_NAME, PrepackReader, fingerprint_from_hex,
    fingerprint_hex, manifest_to_json, prepack_bin_name, shard_plan_fingerprint, write_prepack,
};
use v100h3rt::weights::shard::{ShardPlan, TensorRole};

/// 值函数：−4.5..4.5、0.25 网格，F16/BF16/F32 都可精确表示（与
/// tests/load.rs 同一实现，便于跨文件对照）。
fn value(row: usize, col: usize) -> f32 {
    (((row * 7 + col) % 37) as f32 - 18.0) * 0.25
}

/// 独立参考：f32（保证 FP16 可精确表示）→ FP16 位模式，纯位移。
fn exact_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    assert_eq!(bits & 0x1FFF, 0, "{x} 不可被 FP16 精确表示");
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (bits >> 23) & 0xFF;
    if exp == 0 {
        return sign;
    }
    let f16_exp = exp as i32 - 112;
    assert!((1..=30).contains(&f16_exp), "{x} 超出 FP16 正规范围");
    sign + ((f16_exp as u16) << 10) + (((bits & 0x7F_FFFF) >> 13) as u16)
}

/// TP4 兼容合成张量表（与 tests/load.rs 的 tp4_mixed_tensors 同源：
/// hidden 64、4 头 × 16、FFN 128、主干 1 层、refiner 1 层），另含一个
/// 未分类张量验证“非 Weight 角色不入包”。
fn tp4_mixed_tensors() -> Vec<Tensor> {
    let hidden = 64;
    let head_dim = 16;
    let ffn = 128;
    let mut tensors: Vec<Tensor> = Vec::new();
    let top: [(&str, v100h3rt::weights::header::DType, Vec<usize>); 16] = [
        (
            "video_patch_proj.weight",
            v100h3rt::weights::header::DType::F32,
            vec![hidden, 16],
        ),
        (
            "video_patch_proj.bias",
            v100h3rt::weights::header::DType::F32,
            vec![hidden],
        ),
        (
            "audio_patch_proj.weight",
            v100h3rt::weights::header::DType::F32,
            vec![hidden, 8],
        ),
        (
            "audio_patch_proj.bias",
            v100h3rt::weights::header::DType::F32,
            vec![hidden],
        ),
        (
            "condition_proj.weight",
            v100h3rt::weights::header::DType::F32,
            vec![hidden, 16],
        ),
        (
            "condition_proj.bias",
            v100h3rt::weights::header::DType::F32,
            vec![hidden],
        ),
        (
            "adaln_t_table",
            v100h3rt::weights::header::DType::F16,
            vec![16, 4],
        ),
        (
            "rope.inv_freq",
            v100h3rt::weights::header::DType::F32,
            vec![2],
        ),
        (
            "token_refiner.final_norm.weight",
            v100h3rt::weights::header::DType::F32,
            vec![hidden],
        ),
        (
            "final_layer.norm.weight",
            v100h3rt::weights::header::DType::F32,
            vec![hidden],
        ),
        (
            "final_layer.adaln_proj.linear.weight",
            v100h3rt::weights::header::DType::F16,
            vec![2 * hidden, 4],
        ),
        (
            "final_layer.adaln_proj.linear.bias",
            v100h3rt::weights::header::DType::F16,
            vec![2 * hidden],
        ),
        (
            "final_layer.video_out.weight",
            v100h3rt::weights::header::DType::F32,
            vec![16, hidden],
        ),
        (
            "final_layer.video_out.bias",
            v100h3rt::weights::header::DType::F32,
            vec![16],
        ),
        (
            "final_layer.audio_out.weight",
            v100h3rt::weights::header::DType::F32,
            vec![8, hidden],
        ),
        (
            "final_layer.audio_out.bias",
            v100h3rt::weights::header::DType::F32,
            vec![8],
        ),
    ];
    for (name, dtype, shape) in top {
        tensors.push((format!("weight.{name}"), dtype, shape));
    }
    let block_common: [(&str, v100h3rt::weights::header::DType, Vec<usize>); 8] = [
        (
            "attn.qkv_proj.weight",
            v100h3rt::weights::header::DType::BF16,
            vec![3 * hidden, hidden],
        ),
        (
            "attn.q_norm.weight",
            v100h3rt::weights::header::DType::F32,
            vec![head_dim],
        ),
        (
            "attn.k_norm.weight",
            v100h3rt::weights::header::DType::BF16,
            vec![head_dim],
        ),
        (
            "attn.out_proj.weight",
            v100h3rt::weights::header::DType::F16,
            vec![hidden, hidden],
        ),
        (
            "mlp.fc1.weight",
            v100h3rt::weights::header::DType::F32,
            vec![2 * ffn, hidden],
        ),
        (
            "mlp.fc2.weight",
            v100h3rt::weights::header::DType::BF16,
            vec![hidden, ffn],
        ),
        (
            "norm1.weight",
            v100h3rt::weights::header::DType::F32,
            vec![hidden],
        ),
        (
            "norm2.weight",
            v100h3rt::weights::header::DType::BF16,
            vec![hidden],
        ),
    ];
    for (name, dtype, shape) in &block_common {
        tensors.push((format!("weight.blocks.0.{name}"), *dtype, shape.clone()));
    }
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.weight".to_owned(),
        v100h3rt::weights::header::DType::F16,
        vec![3 * 6 * hidden, 4],
    ));
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.bias".to_owned(),
        v100h3rt::weights::header::DType::F16,
        vec![3 * 6 * hidden],
    ));
    for (name, dtype, shape) in &block_common {
        tensors.push((
            format!("weight.token_refiner.blocks.0.{name}"),
            *dtype,
            shape.clone(),
        ));
    }
    tensors.push((
        "weight.extra.keep".to_owned(),
        v100h3rt::weights::header::DType::F32,
        vec![64],
    ));
    tensors
}

/// 写真实数据文件（值按 value(row, col)，混合精度编码）。
fn write_mixed_file(dir: &Path, tensors: &[Tensor]) -> PathBuf {
    let (header, data_length) = emit_header(tensors);
    let mut data = vec![0u8; data_length];
    let mut offset = 0usize;
    for (name, dtype, shape) in tensors {
        let elements = shape.iter().product::<usize>();
        let cols = *shape.last().unwrap();
        for element in 0..elements {
            let v = value(element / cols, element % cols);
            match *dtype {
                v100h3rt::weights::header::DType::F32 => {
                    data[offset + element * 4..offset + element * 4 + 4]
                        .copy_from_slice(&v.to_le_bytes());
                }
                v100h3rt::weights::header::DType::F16 => {
                    let bits = exact_f16_bits(v);
                    data[offset + element * 2..offset + element * 2 + 2]
                        .copy_from_slice(&bits.to_le_bytes());
                }
                _ => {
                    let bits = v.to_bits();
                    assert_eq!(bits & 0xFFFF, 0, "{name} 的 {v} 不可被 BF16 精确表示");
                    data[offset + element * 2..offset + element * 2 + 2]
                        .copy_from_slice(&((bits >> 16) as u16).to_le_bytes());
                }
            }
        }
        offset += elements * dtype.size_in_bytes();
    }
    write_long(dir, "mixed.safetensors", &header, &data)
}

/// 文件 + 索引 + 四卡分片方案 + 全部 rank 权重。
fn build_all(base: &Path) -> (PathBuf, Index, ShardPlan, Vec<RankWeights>) {
    let tensors = tp4_mixed_tensors();
    let path = write_mixed_file(&base, &tensors);
    let index = Index::open(&path).unwrap();
    let spec = v100h3rt::config::ModelSpec::from_header(&index).unwrap();
    let plan = ShardPlan::build(&index, &spec).unwrap();
    let mut loader = Loader::new(&index, &plan).unwrap();
    let weights = loader.load_all(&plan).unwrap();
    (path, index, plan, weights)
}

/// 打包 → 加载 → 逐字节一致；manifest 字段与布局固定值。
#[test]
fn prepack_roundtrip_byteexact() {
    let base = dir("prepack_roundtrip");
    let (source_path, _index, plan, weights) = build_all(&base);
    let pack_dir = base.join("pack0");

    // 入包张量 = Weight 角色且非空，顺序与 plan 一致。
    let weight_keys: Vec<&str> = plan
        .shards
        .iter()
        .filter(|s| s.role == TensorRole::Weight && s.per_rank_bytes > 0)
        .map(|s| s.key.as_str())
        .collect();
    let expected_total: usize = plan
        .shards
        .iter()
        .filter(|s| s.role == TensorRole::Weight && s.per_rank_bytes > 0)
        .map(|s| s.per_rank_bytes)
        .sum();
    assert!(expected_total > 0 && expected_total % 16 == 0);

    let pack = write_prepack(&pack_dir, 0, &plan, &weights[0], &source_path, 1 << 30).unwrap();
    assert_eq!(pack.rank, 0);
    assert_eq!(pack.manifest.format_version, PREPACK_FORMAT_VERSION);
    assert_eq!(pack.manifest.total_bytes, expected_total);
    assert_eq!(pack.manifest.rank, 0);
    assert_eq!(
        pack.manifest.source_fingerprint,
        fingerprint_file(&source_path).unwrap(),
        "内容哈希 = 源文件 FNV-128（复用 lora::fingerprint，独立复算）"
    );
    assert_eq!(
        pack.manifest.shard_plan_fingerprint,
        shard_plan_fingerprint(&plan)
    );

    // 张量清单：键序、偏移连续、16B 对齐、字节与 plan 固定值一致。
    let tensors = &pack.manifest.tensors;
    assert_eq!(
        tensors.len(),
        weight_keys.len(),
        "入包张量 == Weight 角色非空张量（量化辅助不入包）"
    );
    assert!(
        tensors.iter().any(|t| t.key == "weight.extra.keep"),
        "未分类张量是 Weight 角色复制分片，应入包"
    );
    let mut offset = 0usize;
    for (tensor, key) in tensors.iter().zip(&weight_keys) {
        assert_eq!(tensor.key, *key, "顺序与 plan.shards 一致");
        assert_eq!(tensor.offset, offset, "偏移连续");
        assert_eq!(tensor.offset % 16, 0, "16 字节对齐");
        assert_eq!(tensor.bytes % 16, 0, "16 字节对齐");
        let shard = plan.get(key).unwrap();
        assert_eq!(tensor.bytes, shard.per_rank_bytes, "{key} 字节固定值");
        assert_eq!(tensor.shape, shard.per_rank_shape);
        offset += tensor.bytes;
    }
    assert_eq!(offset, pack.manifest.total_bytes);

    // bin 文件：字节 == 各张量 RankWeights 缓冲的拼接（u16 LE）。
    let bin = std::fs::read(pack.bin_path()).unwrap();
    assert_eq!(bin.len(), expected_total);
    for (key, buffer) in weights[0].buffers.iter() {
        let Some(tensor) = pack.manifest.tensors.iter().find(|t| t.key == *key) else {
            continue; // 非 Weight / 空缓冲不入包
        };
        let mut expect = Vec::with_capacity(buffer.len() * 2);
        for element in buffer {
            expect.extend_from_slice(&element.to_le_bytes());
        }
        assert_eq!(
            &bin[tensor.offset..tensor.offset + tensor.bytes],
            &expect[..],
            "{key} bin 区间逐字节一致"
        );
    }
    assert_eq!(
        pack.manifest.tensors.last().map(|t| t.offset + t.bytes),
        Some(expected_total)
    );

    // manifest 落盘文本 == 确定性序列化；无 .tmp-* 残留。
    let on_disk = std::fs::read_to_string(pack.manifest_path()).unwrap();
    assert_eq!(
        on_disk,
        manifest_to_json(&pack.manifest),
        "manifest 确定性序列化"
    );
    let mut entries: Vec<String> = std::fs::read_dir(&pack_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    // read_dir 不保证顺序，检查完整文件集合（包括是否残留临时文件）。
    entries.sort();
    assert_eq!(
        entries,
        vec![PREPACK_MANIFEST_NAME.to_string(), prepack_bin_name(0)]
    );

    // 加载端：区间读逐张量与 RankWeights 缓冲一致。
    let mut reader = PrepackReader::open(&pack_dir, None).unwrap();
    assert_eq!(reader.rank(), 0);
    assert_eq!(reader.manifest().total_bytes, expected_total);
    for (key, buffer) in weights[0].buffers.iter() {
        if !weight_keys.contains(&key.as_str()) {
            continue;
        }
        let bytes = reader.read_tensor(key).unwrap();
        let mut expect = Vec::with_capacity(buffer.len() * 2);
        for element in buffer {
            expect.extend_from_slice(&element.to_le_bytes());
        }
        assert_eq!(bytes, expect, "{key} 区间读逐字节一致");
        let tensor = reader.tensor(key).unwrap();
        assert_eq!(
            reader.tensor_range(key),
            Some(tensor.offset..tensor.offset + tensor.bytes)
        );
    }
    // 不存在的键报 MissingKey（extra.keep 已入包，不在此列）。
    assert_eq!(
        reader.read_tensor("no.such.key").unwrap_err().kind(),
        Kind::MissingKey
    );
}

/// 源指纹不符 / 格式版本不符 → 拒绝（Spec）。
#[test]
fn prepack_rejects_fingerprint_and_version() {
    let base = dir("prepack_reject");
    let (source_path, _index, plan, weights) = build_all(&base);
    let pack_dir = base.join("pack");
    write_prepack(&pack_dir, 1, &plan, &weights[1], &source_path, 1 << 30).unwrap();
    let expected = fingerprint_file(&source_path).unwrap();

    // 期望指纹为 Some 但源文件已“变化”（用一个不同内容的文件指纹）。
    let other = base.join("other.safetensors");
    std::fs::write(&other, b"changed source").unwrap();
    let other_fp = fingerprint_file(&other).unwrap();
    assert_ne!(other_fp, expected);
    let error = PrepackReader::open(&pack_dir, Some(other_fp)).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec, "源指纹不符必须拒绝");
    assert!(error.detail().contains("指纹不符"));

    // 格式版本不符。
    let manifest_path = pack_dir.join(PREPACK_MANIFEST_NAME);
    let text = std::fs::read_to_string(&manifest_path).unwrap();
    let tampered = text.replace("\"format_version\":1", "\"format_version\":2");
    std::fs::write(&manifest_path, tampered).unwrap();
    let error = PrepackReader::open(&pack_dir, Some(expected)).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec, "版本不符必须拒绝");

    // 恢复（供后续拒绝例使用）。
    std::fs::write(&manifest_path, text).unwrap();
}

/// 磁盘配额——超限在任何文件写之前报错，目录不落盘任何文件。
#[test]
fn prepack_quota_enforced_before_write() {
    let base = dir("prepack_quota");
    let (source_path, _index, plan, weights) = build_all(&base);
    let pack_dir = base.join("pack");

    // 请求量 = bin + manifest；用一次成功发布求出精确值。
    let probe = base.join("probe");
    let pack = write_prepack(&probe, 0, &plan, &weights[0], &source_path, 1 << 30).unwrap();
    let bin_bytes = std::fs::metadata(probe.join(prepack_bin_name(0)))
        .unwrap()
        .len() as usize;
    let manifest_bytes = std::fs::metadata(probe.join(PREPACK_MANIFEST_NAME))
        .unwrap()
        .len() as usize;
    assert_eq!(bin_bytes, pack.manifest.total_bytes);
    let requested = bin_bytes + manifest_bytes;

    // 差 1 字节 → Device，且目标目录无任何文件（配额检查先于落盘）。
    let error = write_prepack(
        &pack_dir,
        0,
        &plan,
        &weights[0],
        &source_path,
        requested - 1,
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Device, "配额超限必须报 Device");
    let detail = error.detail();
    assert!(
        detail.contains(&requested.to_string()),
        "错误应带本次申请量: {detail}"
    );
    assert!(
        detail.contains(&(requested - 1).to_string()),
        "错误应带配额: {detail}"
    );
    assert!(
        !pack_dir.exists() || pack_dir.read_dir().unwrap().count() == 0,
        "超配额不得落盘任何文件"
    );

    // 刚好够 → 成功（边界）。
    let pack = write_prepack(&pack_dir, 0, &plan, &weights[0], &source_path, requested).unwrap();
    assert_eq!(pack.manifest.total_bytes, bin_bytes);
}

/// 原子发布——manifest 缺失时包整体不可用（残留 bin 不读取）。
#[test]
fn prepack_unavailable_without_manifest() {
    let base = dir("prepack_atomic");
    let (source_path, _index, plan, weights) = build_all(&base);
    let pack_dir = base.join("pack");
    write_prepack(&pack_dir, 2, &plan, &weights[2], &source_path, 1 << 30).unwrap();
    let expected = fingerprint_file(&source_path).unwrap();
    let text = std::fs::read_to_string(pack_dir.join(PREPACK_MANIFEST_NAME)).unwrap();

    // 删 manifest → 包不可用（Header），即使 bin 完好。
    std::fs::remove_file(pack_dir.join(PREPACK_MANIFEST_NAME)).unwrap();
    assert!(
        pack_dir.join(prepack_bin_name(2)).exists(),
        "bin 仍在（残留）"
    );
    let error = PrepackReader::open(&pack_dir, Some(expected)).unwrap_err();
    assert_eq!(error.kind(), Kind::Header, "manifest 缺失 = 包不可用");
    assert!(error.detail().contains("manifest 缺失"));

    // 只有 manifest 没有 bin 也不可恢复（重建 bin 前始终拒绝）。
    let empty_dir = base.join("only_manifest");
    std::fs::create_dir_all(&empty_dir).unwrap();
    std::fs::write(pack_dir.join(PREPACK_MANIFEST_NAME), b"{").unwrap();
    let error = PrepackReader::open(&pack_dir, None).unwrap_err();
    assert_eq!(error.kind(), Kind::Header, "manifest 损坏 = 包不可用");

    // 有完整 manifest、无 bin（另一目录）→ 同样包不可用。
    std::fs::write(empty_dir.join(PREPACK_MANIFEST_NAME), text).unwrap();
    let error = PrepackReader::open(&empty_dir, Some(expected)).unwrap_err();
    assert_eq!(error.kind(), Kind::Header, "bin 缺失 = 包不可用");
}

/// bin 截断 / 张量偏移篡改 → 拒绝（Header）。
#[test]
fn prepack_rejects_truncated_and_tampered_layout() {
    let base = dir("prepack_tamper");
    let (source_path, _index, plan, weights) = build_all(&base);
    let pack_dir = base.join("pack");
    let pack = write_prepack(&pack_dir, 0, &plan, &weights[0], &source_path, 1 << 30).unwrap();
    let expected = fingerprint_file(&source_path).unwrap();

    // bin 截断到一半 → 长度不符。
    let bin_path = pack_dir.join(prepack_bin_name(0));
    std::fs::File::options()
        .write(true)
        .open(&bin_path)
        .unwrap()
        .set_len(pack.manifest.total_bytes as u64 / 2)
        .unwrap();
    let error = PrepackReader::open(&pack_dir, Some(expected)).unwrap_err();
    assert_eq!(error.kind(), Kind::Header, "bin 截断必须拒绝");

    // 重建合法包，再篡改 manifest 的张量偏移（连续性）。
    write_prepack(&pack_dir, 0, &plan, &weights[0], &source_path, 1 << 30).unwrap();
    let manifest_path = pack_dir.join(PREPACK_MANIFEST_NAME);
    let text = std::fs::read_to_string(&manifest_path).unwrap();
    // 第二张量偏移 +16 → 连续性校验失败（第一张量后的期望偏移错位）。
    let first = &pack.manifest.tensors[0];
    let second = &pack.manifest.tensors[1];
    let tampered = text.replace(
        &format!("\"offset\":{},\"bytes\":{}", second.offset, second.bytes),
        &format!(
            "\"offset\":{},\"bytes\":{}",
            second.offset + 16,
            second.bytes
        ),
    );
    assert_ne!(tampered, text, "篡改必须命中");
    std::fs::write(&manifest_path, tampered).unwrap();
    let error = PrepackReader::open(&pack_dir, Some(expected)).unwrap_err();
    assert_eq!(error.kind(), Kind::Header, "偏移连续性违例必须拒绝");
    assert!(error.detail().contains(&first.key) || error.detail().contains(&second.key));
}

/// 分片方案指纹——同方案稳定、结构变化即变；hex 往返。
#[test]
fn shard_plan_fingerprint_and_hex() {
    let base = dir("prepack_fp");
    let (_source, _index, plan_a, _weights) = build_all(&base);
    let fp_a = shard_plan_fingerprint(&plan_a);
    // 同表重建（哪怕数据区数值不同，头部结构相同）→ 指纹不变。
    let other_base = dir("prepack_fp_other");
    let tensors = tp4_mixed_tensors();
    let (header, _data_length) = emit_header(&tensors);
    // 数据区全零（数值变化）：只影响内容哈希，不影响方案指纹。
    let data = vec![0u8; _data_length];
    write_long(&other_base, "other.safetensors", &header, &data);
    let index_other = Index::open(&other_base.join("other.safetensors")).unwrap();
    let spec = v100h3rt::config::ModelSpec::from_header(&index_other).unwrap();
    let plan_other = ShardPlan::build(&index_other, &spec).unwrap();
    assert_eq!(
        shard_plan_fingerprint(&plan_other),
        fp_a,
        "方案指纹只覆盖结构（键/形状/分片方式/角色），不覆盖数值"
    );

    // 结构变化（未分类张量形状 [64] → [128]）→ 指纹变化。
    let shape_base = dir("prepack_fp_shape");
    let mut shaped = tp4_mixed_tensors();
    for (key, _, shape) in shaped.iter_mut() {
        if key == "weight.extra.keep" {
            *shape = vec![128];
        }
    }
    let (header, data_length) = emit_header(&shaped);
    let data = vec![0u8; data_length];
    write_long(&shape_base, "shaped.safetensors", &header, &data);
    let index_shaped = Index::open(&shape_base.join("shaped.safetensors")).unwrap();
    let spec = v100h3rt::config::ModelSpec::from_header(&index_shaped).unwrap();
    let plan_shaped = ShardPlan::build(&index_shaped, &spec).unwrap();
    assert_ne!(
        shard_plan_fingerprint(&plan_shaped),
        fp_a,
        "张量形状变化必须改变方案指纹"
    );

    // hex 往返与非法输入。
    assert_eq!(fingerprint_from_hex(&fingerprint_hex(fp_a)).unwrap(), fp_a);
    assert_eq!(fingerprint_from_hex("zz").unwrap_err().kind(), Kind::Header);
    assert_eq!(
        fingerprint_from_hex("0123456789abcdef0123456789abcdef0")
            .unwrap_err()
            .kind(),
        Kind::Header,
        "33 位 hex 非法"
    );
}
