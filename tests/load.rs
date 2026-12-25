//! 流式装载与 FP16 转换（主机侧）。
//!
//! 合成 TP4 兼容的小 safetensors（F32/F16/BF16 混合源精度，值全部可被
//! FP16 精确表示），验证每卡位模式、逐元素重组、字节账目、非有限/上溢/
//! 截断错误与暂存缓冲复用；真实 fixture 验证单张量解码路径（样例 2 头
//! 不可整除，ShardPlan 报 Spec 错已有 tests/shard.rs 覆盖）。
//!
//! 每 rank 设备字节账目 `rank_device_bytes` 在主机侧测试。
//! sm70 门控的 `load_rank_to_device` 设备上传待在目标机验证；默认构建中
//! `DeviceRankWeights` / `load_rank_to_device` 不存在。

mod common;
use common::*;

use std::ops::Range;
use std::path::{Path, PathBuf};

use v100h3rt::config::ModelSpec;
use v100h3rt::error::Kind;
use v100h3rt::weights::header::{DType, Index, TensorInfo};
use v100h3rt::weights::load::rank_device_bytes;
use v100h3rt::weights::load::{
    Loader, PageCacheHint, ReadPolicy, decode_tensor, f16_to_f32_bits, f32_to_f16_bits,
};
use v100h3rt::weights::shard::{RANKS, ShardKind, ShardPlan, TensorRole, TensorShard};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/dit_tiny.safetensors"
);

/// 值函数：−4.5..4.5、0.25 网格。F32/BF16/FP16 都可精确表示，
/// 便于与独立参考逐位核对。
fn value(row: usize, col: usize) -> f32 {
    (((row * 7 + col) % 37) as f32 - 18.0) * 0.25
}

/// 独立参考：f32（保证 FP16 可精确表示）→ FP16 位模式，纯位移，
/// 不经过被测模块的舍入路径。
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

/// TP4 兼容合成张量表：hidden 64、4 头 × 16（inner 64）、FFN 128、
/// 主干 1 层、refiner 1 层、旋转频率 2（前缀 12）；源精度混合
/// F32/F16/BF16，另加一个未分类张量。
fn tp4_mixed_tensors() -> Vec<Tensor> {
    let hidden = 64;
    let head_dim = 16;
    let ffn = 128;
    let mut tensors: Vec<Tensor> = Vec::new();
    let top: [(&str, DType, Vec<usize>); 16] = [
        ("video_patch_proj.weight", DType::F32, vec![hidden, 16]),
        ("video_patch_proj.bias", DType::F32, vec![hidden]),
        ("audio_patch_proj.weight", DType::F32, vec![hidden, 8]),
        ("audio_patch_proj.bias", DType::F32, vec![hidden]),
        ("condition_proj.weight", DType::F32, vec![hidden, 16]),
        ("condition_proj.bias", DType::F32, vec![hidden]),
        ("adaln_t_table", DType::F16, vec![16, 4]),
        ("rope.inv_freq", DType::F32, vec![2]),
        ("token_refiner.final_norm.weight", DType::F32, vec![hidden]),
        ("final_layer.norm.weight", DType::F32, vec![hidden]),
        (
            "final_layer.adaln_proj.linear.weight",
            DType::F16,
            vec![2 * hidden, 4],
        ),
        (
            "final_layer.adaln_proj.linear.bias",
            DType::F16,
            vec![2 * hidden],
        ),
        ("final_layer.video_out.weight", DType::F32, vec![16, hidden]),
        ("final_layer.video_out.bias", DType::F32, vec![16]),
        ("final_layer.audio_out.weight", DType::F32, vec![8, hidden]),
        ("final_layer.audio_out.bias", DType::F32, vec![8]),
    ];
    for (name, dtype, shape) in top {
        tensors.push((format!("weight.{name}"), dtype, shape));
    }
    let block_common: [(&str, DType, Vec<usize>); 8] = [
        (
            "attn.qkv_proj.weight",
            DType::BF16,
            vec![3 * hidden, hidden],
        ),
        ("attn.q_norm.weight", DType::F32, vec![head_dim]),
        ("attn.k_norm.weight", DType::BF16, vec![head_dim]),
        ("attn.out_proj.weight", DType::F16, vec![hidden, hidden]),
        ("mlp.fc1.weight", DType::F32, vec![2 * ffn, hidden]),
        ("mlp.fc2.weight", DType::BF16, vec![hidden, ffn]),
        ("norm1.weight", DType::F32, vec![hidden]),
        ("norm2.weight", DType::BF16, vec![hidden]),
    ];
    for (name, dtype, shape) in &block_common {
        tensors.push((format!("weight.blocks.0.{name}"), *dtype, shape.clone()));
    }
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.weight".to_owned(),
        DType::F16,
        vec![3 * 6 * hidden, 4],
    ));
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.bias".to_owned(),
        DType::F16,
        vec![3 * 6 * hidden],
    ));
    for (name, dtype, shape) in &block_common {
        tensors.push((
            format!("weight.token_refiner.blocks.0.{name}"),
            *dtype,
            shape.clone(),
        ));
    }
    tensors.push(("weight.extra.keep".to_owned(), DType::F32, vec![64]));
    tensors
}

/// 写真实数据文件：按 value(row, col) 填充（一维按 (i, 0) 约定为
/// (0, i)），按源精度编码。
fn write_mixed_file(
    dir: &Path,
    tensors: &[Tensor],
    value: impl Fn(usize, usize) -> f32,
) -> PathBuf {
    let (header, data_length) = emit_header(tensors);
    let mut data = vec![0u8; data_length];
    let mut offset = 0usize;
    for (name, dtype, shape) in tensors {
        assert!(
            matches!(*dtype, DType::F32 | DType::F16 | DType::BF16),
            "{name}"
        );
        let elements = shape.iter().product::<usize>();
        let cols = *shape.last().unwrap();
        for element in 0..elements {
            let v = value(element / cols, element % cols);
            match *dtype {
                DType::F32 => {
                    data[offset + element * 4..offset + element * 4 + 4]
                        .copy_from_slice(&v.to_le_bytes());
                }
                DType::F16 => {
                    let bits = exact_f16_bits(v);
                    data[offset + element * 2..offset + element * 2 + 2]
                        .copy_from_slice(&bits.to_le_bytes());
                }
                _ => {
                    let bits = v.to_bits();
                    assert_eq!(bits & 0xFFFF, 0, "{name} 的 {v} 不可被 BF16 精确表示");
                    let half = (bits >> 16) as u16;
                    data[offset + element * 2..offset + element * 2 + 2]
                        .copy_from_slice(&half.to_le_bytes());
                }
            }
        }
        offset += elements * dtype.size_in_bytes();
    }
    write_long(dir, "mixed.safetensors", &header, &data)
}

/// 文件 + 索引 + 规格 + 四卡分片方案。
fn build_plan(base: &Path) -> (PathBuf, Index, ModelSpec, ShardPlan, Vec<Tensor>) {
    let tensors = tp4_mixed_tensors();
    let path = write_mixed_file(base, &tensors, value);
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (64, 64, 4, 16, 128)
    );
    assert_eq!((spec.layers, spec.refiner_layers), (1, 1));
    assert_eq!(spec.unclassified, vec!["weight.extra.keep".to_owned()]);
    let plan = ShardPlan::build(&index, &spec).unwrap();
    assert_eq!(plan.ranks, RANKS);
    (path, index, spec, plan, tensors)
}

fn shape_of(tensors: &[Tensor], key: &str) -> Vec<usize> {
    tensors
        .iter()
        .find(|(name, _, _)| name == key)
        .map(|(_, _, shape)| shape.clone())
        .unwrap()
}

/// 在文件绝对偏移处写入原始字节。
fn patch_file(path: &Path, at: usize, bytes: &[u8]) {
    let mut data = std::fs::read(path).unwrap();
    data[at..at + bytes.len()].copy_from_slice(bytes);
    std::fs::write(path, data).unwrap();
}

/// 张量第 element 个元素的首字节绝对文件偏移。
fn tensor_offset(index: &Index, key: &str, element: usize) -> usize {
    let info = index.get(key).unwrap();
    index.data_offset() + info.data_range.start + element * info.dtype.size_in_bytes()
}

#[test]
fn f16_codec_known_vectors_and_roundtrip() {
    // 固定住向量（与独立参考实现互核过）。
    for (x, bits) in [
        (0.0f32, 0x0000u16),
        (0.5, 0x3800),
        (1.0, 0x3C00),
        (-1.0, 0xBC00),
        (0.125, 0x3000),
        (0.0625, 0x2C00),
        (65504.0, 0x7BFF), // FP16 最大有限
        (65520.0, 0x7C00), // 最大有限 + 半 ulp：tie→偶 → Inf（上溢）
        (10000.0, 0x70E2),
        (1.0f32 / 3.0, 0x3555),
        (2.0f32.powi(-14), 0x0400),       // 最小正规
        (2.0f32.powi(-15), 0x0200),       // 次正规
        (2.0f32.powi(-24), 0x0001),       // 最小次正规
        (2.0f32.powi(-25), 0x0000),       // 中点：tie→偶 → 0
        (3.0 * 2.0f32.powi(-25), 0x0002), // 1.5×2⁻²⁴：tie→偶 → 2
        (1e20, 0x7C00),
        (-1e20, 0xFC00),
        (1e-40, 0x0000),
        (2.0f32.powi(-70), 0x0000),
        (-2.0f32.powi(-70), 0x8000),
    ] {
        assert_eq!(f32_to_f16_bits(x), bits, "期望 {x} 为 0x{bits:04X}");
    }
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x8000_0000)), 0x8000, "-0.0");
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
    assert_eq!(
        f32_to_f16_bits(f32::NAN) & 0x7C00,
        0x7C00,
        "NaN 保留 Inf/NaN 指数域"
    );

    // 反向 f16 → f32。
    for (bits, x) in [
        (0x0000u16, 0.0f32),
        (0x3C00, 1.0),
        (0xBC00, -1.0),
        (0x0400, 2.0f32.powi(-14)),
        (0x0200, 2.0f32.powi(-15)),
        (0x0001, 2.0f32.powi(-24)),
        (0x7BFF, 65504.0),
        (0x7C00, f32::INFINITY),
        (0xFC00, f32::NEG_INFINITY),
    ] {
        assert_eq!(f32::from_bits(f16_to_f32_bits(bits)), x, "0x{bits:04X}");
    }
    assert_eq!(
        f32::from_bits(f16_to_f32_bits(0x8000)).to_bits(),
        0x8000_0000,
        "-0.0 往返"
    );
    assert!(f32::from_bits(f16_to_f32_bits(0x7E00)).is_nan());

    // 往返：2⁻³ 网格（全部 FP16 可精确表示）还原原值。
    for i in -2048..=2048 {
        let v = (i as f32) * 0.125;
        assert_eq!(
            f32::from_bits(f16_to_f32_bits(f32_to_f16_bits(v))),
            v,
            "{v} 往返失败"
        );
    }
}

#[test]
fn decode_tensor_round_trips_mixed_precisions() {
    let base = dir("load_decode");
    let tensors = tp4_mixed_tensors();
    let path = write_mixed_file(&base, &tensors, value);
    let index = Index::open(&path).unwrap();
    assert_eq!(index.tensors().len(), tensors.len());
    for info in index.tensors() {
        let decoded = decode_tensor(&index, info).unwrap();
        assert_eq!(decoded.key, info.name);
        assert_eq!(decoded.shape, info.shape);
        assert_eq!(decoded.data.len(), info.element_count());
        assert_eq!(decoded.non_finite, 0, "{}", info.name);
        assert_eq!(decoded.overflow, 0, "{}", info.name);
        let cols = *info.shape.last().unwrap();
        for (element, &bits) in decoded.data.iter().enumerate() {
            let want = value(element / cols, element % cols);
            assert_eq!(
                bits,
                exact_f16_bits(want),
                "{} 元素 {element} 位模式",
                info.name
            );
            assert_eq!(
                f32::from_bits(f16_to_f32_bits(bits)),
                want,
                "{} 元素 {element} 往返",
                info.name
            );
        }
    }
}

#[test]
fn load_all_matches_shard_plan_elementwise() {
    let base = dir("load_all");
    let (_path, _index, _spec, plan, tensors) = build_plan(&base);
    let mut loader = Loader::new(&_index, &plan).unwrap();
    let weights = loader.load_all(&plan).unwrap();
    assert_eq!(weights.len(), RANKS);

    // (a) 每卡每 key 字节账目：与 shard.rs 固定值一致，补零区为 0。
    for rank in 0..RANKS {
        let weights = &weights[rank];
        assert_eq!(
            weights.total_bytes(),
            plan.per_rank_weight_bytes,
            "rank {rank} 总字节"
        );
        for (shard, (key, buffer)) in plan.shards.iter().zip(&weights.buffers) {
            assert_eq!(key, &shard.key, "rank {rank} 顺序");
            assert_eq!(
                buffer.len() * 2,
                shard.per_rank_bytes,
                "{key} rank {rank} 字节数与 shard.rs 固定值不符"
            );
            assert_eq!(buffer.len() % 8, 0, "{key} rank {rank} 16 字节对齐");
            for (slot, &bits) in buffer.iter().enumerate().skip(shard.per_rank_elements) {
                assert_eq!(bits, 0, "{key} rank {rank} 补零槽 {slot} 应为 0");
            }
        }
    }

    // (b) 逐元素重组：四卡目标缓冲合起来恰好覆盖全局张量一次，
    // 布局与 ShardKind 一致。
    for shard in &plan.shards {
        let shape = shape_of(&tensors, &shard.key);
        let cols = *shape.last().unwrap();
        let total = shape.iter().product::<usize>();
        match shard.kind {
            ShardKind::Replicate => {
                for rank in 0..RANKS {
                    for linear in 0..total {
                        let bits = weights[rank].buffer(&shard.key).unwrap()[linear];
                        let want = value(linear / cols, linear % cols);
                        assert_eq!(
                            f32::from_bits(f16_to_f32_bits(bits)),
                            want,
                            "{} rank {rank} 槽 {linear}",
                            shard.key
                        );
                        assert_eq!(
                            bits,
                            exact_f16_bits(want),
                            "{} rank {rank} 槽 {linear} 位模式",
                            shard.key
                        );
                    }
                }
            }
            kind => {
                let rows = total / cols;
                let mut hits = vec![0u8; total];
                match kind {
                    ShardKind::Columns => {
                        let cols_per_rank = shard.per_rank_shape[1];
                        for row in 0..rows {
                            for col in 0..cols {
                                let rank = col / cols_per_rank;
                                let bits = weights[rank].buffer(&shard.key).unwrap()
                                    [row * cols_per_rank + col % cols_per_rank];
                                assert_eq!(
                                    f32::from_bits(f16_to_f32_bits(bits)),
                                    value(row, col),
                                    "{} [{}][{}]",
                                    shard.key,
                                    row,
                                    col
                                );
                                hits[row * cols + col] += 1;
                            }
                        }
                    }
                    ShardKind::SegmentedRows { segments } => {
                        let rows_per_rank = shard.per_rank_shape[0] / segments;
                        let segment_rows = rows / segments;
                        for grow in 0..rows {
                            let seg = grow / segment_rows;
                            let row_in_seg = grow % segment_rows;
                            let rank = row_in_seg / rows_per_rank;
                            let brow = seg * rows_per_rank + row_in_seg % rows_per_rank;
                            for col in 0..cols {
                                let bits =
                                    weights[rank].buffer(&shard.key).unwrap()[brow * cols + col];
                                assert_eq!(
                                    f32::from_bits(f16_to_f32_bits(bits)),
                                    value(grow, col),
                                    "{} 行 {grow} 列 {col}（经 rank {rank} 行 {brow}）",
                                    shard.key
                                );
                                hits[grow * cols + col] += 1;
                            }
                        }
                    }
                    ShardKind::Replicate => unreachable!(),
                }
                assert!(
                    hits.iter().all(|&hit| hit == 1),
                    "{}：四卡合计应恰好覆盖全局张量一次",
                    shard.key
                );
            }
        }
    }
}

#[test]
fn staging_buffer_fixed_capacity_and_reused() {
    let base = dir("load_staging");
    let (_path, index, _spec, plan, _tensors) = build_plan(&base);
    // plan 内最大单张量源字节数：fc1 [256, 64] F32 = 65536 字节。
    let expected_max = plan
        .shards
        .iter()
        .map(|shard| index.get(&shard.key).unwrap().byte_count())
        .max()
        .unwrap();
    assert_eq!(expected_max, 65536, "fc1 F32 [256,64] 应为最大");
    let mut loader = Loader::new(&index, &plan).unwrap();
    assert_eq!(
        loader.staging_capacity(),
        expected_max,
        "暂存缓冲容量应固定住最大单张量字节数"
    );
    assert_eq!(loader.staging_expansions(), 0);

    let first = loader.load_all(&plan).unwrap();
    // 逐 rank 只读本 rank 的 op 源区间——每 rank 每 op 一次区间读
    // 四卡各自装载（旧行为“整张量一次读、四卡共享”已改为逐 rank 源区间；
    // Direct 不再经过暂存缓冲，但容量公式保留最大单张量源字节，供 sm70
    // 设备路径整张量驻留）。
    let per_rank = plan
        .shards
        .iter()
        .map(|shard| shard.ops[0].len())
        .sum::<usize>();
    assert_eq!(loader.reads(), RANKS * per_rank, "每 rank 每 op 一次区间读");
    assert_eq!(loader.rank_read_count(0), per_rank);
    assert_eq!(loader.staging_expansions(), 0, "暂存缓冲不应重新分配");

    // 行为级复用验证：重复装载输出不变。
    let second = loader.load_all(&plan).unwrap();
    // load_all 重置全部 rank 统计：第二次装载后读次数与第一次相同
    // （不是累加——统计语义 = 最近一次装载）。
    assert_eq!(loader.reads(), RANKS * per_rank);
    for (a, b) in first.iter().zip(&second) {
        assert_eq!(a.total_bytes(), b.total_bytes());
        for ((key_a, buf_a), (key_b, buf_b)) in a.buffers.iter().zip(&b.buffers) {
            assert_eq!(key_a, key_b);
            assert_eq!(buf_a, buf_b, "{key_a} 第二次装载输出变化");
        }
    }
}

#[test]
fn load_all_rejects_non_finite_source() {
    let f32_key = "weight.blocks.0.mlp.fc1.weight";
    let f16_key = "weight.blocks.0.attn.out_proj.weight";
    let bf16_key = "weight.blocks.0.attn.qkv_proj.weight";

    // F32 NaN 与有限上溢同在一个张量：计数一并报告。
    let base = dir("load_nan");
    let (path, index, _spec, plan, _tensors) = build_plan(&base);
    patch_file(
        &path,
        tensor_offset(&index, f32_key, 8),
        &f32::NAN.to_le_bytes(),
    );
    patch_file(
        &path,
        tensor_offset(&index, f32_key, 9),
        &1e20f32.to_le_bytes(),
    );
    let mut loader = Loader::new(&index, &plan).unwrap();
    let error = loader.load_all(&plan).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some(f32_key));
    assert!(
        error.detail().contains("非有限值（NaN/Inf）1 个"),
        "{}",
        error.detail()
    );
    assert!(
        error.detail().contains("有限源上溢（FP16 后成 Inf）1 个"),
        "{}",
        error.detail()
    );

    // F16 源 NaN。
    let base = dir("load_nan_f16");
    let (path, index, _spec, plan, _tensors) = build_plan(&base);
    patch_file(
        &path,
        tensor_offset(&index, f16_key, 5),
        &0x7E00u16.to_le_bytes(),
    );
    let mut loader = Loader::new(&index, &plan).unwrap();
    let error = loader.load_all(&plan).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some(f16_key));
    assert!(
        error.detail().contains("非有限值（NaN/Inf）1 个"),
        "{}",
        error.detail()
    );

    // BF16 源 +Inf（展开为 f32 Inf）。
    let base = dir("load_nan_bf16");
    let (path, index, _spec, plan, _tensors) = build_plan(&base);
    patch_file(
        &path,
        tensor_offset(&index, bf16_key, 3),
        &0x7F80u16.to_le_bytes(),
    );
    let mut loader = Loader::new(&index, &plan).unwrap();
    let error = loader.load_all(&plan).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some(bf16_key));
    assert!(
        error.detail().contains("非有限值（NaN/Inf）1 个"),
        "{}",
        error.detail()
    );
}

#[test]
fn load_all_rejects_f16_overflow() {
    let key = "weight.blocks.0.mlp.fc1.weight";
    // 有限大数 → FP16 Inf。
    let base = dir("load_ovf");
    let (path, index, _spec, plan, _tensors) = build_plan(&base);
    patch_file(&path, tensor_offset(&index, key, 4), &1e20f32.to_le_bytes());
    let mut loader = Loader::new(&index, &plan).unwrap();
    let error = loader.load_all(&plan).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some(key));
    assert!(
        error.detail().contains("非有限值（NaN/Inf）0 个"),
        "{}",
        error.detail()
    );
    assert!(
        error.detail().contains("有限源上溢（FP16 后成 Inf）1 个"),
        "{}",
        error.detail()
    );

    // 65520 = 最大有限 + 半 ulp：tie→偶 舍到 2^16，仍计上溢。
    let base = dir("load_ovf_tie");
    let (path, index, _spec, plan, _tensors) = build_plan(&base);
    patch_file(
        &path,
        tensor_offset(&index, key, 4),
        &65520.0f32.to_le_bytes(),
    );
    let mut loader = Loader::new(&index, &plan).unwrap();
    let error = loader.load_all(&plan).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some(key));
    assert!(
        error.detail().contains("有限源上溢（FP16 后成 Inf）1 个"),
        "{}",
        error.detail()
    );
}

#[test]
fn load_all_rejects_truncated_data() {
    let base = dir("load_trunc");
    let (path, index, _spec, plan, _tensors) = build_plan(&base);
    // 头部打开后截断文件：登记数据区超出实际剩余字节。
    let last = index.tensors().last().unwrap();
    assert_eq!(last.name, "weight.extra.keep");
    let cut = index.data_offset() + last.data_range.start + last.byte_count() / 2;
    // macOS 只读打开的文件不允许 ftruncate，用可写句柄截断。
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(cut as u64)
        .unwrap();
    let mut loader = Loader::new(&index, &plan).unwrap();
    let error = loader.load_all(&plan).unwrap_err();
    assert_eq!(error.kind(), Kind::Io);
    assert_eq!(error.key(), Some(last.name.as_str()));
    assert!(error.detail().contains("禁止截断"), "{}", error.detail());
    assert!(error.path().is_some());
}

#[test]
fn fixture_decodes_all_weight_tensors() {
    let index = Index::open(Path::new(FIXTURE)).unwrap();
    let weight_tensors: Vec<&TensorInfo> = index
        .tensors()
        .iter()
        .filter(|info| info.name.starts_with("weight."))
        .collect();
    assert_eq!(weight_tensors.len(), 44);

    let mut total_bytes = 0usize;
    for info in &weight_tensors {
        let decoded = decode_tensor(&index, info).unwrap();
        assert_eq!(decoded.data.len(), info.element_count());
        assert_eq!(decoded.non_finite, 0, "{} 含非有限值", info.name);
        assert_eq!(decoded.overflow, 0, "{} 含上溢", info.name);
        total_bytes += decoded.data.len() * 2;
    }
    // 全部 weight. 张量解码为 FP16 的总字节。
    assert_eq!(total_bytes, 2_341_040);

    // adaln_t_table：F32 小值，解码位模式与独立参考一致，
    // 可精确值往返还原。
    let table = decode_tensor(&index, index.get("weight.adaln_t_table").unwrap()).unwrap();
    let cols = 8;
    assert_eq!(table.data[0], 0x3800, "adaln[0][0] = 0.5");
    assert_eq!(table.data[7], 0x2C00, "adaln[0][7] = 0.0625");
    assert_eq!(table.data[512 * cols + 3], 0x3000, "adaln[512][3] = 0.125");
    assert_eq!(
        table.data[1024 * cols + 7],
        0x2C00,
        "adaln[1024][7] = 0.0625"
    );
    assert_eq!(f32::from_bits(f16_to_f32_bits(table.data[0])), 0.5);
    assert_eq!(f32::from_bits(f16_to_f32_bits(table.data[7])), 0.0625);
    assert_eq!(
        f32::from_bits(f16_to_f32_bits(table.data[512 * cols + 3])),
        0.125
    );
    for (i, &bits) in table.data.iter().enumerate() {
        let x = f32::from_bits(f16_to_f32_bits(bits));
        assert!(x.is_finite(), "adaln 元素 {i}");
        assert!(x.abs() <= 0.5 + 1e-3, "adaln 元素 {i} 应为小值，实得 {x}");
    }

    // rope.inv_freq：16 值与独立参考（舍入到最近偶数）逐位一致。
    let inv = decode_tensor(&index, index.get("weight.rope.inv_freq").unwrap()).unwrap();
    let expected: [u16; 16] = [
        0x3C00, 0x3880, 0x350F, 0x31B1, 0x2E66, 0x2B33, 0x280C, 0x248D, 0x211F, 0x1DC2, 0x1A7A,
        0x1749, 0x1419, 0x109B, 0x0D2E, 0x09D4,
    ];
    assert_eq!(inv.data.as_slice(), &expected[..]);
    assert_eq!(f32::from_bits(f16_to_f32_bits(inv.data[0])), 1.0);

    // BF16 张量：源位展开为 f32 与解码 FP16 精确相等
    //（BF16 的 8 位尾数被 F16 的 10 位覆盖，转换无损）。
    let raw = std::fs::read(FIXTURE).unwrap();
    for (key, samples) in [
        (
            "weight.blocks.0.attn.qkv_proj.weight",
            [0usize, 5, 100 * 192 + 3].as_slice(),
        ),
        ("weight.blocks.1.mlp.fc1.weight", [0usize].as_slice()),
    ] {
        let info = index.get(key).unwrap();
        let decoded = decode_tensor(&index, info).unwrap();
        let file_offset = index.data_offset() + info.data_range.start;
        for &element in samples {
            let half = u16::from_le_bytes(
                raw[file_offset + element * 2..file_offset + element * 2 + 2]
                    .try_into()
                    .unwrap(),
            );
            let f32_value = f32::from_bits(u32::from(half) << 16);
            assert!(f32_value.is_finite(), "{key} 元素 {element}");
            assert_eq!(
                f32::from_bits(f16_to_f32_bits(decoded.data[element])),
                f32_value,
                "{key} 元素 {element} 应与 f32 解释一致"
            );
        }
    }
    // 固定值样本（独立参考互核）。
    let qkv = decode_tensor(
        &index,
        index.get("weight.blocks.0.attn.qkv_proj.weight").unwrap(),
    )
    .unwrap();
    assert_eq!(qkv.data[0], 5664);
    assert_eq!(qkv.data[5], 11256);
    assert_eq!(qkv.data[100 * 192 + 3], 45456);
    let fc1 = decode_tensor(&index, index.get("weight.blocks.1.mlp.fc1.weight").unwrap()).unwrap();
    assert_eq!(fc1.data[0], 44448);

    // F16 张量：源位模式原样透传。
    let adaln_w = decode_tensor(
        &index,
        index
            .get("weight.blocks.0.adaln_proj.linear.weight")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(adaln_w.data[0], 44639);
    let adaln_b = decode_tensor(
        &index,
        index
            .get("weight.final_layer.adaln_proj.linear.bias")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(adaln_b.data[0], 11253);
}

/// 真实规格维度表（TP4 规则，自含定义）：hidden 5376、56 头 × 128
///（inner 7168）、FFN 14336、主干 50 层 + refiner 1 层、adaln rank 8、
/// 频率 16；混合源精度 F32/F16/BF16。只用于构建分片 plan（数据区稀疏、
/// 逻辑大小约 55 GB 不落盘）。主干 `layers` 层；张量几何与 50 层版逐张量相同。
fn real_spec_table_layers(layers: usize) -> Vec<(String, DType, Vec<usize>)> {
    let hidden = 5376;
    let head_dim = 128;
    let inner = 56 * head_dim;
    let ffn = 14336;
    let rank = 8;
    let mut tensors: Vec<(String, DType, Vec<usize>)> = Vec::new();
    let top: [(&str, DType, Vec<usize>); 16] = [
        ("video_patch_proj.weight", DType::F32, vec![hidden, 64]),
        ("video_patch_proj.bias", DType::F32, vec![hidden]),
        ("audio_patch_proj.weight", DType::F32, vec![hidden, 32]),
        ("audio_patch_proj.bias", DType::F32, vec![hidden]),
        ("condition_proj.weight", DType::F32, vec![hidden, 4096]),
        ("condition_proj.bias", DType::F32, vec![hidden]),
        ("adaln_t_table", DType::F32, vec![1025, rank]),
        ("rope.inv_freq", DType::F32, vec![16]),
        ("token_refiner.final_norm.weight", DType::F32, vec![hidden]),
        ("final_layer.norm.weight", DType::F32, vec![hidden]),
        (
            "final_layer.adaln_proj.linear.weight",
            DType::F32,
            vec![2 * hidden, rank],
        ),
        (
            "final_layer.adaln_proj.linear.bias",
            DType::F32,
            vec![2 * hidden],
        ),
        ("final_layer.video_out.weight", DType::F32, vec![64, hidden]),
        ("final_layer.video_out.bias", DType::F32, vec![64]),
        ("final_layer.audio_out.weight", DType::F32, vec![32, hidden]),
        ("final_layer.audio_out.bias", DType::F32, vec![32]),
    ];
    for (name, dtype, shape) in top {
        tensors.push((format!("weight.{name}"), dtype, shape));
    }
    // 每层共有的 8 个矩阵/Norm（refiner 同构层只含这些）。
    let block: [(&str, DType, Vec<usize>); 8] = [
        ("attn.qkv_proj.weight", DType::BF16, vec![3 * inner, hidden]),
        ("attn.q_norm.weight", DType::F32, vec![head_dim]),
        ("attn.k_norm.weight", DType::BF16, vec![head_dim]),
        ("attn.out_proj.weight", DType::F16, vec![hidden, inner]),
        ("mlp.fc1.weight", DType::F32, vec![2 * ffn, hidden]),
        ("mlp.fc2.weight", DType::BF16, vec![hidden, ffn]),
        ("norm1.weight", DType::F32, vec![hidden]),
        ("norm2.weight", DType::BF16, vec![hidden]),
    ];
    // 主干层另有 AdaLN 投影（refiner 无调制，不含该键）。
    let adaln: [(&str, DType, Vec<usize>); 2] = [
        (
            "adaln_proj.linear.weight",
            DType::F16,
            vec![3 * 6 * hidden, rank],
        ),
        ("adaln_proj.linear.bias", DType::F16, vec![3 * 6 * hidden]),
    ];
    for layer in 0..layers {
        for (name, dtype, shape) in &block {
            tensors.push((
                format!("weight.blocks.{layer}.{name}"),
                *dtype,
                shape.clone(),
            ));
        }
        for (name, dtype, shape) in &adaln {
            tensors.push((
                format!("weight.blocks.{layer}.{name}"),
                *dtype,
                shape.clone(),
            ));
        }
    }
    for (name, dtype, shape) in &block {
        tensors.push((
            format!("weight.token_refiner.blocks.0.{name}"),
            *dtype,
            shape.clone(),
        ));
    }
    tensors
}

/// 写稀疏文件：8 字节小端头长 + JSON + 未分配零数据区。
/// 真实规格数据区约 39 GB 不落盘，只靠头部构建 plan。
fn write_sparse_file(dir: &Path, file: &str, tensors: &[(String, DType, Vec<usize>)]) -> PathBuf {
    let mut entries = String::new();
    let mut offset = 0usize;
    for (name, dtype, shape) in tensors {
        let bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
        let dims = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let dtype_name = match *dtype {
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::F32 => "F32",
            other => panic!("真实规格表只用 F16/BF16/F32: {other:?}"),
        };
        if !entries.is_empty() {
            entries.push(',');
        }
        entries.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype_name}\",\"shape\":[{dims}],\"data_offsets\":[{offset},{}]}}",
            offset + bytes
        ));
        offset += bytes;
    }
    let header = format!("{{{entries}}}");
    let path = dir.join(file);
    let mut head = (header.len() as u64).to_le_bytes().to_vec();
    head.extend_from_slice(header.as_bytes());
    std::fs::write(&path, &head).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(head.len() as u64 + offset as u64)
        .unwrap();
    path
}

/// 真实规格：稀疏文件 + 索引 + 规格 + 四卡分片方案（数据区不落盘）。
/// `layers` 为表中的主干层数：张量几何与 50 层相同（每层形状一致），
/// 但数据区小得多——读区间的稀疏加载测试传小层数（debug 下 50 层
/// 实读约 14 GB，耗时过长；区间逻辑与层数无关，2 层已覆盖多段/多
/// 分片路径）。字节账目类测试仍用 50 层固定值（不读数据区）。
fn build_real_plan(base: &Path, layers: usize) -> (PathBuf, Index, ModelSpec, ShardPlan) {
    let path = write_sparse_file(
        &base,
        "real_spec.safetensors",
        &real_spec_table_layers(layers),
    );
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    let plan = ShardPlan::build(&index, &spec).unwrap();
    (path, index, spec, plan)
}

#[test]
fn rank_device_bytes_accounts_small_plan() {
    let base = dir("load_rank_bytes_small");
    let (_path, index, _spec, plan, _tensors) = build_plan(&base);
    let bytes = rank_device_bytes(&plan);
    assert_eq!(bytes.len(), plan.shards.len(), "每分片一条账目");
    for ((key, size), shard) in bytes.iter().zip(&plan.shards) {
        assert_eq!(key, &shard.key, "顺序与 plan.shards 一致");
        assert_eq!(
            *size, shard.per_rank_bytes,
            "{key} 字节数与 shard.rs 固定值一致"
        );
        assert_eq!(*size % 16, 0, "{key} 16B 对齐");
    }
    assert_eq!(
        bytes.iter().map(|(_, size)| *size).sum::<usize>(),
        plan.per_rank_weight_bytes,
        "总字节 == 每卡规划值（对称分片，四卡相同）"
    );
    // 主机侧 load_all 与设备账目同源：每 key 字节逐一致。
    let mut loader = Loader::new(&index, &plan).unwrap();
    for rank_weights in loader.load_all(&plan).unwrap() {
        for (key, size) in &bytes {
            assert_eq!(
                rank_weights.buffer_bytes(key),
                Some(*size),
                "{key} 主机/设备账目一致"
            );
        }
    }
}

#[test]
fn rank_device_bytes_accounts_real_spec_plan() {
    let base = dir("load_rank_bytes_real");
    let (path, _index, spec, plan) = build_real_plan(&base, 50);
    // 真实规格维度表（TP4 规则）。
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (5376, 7168, 56, 128, 14336)
    );
    assert_eq!((spec.layers, spec.refiner_layers), (50, 1));
    assert!(
        spec.unclassified.is_empty(),
        "真实规格表不应有未分类键: {:?}",
        spec.unclassified
    );
    // 关键张量每卡形状。
    let shape = |key: &str| plan.get(key).unwrap().per_rank_shape.clone();
    assert_eq!(
        shape("weight.blocks.0.attn.qkv_proj.weight"),
        vec![5376, 5376]
    );
    assert_eq!(
        shape("weight.blocks.0.attn.out_proj.weight"),
        vec![5376, 1792]
    );
    assert_eq!(shape("weight.blocks.0.mlp.fc1.weight"), vec![7168, 5376]);
    assert_eq!(shape("weight.blocks.0.mlp.fc2.weight"), vec![5376, 3584]);
    // 主干每卡字节 = 50(4·5376·7168 + 3·5376·14336)·2/4（TP4 规则 公式）。
    assert_eq!(plan.per_rank_main_bytes, 9_633_792_000);

    let bytes = rank_device_bytes(&plan);
    assert_eq!(bytes.len(), plan.shards.len());
    for ((key, size), shard) in bytes.iter().zip(&plan.shards) {
        assert_eq!(key, &shard.key, "顺序与 plan.shards 一致");
        assert_eq!(*size, shard.per_rank_bytes, "{key}");
        assert_eq!(*size % 16, 0, "{key}");
    }
    assert_eq!(
        bytes.iter().map(|(_, size)| *size).sum::<usize>(),
        plan.per_rank_weight_bytes,
        "总字节 == 每卡规划值"
    );
    // 稀疏文件：逻辑大小覆盖数据区（混合精度下约 55 GB），但只有头部落盘。
    let file_size = std::fs::metadata(&path).unwrap().len();
    assert!(
        file_size > 39_000_000_000,
        "逻辑文件大小应覆盖数据区，实际 {file_size} 字节"
    );
    // 磁盘占用用块数核对（unix：st_blocks×512），稀疏文件只占头部大小。
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let used = std::fs::metadata(&path).unwrap().blocks() * 512;
        assert!(
            used < (1 << 20),
            "稀疏文件不应物化数据区，磁盘占用 {used} 字节"
        );
    }
}

// ---------------------------------------------------------------------------
// 量化张量装载（quant.rs 管线）。
//
// I8 权重 + F32 weight_scale + U8 comfy_quant 描述（catalog 命名约定）：
// convrot=false 走 scale 反量化逐位对照独立 f64 参考；convrot=true /
// INT4 描述 / 描述缺失 → 明确拒绝（错误带张量与格式）。量化辅助张量
// 不占每卡常驻账目（空缓冲）。
// ---------------------------------------------------------------------------

const QKV: &str = "weight.blocks.0.attn.qkv_proj.weight";
const DESC_SCALE: &str = r#"{"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256}"#;
const DESC_CONVROT: &str = r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
const DESC_W4A4: &str = r#"{"format":"convrot_w4a4","convrot":true,"convrot_groupsize":256}"#;

/// 独立参考：f64 → FP16 位模式（RNE，IEEE binary16），与 tests/quant.rs
/// 同一实现；不经过被测模块的 f32_to_f16_bits。
fn ref_f16_bits(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = (((bits >> 63) & 1) as u16) << 15;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mut m = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return if m != 0 {
            sign | 0x7C00 | 0x0200
        } else {
            sign | 0x7C00
        };
    }
    if exp == 0 && m == 0 {
        return sign;
    }
    let mut e = exp - 1023;
    if exp == 0 {
        while m & 0x0010_0000_0000_0000 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x000F_FFFF_FFFF_FFFF;
    }
    if e < -35 {
        return sign;
    }
    let target_exp = e + 15;
    if target_exp <= 0 {
        let num = (1u64 << 52) + m;
        let shift = (28 - e) as u32;
        let half = 1u64 << (shift - 1);
        let mut r = num >> shift;
        let rem = num & ((1u64 << shift) - 1);
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        if r > 1023 {
            return sign | (1u16 << 10);
        }
        return sign | (r as u16);
    }
    let keep = (m >> 42) as u16;
    let rest = m & 0x0000_03FF_FFFF_FFFF;
    let half = 1u64 << 41;
    let mut sig = keep;
    if rest > half || (rest == half && (sig & 1) == 1) {
        sig += 1;
        if sig == 0x400 {
            let target_exp = target_exp + 1;
            if target_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((target_exp as u16) << 10);
        }
    }
    sign | ((target_exp as u16) << 10) | sig
}

/// 量化版张量表（hidden 256 专用）：blocks.0 的 qkv 为 I8 [768,256]，
/// 伴随 F32 scale [768,1] 与 U8 comfy_quant；refiner 的 qkv 保持 BF16，
/// 混合两条装载路径。hidden 取 256 是因为登记组宽 256 要求列数 ≥256
/// 且可被 256 整除（小规格 hidden 64 无法装载真实组宽）。
/// 维度：4 头 × 64（inner 256）、FFN 512、主干 1 层、refiner 1 层、
/// 旋转频率 2（前缀 12）、adaln 表 16×4。
fn tp4_quant_tensors(desc: &str) -> Vec<Tensor> {
    let hidden = 256;
    let head_dim = 64;
    let inner = 4 * head_dim;
    let ffn = 512;
    let mut tensors: Vec<Tensor> = Vec::new();
    let top: [(&str, DType, Vec<usize>); 16] = [
        ("video_patch_proj.weight", DType::F32, vec![hidden, 16]),
        ("video_patch_proj.bias", DType::F32, vec![hidden]),
        ("audio_patch_proj.weight", DType::F32, vec![hidden, 8]),
        ("audio_patch_proj.bias", DType::F32, vec![hidden]),
        ("condition_proj.weight", DType::F32, vec![hidden, 16]),
        ("condition_proj.bias", DType::F32, vec![hidden]),
        ("adaln_t_table", DType::F16, vec![16, 4]),
        ("rope.inv_freq", DType::F32, vec![2]),
        ("token_refiner.final_norm.weight", DType::F32, vec![hidden]),
        ("final_layer.norm.weight", DType::F32, vec![hidden]),
        (
            "final_layer.adaln_proj.linear.weight",
            DType::F16,
            vec![2 * hidden, 4],
        ),
        (
            "final_layer.adaln_proj.linear.bias",
            DType::F16,
            vec![2 * hidden],
        ),
        ("final_layer.video_out.weight", DType::F32, vec![16, hidden]),
        ("final_layer.video_out.bias", DType::F32, vec![16]),
        ("final_layer.audio_out.weight", DType::F32, vec![8, hidden]),
        ("final_layer.audio_out.bias", DType::F32, vec![8]),
    ];
    for (name, dtype, shape) in top {
        tensors.push((format!("weight.{name}"), dtype, shape));
    }
    let block_common: [(&str, DType, Vec<usize>); 8] = [
        ("attn.qkv_proj.weight", DType::BF16, vec![3 * inner, hidden]),
        ("attn.q_norm.weight", DType::F32, vec![head_dim]),
        ("attn.k_norm.weight", DType::BF16, vec![head_dim]),
        ("attn.out_proj.weight", DType::F16, vec![hidden, hidden]),
        ("mlp.fc1.weight", DType::F32, vec![2 * ffn, hidden]),
        ("mlp.fc2.weight", DType::BF16, vec![hidden, ffn]),
        ("norm1.weight", DType::F32, vec![hidden]),
        ("norm2.weight", DType::BF16, vec![hidden]),
    ];
    for (name, dtype, shape) in &block_common {
        let dtype = if *name == "attn.qkv_proj.weight" {
            DType::I8
        } else {
            *dtype
        };
        tensors.push((format!("weight.blocks.0.{name}"), dtype, shape.clone()));
    }
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.weight".to_owned(),
        DType::F16,
        vec![3 * 6 * hidden, 4],
    ));
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.bias".to_owned(),
        DType::F16,
        vec![3 * 6 * hidden],
    ));
    for (name, dtype, shape) in &block_common {
        tensors.push((
            format!("weight.token_refiner.blocks.0.{name}"),
            *dtype,
            shape.clone(),
        ));
    }
    // 伴随键按 catalog 命名约定：stem = 权重键去尾部 `.weight`。
    let stem = &QKV[..QKV.len() - ".weight".len()];
    tensors.push((format!("{QKV}_scale"), DType::F32, vec![3 * inner, 1]));
    tensors.push((format!("{stem}.comfy_quant"), DType::U8, vec![desc.len()]));
    tensors
}

/// 写量化文件：I8 权重 LCG 伪随机（-128..126），scale 行 r 取
/// ((r×5+3) mod 23 − 11)×0.0625（|s|≤0.6875，与 q 的乘积在 f32 中精确，
/// 可与 f64 参考逐位对照）；其余张量按 value(row, col) 网格写。
fn write_quant_data(
    base: &Path,
    file: &str,
    tensors: &[Tensor],
    desc: &str,
) -> (PathBuf, Vec<i8>, Vec<f32>) {
    let (header, data_length) = emit_header(tensors);
    let mut data = vec![0u8; data_length];
    let mut q = Vec::new();
    let mut scale = Vec::new();
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut offset = 0usize;
    for (name, dtype, shape) in tensors {
        let elements = shape.iter().product::<usize>();
        let cols = *shape.last().unwrap();
        if name == QKV {
            for _ in 0..elements {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = (((state >> 33) % 255) as i32 - 128) as i8;
                q.push(v);
                data[offset + q.len() - 1] = v as u8;
            }
        } else if name.ends_with("qkv_proj.weight_scale") {
            for row in 0..elements {
                let s = (((row * 5 + 3) % 23) as f32 - 11.0) * 0.0625;
                scale.push(s);
                data[offset + row * 4..offset + row * 4 + 4].copy_from_slice(&s.to_le_bytes());
            }
        } else if name.ends_with("qkv_proj.comfy_quant") {
            data[offset..offset + desc.len()].copy_from_slice(desc.as_bytes());
        } else {
            for element in 0..elements {
                let v = value(element / cols, element % cols);
                match dtype {
                    DType::F32 => {
                        data[offset + element * 4..offset + element * 4 + 4]
                            .copy_from_slice(&v.to_le_bytes());
                    }
                    DType::F16 => {
                        let bits = exact_f16_bits(v);
                        data[offset + element * 2..offset + element * 2 + 2]
                            .copy_from_slice(&bits.to_le_bytes());
                    }
                    _ => {
                        let bits = v.to_bits();
                        assert_eq!(bits & 0xFFFF, 0, "{name} 的 {v} 不可被 BF16 精确表示");
                        let half = (bits >> 16) as u16;
                        data[offset + element * 2..offset + element * 2 + 2]
                            .copy_from_slice(&half.to_le_bytes());
                    }
                }
            }
        }
        offset += elements * dtype.size_in_bytes();
    }
    let path = base.join(file);
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&data);
    std::fs::write(&path, bytes).unwrap();
    (path, q, scale)
}

fn write_quant_file(base: &Path, file: &str, desc: &str) -> (PathBuf, Vec<i8>, Vec<f32>) {
    write_quant_data(base, file, &tp4_quant_tensors(desc), desc)
}

#[test]
fn load_all_quant_scale_depacks_bitexact() {
    let base = dir("load_quant_scale");
    let (path, q, scale) = write_quant_file(&base, "quant.safetensors", DESC_SCALE);
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (256, 256, 4, 64, 512)
    );
    assert_eq!((spec.layers, spec.refiner_layers), (1, 1));
    let plan = ShardPlan::build(&index, &spec).unwrap();

    // 角色与账目：scale/描述进独立 quant_aux，不占常驻权重。
    let desc_shard = plan
        .get("weight.blocks.0.attn.qkv_proj.comfy_quant")
        .unwrap();
    let scale_shard = plan
        .get("weight.blocks.0.attn.qkv_proj.weight_scale")
        .unwrap();
    assert_eq!(desc_shard.role, TensorRole::QuantDescription);
    assert_eq!(scale_shard.role, TensorRole::QuantScale);
    assert_eq!(plan.get(QKV).unwrap().role, TensorRole::Weight);
    let align16 = |b: usize| (b + 15) & !15;
    assert_eq!(
        plan.per_rank_quant_aux_bytes,
        align16(768 * 2) + align16(DESC_SCALE.len() * 2),
        "辅助张量按 FP16 字节单列"
    );
    assert_eq!(
        plan.per_rank_weight_bytes,
        plan.shards
            .iter()
            .filter(|shard| shard.role == TensorRole::Weight)
            .map(|shard| shard.per_rank_bytes)
            .sum::<usize>(),
        "常驻账目只含 Weight 角色"
    );

    let mut loader = Loader::new(&index, &plan).unwrap();
    let weights = loader.load_all(&plan).unwrap();
    assert_eq!(weights.len(), RANKS);
    // 每 rank 每权重每 op 一次区间读 + qkv 量化的描述/scale 各全读
    // 一次（辅助分片不单独占读；旧行为“整张量一次读四卡共享”已改为
    // 逐 rank 源区间，量化权重只读本 rank 的 i8 段）。
    let per_rank = plan
        .shards
        .iter()
        .map(|shard| {
            if shard.role != TensorRole::Weight {
                return 0;
            }
            let quantized = index.get(&shard.key).unwrap().dtype == DType::I8;
            shard.ops[0].len() + if quantized { 2 } else { 0 }
        })
        .sum::<usize>();
    assert_eq!(
        loader.reads(),
        RANKS * per_rank,
        "每 rank：逐 op 区间读 + 量化 2 次伴随读"
    );
    assert_eq!(loader.staging_expansions(), 0, "暂存缓冲容量应覆盖 I8 源");

    for (rank, weights) in weights.iter().enumerate() {
        assert_eq!(
            weights.total_bytes(),
            plan.per_rank_weight_bytes,
            "rank {rank} 字节账目（辅助为空缓冲）"
        );
        assert!(
            weights
                .buffer("weight.blocks.0.attn.qkv_proj.comfy_quant")
                .unwrap()
                .is_empty(),
            "描述不分配每卡缓冲"
        );
        assert!(
            weights
                .buffer("weight.blocks.0.attn.qkv_proj.weight_scale")
                .unwrap()
                .is_empty(),
            "scale 不分配每卡缓冲"
        );
        // qkv 每卡 [192,256]：卡行 = 段×64 + rank×64 + 偏移，全局行 =
        // 段×256 + rank×64 + 偏移；w = q·s，对照独立 f64 参考逐位一致。
        let qkv = weights.buffer(QKV).unwrap();
        assert_eq!(qkv.len(), 192 * 256);
        for row in 0..192 {
            for col in 0..256 {
                let (seg, off) = (row / 64, row % 64);
                let grow = seg * 256 + rank * 64 + off;
                let expect = ref_f16_bits(q[grow * 256 + col] as f64 * scale[grow] as f64);
                assert_eq!(
                    qkv[row * 256 + col],
                    expect,
                    "rank {rank} 行 {row} 列 {col}（q={} s={}）",
                    q[grow * 256 + col],
                    scale[grow]
                );
            }
        }
        // refiner 的 qkv 仍走 BF16 直读路径（混合文件）。
        let refiner_qkv = weights
            .buffer("weight.token_refiner.blocks.0.attn.qkv_proj.weight")
            .unwrap();
        for row in 0..192 {
            for col in 0..256 {
                let (seg, off) = (row / 64, row % 64);
                let grow = seg * 256 + rank * 64 + off;
                assert_eq!(
                    refiner_qkv[row * 256 + col],
                    exact_f16_bits(value(grow, col)),
                    "rank {rank} refiner qkv 行 {row} 列 {col}"
                );
            }
        }
    }
}

#[test]
fn load_all_convrot_int8_real_restore_and_read_accounting() {
    let base = dir("load_quant_convrot");
    let (path, q, scale) = write_quant_file(&base, "quant.safetensors", DESC_CONVROT);
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    spec.check_sample().unwrap();
    let plan = ShardPlan::build(&index, &spec).unwrap();
    let mut loader = Loader::new(&index, &plan).unwrap();
    let weights = loader.load_all(&plan).unwrap();
    assert_eq!(weights.len(), RANKS);
    // 读账目与非 convrot 量化同构：每 rank 每权重每 op 一次组对齐区间读
    //（256 = 组宽，整行段合并为一次连续读）+ 描述/scale 各全读一次。
    let per_rank = plan
        .shards
        .iter()
        .map(|shard| {
            if shard.role != TensorRole::Weight {
                return 0;
            }
            let quantized = index.get(&shard.key).unwrap().dtype == DType::I8;
            shard.ops[0].len() + if quantized { 2 } else { 0 }
        })
        .sum::<usize>();
    assert_eq!(
        loader.reads(),
        RANKS * per_rank,
        "每 rank：逐 op 组对齐读 + 量化 2 次伴随读"
    );

    // 源存旋转后的量化值；装载还原 256 组 Hadamard：
    // W[row, col] = s[row]·(H·Q[row])[col]。独立闭式矩阵参考：
    // H[i, j] = (−1)^{c3(i⊕j)}/16，c3(n) = #{s∈0..4: ⌊n/2^s⌋ mod 4 = 3}。
    let h: Vec<i8> = (0..256)
        .flat_map(|i| {
            (0..256).map(move |j| {
                let bits = i ^ j;
                let negatives = (0..4)
                    .filter(|shift| (bits >> (2 * shift)) & 3 == 3)
                    .count();
                if negatives % 2 == 0 { 1 } else { -1 }
            })
        })
        .collect();
    for (rank, weights) in weights.iter().enumerate() {
        let qkv = weights.buffer(QKV).unwrap();
        assert_eq!(qkv.len(), 192 * 256);
        for row in 0..192 {
            for col in 0..256 {
                let (seg, off) = (row / 64, row % 64);
                let grow = seg * 256 + rank * 64 + off;
                let rotated: f64 = (0..256)
                    .map(|j| h[col * 256 + j] as f64 * q[grow * 256 + j] as f64)
                    .sum::<f64>()
                    / 16.0;
                let expect = ref_f16_bits(rotated * scale[grow] as f64);
                assert_eq!(
                    qkv[row * 256 + col],
                    expect,
                    "rank {rank} 行 {row} 列 {col}"
                );
            }
        }
    }
}

#[test]
fn load_all_rejects_int4_description_with_i8_container() {
    let base = dir("load_quant_w4a4");
    let (path, _q, _scale) = write_quant_file(&base, "quant.safetensors", DESC_W4A4);
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    let plan = ShardPlan::build(&index, &spec).unwrap();
    let mut loader = Loader::new(&index, &plan).unwrap();
    let error = loader.load_all(&plan).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some(QKV));
    assert!(
        error.detail().contains("convrot_w4a4"),
        "错误应指明 INT4 描述与 I8 容器不匹配: {}",
        error.detail()
    );
}

#[test]
fn loader_rejects_missing_comfy_quant_description() {
    let base = dir("load_quant_nodsc");
    let tensors = without(
        tp4_quant_tensors(DESC_SCALE),
        "weight.blocks.0.attn.qkv_proj.comfy_quant",
    );
    let (path, _q, _scale) = write_quant_data(&base, "quant.safetensors", &tensors, "");
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    assert!(spec.check_sample().is_err());
    let plan = ShardPlan::build(&index, &spec).unwrap();
    let error = match Loader::new(&index, &plan) {
        Err(error) => error,
        Ok(_) => panic!("comfy_quant 描述缺失，构造应报错"),
    };
    assert_eq!(error.kind(), Kind::MissingKey);
    assert_eq!(
        error.key(),
        Some("weight.blocks.0.attn.qkv_proj.comfy_quant")
    );
    assert!(error.path().is_some());
}

/// 独立计算分片 `shard` 在 rank `rank` 上应读的文件字节区间
/// （由 plan ops + 索引推导，不经过 Loader 的统计路径）：
/// 非融合 Weight → 每 op 源区间；量化辅助（desc/scale）→ 整段；
/// Fused 融合键 → 空（part 行 run 区间在测试中单独断言）。
fn expected_rank_intervals(index: &Index, shard: &TensorShard, rank: usize) -> Vec<Range<usize>> {
    match shard.role {
        TensorRole::Weight if shard.fuse_from.is_empty() => {
            let info = index.get(&shard.key).unwrap();
            let size = info.dtype.size_in_bytes();
            let base = index.data_offset() + info.data_range.start;
            shard.ops[rank]
                .iter()
                .filter(|op| !op.src.is_empty())
                .map(|op| base + op.src.start * size..base + op.src.end * size)
                .collect()
        }
        TensorRole::QuantDescription | TensorRole::QuantScale => {
            let info = index.get(&shard.key).unwrap();
            let at = index.data_offset() + info.data_range.start;
            vec![at..at + info.byte_count()]
        }
        _ => Vec::new(),
    }
}

/// 合并一组字节区间（排序、合并相邻/重叠），返回覆盖段。
fn merge_ranges(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.sort_by_key(|range| range.start);
    let mut out: Vec<Range<usize>> = Vec::new();
    for range in ranges {
        if let Some(last) = out.last_mut() {
            if last.end >= range.start {
                last.end = last.end.max(range.end);
                continue;
            }
        }
        out.push(range);
    }
    out
}

/// 断言区间列表按源偏移升序且不重叠。
fn assert_disjoint_ascending(ranges: &[Range<usize>], what: &str) {
    for pair in ranges.windows(2) {
        assert!(
            pair[0].end <= pair[1].start,
            "{what}: 区间重叠或降序 {pair:?}"
        );
    }
}

/// 逐 rank 只读本 rank 的 op 源区间——逐张量区间固定值、四卡并集
/// 恰好覆盖张量目标段、读字节账目、默认顺序批组与 rank 越界负例。
#[test]
fn load_rank_reads_only_rank_target_intervals() {
    let base = dir("load_rank_intervals");
    let (_path, index, _spec, plan, _tensors) = build_plan(&base);
    let all = Loader::new(&index, &plan).unwrap().load_all(&plan).unwrap();

    for rank in 0..RANKS {
        let mut loader = Loader::new(&index, &plan).unwrap();
        let weights = loader.load_rank(&plan, rank).unwrap();
        assert_eq!(weights.total_bytes(), plan.per_rank_weight_bytes);
        // 输出与 load_all 对应 rank 逐位一致（逐 rank 装载 ≡ 四卡装载）。
        for (key, buffer) in weights.buffers.iter() {
            assert_eq!(buffer, all[rank].buffer(key).unwrap(), "{key} rank {rank}");
        }
        // 逐张量读区间 == 该 rank ops 源区间。
        let mut expect_bytes = 0usize;
        for shard in &plan.shards {
            let expect = expected_rank_intervals(&index, shard, rank);
            let got = loader.rank_tensor_intervals(rank, &shard.key).unwrap();
            assert_eq!(got, expect, "{rank}: {}", shard.key);
            assert_disjoint_ascending(&got, &shard.key);
            expect_bytes += expect.iter().map(|range| range.len()).sum::<usize>();
        }
        // 读字节账目 = 各区间之和；读次数 = 区间数。
        let intervals = loader.rank_read_intervals(rank);
        assert_eq!(loader.rank_bytes_read(rank), expect_bytes);
        assert_eq!(loader.rank_read_count(rank), intervals.len());
        // 默认策略顺序单流：每区间一个批组（长度 1、顺序覆盖全部）。
        let batches = loader.rank_read_batches(rank);
        assert_eq!(batches.len(), intervals.len());
        let mut next = 0usize;
        for batch in &batches {
            assert_eq!(batch.len(), 1);
            assert_eq!(batch.start, next);
            next = batch.end;
        }
        // 实际读字节远小于完整数据区（只读目标段，未展开完整 checkpoint）。
        assert!(
            loader.rank_bytes_read(rank) < index.data_length(),
            "rank {rank} 应只读目标段"
        );
    }

    // 四卡并集 == 张量完整字节范围（目标段）。
    for shard in &plan.shards {
        if shard.role != TensorRole::Weight || !shard.fuse_from.is_empty() {
            continue;
        }
        let info = index.get(&shard.key).unwrap();
        let at = index.data_offset() + info.data_range.start;
        let mut union = Vec::new();
        for rank in 0..RANKS {
            union.extend(expected_rank_intervals(&index, shard, rank));
        }
        assert_eq!(
            merge_ranges(union),
            vec![at..at + info.byte_count()],
            "四卡并集应恰好覆盖 {} 目标段",
            shard.key
        );
    }

    // rank 越界报 Spec（带本次申请 rank）。
    let mut loader = Loader::new(&index, &plan).unwrap();
    let error = loader.load_rank(&plan, RANKS).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert_eq!(error.rank(), Some(RANKS));
}

/// 真实规格（TP4 规则 维度、50 主干层）稀疏大文件——数据区约 39 GB
/// 不落盘（零填充），rank 0 只读其目标段：逐张量区间固定值、读字节账目
/// 四卡并集 == 张量目标段。验证“限制并发读与页驻留”的主机侧契约：
/// 读区间不重叠、顺序读、单文件句柄（Loader 内唯一 File）。
#[test]
fn load_rank_real_spec_sparse_reads_target_union() {
    let base = dir("load_rank_real_spec");
    let (_path, index, _spec, plan) = build_real_plan(&base, 2);
    assert_eq!(plan.shards.len(), 44, "16 顶层 + 2×10 主干 + 8 refiner");

    let mut loader = Loader::new(&index, &plan).unwrap();
    let weights = loader.load_rank(&plan, 0).unwrap();
    assert_eq!(weights.total_bytes(), plan.per_rank_weight_bytes);

    // 逐张量区间固定值 + 张量内升序不重叠 + 读字节账目。
    let mut expect_total = 0usize;
    for shard in &plan.shards {
        let expect = expected_rank_intervals(&index, shard, 0);
        let got = loader.rank_tensor_intervals(0, &shard.key).unwrap();
        assert_eq!(got, expect, "{} rank 0 区间", shard.key);
        assert_disjoint_ascending(&got, &shard.key);
        expect_total += expect.iter().map(|range| range.len()).sum::<usize>();
    }
    assert_eq!(loader.rank_bytes_read(0), expect_total, "rank 0 读字节账目");
    // 只读目标段：远小于完整数据区（稀疏文件零填充，未展开完整 checkpoint）。
    assert!(
        expect_total < index.data_length() / 3,
        "rank 0 目标段 {} 字节应远小于数据区 {} 字节",
        expect_total,
        index.data_length()
    );

    // 四卡并集 == 张量目标段（由 plan ops 计算，无需再读文件）。
    for shard in &plan.shards {
        if shard.role != TensorRole::Weight {
            continue;
        }
        let info = index.get(&shard.key).unwrap();
        let at = index.data_offset() + info.data_range.start;
        let mut union = Vec::new();
        for rank in 0..RANKS {
            union.extend(expected_rank_intervals(&index, shard, rank));
        }
        assert_eq!(
            merge_ranges(union),
            vec![at..at + info.byte_count()],
            "四卡并集应恰好覆盖 {} 目标段",
            shard.key
        );
    }
}

/// 读策略（并发上限 1..=4、页驻留提示）与批组计划层表达。
#[test]
fn read_policy_bounds_and_batch_groups() {
    for bad in [0usize, 5] {
        let error = ReadPolicy::new(bad, PageCacheHint::Sequential).unwrap_err();
        assert_eq!(error.kind(), Kind::Spec, "并发上限 {bad} 应报 Spec");
    }
    for max in 1..=4usize {
        let policy = ReadPolicy::new(max, PageCacheHint::Normal).unwrap();
        assert_eq!(policy.max_parallel, max);
        assert_eq!(policy.page_cache_hint, PageCacheHint::Normal);
    }
    let default = ReadPolicy::default_policy();
    assert_eq!(default.max_parallel, 1);
    assert_eq!(default.page_cache_hint, PageCacheHint::Sequential);

    // 批组：max_parallel=2 → 每组 ≤ 2 区间、顺序不交叠、恰好覆盖全部。
    let base = dir("load_policy_batches");
    let (_path, index, _spec, plan, _tensors) = build_plan(&base);
    let policy = ReadPolicy::new(2, PageCacheHint::Sequential).unwrap();
    let mut loader = Loader::with_policy(&index, &plan, policy).unwrap();
    assert_eq!(loader.policy().max_parallel, 2);
    loader.load_rank(&plan, 0).unwrap();
    let count = loader.rank_read_count(0);
    assert!(count >= RANKS, "小 plan 每 rank 有大量 op");
    let batches = loader.rank_read_batches(0);
    let mut next = 0usize;
    for batch in &batches {
        assert!(batch.len() <= 2, "批组长 {} 超出 max_parallel", batch.len());
        assert_eq!(batch.start, next, "批组应按顺序不交叠覆盖");
        next = batch.end;
    }
    assert_eq!(next, count, "批组应恰好覆盖全部读区间");
}

/// 独立键张量表：blocks.0 的 qkv/fc1 拆成 q/k/v/gate/up（F32）
/// refiner 保留融合键。独立键的值按全局行号放置（Q|K|V 各 64 行、
/// gate|up 各 128 行），与融合布局逐行对应。
fn independent_key_tensors() -> Vec<Tensor> {
    let mut tensors: Vec<Tensor> = tp4_mixed_tensors()
        .into_iter()
        .filter(|(key, _, _)| {
            key != "weight.blocks.0.attn.qkv_proj.weight" && key != "weight.blocks.0.mlp.fc1.weight"
        })
        .collect();
    for (name, shape) in [
        ("weight.blocks.0.attn.q_proj.weight", vec![64, 64]),
        ("weight.blocks.0.attn.k_proj.weight", vec![64, 64]),
        ("weight.blocks.0.attn.v_proj.weight", vec![64, 64]),
        ("weight.blocks.0.mlp.gate_proj.weight", vec![128, 64]),
        ("weight.blocks.0.mlp.up_proj.weight", vec![128, 64]),
    ] {
        tensors.push((name.to_owned(), DType::F32, shape));
    }
    tensors
}

/// 独立键的全局行偏移（融合布局 Q|K|V / gate|up 段起点）。
fn independent_row_offset(key: &str) -> Option<usize> {
    match key {
        "weight.blocks.0.attn.q_proj.weight" => Some(0),
        "weight.blocks.0.attn.k_proj.weight" => Some(64),
        "weight.blocks.0.attn.v_proj.weight" => Some(128),
        "weight.blocks.0.mlp.gate_proj.weight" => Some(0),
        "weight.blocks.0.mlp.up_proj.weight" => Some(128),
        _ => None,
    }
}

/// 写独立键文件（混合精度；独立键 F32，值按全局行号放置）。
fn write_independent_file(base: &Path, tensors: &[Tensor]) -> PathBuf {
    let (header, data_length) = emit_header(tensors);
    let mut data = vec![0u8; data_length];
    let mut at = 0usize;
    for (name, dtype, shape) in tensors {
        let elements = shape.iter().product::<usize>();
        let cols = *shape.last().unwrap();
        let offset = independent_row_offset(name).unwrap_or(0);
        for element in 0..elements {
            let v = value(offset + element / cols, element % cols);
            match *dtype {
                DType::F32 => {
                    data[at + element * 4..at + element * 4 + 4].copy_from_slice(&v.to_le_bytes())
                }
                DType::F16 => {
                    let bits = exact_f16_bits(v);
                    data[at + element * 2..at + element * 2 + 2]
                        .copy_from_slice(&bits.to_le_bytes());
                }
                DType::BF16 => {
                    let bits = v.to_bits();
                    assert_eq!(bits & 0xFFFF, 0, "{name} 的 {v} 不可被 BF16 表示");
                    let half = (bits >> 16) as u16;
                    data[at + element * 2..at + element * 2 + 2]
                        .copy_from_slice(&half.to_le_bytes());
                }
                other => panic!("{name}: {other:?}"),
            }
        }
        at += elements * dtype.size_in_bytes();
    }
    write_long(base, "indep.safetensors", &header, &data)
}

/// 融合只读本 rank ops 覆盖的行段——qkv 每 part 只读 16 行
/// （rank 0）/32..48 行（rank 2）、fc1 每 part 只读 32 行，读区间固定值；
/// 散布输出与融合布局逐位一致。
#[test]
fn load_rank_fused_reads_only_needed_row_runs() {
    let base = dir("load_rank_fused");
    // 规格从融合表构建（blocks.0 qkv 键须存在）；plan/分片来自独立键
    // 索引 → fuse_from 非空，装载走逐 part 行段读。
    let fused_tensors = tp4_mixed_tensors();
    let fused_path = write_mixed_file(&base, &fused_tensors, value);
    let fused_index = Index::open(&fused_path).unwrap();
    let spec = ModelSpec::from_header(&fused_index).unwrap();
    let indep_tensors = independent_key_tensors();
    let path = write_independent_file(&base, &indep_tensors);
    let index = Index::open(&path).unwrap();
    let plan = ShardPlan::build(&index, &spec).unwrap();
    let qkv_key = "weight.blocks.0.attn.qkv_proj.weight";
    let fc1_key = "weight.blocks.0.mlp.fc1.weight";
    assert_eq!(plan.get(qkv_key).unwrap().fuse_from.len(), 3);
    assert_eq!(plan.get(fc1_key).unwrap().fuse_from.len(), 2);

    let at = |info: &TensorInfo| index.data_offset() + info.data_range.start;
    let q_part = index.get("weight.blocks.0.attn.q_proj.weight").unwrap();
    let k_part = index.get("weight.blocks.0.attn.k_proj.weight").unwrap();
    let v_part = index.get("weight.blocks.0.attn.v_proj.weight").unwrap();
    let gate_part = index.get("weight.blocks.0.mlp.gate_proj.weight").unwrap();
    let up_part = index.get("weight.blocks.0.mlp.up_proj.weight").unwrap();

    let mut loader = Loader::new(&index, &plan).unwrap();
    let weights = loader.load_rank(&plan, 0).unwrap();

    // qkv：rank 0 只读三个 part 各前 16 行（16×64×4B = 4096B/段）。
    let run_bytes = 16 * 64 * 4;
    let got = loader.rank_tensor_intervals(0, qkv_key).unwrap();
    assert_eq!(
        got,
        vec![
            at(q_part)..at(q_part) + run_bytes,
            at(k_part)..at(k_part) + run_bytes,
            at(v_part)..at(v_part) + run_bytes,
        ],
        "qkv rank 0 只读三个 part 的行 run"
    );
    // 融合张量 192×64×4 = 49152B，rank 0 只读 1/4（禁止展开完整张量）。
    assert_eq!(
        got.iter().map(|range| range.len()).sum::<usize>(),
        49152 / RANKS
    );

    // fc1：rank 0 只读两个 part 各前 32 行（32×64×4B = 8192B/段）。
    let got = loader.rank_tensor_intervals(0, fc1_key).unwrap();
    assert_eq!(
        got,
        vec![
            at(gate_part)..at(gate_part) + 32 * 64 * 4,
            at(up_part)..at(up_part) + 32 * 64 * 4,
        ],
        "fc1 rank 0 只读两个 part 的行 run"
    );

    // rank 2 读三个 part 的行 32..48（段内卡行 = rank×16）。
    let mut loader2 = Loader::new(&index, &plan).unwrap();
    loader2.load_rank(&plan, 2).unwrap();
    let got2 = loader2.rank_tensor_intervals(2, qkv_key).unwrap();
    assert_eq!(
        got2,
        vec![
            at(q_part) + 32 * 64 * 4..at(q_part) + 48 * 64 * 4,
            at(k_part) + 32 * 64 * 4..at(k_part) + 48 * 64 * 4,
            at(v_part) + 32 * 64 * 4..at(v_part) + 48 * 64 * 4,
        ],
        "qkv rank 2 读行 32..48"
    );

    // 散布输出与融合布局逐位一致：rank 行 = 段×卡段行 + 段内偏移，
    // 全局行 = 段×段行 + rank×卡段行 + 段内偏移（rank 0 → rank×…=0）。
    let qkv = weights.buffer(qkv_key).unwrap();
    for row in 0..48 {
        for col in 0..64 {
            let (seg, off) = (row / 16, row % 16);
            let grow = seg * 64 + off;
            assert_eq!(
                qkv[row * 64 + col],
                exact_f16_bits(value(grow, col)),
                "qkv 行 {row} 列 {col}"
            );
        }
    }
    let fc1 = weights.buffer(fc1_key).unwrap();
    for row in 0..64 {
        for col in 0..64 {
            let (seg, off) = (row / 32, row % 32);
            let grow = seg * 128 + off;
            assert_eq!(
                fc1[row * 64 + col],
                exact_f16_bits(value(grow, col)),
                "fc1 行 {row} 列 {col}"
            );
        }
    }
}
