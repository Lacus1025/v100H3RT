//! 量化描述校验、INT8 scale 解包、INT4/ConvRot 拒绝、FP16 分块转换
//! rank 段读取与装载时融合。
//!
//! 真实计算：解包对照独立 f64 参考（double→half RNE）；分块边界用不同
//! 块大小核对同一输出；rank 段用稀疏大文件断言实际读取字节只覆盖目标段；
//! 用带行列编号的矩阵核对独立键 → 融合布局逐位一致。

mod common;
use common::*;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};

use v100h3rt::config::ModelSpec;
use v100h3rt::error::Kind;
use v100h3rt::weights::convrot::{
    CONVROT_GROUP, Container, Int4Layout, hadamard_explicit_256, quantize_row_hadamard,
    restore_int4, restore_int8, rotate_group_256,
};
use v100h3rt::weights::header::{DType, Index};
use v100h3rt::weights::load::{Loader, f32_to_f16_bits};
use v100h3rt::weights::quant::{
    QuantFormat, decode_chunk, decode_int4_convrot, decode_int8, decode_rank_segment,
    dequant_int8_scale, parse_description, unpack_nibbles,
};
use v100h3rt::weights::shard::{CopyOp, ShardPlan};

const NAME: &str = "weight.blocks.0.attn.qkv_proj.comfy_quant";

const DESC_CONVROT: &str = r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
const DESC_SCALE: &str = r#"{"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256}"#;
const DESC_W4A4: &str = r#"{"format":"convrot_w4a4","convrot":true,"convrot_groupsize":256}"#;
const DESC_W6A8: &str = r#"{"format":"w6a8_int8","convrot":true,"convrot_groupsize":256}"#;

/// 值函数：−4.5..4.5、0.25 网格，F32/BF16/FP16 都可精确表示。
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

/// 独立参考：f64 → FP16 位模式（round-to-nearest-even，IEEE binary16）。
/// 不经过被测模块的 f32_to_f16_bits。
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
    // 规范化为 1.m × 2^e（f64 次正规左移出隐含 1）。
    let mut e = exp - 1023;
    if exp == 0 {
        while m & 0x0010_0000_0000_0000 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x000F_FFFF_FFFF_FFFF;
    }
    if e < -35 {
        return sign; // 小于最小次正规的一半，恒舍入为 ±0
    }
    let target_exp = e + 15;
    if target_exp <= 0 {
        // 目标次正规：r = round((2^52 + m) × 2^(e−28))，r 为最小次正整倍数。
        let num = (1u64 << 52) + m;
        let shift = (28 - e) as u32;
        let half = 1u64 << (shift - 1);
        let mut r = num >> shift;
        let rem = num & ((1u64 << shift) - 1);
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        if r > 1023 {
            return sign | (1u16 << 10); // 舍入进位到最小正规 2^-14
        }
        return sign | (r as u16);
    }
    // 目标正规：10 位显式尾数，低 42 位参与 RNE。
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

#[test]
fn reference_f16_matches_pinned_codec() {
    // 交叉验证独立 f64 参考与被固定住的 f32→f16 编解码（含 tie/上溢边界）。
    let grid: Vec<f32> = (0..2048)
        .map(|i| (((i % 37) as f32 - 18.0) * 0.25) * (1.0 + (i % 5) as f32))
        .chain([
            0.0,
            65504.0,
            65520.0, // tie → 偶 → Inf
            65536.0,
            -65504.0,
            1.0 / 3.0,
            2.0f32.powi(-14),
            2.0f32.powi(-15),
            2.0f32.powi(-24),
            2.0f32.powi(-25), // tie → 偶 → 0
        ])
        .collect();
    for x in grid {
        assert_eq!(
            ref_f16_bits(x as f64),
            f32_to_f16_bits(x),
            "x = {x} (0x{:08X})",
            x.to_bits()
        );
    }
}

#[test]
fn description_parses_registered_formats() {
    let convrot = parse_description(NAME, DESC_CONVROT.as_bytes()).unwrap();
    assert_eq!(
        (convrot.format, convrot.convrot, convrot.group_size),
        (QuantFormat::Int8Tensorwise, true, 256)
    );
    assert!(convrot.text.contains("int8_tensorwise"));

    let scale = parse_description(NAME, DESC_SCALE.as_bytes()).unwrap();
    assert_eq!(
        (scale.format, scale.convrot, scale.group_size),
        (QuantFormat::Int8Tensorwise, false, 256)
    );

    let w4a4 = parse_description(NAME, DESC_W4A4.as_bytes()).unwrap();
    assert_eq!(
        (w4a4.format, w4a4.convrot, w4a4.group_size),
        (QuantFormat::ConvrotW4A4, true, 256)
    );

    let w6a8 = parse_description(NAME, DESC_W6A8.as_bytes()).unwrap();
    assert_eq!(w6a8.format, QuantFormat::W6A8Int8);
    assert!(!w6a8.supported(), "w6a8_int8 仅登记，无解包管线");
    assert!(scale.supported());
}

#[test]
fn description_rejects_malformed_inputs() {
    let cases: &[(&str, &[u8])] = &[
        ("非 UTF-8", &[0xFF, 0xFE, 0x01]),
        ("非 JSON", b"not json"),
        ("JSON 但不是对象", b"[1, 2, 3]"),
        ("缺 format", br#"{"convrot":true,"convrot_groupsize":256}"#),
        (
            "convrot 不是布尔",
            br#"{"format":"int8_tensorwise","convrot":"yes","convrot_groupsize":256}"#,
        ),
        (
            "缺 convrot",
            br#"{"format":"int8_tensorwise","convrot_groupsize":256}"#,
        ),
        (
            "groupsize 不是整数",
            br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":2.5}"#,
        ),
        (
            "缺 groupsize",
            br#"{"format":"int8_tensorwise","convrot":true}"#,
        ),
        (
            "未知 format",
            br#"{"format":"mystery","convrot":true,"convrot_groupsize":256}"#,
        ),
    ];
    for (label, bytes) in cases {
        let error = parse_description(NAME, bytes).unwrap_err();
        assert_eq!(error.kind(), Kind::Tensor, "{label}");
        assert_eq!(error.key(), Some(NAME), "{label}");
        assert!(!error.detail().is_empty(), "{label}");
    }
    // groupsize ≠ 256：错误指明实际值。
    let error = parse_description(
        NAME,
        br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":32}"#.as_ref(),
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert!(error.detail().contains("32"), "{}", error.detail());
}

#[test]
fn int8_scale_dequant_matches_f64_reference() {
    let (rows, cols, group) = (3, 512, 256);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let weight: Vec<i8> = (0..rows * cols)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 33) % 255) as i32 - 128) as i8
        })
        .collect();
    // scale 取 k×0.0625（分子 ≤11 位）：与 q 的乘积在 f32 中精确，
    // 单/双舍入无歧义，可与 f64 参考逐位对照。
    let scale_row: Vec<f32> = (0..rows)
        .map(|r| (((r * 5 + 1) % 25) as f32 - 12.0) * 0.0625)
        .collect();
    let groups = cols / group;
    let scale_group: Vec<f32> = (0..rows * groups)
        .map(|g| (((g * 7 + 3) % 23) as f32 - 11.0) * 0.0625)
        .collect();

    for (scale, per) in [(scale_row.clone(), 1usize), (scale_group.clone(), groups)] {
        let decoded = dequant_int8_scale("t.weight", &weight, &scale, rows, cols, group).unwrap();
        assert!(decoded.is_ok(), "scale 布局 per={per}");
        assert_eq!(decoded.data.len(), rows * cols);
        for (i, &bits) in decoded.data.iter().enumerate() {
            let (row, col) = (i / cols, i % cols);
            let s = if per == 1 {
                scale[row]
            } else {
                scale[row * groups + col / group]
            };
            let expect = ref_f16_bits(weight[i] as f64 * s as f64);
            assert_eq!(bits, expect, "元素 {i}，scale 布局 per={per}");
        }
    }
}

#[test]
fn int8_scale_shape_mismatches_rejected() {
    let weight = [1i8; 12];
    // weight 长度与形状不符。
    let error = dequant_int8_scale("t", &weight, &[1.0f32; 3], 3, 5, 5).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some("t"));
    // 列数不能被组宽整除。
    let error = dequant_int8_scale("t", &weight, &[1.0f32; 3], 3, 4, 8).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert!(error.detail().contains("整除"), "{}", error.detail());
    // scale 长度既不等于 rows 也不等于 rows×groups。
    let error = dequant_int8_scale("t", &weight, &[1.0f32; 2], 3, 4, 2).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert!(error.detail().contains("scale"), "{}", error.detail());
}

#[test]
fn int8_scale_non_finite_and_overflow() {
    // scale 非有限：报出行/组位置。
    let error = dequant_int8_scale("t", &[0i8; 4], &[f32::NAN], 1, 4, 4).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert!(
        error.detail().contains("第 0 行第 0 组"),
        "{}",
        error.detail()
    );
    let error = dequant_int8_scale("t", &[0i8; 8], &[0.5, f32::INFINITY], 2, 4, 4).unwrap_err();
    assert!(error.detail().contains("第 1 行"), "{}", error.detail());
    // 有限源上溢：计数返回（127×40000 = 5,080,000 > 65504）。
    let decoded = dequant_int8_scale("t", &[127i8; 4], &[40000.0f32], 1, 4, 4).unwrap();
    assert_eq!(decoded.overflow, 4);
    assert!(!decoded.is_ok());
    assert!(decoded.data.iter().all(|bits| *bits == 0x7C00));
}

#[test]
fn decode_int8_convrot_true_real_restore_and_negatives() {
    // 形状不符先报（cols 非 256 倍数）：Tensor + 键名。
    let description = parse_description(NAME, DESC_CONVROT.as_bytes()).unwrap();
    let error = decode_int8("t.weight", &description, &[1i8; 4], &[1.0], 1, 4).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some("t.weight"));
    assert!(error.detail().contains("组宽"), "{}", error.detail());
    // 描述为 INT4 但张量按 I8 给出：不匹配拒绝。
    let w4a4 = parse_description(NAME, DESC_W4A4.as_bytes()).unwrap();
    let error = decode_int8("t.weight", &w4a4, &[1i8; 256], &[1.0], 1, 256).unwrap_err();
    assert!(
        error.detail().contains("convrot_w4a4"),
        "{}",
        error.detail()
    );
    // w6a8 仅登记：管线未建。
    let w6a8 = parse_description(NAME, DESC_W6A8.as_bytes()).unwrap();
    let error = decode_int8("t.weight", &w6a8, &[1i8; 256], &[1.0], 1, 256).unwrap_err();
    assert!(error.detail().contains("仅登记"), "{}", error.detail());

    // 真实还原：2 行 × 256 列，与 f64 显式矩阵参考对照（逐位）。
    let mut weight = vec![0i8; 2 * 256];
    for (i, slot) in weight.iter_mut().enumerate() {
        *slot = (((i * 37) % 251) as i32 - 125) as i8;
    }
    let scales = [0.0013f32, -0.0047];
    let decoded = decode_int8("t.weight", &description, &weight, &scales, 2, 256).unwrap();
    assert!(decoded.is_ok());
    for row in 0..2 {
        for col in 0..256 {
            let rotated: f64 = (0..256)
                .map(|j| {
                    let bits = col ^ j;
                    let negatives = (0..4)
                        .filter(|shift| (bits >> (2 * shift)) & 3 == 3)
                        .count();
                    weight[row * 256 + j] as f64 * if negatives % 2 == 0 { 1.0 } else { -1.0 }
                })
                .sum::<f64>()
                / 16.0;
            let expected = ref_f16_bits(rotated * scales[row] as f64);
            assert_eq!(
                decoded.data[row * 256 + col],
                expected,
                "row {row} col {col}"
            );
        }
    }
    // 与 convrot 直连入口一致（同一算法链）。
    let direct = restore_int8("t.weight", &weight, &scales, 2, 256, 0).unwrap();
    assert_eq!(decoded.data, direct.data);

    // convrot=false：正常解包（对照组）。
    let scale = parse_description(NAME, DESC_SCALE.as_bytes()).unwrap();
    // 组宽 256：列数必须整除组宽，取 1×256。
    let mut weight = vec![0i8; 256];
    weight[0] = -2;
    weight[1] = 3;
    let decoded = decode_int8("t.weight", &scale, &weight, &[0.25], 1, 256).unwrap();
    assert!(decoded.is_ok());
    assert_eq!(
        &decoded.data[..2],
        &[ref_f16_bits(-0.5), ref_f16_bits(0.75)]
    );
    assert!(decoded.data[2..].iter().all(|bits| *bits == 0x0000));
}

#[test]
fn hadamard_dit_matches_explicit_matrix_bitexact() {
    // 整数输入（i8 范围）下 DIT 与显式矩阵逐位相等（f32 精确）。
    let mut row = vec![0f32; CONVROT_GROUP];
    for (i, slot) in row.iter_mut().enumerate() {
        *slot = ((((i * 73) % 255) as i32) - 127) as f32;
    }
    let explicit = hadamard_explicit_256(&row);
    let mut dit = row.clone();
    rotate_group_256(&mut dit);
    assert_eq!(dit, explicit);
    // 确定性：两次执行结果一致。
    let mut again = row.clone();
    rotate_group_256(&mut again);
    assert_eq!(dit, again);
}

#[test]
fn hadamard_self_inverse_and_orthonormal() {
    // 自逆：H·H·q = q（整数输入下逐位精确）。
    let mut row = vec![0f32; CONVROT_GROUP];
    for (i, slot) in row.iter_mut().enumerate() {
        *slot = ((((i * 31) % 201) as i32) - 100) as f32;
    }
    let once = hadamard_explicit_256(&row);
    let twice = hadamard_explicit_256(&once);
    assert_eq!(twice, row);
    // 正交：HᵀH = I（显式矩阵，f64 精确核对）。
    let mut column = vec![0.0f64; CONVROT_GROUP];
    column[0] = 1.0;
    let h_column: Vec<f64> = column
        .iter()
        .map(|&v| v as f32)
        .collect::<Vec<_>>()
        .as_slice()
        .chunks_exact(CONVROT_GROUP)
        .flat_map(|g| hadamard_explicit_256(g))
        .map(|v| v as f64)
        .collect();
    for i in 0..CONVROT_GROUP {
        for j in 0..CONVROT_GROUP {
            let dot: f64 = (0..CONVROT_GROUP)
                .map(|d| {
                    let bits = i ^ d;
                    let negatives = (0..4)
                        .filter(|shift| (bits >> (2 * shift)) & 3 == 3)
                        .count();
                    let s = if negatives % 2 == 0 { 1.0 } else { -1.0 };
                    let bits2 = j ^ d;
                    let negatives2 = (0..4)
                        .filter(|shift| (bits2 >> (2 * shift)) & 3 == 3)
                        .count();
                    let s2 = if negatives2 % 2 == 0 { 1.0 } else { -1.0 };
                    s * s2
                })
                .sum::<f64>()
                / 256.0;
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_eq!(dot, expected, "H[{i}][{j}]");
        }
    }
    // 显式矩阵第一列（H·e0）与闭式 (−1)^{c3(i⊕0)}/16 逐位一致。
    for i in 0..CONVROT_GROUP {
        let negatives = (0..4).filter(|shift| (i >> (2 * shift)) & 3 == 3).count();
        let expected = if negatives % 2 == 0 { 1.0 } else { -1.0 } / 16.0;
        assert_eq!(h_column[i], expected, "H[{i}][0]");
    }
}

#[test]
fn restore_int8_scale_variants_and_chunking() {
    // 逐组 scale（rows × groups）与逐行 scale 分别对照；不同 chunk_rows
    // 输出逐位一致。
    let (rows, cols) = (3usize, 512);
    let groups = cols / CONVROT_GROUP;
    let mut weight = vec![0i8; rows * cols];
    for (i, slot) in weight.iter_mut().enumerate() {
        *slot = (((i * 53) % 249) as i32 - 124) as i8;
    }
    // 逐行 scale 参考。
    let row_scales: Vec<f32> = (0..rows).map(|r| (r as f32 + 1.0) * 0.001).collect();
    let full = restore_int8("t", &weight, &row_scales, rows, cols, 0).unwrap();
    assert!(full.is_ok());
    for chunk in [1usize, 2, 7] {
        let part = restore_int8("t", &weight, &row_scales, rows, cols, chunk).unwrap();
        assert_eq!(full.data, part.data, "chunk_rows={chunk}");
    }
    // 逐组 scale：与逐组独立还原的 f64 参考对照。
    let group_scales: Vec<f32> = (0..rows * groups)
        .map(|i| ((i % 7) as f32 + 0.5) * 0.0007)
        .collect();
    let grouped = restore_int8("t", &weight, &group_scales, rows, cols, 0).unwrap();
    assert!(grouped.is_ok());
    for row in 0..rows {
        for group in 0..groups {
            for local in 0..CONVROT_GROUP {
                let col = group * CONVROT_GROUP + local;
                let rotated: f64 = (0..CONVROT_GROUP)
                    .map(|j| {
                        let bits = local ^ j;
                        let negatives = (0..4)
                            .filter(|shift| (bits >> (2 * shift)) & 3 == 3)
                            .count();
                        weight[row * cols + group * CONVROT_GROUP + j] as f64
                            * if negatives % 2 == 0 { 1.0 } else { -1.0 }
                    })
                    .sum::<f64>()
                    / 16.0;
                assert_eq!(
                    grouped.data[row * cols + col],
                    ref_f16_bits(rotated * group_scales[row * groups + group] as f64)
                );
            }
        }
    }
    // 负例：cols 非 256 倍数 / scale 长度不符 / scale 非有限。
    let error = restore_int8("t", &weight, &row_scales, rows, cols + 1, 0).unwrap_err();
    assert!(error.detail().contains("组宽"));
    let error = restore_int8("t", &weight, &row_scales[..2], rows, cols, 0).unwrap_err();
    assert!(error.detail().contains("整数倍"));
    let bad_scale = [0.001f32, f32::NAN, 0.003];
    let error = restore_int8("t", &weight, &bad_scale, rows, cols, 0).unwrap_err();
    assert!(error.detail().contains("非有限"));
}

#[test]
fn int4_layout_pack_unpack_and_restore() {
    // 四种布局：pack/unpack 全字节互逆 + 已知值核对。
    for layout in Int4Layout::candidates() {
        for byte in 0u8..=255 {
            let (first, second) = layout.unpack_byte(byte);
            assert_eq!((first, second), (first, second));
            assert_eq!(
                layout.pack_byte(first, second),
                byte,
                "{layout:?} {byte:#04x}"
            );
        }
        // 0xAB = 1010_1011：高半字节码 10、低半字节码 11。
        assert_eq!(Int4Layout::HIGH_FIRST_TWOS.unpack_byte(0xAB), (-6, -5));
        assert_eq!(Int4Layout::HIGH_FIRST_BIAS8.unpack_byte(0xAB), (2, 3));
        assert_eq!(Int4Layout::LOW_FIRST_TWOS.unpack_byte(0xAB), (-5, -6));
        assert_eq!(Int4Layout::LOW_FIRST_BIAS8.unpack_byte(0xAB), (3, 2));
    }

    // 每种布局的还原与 f64 显式参考对照（容器 2 字节 = 4 个 4-bit 值）。
    let (rows, cols) = (2usize, 256);
    // 容器字节确定：每字节 i*17。
    let container: Vec<u8> = (0..rows * cols / 2).map(|i| (i * 17) as u8).collect();
    let scales = [0.0021f32, -0.0033];
    for layout in Int4Layout::candidates() {
        let decoded = restore_int4("t", &container, &scales, rows, cols, layout, 0).unwrap();
        assert!(decoded.is_ok());
        for row in 0..rows {
            for col in 0..cols {
                let rotated: f64 = (0..CONVROT_GROUP)
                    .map(|j| {
                        let bits = col ^ j;
                        let negatives = (0..4)
                            .filter(|shift| (bits >> (2 * shift)) & 3 == 3)
                            .count();
                        let qj = if j % 2 == 0 {
                            layout.unpack_byte(container[row * cols / 2 + j / 2]).0
                        } else {
                            layout.unpack_byte(container[row * cols / 2 + j / 2]).1
                        };
                        qj as f64 * if negatives % 2 == 0 { 1.0 } else { -1.0 }
                    })
                    .sum::<f64>()
                    / 16.0;
                assert_eq!(
                    decoded.data[row * cols + col],
                    ref_f16_bits(rotated * scales[row] as f64),
                    "{layout:?} row {row} col {col}"
                );
            }
        }
    }
    // 负例：容器字节数不符 / 元素数为奇数 / scale 非有限。
    let error = restore_int4(
        "t",
        &container[..10],
        &scales,
        rows,
        cols,
        Int4Layout::HIGH_FIRST_TWOS,
        0,
    )
    .unwrap_err();
    assert!(error.detail().contains("字节"));
    // 偶数元素（258 → 129 字节）但列数非组宽倍数：触发组宽校验。
    let error = restore_int4(
        "t",
        &container[..129],
        &scales,
        1,
        258,
        Int4Layout::HIGH_FIRST_TWOS,
        0,
    )
    .unwrap_err();
    assert!(error.detail().contains("组宽"));
    let error = restore_int4(
        "t",
        &container,
        &vec![f32::NAN; rows],
        rows,
        cols,
        Int4Layout::HIGH_FIRST_TWOS,
        0,
    )
    .unwrap_err();
    assert!(error.detail().contains("非有限"));
}

#[test]
fn decode_int4_convrot_requires_verified_layout() {
    let description = parse_description(NAME, DESC_W4A4.as_bytes()).unwrap();
    // 对照 comfy_kitchen eager 的元素顺序、符号范围及 H256 第一行。
    let real = parse_description(
        NAME,
        br#"{"format": "convrot_w4a4", "convrot_groupsize": 256}"#,
    )
    .unwrap();
    let verified = Int4Layout::registered_layout().unwrap();
    assert_eq!(verified, Int4Layout::LOW_FIRST_TWOS);
    for byte in 0u8..=255 {
        assert_eq!(
            verified.unpack_byte(byte),
            (((byte << 4) as i8) >> 4, (byte as i8) >> 4)
        );
    }
    let mut packed = [0u8; 128];
    packed[0] = 0xf2;
    let restored =
        decode_int4_convrot("t.weight", &real, &packed, &[1.0], 1, 256, verified).unwrap();
    assert_eq!(&restored.data[..4], &[0x2c00, 0x2c00, 0x3200, 0xb200]);
    for layout in Int4Layout::candidates() {
        if layout == verified {
            continue;
        }
        assert!(!layout.registered_verified());
        let error = decode_int4_convrot(
            "t.weight",
            &description,
            &[0xAB, 0x10],
            &[0.5],
            1,
            256,
            layout,
        )
        .unwrap_err();
        assert_eq!(error.kind(), Kind::Tensor);
        assert_eq!(error.key(), Some("t.weight"));
        assert!(
            error.detail().contains("未核验"),
            "{layout:?}: {}",
            error.detail()
        );
    }
    // 描述 format 不符：报描述/容器不匹配（先于布局判定）。
    let int8_desc = parse_description(NAME, DESC_SCALE.as_bytes()).unwrap();
    let error = decode_int4_convrot(
        "t.weight",
        &int8_desc,
        &[0xAB],
        &[1.0],
        1,
        256,
        Int4Layout::HIGH_FIRST_TWOS,
    )
    .unwrap_err();
    assert!(
        error.detail().contains("int8_tensorwise"),
        "{}",
        error.detail()
    );
    // 原始 nibble unpack（高 4 位在前；符号/旋转方向未对照，结果不得用于计算）。
    assert_eq!(
        unpack_nibbles(&[0xAB, 0x10, 0x0F]),
        vec![10, 11, 1, 0, 0, 15]
    );
    // INT4 容器奇数字节：解包拒绝。
    let error = Container::Int4 {
        layout: Int4Layout::HIGH_FIRST_TWOS,
    }
    .unpack(&[0xAB], "t")
    .unwrap_err();
    assert!(error.detail().contains("奇数"));
}

#[test]
fn quantize_row_hadamard_roundtrip_bound() {
    // 源侧量化（ties-to-even）→ 还原：量化在旋转域逐元素 RNE 半步
    //（|q_j − (H·x)_j/s| ≤ 1/2）；还原 W = s·H·q = x + s·H·e（H² = I），
    // 故 |W − x| ≤ s·‖e‖₂ ≤ s·√(256·(1/2)²) = 8s。
    let cols = 2 * CONVROT_GROUP;
    let mut row = vec![0.0f32; cols];
    for (i, slot) in row.iter_mut().enumerate() {
        // 0.375 = 3/8 为二进制定数：行值与旋转结果（256 项部分和，
        // |和| < 2^24）在 f32 中精确，显式矩阵与 DIT 逐位一致。
        *slot = ((((i * 29) % 101) as f32) - 50.0) * 0.375;
    }
    let (quantized, scale) = quantize_row_hadamard(&row, -128, 127);
    assert!(quantized.iter().all(|&q| (-128..=127).contains(&q)));
    assert!(scale.is_finite() && scale >= 1e-30);
    // 逐位对照 C 参考语义：rintf = ties-to-even（对半分情况）。除法与实现
    // 同为 f32（该除法是唯一舍入）；对半分判定在 f64 上严格执行。
    let rotated = hadamard_explicit_256(&row[CONVROT_GROUP..]);
    for (j, &q) in quantized[CONVROT_GROUP..].iter().enumerate() {
        let x = (rotated[j] / scale) as f64;
        let floor = x.floor();
        let frac = x - floor;
        let expected = if frac > 0.5 || (frac == 0.5 && (floor as i64) & 1 != 0) {
            (floor + 1.0) as i32
        } else {
            floor as i32
        }
        .clamp(-128, 127);
        assert_eq!(q as i32, expected, "j={j} x={x}");
    }
    // 还原误差界：|f16(s·H·q) − x| ≤ 8s（‖e‖₂ ≤ 8）+ FP16 一个 ulp
    //（|v|·2^-10）+ f32 乘积舍入。
    let restored = restore_int8("t", &quantized, &[scale], 1, cols, 0).unwrap();
    for col in 0..cols {
        let value = f16_to_f32_bits_u16(restored.data[col]);
        let err = (value - row[col]).abs();
        let bound = 8.0 * scale + value.abs() * 9.77e-4 + 2e-5;
        assert!(err <= bound, "col={col} err={err} s={scale}");
    }
}

/// f16 位模式 → f32（测试参考，不经被测模块）。
fn f16_to_f32_bits_u16(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = (bits >> 10) & 0x1F;
    let mantissa = bits & 0x3FF;
    if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mantissa as u32;
        let mut e: i32 = -4;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        f32::from_bits((((e + 127) as u32) << 23) | ((m & 0x3FF) as u32) << 13 | sign)
    } else if exponent == 0x1F {
        f32::from_bits(0x7F80_0000 | (mantissa as u32) << 13 | sign)
    } else {
        f32::from_bits((((exponent as u32) + 112) << 23) | (mantissa as u32) << 13 | sign)
    }
}

#[test]
fn decode_chunk_rejects_unknown_dtype_with_position() {
    let data = [0u8; 16];
    for (dtype, label) in [
        (DType::I8, "I8"),
        (DType::U8, "U8"),
        (DType::U16, "U16"),
        (DType::F8E4M3, "F8_E4M3"),
        (DType::Bool, "BOOL"),
    ] {
        let error = decode_chunk("t", dtype, &data, 1..3, 0).unwrap_err();
        assert_eq!(error.kind(), Kind::Tensor, "{label}");
        assert_eq!(error.key(), Some("t"), "{label}");
        assert!(
            error.detail().contains(&format!("{dtype:?}")),
            "{label}: {}",
            error.detail()
        );
        assert!(
            error.detail().contains("字节位置"),
            "{}: {}",
            label,
            error.detail()
        );
    }
    // 源区间越界：报实际元素数与字节位置。
    let f32 = 4usize;
    let error = decode_chunk("t", DType::F32, &data, f32..f32 + 1, 0).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert!(error.detail().contains("超出数据"), "{}", error.detail());
}

#[test]
fn decode_chunk_boundaries_and_precisions() {
    // 10 个 f32 值（0.25 网格，FP16 可精确表示）；区间 2..9（7 元素）。
    let values: Vec<f32> = (0..10).map(|i| (i as f32 - 5.0) * 0.25).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let expect: Vec<u16> = values[2..9].iter().map(|v| exact_f16_bits(*v)).collect();
    // 块大小整除 / 不整除 / 尾块 / 单块 / 单元素 / 默认。
    for chunk in [1usize, 3, 4, 7, 8, 0] {
        let decoded = decode_chunk("t", DType::F32, &data, 2..9, chunk).unwrap();
        assert!(decoded.is_ok(), "chunk={chunk}");
        assert_eq!(decoded.data, expect, "chunk={chunk}");
    }
    // BF16 与 F16 源走同一分块路径。
    let bf16: Vec<u8> = values
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    for chunk in [3usize, 0] {
        assert_eq!(
            decode_chunk("t", DType::BF16, &bf16, 2..9, chunk)
                .unwrap()
                .data,
            expect,
            "BF16 chunk={chunk}"
        );
    }
    let f16: Vec<u8> = values
        .iter()
        .flat_map(|v| exact_f16_bits(*v).to_le_bytes())
        .collect();
    for chunk in [3usize, 0] {
        assert_eq!(
            decode_chunk("t", DType::F16, &f16, 2..9, chunk)
                .unwrap()
                .data,
            expect,
            "F16 chunk={chunk}"
        );
    }
    // 非有限值按块统计：NaN 在第二块首元素、+Inf 在尾块。
    let mut data2 = data.clone();
    data2[3 * 4..3 * 4 + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    data2[8 * 4..8 * 4 + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    let decoded = decode_chunk("t", DType::F32, &data2, 0..9, 3).unwrap();
    assert_eq!(decoded.non_finite, 2);
    assert!(!decoded.is_ok());
    // F16 源的非有限位模式只统计不修改。
    let mut f16b = f16.clone();
    f16b[4 * 2..4 * 2 + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
    let decoded = decode_chunk("t", DType::F16, &f16b, 0..10, 3).unwrap();
    assert_eq!(decoded.non_finite, 1);
    assert_eq!(decoded.data[4], 0x7C00, "F16 位模式透传");
}

#[test]
fn rank_segment_reads_only_target_range() {
    // 稀疏大文件：16384×1024 f32（64 MiB 数据区），只在目标段写真实值。
    let rows = 1usize << 14;
    let cols = 1usize << 10;
    let elements = rows * cols;
    let tensors = vec![("big".to_owned(), DType::F32, vec![rows, cols])];
    let (header, data_length) = emit_header(&tensors);
    assert_eq!(data_length, elements * 4);
    let base = dir("quant_segment");
    let path = write_sparse(&base, "big.safetensors", &header, data_length);
    let index = Index::open(&path).unwrap();

    // 目标段：rank 0 的逐行列段 [row×cols, row×cols+cols/4)。
    let mut writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    // 每行只写前 cols/4 个元素（1 KB），其余 3/4 保持稀疏零——
    // 也保证“未写区域”确实没被 decode_rank_segment 读到。
    for row in 0..rows {
        let mut row_bytes = Vec::with_capacity(cols / 4 * 4);
        for col in 0..cols / 4 {
            row_bytes.extend_from_slice(&value(row, col).to_le_bytes());
        }
        let at = index.data_offset() + row * cols * 4;
        writer.seek(SeekFrom::Start(at as u64)).unwrap();
        writer.write_all(&row_bytes).unwrap();
    }
    drop(writer);

    let ops: Vec<CopyOp> = (0..rows)
        .map(|row| CopyOp {
            src: row * cols..row * cols + cols / 4,
            dst: row * (cols / 4)..row * (cols / 4) + cols / 4,
        })
        .collect();
    let mut reader = File::open(&path).unwrap();
    let result = decode_rank_segment(
        "big",
        DType::F32,
        &mut reader,
        index.data_offset(),
        elements,
        &ops,
        0,
    )
    .unwrap();
    assert!(result.is_ok());
    assert_eq!(result.reads, rows, "每 op 一次区间读");
    assert_eq!(result.bytes_read, rows * (cols / 4) * 4);
    // 数据区 64 MiB，目标段恰为其 1/4：只读目标段，其余 3/4 未触碰。
    assert_eq!(
        result.bytes_read * 4,
        data_length,
        "实际读取应为数据区的 1/4"
    );
    assert!(
        result.bytes_read * 3 < data_length,
        "实际读取（{} 字节）必须远小于数据区 {data_length}（仅目标段）",
        result.bytes_read
    );
    assert_eq!(result.data.len(), rows * (cols / 4));
    for (i, &bits) in result.data.iter().enumerate() {
        let (row, col) = (i / (cols / 4), i % (cols / 4));
        assert_eq!(bits, exact_f16_bits(value(row, col)), "元素 {i}");
    }
    // 小 chunk 与默认 chunk 输出一致（块边界不影响数值）。
    let result_small = decode_rank_segment(
        "big",
        DType::F32,
        &mut reader,
        index.data_offset(),
        elements,
        &ops,
        3,
    )
    .unwrap();
    assert_eq!(result_small.data, result.data);
    assert_eq!(result_small.bytes_read, result.bytes_read);
    // op 源区间越界：拒绝。
    let bad = vec![CopyOp {
        src: 0..elements + 1,
        dst: 0..elements + 1,
    }];
    let error = decode_rank_segment(
        "big",
        DType::F32,
        &mut reader,
        index.data_offset(),
        elements,
        &bad,
        0,
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
}

// ---------------------------------------------------------------------------
// 独立投影键 → 装载时重排成融合矩阵（逐位一致）。
// ---------------------------------------------------------------------------

/// TP4 兼容小规格（hidden 64、4 头 ×16、FFN 128、主干 1 层、refiner 1 层，
/// 旋转频率 2）；全部 F32，值 = value(全局行, 列)。
fn tp4_fused_tensors() -> Vec<Tensor> {
    let hidden = 64;
    let ffn = 128;
    let mut tensors: Vec<Tensor> = Vec::new();
    let top = [
        ("video_patch_proj.weight", vec![hidden, 16]),
        ("video_patch_proj.bias", vec![hidden]),
        ("audio_patch_proj.weight", vec![hidden, 8]),
        ("audio_patch_proj.bias", vec![hidden]),
        ("condition_proj.weight", vec![hidden, 16]),
        ("condition_proj.bias", vec![hidden]),
        ("adaln_t_table", vec![16, 4]),
        ("rope.inv_freq", vec![2]),
        ("token_refiner.final_norm.weight", vec![hidden]),
        ("final_layer.norm.weight", vec![hidden]),
        ("final_layer.adaln_proj.linear.weight", vec![2 * hidden, 4]),
        ("final_layer.adaln_proj.linear.bias", vec![2 * hidden]),
        ("final_layer.video_out.weight", vec![16, hidden]),
        ("final_layer.video_out.bias", vec![16]),
        ("final_layer.audio_out.weight", vec![8, hidden]),
        ("final_layer.audio_out.bias", vec![8]),
    ];
    for (name, shape) in top {
        tensors.push((format!("weight.{name}"), DType::F32, shape));
    }
    let block_keys = [
        ("attn.qkv_proj.weight", vec![3 * hidden, hidden]),
        ("attn.q_norm.weight", vec![16]),
        ("attn.k_norm.weight", vec![16]),
        ("attn.out_proj.weight", vec![hidden, hidden]),
        ("mlp.fc1.weight", vec![2 * ffn, hidden]),
        ("mlp.fc2.weight", vec![hidden, ffn]),
        ("norm1.weight", vec![hidden]),
        ("norm2.weight", vec![hidden]),
        ("adaln_proj.linear.weight", vec![3 * 6 * hidden, 4]),
        ("adaln_proj.linear.bias", vec![3 * 6 * hidden]),
    ];
    for prefix in ["blocks.", "token_refiner.blocks."] {
        for (name, shape) in &block_keys {
            tensors.push((
                format!("weight.{prefix}0.{name}"),
                DType::F32,
                shape.clone(),
            ));
        }
    }
    tensors
}

/// 独立键版本：qkv 拆 q/k/v，fc1 拆 gate/up（每段 [64/128, 64]），
/// 值按全局行号放置，与融合布局 Q|K|V、gate|up 一一对应。
fn tp4_independent_tensors() -> Vec<Tensor> {
    let mut tensors: Vec<Tensor> = tp4_fused_tensors()
        .into_iter()
        .filter(|(key, _, _)| {
            !key.ends_with("attn.qkv_proj.weight") && !key.ends_with("mlp.fc1.weight")
        })
        .collect();
    for block in ["blocks.", "token_refiner.blocks."] {
        tensors.push((
            format!("weight.{block}0.attn.q_proj.weight"),
            DType::F32,
            vec![64, 64],
        ));
        tensors.push((
            format!("weight.{block}0.attn.k_proj.weight"),
            DType::F32,
            vec![64, 64],
        ));
        tensors.push((
            format!("weight.{block}0.attn.v_proj.weight"),
            DType::F32,
            vec![64, 64],
        ));
        tensors.push((
            format!("weight.{block}0.mlp.gate_proj.weight"),
            DType::F32,
            vec![128, 64],
        ));
        tensors.push((
            format!("weight.{block}0.mlp.up_proj.weight"),
            DType::F32,
            vec![128, 64],
        ));
    }
    tensors
}

/// 独立键的全局行偏移（Q|K|V 各 64 行，gate|up 各 128 行）。
fn a06_offsets() -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for block in ["blocks.", "token_refiner.blocks."] {
        map.insert(format!("weight.{block}0.attn.q_proj.weight"), 0);
        map.insert(format!("weight.{block}0.attn.k_proj.weight"), 64);
        map.insert(format!("weight.{block}0.attn.v_proj.weight"), 128);
        map.insert(format!("weight.{block}0.mlp.gate_proj.weight"), 0);
        map.insert(format!("weight.{block}0.mlp.up_proj.weight"), 128);
    }
    map
}

/// 写 F32 数据文件：独立键按全局行偏移填值，其余张量按 (行, 列)。
fn write_a06_file(
    base: &std::path::Path,
    file: &str,
    tensors: &[Tensor],
    offset: &BTreeMap<String, usize>,
) -> std::path::PathBuf {
    let (header, data_length) = emit_header(tensors);
    let mut data = vec![0u8; data_length];
    let mut at = 0usize;
    for (name, dtype, shape) in tensors {
        assert_eq!(*dtype, DType::F32, "{name}");
        let elements = shape.iter().product::<usize>();
        let cols = *shape.last().unwrap();
        let offset = offset.get(name).copied().unwrap_or(0);
        for element in 0..elements {
            let v = value(offset + element / cols, element % cols);
            data[at + element * 4..at + element * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        at += elements * 4;
    }
    write_long(base, file, &header, &data)
}

#[test]
fn a06_independent_keys_fuse_bitexact_at_load() {
    let base = dir("quant_a06");
    let fused = tp4_fused_tensors();
    let independent = tp4_independent_tensors();
    let offset = a06_offsets();
    let path_a = write_a06_file(&base, "fused.safetensors", &fused, &offset);
    let path_b = write_a06_file(&base, "indep.safetensors", &independent, &offset);

    let index_a = Index::open(&path_a).unwrap();
    let spec = ModelSpec::from_header(&index_a).unwrap();
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (64, 64, 4, 16, 128)
    );
    assert_eq!((spec.layers, spec.refiner_layers), (1, 1));

    // 融合文件：直接读，不重排。
    let plan_a = ShardPlan::build(&index_a, &spec).unwrap();
    assert!(
        plan_a
            .get("weight.blocks.0.attn.qkv_proj.weight")
            .unwrap()
            .fuse_from
            .is_empty()
    );

    // 独立键文件：规划记录段序 Q|K|V、gate|up。
    let index_b = Index::open(&path_b).unwrap();
    let plan = ShardPlan::build(&index_b, &spec).unwrap();
    for block in ["weight.blocks.0.", "weight.token_refiner.blocks.0."] {
        let qkv = plan.get(&format!("{block}attn.qkv_proj.weight")).unwrap();
        assert_eq!(
            qkv.fuse_from,
            vec![
                format!("{block}attn.q_proj.weight"),
                format!("{block}attn.k_proj.weight"),
                format!("{block}attn.v_proj.weight")
            ]
        );
        let fc1 = plan.get(&format!("{block}mlp.fc1.weight")).unwrap();
        assert_eq!(
            fc1.fuse_from,
            vec![
                format!("{block}mlp.gate_proj.weight"),
                format!("{block}mlp.up_proj.weight")
            ]
        );
        // 非融合分片无 fuse_from。
        assert!(
            plan.get(&format!("{block}attn.out_proj.weight"))
                .unwrap()
                .fuse_from
                .is_empty()
        );
        assert!(
            plan.get(&format!("{block}mlp.fc2.weight"))
                .unwrap()
                .fuse_from
                .is_empty()
        );
    }

    // 装载独立文件：四卡融合缓冲与“直接读融合矩阵”逐位一致。
    let weights = Loader::new(&index_b, &plan)
        .unwrap()
        .load_all(&plan)
        .unwrap();
    let weights_a = Loader::new(&index_a, &plan_a)
        .unwrap()
        .load_all(&plan_a)
        .unwrap();
    assert_eq!(weights.len(), 4);
    for (rank, (weights, weights_a)) in weights.iter().zip(weights_a.iter()).enumerate() {
        assert_eq!(
            weights.total_bytes(),
            plan.per_rank_weight_bytes,
            "rank {rank} 字节账目"
        );
        for block in ["weight.blocks.0.", "weight.token_refiner.blocks.0."] {
            let qkv_key = format!("{block}attn.qkv_proj.weight");
            let fc1_key = format!("{block}mlp.fc1.weight");
            assert_eq!(
                weights.buffer(&qkv_key).unwrap(),
                weights_a.buffer(&qkv_key).unwrap(),
                "rank {rank} {qkv_key} 逐位一致"
            );
            assert_eq!(
                weights.buffer(&fc1_key).unwrap(),
                weights_a.buffer(&fc1_key).unwrap(),
                "rank {rank} {fc1_key} 逐位一致"
            );
            // 再对照行主序段序布局：卡上 row = 段×16 + rank×16 + 偏移。
            let qkv = weights.buffer(&qkv_key).unwrap();
            for row in 0..48 {
                for col in 0..64 {
                    let (seg, off) = (row / 16, row % 16);
                    let grow = seg * 64 + rank * 16 + off;
                    assert_eq!(
                        qkv[row * 64 + col],
                        exact_f16_bits(value(grow, col)),
                        "rank {rank} {qkv_key} row {row} col {col}"
                    );
                }
            }
            let fc1 = weights.buffer(&fc1_key).unwrap();
            for row in 0..64 {
                for col in 0..64 {
                    let (seg, off) = (row / 32, row % 32);
                    let grow = seg * 128 + rank * 32 + off;
                    assert_eq!(
                        fc1[row * 64 + col],
                        exact_f16_bits(value(grow, col)),
                        "rank {rank} {fc1_key} row {row} col {col}"
                    );
                }
            }
        }
    }
}

#[test]
fn a06_missing_part_reports_missing_key() {
    let base = dir("quant_a06_missing");
    let fused = tp4_fused_tensors();
    let mut independent = tp4_independent_tensors();
    independent.retain(|(key, _, _)| key != "weight.blocks.0.attn.v_proj.weight");
    let offset = a06_offsets();
    let path_a = write_a06_file(&base, "fused.safetensors", &fused, &offset);
    let path_b = write_a06_file(&base, "missing.safetensors", &independent, &offset);
    let index_a = Index::open(&path_a).unwrap();
    let spec = ModelSpec::from_header(&index_a).unwrap();
    let index_b = Index::open(&path_b).unwrap();
    let error = ShardPlan::build(&index_b, &spec).unwrap_err();
    assert_eq!(error.kind(), Kind::MissingKey);
    assert_eq!(error.key(), Some("weight.blocks.0.attn.v_proj.weight"));

    // 独立键形状不符：报 Shape。
    let mut wrong = tp4_independent_tensors();
    for (key, _, shape) in wrong.iter_mut() {
        if key == "weight.blocks.0.attn.k_proj.weight" {
            shape[0] = 63;
        }
    }
    let path_c = write_a06_file(&base, "wrong.safetensors", &wrong, &offset);
    let index_c = Index::open(&path_c).unwrap();
    let error = ShardPlan::build(&index_c, &spec).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert_eq!(error.key(), Some("weight.blocks.0.attn.k_proj.weight"));
}
