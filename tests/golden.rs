//! 主机侧单步前向 golden 对照。
//!
//! 读 dit_tiny.safetensors 样例：权重（BF16/F16/F32 混合）解码为 f32 并剥离
//! `weight.` 前缀，输入去 batch 维，前向后与 golden 比较中间态与音视频速度：
//! 相对 L2 ≤ 0.01、余弦 ≥ 0.999、无 NaN/Inf。测试自含助手，不依赖 common。

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use v100h3rt::config::ModelSpec;
use v100h3rt::dit::layout::{PackedLayout, SegmentKind};
use v100h3rt::dit::model::Dit;
use v100h3rt::weights::header::{DType, Index, TensorInfo};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/dit_tiny.safetensors"
);

/// 读张量数据区字节并解码为 f32（F32/BF16/F16，其余是测试自身错误）。
fn decode(index: &Index, info: &TensorInfo) -> Vec<f32> {
    let mut file = File::open(index.path())
        .unwrap_or_else(|error| panic!("打开 {} 失败: {error}", index.path().display()));
    file.seek(SeekFrom::Start(index.file_offset(info) as u64))
        .unwrap();
    let mut bytes = vec![0u8; info.byte_count()];
    file.read_exact(&mut bytes)
        .unwrap_or_else(|error| panic!("读取 {} 失败: {error}", info.name));
    let mut values = Vec::with_capacity(info.element_count());
    match info.dtype {
        DType::F32 => {
            for chunk in bytes.chunks_exact(4) {
                values.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        DType::BF16 => {
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                values.push(f32::from_bits((bits as u32) << 16));
            }
        }
        DType::F16 => {
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                values.push(f16_to_f32(bits));
            }
        }
        dtype => panic!("{}: 不支持的精度 {dtype:?}", info.name),
    }
    values
}

/// IEEE binary16 → f32：经 f64 精确表示后舍入；f16 值都可精确表示为 f32。
fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = bits & 0x3ff;
    let value = if exponent == 0 {
        if mantissa == 0 {
            0.0f64
        } else {
            mantissa as f64 * 2f64.powi(-24)
        }
    } else if exponent == 0x1f {
        if mantissa == 0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        (1.0 + mantissa as f64 / 1024.0) * 2f64.powi(exponent as i32 - 15)
    };
    (if sign == 1 { -value } else { value }) as f32
}

/// 元数据里的 shift 值（字符串解析为 f32）。
fn metadata_number(index: &Index, key: &str) -> f32 {
    index
        .metadata()
        .iter()
        .find(|(name, _)| name == key)
        .unwrap_or_else(|| panic!("元数据缺 {key}"))
        .1
        .parse()
        .unwrap_or_else(|_| panic!("元数据 {key} 不是数"))
}

/// 比较一个点并按验收口径报告：shape、最大绝对误差、相对 L2、余弦
/// 非有限数个数；断言无 NaN/Inf、相对 L2 ≤ 0.01、余弦 ≥ 0.999
/// （零参考改用绝对误差）。
fn compare(name: &str, shape: &[usize], actual: &[f32], expected: &[f32]) {
    let count: usize = shape.iter().product();
    assert_eq!(actual.len(), count, "{name}: 元素数");
    assert_eq!(actual.len(), expected.len(), "{name}: 与 golden 元素数不符");
    let non_finite = actual
        .iter()
        .chain(expected.iter())
        .filter(|value| !value.is_finite())
        .count();
    assert_eq!(non_finite, 0, "{name}: 含 NaN/Inf");
    let (mut max_abs, mut diff_sq, mut exp_sq, mut act_sq, mut dot) =
        (0.0f32, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (a, e) in actual.iter().zip(expected.iter()) {
        max_abs = max_abs.max((a - e).abs());
        let (a, e) = (*a as f64, *e as f64);
        diff_sq += (a - e) * (a - e);
        exp_sq += e * e;
        act_sq += a * a;
        dot += a * e;
    }
    if exp_sq <= 1e-16 {
        eprintln!("{name}: shape {shape:?} 零参考，max_abs {max_abs:.6e}");
        assert!(max_abs <= 1e-5, "{name}: 最大绝对误差 {max_abs:.3e}");
        return;
    }
    let rel_l2 = diff_sq.sqrt() / exp_sq.sqrt().max(1e-8);
    let cosine = dot / (act_sq.sqrt() * exp_sq.sqrt());
    eprintln!(
        "{name}: shape {shape:?} max_abs {max_abs:.6e} rel_l2 {rel_l2:.6e} cosine {cosine:.9} non_finite {non_finite}"
    );
    assert!(rel_l2 <= 0.01, "{name}: 相对 L2 {rel_l2:.3e} 超过 0.01");
    assert!(cosine >= 0.999, "{name}: 余弦 {cosine:.6} 低于 0.999");
}

#[test]
fn tiny_forward_matches_golden() {
    let index = Index::open(Path::new(FIXTURE)).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();

    // 期望规格：hidden 192、2 头 × 128、2 层主干、1 层 refiner。
    assert_eq!(
        (spec.hidden, spec.heads, spec.head_dim, spec.inner),
        (192, 2, 128, 256)
    );
    assert_eq!(
        (spec.layers, spec.refiner_layers, spec.text_dim),
        (2, 1, 64)
    );
    assert_eq!(
        (spec.ffn, spec.video_channels, spec.audio_channels),
        (256, 24, 32)
    );
    assert_eq!(
        (spec.adaln_grid, spec.adaln_rank, spec.rope_frequencies),
        (1025, 8, 16)
    );
    assert_eq!(spec.video_out_heads, 1);

    // 67 行布局：文本 7、音频 18（2×9）、视频 42（7×2×3）。
    let layout = PackedLayout::build(7, 7, 4, 6, 9).unwrap();
    assert_eq!(layout.len(), 67);
    assert_eq!(
        (
            layout.segment(SegmentKind::Text).start,
            layout.segment(SegmentKind::Text).end
        ),
        (0, 7)
    );
    assert_eq!(
        (
            layout.segment(SegmentKind::Audio).start,
            layout.segment(SegmentKind::Audio).end
        ),
        (7, 25)
    );
    assert_eq!(
        (
            layout.segment(SegmentKind::Video).start,
            layout.segment(SegmentKind::Video).end
        ),
        (25, 67)
    );

    // 权重：读全部 weight. 前缀张量，剥前缀后喂给模型。
    let mut weights = HashMap::new();
    for info in index.tensors() {
        if !info.name.starts_with("weight.") {
            continue;
        }
        let name = info.name.strip_prefix("weight.").unwrap();
        weights.insert(name.to_owned(), decode(&index, info));
    }
    let dit = Dit::new(spec, weights).unwrap();

    // 输入：去 batch 维；sigma = timestep[0] / 1000；shift 读元数据。
    let video = decode(&index, index.get("input.video").unwrap());
    let audio = decode(&index, index.get("input.audio").unwrap());
    let context = decode(&index, index.get("input.context").unwrap());
    let sigma = decode(&index, index.get("input.timestep").unwrap())[0] / 1000.0;
    let shift_video = metadata_number(&index, "shift_video");
    let shift_audio = metadata_number(&index, "shift_audio");
    assert_eq!(
        (video.len(), audio.len(), context.len()),
        (24 * 7 * 4 * 6, 32 * 2 * 9, 7 * 64)
    );
    assert_eq!(shift_video, 12.0);
    assert_eq!(shift_audio, 3.0);
    assert!((sigma - 0.7).abs() < 1e-6);

    let trace = dit
        .forward(
            &context,
            &video,
            [24, 7, 4, 6],
            &audio,
            [32, 2, 9],
            sigma,
            shift_video,
            shift_audio,
        )
        .unwrap();

    // 中间态：文本状态与逐层主干输出（67 行）。
    compare(
        "text_states",
        &[7, 192],
        &trace.text_states,
        &decode(&index, index.get("intermediate.text_states").unwrap()),
    );
    for (layer, output) in trace.block_outputs.iter().enumerate() {
        compare(
            &format!("block.{layer}"),
            &[67, 192],
            output,
            &decode(
                &index,
                index.get(&format!("intermediate.block.{layer}")).unwrap(),
            ),
        );
    }
    // 输出速度（已取负），布局与输入相同。
    compare(
        "video",
        &[1, 24, 7, 4, 6],
        &trace.video,
        &decode(&index, index.get("output.video").unwrap()),
    );
    compare(
        "audio",
        &[1, 32, 2, 9],
        &trace.audio,
        &decode(&index, index.get("output.audio").unwrap()),
    );
}
