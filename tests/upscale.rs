//! 3D latent upscaler 的集成测试：catalog 6 号 schema 对照
//! （322 张量逐形状核对，只读不加载数值）、3× 上采样形状固定值
//! f32 主机参考 vs f64 朴素参考 rel-L2 固定死、网格映射固定值。

mod common;
use common::*;

use std::collections::BTreeMap;
use std::path::PathBuf;

use v100h3rt::error::Kind;
use v100h3rt::json::Value;
use v100h3rt::upscale::{
    BlockKind, LatentGrid, ResizeKind, UPSCALER_CATALOG, UpscaleConfig, UpscaleGridMap, Upscaler,
    UpscalerCatalogReport, load_upscaler_weights,
};
use v100h3rt::weights::header::{DType, Index};

const CATALOG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/catalog/v100.json");

/// 确定性值源：0.0625 网格、±1.125（F16 可精确表示，f32/f64 无损）。
fn wval(index: usize) -> f32 {
    (((index.wrapping_mul(2654435761)) % 37) as f32 - 18.0) * 0.0625
}

/// latent 输入值源：0.0625 网格、±0.9375。
fn lval(index: usize) -> f32 {
    (((index.wrapping_mul(48271)) % 31) as f32 - 15.0) * 0.0625
}

/// f32（0.0625 网格值，保证 F16 精确）→ F16 位模式（纯位移，独立参考）。
fn exact_f16(x: f32) -> u16 {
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

/// catalog 6 号 schema 展开为 322 个具体张量（键 = 模式 + 层号）。
///
/// 展开规则（按 catalog 模式与计数）：
/// - 无 `#`：单例；
/// - `embed.#`：0/2（bias 两个，weight [64,1]×1 + [64,64]×1）；
/// - 双 `#`（emb_layers/in_layers/out_layers）：块 0..5 × 子层；
/// - `in_layers.#.weight`：[512]×12 = 子层 1,3；[512,512,3,3,3]×12 = 子层 0,2；
///   bias×24 = 子层 0..3；
/// - `out_norm`（单 `#`，count 12）：索引 0..11（catalog 登记，块内角色
///   属缺口 -1）。
fn expand_upscaler() -> Vec<Tensor> {
    let mut out: Vec<Tensor> = Vec::new();
    let push = |out: &mut Vec<Tensor>, name: &str, shape: &[usize]| {
        out.push((name.to_owned(), DType::F16, shape.to_vec()));
    };
    push(&mut out, "conv_in.weight", &[512, 24, 3, 3, 3]);
    push(&mut out, "conv_in.bias", &[512]);
    push(&mut out, "conv_out.weight", &[24, 512, 3, 3, 3]);
    push(&mut out, "conv_out.bias", &[24]);
    push(&mut out, "norm_out.weight", &[512]);
    push(&mut out, "norm_out.bias", &[512]);
    push(&mut out, "embed.0.weight", &[64, 1]);
    push(&mut out, "embed.0.bias", &[64]);
    push(&mut out, "embed.2.weight", &[64, 64]);
    push(&mut out, "embed.2.bias", &[64]);
    for side in ["in_blocks", "out_blocks"] {
        for b in 0..6usize {
            push(
                &mut out,
                &format!("{side}.{b}.dwconv.weight"),
                &[512, 1, 5, 1, 1],
            );
            push(&mut out, &format!("{side}.{b}.dwconv.bias"), &[512]);
            push(&mut out, &format!("{side}.{b}.norm.weight"), &[512]);
            push(&mut out, &format!("{side}.{b}.norm.bias"), &[512]);
            push(
                &mut out,
                &format!("{side}.{b}.pwconv.weight"),
                &[512, 512, 1, 1, 1],
            );
            push(&mut out, &format!("{side}.{b}.pwconv.bias"), &[512]);
            for s in 0..2usize {
                push(
                    &mut out,
                    &format!("{side}.{b}.emb_layers.{s}.weight"),
                    &[1024, 64],
                );
                push(
                    &mut out,
                    &format!("{side}.{b}.emb_layers.{s}.bias"),
                    &[1024],
                );
            }
            push(
                &mut out,
                &format!("{side}.{b}.in_layers.0.weight"),
                &[512, 512, 3, 3, 3],
            );
            push(&mut out, &format!("{side}.{b}.in_layers.1.weight"), &[512]);
            push(
                &mut out,
                &format!("{side}.{b}.in_layers.2.weight"),
                &[512, 512, 3, 3, 3],
            );
            push(&mut out, &format!("{side}.{b}.in_layers.3.weight"), &[512]);
            for s in 0..4usize {
                push(&mut out, &format!("{side}.{b}.in_layers.{s}.bias"), &[512]);
            }
            for s in 0..2usize {
                push(
                    &mut out,
                    &format!("{side}.{b}.out_layers.{s}.weight"),
                    &[512, 512, 3, 3, 3],
                );
                push(&mut out, &format!("{side}.{b}.out_layers.{s}.bias"), &[512]);
            }
        }
        for b in 0..12usize {
            push(&mut out, &format!("{side}.{b}.out_norm.weight"), &[512]);
            push(&mut out, &format!("{side}.{b}.out_norm.bias"), &[512]);
        }
    }
    assert_eq!(out.len(), 322, "展开必须恰为 322 张量");
    out
}

/// 解析 "F16[512,24,3,3,3]" 为 (dtype, 形状)。
fn split_spec(spec: &str) -> (DType, Vec<usize>) {
    let bracket = spec.find('[').unwrap();
    let dtype = DType::from_name(&spec[..bracket]).unwrap();
    let dims = spec[bracket + 1..spec.len() - 1]
        .split(',')
        .map(|item| item.parse::<usize>().unwrap())
        .collect();
    (dtype, dims)
}

/// 常量表必须与 catalog/v100.json 6 号逐条一致
/// 全 F16、数据字节 690,560,432、文件字节 690,592,672）。
#[test]
fn upscaler_catalog_matches_v100_json() {
    let data = v100h3rt::json::parse(&std::fs::read_to_string(CATALOG).unwrap()).unwrap();
    let files = data.get("files").and_then(Value::as_array).unwrap();
    let entry = &files[5];
    assert_eq!(
        entry.get("path").and_then(Value::as_str),
        Some("latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16.safetensors")
    );
    assert_eq!(
        entry.get("bytes").and_then(Value::as_u64),
        Some(690_592_672)
    );
    assert_eq!(entry.get("tensor_count").and_then(Value::as_u64), Some(322));
    let dtypes = entry.get("dtypes").and_then(Value::as_object).unwrap();
    assert_eq!(dtypes.len(), 1, "6 号只有一种精度");
    assert_eq!(
        dtypes
            .iter()
            .find(|(k, _)| k == "F16")
            .and_then(|(_, v)| v.as_u64()),
        Some(322)
    );

    // JSON → (pattern, shape, count)
    let schema = entry.get("schema").and_then(Value::as_object).unwrap();
    let mut from_json: BTreeMap<(String, Vec<usize>), (DType, usize)> = BTreeMap::new();
    for (pattern, table) in schema {
        for (spec, count) in table.as_object().unwrap() {
            let (dtype, shape) = split_spec(spec);
            from_json.insert(
                (pattern.clone(), shape),
                (dtype, count.as_u64().unwrap() as usize),
            );
        }
    }
    assert_eq!(
        from_json.len(),
        39,
        "39 行（36 模式，3 模式含两种形状分行）"
    );

    // 常量表 → 同一结构（逐条一致）。
    let mut from_const: BTreeMap<(String, Vec<usize>), (DType, usize)> = BTreeMap::new();
    let mut total = 0usize;
    let mut data_bytes = 0usize;
    for e in UPSCALER_CATALOG {
        total += e.count;
        data_bytes += e.dims().iter().product::<usize>() * 2 * e.count;
        let inserted = from_const.insert((e.pattern.to_owned(), e.dims()), (DType::F16, e.count));
        assert!(inserted.is_none(), "{} 重复", e.pattern);
    }
    assert_eq!(total, 322);
    assert_eq!(data_bytes, 690_560_432, "数据区字节合计");
    assert_eq!(
        from_const, from_json,
        "常量表必须与 catalog/v100.json 逐条一致"
    );
    assert_eq!(
        (
            v100h3rt::upscale::CATALOG_TENSOR_COUNT,
            v100h3rt::upscale::CATALOG_DATA_BYTES,
            v100h3rt::upscale::CATALOG_FILE_BYTES,
            v100h3rt::upscale::CATALOG_SCALE
        ),
        (322, 690_560_432, 690_592_672, 3)
    );
}

/// 稀疏 6 号文件（真实头长 + 658 MiB 零数据区）。
fn upscaler_sparse_dir(name: &str, tensors: &[Tensor]) -> PathBuf {
    let base = dir(name);
    let (header, data_length) = emit_header(tensors);
    write_sparse(&base, "upscaler.safetensors", &header, data_length);
    base
}

/// 真实 6 号 schema 的形状校验（322 张量逐形状核对，只读不加载数值）。
#[test]
fn catalog_shapes_validate_expanded_index() {
    let tensors = expand_upscaler();
    let base = upscaler_sparse_dir("upscale_catalog", &tensors);
    let index = Index::open(&base.join("upscaler.safetensors")).unwrap();
    let report: UpscalerCatalogReport = v100h3rt::upscale::validate_catalog_shapes(&index).unwrap();
    assert_eq!(report.tensor_count, 322);
    assert_eq!(report.data_bytes, 690_560_432);
    for (pattern, count) in &report.matched {
        let entry = UPSCALER_CATALOG
            .iter()
            .find(|e| e.pattern == *pattern)
            .unwrap();
        assert_eq!(*count, entry.count, "{pattern} 模式计数");
    }
}

/// 负例：形状/精度/张量数不符必须拒绝（带键）。
#[test]
fn catalog_shapes_rejects_mismatch() {
    let tensors = expand_upscaler();

    // 形状不符：conv_in.bias [512] → [513]。
    let mut bad = tensors.clone();
    for (key, _, shape) in bad.iter_mut() {
        if key == "conv_in.bias" {
            *shape = vec![513];
        }
    }
    let base = upscaler_sparse_dir("upscale_bad_shape", &bad);
    let index = Index::open(&base.join("upscaler.safetensors")).unwrap();
    let error = v100h3rt::upscale::validate_catalog_shapes(&index).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor, "形状不符报 Tensor");
    assert_eq!(error.key(), Some("conv_in.bias"));

    // 精度不符：norm_out.weight F16 → F32。
    let mut bad = tensors.clone();
    for (key, dtype, _) in bad.iter_mut() {
        if key == "norm_out.weight" {
            *dtype = DType::F32;
        }
    }
    let base = upscaler_sparse_dir("upscale_bad_dtype", &bad);
    let index = Index::open(&base.join("upscaler.safetensors")).unwrap();
    let error = v100h3rt::upscale::validate_catalog_shapes(&index).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor, "非 F16 报 Tensor");

    // 张量数不符：删一个 → Spec（321）。
    let mut short = tensors.clone();
    short.pop();
    let base = upscaler_sparse_dir("upscale_short", &short);
    let index = Index::open(&base.join("upscaler.safetensors")).unwrap();
    let error = v100h3rt::upscale::validate_catalog_shapes(&index).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec, "张量数 321 报 Spec");
}

/// 小配置（结构参数显式可配）：4 通道、8 隐藏、2 组、3×、
/// in 1 Residual + out 1 Temporal。
fn small_config(resize_time: bool, resize: ResizeKind) -> UpscaleConfig {
    UpscaleConfig {
        scale: 3,
        channels: 4,
        hidden: 8,
        groups: 2,
        epsilon: 1e-5,
        in_blocks: vec![BlockKind::Residual],
        out_blocks: vec![BlockKind::Temporal { kernel: 3 }],
        resize,
        resize_time,
        mean: vec![0.1, -0.2, 0.05, -0.1],
        std: vec![1.0, 1.5, 0.8, 1.2],
        conv_kernel: 3,
        embed_dim: 4,
        slot_norm1: 0,
        slot_conv1: 2,
        slot_conv2: 0,
    }
}

/// 小配置的全部权重键（与 load_upscaler_weights 的键名约定一致）。
fn small_weight_shapes() -> Vec<(String, Vec<usize>)> {
    let h = 8usize;
    let c = 4usize;
    vec![
        ("conv_in.weight", vec![h, c, 3, 3, 3]),
        ("conv_in.bias", vec![h]),
        ("conv_out.weight", vec![c, h, 3, 3, 3]),
        ("conv_out.bias", vec![c]),
        ("norm_out.weight", vec![h]),
        ("norm_out.bias", vec![h]),
        ("embed.0.weight", vec![h, 1]),
        ("embed.0.bias", vec![h]),
        ("embed.2.weight", vec![h, h]),
        ("embed.2.bias", vec![h]),
        ("in_blocks.0.in_layers.0.weight", vec![h]),
        ("in_blocks.0.in_layers.0.bias", vec![h]),
        ("in_blocks.0.in_layers.2.weight", vec![h, h, 3, 3, 3]),
        ("in_blocks.0.in_layers.2.bias", vec![h]),
        ("in_blocks.0.out_norm.weight", vec![h]),
        ("in_blocks.0.out_norm.bias", vec![h]),
        ("in_blocks.0.out_layers.0.weight", vec![h, h, 3, 3, 3]),
        ("in_blocks.0.out_layers.0.bias", vec![h]),
        ("in_blocks.0.emb_layers.0.weight", vec![2 * h, 4]),
        ("in_blocks.0.emb_layers.0.bias", vec![2 * h]),
        ("in_blocks.0.emb_layers.1.weight", vec![2 * h, 4]),
        ("in_blocks.0.emb_layers.1.bias", vec![2 * h]),
        ("out_blocks.0.norm.weight", vec![h]),
        ("out_blocks.0.norm.bias", vec![h]),
        ("out_blocks.0.dwconv.weight", vec![h, 1, 3, 1, 1]),
        ("out_blocks.0.dwconv.bias", vec![h]),
        ("out_blocks.0.pwconv.weight", vec![h, h, 1, 1, 1]),
        ("out_blocks.0.pwconv.bias", vec![h]),
    ]
    .into_iter()
    .map(|(k, s)| (k.to_owned(), s))
    .collect()
}

/// 写小权重 F16 文件（值按 wval 元素序，精确可表示）。
fn small_weights_file(name: &str) -> PathBuf {
    let base = dir(name);
    let tensors: Vec<Tensor> = small_weight_shapes()
        .into_iter()
        .map(|(key, shape)| (key, DType::F16, shape))
        .collect();
    let (header, data_length) = emit_header(&tensors);
    let mut data = vec![0u8; data_length];
    let mut offset = 0usize;
    for (key, _, shape) in &tensors {
        let elements = shape.iter().product::<usize>();
        for element in 0..elements {
            let bits = exact_f16(wval(key.len() * 1000 + element));
            data[offset + element * 2..offset + element * 2 + 2]
                .copy_from_slice(&bits.to_le_bytes());
        }
        offset += elements * 2;
    }
    write_long(&base, "small.safetensors", &header, &data)
}

/// 同一权重表的 f64 值（wval 网格在 f64 下无损，供朴素参考）。
fn small_weights_f64() -> BTreeMap<String, Vec<f64>> {
    let mut out = BTreeMap::new();
    for (key, shape) in small_weight_shapes() {
        let elements = shape.iter().product::<usize>();
        let seed = key.len() * 1000;
        out.insert(key, (0..elements).map(|i| wval(seed + i) as f64).collect());
    }
    out
}

/// 前向形状固定值——[C,F,H,W] → [C,3F,3H,3W]（3× 三轴同扩）。
#[test]
fn forward_shape_pins_3x() {
    let path = small_weights_file("upscale_shape");
    let index = Index::open(&path).unwrap();
    let latent: Vec<f32> = (0..4 * 2 * 2 * 2).map(lval).collect();

    // 时间轴同扩：[4,2,2,2] → [4,6,6,6] = 864。
    let config = small_config(true, ResizeKind::Trilinear);
    let weights = load_upscaler_weights(&index, &config).unwrap();
    let up = Upscaler::new(config.clone(), weights);
    let out = up.forward(&latent, 2, 2, 2).unwrap();
    assert_eq!(out.len(), 4 * 6 * 6 * 6, "3× 三轴同扩形状固定值");
    assert!(out.iter().all(|v| v.is_finite()), "输出必须有限");

    // 时间轴保长（mmh3 2× 版语义）：[4,2,2,2] → [4,2,6,6] = 288。
    let config2 = small_config(false, ResizeKind::Trilinear);
    let weights2 = load_upscaler_weights(&index, &config2).unwrap();
    let up2 = Upscaler::new(config2, weights2);
    let out2 = up2.forward(&latent, 2, 2, 2).unwrap();
    assert_eq!(out2.len(), 4 * 2 * 6 * 6, "时间保长形状固定值");

    // Nearest 插值同形状。
    let config3 = small_config(true, ResizeKind::Nearest);
    let weights3 = load_upscaler_weights(&index, &config3).unwrap();
    let up3 = Upscaler::new(config3, weights3);
    assert_eq!(up3.forward(&latent, 2, 2, 2).unwrap().len(), 864);

    // 长度不符 → Shape。
    let up4 = Upscaler::new(small_config(true, ResizeKind::Trilinear), {
        load_upscaler_weights(&index, &small_config(true, ResizeKind::Trilinear)).unwrap()
    });
    assert_eq!(
        up4.forward(&latent, 2, 2, 3).unwrap_err().kind(),
        Kind::Shape
    );
}

/// f64 朴素参考：与 src/upscale.rs 文档化管线同式（独立嵌套循环实现）。
fn silu64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn conv3d64(
    input: &[f64],
    frames: usize,
    height: usize,
    width: usize,
    in_ch: usize,
    weight: &[f64],
    bias: &[f64],
    out_ch: usize,
    kernel: usize,
    pad: usize,
) -> Vec<f64> {
    let taps = kernel * kernel * kernel;
    let mut out = vec![0f64; frames * height * width * out_ch];
    for t in 0..frames {
        for y in 0..height {
            for x in 0..width {
                for oc in 0..out_ch {
                    let mut acc = bias[oc];
                    for kt in 0..kernel {
                        let tt = (t as isize + kt as isize - pad as isize) as isize;
                        if tt < 0 || tt >= frames as isize {
                            continue;
                        }
                        for ky in 0..kernel {
                            let yy = (y as isize + ky as isize - pad as isize) as isize;
                            if yy < 0 || yy >= height as isize {
                                continue;
                            }
                            for kx in 0..kernel {
                                let xx = (x as isize + kx as isize - pad as isize) as isize;
                                if xx < 0 || xx >= width as isize {
                                    continue;
                                }
                                let tap = (kt * kernel + ky) * kernel + kx;
                                let base = ((tt as usize * height + yy as usize) * width
                                    + xx as usize)
                                    * in_ch;
                                let w_base = oc * in_ch * taps + tap * in_ch;
                                for ic in 0..in_ch {
                                    acc += input[base + ic] * weight[w_base + ic];
                                }
                            }
                        }
                    }
                    out[(t * height + y) * width * out_ch + x * out_ch + oc] = acc;
                }
            }
        }
    }
    out
}

fn group_norm64(
    input: &[f64],
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
    groups: usize,
    weight: &[f64],
    bias: &[f64],
    epsilon: f64,
) -> Vec<f64> {
    let per = channels / groups;
    let pixels = frames * height * width;
    let mut out = vec![0f64; pixels * channels];
    for g in 0..groups {
        let mut mean = 0f64;
        for c in g * per..(g + 1) * per {
            for p in 0..pixels {
                mean += input[p * channels + c];
            }
        }
        mean /= (pixels * per) as f64;
        let mut var = 0f64;
        for c in g * per..(g + 1) * per {
            for p in 0..pixels {
                let d = input[p * channels + c] - mean;
                var += d * d;
            }
        }
        var /= (pixels * per) as f64;
        let inv = 1.0 / (var + epsilon).sqrt();
        for c in g * per..(g + 1) * per {
            for p in 0..pixels {
                out[p * channels + c] =
                    (input[p * channels + c] - mean) * inv * weight[c] + bias[c];
            }
        }
    }
    out
}

fn linear64(weight: &[f64], bias: &[f64], in_dim: usize, input: &[f64]) -> Vec<f64> {
    (0..bias.len())
        .map(|o| {
            bias[o]
                + (0..in_dim)
                    .map(|j| weight[o * in_dim + j] * input[j])
                    .sum::<f64>()
        })
        .collect()
}

fn resize3d64(
    input: &[f64],
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
    scale: usize,
    resize_time: bool,
    kind: ResizeKind,
) -> (Vec<f64>, (usize, usize, usize)) {
    let (tf, th, tw) = (
        if resize_time { frames * scale } else { frames },
        height * scale,
        width * scale,
    );
    let mut out = vec![0f64; tf * th * tw * channels];
    let src = |o: usize, n: usize| -> f64 {
        (((o as f64 + 0.5) / scale as f64 - 0.5).max(0.0)).min((n - 1) as f64)
    };
    for t in 0..tf {
        for y in 0..th {
            for x in 0..tw {
                for c in 0..channels {
                    let (t0f, y0f, x0f) = (
                        src(t, if resize_time { frames } else { tf }),
                        src(y, height),
                        src(x, width),
                    );
                    if kind == ResizeKind::Nearest {
                        let (t0, y0, x0) = (
                            t0f.round() as usize,
                            y0f.round() as usize,
                            x0f.round() as usize,
                        );
                        out[((t * th + y) * tw + x) * channels + c] =
                            input[((t0 * height + y0) * width + x0) * channels + c];
                        continue;
                    }
                    let (t0, y0, x0) = (
                        t0f.floor() as usize,
                        y0f.floor() as usize,
                        x0f.floor() as usize,
                    );
                    let t1 = (t0 + 1).min(if resize_time { frames } else { tf } - 1);
                    let y1 = (y0 + 1).min(height - 1);
                    let x1 = (x0 + 1).min(width - 1);
                    let (dt, dy, dx) = (t0f - t0f.floor(), y0f - y0f.floor(), x0f - x0f.floor());
                    let get = |t: usize, y: usize, x: usize| {
                        input[((t * height + y) * width + x) * channels + c]
                    };
                    let top = get(t0, y0, x0) * (1.0 - dx) + get(t0, y0, x1) * dx;
                    let bot = get(t1, y0, x0) * (1.0 - dx) + get(t1, y0, x1) * dx;
                    let top2 = get(t0, y1, x0) * (1.0 - dx) + get(t0, y1, x1) * dx;
                    let bot2 = get(t1, y1, x0) * (1.0 - dx) + get(t1, y1, x1) * dx;
                    out[((t * th + y) * tw + x) * channels + c] = (top * (1.0 - dy) + top2 * dy)
                        * (1.0 - dt)
                        + (bot * (1.0 - dy) + bot2 * dy) * dt;
                }
            }
        }
    }
    (out, (tf, th, tw))
}

/// f64 朴素参考全管线（与 src/upscale.rs 文档化公式一致）。
fn reference_forward64(
    latent: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    config: &UpscaleConfig,
    weights: &BTreeMap<String, Vec<f64>>,
) -> Vec<f64> {
    let c = config.channels;
    let h = config.hidden;
    let k = config.conv_kernel;
    let pad = (k - 1) / 2;
    let get = |key: &str| weights.get(key).unwrap().clone();
    let plane = frames * height * width;

    // 归一化 → 像素主序。
    let mut rows = vec![0f64; plane * c];
    for ch in 0..c {
        for p in 0..plane {
            rows[p * c + ch] =
                (latent[ch * plane + p] as f64 - config.mean[ch] as f64) / config.std[ch] as f64;
        }
    }

    // 调制 embedding：Linear₂(SiLU(Linear₀(scale − 1)))。
    let e0 = linear64(
        &get("embed.0.weight"),
        &get("embed.0.bias"),
        1,
        &[config.scale as f64 - 1.0],
    );
    let act0: Vec<f64> = e0.iter().map(|v| silu64(*v)).collect();
    let embedding = linear64(&get("embed.2.weight"), &get("embed.2.bias"), h, &act0);

    let mut hidden = conv3d64(
        &rows,
        frames,
        height,
        width,
        c,
        &get("conv_in.weight"),
        &get("conv_in.bias"),
        h,
        k,
        pad,
    );

    // Residual 块。
    let normed = group_norm64(
        &hidden,
        frames,
        height,
        width,
        h,
        config.groups,
        &get("in_blocks.0.in_layers.0.weight"),
        &get("in_blocks.0.in_layers.0.bias"),
        config.epsilon as f64,
    );
    let a: Vec<f64> = normed.iter().map(|v| silu64(*v)).collect();
    let c1 = conv3d64(
        &a,
        frames,
        height,
        width,
        h,
        &get("in_blocks.0.in_layers.2.weight"),
        &get("in_blocks.0.in_layers.2.bias"),
        h,
        k,
        pad,
    );
    let act1: Vec<f64> = embedding.iter().map(|v| silu64(*v)).collect();
    let modulation = linear64(
        &get("in_blocks.0.emb_layers.1.weight"),
        &get("in_blocks.0.emb_layers.1.bias"),
        config.embed_dim,
        &act1,
    );
    let (s, sh) = modulation.split_at(h);
    let w2: Vec<f64> = (0..h)
        .map(|i| get("in_blocks.0.out_norm.weight")[i] * (1.0 + s[i]))
        .collect();
    let b2: Vec<f64> = (0..h)
        .map(|i| get("in_blocks.0.out_norm.bias")[i] * (1.0 + s[i]) + sh[i])
        .collect();
    let normed2 = group_norm64(
        &c1,
        frames,
        height,
        width,
        h,
        config.groups,
        &w2,
        &b2,
        config.epsilon as f64,
    );
    let b: Vec<f64> = normed2.iter().map(|v| silu64(*v)).collect();
    let c2 = conv3d64(
        &b,
        frames,
        height,
        width,
        h,
        &get("in_blocks.0.out_layers.0.weight"),
        &get("in_blocks.0.out_layers.0.bias"),
        h,
        k,
        pad,
    );
    hidden = hidden.iter().zip(c2.iter()).map(|(u, v)| u + v).collect();

    // 三轴 ×3（trilinear / nearest）。
    let (enlarged, (frames2, height2, width2)) = resize3d64(
        &hidden,
        frames,
        height,
        width,
        h,
        config.scale,
        config.resize_time,
        config.resize,
    );

    // Temporal 块（每通道独立核，标准 depthwise）。
    let normed = group_norm64(
        &enlarged,
        frames2,
        height2,
        width2,
        h,
        config.groups,
        &get("out_blocks.0.norm.weight"),
        &get("out_blocks.0.norm.bias"),
        config.epsilon as f64,
    );
    let a: Vec<f64> = normed.iter().map(|v| silu64(*v)).collect();
    let kernel = 3usize;
    let dpad = kernel / 2;
    let hw = height2 * width2;
    let mut dw = vec![0f64; a.len()];
    for ch in 0..h {
        for t in 0..frames2 {
            for p in 0..hw {
                let mut acc = get("out_blocks.0.dwconv.bias")[ch];
                for j in 0..kernel {
                    let tt = t as isize + j as isize - dpad as isize;
                    if tt < 0 || tt >= frames2 as isize {
                        continue;
                    }
                    let idx = ((tt as usize) * hw + p) * h + ch;
                    acc += get("out_blocks.0.dwconv.weight")[ch * kernel + j] * a[idx];
                }
                dw[(t * hw + p) * h + ch] = acc;
            }
        }
    }
    let pw = conv3d64(
        &dw,
        frames2,
        height2,
        width2,
        h,
        &get("out_blocks.0.pwconv.weight"),
        &get("out_blocks.0.pwconv.bias"),
        h,
        1,
        0,
    );
    hidden = enlarged.iter().zip(pw.iter()).map(|(u, v)| u + v).collect();

    // GN + SiLU → conv_out → 反归一化 → 通道主序。
    let normalized = group_norm64(
        &hidden,
        frames2,
        height2,
        width2,
        h,
        config.groups,
        &get("norm_out.weight"),
        &get("norm_out.bias"),
        config.epsilon as f64,
    );
    let activated: Vec<f64> = normalized.iter().map(|v| silu64(*v)).collect();
    let output = conv3d64(
        &activated,
        frames2,
        height2,
        width2,
        h,
        &get("conv_out.weight"),
        &get("conv_out.bias"),
        c,
        k,
        pad,
    );
    let plane2 = frames2 * height2 * width2;
    let mut out = vec![0f64; c * plane2];
    for ch in 0..c {
        for p in 0..plane2 {
            out[ch * plane2 + p] =
                output[p * c + ch] * config.std[ch] as f64 + config.mean[ch] as f64;
        }
    }
    out
}

/// f32 主机参考 vs f64 朴素参考 rel-L2 固定死（f32 累加舍入容忍）。
#[test]
fn forward_matches_f64_reference() {
    let path = small_weights_file("upscale_f64");
    let index = Index::open(&path).unwrap();
    let latent: Vec<f32> = (0..4 * 2 * 2 * 2).map(lval).collect();
    let weights64 = small_weights_f64();

    for (resize_time, name) in [(true, "trilinear-time"), (false, "trilinear-notime")] {
        let config = small_config(resize_time, ResizeKind::Trilinear);
        let up = Upscaler::new(
            config.clone(),
            load_upscaler_weights(&index, &config).unwrap(),
        );
        let got = up.forward(&latent, 2, 2, 2).unwrap();
        let want = reference_forward64(&latent, 2, 2, 2, &config, &weights64);
        assert_eq!(got.len(), want.len(), "{name} 形状一致");
        let mut diff = 0.0f64;
        let mut norm = 0.0f64;
        for (g, w) in got.iter().zip(&want) {
            let d = *g as f64 - *w;
            diff += d * d;
            norm += *w * *w;
        }
        let rel = diff.sqrt() / norm.sqrt();
        eprintln!("{name} rel-L2 = {rel:.3e}");
        assert!(rel < 1e-5, "{name} rel-L2 {rel:.3e} 超出 f32 舍入容忍");
    }

    // Nearest 一版（最近邻无插值加权）。
    let config = small_config(true, ResizeKind::Nearest);
    let up = Upscaler::new(
        config.clone(),
        load_upscaler_weights(&index, &config).unwrap(),
    );
    let got = up.forward(&latent, 2, 2, 2).unwrap();
    let want = reference_forward64(&latent, 2, 2, 2, &config, &weights64);
    assert_eq!(got.len(), want.len());
    let mut diff = 0.0f64;
    let mut norm = 0.0f64;
    for (g, w) in got.iter().zip(&want) {
        let d = *g as f64 - *w;
        diff += d * d;
        norm += *w * *w;
    }
    let rel = diff.sqrt() / norm.sqrt();
    eprintln!("nearest rel-L2 = {rel:.3e}");
    assert!(rel < 1e-5, "nearest rel-L2 {rel:.3e} 超出 f32 舍入容忍");
    assert!(got.iter().all(|v| v.is_finite()));
}

/// 调制折入仿射 vs 直接式（f64）。
#[test]
fn modulated_affine_matches_closed_form() {
    use v100h3rt::upscale::modulated_affine;
    let w: Vec<f32> = (0..8).map(|i| wval(i + 500)).collect();
    let b: Vec<f32> = (0..8).map(|i| wval(i + 600)).collect();
    let s: Vec<f32> = (0..8).map(|i| wval(i + 700)).collect();
    let sh: Vec<f32> = (0..8).map(|i| wval(i + 800)).collect();
    let (wp, bp) = modulated_affine(&w, &b, &s, &sh).unwrap();
    for i in 0..8 {
        let expect_w = (w[i] as f64 * (1.0 + s[i] as f64)) as f32;
        let expect_b = (b[i] as f64 * (1.0 + s[i] as f64) + sh[i] as f64) as f32;
        assert!((wp[i] as f64 - expect_w as f64).abs() <= 1e-30, "w' 折入式");
        assert!((bp[i] as f64 - expect_b as f64).abs() <= 1e-30, "b' 折入式");
    }
    // 长度不一致 → Shape。
    assert_eq!(
        modulated_affine(&w, &b, &s, &[0.0; 7]).unwrap_err().kind(),
        Kind::Shape
    );
}

/// 配置校验负例（`check` 为内部校验，经 `forward` 入口触发）。
#[test]
fn upscale_config_validation() {
    let path = small_weights_file("upscale_cfg");
    let index = Index::open(&path).unwrap();
    let latent: Vec<f32> = (0..4 * 2 * 2 * 2).map(lval).collect();

    for (config, what) in [
        (
            {
                let mut c = small_config(true, ResizeKind::Trilinear);
                c.groups = 3;
                c
            },
            "组数不整除隐藏宽度",
        ),
        (
            {
                let mut c = small_config(true, ResizeKind::Trilinear);
                c.std[0] = 0.0;
                c
            },
            "std 含 0",
        ),
        (
            {
                let mut c = small_config(true, ResizeKind::Trilinear);
                c.in_blocks.clear();
                c
            },
            "块表为空",
        ),
        (
            {
                let mut c = small_config(true, ResizeKind::Trilinear);
                c.scale = 0;
                c
            },
            "倍率为 0",
        ),
        (
            {
                let mut c = small_config(true, ResizeKind::Trilinear);
                c.mean.pop();
                c
            },
            "mean 长度不符",
        ),
    ] {
        let weights =
            load_upscaler_weights(&index, &small_config(true, ResizeKind::Trilinear)).unwrap();
        let up = Upscaler::new(config, weights);
        assert_eq!(
            up.forward(&latent, 2, 2, 2).unwrap_err().kind(),
            Kind::Spec,
            "{what}"
        );
    }
}

/// 权重加载负例（键缺失 / 形状不符）。
#[test]
fn load_upscaler_weights_negatives() {
    let config = small_config(true, ResizeKind::Trilinear);

    // 键缺失：删掉 embed.2.bias。
    let base = dir("upscale_missing_key");
    let tensors: Vec<Tensor> = small_weight_shapes()
        .into_iter()
        .filter(|(k, _)| k != "embed.2.bias")
        .map(|(key, shape)| (key, DType::F16, shape))
        .collect();
    let (header, data_length) = emit_header(&tensors);
    write_long(
        &base,
        "missing.safetensors",
        &header,
        &vec![0u8; data_length],
    );
    let index = Index::open(&base.join("missing.safetensors")).unwrap();
    let error = load_upscaler_weights(&index, &config).unwrap_err();
    assert_eq!(error.kind(), Kind::MissingKey);
    assert_eq!(error.key(), Some("embed.2.bias"));

    // 形状不符：conv_out.weight [4,8,3,3,3] → [4,8,3,3,2]。
    let base = dir("upscale_bad_shape_w");
    let tensors: Vec<Tensor> = small_weight_shapes()
        .into_iter()
        .map(|(key, mut shape)| {
            if key == "conv_out.weight" {
                shape[4] = 2;
            }
            (key, DType::F16, shape)
        })
        .collect();
    let (header, data_length) = emit_header(&tensors);
    write_long(
        &base,
        "badshape.safetensors",
        &header,
        &vec![0u8; data_length],
    );
    let index = Index::open(&base.join("badshape.safetensors")).unwrap();
    let error = load_upscaler_weights(&index, &config).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert_eq!(error.key(), Some("conv_out.weight"));
}

/// 源网格 → 3× 目标网格的坐标与时间对齐表固定值。
#[test]
fn grid_map_pins() {
    // k=0 档位：F=5、T_v=2、T_a=round(40·5/24)=8。
    let source = LatentGrid::from_k(0, 16, 16);
    assert_eq!(
        (
            source.frames,
            source.latent_frames,
            source.audio_latent_frames
        ),
        (5, 2, 8)
    );
    let map = UpscaleGridMap::new(source, 3);

    // 目标网格：视频 latent 三轴 ×3、音频不变。
    let target = map.target();
    assert_eq!(
        (
            target.frames,
            target.latent_frames,
            target.latent_h,
            target.latent_w
        ),
        (15, 6, 48, 48)
    );
    assert_eq!(target.audio_latent_frames, 8, "音频 latent 不上采样");

    // 目标切片 → 源切片 (j, r) = (u/3, u%3)。
    assert_eq!(map.src_slice_of_target(0).unwrap(), (0, 0));
    assert_eq!(map.src_slice_of_target(1).unwrap(), (0, 1));
    assert_eq!(map.src_slice_of_target(5).unwrap(), (1, 2));
    assert_eq!(
        map.src_slice_of_target(6).unwrap_err().kind(),
        Kind::Spec,
        "切片越界"
    );

    // 目标切片时间区间：D = 5/24 s，6 片均分 → 每片 5/144 s。
    let (a, b) = map.target_time_range(0).unwrap();
    assert!((a - 0.0).abs() < 1e-12);
    assert!((b - 5.0 / 144.0).abs() < 1e-12);
    let (a, b) = map.target_time_range(5).unwrap();
    assert!((a - 25.0 / 144.0).abs() < 1e-12);
    assert!((b - 30.0 / 144.0).abs() < 1e-12);

    // 目标帧 → 源切片：min(⌊f·T_v/F⌋, T_v−1)。
    assert_eq!(map.frame_to_src_slice(0).unwrap(), 0);
    assert_eq!(map.frame_to_src_slice(4).unwrap(), 1);
    assert_eq!(map.frame_to_src_slice(14).unwrap(), 1);
    assert_eq!(
        map.frame_to_src_slice(15).unwrap_err().kind(),
        Kind::Spec,
        "帧越界"
    );

    // 目标切片的源音频帧区间（公共时间原点，均匀切分）。
    assert_eq!(map.audio_frames_for_target_slice(0).unwrap(), 0..2);
    assert_eq!(map.audio_frames_for_target_slice(5).unwrap(), 6..8);
    // 采样区间（每 latent 帧 800 采样）。
    assert_eq!(map.audio_samples_for_target_slice(0).unwrap(), 0..1600);
    assert_eq!(map.audio_samples_for_target_slice(5).unwrap(), 4800..6400);

    // 档位构造：for_request(120) → k=7、F=124、T_v=37、T_a=207。
    let grid = LatentGrid::for_request(120, 24, 24);
    assert_eq!(
        (grid.frames, grid.latent_frames, grid.audio_latent_frames),
        (124, 37, 207)
    );
    // from_k(1)：F=22、T_v=7、T_a=37。
    let grid = LatentGrid::from_k(1, 24, 24);
    assert_eq!(
        (grid.frames, grid.latent_frames, grid.audio_latent_frames),
        (22, 7, 37)
    );
    // for_request(5) → k=0。
    let grid = LatentGrid::for_request(5, 24, 24);
    assert_eq!((grid.frames, grid.latent_frames), (5, 2));
}
