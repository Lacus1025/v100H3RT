//! Qwen3-VL-32B 视觉塔。逻辑卡 0 逐层运行，双帧块之间隔离注意力。
//! 输入已按 2×2 组连续排布，主 merger 在合并前归一化，DeepStack 在合并后归一化。
use super::{
    display::{PATCH_VALUES, PatchMeta, VisionGrid},
    gpu::*,
    vision::{VisionConfig, VisionFeatures, linspace, position_embedding_row},
};
use crate::{
    error::Result,
    ops::linear::{add_bias, linear},
    vae::gpu::{DevTensor, VaeDevice},
    weights::load::f16_to_f32_bits,
};

pub(crate) fn encode(
    w: &VisionWeightsF16,
    patches: &[f32],
    meta: &[PatchMeta],
    grid: &VisionGrid,
) -> Result<VisionFeatures> {
    let c = VisionConfig::catalog();
    let d = VaeDevice::new(0)?;
    let s = d.compute();
    let n = meta.len();
    let h = c.hidden;
    let upload = |v: &[u16]| d.upload_bytes("ViT 权重", super::gpu::by16(v));
    let alloc = |len: usize| d.alloc("ViT 激活", 2 * len);
    let project = |x: &DevTensor, weight: &[u16], bias: &[u16], rows: usize| -> Result<DevTensor> {
        let out = bias.len();
        let y = alloc(rows * out)?;
        let matrix = upload(weight)?;
        let b = upload(bias)?;
        linear(
            &x.view(),
            &matrix.view(),
            &y.view(),
            rows,
            out,
            weight.len() / out,
            s,
        )?;
        add_bias(&y.view(), &b.view(), rows, out, s)?;
        Ok(y)
    };
    let norm = |x: &DevTensor, weight: &[u16], bias: &[u16]| -> Result<DevTensor> {
        let y = alloc(n * h)?;
        layernorm_bias(
            &x.view(),
            &upload(weight)?.view(),
            &upload(bias)?.view(),
            &y.view(),
            n * h / weight.len(),
            weight.len(),
            c.ln_eps,
            s,
        )?;
        Ok(y)
    };
    let mlp = |x: &DevTensor,
               w1: &[u16],
               b1: &[u16],
               w2: &[u16],
               b2: &[u16],
               rows: usize,
               tanh: bool|
     -> Result<DevTensor> {
        let y = project(x, w1, b1, rows)?;
        let a = alloc(rows * b1.len())?;
        gelu(&y.view(), &a.view(), rows * b1.len(), tanh, s)?;
        project(&a, w2, b2, rows)
    };
    let merge = |x: &DevTensor, m: &VisionMergerF16| -> Result<Vec<f32>> {
        let y = norm(x, &m.norm, &m.norm_bias)?;
        let z = mlp(&y, &m.fc1, &m.fc1_bias, &m.fc2, &m.fc2_bias, n / 4, false)?;
        d.sync_compute()?;
        d.download_f16("视觉特征", &z)
    };
    let table = w
        .pos_embed
        .iter()
        .copied()
        .map(f16_to_f32_bits)
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    let rows = linspace((c.pos_grid - 1) as f32, grid.height);
    let cols = linspace((c.pos_grid - 1) as f32, grid.width);
    let mut pos = Vec::with_capacity(n * h);
    let mut angles = Vec::with_capacity(n * c.head_dim / 2);
    let freq = super::mrope::inverse_frequencies(c.head_dim / 4, c.rotary_theta as f64);
    for p in meta {
        pos.extend(position_embedding_row(&table, &c, rows[p.row], cols[p.col]));
        for coord in [p.row, p.col] {
            angles.extend(freq.iter().map(|f| coord as f32 * f));
        }
    }
    let angles = d.upload_f32("视觉 RoPE", &angles)?;
    let blocks = n / grid.patches();
    let cu = d.upload_i32(
        "视觉块边界",
        &(0..=blocks)
            .map(|i| (i * grid.patches()) as i32)
            .collect::<Vec<_>>(),
    )?;
    debug_assert_eq!(patches.len(), n * PATCH_VALUES);
    let x = project(
        &d.upload_f16("视觉 patch", patches)?,
        &w.patch_proj,
        &w.patch_bias,
        n,
    )?;
    let hidden = alloc(n * h)?;
    d.add(&x, &d.upload_f16("视觉位置", &pos)?, &hidden, n * h)?;
    let mut deepstack = Vec::new();
    for (layer, b) in w.blocks.iter().enumerate() {
        let y = norm(&hidden, &b.norm1, &b.norm1_bias)?;
        let q = project(&y, &b.q, &b.q_bias, n)?;
        let k = project(&y, &b.k, &b.k_bias, n)?;
        let v = project(&y, &b.v, &b.v_bias, n)?;
        for t in [&q, &k] {
            mrope_rotate(
                &t.view(),
                &angles.view(),
                n,
                c.heads,
                c.head_dim,
                c.head_dim / 2,
                s,
            )?;
        }
        let a = alloc(n * h)?;
        vit_sdpa(
            &q.view(),
            &k.view(),
            &v.view(),
            &cu.view(),
            &a.view(),
            n,
            blocks,
            c.heads,
            c.head_dim,
            1.0 / (c.head_dim as f32).sqrt(),
            s,
        )?;
        let delta = project(&a, &b.proj, &b.proj_bias, n)?;
        let mid = alloc(n * h)?;
        d.add(&hidden, &delta, &mid, n * h)?;
        let y = norm(&mid, &b.norm2, &b.norm2_bias)?;
        let delta = mlp(&y, &b.fc1, &b.fc1_bias, &b.fc2, &b.fc2_bias, n, true)?;
        d.add(&mid, &delta, &hidden, n * h)?;
        // comfy/text_encoders/qwen3vl.py QWEN3VL_VISION["qwen3vl_32b"]
        if [8, 16, 24].contains(&layer) {
            deepstack.push(merge(&hidden, &w.deepstack[deepstack.len()])?);
        }
    }
    Ok(VisionFeatures {
        base: merge(&hidden, &w.merger)?,
        deepstack,
        tokens: n / 4,
        token_meta: meta
            .iter()
            .step_by(4)
            .map(|p| (p.timestamp, p.row / 2, p.col / 2))
            .collect(),
    })
}
