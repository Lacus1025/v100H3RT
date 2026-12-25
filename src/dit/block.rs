//! 主干层。
//!
//! `forward`：注意力支路 → FFN 支路，各为「RMSNorm → 调制 M → 子层 → 门控残差」。
//! M(x, s, c) = RMSNorm(x) ⊙ (1 + c) + s。
//!
//! 调制表：adaln_proj.linear（权重 [3×6×hidden, rank]、bias [3×6×hidden]）把
//! time_embedding [n_t, rank] 线性映射为 [n_t, 3×6×hidden] 行主序，按
//! [时间步][模态][chunk][hidden] 解读；每 token 取 rows[token] 行（时间步索引 ×
//! 3 + 模态，来自 PackedLayout::modulation_rows）。六个 chunk 依次是：attn
//! shift、attn scale、attn gate、ffn shift、ffn scale、ffn gate。

use crate::config::ModelSpec;
use crate::dit::model::{Weights, feed_forward, linear, rms_norm, self_attention, vector};
use crate::error::{Error, Result};

/// 执行一个主干层，返回更新后的 hidden [T, hidden]（供 trace 与下一层）。
///
/// - `hidden` [T, hidden] 本层输入；
/// - `rows` 每 token 的调制行，长度 T；
/// - `angles` 旋转角度 [T, 3×rope_frequencies]；
/// - `time_embedding` 时间嵌入坐标 [n_t, rank]。
///
/// FFN 支路的输入是注意力支路更新后的残差。
/// 错误条件：token 数与 rows/angles 不符；缺权重。
pub fn forward(
    weights: &Weights,
    spec: &ModelSpec,
    layer: usize,
    hidden: &[f32],
    rows: &[usize],
    angles: &[f32],
    time_embedding: &[f32],
) -> Result<Vec<f32>> {
    let hidden_width = spec.hidden;
    let tokens = hidden.len() / hidden_width;
    if rows.len() != tokens {
        return Err(Error::shape(format!(
            "层 {layer}：调制行 {} 与 token 数 {tokens} 不符",
            rows.len()
        )));
    }
    let rope_per_token = 3 * spec.rope_frequencies;
    if angles.len() != tokens * rope_per_token {
        return Err(Error::shape(format!(
            "层 {layer}：旋转角度 {} 与 token 数 {tokens} × 每 token 角度 {rope_per_token} 不符",
            angles.len()
        )));
    }
    let prefix = format!("blocks.{layer}");
    let modulation = linear(
        time_embedding,
        weights.get(&format!("{prefix}.adaln_proj.linear.weight"))?,
        Some(weights.get(&format!("{prefix}.adaln_proj.linear.bias"))?),
        spec.adaln_rank,
        3 * 6 * hidden_width,
    );

    // 注意力支路。
    let mut normalized = hidden.to_vec();
    rms_norm(
        &mut normalized,
        hidden_width,
        weights.get(&format!("{prefix}.norm1.weight"))?,
    );
    modulate(&mut normalized, &modulation, rows, 0, 1, hidden_width);
    let attended = self_attention(&normalized, weights, &prefix, spec, Some(angles))?;
    let mut updated = hidden.to_vec();
    add_gated(&mut updated, &attended, &modulation, rows, 2, hidden_width);

    // FFN 支路：输入是更新后的残差。
    let mut normalized = updated.to_vec();
    rms_norm(
        &mut normalized,
        hidden_width,
        weights.get(&format!("{prefix}.norm2.weight"))?,
    );
    modulate(&mut normalized, &modulation, rows, 3, 4, hidden_width);
    let mixed = feed_forward(&normalized, weights, &prefix, spec)?;
    add_gated(&mut updated, &mixed, &modulation, rows, 5, hidden_width);

    Ok(updated)
}

/// x ← x ⊙ (1 + scale) + shift，逐 token 取自己的行。
fn modulate(
    x: &mut [f32],
    values: &[f32],
    rows: &[usize],
    shift_chunk: usize,
    scale_chunk: usize,
    hidden_width: usize,
) {
    for (token, row) in x.chunks_exact_mut(hidden_width).enumerate() {
        let row_index = rows[token];
        let shift = vector(values, row_index, 6, shift_chunk, hidden_width);
        let scale = vector(values, row_index, 6, scale_chunk, hidden_width);
        for index in 0..hidden_width {
            row[index] = row[index] * (1.0 + scale[index]) + shift[index];
        }
    }
}

/// x += delta ⊙ gate，逐 token 取自己的门控 chunk 行。
fn add_gated(
    x: &mut [f32],
    delta: &[f32],
    values: &[f32],
    rows: &[usize],
    gate_chunk: usize,
    hidden_width: usize,
) {
    for ((token, row), delta_row) in x
        .chunks_exact_mut(hidden_width)
        .enumerate()
        .zip(delta.chunks_exact(hidden_width))
    {
        let gate = vector(values, rows[token], 6, gate_chunk, hidden_width);
        for index in 0..hidden_width {
            row[index] += delta_row[index] * gate[index];
        }
    }
}
