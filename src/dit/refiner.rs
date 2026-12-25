//! 文本细化。
//!
//! `refine_text`：condition_proj（带 bias）→ 每层 refiner（RMSNorm → 双向注意力
//! （无 RoPE，Q/K 逐头 RMSNorm）→ 普通残差 → RMSNorm → FFN → 普通残差）→
//! 最终 RMSNorm，输出文本状态 [L, hidden]。
//!
//! refiner 无 AdaLN 调制门、无 RoPE；残差是普通相加，不带门控。
//! 结果缓存属于引擎层，本项每次前向现算。

use crate::config::ModelSpec;
use crate::dit::model::{Weights, feed_forward, linear, rms_norm, self_attention};
use crate::error::{Error, Result};

/// 文本条件 → 文本状态 [L, hidden]。
///
/// `context` 为行主序 [L, text_dim]，L 由元素数推出。注意力为双向（所有 token
/// 互相可见），Q/K 逐头 RMSNorm，无 RoPE。
/// 错误条件：context 元素数不是 text_dim 的倍数；缺权重。
pub fn refine_text(weights: &Weights, spec: &ModelSpec, context: &[f32]) -> Result<Vec<f32>> {
    let hidden = spec.hidden;
    if spec.text_dim == 0 || context.len() % spec.text_dim != 0 {
        return Err(Error::shape(format!(
            "context 元素数 {} 不是 text_dim {} 的倍数",
            context.len(),
            spec.text_dim
        )));
    }
    let mut states = linear(
        context,
        weights.get("condition_proj.weight")?,
        Some(weights.get("condition_proj.bias")?),
        spec.text_dim,
        hidden,
    );
    for layer in 0..spec.refiner_layers {
        let prefix = format!("token_refiner.blocks.{layer}");
        let mut normalized = states.to_vec();
        rms_norm(
            &mut normalized,
            hidden,
            weights.get(&format!("{prefix}.norm1.weight"))?,
        );
        let attended = self_attention(&normalized, weights, &prefix, spec, None)?;
        for (value, &delta) in states.iter_mut().zip(&attended) {
            *value += delta;
        }
        let mut normalized = states.to_vec();
        rms_norm(
            &mut normalized,
            hidden,
            weights.get(&format!("{prefix}.norm2.weight"))?,
        );
        let mixed = feed_forward(&normalized, weights, &prefix, spec)?;
        for (value, &delta) in states.iter_mut().zip(&mixed) {
            *value += delta;
        }
    }
    rms_norm(
        &mut states,
        hidden,
        weights.get("token_refiner.final_norm.weight")?,
    );
    Ok(states)
}
