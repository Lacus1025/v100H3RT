//! 交错 MRoPE 角度表与旋转。
//!
//! mmh3 没有语言模型侧的 MRoPE 实现（其 vision.rs 只有视觉塔的二维旋转），
//! 本模块按 生成管线「DeepStack 与交错 MRoPE」实现：位置值按
//! 时间/高/宽三轴交错排入头维前缀。轴约定与 `src/dit/layout.rs` 的
//! `rope_angles`（时间、高、宽依次）保持一致，但为独立实现：
//!
//! - 角度表 `[tokens, 3 × freqs]` f32：每 token 依次是时间轴
//!   `t·f[0..n]`、高轴 `h·f[0..n]`、宽轴 `w·f[0..n]`；
//! - 旋转公式 $q_i' = q_i\cos\theta_i - q_{i+\mathrm{half}}\sin\theta_i$，
//!   $\mathrm{half} = 3n$，配对 $(i, i+\mathrm{half})$（i < half）；
//!   第 i 对的角度取表内第 i 个值，即 i < n 对用时间轴、n..2n 对用高轴、
//!   2n..3n 对用宽轴；
//! - 头维前缀 `6n` 参与旋转，尾部 `head_dim − 6n` 维与 V 原样；
//!   真实 Qwen3（头维 128）的频率数与频率表参数待对照模型 config 与
//!   服务器源码，本模块只定形状与轴约定。
//!
//! 视频时间戳驱动时间轴坐标：由 [crate::text::bpe::PromptTokens::positions]
//! 给出整数 (时间, 高, 宽)；坐标先转 f32 再乘频率（与
//! `PackedLayout::rope_angles` 同口径）。
//!
//! 约束：角度表与旋转都是纯函数，无状态；频率数 n 必须使 `6n ≤ head_dim`。
//! 错误条件：角度表长度不是 token 数 × 3n；头维小于旋转前缀。

/// 标准 RoPE 逆频率表：$f_j = \mathrm{base}^{-2j/(2n)}$，j = 0..n，
/// 每轴视为独立 2n 维头（三轴均分头维前缀）。
pub fn inverse_frequencies(freqs: usize, base: f64) -> Vec<f32> {
    (0..freqs)
        .map(|index| (base.powf(-(2.0 * index as f64) / (2.0 * freqs as f64))) as f32)
        .collect()
}

/// 角度表 `[tokens, 3 × freqs]`：时间、高、宽三轴依次，
/// 每轴 `坐标(转 f32) × 频率`。
///
/// `positions` 逐 token (时间, 高, 宽) 坐标（f32，可取任意有限值）；
/// `inverse_frequencies` 长度 n，输出长度 = tokens × 3n。
pub fn angles(positions: &[[f32; 3]], inverse_frequencies: &[f32]) -> Vec<f32> {
    let mut output = Vec::with_capacity(positions.len() * 3 * inverse_frequencies.len());
    for [time, height, width] in positions {
        for &coordinate in [time, height, width].iter() {
            for &frequency in inverse_frequencies {
                output.push(coordinate * frequency);
            }
        }
    }
    output
}

/// 每 token 每头对维度 (i, i + 3n)（i < 3n）按角度
/// `angles[token·3n + i]` 原地旋转；尾部 `head_dim − 6n` 维不变。
///
/// `x` 为 `[tokens, heads × head_dim]`；轴约定与
/// `PackedLayout::rope_angles` 一致（时间、高、宽依次）。V 不旋转。
///
/// 错误条件：`x` 长度不是 heads×head_dim 的整数倍；头维小于 6n。
pub fn apply(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    angles: &[f32],
) -> Result<(), crate::error::Error> {
    use crate::error::Error;
    if heads == 0 || head_dim == 0 {
        return Err(Error::shape("旋转的头的数量为 0"));
    }
    let tokens = x.len() / (heads * head_dim);
    if tokens == 0 || x.len() != tokens * heads * head_dim {
        return Err(Error::shape(format!(
            "旋转输入 {} 不是 {}×{} 的整数倍",
            x.len(),
            heads,
            head_dim
        )));
    }
    let per_token = angles.len() / tokens;
    if angles.len() != tokens * per_token || per_token == 0 {
        return Err(Error::shape(format!(
            "角度 {} 与 token 数 {tokens} 不整除",
            angles.len()
        )));
    }
    let half = per_token;
    if 2 * half > head_dim {
        return Err(Error::shape(format!(
            "旋转前缀 {} 超过头维 {head_dim}",
            2 * half
        )));
    }
    for (token, token_data) in x.chunks_exact_mut(heads * head_dim).enumerate() {
        for head in token_data.chunks_exact_mut(head_dim) {
            for (pair, &angle) in angles[token * half..(token + 1) * half].iter().enumerate() {
                let (sine, cosine) = angle.sin_cos();
                let (first, second) = (head[pair], head[pair + half]);
                head[pair] = first * cosine - second * sine;
                head[pair + half] = first * sine + second * cosine;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_lays_axes_in_order() {
        let freqs = inverse_frequencies(2, 100.0);
        assert_eq!(freqs, vec![1.0, 0.1]);
        let table = angles(&[[2.0, 3.0, 5.0]], &freqs);
        assert_eq!(table, vec![2.0, 0.2, 3.0, 0.3, 5.0, 0.5]);
    }

    #[test]
    fn rotation_pairs_and_tail_unchanged() {
        // head_dim 8，n = 1：前缀 6 维旋转，尾 2 维原样。
        let mut head = vec![1.0, 0.0, 0.0, 1.0, 2.0, 3.0, 7.0, 9.0];
        // 角度：t=π/2（前 1 对）、h=0、w=0 → 只旋转第一对 (0, 3)。
        let angles = vec![std::f32::consts::FRAC_PI_2, 0.0, 0.0];
        apply(&mut head, 1, 8, &angles).unwrap();
        let expected = vec![-1.0, 0.0, 0.0, 1.0, 2.0, 3.0, 7.0, 9.0];
        for (a, b) in head.iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn rejects_prefix_wider_than_head() {
        let mut head = vec![0.0f32; 8];
        let angles = vec![0.0f32; 4]; // half=4 → 前缀 8 > 8? 等于，应通过
        assert!(apply(&mut head, 1, 8, &angles).is_ok());
        let angles = vec![0.0f32; 5]; // half=5 → 前缀 10 > 8
        assert!(apply(&mut head, 1, 8, &angles).is_err());
    }
}
