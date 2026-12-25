//! 拆头与旋转。
//!
//! `prepare_qkv`：把融合 QKV 投影结果按 token 拆成三个连续数组，
//! Q/K 每头 RMSNorm（FP32 统计、`eps` 按层传）后做旋转：
//!
//! - 旋转前缀为 `2·rope_half` 维，`rope_half = 3 × 频率数`
//!   （真实规格频率 16 → 前缀 96 维、头维 128）；
//! - 按对 `(i, i+rope_half)`（`i < rope_half`）旋转，角度为
//!   `angles[t, i]`（FP32，轴主序：3 个坐标 × 频率数，
//!   与 mmh3 `apply_rope` 一致）；
//! - 尾维 `[2·rope_half, head_dim)` 与 V 原样保留。
//!
//! 注意：融合 QKV 的行跨度为 `3·heads·head_dim`，拆段不能只移动
//! 三个基址。已有二维视觉 RoPE 不是 H3 的
//! 三维旋转，不得复用。
//!
//! 1CatRT 库无对应算子，需 H3 补充内核（`native/sm70/qk_rope.cu`，
//! 尚未构建，ABI 见 `ffi::bindings::H3rtQkvSplitQkRopeDesc`）。
//! 默认构建下只做参数校验并返回“无 GPU 后端”错误。

use crate::error::{Error, Result};
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::check_dims;
use crate::runtime::ffi::{FP16_BYTES, FP32_BYTES};
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// 每 token 的坐标数（时间/高/宽，mmh3 `positions: [f64; 3]`）。
pub const ROPE_AXES: usize = 3;

/// 拆分 QKV + Q/K 按头 RMSNorm + 旋转。
///
/// 形状/布局（行主序、设备端）：
/// - `qkv`: `[tokens, 3·heads·head_dim]` FP16（融合投影，
///   每 token 前段 Q、中段 K、后段 V）；
/// - `q_norm/k_norm`: `[head_dim]` FP16；
/// - `angles`: `[tokens, 3·freqs]` FP32（轴主序）；
/// - `q/k/v`: `[tokens, heads, head_dim]` FP16。
/// 单位：元素数；`eps` 为 RMS 统计偏置。
/// 所有权：缓冲由调用方持有；本函数在 `stream` 上入队。
/// 错误条件：维度为零；前缀超过头维；字节数不符；不同设备；默认构建。
pub fn prepare_qkv(
    qkv: &DeviceSlice,
    q_norm: &DeviceSlice,
    k_norm: &DeviceSlice,
    angles: &DeviceSlice,
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rope_half: usize,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    if tokens == 0 || heads == 0 || head_dim == 0 {
        return Err(Error::shape(format!(
            "prepare_qkv: 维度必须为正（tokens={tokens}, heads={heads}, head_dim={head_dim}）"
        )));
    }
    if rope_half == 0 {
        return Err(Error::shape("prepare_qkv: rope_half 必须为正（3×频率数）"));
    }
    if 2 * rope_half > head_dim {
        return Err(Error::shape(format!(
            "prepare_qkv: 旋转前缀 {} 超过头维 {head_dim}",
            2 * rope_half
        )));
    }
    if rope_half % ROPE_AXES != 0 {
        return Err(Error::shape(format!(
            "prepare_qkv: rope_half {rope_half} 不是 {ROPE_AXES} 的倍数（应为 3×频率数）"
        )));
    }
    let inner = heads * head_dim;
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize], bpe: usize| {
        let expected = check_dims(name, dims, bpe)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect("qkv", qkv, &[tokens, 3 * inner], FP16_BYTES)?;
    expect("q_norm", q_norm, &[head_dim], FP16_BYTES)?;
    expect("k_norm", k_norm, &[head_dim], FP16_BYTES)?;
    expect("angles", angles, &[tokens, rope_half], FP32_BYTES)?;
    let qkv3 = [tokens, heads, head_dim];
    expect("q", q, &qkv3, FP16_BYTES)?;
    expect("k", k, &qkv3, FP16_BYTES)?;
    expect("v", v, &qkv3, FP16_BYTES)?;
    same_device(&[*qkv, *q_norm, *k_norm, *angles, *q, *k, *v])?;

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::{H3rtQkvSplitQkRopeDesc, H3rtStatus};
        use crate::runtime::ffi::c;
        use crate::runtime::ffi::h3rt_status_error;

        let desc = H3rtQkvSplitQkRopeDesc {
            qkv: qkv.as_ptr(),
            q_norm: q_norm.as_ptr(),
            k_norm: k_norm.as_ptr(),
            angles: angles.as_ptr() as *const f32,
            q: q.as_mut_ptr(),
            k: k.as_mut_ptr(),
            v: v.as_mut_ptr(),
            tokens: tokens as i32,
            heads: heads as i32,
            head_dim: head_dim as i32,
            rope_half: rope_half as i32,
            eps,
            stream: stream.as_raw(),
        };
        let status = unsafe { c::h3rt_qkv_split_qk_rope_fp16(&desc) };
        if status != H3rtStatus::H3RT_OK {
            return Err(h3rt_status_error(status, "prepare_qkv"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (
            qkv, q_norm, k_norm, angles, q, k, v, tokens, heads, head_dim, rope_half, eps, stream,
        );
        Err(backend_missing("prepare_qkv"))
    }
}

/// 拆分 QKV + Q/K 按头 RMSNorm + 旋转的主机参考。
///
/// 输入输出均 f64（高精度契约参考，仅主机参考/测试用）；语义与
/// `prepare_qkv` 内核逐条一致：
///
/// ```text
/// n_x[d]  = x[d]·rsqrt(Σ_d x[d]²/D + ε)·w[d]        （Q/K 每头，ε 按层）
/// new[i]  = n[i]·cos(θ) − n[i+rope_half]·sin(θ)
/// new[i+rope_half] = n[i]·sin(θ) + n[i+rope_half]·cos(θ),  θ = angles[t, i]
/// ```
///
/// 尾维 `[2·rope_half, head_dim)` 与 V 全部原样（不旋转、不归一化丢失）。
/// 形状/布局：qkv 为 `[tokens, 3·heads·head_dim]` f64，q_norm/k_norm 为
/// `[head_dim]` f64，angles 为 `[tokens, rope_half]` f64（轴主序：
/// 3 坐标 × 频率数），q/k/v 为 `[tokens, heads, head_dim]` f64。
/// 单位：元素数；ε 为 RMS 统计偏置。
/// 错误条件：输入长度不符或越界（panic，参考函数误用）。
pub fn prepare_qkv_reference(
    qkv: &[f64],
    q_norm: &[f64],
    k_norm: &[f64],
    angles: &[f64],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rope_half: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let inner = heads * head_dim;
    debug_assert_eq!(
        qkv.len(),
        tokens * 3 * inner,
        "prepare_qkv_reference: qkv 长度不符"
    );
    debug_assert_eq!(
        q_norm.len(),
        head_dim,
        "prepare_qkv_reference: q_norm 长度不符"
    );
    debug_assert_eq!(
        k_norm.len(),
        head_dim,
        "prepare_qkv_reference: k_norm 长度不符"
    );
    debug_assert_eq!(
        angles.len(),
        tokens * rope_half,
        "prepare_qkv_reference: angles 长度不符"
    );
    let mut q = vec![0.0f64; tokens * inner];
    let mut k = vec![0.0f64; tokens * inner];
    let mut v = vec![0.0f64; tokens * inner];
    for t in 0..tokens {
        for h in 0..heads {
            // Q/K 按头 RMSNorm。
            for (dst, src_off, weight) in [(&mut q, 0, q_norm), (&mut k, inner, k_norm)] {
                let row: Vec<f64> = (0..head_dim)
                    .map(|d| qkv[t * 3 * inner + src_off + h * head_dim + d])
                    .collect();
                let sum_sq: f64 = row.iter().map(|x| x * x).sum();
                let inv_rms = 1.0 / (sum_sq / head_dim as f64 + eps).sqrt();
                for d in 0..head_dim {
                    dst[t * inner + h * head_dim + d] = row[d] * inv_rms * weight[d];
                }
            }
            // V 原样。
            for d in 0..head_dim {
                v[t * inner + h * head_dim + d] = qkv[t * 3 * inner + 2 * inner + h * head_dim + d];
            }
        }
        // 旋转：对 (i, i+rope_half)，i < rope_half；尾维原样。
        for h in 0..heads {
            for i in 0..rope_half {
                let angle = angles[t * rope_half + i];
                let (s, c) = angle.sin_cos();
                for dst in [&mut q, &mut k] {
                    let base = t * inner + h * head_dim;
                    let (a, b) = (dst[base + i], dst[base + i + rope_half]);
                    dst[base + i] = a * c - b * s;
                    dst[base + i + rope_half] = a * s + b * c;
                }
            }
        }
    }
    (q, k, v)
}
