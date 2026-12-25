//! 门控激活。
//!
//! `swiglu`：每行前半 gate、后半 up，计算 `SiLU(gate)·up`，对应
//! 1CatRT `onecat_silu_and_mul_fp16`（kernel 语义已核对
//! `rmsnorm.cu`：行内前 `intermediate` 维为 gate，后 `intermediate`
//! 维为 up；`limit <= 0` 时不做 SwiGLU 限幅）。
//!
//! 尾块处理：kernel 按 token 一行一块提交（`blockIdx.x = row`），
//! 块内线程循环覆盖不足一整向量组的尾部，无需调用方分块；
//! FFN 阶段若按行切块计算，切块边界必须落在 token 上。
//!
//! 默认构建下只做参数校验并返回“无 GPU 后端”错误。

use crate::error::{Error, Result};
use crate::runtime::ffi::FP16_BYTES;
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::check_dims;
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// SiLU(gate)·up。
///
/// 形状/布局（行主序、设备端、FP16）：`gate_up` 为
/// `[tokens, 2·ffn]`（前 `ffn` 维 gate、后 `ffn` 维 up），
/// `out` 为 `[tokens, ffn]`。单位：元素数。
/// 所有权：缓冲由调用方持有；本函数在 `stream` 上入队。
/// 错误条件：tokens/ffn 为零；字节数不符；不同设备；默认构建。
pub fn swiglu(
    gate_up: &DeviceSlice,
    out: &DeviceSlice,
    tokens: usize,
    ffn: usize,
    stream: OnecatStream,
) -> Result<()> {
    swiglu_scaled(gate_up, out, tokens, ffn, 1.0, stream)
}

pub(crate) fn swiglu_scaled(
    gate_up: &DeviceSlice,
    out: &DeviceSlice,
    tokens: usize,
    ffn: usize,
    scale: f32,
    stream: OnecatStream,
) -> Result<()> {
    if !scale.is_finite() {
        return Err(Error::shape("SwiGLU 缩放非有限"));
    }
    if tokens == 0 || ffn == 0 {
        return Err(Error::shape(format!(
            "swiglu: tokens/ffn 必须为正（tokens={tokens}, ffn={ffn}）"
        )));
    }
    let expect = |name: &str, view: &DeviceSlice, dims: &[usize]| {
        let expected = check_dims(name, dims, FP16_BYTES)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect("gate_up", gate_up, &[tokens, 2 * ffn])?;
    expect("out", out, &[tokens, ffn])?;
    same_device(&[*gate_up, *out])?;

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::c;
        use crate::runtime::ffi::status_error;

        let status = unsafe {
            c::h3rt_swiglu_scaled_fp16(
                gate_up.as_ptr(),
                out.as_mut_ptr(),
                tokens as i32,
                ffn as i32,
                scale,
                stream,
            )
        };
        if !status.is_ok() {
            return Err(status_error(status, "swiglu"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (gate_up, out, tokens, ffn, stream);
        Err(backend_missing("swiglu"))
    }
}

/// SiLU(gate)·up 主机参考。
///
/// 输入 f32、输出 f32，内部 f64（仅主机参考/测试用，无精度选择器）：
///
/// $$
/// \mathrm{out}[t,i] = \frac{g_{t,i}}{1 + e^{-g_{t,i}}} \cdot u_{t,i}
/// $$
///
/// 形状/布局（行主序）：`gate_up` 为 `[tokens, 2·ffn]` f32（每行前 `ffn`
/// 维 gate、后 `ffn` 维 up），输出 `[tokens, ffn]` f32。
/// 尾块说明：1CatRT `onecat_silu_and_mul_fp16` 每行一 block，不足一整
/// 向量组（8 维）的尾部走标量循环，无需调用方分块；`ffn` 非 8 倍数时
/// 整行走标量路径。输出即 `[tokens, ffn]` 行主序，fc2 直接消费、无转置
/// （布局无差异，不加 H3 内核，见设计决策 D11）。
/// 错误条件：输入长度不符（panic，参考函数误用）。
pub fn swiglu_reference(gate_up: &[f32], tokens: usize, ffn: usize) -> Vec<f32> {
    debug_assert_eq!(
        gate_up.len(),
        tokens * 2 * ffn,
        "swiglu_reference: gate_up 长度不符"
    );
    let mut out = vec![0.0f32; tokens * ffn];
    for t in 0..tokens {
        for i in 0..ffn {
            let g = gate_up[t * 2 * ffn + i] as f64;
            let u = gate_up[t * 2 * ffn + ffn + i] as f64;
            out[t * ffn + i] = (g / (1.0 + (-g).exp()) * u) as f32;
        }
    }
    out
}
