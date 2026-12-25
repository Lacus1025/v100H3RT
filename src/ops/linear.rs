//! 矩阵乘。
//!
//! `linear`：FP16 GEMM，`Y[M,N] = X[M,K]·W[N,K]ᵀ`，FP32 累加、FP16 输出，
//! α=1、β=0（固定，不做精度选择）。对应 1CatRT `onecat_gemm_fp16`
//! （行主序语义已核对 `fp16_cublas.cu`）。
//!
//! 行并行（TP4）用法：每卡持有 W 的一个列段 `[N, K_r]`，各自算局部
//! `Y_part`，`Group::sum` 原地 SUM 之后，`add_bias` 把 bias 只加一次
//! （bias 走 k=0 的 GEMM epilogue，`c = c + bias`）。不得在归约前加
//! bias，否则每卡各加一份。
//!
//! 默认构建下只做参数校验并返回“无 GPU 后端”错误；`sm70` 下真正入队。

use crate::error::{Error, Result};
use crate::runtime::ffi::FP16_BYTES;
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::check_dims;
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// 校验一个二维 FP16 张量的字节数与 `rows×cols` 一致。
fn expect_mat(name: &str, view: &DeviceSlice, rows: usize, cols: usize) -> Result<()> {
    let expected = check_dims(name, &[rows, cols], FP16_BYTES)?;
    if view.len() != expected {
        return Err(Error::shape(format!(
            "{name}: 实际 {} 字节，期望 {rows}×{cols} FP16 = {expected} 字节",
            view.len()
        )));
    }
    Ok(())
}

/// FP16 GEMM：`Y = X·Wᵀ`。
///
/// 形状/布局：`x` 行主序 `[m, k]`，`w` 行主序 `[n, k]`，`out` 行主序
/// `[m, n]`，均 FP16。单位：元素数。
/// 所有权：缓冲由调用方持有（通常来自 `Arena`）；本函数只在 `stream` 上
/// 入队，不转移所有权。
/// 错误条件：维度为零；张量字节数与形状不符；三个张量不同设备；
/// 默认构建（无 GPU 后端）。
pub fn linear(
    x: &DeviceSlice,
    w: &DeviceSlice,
    out: &DeviceSlice,
    m: usize,
    n: usize,
    k: usize,
    stream: OnecatStream,
) -> Result<()> {
    linear_scaled(x, w, out, m, n, k, 1.0, stream)
}

// 内部二进制缩放：矩阵乘积或广播偏置在写回 FP16 前乘 alpha。
pub(crate) fn linear_scaled(
    x: &DeviceSlice,
    w: &DeviceSlice,
    out: &DeviceSlice,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    stream: OnecatStream,
) -> Result<()> {
    if !alpha.is_finite() {
        return Err(Error::shape("非有限投影系数"));
    }
    if m == 0 || n == 0 || k == 0 {
        return Err(Error::shape(format!(
            "linear: 维度必须为正（m={m}, n={n}, k={k}）"
        )));
    }
    expect_mat("x", x, m, k)?;
    expect_mat("w", w, n, k)?;
    expect_mat("out", out, m, n)?;
    same_device(&[*x, *w, *out])?;

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::OnecatGemmFp16Desc;
        use crate::runtime::ffi::c;
        use crate::runtime::ffi::status_error;

        let desc = OnecatGemmFp16Desc {
            a: x.as_ptr(),
            b: w.as_ptr(),
            bias: std::ptr::null(),
            c: out.as_mut_ptr(),
            m: m as i32,
            n: n as i32,
            k: k as i32,
            alpha,
            beta: 0.0,
            out_fp32: false,
            accumulate_fp32: true,
        };
        let session = x.session();
        let status = unsafe { c::onecat_gemm_fp16(session, &desc, stream) };
        if !status.is_ok() {
            return Err(status_error(status, "linear GEMM"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (x, w, out, m, n, k, stream);
        Err(backend_missing("linear"))
    }
}

/// 归约后加 bias 一次：`out[m, n] += bias[n]`。
///
/// 走 `onecat_gemm_fp16` 的 k=0 epilogue（`c = c + bias`），避免在每卡
/// 局部 GEMM 里重复加 bias。
///
/// 形状/布局：`out` 行主序 `[m, n]`，`bias` 行主序 `[n]`，均 FP16。
/// 错误条件：维度为零；字节数不符；不同设备；默认构建。
pub fn add_bias(
    out: &DeviceSlice,
    bias: &DeviceSlice,
    m: usize,
    n: usize,
    stream: OnecatStream,
) -> Result<()> {
    add_bias_scaled(out, bias, m, n, 1.0, stream)
}

// 内部二进制缩放：矩阵乘积或广播偏置在写回 FP16 前乘 alpha。
pub(crate) fn add_bias_scaled(
    out: &DeviceSlice,
    bias: &DeviceSlice,
    m: usize,
    n: usize,
    alpha: f32,
    stream: OnecatStream,
) -> Result<()> {
    if !alpha.is_finite() {
        return Err(Error::shape("非有限投影系数"));
    }
    if m == 0 || n == 0 {
        return Err(Error::shape(format!(
            "add_bias: 维度必须为正（m={m}, n={n}）"
        )));
    }
    expect_mat("out", out, m, n)?;
    expect_mat("bias", bias, 1, n)?;
    same_device(&[*out, *bias])?;

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::OnecatGemmFp16Desc;
        use crate::runtime::ffi::c;
        use crate::runtime::ffi::status_error;

        let desc = OnecatGemmFp16Desc {
            a: std::ptr::null(),
            b: std::ptr::null(),
            bias: bias.as_ptr(),
            c: out.as_mut_ptr(),
            m: m as i32,
            n: n as i32,
            k: 0,
            alpha,
            beta: 1.0,
            out_fp32: false,
            accumulate_fp32: false,
        };
        let session = out.session();
        let status = unsafe { c::onecat_gemm_fp16(session, &desc, stream) };
        if !status.is_ok() {
            return Err(status_error(status, "add_bias"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (out, bias, m, n, stream);
        Err(backend_missing("add_bias"))
    }
}

#[cfg(all(test, feature = "sm70"))]
mod tests {
    use super::*;
    use crate::runtime::device::RankContext;
    use crate::runtime::memory::{DeviceBuf, copy_d2h, copy_h2d};
    use crate::weights::load::f32_to_f16_bits;

    #[test]
    #[ignore = "调用方显式指定可见 V100"]
    fn scaled_projection_and_swiglu_avoid_fp16_overflow() {
        assert!(!std::env::var("CUDA_VISIBLE_DEVICES").unwrap().is_empty());
        let ctx = RankContext::new(0, 0).unwrap();
        let stream = ctx.compute_stream();
        let encode = |x: f32| f32_to_f16_bits(x).to_le_bytes();
        let upload = |v: &[f32]| {
            let bytes: Vec<_> = v.iter().copied().flat_map(encode).collect();
            let buf = DeviceBuf::alloc(ctx.session(), bytes.len()).unwrap();
            copy_h2d(&buf.view(), &bytes, stream).unwrap();
            ctx.sync().unwrap();
            buf
        };
        let x = upload(&[256., 512.]);
        let w = upload(&[256., 128.]);
        let bias = upload(&[128.]);
        let out = DeviceBuf::alloc(ctx.session(), 2).unwrap();
        let read = || {
            let mut data = [0u8; 2];
            copy_d2h(&mut data, &out.view(), stream).unwrap();
            ctx.sync().unwrap();
            data
        };
        // 131072 不可直接写入 FP16；在 FP32 累加器里缩放后才可写回。
        linear_scaled(&x.view(), &w.view(), &out.view(), 1, 1, 2, 0.125, stream).unwrap();
        add_bias_scaled(&out.view(), &bias.view(), 1, 1, 0.125, stream).unwrap();
        assert_eq!(read(), encode(16400.));
        crate::ops::ffn::swiglu_scaled(&x.view(), &out.view(), 1, 1, 1. / 16., stream).unwrap();
        assert_eq!(read(), encode(8192.));
    }
}
