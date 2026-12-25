//! 门控残差。
//!
//! `add_gated`：等组内 SUM 完成后，按 token 读 gate 行做 FP32 乘加：
//!
//! ```text
//! hidden[t,d] += delta[t,d] · gate[row(t),d]
//! ```
//!
//! `row(t)` 是 token t 的 AdaLN 调制行（设备端 i32），gate 从
//! `mod_table[row, chunk, :]` 取（注意力 gate 为块 2，FFN gate 为块 5，
//! 与 mmh3 参考一致）。gate 是每 (token, dim) 的向量，不是标量。
//!
//! 别名条件（写回前检查）：`hidden` 与 `delta` 不得重叠——`delta` 是
//! 归约后的分支输出，`hidden` 是残差主链；原地更新只允许发生在
//! `hidden` 上。`mod_table`/`rows` 与两者均只读，理论上允许与
//! `hidden` 同一内存（阶段缓冲复用），但当前实现不做该优化。
//!
//! 1CatRT 库无对应算子，需 H3 补充内核（`native/sm70/adaln.cu`，
//! 尚未构建，ABI 见 `ffi::bindings::H3rtAdalnGatedAddDesc`）。
//! 调用方必须保证本调用在 `Group::sum` 之后、按流序提交。

use crate::error::{Error, Result};
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::check_dims;
use crate::runtime::ffi::ranges_overlap;
use crate::runtime::ffi::{FP16_BYTES, I32_BYTES};
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// 门控残差。
///
/// 形状/布局（行主序、设备端）：`hidden`/`delta` 为 `[tokens, hidden]`
/// FP16；`mod_table` 为 `[mod_rows, 6, hidden]` FP16；`rows` 为
/// `[tokens]` i32。单位：元素数。
/// 所有权：`hidden` 原地更新（调用方持有）；本函数在 `stream` 上入队。
/// 错误条件：维度为零；gate 块越界；字节数不符；不同设备；
/// `hidden` 与 `delta` 重叠；默认构建。
pub fn add_gated(
    hidden: &DeviceSlice,
    delta: &DeviceSlice,
    mod_table: &DeviceSlice,
    rows: &DeviceSlice,
    tokens: usize,
    hidden_size: usize,
    mod_rows: usize,
    gate_chunk: usize,
    stream: OnecatStream,
) -> Result<()> {
    if tokens == 0 || hidden_size == 0 || mod_rows == 0 {
        return Err(Error::shape(format!(
            "add_gated: 维度必须为正（tokens={tokens}, hidden={hidden_size}, mod_rows={mod_rows}）"
        )));
    }
    if gate_chunk < 2 || gate_chunk > 5 {
        return Err(Error::shape(format!(
            "add_gated: gate 块 {gate_chunk} 非法（注意力为 2，FFN 为 5）"
        )));
    }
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
    expect("hidden", hidden, &[tokens, hidden_size], FP16_BYTES)?;
    expect("delta", delta, &[tokens, hidden_size], FP16_BYTES)?;
    expect(
        "mod_table",
        mod_table,
        &[mod_rows, 6, hidden_size],
        FP16_BYTES,
    )?;
    expect("rows", rows, &[tokens], I32_BYTES)?;
    same_device(&[*hidden, *delta, *mod_table, *rows])?;
    if ranges_overlap(hidden.as_ptr(), hidden.len(), delta.as_ptr(), delta.len()) {
        return Err(Error::shape(
            "add_gated: hidden 与 delta 重叠（别名检查失败），分支输出与残差必须分开存放",
        ));
    }

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::{H3rtAdalnGatedAddDesc, H3rtStatus};
        use crate::runtime::ffi::c;
        use crate::runtime::ffi::h3rt_status_error;

        let desc = H3rtAdalnGatedAddDesc {
            hidden_inout: hidden.as_mut_ptr(),
            delta: delta.as_ptr(),
            mod_table: mod_table.as_ptr(),
            rows: rows.as_ptr() as *const i32,
            gate_chunk: gate_chunk as i32,
            tokens: tokens as i32,
            hidden: hidden_size as i32,
            stream: stream.as_raw(),
        };
        let status = unsafe { c::h3rt_adaln_gated_add_fp16(&desc) };
        if status != H3rtStatus::H3RT_OK {
            return Err(h3rt_status_error(status, "add_gated"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (
            hidden,
            delta,
            mod_table,
            rows,
            tokens,
            hidden_size,
            mod_rows,
            gate_chunk,
            stream,
        );
        Err(backend_missing("add_gated"))
    }
}

/// 门控残差 + 调制 RMSNorm 融合主机参考。
///
/// 全部 f64（高精度契约参考，仅主机参考/测试用）；两步语义与设备融合
/// 内核（`native/sm70/adaln_fuse.cu`）的 FP16 舍入边界对应：
///
/// ```text
/// x'[t,d] = hidden[t,d] + delta[t,d]·gate[row(t),d]          （一步乘加）
/// y[t,d]  = x'[t,d]·rsqrt(Σ_d x'[t,d]²/H + ε)·w[d]·(1 + s[row(t),d])
///             + sh[row(t),d]
/// ```
///
/// 设备内核中 x' 只舍入到 FP16 一次、RMS 重读 x' 计算，与“先 add_gated
/// 再 modulated_rms”两步流水共用同一舍入边界，可用本参考固定值对照。
/// 形状/布局（行主序、f64）：`hidden/delta` 为 `[tokens, hidden]`，
/// `mod_table` 为 `[mod_rows, 6, hidden]`，`rows` 为 `[tokens]`，
/// `weight` 为 `[hidden]`。单位：元素数；ε 为 RMS 统计偏置。
/// 返回值：`(x', y)`。
/// 错误条件：gate 块越界（2..=5）/ scale、shift 块越界（0..=5）/
/// 调制行越界 / 输入长度不符（panic，参考函数误用）。
pub fn fused_gated_add_rms_reference(
    hidden: &[f64],
    delta: &[f64],
    mod_table: &[f64],
    rows: &[usize],
    weight: &[f64],
    tokens: usize,
    hidden_size: usize,
    mod_rows: usize,
    gate_chunk: usize,
    scale_chunk: usize,
    shift_chunk: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f64>) {
    assert!(
        (2..=5).contains(&gate_chunk),
        "fused_gated_add_rms_reference: gate 块 {gate_chunk} 非法（注意力为 2，FFN 为 5）"
    );
    assert!(
        scale_chunk < 6 && shift_chunk < 6,
        "fused_gated_add_rms_reference: scale/shift 块越界（{scale_chunk}/{shift_chunk}）"
    );
    assert!(
        rows.iter().all(|r| *r < mod_rows),
        "fused_gated_add_rms_reference: 调制行越界（mod_rows={mod_rows}）"
    );
    let x_prime = {
        let mut x = vec![0.0f64; tokens * hidden_size];
        for t in 0..tokens {
            let row = rows[t];
            for d in 0..hidden_size {
                let gate = mod_table[(row * 6 + gate_chunk) * hidden_size + d];
                x[t * hidden_size + d] =
                    hidden[t * hidden_size + d] + delta[t * hidden_size + d] * gate;
            }
        }
        x
    };
    let mut y = vec![0.0f64; tokens * hidden_size];
    for t in 0..tokens {
        let row = rows[t];
        let sum_sq: f64 = (0..hidden_size)
            .map(|d| x_prime[t * hidden_size + d] * x_prime[t * hidden_size + d])
            .sum();
        let inv_rms = 1.0 / (sum_sq / hidden_size as f64 + eps).sqrt();
        for d in 0..hidden_size {
            let scale = mod_table[(row * 6 + scale_chunk) * hidden_size + d];
            let shift = mod_table[(row * 6 + shift_chunk) * hidden_size + d];
            y[t * hidden_size + d] =
                x_prime[t * hidden_size + d] * inv_rms * weight[d] * (1.0 + scale) + shift;
        }
    }
    (x_prime, y)
}

/// 门控残差 + 调制 RMSNorm 融合。
///
/// 一步完成 `add_gated` 的 FP16 乘加写 x' 与 `modulated_rms` 的重读 x'
/// 归一化（同一 FP16 舍入边界，归约结束后执行，未归一化残差留在
/// `hidden` 供下一支路使用）。设备内核见 `native/sm70/adaln_fuse.cu`
///
/// 形状/布局（行主序、设备端）：`hidden` 为 `[tokens, hidden]` FP16
/// （原地更新为 x'）；`delta` 为 `[tokens, hidden]` FP16；`mod_table` 为
/// `[mod_rows, 6, hidden]` FP16；`rows` 为 `[tokens]` i32；`weight` 为
/// `[hidden]` FP16；`norm_output` 为 `[tokens, hidden]` FP16。
/// 单位：元素数；`eps` 为 RMS 统计偏置。
/// 所有权：`hidden` 原地更新，`norm_output` 写；其余只读；缓冲由调用方
/// 持有；本函数在 `stream` 上入队。
/// 错误条件：维度为零；gate 块越界（2..=5）/ scale、shift 块越界（0..=5）；
/// 字节数不符；不同设备；`hidden` 与 `delta` 重叠（同 `add_gated`）；
/// `norm_output` 与任一输入重叠；默认构建。
pub fn fused_gated_add_rms(
    hidden: &DeviceSlice,
    delta: &DeviceSlice,
    mod_table: &DeviceSlice,
    rows: &DeviceSlice,
    weight: &DeviceSlice,
    norm_output: &DeviceSlice,
    tokens: usize,
    hidden_size: usize,
    mod_rows: usize,
    gate_chunk: usize,
    scale_chunk: usize,
    shift_chunk: usize,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    fused_gated_add_rms_impl(
        hidden,
        delta,
        mod_table,
        rows,
        weight,
        norm_output,
        tokens,
        hidden_size,
        mod_rows,
        gate_chunk,
        scale_chunk,
        shift_chunk,
        eps,
        stream,
        mod_table,
    )
}

/// 与 [`fused_gated_add_rms`] 相同，但 gate 从 `gate_mod_table` 读取，
/// scale/shift 从 `mod_table` 读取。用于将上一层 FFN 残差门控与下一层
/// AdaLN 调制归一化融合（两层使用不同的调制表）。两表形状相同且均只读。
/// 形状/布局、所有权与错误条件同 `fused_gated_add_rms`，并额外要求
/// `gate_mod_table` 为 `[mod_rows, 6, hidden_size]` FP16 且与其余输入同设备。
#[allow(clippy::too_many_arguments)]
pub fn fused_gated_add_rms_split(
    hidden: &DeviceSlice,
    delta: &DeviceSlice,
    mod_table: &DeviceSlice,
    gate_mod_table: &DeviceSlice,
    rows: &DeviceSlice,
    weight: &DeviceSlice,
    norm_output: &DeviceSlice,
    tokens: usize,
    hidden_size: usize,
    mod_rows: usize,
    gate_chunk: usize,
    scale_chunk: usize,
    shift_chunk: usize,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    fused_gated_add_rms_impl(
        hidden,
        delta,
        mod_table,
        rows,
        weight,
        norm_output,
        tokens,
        hidden_size,
        mod_rows,
        gate_chunk,
        scale_chunk,
        shift_chunk,
        eps,
        stream,
        gate_mod_table,
    )
}

#[allow(clippy::too_many_arguments)]
fn fused_gated_add_rms_impl(
    hidden: &DeviceSlice,
    delta: &DeviceSlice,
    mod_table: &DeviceSlice,
    rows: &DeviceSlice,
    weight: &DeviceSlice,
    norm_output: &DeviceSlice,
    tokens: usize,
    hidden_size: usize,
    mod_rows: usize,
    gate_chunk: usize,
    scale_chunk: usize,
    shift_chunk: usize,
    eps: f32,
    stream: OnecatStream,
    gate_mod_table: &DeviceSlice,
) -> Result<()> {
    if tokens == 0 || hidden_size == 0 || mod_rows == 0 {
        return Err(Error::shape(format!(
            "fused_gated_add_rms: 维度必须为正（tokens={tokens}, hidden={hidden_size}, mod_rows={mod_rows}）"
        )));
    }
    if gate_chunk < 2 || gate_chunk > 5 {
        return Err(Error::shape(format!(
            "fused_gated_add_rms: gate 块 {gate_chunk} 非法（注意力为 2，FFN 为 5）"
        )));
    }
    if scale_chunk >= 6 || shift_chunk >= 6 {
        return Err(Error::shape(format!(
            "fused_gated_add_rms: scale/shift 块越界（{scale_chunk}/{shift_chunk}）"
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
    expect("hidden", hidden, &[tokens, hidden_size])?;
    expect("delta", delta, &[tokens, hidden_size])?;
    expect("mod_table", mod_table, &[mod_rows, 6, hidden_size])?;
    expect(
        "gate_mod_table",
        gate_mod_table,
        &[mod_rows, 6, hidden_size],
    )?;
    let rows_expected = check_dims("rows", &[tokens], I32_BYTES)?;
    if rows.len() != rows_expected {
        return Err(Error::shape(format!(
            "rows: 实际 {} 字节，期望 {rows_expected} 字节",
            rows.len()
        )));
    }
    expect("weight", weight, &[hidden_size])?;
    expect("norm_output", norm_output, &[tokens, hidden_size])?;
    same_device(&[
        *hidden,
        *delta,
        *mod_table,
        *gate_mod_table,
        *rows,
        *weight,
        *norm_output,
    ])?;
    if ranges_overlap(hidden.as_ptr(), hidden.len(), delta.as_ptr(), delta.len()) {
        return Err(Error::shape(
            "fused_gated_add_rms: hidden 与 delta 重叠（别名检查失败），分支输出与残差必须分开存放",
        ));
    }
    for (name, view) in [
        ("hidden", hidden),
        ("delta", delta),
        ("mod_table", mod_table),
        ("gate_mod_table", gate_mod_table),
        ("rows", rows),
        ("weight", weight),
    ] {
        if ranges_overlap(
            norm_output.as_ptr(),
            norm_output.len(),
            view.as_ptr(),
            view.len(),
        ) {
            return Err(Error::shape(format!(
                "fused_gated_add_rms: norm_output 与 {name} 重叠（融合内核先读后写，必须分开存放）"
            )));
        }
    }

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtAdalnFusedGatedNormDesc {
            hidden_inout: hidden.as_mut_ptr(),
            delta: delta.as_ptr(),
            mod_table: mod_table.as_ptr(),
            gate_mod_table: gate_mod_table.as_ptr(),
            rows: rows.as_ptr() as *const i32,
            gate_chunk: gate_chunk as i32,
            weight: weight.as_ptr(),
            scale_chunk: scale_chunk as i32,
            shift_chunk: shift_chunk as i32,
            norm_output: norm_output.as_mut_ptr(),
            tokens: tokens as i32,
            hidden: hidden_size as i32,
            eps,
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_adaln_fused_gated_norm_fp16(&desc) };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "fused_gated_add_rms"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (
            hidden,
            delta,
            mod_table,
            gate_mod_table,
            rows,
            weight,
            norm_output,
            tokens,
            hidden_size,
            mod_rows,
            gate_chunk,
            scale_chunk,
            shift_chunk,
            eps,
            stream,
        );
        Err(backend_missing("fused_gated_add_rms"))
    }
}

#[cfg(feature = "sm70")]
mod abi {
    //! 本地 ABI（设计决策 D7）：`src/runtime/ffi.rs` 不在本任务可写范围，
    //! 本文件内核的 repr(C) 描述符与 extern 声明本地化于此；字段序与
    //! `native/include/h3rt.h` 严格同步—— 合并时建议回迁 ffi.rs。

    use std::ffi::c_void;

    /// H3 状态码（数值与 1CatRT 约定一致，见 h3rt.h）。
    pub const H3RT_OK: i32 = 0;
    #[allow(dead_code)] // ABI 文档性常量， 回迁 ffi.rs 时参与状态映射
    pub const H3RT_ERR_INVALID_ARG: i32 = 1;
    #[allow(dead_code)]
    pub const H3RT_ERR_CUDA: i32 = 2;
    #[allow(dead_code)]
    pub const H3RT_ERR_OOM: i32 = 3;
    #[allow(dead_code)]
    pub const H3RT_ERR_UNSUPPORTED: i32 = 4;
    #[allow(dead_code)]
    pub const H3RT_ERR_INTERNAL: i32 = 10;

    /// 融合门控残差 + 调制 RMSNorm 描述符（字段序同步 h3rt.h）。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtAdalnFusedGatedNormDesc {
        pub hidden_inout: *mut c_void,
        pub delta: *const c_void,
        pub mod_table: *const c_void,
        pub gate_mod_table: *const c_void,
        pub rows: *const i32,
        pub gate_chunk: i32,
        pub weight: *const c_void,
        pub scale_chunk: i32,
        pub shift_chunk: i32,
        pub norm_output: *mut c_void,
        pub tokens: i32,
        pub hidden: i32,
        pub eps: f32,
        pub stream: *mut c_void,
    }

    unsafe extern "C" {
        pub fn h3rt_adaln_fused_gated_norm_fp16(desc: *const H3rtAdalnFusedGatedNormDesc) -> i32;
    }

    /// 错误映射，风格对齐 `ffi::h3rt_status_error`。
    pub(super) fn status_error(status: i32, op: &str) -> crate::error::Error {
        if status == H3RT_OK {
            crate::error::Error::other(format!("{op}: 内核状态异常（成功但被当作失败）"))
        } else {
            crate::error::Error::device(format!("{op}: h3rt 内核失败（状态 {status}）"))
        }
    }
}
