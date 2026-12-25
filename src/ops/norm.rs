//! 归一化与调制。
//!
//! `modulated_rms`：按 token 查调制行，先 RMSNorm（epsilon 按层传入，
//! FP32 统计）再 `×(1+scale)+shift`：
//!
//! ```text
//! y[t,d] = x[t,d]·rsqrt(Σ_d x[t,d]²/H + ε)·w[d]·(1 + s[row(t),d]) + sh[row(t),d]
//! ```
//!
//! 其中 `row(t)` 是 token t 的 AdaLN 调制行（设备端 i32 数组），
//! `s/sh` 从 `mod_table[row, chunk, :]` 取（块 0=shift、1=scale 用于
//! 注意力；3/4 用于 FFN，与 mmh3 参考一致）。
//!
//! 1CatRT 库只有无调制的 `onecat_rms_norm_fp16`，调制 epilogue 需 H3
//! 补充内核（`native/sm70/adaln.cu`，尚未构建，ABI 见 `ffi::bindings::
//! H3rtAdalnModulatedRmsDesc`）。本封装在 sm70 下调用该内核；
//! 默认构建下只做参数校验并返回“无 GPU 后端”错误。

use crate::error::{Error, Result};
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::check_dims;
use crate::runtime::ffi::{FP16_BYTES, I32_BYTES};
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// AdaLN 调制块数（shift/scale/attn-gate/shift/scale/ffn-gate）。
pub const MOD_CHUNKS: usize = 6;

/// 校验调制块索引。
fn expect_chunk(chunk: usize, what: &str) -> Result<i32> {
    if chunk >= MOD_CHUNKS {
        return Err(Error::shape(format!(
            "{what}: 调制块 {chunk} 超出 0..{MOD_CHUNKS}"
        )));
    }
    Ok(chunk as i32)
}

/// 调制 RMSNorm。
///
/// 形状/布局（全部行主序、设备端）：
/// - `x`: `[tokens, hidden]` FP16；
/// - `weight`: `[hidden]` FP16（本层 norm1/norm2）；
/// - `mod_table`: `[rows, 6, hidden]` FP16（adaln 投影输出）；
/// - `rows`: `[tokens]` i32，每 token 的调制行；
/// - `out`: `[tokens, hidden]` FP16。
/// 单位：`tokens/hidden` 为元素数；`eps` 为 RMS 统计偏置。
/// 所有权：缓冲由调用方持有；本函数在 `stream` 上入队。
/// 错误条件：维度为零；调制块越界；字节数不符；不同设备；默认构建。
pub fn modulated_rms(
    x: &DeviceSlice,
    weight: &DeviceSlice,
    mod_table: &DeviceSlice,
    rows: &DeviceSlice,
    out: &DeviceSlice,
    tokens: usize,
    hidden: usize,
    mod_rows: usize,
    scale_chunk: usize,
    shift_chunk: usize,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    if tokens == 0 || hidden == 0 || mod_rows == 0 {
        return Err(Error::shape(format!(
            "modulated_rms: 维度必须为正（tokens={tokens}, hidden={hidden}, mod_rows={mod_rows}）"
        )));
    }
    let scale_chunk = expect_chunk(scale_chunk, "scale_chunk")?;
    let shift_chunk = expect_chunk(shift_chunk, "shift_chunk")?;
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
    expect("x", x, &[tokens, hidden], FP16_BYTES)?;
    expect("weight", weight, &[hidden], FP16_BYTES)?;
    expect(
        "mod_table",
        mod_table,
        &[mod_rows, MOD_CHUNKS, hidden],
        FP16_BYTES,
    )?;
    expect("rows", rows, &[tokens], I32_BYTES)?;
    expect("out", out, &[tokens, hidden], FP16_BYTES)?;
    same_device(&[*x, *weight, *mod_table, *rows, *out])?;

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::H3rtAdalnModulatedRmsDesc;
        use crate::runtime::ffi::c;
        use crate::runtime::ffi::h3rt_status_error;

        let desc = H3rtAdalnModulatedRmsDesc {
            x: x.as_ptr(),
            weight: weight.as_ptr(),
            mod_table: mod_table.as_ptr(),
            rows: rows.as_ptr() as *const i32,
            scale_chunk,
            shift_chunk,
            output: out.as_mut_ptr(),
            tokens: tokens as i32,
            hidden: hidden as i32,
            eps,
            stream: stream.as_raw(),
        };
        let status = unsafe { c::h3rt_adaln_modulated_rms_fp16(&desc) };
        if status != crate::runtime::ffi::bindings::H3rtStatus::H3RT_OK {
            return Err(h3rt_status_error(status, "modulated_rms"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (
            x,
            weight,
            mod_table,
            rows,
            out,
            tokens,
            hidden,
            mod_rows,
            scale_chunk,
            shift_chunk,
            eps,
            stream,
        );
        Err(backend_missing("modulated_rms"))
    }
}
