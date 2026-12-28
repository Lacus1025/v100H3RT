//! Volta（sm_70）分块 Flash Attention：主机参考与 sm70 封装。
//!
//! （注意力与线性算子）
//! - `flash_reference`：与通用内核同一块大小逻辑的主机参考（设备内核见
//!   `native/sm70/flash.cu`）：Q 块 8 行、KV 块 32，
//!   在线 softmax，m/l/o 均 f32，更新顺序与内核逐条对应。
//! - T≥64 且 Q/K/V 对齐 32 字节时，单段使用 16×64 WMMA，FP32 累加，
//!   PV 的概率操作数取 FP16。归约顺序与通用实现不同，不要求逐位相等。
//! - `split_kv_reference`：split-KV 主机参考（partial + merge）；`segments = 1`
//!   与 `flash_reference` 走同一代码路径（逐位相等）。
//! - `kv_segments`：确定性分段切分（前 rem 段各多 1 行）。
//! - sm70 封装 `flash_attention` / `split_kv_attention`：在 `stream` 上入队
//!   H3 补充内核；默认构建只做参数校验并返回“无 GPU 后端”错误。
//!
//! 数值约定：设备主路径 FP16（FP32 行最大值与归一化和）；主机参考 f32
//! 入出、f32 内部统计（与内核一致）。f64 高精度契约参考是
//! `attention::dense_reference`，对照容差见 tests。
//!
//! 块大小常量与 `native/sm70/flash.cu` 头部注释严格同步（改一处必须改另一处）。

use crate::error::{Error, Result};
use crate::ops::attention::HEAD_DIM;
use crate::runtime::ffi::FP16_BYTES;
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::check_dims;
use crate::runtime::ffi::expect_aligned16;
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// Q 分块行数（一行一 warp，8 warp/block）；与 flash.cu `kQBlock` 一致。
pub const FLASH_Q_BLOCK: usize = 8;

/// KV 分块行数（K/V 共享内存瓦片）；与 flash.cu `kKvBlock` 一致。
pub const FLASH_KV_BLOCK: usize = 32;

/// split-KV partial 工作区每 (token, head, segment) 的 f32 元素数：
/// 128（o）+ 1（m）+ 1（l）；与 flash.cu `kPartialElems` 一致。
pub const SPLIT_KV_PARTIAL_STRIDE: usize = 130;

/// split-KV partial 工作区每 (token, head, segment) 的字节数（f32 × 130）。
pub const SPLIT_KV_PARTIAL_BYTES: usize = SPLIT_KV_PARTIAL_STRIDE * 4;

/// 确定性 KV 分段：`base = T/S`、`rem = T%S`，前 `rem` 段各 `base+1` 行。
///
/// 返回左闭右开区间列表；段总长恒等于 `tokens`。允许 `segments > tokens`
/// （产生空段，merge 时按 `l = 0` 自然忽略）。
/// 单位：token 数。错误条件：tokens 或 segments 为零。
pub fn kv_segments(tokens: usize, segments: usize) -> Result<Vec<(usize, usize)>> {
    if tokens == 0 || segments == 0 {
        return Err(Error::shape(format!(
            "kv_segments: tokens/segments 必须为正（tokens={tokens}, segments={segments}）"
        )));
    }
    let base = tokens / segments;
    let rem = tokens % segments;
    let mut out = Vec::with_capacity(segments);
    let mut start = 0usize;
    for s in 0..segments {
        let len = base + usize::from(s < rem);
        out.push((start, start + len));
        start += len;
    }
    Ok(out)
}

/// split-KV partial 工作区总字节数：`tokens·heads·segments·520`。
///
/// 错误条件：任一维度为零；字节数溢出。
pub fn split_kv_workspace_bytes(tokens: usize, heads: usize, segments: usize) -> Result<usize> {
    if tokens == 0 || heads == 0 || segments == 0 {
        return Err(Error::shape(format!(
            "split_kv_workspace_bytes: tokens/heads/segments 必须为正（tokens={tokens}, heads={heads}, segments={segments}）"
        )));
    }
    tokens
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(segments))
        .and_then(|v| v.checked_mul(SPLIT_KV_PARTIAL_BYTES))
        .ok_or_else(|| {
            Error::shape(format!(
                "split_kv_workspace_bytes: 字节数溢出（tokens={tokens}, heads={heads}, segments={segments}）"
            ))
        })
}

/// 单行单头在线 softmax（KV 区间 `[start, end)` 内按 `FLASH_KV_BLOCK` 瓦片
/// 更新，与 flash.cu 逐条对应）：
///
/// ```text
/// m ← −inf, l ← 0, o ← 0
/// 每瓦片:
///   s_j ← (Σ_d q[d]·k_j[d])·scale          （f32 点积，scale 在点积后乘）
///   m_new ← max(m, max_j s_j)
///   rescale ← (m == −inf) ? 0 : exp(m − m_new)
///   o ← o·rescale;  l ← l·rescale
///   每 j: p ← exp(s_j − m_new);  l ← l + p;  o ← o + p·v_j
///   m ← m_new
/// ```
///
/// 返回 `(m, l, o[128])`（均 f32）。空区间返回 `(−inf, 0, 0)`。
fn flash_partial_row(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    t: usize,
    h: usize,
    start: usize,
    end: usize,
    scale32: f32,
) -> (f32, f32, Vec<f32>) {
    let q_base = t * heads * HEAD_DIM + h * HEAD_DIM;
    let k_head = |jj: usize| jj * heads * HEAD_DIM + h * HEAD_DIM;
    let mut m = f32::NEG_INFINITY;
    let mut l = 0.0f32;
    let mut o = vec![0.0f32; HEAD_DIM];
    let mut j = start;
    while j < end {
        let tile_end = (j + FLASH_KV_BLOCK).min(end);
        let tile_len = tile_end - j;
        let mut scores = vec![0.0f32; tile_len];
        let mut m_tile = f32::NEG_INFINITY;
        for (si, jj) in (j..tile_end).enumerate() {
            let k_base = k_head(jj);
            let mut s = 0.0f32;
            for d in 0..HEAD_DIM {
                s = s + q[q_base + d] * k[k_base + d];
            }
            s *= scale32;
            scores[si] = s;
            m_tile = m_tile.max(s);
        }
        let m_new = m.max(m_tile);
        let rescale = if m == f32::NEG_INFINITY {
            0.0f32
        } else {
            (m - m_new).exp()
        };
        l *= rescale;
        for d in 0..HEAD_DIM {
            o[d] *= rescale;
        }
        for (si, jj) in (j..tile_end).enumerate() {
            let p = (scores[si] - m_new).exp();
            l += p;
            let v_base = k_head(jj);
            for d in 0..HEAD_DIM {
                o[d] += p * v[v_base + d];
            }
        }
        m = m_new;
        j = tile_end;
    }
    (m, l, o)
}

/// split-KV 主机参考：partial（分段在线 softmax）+ merge（按分段最大值重缩放）。
///
/// 形状/布局：q/k/v 均为 `[tokens, heads, 128]` f32 行主序，输出同形。
/// 单位：`scale` 为显式 softmax 缩放（与 dense_sdpa 一致取 $1/\sqrt{128}$）。
/// merge 公式（与 flash.cu merge 内核一致；`o_j` 为未归一化加权和，
/// 分子不再乘 `l_j`——等价于先对每段做 `o_j/l_j` 再加权平均）：
///
/// $$
/// \mathrm{out}_{t,h} = \frac{\sum_j e^{m_j - M}\, o_j}{\sum_j e^{m_j - M}\, l_j},
/// \quad M = \max_j m_j
/// $$
///
/// 分段=1 时与 `flash_reference` 同一代码路径（逐位相等）。
/// 错误条件：`segments` 为零（panic，参考函数误用）；输入长度不符
/// （debug_assert）。
pub fn split_kv_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    heads: usize,
    segments: usize,
    scale: f64,
) -> Vec<f32> {
    let n = tokens * heads * HEAD_DIM;
    debug_assert_eq!(q.len(), n, "split_kv_reference: q 长度不符");
    debug_assert_eq!(k.len(), n, "split_kv_reference: k 长度不符");
    debug_assert_eq!(v.len(), n, "split_kv_reference: v 长度不符");
    assert!(segments > 0, "split_kv_reference: segments 必须为正");
    let scale32 = scale as f32;
    let segs = kv_segments(tokens, segments).expect("kv_segments: 已断言 tokens/segments 为正");
    let mut out = vec![0.0f32; n];
    for t in 0..tokens {
        for h in 0..heads {
            let parts: Vec<(f32, f32, Vec<f32>)> = segs
                .iter()
                .map(|&(s, e)| flash_partial_row(q, k, v, heads, t, h, s, e, scale32))
                .collect();
            let m_all = parts
                .iter()
                .map(|(m, _, _)| *m)
                .fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = parts.iter().map(|(m, _, _)| (m - m_all).exp()).collect();
            let total: f32 = parts
                .iter()
                .zip(weights.iter())
                .map(|((_, l, _), w)| *w * *l)
                .sum();
            let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
            let out_base = t * heads * HEAD_DIM + h * HEAD_DIM;
            for d in 0..HEAD_DIM {
                let acc: f32 = parts
                    .iter()
                    .zip(weights.iter())
                    .map(|((_, _, o), w)| *w * o[d])
                    .sum();
                out[out_base + d] = acc * inv;
            }
        }
    }
    out
}

/// 主机 Flash Attention 参考：`split_kv_reference` 的 `segments = 1`
/// 版本，同一代码路径（与 `split_kv_reference(..., 1, ...)` 逐位相等）。
///
/// 形状/布局/单位：同 `split_kv_reference`。
pub fn flash_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    heads: usize,
    scale: f64,
) -> Vec<f32> {
    split_kv_reference(q, k, v, tokens, heads, 1, scale)
}

/// Volta 分块 Flash Attention。
///
/// 形状/布局（全部行主序、设备端、FP16）：`q/k/v/out` 均为
/// `[tokens, heads, 128]`；缩放为 $1/\sqrt{128}$（显式传入内核）。
/// 单位：`tokens/heads` 为元素数。
/// 所有权：缓冲由调用方持有；本函数在 `stream` 上入队。
/// 错误条件：tokens/heads 为零；头维不是 128（固定）；指针 16 字节不对齐；
/// 字节数不符；不同设备；默认构建（无 GPU 后端）。
/// V100 数值对照和实测入口见 tests/ops.rs。
pub fn flash_attention(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    out: &DeviceSlice,
    tokens: usize,
    heads: usize,
    stream: OnecatStream,
) -> Result<()> {
    temporal_attention(q, k, v, out, tokens, heads, stream, None)
}

/// 同 flash_attention；可选 (全局前缀 token 数, 每帧 token 数, latent 帧半径)。
/// 窗口要求 T>=64、32B 对齐的 Q/K/V，前缀非空；非法布局报错，不做静默回退。
pub fn temporal_attention(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    out: &DeviceSlice,
    tokens: usize,
    heads: usize,
    stream: OnecatStream,
    window: Option<(usize, usize, usize)>,
) -> Result<()> {
    attention_impl(q, k, v, out, tokens, heads, stream, window, None)
}

/// Sol-Attn，scratch 为独立的 QKV 投影工作区，prefix 为条件 token 数。
pub fn sol_attention(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    out: &DeviceSlice,
    tokens: usize,
    heads: usize,
    stream: OnecatStream,
    prefix: usize,
    tau: f32,
    scratch: &DeviceSlice,
) -> Result<()> {
    if prefix > tokens || !tau.is_finite() || tau < 0.0 {
        return Err(Error::spec("Sol-Attn 前缀或阈值非法"));
    }
    same_device(&[*q, *scratch])?;
    let start = scratch.as_ptr() as usize;
    let end = start.saturating_add(scratch.len());
    for tensor in [q, k, v, out] {
        let ptr = tensor.as_ptr() as usize;
        if ptr < end && start < ptr.saturating_add(tensor.len()) {
            return Err(Error::shape("Sol-Attn 工作区不能与输入或输出重叠"));
        }
    }
    attention_impl(
        q,
        k,
        v,
        out,
        tokens,
        heads,
        stream,
        None,
        Some((prefix, tau, scratch)),
    )
}

fn attention_impl(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    out: &DeviceSlice,
    tokens: usize,
    heads: usize,
    stream: OnecatStream,
    window: Option<(usize, usize, usize)>,
    sol: Option<(usize, f32, &DeviceSlice)>,
) -> Result<()> {
    let (prefix, frame, radius) = match window {
        Some((p, f, r))
            if p > 0
                && p < tokens
                && f > 0
                && (tokens - p) % f == 0
                && tokens <= i32::MAX as usize =>
        {
            if r >= (tokens - p) / f - 1 {
                (0, 0, 0)
            } else {
                (p, f, r)
            }
        }
        Some(_) => return Err(Error::shape("时间窗口布局非法")),
        None => (0, 0, 0),
    };
    if tokens == 0 || heads == 0 {
        return Err(Error::shape(format!(
            "flash_attention: tokens/heads 必须为正（tokens={tokens}, heads={heads}）"
        )));
    }
    let expect = |name: &str, view: &DeviceSlice| {
        let expected = check_dims(name, &[tokens, heads, HEAD_DIM], FP16_BYTES)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect("q", q)?;
    expect("k", k)?;
    expect("v", v)?;
    expect("out", out)?;
    expect_aligned16("q", q.as_ptr())?;
    expect_aligned16("k", k.as_ptr())?;
    expect_aligned16("v", v.as_ptr())?;
    expect_aligned16("out", out.as_ptr())?;
    same_device(&[*q, *k, *v, *out])?;

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtFlashAttentionDesc {
            prefix: sol.map_or(prefix, |s| s.0) as i32,
            frame: frame as i32,
            radius: radius as i32,
            q: q.as_ptr(),
            k: k.as_ptr(),
            v: v.as_ptr(),
            output: out.as_mut_ptr(),
            tokens: tokens as i32,
            heads: heads as i32,
            softmax_scale: 1.0f32 / (HEAD_DIM as f32).sqrt(),
            stream: stream.as_raw(),
        };
        let status = if let Some((_, tau, scratch)) = sol {
            unsafe { abi::h3rt_sol_attention_fp16(&desc, tau, scratch.as_mut_ptr(), scratch.len()) }
        } else {
            unsafe { abi::h3rt_flash_attention_fp16(&desc) }
        };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "flash_attention"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (
            q, k, v, out, tokens, heads, stream, prefix, frame, radius, sol,
        );
        Err(backend_missing("flash_attention"))
    }
}

/// split-KV Flash Attention：partial + merge 两内核。
///
/// 形状/布局（全部行主序、设备端）：`q/k/v/out` 均为 `[tokens, heads, 128]`
/// FP16；`workspace` 为 `[tokens, heads, segments, 130]` FP32（调用方分配，
/// 字节数必须等于 `split_kv_workspace_bytes(tokens, heads, segments)`，
/// 即 tokens·heads·segments·520）。
/// 单位：`tokens/heads/segments` 为元素数；缩放 $1/\sqrt{128}$。
/// 所有权：缓冲由调用方持有；本函数在 `stream` 上入队。
/// 错误条件：tokens/heads/segments 为零；指针 16 字节不对齐；workspace
/// 字节数不符；不同设备；默认构建。
/// 分段合并未做目标机验收。
pub fn split_kv_attention(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    workspace: &DeviceSlice,
    out: &DeviceSlice,
    tokens: usize,
    heads: usize,
    segments: usize,
    stream: OnecatStream,
) -> Result<()> {
    if tokens == 0 || heads == 0 || segments == 0 {
        return Err(Error::shape(format!(
            "split_kv_attention: tokens/heads/segments 必须为正（tokens={tokens}, heads={heads}, segments={segments}）"
        )));
    }
    let expect = |name: &str, view: &DeviceSlice| {
        let expected = check_dims(name, &[tokens, heads, HEAD_DIM], FP16_BYTES)?;
        if view.len() != expected {
            Err(Error::shape(format!(
                "{name}: 实际 {} 字节，期望 {expected} 字节",
                view.len()
            )))
        } else {
            Ok(())
        }
    };
    expect("q", q)?;
    expect("k", k)?;
    expect("v", v)?;
    expect("out", out)?;
    let ws_expected = split_kv_workspace_bytes(tokens, heads, segments)?;
    if workspace.len() != ws_expected {
        return Err(Error::shape(format!(
            "workspace: 实际 {} 字节，期望 {} 字节（tokens·heads·segments·520）",
            workspace.len(),
            ws_expected
        )));
    }
    expect_aligned16("q", q.as_ptr())?;
    expect_aligned16("k", k.as_ptr())?;
    expect_aligned16("v", v.as_ptr())?;
    expect_aligned16("out", out.as_ptr())?;
    expect_aligned16("workspace", workspace.as_ptr())?;
    same_device(&[*q, *k, *v, *workspace, *out])?;

    #[cfg(feature = "sm70")]
    {
        let desc = abi::H3rtSplitKvAttentionDesc {
            q: q.as_ptr(),
            k: k.as_ptr(),
            v: v.as_ptr(),
            workspace: workspace.as_mut_ptr(),
            output: out.as_mut_ptr(),
            tokens: tokens as i32,
            heads: heads as i32,
            segments: segments as i32,
            softmax_scale: 1.0f32 / (HEAD_DIM as f32).sqrt(),
            stream: stream.as_raw(),
        };
        let status = unsafe { abi::h3rt_split_kv_attention_fp16(&desc) };
        if status != abi::H3RT_OK {
            return Err(abi::status_error(status, "split_kv_attention"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (q, k, v, workspace, out, tokens, heads, segments, stream);
        Err(backend_missing("split_kv_attention"))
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

    /// 分块 Flash Attention 描述符（字段序同步 h3rt.h）。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtFlashAttentionDesc {
        pub q: *const c_void,
        pub k: *const c_void,
        pub v: *const c_void,
        pub output: *mut c_void,
        pub tokens: i32,
        pub heads: i32,
        pub softmax_scale: f32,
        pub stream: *mut c_void,
        pub prefix: i32,
        pub frame: i32,
        pub radius: i32,
    }

    /// split-KV Flash Attention 描述符（字段序同步 h3rt.h）。
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct H3rtSplitKvAttentionDesc {
        pub q: *const c_void,
        pub k: *const c_void,
        pub v: *const c_void,
        pub workspace: *mut c_void,
        pub output: *mut c_void,
        pub tokens: i32,
        pub heads: i32,
        pub segments: i32,
        pub softmax_scale: f32,
        pub stream: *mut c_void,
    }

    unsafe extern "C" {
        pub fn h3rt_sol_attention_fp16(
            desc: *const H3rtFlashAttentionDesc,
            tau: f32,
            scratch: *mut c_void,
            bytes: usize,
        ) -> i32;
        pub fn h3rt_flash_attention_fp16(desc: *const H3rtFlashAttentionDesc) -> i32;
        pub fn h3rt_split_kv_attention_fp16(desc: *const H3rtSplitKvAttentionDesc) -> i32;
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
