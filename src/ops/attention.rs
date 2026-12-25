//! 双向注意力。
//!
//! `dense_sdpa`：所有模态共享同一段序列的双向稠密注意力，优先使用
//! 1CatRT `onecat_vision_varlen_sdpa_fp16`（Flash 风格，不生成完整
//! 分数矩阵；FP32 softmax 统计）。
//!
//! 约定
//! - Q/K/V 为三个独立连续数组 `[T, heads, 128]` FP16（真实规格每卡
//!   14 头），输出同形；四个数据指针均 16 字节对齐走 D=128 快路径。
//! - `cu_seqlens` 为设备端 i32 数组 `[0, T]`（长度 2），`num_images = 1`，
//!   让不同模态的 token 互相可见（双向，禁因果遮罩）。
//! - 缩放 `scale = 1/√128`（显式传入，不依赖库默认）。
//! - 每卡只做本卡 14 个头，不交换 KV。
//!
//! 默认构建下只做参数校验并返回“无 GPU 后端”错误。

use crate::error::{Error, Result};
use crate::ops::flash;
use crate::ops::sparse::{Selection, SparseExecutor, TileMap};
use crate::runtime::ffi::FP16_BYTES;
#[cfg(not(feature = "sm70"))]
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::check_dims;
use crate::runtime::ffi::expect_aligned16;
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// 真实规格头维（TP4 规则）。
pub const HEAD_DIM: usize = 128;

/// 注意力后端候选。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttentionBackend {
    /// 1CatRT varlen SDPA（稠密基线，`dense_sdpa`）。
    #[default]
    Dense,
    /// Volta 分块 Flash Attention（`flash::flash_attention`；DiT 整段主干已启用）。
    Flash,
    /// split-KV partial + merge（`flash::split_kv_attention`）；`segments` 必须 ≥ 1。
    SplitKv { segments: usize },
}

/// 双向稠密 SDPA 主机参考。
///
/// 输入 f32、输出 f32；QK 点积与 softmax 的 max/sum 用 f64 内部计算
/// （仅主机参考/测试用，不是设备路径，无精度选择器）。
/// 形状/布局：q/k/v 均为 `[tokens, heads, 128]` f32 行主序（与 `dense_sdpa`
/// 同布局），输出同形。单位：`scale` 为显式缩放（与 `dense_sdpa` 一致
/// 取 $1/\sqrt{128}$）。
/// 错误条件：输入长度与 tokens×heads×128 不符（panic，参考函数误用）。
pub fn dense_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    heads: usize,
    scale: f64,
) -> Vec<f32> {
    let n = tokens * heads * HEAD_DIM;
    debug_assert_eq!(q.len(), n, "dense_reference: q 长度不符");
    debug_assert_eq!(k.len(), n, "dense_reference: k 长度不符");
    debug_assert_eq!(v.len(), n, "dense_reference: v 长度不符");
    let inner = heads * HEAD_DIM;
    let range = |t: usize, h: usize| t * inner + h * HEAD_DIM..t * inner + (h + 1) * HEAD_DIM;
    let mut out = vec![0.0f32; n];
    for h in 0..heads {
        for tq in 0..tokens {
            let scores: Vec<f64> = (0..tokens)
                .map(|tk| {
                    let (qa, kb) = (range(tq, h), range(tk, h));
                    q[qa]
                        .iter()
                        .zip(k[kb].iter())
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let max_s = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
            let total: f64 = exps.iter().sum();
            for d in 0..HEAD_DIM {
                let acc: f64 = (0..tokens)
                    .map(|tk| exps[tk] * v[tk * inner + h * HEAD_DIM + d] as f64)
                    .sum();
                out[tq * inner + h * HEAD_DIM + d] = (acc / total) as f32;
            }
        }
    }
    out
}

/// 主机参考分发器：按 backend 分发到三个主机参考。
///
/// Dense → `dense_reference`（f64 内部）；Flash → `flash::flash_reference`
/// （f32 块逻辑）；SplitKv → `flash::split_kv_reference`（f32 partial+merge）。
/// 形状/布局/单位：同 `dense_reference`。
/// 错误条件：`SplitKv { segments: 0 }`（panic，非法后端配置）。
pub fn attention_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    heads: usize,
    backend: &AttentionBackend,
    scale: f64,
) -> Vec<f32> {
    match backend {
        AttentionBackend::Dense => dense_reference(q, k, v, tokens, heads, scale),
        AttentionBackend::Flash => flash::flash_reference(q, k, v, tokens, heads, scale),
        AttentionBackend::SplitKv { segments } => {
            if *segments == 0 {
                panic!("attention_reference: SplitKv.segments 必须 ≥ 1");
            }
            flash::split_kv_reference(q, k, v, tokens, heads, *segments, scale)
        }
    }
}

/// 双向稠密 SDPA。
///
/// 形状/布局（全部行主序、设备端、FP16）：`q/k/v/out` 均为
/// `[tokens, heads, 128]`；`cu_seqlens` 为设备端 `[0, tokens]` i32。
/// 单位：`tokens/heads` 为元素数；缩放为 `1/√128`。
/// 所有权：缓冲由调用方持有；`cu_seqlens` 由调用方在设备端预置
/// （一次推理内不变，只建一次）。本函数在 `stream` 上入队。
/// 错误条件：tokens/heads 为零；头维不是 128；指针 16 字节不对齐；
/// 字节数不符；不同设备；默认构建。
pub fn dense_sdpa(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    cu_seqlens: &DeviceSlice,
    out: &DeviceSlice,
    tokens: usize,
    heads: usize,
    stream: OnecatStream,
) -> Result<()> {
    if tokens == 0 || heads == 0 {
        return Err(Error::shape(format!(
            "dense_sdpa: tokens/heads 必须为正（tokens={tokens}, heads={heads}）"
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
    let qkv_dims = [tokens, heads, HEAD_DIM];
    expect("q", q, &qkv_dims)?;
    expect("k", k, &qkv_dims)?;
    expect("v", v, &qkv_dims)?;
    expect("out", out, &qkv_dims)?;
    let cu_expected = check_dims("cu_seqlens", &[2], crate::runtime::ffi::I32_BYTES)?;
    if cu_seqlens.len() < cu_expected {
        return Err(Error::shape(format!(
            "cu_seqlens: 至少需要 2 个 i32（[0, {tokens}]），实际 {} 字节",
            cu_seqlens.len()
        )));
    }
    expect_aligned16("q", q.as_ptr())?;
    expect_aligned16("k", k.as_ptr())?;
    expect_aligned16("v", v.as_ptr())?;
    expect_aligned16("out", out.as_ptr())?;
    same_device(&[*q, *k, *v, *cu_seqlens, *out])?;

    #[cfg(feature = "sm70")]
    {
        use crate::runtime::ffi::bindings::OnecatVisionSdpaDesc;
        use crate::runtime::ffi::c;
        use crate::runtime::ffi::status_error;

        let desc = OnecatVisionSdpaDesc {
            q: q.as_ptr(),
            k: k.as_ptr(),
            v: v.as_ptr(),
            cu_seqlens: cu_seqlens.as_ptr() as *const i32,
            output: out.as_mut_ptr(),
            total_tokens: tokens as i32,
            num_images: 1,
            num_heads: heads as i32,
            head_dim: HEAD_DIM as i32,
            softmax_scale: 1.0f32 / (HEAD_DIM as f32).sqrt(),
        };
        let status = unsafe { c::onecat_vision_varlen_sdpa_fp16(&desc, stream) };
        if !status.is_ok() {
            return Err(status_error(status, "dense_sdpa"));
        }
        Ok(())
    }
    #[cfg(not(feature = "sm70"))]
    {
        let _ = (q, k, v, cu_seqlens, out, tokens, heads, stream);
        Err(backend_missing("dense_sdpa"))
    }
}

/// 稀疏注意力分发钩子（E 组）：把共享 TileMap 与路由器 Selection 交给
/// `Sm70SparseExecutor`。形状/约定同 `dense_sdpa`（固定 128 头维、FP16）；
/// 默认构建返回 `sparse.execute_device` 后端缺失，不执行主机回退。
#[allow(clippy::too_many_arguments)]
pub fn sparse_sdpa(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    out: &DeviceSlice,
    tiles: &TileMap,
    selection: &Selection,
    tokens: usize,
    heads: usize,
    scale: f32,
    stream: OnecatStream,
) -> Result<()> {
    crate::ops::sparse::Sm70SparseExecutor
        .execute_device(q, k, v, out, tiles, selection, tokens, heads, scale, stream)
}

/// sm70 设备分发器：Dense → `dense_sdpa`、Flash →
/// `flash::flash_attention`、SplitKv → `flash::split_kv_attention`。
///
/// tp4.rs 不接入（不可改）；默认 `AttentionBackend::default() = Dense`
/// 下行为与现状完全一致。
///
/// 形状/布局：同 `dense_sdpa`。`workspace` 仅 SplitKv 使用（字节数必须
/// 等于 `flash::split_kv_workspace_bytes(tokens, heads, segments)`）；
/// Dense/Flash 忽略该参数（传 `None` 或已分配缓冲均可）。
/// `cu_seqlens` 仅 Dense 使用；Flash/SplitKv 为整段双向，不需要掩码边界。
/// 错误条件：同各后端封装；SplitKv 未提供 workspace。
#[cfg(feature = "sm70")]
pub fn attention_dispatch(
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    cu_seqlens: &DeviceSlice,
    out: &DeviceSlice,
    workspace: Option<&DeviceSlice>,
    tokens: usize,
    heads: usize,
    backend: &AttentionBackend,
    stream: OnecatStream,
) -> Result<()> {
    match backend {
        AttentionBackend::Dense => dense_sdpa(q, k, v, cu_seqlens, out, tokens, heads, stream),
        AttentionBackend::Flash => flash::flash_attention(q, k, v, out, tokens, heads, stream),
        AttentionBackend::SplitKv { segments } => {
            let bytes = flash::split_kv_workspace_bytes(tokens, heads, *segments)?;
            let ws = workspace.ok_or_else(|| {
                Error::shape(format!(
                    "attention_dispatch: SplitKv{{ segments: {segments} }} 需要 workspace（{} 字节）",
                    bytes
                ))
            })?;
            flash::split_kv_attention(q, k, v, ws, out, tokens, heads, *segments, stream)
        }
    }
}
