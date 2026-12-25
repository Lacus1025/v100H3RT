//! 视频/音频 VAE 设备内核的本地 C ABI（自包含、无项目外依赖）。
//!
//! 对应 `native/sm70/media_{conv,norm,act,attn,vae_io}.cu`（30 个
//! `extern "C"` 入口，链接进 `libh3rt_sm70.so`）。描述符字段顺序与各
//! `.cu` 文件中的 `typedef struct` 一一对应；修改任一侧必须同步另一侧并
//! 更新本文件 `tests/vae.rs` 的布局固定值。
//!
//! 分层与 `src/ops/flash.rs` 的 D7 本地 ABI 一致：
//! - repr(C) 描述符与符号清单无条件编译（供默认构建做布局/清单测试）；
//! - `extern "C"` 声明只在 `sm70` 特性下编译，默认构建不存在任何 GPU 符号引用；
//! - 运行时缺库/缺符号由 `probe_media_symbols` 明确定位（dlopen/dlsym 只做
//!   存在性检查，不调用内核）。
//!
//! 约束：
//! - 仅 FP16 数据路径；FP32 只用于内部统计、累加、偏置与逐通道参数。
//! - 权重/激活由调用方转换并持有；f32 → FP16 的登记转换先做有限性与上溢
//!   预检（`f32_slice_to_f16_bytes_checked`），因为 `f32_to_f16_bits` 会把
//!   超出 65504 的有限值舍入为 ±Inf。
//! - 本模块不分配显存、不创建流；所有描述符里的 `stream` 由调用方给出。

#![allow(dead_code)]

use std::ffi::c_void;

use crate::error::{Error, Result};

/// H3 状态码（数值与 `native/include/h3rt.h` 一致）。
pub const H3RT_OK: i32 = 0;
pub const H3RT_ERR_INVALID_ARG: i32 = 1;
pub const H3RT_ERR_CUDA: i32 = 2;
pub const H3RT_ERR_OOM: i32 = 3;
pub const H3RT_ERR_UNSUPPORTED: i32 = 4;
pub const H3RT_ERR_INTERNAL: i32 = 10;

/// FP16 最大有限值（登记转换的预检上界）。
pub const F16_MAX: f32 = 65504.0;

// ---------------------------------------------------------------------------
// 描述符（repr(C)；字段顺序 = .cu 中 typedef struct）
// ---------------------------------------------------------------------------

/// `h3rt_media_conv3d_causal_fp16`（media_conv.cu）：因果 3D 卷积。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaConv3dCausalDesc {
    /// x [t, h, w, cin] FP16（NHWC）。
    pub x: *const c_void,
    /// weight [cout, cin, 3, 3, 3] FP16。
    pub weight: *const c_void,
    /// bias [cout] FP32。
    pub bias: *const f32,
    /// out [out_t, out_h, out_w, cout] FP16。
    pub out: *mut c_void,
    pub t: i32,
    pub h: i32,
    pub w: i32,
    pub cin: i32,
    pub cout: i32,
    /// 时间 tap 数（1 或 3）。
    pub taps: i32,
    pub time_stride: i32,
    pub spatial_stride: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_conv1d_fp16`（media_conv.cu）：1D 零 pad 卷积。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaConv1dDesc {
    pub x: *const c_void,
    pub weight: *const c_void,
    pub bias: *const f32,
    pub out: *mut c_void,
    pub length: i32,
    pub cin: i32,
    pub cout: i32,
    pub kernel: i32,
    pub dilation: i32,
    pub stride: i32,
    pub padding: i32,
    pub has_bias: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_conv1d_transpose_fp16`（media_conv.cu）：转置卷积（上采样）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaConv1dTransposeDesc {
    pub x: *const c_void,
    pub weight: *const c_void,
    pub bias: *const f32,
    pub out: *mut c_void,
    pub length: i32,
    pub cin: i32,
    pub cout: i32,
    pub kernel: i32,
    pub rate: i32,
    pub padding: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_linear_fp16`（media_conv.cu）：行主序线性层。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaLinearDesc {
    pub x: *const c_void,
    pub weight: *const c_void,
    pub bias: *const f32,
    pub out: *mut c_void,
    pub rows: i32,
    pub in_dim: i32,
    pub out_dim: i32,
    pub has_bias: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_group_norm_silu_fp16`（media_norm.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaGroupNormSiluDesc {
    pub x: *const c_void,
    pub weight: *const f32,
    pub bias: *const f32,
    pub out: *mut c_void,
    pub t: i32,
    pub h: i32,
    pub w: i32,
    pub channels: i32,
    pub groups: i32,
    pub epsilon: f32,
    pub stream: *mut c_void,
}

/// `h3rt_media_rms_norm_fp16`（media_norm.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaRmsNormDesc {
    pub x: *const c_void,
    pub weight: *const f32,
    pub out: *mut c_void,
    pub rows: i32,
    pub dim: i32,
    pub epsilon: f32,
    pub stream: *mut c_void,
}

/// `h3rt_media_layer_norm_fp16`（media_norm.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaLayerNormDesc {
    pub x: *const c_void,
    pub weight: *const f32,
    pub bias: *const f32,
    pub out: *mut c_void,
    pub rows: i32,
    pub dim: i32,
    pub epsilon: f32,
    pub stream: *mut c_void,
}

/// `h3rt_media_silu_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaSiluDesc {
    pub x: *const c_void,
    pub out: *mut c_void,
    pub n: i64,
    pub stream: *mut c_void,
}

/// `h3rt_media_swiglu_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaSwigluDesc {
    pub x: *const c_void,
    pub out: *mut c_void,
    pub rows: i32,
    pub ffn: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_snake_encoder_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaSnakeEncoderDesc {
    pub x: *const c_void,
    pub alpha: *const f32,
    pub out: *mut c_void,
    pub length: i32,
    pub channels: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_snake_decoder_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaSnakeDecoderDesc {
    pub x: *const c_void,
    pub alpha_raw: *const f32,
    pub beta_raw: *const f32,
    pub upsample_filter: *const f32,
    pub downsample_filter: *const f32,
    pub out: *mut c_void,
    pub length: i32,
    pub channels: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_geglu_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaGegluDesc {
    pub gate: *const c_void,
    pub value: *const c_void,
    pub out: *mut c_void,
    pub n: i64,
    pub stream: *mut c_void,
}

/// `h3rt_media_posterior_split_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaPosteriorSplitDesc {
    pub moments: *const c_void,
    pub mean: *mut c_void,
    pub std: *mut c_void,
    pub plane: i32,
    pub c: i32,
    pub dist: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_channel_scale_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaChannelScaleDesc {
    pub x: *const c_void,
    pub mean: *const f32,
    pub std: *const f32,
    pub out: *mut c_void,
    pub n: i64,
    pub c: i32,
    pub plane: i64,
    pub forward: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_add_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaAddDesc {
    pub a: *const c_void,
    pub b: *const c_void,
    pub out: *mut c_void,
    pub n: i64,
    pub stream: *mut c_void,
}

/// `h3rt_media_axpby_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaAxpbyDesc {
    pub a: *const c_void,
    pub b: *const c_void,
    pub out: *mut c_void,
    pub alpha: f32,
    pub beta: f32,
    pub n: i64,
    pub stream: *mut c_void,
}

/// `h3rt_media_gated_add_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaGatedAddDesc {
    pub peers: [*const c_void; 3],
    pub bias: *const c_void,
    pub x: *mut c_void,
    pub delta: *const c_void,
    pub scale: *const f32,
    pub rows: i32,
    pub dim: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_clamp_fp16`（media_act.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaClampDesc {
    pub x: *const c_void,
    pub out: *mut c_void,
    pub n: i64,
    pub lo: f32,
    pub hi: f32,
    pub stream: *mut c_void,
}

/// `h3rt_media_qk_norm_rope_fp16`（media_attn.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaQkNormRopeDesc {
    pub x: *const c_void,
    pub angles: *const f32,
    pub tokens: i32,
    pub heads: i32,
    pub head_dim: i32,
    pub pairs: i32,
    pub eps: f32,
    pub stream: *mut c_void,
}

/// `h3rt_media_vit_attention_fp16`（media_attn.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaVitAttentionDesc {
    pub qkv: *const c_void,
    pub out: *mut c_void,
    pub tokens: i32,
    pub heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub stream: *mut c_void,
}

/// `h3rt_media_causal_attention_fp16`（media_attn.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaCausalAttentionDesc {
    pub qkv: *const c_void,
    pub out: *mut c_void,
    pub frames: i32,
    pub heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub stream: *mut c_void,
}

/// `h3rt_media_pool_heads_fp16`（media_attn.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaPoolHeadsDesc {
    pub attn: *const c_void,
    pub out: *mut c_void,
    pub frames: i32,
    pub heads: i32,
    pub head_dim: i32,
    pub latent: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_tile_gather_fp16`（media_vae_io.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaTileGatherDesc {
    pub latent: *const c_void,
    pub out: *mut c_void,
    pub channels: i32,
    pub frames: i32,
    pub latent_h: i32,
    pub latent_w: i32,
    pub tile_h: i32,
    pub tile_w: i32,
    pub start_y: i32,
    pub start_x: i32,
    pub first: i32,
    pub count: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_unpatchify_blend_fp16`（media_vae_io.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaUnpatchifyBlendDesc {
    pub projected: *const c_void,
    pub out: *mut c_void,
    pub row_starts: *const i32,
    pub row_overlaps: *const i32,
    pub tiles_y: i32,
    pub col_starts: *const i32,
    pub col_overlaps: *const i32,
    pub tiles_x: i32,
    pub canvas_frames: i32,
    pub height: i32,
    pub width: i32,
    pub tile_h: i32,
    pub tile_w: i32,
    pub tile_tokens: i32,
    pub patch_frames: i32,
    pub blend4: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_temporal_emit_fp16`（media_vae_io.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaTemporalEmitDesc {
    pub canvas: *const c_void,
    pub out: *mut c_void,
    pub pixel_mean: *const f32,
    pub pixel_std: *const f32,
    pub canvas_frames: i32,
    pub height: i32,
    pub width: i32,
    pub first: i32,
    pub count: i32,
    pub out_frames: i32,
    pub out_offset: i32,
    pub overlap: *const c_void,
    pub blend: i32,
    pub overlap_frames: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_overlap_save_fp16`（media_vae_io.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaOverlapSaveDesc {
    pub canvas: *const c_void,
    pub overlap: *mut c_void,
    pub canvas_frames: i32,
    pub height: i32,
    pub width: i32,
    pub tail_first: i32,
    pub tail_count: i32,
    pub overlap_frames: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_audio_denorm_transpose_fp16`（media_vae_io.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaAudioDenormTransposeDesc {
    pub x: *const c_void,
    pub out: *mut c_void,
    pub mean: *const f32,
    pub std: *const f32,
    pub channels: i32,
    pub sides: i32,
    pub frames: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_encoder_scatter_fp16`（media_vae_io.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaEncoderScatterDesc {
    pub rows: *const c_void,
    pub out: *mut c_void,
    pub mean: *const f32,
    pub std: *const f32,
    pub channels: i32,
    pub sides: i32,
    pub frames: i32,
    pub side: i32,
    pub normalize: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_transpose_plane_channel_fp16`（media_vae_io.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaTransposePlaneChannelDesc {
    pub x: *const c_void,
    pub out: *mut c_void,
    pub rows: i32,
    pub cols: i32,
    pub stream: *mut c_void,
}

/// `h3rt_media_pixel_norm_fp16`（media_vae_io.cu）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct H3rtMediaPixelNormDesc {
    pub x: *const c_void,
    pub out: *mut c_void,
    pub n: i64,
    pub mean3: *const f32,
    pub std3: *const f32,
    pub stream: *mut c_void,
}

// ---------------------------------------------------------------------------
// 符号清单（默认构建可测）
// ---------------------------------------------------------------------------

/// 媒体内核符号 → 所属源文件（CMake `h3rt_sm70` 目标需编译这 5 个
/// `sm70/media_*.cu`）。
pub const MEDIA_SYMBOLS: &[(&str, &str)] = &[
    ("h3rt_media_conv3d_causal_fp16", "native/sm70/media_conv.cu"),
    ("h3rt_media_conv1d_fp16", "native/sm70/media_conv.cu"),
    (
        "h3rt_media_conv1d_transpose_fp16",
        "native/sm70/media_conv.cu",
    ),
    ("h3rt_media_linear_fp16", "native/sm70/media_conv.cu"),
    (
        "h3rt_media_group_norm_silu_fp16",
        "native/sm70/media_norm.cu",
    ),
    ("h3rt_media_rms_norm_fp16", "native/sm70/media_norm.cu"),
    ("h3rt_media_layer_norm_fp16", "native/sm70/media_norm.cu"),
    ("h3rt_media_silu_fp16", "native/sm70/media_act.cu"),
    ("h3rt_media_swiglu_fp16", "native/sm70/media_act.cu"),
    ("h3rt_media_snake_encoder_fp16", "native/sm70/media_act.cu"),
    ("h3rt_media_snake_decoder_fp16", "native/sm70/media_act.cu"),
    ("h3rt_media_geglu_fp16", "native/sm70/media_act.cu"),
    (
        "h3rt_media_posterior_split_fp16",
        "native/sm70/media_act.cu",
    ),
    ("h3rt_media_channel_scale_fp16", "native/sm70/media_act.cu"),
    ("h3rt_media_add_fp16", "native/sm70/media_act.cu"),
    ("h3rt_media_axpby_fp16", "native/sm70/media_act.cu"),
    ("h3rt_media_gated_add_fp16", "native/sm70/media_act.cu"),
    ("h3rt_media_clamp_fp16", "native/sm70/media_act.cu"),
    ("h3rt_media_qk_norm_rope_fp16", "native/sm70/media_attn.cu"),
    ("h3rt_media_vit_attention_fp16", "native/sm70/media_attn.cu"),
    (
        "h3rt_media_causal_attention_fp16",
        "native/sm70/media_attn.cu",
    ),
    ("h3rt_media_pool_heads_fp16", "native/sm70/media_attn.cu"),
    ("h3rt_media_tile_gather_fp16", "native/sm70/media_vae_io.cu"),
    (
        "h3rt_media_unpatchify_blend_fp16",
        "native/sm70/media_vae_io.cu",
    ),
    (
        "h3rt_media_temporal_emit_fp16",
        "native/sm70/media_vae_io.cu",
    ),
    (
        "h3rt_media_overlap_save_fp16",
        "native/sm70/media_vae_io.cu",
    ),
    (
        "h3rt_media_audio_denorm_transpose_fp16",
        "native/sm70/media_vae_io.cu",
    ),
    (
        "h3rt_media_encoder_scatter_fp16",
        "native/sm70/media_vae_io.cu",
    ),
    (
        "h3rt_media_transpose_plane_channel_fp16",
        "native/sm70/media_vae_io.cu",
    ),
    ("h3rt_media_pixel_norm_fp16", "native/sm70/media_vae_io.cu"),
];

/// 状态码 → 项目错误（风格对齐 `ops::flash` 的 `status_error`）。
pub fn status_error(status: i32, op: &str) -> Error {
    match status {
        H3RT_OK => Error::other(format!("{op}: 内核状态异常（成功但被当作失败）")),
        H3RT_ERR_INVALID_ARG => Error::shape(format!("{op}: 内核拒绝参数（H3RT_ERR_INVALID_ARG）")),
        H3RT_ERR_CUDA => Error::device(format!("{op}: CUDA 执行失败（H3RT_ERR_CUDA）")),
        H3RT_ERR_OOM => Error::device(format!("{op}: 设备显存不足（H3RT_ERR_OOM）")),
        H3RT_ERR_UNSUPPORTED => Error::spec(format!(
            "{op}: 内核不支持该形状或模式（H3RT_ERR_UNSUPPORTED）"
        )),
        other => Error::device(format!("{op}: 未知内核状态 {other}")),
    }
}

// ---------------------------------------------------------------------------
// 登记转换：f32 → FP16（有限性/上溢预检）与回读
// ---------------------------------------------------------------------------

/// 把 f32 切片转换为小端 FP16 位字节（每值 2 字节）。
///
/// 预检：任一值非有限或 $|x| > 65504$ 报 `Kind::Tensor`（带张量名与首个
/// 违规下标），不静默饱和为 Inf；随后调用项目登记的
/// `weights::load::f32_to_f16_bits`（就近舍入，次正规到 ±0）。
/// 预检是为了让 GPU 侧看到与主机登记一致的有限输入。
///
/// 所有权：返回新分配的字节缓冲（长度 = `values.len() * 2`）。
pub fn f32_slice_to_f16_bytes_checked(name: &str, values: &[f32]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::tensor(
                name,
                format!("第 {index} 个值非有限（{value}），拒绝写入 FP16 设备缓冲"),
            ));
        }
        if value.abs() > F16_MAX {
            return Err(Error::tensor(
                name,
                format!("第 {index} 个值 {value} 超出 FP16 最大有限值 {F16_MAX}"),
            ));
        }
        out.extend_from_slice(&crate::weights::load::f32_to_f16_bits(value).to_le_bytes());
    }
    Ok(out)
}

/// 把小端 FP16 字节缓冲转回 f32 向量（D2H 回读后格式转换，不做数值计算）。
///
/// 错误条件：字节数为奇数。
pub fn f16_bytes_to_f32(name: &str, bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(Error::shape(format!(
            "{name}: FP16 字节数 {} 为奇数",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|pair| {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            f32::from_bits(crate::weights::load::f16_to_f32_bits(bits))
        })
        .collect())
}

// ---------------------------------------------------------------------------
// 运行时符号探针（仅 sm70）
// ---------------------------------------------------------------------------

#[cfg(feature = "sm70")]
mod probe {
    use super::MEDIA_SYMBOLS;
    use std::ffi::{c_char, c_int, c_void};

    /// `libh3rt_sm70.so` 的运行时文件名（与 `native/CMakeLists.txt` 目标名一致）。
    pub const MEDIA_LIB_NAME: &str = "libh3rt_sm70.so";

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    /// 符号探针结果。
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct MediaProbe {
        /// 已解析的符号名。
        pub available: Vec<&'static str>,
        /// 缺失的符号及所属源文件（依赖诊断）。
        pub missing: Vec<(&'static str, &'static str)>,
    }

    impl MediaProbe {
        /// 全部符号可用。
        pub fn all_present(&self) -> bool {
            self.missing.is_empty()
        }

        /// 首个缺失依赖的完整诊断文本。
        pub fn first_missing_detail(&self) -> Option<String> {
            self.missing.first().map(|(symbol, file)| {
                format!(
                    "{symbol}（{file}）：libh3rt_sm70.so 未构建或未链接；请以 native/CMakeLists.txt 的 h3rt_sm70 目标编译并设置 H3RT_NATIVE_LIB_DIR"
                )
            })
        }
    }

    fn lookup(handle: *mut c_void, symbol: &str) -> bool {
        if handle.is_null() {
            return false;
        }
        let mut name: Vec<u8> = symbol.as_bytes().to_vec();
        name.push(0);
        let found = unsafe { dlsym(handle, name.as_ptr() as *const c_char) };
        !found.is_null()
    }

    /// 探测媒体内核符号：先后查主程序已加载映像（链接期 `libh3rt_sm70`
    /// 的符号会在此可见），再尝试 `dlopen("libh3rt_sm70.so")`。
    ///
    /// 只读探测，不调用任何内核；不触碰 CUDA 上下文。
    pub fn probe_media_symbols() -> MediaProbe {
        const RTLD_NOW: c_int = 2;
        let mut handles: Vec<*mut c_void> = Vec::new();
        let main = unsafe { dlopen(std::ptr::null(), RTLD_NOW) };
        if !main.is_null() {
            handles.push(main);
        }
        let mut lib_name = MEDIA_LIB_NAME.as_bytes().to_vec();
        lib_name.push(0);
        let lib = unsafe { dlopen(lib_name.as_ptr() as *const c_char, RTLD_NOW) };
        let lib_opened = !lib.is_null();
        if lib_opened {
            handles.push(lib);
        }
        let mut available = Vec::new();
        let mut missing = Vec::new();
        for (symbol, file) in MEDIA_SYMBOLS {
            if handles.iter().any(|&handle| lookup(handle, symbol)) {
                available.push(*symbol);
            } else {
                missing.push((*symbol, *file));
            }
        }
        for handle in handles {
            unsafe { dlclose(handle) };
        }
        let _ = lib_opened;
        MediaProbe { available, missing }
    }
}

#[cfg(feature = "sm70")]
pub use probe::{MEDIA_LIB_NAME, MediaProbe, probe_media_symbols};

/// 确保全部媒体内核符号可用；首个缺失项给出具体依赖与构建指引。
#[cfg(feature = "sm70")]
pub fn ensure_media_kernels() -> Result<()> {
    let probe = probe_media_symbols();
    if let Some(detail) = probe.first_missing_detail() {
        return Err(Error::device(format!("媒体内核符号缺失：{detail}")));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// extern 声明（仅 sm70 编译）
// ---------------------------------------------------------------------------

#[cfg(feature = "sm70")]
unsafe extern "C" {
    /// 写到 NHWC 根卡输出的 [offset,offset+cout) 通道，pitch 单位为元素。
    pub fn h3rt_media_conv3d_shard_fp16(
        desc: *const H3rtMediaConv3dCausalDesc,
        pitch: i32,
        offset: i32,
    ) -> i32;
    pub fn h3rt_media_conv3d_causal_fp16(desc: *const H3rtMediaConv3dCausalDesc) -> i32;
    pub fn h3rt_media_conv1d_fp16(desc: *const H3rtMediaConv1dDesc) -> i32;
    pub fn h3rt_media_conv1d_transpose_fp16(desc: *const H3rtMediaConv1dTransposeDesc) -> i32;
    pub fn h3rt_media_linear_fp16(desc: *const H3rtMediaLinearDesc) -> i32;
    pub fn h3rt_media_group_norm_silu_fp16(desc: *const H3rtMediaGroupNormSiluDesc) -> i32;
    pub fn h3rt_media_rms_norm_fp16(desc: *const H3rtMediaRmsNormDesc) -> i32;
    pub fn h3rt_media_layer_norm_fp16(desc: *const H3rtMediaLayerNormDesc) -> i32;
    pub fn h3rt_media_silu_fp16(desc: *const H3rtMediaSiluDesc) -> i32;
    pub fn h3rt_media_swiglu_fp16(desc: *const H3rtMediaSwigluDesc) -> i32;
    pub fn h3rt_media_snake_encoder_fp16(desc: *const H3rtMediaSnakeEncoderDesc) -> i32;
    pub fn h3rt_media_snake_decoder_fp16(desc: *const H3rtMediaSnakeDecoderDesc) -> i32;
    pub fn h3rt_media_geglu_fp16(desc: *const H3rtMediaGegluDesc) -> i32;
    pub fn h3rt_media_posterior_split_fp16(desc: *const H3rtMediaPosteriorSplitDesc) -> i32;
    pub fn h3rt_media_channel_scale_fp16(desc: *const H3rtMediaChannelScaleDesc) -> i32;
    pub fn h3rt_media_add_fp16(desc: *const H3rtMediaAddDesc) -> i32;
    pub fn h3rt_media_axpby_fp16(desc: *const H3rtMediaAxpbyDesc) -> i32;
    pub fn h3rt_media_gated_add_fp16(desc: *const H3rtMediaGatedAddDesc) -> i32;
    pub fn h3rt_media_clamp_fp16(desc: *const H3rtMediaClampDesc) -> i32;
    pub fn h3rt_media_qk_norm_rope_fp16(desc: *const H3rtMediaQkNormRopeDesc) -> i32;
    pub fn h3rt_media_vit_attention_fp16(desc: *const H3rtMediaVitAttentionDesc) -> i32;
    pub fn h3rt_media_causal_attention_fp16(desc: *const H3rtMediaCausalAttentionDesc) -> i32;
    pub fn h3rt_media_pool_heads_fp16(desc: *const H3rtMediaPoolHeadsDesc) -> i32;
    pub fn h3rt_media_tile_gather_fp16(desc: *const H3rtMediaTileGatherDesc) -> i32;
    pub fn h3rt_media_unpatchify_blend_fp16(desc: *const H3rtMediaUnpatchifyBlendDesc) -> i32;
    pub fn h3rt_media_temporal_emit_fp16(desc: *const H3rtMediaTemporalEmitDesc) -> i32;
    pub fn h3rt_media_overlap_save_fp16(desc: *const H3rtMediaOverlapSaveDesc) -> i32;
    pub fn h3rt_media_audio_denorm_transpose_fp16(
        desc: *const H3rtMediaAudioDenormTransposeDesc,
    ) -> i32;
    pub fn h3rt_media_encoder_scatter_fp16(desc: *const H3rtMediaEncoderScatterDesc) -> i32;
    pub fn h3rt_media_transpose_plane_channel_fp16(
        desc: *const H3rtMediaTransposePlaneChannelDesc,
    ) -> i32;
    pub fn h3rt_media_pixel_norm_fp16(desc: *const H3rtMediaPixelNormDesc) -> i32;
}
