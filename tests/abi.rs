//! C ABI 布局固定值：Rust repr(C) 描述符与项目内 C 头的偏移必须一致。
//!
//! 期望值由 clang 对 `native/onecat/onecat.h` 与 `native/include/h3rt.h`
//! 求 `offsetof`/`sizeof` 得到（2026-12-26，arm64 与 x86-64 上这些
//! 纯指针/int/float/bool 结构布局相同）：
//!
//! ```c
//! #include <stddef.h>
//! #include "native/onecat/onecat.h"
//! #include "native/include/h3rt.h"
//! // printf("%zu\n", offsetof(OnecatGemmFp16Desc, m)); ...
//! ```
//!
//! 本测试只读取 `std::mem::offset_of!`，不引用任何 extern 符号，
//! 默认构建即可运行；sm70 本地 ABI（latent/algotable 的 `mod abi`）
//! 固定值在各模块内 `#[cfg(feature = "sm70")]` 单测中。

use std::mem::offset_of;

use v100h3rt::runtime::ffi::bindings::{
    H3rtAdalnGatedAddDesc, H3rtAdalnModulatedRmsDesc, H3rtQkvSplitQkRopeDesc, OnecatGemmFp16Desc,
    OnecatRmsNormDesc, OnecatVisionSdpaDesc,
};

/// OnecatGemmFp16Desc（onecat.h）：a b bias c m n k alpha beta out_fp32
/// accumulate_fp32；总大小 56。
#[test]
#[cfg(target_pointer_width = "64")]
fn onecat_gemm_fp16_desc_layout() {
    assert_eq!(offset_of!(OnecatGemmFp16Desc, a), 0);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, b), 8);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, bias), 16);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, c), 24);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, m), 32);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, n), 36);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, k), 40);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, alpha), 44);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, beta), 48);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, out_fp32), 52);
    assert_eq!(offset_of!(OnecatGemmFp16Desc, accumulate_fp32), 53);
    assert_eq!(std::mem::size_of::<OnecatGemmFp16Desc>(), 56);
}

/// OnecatRmsNormDesc（onecat.h）：input hidden_inout residual_inout gate_z
/// weight output num_tokens num_heads hidden_size eps gemma_style；总大小 72。
#[test]
#[cfg(target_pointer_width = "64")]
fn onecat_rms_norm_desc_layout() {
    assert_eq!(offset_of!(OnecatRmsNormDesc, input), 0);
    assert_eq!(offset_of!(OnecatRmsNormDesc, hidden_inout), 8);
    assert_eq!(offset_of!(OnecatRmsNormDesc, residual_inout), 16);
    assert_eq!(offset_of!(OnecatRmsNormDesc, gate_z), 24);
    assert_eq!(offset_of!(OnecatRmsNormDesc, weight), 32);
    assert_eq!(offset_of!(OnecatRmsNormDesc, output), 40);
    assert_eq!(offset_of!(OnecatRmsNormDesc, num_tokens), 48);
    assert_eq!(offset_of!(OnecatRmsNormDesc, num_heads), 52);
    assert_eq!(offset_of!(OnecatRmsNormDesc, hidden_size), 56);
    assert_eq!(offset_of!(OnecatRmsNormDesc, eps), 60);
    assert_eq!(offset_of!(OnecatRmsNormDesc, gemma_style), 64);
    assert_eq!(std::mem::size_of::<OnecatRmsNormDesc>(), 72);
}

/// OnecatVisionSdpaDesc（onecat.h）：q k v cu_seqlens output total_tokens
/// num_images num_heads head_dim softmax_scale；总大小 64。
#[test]
#[cfg(target_pointer_width = "64")]
fn onecat_vision_sdpa_desc_layout() {
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, q), 0);
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, k), 8);
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, v), 16);
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, cu_seqlens), 24);
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, output), 32);
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, total_tokens), 40);
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, num_images), 44);
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, num_heads), 48);
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, head_dim), 52);
    assert_eq!(offset_of!(OnecatVisionSdpaDesc, softmax_scale), 56);
    assert_eq!(std::mem::size_of::<OnecatVisionSdpaDesc>(), 64);
}

/// h3rt_adaln_modulated_rms_desc（h3rt.h）：x weight mod_table rows
/// scale_chunk shift_chunk output tokens hidden eps stream；总大小 72。
#[test]
#[cfg(target_pointer_width = "64")]
fn h3rt_adaln_modulated_rms_desc_layout() {
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, x), 0);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, weight), 8);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, mod_table), 16);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, rows), 24);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, scale_chunk), 32);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, shift_chunk), 36);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, output), 40);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, tokens), 48);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, hidden), 52);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, eps), 56);
    assert_eq!(offset_of!(H3rtAdalnModulatedRmsDesc, stream), 64);
    assert_eq!(std::mem::size_of::<H3rtAdalnModulatedRmsDesc>(), 72);
}

/// h3rt_adaln_gated_add_desc（h3rt.h）：hidden_inout delta mod_table rows
/// gate_chunk tokens hidden stream；总大小 56。
#[test]
#[cfg(target_pointer_width = "64")]
fn h3rt_adaln_gated_add_desc_layout() {
    assert_eq!(offset_of!(H3rtAdalnGatedAddDesc, hidden_inout), 0);
    assert_eq!(offset_of!(H3rtAdalnGatedAddDesc, delta), 8);
    assert_eq!(offset_of!(H3rtAdalnGatedAddDesc, mod_table), 16);
    assert_eq!(offset_of!(H3rtAdalnGatedAddDesc, rows), 24);
    assert_eq!(offset_of!(H3rtAdalnGatedAddDesc, gate_chunk), 32);
    assert_eq!(offset_of!(H3rtAdalnGatedAddDesc, tokens), 36);
    assert_eq!(offset_of!(H3rtAdalnGatedAddDesc, hidden), 40);
    assert_eq!(offset_of!(H3rtAdalnGatedAddDesc, stream), 48);
    assert_eq!(std::mem::size_of::<H3rtAdalnGatedAddDesc>(), 56);
}

/// h3rt_qkv_split_qk_rope_desc（h3rt.h）：qkv q_norm k_norm angles q k v
/// tokens heads head_dim rope_half eps stream；总大小 88。
#[test]
#[cfg(target_pointer_width = "64")]
fn h3rt_qkv_split_qk_rope_desc_layout() {
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, qkv), 0);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, q_norm), 8);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, k_norm), 16);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, angles), 24);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, q), 32);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, k), 40);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, v), 48);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, tokens), 56);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, heads), 60);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, head_dim), 64);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, rope_half), 68);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, eps), 72);
    assert_eq!(offset_of!(H3rtQkvSplitQkRopeDesc, stream), 80);
    assert_eq!(std::mem::size_of::<H3rtQkvSplitQkRopeDesc>(), 88);
}

/// 状态码数值固定值：与 onecat.h / h3rt.h 宏逐一一致。
#[test]
fn status_code_values() {
    use v100h3rt::runtime::ffi::bindings::{H3rtStatus, OnecatStatus};
    assert_eq!(OnecatStatus::ONECAT_OK as i32, 0);
    assert_eq!(OnecatStatus::ONECAT_ERR_INVALID_ARG as i32, 1);
    assert_eq!(OnecatStatus::ONECAT_ERR_CUDA as i32, 2);
    assert_eq!(OnecatStatus::ONECAT_ERR_OOM as i32, 3);
    assert_eq!(OnecatStatus::ONECAT_ERR_UNSUPPORTED as i32, 4);
    assert_eq!(OnecatStatus::ONECAT_ERR_COMM as i32, 5);
    assert_eq!(OnecatStatus::ONECAT_ERR_IO as i32, 6);
    assert_eq!(OnecatStatus::ONECAT_ERR_CHECKSUM as i32, 7);
    assert_eq!(OnecatStatus::ONECAT_ERR_ABORTED as i32, 8);
    assert_eq!(OnecatStatus::ONECAT_ERR_FALLBACK_FORBIDDEN as i32, 9);
    assert_eq!(OnecatStatus::ONECAT_ERR_INTERNAL as i32, 10);
    assert_eq!(H3rtStatus::H3RT_OK as i32, 0);
    assert_eq!(H3rtStatus::H3RT_ERR_INVALID_ARG as i32, 1);
    assert_eq!(H3rtStatus::H3RT_ERR_CUDA as i32, 2);
    assert_eq!(H3rtStatus::H3RT_ERR_OOM as i32, 3);
    assert_eq!(H3rtStatus::H3RT_ERR_UNSUPPORTED as i32, 4);
    assert_eq!(H3rtStatus::H3RT_ERR_INTERNAL as i32, 10);
}
