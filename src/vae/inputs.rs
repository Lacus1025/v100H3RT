//! 条件输入几何：参考图片/视频的定尺寸与帧数规则，目标网格校验。
//!
//! 规则（生成管线“两条条件路径”第 2 条）：
//! - 参考图片：按目标面积或 2048 短边上限**等比缩小**（禁止放大），
//!   高宽向下对齐 32 像素；静图随后走视频 VAE 编码成帧对 latent；
//! - 参考视频：24 fps 完整保留帧，先限制为目标长度再向下对齐
//!   $17k+5$ 帧网格，少于 5 帧报错；画布参考 adapt_canvas，
//!   面积上限 768×1344；
//! - 目标：宽高须为正 32 倍数（像素 = 2 latent × 16 的 2×2 patch 对齐）。
//!
//! 单位：像素与帧数；参考视频时间轴按 24 fps，音频按 32 kHz /
//! 40 latent 帧每秒（见 `latent`）。本模块只做几何换算，不接触权重；
//! 禁止拿 2 fps 视觉样本替代视频 VAE 输入（见 PIPELINE）。

use crate::error::{Error, Result};

/// 参考视频/图片画布面积上限（像素²，768 × 1344）。
pub const REFERENCE_AREA_MAX: usize = 768 * 1344;
/// 参考图片短边上限（像素）。
pub const REFERENCE_SHORT_EDGE_MAX: usize = 2048;
/// 参考/目标视频的最少帧数（$17k+5$ 网格的最小值 k=0）。
pub const TARGET_MIN_FRAMES: usize = 5;
/// 参考与目标像素高宽的对齐粒度。
pub const TARGET_ALIGNMENT: usize = 32;

/// 参考图片定尺寸：等比缩小到不超过目标面积（与面积上限取小）与
/// 短边上限，高宽向下对齐 32 像素；禁止放大。
///
/// 参数均为像素。$scale = \min\left(1,\ \sqrt{\min(A_{target}, A_{max})
/// /A_{src}},\ S/\,\min(w_{src}, h_{src})\right)$，其中 $S$ 为短边上限；
/// 输出 $w = \lfloor w_{src}\cdot scale/32\rfloor\cdot 32$，高同理。
///
/// 错误：任一尺寸为 0，或对齐后任一边为 0（源图过小，禁止放大补齐）
/// 时返回 `Kind::Shape`。
pub fn reference_image_size(
    src_width: usize,
    src_height: usize,
    target_width: usize,
    target_height: usize,
) -> Result<(usize, usize)> {
    if src_width == 0 || src_height == 0 || target_width == 0 || target_height == 0 {
        return Err(Error::shape(format!(
            "参考/目标尺寸 {src_width}×{src_height} → {target_width}×{target_height} 含 0"
        )));
    }
    fit_canvas(
        src_width,
        src_height,
        target_width.saturating_mul(target_height),
        REFERENCE_SHORT_EDGE_MAX,
    )
}

fn fit_canvas(
    src_width: usize,
    src_height: usize,
    area: usize,
    short_limit: usize,
) -> Result<(usize, usize)> {
    let src_area = src_width as f64 * src_height as f64;
    let scale = (area.min(REFERENCE_AREA_MAX) as f64 / src_area)
        .sqrt()
        .min(1.0)
        .min(short_limit as f64 / src_width.min(src_height) as f64);
    let align =
        |v: usize| (v as f64 * scale / TARGET_ALIGNMENT as f64).floor() as usize * TARGET_ALIGNMENT;
    let width = align(src_width);
    let height = align(src_height);
    if width == 0 || height == 0 {
        return Err(Error::shape(format!(
            "参考图 {src_width}×{src_height} 缩小对齐后为 {width}×{height}，禁止放大到 32 对齐"
        )));
    }
    Ok((width, height))
}

/// 参考视频独立画布（宽、高，像素）。短边至多 768，面积至多 768×1344。
/// 不超过源尺寸，向下对齐 32，过小或退化的画布返回形状错误。
pub(crate) fn reference_video_size(width: usize, height: usize) -> Result<(usize, usize)> {
    if width == 0 || height == 0 {
        return Err(Error::shape("参考视频画布为空"));
    }
    fit_canvas(width, height, REFERENCE_AREA_MAX, 768)
}

#[test]
fn reference_canvas_respects_source_and_video_limits() {
    assert_eq!(reference_video_size(160, 96).unwrap(), (160, 96));
    assert_eq!(reference_video_size(1024, 1024).unwrap(), (768, 768));
    assert_eq!(reference_video_size(1920, 1080).unwrap(), (1344, 736));
    assert!(reference_video_size(0, 96).is_err());
}

/// 参考视频帧数：先限制为目标长度，再向下对齐 $17k+5$ 帧网格。
///
/// $cap = \min(F_{src}, F_{target})$，$k = \lfloor(cap-5)/17\rfloor$，
/// 输出 $17k+5$。参数为 24 fps 像素帧数。
///
/// 错误：$cap < 5$ 时返回 `Kind::Shape`。
pub fn reference_video_frames(src_frames: usize, target_frames: usize) -> Result<usize> {
    let cap = src_frames.min(target_frames);
    if cap < TARGET_MIN_FRAMES {
        return Err(Error::shape(format!(
            "参考视频 {} 帧 < 最少 {TARGET_MIN_FRAMES} 帧",
            cap
        )));
    }
    let k = (cap - TARGET_MIN_FRAMES) / CLIP_STEP;
    Ok(k * CLIP_STEP + TARGET_MIN_FRAMES)
}

/// 17 帧一步（$F = 17k+5$ 的步长，见 `latent::VideoClip`）。
const CLIP_STEP: usize = 17;

/// 目标网格校验：宽高为正 32 倍数（像素 = 2 latent 的 2×2 patch 对齐）。
///
/// 错误：任一维为 0 或非 32 倍数时返回 `Kind::Shape`（附 [w, h]）。
pub fn target_size_check(width: usize, height: usize) -> Result<()> {
    if width == 0 || height == 0 || width % TARGET_ALIGNMENT != 0 || height % TARGET_ALIGNMENT != 0
    {
        return Err(Error::shape(format!(
            "目标 {width}×{height} 须为正 {TARGET_ALIGNMENT} 倍数"
        ))
        .with_shape(vec![width, height]));
    }
    Ok(())
}
