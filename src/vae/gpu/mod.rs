//! 视频/音频 VAE 的 GPU 执行层（设备会话、算子封装、分块计划）。
//!
//! 结构：
//! - **主机侧计划（默认构建可编译、可单测）**：`VideoDecodePlan`（时间片 +
//!   空间 tile + RoPE 角）、`VideoEncodePlan`（17 帧剪辑与末剪辑补帧）、
//!   `AudioDecodePlan`（卷积边界上下文与分段）、`AudioEncodePlan`（右补零
//!   到整 latent 帧）。与 `src/vae/video.rs`、`audio.rs` 的主机参考逐项对应。
//! - **设备层（仅 `sm70`）**：`VaeDevice` 独占一个 `RankContext` 会话（独立
//!   于 DiT 的四卡 worker 线程；视频 TP4 使用逻辑卡 0..3，根卡为 0，由调用方经
//!   `CUDA_VISIBLE_DEVICES` 选择可见设备），提供 16 字节对齐显存张量
//!   `DevTensor`、H2D/D2H 与 30 个内核的一对一安全封装（`abi` 描述符 +
//!   防御性形状校验 + 状态码转错）。
//! - **网络执行（仅 `sm70`）**：`video_decode::VideoDecoderGpu`、
//!   `video_encode::VideoEncoderGpu`、`audio_decode::AudioDecoderGpu`、
//!   `audio_encode::AudioEncoderGpu`，权重经主机参考同款 `from_index` 按
//!   登记键装载为 f32 后，做受检 f32→FP16 转换并上传设备（FP32 只保留
//!   偏置、归一化统计、逐通道参数与像素映射常量）。
//!
//! 约束（与项目总约束一致）：
//! - 仅 FP16 数据路径，FP32 只用于内部累加/统计/参数；无生产 CPU 回退，
//!   无精度选择器。默认构建下所有设备入口返回“无 GPU 后端”错误。
//! - 取消/失败：视频 TP4 用 `Mesh::drain` 等待各卡计算流，在
//!   回收显存前等待已提交工作完成（`Drop` 由 `RankContext` 逆序同步并
//!   销毁会话）。上层取消时停止提交新分块并等待在途分块结束。
//! - 全部内核位于项目内 `native/sm70/media_*.cu`，不依赖项目外源码或
//!   服务器绝对路径；`libh3rt_sm70.so` 由 `native/CMakeLists.txt` 构建。

use crate::error::{Error, Result};
use crate::vae::audio::{AudioDecoderConfig, AudioEncoderConfig};
use crate::vae::video::{VideoDecoderConfig, VideoEncoderConfig};
use crate::vae::{
    CHUNK_FRAMES, CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS, CLIP_LENGTH, FRAME_PRE_PADDING,
    SPATIAL_RATIO, TEMPORAL_RATIO, TOKEN_DROP, TemporalPlan, TileAxis, split_tiles,
};

#[cfg(feature = "sm70")]
mod device;
#[cfg(feature = "sm70")]
mod mesh;
#[cfg(feature = "sm70")]
pub use device::{DevTensor, VaeDevice};

#[cfg(feature = "sm70")]
pub mod audio_decode;
#[cfg(feature = "sm70")]
pub mod audio_encode;
#[cfg(feature = "sm70")]
pub mod video_decode;
#[cfg(feature = "sm70")]
pub mod video_encode;

// ---------------------------------------------------------------------------
// 公共常量（与主机参考一致）
// ---------------------------------------------------------------------------

/// SnakeBeta 重采样滤波器 tap 数。
pub const RESAMPLE_TAPS: usize = 12;
/// SnakeBeta 激活对输入的支持半径（样本）。
pub const SNAKE_SUPPORT: isize = 5;
/// 每段 AMP 块（3 unit 链式残差）对段输入的支持半径（样本）。
pub const RESBLOCK_SUPPORT: isize = 74;
/// 音频解码器每段转置卷积的默认分段长（latent 帧）：`TemporalPlan` 无关，
/// 生产值由调用方按显存选择；测试与 GPU 路径用 32 帧（h3 上下文 25+25）。
pub const DEFAULT_AUDIO_SEGMENT_FRAMES: usize = 32;

// ---------------------------------------------------------------------------
// 视频解码计划
// ---------------------------------------------------------------------------

/// 一个空间轴上的 tile 计划（像素与 latent 双重表示）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileGrid {
    /// 行轴（像素）。
    pub rows: TileAxis,
    /// 列轴（像素）。
    pub cols: TileAxis,
    /// 每 tile latent 行数（= rows.length / 16）。
    pub tile_h: usize,
    /// 每 tile latent 列数。
    pub tile_w: usize,
}

impl TileGrid {
    /// 按 latent 高宽（latent 单元）与 tile 参数构造。
    ///
    /// 错误条件：tile 几何非法（`check_tile_geometry`）。
    pub fn build(
        latent_h: usize,
        latent_w: usize,
        tile_size: usize,
        overlap_min: usize,
    ) -> Result<Self> {
        crate::vae::check_tile_geometry(tile_size, overlap_min)?;
        let rows = split_tiles(latent_h * SPATIAL_RATIO, tile_size, overlap_min);
        let cols = split_tiles(latent_w * SPATIAL_RATIO, tile_size, overlap_min);
        if rows.length % SPATIAL_RATIO != 0 || cols.length % SPATIAL_RATIO != 0 {
            return Err(Error::shape("tile 边长须为空间压缩比 16 的倍数"));
        }
        Ok(Self {
            tile_h: rows.length / SPATIAL_RATIO,
            tile_w: cols.length / SPATIAL_RATIO,
            rows,
            cols,
        })
    }

    /// 行起点（设备 i32 数组内容）。
    pub fn row_starts_i32(&self) -> Vec<i32> {
        self.rows.starts.iter().map(|&v| v as i32).collect()
    }

    /// 行重叠（设备 i32 数组内容；单 tile 为空）。
    pub fn row_overlaps_i32(&self) -> Vec<i32> {
        self.rows.overlaps.iter().map(|&v| v as i32).collect()
    }

    /// 列起点。
    pub fn col_starts_i32(&self) -> Vec<i32> {
        self.cols.starts.iter().map(|&v| v as i32).collect()
    }

    /// 列重叠。
    pub fn col_overlaps_i32(&self) -> Vec<i32> {
        self.cols.overlaps.iter().map(|&v| v as i32).collect()
    }

    /// tile 总数。
    pub fn tile_count(&self) -> usize {
        self.rows.starts.len() * self.cols.starts.len()
    }
}

/// 解码的一个时间片（latent 帧区间与 canvas 帧切分）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoDecodeChunk {
    /// 片内首 latent 帧。
    pub first: usize,
    /// 片覆盖 latent 帧数（单帧特例 = 1；多帧每片 = 7）。
    pub count: usize,
    /// canvas 像素帧数（= count × 4）。
    pub canvas_frames: usize,
    /// 主段起始 canvas 帧（丢弃前置 3 帧后 = 3）。
    pub main_first: usize,
    /// 主段帧数（单帧特例 = 1；多帧 = 17）。
    pub main_count: usize,
    /// 末片尾段：`(起始 canvas 帧, 帧数)`；单帧特例或非末片为 None。
    pub tail: Option<(usize, usize)>,
    /// 是否末片。
    pub is_last: bool,
}

/// 视频解码计划（TemporalPlan + tile 网格 + 每片 RoPE 角）。
#[derive(Clone, Debug, PartialEq)]
pub struct VideoDecodePlan {
    /// latent 帧数（输入形状的 F）。
    pub latent_frames: usize,
    /// 输出像素帧数（= `TemporalPlan::frames`，单帧特例 = 1）。
    pub pixel_frames: usize,
    /// 逐片计划。
    pub chunks: Vec<VideoDecodeChunk>,
    /// 空间 tile 网格。
    pub tiles: TileGrid,
    /// 每片的 token 数（= count·tile_h·tile_w + suffix）。
    pub tile_tokens: usize,
    /// register + 1 零 token 后缀。
    pub suffix: usize,
    /// RoPE 角 [tile_tokens, 3 × 频率数]（各片同形，复用同一张表）。
    pub angles: Vec<f32>,
}

impl VideoDecodePlan {
    /// 构造解码计划。
    ///
    /// 形状/单位：`latent_shape` = [C, F, H/16, W/16]；tile 尺寸为像素。
    /// 错误条件：latent 帧数为 0；tile 几何非法。
    pub fn build(
        config: &VideoDecoderConfig,
        latent_frames: usize,
        latent_h: usize,
        latent_w: usize,
        tile_size: usize,
        overlap_min: usize,
    ) -> Result<Self> {
        if latent_frames == 0 || latent_h == 0 || latent_w == 0 {
            return Err(Error::shape("解码 latent 形状不能含 0 维"));
        }
        let tiles = TileGrid::build(latent_h, latent_w, tile_size, overlap_min)?;
        let suffix = config.registers + 1;
        let (count, chunks, pixel_frames): (usize, Vec<VideoDecodeChunk>, usize) =
            if latent_frames == 1 {
                (
                    1,
                    vec![VideoDecodeChunk {
                        first: 0,
                        count: 1,
                        canvas_frames: TEMPORAL_RATIO,
                        main_first: FRAME_PRE_PADDING,
                        main_count: 1,
                        tail: None,
                        is_last: true,
                    }],
                    1,
                )
            } else {
                let plan = TemporalPlan::new(latent_frames);
                let padded = latent_frames + plan.pad_tokens;
                let mut chunks = Vec::with_capacity(plan.chunks);
                for chunk in 0..plan.chunks {
                    let (first, last) = TemporalPlan::chunk_tokens(chunk, padded);
                    let count = last - first;
                    if count != CHUNK_TOKENS + CHUNK_OVERLAP_TOKENS {
                        return Err(Error::spec(format!(
                            "解码片 {chunk} 覆盖 {count} 个 latent 帧，应为 7（5 起始 + 2 重叠）"
                        )));
                    }
                    let canvas_frames = count * TEMPORAL_RATIO;
                    let main_count = CHUNK_FRAMES.min(canvas_frames) - FRAME_PRE_PADDING;
                    let is_last = chunk + 1 == plan.chunks;
                    let tail = if canvas_frames > CHUNK_FRAMES {
                        let tail_first = CHUNK_FRAMES + FRAME_PRE_PADDING;
                        Some((tail_first, canvas_frames - tail_first))
                    } else {
                        None
                    };
                    chunks.push(VideoDecodeChunk {
                        first,
                        count,
                        canvas_frames,
                        main_first: FRAME_PRE_PADDING,
                        main_count,
                        tail,
                        is_last,
                    });
                }
                (CHUNK_TOKENS + CHUNK_OVERLAP_TOKENS, chunks, plan.frames)
            };
        let tile_tokens = count * tiles.tile_h * tiles.tile_w + suffix;
        let angles = rope_angles_host(
            count,
            tiles.tile_h,
            tiles.tile_w,
            suffix,
            config.rope_frequencies,
            config.rope_base,
        );
        Ok(Self {
            latent_frames,
            pixel_frames,
            chunks,
            tiles,
            tile_tokens,
            suffix,
            angles,
        })
    }

    /// 通道平面总帧数（= pixel_frames）。
    pub fn out_frames(&self) -> usize {
        self.pixel_frames
    }
}

/// 视频解码器 RoPE 角（与 `video.rs::rope_angles` 逐式一致，出处 mmh3
/// rope_angles）：坐标 $((i+0.5)/d)·2−1$，角 $=2\pi·coord·base^{-j/f}$，
/// 时间、高、宽轴各占 f 个；suffix token 角为 0。
///
/// 形状：[frames·height·width + suffix, 3·frequencies]，行主序 FP32。
pub fn rope_angles_host(
    frames: usize,
    height: usize,
    width: usize,
    suffix: usize,
    frequencies: usize,
    base: f32,
) -> Vec<f32> {
    let inverse: Vec<f32> = (0..frequencies)
        .map(|index| base.powf(-(index as f32) / frequencies as f32))
        .collect();
    let coordinate = |index: usize, size: usize| ((index as f32 + 0.5) / size as f32) * 2.0 - 1.0;
    let mut angles = Vec::with_capacity((frames * height * width + suffix) * 3 * frequencies);
    for frame in 0..frames {
        for y in 0..height {
            for x in 0..width {
                for position in [
                    coordinate(frame, frames),
                    coordinate(y, height),
                    coordinate(x, width),
                ] {
                    angles.extend(
                        inverse
                            .iter()
                            .map(|&frequency| 2.0 * std::f32::consts::PI * position * frequency),
                    );
                }
            }
        }
    }
    angles.resize(angles.len() + suffix * 3 * frequencies, 0.0);
    angles
}

// ---------------------------------------------------------------------------
// 视频编码计划
// ---------------------------------------------------------------------------

/// 编码的一个剪辑（或静图）：要送入编码器的像素帧来源与 latent 帧数。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoEncodeClip {
    /// 剪辑序号。
    pub index: usize,
    /// 送入编码器的帧数（满剪辑 17；末剪辑 `4·(kept−1)+1`；静图 1）。
    pub want: usize,
    /// 时间 taps（静图 1；剪辑 3）。
    pub taps: usize,
    /// 每帧取源像素的绝对帧下标（尾部重复末帧）；长度 = want。
    pub source_frames: Vec<usize>,
    /// 本剪辑贡献的 latent 帧数（满剪辑 5；末剪辑 kept；静图 1）。
    pub latent_frames: usize,
}

/// 视频编码计划。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoEncodePlan {
    pub clips: Vec<VideoEncodeClip>,
    /// 输出 latent 帧数 $L = \lceil F/17\rceil·5 − 3$（静图 = 1）。
    pub latent_frames: usize,
    /// latent 高（= H / spatial_factor）。
    pub latent_h: usize,
    /// latent 宽。
    pub latent_w: usize,
    /// 空间压缩倍率。
    pub spatial_factor: usize,
    /// 是否静图（单帧、taps=1）。
    pub picture: bool,
}

impl VideoEncodePlan {
    /// 静图编码计划：want=1, taps=1，输出 1 个 latent 帧。
    pub fn new_picture(config: &VideoEncoderConfig, height: usize, width: usize) -> Result<Self> {
        let factor = config.spatial_factor();
        if height == 0 || width == 0 || height % factor != 0 || width % factor != 0 {
            return Err(Error::shape(format!(
                "{width}×{height} 须为 {factor} 的倍数"
            )));
        }
        Ok(Self {
            clips: vec![VideoEncodeClip {
                index: 0,
                want: 1,
                taps: 1,
                source_frames: vec![0],
                latent_frames: 1,
            }],
            latent_frames: 1,
            latent_h: height / factor,
            latent_w: width / factor,
            spatial_factor: factor,
            picture: true,
        })
    }

    /// 剪辑编码计划（与 `video.rs::encode_clip` 的 17 帧分块、末剪辑
    /// 只编码 kept token 可读帧、尾部重复末帧逐项一致）。
    ///
    /// 错误条件：空间尺寸非 spatial_factor 倍数；帧数 0；时间 stride 链不
    /// 把 17 帧映射到 5 token（配置不自洽）。
    pub fn new_clip(
        config: &VideoEncoderConfig,
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Self> {
        let factor = config.spatial_factor();
        if height == 0 || width == 0 || height % factor != 0 || width % factor != 0 {
            return Err(Error::shape(format!(
                "{width}×{height} 须为 {factor} 的倍数"
            )));
        }
        if frames == 0 {
            return Err(Error::shape("剪辑帧数必须为正"));
        }
        if config.temporal_output_frames(CLIP_LENGTH) != CHUNK_TOKENS {
            return Err(Error::spec(format!(
                "时间 stride 链 {:?} 不把 17 帧映射到 {CHUNK_TOKENS} token，不能分块编码",
                config.temporal_strides
            )));
        }
        let clips = frames.div_ceil(CLIP_LENGTH);
        let latent_frames = clips * CHUNK_TOKENS - TOKEN_DROP;
        let kept = latent_frames - (clips - 1) * CHUNK_TOKENS;
        let mut plans = Vec::with_capacity(clips);
        for clip in 0..clips {
            let available = frames - clip * CLIP_LENGTH;
            let is_last = clip + 1 == clips;
            let want = if is_last {
                (TEMPORAL_RATIO * (kept - 1) + 1).min(CLIP_LENGTH)
            } else {
                CLIP_LENGTH
            };
            let available = available.min(want);
            let mut source_frames = Vec::with_capacity(want);
            for frame in 0..want {
                let source = frame.min(available - 1);
                let absolute = (clip * CLIP_LENGTH + source).min(frames - 1);
                source_frames.push(absolute);
            }
            plans.push(VideoEncodeClip {
                index: clip,
                want,
                taps: 3,
                source_frames,
                latent_frames: if is_last { kept } else { CHUNK_TOKENS },
            });
        }
        Ok(Self {
            clips: plans,
            latent_frames,
            latent_h: height / factor,
            latent_w: width / factor,
            spatial_factor: factor,
            picture: false,
        })
    }
}

// ---------------------------------------------------------------------------
// 音频解码/编码计划
// ---------------------------------------------------------------------------

fn floor_div(a: isize, b: isize) -> isize {
    a.div_euclid(b)
}

fn ceil_div(a: isize, b: isize) -> isize {
    -((-a).div_euclid(b))
}

/// 音频解码器卷积边界上下文（前置、后置 latent 帧数）。
///
/// 与 `AudioDecoder::required_context` 逐式一致：从输出向 latent 反推
/// conv_post、SnakeBeta 支持 ±5、每段 AMP 块 ±74、转置卷积窗口、conv_pre。
/// 固定值：h3 = (25, 25)，tiny = (68, 68)。
pub fn required_context(config: &AudioDecoderConfig) -> (usize, usize) {
    let rate = config.samples_per_latent() as isize;
    let reverse_window = |out_a: isize, out_b: isize| -> (isize, isize) {
        let (mut a, mut b) = (out_a, out_b);
        let pad = ((config.post_kernel - 1) / 2) as isize;
        a -= pad;
        b += pad;
        a -= SNAKE_SUPPORT;
        b += SNAKE_SUPPORT;
        for &(stage_rate, kernel) in config.upsamples.iter().rev() {
            a -= RESBLOCK_SUPPORT;
            b += RESBLOCK_SUPPORT;
            let pad = ((kernel - stage_rate) / 2) as isize;
            let in_a = ceil_div(a + pad - kernel as isize + 1, stage_rate as isize);
            let in_b = floor_div(b - 1 + pad, stage_rate as isize) + 1;
            (a, b) = (in_a, in_b);
        }
        let pad = ((config.pre_kernel - 1) / 2) as isize;
        a -= pad;
        b += pad;
        (a, b)
    };
    let (front, _) = reverse_window(0, rate);
    let (_, back) = reverse_window(rate, 2 * rate);
    (front.min(0).unsigned_abs(), (back - 2).max(0) as usize)
}

/// 音频分段解码的一段（扩展 latent 坐标）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioDecodeSegment {
    /// 真实区间 [start, end)（latent 帧）。
    pub start: usize,
    pub end: usize,
    /// 送入解码器的扩展切片 [slice_first, slice_first + slice_frames)：
    /// `slice_first = start`，`slice_frames = min(front + end + back, total) − start`。
    pub slice_first: usize,
    pub slice_frames: usize,
}

/// 音频分段解码计划。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioDecodePlan {
    /// 原始 latent 帧数。
    pub frames: usize,
    pub front: usize,
    pub back: usize,
    /// 扩展后 latent 帧数（frames + front + back）。
    pub total_frames: usize,
    /// 每 latent 帧样本数（rate）。
    pub rate: usize,
    /// 输出每声道样本数（frames × rate）。
    pub samples: usize,
    pub segments: Vec<AudioDecodeSegment>,
}

impl AudioDecodePlan {
    /// 构造分段计划。`segment_frames` 为每段真实 latent 帧数（须为正）。
    ///
    /// 错误条件：frames 或 segment_frames 为 0。
    pub fn build(
        config: &AudioDecoderConfig,
        frames: usize,
        segment_frames: usize,
    ) -> Result<Self> {
        if frames == 0 || segment_frames == 0 {
            return Err(Error::shape("音频解码 frames/segment_frames 必须为正"));
        }
        let (front, back) = required_context(config);
        let rate = config.samples_per_latent();
        let total = frames + front + back;
        let mut segments = Vec::new();
        let mut start = 0usize;
        while start < frames {
            let end = (start + segment_frames).min(frames);
            let slice_end = (front + end + back).min(total);
            segments.push(AudioDecodeSegment {
                start,
                end,
                slice_first: start,
                slice_frames: slice_end - start,
            });
            start = end;
        }
        Ok(Self {
            frames,
            front,
            back,
            total_frames: total,
            rate,
            samples: frames * rate,
            segments,
        })
    }

    /// 扩展 latent 的全局帧 → 原始帧映射（头补首帧 front、尾补末帧 back）。
    pub fn extended_source(&self, extended_frame: usize) -> usize {
        if extended_frame < self.front {
            0
        } else if extended_frame >= self.front + self.frames {
            self.frames - 1
        } else {
            extended_frame - self.front
        }
    }
}

/// 音频编码计划：右补零到整 latent 帧。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioEncodePlan {
    pub rate: usize,
    pub frames: usize,
    pub padded_samples: usize,
}

impl AudioEncodePlan {
    /// 错误条件：samples 为 0 或 rate 为 0。
    pub fn build(config: &AudioEncoderConfig, samples: usize) -> Result<Self> {
        if samples == 0 {
            return Err(Error::shape("音频编码样本数必须为正"));
        }
        let rate = config.rate();
        if rate == 0 {
            return Err(Error::spec("音频编码倍率为 0"));
        }
        let frames = samples.div_ceil(rate);
        Ok(Self {
            rate,
            frames,
            padded_samples: frames * rate,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::{
        CHUNK_FRAMES, CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS, FRAME_PRE_PADDING, TEMPORAL_RATIO,
        TemporalPlan,
    };

    /// F=1 单帧特例：单片、canvas 4 帧、主段 1 帧、无尾段。
    #[test]
    fn video_decode_plan_single_frame_special_case() {
        let config = VideoDecoderConfig::tiny();
        let plan = VideoDecodePlan::build(&config, 1, 1, 1, 32, 16).unwrap();
        assert_eq!(plan.pixel_frames, 1);
        assert_eq!(plan.out_frames(), 1);
        assert_eq!(plan.chunks.len(), 1);
        let chunk = &plan.chunks[0];
        assert_eq!((chunk.first, chunk.count), (0, 1));
        assert_eq!(chunk.canvas_frames, TEMPORAL_RATIO);
        assert_eq!((chunk.main_first, chunk.main_count), (FRAME_PRE_PADDING, 1));
        assert_eq!(chunk.tail, None);
        assert!(chunk.is_last);
        // tile 32×32 对 16×16 画布为单 tile（latent 1×1）。
        assert_eq!((plan.tiles.tile_h, plan.tiles.tile_w), (1, 1));
        assert_eq!(plan.tiles.tile_count(), 1);
        assert_eq!(plan.suffix, config.registers + 1);
        assert_eq!(plan.tile_tokens, 1 + config.registers + 1);
        assert_eq!(
            plan.angles.len(),
            plan.tile_tokens * 3 * config.rope_frequencies
        );
        // 0 维形状拒绝。
        assert!(VideoDecodePlan::build(&config, 0, 1, 1, 32, 16).is_err());
        assert!(VideoDecodePlan::build(&config, 1, 0, 1, 32, 16).is_err());
        assert!(VideoDecodePlan::build(&config, 1, 1, 0, 32, 16).is_err());
    }

    /// F=12：两片，每片 7 latent 帧（5 起始 + 2 重叠）→ 28 canvas 帧，
    /// 主段 17、尾段 (23, 5)；总像素帧 39 与主机 `TemporalPlan` 一致。
    #[test]
    fn video_decode_plan_twelve_frames_chunked() {
        let config = VideoDecoderConfig::tiny();
        let plan = VideoDecodePlan::build(&config, 12, 2, 2, 32, 16).unwrap();
        assert_eq!(plan.pixel_frames, 39);
        assert_eq!(plan.pixel_frames, TemporalPlan::new(12).frames);
        assert_eq!(plan.chunks.len(), 2);
        assert_eq!(plan.chunks[0].first, 0);
        assert_eq!(plan.chunks[1].first, CHUNK_TOKENS);
        for (index, chunk) in plan.chunks.iter().enumerate() {
            assert_eq!(chunk.count, CHUNK_TOKENS + CHUNK_OVERLAP_TOKENS);
            assert_eq!(chunk.canvas_frames, chunk.count * TEMPORAL_RATIO);
            assert_eq!(
                (chunk.main_first, chunk.main_count),
                (FRAME_PRE_PADDING, 17)
            );
            assert_eq!(
                chunk.tail,
                Some((CHUNK_FRAMES + FRAME_PRE_PADDING, 5)),
                "片 {index} 尾段"
            );
            assert_eq!(chunk.is_last, index == plan.chunks.len() - 1);
        }
        // latent 2×2 → 画布 32×32 → 单 tile。
        assert_eq!(plan.tiles.tile_count(), 1);
        assert_eq!(
            plan.tile_tokens,
            7 * plan.tiles.tile_h * plan.tiles.tile_w + plan.suffix
        );
    }

    /// RoPE 角按文档公式独立复算（f64）：坐标 $((i+0.5)/d)·2−1$，
    /// 角 $= 2\pi·\mathrm{coord}·base^{−j/f}$；suffix token 全 0。
    #[test]
    fn rope_angles_host_recomputed_from_formula() {
        let (frames, height, width, suffix, frequencies) = (7usize, 2, 2, 2, 2);
        let base = 100.0f32;
        let angles = rope_angles_host(frames, height, width, suffix, frequencies, base);
        assert_eq!(
            angles.len(),
            (frames * height * width + suffix) * 3 * frequencies
        );
        let inverse: Vec<f64> = (0..frequencies)
            .map(|j| (base as f64).powf(-(j as f64) / frequencies as f64))
            .collect();
        let coordinate =
            |index: usize, size: usize| ((index as f64 + 0.5) / size as f64) * 2.0 - 1.0;
        let mut cursor = 0usize;
        for frame in 0..frames {
            for y in 0..height {
                for x in 0..width {
                    for position in [
                        coordinate(frame, frames),
                        coordinate(y, height),
                        coordinate(x, width),
                    ] {
                        for &frequency in &inverse {
                            let want = std::f64::consts::PI * 2.0 * position * frequency;
                            let got = angles[cursor] as f64;
                            assert!((got - want).abs() < 1e-4, "angle[{cursor}] {got} ≠ {want}");
                            cursor += 1;
                        }
                    }
                }
            }
        }
        assert!(
            angles[cursor..].iter().all(|&value| value == 0.0),
            "suffix 角须全 0"
        );
        // 首 token（7 帧的第 0 帧，j=0）：coord = −6/7 → 角 = −12π/7。
        let first = angles[0] as f64;
        assert!((first - (-6.0_f64 / 7.0) * std::f64::consts::PI * 2.0).abs() < 1e-4);
    }

    /// 编码计划：$L = \lceil F/17\rceil·5−3$、末剪辑 kept 帧、尾重复末帧。
    #[test]
    fn video_encode_plan_clip_shapes() {
        let config = VideoEncoderConfig::chunk_test();
        // 24 帧 → 2 剪辑 → L = 7；末剪辑 kept = 2（want = 4·1+1 = 5）。
        let plan = VideoEncodePlan::new_clip(&config, 24, 32, 32).unwrap();
        assert!(!plan.picture);
        assert_eq!(plan.latent_frames, 7);
        assert_eq!((plan.latent_h, plan.latent_w), (2, 2));
        assert_eq!(plan.clips.len(), 2);
        assert_eq!((plan.clips[0].want, plan.clips[0].latent_frames), (17, 5));
        assert_eq!(
            plan.clips[0].source_frames,
            (0..17usize).collect::<Vec<_>>()
        );
        assert_eq!((plan.clips[1].want, plan.clips[1].latent_frames), (5, 2));
        assert_eq!(plan.clips[1].source_frames, vec![17, 18, 19, 20, 21]);
        assert_eq!(plan.clips[1].taps, 3);
        // 17 帧 → 单剪辑，kept = 5−3 = 2 → L = 2；只编码 kept token
        // 读得到的 4·(kept−1)+1 = 5 帧（因果卷积，与主机 encode_clip 一致）。
        let full = VideoEncodePlan::new_clip(&config, 17, 32, 32).unwrap();
        assert_eq!(full.latent_frames, 2);
        assert_eq!((full.clips[0].want, full.clips[0].latent_frames), (5, 2));
        assert_eq!(full.clips[0].source_frames, vec![0, 1, 2, 3, 4]);
        // 5 帧 → 短尾剪辑 → L = 2，want = 5（全部真实帧）。
        let short = VideoEncodePlan::new_clip(&config, 5, 32, 32).unwrap();
        assert_eq!(short.latent_frames, 2);
        assert_eq!(short.clips[0].source_frames, vec![0, 1, 2, 3, 4]);
        // 18 帧 → 末剪辑仅 1 真实帧，want = 5 全部重复该帧。
        let tail = VideoEncodePlan::new_clip(&config, 18, 32, 32).unwrap();
        assert_eq!(tail.latent_frames, 7);
        assert_eq!(tail.clips[1].source_frames, vec![17; 5]);
        // 静图：单帧、taps = 1。
        let pic = VideoEncodePlan::new_picture(&config, 32, 32).unwrap();
        assert!(pic.picture);
        assert_eq!(pic.latent_frames, 1);
        assert_eq!((pic.clips[0].want, pic.clips[0].taps), (1, 1));
        // 非法输入拒绝。
        assert!(VideoEncodePlan::new_clip(&config, 0, 32, 32).is_err());
        assert!(VideoEncodePlan::new_clip(&config, 17, 33, 32).is_err());
        assert!(VideoEncodePlan::new_picture(&config, 0, 32).is_err());
    }

    /// 卷积边界上下文固定值（与主机 `AudioDecoder::required_context` 同式）。
    #[test]
    fn audio_required_context_pinned_values() {
        assert_eq!(required_context(&AudioDecoderConfig::h3()), (25, 25));
        assert_eq!(required_context(&AudioDecoderConfig::tiny()), (68, 68));
    }

    /// 分段计划：扩展切片边界、`extended_source` 头/尾补帧映射。
    #[test]
    fn audio_decode_plan_segments_and_extended_source() {
        let config = AudioDecoderConfig::tiny();
        let plan = AudioDecodePlan::build(&config, 10, 4).unwrap();
        assert_eq!((plan.front, plan.back), (68, 68));
        assert_eq!(plan.total_frames, 146);
        assert_eq!(plan.rate, 8);
        assert_eq!(plan.samples, 80);
        assert_eq!(plan.segments.len(), 3);
        assert_eq!((plan.segments[0].start, plan.segments[0].end), (0, 4));
        assert_eq!(
            (plan.segments[0].slice_first, plan.segments[0].slice_frames),
            (0, 140)
        );
        assert_eq!((plan.segments[1].start, plan.segments[1].end), (4, 8));
        assert_eq!(
            (plan.segments[1].slice_first, plan.segments[1].slice_frames),
            (4, 140)
        );
        assert_eq!((plan.segments[2].start, plan.segments[2].end), (8, 10));
        assert_eq!(
            (plan.segments[2].slice_first, plan.segments[2].slice_frames),
            (8, 138)
        );
        // 头 68 帧补首帧、尾 68 帧补末帧。
        assert_eq!(plan.extended_source(0), 0);
        assert_eq!(plan.extended_source(67), 0);
        assert_eq!(plan.extended_source(68), 0);
        assert_eq!(plan.extended_source(70), 2);
        assert_eq!(plan.extended_source(77), 9);
        assert_eq!(plan.extended_source(78), 9);
        assert_eq!(plan.extended_source(145), 9);
        assert!(AudioDecodePlan::build(&config, 0, 4).is_err());
        assert!(AudioDecodePlan::build(&config, 10, 0).is_err());
    }

    /// 编码右补零到整 latent 帧（tiny rate = 2×4 = 8）。
    #[test]
    fn audio_encode_plan_pads_right() {
        let config = AudioEncoderConfig::tiny();
        assert_eq!(config.rate(), 8);
        let plan = AudioEncodePlan::build(&config, 100).unwrap();
        assert_eq!((plan.rate, plan.frames), (8, 13));
        assert_eq!(plan.padded_samples, 104);
        let exact = AudioEncodePlan::build(&config, 80).unwrap();
        assert_eq!((exact.frames, exact.padded_samples), (10, 80));
        assert!(AudioEncodePlan::build(&config, 0).is_err());
    }
}
