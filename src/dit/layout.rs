//! 序列布局。
//!
//! 把 T2VA 请求打包成一条 token 序列，段顺序固定为 文本 → 音频 → 视频，
//! 并给出每个 token 的三轴位置 (time, height, width)：
//!
//! - 文本第 i 行 [i, 0, 0]；
//! - 音频从 t = L（文本长度）起，先全部帧落在宽轴第一个极值、再全部帧
//!   落在第二个极值，每帧一行 [L + frame, 0, width]；
//! - 视频从 t = L 起，帧 → 高轴 → 宽轴；每帧之后
//!   t += (5/3) × [1, 4, 4, 4, 4][frame % 5]。
//!
//! 空间坐标按面积归一化：coord_i = (i·ratio/count + (1 − ratio)/2) × 32，
//! ratio = d/sqrt_area，count = d/2，sqrt_area = sqrt(H·W)，高宽共用同一
//! sqrt_area。总长 T = text + 2·audio + frames·(H/2)·(W/2)。
//!
//! 约束：
//! - 视频 latent 高宽必须为正偶数（2×2 patch），否则 `build` 返回
//!   `Kind::Shape` 并附视频形状；token 总数溢出同样报 Shape。
//! - `rope_angles` 把 f64 坐标先转 f32 再乘频率，展平为
//!   `[T, 3 × 频率数]`，每 token 依次为时间轴、高轴、宽轴。

use crate::dit::timestep::{Modality, StepTimesteps};
use crate::error::{Error, Result};

/// 视频 latent 帧 k 在时间轴覆盖 FRAME_RESCALE × FRAME_PER_TOKEN[k % 5] 单位。
const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const FRAME_RESCALE: f64 = 5.0 / 3.0;
/// 等宽高帧在空间轴跨过的单位数。
const SPATIAL_EXTENT: f64 = 32.0;

/// 段类别。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    Text,
    Audio,
    Video,
}

/// 一段连续 token 范围（左闭右开）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub kind: SegmentKind,
    pub start: usize,
    pub end: usize,
}

impl Segment {
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

/// 打包后的 token 布局，`positions` 与 token 一一对应，所有权归调用方。
#[derive(Clone, Debug)]
pub struct PackedLayout {
    /// 固定顺序 text、audio、video，左闭右开。
    pub segments: Vec<Segment>,
    /// 每 token 的 (time, height, width)，f64。
    pub positions: Vec<[f64; 3]>,
}

impl PackedLayout {
    /// 文本 → 音频 → 视频的 T2VA 布局。
    ///
    /// 参数为去 batch 维后的形状：text_tokens 个文本 token，视频 latent
    /// [latent_frames, latent_height, latent_width]，音频 latent 共
    /// audio_frames 帧。总长
    /// T = text_tokens + 2·audio_frames + latent_frames·(latent_height/2)·(latent_width/2)。
    ///
    /// 错误：latent 高宽非正偶数或 token 总数溢出时返回 `Kind::Shape`
    /// （附视频形状 [frames, height, width]）。
    pub fn build(
        text_tokens: usize,
        latent_frames: usize,
        latent_height: usize,
        latent_width: usize,
        audio_frames: usize,
    ) -> Result<Self> {
        if latent_height == 0
            || latent_width == 0
            || latent_height % 2 != 0
            || latent_width % 2 != 0
        {
            return Err(Error::shape(format!(
                "视频 latent 高宽必须为正偶数，实为 {latent_height}×{latent_width}"
            ))
            .with_shape(vec![latent_frames, latent_height, latent_width]));
        }
        let total = latent_frames
            .checked_mul(latent_height / 2)
            .and_then(|rows| rows.checked_mul(latent_width / 2))
            .and_then(|rows| rows.checked_add(audio_frames.saturating_mul(2)))
            .and_then(|rows| rows.checked_add(text_tokens))
            .ok_or_else(|| {
                Error::shape("token 总数溢出").with_shape(vec![
                    latent_frames,
                    latent_height,
                    latent_width,
                ])
            })?;
        let (height_axis, width_axis) = patch_axes(latent_height, latent_width);

        let mut positions = Vec::with_capacity(total);
        for index in 0..text_tokens {
            positions.push([index as f64, 0.0, 0.0]);
        }
        let mut segments = vec![Segment {
            kind: SegmentKind::Text,
            start: 0,
            end: text_tokens,
        }];
        let start = positions.len();
        audio_positions(
            text_tokens as f64,
            audio_frames,
            &width_axis,
            &mut positions,
        );
        segments.push(Segment {
            kind: SegmentKind::Audio,
            start,
            end: positions.len(),
        });
        let start = positions.len();
        video_positions(
            text_tokens as f64,
            latent_frames,
            &height_axis,
            &width_axis,
            &mut positions,
        );
        segments.push(Segment {
            kind: SegmentKind::Video,
            start,
            end: positions.len(),
        });
        Ok(Self {
            segments,
            positions,
        })
    }

    /// token 总数 T。
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// 指定类别的段。布局三种段恒存在（可为空）。
    pub fn segment(&self, kind: SegmentKind) -> Segment {
        *self
            .segments
            .iter()
            .find(|segment| segment.kind == kind)
            .expect("segment is present")
    }

    /// 每 token 的旋转角，展平 `[T, 3 × 频率数]`：时间轴、高轴、宽轴依次，
    /// 每轴 coordinate 转 f32 后逐频率相乘。
    pub fn rope_angles(&self, inverse_frequencies: &[f32]) -> Vec<f32> {
        self.positions
            .iter()
            .flat_map(|position| {
                position.iter().flat_map(|&coordinate| {
                    inverse_frequencies
                        .iter()
                        .map(move |&frequency| coordinate as f32 * frequency)
                })
            })
            .collect()
    }

    /// 每 token 一个 AdaLN 调制表行号。文本随视频时间，模态各占一行。
    pub fn modulation_rows(&self, timesteps: &StepTimesteps) -> Vec<usize> {
        self.segments
            .iter()
            .flat_map(|segment| {
                let timestep = timesteps.index_of(segment.kind);
                let modality = match segment.kind {
                    SegmentKind::Text => Modality::Text,
                    SegmentKind::Audio => Modality::Audio,
                    SegmentKind::Video => Modality::Video,
                };
                (0..segment.len()).map(move |_| timesteps.modulation_row(timestep, modality))
            })
            .collect()
    }
}

/// 面积归一化的 2×2 patch 坐标，沿一个 latent 轴。
fn patch_axis(dimension: usize, square_root_area: f64) -> Vec<f64> {
    let ratio = dimension as f64 / square_root_area;
    let count = dimension / 2;
    (0..count)
        .map(|index| (index as f64 * (ratio / count as f64) + (1.0 - ratio) / 2.0) * SPATIAL_EXTENT)
        .collect()
}

/// latent 高宽各自用同一 sqrt_area 归一后的两条轴。
fn patch_axes(latent_height: usize, latent_width: usize) -> (Vec<f64>, Vec<f64>) {
    let square_root_area = ((latent_height * latent_width) as f64).sqrt();
    (
        patch_axis(latent_height, square_root_area),
        patch_axis(latent_width, square_root_area),
    )
}

/// 从时间轴 start 起 frames 帧 patch 的位置：帧 → 高轴 → 宽轴，
/// 每帧后推进 (5/3) × [1, 4, 4, 4, 4][frame % 5]。
fn video_positions(
    start: f64,
    frames: usize,
    height_axis: &[f64],
    width_axis: &[f64],
    positions: &mut Vec<[f64; 3]>,
) {
    let mut frame_time = start;
    for frame in 0..frames {
        for &height in height_axis {
            for &width in width_axis {
                positions.push([frame_time, height, width]);
            }
        }
        frame_time += FRAME_RESCALE * FRAME_PER_TOKEN[frame % FRAME_PER_TOKEN.len()];
    }
}

/// 立体声音频行，声道优先：先全部帧落在宽轴第一个极值，再全部帧落在第二个。
fn audio_positions(start: f64, frames: usize, width_axis: &[f64], positions: &mut Vec<[f64; 3]>) {
    let width_extremes = [width_axis[0], width_axis[width_axis.len() - 1]];
    for width in width_extremes {
        positions.extend((0..frames).map(|frame| [start + frame as f64, 0.0, width]));
    }
}

// ---------------------------------------------------------------------------
// 条件段布局：text → keyframe → reference → target audio → target video
// ---------------------------------------------------------------------------

/// 条件布局的段类别。
///
/// 调用方约定：只读条件（keyframe/reference）的每一采样步都重新注入
/// 干净 latent，与目标一起参与双向注意力；速度（输出）只对应目标段
/// `Audio`/`Video`。本模块只提供段范围、坐标与时间轴；注入与掩码由调用方
/// 负责。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionSegmentKind {
    Text,
    /// 关键帧 `n` 的视频行。
    KeyframeVideo(usize),
    /// 关键帧 `n` 的立体声音频行。
    KeyframeAudio(usize),
    /// 参考 `n`（静图或剪辑）的视频行。
    ReferenceVideo(usize),
    /// 参考 `n`（纯音频或剪辑音轨）的音频行。
    ReferenceAudio(usize),
    Audio,
    Video,
}

impl ConditionSegmentKind {
    /// 该段的 AdaLN 模态。
    pub fn modality(self) -> Modality {
        match self {
            ConditionSegmentKind::Text => Modality::Text,
            ConditionSegmentKind::KeyframeAudio(_)
            | ConditionSegmentKind::ReferenceAudio(_)
            | ConditionSegmentKind::Audio => Modality::Audio,
            ConditionSegmentKind::KeyframeVideo(_)
            | ConditionSegmentKind::ReferenceVideo(_)
            | ConditionSegmentKind::Video => Modality::Video,
        }
    }
}

/// 条件布局的一段连续 token 范围（左闭右开）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConditionSegment {
    pub kind: ConditionSegmentKind,
    pub start: usize,
    pub end: usize,
}

impl ConditionSegment {
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

/// 一个关键帧加入序列的内容：视频行落在目标 latent 网格上，时间锚定
/// 目标时间轴的 `frame_index` 像素帧（FL2VA 绑第 0 帧与最后一帧）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyframeShape {
    /// 关键帧首帧对齐的目标像素帧号。
    pub frame_index: usize,
    /// 目标 latent 网格上的视频 latent 帧数，无视频为 0。
    pub latent_frames: usize,
    /// 音频 latent 帧数，无音频为 0。
    pub audio_frames: usize,
}

/// 一个参考加入序列的内容：静图有独立空间网格（1 latent 帧），剪辑有
/// 自己的网格与配对音轨，纯音频只有帧数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceShape {
    /// 静图：1 latent 帧、独立空间网格。
    Picture {
        latent_height: usize,
        latent_width: usize,
    },
    /// 剪辑：自己的 latent 网格 + 配对音轨帧数（无音轨为 0）。
    Video {
        latent_frames: usize,
        latent_height: usize,
        latent_width: usize,
        audio_frames: usize,
    },
    /// 纯音频：音轨帧数。
    Audio { audio_frames: usize },
}

impl ReferenceShape {
    /// 参考占用的时间轴单位：静图 1；纯音频每帧 1；剪辑取视频跨度与
    /// 音轨帧数的较大者（配对参考共用起点，游标前进两者跨度最大值）。
    pub fn span(&self) -> f64 {
        match *self {
            ReferenceShape::Picture { .. } => 1.0,
            ReferenceShape::Video {
                latent_frames,
                audio_frames,
                ..
            } => (audio_frames as f64).max(video_span(latent_frames)),
            ReferenceShape::Audio { audio_frames } => audio_frames as f64,
        }
    }
}

/// `frames` 个视频 latent 帧在时间轴上占的单位数：
/// $\sum_{i} \tfrac{5}{3}\,[1,4,4,4,4][i\bmod 5]$。
fn video_span(frames: usize) -> f64 {
    (0..frames)
        .map(|frame| FRAME_RESCALE * FRAME_PER_TOKEN[frame % FRAME_PER_TOKEN.len()])
        .sum()
}

/// 带条件的打包 token 布局：text → 各关键帧（视频行 + 音频行）→ 各参考
/// （配对剪辑音轨先、视频后；静图独立网格；纯音频用目标宽轴）→ 目标
/// audio → 目标 video。
///
/// 时间轴：参考自文本末端起按各自 span 依次占用；关键帧与目标从
/// `cursor = text + Σ span` 起，关键帧 `n` 锚在
/// $cursor + \tfrac{5}{3}\,frame\_index$。关键帧行用**目标**高宽轴；
/// 静图/剪辑行用**自己的**网格轴；纯音频用**目标**宽轴。
#[derive(Clone, Debug)]
pub struct ConditionalLayout {
    /// 段列表，顺序即 token 顺序，左闭右开。
    pub segments: Vec<ConditionSegment>,
    /// 每 token 的 (time, height, width)，f64。
    pub positions: Vec<[f64; 3]>,
}

impl ConditionalLayout {
    /// 构造条件布局。
    ///
    /// 参数为去 batch 维后的形状：text_tokens 个文本 token，目标视频
    /// latent [latent_frames, latent_height, latent_width]、目标音频
    /// audio_frames 帧，以及关键帧/参考列表（顺序即注入顺序）。
    ///
    /// 错误：目标或参考 latent 网格高宽非正偶数（2×2 patch）、token
    /// 总数溢出时返回 `Kind::Shape`。
    pub fn build(
        text_tokens: usize,
        latent_frames: usize,
        latent_height: usize,
        latent_width: usize,
        audio_frames: usize,
        keyframes: &[KeyframeShape],
        references: &[ReferenceShape],
    ) -> Result<Self> {
        let grid = |h: usize, w: usize| -> Result<(Vec<f64>, Vec<f64>)> {
            if h == 0 || w == 0 || h % 2 != 0 || w % 2 != 0 {
                return Err(
                    Error::shape(format!("latent 高宽必须为正偶数，实为 {h}×{w}"))
                        .with_shape(vec![h, w]),
                );
            }
            Ok(patch_axes(h, w))
        };
        let (height_axis, width_axis) = grid(latent_height, latent_width)?;

        // token 总数溢出检查（与 mmh3 的断言等价，改为显式报错）。
        let patches = |frames: usize, h: usize, w: usize| -> Result<usize> {
            frames
                .checked_mul(h / 2)
                .and_then(|rows| rows.checked_mul(w / 2))
                .ok_or_else(|| Error::shape("token 总数溢出"))
        };
        let mut total = text_tokens;
        for kf in keyframes {
            total = total
                .checked_add(patches(kf.latent_frames, latent_height, latent_width)?)
                .and_then(|n| n.checked_add(kf.audio_frames.saturating_mul(2)))
                .ok_or_else(|| Error::shape("token 总数溢出"))?;
        }
        for reference in references {
            let extra = match reference {
                ReferenceShape::Picture {
                    latent_height: h,
                    latent_width: w,
                } => {
                    grid(*h, *w)?;
                    patches(1, *h, *w)?
                }
                ReferenceShape::Video {
                    latent_frames: f,
                    latent_height: h,
                    latent_width: w,
                    audio_frames: a,
                } => {
                    grid(*h, *w)?;
                    patches(*f, *h, *w)?
                        .checked_add(a.saturating_mul(2))
                        .ok_or_else(|| Error::shape("token 总数溢出"))?
                }
                ReferenceShape::Audio { audio_frames: a } => a.saturating_mul(2),
            };
            total = total
                .checked_add(extra)
                .ok_or_else(|| Error::shape("token 总数溢出"))?;
        }
        let target_patches = patches(latent_frames, latent_height, latent_width)?;
        total = total
            .checked_add(audio_frames.saturating_mul(2))
            .and_then(|n| n.checked_add(target_patches))
            .ok_or_else(|| Error::shape("token 总数溢出"))?;

        let mut positions: Vec<[f64; 3]> = (0..text_tokens)
            .map(|index| [index as f64, 0.0, 0.0])
            .collect();
        let mut segments = vec![ConditionSegment {
            kind: ConditionSegmentKind::Text,
            start: 0,
            end: text_tokens,
        }];
        // 必需段恒加（Text/静图视频行/剪辑视频行/纯音频/目标 Audio/Video）；
        // 可选段（关键帧行、剪辑音轨）非空才加。
        let mut add = |kind: ConditionSegmentKind, start: usize, end: usize, required: bool| {
            if required || end > start {
                segments.push(ConditionSegment { kind, start, end });
            }
        };

        // 目标与关键帧的起点：文本之后所有参考 span 的总和。
        let mut cursor = text_tokens as f64;
        for reference in references {
            cursor += reference.span();
        }
        for (index, keyframe) in keyframes.iter().enumerate() {
            let time = cursor + FRAME_RESCALE * keyframe.frame_index as f64;
            let start = positions.len();
            video_positions(
                time,
                keyframe.latent_frames,
                &height_axis,
                &width_axis,
                &mut positions,
            );
            add(
                ConditionSegmentKind::KeyframeVideo(index),
                start,
                positions.len(),
                false,
            );
            let start = positions.len();
            audio_positions(time, keyframe.audio_frames, &width_axis, &mut positions);
            add(
                ConditionSegmentKind::KeyframeAudio(index),
                start,
                positions.len(),
                false,
            );
        }

        // 参考自文本末端起按 span 依次占用时间轴。
        let mut reference_time = text_tokens as f64;
        for (index, reference) in references.iter().enumerate() {
            match *reference {
                ReferenceShape::Picture {
                    latent_height,
                    latent_width,
                } => {
                    let (h, w) = patch_axes(latent_height, latent_width);
                    let start = positions.len();
                    video_positions(reference_time, 1, &h, &w, &mut positions);
                    add(
                        ConditionSegmentKind::ReferenceVideo(index),
                        start,
                        positions.len(),
                        true,
                    );
                }
                ReferenceShape::Video {
                    latent_frames,
                    latent_height,
                    latent_width,
                    audio_frames,
                } => {
                    let (h, w) = patch_axes(latent_height, latent_width);
                    // 配对参考：音轨先、视频后，共用起点。
                    let start = positions.len();
                    audio_positions(reference_time, audio_frames, &w, &mut positions);
                    add(
                        ConditionSegmentKind::ReferenceAudio(index),
                        start,
                        positions.len(),
                        false,
                    );
                    let start = positions.len();
                    video_positions(reference_time, latent_frames, &h, &w, &mut positions);
                    add(
                        ConditionSegmentKind::ReferenceVideo(index),
                        start,
                        positions.len(),
                        true,
                    );
                }
                ReferenceShape::Audio { audio_frames } => {
                    let start = positions.len();
                    audio_positions(reference_time, audio_frames, &width_axis, &mut positions);
                    add(
                        ConditionSegmentKind::ReferenceAudio(index),
                        start,
                        positions.len(),
                        true,
                    );
                }
            }
            reference_time += reference.span();
        }

        let start = positions.len();
        audio_positions(cursor, audio_frames, &width_axis, &mut positions);
        add(ConditionSegmentKind::Audio, start, positions.len(), true);
        let start = positions.len();
        video_positions(
            cursor,
            latent_frames,
            &height_axis,
            &width_axis,
            &mut positions,
        );
        add(ConditionSegmentKind::Video, start, positions.len(), true);
        debug_assert_eq!(positions.len(), total);
        Ok(Self {
            segments,
            positions,
        })
    }

    /// 序列是否含条件段（keyframe/reference）。
    pub fn has_conditions(&self) -> bool {
        self.segments.iter().any(|segment| {
            matches!(
                segment.kind,
                ConditionSegmentKind::KeyframeVideo(_)
                    | ConditionSegmentKind::KeyframeAudio(_)
                    | ConditionSegmentKind::ReferenceVideo(_)
                    | ConditionSegmentKind::ReferenceAudio(_)
            )
        })
    }

    /// token 总数。
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// 指定类别的段；不存在时 panic（必需段恒存在）。
    pub fn segment(&self, kind: ConditionSegmentKind) -> ConditionSegment {
        *self
            .segments
            .iter()
            .find(|segment| segment.kind == kind)
            .expect("segment is present")
    }

    /// 每 token 的旋转角，展平 `[T, 3 × 频率数]`：时间轴、高轴、宽轴依次，
    /// 每轴 coordinate 转 f32 后逐频率相乘（与 `PackedLayout::rope_angles` 同式）。
    pub fn rope_angles(&self, inverse_frequencies: &[f32]) -> Vec<f32> {
        self.positions
            .iter()
            .flat_map(|position| {
                position.iter().flat_map(|&coordinate| {
                    inverse_frequencies
                        .iter()
                        .map(move |&frequency| coordinate as f32 * frequency)
                })
            })
            .collect()
    }

    /// 每 token 一个 AdaLN 调制表行号：段的时序索引（含条件钳位时间）× 3
    /// + 段模态。
    pub fn modulation_rows(
        &self,
        timesteps: &crate::dit::timestep::ConditionalStepTimesteps,
    ) -> Vec<usize> {
        self.segments
            .iter()
            .flat_map(|segment| {
                let timestep = timesteps.index_of(segment.kind);
                let modality = segment.kind.modality();
                (0..segment.len()).map(move |_| timesteps.modulation_row(timestep, modality))
            })
            .collect()
    }
}
