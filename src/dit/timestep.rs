//! 时间条件。
//!
//! 一次前向中视频与音频各走一条 shift 后的时间表，文本时间跟随视频。
//! 每个时间值 t = 1 − sigma，排序去重后对应 AdaLN 表的时间索引；同一时间下
//! 三种模态仍各占一行（行号 = 时间索引 × 3 + 模态）。
//!
//! 约束：
//! - `time_embedding` 的表为 `[grid, rank]` 行主序，要求 `grid ≥ 2`；
//!   时间值越出 [0, 1] 时夹回表的首末行，不越索引。
//! - sigma 先取 max(1e-6) 再换算，避免除零与重复行。
//! - 条件（keyframe/reference）时间由 `ConditionalStepTimesteps` 处理：
//!   独立结构（`StepTimesteps` 形状被 tests/sampling.rs 固定住），条件时间
//!   钳位 $\max(t^{video}, 0.999)$ 与 $\max(t^{audio}, 1.0)$。

use crate::dit::layout::{ConditionSegmentKind, SegmentKind};

/// 把 sigma 从一个指数流 shift 换算到另一个，经未 shift 的网格中转：
///
/// base = sigma / (from_shift + sigma·(1 − from_shift))，
/// 返回 to_shift·base / (1 + (to_shift − 1)·base)。
///
/// sigma = 1 对任意 shift 恒等；两个方向互逆。
pub fn time_shift_sigma(sigma: f32, from_shift: f32, to_shift: f32) -> f32 {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    to_shift * base / (1.0 + (to_shift - 1.0) * base)
}

/// AdaLN 分支。投影按模态各存一套向量。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modality {
    Video = 0,
    Text = 1,
    Audio = 2,
}

/// 一次模型调用的全部时间值，升序去重。
#[derive(Clone, Debug, PartialEq)]
pub struct StepTimesteps {
    /// t = 1 − sigma，升序、无重复。
    pub values: Vec<f32>,
    /// 视频与文本 token 在 `values` 中的索引。
    pub video: usize,
    /// 音频 token 在 `values` 中的索引。
    pub audio: usize,
}

impl StepTimesteps {
    /// 由视频 sigma 与两条 shift 构造。
    ///
    /// sigma_video 先取 max(1e-6)；video_t = 1 − sigma_video；
    /// audio_t = 1 − time_shift_sigma(sigma_video, shift_video, shift_audio)。
    /// 两值相同（如 sigma_video = 1）时去重为一行，video 与 audio 指向同一索引。
    pub fn build(sigma_video: f32, shift_video: f32, shift_audio: f32) -> Self {
        let sigma_video = sigma_video.max(1e-6);
        let video_t = 1.0 - sigma_video;
        let audio_t = 1.0 - time_shift_sigma(sigma_video, shift_video, shift_audio);
        let mut values = vec![video_t, audio_t];
        values.sort_by(f32::total_cmp);
        values.dedup();
        let index_of = |value: f32| {
            values
                .iter()
                .position(|&candidate| candidate == value)
                .unwrap()
        };
        Self {
            video: index_of(video_t),
            audio: index_of(audio_t),
            values,
        }
    }

    /// AdaLN 调制表行号：时间索引 × 3 + 模态。
    pub fn modulation_row(&self, timestep_index: usize, modality: Modality) -> usize {
        timestep_index * 3 + modality as usize
    }

    /// 段的时序索引：文本与视频走视频时间，音频走音频时间。
    pub fn index_of(&self, kind: SegmentKind) -> usize {
        match kind {
            SegmentKind::Audio => self.audio,
            SegmentKind::Text | SegmentKind::Video => self.video,
        }
    }

    /// 时间嵌入坐标 `[values.len(), rank]`，对 AdaLN 曲线表做线性插值。
    ///
    /// `table` 为 `[grid, rank]` 行主序，`grid ≥ 2`。
    /// pos = clamp(t, 0, 1)·(grid − 1)，lower = ⌊pos⌋（不超过 grid − 2），
    /// frac = pos − lower，输出 low + frac·(high − low)，全程 f32。
    pub fn time_embedding(&self, table: &[f32], grid: usize, rank: usize) -> Vec<f32> {
        let mut coordinates = Vec::with_capacity(self.values.len() * rank);
        for &value in &self.values {
            let position = value.clamp(0.0, 1.0) * (grid - 1) as f32;
            let lower = (position.floor() as usize).min(grid - 2);
            let fraction = position - lower as f32;
            for column in 0..rank {
                let (low, high) = (
                    table[lower * rank + column],
                    table[(lower + 1) * rank + column],
                );
                coordinates.push(low + fraction * (high - low));
            }
        }
        coordinates
    }
}

/// 条件视频行的时间步下限：行近似干净，混 0.1% 噪声。
pub const VIDEO_CONDITION_TIMESTEP: f32 = 0.999;
/// 条件音频行的时间步下限（完全干净）。
pub const AUDIO_CONDITION_TIMESTEP: f32 = 1.0;

/// 带条件的一次模型调用的全部时间值，升序去重。
///
/// 独立于 `StepTimesteps` 的新结构（后者字面量形状被 tests/sampling.rs
/// 固定住，不能加字段）：除目标双时间外，含条件双时间
/// $t_{cond}^{video} = \max(t^{video}, 0.999)$、
/// $t_{cond}^{audio} = \max(t^{audio}, 1.0)$（条件每步重新注入干净
/// latent，时间步不得低于下限）。
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionalStepTimesteps {
    /// t = 1 − sigma，升序、无重复。
    pub values: Vec<f32>,
    /// 目标视频与文本 token 在 `values` 中的索引。
    pub video: usize,
    /// 目标音频 token 在 `values` 中的索引。
    pub audio: usize,
    /// 条件视频行（KeyframeVideo/ReferenceVideo）的索引。
    pub condition_video: usize,
    /// 条件音频行（KeyframeAudio/ReferenceAudio）的索引。
    pub condition_audio: usize,
}

impl ConditionalStepTimesteps {
    /// 由视频 sigma 与两条 shift 构造（与 `StepTimesteps::build` 同式，
    /// 另加两个钳位条件时间）。
    ///
    /// sigma_video 先取 max(1e-6)；video_t = 1 − sigma_video；
    /// audio_t = 1 − time_shift_sigma(sigma_video, shift_video, shift_audio)。
    /// 采样后期 video_t 逼近 1 时与条件视频时间重合，去重后指向同一索引。
    pub fn build(sigma_video: f32, shift_video: f32, shift_audio: f32) -> Self {
        let sigma_video = sigma_video.max(1e-6);
        let video_t = 1.0 - sigma_video;
        let audio_t = 1.0 - time_shift_sigma(sigma_video, shift_video, shift_audio);
        let (video_condition_t, audio_condition_t) = (
            video_t.max(VIDEO_CONDITION_TIMESTEP),
            audio_t.max(AUDIO_CONDITION_TIMESTEP),
        );
        let mut values = vec![video_t, audio_t, video_condition_t, audio_condition_t];
        values.sort_by(f32::total_cmp);
        values.dedup();
        let index_of = |value: f32| {
            values
                .iter()
                .position(|&candidate| candidate == value)
                .unwrap()
        };
        Self {
            video: index_of(video_t),
            audio: index_of(audio_t),
            condition_video: index_of(video_condition_t),
            condition_audio: index_of(audio_condition_t),
            values,
        }
    }

    /// AdaLN 调制表行号：时间索引 × 3 + 模态（与 `StepTimesteps` 同式）。
    pub fn modulation_row(&self, timestep_index: usize, modality: Modality) -> usize {
        timestep_index * 3 + modality as usize
    }

    /// 段的时序索引：文本与目标视频走视频时间，目标音频走音频时间，
    /// 条件行走钳位后的条件时间。
    pub fn index_of(&self, kind: ConditionSegmentKind) -> usize {
        match kind {
            ConditionSegmentKind::Audio => self.audio,
            ConditionSegmentKind::KeyframeVideo(_) | ConditionSegmentKind::ReferenceVideo(_) => {
                self.condition_video
            }
            ConditionSegmentKind::KeyframeAudio(_) | ConditionSegmentKind::ReferenceAudio(_) => {
                self.condition_audio
            }
            ConditionSegmentKind::Text | ConditionSegmentKind::Video => self.video,
        }
    }

    /// 时间嵌入坐标 `[values.len(), rank]`，对 AdaLN 曲线表做线性插值
    /// （与 `StepTimesteps::time_embedding` 同式）。
    pub fn time_embedding(&self, table: &[f32], grid: usize, rank: usize) -> Vec<f32> {
        let mut coordinates = Vec::with_capacity(self.values.len() * rank);
        for &value in &self.values {
            let position = value.clamp(0.0, 1.0) * (grid - 1) as f32;
            let lower = (position.floor() as usize).min(grid - 2);
            let fraction = position - lower as f32;
            for column in 0..rank {
                let (low, high) = (
                    table[lower * rank + column],
                    table[(lower + 1) * rank + column],
                );
                coordinates.push(low + fraction * (high - low));
            }
        }
        coordinates
    }
}
