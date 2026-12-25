//! 音频 VAE 分段卷积上下文计划。
//!
//! 对照 `vae::audio` 的 `required_context`（只读引用其公开 API）：
//! `(front, back)` 为前置/后置卷积边界上下文
//! (25, 25)、tiny = (68, 68)，与总帧数无关）。
//! - [`AudioSegPlan { seg_frames, context_frames }`]：
//!   - 前置卷积上下文：每段解码切片 = 净区间前后各扩 `front`/`back`
//!     帧（头尾越界部分用首/末 latent 帧填充，与 `decode_segmented` 的
//!     扩展语义一致——切片长度恒为 净长 + front + back）；
//!   - 段间工作区复用：同一缓冲被所有段复用，容量 = 最大段解码长度 ×
//!     通道数 × 2（左声道优先布局）；
//!   - 按全局样本索引拼接：第 i 段净区间 $[s, e)$ → 输出样本区间
//!     $[s \cdot R,\ e \cdot R)$（R = 每 latent 帧样本数，800）；
//!     总长 = $\sum_i (e_i - s_i) \cdot R = F \cdot R$；
//!   - 尾块非整除按全局索引定位：$F$ 不被 `seg_frames` 整除时末段更短，
//!     其起点 = $(n{-}1) \cdot seg\_frames$（全局索引，不是段号 × 段长
//!     之外的其它约定）（测试覆盖）。
//!
//! 约束：纯主机计划层；不跑卷积；R 取 `vae::latent::SAMPLES_PER_LATENT_FRAME`。

use std::ops::Range;

use crate::error::{Error, Result};
use crate::vae::audio::AudioDecoder;
use crate::vae::latent::SAMPLES_PER_LATENT_FRAME;

/// 每 latent 帧样本数（32 kHz / 40 latent 帧每秒 = 800）。
pub const RATE: usize = SAMPLES_PER_LATENT_FRAME;

/// 一个分段：净区间 + 解码切片长度。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// 净区间（全局 latent 帧，左闭右开；拼接目标）。
    pub net: Range<usize>,
    /// 解码切片长度 = 净长 + front + back（头尾越界部分用首/末帧填充，
    /// 与 `decode_segmented` 的扩展语义一致）。
    pub decode_len: usize,
    /// 前置上下文中用首帧填充的帧数（首段为 front；内部段为 0，
    /// 除非段起点不足 front——只可能发生在首段）。
    pub front_fill: usize,
    /// 后置上下文中用末帧填充的帧数（末段为 back；非末段仅当距尾部
    /// 不足 back 时非零）。
    pub back_fill: usize,
}

impl Segment {
    /// 净帧数。
    pub fn net_frames(&self) -> usize {
        self.net.len()
    }

    /// 输出样本区间（全局样本索引）。
    pub fn sample_range(&self) -> Range<usize> {
        self.net.start * RATE..self.net.end * RATE
    }
}

/// 分段卷积上下文计划。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioSegPlan {
    /// 段长（latent 帧，正）。
    seg_frames: usize,
    /// 前置卷积上下文（latent 帧，= `required_context().0`）。
    front: usize,
    /// 后置卷积上下文（latent 帧，= `required_context().1`）。
    back: usize,
}

impl AudioSegPlan {
    /// 新建。
    ///
    /// 错误条件：seg_frames 为 0。
    pub fn new(seg_frames: usize, front: usize, back: usize) -> Result<Self> {
        if seg_frames == 0 {
            return Err(Error::shape("段长须为正"));
        }
        Ok(Self {
            seg_frames,
            front,
            back,
        })
    }

    /// 由解码器构造（只读引用 `required_context` 公开 API）。
    ///
    /// 错误条件：seg_frames 为 0。
    pub fn from_decoder(decoder: &AudioDecoder, seg_frames: usize) -> Result<Self> {
        let (front, back) = decoder.required_context();
        Self::new(seg_frames, front, back)
    }

    pub fn seg_frames(&self) -> usize {
        self.seg_frames
    }

    /// 上下文 (前置, 后置) latent 帧数。
    pub fn context_frames(&self) -> (usize, usize) {
        (self.front, self.back)
    }

    /// 分段列表：按序覆盖 $[0, total)$、不重叠；尾块非整除时末段更短，
    /// 按全局索引定位。
    ///
    /// 错误条件：total 为 0。
    pub fn segments(&self, total_frames: usize) -> Result<Vec<Segment>> {
        if total_frames == 0 {
            return Err(Error::shape("总帧数须为正"));
        }
        let mut segments = Vec::new();
        let mut start = 0usize;
        while start < total_frames {
            let end = (start + self.seg_frames).min(total_frames);
            segments.push(Segment {
                net: start..end,
                decode_len: (end - start) + self.front + self.back,
                front_fill: self.front.saturating_sub(start.min(self.front)),
                back_fill: self
                    .back
                    .saturating_sub((total_frames - end).min(self.back)),
            });
            start = end;
        }
        Ok(segments)
    }

    /// 最大段解码长度（latent 帧）：$seg\_frames + front + back$
    /// （总长 ≥ 段长时；更短的尾段复用同一工作区）。
    ///
    /// 错误条件：total 为 0。
    pub fn max_decode_frames(&self, total_frames: usize) -> Result<usize> {
        self.segments(total_frames)
            .map(|segments| segments.iter().map(|s| s.decode_len).max().unwrap_or(0))
    }

    /// 段间复用工作区元素数（f32，通道优先 $[C, 2, F]$ 布局）：
    /// 最大段解码长度 × C × 2。
    ///
    /// 错误条件：total 为 0；channels 为 0。
    pub fn workspace_elements(&self, total_frames: usize, channels: usize) -> Result<usize> {
        if channels == 0 {
            return Err(Error::shape("通道数须为正"));
        }
        Ok(self.max_decode_frames(total_frames)? * channels * 2)
    }

    /// 全局样本索引表：每段净区间 → 输出样本区间（升序、无缝、不重叠）。
    ///
    /// 返回 (索引表, 总长)；总长 = $\sum$ 各段净长 × R = $F \cdot R$
    ///
    /// 错误条件：total 为 0。
    pub fn sample_index(&self, total_frames: usize) -> Result<(Vec<Range<usize>>, usize)> {
        let segments = self.segments(total_frames)?;
        let total: usize = segments.iter().map(|s| s.net.len() * RATE).sum();
        Ok((
            segments.into_iter().map(|s| s.sample_range()).collect(),
            total,
        ))
    }
}
