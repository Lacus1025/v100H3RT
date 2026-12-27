//! 主机请求规划。此处不创建 CUDA 上下文，不代表已接通生成。
//!
//! 子模块
//! - [`prompt`]：提示词链路主机参考（BPE → 展示 → 视觉塔 → MRoPE → Qwen）；
//! - [`prompt_store`]：提示词编码结果的 safetensors 保存/读取
//!   （v100h3rt-prompt-v1）；
//! - [`execute`]：生成执行器（状态机）、请求解析、可复现噪声、采样器与缓存钩子。
//! - [`window`]：长视频分窗规划与融合层
//!   融合权重、语义边界、连续性与声画同步报告；默认关闭，主机侧）。
//! - [`gpu`]（`sm70`）：GPU 生成执行器——四卡引擎逐步驱动的
//!   [`gpu::GpuSampler`]、生产入口 [`gpu::build_gpu_executor`]（GPU VAE +
//!   异步封装）；默认构建不可见。
use crate::error::{Error, Result};

pub mod execute;
#[cfg(feature = "sm70")]
pub mod gpu;
pub mod prompt;
pub mod prompt_store;
pub mod window;

/// 唯一底模家族；纯文本生成即不带 references 的 Ref2VA 请求（T2VA 模式）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Ref2va,
}

/// 素材在数组里的顺序决定各类型从 1 开始的编号。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reference {
    Picture(std::path::PathBuf),
    Clip {
        video: std::path::PathBuf,
        soundtrack: Option<std::path::PathBuf>,
    },
    Audio(std::path::PathBuf),
}

/// 目标时间网格。24 fps 输入，音频 latent 每秒 40 帧。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub frames: usize,
    pub video_t: usize,
    pub audio_t: usize,
    pub video_tokens: usize,
}

impl Grid {
    /// 用户目标向上对齐，视频参考素材应先截断再向下对齐。
    pub fn target(width: usize, height: usize, requested: usize) -> Result<Self> {
        if requested == 0 {
            return Err(Error::shape("目标帧数必须为正，收到 0 帧"));
        }
        if width == 0 || height == 0 || !width.is_multiple_of(32) || !height.is_multiple_of(32) {
            let mut message = format!("目标宽高须为正的 32 倍数，收到 {width}×{height}");
            if let (Some(w), Some(h)) = (
                width.max(1).checked_next_multiple_of(32),
                height.max(1).checked_next_multiple_of(32),
            ) {
                message.push_str(&format!("，可改为 {w}×{h}"));
            }
            return Err(Error::shape(message));
        }
        let overflow = || Error::shape("目标时间网格或 token 数溢出");
        let k = requested.saturating_sub(5).div_ceil(17);
        let frames = k
            .checked_mul(17)
            .and_then(|v| v.checked_add(5))
            .ok_or_else(overflow)?;
        let video_t = k
            .checked_mul(5)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(overflow)?;
        // audio_boundary 的分子必须能在 usize 中表示。
        if frames > (usize::MAX - 1) / 5 {
            return Err(overflow());
        }
        let audio_t = Self::audio_boundary(frames);
        let video_tokens = (width / 32)
            .checked_mul(height / 32)
            .and_then(|v| v.checked_mul(video_t))
            .ok_or_else(overflow)?;
        Ok(Self {
            frames,
            video_t,
            audio_t,
            video_tokens,
        })
    }

    pub fn reference_frames(&self, available: usize) -> Result<usize> {
        let n = available.min(self.frames);
        if n < 5 {
            return Err(Error::shape("参考视频不足 5 帧"));
        }
        Ok(5 + (n - 5) / 17 * 17)
    }

    /// 帧 → 音频样本边界映射（`Grid::target` 所用闭式）：前 `frames` 个视频
    /// 帧覆盖的音频 latent 样本数 = $\operatorname{round}(5F/3)
    /// = \lfloor(5F+1)/3\rfloor$（音频 latent 40 样本/秒、视频 24 fps，
    /// $40/24 = 5/3$；$5F/3$ 的小数部分只取 $\{0, 1/3, 2/3\}$，
    /// 该式与标准四舍五入逐值等价）。
    ///
    /// 形状/单位：输入视频帧数，输出音频 latent 样本数（单调不减）。
    /// 错误条件：无（帧数由调用方校验为正；有效网格下 $5F+1$ 不溢出）。
    /// 约定：这是本模块唯一的 frames→audio 映射； 分窗的每窗音频样本
    /// 区间必须由它导出（区间 $[a,b)$ → $[\texttt{audio\_boundary}(a),
    /// \texttt{audio\_boundary}(b))$），不得另造映射。
    pub fn audio_boundary(frames: usize) -> usize {
        (frames * 5 + 1) / 3
    }

    /// 参考 token 总数由素材预处理给出，包含条件音轨。
    pub fn packed_tokens(&self, text: usize, conditions: usize) -> Result<i32> {
        self.audio_t
            .checked_mul(2)
            .and_then(|n| n.checked_add(self.video_tokens))
            .and_then(|n| n.checked_add(text))
            .and_then(|n| n.checked_add(conditions))
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| Error::shape("打包 token 数超过 i32"))
    }
}
