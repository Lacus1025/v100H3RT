//! 非均匀保留时间点。
//!
//! σ 网格两种来源：
//! 1. 显式蒸馏网格：直接给出两分支 σ 序列（端点 1→0、严格单调递减）；
//! 2. 双路 shift 映射：给定未 shift 网格 + video/audio shift，复用
//!    $\sigma'_m = \mathrm{time\_shift\_sigma}(\sigma, 1, s_m)$ 分别映射。
//!
//! 校验（两种来源通用）：
//! - σ 序列有限、严格单调递减（σ 降序，即 $t = 1 - \sigma$ 升序，无重复）；
//! - 端点必须为 1（起点）与 0（终点），终点不再调用模型；
//! - `validate_against`：预设声明的强制保留时间点（如 Turbo 关键步）任一点
//!   缺失即报错（带缺失点），不得静默跳过。
//!
//! 形状：两个 Vec<f32>，各长 steps+1。单位：σ 无量纲。所有权：独占。
//! 四款 Turbo 尚无蒸馏网格与强制时间点数据；对照基线
//! 是均匀网格（见 `uniform`，与 `Schedule::uniform` 一致）。

use crate::dit::timestep::time_shift_sigma;
use crate::error::{Error, Result};

/// 强制时间点匹配容差（绝对，σ ∈ [0, 1]）。
pub const FORCED_POINT_TOL: f64 = 1e-4;

/// 双分支 σ 网格（显式蒸馏或双路 shift 映射）。
#[derive(Clone, Debug, PartialEq)]
pub struct SigmaGrid {
    video: Vec<f32>,
    audio: Vec<f32>,
}

impl SigmaGrid {
    /// 双路 shift 映射：`base` 为未 shift 网格（端点 1→0），每分支分别映射
    /// $\sigma'_m = \dfrac{s_m\,\sigma}{1 + (s_m - 1)\,\sigma}$
    /// （即 `time_shift_sigma(σ, 1, s_m)`，sigma = 1 恒等）。
    ///
    /// 错误条件：base 端点/单调性校验失败；shift 非有限正数。
    pub fn shifted(base: &[f32], shift_video: f32, shift_audio: f32) -> Result<Self> {
        validate_branch(base, "未 shift 基础网格")?;
        validate_shift("shift_video", shift_video)?;
        validate_shift("shift_audio", shift_audio)?;
        let map = |shift: f32| {
            base.iter()
                .map(|&sigma| time_shift_sigma(sigma, 1.0, shift))
                .collect()
        };
        Ok(Self {
            video: map(shift_video),
            audio: map(shift_audio),
        })
    }

    /// 显式蒸馏网格：直接给出两分支 σ 序列（各自端点 1→0）。
    ///
    /// 错误条件：两分支长度不等；任一端点/单调性校验失败。
    pub fn explicit(video: &[f32], audio: &[f32]) -> Result<Self> {
        if video.len() != audio.len() {
            return Err(Error::shape(format!(
                "视频分支 σ 序列 {} 元素与音频分支 {} 元素长度不等",
                video.len(),
                audio.len()
            )));
        }
        validate_branch(video, "视频分支")?;
        validate_branch(audio, "音频分支")?;
        Ok(Self {
            video: video.to_vec(),
            audio: audio.to_vec(),
        })
    }

    /// 均匀网格（对照基线）：基础网格 $\sigma_i = 1 - i / N$（i = 0..=steps），
    /// 与 `Schedule::uniform(steps, shift_video, shift_audio)` 逐点一致。
    ///
    /// 错误条件：steps == 0；shift 非有限正数。
    pub fn uniform(steps: usize, shift_video: f32, shift_audio: f32) -> Result<Self> {
        if steps == 0 {
            return Err(Error::spec("steps 必须为正（0 步不调用模型）"));
        }
        let base: Vec<f32> = (0..=steps)
            .map(|index| 1.0 - index as f32 / steps as f32)
            .collect();
        Self::shifted(&base, shift_video, shift_audio)
    }

    /// (video, audio) σ 序列，各长 steps+1，终点 0。
    pub fn sigmas(&self) -> (&[f32], &[f32]) {
        (&self.video, &self.audio)
    }

    /// 模型调用步数，video.len() − 1（终点 σ = 0 不调用模型）。
    pub fn steps(&self) -> usize {
        self.video.len() - 1
    }

    /// 对照预设的强制保留时间点。
    ///
    /// 强制点声明在视频分支 σ ∈ [0, 1]；网格中任一点与强制点距离超过
    /// `FORCED_POINT_TOL` 即报错（带缺失点），不得静默跳过。
    ///
    /// 错误条件：强制点非有限或越出 [0, 1]；网格缺失强制点。
    pub fn validate_against<P: ForcedPoints>(&self, preset: &P) -> Result<()> {
        for &point in preset.forced_points() {
            if !point.is_finite() || point < 0.0 || point > 1.0 {
                return Err(Error::spec(format!(
                    "强制时间点 {point} 非有限或越出 [0, 1]"
                )));
            }
            let found = self
                .video
                .iter()
                .any(|&sigma| (sigma as f64 - point as f64).abs() <= FORCED_POINT_TOL);
            if !found {
                return Err(Error::spec(format!(
                    "网格缺少预设强制时间点 σ = {point}（匹配容差 {FORCED_POINT_TOL}），禁止静默跳过"
                )));
            }
        }
        Ok(())
    }
}

/// 可声明强制保留时间点（视频分支 σ）的预设。
///
/// `TurboPreset` 实现此 trait；`validate_against` 对其泛型化，避免模块间
/// 循环依赖。
pub trait ForcedPoints {
    /// 强制保留时间点（视频分支 σ，可为空）。
    fn forced_points(&self) -> &[f32];
}

/// 校验单分支 σ 序列：有限、严格单调递减、端点 1→0、长度 ≥ 2。
fn validate_branch(branch: &[f32], name: &str) -> Result<()> {
    if branch.len() < 2 {
        return Err(Error::spec(format!(
            "{name} σ 序列长度 {} < 2（需要起点 + 终点）",
            branch.len()
        )));
    }
    for &sigma in branch {
        if !sigma.is_finite() {
            return Err(Error::spec(format!("{name} σ 序列含非有限值 {sigma}")));
        }
    }
    if branch[0] != 1.0 {
        return Err(Error::spec(format!(
            "{name} σ 序列起点必须为 1，实际 {}",
            branch[0]
        )));
    }
    if branch[branch.len() - 1] != 0.0 {
        return Err(Error::spec(format!(
            "{name} σ 序列终点必须为 0，实际 {}",
            branch[branch.len() - 1]
        )));
    }
    for (prev, cur) in branch.iter().zip(branch.iter().skip(1)) {
        if cur >= prev {
            return Err(Error::spec(format!(
                "{name} σ 序列必须严格单调递减（σ 降序、t = 1 − σ 升序、无重复）：{prev} → {cur}"
            )));
        }
    }
    Ok(())
}

fn validate_shift(name: &str, value: f32) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(Error::spec(format!("{name} 必须为有限正数，实际 {value}")))
    }
}
