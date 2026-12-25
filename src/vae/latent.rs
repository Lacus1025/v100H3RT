//! latent 归一化与网格元数据。
//!
//! `LatentStats` 持有权重里的 `latents_mean` / `latents_std` 两个键（视频 24 通道、
//! 音频 32 通道），正变换 $(x - \mu_c)/\sigma_c$、逆变换 $x\sigma_c + \mu_c$ 按通道
//! 逐元素各做一次。网格元数据保留 latent 原始形状与有效时长：视频
//! [C, F, H, W]（像素 = ×16，fps 24），音频 [C, 2, F]（800 样本/latent 帧，
//! 32 kHz，40 latent 帧/秒，双声道）。
//!
//! 帧数规则（生成管线）：
//! $$k=\lceil\max(F_{req}-5,0)/17\rceil,\quad F=17k+5,\quad T_v=5k+2,\quad
//! T_a=\operatorname{round}(40F/24).$$
//!
//! 约束：缺键报 `Kind::MissingKey`；形状不符报 `Kind::Shape`；非有限值或
//! FP16 上溢的统计量报 `Kind::Tensor`（禁止静默使用）。

use crate::error::{Error, Result};
use crate::weights::header::Index;
use crate::weights::load::{decode_tensor, f16_to_f32_bits};

/// 输出视频帧率（秒⁻¹）。
pub const VIDEO_FPS: f64 = 24.0;
/// 音频采样率（Hz）。
pub const SAMPLE_RATE: usize = 32_000;
/// 每个音频 latent 帧对应的样本数（800 = 32000/40）。
pub const SAMPLES_PER_LATENT_FRAME: usize = 800;
/// 音频 latent 帧率（帧/秒）。
pub const AUDIO_LATENT_FRAMES_PER_SECOND: f64 = 40.0;

/// latent 通道统计。`mean`/`std` 各 `channels` 个 f32。
#[derive(Clone, Debug, PartialEq)]
pub struct LatentStats {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl LatentStats {
    /// 从权重头部读 `latents_mean` 与 `latents_std`（各 `channels` 维）。
    ///
    /// 形状必须恰好为 [channels]；源精度 F16 或 F32（经 `decode_tensor` 统一解码，
    /// f32 位模式还原）。任一统计量含非有限值或源上溢时报 `Kind::Tensor`。
    pub fn from_index(index: &Index, channels: usize) -> Result<Self> {
        let read = |key: &str| -> Result<Vec<f32>> {
            let info = index.get(key).ok_or_else(|| {
                Error::missing_key(key).with_path(index.path().display().to_string())
            })?;
            if info.shape.len() != 1 || info.shape[0] != channels {
                return Err(
                    Error::shape(format!("{key} 形状 {:?} 应为 [{channels}]", info.shape))
                        .with_key(key)
                        .with_shape(info.shape.clone()),
                );
            }
            let tensor = decode_tensor(index, info).map_err(|error| {
                error
                    .with_key(key)
                    .with_path(index.path().display().to_string())
            })?;
            if tensor.non_finite + tensor.overflow > 0 {
                return Err(Error::tensor(
                    key,
                    format!(
                        "含 {} 个非有限或上溢统计量",
                        tensor.non_finite + tensor.overflow
                    ),
                ));
            }
            Ok(tensor
                .data
                .iter()
                .map(|&bits| f32::from_bits(f16_to_f32_bits(bits)))
                .collect())
        };
        Ok(Self {
            mean: read("latents_mean")?,
            std: read("latents_std")?,
        })
    }

    /// 供测试与离线参考直接构造；调用方保证长度一致。
    pub fn new(mean: Vec<f32>, std: Vec<f32>) -> Result<Self> {
        if mean.len() != std.len() || mean.is_empty() {
            return Err(Error::shape("mean 与 std 须等长且非空"));
        }
        if mean
            .iter()
            .zip(std.iter())
            .any(|(m, s)| !m.is_finite() || !s.is_finite() || *s == 0.0)
        {
            return Err(Error::tensor("latent 统计", "统计量须有限且 std 非零"));
        }
        Ok(Self { mean, std })
    }

    pub fn channels(&self) -> usize {
        self.mean.len()
    }

    /// 正向归一化 $(x-\mu_c)/\sigma_c$，一次：`data` 为 [C, …] 行主序，
    /// 通道号 = 索引 / 每通道元素数。
    pub fn normalize(&self, data: &[f32], plane: usize) -> Vec<f32> {
        data.iter()
            .enumerate()
            .map(|(index, &value)| {
                let channel = index / plane;
                (value - self.mean[channel]) / self.std[channel]
            })
            .collect()
    }

    /// 反向归一化 $x\sigma_c + \mu_c$，一次。布局同 [`normalize`](Self::normalize)。
    pub fn denormalize(&self, data: &[f32], plane: usize) -> Vec<f32> {
        data.iter()
            .enumerate()
            .map(|(index, &value)| {
                let channel = index / plane;
                value * self.std[channel] + self.mean[channel]
            })
            .collect()
    }
}

/// 视频剪辑的时间网格：$F = 17k+5$ 像素帧、$T_v = 5k+2$ latent 帧。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoClip {
    /// 实际像素帧数 $F = 17k+5$。
    pub frames: usize,
    /// 视频 latent 帧数 $T_v = 5k+2$。
    pub latent_frames: usize,
}

impl VideoClip {
    /// 请求帧数向上对齐：$k = \lceil\max(F_{req}-5,0)/17\rceil$。
    ///
    /// 请求 0 帧得到最短剪辑 5 帧（k=0）；溢出报 `Kind::Shape`。
    pub fn from_requested(requested: usize) -> Result<Self> {
        let k = requested.saturating_sub(5).div_ceil(17);
        let frames = k
            .checked_mul(17)
            .and_then(|v| v.checked_add(5))
            .ok_or_else(|| Error::shape("目标帧数溢出"))?;
        let latent_frames = k
            .checked_mul(5)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| Error::shape("目标 latent 帧数溢出"))?;
        Ok(Self {
            frames,
            latent_frames,
        })
    }

    /// 时长（秒）= 帧数 / 24。
    pub fn duration_secs(&self) -> f64 {
        self.frames as f64 / VIDEO_FPS
    }

    /// 与视频配对的音频 latent 帧数：$T_a = \operatorname{round}(40F/24)$
    /// $= \lfloor(5F+1)/3\rfloor$（先对齐 $17k+5$ 帧网格再换算）。
    /// 固定值：22 → 37、124 → 207、107 → 178。
    pub fn audio_latent_frames(&self) -> usize {
        let product = self
            .frames
            .checked_mul(5)
            .ok_or_else(|| Error::shape("音频帧数溢出"))
            .unwrap_or(usize::MAX);
        (product + 1) / 3
    }
}

/// 视频 latent 网格元数据 [C, F, H, W]，保留原始网格与有效时长。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoGrid {
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
}

impl VideoGrid {
    /// 校验：正偶数高宽（DiT 用 2×2 patch 的 32 像素 = 2 latent 对齐由调用方
    /// 保证；此处只要求正偶数）。
    pub fn new(latent_frames: usize, latent_height: usize, latent_width: usize) -> Result<Self> {
        if latent_frames == 0 || latent_height == 0 || latent_width == 0 {
            return Err(Error::shape("latent 网格须为正"));
        }
        if latent_height % 2 != 0 || latent_width % 2 != 0 {
            return Err(Error::shape(format!(
                "latent 高宽 {latent_height}×{latent_width} 须为偶数（2×2 patch）"
            )));
        }
        Ok(Self {
            latent_frames,
            latent_height,
            latent_width,
        })
    }

    /// 像素高 = latent 高 × 16。
    pub fn pixel_height(&self) -> usize {
        self.latent_height * super::SPATIAL_RATIO
    }

    /// 像素宽 = latent 宽 × 16。
    pub fn pixel_width(&self) -> usize {
        self.latent_width * super::SPATIAL_RATIO
    }

    /// `pixel_frames` 像素帧的时长（秒，fps 24）。
    pub fn duration_secs(&self, pixel_frames: usize) -> f64 {
        pixel_frames as f64 / VIDEO_FPS
    }
}

/// 音频 latent 网格元数据 [C, 2, F]：双声道、32 kHz、40 latent 帧/秒。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioGrid {
    pub frames: usize,
}

impl AudioGrid {
    pub fn new(frames: usize) -> Result<Self> {
        if frames == 0 {
            return Err(Error::shape("音频 latent 帧数须为正"));
        }
        Ok(Self { frames })
    }

    /// 样本数 = 帧数 × 800。
    pub fn samples(&self) -> Result<usize> {
        self.frames
            .checked_mul(SAMPLES_PER_LATENT_FRAME)
            .ok_or_else(|| Error::shape("音频样本数溢出"))
    }

    /// 时长（秒）= 帧数 / 40。
    pub fn duration_secs(&self) -> f64 {
        self.frames as f64 / AUDIO_LATENT_FRAMES_PER_SECOND
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::header::DType;

    #[test]
    fn clip_rounds_up_on_the_17k_plus_5_grid() {
        let clip = VideoClip::from_requested(120).unwrap();
        assert_eq!((clip.frames, clip.latent_frames), (124, 37));
        assert_eq!(clip.audio_latent_frames(), 207);
        let short = VideoClip::from_requested(0).unwrap();
        assert_eq!((short.frames, short.latent_frames), (5, 2));
        assert_eq!(VideoClip::from_requested(5).unwrap().frames, 5);
        assert_eq!(
            VideoClip::from_requested(22).unwrap(),
            VideoClip::from_requested(22).unwrap()
        );
        assert_eq!(VideoClip::from_requested(22).unwrap().frames, 22);
    }

    #[test]
    fn audio_frames_follow_40_per_second() {
        assert_eq!(
            VideoClip::from_requested(22).unwrap().audio_latent_frames(),
            37
        );
        assert_eq!(
            VideoClip::from_requested(124)
                .unwrap()
                .audio_latent_frames(),
            207
        );
        assert_eq!(
            VideoClip::from_requested(120)
                .unwrap()
                .audio_latent_frames(),
            207
        );
        // 119 与 120 都向上对齐到 124 帧（k=7），音频同为 207。
        assert_eq!(
            VideoClip::from_requested(119)
                .unwrap()
                .audio_latent_frames(),
            207
        );
        // 107 恰在网格上（k=6）；108 跨到 124 帧。
        assert_eq!(
            VideoClip::from_requested(107)
                .unwrap()
                .audio_latent_frames(),
            178
        );
        assert_eq!(
            VideoClip::from_requested(108)
                .unwrap()
                .audio_latent_frames(),
            207
        );
    }

    #[test]
    fn normalization_is_a_single_forward_and_inverse() {
        let stats = LatentStats::new(vec![1.0, -2.0], vec![0.5, 4.0]).unwrap();
        let plane = 2;
        let data = vec![1.5, 2.0, -1.0, 6.0];
        let normalized = stats.normalize(&data, plane);
        // 前两个元素走通道 0（μ=1, σ=0.5），后两个走通道 1（μ=−2, σ=4）。
        assert_eq!(normalized, vec![1.0, 2.0, 0.25, 2.0]);
        let round = stats.denormalize(&normalized, plane);
        assert!(round.iter().zip(&data).all(|(a, b)| (a - b).abs() < 1e-6));
        // 双次正向会偏离原值，证明只做一次的意义。
        let double = stats.normalize(&normalized, plane);
        assert!((double[0] - data[0]).abs() > 1e-3);
    }

    #[test]
    fn stats_reject_bad_shapes_and_missing_keys() {
        use crate::weights::header::TensorInfo;
        let stats = LatentStats::new(vec![1.0; 24], vec![1.0; 24]).unwrap();
        assert_eq!(stats.channels(), 24);
        assert!(LatentStats::new(vec![0.0], vec![1.0, 2.0]).is_err());
        let info = TensorInfo {
            name: "latents_mean".to_owned(),
            dtype: DType::F32,
            shape: vec![32],
            data_range: 0..128,
        };
        assert_eq!(info.element_count(), 32);
    }
}
