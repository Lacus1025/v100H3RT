//! 音频 VAE 主机参考。
//!
//! 解码（#12 BigVGAN 风格，32 kHz 双声道）：latent [32, 2, F] 反归一化
//! 一次 → dec_in_proj [2048, 32, 1] → conv_pre [1024, 2048, 7] → 7 段
//! 转置卷积 [(5,9),(5,9),(2,4)×5]（padding = (k−r)/2，
//! out[t] = bias + Σ_{tap ≡ (t+p) mod r} x[(t+p−tap)/r]·w，长
//! (L−1)r + k − 2p）+ 每段 3 个 AMP 块（kernel [3,7,11]、dilation
//! [1,3,5]；每块 = 3 个 unit 链式残差，unit = SnakeBeta → dilated
//! conv → SnakeBeta → pointwise conv，running = unit 输出 + 前置；
//! 三块同以段输入为源，输出逐样本平均）+ 段尾 SnakeBeta →
//! conv_post [1, 8, 7]（无 bias）→ clamp [−1, 1]。每声道独立解码。
//! SnakeBeta：out[t] = Σ_{tap<12} down[tap]·(v + sin²(αv)·1/β)，
//! v = upsampled(2t+tap−5)，upsampled(q) = 2·Σ_{tap ≡ (q+15) mod 2}
//! up[tap]·replicate((q+15−tap)/2−5)，越界夹首末；α = exp(raw)，
//! 1/β = 1/(exp(raw) + 1e-9)。支持范围 out[t] ← in[t−5, t+5]，
//! AMP 块 out[t] ← in[t−74, t+74]（数值验证）。
//! 公式出处：mmh3 `crates/mmh3-cuda/src/audio_vae.rs`、
//! `kernels/audio_vae.cu`（MIT）。
//!
//! 编码（DAC + 注意力头）：block.0 [64, 1, 7] + 5 个块（每块 3 个残差
//! unit，dilation [1,3,9]、kernel 7、snake 激活，尾部 stride 卷积
//! kernel = 2×stride、pad = ⌈stride/2⌉、零 padding），stride
//! [2,4,4,5,5]（总 800×：32 kHz → 40 latent 帧/秒）→ snake →
//! block.7 [2048, 2048, 3] → 头：LN → 8 头 causal 注意力（head_dim
//! 256，scale 1/√256）→ 逐 latent 通道跨头均值池化（每通道 256/32 = 8
//! 维）→ attn.proj + proj(LN(特征)) → LN → GeGLU MLP（GELU-tanh）→
//! mean_proj [32, 32, 1] → 归一化一次。`logs_proj` 在 schema 登记但
//! mean 路径不用（缺口见报告）。编码器 snake：
//! x + sin²(αx)/(α + 1e-9)，raw α 同时作 α 与 β。
//! 出处：mmh3 `crates/mmh3-cuda/src/audio_encoder.rs`、
//! `kernels/audio_encoder.cu`。
//!
//! 约束：
//! - 权重源 F32（经 decode_tensor 统一解码为 f32），非有限/上溢拒绝；
//! - 分段解码保留卷积边界上下文（[`AudioDecoder::required_context`] 反推），
//!   按全局样本索引拼接，头尾用首/末 latent 帧补齐上下文；上下文充分时
//!   与同一扩展 latent 的完整解码逐样本位精确一致（内部自校验，
//!   不一致报 `Kind::Other`）；
//! - 归约保留 FP32（编码器 LayerNorm 的均值/方差为逐行 f64 归约，
//!   属主机侧数值处理）；输出 [−1, 1] 双声道，32 kHz。

use crate::error::{Error, Result};
use crate::weights::header::Index;
use crate::weights::load::{decode_tensor, f16_to_f32_bits};

use super::latent::{LatentStats, SAMPLE_RATE};

use crate::pipeline::execute::{AudioDecoding, AudioEncoding};

/// 抗混叠重采样滤波器 tap 数。
const RESAMPLE_TAPS: usize = 12;
/// 上采样滤波器前置 padding（12/2 − 1 = 5）。
const UPSAMPLE_PAD: usize = RESAMPLE_TAPS / 2 - 1;
/// 上采样裁剪（2·5 + (12−2)/2 = 15）。
const UPSAMPLE_CROP: usize = UPSAMPLE_PAD * 2 + (RESAMPLE_TAPS - 2) / 2;
/// 低通下采样左 padding（5）。
const DOWNSAMPLE_PAD_LEFT: usize = RESAMPLE_TAPS / 2 - 1;
/// SnakeBeta 的 β 数值保护。
const SNAKE_EPSILON: f32 = 1e-9;
/// 每个 AMP 块（3 unit 链式残差）对段输入的支持半径（样本）。
const RESBLOCK_SUPPORT: isize = 74;
/// SnakeBeta 对输入的支持半径（样本）：out[t] ← in[t−5, t+5]。
const SNAKE_SUPPORT: isize = 5;
/// 编码器残差 unit 的 dilation（h3）。
const ENCODER_DILATIONS: [usize; 3] = [1, 3, 9];
/// GELU 的 tanh 近似常数。
const GELU_TANH_A: f32 = 0.7978845608028654;
const GELU_TANH_B: f32 = 0.044715;

/// 解码器结构配置。h3 为 #12 catalog schema 的真实结构；tiny 为测试合成结构。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioDecoderConfig {
    /// latent 通道数（32 / tiny 4）。
    pub latent_channels: usize,
    /// dec_in_proj 输出特征数（2048 / tiny 8）。
    pub latent_features: usize,
    /// conv_pre 输出通道数（1024 / tiny 8）。
    pub initial_channels: usize,
    /// 转置卷积段 [(倍率, kernel)]，7 段（tiny 3 段）。
    pub upsamples: Vec<(usize, usize)>,
    /// 每段 AMP 块的 3 个 kernel（[3, 7, 11]）。
    pub resblock_kernels: [usize; 3],
    /// 每段 AMP 块的 3 个 dilation（[1, 3, 5]）。
    pub resblock_dilations: [usize; 3],
    /// conv_pre kernel（7 / tiny 3）。
    pub pre_kernel: usize,
    /// conv_post kernel（7 / tiny 3）。
    pub post_kernel: usize,
}

impl AudioDecoderConfig {
    /// #12 真实结构：7 段 [(5,9),(5,9),(2,4)×5]，1024 → 8 通道。
    pub fn h3() -> Self {
        Self {
            latent_channels: 32,
            latent_features: 2048,
            initial_channels: 1024,
            upsamples: vec![(5, 9), (5, 9), (2, 4), (2, 4), (2, 4), (2, 4), (2, 4)],
            resblock_kernels: [3, 7, 11],
            resblock_dilations: [1, 3, 5],
            pre_kernel: 7,
            post_kernel: 7,
        }
    }

    /// 测试合成结构：3 段 (2,4)，8 → 2 通道，kernel 3。
    pub fn tiny() -> Self {
        Self {
            latent_channels: 4,
            latent_features: 8,
            initial_channels: 8,
            upsamples: vec![(2, 4), (2, 4), (2, 4)],
            resblock_kernels: [3, 7, 11],
            resblock_dilations: [1, 3, 5],
            pre_kernel: 3,
            post_kernel: 3,
        }
    }

    /// 每 latent 帧的样本数（倍率连乘，h3 = 800）。
    pub fn samples_per_latent(&self) -> usize {
        self.upsamples.iter().map(|&(rate, _)| rate).product()
    }

    /// 结构自洽检查。
    pub fn check(&self) -> Result<()> {
        if self.upsamples.is_empty() {
            return Err(Error::spec("缺少转置卷积段"));
        }
        let mut channels = self.initial_channels;
        for (index, &(rate, kernel)) in self.upsamples.iter().enumerate() {
            if channels % 2 != 0 || channels == 0 {
                return Err(Error::spec(format!(
                    "段 {index} 前通道 {channels} 不能减半"
                )));
            }
            channels /= 2;
            if rate == 0 || kernel < rate {
                return Err(Error::spec(format!(
                    "段 {index} (倍率 {rate}, kernel {kernel}) 非法"
                )));
            }
        }
        Ok(())
    }
}

/// SnakeBeta 激活（α、1/(β+1e-9) 由 raw 值推得）与上下采样滤波器。
#[derive(Clone, Debug)]
pub struct SnakeBetaWeights {
    /// raw alpha [channels]，α = exp(raw)。
    pub alpha: Vec<f32>,
    /// raw beta [channels]，1/β = 1/(exp(raw) + 1e-9)。
    pub beta: Vec<f32>,
    /// 上采样滤波器 [12]。
    pub upsample_filter: Vec<f32>,
    /// 低通下采样滤波器 [12]。
    pub downsample_filter: Vec<f32>,
}

impl SnakeBetaWeights {
    /// 测试与离线参考直接构造：raw alpha/beta 各 `channels` 个，两个
    /// 滤波器各 `RESAMPLE_TAPS` 个；长度不符或非有限报 `Kind::Shape`。
    pub fn new(
        alpha: Vec<f32>,
        beta: Vec<f32>,
        upsample_filter: Vec<f32>,
        downsample_filter: Vec<f32>,
    ) -> Result<Self> {
        if alpha.is_empty()
            || alpha.len() != beta.len()
            || upsample_filter.len() != RESAMPLE_TAPS
            || downsample_filter.len() != RESAMPLE_TAPS
        {
            return Err(Error::shape(format!(
                "SnakeBeta 参数长度 alpha {} / beta {} / 滤波器 {}×{} 应为 n / n / {}×{}",
                alpha.len(),
                beta.len(),
                upsample_filter.len(),
                downsample_filter.len(),
                RESAMPLE_TAPS,
                RESAMPLE_TAPS
            )));
        }
        for value in alpha
            .iter()
            .chain(beta.iter())
            .chain(upsample_filter.iter())
            .chain(downsample_filter.iter())
        {
            if !value.is_finite() {
                return Err(Error::tensor("snake_beta", "参数含非有限值"));
            }
        }
        Ok(Self {
            alpha,
            beta,
            upsample_filter,
            downsample_filter,
        })
    }
}

/// 一个 AMP 块的权重（kernel 随 config，dilation [1, 3, 5]）。
#[derive(Clone, Debug)]
pub struct ResBlockWeights {
    /// convs1.{0..2}：[c, c, k] 与 bias。
    pub convs1: [(Vec<f32>, Vec<f32>); 3],
    /// convs2.{0..2}：[c, c, k] 与 bias。
    pub convs2: [(Vec<f32>, Vec<f32>); 3],
    /// 6 个 SnakeBeta（每 unit 前后各一）。
    pub activations: [SnakeBetaWeights; 6],
}

/// 解码器权重，全部解码为 f32 行主序。
#[derive(Clone, Debug)]
pub struct AudioDecoderWeights {
    /// dec_in_proj [features, latent, 1]（展平）与 bias。
    pub dec_in_proj: (Vec<f32>, Vec<f32>),
    /// conv_pre [initial, features, k] 与 bias。
    pub conv_pre: (Vec<f32>, Vec<f32>),
    /// 逐段转置卷积 [in, out, k] 与 bias。
    pub ups: Vec<(Vec<f32>, Vec<f32>)>,
    /// 每段 3 个 AMP 块，顺序段 → 块 → unit。
    pub resblocks: Vec<ResBlockWeights>,
    /// 段尾 SnakeBeta。
    pub activation_post: SnakeBetaWeights,
    /// conv_post [1, 末段通道, k]（无 bias）。
    pub conv_post: Vec<f32>,
}

impl AudioDecoderWeights {
    /// 从权重头部按 #12 schema 键装载并逐键校验形状；非有限/上溢拒绝。
    pub fn from_index(index: &Index, config: &AudioDecoderConfig) -> Result<Self> {
        let scalar = |key: &str, count: usize| -> Result<Vec<f32>> {
            Self::tensor(index, key, &[count], count)
        };
        // 真实 #12 checkpoint 的 SnakeBeta 重采样滤波器保存为卷积布局
        // [1, 1, 12]；早期合成夹具使用展平布局 [12]。两者元素顺序一致，
        // 仅接受这两种形状，其余仍按键名和实际形状拒绝。
        let filter = |key: &str| -> Result<Vec<f32>> {
            let info = index.get(key).ok_or_else(|| {
                Error::missing_key(key).with_path(index.path().display().to_string())
            })?;
            let shape = info.shape.clone();
            if shape != [RESAMPLE_TAPS] && shape != [1, 1, RESAMPLE_TAPS] {
                return Err(Error::shape(format!(
                    "{key} 形状 {shape:?} 应为 [{RESAMPLE_TAPS}] 或 [1, 1, {RESAMPLE_TAPS}]"
                ))
                .with_key(key)
                .with_shape(shape));
            }
            Self::tensor(index, key, &shape, RESAMPLE_TAPS)
        };
        let snake = |prefix: &str, channels: usize| -> Result<SnakeBetaWeights> {
            Ok(SnakeBetaWeights {
                alpha: scalar(&format!("{prefix}.act.alpha"), channels)?,
                beta: scalar(&format!("{prefix}.act.beta"), channels)?,
                upsample_filter: filter(&format!("{prefix}.upsample.filter"))?,
                downsample_filter: filter(&format!("{prefix}.downsample.lowpass.filter"))?,
            })
        };
        let mut channels = config.initial_channels;
        let mut ups = Vec::with_capacity(config.upsamples.len());
        let mut resblocks = Vec::with_capacity(config.upsamples.len() * 3);
        for (stage, &(_rate, kernel)) in config.upsamples.iter().enumerate() {
            let input = channels;
            channels /= 2;
            let up = format!("decoder.ups.{stage}.0");
            ups.push((
                Self::tensor(
                    index,
                    &format!("{up}.weight"),
                    &[input, channels, kernel],
                    input * channels * kernel,
                )?,
                scalar(&format!("{up}.bias"), channels)?,
            ));
            for block in 0..3usize {
                let prefix = format!("decoder.resblocks.{}", stage * 3 + block);
                let convs =
                    |name: &str, unit: usize, channels: usize| -> Result<(Vec<f32>, Vec<f32>)> {
                        Ok((
                            Self::tensor(
                                index,
                                &format!("{prefix}.{name}.{unit}.weight"),
                                &[channels, channels, config.resblock_kernels[block]],
                                channels * channels * config.resblock_kernels[block],
                            )?,
                            scalar(&format!("{prefix}.{name}.{unit}.bias"), channels)?,
                        ))
                    };
                let mut convs1 = Vec::new();
                let mut convs2 = Vec::new();
                for unit in 0..3 {
                    convs1.push(convs("convs1", unit, channels)?);
                    convs2.push(convs("convs2", unit, channels)?);
                }
                let mut activations = Vec::new();
                for unit in 0..6usize {
                    activations.push(snake(&format!("{prefix}.activations.{unit}"), channels)?);
                }
                resblocks.push(ResBlockWeights {
                    convs1: convs1.try_into().unwrap(),
                    convs2: convs2.try_into().unwrap(),
                    activations: activations.try_into().unwrap(),
                });
            }
        }
        Ok(Self {
            dec_in_proj: (
                Self::tensor(
                    index,
                    "dec_in_proj.weight",
                    &[config.latent_features, config.latent_channels, 1],
                    config.latent_features * config.latent_channels,
                )?,
                scalar("dec_in_proj.bias", config.latent_features)?,
            ),
            conv_pre: (
                Self::tensor(
                    index,
                    "decoder.conv_pre.weight",
                    &[
                        config.initial_channels,
                        config.latent_features,
                        config.pre_kernel,
                    ],
                    config.initial_channels * config.latent_features * config.pre_kernel,
                )?,
                scalar("decoder.conv_pre.bias", config.initial_channels)?,
            ),
            ups,
            resblocks,
            activation_post: snake("decoder.activation_post", channels)?,
            conv_post: Self::tensor(
                index,
                "decoder.conv_post.weight",
                &[1, channels, config.post_kernel],
                channels * config.post_kernel,
            )?,
        })
    }

    /// 测试合成入口。
    pub fn from_parts(
        dec_in_proj: (Vec<f32>, Vec<f32>),
        conv_pre: (Vec<f32>, Vec<f32>),
        ups: Vec<(Vec<f32>, Vec<f32>)>,
        resblocks: Vec<ResBlockWeights>,
        activation_post: SnakeBetaWeights,
        conv_post: Vec<f32>,
    ) -> Self {
        Self {
            dec_in_proj,
            conv_pre,
            ups,
            resblocks,
            activation_post,
            conv_post,
        }
    }

    /// 读一个张量并展平为 count 个 f32；缺键、形状不符、非有限/上溢分别报错。
    fn tensor(index: &Index, key: &str, shape: &[usize], _count: usize) -> Result<Vec<f32>> {
        let info = index
            .get(key)
            .ok_or_else(|| Error::missing_key(key).with_path(index.path().display().to_string()))?;
        if info.shape != shape {
            return Err(
                Error::shape(format!("{key} 形状 {:?} 应为 {shape:?}", info.shape))
                    .with_key(key)
                    .with_shape(info.shape.clone()),
            );
        }
        let tensor = decode_tensor(index, info)?;
        if tensor.non_finite + tensor.overflow > 0 {
            return Err(Error::tensor(
                key,
                format!(
                    "含 {} 个非有限或上溢值",
                    tensor.non_finite + tensor.overflow
                ),
            ));
        }
        Ok(tensor
            .data
            .iter()
            .map(|&bits| f32::from_bits(f16_to_f32_bits(bits)))
            .collect())
    }
}

/// 音频波形：[2, samples] f32 [−1, 1]，32 kHz 双声道（左、右）。
#[derive(Clone, Debug, PartialEq)]
pub struct AudioWaveform {
    data: Vec<f32>,
    samples: usize,
}

impl AudioWaveform {
    /// 由通道优先波形 [2, samples] 构造（GPU 解码路径复用）。
    pub fn new(data: Vec<f32>, samples: usize) -> Self {
        Self { data, samples }
    }

    /// 形状 [2, samples]。
    pub fn shape(&self) -> [usize; 2] {
        [2, self.samples]
    }

    /// 单声道切片（0 = 左，1 = 右）。
    pub fn channel(&self, side: usize) -> &[f32] {
        &self.data[side * self.samples..(side + 1) * self.samples]
    }

    /// 峰值 max |x|（增益/溢出诊断）。
    pub fn peak(&self) -> f32 {
        self.data.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
    }

    /// 非有限值计数（应为 0；解码前检查用）。
    pub fn non_finite_count(&self) -> usize {
        self.data.iter().filter(|v| !v.is_finite()).count()
    }

    /// 时长（秒）= 样本数 / 32000。
    pub fn duration_secs(&self) -> f64 {
        self.samples as f64 / SAMPLE_RATE as f64
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }
}

/// 音频解码器：结构 + 权重 + latent 统计。
#[derive(Clone, Debug)]
pub struct AudioDecoder {
    config: AudioDecoderConfig,
    weights: AudioDecoderWeights,
    stats: LatentStats,
}

impl AudioDecoder {
    /// 在指定逻辑卡上创建独立解码会话；仅借用主机权重，上传失败直接返回设备错误。
    #[cfg(feature = "sm70")]
    pub(crate) fn upload(
        &self,
        device: i32,
    ) -> Result<crate::vae::gpu::audio_decode::AudioDecoderGpu> {
        crate::vae::gpu::audio_decode::AudioDecoderGpu::new(
            device,
            &self.weights,
            self.config.clone(),
            &self.stats,
        )
    }

    /// 组合解码器。
    pub fn new(
        config: AudioDecoderConfig,
        weights: AudioDecoderWeights,
        stats: LatentStats,
    ) -> Result<Self> {
        config.check()?;
        Ok(Self {
            config,
            weights,
            stats,
        })
    }

    /// 完整解码已归一化 latent [C, 2, F] → [2, F·R] f32 [−1, 1]（R =
    /// samples_per_latent）。每声道独立解码，归一化在入口做一次。
    pub fn decode(&self, latent: &[f32], shape: [usize; 3]) -> Result<AudioWaveform> {
        let [channels, sides, frames] = self.check_latent(latent, shape)?;
        if sides != 2 {
            return Err(
                Error::shape(format!("音频 latent 须为双声道 [C, 2, F]，实为 {shape:?}"))
                    .with_shape(shape.to_vec()),
            );
        }
        // [C, 2, F] 通道优先：每通道 plane = 2·F 个元素（左右帧交错）。
        let plane = 2 * frames;
        let denorm = self.stats.denormalize(latent, plane);
        let rate = self.config.samples_per_latent();
        let mut out = vec![0.0f32; 2 * frames * rate];
        for side in 0..2 {
            // 逐声道转置为 [F, C] 时间优先（出处：mmh3 decode 的 rows 构造）。
            let mut rows = vec![0.0f32; frames * channels];
            for channel in 0..channels {
                for frame in 0..frames {
                    rows[frame * channels + channel] =
                        denorm[(channel * 2 + side) * frames + frame];
                }
            }
            let samples = self.decode_side(&rows, frames);
            out[side * frames * rate..(side + 1) * frames * rate].copy_from_slice(&samples);
        }
        Ok(AudioWaveform::new(out, frames * rate))
    }

    /// 反推卷积边界上下文：产生整段输出时 latent 须额外提供的前置 /
    /// 后置 latent 帧数（与总帧数无关，取首、末帧窗口反推的最坏值）。
    ///
    /// 从输出向 latent 逐级反推：conv 支持 ±(k−1)/2、SnakeBeta
    /// out[t] ← in[t−5, t+5]、每段 AMP 块 out[t] ← in[t−74, t+74]
    /// （3 unit 链式残差，支持 12+22+40，数值验证）、
    /// 转置 out[A, B) ← in[⌈(A+p−k+1)/r⌉, ⌊(B−1+p)/r⌋+1)。
    ///
    /// 固定值：h3 = (25, 25) 帧、tiny = (68, 68) 帧。
    pub fn required_context(&self) -> (usize, usize) {
        let rate = self.config.samples_per_latent();
        let reverse_window = |out_a: isize, out_b: isize| {
            let (mut a, mut b) = (out_a, out_b);
            let pad = ((self.config.post_kernel - 1) / 2) as isize;
            a -= pad;
            b += pad;
            a -= SNAKE_SUPPORT;
            b += SNAKE_SUPPORT;
            for &(stage_rate, kernel) in self.config.upsamples.iter().rev() {
                a -= RESBLOCK_SUPPORT;
                b += RESBLOCK_SUPPORT;
                let pad = ((kernel - stage_rate) / 2) as isize;
                let in_a = ceil_div(a + pad - kernel as isize + 1, stage_rate as isize);
                let in_b = floor_div(b - 1 + pad, stage_rate as isize) + 1;
                (a, b) = (in_a, in_b);
            }
            let pad = ((self.config.pre_kernel - 1) / 2) as isize;
            a -= pad;
            b += pad;
            (a, b)
        };
        // 首帧窗口 [0, rate) 决定前置（名义输入 [0, 1)）；末帧窗口
        // [rate, 2·rate) 名义输入终点为 2，相对其超出的帧数即后置
        // （上下文与总长无关）。
        let (front, _) = reverse_window(0, rate as isize);
        let (_, back) = reverse_window(rate as isize, 2 * rate as isize);
        (front.min(0).unsigned_abs(), (back - 2).max(0) as usize)
    }

    /// 分段解码：每段独立跑整条管线（带卷积边界上下文），按全局样本
    /// 索引拼接，避免尾块错位。头尾上下文用首/末 latent 帧补齐
    ///
    /// `latent` 为已归一化 [C, 2, F]；`segment_frames` 为段长（latent
    /// 帧，须为正）。内部对"同一扩展 latent 完整解码后截取"做逐样本
    /// 位精确自校验，不一致报 `Kind::Other`（禁止静默错位）。
    /// 输出 [2, F·R] f32 [−1, 1]，R = samples_per_latent。
    pub fn decode_segmented(
        &self,
        latent: &[f32],
        shape: [usize; 3],
        segment_frames: usize,
    ) -> Result<AudioWaveform> {
        let [channels, _, frames] = self.check_latent(latent, shape)?;
        if segment_frames == 0 {
            return Err(Error::shape("段长须为正"));
        }
        let (front, back) = self.required_context();
        let rate = self.config.samples_per_latent();
        // 扩展 latent：头补首帧 front、尾补末帧 back。
        let total = frames + front + back;
        let mut extended = vec![0.0f32; channels * 2 * total];
        for side in 0..2 {
            for channel in 0..channels {
                for frame in 0..total {
                    let source = if frame < front {
                        0
                    } else if frame >= front + frames {
                        frames - 1
                    } else {
                        frame - front
                    };
                    extended[(channel * 2 + side) * total + frame] =
                        latent[(channel * 2 + side) * frames + source];
                }
            }
        }
        // 参照：扩展 latent 完整解码、截到真实区间（左右各一份）。
        let full = self.decode(&extended, [channels, 2, total])?;
        let reference_start = front * rate;
        let reference = &full.as_slice()[reference_start..reference_start + frames * rate];
        let reference_right = &full.as_slice()
            [total * rate + reference_start..total * rate + reference_start + frames * rate];
        // 分段独立解码 + 全局样本索引拼接。
        let mut stitched = vec![0.0f32; 2 * frames * rate];
        let mut start = 0usize;
        while start < frames {
            let end = (start + segment_frames).min(frames);
            // 段切片取扩展坐标 [start, front+end+back)：真实区 [front+s, front+e)
            // 相对切片头恰偏移 front 帧，所需输入全部落在切片内（无边界补齐），
            // 故与完整解码逐样本位精确一致。
            let dec_start = start;
            let dec_end = (front + end + back).min(total);
            let segment = self.decode(
                &slice_extended(&extended, channels, dec_start, dec_end),
                [channels, 2, dec_end - dec_start],
            )?;
            let from = front * rate;
            let to = front * rate + (end - start) * rate;
            for side in 0..2 {
                stitched[side * frames * rate + start * rate..side * frames * rate + end * rate]
                    .copy_from_slice(&segment.channel(side)[from..to]);
            }
            start = end;
        }
        // 双声道逐样本位精确自校验。
        let left_ok = stitched[..frames * rate].iter().eq(reference);
        let right_ok = stitched[frames * rate..].iter().eq(reference_right);
        if !left_ok || !right_ok {
            return Err(Error::other(
                "分段解码与完整解码不一致（上下文不足或实现错误）",
            ));
        }
        Ok(AudioWaveform::new(stitched, frames * rate))
    }

    fn check_latent(&self, latent: &[f32], shape: [usize; 3]) -> Result<[usize; 3]> {
        let [channels, sides, frames] = shape;
        if channels != self.config.latent_channels || frames == 0 {
            return Err(Error::shape(format!(
                "latent 形状 {shape:?} 与解码器（{c} 通道）不符或为空",
                c = self.config.latent_channels
            ))
            .with_shape(shape.to_vec()));
        }
        if latent.len() != channels * sides * frames {
            return Err(Error::shape(format!(
                "latent 数据 {} 值 ≠ 形状 {} 元素",
                latent.len(),
                shape.iter().product::<usize>()
            ))
            .with_shape(shape.to_vec()));
        }
        Ok(shape)
    }

    /// 单声道解码：rows [frames, latent_channels]（已反归一化）→
    /// [frames·R] f32 [−1, 1]。
    fn decode_side(&self, rows: &[f32], frames: usize) -> Vec<f32> {
        let config = &self.config;
        let weights = &self.weights;
        let mut cout = config.latent_features;
        let mut length = frames;
        let mut signal = linear(rows, &weights.dec_in_proj.0, &weights.dec_in_proj.1);
        signal = conv1d(
            &signal,
            length,
            cout,
            &weights.conv_pre.0,
            Some(&weights.conv_pre.1),
            1,
            1,
            (config.pre_kernel - 1) / 2,
        );
        cout = config.initial_channels;
        for (stage, &(rate, kernel)) in config.upsamples.iter().enumerate() {
            let (input, output) = (cout, cout / 2);
            signal = transpose_conv(
                &signal,
                length,
                input,
                &weights.ups[stage].0,
                &weights.ups[stage].1,
                rate,
                (kernel - rate) / 2,
            );
            length *= rate;
            cout = output;
            signal = self.amp_blocks(stage, &signal, length, cout);
        }
        signal = snake_beta(&signal, length, cout, &weights.activation_post);
        signal = conv1d(
            &signal,
            length,
            cout,
            &weights.conv_post,
            None,
            1,
            1,
            (config.post_kernel - 1) / 2,
        );
        // conv_post 输出 1 通道，clamp [−1, 1]。
        signal.iter().map(|v| v.clamp(-1.0, 1.0)).collect()
    }

    /// 一段的 3 个 AMP 块：每块以段输入为源做 3 unit 链式残差
    /// （unit：SnakeBeta → dilated conv → SnakeBeta → pointwise conv，
    /// running = unit 输出 + 前置；unit 0 的前置为段输入），三块输出
    /// 逐样本平均（出处：mmh3 amp_blocks）。
    fn amp_blocks(&self, stage: usize, signal: &[f32], length: usize, channels: usize) -> Vec<f32> {
        let count = length * channels;
        let mut sum = vec![0.0f32; count];
        for (block_index, block) in self.weights.resblocks[stage * 3..stage * 3 + 3]
            .iter()
            .enumerate()
        {
            // 块内全部 unit 共用该块 kernel（出处：mmh3 RESBLOCK_KERNELS
            // 按块索引），dilation 按 unit。
            let kernel = self.config.resblock_kernels[block_index];
            let mut running = signal.to_vec();
            for (unit, &dilation) in self.config.resblock_dilations.iter().enumerate() {
                // unit 0 的前置为段输入；其余为当前 running（先快照，
                // 避免与 iter_mut 的可变借用冲突）。
                let source: Vec<f32> = if unit == 0 {
                    signal.to_vec()
                } else {
                    running.clone()
                };
                let activated = snake_beta(&source, length, channels, &block.activations[2 * unit]);
                let dilated = conv1d(
                    &activated,
                    length,
                    channels,
                    &block.convs1[unit].0,
                    Some(&block.convs1[unit].1),
                    dilation,
                    1,
                    dilation * (kernel - 1) / 2,
                );
                let activated2 =
                    snake_beta(&dilated, length, channels, &block.activations[2 * unit + 1]);
                let pointwise = conv1d(
                    &activated2,
                    length,
                    channels,
                    &block.convs2[unit].0,
                    Some(&block.convs2[unit].1),
                    1,
                    1,
                    (kernel - 1) / 2,
                );
                for (value, (delta, source)) in
                    running.iter_mut().zip(pointwise.iter().zip(source.iter()))
                {
                    *value = delta + source;
                }
            }
            for (value, delta) in sum.iter_mut().zip(&running) {
                *value += delta;
            }
        }
        for value in &mut sum {
            *value /= 3.0;
        }
        sum
    }
}

/// 扩展 latent 的帧区间 [start, end) 切片（[C, 2, F] 布局）。
fn slice_extended(extended: &[f32], channels: usize, start: usize, end: usize) -> Vec<f32> {
    let total = extended.len() / (channels * 2);
    let count = end - start;
    let mut out = vec![0.0f32; channels * 2 * count];
    for side in 0..2 {
        for channel in 0..channels {
            let row =
                &extended[(channel * 2 + side) * total + start..(channel * 2 + side) * total + end];
            out[(channel * 2 + side) * count..(channel * 2 + side) * count + count]
                .copy_from_slice(row);
        }
    }
    out
}

/// 整除向下取整（isize，负数语义正确）。
fn floor_div(a: isize, b: isize) -> isize {
    let q = a / b;
    if a % b != 0 && (a < 0) != (b < 0) {
        q - 1
    } else {
        q
    }
}

/// 整除向上取整（isize，b > 0）。
fn ceil_div(a: isize, b: isize) -> isize {
    let q = a / b;
    if a % b != 0 && (a > 0) == (b > 0) {
        q + 1
    } else {
        q
    }
}

/// 线性层：weight [out, in] 行主序，bias [out]。
fn linear(x: &[f32], weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let in_dim = weight.len() / bias.len();
    let rows = x.len() / in_dim;
    let mut out = vec![0.0f32; rows * bias.len()];
    for r in 0..rows {
        let row = &x[r * in_dim..(r + 1) * in_dim];
        for (o, or_) in out[r * bias.len()..(r + 1) * bias.len()]
            .iter_mut()
            .enumerate()
        {
            let wr = &weight[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias[o];
            for (a, w) in row.iter().zip(wr) {
                acc += a * w;
            }
            *or_ = acc;
        }
    }
    out
}

/// 1D 卷积（零 padding）：x [L, Cin] 时间优先；weight [Cout, Cin, k]
/// 行主序；输出 [L', Cout]，$L' = (L + 2p - d(k-1) - 1)/s + 1$
/// （$s$ = stride，$d$ = dilation，$p$ = padding，整除向下取整）。
/// bias 为 None 时 weight 为 [1, Cin, k]（conv_post 无 bias）。
fn conv1d(
    x: &[f32],
    length: usize,
    cin: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    dilation: usize,
    stride: usize,
    padding: usize,
) -> Vec<f32> {
    let (cout, kernel) = match bias {
        Some(bias) => {
            let cout = bias.len();
            let kernel = weight.len() / (cout * cin);
            (cout, kernel)
        }
        None => (1, weight.len() / cin),
    };
    let out_length = (length + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1;
    let mut out = vec![0.0f32; out_length * cout];
    for t in 0..out_length {
        for oc in 0..cout {
            let mut acc = bias.map_or(0.0, |bias| bias[oc]);
            for j in 0..kernel {
                let source = t as isize * stride as isize + j as isize * dilation as isize
                    - padding as isize;
                if source < 0 || source >= length as isize {
                    continue;
                }
                let source = source as usize;
                for ci in 0..cin {
                    acc += x[source * cin + ci] * weight[(oc * cin + ci) * kernel + j];
                }
            }
            out[t * cout + oc] = acc;
        }
    }
    out
}

/// 转置卷积（出处：mmh3 conv_transpose_gather_kernel）：
/// x [L, Cin]；weight [Cin, Cout, k] 行主序；
/// out[t, c] = bias[c] + Σ_ci Σ_{tap ≡ (t+p) mod r, i=(t+p−tap)/r ∈ [0,L)}
/// x[i, ci]·w[(ci·Cout + c)·k + tap]，输出长 $(L-1)r + k - 2p$。
fn transpose_conv(
    x: &[f32],
    length: usize,
    cin: usize,
    weight: &[f32],
    bias: &[f32],
    rate: usize,
    padding: usize,
) -> Vec<f32> {
    let cout = bias.len();
    let kernel = weight.len() / (cin * cout);
    let out_length = (length - 1) * rate + kernel - 2 * padding;
    let mut out = vec![0.0f32; out_length * cout];
    for t in 0..out_length {
        for c in 0..cout {
            let mut acc = bias[c];
            let start_tap = (t + padding) % rate;
            let mut tap = start_tap;
            while tap < kernel {
                if tap <= t + padding {
                    let shifted = t + padding - tap;
                    let source = shifted / rate;
                    if source < length {
                        for ci in 0..cin {
                            acc += x[source * cin + ci] * weight[(ci * cout + c) * kernel + tap];
                        }
                    }
                }
                tap += rate;
            }
            out[t * cout + c] = acc;
        }
    }
    out
}

/// SnakeBeta 激活（出处：mmh3 snake_beta_kernel）：先 2× 上采样
/// （12-tap 滤波器、replicate padding、×2 增益、裁剪 15），逐样本
/// $v \mapsto v + \sin^2(\alpha_c v)\cdot\beta_c^{-1}$，再 2× 低通
/// 下采样（12-tap、replicate padding）。支持 out[t] ← in[t−5, t+5]。
fn snake_beta(signal: &[f32], length: usize, channels: usize, w: &SnakeBetaWeights) -> Vec<f32> {
    let mut out = vec![0.0f32; length * channels];
    for channel in 0..channels {
        // 上采样读取当前声道（出处：mmh3 upsampled 的 signal[source·C + channel]）。
        let upsampled = |position: usize| -> f32 {
            let shifted = position + UPSAMPLE_CROP;
            let mut sum = 0.0f32;
            let mut tap = shifted % 2;
            while tap < RESAMPLE_TAPS {
                let source = ((shifted - tap) / 2)
                    .saturating_sub(UPSAMPLE_PAD)
                    .min(length - 1);
                sum += w.upsample_filter[tap] * signal[source * channels + channel];
                tap += 2;
            }
            2.0 * sum
        };
        let alpha = w.alpha[channel].exp();
        let inv_beta = 1.0 / (w.beta[channel].exp() + SNAKE_EPSILON);
        for t in 0..length {
            let mut sum = 0.0f32;
            for tap in 0..RESAMPLE_TAPS {
                let position = (2 * t + tap)
                    .saturating_sub(DOWNSAMPLE_PAD_LEFT)
                    .min(2 * length - 1);
                let value = upsampled(position);
                let sine = (alpha * value).sin();
                sum += w.downsample_filter[tap] * (value + sine * sine * inv_beta);
            }
            out[t * channels + channel] = sum;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 编码器
// ---------------------------------------------------------------------------

/// 编码器结构配置。h3 为 #12 catalog schema 的真实结构（block.0 →
/// 5 个块 → block.6 snake → block.7 → pre_block 头）；tiny 为测试
/// 合成结构。
#[derive(Clone, Debug, PartialEq)]
pub struct AudioEncoderConfig {
    /// block.0 输出通道数（64 / tiny 4）。
    pub in_features: usize,
    /// 逐块下采样倍率（h3 [2,4,4,5,5]，连乘 = 800）。
    pub strides: Vec<usize>,
    /// block.{n+2} 输出 = pre_block 特征数（2048 / tiny 16）。
    pub head_features: usize,
    /// 头内 causal 注意力头数（8 / tiny 2）。
    pub heads: usize,
    /// latent 通道数（32 / tiny 2）。
    pub latent_channels: usize,
    /// GeGLU 隐层 = ratio × latent（2）。
    pub mlp_ratio: usize,
    /// 残差 unit 的 dilated conv kernel（7 / tiny 3）。
    pub residual_kernel: usize,
    /// block.0 与 pre_block 之外的 kernel。
    pub input_kernel: usize,
    /// block.{n+2} kernel（3）。
    pub post_kernel: usize,
    /// 头内 LayerNorm ε（1e-5，出处：mmh3 audio_encoder NORM_EPSILON）。
    pub norm_epsilon: f32,
}

impl AudioEncoderConfig {
    /// #12 真实结构：stride 连乘 800（32 kHz → 40 latent 帧/秒）。
    pub fn h3() -> Self {
        Self {
            in_features: 64,
            strides: vec![2, 4, 4, 5, 5],
            head_features: 2048,
            heads: 8,
            latent_channels: 32,
            mlp_ratio: 2,
            residual_kernel: 7,
            input_kernel: 7,
            post_kernel: 3,
            norm_epsilon: 1e-5,
        }
    }

    /// 测试合成结构：stride [2, 4]（率 8），4 → 16 特征，2 头 × 8。
    pub fn tiny() -> Self {
        Self {
            in_features: 4,
            strides: vec![2, 4],
            head_features: 16,
            heads: 2,
            latent_channels: 2,
            mlp_ratio: 2,
            residual_kernel: 3,
            input_kernel: 3,
            post_kernel: 3,
            norm_epsilon: 1e-5,
        }
    }

    /// 块数（= stride 个数）。
    pub fn blocks(&self) -> usize {
        self.strides.len()
    }

    /// 总下采样率（每 latent 帧的样本数，h3 = 800）。
    pub fn rate(&self) -> usize {
        self.strides.iter().product()
    }

    /// 第 `stage` 个卷积级之后的特征数：stage 0 = in_features，
    /// stage i = in_features × 2^i，stage = blocks 时 = head_features。
    pub fn features(&self, stage: usize) -> usize {
        self.in_features << stage
    }

    /// 每头维度 = head_features / heads。
    pub fn head_dim(&self) -> usize {
        self.head_features / self.heads
    }

    /// 结构自洽检查；不自洽报 `Kind::Spec`。
    pub fn check(&self) -> Result<()> {
        if self.blocks() == 0 || self.strides.iter().any(|&s| s == 0) {
            return Err(Error::spec("stride 须为正且非空"));
        }
        if self.features(self.blocks()) != self.head_features {
            return Err(Error::spec(format!(
                "通道链 {}×2^{} ≠ head_features {}",
                self.in_features,
                self.blocks(),
                self.head_features
            )));
        }
        if self.head_features % self.heads != 0 || self.head_dim() < 2 {
            return Err(Error::spec("特征数须被头数整除且头维 ≥ 2"));
        }
        if self.latent_channels == 0 || self.head_dim() / self.latent_channels == 0 {
            return Err(Error::spec("每 latent 通道须分到至少 1 维"));
        }
        Ok(())
    }
}

/// 一个残差 unit 的权重：snake → dilated conv → snake → pointwise conv。
#[derive(Clone, Debug)]
pub struct EncoderUnitWeights {
    /// block.0 snake raw alpha [1, c, 1]（展平 [c]）。
    pub pre_snake: Vec<f32>,
    /// dilated conv [c, c, k] 与 bias。
    pub dilated: (Vec<f32>, Vec<f32>),
    /// block.2 snake raw alpha。
    pub post_snake: Vec<f32>,
    /// pointwise conv [c, c, 1] 与 bias。
    pub pointwise: (Vec<f32>, Vec<f32>),
}

/// 一个块的权重：3 个 unit + 尾 snake + stride 卷积。
#[derive(Clone, Debug)]
pub struct EncoderBlockWeights {
    /// 3 个残差 unit（dilation [1, 3, 9]）。
    pub units: Vec<EncoderUnitWeights>,
    /// block.3 snake raw alpha。
    pub post_snake: Vec<f32>,
    /// block.4 stride 卷积 [c_out, c_in, 2×stride] 与 bias。
    pub downsample: (Vec<f32>, Vec<f32>),
}

/// 后验头的权重（LN、causal 注意力、池化投影、GeGLU MLP）。
#[derive(Clone, Debug)]
pub struct AudioEncoderHeadWeights {
    /// norm1 / norm2 / norm3 LayerNorm 权重与 bias（各 [width]）。
    pub norm1: (Vec<f32>, Vec<f32>),
    pub norm2: (Vec<f32>, Vec<f32>),
    pub norm3: (Vec<f32>, Vec<f32>),
    /// qkv 权重 [3F, F]。
    pub qkv_weight: Vec<f32>,
    /// q / 零 k / v 偏置（各 [F]，按序拼接为 qkv bias）。
    pub q_bias: Vec<f32>,
    pub zero_k_bias: Vec<f32>,
    pub v_bias: Vec<f32>,
    /// 池化后投影 [latent, latent] 与 bias。
    pub attn_proj: (Vec<f32>, Vec<f32>),
    /// 特征直投 [latent, F] 与 bias。
    pub projection: (Vec<f32>, Vec<f32>),
    /// MLP norm LayerNorm 与 bias。
    pub mlp_norm: (Vec<f32>, Vec<f32>),
    /// w0（gate）/ w1（value）[2L, L] 与 bias，w2 [L, 2L] 与 bias。
    pub w0: (Vec<f32>, Vec<f32>),
    pub w1: (Vec<f32>, Vec<f32>),
    pub w2: (Vec<f32>, Vec<f32>),
}

/// 编码器权重，全部解码为 f32 行主序。
#[derive(Clone, Debug)]
pub struct AudioEncoderWeights {
    /// block.0 [in_features, 1, k] 与 bias。
    pub input: (Vec<f32>, Vec<f32>),
    /// 逐块权重。
    pub blocks: Vec<EncoderBlockWeights>,
    /// block.{n+1} snake raw alpha [head_features]。
    pub post_snake: Vec<f32>,
    /// block.{n+2} [F, F, k] 与 bias。
    pub post: (Vec<f32>, Vec<f32>),
    /// 后验头。
    pub head: AudioEncoderHeadWeights,
    /// mean_proj [latent, latent, 1] 与 bias。
    pub mean_proj: (Vec<f32>, Vec<f32>),
}

impl AudioEncoderWeights {
    /// 从权重头部按 #12 schema 键装载并逐键校验形状；非有限/上溢拒绝。
    /// `logs_proj` 登记但 mean 路径不装载（缺口见报告）。
    pub fn from_index(index: &Index, config: &AudioEncoderConfig) -> Result<Self> {
        let scalar = |key: &str, shape: &[usize]| -> Result<Vec<f32>> {
            Self::tensor(index, key, shape, shape.iter().product())
        };
        let pair = |key: &str, shape: &[usize]| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((
                Self::tensor(
                    index,
                    &format!("{key}.weight"),
                    shape,
                    shape.iter().product(),
                )?,
                scalar(&format!("{key}.bias"), &[shape[0]])?,
            ))
        };
        let input = pair(
            "encoder.block.0",
            &[config.in_features, 1, config.input_kernel],
        )?;
        let mut blocks = Vec::with_capacity(config.blocks());
        for (i, &stride) in config.strides.iter().enumerate() {
            let (cin, cout) = (config.features(i), config.features(i + 1));
            let mut units = Vec::with_capacity(3);
            for unit in 0..3usize {
                let prefix = format!("encoder.block.{}.block.{}.block", i + 1, unit);
                units.push(EncoderUnitWeights {
                    pre_snake: scalar(&format!("{prefix}.0.alpha"), &[1, cin, 1])?,
                    dilated: pair(&format!("{prefix}.1"), &[cin, cin, config.residual_kernel])?,
                    post_snake: scalar(&format!("{prefix}.2.alpha"), &[1, cin, 1])?,
                    pointwise: pair(&format!("{prefix}.3"), &[cin, cin, 1])?,
                });
            }
            blocks.push(EncoderBlockWeights {
                post_snake: scalar(
                    &format!("encoder.block.{}.block.3.alpha", i + 1),
                    &[1, cin, 1],
                )?,
                downsample: pair(
                    &format!("encoder.block.{}.block.4", i + 1),
                    &[cout, cin, 2 * stride],
                )?,
                units,
            });
        }
        let n = config.blocks();
        let head = config.head_features;
        let latent = config.latent_channels;
        let hidden = config.mlp_ratio * latent;
        let head_weights = AudioEncoderHeadWeights {
            norm1: pair("pre_block.norm1", &[head])?,
            norm2: pair("pre_block.norm2", &[latent])?,
            norm3: pair("pre_block.norm3", &[head])?,
            qkv_weight: scalar("pre_block.attn.qkv.weight", &[3 * head, head])?,
            q_bias: scalar("pre_block.attn.q_bias", &[head])?,
            zero_k_bias: scalar("pre_block.attn.zero_k_bias", &[head])?,
            v_bias: scalar("pre_block.attn.v_bias", &[head])?,
            attn_proj: pair("pre_block.attn.proj", &[latent, latent])?,
            projection: pair("pre_block.proj", &[latent, head])?,
            mlp_norm: pair("pre_block.mlp.norm", &[latent])?,
            w0: pair("pre_block.mlp.w0", &[hidden, latent])?,
            w1: pair("pre_block.mlp.w1", &[hidden, latent])?,
            w2: pair("pre_block.mlp.w2", &[latent, hidden])?,
        };
        Ok(Self {
            input,
            blocks,
            post_snake: scalar(&format!("encoder.block.{}.alpha", n + 1), &[1, head, 1])?,
            post: pair(
                &format!("encoder.block.{}", n + 2),
                &[head, head, config.post_kernel],
            )?,
            head: head_weights,
            mean_proj: pair("mean_proj", &[latent, latent, 1])?,
        })
    }

    /// 测试合成入口：直接给定 f32 权重。
    pub fn from_parts(
        input: (Vec<f32>, Vec<f32>),
        blocks: Vec<EncoderBlockWeights>,
        post_snake: Vec<f32>,
        post: (Vec<f32>, Vec<f32>),
        head: AudioEncoderHeadWeights,
        mean_proj: (Vec<f32>, Vec<f32>),
    ) -> Self {
        Self {
            input,
            blocks,
            post_snake,
            post,
            head,
            mean_proj,
        }
    }

    /// 读一个张量并展平为 count 个 f32；缺键、形状不符、非有限/上溢分别报错。
    fn tensor(index: &Index, key: &str, shape: &[usize], _count: usize) -> Result<Vec<f32>> {
        let info = index
            .get(key)
            .ok_or_else(|| Error::missing_key(key).with_path(index.path().display().to_string()))?;
        if info.shape != shape {
            return Err(
                Error::shape(format!("{key} 形状 {:?} 应为 {shape:?}", info.shape))
                    .with_key(key)
                    .with_shape(info.shape.clone()),
            );
        }
        let tensor = decode_tensor(index, info)?;
        if tensor.non_finite + tensor.overflow > 0 {
            return Err(Error::tensor(
                key,
                format!(
                    "含 {} 个非有限或上溢值",
                    tensor.non_finite + tensor.overflow
                ),
            ));
        }
        Ok(tensor
            .data
            .iter()
            .map(|&bits| f32::from_bits(f16_to_f32_bits(bits)))
            .collect())
    }
}

/// 音频编码器：结构 + 权重 + latent 统计。
#[derive(Clone, Debug)]
pub struct AudioEncoder {
    config: AudioEncoderConfig,
    weights: AudioEncoderWeights,
    stats: LatentStats,
}

impl AudioEncoder {
    /// 组合编码器；结构不自洽报 `Kind::Spec`。
    pub fn new(
        config: AudioEncoderConfig,
        weights: AudioEncoderWeights,
        stats: LatentStats,
    ) -> Result<Self> {
        config.check()?;
        Ok(Self {
            config,
            weights,
            stats,
        })
    }

    /// 编码波形 → 后验 mean（已归一化）。
    ///
    /// `waveform` 为 [2, samples] f32 [−1, 1]（左、右，32 kHz），按右补零
    /// 到整 latent 帧（rate = strides 连乘）；每声道独立编码，归一化
    /// $(x-\mu_c)/\sigma_c$ 只做一次。输出 [C, 2, F]，
    /// $F = \lceil samples/rate \rceil$。
    pub fn encode(&self, waveform: &[f32], samples: usize) -> Result<Vec<f32>> {
        if samples == 0 || waveform.len() != 2 * samples {
            return Err(Error::shape(format!(
                "波形 {} 值 ≠ [2, {samples}]",
                waveform.len()
            )));
        }
        let rate = self.config.rate();
        let frames = samples.div_ceil(rate);
        let padded = frames * rate;
        let latent = self.config.latent_channels;
        let plane = 2 * frames;
        // 每声道独立编码，收集为 [C, 2, F] 通道优先布局后归一化一次。
        let mut latents = vec![0.0f32; latent * plane];
        for side in 0..2 {
            let mut channel = vec![0.0f32; padded];
            channel[..samples].copy_from_slice(&waveform[side * samples..(side + 1) * samples]);
            let rows = self.encode_side(&channel, frames);
            for frame in 0..frames {
                for c in 0..latent {
                    latents[c * plane + side * frames + frame] = rows[frame * latent + c];
                }
            }
        }
        Ok(self.stats.normalize(&latents, plane))
    }

    /// 单声道编码：channel [padded] f32 [−1, 1] → [frames, latent] 原始
    /// 单位（未归一化）。
    fn encode_side(&self, channel: &[f32], frames: usize) -> Vec<f32> {
        let config = &self.config;
        let weights = &self.weights;
        let mut length = channel.len();
        let mut cout = config.in_features;
        let mut signal = conv1d(
            channel,
            length,
            1,
            &weights.input.0,
            Some(&weights.input.1),
            1,
            1,
            (config.input_kernel - 1) / 2,
        );
        for (i, block) in weights.blocks.iter().enumerate() {
            let stride = config.strides[i];
            for (unit, &dilation) in ENCODER_DILATIONS.iter().enumerate() {
                let activated = snake_encoder(&signal, length, cout, &block.units[unit].pre_snake);
                let dilated = conv1d(
                    &activated,
                    length,
                    cout,
                    &block.units[unit].dilated.0,
                    Some(&block.units[unit].dilated.1),
                    dilation,
                    1,
                    dilation * (config.residual_kernel - 1) / 2,
                );
                let activated2 =
                    snake_encoder(&dilated, length, cout, &block.units[unit].post_snake);
                let pointwise = conv1d(
                    &activated2,
                    length,
                    cout,
                    &block.units[unit].pointwise.0,
                    Some(&block.units[unit].pointwise.1),
                    1,
                    1,
                    0,
                );
                for (value, delta) in signal.iter_mut().zip(pointwise) {
                    *value += delta;
                }
            }
            let activated = snake_encoder(&signal, length, cout, &block.post_snake);
            signal = conv1d(
                &activated,
                length,
                cout,
                &block.downsample.0,
                Some(&block.downsample.1),
                1,
                stride,
                stride.div_ceil(2),
            );
            length = (length + 2 * stride.div_ceil(2) - 2 * stride) / stride + 1;
            cout = config.features(i + 1);
        }
        debug_assert_eq!(length, frames);
        let activated = snake_encoder(&signal, length, cout, &weights.post_snake);
        let signal = conv1d(
            &activated,
            length,
            cout,
            &weights.post.0,
            Some(&weights.post.1),
            1,
            1,
            (config.post_kernel - 1) / 2,
        );
        self.project(&signal, length)
    }

    /// 后验头：features [frames, F] → mean [frames, latent]。
    ///
    /// LN(norm1) → qkv（bias = [q; zero_k; v]，布局 [3, heads, head_dim]）
    /// → 逐头 causal softmax（scale $1/\sqrt{d}$）→ 逐 latent 通道跨头
    /// 均值池化（通道 o 取第 $o\,d/L$ 至 $\lceil(o+1)d/L\rceil$ 维，
    /// 出处：mmh3 pool_heads_kernel）→ attn.proj + proj(LN(norm3)(特征))
    /// → LN(norm2) → GeGLU MLP（GELU-tanh(gate)·value）→ 残差。
    fn project(&self, features: &[f32], frames: usize) -> Vec<f32> {
        let config = &self.config;
        let head = &self.weights.head;
        let (f, d, l) = (
            config.head_features,
            config.head_dim(),
            config.latent_channels,
        );
        let normalized = layer_norm(
            features,
            frames,
            f,
            &head.norm1.0,
            &head.norm1.1,
            config.norm_epsilon,
        );
        let mut qkv_bias = Vec::with_capacity(3 * f);
        qkv_bias.extend_from_slice(&head.q_bias);
        qkv_bias.extend_from_slice(&head.zero_k_bias);
        qkv_bias.extend_from_slice(&head.v_bias);
        let qkv = linear(&normalized, &head.qkv_weight, &qkv_bias);
        let scale = 1.0 / (d as f32).sqrt();
        // 逐头 causal 注意力：attn_h [frames, d]。
        let mut pooled = vec![0.0f32; frames * l];
        for h in 0..config.heads {
            for t in 0..frames {
                let q = &qkv[(t * 3) * f + h * d..(t * 3) * f + (h + 1) * d];
                let mut scores = Vec::with_capacity(t + 1);
                let mut max = f32::NEG_INFINITY;
                for u in 0..=t {
                    let k = &qkv[(u * 3 + 1) * f + h * d..(u * 3 + 1) * f + (h + 1) * d];
                    let mut dot = 0.0f32;
                    for (a, b) in q.iter().zip(k) {
                        dot += a * b;
                    }
                    let s = dot * scale;
                    max = max.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
                let sum = exps.iter().sum::<f32>();
                for (u, &weight) in exps.iter().enumerate() {
                    let v = &qkv[(u * 3 + 2) * f + h * d..(u * 3 + 2) * f + (h + 1) * d];
                    let attn_row = &mut pooled[t * l..(t + 1) * l];
                    // 因果 softmax 权重（出处：mmh3 causal_softmax_kernel 除以 total）。
                    let weight = weight / sum;
                    for (o, value) in attn_row.iter_mut().enumerate() {
                        // 池化区间：start = o·d/L，end = ⌈(o+1)·d/L⌉
                        // （出处：mmh3 pool_heads_kernel）。
                        let start = o * d / l;
                        let end = (o * d + d + l - 1) / l;
                        for c in start..end {
                            *value += weight / (config.heads * (end - start)) as f32 * v[c];
                        }
                    }
                }
            }
        }
        let first = linear(&pooled, &head.attn_proj.0, &head.attn_proj.1);
        let normalized3 = layer_norm(
            features,
            frames,
            f,
            &head.norm3.0,
            &head.norm3.1,
            config.norm_epsilon,
        );
        let projection = linear(&normalized3, &head.projection.0, &head.projection.1);
        let mut combined = first;
        for (value, extra) in combined.iter_mut().zip(projection) {
            *value += extra;
        }
        let normalized2 = layer_norm(
            &combined,
            frames,
            l,
            &head.norm2.0,
            &head.norm2.1,
            config.norm_epsilon,
        );
        let normalized = layer_norm(
            &normalized2,
            frames,
            l,
            &head.mlp_norm.0,
            &head.mlp_norm.1,
            config.norm_epsilon,
        );
        let gate = linear(&normalized, &head.w0.0, &head.w0.1);
        let value = linear(&normalized, &head.w1.0, &head.w1.1);
        let geglu = geglu(&gate, &value);
        let output = linear(&geglu, &head.w2.0, &head.w2.1);
        for (residual, delta) in combined.iter_mut().zip(output) {
            *residual += delta;
        }
        // mean_proj [L, L, 1] 点卷积。
        let mut mean = vec![0.0f32; frames * l];
        for t in 0..frames {
            for o in 0..l {
                let mut acc = self.weights.mean_proj.1[o];
                for c in 0..l {
                    acc += combined[t * l + c] * self.weights.mean_proj.0[o * l + c];
                }
                mean[t * l + o] = acc;
            }
        }
        mean
    }
}

/// 编码器 snake（出处：mmh3 audio_encoder snake_kernel）：
/// $x + \sin^2(\alpha x)/(\alpha + 10^{-9})$，raw α 同时作 α 与 β。
fn snake_encoder(signal: &[f32], length: usize, channels: usize, alpha: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; length * channels];
    for channel in 0..channels {
        let parameter = alpha[channel];
        for t in 0..length {
            let value = signal[t * channels + channel];
            let sine = (parameter * value).sin();
            out[t * channels + channel] = value + sine * sine / (parameter + 1e-9);
        }
    }
    out
}

/// GeGLU（出处：mmh3 geglu_kernel）：
/// $\tfrac{1}{2}x(1+\tanh(\gamma(x+\beta x^3)))\cdot v$，
/// $\gamma = 0.7978845608028654$、$\beta = 0.044715$。
fn geglu(gate: &[f32], value: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(value)
        .map(|(&x, &v)| {
            let inner = GELU_TANH_A * (x + GELU_TANH_B * x * x * x);
            0.5 * x * (1.0 + inner.tanh()) * v
        })
        .collect()
}

/// LayerNorm 带权重与偏置（逐行）：
/// $(x-\bar x)\,\mathrm{rsqrt}(s^2+\varepsilon)\,w + b$，f64 归约。
fn layer_norm(
    x: &[f32],
    rows: usize,
    width: usize,
    weight: &[f32],
    bias: &[f32],
    epsilon: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let mean = row.iter().map(|v| *v as f64).sum::<f64>() / width as f64;
        let variance = row
            .iter()
            .map(|v| {
                let c = *v as f64 - mean;
                c * c
            })
            .sum::<f64>()
            / width as f64;
        let inverse = (variance + epsilon as f64).sqrt().recip();
        for (i, &value) in row.iter().enumerate() {
            out[r * width + i] =
                ((value as f64 - mean) * inverse * weight[i] as f64 + bias[i] as f64) as f32;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 管线 VAE 后端抽象实现（pipeline::execute trait；主机参考）
// ---------------------------------------------------------------------------

/// 主机参考音频解码后端（透传固有方法；UFCS 消解同名歧义）。
impl AudioDecoding for AudioDecoder {
    fn decode(&mut self, latent: &[f32], shape: [usize; 3]) -> Result<AudioWaveform> {
        AudioDecoder::decode(self, latent, shape)
    }
}

/// 主机参考音频编码后端（透传固有方法）。
impl AudioEncoding for AudioEncoder {
    fn encode(&mut self, waveform: &[f32], samples: usize) -> Result<Vec<f32>> {
        AudioEncoder::encode(self, waveform, samples)
    }
}
