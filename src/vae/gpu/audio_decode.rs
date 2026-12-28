//! 音频 VAE 解码器的 GPU 执行（`sm70`）。
//!
//! 与 `src/vae/audio.rs` 的 `AudioDecoder` 同构：latent 反归一化 + 逐声道
//! 行转置（`audio_denorm_transpose`）→ dec_in_proj → conv_pre → 逐段
//! 转置卷积上采样 → 3 个 AMP 块（每块 3 unit 链式残差：SnakeBeta → 膨胀
//! 卷积 → SnakeBeta → 卷积，`running = out + source`，unit 0 的 source 为
//! 段输入；三块输出逐样本平均）→ 段尾 SnakeBeta → conv_post（无 bias）→
//! clamp [−1, 1]。
//!
//! 分段：`AudioDecodePlan` 计算 `required_context` 的前/后置 latent 帧
//! （h3 25/25、tiny 68/68），主机侧按扩展坐标复制首/末帧构造扩展 latent；
//! 每段独立在 GPU 上跑整条管线，按其真实区间 `[front·rate, front·rate+
//! (end−start)·rate)` 取回并写入全局样本索引，避免尾块错位与逐块舍入累计。
//!
//! 数值（含音量/峰值）需在目标 V100 上对照验证。

use crate::error::{Error, Result};
use crate::vae::audio::{AudioDecoderConfig, AudioDecoderWeights, AudioWaveform};
use crate::vae::gpu::device::{DevTensor, VaeDevice};
use crate::vae::gpu::{AudioDecodePlan, RESAMPLE_TAPS};
use crate::vae::latent::LatentStats;

struct GSnake {
    alpha: DevTensor,
    beta: DevTensor,
    up: DevTensor,
    down: DevTensor,
}

struct GConv1d {
    weight: DevTensor,
    bias: DevTensor,
}

struct GResBlock {
    convs1: Vec<GConv1d>,
    convs2: Vec<GConv1d>,
    activations: Vec<GSnake>,
}

/// 音频 VAE 解码器（GPU 会话 + 已上传权重）。
pub struct AudioDecoderGpu {
    config: AudioDecoderConfig,
    latent_mean: DevTensor,
    latent_std: DevTensor,
    dec_in_w: DevTensor,
    dec_in_b: DevTensor,
    conv_pre_w: DevTensor,
    conv_pre_b: DevTensor,
    ups: Vec<GConv1d>,
    resblocks: Vec<GResBlock>,
    activation_post: GSnake,
    conv_post_w: DevTensor,
    // Rust 按声明顺序析构；所有 DeviceBuf 必须先于会话释放。
    dev: VaeDevice,
}

fn upload_snake(
    dev: &VaeDevice,
    prefix: &str,
    alpha: &[f32],
    beta: &[f32],
    up: &[f32],
    down: &[f32],
) -> Result<GSnake> {
    if alpha.len() != beta.len() {
        return Err(Error::shape(format!("{prefix}: alpha/beta 长度不一致")));
    }
    if up.len() != RESAMPLE_TAPS || down.len() != RESAMPLE_TAPS {
        return Err(Error::shape(format!(
            "{prefix}: 重采样滤波器长度须为 {RESAMPLE_TAPS}"
        )));
    }
    Ok(GSnake {
        alpha: dev.upload_f32(&format!("{prefix}.alpha"), alpha)?,
        beta: dev.upload_f32(&format!("{prefix}.beta"), beta)?,
        up: dev.upload_f32(&format!("{prefix}.upsample"), up)?,
        down: dev.upload_f32(&format!("{prefix}.downsample"), down)?,
    })
}

impl AudioDecoderGpu {
    /// 建会话并上传全部音频解码器权重。
    pub fn new(
        device_id: i32,
        weights: &AudioDecoderWeights,
        config: AudioDecoderConfig,
        stats: &LatentStats,
    ) -> Result<Self> {
        config.check()?;
        if stats.mean.len() != config.latent_channels || stats.std.len() != config.latent_channels {
            return Err(Error::shape(format!(
                "音频 latent 统计长度 {} / {} 应为 {}",
                stats.mean.len(),
                stats.std.len(),
                config.latent_channels
            )));
        }
        let dev = VaeDevice::new(device_id)?;
        let mut ups = Vec::with_capacity(weights.ups.len());
        for (stage, (weight, bias)) in weights.ups.iter().enumerate() {
            ups.push(GConv1d {
                weight: dev.upload_f16(&format!("decoder.ups.{stage}.weight"), weight)?,
                bias: dev.upload_f32(&format!("decoder.ups.{stage}.bias"), bias)?,
            });
        }
        let mut resblocks = Vec::with_capacity(weights.resblocks.len());
        for (index, block) in weights.resblocks.iter().enumerate() {
            let mut convs1 = Vec::with_capacity(3);
            let mut convs2 = Vec::with_capacity(3);
            let mut activations = Vec::with_capacity(6);
            for unit in 0..3 {
                let p = format!("decoder.resblocks.{index}");
                convs1.push(GConv1d {
                    weight: dev
                        .upload_f16(&format!("{p}.convs1.{unit}.weight"), &block.convs1[unit].0)?,
                    bias: dev
                        .upload_f32(&format!("{p}.convs1.{unit}.bias"), &block.convs1[unit].1)?,
                });
                convs2.push(GConv1d {
                    weight: dev
                        .upload_f16(&format!("{p}.convs2.{unit}.weight"), &block.convs2[unit].0)?,
                    bias: dev
                        .upload_f32(&format!("{p}.convs2.{unit}.bias"), &block.convs2[unit].1)?,
                });
            }
            for (unit, snake) in block.activations.iter().enumerate() {
                activations.push(upload_snake(
                    &dev,
                    &format!("decoder.resblocks.{index}.activations.{unit}"),
                    &snake.alpha,
                    &snake.beta,
                    &snake.upsample_filter,
                    &snake.downsample_filter,
                )?);
            }
            resblocks.push(GResBlock {
                convs1,
                convs2,
                activations,
            });
        }
        let post = &weights.activation_post;
        Ok(Self {
            latent_mean: dev.upload_f32("latents_mean", &stats.mean)?,
            latent_std: dev.upload_f32("latents_std", &stats.std)?,
            dec_in_w: dev.upload_f16("dec_in_proj.weight", &weights.dec_in_proj.0)?,
            dec_in_b: dev.upload_f32("dec_in_proj.bias", &weights.dec_in_proj.1)?,
            conv_pre_w: dev.upload_f16("decoder.conv_pre.weight", &weights.conv_pre.0)?,
            conv_pre_b: dev.upload_f32("decoder.conv_pre.bias", &weights.conv_pre.1)?,
            ups,
            resblocks,
            activation_post: upload_snake(
                &dev,
                "decoder.activation_post",
                &post.alpha,
                &post.beta,
                &post.upsample_filter,
                &post.downsample_filter,
            )?,
            conv_post_w: dev.upload_f16("decoder.conv_post.weight", &weights.conv_post)?,
            dev,
            config,
        })
    }

    /// 分段计划（供调用方预估段数与上下文；不触碰设备）。
    pub fn plan(&self, frames: usize, segment_frames: usize) -> Result<AudioDecodePlan> {
        AudioDecodePlan::build(&self.config, frames, segment_frames)
    }

    fn check_latent(&self, latent: &[f32], shape: [usize; 3]) -> Result<[usize; 3]> {
        let [channels, sides, frames] = shape;
        if channels != self.config.latent_channels || frames == 0 || sides != 2 {
            return Err(Error::shape(format!(
                "音频 latent 形状 {shape:?} 须为 [{} , 2, F]，F > 0",
                self.config.latent_channels
            )));
        }
        let expected = channels * sides * frames;
        if latent.len() != expected {
            return Err(Error::shape(format!(
                "音频 latent 数据 {} 值 ≠ 形状 {shape:?} 的元素数 {expected}",
                latent.len()
            )));
        }
        Ok(shape)
    }

    /// 对给定的 [C, 2, total] 归一化 latent 做一次双声道 GPU 解码，
    /// 返回 `[左, 右]` 两段每声道 `total·rate` 样本 f32（已 clamp [−1, 1]）。
    fn run_sides(&self, latent: &[f32], channels: usize, total: usize) -> Result<[Vec<f32>; 2]> {
        let dev = &self.dev;
        let latent_d = dev.upload_f16("audio_latent", latent)?;
        let rows_all = dev.alloc("audio_rows", 2 * total * channels * 2)?;
        dev.audio_denorm_transpose(
            &latent_d,
            &rows_all,
            &self.latent_mean,
            &self.latent_std,
            channels,
            2,
            total,
        )?;
        let side_rows = dev.alloc("audio_side_rows", total * channels * 2)?;
        let mut out: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for side in 0..2 {
            dev.copy_d2d(
                "audio_side",
                &side_rows,
                0,
                &rows_all,
                side * total * channels * 2,
                total * channels * 2,
            )?;
            out[side] = self.decode_rows(&side_rows, total)?;
        }
        Ok(out)
    }

    /// 单声道解码：rows [frames, C]（已反归一化）→ [frames·R] f32 [−1, 1]。
    fn decode_rows(&self, rows: &DevTensor, frames: usize) -> Result<Vec<f32>> {
        let config = &self.config;
        let dev = &self.dev;
        let rate_total: usize = config.samples_per_latent();
        let final_len = frames * rate_total;
        let last_channels = config.initial_channels >> config.upsamples.len();
        // 各阶段元素数上界（长度 × 通道）；再加 dec_in_proj 输出与最终单声道。
        let mut max_elems = frames * config.latent_features;
        let mut length = frames;
        let mut channels = config.initial_channels;
        max_elems = max_elems.max(length * channels);
        for &(rate, _kernel) in &config.upsamples {
            length *= rate;
            channels /= 2;
            max_elems = max_elems.max(length * channels);
        }
        let signal = dev.alloc("audio_signal", max_elems * 2)?;
        let up = dev.alloc("audio_up", max_elems * 2)?;
        let running = dev.alloc("audio_running", max_elems * 2)?;
        let act1 = dev.alloc("audio_act1", max_elems * 2)?;
        let conv_tmp = dev.alloc("audio_conv", max_elems * 2)?;
        let act2 = dev.alloc("audio_act2", max_elems * 2)?;
        let point = dev.alloc("audio_point", max_elems * 2)?;
        let sum = dev.alloc("audio_sum", max_elems * 2)?;
        let aux = dev.alloc("audio_aux", frames * config.latent_features * 2)?;
        let tail_out = dev.alloc("audio_tail", max_elems * 2)?;
        let mono = dev.alloc("audio_mono", final_len * 2)?;

        // dec_in_proj（[frames, C] → [frames, latent_features]）→ conv_pre。
        dev.linear(
            rows,
            &self.dec_in_w,
            Some(&self.dec_in_b),
            &aux,
            frames,
            config.latent_channels,
            config.latent_features,
        )?;
        dev.conv1d(
            &aux,
            &self.conv_pre_w,
            Some(&self.conv_pre_b),
            &signal,
            frames,
            config.latent_features,
            config.initial_channels,
            config.pre_kernel,
            1,
            1,
            (config.pre_kernel - 1) / 2,
        )?;
        let mut length = frames;
        let mut cout = config.initial_channels;
        for (stage, &(rate, kernel)) in config.upsamples.iter().enumerate() {
            let output = cout / 2;
            // 转置卷积上采样（输出长 = (L−1)·rate + kernel − 2·padding = L·rate）。
            dev.conv1d_transpose(
                &signal,
                &self.ups[stage].weight,
                &self.ups[stage].bias,
                &up,
                length,
                cout,
                output,
                kernel,
                rate,
                (kernel - rate) / 2,
            )?;
            length *= rate;
            cout = output;
            let block_elems = length * cout;
            // 3 个 AMP 块，逐样本平均。
            dev.zero("amp_sum", &sum)?;
            for block_index in 0..3 {
                let block = &self.resblocks[stage * 3 + block_index];
                let k = config.resblock_kernels[block_index];
                for (unit, &dilation) in config.resblock_dilations.iter().enumerate() {
                    let pre = &block.activations[2 * unit];
                    let post = &block.activations[2 * unit + 1];
                    // unit 0 的 source 为段输入（up）；其余为当前 running。
                    let source: &DevTensor = if unit == 0 { &up } else { &running };
                    dev.snake_decoder(
                        source, &pre.alpha, &pre.beta, &pre.up, &pre.down, &act1, length, cout,
                    )?;
                    dev.conv1d(
                        &act1,
                        &block.convs1[unit].weight,
                        Some(&block.convs1[unit].bias),
                        &conv_tmp,
                        length,
                        cout,
                        cout,
                        k,
                        dilation,
                        1,
                        dilation * (k - 1) / 2,
                    )?;
                    dev.snake_decoder(
                        &conv_tmp,
                        &post.alpha,
                        &post.beta,
                        &post.up,
                        &post.down,
                        &act2,
                        length,
                        cout,
                    )?;
                    dev.conv1d(
                        &act2,
                        &block.convs2[unit].weight,
                        Some(&block.convs2[unit].bias),
                        &point,
                        length,
                        cout,
                        cout,
                        k,
                        1,
                        1,
                        (k - 1) / 2,
                    )?;
                    // running = point + source（unit>0 时 source 即 running，逐元素读后写安全）。
                    dev.axpby(&point, source, &running, 1.0, 1.0, block_elems)?;
                }
                dev.axpby(&sum, &running, &sum, 1.0, 1.0, block_elems)?;
            }
            dev.axpby(&sum, &sum, &sum, 1.0 / 3.0, 0.0, block_elems)?;
            dev.copy_d2d("amp_store", &signal, 0, &sum, 0, block_elems * 2)?;
        }
        debug_assert_eq!(cout, last_channels);
        // 段尾 SnakeBeta → conv_post（无 bias，单声道）→ clamp [−1, 1]。
        let post = &self.activation_post;
        dev.snake_decoder(
            &signal,
            &post.alpha,
            &post.beta,
            &post.up,
            &post.down,
            &tail_out,
            length,
            cout,
        )?;
        dev.conv1d(
            &tail_out,
            &self.conv_post_w,
            None,
            &mono,
            length,
            cout,
            1,
            config.post_kernel,
            1,
            1,
            (config.post_kernel - 1) / 2,
        )?;
        dev.clamp(&mono, &mono, final_len, -1.0, 1.0)?;
        let values = dev.download_f16("decoded_audio", &mono)?;
        dev.sync_compute()?;
        if length != final_len {
            return Err(Error::shape(format!(
                "音频解码产出 {length} 样本 ≠ {final_len}"
            )));
        }
        Ok(values)
    }

    /// 完整解码（不分段）：latent [C, 2, F] → [2, F·R] f32 [−1, 1]。
    pub fn decode(&mut self, latent: &[f32], shape: [usize; 3]) -> Result<AudioWaveform> {
        let [channels, _, frames] = self.check_latent(latent, shape)?;
        let sides = self.run_sides(latent, channels, frames)?;
        let samples = frames * self.config.samples_per_latent();
        let mut data = Vec::with_capacity(2 * samples);
        data.extend_from_slice(&sides[0]);
        data.extend_from_slice(&sides[1]);
        Ok(AudioWaveform::new(data, samples))
    }

    /// 分段解码：每段带卷积边界上下文独立解码，按全局样本索引拼接。
    ///
    /// 输出 [2, F·R] f32 [−1, 1]。
    /// 错误条件：形状不符；segment_frames 为 0；设备错误。
    pub fn decode_segmented(
        &mut self,
        latent: &[f32],
        shape: [usize; 3],
        segment_frames: usize,
    ) -> Result<AudioWaveform> {
        let [channels, _, frames] = self.check_latent(latent, shape)?;
        let plan = AudioDecodePlan::build(&self.config, frames, segment_frames)?;
        let total = plan.total_frames;
        let rate = plan.rate;
        let samples = plan.samples;
        // 扩展 latent（头补首帧、尾补末帧）。
        let mut extended = vec![0.0f32; channels * 2 * total];
        for side in 0..2 {
            for channel in 0..channels {
                for frame in 0..total {
                    let source = plan.extended_source(frame);
                    extended[(channel * 2 + side) * total + frame] =
                        latent[(channel * 2 + side) * frames + source];
                }
            }
        }
        let mut stitched = vec![0.0f32; 2 * samples];
        for segment in &plan.segments {
            // 切片 [slice_first, slice_first + slice_frames)。
            let mut slice = vec![0.0f32; channels * 2 * segment.slice_frames];
            for side in 0..2 {
                for channel in 0..channels {
                    let src = ((channel * 2 + side) * total + segment.slice_first)
                        ..((channel * 2 + side) * total
                            + segment.slice_first
                            + segment.slice_frames);
                    let dst_base = (channel * 2 + side) * segment.slice_frames;
                    slice[dst_base..dst_base + segment.slice_frames]
                        .copy_from_slice(&extended[src]);
                }
            }
            let sides = self.run_sides(&slice, channels, segment.slice_frames)?;
            let from = plan.front * rate;
            let count = (segment.end - segment.start) * rate;
            let to_sample = segment.start * rate;
            for side in 0..2 {
                let segment_len = segment.slice_frames * rate;
                if sides[side].len() != segment_len {
                    return Err(Error::shape(format!(
                        "音频段 [{} , {}) 产出 {} 样本 ≠ {segment_len}",
                        segment.start,
                        segment.end,
                        sides[side].len()
                    )));
                }
                stitched[side * samples + to_sample..side * samples + to_sample + count]
                    .copy_from_slice(&sides[side][from..from + count]);
            }
        }
        Ok(AudioWaveform::new(stitched, samples))
    }
}

// ---------------------------------------------------------------------------
// 管线 VAE 后端抽象实现（pipeline::execute trait；sm70）
// ---------------------------------------------------------------------------

impl crate::pipeline::execute::AudioDecoding for AudioDecoderGpu {
    fn decode(&mut self, latent: &[f32], shape: [usize; 3]) -> Result<AudioWaveform> {
        AudioDecoderGpu::decode(self, latent, shape)
    }

    fn decode_segmented(
        &mut self,
        latent: &[f32],
        shape: [usize; 3],
        segment_frames: usize,
    ) -> Result<AudioWaveform> {
        AudioDecoderGpu::decode_segmented(self, latent, shape, segment_frames)
    }
}
