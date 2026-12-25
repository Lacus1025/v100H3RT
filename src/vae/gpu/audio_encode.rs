//! 音频 VAE 编码器的 GPU 执行（`sm70`）。
//!
//! 与 `src/vae/audio.rs` 的 `AudioEncoder::encode` 同构：每声道右补零到
//! 整 latent 帧 → 输入卷积 → 逐块 3 个残差 unit（SnakeEncoder → 膨胀
//! 卷积 → SnakeEncoder → 点卷积，残差加到信号）→ 块尾 SnakeEncoder →
//! stride 下采样卷积（kernel = 2·stride，padding = ⌈stride/2⌉）→ 快照尾
//! SnakeEncoder → post 卷积 → 后验头：LayerNorm → QKV（bias = [q; zero_k;
//! v]）→ 逐头因果注意力 → 跨头均值池化到 latent 通道 → attn.proj +
//! proj(LN(norm3)) → LN(norm2) → LN(mlp_norm) → GeGLU MLP → 残差 →
//! mean_proj → 输出行 [F, C] 散布回 [C, 2, F] 并融合正归一化 (x−μ)/σ。
//!
//! 输出 [C, 2, F]，$F=\lceil samples/rate\rceil$，已归一化一次。
//! 数值结果需在目标 V100 上对照验证。

use crate::error::{Error, Result};
use crate::vae::audio::{AudioEncoderConfig, AudioEncoderWeights};
use crate::vae::gpu::AudioEncodePlan;
use crate::vae::gpu::device::{DevTensor, VaeDevice};
use crate::vae::latent::LatentStats;

const ENCODER_DILATIONS: [usize; 3] = [1, 3, 9];

struct GEncUnit {
    pre_snake: DevTensor,
    dilated_w: DevTensor,
    dilated_b: DevTensor,
    post_snake: DevTensor,
    point_w: DevTensor,
    point_b: DevTensor,
}

struct GEncBlock {
    units: Vec<GEncUnit>,
    post_snake: DevTensor,
    down_w: DevTensor,
    down_b: DevTensor,
}

struct GHead {
    norm1_w: DevTensor,
    norm1_b: DevTensor,
    norm2_w: DevTensor,
    norm2_b: DevTensor,
    norm3_w: DevTensor,
    norm3_b: DevTensor,
    qkv_w: DevTensor,
    qkv_b: DevTensor,
    attn_proj_w: DevTensor,
    attn_proj_b: DevTensor,
    proj_w: DevTensor,
    proj_b: DevTensor,
    mlp_norm_w: DevTensor,
    mlp_norm_b: DevTensor,
    w0_w: DevTensor,
    w0_b: DevTensor,
    w1_w: DevTensor,
    w1_b: DevTensor,
    w2_w: DevTensor,
    w2_b: DevTensor,
}

/// 音频 VAE 编码器（GPU 会话 + 已上传权重）。
pub struct AudioEncoderGpu {
    dev: VaeDevice,
    config: AudioEncoderConfig,
    latent_mean: DevTensor,
    latent_std: DevTensor,
    input_w: DevTensor,
    input_b: DevTensor,
    blocks: Vec<GEncBlock>,
    post_snake: DevTensor,
    post_w: DevTensor,
    post_b: DevTensor,
    head: GHead,
    mean_proj_w: DevTensor,
    mean_proj_b: DevTensor,
}

impl AudioEncoderGpu {
    /// 建会话并上传全部音频编码器权重。
    pub fn new(
        device_id: i32,
        weights: &AudioEncoderWeights,
        config: AudioEncoderConfig,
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
        let mut blocks = Vec::with_capacity(weights.blocks.len());
        for (i, block) in weights.blocks.iter().enumerate() {
            let mut units = Vec::with_capacity(3);
            for unit in 0..3 {
                let p = format!("encoder.block.{}.block.{unit}", i + 1);
                let u = &block.units[unit];
                units.push(GEncUnit {
                    pre_snake: dev.upload_f32(&format!("{p}.0.alpha"), &u.pre_snake)?,
                    dilated_w: dev.upload_f16(&format!("{p}.1.weight"), &u.dilated.0)?,
                    dilated_b: dev.upload_f32(&format!("{p}.1.bias"), &u.dilated.1)?,
                    post_snake: dev.upload_f32(&format!("{p}.2.alpha"), &u.post_snake)?,
                    point_w: dev.upload_f16(&format!("{p}.3.weight"), &u.pointwise.0)?,
                    point_b: dev.upload_f32(&format!("{p}.3.bias"), &u.pointwise.1)?,
                });
            }
            blocks.push(GEncBlock {
                units,
                post_snake: dev.upload_f32(
                    &format!("encoder.block.{}.block.3.alpha", i + 1),
                    &block.post_snake,
                )?,
                down_w: dev.upload_f16(
                    &format!("encoder.block.{}.block.4.weight", i + 1),
                    &block.downsample.0,
                )?,
                down_b: dev.upload_f32(
                    &format!("encoder.block.{}.block.4.bias", i + 1),
                    &block.downsample.1,
                )?,
            });
        }
        let h = &weights.head;
        let mut qkv_bias = Vec::with_capacity(3 * config.head_features);
        qkv_bias.extend_from_slice(&h.q_bias);
        qkv_bias.extend_from_slice(&h.zero_k_bias);
        qkv_bias.extend_from_slice(&h.v_bias);
        let head = GHead {
            norm1_w: dev.upload_f32("pre_block.norm1.weight", &h.norm1.0)?,
            norm1_b: dev.upload_f32("pre_block.norm1.bias", &h.norm1.1)?,
            norm2_w: dev.upload_f32("pre_block.norm2.weight", &h.norm2.0)?,
            norm2_b: dev.upload_f32("pre_block.norm2.bias", &h.norm2.1)?,
            norm3_w: dev.upload_f32("pre_block.norm3.weight", &h.norm3.0)?,
            norm3_b: dev.upload_f32("pre_block.norm3.bias", &h.norm3.1)?,
            qkv_w: dev.upload_f16("pre_block.attn.qkv.weight", &h.qkv_weight)?,
            qkv_b: dev.upload_f32("pre_block.attn.qkv.bias", &qkv_bias)?,
            attn_proj_w: dev.upload_f16("pre_block.attn.proj.weight", &h.attn_proj.0)?,
            attn_proj_b: dev.upload_f32("pre_block.attn.proj.bias", &h.attn_proj.1)?,
            proj_w: dev.upload_f16("pre_block.proj.weight", &h.projection.0)?,
            proj_b: dev.upload_f32("pre_block.proj.bias", &h.projection.1)?,
            mlp_norm_w: dev.upload_f32("pre_block.mlp.norm.weight", &h.mlp_norm.0)?,
            mlp_norm_b: dev.upload_f32("pre_block.mlp.norm.bias", &h.mlp_norm.1)?,
            w0_w: dev.upload_f16("pre_block.mlp.w0.weight", &h.w0.0)?,
            w0_b: dev.upload_f32("pre_block.mlp.w0.bias", &h.w0.1)?,
            w1_w: dev.upload_f16("pre_block.mlp.w1.weight", &h.w1.0)?,
            w1_b: dev.upload_f32("pre_block.mlp.w1.bias", &h.w1.1)?,
            w2_w: dev.upload_f16("pre_block.mlp.w2.weight", &h.w2.0)?,
            w2_b: dev.upload_f32("pre_block.mlp.w2.bias", &h.w2.1)?,
        };
        let n = config.blocks();
        Ok(Self {
            latent_mean: dev.upload_f32("latents_mean", &stats.mean)?,
            latent_std: dev.upload_f32("latents_std", &stats.std)?,
            input_w: dev.upload_f16("encoder.block.0.weight", &weights.input.0)?,
            input_b: dev.upload_f32("encoder.block.0.bias", &weights.input.1)?,
            blocks,
            post_snake: dev.upload_f32(
                &format!("encoder.block.{}.alpha", n + 1),
                &weights.post_snake,
            )?,
            post_w: dev.upload_f16(&format!("encoder.block.{}.weight", n + 2), &weights.post.0)?,
            post_b: dev.upload_f32(&format!("encoder.block.{}.bias", n + 2), &weights.post.1)?,
            head,
            mean_proj_w: dev.upload_f16("mean_proj.weight", &weights.mean_proj.0)?,
            mean_proj_b: dev.upload_f32("mean_proj.bias", &weights.mean_proj.1)?,
            dev,
            config,
        })
    }

    /// 编码计划（不触碰设备）。
    pub fn plan(&self, samples: usize) -> Result<AudioEncodePlan> {
        AudioEncodePlan::build(&self.config, samples)
    }

    /// 编码波形：`waveform` [2, samples] f32 [−1, 1]（左、右，32 kHz）→
    /// [C, 2, F] 已归一化 latent，$F=\lceil samples/rate\rceil$。
    pub fn encode(&mut self, waveform: &[f32], samples: usize) -> Result<Vec<f32>> {
        if samples == 0 || waveform.len() != 2 * samples {
            return Err(Error::shape(format!(
                "波形 {} 值 ≠ [2, {samples}]",
                waveform.len()
            )));
        }
        let plan = AudioEncodePlan::build(&self.config, samples)?;
        let frames = plan.frames;
        let latent = self.config.latent_channels;
        let dev = &self.dev;
        let input = dev.alloc("audio_input", plan.padded_samples * 2)?;
        let rows = dev.alloc("audio_head_rows", frames * latent * 2)?;
        let out_latent = dev.alloc("audio_encoder_latent", latent * 2 * frames * 2)?;
        let mut result: Result<()> = Ok(());
        for side in 0..2 {
            let mut channel = vec![0.0f32; plan.padded_samples];
            channel[..samples].copy_from_slice(&waveform[side * samples..(side + 1) * samples]);
            let step = (|| -> Result<()> {
                dev.upload_into_f16("audio_channel", &input, &channel)?;
                self.encode_side(&input, plan.padded_samples, frames, &rows)?;
                dev.encoder_scatter(
                    &rows,
                    &out_latent,
                    Some(&self.latent_mean),
                    Some(&self.latent_std),
                    latent,
                    2,
                    frames,
                    side,
                    true,
                )
            })();
            if let Err(error) = step {
                result = Err(error);
                break;
            }
        }
        let values = if result.is_ok() {
            dev.download_f16("encoded_audio_latent", &out_latent)
        } else {
            Err(result.unwrap_err())
        };
        let synced = dev.sync_compute();
        let values = values?;
        synced?;
        Ok(values)
    }

    /// 单声道：`input` [padded, 1] FP16 → 后验 mean 行 `rows` [frames, latent]。
    fn encode_side(
        &self,
        input: &DevTensor,
        padded: usize,
        frames: usize,
        rows: &DevTensor,
    ) -> Result<()> {
        let config = &self.config;
        let dev = &self.dev;
        let latent = config.latent_channels;
        let head_features = config.head_features;
        let hidden = config.mlp_ratio * latent;
        let eps = config.norm_epsilon;
        let heads = config.heads;
        let head_dim = config.head_dim();
        // 各阶段元素数上界（长度 × 通道）。
        let mut max_elems = padded;
        let mut length = padded;
        let mut width = config.in_features;
        max_elems = max_elems.max(length * width);
        for (i, &stride) in config.strides.iter().enumerate() {
            let _ = i;
            length = (length + 2 * stride.div_ceil(2) - 2 * stride) / stride + 1;
            width <<= 1;
            max_elems = max_elems.max(length * width);
        }
        if length != frames || width != head_features {
            return Err(Error::spec(format!(
                "音频编码下采样链得到 [{length}, {width}]，期望 [{frames}, {head_features}]"
            )));
        }
        max_elems = max_elems
            .max(frames * 3 * head_features)
            .max(frames * 2 * hidden);
        let signal = dev.alloc("enc_signal", max_elems * 2)?;
        let act = dev.alloc("enc_act", max_elems * 2)?;
        let conv_tmp = dev.alloc("enc_conv", max_elems * 2)?;
        let next = dev.alloc("enc_next", max_elems * 2)?;
        let qkv = dev.alloc("enc_qkv", frames * 3 * head_features * 2)?;
        let attn = dev.alloc("enc_attn", frames * head_features * 2)?;
        let pooled = dev.alloc("enc_pooled", frames * latent * 2)?;
        let first = dev.alloc("enc_first", frames * latent * 2)?;
        let proj = dev.alloc("enc_proj", frames * latent * 2)?;
        let normed_small = dev.alloc("enc_normed_small", frames * latent * 2)?;
        let gate = dev.alloc("enc_gate", frames * hidden * 2)?;
        let value = dev.alloc("enc_value", frames * hidden * 2)?;
        let geglu_buf = dev.alloc("enc_geglu", frames * hidden * 2)?;
        let mlp_out = dev.alloc("enc_mlp_out", frames * latent * 2)?;

        // 输入卷积：cin=1 → in_features。
        let mut length = padded;
        let mut cin = config.in_features;
        dev.conv1d(
            input,
            &self.input_w,
            Some(&self.input_b),
            &signal,
            length,
            1,
            cin,
            config.input_kernel,
            1,
            1,
            (config.input_kernel - 1) / 2,
        )?;
        for (i, block) in self.blocks.iter().enumerate() {
            let stride = config.strides[i];
            for (unit, &dilation) in ENCODER_DILATIONS.iter().enumerate() {
                let u = &block.units[unit];
                dev.snake_encoder(&signal, &u.pre_snake, &act, length, cin)?;
                dev.conv1d(
                    &act,
                    &u.dilated_w,
                    Some(&u.dilated_b),
                    &conv_tmp,
                    length,
                    cin,
                    cin,
                    config.residual_kernel,
                    dilation,
                    1,
                    dilation * (config.residual_kernel - 1) / 2,
                )?;
                dev.snake_encoder(&conv_tmp, &u.post_snake, &act, length, cin)?;
                dev.conv1d(
                    &act,
                    &u.point_w,
                    Some(&u.point_b),
                    &conv_tmp,
                    length,
                    cin,
                    cin,
                    1,
                    1,
                    1,
                    0,
                )?;
                dev.axpby(&signal, &conv_tmp, &signal, 1.0, 1.0, length * cin)?;
            }
            dev.snake_encoder(&signal, &block.post_snake, &act, length, cin)?;
            let cout = config.features(i + 1);
            let kernel = 2 * stride;
            let padding = stride.div_ceil(2);
            dev.conv1d(
                &act,
                &block.down_w,
                Some(&block.down_b),
                &next,
                length,
                cin,
                cout,
                kernel,
                1,
                stride,
                padding,
            )?;
            length = (length + 2 * padding - 2 * stride) / stride + 1;
            cin = cout;
            dev.copy_d2d("enc_downsample", &signal, 0, &next, 0, length * cin * 2)?;
        }
        // 尾 snake → post 卷积 → [frames, head_features]。
        dev.snake_encoder(&signal, &self.post_snake, &act, length, cin)?;
        dev.conv1d(
            &act,
            &self.post_w,
            Some(&self.post_b),
            &conv_tmp,
            frames,
            head_features,
            head_features,
            config.post_kernel,
            1,
            1,
            (config.post_kernel - 1) / 2,
        )?;
        // 后验头。
        let head = &self.head;
        dev.layer_norm(
            &conv_tmp,
            &head.norm1_w,
            &head.norm1_b,
            &act,
            frames,
            head_features,
            eps,
        )?;
        dev.linear(
            &act,
            &head.qkv_w,
            Some(&head.qkv_b),
            &qkv,
            frames,
            head_features,
            3 * head_features,
        )?;
        dev.causal_attention(
            &qkv,
            &attn,
            frames,
            heads,
            head_dim,
            1.0 / (head_dim as f32).sqrt(),
        )?;
        dev.pool_heads(&attn, &pooled, frames, heads, head_dim, latent)?;
        dev.linear(
            &pooled,
            &head.attn_proj_w,
            Some(&head.attn_proj_b),
            &first,
            frames,
            latent,
            latent,
        )?;
        dev.layer_norm(
            &conv_tmp,
            &head.norm3_w,
            &head.norm3_b,
            &act,
            frames,
            head_features,
            eps,
        )?;
        dev.linear(
            &act,
            &head.proj_w,
            Some(&head.proj_b),
            &proj,
            frames,
            head_features,
            latent,
        )?;
        dev.axpby(&first, &proj, &first, 1.0, 1.0, frames * latent)?;
        dev.layer_norm(
            &first,
            &head.norm2_w,
            &head.norm2_b,
            &normed_small,
            frames,
            latent,
            eps,
        )?;
        // 第二个 LayerNorm（mlp_norm）作用于 norm2 输出；proj 缓冲不再需要。
        dev.layer_norm(
            &normed_small,
            &head.mlp_norm_w,
            &head.mlp_norm_b,
            &proj,
            frames,
            latent,
            eps,
        )?;
        dev.linear(
            &proj,
            &head.w0_w,
            Some(&head.w0_b),
            &gate,
            frames,
            latent,
            hidden,
        )?;
        dev.linear(
            &proj,
            &head.w1_w,
            Some(&head.w1_b),
            &value,
            frames,
            latent,
            hidden,
        )?;
        dev.geglu(&gate, &value, &geglu_buf, frames * hidden)?;
        dev.linear(
            &geglu_buf,
            &head.w2_w,
            Some(&head.w2_b),
            &mlp_out,
            frames,
            hidden,
            latent,
        )?;
        dev.axpby(&first, &mlp_out, &first, 1.0, 1.0, frames * latent)?;
        // mean_proj [latent, latent, 1] 点卷积 = 线性层。
        dev.linear(
            &first,
            &self.mean_proj_w,
            Some(&self.mean_proj_b),
            rows,
            frames,
            latent,
            latent,
        )?;
        // 同步后再让本函数临时缓冲离开作用域。
        dev.sync_compute()
    }
}

// ---------------------------------------------------------------------------
// 管线 VAE 后端抽象实现（pipeline::execute trait；sm70）
// ---------------------------------------------------------------------------

impl crate::pipeline::execute::AudioEncoding for AudioEncoderGpu {
    fn encode(&mut self, waveform: &[f32], samples: usize) -> Result<Vec<f32>> {
        AudioEncoderGpu::encode(self, waveform, samples)
    }
}
