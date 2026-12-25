//! 视频 VAE 编码器的 GPU 执行（`sm70`）。
//!
//! 与 `src/vae/video.rs` 的 `VideoEncoder::{encode_picture, encode_clip}`
//! 同构：像素输入归一化 → conv_in → 逐 level 的因果 3D ResNet 块
//! （GroupNorm+SiLU → conv3d → 残差（可选 nin_shortcut）→ GroupNorm+SiLU →
//! conv3d → 相加）与 downsample → GroupNorm+SiLU → conv_out → quant_conv
//! （1×1×1 点卷积 = 线性层）→ 后验 split → 取 mean → [plane, C] 转置为
//! [C, plane] → 按 latents_mean/std 归一化一次 → [C, L, H/16, W/16]。
//!
//! - 仅支持 `EncodeMode::Mean`（管线只使用 Mean）；`Sample { seed }` 需要
//!   逐元素 mean + std·noise 内核，未列入当前 30 个媒体内核，显式报错。
//!
//! TP4 按卷积输出通道切分；NVLink 广播输入，四卡直接写根卡互不相交的输出通道。

use crate::error::{Error, Result};
use crate::vae::gpu::VideoEncodePlan;
use crate::vae::gpu::device::{DevTensor, VaeDevice};
use crate::vae::latent::LatentStats;
use crate::vae::video::{EncodeMode, VideoEncoderConfig, VideoEncoderWeights};
use crate::vae::{PIXEL_MEAN, PIXEL_STD};

use super::mesh::Mesh;
use crate::runtime::events::Fence;
use crate::vae::abi::{self, H3rtMediaConv3dCausalDesc};
struct GConv {
    weight: DevTensor,
    bias: DevTensor,
}

struct GResBlock {
    conv1: Vec<GConv>,
    conv2: Vec<GConv>,
    norm1_w: DevTensor,
    norm1_b: DevTensor,
    norm2_w: DevTensor,
    norm2_b: DevTensor,
    nin: Option<GConv>,
}

struct GLevel {
    blocks: Vec<GResBlock>,
    downsample: Option<Vec<GConv>>,
}

/// 视频 VAE 编码器（GPU 会话 + 已上传权重）。
pub struct VideoEncoderGpu {
    config: VideoEncoderConfig,
    latent_mean: DevTensor,
    latent_std: DevTensor,
    pixel_mean: DevTensor,
    pixel_std: DevTensor,
    conv_in: Vec<GConv>,
    levels: Vec<GLevel>,
    norm_out_w: DevTensor,
    norm_out_b: DevTensor,
    conv_out: Vec<GConv>,
    quant_conv: GConv,
    mesh: Option<Mesh>,
    dev: VaeDevice,
}

impl VideoEncoderGpu {
    /// 建会话并上传全部视频编码器权重（偏置/归一化/像素常量保持 FP32）。
    pub fn new(
        device_id: i32,
        weights: &VideoEncoderWeights,
        config: VideoEncoderConfig,
        stats: &LatentStats,
    ) -> Result<Self> {
        Self::build(device_id, weights, config, stats, false)
    }
    /// 逻辑 0..3，因果卷积权重按输出通道四分；通道数不能整除四时拒绝。
    pub fn new_tp4(
        weights: &VideoEncoderWeights,
        config: VideoEncoderConfig,
        stats: &LatentStats,
    ) -> Result<Self> {
        Self::build(0, weights, config, stats, true)
    }
    fn build(
        device_id: i32,
        weights: &VideoEncoderWeights,
        config: VideoEncoderConfig,
        stats: &LatentStats,
        tp: bool,
    ) -> Result<Self> {
        config.check()?;
        if stats.mean.len() != config.latent_channels || stats.std.len() != config.latent_channels {
            return Err(Error::shape(format!(
                "视频 latent 统计长度 {} / {} 应为 {}",
                stats.mean.len(),
                stats.std.len(),
                config.latent_channels
            )));
        }
        let dev = VaeDevice::new(device_id)?;
        let upload_point = |prefix: &str, pair: &(Vec<f32>, Vec<f32>)| -> Result<GConv> {
            Ok(GConv {
                weight: dev.upload_f16(&format!("{prefix}.weight"), &pair.0)?,
                bias: dev.upload_f32(&format!("{prefix}.bias"), &pair.1)?,
            })
        };
        let mesh = tp.then(|| Mesh::new(&dev)).transpose()?;
        let devices = mesh
            .as_ref()
            .map_or_else(|| vec![&dev], |m| m.devices(&dev).to_vec());
        let upload_conv = |name: &str, pair: &(Vec<f32>, Vec<f32>)| -> Result<Vec<GConv>> {
            let n = devices.len();
            let rows = pair.1.len();
            if rows == 0 || rows % n != 0 || pair.0.len() % (rows * 27) != 0 {
                return Err(Error::shape(format!("{name} 卷积分片形状非法")));
            }
            let mut slices = Vec::new();
            for (r, d) in devices.iter().enumerate() {
                d.bind()?;
                slices.push(GConv {
                    weight: d.upload_f16(
                        name,
                        &pair.0[r * pair.0.len() / n..(r + 1) * pair.0.len() / n],
                    )?,
                    bias: d.upload_f32(name, &pair.1[r * rows / n..(r + 1) * rows / n])?,
                });
            }
            dev.bind()?;
            Ok(slices)
        };
        let mut levels = Vec::with_capacity(weights.levels.len());
        for (level_index, level) in weights.levels.iter().enumerate() {
            let mut blocks = Vec::with_capacity(level.blocks.len());
            for (block_index, block) in level.blocks.iter().enumerate() {
                let p = format!("encoder.down.{level_index}.block.{block_index}");
                blocks.push(GResBlock {
                    conv1: upload_conv(&format!("{p}.conv1"), &block.conv1)?,
                    conv2: upload_conv(&format!("{p}.conv2"), &block.conv2)?,
                    norm1_w: dev.upload_f32(&format!("{p}.norm1.weight"), &block.norm1.0)?,
                    norm1_b: dev.upload_f32(&format!("{p}.norm1.bias"), &block.norm1.1)?,
                    norm2_w: dev.upload_f32(&format!("{p}.norm2.weight"), &block.norm2.0)?,
                    norm2_b: dev.upload_f32(&format!("{p}.norm2.bias"), &block.norm2.1)?,
                    nin: match &block.nin_shortcut {
                        Some(pair) => Some(upload_point(&format!("{p}.nin_shortcut"), pair)?),
                        None => None,
                    },
                });
            }
            let downsample = match &level.downsample {
                Some(pair) => Some(upload_conv(
                    &format!("encoder.down.{level_index}.downsample.conv"),
                    pair,
                )?),
                None => None,
            };
            levels.push(GLevel { blocks, downsample });
        }
        Ok(Self {
            latent_mean: dev.upload_f32("latents_mean", &stats.mean)?,
            latent_std: dev.upload_f32("latents_std", &stats.std)?,
            pixel_mean: dev.upload_f32("pixel_mean", &PIXEL_MEAN)?,
            pixel_std: dev.upload_f32("pixel_std", &PIXEL_STD)?,
            conv_in: upload_conv("encoder.conv_in", &weights.conv_in)?,
            levels,
            norm_out_w: dev.upload_f32("encoder.norm_out.weight", &weights.norm_out.0)?,
            norm_out_b: dev.upload_f32("encoder.norm_out.bias", &weights.norm_out.1)?,
            conv_out: upload_conv("encoder.conv_out", &weights.conv_out)?,
            quant_conv: upload_point("quant_conv", &weights.quant_conv)?,
            mesh,
            dev,
            config,
        })
    }

    /// 静图编码：`picture` [H, W, 3] f32 [0, 1] → [C, 1, H/16, W/16] 归一化 latent。
    pub fn encode_picture(
        &mut self,
        picture: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        if picture.len() != height * width * 3 {
            return Err(Error::shape(format!(
                "静图 {} 值 ≠ {width}×{height}×3",
                picture.len()
            )));
        }
        let plan = VideoEncodePlan::new_picture(&self.config, height, width)?;
        self.run_plan(&plan, picture, height, width)
    }

    /// 剪辑编码：`pixels` [F, H, W, 3] f32 [0, 1]，Mean 模式 →
    /// [C, L, H/16, W/16] 归一化 latent（$L=\lceil F/17\rceil·5-3$）。
    ///
    /// 错误条件：形状不符；`EncodeMode::Sample` 在设备路径不受支持（需要
    /// 逐元素 mean + std·noise 内核）。
    pub fn encode_clip(
        &mut self,
        pixels: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        mode: &EncodeMode,
    ) -> Result<Vec<f32>> {
        if matches!(mode, EncodeMode::Sample { .. }) {
            return Err(Error::spec(
                "视频 VAE GPU 编码仅支持 EncodeMode::Mean：Sample 需要 mean + std·noise 逐元素内核（当前 30 个媒体内核未包含），未提供生产 CPU 回退",
            ));
        }
        if frames == 0 || pixels.len() != frames * height * width * 3 {
            return Err(Error::shape(format!(
                "剪辑数据 {} 值 ≠ {frames} 帧 {width}×{height}×3",
                pixels.len()
            )));
        }
        let plan = VideoEncodePlan::new_clip(&self.config, frames, height, width)?;
        self.run_plan(&plan, pixels, height, width)
    }

    fn run_plan(
        &mut self,
        plan: &VideoEncodePlan,
        pixels: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        let config = &self.config;
        let dev = &self.dev;
        let (latent_h, latent_w) = (plan.latent_h, plan.latent_w);
        let latent_channels = config.latent_channels;
        let groups = config.group_norm_groups;
        let eps = config.norm_epsilon;
        let dist = config.dist_channels;
        let total_plane = plan.latent_frames * latent_h * latent_w;
        let max_t = plan.clips.iter().map(|c| c.want).max().unwrap();
        // 取逐 level 的真实峰值，避免把末层 1024 通道乘以输入全分辨率。
        let mut max_elems = max_t * height * width * config.in_channels;
        let (mut nt, mut nh, mut nw, mut si) = (max_t, height, width, 0);
        for level in &config.levels {
            for &(a, b) in &level.blocks {
                max_elems = max_elems.max(nt * nh * nw * a.max(b));
            }
            if level.downsample {
                nt = nt.div_ceil(config.temporal_strides[si]);
                si += 1;
                nh = nh.div_ceil(2);
                nw = nw.div_ceil(2);
            }
        }
        max_elems = max_elems.max(nt * nh * nw * dist);
        let devices = self
            .mesh
            .as_ref()
            .map_or_else(|| vec![dev], |m| m.devices(dev).to_vec());
        let ready = Fence::new(dev.session())?;
        let mut inputs = Vec::new();
        for d in devices.iter().skip(1) {
            d.bind()?;
            inputs.push((
                d.alloc("VAE TP4 conv 输入", max_elems * 2)?,
                Fence::new(d.session())?,
            ));
        }
        dev.bind()?;
        let conv = |x: &DevTensor,
                    slices: &[GConv],
                    out: &DevTensor,
                    t: usize,
                    h: usize,
                    w: usize,
                    cin: usize,
                    cout: usize,
                    taps: usize,
                    ts: usize,
                    ss: usize|
         -> Result<()> {
            let n = devices.len();
            let local = cout / n;
            let bytes = t * h * w * cin * 2;
            if slices.len() != n
                || cout % n != 0
                || bytes > x.len()
                || t.div_ceil(ts) * h.div_ceil(ss) * w.div_ceil(ss) * cout * 2 > out.len()
            {
                return Err(Error::shape("卷积输入、输出容量或分片不符"));
            }
            ready.record(dev.compute())?;
            for (r, (d, b)) in devices.iter().zip(slices).enumerate() {
                if b.weight.len() != local * cin * 27 * 2 || b.bias.len() != local * 4 {
                    return Err(Error::shape("卷积权重形状与输入不符"));
                }
                d.bind()?;
                let input = if r == 0 {
                    x
                } else {
                    ready.wait(d.compute())?;
                    let tmp = &inputs[r - 1].0;
                    d.copy_d2d("TP4 conv NVLink 广播", tmp, 0, x, 0, bytes)?;
                    tmp
                };
                let desc = H3rtMediaConv3dCausalDesc {
                    x: input.ptr(),
                    weight: b.weight.ptr(),
                    bias: b.bias.ptr().cast(),
                    out: out.mut_ptr(),
                    t: t as i32,
                    h: h as i32,
                    w: w as i32,
                    cin: cin as i32,
                    cout: local as i32,
                    taps: taps as i32,
                    time_stride: ts as i32,
                    spatial_stride: ss as i32,
                    stream: d.compute().0.cast(),
                };
                let st = unsafe {
                    abi::h3rt_media_conv3d_shard_fp16(&desc, cout as i32, (r * local) as i32)
                };
                if st != abi::H3RT_OK {
                    return Err(abi::status_error(st, "VAE conv TP4"));
                }
                if r > 0 {
                    inputs[r - 1].1.record(d.compute())?;
                }
            }
            dev.bind()?;
            for (_, done) in &inputs {
                done.wait(dev.compute())?;
            }
            Ok(())
        };
        let max_pixels = max_t * height * width * 3;

        let pixel_buf = dev.alloc("pixels_fp16", max_pixels * 2)?;
        let normalized_pixels = dev.alloc("pixels_norm", max_pixels * 2)?;
        let cur = dev.alloc("encoder_cur", max_elems * 2)?;
        let normed = dev.alloc("encoder_normed", max_elems * 2)?;
        let conv_tmp = dev.alloc("encoder_conv", max_elems * 2)?;
        let residual = dev.alloc("encoder_residual", max_elems * 2)?;
        let posterior = dev.alloc("posterior_mean", total_plane * latent_channels * 2)?;
        let clip_mean = dev.alloc("clip_mean", total_plane * latent_channels * 2)?;
        let clip_std = dev.alloc("clip_std", total_plane * latent_channels * 2)?;

        let mut run: Result<()> = Ok(());
        for clip in &plan.clips {
            let step = (|| -> Result<()> {
                let want = clip.want;
                let plane = height * width * 3;
                if clip.source_frames.len() != want {
                    return Err(Error::shape("编码剪辑 source_frames 长度不符"));
                }
                let mut clip_pixels = Vec::with_capacity(want * plane);
                for &source in &clip.source_frames {
                    clip_pixels.extend_from_slice(&pixels[source * plane..(source + 1) * plane]);
                }
                if clip.index > 0 {
                    dev.sync_compute()?;
                }
                dev.upload_into_f16("pixels_clip", &pixel_buf, &clip_pixels)?;
                dev.pixel_norm(
                    &pixel_buf,
                    &normalized_pixels,
                    want * plane,
                    &self.pixel_mean,
                    &self.pixel_std,
                )?;
                let (mut t, mut h, mut w) = (want, height, width);
                let mut cin = config.in_channels;
                let cout0 = config.levels[0].blocks[0].1;
                conv(
                    &normalized_pixels,
                    &self.conv_in,
                    &cur,
                    t,
                    h,
                    w,
                    cin,
                    cout0,
                    clip.taps,
                    1,
                    1,
                )?;
                cin = cout0;
                let mut stride_index = 0usize;
                for (level_gpu, level_cfg) in self.levels.iter().zip(config.levels.iter()) {
                    for (block, &(_, output)) in
                        level_gpu.blocks.iter().zip(level_cfg.blocks.iter())
                    {
                        dev.group_norm_silu(
                            &cur,
                            &block.norm1_w,
                            &block.norm1_b,
                            &normed,
                            t,
                            h,
                            w,
                            cin,
                            groups,
                            eps,
                        )?;
                        conv(
                            &normed,
                            &block.conv1,
                            &conv_tmp,
                            t,
                            h,
                            w,
                            cin,
                            output,
                            clip.taps,
                            1,
                            1,
                        )?;
                        match &block.nin {
                            Some(nin) => dev.linear(
                                &cur,
                                &nin.weight,
                                Some(&nin.bias),
                                &residual,
                                t * h * w,
                                cin,
                                output,
                            )?,
                            None => dev.copy_d2d(
                                "residual",
                                &residual,
                                0,
                                &cur,
                                0,
                                t * h * w * cin * 2,
                            )?,
                        }
                        dev.group_norm_silu(
                            &conv_tmp,
                            &block.norm2_w,
                            &block.norm2_b,
                            &normed,
                            t,
                            h,
                            w,
                            output,
                            groups,
                            eps,
                        )?;
                        conv(
                            &normed,
                            &block.conv2,
                            &cur,
                            t,
                            h,
                            w,
                            output,
                            output,
                            clip.taps,
                            1,
                            1,
                        )?;
                        dev.add(&cur, &residual, &cur, t * h * w * output)?;
                        cin = output;
                    }
                    if let Some(down) = &level_gpu.downsample {
                        let time_stride = config.temporal_strides[stride_index];
                        stride_index += 1;
                        conv(
                            &cur,
                            down,
                            &conv_tmp,
                            t,
                            h,
                            w,
                            cin,
                            cin,
                            clip.taps,
                            time_stride,
                            2,
                        )?;
                        t = (t - 1) / time_stride + 1;
                        h = (h - 1) / 2 + 1;
                        w = (w - 1) / 2 + 1;
                        let elems = t * h * w * cin;
                        dev.copy_d2d("downsample", &cur, 0, &conv_tmp, 0, elems * 2)?;
                    }
                }
                dev.group_norm_silu(
                    &cur,
                    &self.norm_out_w,
                    &self.norm_out_b,
                    &normed,
                    t,
                    h,
                    w,
                    cin,
                    groups,
                    eps,
                )?;
                conv(
                    &normed,
                    &self.conv_out,
                    &conv_tmp,
                    t,
                    h,
                    w,
                    cin,
                    dist,
                    clip.taps,
                    1,
                    1,
                )?;
                let latent_plane = t * h * w;
                dev.linear(
                    &conv_tmp,
                    &self.quant_conv.weight,
                    Some(&self.quant_conv.bias),
                    &residual,
                    latent_plane,
                    dist,
                    dist,
                )?;
                dev.posterior_split(
                    &residual,
                    &clip_mean,
                    &clip_std,
                    latent_plane,
                    latent_channels,
                    dist,
                )?;
                if latent_plane != clip.latent_frames * latent_h * latent_w {
                    return Err(Error::spec(format!(
                        "编码剪辑 {} 产出 {latent_plane} 个 latent 位置，期望 {}×{latent_h}×{latent_w}",
                        clip.index, clip.latent_frames
                    )));
                }
                Ok(())
            })();
            if let Err(error) = step {
                run = Err(error);
                break;
            }
            // 把本剪辑 mean 写入总 posterior 的对应行区间（[plane, C] 连续）。
            // 全局行偏移 = 该剪辑首 latent 帧 × latent_h × latent_w。
            let frame_start = plan.clips[..clip.index]
                .iter()
                .map(|c| c.latent_frames)
                .sum::<usize>();
            let row_offset = frame_start * latent_h * latent_w;
            let bytes = clip.latent_frames * latent_h * latent_w * latent_channels * 2;
            if let Err(error) = dev.copy_d2d(
                "posterior_concat",
                &posterior,
                row_offset * latent_channels * 2,
                &clip_mean,
                0,
                bytes,
            ) {
                run = Err(error);
                break;
            }
        }
        let result = if let Err(error) = run {
            Err(error)
        } else {
            let transposed =
                dev.alloc("posterior_channel_first", total_plane * latent_channels * 2)?;
            let normalized = dev.alloc("latent_normalized", total_plane * latent_channels * 2)?;
            dev.transpose_plane_channel(&posterior, &transposed, total_plane, latent_channels)?;
            dev.channel_scale(
                &transposed,
                &self.latent_mean,
                &self.latent_std,
                &normalized,
                total_plane * latent_channels,
                latent_channels,
                total_plane,
                true,
            )?;
            dev.download_f16("encoded_video_latent", &normalized)
        };
        let synced = self
            .mesh
            .as_ref()
            .map_or_else(|| dev.sync_compute(), |m| m.drain(dev));
        let values = result?;
        synced?;
        Ok(values)
    }
}

// ---------------------------------------------------------------------------
// 管线 VAE 后端抽象实现（pipeline::execute trait；sm70）
// ---------------------------------------------------------------------------

impl crate::pipeline::execute::VideoEncoding for VideoEncoderGpu {
    fn encode_picture(&mut self, picture: &[f32], height: usize, width: usize) -> Result<Vec<f32>> {
        VideoEncoderGpu::encode_picture(self, picture, height, width)
    }

    fn encode_clip(
        &mut self,
        pixels: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        mode: &EncodeMode,
    ) -> Result<Vec<f32>> {
        VideoEncoderGpu::encode_clip(self, pixels, frames, height, width, mode)
    }
}
