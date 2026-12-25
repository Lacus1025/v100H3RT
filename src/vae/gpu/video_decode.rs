//! 视频 VAE 解码器的 GPU 执行（`sm70`）。
//!
//! 与 `src/vae/video.rs` 的 `VideoDecoder::decode_tiled` 同构：
//! latent 反归一化一次 → 按 `VideoDecodePlan` 逐时间片、逐空间 tile 做
//! ViT 前向（post_quant → x_embedder → register/零 token → 36 块
//! RMSNorm/QKV/Q-K 原地 Norm+RoPE/双向注意力/to_out/门控残差/FFN →
//! LayerNorm → proj_out）→ unpatchify 空间融合 → 时间片重叠线性融合 +
//! 像素映射 → 通道优先 [3, F, H, W]。
//!
//! 权重：沿用主机参考 `VideoDecoderWeights::from_index` 的键与形状校验，
//! 线性权重与块内偏置受检转 FP16；归一化、门控和块外偏置保持 FP32。所有临时张量在一次 `decode_each_chunk` 调用内分配，结束
//! 前同步计算流后再回收。
//!
//! 分块读回对照见 tests/vae.rs 的 video_gpu_tiled_readback_matches_reference。

use crate::error::{Error, Result};
use crate::vae::gpu::VideoDecodePlan;
use crate::vae::gpu::device::{DevTensor, VaeDevice};
use crate::vae::latent::LatentStats;
use crate::vae::video::{VideoDecoderConfig, VideoDecoderWeights, VideoFrames};
use crate::vae::{CHUNK_FRAMES, FRAME_OVERLAP, PIXEL_MEAN, PIXEL_STD, SPATIAL_RATIO};

use super::mesh::Mesh;
use crate::ops::linear::{add_bias, linear};
use crate::runtime::events::Fence;

// QKV 按 [head,3,D] 整头分段；w1 的 gate/up 两段分别取行，输出投影按列切。
fn shard(
    v: &[f32],
    rows: usize,
    cols: usize,
    parts: usize,
    r: usize,
    n: usize,
) -> Result<Vec<f32>> {
    if v.len() != rows * cols
        || (parts == 0 && cols % n != 0)
        || (parts != 0 && rows % (parts * n) != 0)
    {
        return Err(Error::shape("VAE ViT 分片维度不符"));
    }
    if parts == 0 {
        return Ok(v
            .chunks_exact(cols)
            .flat_map(|row| row[r * cols / n..(r + 1) * cols / n].iter().copied())
            .collect());
    }
    let size = v.len() / parts;
    Ok(v.chunks_exact(size)
        .flat_map(|part| part[r * size / n..(r + 1) * size / n].iter().copied())
        .collect())
}
struct LocalBlock {
    to_qkv_w: DevTensor,
    to_qkv_b: DevTensor,
    to_out_w: DevTensor,
    w1_w: DevTensor,
    w1_b: DevTensor,
    w2_w: DevTensor,
}
struct Work {
    input: DevTensor,
    qkv: DevTensor,
    attn: DevTensor,
    expanded: DevTensor,
    activated: DevTensor,
    delta: DevTensor,
    angles: DevTensor,
    ready: Fence,
}
struct GBlock {
    norm1: DevTensor,
    norm2: DevTensor,
    scale1: DevTensor,
    scale2: DevTensor,
    local: Vec<LocalBlock>,
    to_out_b: DevTensor,
    w2_b: DevTensor,
}

/// 解码出的一个时间片（像素映射后的 f32 平面 [3, frames, H, W]）。
#[derive(Clone, Debug)]
pub struct DecodedVideoChunk {
    /// 本片在输出中的首像素帧（全局帧序）。
    pub first_frame: usize,
    /// 本片输出像素帧数。
    pub frames: usize,
    /// 通道优先平面 `[3, frames, H, W]`，f32 [0, 1]。
    pub planes: Vec<f32>,
}

/// 视频 VAE 解码器（GPU 会话 + 已上传权重）。
pub struct VideoDecoderGpu {
    config: VideoDecoderConfig,
    tile_size: usize,
    overlap_min: usize,
    latent_mean: DevTensor,
    latent_std: DevTensor,
    pixel_mean: DevTensor,
    pixel_std: DevTensor,
    post_quant_w: DevTensor,
    post_quant_b: DevTensor,
    x_embedder_w: DevTensor,
    x_embedder_b: DevTensor,
    tail_tokens: DevTensor,
    norm_out_w: DevTensor,
    norm_out_b: DevTensor,
    proj_out_w: DevTensor,
    proj_out_b: DevTensor,
    blocks: Vec<GBlock>,
    mesh: Option<Mesh>,
    // Rust 按声明顺序析构；所有 DeviceBuf 必须先于会话释放。
    dev: VaeDevice,
}

impl VideoDecoderGpu {
    /// 建会话并上传全部视频解码器权重。
    ///
    /// `stats` 为 latent 归一化统计（`latents_mean/std`）。
    /// 错误条件：配置不自洽；tile 几何非法；权重/统计含非有限或超 FP16
    /// 上界；显存申请失败（错误带张量名与字节数）。
    pub fn new(
        device_id: i32,
        weights: &VideoDecoderWeights,
        config: VideoDecoderConfig,
        stats: &LatentStats,
        tile_size: usize,
        overlap_min: usize,
    ) -> Result<Self> {
        Self::build(
            device_id,
            weights,
            config,
            stats,
            tile_size,
            overlap_min,
            false,
            None,
        )
    }
    /// 在逻辑 0..3 上分片上传 ViT；头数须整除四，根卡完成拼接，输出布局与单卡相同。
    pub fn new_tp4(
        weights: &VideoDecoderWeights,
        config: VideoDecoderConfig,
        stats: &LatentStats,
        tile_size: usize,
        overlap_min: usize,
    ) -> Result<Self> {
        Self::build(
            0,
            weights,
            config,
            stats,
            tile_size,
            overlap_min,
            true,
            None,
        )
    }
    pub(crate) fn build(
        device_id: i32,
        weights: &VideoDecoderWeights,
        config: VideoDecoderConfig,
        stats: &LatentStats,
        tile_size: usize,
        overlap_min: usize,
        tp: bool,
        pack: Option<&crate::weights::stream_pack::Key>,
    ) -> Result<Self> {
        config.check()?;
        if config.heads == 0 || (tp && config.heads % 4 != 0) {
            return Err(Error::spec("ViT 头数无法均分"));
        }
        crate::vae::check_tile_geometry(tile_size, overlap_min)?;
        if stats.mean.len() != config.latent_channels || stats.std.len() != config.latent_channels {
            return Err(Error::shape(format!(
                "视频 latent 统计长度 {} / {} 应为 {}",
                stats.mean.len(),
                stats.std.len(),
                config.latent_channels
            )));
        }
        let dev = VaeDevice::new(device_id)?;
        let mesh = tp.then(|| Mesh::new(&dev)).transpose()?;
        let devices = mesh
            .as_ref()
            .map_or_else(|| vec![&dev], |m| m.devices(&dev).to_vec());
        let n = devices.len();
        let dim = config.dim;
        let suffix = config.registers + 1;
        let mut tail = Vec::with_capacity(suffix * dim);
        if weights.register_tokens.len() < config.registers * dim {
            return Err(Error::shape("register_tokens 元素数不足"));
        }
        tail.extend_from_slice(&weights.register_tokens[..config.registers * dim]);
        tail.resize(suffix * dim, 0.0);
        let mut packs = (0..n)
            .map(|rank| pack.map(|key| key.open(rank)).transpose())
            .collect::<Result<Vec<_>>>()?;
        let mut blocks = Vec::with_capacity(weights.blocks.len());
        for (index, block) in weights.blocks.iter().enumerate() {
            let p = |name: &str| format!("decoder.blocks.{index}.{name}");
            // 只在 CPU 并行打包本层，设备提交仍由 driver 线程统一执行。
            let local = std::thread::scope(|scope| -> Result<Vec<LocalBlock>> {
                let tasks: Vec<_> = packs
                    .iter_mut()
                    .enumerate()
                    .map(|(r, pack)| {
                        scope.spawn(move || -> Result<[Vec<u8>; 6]> {
                            let mut part = |name: &str,
                                            v: &[f32],
                                            rows: usize,
                                            cols: usize,
                                            parts|
                             -> Result<Vec<u8>> {
                                if let Some(reader) = pack.as_mut().filter(|x| x.reading()) {
                                    if v.len() != rows * cols || v.len() % n != 0 {
                                        return Err(Error::shape("VAE 包形状不符"));
                                    }
                                    let mut bytes = vec![0; v.len() / n * 2];
                                    reader.read(&mut bytes)?;
                                    return Ok(bytes);
                                }
                                let bytes = crate::vae::abi::f32_slice_to_f16_bytes_checked(
                                    &p(name),
                                    &shard(v, rows, cols, parts, r, n)?,
                                )?;
                                if let Some(writer) = pack.as_mut() {
                                    writer.write(&bytes)?;
                                }
                                Ok(bytes)
                            };
                            Ok([
                                part("to_qkv.weight", &block.to_qkv.0, 3 * dim, dim, 1)?,
                                part("to_qkv.bias", &block.to_qkv.1, 3 * dim, 1, 1)?,
                                part("to_out.weight", &block.to_out.0, dim, dim, 0)?,
                                part("w1.weight", &block.w1.0, 8 * dim, dim, 2)?,
                                part("w1.bias", &block.w1.1, 8 * dim, 1, 2)?,
                                part("w2.weight", &block.w2.0, dim, 4 * dim, 0)?,
                            ])
                        })
                    })
                    .collect();
                let mut local = Vec::new();
                for (d, job) in devices.iter().zip(tasks) {
                    let [qw, qb, ow, w1, b1, w2] = job
                        .join()
                        .map_err(|_| Error::other("VAE TP4 分片线程异常"))??;
                    d.bind()?;
                    local.push(LocalBlock {
                        to_qkv_w: d.upload_bytes(&p("to_qkv.weight"), &qw)?,
                        to_qkv_b: d.upload_bytes(&p("to_qkv.bias"), &qb)?,
                        to_out_w: d.upload_bytes(&p("to_out.weight"), &ow)?,
                        w1_w: d.upload_bytes(&p("w1.weight"), &w1)?,
                        w1_b: d.upload_bytes(&p("w1.bias"), &b1)?,
                        w2_w: d.upload_bytes(&p("w2.weight"), &w2)?,
                    });
                }
                Ok(local)
            })?;
            dev.bind()?;
            blocks.push(GBlock {
                norm1: dev.upload_f32(&p("norm1"), &block.norm1)?,
                norm2: dev.upload_f32(&p("norm2"), &block.norm2)?,
                scale1: dev.upload_f32(&p("scale1"), &block.scale1)?,
                scale2: dev.upload_f32(&p("scale2"), &block.scale2)?,
                local,
                to_out_b: dev.upload_f16(&p("to_out.bias"), &block.to_out.1)?,
                w2_b: dev.upload_f16(&p("w2.bias"), &block.w2.1)?,
            });
        }
        for p in packs.into_iter().flatten() {
            p.finish()?;
        }
        Ok(Self {
            latent_mean: dev.upload_f32("latents_mean", &stats.mean)?,
            latent_std: dev.upload_f32("latents_std", &stats.std)?,
            pixel_mean: dev.upload_f32("pixel_mean", &PIXEL_MEAN)?,
            pixel_std: dev.upload_f32("pixel_std", &PIXEL_STD)?,
            post_quant_w: dev.upload_f16("post_quant.weight", &weights.post_quant.0)?,
            post_quant_b: dev.upload_f32("post_quant.bias", &weights.post_quant.1)?,
            x_embedder_w: dev.upload_f16("x_embedder.weight", &weights.x_embedder.0)?,
            x_embedder_b: dev.upload_f32("x_embedder.bias", &weights.x_embedder.1)?,
            tail_tokens: dev.upload_f16("register_tokens", &tail)?,
            norm_out_w: dev.upload_f32("norm_out.weight", &weights.norm_out.0)?,
            norm_out_b: dev.upload_f32("norm_out.bias", &weights.norm_out.1)?,
            proj_out_w: dev.upload_f16("proj_out.weight", &weights.proj_out.0)?,
            proj_out_b: dev.upload_f32("proj_out.bias", &weights.proj_out.1)?,
            blocks,
            mesh,
            dev,
            config,
            tile_size,
            overlap_min,
        })
    }

    /// 解码计划（供调用方预估分块数与输出帧数，不触碰设备）。
    pub fn plan(&self, shape: [usize; 4]) -> Result<VideoDecodePlan> {
        let [_, frames, latent_h, latent_w] = self.check_shape(shape)?;
        VideoDecodePlan::build(
            &self.config,
            frames,
            latent_h,
            latent_w,
            self.tile_size,
            self.overlap_min,
        )
    }

    fn check_shape(&self, shape: [usize; 4]) -> Result<[usize; 4]> {
        let [channels, frames, latent_h, latent_w] = shape;
        if channels != self.config.latent_channels || frames == 0 || latent_h == 0 || latent_w == 0
        {
            return Err(Error::shape(format!(
                "视频 latent 形状 {shape:?} 与解码器（{} 通道）不符或为空",
                self.config.latent_channels
            )));
        }
        Ok(shape)
    }

    /// 逐时间片解码：每片完成后把本片输出的像素映射 f32 平面交给 `on_chunk`
    /// （全局首帧 + 帧数 + [3, frames, H, W]），供上层有界队列异步封装。
    ///
    /// 形状/单位：`latent` 为已归一化 [C, F, H/16, W/16] f32；像素 [0, 1]。
    /// 所有权：`latent` 只读借用；每片数据独立分配交给回调。
    /// 错误条件：形状不符；元素数不符；设备错误（带内核名）；回调返回错误
    /// （停止提交后续片并同步在途工作后返回）。
    /// 返回：实际输出像素帧数（= 计划 `pixel_frames`）。
    pub fn decode_each_chunk<F>(
        &mut self,
        latent: &[f32],
        shape: [usize; 4],
        on_chunk: &mut F,
    ) -> Result<usize>
    where
        F: FnMut(DecodedVideoChunk) -> Result<()>,
    {
        let [channels, frames, latent_h, latent_w] = self.check_shape(shape)?;
        let expected = channels * frames * latent_h * latent_w;
        if latent.len() != expected {
            return Err(Error::shape(format!(
                "视频 latent 数据 {} 值 ≠ 形状 {shape:?} 的元素数 {expected}",
                latent.len()
            )));
        }
        let config = self.config;
        let plan = VideoDecodePlan::build(
            &config,
            frames,
            latent_h,
            latent_w,
            self.tile_size,
            self.overlap_min,
        )?;
        let pixel_h = latent_h * SPATIAL_RATIO;
        let pixel_w = latent_w * SPATIAL_RATIO;
        let plane = pixel_h * pixel_w;
        let dim = config.dim;
        let ffn = 4 * dim;
        let features = config.patch_features();
        let suffix = config.registers + 1;
        let eps = config.norm_epsilon;
        let pairs = config.rope_pairs();
        let scale = 1.0f32 / (config.head_dim as f32).sqrt();
        let dev = &self.dev;
        let devices = self
            .mesh
            .as_ref()
            .map_or_else(|| vec![dev], |m| m.devices(dev).to_vec());
        let n = devices.len();
        let inner = dim / n;
        let local_ffn = ffn / n;
        dev.bind()?;
        let max_count = plan.chunks[0].count;
        let max_canvas_frames = plan.chunks.iter().map(|c| c.canvas_frames).max().unwrap();
        let max_patches = max_count * plan.tiles.tile_h * plan.tiles.tile_w;
        let tile_tokens = plan.tile_tokens;
        let tokens = tile_tokens;
        let tiles_total = plan.tiles.tile_count();
        let tiles_y = plan.tiles.rows.starts.len();
        let tiles_x = plan.tiles.cols.starts.len();

        // 设备输入与计划常量。
        let latent_d = dev.upload_f16("latent", latent)?;
        let denorm = dev.alloc("latent_denorm", latent.len() * 2)?;
        dev.channel_scale(
            &latent_d,
            &self.latent_mean,
            &self.latent_std,
            &denorm,
            latent.len(),
            channels,
            frames * latent_h * latent_w,
            false,
        )?;

        debug_assert_eq!(plan.angles.len(), tokens * pairs);
        let row_starts = dev.upload_i32("row_starts", &plan.tiles.row_starts_i32())?;
        let col_starts = dev.upload_i32("col_starts", &plan.tiles.col_starts_i32())?;
        let row_overlaps = if tiles_y > 1 {
            Some(dev.upload_i32("row_overlaps", &plan.tiles.row_overlaps_i32())?)
        } else {
            None
        };
        let col_overlaps = if tiles_x > 1 {
            Some(dev.upload_i32("col_overlaps", &plan.tiles.col_overlaps_i32())?)
        } else {
            None
        };

        // 工作区（一次分配、逐片复用；结束同步后统一释放）。
        let gather = dev.alloc("tile_gather", max_patches * channels * 2)?;
        let post_quant = dev.alloc("post_quant", max_patches * channels * 2)?;
        let residual = dev.alloc("residual", tokens * dim * 2)?;
        let normalized = dev.alloc("normalized", tokens * dim * 2)?;
        let mut work = Vec::new();
        for d in &devices {
            d.bind()?;
            work.push(Work {
                input: d.alloc("input", tokens * dim * 2)?,
                qkv: d.alloc("qkv", tokens * 3 * inner * 2)?,
                attn: d.alloc("attention", tokens * inner * 2)?,
                expanded: d.alloc("expanded", tokens * local_ffn * 4)?,
                activated: d.alloc("activated", tokens * local_ffn * 2)?,
                delta: d.alloc("delta", tokens * dim * 2)?,
                angles: d.upload_f32("rope_angles", &plan.angles)?,
                ready: Fence::new(d.session())?,
            });
        }
        dev.bind()?;
        let input_ready = Fence::new(dev.session())?;
        let deltas: Vec<_> = work.iter().map(|w| &w.delta).collect();
        let projected_tile = dev.alloc("projected_tile", tokens * features * 2)?;
        let projected_all = dev.alloc("projected_all", tiles_total * tile_tokens * features * 2)?;
        let canvas = dev.alloc("canvas", 3 * max_canvas_frames * plane * 2)?;
        let overlap = dev.alloc("overlap", 3 * FRAME_OVERLAP * plane * 2)?;
        let out_planes = dev.alloc("out_planes", 3 * plan.pixel_frames * plane * 2)?;

        let mut out_offset = 0usize;
        let mut result: Result<()> = Ok(());
        for (chunk_index, chunk) in plan.chunks.iter().enumerate() {
            let patches = chunk.count * plan.tiles.tile_h * plan.tiles.tile_w;
            if patches != max_patches {
                result = Err(Error::spec(format!(
                    "解码片 {chunk_index} token 数 {patches} 与工作区规划 {max_patches} 不符"
                )));
                break;
            }
            // 逐 tile：收集 → ViT → 投影行写入 tile 槽位。
            for (ty, &start_y_px) in plan.tiles.rows.starts.iter().enumerate() {
                for (tx, &start_x_px) in plan.tiles.cols.starts.iter().enumerate() {
                    let tile_index = ty * tiles_x + tx;
                    let step = (|| -> Result<()> {
                        dev.tile_gather(
                            &denorm,
                            &gather,
                            channels,
                            frames,
                            latent_h,
                            latent_w,
                            plan.tiles.tile_h,
                            plan.tiles.tile_w,
                            start_y_px / SPATIAL_RATIO,
                            start_x_px / SPATIAL_RATIO,
                            chunk.first,
                            chunk.count,
                        )?;
                        dev.linear(
                            &gather,
                            &self.post_quant_w,
                            Some(&self.post_quant_b),
                            &post_quant,
                            patches,
                            channels,
                            channels,
                        )?;
                        dev.linear(
                            &post_quant,
                            &self.x_embedder_w,
                            Some(&self.x_embedder_b),
                            &residual,
                            patches,
                            channels,
                            dim,
                        )?;
                        // register + 零 suffix 行（覆盖 residual 尾部 suffix 行）。
                        dev.copy_d2d(
                            "suffix",
                            &residual,
                            patches * dim * 2,
                            &self.tail_tokens,
                            0,
                            suffix * dim * 2,
                        )?;
                        for block in &self.blocks {
                            for attn in [true, false] {
                                let (norm, bias, gate) = if attn {
                                    (&block.norm1, &block.to_out_b, &block.scale1)
                                } else {
                                    (&block.norm2, &block.w2_b, &block.scale2)
                                };
                                dev.rms_norm(&residual, norm, &normalized, tokens, dim, eps)?;
                                input_ready.record(dev.compute())?;
                                for (r, d) in devices.iter().enumerate() {
                                    d.bind()?;
                                    let w = &work[r];
                                    let b = &block.local[r];
                                    let stream = d.compute();
                                    let x = if r == 0 {
                                        &normalized
                                    } else {
                                        input_ready.wait(stream)?;
                                        d.copy_d2d(
                                            "VAE NVLink 广播",
                                            &w.input,
                                            0,
                                            &normalized,
                                            0,
                                            normalized.len(),
                                        )?;
                                        &w.input
                                    };
                                    if attn {
                                        linear(
                                            &x.view(),
                                            &b.to_qkv_w.view(),
                                            &w.qkv.view(),
                                            tokens,
                                            3 * inner,
                                            dim,
                                            stream,
                                        )?;
                                        add_bias(
                                            &w.qkv.view(),
                                            &b.to_qkv_b.view(),
                                            tokens,
                                            3 * inner,
                                            stream,
                                        )?;
                                        d.qk_norm_rope(
                                            &w.qkv,
                                            &w.angles,
                                            tokens,
                                            config.heads / n,
                                            config.head_dim,
                                            pairs,
                                            eps,
                                        )?;
                                        d.vit_attention(
                                            &w.qkv,
                                            &w.attn,
                                            tokens,
                                            config.heads / n,
                                            config.head_dim,
                                            scale,
                                        )?;
                                        linear(
                                            &w.attn.view(),
                                            &b.to_out_w.view(),
                                            &w.delta.view(),
                                            tokens,
                                            dim,
                                            inner,
                                            stream,
                                        )?;
                                    } else {
                                        linear(
                                            &x.view(),
                                            &b.w1_w.view(),
                                            &w.expanded.view(),
                                            tokens,
                                            2 * local_ffn,
                                            dim,
                                            stream,
                                        )?;
                                        add_bias(
                                            &w.expanded.view(),
                                            &b.w1_b.view(),
                                            tokens,
                                            2 * local_ffn,
                                            stream,
                                        )?;
                                        d.swiglu(&w.expanded, &w.activated, tokens, local_ffn)?;
                                        linear(
                                            &w.activated.view(),
                                            &b.w2_w.view(),
                                            &w.delta.view(),
                                            tokens,
                                            dim,
                                            local_ffn,
                                            stream,
                                        )?;
                                    }
                                    if r != 0 {
                                        w.ready.record(stream)?;
                                    }
                                }
                                // 仅根卡消费残差，无需把 SUM 写回各 peer。下一轮广播的
                                // input_ready 在消费之后记录，防止 peer 提前覆盖 delta。
                                dev.bind()?;
                                for w in &work[1..] {
                                    w.ready.wait(dev.compute())?;
                                }
                                dev.reduce_gated_add(
                                    &residual,
                                    &deltas,
                                    Some(bias),
                                    gate,
                                    tokens,
                                    dim,
                                )?;
                            }
                        }
                        dev.layer_norm(
                            &residual,
                            &self.norm_out_w,
                            &self.norm_out_b,
                            &normalized,
                            tokens,
                            dim,
                            eps,
                        )?;
                        dev.linear(
                            &normalized,
                            &self.proj_out_w,
                            Some(&self.proj_out_b),
                            &projected_tile,
                            tokens,
                            dim,
                            features,
                        )?;
                        dev.copy_d2d(
                            "projected_tile",
                            &projected_all,
                            tile_index * tile_tokens * features * 2,
                            &projected_tile,
                            0,
                            patches * features * 2,
                        )
                    })();
                    if let Err(error) = step {
                        result = Err(error);
                        break;
                    }
                }
                if result.is_err() {
                    break;
                }
            }
            if let Err(error) = result {
                result = Err(error);
                break;
            }
            // 反铺 + 空间融合 → canvas [3, canvas_frames, H, W]。
            let built = (|| -> Result<()> {
                dev.unpatchify_blend(
                    &projected_all,
                    &canvas,
                    &row_starts,
                    row_overlaps.as_ref(),
                    tiles_y,
                    &col_starts,
                    col_overlaps.as_ref(),
                    tiles_x,
                    chunk.canvas_frames,
                    pixel_h,
                    pixel_w,
                    plan.tiles.tile_h,
                    plan.tiles.tile_w,
                    tile_tokens,
                    config.patch_frames,
                )?;
                let chunk_start = out_offset;
                let blend = frames > 1 && chunk_index > 0;
                dev.temporal_emit(
                    &canvas,
                    &out_planes,
                    &self.pixel_mean,
                    &self.pixel_std,
                    chunk.canvas_frames,
                    pixel_h,
                    pixel_w,
                    chunk.main_first,
                    chunk.main_count,
                    plan.pixel_frames,
                    out_offset,
                    if blend { Some(&overlap) } else { None },
                    blend,
                    FRAME_OVERLAP,
                )?;
                out_offset += chunk.main_count;
                if chunk.canvas_frames > CHUNK_FRAMES {
                    let tail_first = CHUNK_FRAMES + crate::vae::FRAME_PRE_PADDING;
                    let tail_count = chunk.canvas_frames - tail_first;
                    if chunk.is_last {
                        dev.temporal_emit(
                            &canvas,
                            &out_planes,
                            &self.pixel_mean,
                            &self.pixel_std,
                            chunk.canvas_frames,
                            pixel_h,
                            pixel_w,
                            tail_first,
                            tail_count,
                            plan.pixel_frames,
                            out_offset,
                            None,
                            false,
                            FRAME_OVERLAP,
                        )?;
                        out_offset += tail_count;
                    } else {
                        dev.overlap_save(
                            &canvas,
                            &overlap,
                            chunk.canvas_frames,
                            pixel_h,
                            pixel_w,
                            tail_first,
                            tail_count,
                            FRAME_OVERLAP,
                        )?;
                    }
                }
                let emitted = out_offset - chunk_start;
                if emitted == 0 {
                    return Ok(());
                }
                // 回读本片输出帧（每通道连续区间），组装 [3, emitted, plane]。
                let frame_elems = plane;
                let frame_bytes = frame_elems * 2;
                let channel_bytes = plan.pixel_frames * frame_bytes;
                let region_bytes = emitted * frame_bytes;
                let region_offset = chunk_start * frame_bytes;
                let mut planes = Vec::with_capacity(3 * emitted * plane);
                for channel in 0..3 {
                    let values = dev.download_f16_region(
                        "decoded_video",
                        &out_planes,
                        channel * channel_bytes + region_offset,
                        region_bytes,
                    )?;
                    planes.extend_from_slice(&values);
                }
                on_chunk(DecodedVideoChunk {
                    first_frame: chunk_start,
                    frames: emitted,
                    planes,
                })
            })();
            if let Err(error) = built {
                result = Err(error);
                break;
            }
        }
        // 无论成功/失败/回调错误，先等待在途工作再释放临时显存。
        let synced = self
            .mesh
            .as_ref()
            .map_or_else(|| dev.sync_compute(), |m| m.drain(dev));
        result?;
        synced?;
        if out_offset != plan.pixel_frames {
            return Err(Error::shape(format!(
                "视频解码输出帧数 {out_offset} ≠ 计划 {}",
                plan.pixel_frames
            )));
        }
        Ok(out_offset)
    }

    /// 完整解码：收集全部片为 `VideoFrames`（通道优先 [3, F, H, W] f32）。
    pub fn decode(&mut self, latent: &[f32], shape: [usize; 4]) -> Result<VideoFrames> {
        let [_, _, latent_h, latent_w] = self.check_shape(shape)?;
        let pixel_h = latent_h * SPATIAL_RATIO;
        let pixel_w = latent_w * SPATIAL_RATIO;
        let plane = pixel_h * pixel_w;
        let mut channels: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut total_frames = 0usize;
        self.decode_each_chunk(latent, shape, &mut |chunk| {
            if chunk.first_frame != total_frames {
                return Err(Error::other(format!(
                    "视频解码片乱序：期望首帧 {total_frames}，实际 {}",
                    chunk.first_frame
                )));
            }
            let span = chunk.frames * plane;
            if chunk.planes.len() != 3 * span {
                return Err(Error::shape(format!(
                    "视频解码片平面元素 {} ≠ 3×{}×{}",
                    chunk.planes.len(),
                    chunk.frames,
                    plane
                )));
            }
            for side in 0..3 {
                channels[side].extend_from_slice(&chunk.planes[side * span..(side + 1) * span]);
            }
            total_frames += chunk.frames;
            Ok(())
        })?;
        let mut data = Vec::with_capacity(3 * total_frames * plane);
        for side in channels {
            data.extend_from_slice(&side);
        }
        Ok(VideoFrames::new(data, total_frames, pixel_h, pixel_w))
    }
}

// ---------------------------------------------------------------------------
// 管线 VAE 后端抽象实现（pipeline::execute trait；sm70）
// ---------------------------------------------------------------------------

impl crate::pipeline::execute::VideoDecoding for VideoDecoderGpu {
    fn decode_each_chunk(
        &mut self,
        latent: &[f32],
        shape: [usize; 4],
        on_chunk: &mut dyn FnMut(crate::pipeline::execute::DecodedVideoChunk) -> Result<()>,
    ) -> Result<usize> {
        self.decode_each_chunk(latent, shape, &mut |chunk| {
            on_chunk(crate::pipeline::execute::DecodedVideoChunk {
                first_frame: chunk.first_frame,
                frames: chunk.frames,
                planes: chunk.planes,
            })
        })
    }
}
