//! 视频 VAE 主机参考。
//!
//! 解码（#13，AutoencoderKLLegacy 非因果 ViT）：latent [24, F, H/16, W/16]
//! 先反归一化一次，按 7 latent 帧时间片（5 帧起始 + 2 帧重叠）与 256 像素
//! 空间 tile 分块；每 tile 走 post_quant → x_embedder → 4 register + 1 零
//! token 后缀 → 36 块（RMSNorm + 32 头 split-half RoPE 注意力 + scale1/scale2
//! 门控残差 + SwiGLU）→ norm_out（LayerNorm 带 bias）→ proj_out（每 token
//! 3072 = 3 通道 × 4 时帧 × 16×16）。逐 tile 投影后 unpatchify_blend（像素
//! 归属最后一个 start ≤ 坐标的 tile，先竖直后水平线性融合），每片写
//! [3, 20) 帧并与前片尾段 [23, 28) 线性融合（weight = 帧序/5），尾段非末片
//! 传递、末片直写；像素 $v_{out}=\mathrm{clamp}(v\sigma+\mu,0,1)$。
//! 公式出处：mmh3 `crates/mmh3-cuda/src/vae.rs`、`kernels/vae.cu`、
//! `crates/mmh3-core/src/vae.rs`（MIT）。
//!
//! 编码（因果 3D CNN）：17 帧剪辑分块（尾部丢 3 token）、时间 stride
//! [1, 2, 2, 1]（发布编码器，出处 mmh3 video_encoder.rs）、空间 reflect
//! padding、GroupNorm ε=1e-6、SiLU；48 路分布参数（前 24 mean、后 24
//! logvar，$\sigma=\exp(0.5\cdot\mathrm{clamp}(\log\sigma^2,-30,20))$），
//! 采样或取 mean 可配，测试固定 mean 保证确定性。
//! 出处：mmh3 `crates/mmh3-cuda/src/video_encoder.rs`、`kernels/video_encoder.cu`。
//!
//! 约束：
//! - 权重源 F16（经 decode_tensor 解码为 f32），非有限/上溢拒绝；
//! - 输入像素 [0, 1] RGB，编码输入按 ImageNet 均值/标准差归一化
//!   （与输出像素映射同一组常数，出处 mmh3 tile_input_kernel）；
//! - `decode_full`（不分块：单 tile、无片间融合）与 `decode_tiled`（分块：
//!   时间片 + 空间 tile + 重叠融合）共用同一条 tile 前向；F ≤ 7 latent 帧
//!   且网格不超 tile 时两者逐像素位精确一致（测试锚点）；
//! - `decoder.mask_token` 按 schema 登记并装载，但解码路径按 mmh3 使用
//!   register + 零 token 后缀，未使用 mask_token。

use crate::error::{Error, Result};
use crate::vae::{
    CHUNK_FRAMES, FRAME_OVERLAP, FRAME_PRE_PADDING, PIXEL_MEAN, PIXEL_STD, SPATIAL_RATIO,
    TemporalPlan, TileAxis, VIDEO_FPS, blend_weighted, check_tile_geometry, split_tiles,
};
use crate::weights::header::Index;
use crate::weights::load::{decode_tensor, f16_to_f32_bits};

use crate::pipeline::execute::{DecodedVideoChunk, VideoDecoding, VideoEncoding};

use super::latent::LatentStats;

/// 输出 RGB 通道数。
const OUTPUT_CHANNELS: usize = 3;

// ---------------------------------------------------------------------------
// 解码器
// ---------------------------------------------------------------------------

/// 解码器结构配置。h3 为 #13 catalog schema 的真实结构；tiny 为测试合成结构。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoDecoderConfig {
    /// latent 通道数（24 / tiny 2）。
    pub latent_channels: usize,
    /// 主干宽度（2048 / tiny 32）。
    pub dim: usize,
    /// transformer 块数（36 / tiny 2）。
    pub layers: usize,
    /// 注意力头数（32 / tiny 2）。
    pub heads: usize,
    /// 每头维度（64 / tiny 16）。
    pub head_dim: usize,
    /// register token 数（4 / tiny 1）；后缀 = register + 1 零 token。
    pub registers: usize,
    /// RoPE 每轴频率数（8 / tiny 2）。
    pub rope_frequencies: usize,
    /// RoPE 基（100.0）。
    pub rope_base: f32,
    /// 空间 patch（16 / tiny 2）。
    pub patch: usize,
    /// 每 latent 帧的像素帧数（4）。
    pub patch_frames: usize,
    /// 归一化 ε。
    pub norm_epsilon: f32,
}

impl VideoDecoderConfig {
    /// #13 真实结构：36 块、32 头 × 64、宽 2048、24 通道、4 register。
    pub fn h3() -> Self {
        Self {
            latent_channels: 24,
            dim: 2048,
            layers: 36,
            heads: 32,
            head_dim: 64,
            registers: 4,
            rope_frequencies: 8,
            rope_base: 100.0,
            patch: 16,
            patch_frames: 4,
            norm_epsilon: 1e-5,
        }
    }

    /// 测试合成结构：2 块、2 头 × 16、宽 32、2 通道、1 register、2 频率。
    /// patch 固定 16（投影须铺满整个 16×16 latent 单元，见 `check`）。
    pub fn tiny() -> Self {
        Self {
            latent_channels: 2,
            dim: 32,
            layers: 2,
            heads: 2,
            head_dim: 16,
            registers: 1,
            rope_frequencies: 2,
            rope_base: 100.0,
            patch: 16,
            patch_frames: 4,
            norm_epsilon: 1e-5,
        }
    }

    /// 注意力每 token 的旋转对数：3 轴 × 每轴频率数。
    pub fn rope_pairs(&self) -> usize {
        3 * self.rope_frequencies
    }

    /// 每 token 的投影特征数：3 × patch_frames × patch × patch。
    pub fn patch_features(&self) -> usize {
        OUTPUT_CHANNELS * self.patch_frames * self.patch * self.patch
    }

    /// 结构自洽检查：宽 = 头 × 头维、头维 ≥ 2 × 旋转对数（split-half）。
    pub fn check(&self) -> Result<()> {
        if self.dim != self.heads * self.head_dim {
            return Err(Error::spec(format!(
                "宽度 {} ≠ 头数 {} × 头维 {}",
                self.dim, self.heads, self.head_dim
            )));
        }
        if self.patch != super::SPATIAL_RATIO {
            return Err(Error::spec(format!(
                "patch {} 须等于空间压缩比 {}（每 token 铺满一个 latent 单元）",
                self.patch,
                super::SPATIAL_RATIO
            )));
        }
        if self.head_dim < 2 * self.rope_pairs() {
            return Err(Error::spec(format!(
                "头维 {} 须至少 2 × 旋转对数 {}",
                self.head_dim,
                self.rope_pairs()
            )));
        }
        if self.latent_channels == 0 || self.layers == 0 || self.patch == 0 {
            return Err(Error::spec("通道、层数、patch 须为正"));
        }
        Ok(())
    }
}

/// 一个 transformer 块的权重（形状随 config）。
#[derive(Clone, Debug)]
pub struct VitBlockWeights {
    /// norm1 RMSNorm 权重 [dim]（无 bias）。
    pub norm1: Vec<f32>,
    /// norm2 RMSNorm 权重 [dim]。
    pub norm2: Vec<f32>,
    /// 注意力残差门控 [dim]。
    pub scale1: Vec<f32>,
    /// FFN 残差门控 [dim]。
    pub scale2: Vec<f32>,
    /// QKV 投影 [3·dim, dim] 与 bias [3·dim]。
    pub to_qkv: (Vec<f32>, Vec<f32>),
    /// 注意力输出投影 [dim, dim] 与 bias。
    pub to_out: (Vec<f32>, Vec<f32>),
    /// FFN 第一层 [2·4·dim, dim] 与 bias（gate/up 对半）。
    pub w1: (Vec<f32>, Vec<f32>),
    /// FFN 第二层 [dim, 4·dim] 与 bias。
    pub w2: (Vec<f32>, Vec<f32>),
}

/// 解码器权重，全部解码为 f32 行主序。
#[derive(Clone, Debug)]
pub struct VideoDecoderWeights {
    /// post_quant_conv 权重 [C, C, 1, 1, 1]（展平 [C, C]）与 bias [C]。
    pub post_quant: (Vec<f32>, Vec<f32>),
    /// x_embedder [dim, C] 与 bias [dim]。
    pub x_embedder: (Vec<f32>, Vec<f32>),
    /// register_tokens [registers, dim]。
    pub register_tokens: Vec<f32>,
    /// mask_token [1, 1, dim]：按 schema 登记，解码路径未使用（缺口见模块文档）。
    pub mask_token: Vec<f32>,
    /// norm_out LayerNorm 权重与 bias（各 [dim]）。
    pub norm_out: (Vec<f32>, Vec<f32>),
    /// proj_out [patch_features, dim] 与 bias。
    pub proj_out: (Vec<f32>, Vec<f32>),
    /// 逐块权重。
    pub blocks: Vec<VitBlockWeights>,
}

impl VideoDecoderWeights {
    /// 从权重头部按 #13 schema 键装载并逐键校验形状；非有限/上溢拒绝。
    pub fn from_index(index: &Index, config: &VideoDecoderConfig) -> Result<Self> {
        let (dim, channels, features) =
            (config.dim, config.latent_channels, config.patch_features());
        let (ffn, qkv) = (4 * dim, 3 * dim);
        let scalar = |key: &str, count: usize| -> Result<Vec<f32>> {
            Self::tensor(index, key, &[count], count)
        };
        let matrix = |key: &str, rows: usize, cols: usize| -> Result<Vec<f32>> {
            Self::tensor(index, key, &[rows, cols], rows * cols)
        };
        let load_block = |layer: usize| -> Result<VitBlockWeights> {
            let prefix = format!("decoder.transformer_blocks.{layer}");
            Ok(VitBlockWeights {
                norm1: scalar(&format!("{prefix}.norm1.weight"), dim)?,
                norm2: scalar(&format!("{prefix}.norm2.weight"), dim)?,
                scale1: scalar(&format!("{prefix}.scale1"), dim)?,
                scale2: scalar(&format!("{prefix}.scale2"), dim)?,
                to_qkv: (
                    matrix(&format!("{prefix}.attn.to_qkv.weight"), qkv, dim)?,
                    scalar(&format!("{prefix}.attn.to_qkv.bias"), qkv)?,
                ),
                to_out: (
                    matrix(&format!("{prefix}.attn.to_out.weight"), dim, dim)?,
                    scalar(&format!("{prefix}.attn.to_out.bias"), dim)?,
                ),
                w1: (
                    matrix(&format!("{prefix}.ff.w1.weight"), 2 * ffn, dim)?,
                    scalar(&format!("{prefix}.ff.w1.bias"), 2 * ffn)?,
                ),
                w2: (
                    matrix(&format!("{prefix}.ff.w2.weight"), dim, ffn)?,
                    scalar(&format!("{prefix}.ff.w2.bias"), dim)?,
                ),
            })
        };
        // 单个块就有多份大投影，最多四个并发读取，按原层号收集，避免全模型临时副本。
        let mut blocks = Vec::with_capacity(config.layers);
        for start in (0..config.layers).step_by(4) {
            std::thread::scope(|scope| -> Result<()> {
                let tasks: Vec<_> = (start..(start + 4).min(config.layers))
                    .map(|i| scope.spawn(move || load_block(i)))
                    .collect();
                for task in tasks {
                    blocks.push(
                        task.join()
                            .map_err(|_| Error::other("VAE 权重读取线程异常"))??,
                    );
                }
                Ok(())
            })?;
        }
        Ok(Self {
            post_quant: (
                Self::tensor(
                    index,
                    "post_quant_conv.weight",
                    &[channels, channels, 1, 1, 1],
                    channels * channels,
                )?,
                scalar("post_quant_conv.bias", channels)?,
            ),
            x_embedder: (
                matrix("decoder.x_embedder.weight", dim, channels)?,
                scalar("decoder.x_embedder.bias", dim)?,
            ),
            register_tokens: Self::tensor(
                index,
                "decoder.register_tokens",
                &[1, config.registers, dim],
                config.registers * dim,
            )?,
            mask_token: Self::tensor(index, "decoder.mask_token", &[1, 1, dim], dim)?,
            norm_out: (
                scalar("decoder.norm_out.weight", dim)?,
                scalar("decoder.norm_out.bias", dim)?,
            ),
            proj_out: (
                matrix("decoder.proj_out.weight", features, dim)?,
                scalar("decoder.proj_out.bias", features)?,
            ),
            blocks,
        })
    }

    /// 测试合成入口：直接给定 f32 权重（形状须与 config 自洽）。
    /// `mask_token` 缺省全零（合成权重不登记该键）。
    pub fn from_parts(
        post_quant: (Vec<f32>, Vec<f32>),
        x_embedder: (Vec<f32>, Vec<f32>),
        register_tokens: Vec<f32>,
        norm_out: (Vec<f32>, Vec<f32>),
        proj_out: (Vec<f32>, Vec<f32>),
        blocks: Vec<VitBlockWeights>,
    ) -> Self {
        let dim = norm_out.0.len();
        Self {
            mask_token: vec![0.0; dim],
            post_quant,
            x_embedder,
            register_tokens,
            norm_out,
            proj_out,
            blocks,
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

/// 解码输出：RGB 帧队列，f32 [0, 1]（sRGB 显示域），planar [3, F, H, W]。
#[derive(Clone, Debug, PartialEq)]
pub struct VideoFrames {
    data: Vec<f32>,
    frames: usize,
    height: usize,
    width: usize,
}

impl VideoFrames {
    /// 由通道优先平面 [3, frames, height, width] 构造（GPU 解码路径复用）。
    pub fn new(data: Vec<f32>, frames: usize, height: usize, width: usize) -> Self {
        Self {
            data,
            frames,
            height,
            width,
        }
    }

    /// 形状 [3, F, H, W]。
    pub fn shape(&self) -> [usize; 4] {
        [OUTPUT_CHANNELS, self.frames, self.height, self.width]
    }

    pub fn frame_count(&self) -> usize {
        self.frames
    }

    /// 单通道平面 [F, H, W] 切片。
    pub fn plane(&self, channel: usize) -> &[f32] {
        let plane = self.frames * self.height * self.width;
        &self.data[channel * plane..(channel + 1) * plane]
    }

    /// 第 `frame` 帧某通道的 [H, W] 切片。
    pub fn channel_frame(&self, channel: usize, frame: usize) -> &[f32] {
        let plane = self.height * self.width;
        let base = channel * self.frames * plane + frame * plane;
        &self.data[base..base + plane]
    }

    /// 交错布局 [F, H, W, 3]（逐像素 R, G, B）。
    pub fn rgb_interleaved(&self) -> Vec<f32> {
        let plane = self.height * self.width;
        let mut out = Vec::with_capacity(self.frames * plane * OUTPUT_CHANNELS);
        for frame in 0..self.frames {
            for pixel in 0..plane {
                for channel in 0..OUTPUT_CHANNELS {
                    out.push(self.data[(channel * self.frames + frame) * plane + pixel]);
                }
            }
        }
        out
    }

    /// 每帧时间戳（秒）：frame / 24。
    pub fn timestamps(&self) -> Vec<f64> {
        (0..self.frames)
            .map(|frame| frame as f64 / VIDEO_FPS)
            .collect()
    }

    /// planar 数据切片。
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }
}

/// 视频解码器：结构 + 权重 + latent 统计 + tile 几何。
#[derive(Clone, Debug)]
pub struct VideoDecoder {
    #[cfg(feature = "sm70")]
    pub(crate) pack: Option<crate::weights::stream_pack::Key>,
    config: VideoDecoderConfig,
    weights: VideoDecoderWeights,
    stats: LatentStats,
    tile_size: usize,
    tile_overlap_min: usize,
}

impl VideoDecoder {
    /// 创建四卡解码会话，根设备必须为逻辑卡 0；仅借用主机权重，上传失败直接返回设备错误。
    #[cfg(feature = "sm70")]
    pub(crate) fn upload(
        &self,
        device: i32,
    ) -> Result<crate::vae::gpu::video_decode::VideoDecoderGpu> {
        if device != 0 {
            return Err(Error::spec("视频 VAE TP4 根设备须为逻辑卡 0"));
        }
        eprintln!("视频 VAE TP4：ViT 按头、FFN 按中间维分片，NVLink SUM");
        crate::vae::gpu::video_decode::VideoDecoderGpu::build(
            0,
            &self.weights,
            self.config.clone(),
            &self.stats,
            self.tile_size,
            self.tile_overlap_min,
            true,
            self.pack.as_ref(),
        )
    }

    /// 组合解码器；结构不自洽报 `Kind::Spec`，tile 几何非法报 `Kind::Shape`。
    pub fn new(
        config: VideoDecoderConfig,
        weights: VideoDecoderWeights,
        stats: LatentStats,
        tile_size: usize,
        tile_overlap_min: usize,
    ) -> Result<Self> {
        config.check()?;
        check_tile_geometry(tile_size, tile_overlap_min)?;
        Ok(Self {
            config,
            weights,
            stats,
            tile_size,
            tile_overlap_min,
            #[cfg(feature = "sm70")]
            pack: None,
        })
    }

    /// 完整解码（不分块）：单个空间 tile 覆盖全网格，按 7 latent 帧时间片
    /// 逐片前向，每片写 [3, 20) 帧、末片直写尾段 [23, 28)，不做片间融合。
    ///
    /// `latent` 为已归一化 [C, F, H, W] 行主序；形状须匹配 config。
    /// 输出帧数与 `TemporalPlan::new(F).frames` 一致（F = 1 时为 1 帧）。
    pub fn decode_full(&self, latent: &[f32], shape: [usize; 4]) -> Result<VideoFrames> {
        let [_, frames, height, width] = self.check_latent(latent, shape)?;
        let denorm = self.stats.denormalize(latent, frames * height * width);
        let rows = TileAxis {
            starts: vec![0],
            length: height * SPATIAL_RATIO,
            overlaps: Vec::new(),
        };
        let cols = TileAxis {
            starts: vec![0],
            length: width * SPATIAL_RATIO,
            overlaps: Vec::new(),
        };
        // canvas 为像素分辨率（unpatchify_blend 输出），平面按像素尺寸计。
        let (pixel_h, pixel_w) = (height * SPATIAL_RATIO, width * SPATIAL_RATIO);
        let pixel_frames = if frames == 1 {
            1
        } else {
            TemporalPlan::new(frames).frames
        };
        // 每通道一个平面，最后拼成通道优先 [3, F, H, W]。
        let mut planes: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        self.walk_chunks(
            &denorm,
            shape,
            &rows,
            &cols,
            &mut |canvas, count, is_last| {
                let canvas_frames = count * self.config.patch_frames;
                let main_count = CHUNK_FRAMES.min(canvas_frames) - FRAME_PRE_PADDING;
                self.emit_canvas(
                    canvas,
                    canvas_frames,
                    FRAME_PRE_PADDING,
                    main_count,
                    &mut planes,
                    pixel_h,
                    pixel_w,
                    false,
                    &[],
                )?;
                // 单帧 canvas（4 帧）没有尾段；多帧 canvas 的尾段 [23, 28) 直写。
                if is_last && canvas_frames > CHUNK_FRAMES {
                    let tail_first = CHUNK_FRAMES + FRAME_PRE_PADDING;
                    let tail_count = canvas_frames - tail_first;
                    self.emit_canvas(
                        canvas,
                        canvas_frames,
                        tail_first,
                        tail_count,
                        &mut planes,
                        pixel_h,
                        pixel_w,
                        false,
                        &[],
                    )?;
                }
                Ok(())
            },
        )?;
        let plane = pixel_h * pixel_w;
        // 拼成通道优先 [3, F, H, W]：每通道平面截到目标帧数。
        let limit = pixel_frames * plane;
        for channel in 0..OUTPUT_CHANNELS {
            planes[channel].truncate(limit);
        }
        let mut emitted = Vec::with_capacity(OUTPUT_CHANNELS * limit);
        for channel in 0..OUTPUT_CHANNELS {
            emitted.extend_from_slice(&planes[channel]);
        }
        Ok(VideoFrames::new(emitted, pixel_frames, pixel_h, pixel_w))
    }

    /// 分块解码：TemporalPlan 时间片 + split_tiles 空间 tile，时间/空间重叠
    /// 线性融合。与 [`decode_full`](Self::decode_full) 共用 tile 前向；
    /// F ≤ 7 latent 帧且网格不超 tile 时两者逐像素位精确一致。
    pub fn decode_tiled(&self, latent: &[f32], shape: [usize; 4]) -> Result<VideoFrames> {
        let [_, frames, height, width] = self.check_latent(latent, shape)?;
        let denorm = self.stats.denormalize(latent, frames * height * width);
        let rows = split_tiles(
            height * SPATIAL_RATIO,
            self.tile_size,
            self.tile_overlap_min,
        );
        let cols = split_tiles(width * SPATIAL_RATIO, self.tile_size, self.tile_overlap_min);
        // canvas 为像素分辨率（unpatchify_blend 输出），平面按像素尺寸计。
        let (pixel_h, pixel_w) = (height * SPATIAL_RATIO, width * SPATIAL_RATIO);
        let pixel_frames = if frames == 1 {
            1
        } else {
            TemporalPlan::new(frames).frames
        };
        // 每通道一个平面，最后拼成通道优先 [3, F, H, W]。
        let mut planes: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut overlap = vec![0.0f32; OUTPUT_CHANNELS * FRAME_OVERLAP * pixel_h * pixel_w];
        self.walk_chunks(
            &denorm,
            shape,
            &rows,
            &cols,
            &mut |canvas, count, is_last| {
                let canvas_frames = count * self.config.patch_frames;
                let main_count = CHUNK_FRAMES.min(canvas_frames) - FRAME_PRE_PADDING;
                // 第二片起才与前片尾段融合（首片 emitted 为空）。
                let blend = frames > 1 && !planes[0].is_empty();
                self.emit_canvas(
                    canvas,
                    canvas_frames,
                    FRAME_PRE_PADDING,
                    main_count,
                    &mut planes,
                    pixel_h,
                    pixel_w,
                    blend,
                    &overlap,
                )?;
                // 单帧 canvas（4 帧）没有尾段；多帧 canvas 的尾段 [23, 28)
                // 末片直写，非末片保存为下一片的前置融合上下文。
                if canvas_frames > CHUNK_FRAMES {
                    let tail_first = CHUNK_FRAMES + FRAME_PRE_PADDING;
                    let tail_count = canvas_frames - tail_first;
                    if is_last {
                        self.emit_canvas(
                            canvas,
                            canvas_frames,
                            tail_first,
                            tail_count,
                            &mut planes,
                            pixel_h,
                            pixel_w,
                            false,
                            &[],
                        )?;
                    } else {
                        let plane = pixel_h * pixel_w;
                        // 尾段 [tail_first, tail_first+tail_count) 逐通道拷贝
                        // （canvas 为 [3, canvas_frames, H, W] 通道优先）。
                        for channel in 0..OUTPUT_CHANNELS {
                            let start = (channel * canvas_frames + tail_first) * plane;
                            let dst = &mut overlap[channel * FRAME_OVERLAP * plane
                                ..channel * FRAME_OVERLAP * plane + tail_count * plane];
                            dst.copy_from_slice(&canvas[start..start + tail_count * plane]);
                        }
                    }
                }
                Ok(())
            },
        )?;
        let plane = pixel_h * pixel_w;
        let limit = pixel_frames * plane;
        for channel in 0..OUTPUT_CHANNELS {
            planes[channel].truncate(limit);
        }
        let mut emitted = Vec::with_capacity(OUTPUT_CHANNELS * limit);
        for channel in 0..OUTPUT_CHANNELS {
            emitted.extend_from_slice(&planes[channel]);
        }
        Ok(VideoFrames::new(emitted, pixel_frames, pixel_h, pixel_w))
    }

    /// 调试入口：第 `chunk` 片的原始 canvas [3, count·4, H, W]（未与相邻片
    /// 融合、未做像素映射），供测试独立复算融合。
    pub fn decode_chunk_canvas(
        &self,
        latent: &[f32],
        shape: [usize; 4],
        chunk: usize,
    ) -> Result<Vec<f32>> {
        let [_, frames, height, width] = self.check_latent(latent, shape)?;
        let denorm = self.stats.denormalize(latent, frames * height * width);
        let rows = split_tiles(
            height * SPATIAL_RATIO,
            self.tile_size,
            self.tile_overlap_min,
        );
        let cols = split_tiles(width * SPATIAL_RATIO, self.tile_size, self.tile_overlap_min);
        if frames == 1 {
            return self.canvas_for_range(&denorm, shape, 0, 1, &rows, &cols);
        }
        let plan = TemporalPlan::new(frames);
        if chunk >= plan.chunks {
            return Err(Error::shape(format!("第 {chunk} 片超出 {plan:?} 片")));
        }
        let (first, last) = TemporalPlan::chunk_tokens(chunk, frames + plan.pad_tokens);
        self.canvas_for_range(&denorm, shape, first, last - first, &rows, &cols)
    }

    /// 逐片驱动：单帧特例 + TemporalPlan 各片；回调收到
    /// (canvas, latent 帧数, 是否末片)。
    fn walk_chunks(
        &self,
        denorm: &[f32],
        shape: [usize; 4],
        rows: &TileAxis,
        cols: &TileAxis,
        emit: &mut dyn FnMut(&Vec<f32>, usize, bool) -> Result<()>,
    ) -> Result<()> {
        let [_, frames, _, _] = shape;
        if frames == 1 {
            let canvas = self.canvas_for_range(denorm, shape, 0, 1, rows, cols)?;
            return emit(&canvas, 1, true);
        }
        let plan = TemporalPlan::new(frames);
        let padded = frames + plan.pad_tokens;
        for chunk in 0..plan.chunks {
            let (first, last) = TemporalPlan::chunk_tokens(chunk, padded);
            let count = last - first;
            // 每片固定 7 个 latent 帧（5 起始 + 2 重叠），canvas = 28 像素帧。
            if count != super::CHUNK_TOKENS + super::CHUNK_OVERLAP_TOKENS {
                return Err(Error::spec(format!(
                    "片 {chunk} 覆盖 {count} 个 latent 帧，应为 7（5 起始 + 2 重叠）"
                )));
            }
            let canvas = self.canvas_for_range(denorm, shape, first, count, rows, cols)?;
            emit(&canvas, count, chunk + 1 == plan.chunks)?;
        }
        Ok(())
    }

    fn check_latent(&self, latent: &[f32], shape: [usize; 4]) -> Result<[usize; 4]> {
        let [channels, frames, height, width] = shape;
        if channels != self.config.latent_channels || frames == 0 || height == 0 || width == 0 {
            return Err(Error::shape(format!(
                "latent 形状 {shape:?} 与解码器（{channels} 通道）不符或为空"
            ))
            .with_shape(shape.to_vec()));
        }
        if latent.len() != shape.iter().product::<usize>() {
            return Err(Error::shape(format!(
                "latent 数据 {} 值 ≠ 形状 {} 元素",
                latent.len(),
                shape.iter().product::<usize>()
            ))
            .with_shape(shape.to_vec()));
        }
        Ok(shape)
    }

    /// 写 canvas 的一段 [first, first+count) 帧到输出：前 FRAME_OVERLAP 帧与
    /// 传入 overlap 线性融合（weight = 帧序/FRAME_OVERLAP），再做像素映射
    /// $v\sigma_c + \mu_c$ 并夹到 [0, 1]（出处：mmh3 write_frames_kernel）。
    fn emit_canvas(
        &self,
        canvas: &[f32],
        canvas_frames: usize,
        first: usize,
        count: usize,
        planes: &mut [Vec<f32>],
        height: usize,
        width: usize,
        blend: bool,
        overlap: &[f32],
    ) -> Result<()> {
        let plane = height * width;
        for channel in 0..OUTPUT_CHANNELS {
            for frame in 0..count {
                let row = &canvas[(channel * canvas_frames + first + frame) * plane..][..plane];
                for (pixel, &value) in row.iter().enumerate() {
                    let value = if blend && frame < FRAME_OVERLAP {
                        let weight = frame as f32 / FRAME_OVERLAP as f32;
                        let previous = overlap[(channel * FRAME_OVERLAP + frame) * plane + pixel];
                        blend_weighted(previous, value, weight)
                    } else {
                        value
                    };
                    planes[channel]
                        .push((value * PIXEL_STD[channel] + PIXEL_MEAN[channel]).clamp(0.0, 1.0));
                }
            }
        }
        Ok(())
    }

    /// 一段 latent 帧 [first, first+count) 的全部 tile 前向 + unpatchify_blend，
    /// 返回原始 canvas [3, count·patch_frames, H, W]（f32，未像素映射）。
    ///
    /// 越界的 latent 帧重复末帧（TemporalPlan 补帧语义，出处：mmh3 tile_rows）。
    fn canvas_for_range(
        &self,
        denorm: &[f32],
        shape: [usize; 4],
        first: usize,
        count: usize,
        rows: &TileAxis,
        cols: &TileAxis,
    ) -> Result<Vec<f32>> {
        let [channels, frames, latent_h, latent_w] = shape;
        let config = &self.config;
        let (tile_h, tile_w) = (rows.length / SPATIAL_RATIO, cols.length / SPATIAL_RATIO);
        let (pixel_h, pixel_w) = (latent_h * SPATIAL_RATIO, latent_w * SPATIAL_RATIO);
        let canvas_frames = count * config.patch_frames;
        let patches = count * tile_h * tile_w;
        let suffix = config.registers + 1;
        let tile_tokens = patches + suffix;
        let features = config.patch_features();
        let angles = rope_angles(
            count,
            tile_h,
            tile_w,
            suffix,
            config.rope_frequencies,
            config.rope_base,
        );
        // 每 tile 存完整 tile_tokens 行（含 register + 零 token 后缀），
        // unpatchify_blend 按 tile·tile_tokens 步长寻址。
        let mut projected: Vec<f32> =
            Vec::with_capacity(rows.starts.len() * cols.starts.len() * tile_tokens * features);
        for &start_y in &rows.starts {
            for &start_x in &cols.starts {
                let mut tile_rows = vec![0.0f32; patches * channels];
                for frame in 0..count {
                    let source = (first + frame).min(frames - 1);
                    for y in 0..tile_h {
                        for x in 0..tile_w {
                            let token = (frame * tile_h + y) * tile_w + x;
                            for channel in 0..channels {
                                let value = denorm[((channel * frames + source) * latent_h
                                    + start_y / SPATIAL_RATIO
                                    + y)
                                    * latent_w
                                    + start_x / SPATIAL_RATIO
                                    + x];
                                tile_rows[token * channels + channel] = value;
                            }
                        }
                    }
                }
                let tile = forward_tile(&self.weights, config, &tile_rows, &angles)?;
                projected.extend_from_slice(&tile);
            }
        }
        Ok(unpatchify_blend(
            &projected,
            rows,
            cols,
            canvas_frames,
            pixel_h,
            pixel_w,
            tile_h,
            tile_w,
            tile_tokens,
            config.patch_frames,
        ))
    }
}

/// 单 tile 的 ViT 前向（f32）。
///
/// `tile_rows` [patches, C] 帧→y→x 行序；`angles` [patches + register + 1,
/// 3 × 频率]，后缀 token 角为 0。返回投影特征 [tile_tokens, patch_features]，
/// 输出取前 patches 行由调用方截取。
///
/// 每块（出处：mmh3 video_vae_int8.py / vae.rs）：
/// $x \mathrel{+}= s_1 \odot W_{out}\,\mathrm{attn}(\mathrm{rope}(\mathrm{rms}(x;w_1)))$，
/// $x \mathrel{+}= s_2 \odot \mathrm{ff}(\mathrm{rms}(x;w_2))$，
/// 注意力对 Q/K 做无权重 RMSNorm + split-half 旋转（前 2p 维两两配对，
/// 尾维直通），softmax scale $1/\sqrt{d}$。
fn forward_tile(
    weights: &VideoDecoderWeights,
    config: &VideoDecoderConfig,
    tile_rows: &[f32],
    angles: &[f32],
) -> Result<Vec<f32>> {
    let (dim, features) = (config.dim, config.patch_features());
    let patches = tile_rows.len() / config.latent_channels;
    let suffix = config.registers + 1;
    let tokens = patches + suffix;
    // post_quant → x_embedder（数学上等价于 mmh3 装载时折叠的两层线性）。
    let mut hidden = Vec::with_capacity(patches * config.latent_channels);
    linear_into(
        tile_rows,
        &weights.post_quant.0,
        &weights.post_quant.1,
        patches,
        config.latent_channels,
        config.latent_channels,
        &mut hidden,
    );
    let mut embedded = vec![0.0f32; patches * dim];
    linear_into(
        &hidden,
        &weights.x_embedder.0,
        &weights.x_embedder.1,
        patches,
        config.latent_channels,
        dim,
        &mut embedded,
    );
    let mut residual = vec![0.0f32; tokens * dim];
    residual[..patches * dim].copy_from_slice(&embedded);
    for (register, row) in weights
        .register_tokens
        .chunks(dim)
        .take(config.registers)
        .enumerate()
    {
        residual[(patches + register) * dim..(patches + register + 1) * dim].copy_from_slice(row);
    }
    // 末位零 token 已置零。
    let mut delta = vec![0.0f32; tokens * dim];
    let mut normalized = vec![0.0f32; tokens * dim];
    for block in &weights.blocks {
        rms_norm(
            &residual,
            &block.norm1,
            config.norm_epsilon,
            &mut normalized,
        );
        let mut qkv = vec![0.0f32; tokens * 3 * dim];
        linear_into(
            &normalized,
            &block.to_qkv.0,
            &block.to_qkv.1,
            tokens,
            dim,
            3 * dim,
            &mut qkv,
        );
        attention(&mut qkv, tokens, config, angles, &mut delta);
        // to_out 输入输出同维：先取走注意力输出，再写回（避免自别名）。
        let attention_out = std::mem::take(&mut delta);
        linear_into(
            &attention_out,
            &block.to_out.0,
            &block.to_out.1,
            tokens,
            dim,
            dim,
            &mut delta,
        );
        for t in 0..tokens {
            for d in 0..dim {
                residual[t * dim + d] += block.scale1[d] * delta[t * dim + d];
            }
        }
        rms_norm(
            &residual,
            &block.norm2,
            config.norm_epsilon,
            &mut normalized,
        );
        let ffn = 4 * dim;
        let mut expanded = vec![0.0f32; tokens * 2 * ffn];
        linear_into(
            &normalized,
            &block.w1.0,
            &block.w1.1,
            tokens,
            dim,
            2 * ffn,
            &mut expanded,
        );
        let mut activated = vec![0.0f32; tokens * ffn];
        for t in 0..tokens {
            for i in 0..ffn {
                let gate = silu(expanded[t * 2 * ffn + i]);
                activated[t * ffn + i] = gate * expanded[t * 2 * ffn + ffn + i];
            }
        }
        linear_into(
            &activated,
            &block.w2.0,
            &block.w2.1,
            tokens,
            ffn,
            dim,
            &mut delta,
        );
        for t in 0..tokens {
            for d in 0..dim {
                residual[t * dim + d] += block.scale2[d] * delta[t * dim + d];
            }
        }
    }
    // norm_out：LayerNorm 带 bias（出处：mmh3 norm_kernel bias 分支）。
    layer_norm(
        &residual,
        &weights.norm_out.0,
        &weights.norm_out.1,
        config.norm_epsilon,
        &mut normalized,
    );
    let mut projected = vec![0.0f32; tokens * features];
    linear_into(
        &normalized,
        &weights.proj_out.0,
        &weights.proj_out.1,
        tokens,
        dim,
        features,
        &mut projected,
    );
    Ok(projected)
}

/// 注意力：qkv [tokens, heads, 3, head_dim] → out [tokens, heads, head_dim]。
///
/// Q/K 各自在 qkv 缓冲内原地做无权重 RMSNorm（ε）+ split-half 旋转：
/// 第 j 维与第 j + p 维配对（p = 3 × 频率数），角取 angles[t, j]
/// （出处：mmh3 key_norm_rope_kernel 对 K、attention_roped 内对 Q 的
/// 同式原地处理；V 不动）。softmax 跨 tile 内全部 token，scale 1/√d。
fn attention(
    qkv: &mut [f32],
    tokens: usize,
    config: &VideoDecoderConfig,
    angles: &[f32],
    out: &mut [f32],
) {
    let (heads, head_dim) = (config.heads, config.head_dim);
    let pairs = config.rope_pairs();
    let scale = 1.0 / (head_dim as f32).sqrt();
    for head in 0..heads {
        // Q 与 K 同做 RMSNorm + 旋转（出处：mmh3 attention_roped_pointers 对 Q、
        // key_norm_rope_kernel 对 K 的相同处理）。
        for src_offset in [0usize, head_dim] {
            for t in 0..tokens {
                let base = (t * heads + head) * 3 * head_dim + src_offset;
                let v = &mut qkv[base..base + head_dim];
                let mean_square = v.iter().map(|x| x * x).sum::<f32>() / head_dim as f32;
                let inverse = (mean_square + config.norm_epsilon).sqrt().recip();
                for value in v.iter_mut() {
                    *value *= inverse;
                }
                let angle_row = &angles[t * pairs..(t + 1) * pairs];
                for j in 0..pairs {
                    let (sin, cos) = angle_row[j].sin_cos();
                    let first = v[j];
                    let second = v[j + pairs];
                    v[j] = first * cos - second * sin;
                    v[j + pairs] = first * sin + second * cos;
                }
            }
        }
        for t in 0..tokens {
            let qbase = (t * heads + head) * 3 * head_dim;
            let qrow = &qkv[qbase..qbase + head_dim];
            let mut scores = vec![0.0f32; tokens];
            let mut max = f32::NEG_INFINITY;
            for u in 0..tokens {
                let kbase = (u * heads + head) * 3 * head_dim + head_dim;
                let krow = &qkv[kbase..kbase + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qrow[d] * krow[d];
                }
                let s = dot * scale;
                scores[u] = s;
                max = max.max(s);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
            let sum = exps.iter().sum::<f32>();
            let vrow = &mut out[(t * heads + head) * head_dim..(t * heads + head + 1) * head_dim];
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for u in 0..tokens {
                    let vbase = (u * heads + head) * 3 * head_dim + 2 * head_dim;
                    let v = &qkv[vbase..vbase + head_dim];
                    acc += exps[u] / sum * v[d];
                }
                vrow[d] = acc;
            }
        }
    }
}

/// 线性层：weight [out, in] 行主序，bias [out]。
fn linear_into(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    out: &mut Vec<f32>,
) {
    out.clear();
    out.resize(rows * out_dim, 0.0);
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for (o, or_) in out[r * out_dim..(r + 1) * out_dim].iter_mut().enumerate() {
            let wr = &weight[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias[o];
            for (a, w) in xr.iter().zip(wr) {
                acc += a * w;
            }
            *or_ = acc;
        }
    }
}

/// 带权重 RMSNorm：$x \cdot \mathrm{rsqrt}(\bar{x^2} + \varepsilon) \cdot w$。
fn rms_norm(x: &[f32], weight: &[f32], epsilon: f32, out: &mut Vec<f32>) {
    let dim = weight.len();
    out.resize(x.len(), 0.0);
    for r in 0..x.len() / dim {
        let row = &x[r * dim..(r + 1) * dim];
        let mean_square = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inverse = (mean_square + epsilon).sqrt().recip();
        for (i, &value) in row.iter().enumerate() {
            out[r * dim + i] = value * inverse * weight[i];
        }
    }
}

/// LayerNorm 带权重与偏置：$(x - \bar x)\,\mathrm{rsqrt}(s^2 + \varepsilon)\,w + b$。
fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], epsilon: f32, out: &mut Vec<f32>) {
    let dim = weight.len();
    out.resize(x.len(), 0.0);
    for r in 0..x.len() / dim {
        let row = &x[r * dim..(r + 1) * dim];
        let mean = row.iter().sum::<f32>() / dim as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inverse = (variance + epsilon).sqrt().recip();
        for (i, &value) in row.iter().enumerate() {
            out[r * dim + i] = (value - mean) * inverse * weight[i] + bias[i];
        }
    }
}

/// SiLU：$x\,\sigma(x)$。
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// tile 的旋转角 [tokens + suffix, 3 × 频率]：坐标 $((i + 0.5)/d) \cdot 2 - 1$
/// 跨 (−1, 1)，角 $= 2\pi \cdot \mathrm{coord} \cdot \mathrm{base}^{-j/f}$，
/// 时间轴、高轴、宽轴各占 f 个；suffix token 角为 0。出处：mmh3 rope_angles。
fn rope_angles(
    frames: usize,
    height: usize,
    width: usize,
    suffix: usize,
    frequencies: usize,
    base: f32,
) -> Vec<f32> {
    let inverse: Vec<f32> = (0..frequencies)
        .map(|index| base.powf(-(index as f32) / frequencies as f32))
        .collect();
    let coordinate = |index: usize, size: usize| ((index as f32 + 0.5) / size as f32) * 2.0 - 1.0;
    let mut angles = Vec::with_capacity((frames * height * width + suffix) * 3 * frequencies);
    for frame in 0..frames {
        for y in 0..height {
            for x in 0..width {
                for position in [
                    coordinate(frame, frames),
                    coordinate(y, height),
                    coordinate(x, width),
                ] {
                    angles.extend(
                        inverse
                            .iter()
                            .map(|&frequency| 2.0 * std::f32::consts::PI * position * frequency),
                    );
                }
            }
        }
    }
    angles.resize(angles.len() + suffix * 3 * frequencies, 0.0);
    angles
}

/// unpatchify + 重叠融合：像素归属最后一个 start ≤ 坐标的 tile；与上方 tile
/// 按行线性融合（weight = 行/竖直重叠），再与左方 tile 按列融合
/// （weight = 列/水平重叠），顺序同参考。出处：mmh3 unpatchify_blend_kernel。
///
/// 每 token 的 3·patch_frames·patch·patch 维特征按 (通道, 时帧, y, x) 排布：
/// $idx = ((c \cdot p_f + s) \cdot p + o_y) \cdot p + o_x$。
/// 把逐 tile 投影特征反铺成像素 canvas 并在重叠区线性融合。
///
/// `projected` 为 `rows×cols` 个 tile 的投影拼接（每 tile `tile_tokens`
/// 行 × `patch_features` 列，行序帧→y→x，含 register/零 token 后缀）；
/// 像素归属"最后一个 start ≤ 坐标"的 tile，重叠区内先竖直后水平做
/// $prev\cdot(1-w)+cur\cdot w$（$w$ = 相对重叠区位置 / 重叠跨度）。
/// 返回原始 canvas [3, canvas_frames, height, width]（f32，未像素映射）。
/// 出处：mmh3 `kernels/vae.cu` unpatchify 与 `crates/mmh3-core/src/vae.rs`
/// `blend_encoded_tiles` 的线性融合式（MIT）。
pub fn unpatchify_blend(
    projected: &[f32],
    rows: &TileAxis,
    cols: &TileAxis,
    canvas_frames: usize,
    height: usize,
    width: usize,
    tile_h: usize,
    tile_w: usize,
    tile_tokens: usize,
    patch_frames: usize,
) -> Vec<f32> {
    let patch = SPATIAL_RATIO;
    let features = OUTPUT_CHANNELS * patch_frames * patch * patch;
    let mut canvas = vec![0.0f32; OUTPUT_CHANNELS * canvas_frames * height * width];
    let tile_pixel = |tile: usize, channel: usize, frame: usize, row: usize, col: usize| -> f32 {
        let token = ((frame / patch_frames) * tile_h + row / patch) * tile_w + col / patch;
        let feature = ((channel * patch_frames + frame % patch_frames) * patch + row % patch)
            * patch
            + col % patch;
        projected[(tile * tile_tokens + token) * features + feature]
    };
    let tiles_x = cols.starts.len();
    for channel in 0..OUTPUT_CHANNELS {
        for frame in 0..canvas_frames {
            for y in 0..height {
                let mut tile_row = 0;
                while tile_row + 1 < rows.starts.len() && rows.starts[tile_row + 1] <= y {
                    tile_row += 1;
                }
                for x in 0..width {
                    let mut tile_col = 0;
                    while tile_col + 1 < tiles_x && cols.starts[tile_col + 1] <= x {
                        tile_col += 1;
                    }
                    let row = y - rows.starts[tile_row];
                    let col = x - cols.starts[tile_col];
                    let tile = tile_row * tiles_x + tile_col;
                    let mut value = tile_pixel(tile, channel, frame, row, col);
                    if tile_row > 0 && row < rows.overlaps[tile_row - 1] {
                        let extent = rows.overlaps[tile_row - 1];
                        let above = tile_pixel(
                            tile - tiles_x,
                            channel,
                            frame,
                            tile_h * patch - extent + row,
                            col,
                        );
                        value = blend_weighted(above, value, row as f32 / extent as f32);
                    }
                    if tile_col > 0 && col < cols.overlaps[tile_col - 1] {
                        let extent = cols.overlaps[tile_col - 1];
                        let left = tile_pixel(
                            tile - 1,
                            channel,
                            frame,
                            row,
                            tile_w * patch - extent + col,
                        );
                        value = blend_weighted(left, value, col as f32 / extent as f32);
                    }
                    canvas[((channel * canvas_frames + frame) * height + y) * width + x] = value;
                }
            }
        }
    }
    canvas
}

// ---------------------------------------------------------------------------
// 编码器
// ---------------------------------------------------------------------------

/// 编码器 level：若干 ResNet 块（输入、输出通道对）+ 可选 downsample。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderLevel {
    pub blocks: Vec<(usize, usize)>,
    pub downsample: bool,
}

/// 编码器结构配置。h3 按 #13 catalog schema 推导（通道链与键计数闭合）；
/// tiny 为测试合成结构。
#[derive(Clone, Debug, PartialEq)]
pub struct VideoEncoderConfig {
    /// 输入通道数（3）。
    pub in_channels: usize,
    /// 逐 level 结构。
    pub levels: Vec<EncoderLevel>,
    /// norm_out / conv_out 前特征数（1024）。
    pub out_features: usize,
    /// conv_out 输出的分布参数通道数（48 = 2 × latent）。
    pub dist_channels: usize,
    /// latent 通道数（24）。
    pub latent_channels: usize,
    /// 各 downsample 的时间 stride（按 level 出现顺序），乘积 = 时间压缩比。
    /// h3 取发布编码器值 [1, 2, 2, 1]（出处：mmh3 video_encoder.rs TIME_STRIDES）。
    pub temporal_strides: Vec<usize>,
    /// GroupNorm 组数。
    pub group_norm_groups: usize,
    /// GroupNorm ε（1e-6，出处：mmh3 video_encoder NORM_EPSILON）。
    pub norm_epsilon: f32,
}

impl VideoEncoderConfig {
    /// #13 推导结构：12 个 ResNet 在 down.0..5 下，每级两个，空间压缩 16×16×4。
    pub fn h3() -> Self {
        Self {
            in_channels: 3,
            levels: vec![
                EncoderLevel {
                    blocks: vec![(128, 128), (128, 128)],
                    downsample: true,
                },
                EncoderLevel {
                    blocks: vec![(128, 256), (256, 256)],
                    downsample: true,
                },
                EncoderLevel {
                    blocks: vec![(256, 256), (256, 256)],
                    downsample: true,
                },
                EncoderLevel {
                    blocks: vec![(256, 512), (512, 512)],
                    downsample: true,
                },
                EncoderLevel {
                    blocks: vec![(512, 512), (512, 512)],
                    downsample: false,
                },
                EncoderLevel {
                    blocks: vec![(512, 1024), (1024, 1024)],
                    downsample: false,
                },
            ],
            out_features: 1024,
            dist_channels: 48,
            latent_channels: 24,
            temporal_strides: vec![1, 2, 2, 1],
            group_norm_groups: 32,
            norm_epsilon: 1e-6,
        }
    }

    /// 测试合成结构：2 level（4→8 通道）、时间 stride [2, 1]、2 组。
    pub fn tiny() -> Self {
        Self {
            in_channels: 3,
            levels: vec![
                EncoderLevel {
                    blocks: vec![(4, 4)],
                    downsample: true,
                },
                EncoderLevel {
                    blocks: vec![(4, 8)],
                    downsample: true,
                },
            ],
            out_features: 8,
            dist_channels: 4,
            latent_channels: 2,
            temporal_strides: vec![2, 1],
            group_norm_groups: 2,
            norm_epsilon: 1e-6,
        }
    }

    /// 分块编码测试结构：4 个 downsample、时间 stride [1, 2, 2, 1]（与 h3
    /// 相同，保证 17 帧 → 5 token 的不变式），通道 4→32。
    pub fn chunk_test() -> Self {
        Self {
            in_channels: 3,
            levels: vec![
                EncoderLevel {
                    blocks: vec![(4, 4), (4, 4)],
                    downsample: true,
                },
                EncoderLevel {
                    blocks: vec![(4, 8), (8, 8)],
                    downsample: true,
                },
                EncoderLevel {
                    blocks: vec![(8, 8), (8, 8)],
                    downsample: true,
                },
                EncoderLevel {
                    blocks: vec![(8, 16), (16, 16), (16, 16), (16, 16)],
                    downsample: true,
                },
                EncoderLevel {
                    blocks: vec![(16, 32), (32, 32)],
                    downsample: false,
                },
            ],
            out_features: 32,
            dist_channels: 4,
            latent_channels: 2,
            temporal_strides: vec![1, 2, 2, 1],
            group_norm_groups: 2,
            norm_epsilon: 1e-6,
        }
    }

    /// downsample 级数（= 时间 stride 个数，= log2 空间压缩比）。
    pub fn downsample_count(&self) -> usize {
        self.levels.iter().filter(|level| level.downsample).count()
    }

    /// 空间压缩比 2^(downsample 级数)。
    pub fn spatial_factor(&self) -> usize {
        1 << self.downsample_count()
    }

    /// 因果时间 stride 链作用在 `frames` 帧上的输出帧数：
    /// $T' = \lfloor(T-1)/s\rfloor + 1$ 逐级。
    pub fn temporal_output_frames(&self, frames: usize) -> usize {
        let mut frames = frames;
        for &stride in &self.temporal_strides {
            frames = (frames - 1) / stride + 1;
        }
        frames
    }

    /// 结构自洽检查：通道链、stride 个数、分组整除、分布参数 = 2 × latent。
    pub fn check(&self) -> Result<()> {
        if self.group_norm_groups == 0
            || self.temporal_strides.contains(&0)
            || self.levels.iter().any(|level| level.blocks.is_empty())
        {
            return Err(Error::spec("视频编码器组数、步幅和各级块数必须为正"));
        }
        if self.dist_channels != 2 * self.latent_channels {
            return Err(Error::spec(format!(
                "分布参数 {dist} 应为 2 × latent 通道",
                dist = self.dist_channels
            )));
        }
        if self.temporal_strides.len() != self.downsample_count() {
            return Err(Error::spec(format!(
                "时间 stride {} 个 ≠ downsample {} 级",
                self.temporal_strides.len(),
                self.downsample_count()
            )));
        }
        let first = match self.levels.first().and_then(|level| level.blocks.first()) {
            Some(first) => first,
            None => return Err(Error::spec("编码器无块")),
        };
        // conv_in 的输出即首块输入（#13 为 128），不从 in_channels 起算。
        let mut channels = first.1;
        for level in &self.levels {
            for (input, output) in &level.blocks {
                if *input != channels || *output == 0 {
                    return Err(Error::spec(format!(
                        "通道链断裂：块 ({input}, {output}) 期望输入 {channels}"
                    )));
                }
                if *output % self.group_norm_groups != 0 || channels % self.group_norm_groups != 0 {
                    return Err(Error::spec(format!(
                        "通道 {channels}→{output} 不能被 {g} 组整除",
                        g = self.group_norm_groups
                    )));
                }
                channels = *output;
            }
        }
        if channels != self.out_features {
            return Err(Error::spec(format!(
                "末级特征 {channels} ≠ out_features {}",
                self.out_features
            )));
        }
        Ok(())
    }
}

/// 一个 ResNet 块的权重。
#[derive(Clone, Debug)]
pub struct ResNetWeights {
    /// conv1 [out, in, 3, 3, 3] 与 bias。
    pub conv1: (Vec<f32>, Vec<f32>),
    /// conv2 [out, out, 3, 3, 3] 与 bias。
    pub conv2: (Vec<f32>, Vec<f32>),
    /// norm1 [in] 与 bias（GroupNorm）。
    pub norm1: (Vec<f32>, Vec<f32>),
    /// norm2 [out] 与 bias。
    pub norm2: (Vec<f32>, Vec<f32>),
    /// nin_shortcut [out, in, 1, 1, 1] 与 bias（通道变化时存在）。
    pub nin_shortcut: Option<(Vec<f32>, Vec<f32>)>,
}

/// 一个 level 的权重。
#[derive(Clone, Debug)]
pub struct EncoderLevelWeights {
    pub blocks: Vec<ResNetWeights>,
    /// downsample [out, out, 3, 3, 3] 与 bias。
    pub downsample: Option<(Vec<f32>, Vec<f32>)>,
}

/// 编码器权重，全部解码为 f32 行主序。
#[derive(Clone, Debug)]
pub struct VideoEncoderWeights {
    /// conv_in [out, 3, 3, 3, 3] 与 bias。
    pub conv_in: (Vec<f32>, Vec<f32>),
    pub levels: Vec<EncoderLevelWeights>,
    /// norm_out [out_features] 与 bias。
    pub norm_out: (Vec<f32>, Vec<f32>),
    /// conv_out [dist, out_features, 3, 3, 3] 与 bias。
    pub conv_out: (Vec<f32>, Vec<f32>),
    /// quant_conv [dist, dist, 1, 1, 1] 与 bias。
    pub quant_conv: (Vec<f32>, Vec<f32>),
}

impl VideoEncoderWeights {
    /// 从权重头部按 #13 schema 键装载并逐键校验形状；非有限/上溢拒绝。
    pub fn from_index(index: &Index, config: &VideoEncoderConfig) -> Result<Self> {
        let conv =
            |key: &str, out: usize, input: usize, k: usize| -> Result<(Vec<f32>, Vec<f32>)> {
                Ok((
                    Self::tensor(
                        index,
                        &format!("{key}.weight"),
                        &[out, input, k, k, k],
                        out * input * k * k * k,
                    )?,
                    Self::tensor(index, &format!("{key}.bias"), &[out], out)?,
                ))
            };
        let pointwise = |key: &str, out: usize, input: usize| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((
                Self::tensor(
                    index,
                    &format!("{key}.weight"),
                    &[out, input, 1, 1, 1],
                    out * input,
                )?,
                Self::tensor(index, &format!("{key}.bias"), &[out], out)?,
            ))
        };
        let norm = |key: &str, count: usize| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((
                Self::tensor(index, &format!("{key}.weight"), &[count], count)?,
                Self::tensor(index, &format!("{key}.bias"), &[count], count)?,
            ))
        };
        let mut levels = Vec::with_capacity(config.levels.len());
        for (level_index, level) in config.levels.iter().enumerate() {
            let mut blocks = Vec::with_capacity(level.blocks.len());
            for (block_index, (input, output)) in level.blocks.iter().enumerate() {
                let prefix = format!("encoder.down.{level_index}.block.{block_index}");
                blocks.push(ResNetWeights {
                    conv1: conv(&format!("{prefix}.conv1"), *output, *input, 3)?,
                    conv2: conv(&format!("{prefix}.conv2"), *output, *output, 3)?,
                    norm1: norm(&format!("{prefix}.norm1"), *input)?,
                    norm2: norm(&format!("{prefix}.norm2"), *output)?,
                    nin_shortcut: (input != output)
                        .then(|| pointwise(&format!("{prefix}.nin_shortcut"), *output, *input))
                        .transpose()?,
                });
            }
            levels.push(EncoderLevelWeights {
                blocks,
                downsample: level
                    .downsample
                    .then(|| {
                        let last = level.blocks.last().unwrap().1;
                        conv(
                            &format!("encoder.down.{level_index}.downsample.conv"),
                            last,
                            last,
                            3,
                        )
                    })
                    .transpose()?,
            });
        }
        Ok(Self {
            conv_in: conv(
                "encoder.conv_in",
                config.levels[0].blocks[0].1,
                config.in_channels,
                3,
            )?,
            levels,
            norm_out: norm("encoder.norm_out", config.out_features)?,
            conv_out: conv(
                "encoder.conv_out",
                config.dist_channels,
                config.out_features,
                3,
            )?,
            quant_conv: pointwise("quant_conv", config.dist_channels, config.dist_channels)?,
        })
    }

    /// 测试合成入口：直接给定 f32 权重。
    pub fn from_parts(
        conv_in: (Vec<f32>, Vec<f32>),
        levels: Vec<EncoderLevelWeights>,
        norm_out: (Vec<f32>, Vec<f32>),
        conv_out: (Vec<f32>, Vec<f32>),
        quant_conv: (Vec<f32>, Vec<f32>),
    ) -> Self {
        Self {
            conv_in,
            levels,
            norm_out,
            conv_out,
            quant_conv,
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

/// 编码采样模式：mean（确定性）或采样 mean + std·noise。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeMode {
    /// 取后验 mean（测试固定该模式保证确定性）。
    Mean,
    /// 采样 mean + std · N(0, 1)，噪声由 SplitMix64 + Box-Muller 确定性生成。
    Sample { seed: u64 },
}

/// 视频编码器：结构 + 权重 + latent 统计。
#[derive(Clone, Debug)]
pub struct VideoEncoder {
    config: VideoEncoderConfig,
    weights: VideoEncoderWeights,
    stats: LatentStats,
}

impl VideoEncoder {
    /// 组合编码器；结构不自洽报 `Kind::Spec`。
    pub fn new(
        config: VideoEncoderConfig,
        weights: VideoEncoderWeights,
        stats: LatentStats,
    ) -> Result<Self> {
        config.check()?;
        Ok(Self {
            config,
            weights,
            stats,
        })
    }

    /// 静图 [H, W, 3] f32 [0, 1] → 1 个 latent 帧 [C, 1, H/16, W/16]（已归一化）。
    ///
    /// 时间 taps = 1（只读当前帧，出处：mmh3 Temporal::Frame）。
    /// 高宽须为 SPATIAL_RATIO 倍数，否则 `Kind::Shape`。
    pub fn encode_picture(&self, picture: &[f32], height: usize, width: usize) -> Result<Vec<f32>> {
        self.check_spatial(height, width)?;
        let posterior = self.encode_plain(picture, 1, height, width, 1)?;
        // plane = 每 latent 帧的空间位置数（H/16 × W/16）。
        let factor = self.config.spatial_factor();
        let plane = height / factor * width / factor;
        self.finish(posterior, plane, &EncodeMode::Mean)
    }

    /// 剪辑 [F, H, W, 3] f32 [0, 1] → latent [C, L, H/16, W/16]（已归一化）。
    ///
    /// 17 帧分块（尾部丢 3 token），短尾剪辑重复末帧补齐；
    /// $L = \lceil F/17\rceil \cdot 5 - 3$。要求配置满足 17 帧 → 5 token
    /// 不变式（时间 stride 链），否则 `Kind::Spec`。
    pub fn encode_clip(
        &self,
        pixels: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        mode: &EncodeMode,
    ) -> Result<Vec<f32>> {
        self.check_spatial(height, width)?;
        if frames == 0 || pixels.len() != frames * height * width * OUTPUT_CHANNELS {
            return Err(Error::shape(format!(
                "剪辑数据 {} 值 ≠ {frames} 帧 {width}×{height}×3",
                pixels.len()
            )));
        }
        if self.config.temporal_output_frames(17) != super::CHUNK_TOKENS {
            return Err(Error::spec(format!(
                "时间 stride 链 {strides:?} 不把 17 帧映射到 {expected} token，不能分块编码",
                strides = self.config.temporal_strides,
                expected = super::CHUNK_TOKENS
            )));
        }
        let plane = height * width * OUTPUT_CHANNELS;
        let clips = frames.div_ceil(super::CLIP_LENGTH);
        let latent_frames = clips * super::CHUNK_TOKENS - super::TOKEN_DROP;
        let kept = latent_frames - (clips - 1) * super::CHUNK_TOKENS;
        let factor = self.config.spatial_factor();
        let latent_plane = height / factor * width / factor;
        let mut mean =
            Vec::with_capacity(self.config.latent_channels * latent_frames * latent_plane);
        let mut std = Vec::with_capacity(mean.capacity());
        for clip in 0..clips {
            let available = frames - clip * super::CLIP_LENGTH;
            let is_last = clip + 1 == clips;
            // 末剪辑只编码 kept token 读得到的帧 4·(kept−1)+1（因果卷积），
            // 不足部分重复整个输入的末帧补齐（出处：mmh3 tile_input_kernel
            // source_frame = min(frame_offset + frame, canvas_frames − 1)）。
            let want = if is_last {
                (super::TEMPORAL_RATIO * (kept - 1) + 1).min(super::CLIP_LENGTH)
            } else {
                super::CLIP_LENGTH
            };
            let available = available.min(want);
            let mut clip_pixels = vec![0.0f32; want * plane];
            for frame in 0..want {
                let source = frame.min(available - 1);
                let absolute = (clip * super::CLIP_LENGTH + source).min(frames - 1);
                clip_pixels[frame * plane..(frame + 1) * plane]
                    .copy_from_slice(&pixels[absolute * plane..][..plane]);
            }
            let posterior = self.encode_plain(&clip_pixels, want, height, width, 3)?;
            let expected = (if is_last { kept } else { super::CHUNK_TOKENS }) * latent_plane;
            if posterior.mean.len() != expected * self.config.latent_channels {
                return Err(Error::spec(format!(
                    "剪辑 {clip} 编码出 {} 个 mean 值，期望 {expected} 个 latent 像素 × 通道",
                    posterior.mean.len() / self.config.latent_channels
                )));
            }
            mean.extend_from_slice(&posterior.mean);
            std.extend_from_slice(&posterior.std);
        }
        // 归一化一次作用于全部 latent 帧：plane = 帧数 × 每帧空间位置。
        self.finish(Posterior { mean, std }, latent_frames * latent_plane, mode)
    }

    fn check_spatial(&self, height: usize, width: usize) -> Result<()> {
        let factor = self.config.spatial_factor();
        if height == 0 || width == 0 || height % factor != 0 || width % factor != 0 {
            return Err(Error::shape(format!(
                "{width}×{height} 须为 {factor} 的倍数"
            )));
        }
        Ok(())
    }

    /// 非分块的因果编码（每剪辑内部）：输入 [T, H, W, 3] f32 [0, 1]。
    fn encode_plain(
        &self,
        pixels: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        taps: usize,
    ) -> Result<Posterior> {
        let (h3, w3) = (height, width);
        // 输入归一化（ImageNet 常数，出处：mmh3 tile_input_kernel）。
        let mut x = vec![0.0f32; pixels.len()];
        for (i, &value) in pixels.iter().enumerate() {
            let channel = i % OUTPUT_CHANNELS;
            x[i] = (value - PIXEL_MEAN[channel]) / PIXEL_STD[channel];
        }
        let config = &self.config;
        let weights = &self.weights;
        let (mut t, mut h, mut w, mut cin) = (frames, h3, w3, config.in_channels);
        x = conv3d_causal(
            &x,
            t,
            h,
            w,
            cin,
            &weights.conv_in.0,
            &weights.conv_in.1,
            taps,
            1,
            1,
        );
        cin = config.levels[0].blocks[0].1;
        let mut stride_index = 0;
        for (level_w, level_c) in weights.levels.iter().zip(config.levels.iter()) {
            for (block_w, &(_, output)) in level_w.blocks.iter().zip(level_c.blocks.iter()) {
                let normalized = group_norm_silu(
                    &x,
                    t,
                    h,
                    w,
                    cin,
                    &block_w.norm1.0,
                    &block_w.norm1.1,
                    config.group_norm_groups,
                    config.norm_epsilon,
                );
                let convolved = conv3d_causal(
                    &normalized,
                    t,
                    h,
                    w,
                    cin,
                    &block_w.conv1.0,
                    &block_w.conv1.1,
                    taps,
                    1,
                    1,
                );
                let residual = match &block_w.nin_shortcut {
                    Some((weight, bias)) => pointwise_conv(&x, cin, weight, bias),
                    None => x.clone(),
                };
                let normalized2 = group_norm_silu(
                    &convolved,
                    t,
                    h,
                    w,
                    output,
                    &block_w.norm2.0,
                    &block_w.norm2.1,
                    config.group_norm_groups,
                    config.norm_epsilon,
                );
                let mut next = conv3d_causal(
                    &normalized2,
                    t,
                    h,
                    w,
                    output,
                    &block_w.conv2.0,
                    &block_w.conv2.1,
                    taps,
                    1,
                    1,
                );
                for (value, source) in next.iter_mut().zip(&residual) {
                    *value += source;
                }
                x = next;
                cin = output;
            }
            if level_c.downsample {
                let (weight, bias) = level_w.downsample.as_ref().expect("downsample 权重");
                let time_stride = config.temporal_strides[stride_index];
                stride_index += 1;
                x = conv3d_causal(&x, t, h, w, cin, weight, bias, taps, time_stride, 2);
                t = (t - 1) / time_stride + 1;
                h = (h - 1) / 2 + 1;
                w = (w - 1) / 2 + 1;
            }
        }
        let normalized = group_norm_silu(
            &x,
            t,
            h,
            w,
            cin,
            &weights.norm_out.0,
            &weights.norm_out.1,
            config.group_norm_groups,
            config.norm_epsilon,
        );
        let moments = conv3d_causal(
            &normalized,
            t,
            h,
            w,
            cin,
            &weights.conv_out.0,
            &weights.conv_out.1,
            taps,
            1,
            1,
        );
        // quant_conv 为 1×1×1 点卷积：dist → dist（#13 为 [48,48,1,1,1]）。
        let moments = pointwise_conv(
            &moments,
            config.dist_channels,
            &weights.quant_conv.0,
            &weights.quant_conv.1,
        );
        // 48 路分布参数：前 24 mean、后 24 logvar；σ = exp(0.5·clamp(logvar, −30, 20))。
        let plane = t * h * w;
        let mut mean = Vec::with_capacity(config.latent_channels * plane);
        let mut std = Vec::with_capacity(mean.capacity());
        for p in 0..plane {
            for c in 0..config.latent_channels {
                mean.push(moments[p * config.dist_channels + c]);
                let logvar = moments[p * config.dist_channels + config.latent_channels + c];
                std.push((0.5 * logvar.clamp(-30.0, 20.0)).exp());
            }
        }
        Ok(Posterior { mean, std })
    }

    /// 分布参数 → 按模式取 latent → 归一化一次。
    fn finish(
        &self,
        posterior: Posterior,
        latent_plane: usize,
        mode: &EncodeMode,
    ) -> Result<Vec<f32>> {
        let latent = match mode {
            EncodeMode::Mean => posterior.mean,
            EncodeMode::Sample { seed } => {
                let mut noise = gaussian_rng(*seed);
                let mut sampled = Vec::with_capacity(posterior.mean.len());
                for (m, s) in posterior.mean.iter().zip(posterior.std.iter()) {
                    sampled.push(m + s * noise());
                }
                sampled
            }
        };
        // 剪辑按时间顺序拼成 [plane,C]，整片转置后才能按通道归一化。
        let channels = self.config.latent_channels;
        let mut ordered = vec![0.; latent.len()];
        for (p, row) in latent.chunks_exact(channels).enumerate() {
            for (c, &value) in row.iter().enumerate() {
                ordered[c * latent_plane + p] = value;
            }
        }
        Ok(self.stats.normalize(&ordered, latent_plane))
    }
}

/// 后验参数 [F, H, W, C] 各一份，归一化前转置。
struct Posterior {
    mean: Vec<f32>,
    std: Vec<f32>,
}

/// 确定性标准正态噪声（SplitMix64 + Box-Muller，f64 归约属主机侧高精度）。
fn gaussian_rng(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed;
    let mut spare: Option<f64> = None;
    let mut next = move || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let z = z ^ (z >> 31);
        (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    };
    move || {
        if let Some(value) = spare {
            spare = None;
            return value as f32;
        }
        let u1 = next().max(1e-12);
        let u2 = next();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        spare = Some(radius * theta.sin());
        (radius * theta.cos()) as f32
    }
}

/// 因果 3D 卷积（f32）：时间 front pad taps−1 无后 pad，空间 reflect pad 1。
///
/// `x` [T, H, W, Cin]；weight [Cout, Cin, 3, 3, 3] 行主序（t, y, x 最后）。
/// 输出 [T', H', W', Cout]，$T' = \lfloor(T-1)/s_t\rfloor + 1$。
///
/// 空间 padding 与 stride 相关（出处：mmh3 video_encoder im2col/conv3d）：
/// stride 1 时 reflect pad 1（九宫格居中）；stride 2（downsample）时 pad 0
/// （tap 向前偏移，右边缘 reflect）。
fn conv3d_causal(
    x: &[f32],
    t: usize,
    h: usize,
    w: usize,
    cin: usize,
    weight: &[f32],
    bias: &[f32],
    taps: usize,
    time_stride: usize,
    spatial_stride: usize,
) -> Vec<f32> {
    let (out_t, out_h, out_w) = (
        (t - 1) / time_stride + 1,
        (h - 1) / spatial_stride + 1,
        (w - 1) / spatial_stride + 1,
    );
    let pad = if spatial_stride == 1 { 1 } else { 0 };
    let cout = weight.len() / (cin * 27);
    let mut out = vec![0.0f32; out_t * out_h * out_w * cout];
    for ot in 0..out_t {
        for oy in 0..out_h {
            for ox in 0..out_w {
                for oc in 0..cout {
                    let mut acc = bias[oc];
                    for kt in 0..taps {
                        let st =
                            ot as isize * time_stride as isize + kt as isize - (taps - 1) as isize;
                        if st < 0 {
                            continue;
                        }
                        if st >= t as isize {
                            break;
                        }
                        let st = st as usize;
                        for ky in 0..3usize {
                            for kx in 0..3usize {
                                let sy = reflect(
                                    oy as isize * spatial_stride as isize + ky as isize
                                        - pad as isize,
                                    h,
                                );
                                let sx = reflect(
                                    ox as isize * spatial_stride as isize + kx as isize
                                        - pad as isize,
                                    w,
                                );
                                let base = ((st * h + sy) * w + sx) * cin;
                                for ci in 0..cin {
                                    acc += x[base + ci]
                                        * weight[(oc * cin + ci) * 27
                                            + (3 - taps + kt) * 9
                                            + ky * 3
                                            + kx];
                                }
                            }
                        }
                    }
                    out[((ot * out_h + oy) * out_w + ox) * cout + oc] = acc;
                }
            }
        }
    }
    out
}

/// reflect padding 索引：越界镜像（端点不重复，出处：mmh3 reflect）。
fn reflect(index: isize, length: usize) -> usize {
    let length = length as isize;
    if length == 1 {
        return 0;
    }
    // 周期 2(L−1) 三角反射（出处：mmh3 video_encoder.cu reflect；对
    // |index| < 2L−2 与其单反射形式逐点一致，L=1 退化为 0）。
    let period = 2 * (length - 1);
    let mut m = index % period;
    if m < 0 {
        m += period;
    }
    if m < length {
        m as usize
    } else {
        (period - m) as usize
    }
}

/// GroupNorm + SiLU：分组统计逐帧独立（每帧每组的 像素 × 组内通道），
/// 与 3D 特征 [T, H, W, C] 的 GroupNorm 语义一致
/// （出处：mmh3 video_encoder group_norm_statistics "each frame with its
/// own statistics"）。$var$ 用 $\overline{x^2} - \bar x^2$，f64 归约。
fn group_norm_silu(
    x: &[f32],
    t: usize,
    h: usize,
    w: usize,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
    groups: usize,
    epsilon: f32,
) -> Vec<f32> {
    let group_channels = channels / groups;
    let mut out = vec![0.0f32; x.len()];
    for frame in 0..t {
        let base = frame * h * w * channels;
        for group in 0..groups {
            let first = group * group_channels;
            let last = first + group_channels;
            let mut sum = 0.0f64;
            let mut sum_squares = 0.0f64;
            for channel in first..last {
                for pixel in 0..h * w {
                    let v = x[base + (pixel * channels + channel)] as f64;
                    sum += v;
                    sum_squares += v * v;
                }
            }
            let count = (h * w * group_channels) as f64;
            let mean = sum / count;
            let variance = (sum_squares / count - mean * mean).max(0.0);
            let inverse = (variance + epsilon as f64).sqrt().recip();
            for channel in first..last {
                let (gw, gb) = (weight[channel], bias[channel]);
                for pixel in 0..h * w {
                    let index = base + (pixel * channels + channel);
                    let v = x[index] as f64;
                    let normalized = ((v - mean) * inverse * gw as f64 + gb as f64) as f32;
                    out[index] = silu(normalized);
                }
            }
        }
    }
    out
}

/// 1×1×1 点卷积：weight [out, in]，bias [out]。
fn pointwise_conv(x: &[f32], cin: usize, weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let cout = weight.len() / cin;
    let rows = x.len() / cin;
    let mut out = vec![0.0f32; rows * cout];
    for r in 0..rows {
        for oc in 0..cout {
            let mut acc = bias[oc];
            for ci in 0..cin {
                acc += x[r * cin + ci] * weight[oc * cin + ci];
            }
            out[r * cout + oc] = acc;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 管线 VAE 后端抽象实现（pipeline::execute trait；主机参考）
// ---------------------------------------------------------------------------

/// 主机参考视频解码后端：`decode_full` 的整组帧作单片移交（首帧 0）。
///
/// 流式粒度为整片
/// 单元是 sm70 GPU 后端 `VideoDecoderGpu`）。
impl VideoDecoding for VideoDecoder {
    fn decode_each_chunk(
        &mut self,
        latent: &[f32],
        shape: [usize; 4],
        on_chunk: &mut dyn FnMut(DecodedVideoChunk) -> Result<()>,
    ) -> Result<usize> {
        let frames = self.decode_full(latent, shape)?;
        let total = frames.frame_count();
        on_chunk(DecodedVideoChunk {
            first_frame: 0,
            frames: total,
            planes: frames.as_slice().to_vec(),
        })?;
        Ok(total)
    }
}

/// 主机参考视频编码后端（透传固有方法；UFCS 消解同名歧义）。
impl VideoEncoding for VideoEncoder {
    fn encode_picture(&mut self, picture: &[f32], height: usize, width: usize) -> Result<Vec<f32>> {
        VideoEncoder::encode_picture(self, picture, height, width)
    }

    fn encode_clip(
        &mut self,
        pixels: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        mode: &EncodeMode,
    ) -> Result<Vec<f32>> {
        VideoEncoder::encode_clip(self, pixels, frames, height, width, mode)
    }
}
