//! 视频/音频 VAE：视频 24 通道与音频 32 通道 latent 的双向编解码。
//!
//! 主机参考实现全程 f32（视频权重源 F16、音频权重源 F32，装载时解码为 f32），
//! 归一化（latent mean/std）正逆变换各只做一次。解码按真实边界上下文、
//! 前置裁剪与重叠权重融合输出 CPU 帧队列，跨块保留重叠区与全局时间戳。
//!
//! 分块几何（空间 tile、时间片、RoPE 角、融合顺序）移植自 MIT 参考实现 mmh3
//! （`crates/mmh3-core/src/vae.rs`、`crates/mmh3-cuda/src/vae.rs`、
//! `kernels/vae.cu`、`kernels/audio_vae.cu`、`kernels/audio_encoder.cu`），
//! 逐式对照，见各函数出处注释。
//!
//! 约束：
//! - 默认构建不依赖 CUDA；主机参考不是生产回退，生产路径为的 CUDA 内核；
//! - 帧数规则 $F = 17k+5$、$T_v = 5k+2$、$T_a = \mathrm{round}(40F/24)$（见 latent）；
//! - 目标与参考宽高均为正的 32 倍数；参考视频先限制为目标长度再向下对齐，
//!   少于 5 帧报错（见 inputs）。

pub mod abi;
pub mod audio;
pub mod gpu;
pub mod inputs;
pub mod latent;
pub mod video;

use crate::error::{Error, Result};

/// 像素每 latent 位置的空间压缩比（高、宽各 16）。
pub const SPATIAL_RATIO: usize = 16;
/// 像素每 latent 位置的时间压缩比（每 latent 帧 4 像素帧）。
pub const TEMPORAL_RATIO: usize = 4;
/// 编码器每次消耗的剪辑帧数。
pub const CLIP_LENGTH: usize = 17;
/// 编码器从一次运行尾部丢弃的 latent 帧数。
pub const TOKEN_DROP: usize = 3;
/// 每片起始 latent 帧数：$\lceil$CLIP_LENGTH / TEMPORAL_RATIO$\rceil$ = 5。
pub const CHUNK_TOKENS: usize = CLIP_LENGTH.div_ceil(TEMPORAL_RATIO);
/// 每片在起始之外多解码的 latent 帧数：(5 − 3 mod 5) mod 5 = 2。
pub const CHUNK_OVERLAP_TOKENS: usize = (CHUNK_TOKENS - TOKEN_DROP % CHUNK_TOKENS) % CHUNK_TOKENS;
/// 每部分解码开头被丢弃的帧数：(4 − 17 mod 4) mod 4 = 3。
pub const FRAME_PRE_PADDING: usize =
    (TEMPORAL_RATIO - CLIP_LENGTH % TEMPORAL_RATIO) % TEMPORAL_RATIO;
/// 相邻片之间融合的帧数：2 × 4 − 3 = 5。
pub const FRAME_OVERLAP: usize = CHUNK_OVERLAP_TOKENS * TEMPORAL_RATIO - FRAME_PRE_PADDING;
/// 一片解码出的前 20 帧（丢前置前），5 × 4 = 20。
pub const CHUNK_FRAMES: usize = CHUNK_TOKENS * TEMPORAL_RATIO;
/// 解码 tile 的边长（像素），即训练时的尺寸；RoPE 跨整个 tile。
pub const DEFAULT_TILE_SIZE: usize = 256;
/// 相邻 tile 的最小重叠像素数。
pub const DEFAULT_TILE_OVERLAP_MIN: usize = 32;

/// 输出像素映射的均值 [R, G, B]，$v_{out} = \mathrm{clamp}(v\cdot\sigma + \mu, 0, 1)$。
pub const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// 输出像素映射的标准差 [R, G, B]。
pub const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// 输出视频帧率。
pub const VIDEO_FPS: f64 = 24.0;

/// 一个轴上的 tile 划分：每个 tile 等长，相邻 tile 带重叠。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileAxis {
    /// 每个 tile 起点（像素）。
    pub starts: Vec<usize>,
    /// tile 边长（像素）；单 tile 时为轴长。
    pub length: usize,
    /// tile i 与 tile i+1 的重叠像素数。
    pub overlaps: Vec<usize>,
}

/// 把长度为 `length` 的轴切成 tile_size 的 tile（出处：mmh3 `split_tiles`）。
///
/// 轴长不超过 tile 时单 tile 覆盖全轴；否则自增 tile 数直到
/// $tile\_size \cdot n - \sum overlaps \ge length$，把超出部分按
/// SPATIAL_RATIO 为单位循环加进各重叠（保证末 tile 恰落网格边缘），
/// 起点由重叠反推：$start_{i+1} = start_i + tile\_size - overlap_i$。
pub fn split_tiles(length: usize, tile_size: usize, overlap_min: usize) -> TileAxis {
    if tile_size >= length {
        return TileAxis {
            starts: vec![0],
            length,
            overlaps: Vec::new(),
        };
    }
    let mut count = length.div_ceil(tile_size);
    let (mut overlaps, remaining) = loop {
        let overlaps = vec![overlap_min; count - 1];
        let covered = tile_size * count - overlaps.iter().sum::<usize>();
        if covered >= length {
            break (overlaps, covered - length);
        }
        count += 1;
    };
    for unit in 0..remaining / SPATIAL_RATIO {
        let index = unit % (count - 1);
        overlaps[index] += SPATIAL_RATIO;
    }
    let mut starts = vec![0];
    for overlap in &overlaps {
        starts.push(starts.last().unwrap() + tile_size - overlap);
    }
    TileAxis {
        starts,
        length: tile_size,
        overlaps,
    }
}

/// 校验 tile 几何：tile 边长须为 SPATIAL_RATIO 倍数、重叠小于边长且为
/// SPATIAL_RATIO 倍数，否则返回 `Kind::Shape`。
pub fn check_tile_geometry(tile_size: usize, overlap_min: usize) -> Result<()> {
    if tile_size == 0
        || !tile_size.is_multiple_of(SPATIAL_RATIO)
        || overlap_min >= tile_size
        || !overlap_min.is_multiple_of(SPATIAL_RATIO)
    {
        return Err(Error::shape(format!(
            "tile 边长 {tile_size} 须为 {SPATIAL_RATIO} 的倍数，重叠 {overlap_min} 须小于边长且为 {SPATIAL_RATIO} 的倍数"
        )));
    }
    Ok(())
}

/// 线性加权融合（出处：mmh3 `write_frames`/`unpatchify_blend` 的融合式）：
/// $prev\cdot(1-w) + cur\cdot w$。重叠融合权重一律取行（列、帧）位置除以重叠跨度。
pub fn blend_weighted(previous: f32, current: f32, weight: f32) -> f32 {
    previous * (1.0 - weight) + current * weight
}

/// 一个 latent 帧数为 `latent_frames` 的潜变量按片解码的计划。
///
/// 末尾补 `pad_tokens` 个末帧副本使各片满 7 个 latent 帧；`frames` 为
/// 去掉补帧贡献后的总像素帧数。出处：mmh3 `TemporalPlan`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemporalPlan {
    /// 为使各片完整而追加的末帧副本数。
    pub pad_tokens: usize,
    /// 片数。
    pub chunks: usize,
    /// 解码输出的总像素帧数。
    pub frames: usize,
}

impl TemporalPlan {
    /// 按 5 帧起始 + 2 帧重叠、每部分丢 3 帧前置的规则计算计划。
    pub fn new(latent_frames: usize) -> Self {
        let pseudo_total = latent_frames + TOKEN_DROP;
        let mut pad_tokens = (CHUNK_TOKENS - pseudo_total % CHUNK_TOKENS) % CHUNK_TOKENS;
        let mut chunks = (pseudo_total + pad_tokens) / CHUNK_TOKENS - 1;
        if chunks < 1 {
            pad_tokens += CHUNK_TOKENS;
            chunks += 1;
        }
        let padded = latent_frames + pad_tokens;
        let mut frames = 0;
        let mut final_overlap = 0;
        for chunk in 0..chunks {
            let (first, last) = Self::chunk_tokens(chunk, padded);
            let clip_frames = (last - first) * TEMPORAL_RATIO;
            for part in 0..2 {
                let start = part * CHUNK_FRAMES;
                let end = (start + CHUNK_FRAMES).min(clip_frames);
                let kept = end.saturating_sub(start).saturating_sub(FRAME_PRE_PADDING);
                if part == 0 {
                    frames += kept;
                } else {
                    final_overlap = kept;
                }
            }
        }
        frames += final_overlap;
        // 补帧贡献的像素帧要扣掉：落在片尾边界内的补帧只贡献 17 mod 4 = 1 帧，
        // 其余贡献 4 帧。
        let padded_frames: usize = (0..pad_tokens)
            .map(|index| {
                let intra_tail = CLIP_LENGTH % TEMPORAL_RATIO;
                if intra_tail != 0 && (latent_frames + index).is_multiple_of(CHUNK_TOKENS) {
                    intra_tail
                } else {
                    TEMPORAL_RATIO
                }
            })
            .sum();
        TemporalPlan {
            pad_tokens,
            chunks,
            frames: frames - padded_frames,
        }
    }

    /// 第 `chunk` 片解码补零后 latent 的帧区间 [first, last)。
    pub fn chunk_tokens(chunk: usize, padded_frames: usize) -> (usize, usize) {
        let first = chunk * CHUNK_TOKENS;
        (
            first.min(padded_frames),
            (first + CHUNK_TOKENS + CHUNK_OVERLAP_TOKENS).min(padded_frames),
        )
    }
}
