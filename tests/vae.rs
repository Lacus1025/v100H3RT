//! 视频/音频 VAE 与条件段集成测试。
//!
//! 全部为真实计算：合成 tiny/chunk_test 权重走完整前向，固定值来自
//! 结构公式与 mmh3 参考实现的移植对照
//! 出处：mmh3 `crates/mmh3-core/src/vae.rs` 测试）。不读真实 12/13 号
//! 权重（不可读，见报告缺口）。

mod common;

use std::path::Path;

use v100h3rt::dit::layout::{
    ConditionSegment, ConditionSegmentKind, ConditionalLayout, KeyframeShape, PackedLayout,
    ReferenceShape, Segment, SegmentKind,
};
use v100h3rt::dit::timestep::{
    AUDIO_CONDITION_TIMESTEP, ConditionalStepTimesteps, Modality, VIDEO_CONDITION_TIMESTEP,
};
use v100h3rt::error::Kind;
use v100h3rt::vae::audio::{
    AudioDecoder, AudioDecoderConfig, AudioDecoderWeights, AudioEncoder, AudioEncoderConfig,
    AudioEncoderHeadWeights, AudioEncoderWeights, AudioWaveform, EncoderBlockWeights,
    EncoderUnitWeights, ResBlockWeights, SnakeBetaWeights,
};
use v100h3rt::vae::inputs::{
    REFERENCE_AREA_MAX, TARGET_ALIGNMENT, reference_image_size, reference_video_frames,
    target_size_check,
};
use v100h3rt::vae::latent::{AudioGrid, LatentStats, VideoClip, VideoGrid};
use v100h3rt::vae::video::{
    EncodeMode, EncoderLevelWeights, ResNetWeights, VideoDecoder, VideoDecoderConfig,
    VideoDecoderWeights, VideoEncoder, VideoEncoderConfig, VideoEncoderWeights, VideoFrames,
    VitBlockWeights, unpatchify_blend,
};
use v100h3rt::vae::{
    FRAME_OVERLAP, PIXEL_MEAN, PIXEL_STD, SPATIAL_RATIO, TemporalPlan, TileAxis,
    check_tile_geometry, split_tiles,
};
use v100h3rt::weights::header::{DType, Index};
use v100h3rt::weights::load::f32_to_f16_bits;

use common::{Tensor, emit_header, write_long};

/// 确定性 LCG 填充 [−1, 1)。
fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u32 << 23) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// 合成 safetensors：按 tensors 顺序把 data 字节串接后写数据区。
fn index_with_data(dir: &Path, file: &str, tensors: &[Tensor], data: &[Vec<u8>]) -> Index {
    let (header, _) = emit_header(tensors);
    let mut bytes = Vec::new();
    for chunk in data {
        bytes.extend_from_slice(chunk);
    }
    let path = write_long(dir, file, &header, &bytes);
    Index::open(&path).unwrap()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// f32 → F16 字节（往返精度内；来源：crate 内 `f32_to_f16_bits`）。
fn f16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        out.extend_from_slice(&f32_to_f16_bits(*v).to_le_bytes());
    }
    out
}

fn f16_bytes_bits(bits: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len() * 2);
    for b in bits {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// 几何与时间计划
// ---------------------------------------------------------------------------

#[test]
fn temporal_plan_pins() {
    assert_eq!(
        TemporalPlan::new(2),
        TemporalPlan {
            pad_tokens: 5,
            chunks: 1,
            frames: 5
        }
    );
    assert_eq!(
        TemporalPlan::new(7),
        TemporalPlan {
            pad_tokens: 0,
            chunks: 1,
            frames: 22
        }
    );
    assert_eq!(
        TemporalPlan::new(12),
        TemporalPlan {
            pad_tokens: 0,
            chunks: 2,
            frames: 39
        }
    );
    assert_eq!(
        TemporalPlan::new(37),
        TemporalPlan {
            pad_tokens: 0,
            chunks: 7,
            frames: 124
        }
    );
    // 片帧区间：每片 5 起始 + 2 重叠。
    assert_eq!(TemporalPlan::chunk_tokens(0, 12), (0, 7));
    assert_eq!(TemporalPlan::chunk_tokens(1, 12), (5, 12));
    // 帧数规则自洽：$F_{px} = 17k+5$、$T_v = 5k+2$ ⇒ $F_{px} = (17T_v - 9)/5$。
    for k in 0..4usize {
        let latent = 5 * k + 2;
        assert_eq!(TemporalPlan::new(latent).frames, (17 * latent - 9) / 5);
    }
}

#[test]
fn split_tiles_pins() {
    // 出处：mmh3 vae.rs splits_like_the_reference / blends_encoded_tiles。
    assert_eq!(
        split_tiles(200, 256, 64),
        TileAxis {
            starts: vec![0],
            length: 200,
            overlaps: vec![]
        }
    );
    assert_eq!(
        split_tiles(448, 256, 64),
        TileAxis {
            starts: vec![0, 192],
            length: 256,
            overlaps: vec![64]
        }
    );
    assert_eq!(
        split_tiles(768, 256, 64),
        TileAxis {
            starts: vec![0, 160, 336, 512],
            length: 256,
            overlaps: vec![96, 80, 80]
        }
    );
    let axis = split_tiles(1344, 256, 64);
    assert_eq!(axis.starts.len(), 7);
    // 末 tile 恰好落在网格边缘。
    assert_eq!(axis.starts.last().unwrap() + 256, 1344);
    // 几何校验：非 16 倍数拒绝。
    assert!(check_tile_geometry(32, 16).is_ok());
    assert_eq!(check_tile_geometry(32, 30).unwrap_err().kind(), Kind::Shape);
    assert_eq!(check_tile_geometry(48, 48).unwrap_err().kind(), Kind::Shape);
}

// ---------------------------------------------------------------------------
// tiny 视频解码器合成权重
// ---------------------------------------------------------------------------

fn tiny_block(seed: u64) -> VitBlockWeights {
    let dim = 32;
    let ffn = 4 * dim;
    VitBlockWeights {
        norm1: fill(seed, dim),
        norm2: fill(seed + 1, dim),
        scale1: vec![0.5; dim],
        scale2: vec![0.25; dim],
        to_qkv: (fill(seed + 2, 3 * dim * dim), fill(seed + 3, 3 * dim)),
        to_out: (fill(seed + 4, dim * dim), fill(seed + 5, dim)),
        w1: (fill(seed + 6, 2 * ffn * dim), fill(seed + 7, 2 * ffn)),
        w2: (fill(seed + 8, ffn * dim), fill(seed + 9, dim)),
    }
}

fn tiny_decoder_weights() -> VideoDecoderWeights {
    let dim = 32;
    let features = 3 * 4 * 16 * 16;
    VideoDecoderWeights::from_parts(
        (fill(100, 2 * 2), vec![0.125; 2]),
        (fill(101, dim * 2), fill(102, dim)),
        fill(103, dim),
        (vec![1.0; dim], vec![0.25; dim]),
        (fill(104, features * dim), fill(105, features)),
        vec![tiny_block(200), tiny_block(300)],
    )
}

/// 注意力全零的 tiny 权重：每 token 输出 = proj_out(norm_out(…)) 的
/// bias（投影权重为 0，逐 token 独立）→ 可独立复算每个像素。
fn tiny_decoder_weights_attention_off(proj_bias: Vec<f32>) -> VideoDecoderWeights {
    let dim = 32;
    let features = 3 * 4 * 16 * 16;
    let zero = |n: usize| vec![0.0f32; n];
    let block = VitBlockWeights {
        norm1: vec![1.0; dim],
        norm2: vec![1.0; dim],
        scale1: vec![1.0; dim],
        scale2: vec![1.0; dim],
        to_qkv: (zero(3 * dim * dim), zero(3 * dim)),
        to_out: (zero(dim * dim), zero(dim)),
        w1: (zero(2 * 4 * dim * dim), zero(2 * 4 * dim)),
        w2: (zero(4 * dim * dim), zero(dim)),
    };
    VideoDecoderWeights::from_parts(
        (vec![1.0, 0.0, 0.0, 1.0], vec![0.0; 2]),
        // x_embedder [dim, 2]：前 2 行单位、其余 0（注意力全零时块贡献 0，
        // proj_out 只取 bias，矩阵内容不影响固定值）。
        (
            (0..dim)
                .flat_map(|row| (0..2).map(move |col| f32::from(row == col)))
                .collect::<Vec<_>>(),
            zero(dim),
        ),
        zero(dim),
        (vec![1.0; dim], vec![0.0; dim]),
        (zero(features * dim), proj_bias),
        vec![block; 2],
    )
}

/// 中性统计（μ=0, σ=1）的分块解码，供逐像素对照测试。
fn tiny_decoder(latent: &[f32], shape: [usize; 4], tile: usize, overlap: usize) -> VideoFrames {
    VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights(),
        LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap(),
        tile,
        overlap,
    )
    .unwrap()
    .decode_tiled(latent, shape)
    .unwrap()
}

fn tiny_latent(frames: usize, h: usize, w: usize, seed: u64) -> Vec<f32> {
    fill(seed, 2 * frames * h * w)
}

#[test]
fn full_decode_equals_tiled_decode_bitwise() {
    // 7 latent 帧（单片）、2×2 latent 网格、tile 32 单 tile：两路径
    // 同一 tile 前向 + 同一写出，必须逐像素位精确一致。
    let latent = tiny_latent(7, 2, 2, 7);
    let shape = [2, 7, 2, 2];
    // 两路径必须用同一组 latent 统计（不同统计 → 不同反归一化 → 不同像素）。
    let stats = LatentStats::new(vec![0.5, -0.25], vec![2.0, 0.5]).unwrap();
    let full = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights(),
        stats.clone(),
        32,
        0,
    )
    .unwrap()
    .decode_full(&latent, shape)
    .unwrap();
    let tiled = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights(),
        stats,
        32,
        0,
    )
    .unwrap()
    .decode_tiled(&latent, shape)
    .unwrap();
    assert_eq!(full.frame_count(), 22);
    assert_eq!(full.shape(), [3, 22, 32, 32]);
    assert_eq!(full.as_slice(), tiled.as_slice());
    // 帧有限且在 [0, 1]。
    assert!(
        full.as_slice()
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
    // 时间戳：frame / 24。
    let ts = full.timestamps();
    assert_eq!(ts.len(), 22);
    assert!((ts[7] - 7.0 / 24.0).abs() < 1e-12);
}

#[test]
fn single_frame_decode_is_one_frame() {
    let latent = tiny_latent(1, 2, 2, 11);
    let shape = [2, 1, 2, 2];
    let full = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights(),
        LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap(),
        32,
        0,
    )
    .unwrap()
    .decode_full(&latent, shape)
    .unwrap();
    let tiled = tiny_decoder(&latent, shape, 32, 0);
    assert_eq!(full.frame_count(), 1);
    assert_eq!(full.as_slice(), tiled.as_slice());
    assert!(full.as_slice().iter().all(|v| v.is_finite()));
}

#[test]
fn seam_is_exact_linear_blend_of_chunk_canvases() {
    // 12 latent 帧 → 2 片 → 39 帧。对两片 canvas（decode_chunk_canvas）
    // 逐像素固定住两条路径的时间组装：
    // - tiled：帧 0..17 = c0 主体 [3,20)；缝帧 17..22 = c0 尾 [23,28)
    //   与 c1 前段 [3,8) 按 weight = f/5 线性融合（像素映射前）；
    //   帧 22..34 = c1 主体 [8,20)；帧 34..39 = c1 尾 [23,28) 直写。
    // - full（无融合）：每片写自身主体 [3,20)，仅末片写自身尾段 [23,28)；
    //   即帧 0..17 = c0 [3,20)、帧 17..34 = c1 [3,20)、帧 34..39 = c1 [23,28)。
    // 两路径仅缝区 17..22 不同（融合 vs c1 前段）。
    let latent = tiny_latent(12, 2, 2, 13);
    let shape = [2, 12, 2, 2];
    let decoder = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights(),
        LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap(),
        32,
        0,
    )
    .unwrap();
    let tiled = decoder.decode_tiled(&latent, shape).unwrap();
    let full = decoder.decode_full(&latent, shape).unwrap();
    assert_eq!(tiled.frame_count(), 39);
    assert_eq!(TemporalPlan::new(12).frames, 39);
    let c0 = decoder.decode_chunk_canvas(&latent, shape, 0).unwrap();
    let c1 = decoder.decode_chunk_canvas(&latent, shape, 1).unwrap();
    assert_eq!(c0.len(), 3 * 28 * 32 * 32);
    assert_eq!(c1.len(), 3 * 28 * 32 * 32);
    let plane = 32 * 32;
    let pixel = |canvas: &[f32], channel: usize, frame: usize, index: usize| {
        canvas[(channel * 28 + frame) * plane + index]
    };
    let mapped = |channel: usize, value: f32| {
        (value * PIXEL_STD[channel] + PIXEL_MEAN[channel]).clamp(0.0, 1.0)
    };
    // tiled 与 full 的主体（0..17）位精确一致（同一写出路径）。
    for frame in 0..17 {
        for channel in 0..3 {
            assert_eq!(
                full.channel_frame(channel, frame),
                tiled.channel_frame(channel, frame)
            );
            assert_eq!(
                full.channel_frame(channel, frame)[0],
                mapped(channel, pixel(&c0, channel, 3 + frame, 0))
            );
        }
    }
    // 缝帧 17..22：逐像素精确融合 + 像素映射。
    let mut seam_differs = false;
    for frame in 0..FRAME_OVERLAP {
        let weight = frame as f32 / FRAME_OVERLAP as f32;
        for channel in 0..3 {
            for index in 0..plane {
                let previous = pixel(&c0, channel, 23 + frame, index);
                let current = pixel(&c1, channel, 3 + frame, index);
                let blended = previous * (1.0 - weight) + current * weight;
                let expected = mapped(channel, blended);
                let actual = tiled.channel_frame(channel, 17 + frame)[index];
                assert_eq!(actual, expected, "缝帧 {frame} 通道 {channel} 像素 {index}");
                if full.channel_frame(channel, 17 + frame)[index] != actual {
                    seam_differs = true;
                }
            }
        }
    }
    // 随机权重下缝区必然与未融合的 full 不同（证明融合真实发生）。
    assert!(seam_differs);
    // 缝后主体：tiled 与 full 均 = c1 [8,20)（融合只影响前 5 帧）。
    for frame in 22..34 {
        for channel in 0..3 {
            for index in 0..plane {
                assert_eq!(
                    tiled.channel_frame(channel, frame)[index],
                    mapped(channel, pixel(&c1, channel, 8 + (frame - 22), index))
                );
                assert_eq!(
                    full.channel_frame(channel, frame)[index],
                    mapped(channel, pixel(&c1, channel, 8 + (frame - 22), index))
                );
            }
        }
    }
    // 尾段：两路径均 = c1 [23,28) 直写。
    for frame in 34..39 {
        for channel in 0..3 {
            for index in 0..plane {
                assert_eq!(
                    tiled.channel_frame(channel, frame)[index],
                    mapped(channel, pixel(&c1, channel, 23 + (frame - 34), index))
                );
                assert_eq!(
                    full.channel_frame(channel, frame)[index],
                    mapped(channel, pixel(&c1, channel, 23 + (frame - 34), index))
                );
            }
        }
    }
    // full 的缝区 = c1 前段 [3,8)（无融合）。
    for frame in 17..22 {
        for channel in 0..3 {
            for index in 0..plane {
                assert_eq!(
                    full.channel_frame(channel, frame)[index],
                    mapped(channel, pixel(&c1, channel, 3 + (frame - 17), index))
                );
            }
        }
    }
}

#[test]
fn attention_off_tiles_match_manual_feature_map() {
    // 注意力全零 → 每 token 输出 = proj_out bias（逐 token 独立、与坐标无关）。
    // 4 个 16 像素 tile（2×2 latent 网格、tile 16、无重叠）：每个像素必须
    // 等于其 token 对应特征索引的 bias 经像素映射 —— 逐像素固定住
    // (通道, 时帧, y, x) 特征排布与 tile 归属映射。
    let features = 3 * 4 * 16 * 16;
    let bias: Vec<f32> = (0..features).map(|f| f as f32 * 1e-4).collect();
    let latent = tiny_latent(1, 2, 2, 17);
    let shape = [2, 1, 2, 2];
    let stats = LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap();
    let decoder = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights_attention_off(bias.clone()),
        stats,
        16,
        0,
    )
    .unwrap();
    let frames = decoder.decode_tiled(&latent, shape).unwrap();
    assert_eq!(frames.frame_count(), 1);
    for channel in 0..3 {
        let row = frames.channel_frame(channel, 0);
        for y in 0..32usize {
            for x in 0..32usize {
                // F=1：canvas 第 4 帧被写出 → 时帧 s = 3。
                let feature = ((channel * 4 + 3) * 16 + y % 16) * 16 + x % 16;
                let expected =
                    (bias[feature] * PIXEL_STD[channel] + PIXEL_MEAN[channel]).clamp(0.0, 1.0);
                assert_eq!(row[y * 32 + x], expected, "像素 ({y}, {x}) 通道 {channel}");
            }
        }
    }
    // 对照：同一 latent 用单 tile（32）解码必须逐像素一致（无注意力时
    // 坐标无关）。
    let single = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights_attention_off(bias),
        LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap(),
        32,
        0,
    )
    .unwrap()
    .decode_tiled(&latent, shape)
    .unwrap();
    assert_eq!(frames.as_slice(), single.as_slice());
}

#[test]
fn spatial_overlap_blend_is_linear() {
    // 2×4 latent 网格（32×64 像素）、tile 32 重叠 16：3 列 tile。
    // 注意力全零时 token 输出只依赖特征索引（列 = x % 16），相邻 tile 在
    // 重叠像素上产生同一特征值 → 重叠融合退化为恒等：每个像素必须恰好
    // 等于 x % 16 对应特征的 bias 经像素映射。固定住 tile 归属与特征回绕。
    let features = 3 * 4 * 16 * 16;
    let bias: Vec<f32> = (0..features).map(|f| (f as f32 * 0.001).sin()).collect();
    let latent = tiny_latent(1, 2, 4, 19);
    let shape = [2, 1, 2, 4];
    let stats = LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap();
    let axis = split_tiles(64, 32, 16);
    assert_eq!(
        (axis.starts.clone(), axis.overlaps.clone()),
        (vec![0, 16, 32], vec![16, 16])
    );
    let decoder = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights_attention_off(bias.clone()),
        stats,
        32,
        16,
    )
    .unwrap();
    let frames = decoder.decode_tiled(&latent, shape).unwrap();
    for channel in 0..3 {
        let row = frames.channel_frame(channel, 0);
        for y in 0..32usize {
            let oy = y % 16;
            for x in 0..64usize {
                let feature = ((channel * 4 + 3) * 16 + oy) * 16 + x % 16;
                let bias_v = bias[feature];
                // 重叠区 x∈[16,48)：左右 tile 特征相同，融合退化为
                // b·(1−w)+b·w（浮点运算序与实现一致，非恒等）。
                let raw = if (16..48).contains(&x) {
                    let w = (x - 16 * (x / 16)) as f32 / 16.0;
                    bias_v * (1.0 - w) + bias_v * w
                } else {
                    bias_v
                };
                let expected = (raw * PIXEL_STD[channel] + PIXEL_MEAN[channel]).clamp(0.0, 1.0);
                assert_eq!(row[y * 64 + x], expected, "像素 ({y}, {x}) 通道 {channel}");
            }
        }
    }
}

#[test]
fn unpatchify_blend_exact_2d() {
    // 直接固定 unpatchify_blend：2×2 tile（各 32px，双向重叠 16），每 tile
    // 合成独立特征值 V(t, token, feature)，重叠区必须为"先竖直后水平"的
    // 精确线性融合，非重叠区取归属 tile 原值。
    let tile_h = 2;
    let tile_w = 2;
    let suffix = 2; // 1 register + 1 零 token（tiny 结构）。
    let patches = tile_h * tile_w;
    let tile_tokens = patches + suffix;
    let features = 3 * 4 * 16 * 16;
    let v = |t: usize, token: usize, feature: usize| {
        (t * 1000 + token * 100 + feature % 97) as f32 * 1e-3
    };
    let mut projected = Vec::with_capacity(4 * tile_tokens * features);
    for t in 0..4 {
        for token in 0..tile_tokens {
            for feature in 0..features {
                projected.push(v(t, token, feature));
            }
        }
    }
    let rows = TileAxis {
        starts: vec![0, 16],
        length: 32,
        overlaps: vec![16],
    };
    let cols = rows.clone();
    let canvas = unpatchify_blend(
        &projected,
        &rows,
        &cols,
        4,
        48,
        48,
        tile_h,
        tile_w,
        tile_tokens,
        4,
    );
    assert_eq!(canvas.len(), 3 * 4 * 48 * 48);
    let frame = 3;
    // 帧 3 < patch_frames → token 行 = row / 16（时间行恒 0）。
    let token = |row: usize, col: usize| (row / 16) * tile_w + col / 16;
    let feat = |row: usize, col: usize| ((frame % 4) * 16 + row % 16) * 16 + col % 16;
    for y in 0..48usize {
        for x in 0..48usize {
            let tr = if y >= 16 { 1 } else { 0 };
            let tc = if x >= 16 { 1 } else { 0 };
            let row = y - tr * 16;
            let col = x - tc * 16;
            let mut value = v(tr * 2 + tc, token(row, col), feat(row, col));
            if tr == 1 && row < 16 {
                let above_tile = (tr - 1) * 2 + tc;
                let above = v(above_tile, token(16 + row, col), feat(16 + row, col));
                value = above * (1.0 - row as f32 / 16.0) + value * (row as f32 / 16.0);
            }
            if tc == 1 && col < 16 {
                let left_tile = tr * 2 + (tc - 1);
                let left = v(left_tile, token(row, 16 + col), feat(row, 16 + col));
                value = left * (1.0 - col as f32 / 16.0) + value * (col as f32 / 16.0);
            }
            let actual = canvas[((0 * 4 + frame) * 48 + y) * 48 + x];
            assert_eq!(actual, value, "像素 ({y}, {x})");
        }
    }
}

// ---------------------------------------------------------------------------
// 通道顺序固定值
// ---------------------------------------------------------------------------

#[test]
fn channel_order_pins_first_row() {
    // 全零权重 + proj_out bias 斜坡（0..3072 步长 0.01）：每个 token 输出
    // 同一斜坡向量 → 首行前若干像素字面量固定住 (通道, 时帧, y, x) 特征序。
    let features = 3 * 4 * 16 * 16;
    let bias: Vec<f32> = (0..features).map(|f| (f / 16) as f32 * 0.01).collect();
    let latent = vec![0.0f32; 2 * 1 * 2 * 2];
    let shape = [2, 1, 2, 2];
    let frames = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights_attention_off(bias),
        LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap(),
        32,
        0,
    )
    .unwrap()
    .decode_tiled(&latent, shape)
    .unwrap();
    let row = frames.channel_frame(0, 0);
    let row1 = frames.channel_frame(1, 0);
    let row2 = frames.channel_frame(2, 0);
    // 首像素：R 特征 ((0·4+3)·16+0)·16+0 = 768 → bias 768/16·0.01 = 0.48；
    // G 特征 ((1·4+3)·16+0)·16+0 = 1792 → bias 1.12；
    // B 特征 ((2·4+3)·16+0)·16+0 = 2816 → bias 1.76。
    assert_eq!(
        row[0],
        (0.48 * PIXEL_STD[0] + PIXEL_MEAN[0]).clamp(0.0, 1.0)
    );
    assert_eq!(
        row1[0],
        (1.12 * PIXEL_STD[1] + PIXEL_MEAN[1]).clamp(0.0, 1.0)
    );
    assert_eq!(
        row2[0],
        (1.76 * PIXEL_STD[2] + PIXEL_MEAN[2]).clamp(0.0, 1.0)
    );
    // 字面量核对（防常数漂移）：三者均未饱和。
    assert!((row[0] - 0.594_92).abs() < 1e-6);
    assert!((row1[0] - 0.706_88).abs() < 1e-6); // 1.12·0.224+0.456
    assert!((row2[0] - 0.802).abs() < 1e-6); // 1.76·0.225+0.406
    // 次像素（x=1）：特征列 +1 → bias 同值（整数步长 16）→ 同值。
    assert_eq!(row[1], row[0]);
    // x=16 进入下一 token 列：特征列 = x % 16 = 0 → 与首像素同特征同值
    // （无注意力时 token 位置不可见，仅特征索引生效）。
    assert_eq!(row[16], row[0]);
    assert_eq!(row[512], row[0]); // y=16：token 行回绕，特征列 0 → 同值。
    // y=1（x=0）：特征 ((0·4+3)·16+1)·16+0 = 784 → bias 784/16·0.01 = 0.49。
    let y1 = (((784 / 16) as f32) * 0.01 * PIXEL_STD[0] + PIXEL_MEAN[0]).clamp(0.0, 1.0);
    assert_eq!(row[32], y1);
    assert!((row[32] - 0.597_21).abs() < 1e-6); // 0.49·0.229+0.485
    // y=2（x=0）：特征 800 → bias 0.50。
    let y2 = (((800 / 16) as f32) * 0.01 * PIXEL_STD[0] + PIXEL_MEAN[0]).clamp(0.0, 1.0);
    assert_eq!(row[64], y2);
}

// ---------------------------------------------------------------------------
// 视频编码器
// ---------------------------------------------------------------------------

fn chunk_test_resnet(seed: u64, input: usize, output: usize) -> ResNetWeights {
    ResNetWeights {
        conv1: (fill(seed, output * input * 27), fill(seed + 1, output)),
        conv2: (fill(seed + 2, output * output * 27), fill(seed + 3, output)),
        norm1: (fill(seed + 4, input), fill(seed + 5, input)),
        norm2: (fill(seed + 6, output), fill(seed + 7, output)),
        nin_shortcut: (input != output)
            .then(|| (fill(seed + 8, output * input), fill(seed + 9, output))),
    }
}

fn chunk_test_weights() -> VideoEncoderWeights {
    let downsample = |seed: u64, c: usize| (fill(seed, c * c * 27), fill(seed + 1, c));
    VideoEncoderWeights::from_parts(
        (fill(1_000, 4 * 3 * 27), fill(1_001, 4)),
        vec![
            EncoderLevelWeights {
                blocks: vec![
                    chunk_test_resnet(1_100, 4, 4),
                    chunk_test_resnet(1_200, 4, 4),
                ],
                downsample: Some(downsample(1_300, 4)),
            },
            EncoderLevelWeights {
                blocks: vec![
                    chunk_test_resnet(1_400, 4, 8),
                    chunk_test_resnet(1_500, 8, 8),
                ],
                downsample: Some(downsample(1_600, 8)),
            },
            EncoderLevelWeights {
                blocks: vec![
                    chunk_test_resnet(1_700, 8, 8),
                    chunk_test_resnet(1_800, 8, 8),
                ],
                downsample: Some(downsample(1_900, 8)),
            },
            EncoderLevelWeights {
                blocks: vec![
                    chunk_test_resnet(2_000, 8, 16),
                    chunk_test_resnet(2_100, 16, 16),
                    chunk_test_resnet(2_200, 16, 16),
                    chunk_test_resnet(2_300, 16, 16),
                ],
                downsample: Some(downsample(2_400, 16)),
            },
            EncoderLevelWeights {
                blocks: vec![
                    chunk_test_resnet(2_500, 16, 32),
                    chunk_test_resnet(2_600, 32, 32),
                ],
                downsample: None,
            },
        ],
        (fill(3_000, 32), fill(3_001, 32)),
        (fill(3_100, 4 * 32 * 27), fill(3_101, 4)),
        (fill(3_200, 4 * 4), fill(3_201, 4)),
    )
}

fn chunk_test_encoder() -> VideoEncoder {
    VideoEncoder::new(
        VideoEncoderConfig::chunk_test(),
        chunk_test_weights(),
        LatentStats::new(vec![0.25, -0.5], vec![1.5, 2.0]).unwrap(),
    )
    .unwrap()
}

fn clip_pixels(frames: usize, h: usize, w: usize, seed: u64) -> Vec<f32> {
    // [0, 1] 像素：LCG 值映到 [0.1, 0.9]。
    let raw = fill(seed, frames * h * w * 3);
    raw.iter()
        .map(|v| (v * 0.4 + 0.5).clamp(0.1, 0.9))
        .collect()
}

#[test]
fn encode_clip_normalizes_after_channel_transpose() {
    let mut weights = chunk_test_weights();
    weights.quant_conv.0.fill(0.0);
    weights.quant_conv.1.copy_from_slice(&[1.75, -4.5, 0., 0.]);
    let encoder = VideoEncoder::new(
        VideoEncoderConfig::chunk_test(),
        weights,
        LatentStats::new(vec![0.25, -0.5], vec![1.5, 2.]).unwrap(),
    )
    .unwrap();
    let latent = encoder
        .encode_clip(&clip_pixels(22, 16, 16, 21), 22, 16, 16, &EncodeMode::Mean)
        .unwrap();
    assert_eq!(&latent[..7], &[1.; 7]);
    assert_eq!(&latent[7..], &[-2.; 7]);
}

#[test]
fn encode_clip_latent_frame_rule() {
    // 17 帧分块：$L = \lceil F/17\rceil \cdot 5 - 3$。
    let encoder = chunk_test_encoder();
    let pixels = clip_pixels(22, 32, 32, 21);
    let latent = encoder
        .encode_clip(&pixels, 22, 32, 32, &EncodeMode::Mean)
        .unwrap();
    assert_eq!(latent.len(), 2 * 7 * 2 * 2); // [2, 7, 2, 2]
    assert!(latent.iter().all(|v| v.is_finite()));
    let short = encoder
        .encode_clip(&clip_pixels(17, 16, 16, 23), 17, 16, 16, &EncodeMode::Mean)
        .unwrap();
    assert_eq!(short.len(), 2 * 2 * 1 * 1); // [2, 2, 1, 1]
    let just_over = encoder
        .encode_clip(&clip_pixels(18, 16, 16, 25), 18, 16, 16, &EncodeMode::Mean)
        .unwrap();
    assert_eq!(just_over.len(), 2 * 7 * 1 * 1);
    let long = encoder
        .encode_clip(
            &clip_pixels(124, 16, 16, 27),
            124,
            16,
            16,
            &EncodeMode::Mean,
        )
        .unwrap();
    assert_eq!(long.len(), 2 * 37 * 1 * 1);
}

#[test]
fn encode_clip_rejects_mismatched_stride_chain() {
    // tiny 编码器时间 stride [2, 1]：17 帧 → 9 token ≠ 5，不能分块。
    let encoder = VideoEncoder::new(
        VideoEncoderConfig::tiny(),
        video_tiny_encoder_weights(),
        LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap(),
    )
    .unwrap();
    let pixels = clip_pixels(17, 16, 16, 29);
    let error = encoder
        .encode_clip(&pixels, 17, 16, 16, &EncodeMode::Mean)
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
}

fn video_tiny_encoder_weights() -> VideoEncoderWeights {
    VideoEncoderWeights::from_parts(
        (fill(4_000, 4 * 3 * 27), fill(4_001, 4)),
        vec![
            EncoderLevelWeights {
                blocks: vec![chunk_test_resnet(4_100, 4, 4)],
                downsample: Some((fill(4_200, 4 * 4 * 27), fill(4_201, 4))),
            },
            EncoderLevelWeights {
                blocks: vec![chunk_test_resnet(4_300, 4, 8)],
                downsample: Some((fill(4_400, 8 * 8 * 27), fill(4_401, 8))),
            },
        ],
        (fill(4_500, 8), fill(4_501, 8)),
        (fill(4_600, 4 * 8 * 27), fill(4_601, 4)),
        (fill(4_700, 4 * 4), fill(4_701, 4)),
    )
}

#[test]
fn encode_picture_single_latent_frame() {
    let encoder = chunk_test_encoder();
    let picture = clip_pixels(1, 32, 32, 31);
    let latent = encoder.encode_picture(&picture, 32, 32).unwrap();
    assert_eq!(latent.len(), 2 * 1 * 2 * 2);
    assert!(latent.iter().all(|v| v.is_finite()));
    // 确定性：同一输入两次编码位精确一致。
    let again = encoder.encode_picture(&picture, 32, 32).unwrap();
    assert_eq!(latent, again);
    // 非 16 倍数拒绝。
    let error = encoder.encode_picture(&picture, 30, 32).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
}

#[test]
fn encode_decode_roundtrip_structural() {
    // 22 帧 32×32 编码 → [2, 7, 2, 2] → 分块解码 22 帧：形状、有限、
    // [0, 1]、mean 确定性、sample 双 seed 不同且有限。
    let encoder = chunk_test_encoder();
    let pixels = clip_pixels(22, 32, 32, 37);
    let latent = encoder
        .encode_clip(&pixels, 22, 32, 32, &EncodeMode::Mean)
        .unwrap();
    assert_eq!(latent.len(), 2 * 7 * 2 * 2);
    let stats = LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap();
    let decoder = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        tiny_decoder_weights(),
        stats,
        32,
        0,
    )
    .unwrap();
    let a = decoder.decode_tiled(&latent, [2, 7, 2, 2]).unwrap();
    let b = decoder.decode_tiled(&latent, [2, 7, 2, 2]).unwrap();
    assert_eq!(a.frame_count(), 22);
    assert_eq!(a.shape(), [3, 22, 32, 32]);
    assert_eq!(a.as_slice(), b.as_slice());
    assert!(
        a.as_slice()
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
    // 非平凡：帧间有差异（权重非零）。
    assert_ne!(a.channel_frame(0, 0), a.channel_frame(0, 5));
    // sample 模式：不同 seed 不同、有限；mean 与 sample 不同。
    let s1 = encoder
        .encode_clip(&pixels, 22, 32, 32, &EncodeMode::Sample { seed: 1 })
        .unwrap();
    let s2 = encoder
        .encode_clip(&pixels, 22, 32, 32, &EncodeMode::Sample { seed: 2 })
        .unwrap();
    assert_ne!(s1, s2);
    assert_ne!(s1, latent);
    assert!(s1.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------
// latent 统计：缺键 / 非有限 / 形状
// ---------------------------------------------------------------------------

fn stats_tensors(channels: usize) -> Vec<Tensor> {
    vec![
        ("latents_mean".to_owned(), DType::F16, vec![channels]),
        ("latents_std".to_owned(), DType::F16, vec![channels]),
    ]
}

#[test]
fn stats_missing_key_reports() {
    let dir = common::dir("stats-missing");
    let tensors = stats_tensors(24);
    let without_mean: Vec<Tensor> = tensors
        .into_iter()
        .filter(|t| t.0 != "latents_mean")
        .collect();
    let index = index_with_data(
        &dir,
        "a.safetensors",
        &without_mean,
        &vec![f16_bytes(&[0.5; 24])],
    );
    let error = LatentStats::from_index(&index, 24).unwrap_err();
    assert_eq!(error.kind(), Kind::MissingKey);
    assert_eq!(error.key(), Some("latents_mean"));
    // 音频 32 通道同样缺键。
    let without_std: Vec<Tensor> = stats_tensors(32)
        .into_iter()
        .filter(|t| t.0 != "latents_std")
        .collect();
    let index = index_with_data(
        &dir,
        "b.safetensors",
        &without_std,
        &vec![f16_bytes(&[1.0; 32])],
    );
    let error = LatentStats::from_index(&index, 32).unwrap_err();
    assert_eq!(error.kind(), Kind::MissingKey);
    assert_eq!(error.key(), Some("latents_std"));
}

#[test]
fn stats_reject_non_finite_f16() {
    let dir = common::dir("stats-nan");
    let tensors = stats_tensors(2);
    // F16 quiet NaN 位模式 0x7E00。
    let nan_bits = [0x7E00u16, 1.0f32.to_bits() as u16];
    let index = index_with_data(
        &dir,
        "nan.safetensors",
        &tensors,
        &[f16_bytes_bits(&nan_bits), f16_bytes(&[1.0, 1.0])],
    );
    let error = LatentStats::from_index(&index, 2).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some("latents_mean"));
}

#[test]
fn stats_reject_shape_mismatch() {
    let dir = common::dir("stats-shape");
    let tensors = vec![
        ("latents_mean".to_owned(), DType::F32, vec![3]),
        ("latents_std".to_owned(), DType::F32, vec![2]),
    ];
    let index = index_with_data(
        &dir,
        "shape.safetensors",
        &tensors,
        &[f32_bytes(&[0.0, 0.0, 0.0]), f32_bytes(&[1.0, 1.0])],
    );
    let error = LatentStats::from_index(&index, 2).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
}

#[test]
fn stats_round_trip_is_single_application() {
    // 正反各一次：denormalize(normalize(x)) ≈ x；双次正向显著偏离。
    let stats = LatentStats::new(vec![0.5, -0.25], vec![2.0, 0.5]).unwrap();
    let plane = 4;
    let data = vec![1.0, 3.0, -1.0, 5.0];
    let normalized = stats.normalize(&data, plane);
    let back = stats.denormalize(&normalized, plane);
    assert!(back.iter().zip(&data).all(|(a, b)| (a - b).abs() < 1e-5));
    let double = stats.normalize(&normalized, plane);
    assert!((double[0] - data[0]).abs() > 0.1);
    // 网格元数据：视频 22 帧 → latent 7 帧、音频 37 帧；音频 37 帧 →
    // 29 600 样本、0.925 秒。
    let clip = VideoClip::from_requested(22).unwrap();
    assert_eq!((clip.frames, clip.latent_frames), (22, 7));
    assert_eq!(clip.audio_latent_frames(), 37);
    let grid = VideoGrid::new(7, 4, 6).unwrap();
    assert_eq!((grid.pixel_height(), grid.pixel_width()), (64, 96));
    assert!((grid.duration_secs(22) - 22.0 / 24.0).abs() < 1e-12);
    let audio = AudioGrid::new(37).unwrap();
    assert_eq!(audio.samples().unwrap(), 29_600);
    assert!((audio.duration_secs() - 0.925).abs() < 1e-12);
    assert_eq!((SPATIAL_RATIO * 2) as i64 - TARGET_ALIGNMENT as i64, 0);
}

// ---------------------------------------------------------------------------
// 视频解码器权重装载（from_index）
// ---------------------------------------------------------------------------

fn video_decoder_tensors() -> Vec<Tensor> {
    let dim = 32;
    let features = 3 * 4 * 16 * 16;
    let mut tensors: Vec<Tensor> = vec![
        (
            "post_quant_conv.weight".to_owned(),
            DType::F16,
            vec![2, 2, 1, 1, 1],
        ),
        ("post_quant_conv.bias".to_owned(), DType::F16, vec![2]),
        (
            "decoder.x_embedder.weight".to_owned(),
            DType::F16,
            vec![dim, 2],
        ),
        ("decoder.x_embedder.bias".to_owned(), DType::F16, vec![dim]),
        (
            "decoder.register_tokens".to_owned(),
            DType::F16,
            vec![1, 1, dim],
        ),
        ("decoder.mask_token".to_owned(), DType::F16, vec![1, 1, dim]),
        ("decoder.norm_out.weight".to_owned(), DType::F16, vec![dim]),
        ("decoder.norm_out.bias".to_owned(), DType::F16, vec![dim]),
        (
            "decoder.proj_out.weight".to_owned(),
            DType::F16,
            vec![features, dim],
        ),
        (
            "decoder.proj_out.bias".to_owned(),
            DType::F16,
            vec![features],
        ),
    ];
    for layer in 0..2 {
        let prefix = format!("decoder.transformer_blocks.{layer}");
        tensors.push((format!("{prefix}.norm1.weight"), DType::F16, vec![dim]));
        tensors.push((format!("{prefix}.norm2.weight"), DType::F16, vec![dim]));
        tensors.push((format!("{prefix}.scale1"), DType::F16, vec![dim]));
        tensors.push((format!("{prefix}.scale2"), DType::F16, vec![dim]));
        tensors.push((
            format!("{prefix}.attn.to_qkv.weight"),
            DType::F16,
            vec![3 * dim, dim],
        ));
        tensors.push((
            format!("{prefix}.attn.to_qkv.bias"),
            DType::F16,
            vec![3 * dim],
        ));
        tensors.push((
            format!("{prefix}.attn.to_out.weight"),
            DType::F16,
            vec![dim, dim],
        ));
        tensors.push((format!("{prefix}.attn.to_out.bias"), DType::F16, vec![dim]));
        tensors.push((
            format!("{prefix}.ff.w1.weight"),
            DType::F16,
            vec![8 * dim, dim],
        ));
        tensors.push((format!("{prefix}.ff.w1.bias"), DType::F16, vec![8 * dim]));
        tensors.push((
            format!("{prefix}.ff.w2.weight"),
            DType::F16,
            vec![dim, 4 * dim],
        ));
        tensors.push((format!("{prefix}.ff.w2.bias"), DType::F16, vec![dim]));
    }
    tensors
}

#[test]
fn video_decoder_loads_zero_weights_and_pins_pixel_map() {
    // 全零权重 → 每 token 投影输出 0 → 像素恒为映射常数 [μ_R, μ_G, μ_B]。
    // 既验证 from_index 逐键装载（含 mask_token），又固定住像素映射。
    let dir = common::dir("video-zero");
    let (_, index) = common::open_index(&dir, "zero.safetensors", &video_decoder_tensors());
    let weights = VideoDecoderWeights::from_index(&index, &VideoDecoderConfig::tiny()).unwrap();
    assert_eq!(weights.mask_token.len(), 32);
    let stats = LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap();
    let decoder = VideoDecoder::new(VideoDecoderConfig::tiny(), weights, stats, 32, 0).unwrap();
    let latent = vec![0.75f32; 2 * 7 * 2 * 2];
    let frames = decoder.decode_tiled(&latent, [2, 7, 2, 2]).unwrap();
    assert_eq!(frames.frame_count(), 22);
    for value in frames.as_slice() {
        assert!(value.is_finite());
    }
    let expected = [0.485, 0.456, 0.406];
    for (channel, &mu) in expected.iter().enumerate() {
        for value in frames.plane(channel) {
            assert_eq!(*value, mu);
        }
    }
}

#[test]
fn video_decoder_rejects_bad_weights() {
    let dir = common::dir("video-bad");
    // 缺键。
    let missing: Vec<Tensor> = video_decoder_tensors()
        .into_iter()
        .filter(|t| t.0 != "decoder.transformer_blocks.0.attn.to_qkv.weight")
        .collect();
    let (_, index) = common::open_index(&dir, "missing.safetensors", &missing);
    let error = VideoDecoderWeights::from_index(&index, &VideoDecoderConfig::tiny()).unwrap_err();
    assert_eq!(error.kind(), Kind::MissingKey);
    assert_eq!(
        error.key(),
        Some("decoder.transformer_blocks.0.attn.to_qkv.weight")
    );
    // 非有限（F16 NaN 0x7E00 写入 post_quant_conv.weight 首元素）。
    let tensors = video_decoder_tensors();
    let mut data = vec![Vec::new(); tensors.len()];
    let zero_f16 = |shape: &[usize]| vec![0u8; shape.iter().product::<usize>() * 2];
    for (t, d) in tensors.iter().zip(data.iter_mut()) {
        *d = zero_f16(&t.2);
    }
    // 首张量 post_quant_conv.weight 恰为 4 元素，首元素写 F16 NaN。
    data[0] = f16_bytes_bits(&[0x7E00, 0x0000, 0x0000, 0x0000]);
    let index = index_with_data(&dir, "nan.safetensors", &tensors, &data);
    let error = VideoDecoderWeights::from_index(&index, &VideoDecoderConfig::tiny()).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some("post_quant_conv.weight"));
    // 形状不符（register_tokens [1, 2, dim]）。
    let bad_shape: Vec<Tensor> = video_decoder_tensors()
        .into_iter()
        .map(|(name, dtype, shape)| {
            let shape = if name == "decoder.register_tokens" {
                vec![1, 2, 32]
            } else {
                shape
            };
            (name, dtype, shape)
        })
        .collect();
    let (_, index) = common::open_index(&dir, "shape.safetensors", &bad_shape);
    let error = VideoDecoderWeights::from_index(&index, &VideoDecoderConfig::tiny()).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert_eq!(error.key(), Some("decoder.register_tokens"));
}

// ---------------------------------------------------------------------------
// 音频解码器
// ---------------------------------------------------------------------------

fn audio_decoder_tensors() -> Vec<Tensor> {
    let channels = [8, 4, 2, 1];
    let kernels = [3, 7, 11];
    let mut tensors: Vec<Tensor> = vec![
        ("dec_in_proj.weight".to_owned(), DType::F32, vec![8, 4, 1]),
        ("dec_in_proj.bias".to_owned(), DType::F32, vec![8]),
        (
            "decoder.conv_pre.weight".to_owned(),
            DType::F32,
            vec![8, 8, 3],
        ),
        ("decoder.conv_pre.bias".to_owned(), DType::F32, vec![8]),
    ];
    for stage in 0..3usize {
        tensors.push((
            format!("decoder.ups.{stage}.0.weight"),
            DType::F32,
            vec![channels[stage], channels[stage + 1], 4],
        ));
        tensors.push((
            format!("decoder.ups.{stage}.0.bias"),
            DType::F32,
            vec![channels[stage + 1]],
        ));
        for block in 0..3usize {
            // resblocks 在转置卷积之后，用该段输出通道。
            let c = channels[stage + 1];
            for name in ["convs1", "convs2"] {
                for u in 0..3usize {
                    tensors.push((
                        format!(
                            "decoder.resblocks.{}.{}.{}.weight",
                            stage * 3 + block,
                            name,
                            u
                        ),
                        DType::F32,
                        vec![c, c, kernels[block]],
                    ));
                    tensors.push((
                        format!(
                            "decoder.resblocks.{}.{}.{}.bias",
                            stage * 3 + block,
                            name,
                            u
                        ),
                        DType::F32,
                        vec![c],
                    ));
                }
            }
            for unit in 0..6usize {
                let prefix = format!(
                    "decoder.resblocks.{}.activations.{}",
                    stage * 3 + block,
                    unit
                );
                tensors.push((format!("{prefix}.act.alpha"), DType::F32, vec![c]));
                tensors.push((format!("{prefix}.act.beta"), DType::F32, vec![c]));
                tensors.push((format!("{prefix}.upsample.filter"), DType::F32, vec![12]));
                tensors.push((
                    format!("{prefix}.downsample.lowpass.filter"),
                    DType::F32,
                    vec![12],
                ));
            }
        }
    }
    tensors.push((
        "decoder.activation_post.act.alpha".to_owned(),
        DType::F32,
        vec![1],
    ));
    tensors.push((
        "decoder.activation_post.act.beta".to_owned(),
        DType::F32,
        vec![1],
    ));
    tensors.push((
        "decoder.activation_post.upsample.filter".to_owned(),
        DType::F32,
        vec![12],
    ));
    tensors.push((
        "decoder.activation_post.downsample.lowpass.filter".to_owned(),
        DType::F32,
        vec![12],
    ));
    tensors.push((
        "decoder.conv_post.weight".to_owned(),
        DType::F32,
        vec![1, 1, 3],
    ));
    tensors
}

fn audio_tiny_weights() -> AudioDecoderWeights {
    // 合成权重统一缩小 50 倍，避免随机单位尺度权重在 7 段转置卷积后
    // 整体饱和到 ±1（饱和输出会使逐样本对照失去判别力）。
    let w = |seed: u64, n: usize| {
        fill(seed, n)
            .into_iter()
            .map(|v| v * 0.02)
            .collect::<Vec<_>>()
    };
    let snake = |seed: u64, c: usize| {
        SnakeBetaWeights::new(w(seed, c), w(seed + 1, c), vec![0.1; 12], vec![0.1; 12]).unwrap()
    };
    let kernels = [3, 7, 11];
    let resblocks: Vec<ResBlockWeights> = (0..3usize)
        .flat_map(|stage| {
            let c = [4, 2, 1][stage];
            (0..3).map(move |block| {
                let base = stage as u64 * 1000 + block as u64 * 100;
                // 块内全部 unit 共用该块 kernel（与 from_index/前向一致）。
                let k = kernels[block];
                let convs = |offset: u64| {
                    [0usize, 1, 2]
                        .map(|u| {
                            (
                                w(base + offset + u as u64 * 10, c * c * k),
                                w(base + offset + u as u64 * 10 + 1, c),
                            )
                        })
                        .try_into()
                        .unwrap()
                };
                ResBlockWeights {
                    convs1: convs(0),
                    convs2: convs(30),
                    activations: [0usize, 1, 2, 3, 4, 5]
                        .map(|j| snake(base + 50 + j as u64, c))
                        .try_into()
                        .unwrap(),
                }
            })
        })
        .collect();
    AudioDecoderWeights::from_parts(
        (w(1, 8 * 4), w(2, 8)),
        (w(3, 8 * 8 * 3), w(4, 8)),
        vec![
            (w(5, 8 * 4 * 4), w(6, 4)),
            (w(7, 4 * 2 * 4), w(8, 2)),
            (w(9, 2 * 1 * 4), w(10, 1)),
        ],
        resblocks,
        snake(900, 1),
        w(901, 3),
    )
}

fn audio_tiny_decoder() -> AudioDecoder {
    AudioDecoder::new(
        AudioDecoderConfig::tiny(),
        audio_tiny_weights(),
        LatentStats::new(vec![0.0; 4], vec![1.0; 4]).unwrap(),
    )
    .unwrap()
}

#[test]
fn required_context_pins() {
    // h3 = (25, 25) 帧、tiny = (68, 68) 帧（数值反推，见模块文档）。
    assert_eq!(AudioDecoderConfig::h3().samples_per_latent(), 800);
    assert_eq!(
        AudioDecoder::new(
            AudioDecoderConfig::h3(),
            audio_h3_weights_stub(),
            LatentStats::new(vec![0.0; 32], vec![1.0; 32]).unwrap(),
        )
        .unwrap()
        .required_context(),
        (25, 25)
    );
    assert_eq!(audio_tiny_decoder().required_context(), (68, 68));
}

/// h3 权重只需结构装载不跑前向：全零即可（from_parts 直接给零向量）。
fn audio_h3_weights_stub() -> AudioDecoderWeights {
    let zero = |n: usize| vec![0.0f32; n];
    let snake = |c: usize| SnakeBetaWeights::new(zero(c), zero(c), zero(12), zero(12)).unwrap();
    let kernels = [3, 7, 11];
    let channels = [1024, 512, 256, 128, 64, 32, 16, 8];
    let resblocks: Vec<ResBlockWeights> = (0..7usize)
        .flat_map(|stage| {
            let c = channels[stage];
            (0..3).map(move |_| {
                let convs = |_: ()| {
                    [0usize, 1, 2]
                        .map(|u| (zero(c * c * kernels[u]), zero(c)))
                        .try_into()
                        .unwrap()
                };
                ResBlockWeights {
                    convs1: convs(()),
                    convs2: convs(()),
                    activations: std::array::from_fn(|_| snake(c)),
                }
            })
        })
        .collect();
    AudioDecoderWeights::from_parts(
        (zero(2048 * 32), zero(2048)),
        (zero(1024 * 2048 * 7), zero(1024)),
        vec![
            (zero(1024 * 512 * 9), zero(512)),
            (zero(512 * 256 * 9), zero(256)),
            (zero(256 * 128 * 4), zero(128)),
            (zero(128 * 64 * 4), zero(64)),
            (zero(64 * 32 * 4), zero(32)),
            (zero(32 * 16 * 4), zero(16)),
            (zero(16 * 8 * 4), zero(8)),
        ],
        resblocks,
        snake(8),
        zero(8 * 7),
    )
}

fn audio_latent(frames: usize, seed: u64) -> Vec<f32> {
    // [4, 2, F] 通道优先。
    fill(seed, 4 * 2 * frames)
}

#[test]
fn segmented_equals_full_samplewise() {
    // 6 latent 帧、段长 3：分段拼接必须与"扩展 latent 完整解码后截取"
    // 逐样本位精确一致（上下文 front/back = 68 帧，由 required_context 反推）。
    let decoder = audio_tiny_decoder();
    let (front, back) = decoder.required_context();
    let latent = audio_latent(6, 41);
    let shape = [4, 2, 6];
    let stitched = decoder.decode_segmented(&latent, shape, 3).unwrap();
    assert_eq!(stitched.shape(), [2, 48]);
    // 独立参照：头补首帧 front、尾补末帧 back，完整解码后截真实区间。
    let total = 6 + front + back;
    let mut extended = vec![0.0f32; 4 * 2 * total];
    for channel in 0..4 {
        for side in 0..2 {
            for frame in 0..total {
                let source = if frame < front {
                    0
                } else if frame >= front + 6 {
                    5
                } else {
                    frame - front
                };
                extended[(channel * 2 + side) * total + frame] =
                    latent[(channel * 2 + side) * 6 + source];
            }
        }
    }
    let full = decoder.decode(&extended, [4, 2, total]).unwrap();
    let reference = full_reference(&full, total, front, 6);
    assert_eq!(stitched.as_slice(), reference);
    // 未饱和：合成权重已缩小，输出不应整体钳到 ±1。
    assert!(stitched.peak() < 0.9);
}

/// 从"扩展 latent 完整解码"结果中按双声道平面截取真实帧区间 [front, front+frames)
/// 的参照波形（[2, frames·R] 行主序）。
fn full_reference(full: &AudioWaveform, total: usize, front: usize, frames: usize) -> Vec<f32> {
    let rate = full.as_slice().len() / 2 / total;
    let mut reference = Vec::with_capacity(2 * frames * rate);
    for side in 0..2 {
        let start = side * total * rate + front * rate;
        reference.extend_from_slice(&full.as_slice()[start..start + frames * rate]);
    }
    reference
}

#[test]
fn segmented_tail_block_not_divisible() {
    // 5 帧、段长 3 → 段 [0,3) [3,5)：尾块非整除仍逐样本一致。
    let decoder = audio_tiny_decoder();
    let (front, back) = decoder.required_context();
    let latent = audio_latent(5, 43);
    let shape = [4, 2, 5];
    let stitched = decoder.decode_segmented(&latent, shape, 3).unwrap();
    assert_eq!(stitched.shape(), [2, 40]);
    assert!(stitched.as_slice().iter().all(|v| v.is_finite()));
    let total = 5 + front + back;
    let mut extended = vec![0.0f32; 4 * 2 * total];
    for channel in 0..4 {
        for side in 0..2 {
            for frame in 0..total {
                let source = if frame < front {
                    0
                } else if frame >= front + 5 {
                    4
                } else {
                    frame - front
                };
                extended[(channel * 2 + side) * total + frame] =
                    latent[(channel * 2 + side) * 5 + source];
            }
        }
    }
    let full = decoder.decode(&extended, [4, 2, total]).unwrap();
    let reference = full_reference(&full, total, front, 5);
    assert_eq!(stitched.as_slice(), reference);
    assert!(stitched.peak() < 0.9);
    // 段长 1（最细粒度）同样成立。
    let fine = decoder.decode_segmented(&latent, shape, 1).unwrap();
    assert_eq!(fine.as_slice(), reference);
}

/// 直通权重：dec_in/conv_pre/转置/conv_post 均为恒等（1.0 路径、0.0 旁路），
/// activation_post 严格线性（raw alpha = −1000 → exp = 0 → sin² = 0；
/// 单 tap 上下采样还原）。resblock 卷积全零（残差恒等）。
fn audio_passthrough_weights() -> AudioDecoderWeights {
    let zero = |n: usize| vec![0.0f32; n];
    // α=−1000（exp→0，sin² 项消失）、β=0（inv_beta=1e-9≈0）：线性恒等。
    let dead_snake = |c: usize| {
        SnakeBetaWeights::new(vec![-1000.0; c], vec![0.0; c], zero(12), zero(12)).unwrap()
    };
    // 块内全部 unit 共用该块 kernel k（与 from_index/前向一致）。
    let zero_block = |c: usize, k: usize| ResBlockWeights {
        convs1: [0usize, 1, 2]
            .map(|_| (zero(c * c * k), zero(c)))
            .try_into()
            .unwrap(),
        convs2: [0usize, 1, 2]
            .map(|_| (zero(c * c * k), zero(c)))
            .try_into()
            .unwrap(),
        activations: std::array::from_fn(|_| dead_snake(c)),
    };
    // dec_in_proj [8, 4, 1]：w[o, c] = 1 ⇔ o = c（后 4 个特征恒 0）。
    let dec_in: Vec<f32> = (0..8)
        .flat_map(|o| (0..4).map(move |c| if o == c { 1.0 } else { 0.0 }))
        .collect();
    // conv_pre [8, 8, 3]：中心 tap 恒等。
    let conv_pre: Vec<f32> = (0..8)
        .flat_map(|o| (0..8).flat_map(move |c| [0.0f32, if o == c { 1.0 } else { 0.0 }, 0.0]))
        .collect();
    // 转置 [Cin, Cout, 4]：w[2co, co, 2] = 1 → 奇数输出取偶数输入通道。
    let up = |cin: usize, cout: usize| {
        (0..cin)
            .flat_map(|ci| {
                (0..cout).flat_map(move |co| {
                    [0.0f32; 4]
                        .iter()
                        .enumerate()
                        .map(move |(tap, _)| if ci == 2 * co && tap == 2 { 1.0 } else { 0.0 })
                })
            })
            .collect()
    };
    // activation_post：严格线性恒等（见函数文档）。
    let activation_post = SnakeBetaWeights::new(
        vec![-1000.0],
        vec![0.0],
        {
            let mut f = vec![0.0f32; 12];
            f[6] = 0.5;
            f
        },
        {
            let mut f = vec![0.0f32; 12];
            f[6] = 1.0;
            f
        },
    )
    .unwrap();
    // conv_post [1, 1, 3]：中心 tap。
    AudioDecoderWeights::from_parts(
        (dec_in, zero(8)),
        (conv_pre, zero(8)),
        vec![
            (up(8, 4), zero(4)),
            (up(4, 2), zero(2)),
            (up(2, 1), zero(1)),
        ],
        vec![
            zero_block(4, 3),
            zero_block(4, 7),
            zero_block(4, 11),
            zero_block(2, 3),
            zero_block(2, 7),
            zero_block(2, 11),
            zero_block(1, 3),
            zero_block(1, 7),
            zero_block(1, 11),
        ],
        activation_post,
        vec![0.0, 1.0, 0.0],
    )
}

#[test]
fn stereo_layout_channel_separation_and_pin() {
    // 直通权重下：latent [4, 2, 6]，右声道全 0 → 右输出必须严格全 0
    // （验证 [C, 2, F] 通道优先布局与逐声道转置）；左声道输出在
    // 8p+7 样本处严格等于 latent[0, 0, p]，其余样本严格 0（转置卷积
    // gather 公式端到端固定值）。
    let decoder = AudioDecoder::new(
        AudioDecoderConfig::tiny(),
        audio_passthrough_weights(),
        LatentStats::new(vec![0.0; 4], vec![1.0; 4]).unwrap(),
    )
    .unwrap();
    let frames = 6;
    let mut latent = vec![0.0f32; 4 * 2 * frames];
    for channel in 0..4 {
        for frame in 0..frames {
            let value = (channel + 1) as f32 * (frame + 1) as f32 * 0.04;
            latent[(channel * 2) * frames + frame] = value; // 左声道
            latent[(channel * 2 + 1) * frames + frame] = 0.0; // 右声道
        }
    }
    let out = decoder.decode(&latent, [4, 2, frames]).unwrap();
    assert_eq!(out.shape(), [2, 48]);
    assert_eq!(out.non_finite_count(), 0);
    assert!(out.peak() <= 1.0);
    // 右声道严格全零。
    assert!(out.channel(1).iter().all(|v| *v == 0.0));
    // 左声道固定值。
    for p in 0..frames {
        assert_eq!(out.channel(0)[8 * p + 7], (p + 1) as f32 * 0.04);
    }
    for (i, v) in out.channel(0).iter().enumerate() {
        if i % 8 != 7 {
            assert_eq!(*v, 0.0, "样本 {i} 应为 0");
        }
    }
}

#[test]
fn zero_latent_zero_waveform_and_errors() {
    // 全零权重 + 零 latent → 严格全零波形（真实管线计算，非固定输出）。
    let dir = common::dir("audio-zero");
    let (_, index) = common::open_index(&dir, "zero.safetensors", &audio_decoder_tensors());
    let weights = AudioDecoderWeights::from_index(&index, &AudioDecoderConfig::tiny()).unwrap();
    let decoder = AudioDecoder::new(
        AudioDecoderConfig::tiny(),
        weights,
        LatentStats::new(vec![0.0; 4], vec![1.0; 4]).unwrap(),
    )
    .unwrap();
    let out = decoder.decode(&vec![0.0; 4 * 2 * 3], [4, 2, 3]).unwrap();
    assert_eq!(out.shape(), [2, 24]);
    assert!(out.as_slice().iter().all(|v| *v == 0.0));
    // 声道数非 2 拒绝。
    let error = decoder
        .decode(&vec![0.0; 4 * 3 * 2], [4, 3, 2])
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    // 非有限权重拒绝（F32 NaN 写入 dec_in_proj.weight 首元素）。
    let tensors = audio_decoder_tensors();
    let mut data = vec![Vec::new(); tensors.len()];
    for (t, d) in tensors.iter().zip(data.iter_mut()) {
        *d = vec![0u8; t.2.iter().product::<usize>() * 4];
    }
    let nan = f32::NAN.to_le_bytes();
    // 首张量 dec_in_proj.weight，首元素写 F32 NaN。
    data[0][..4].copy_from_slice(&nan);
    let index = index_with_data(&dir, "nan.safetensors", &tensors, &data);
    let error = AudioDecoderWeights::from_index(&index, &AudioDecoderConfig::tiny()).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some("dec_in_proj.weight"));
}

#[test]
fn audio_decoder_accepts_checkpoint_filter_views() {
    // 真实 #12 checkpoint 把 12 tap 重采样滤波器存成 [1,1,12]；装载结果
    // 必须与展平 [12] 夹具等长，供 SnakeBeta 前向按 tap 索引。
    let dir = common::dir("audio-filter-view");
    let viewed: Vec<Tensor> = audio_decoder_tensors()
        .into_iter()
        .map(|(name, dtype, shape)| {
            let shape = if shape == [12]
                && (name.ends_with(".upsample.filter")
                    || name.ends_with(".downsample.lowpass.filter"))
            {
                vec![1, 1, 12]
            } else {
                shape
            };
            (name, dtype, shape)
        })
        .collect();
    assert!(viewed.iter().any(|t| t.2 == [1, 1, 12]));
    let (_, index) = common::open_index(&dir, "viewed.safetensors", &viewed);
    let weights = AudioDecoderWeights::from_index(&index, &AudioDecoderConfig::tiny()).unwrap();
    assert_eq!(
        weights.resblocks[0].activations[0].upsample_filter.len(),
        12
    );
    assert_eq!(
        weights.resblocks[0].activations[0].downsample_filter.len(),
        12
    );
    assert_eq!(weights.activation_post.upsample_filter.len(), 12);

    // 其他形状（即使元素数仍为 12）不能被误当成合法布局。
    let bad: Vec<Tensor> = audio_decoder_tensors()
        .into_iter()
        .map(|(name, dtype, shape)| {
            let shape = if name == "decoder.activation_post.upsample.filter" {
                vec![12, 1]
            } else {
                shape
            };
            (name, dtype, shape)
        })
        .collect();
    let (_, index) = common::open_index(&dir, "bad-view.safetensors", &bad);
    let error = AudioDecoderWeights::from_index(&index, &AudioDecoderConfig::tiny()).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert_eq!(error.key(), Some("decoder.activation_post.upsample.filter"));
}

// ---------------------------------------------------------------------------
// 音频编码器
// ---------------------------------------------------------------------------

fn audio_tiny_encoder_weights() -> AudioEncoderWeights {
    let head = AudioEncoderHeadWeights {
        norm1: (vec![1.0; 16], vec![0.1; 16]),
        norm2: (vec![1.0; 2], vec![0.1; 2]),
        norm3: (vec![1.0; 16], vec![0.1; 16]),
        qkv_weight: fill(500, 48 * 16),
        q_bias: fill(501, 16),
        zero_k_bias: vec![0.0; 16],
        v_bias: fill(502, 16),
        attn_proj: (fill(503, 4), fill(504, 2)),
        projection: (fill(505, 2 * 16), fill(506, 2)),
        mlp_norm: (vec![1.0; 2], vec![0.1; 2]),
        w0: (fill(507, 4 * 2), fill(508, 4)),
        w1: (fill(509, 4 * 2), fill(510, 4)),
        w2: (fill(511, 2 * 4), fill(512, 2)),
    };
    let unit = |seed: u64, c: usize| EncoderUnitWeights {
        pre_snake: fill(seed, c),
        dilated: (fill(seed + 1, c * c * 3), fill(seed + 2, c)),
        post_snake: fill(seed + 3, c),
        pointwise: (fill(seed + 4, c * c), fill(seed + 5, c)),
    };
    AudioEncoderWeights::from_parts(
        (fill(600, 4 * 1 * 3), fill(601, 4)),
        vec![
            EncoderBlockWeights {
                units: vec![unit(610, 4), unit(620, 4), unit(630, 4)],
                post_snake: fill(640, 4),
                downsample: (fill(650, 8 * 4 * 4), fill(651, 8)),
            },
            EncoderBlockWeights {
                units: vec![unit(660, 8), unit(670, 8), unit(680, 8)],
                post_snake: fill(690, 8),
                downsample: (fill(700, 16 * 8 * 8), fill(701, 16)),
            },
        ],
        fill(710, 16),
        (fill(720, 16 * 16 * 3), fill(721, 16)),
        head,
        (fill(730, 4), fill(731, 2)),
    )
}

fn audio_tiny_encoder() -> AudioEncoder {
    AudioEncoder::new(
        AudioEncoderConfig::tiny(),
        audio_tiny_encoder_weights(),
        LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap(),
    )
    .unwrap()
}

#[test]
fn audio_encoder_frame_rule_and_padding() {
    // 率 8（[2, 4]）：16 样本 → 2 latent 帧 → [2, 2, 2] = 8 值；
    // 12 样本右补零 4 样本，输出与 16 样本（尾 4 补 0）位精确一致。
    let encoder = audio_tiny_encoder();
    let samples = 16;
    let waveform = fill(800, 2 * samples);
    let latent = encoder.encode(&waveform, samples).unwrap();
    assert_eq!(latent.len(), 2 * 2 * 2);
    assert!(latent.iter().all(|v| v.is_finite()));
    let again = encoder.encode(&waveform, samples).unwrap();
    assert_eq!(latent, again);
    // 12 帧：右补零等价（planar 布局：每声道尾部补 4 帧零）。
    let short = encoder.encode(&waveform[..24], 12).unwrap();
    let mut padded = vec![0.0f32; 32];
    padded[..12].copy_from_slice(&waveform[..12]);
    padded[16..28].copy_from_slice(&waveform[12..24]);
    let expected = encoder.encode(&padded, 16).unwrap();
    assert_eq!(short, expected);
    // 空输入拒绝。
    let error = encoder.encode(&[], 0).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
}

// ---------------------------------------------------------------------------
// 条件输入几何
// ---------------------------------------------------------------------------

#[test]
fn reference_image_size_pins() {
    // (1920×1080) 对 768×1344 画布：scale = sqrt(1032192/2073600) →
    // (1344, 736)。
    assert_eq!(
        reference_image_size(1920, 1080, 768, 1344).unwrap(),
        (1344, 736)
    );
    assert_eq!(
        reference_image_size(768, 1344, 768, 1344).unwrap(),
        (768, 1344)
    );
    // 小图保持（禁止放大）；过小对齐后为 0 → 报错。
    assert_eq!(reference_image_size(32, 32, 768, 1344).unwrap(), (32, 32));
    assert_eq!(
        reference_image_size(16, 16, 768, 1344).unwrap_err().kind(),
        Kind::Shape
    );
    // 0 尺寸拒绝。
    assert_eq!(
        reference_image_size(0, 1080, 768, 1344).unwrap_err().kind(),
        Kind::Shape
    );
    // 面积上限参与取小：目标 4096×4096 按 768×1344 上限缩小。
    let (w, h) = reference_image_size(2000, 1500, 4096, 4096).unwrap();
    let scale = (REFERENCE_AREA_MAX as f64 / (2000.0 * 1500.0)).sqrt();
    assert_eq!(w, (2000.0 * scale / 32.0).floor() as usize * 32);
    assert_eq!(h, (1500.0 * scale / 32.0).floor() as usize * 32);
    assert!(w.is_multiple_of(TARGET_ALIGNMENT) && h.is_multiple_of(TARGET_ALIGNMENT));
}

#[test]
fn reference_video_frames_and_target_size() {
    // 先限目标长度再向下对齐 17k+5。
    assert_eq!(reference_video_frames(100, 124).unwrap(), 90);
    assert_eq!(reference_video_frames(500, 124).unwrap(), 124);
    assert_eq!(reference_video_frames(30, 100).unwrap(), 22);
    assert_eq!(reference_video_frames(124, 100).unwrap(), 90);
    assert_eq!(
        reference_video_frames(4, 124).unwrap_err().kind(),
        Kind::Shape
    );
    assert_eq!(
        reference_video_frames(100, 0).unwrap_err().kind(),
        Kind::Shape
    );
    // 目标网格：正 32 倍数。
    assert!(target_size_check(64, 32).is_ok());
    assert_eq!(target_size_check(64, 30).unwrap_err().kind(), Kind::Shape);
    assert_eq!(target_size_check(0, 32).unwrap_err().kind(), Kind::Shape);
    // 帧数规则与 latent 网格换算一致。
    let clip = VideoClip::from_requested(90).unwrap();
    assert_eq!((clip.frames, clip.latent_frames), (90, 27));
}

// ---------------------------------------------------------------------------
// 条件段布局
// ---------------------------------------------------------------------------

#[test]
fn conditional_layout_segment_pins_small() {
    // text 3；目标 2 帧 4×6、音频 4；关键帧 {frame 0, 1 帧, 2 音帧}；
    // 参考：静图 4×4（span 1）+ 剪辑 {2 帧, 4×4, 3 音帧}（span = max(3, 25/3) = 25/3）。
    let keyframes = [KeyframeShape {
        frame_index: 0,
        latent_frames: 1,
        audio_frames: 2,
    }];
    let references = [
        ReferenceShape::Picture {
            latent_height: 4,
            latent_width: 4,
        },
        ReferenceShape::Video {
            latent_frames: 2,
            latent_height: 4,
            latent_width: 4,
            audio_frames: 3,
        },
    ];
    let layout = ConditionalLayout::build(3, 2, 4, 6, 4, &keyframes, &references).unwrap();
    assert!(layout.has_conditions());
    assert_eq!(
        layout.segments,
        vec![
            ConditionSegment {
                kind: ConditionSegmentKind::Text,
                start: 0,
                end: 3
            },
            ConditionSegment {
                kind: ConditionSegmentKind::KeyframeVideo(0),
                start: 3,
                end: 9
            },
            ConditionSegment {
                kind: ConditionSegmentKind::KeyframeAudio(0),
                start: 9,
                end: 13
            },
            ConditionSegment {
                kind: ConditionSegmentKind::ReferenceVideo(0),
                start: 13,
                end: 17
            },
            ConditionSegment {
                kind: ConditionSegmentKind::ReferenceAudio(1),
                start: 17,
                end: 23
            },
            ConditionSegment {
                kind: ConditionSegmentKind::ReferenceVideo(1),
                start: 23,
                end: 31
            },
            ConditionSegment {
                kind: ConditionSegmentKind::Audio,
                start: 31,
                end: 39
            },
            ConditionSegment {
                kind: ConditionSegmentKind::Video,
                start: 39,
                end: 51
            },
        ]
    );
    assert_eq!(layout.len(), 51);
    // 目标起点 = 3 + 1 + 25/3 = 37/3；关键帧 0 与之同起点（frame_index 0）。
    let cursor = 3.0 + 1.0 + 25.0 / 3.0;
    assert!(
        (layout.positions[layout.segment(ConditionSegmentKind::Video).start][0] - cursor).abs()
            < 1e-9
    );
    assert!((layout.positions[3][0] - cursor).abs() < 1e-9);
    assert!((layout.positions[9][0] - cursor).abs() < 1e-9);
    // 参考时间轴：静图 3、剪辑音轨与视频共用起点 4。
    assert!((layout.positions[13][0] - 3.0).abs() < 1e-12);
    assert!((layout.positions[17][0] - 4.0).abs() < 1e-12);
    assert!((layout.positions[23][0] - 4.0).abs() < 1e-12);
    // 静图独立网格：4×4 → 2×2 patch，高/宽轴均 [0, 16]。
    let picture = layout.segment(ConditionSegmentKind::ReferenceVideo(0));
    let heights: Vec<f64> = layout.positions[picture.start..picture.end]
        .iter()
        .map(|p| p[1])
        .collect();
    assert_eq!(heights, vec![0.0, 0.0, 16.0, 16.0]);
    let widths: Vec<f64> = layout.positions[picture.start..picture.end]
        .iter()
        .map(|p| p[2])
        .collect();
    assert_eq!(widths, vec![0.0, 16.0, 0.0, 16.0]);
    // 剪辑音轨用剪辑自己的宽轴极值。
    let soundtrack = layout.segment(ConditionSegmentKind::ReferenceAudio(1));
    assert_eq!(layout.positions[soundtrack.start][2], 0.0);
    assert_eq!(layout.positions[soundtrack.end - 1][2], 16.0);
    // 纯音频参考用目标宽轴（本例无，目标 Audio 行核对）。
    let target_audio = layout.segment(ConditionSegmentKind::Audio);
    let target_widths = {
        let sqrt_area = (4.0_f64 * 6.0_f64).sqrt();
        let ratio = 6.0 / sqrt_area;
        (0..3)
            .map(|i| (i as f64 * (ratio / 3.0) + (1.0 - ratio) / 2.0) * 32.0)
            .collect::<Vec<_>>()
    };
    assert!((layout.positions[target_audio.start][2] - target_widths[0]).abs() < 1e-12);
    assert!((layout.positions[target_audio.start + 4][2] - target_widths[2]).abs() < 1e-12);
}

#[test]
fn paired_reference_cursor_advances_by_max_span() {
    // 剪辑 A {7 帧, 5 音帧}：span = max(5, 110/3) = 110/3（视频更长）；
    // 剪辑 B {2 帧, 20 音帧}：span = 20（音轨更长）。游标依次前进两者
    // 跨度最大值，目标从 5 + 110/3 + 20 起。
    let references = [
        ReferenceShape::Video {
            latent_frames: 7,
            latent_height: 4,
            latent_width: 4,
            audio_frames: 5,
        },
        ReferenceShape::Video {
            latent_frames: 2,
            latent_height: 4,
            latent_width: 4,
            audio_frames: 20,
        },
    ];
    let layout = ConditionalLayout::build(5, 2, 4, 6, 3, &[], &references).unwrap();
    assert!((layout.positions[5][0] - 5.0).abs() < 1e-12); // A 音轨
    assert!((layout.positions[15][0] - 5.0).abs() < 1e-12); // A 视频
    let clip_a = 110.0 / 3.0;
    assert!(
        (layout.positions[layout
            .segment(ConditionSegmentKind::ReferenceAudio(1))
            .start][0]
            - (5.0 + clip_a))
            .abs()
            < 1e-9
    );
    assert!(
        (layout.positions[layout
            .segment(ConditionSegmentKind::ReferenceVideo(1))
            .start][0]
            - (5.0 + clip_a))
            .abs()
            < 1e-9
    );
    let target_time = 5.0 + clip_a + 20.0;
    assert!(
        (layout.positions[layout.segment(ConditionSegmentKind::Video).start][0] - target_time)
            .abs()
            < 1e-9
    );
    assert!(
        (layout.positions[layout.segment(ConditionSegmentKind::Audio).start][0] - target_time)
            .abs()
            < 1e-9
    );
    // 关键帧时间 = 目标起点 + (5/3)·frame_index。
    let keyframes = [KeyframeShape {
        frame_index: 191,
        latent_frames: 1,
        audio_frames: 0,
    }];
    let layout2 = ConditionalLayout::build(5, 2, 4, 6, 3, &keyframes, &references).unwrap();
    let kf = layout2.segment(ConditionSegmentKind::KeyframeVideo(0));
    assert!((layout2.positions[kf.start][0] - (target_time + 5.0 / 3.0 * 191.0)).abs() < 1e-9);
}

#[test]
fn conditional_layout_matches_t2va_without_conditions() {
    // 无关键帧/参考时，ConditionalLayout 与现有 PackedLayout（67 行
    // fixture 参数）逐位置一致，调制行与 StepTimesteps 规则兼容。
    let packed = PackedLayout::build(7, 7, 4, 6, 9).unwrap();
    let conditional = ConditionalLayout::build(7, 7, 4, 6, 9, &[], &[]).unwrap();
    assert!(!conditional.has_conditions());
    assert_eq!(conditional.positions, packed.positions);
    assert_eq!(
        conditional.segments,
        vec![
            ConditionSegment {
                kind: ConditionSegmentKind::Text,
                start: 0,
                end: 7
            },
            ConditionSegment {
                kind: ConditionSegmentKind::Audio,
                start: 7,
                end: 25
            },
            ConditionSegment {
                kind: ConditionSegmentKind::Video,
                start: 25,
                end: 67
            },
        ]
    );
    // 调制行：Text → 视频时间 ×3+1、Audio → 音频时间 ×3+2、Video → 视频 ×3。
    let plain = v100h3rt::dit::timestep::StepTimesteps::build(0.7, 12.0, 3.0);
    let conditional_ts = ConditionalStepTimesteps::build(0.7, 12.0, 3.0);
    assert_eq!(
        conditional.modulation_rows(&conditional_ts),
        packed.modulation_rows(&plain)
    );
}

#[test]
fn conditional_step_timestep_pins() {
    let ts = ConditionalStepTimesteps::build(0.7, 12.0, 3.0);
    // values = [0.3, 0.631578…, 0.999, 1.0]，升序去重。
    assert_eq!(ts.values.len(), 4);
    assert!((ts.values[0] - 0.3).abs() < 1e-6);
    assert!((ts.values[1] - (1.0 - 3.0 * (0.7 / 4.3) / (1.0 + 2.0 * 0.7 / 4.3))).abs() < 1e-5);
    assert_eq!(ts.values[2], VIDEO_CONDITION_TIMESTEP);
    assert_eq!(ts.values[3], AUDIO_CONDITION_TIMESTEP);
    assert_eq!(
        (ts.video, ts.audio, ts.condition_video, ts.condition_audio),
        (0, 1, 2, 3)
    );
    // 模态行固定值：Text=1、目标 Video=0、目标 Audio=5、KV=6、RA=11。
    assert_eq!(
        ts.modulation_row(ts.index_of(ConditionSegmentKind::Text), Modality::Text),
        1
    );
    assert_eq!(
        ts.modulation_row(ts.index_of(ConditionSegmentKind::Video), Modality::Video),
        0
    );
    assert_eq!(
        ts.modulation_row(ts.index_of(ConditionSegmentKind::Audio), Modality::Audio),
        5
    );
    assert_eq!(
        ts.modulation_row(
            ts.index_of(ConditionSegmentKind::KeyframeVideo(1)),
            Modality::Video
        ),
        6
    );
    assert_eq!(
        ts.modulation_row(
            ts.index_of(ConditionSegmentKind::ReferenceAudio(0)),
            Modality::Audio
        ),
        11
    );
    // 采样后期：video_t 超过 0.999 → 与条件视频时间重合去重。
    let late = ConditionalStepTimesteps::build(0.0005, 12.0, 3.0);
    assert_eq!(late.condition_video, late.video);
    // sigma = 1：目标双时间都为 0，去重后 3 行。
    let done = ConditionalStepTimesteps::build(1.0, 3.0, 3.0);
    assert_eq!(done.values.len(), 3);
    assert_eq!((done.video, done.audio), (0, 0));
    // rope 角展平：[T, 3×频率]。
    let layout = ConditionalLayout::build(2, 1, 4, 6, 1, &[], &[]).unwrap();
    assert_eq!(layout.rope_angles(&[0.5, 0.25]).len(), layout.len() * 3 * 2);
    let _ = SegmentKind::Text;
    let _ = Segment {
        kind: SegmentKind::Text,
        start: 0,
        end: 0,
    };
}

/// 12 个 latent 帧跨两片，宽度超出 tile，覆盖真实反铺步长和片间回读。
#[cfg(feature = "sm70")]
#[test]
#[ignore = "需调用方显式选择 V100"]
fn video_gpu_tiled_readback_matches_reference() {
    use v100h3rt::vae::gpu::video_decode::VideoDecoderGpu;
    assert!(!std::env::var("CUDA_VISIBLE_DEVICES").unwrap().is_empty());
    let shape = [2, 12, 2, 3];
    let input = tiny_latent(12, 2, 3, 342);
    let config = VideoDecoderConfig::tiny();
    let mut weights = tiny_decoder_weights();
    for block in &mut weights.blocks {
        for matrix in [
            &mut block.to_qkv,
            &mut block.to_out,
            &mut block.w1,
            &mut block.w2,
        ] {
            for v in &mut matrix.0 {
                *v *= 0.0625;
            }
        }
    }
    for v in &mut weights.proj_out.0 {
        *v *= 0.0625;
    }
    let stats = LatentStats::new(vec![0.125, -0.25], vec![0.5, 1.25]).unwrap();
    let mut decoder = VideoDecoderGpu::new(0, &weights, config, &stats, 32, 16).unwrap();
    let gpu = decoder.decode(&input, shape).unwrap();
    let host = VideoDecoder::new(config, weights, stats, 32, 16)
        .unwrap()
        .decode_tiled(&input, shape)
        .unwrap();
    assert_eq!(gpu.frame_count(), 39);
    assert_eq!(gpu.as_slice().len(), host.as_slice().len());
    for (i, (&a, &b)) in gpu.as_slice().iter().zip(host.as_slice()).enumerate() {
        assert!((a - b).abs() < 0.003, "像素 {i}: GPU {a}, 参考 {b}");
    }
}

#[cfg(feature = "sm70")]
#[test]
#[ignore = "需调用方显式给出四张 NVLink 卡"]
fn video_tp4_encoder_decoder_matches_single() {
    use v100h3rt::vae::gpu::{video_decode::VideoDecoderGpu, video_encode::VideoEncoderGpu};
    assert_eq!(
        std::env::var("CUDA_VISIBLE_DEVICES")
            .unwrap()
            .split(',')
            .count(),
        4
    );
    let stats = LatentStats::new(vec![0.125, -0.25], vec![0.5, 1.25]).unwrap();
    let cfg = VideoEncoderConfig::chunk_test();
    let mut weights = chunk_test_weights();
    // fill 的范围为 [-1,3)，生成零均值、按 fan-in 缩放的有符号投影，避免连续下采样溢出。
    let init = |p: &mut (Vec<f32>, Vec<f32>)| {
        let k = (p.0.len() / p.1.len()) as f32;
        for x in &mut p.0 {
            *x = (*x - 1.) / k.sqrt();
        }
    };
    init(&mut weights.conv_in);
    init(&mut weights.conv_out);
    init(&mut weights.quant_conv);
    for level in &mut weights.levels {
        for b in &mut level.blocks {
            init(&mut b.conv1);
            init(&mut b.conv2);
            if let Some(p) = &mut b.nin_shortcut {
                init(p);
            }
        }
        if let Some(p) = &mut level.downsample {
            init(p);
        }
    }
    let picture = clip_pixels(1, 32, 32, 31);
    let clip = clip_pixels(22, 32, 32, 21);
    let mut one = VideoEncoderGpu::new(0, &weights, cfg.clone(), &stats).unwrap();
    let img = one.encode_picture(&picture, 32, 32).unwrap();
    let video = one
        .encode_clip(&clip, 22, 32, 32, &EncodeMode::Mean)
        .unwrap();
    drop(one);
    assert!(video.iter().all(|v| v.is_finite()) && video.windows(2).any(|v| v[0] != v[1]));
    let mut four = VideoEncoderGpu::new_tp4(&weights, cfg, &stats).unwrap();
    assert_eq!(four.encode_picture(&picture, 32, 32).unwrap(), img);
    assert_eq!(
        four.encode_clip(&clip, 22, 32, 32, &EncodeMode::Mean)
            .unwrap(),
        video
    );
    drop(four);
    let mut cfg = VideoDecoderConfig::tiny();
    cfg.heads = 4;
    cfg.head_dim = 8;
    cfg.rope_frequencies = 1;
    let mut weights = tiny_decoder_weights();
    for block in &mut weights.blocks {
        for matrix in [
            &mut block.to_qkv,
            &mut block.to_out,
            &mut block.w1,
            &mut block.w2,
        ] {
            for v in &mut matrix.0 {
                *v *= 0.0625;
            }
        }
    }
    for v in &mut weights.proj_out.0 {
        *v *= 0.0625;
    }
    let input = tiny_latent(12, 2, 3, 342);
    let shape = [2, 12, 2, 3];
    let reference = VideoDecoderGpu::new(0, &weights, cfg, &stats, 32, 16)
        .unwrap()
        .decode(&input, shape)
        .unwrap();
    let out = VideoDecoderGpu::new_tp4(&weights, cfg, &stats, 32, 16)
        .unwrap()
        .decode(&input, shape)
        .unwrap();
    assert_eq!(out.as_slice().len(), reference.as_slice().len());
    for (i, (&a, &b)) in out.as_slice().iter().zip(reference.as_slice()).enumerate() {
        assert!((a - b).abs() < 0.003, "像素 {i}: TP4 {a}, 单卡 {b}");
    }
}

#[cfg(feature = "sm70")]
#[test]
#[ignore = "需要 H3RT_VIDEO_VAE 指向 13 号权重和四张 NVLink 卡"]
fn video_tp4_real_encoder() {
    use v100h3rt::vae::gpu::video_encode::VideoEncoderGpu;
    assert_eq!(
        std::env::var("CUDA_VISIBLE_DEVICES")
            .unwrap()
            .split(',')
            .count(),
        4
    );
    let path = std::env::var("H3RT_VIDEO_VAE").unwrap();
    let index = Index::open(Path::new(&path)).unwrap();
    let cfg = VideoEncoderConfig::h3();
    let stats = LatentStats::from_index(&index, cfg.latent_channels).unwrap();
    let weights = VideoEncoderWeights::from_index(&index, &cfg).unwrap();
    let pixels = clip_pixels(5, 32, 32, 52);
    let mut gpu = VideoEncoderGpu::new_tp4(&weights, cfg.clone(), &stats).unwrap();
    let video = gpu
        .encode_clip(&pixels, 5, 32, 32, &EncodeMode::Mean)
        .unwrap();
    drop(gpu);
    assert_eq!(video.len(), 24 * 2 * 2 * 2);
    assert!(video.iter().all(|x| x.is_finite()) && video.windows(2).any(|v| v[0] != v[1]));
    let mut single = VideoEncoderGpu::new(0, &weights, cfg, &stats).unwrap();
    assert_eq!(
        video,
        single
            .encode_clip(&pixels, 5, 32, 32, &EncodeMode::Mean)
            .unwrap()
    );
}

#[cfg(feature = "sm70")]
#[test]
#[ignore = "需要显式指定 V100；验证交错 QKV、尾块和非均匀 softmax"]
fn video_vit64_interleaved_wmma() {
    use v100h3rt::vae::gpu::VaeDevice;
    let dev = VaeDevice::new(0).unwrap();
    let (t, h, d) = (129, 3, 64);
    let x: Vec<f32> = (0..t * h * 3 * d)
        .map(|i| ((i * 17 + i / 13) % 61) as f32 / 32. - 1.)
        .collect();
    let qkv = dev.upload_f16("qkv", &x).unwrap();
    assert_eq!(qkv.ptr() as usize % 32, 0);
    let out = dev.alloc("out", t * h * d * 2).unwrap();
    dev.vit_attention(&qkv, &out, t, h, d, 0.125).unwrap();
    dev.sync_compute().unwrap();
    let y = dev.download_f16("out", &out).unwrap();
    for head in 0..h {
        let at = |i: usize, j: usize, k: usize| x[((i * h + head) * 3 + j) * d + k] as f64;
        for i in 0..t {
            let p: Vec<_> = (0..t)
                .map(|u| ((0..d).map(|k| at(i, 0, k) * at(u, 1, k)).sum::<f64>() / 8.).exp())
                .collect();
            let z = p.iter().sum::<f64>();
            for k in 0..d {
                let expected = (0..t).map(|u| p[u] * at(u, 2, k)).sum::<f64>() / z;
                assert!(
                    (y[(i * h + head) * d + k] as f64 - expected).abs() < 0.0007,
                    "{head}:{i}:{k}"
                );
            }
        }
    }
}

#[cfg(feature = "sm70")]
#[test]
#[ignore = "需要显式指定 V100；验证大形状 cuBLAS 线性层与 bias 尾路径"]
fn video_media_linear_cublas_matches_reference() {
    use v100h3rt::vae::gpu::VaeDevice;
    let dev = VaeDevice::new(0).unwrap();
    let (rows, in_dim, out_dim) = (64usize, 128usize, 128usize);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.25
    };
    let x: Vec<f32> = (0..rows * in_dim).map(|_| next()).collect();
    let w: Vec<f32> = (0..out_dim * in_dim).map(|_| next()).collect();
    let b: Vec<f32> = (0..out_dim).map(|_| next()).collect();
    let xd = dev.upload_f16("x", &x).unwrap();
    let wd = dev.upload_f16("w", &w).unwrap();
    let bd = dev.upload_f32("b", &b).unwrap();
    let out = dev.alloc("out", rows * out_dim * 2).unwrap();
    dev.linear(&xd, &wd, Some(&bd), &out, rows, in_dim, out_dim)
        .unwrap();
    dev.sync_compute().unwrap();
    let got = dev.download_f16("out", &out).unwrap();
    for r in 0..rows {
        for o in 0..out_dim {
            let mut expect = b[o] as f64;
            for k in 0..in_dim {
                // 参考使用与设备相同的 FP16 输入。
                let xv = half_f32(x[r * in_dim + k]);
                let wv = half_f32(w[o * in_dim + k]);
                expect += xv * wv;
            }
            let e = (got[r * out_dim + o] as f64 - expect).abs();
            assert!(e < 0.01, "[{r},{o}] 误差 {e}（expect {expect}）");
        }
    }
}

#[cfg(feature = "sm70")]
fn half_f32(v: f32) -> f64 {
    let bits = v100h3rt::weights::load::f32_to_f16_bits(v);
    f32::from_bits(v100h3rt::weights::load::f16_to_f32_bits(bits)) as f64
}

#[cfg(feature = "sm70")]
#[test]
#[ignore = "需要 H3RT_VAE_BLEND4=1 和显式指定 V100"]
fn video_blend4_diagonal_contribution() {
    use v100h3rt::vae::gpu::VaeDevice;
    assert_eq!(std::env::var("H3RT_VAE_BLEND4").unwrap(), "1");
    let dev = VaeDevice::new(0).unwrap();
    let mut features = vec![0.; 4 * 4 * 3 * 16 * 16];
    features[..4 * 3 * 16 * 16].fill(1.);
    let input = dev.upload_f16("tiles", &features).unwrap();
    let out = dev.alloc("out", 3 * 48 * 48 * 2).unwrap();
    let starts = dev.upload_i32("starts", &[0, 16]).unwrap();
    let overlap = dev.upload_i32("overlap", &[16]).unwrap();
    dev.unpatchify_blend(
        &input,
        &out,
        &starts,
        Some(&overlap),
        2,
        &starts,
        Some(&overlap),
        2,
        1,
        48,
        48,
        2,
        2,
        4,
        1,
    )
    .unwrap();
    dev.sync_compute().unwrap();
    let y = dev.download_f16("out", &out).unwrap();
    for i in 0..16 {
        for j in 0..16 {
            assert_eq!(
                y[(16 + i) * 48 + 16 + j],
                ((16 - i) * (16 - j)) as f32 / 256.
            );
        }
    }
}
