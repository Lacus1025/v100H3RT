mod common;
use common::*;

use v100h3rt::{
    lora::{Scaling, Turbo},
    offload::{Stage, schedule},
    pipeline::{Family, Grid},
};

#[test]
fn temporal_grid_and_reference_round_in_opposite_directions() {
    let g = Grid::target(1344, 768, 120).unwrap();
    assert_eq!(
        (g.frames, g.video_t, g.audio_t, g.video_tokens),
        (124, 37, 207, 37296)
    );
    assert_eq!(g.reference_frames(120).unwrap(), 107);
    assert_eq!(g.reference_frames(999).unwrap(), 124);
    assert_eq!(g.packed_tokens(10, 20).unwrap(), 37740);
    assert!(g.reference_frames(4).is_err());
    assert!(g.packed_tokens(usize::MAX, 1).is_err());
    assert!(Grid::target(1280, 720, 120).is_err());
    assert!(Grid::target(32, 32, usize::MAX).is_err());
}

#[test]
fn reference_output_geometry_and_diagnostics() {
    for (w, h, req, actual) in [
        (320, 192, 24, 39),
        (640, 384, 72, 73),
        (384, 640, 120, 124),
        (1280, 736, 240, 243),
    ] {
        let g = Grid::target(w, h, req).unwrap();
        assert_eq!(g.frames, actual);
        assert_eq!(Grid::target(w, h, actual).unwrap(), g);
    }
    for (w, h, suggestion) in [(1280, 720, "1280×736"), (1920, 1080, "1920×1088")] {
        let error = Grid::target(w, h, 120).unwrap_err().to_string();
        assert!(error.contains(suggestion), "{error}");
    }
    assert!(
        Grid::target(320, 192, 0)
            .unwrap_err()
            .to_string()
            .contains("帧数")
    );
    assert!(Grid::target(usize::MAX, 192, 24).is_err());
    assert!(Grid::target(32, 32, usize::MAX / 4).is_err());
}

#[test]
fn dynamic_rank_is_not_training_rank() {
    assert_eq!(Scaling::Alpha(24.).factor(384, 1.).unwrap(), 0.0625);
    assert_eq!(Scaling::Alpha(8.).factor(128, 1.).unwrap(), 0.0625);
    assert_eq!(Scaling::Baked.factor(176, 0.75).unwrap(), 0.75);
    assert!(Scaling::Baked.factor(0, 1.).is_err());
    assert!(Scaling::Alpha(f32::NAN).factor(4, 1.).is_err());
}
#[test]
fn turbo_family_and_steps_are_bound() {
    assert!(Turbo::Ref4V01.validate(Family::Ref2va, 4).is_ok());
    assert!(Turbo::Ref8V11.validate(Family::Ref2va, 8).is_ok());
    assert!(Turbo::Ref8V11.validate(Family::Ref2va, 4).is_err());
    assert!(Turbo::Ref4V01.validate(Family::Ref2va, 8).is_err());
}
#[test]
fn input_vaes_are_optional() {
    use Stage::*;
    assert_eq!(
        schedule(false, false),
        [Prompt, Sample, DecodeVideo, DecodeAudio, Mux]
    );
    assert_eq!(
        schedule(true, true),
        [
            Prompt,
            EncodeVideo,
            EncodeAudio,
            Sample,
            DecodeVideo,
            DecodeAudio,
            Mux
        ]
    );
}

// ===========================================================================
// 生成执行器（pipeline/execute + media 接线）
// ===========================================================================

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use v100h3rt::config::ModelSpec;
use v100h3rt::dit::model::Dit;
use v100h3rt::error::Kind;
use v100h3rt::lora::parse::Catalog;
use v100h3rt::media::tool::FfmpegTool;
use v100h3rt::pipeline::Reference;
use v100h3rt::pipeline::execute::{
    AudioDecoding, AudioEncoding, CacheHooks, CacheKey, CacheSlot, ConditionView, Executor,
    ExecutorConfig, GenerateRequest, HostReferenceSampler, MissHooks, Mode, SampleState, Sampler,
    SplitMix64, VideoDecoding, VideoEncoding, init_latents,
};
use v100h3rt::pipeline::prompt::{PictureInput, PromptHost, PromptJob};
use v100h3rt::pipeline::prompt_store::{encode_to_file, load_for_request};
use v100h3rt::pipeline::window::WindowPlan;
use v100h3rt::text::Tag;
use v100h3rt::text::bpe::{IMAGE_PAD, LabelSpec, Tokenizer, h3_prompt};
use v100h3rt::text::display::PATCH_VALUES;
use v100h3rt::text::qwen::{EmbedStore, Qwen, QwenConfig, QwenLayerWeights, QwenWeights};
use v100h3rt::text::vision::{BlockWeights, MergerWeights, Vision, VisionConfig, VisionWeights};
use v100h3rt::text::weights::f16_to_f32;
use v100h3rt::vae::audio::{
    AudioDecoder, AudioDecoderConfig, AudioDecoderWeights, AudioEncoder, AudioEncoderConfig,
    AudioEncoderHeadWeights, AudioEncoderWeights, EncoderBlockWeights, EncoderUnitWeights,
    ResBlockWeights, SnakeBetaWeights,
};
use v100h3rt::vae::gpu::{VideoEncodePlan, required_context};
use v100h3rt::vae::latent::LatentStats;
use v100h3rt::vae::video::{
    EncodeMode, EncoderLevelWeights, ResNetWeights, VideoDecoder, VideoDecoderConfig,
    VideoDecoderWeights, VideoEncoder, VideoEncoderConfig, VideoEncoderWeights, VitBlockWeights,
};
use v100h3rt::weights::budget::Budget;
use v100h3rt::weights::header::{DType, Index, TensorInfo};

/// 仓库内真实 LoRA 登记表（turbo 核对用；不猜结构，直接读）。
const CATALOG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/catalog/v100.json");

/// 确定性 LCG（同 tests/text.rs；测试输入/权重生成）。
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    }
    fn fill(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * amp).collect()
    }
}

/// 确定性 LCG 填充 [−1, 1)（同 tests/vae.rs 的 fill）。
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

/// 小 DiT 规格张量：spec_tensors 基础上改通道（视频 4→2、音频 8→4），
/// 与 tiny VAE 的 latent 通道对齐。
fn dit_tensors() -> Vec<Tensor> {
    set_shape_many(
        spec_tensors(),
        &[
            ("weight.video_patch_proj.weight", vec![64, 8]),
            ("weight.final_layer.video_out.weight", vec![8, 64]),
            ("weight.final_layer.video_out.bias", vec![8]),
            ("weight.audio_patch_proj.weight", vec![64, 4]),
            ("weight.final_layer.audio_out.weight", vec![4, 64]),
            ("weight.final_layer.audio_out.bias", vec![4]),
        ],
    )
}

/// 合成 safetensors（LCG 值写入数据区），返回 (路径, 已解码 f32 键值表)。
fn write_dit_model(base: &Path, file: &str) -> (PathBuf, HashMap<String, Vec<f32>>) {
    let tensors = dit_tensors();
    let (header, data_length) = emit_header(&tensors);
    let mut data = Vec::with_capacity(data_length);
    let mut map: HashMap<String, Vec<f32>> = HashMap::new();
    for (name, dtype, shape) in &tensors {
        let n = shape.iter().product::<usize>();
        let values = fill(name.len() as u64, n);
        match dtype {
            DType::F32 => {
                for value in &values {
                    data.extend_from_slice(&value.to_le_bytes());
                }
            }
            DType::BF16 => {
                for value in &values {
                    let bits = (value.to_bits() >> 16) as u16;
                    data.extend_from_slice(&bits.to_le_bytes());
                }
            }
            DType::F16 => {
                for value in &values {
                    data.extend_from_slice(
                        &v100h3rt::text::weights::f32_to_f16(*value).to_le_bytes(),
                    );
                }
            }
            other => panic!("意外的 dtype {other:?}"),
        }
        map.insert(name.clone(), values);
    }
    let path = write_long(base, file, &header, &data);
    (path, map)
}

/// 按张量条目读数据区并解码为 f32（F32/F16/BF16；CLI host-reference 同源）。
fn decode(index: &Index, info: &TensorInfo) -> Vec<f32> {
    let mut file = File::open(index.path())
        .unwrap_or_else(|error| panic!("打开 {} 失败: {error}", index.path().display()));
    file.seek(SeekFrom::Start(index.file_offset(info) as u64))
        .unwrap();
    let mut bytes = vec![0u8; info.byte_count()];
    file.read_exact(&mut bytes)
        .unwrap_or_else(|error| panic!("读取 {} 失败: {error}", info.name));
    let mut values = Vec::with_capacity(info.element_count());
    match info.dtype {
        DType::F32 => {
            for chunk in bytes.chunks_exact(4) {
                values.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        DType::BF16 => {
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                values.push(f32::from_bits((bits as u32) << 16));
            }
        }
        DType::F16 => {
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                values.push(f16_to_f32(bits));
            }
        }
        dtype => panic!("不支持的精度 {dtype:?}"),
    }
    values
}

/// 由 safetensors 构造规格 + 主机参考采样器（键剥 `weight.` 前缀）。
fn build_sampler(path: &Path) -> (ModelSpec, HostReferenceSampler) {
    let index = Index::open(path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!((spec.hidden, spec.text_dim), (64, 16));
    assert_eq!((spec.video_channels, spec.audio_channels), (2, 4));
    let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
    for info in index.tensors() {
        if !info.name.starts_with("weight.") {
            continue;
        }
        let name = info.name.strip_prefix("weight.").unwrap();
        tensors.insert(name.to_owned(), decode(&index, info));
    }
    let sampler = HostReferenceSampler::new(spec.clone(), tensors).unwrap();
    (spec, sampler)
}

// ---------------- 提示词链路（Qwen / 视觉塔 / 词嵌入） ----------------

fn merges_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/text/bpe/merges.txt")
}

/// tiny Qwen 配置：vocab 覆盖 H3 特殊 token（≤151675），hidden = text_dim 16。
fn qwen_config() -> QwenConfig {
    QwenConfig {
        vocab: 151_676,
        layers: 2,
        hidden: 16,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 16,
        ffn: 32,
        rope_freqs: 2, // 前缀 12 ≤ 16
        rope_base: 100.0,
        rms_eps: 1e-6,
    }
}

fn qwen_weights(config: &QwenConfig) -> QwenWeights {
    let mut rng = Rng::new(7_001);
    let hidden = config.hidden;
    let q_inner = config.q_inner();
    let kv_inner = config.kv_inner();
    let ffn = config.ffn;
    QwenWeights {
        layers: (0..config.layers)
            .map(|_| QwenLayerWeights {
                input_ln: rng.fill(hidden, 1.0),
                q_proj: rng.fill(q_inner * hidden, 0.05),
                k_proj: rng.fill(kv_inner * hidden, 0.05),
                v_proj: rng.fill(kv_inner * hidden, 0.05),
                q_norm: rng.fill(config.head_dim, 1.0),
                k_norm: rng.fill(config.head_dim, 1.0),
                o_proj: rng.fill(hidden * q_inner, 0.05),
                post_ln: rng.fill(hidden, 1.0),
                gate: rng.fill(ffn * hidden, 0.05),
                up: rng.fill(ffn * hidden, 0.05),
                down: rng.fill(hidden * ffn, 0.05),
            })
            .collect(),
    }
}

/// tiny 视觉塔配置：out_dim = Qwen hidden（16）。
fn vision_config() -> VisionConfig {
    VisionConfig {
        hidden: 32,
        out_dim: 16,
        layers: 3,
        heads: 2,
        head_dim: 16,
        ffn: 32,
        pos_grid: 4,
        ln_eps: 1e-6,
        gelu_tanh: true,
        rotary_theta: 10_000.0,
        deepstack_layers: Some([0, 1, 2]),
    }
}

fn vision_weights(config: &VisionConfig) -> VisionWeights {
    let hidden = 32usize;
    let group = 4 * hidden;
    let mut rng = Rng::new(7_002);
    let mut block = || BlockWeights {
        norm1: rng.fill(hidden, 1.0),
        norm1_bias: rng.fill(hidden, 0.1),
        qkv: rng.fill(3 * hidden * hidden, 0.05),
        qkv_bias: rng.fill(3 * hidden, 0.05),
        proj: rng.fill(hidden * hidden, 0.05),
        proj_bias: rng.fill(hidden, 0.05),
        norm2: rng.fill(hidden, 1.0),
        norm2_bias: rng.fill(hidden, 0.1),
        fc1: rng.fill(config.ffn * hidden, 0.05),
        fc1_bias: rng.fill(config.ffn, 0.05),
        fc2: rng.fill(hidden * config.ffn, 0.05),
        fc2_bias: rng.fill(hidden, 0.05),
    };
    let blocks: Vec<BlockWeights> = (0..config.layers).map(|_| block()).collect();
    let merger = MergerWeights {
        norm_dim: hidden,
        norm: rng.fill(hidden, 1.0),
        norm_bias: rng.fill(hidden, 0.1),
        fc1: rng.fill(group * group, 0.05),
        fc1_bias: rng.fill(group, 0.05),
        fc2: rng.fill(config.out_dim * group, 0.05),
        fc2_bias: rng.fill(config.out_dim, 0.05),
    };
    let deepstack = (0..3)
        .map(|_| MergerWeights {
            norm_dim: group,
            norm: rng.fill(group, 1.0),
            norm_bias: rng.fill(group, 0.1),
            fc1: rng.fill(group * group, 0.05),
            fc1_bias: rng.fill(group, 0.05),
            fc2: rng.fill(config.out_dim * group, 0.05),
            fc2_bias: rng.fill(config.out_dim, 0.05),
        })
        .collect();
    VisionWeights {
        patch_proj: rng.fill(hidden * PATCH_VALUES, 0.05),
        patch_bias: rng.fill(hidden, 0.05),
        pos_embed: rng.fill(config.pos_grid * config.pos_grid * hidden, 0.05),
        blocks,
        merger,
        deepstack,
    }
}

fn build_prompt_host() -> PromptHost {
    let config = qwen_config();
    let vconfig = vision_config();
    let mut rng = Rng::new(7_003);
    let embeds = EmbedStore::new(
        rng.fill(config.vocab * config.hidden, 0.05),
        config.vocab,
        config.hidden,
    )
    .unwrap();
    PromptHost::new(
        LabelSpec::default(),
        Tokenizer::h3_file(&merges_path()).unwrap(),
        Vision::new(vconfig.clone(), vision_weights(&vconfig)).unwrap(),
        Qwen::new(config.clone(), qwen_weights(&config)).unwrap(),
        embeds,
    )
}

// ---------------- VAE ----------------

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

fn video_encoder_weights() -> VideoEncoderWeights {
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

fn video_decoder_weights() -> VideoDecoderWeights {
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

fn audio_tiny_encoder_weights(latent: usize) -> AudioEncoderWeights {
    let head = 16usize;
    let hidden = 2 * latent; // mlp_ratio = 2
    let head_weights = AudioEncoderHeadWeights {
        norm1: (vec![1.0; head], vec![0.1; head]),
        norm2: (vec![1.0; latent], vec![0.1; latent]),
        norm3: (vec![1.0; head], vec![0.1; head]),
        qkv_weight: fill(500, 3 * head * head),
        q_bias: fill(501, head),
        zero_k_bias: vec![0.0; head],
        v_bias: fill(502, head),
        attn_proj: (fill(503, latent * latent), fill(504, latent)),
        projection: (fill(505, latent * head), fill(506, latent)),
        mlp_norm: (vec![1.0; latent], vec![0.1; latent]),
        w0: (fill(507, hidden * latent), fill(508, hidden)),
        w1: (fill(509, hidden * latent), fill(510, hidden)),
        w2: (fill(511, latent * hidden), fill(512, latent)),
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
        fill(710, head),
        (fill(720, head * head * 3), fill(721, head)),
        head_weights,
        (fill(730, latent * latent), fill(731, latent)),
    )
}

fn audio_decoder_weights() -> AudioDecoderWeights {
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

/// 执行器配置（全部后端合成小权重；预算给足）。
fn build_executor_config(
    base: &Path,
    dit_path: &Path,
    prompt_host: Option<PromptHost>,
    hooks: Box<dyn CacheHooks>,
    user_budget_bytes: usize,
    save_latent: Option<PathBuf>,
    save_wav: bool,
) -> ExecutorConfig {
    let (_spec, sampler) = build_sampler(dit_path);
    let audio_samples_per_latent = AudioDecoderConfig::tiny().samples_per_latent();
    let zero_budget = Budget {
        resident: 0,
        resident_main: 0,
        resident_replicated: 0,
        resident_unclassified: 0,
        phases: Vec::new(),
        comm: 0,
        library: 0,
        reserve: 0,
        peak: 0,
        unknown: Vec::new(),
    };
    ExecutorConfig {
        catalog_root: base.to_path_buf(),
        lora_catalog: PathBuf::from(CATALOG),
        tool: FfmpegTool::default_paths(),
        prompt_host,
        video_encoder: Some(
            VideoEncoder::new(
                VideoEncoderConfig::chunk_test(),
                video_encoder_weights(),
                LatentStats::new(vec![0.25, -0.5], vec![1.5, 2.0]).unwrap(),
            )
            .unwrap(),
        ),
        audio_encoder: Some(
            AudioEncoder::new(
                AudioEncoderConfig {
                    latent_channels: 4,
                    ..AudioEncoderConfig::tiny()
                },
                audio_tiny_encoder_weights(4),
                LatentStats::new(vec![0.0; 4], vec![1.0; 4]).unwrap(),
            )
            .unwrap(),
        ),
        video_decoder: VideoDecoder::new(
            VideoDecoderConfig::tiny(),
            video_decoder_weights(),
            LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap(),
            32,
            16,
        )
        .unwrap(),
        audio_decoder: Some(
            AudioDecoder::new(
                AudioDecoderConfig::tiny(),
                audio_decoder_weights(),
                LatentStats::new(vec![0.0; 4], vec![1.0; 4]).unwrap(),
            )
            .unwrap(),
        ),
        audio_samples_per_latent,
        sampler: Box::new(sampler),
        hooks,
        user_budget_bytes,
        resident: zero_budget,
        check_model_files: false,
        save_latent,
        save_wav,
        mux_video_capacity: 64,
        mux_pcm_capacity: 16,
    }
}

// ---------------- 请求/素材 fixture ----------------

fn models_json() -> String {
    concat!(
        "\"models\": {\"dit\": \"dit.safetensors\", \"text\": \"text.safetensors\", ",
        "\"video_vae\": \"video_vae.safetensors\", \"audio_vae\": \"audio_vae.safetensors\"}"
    )
    .to_owned()
}

/// 写 T2VA 请求（32×32 / 24 帧 → 网格 39/12/65；无素材，无 turbo）。
fn write_t2va_request(base: &Path, seed: u64) -> PathBuf {
    write_t2va_request_named(base, "t2va.json", seed)
}

/// 写 T2VA 请求（指定文件名；e2e 多 seed 对照用）。
fn write_t2va_request_named(base: &Path, name: &str, seed: u64) -> PathBuf {
    let models = models_json().replace("\"models\": ", ", \"models\": ");
    let body = concat!(
        "{ \"family\": \"ref2va\", \"prompt\": \"测试提示词。\", \"width\": 32, \"height\": 32, ",
        "\"frames\": 24, \"seed\": "
    )
    .to_owned()
        + &seed.to_string()
        + &models
        + ", \"steps\": 2, \"output\": \"out.mp4\" }";
    let path = base.join(name);
    std::fs::write(&path, body).unwrap();
    path
}

/// 写单参考图请求（32×32 / 24 帧 → 网格 39/12/65；1 图，无音频）。
fn write_pic_request(base: &Path, seed: u64) -> PathBuf {
    let models = models_json().replace("\"models\": ", ", \"models\": ");
    let body = concat!(
        "{ \"family\": \"ref2va\", \"prompt\": \"测试提示词。\", \"width\": 32, \"height\": 32, ",
        "\"frames\": 24, \"seed\": "
    )
    .to_owned()
        + &seed.to_string()
        + &models
        + ", \"steps\": 2, \"references\": [{\"picture\": \"scene.png\"}], "
        + "\"output\": \"out.mp4\" }";
    let path = base.join("pic.json");
    std::fs::write(&path, body).unwrap();
    path
}

/// 写 Ref2VA 请求（1 图 + 1 视频带音轨 + 1 独立音频）。
fn write_ref_request(base: &Path, seed: u64) -> PathBuf {
    let models = models_json().replace("\"models\": ", ", \"models\": ");
    let body = concat!(
        "{ \"family\": \"ref2va\", \"prompt\": \"测试提示词。\", \"width\": 32, \"height\": 32, ",
        "\"frames\": 24, \"seed\": "
    )
    .to_owned()
        + &seed.to_string()
        + &models
        + ", \"steps\": 2, \"references\": [{\"picture\": \"scene.png\"}, "
        + "{\"video\": \"motion.mp4\", \"soundtrack\": \"motion.wav\"}, {\"audio\": \"voice.wav\"}], "
        + "\"output\": \"out.mp4\" }";
    let path = base.join("ref.json");
    std::fs::write(&path, body).unwrap();
    path
}

fn ffmpeg_available() -> bool {
    for bin in ["ffmpeg", "ffprobe"] {
        if std::process::Command::new(bin)
            .arg("-version")
            .output()
            .is_err()
        {
            return false;
        }
    }
    true
}

/// 用 lavfi 生成单帧参考图（scene.png 32×32）。
fn make_pic_media(base: &Path) {
    let tool = FfmpegTool::default_paths();
    let args = vec![
        "-v".to_owned(),
        "error".to_owned(),
        "-y".to_owned(),
        "-f".to_owned(),
        "lavfi".to_owned(),
        "-i".to_owned(),
        "color=c=gray:s=32x32:r=24".to_owned(),
        "-frames:v".to_owned(),
        "1".to_owned(),
        base.join("scene.png").display().to_string(),
    ];
    tool.run_ffmpeg(&args).unwrap();
}

// ---------------- 几何与时间 ----------------

#[test]
fn grid_geometry_pins_pipeline_formulas() {
    // $F=17k+5$、$T_v=5k+2$、$T_a=\operatorname{round}(40F/24)$。
    let grid = Grid::target(1344, 768, 120).unwrap();
    assert_eq!(
        (grid.frames, grid.video_t, grid.audio_t, grid.video_tokens),
        (124, 37, 207, 37296)
    );
    // 纯目标 token = 视频 latent token + 2×音频 latent 帧。
    let pure_target = grid.video_tokens + 2 * grid.audio_t;
    assert_eq!(pure_target, 37710);
    assert_eq!(grid.packed_tokens(0, 0).unwrap(), 37710);
    assert_eq!(grid.packed_tokens(10, 20).unwrap(), 37740);
    // 参考帧数向下对齐 $17k+5$（先限制目标长度）。
    assert_eq!(grid.reference_frames(120).unwrap(), 107);
    assert_eq!(grid.reference_frames(999).unwrap(), 124);
    assert_eq!(grid.reference_frames(5).unwrap(), 5);
    assert!(grid.reference_frames(4).is_err());
    assert!(grid.reference_frames(0).is_err());
    // 非 32 倍数/0/负帧数拒绝。
    assert!(Grid::target(1280, 720, 120).is_err());
    assert!(Grid::target(32, 72, 120).is_err());
    assert!(Grid::target(32, 32, 0).is_err());
    assert!(Grid::target(0, 32, 24).is_err());
    // token 溢出拒绝。
    assert!(grid.packed_tokens(usize::MAX, 1).is_err());
    // 32×32 / 24 帧（执行器端到端用网格）。
    let small = Grid::target(32, 32, 24).unwrap();
    assert_eq!(
        (
            small.frames,
            small.video_t,
            small.audio_t,
            small.video_tokens
        ),
        (39, 12, 65, 12)
    );
    assert_eq!(small.packed_tokens(0, 0).unwrap(), 12 + 130);
}

// ---------------- 请求解析（examples 同构 + 诊断） ----------------

fn examples_request(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join(name)
}

#[test]
fn request_parse_reference_json_pins() {
    let request = GenerateRequest::read(&examples_request("reference.json")).unwrap();
    assert_eq!(request.family, Family::Ref2va);
    assert_eq!(request.prompt, "傍晚，镜头缓慢向前移动，风吹动树叶。");
    assert_eq!(
        (request.width, request.height, request.frames_req),
        (1344, 768, 120)
    );
    assert_eq!((request.seed, request.steps), (1234, 4));
    assert_eq!(
        request.models.dit,
        "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors"
    );
    let turbo = request.turbo.as_ref().unwrap();
    assert_eq!(
        turbo.path,
        "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors"
    );
    assert_eq!(turbo.strength, 1.0);
    // 素材顺序与类型：图 → 视频（带音轨）→ 独立音频。
    assert_eq!(request.references.len(), 3);
    match &request.references[0] {
        Reference::Picture(path) => assert_eq!(path, std::path::Path::new("media/scene.png")),
        other => panic!("素材 0 应为 picture：{other:?}"),
    }
    match &request.references[1] {
        Reference::Clip { video, soundtrack } => {
            assert_eq!(video, std::path::Path::new("media/motion.mp4"));
            assert_eq!(
                soundtrack.as_deref(),
                Some(std::path::Path::new("media/motion.wav"))
            );
        }
        other => panic!("素材 1 应为 clip：{other:?}"),
    }
    match &request.references[2] {
        Reference::Audio(path) => assert_eq!(path, std::path::Path::new("media/voice.wav")),
        other => panic!("素材 2 应为 audio：{other:?}"),
    }
    assert_eq!(request.reference_counts(), (1, 1, 1));
    assert_eq!(request.mode(), Mode::Reference);
    assert!(request.has_visual() && request.has_audio());
    assert_eq!(request.grid, Grid::target(1344, 768, 120).unwrap());
    assert_eq!(request.output, std::path::PathBuf::from("reference.mp4"));
    // turbo 与真实 catalog 核对通过（ref2va / 4 步）。
    let catalog = Catalog::load(Path::new(CATALOG)).unwrap();
    request.validate_turbo(&catalog).unwrap();
}

fn write_json(base: &Path, name: &str, body: &str) -> PathBuf {
    let path = base.join(name);
    std::fs::write(&path, body).unwrap();
    path
}

/// 最小 ref2va 请求体（诊断核对用）。
fn ref2va_request_body(mutations: &str) -> String {
    let base = concat!(
        "{ \"family\": \"ref2va\", \"prompt\": \"p\", \"width\": 32, \"height\": 32, ",
        "\"frames\": 24, \"seed\": 1, \"steps\": 2, "
    )
    .to_owned();
    let models = concat!(
        "\"models\": {\"dit\": \"d\", \"text\": \"t\", \"video_vae\": \"v\", \"audio_vae\": \"a\"}, ",
        "\"output\": \"o.mp4\" }"
    )
    .to_owned();
    base + mutations + &models
}

#[test]
fn request_parse_limit_diagnostics() {
    let base = dir("request-limits");
    // 10 图超限。
    let pictures = (0..10)
        .map(|i| format!("{{\"picture\": \"p{i}.png\"}}"))
        .collect::<Vec<_>>()
        .join(",");
    let path = write_json(
        &base,
        "pic.json",
        &ref2va_request_body(&format!("\"references\": [{pictures}], ")),
    );
    let error = GenerateRequest::read(&path).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.to_string().contains("图 10 张"), "{error}");
    // 4 视频超限。
    let clips = (0..4)
        .map(|i| format!("{{\"video\": \"v{i}.mp4\"}}"))
        .collect::<Vec<_>>()
        .join(",");
    let path = write_json(
        &base,
        "vid.json",
        &ref2va_request_body(&format!("\"references\": [{clips}], ")),
    );
    let error = GenerateRequest::read(&path).unwrap_err();
    assert!(error.to_string().contains("视频 4 段"), "{error}");
    // 4 独立音频超限。
    let audios = (0..4)
        .map(|i| format!("{{\"audio\": \"a{i}.wav\"}}"))
        .collect::<Vec<_>>()
        .join(",");
    let path = write_json(
        &base,
        "aud.json",
        &ref2va_request_body(&format!("\"references\": [{audios}], ")),
    );
    let error = GenerateRequest::read(&path).unwrap_err();
    assert!(error.to_string().contains("独立音频 4 条"), "{error}");
    // 恰好上限通过（9 图 + 3 视频 + 3 音频 = 上限内）。
    let items = (0..9)
        .map(|i| format!("{{\"picture\": \"p{i}.png\"}}"))
        .collect::<Vec<_>>()
        .join(",")
        + &", {\"video\": \"v0.mp4\"},{\"video\": \"v1.mp4\"},{\"video\": \"v2.mp4\"},{\"audio\": \"a0.wav\"},{\"audio\": \"a1.wav\"},{\"audio\": \"a2.wav\"}";
    let path = write_json(
        &base,
        "max.json",
        &ref2va_request_body(&format!("\"references\": [{items}], ")),
    );
    let request = GenerateRequest::read(&path).unwrap();
    assert_eq!(request.reference_counts(), (9, 3, 3));
}

#[test]
fn request_parse_rejects_bad_fields() {
    let base = dir("request-reject");
    // 未知顶层字段。
    let path = write_json(
        &base,
        "unknown.json",
        &ref2va_request_body("\"mystery\": 1, "),
    );
    let error = GenerateRequest::read(&path).unwrap_err();
    assert!(error.to_string().contains("未知请求字段"), "{error}");
    // 缺失必需字段（output）。
    let body = ref2va_request_body("").replacen(", \"output\": \"o.mp4\" }", " }", 1);
    let path = write_json(&base, "missing.json", &body);
    let error = GenerateRequest::read(&path).unwrap_err();
    assert!(error.to_string().contains("缺少请求字段 output"), "{error}");
    // steps = 0。
    let body = ref2va_request_body("").replacen("\"steps\": 2", "\"steps\": 0", 1);
    let path = write_json(&base, "steps0.json", &body);
    assert!(GenerateRequest::read(&path).is_err());
    // turbo 强度非有限/非正。
    for strength in ["0.0", "-1.5", "1e400"] {
        let path = write_json(
            &base,
            &format!("turbo-{strength}.json"),
            &ref2va_request_body(&format!(
                "\"turbo\": {{\"path\": \"l.safetensors\", \"strength\": {strength}}}, "
            )),
        );
        let error = GenerateRequest::read(&path).unwrap_err();
        assert!(error.to_string().contains("turbo.strength"), "{error}");
    }
    // soundtrack 只随 video 出现。
    let path = write_json(
        &base,
        "sc.json",
        &ref2va_request_body("\"references\": [{\"soundtrack\": \"s.wav\"}], "),
    );
    let error = GenerateRequest::read(&path).unwrap_err();
    assert!(error.to_string().contains("soundtrack"), "{error}");
    // 一个素材对象恰好一个类型键（picture + audio 同现拒绝）。
    let path = write_json(
        &base,
        "both.json",
        &ref2va_request_body("\"references\": [{\"picture\": \"p.png\", \"audio\": \"a.wav\"}], "),
    );
    let error = GenerateRequest::read(&path).unwrap_err();
    assert!(error.to_string().contains("恰好一个"), "{error}");
}

#[test]
fn turbo_validation_against_catalog() {
    let catalog = Catalog::load(Path::new(CATALOG)).unwrap();
    let base = dir("turbo");
    // 步数不匹配（4 步适配器 × 8 步请求）。
    let body = ref2va_request_body(
        "\"turbo\": {\"path\": \"loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors\", \"strength\": 1.0}, ",
    )
    .replacen("\"steps\": 2", "\"steps\": 8", 1);
    let request = GenerateRequest::read(&write_json(&base, "steps.json", &body)).unwrap();
    let error = request.validate_turbo(&catalog).unwrap_err();
    assert!(error.to_string().contains("步"), "{error}");
    // 未登记路径禁止静默忽略。
    let body = ref2va_request_body(
        "\"turbo\": {\"path\": \"loras/nope.safetensors\", \"strength\": 1.0}, ",
    );
    let request = GenerateRequest::read(&write_json(&base, "unreg.json", &body)).unwrap();
    let error = request.validate_turbo(&catalog).unwrap_err();
    assert!(error.to_string().contains("未登记"), "{error}");
    // 匹配通过（ref2va / 4 步）。
    let body = ref2va_request_body(
        "\"turbo\": {\"path\": \"loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors\", \"strength\": 1.0}, ",
    )
    .replacen("\"steps\": 2", "\"steps\": 4", 1);
    let request = GenerateRequest::read(&write_json(&base, "ok.json", &body)).unwrap();
    request.validate_turbo(&catalog).unwrap();
}

// ---------------- 可复现噪声（四卡同初值） ----------------

#[test]
fn splitmix64_pins_reference_values() {
    // 标准 SplitMix64 前 3 步固定值（seed = 0）。
    let mut rng = SplitMix64::new(0);
    assert_eq!(rng.next_u64(), 0xE220A8397B1DCDAF);
    assert_eq!(rng.next_u64(), 0x6E789E6AA1B965F4);
    assert_eq!(rng.next_u64(), 0x06C45D188009454F);
    // 同 seed 状态一致。
    let mut a = SplitMix64::new(42);
    let mut b = SplitMix64::new(42);
    for _ in 0..8 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
}

#[test]
fn init_latents_reproducible_and_seed_sensitive() {
    let video = [2usize, 12, 2, 2];
    let audio = [4usize, 2, 65];
    let (v1, a1) = init_latents(1234, video, audio);
    let (v2, a2) = init_latents(1234, video, audio);
    assert_eq!(v1, v2, "同 seed 同网格须逐位相同");
    assert_eq!(a1, a2);
    assert_eq!(v1.len(), 96);
    assert_eq!(a1.len(), 520);
    // 前 3 个值固定值（SplitMix64 + Box-Muller 余弦支）。
    assert_eq!(v1[0].to_bits(), 0xBFAD01F1);
    assert_eq!(v1[1].to_bits(), 0xBE6DED77);
    assert_eq!(v1[2].to_bits(), 0xBF15F912);
    // 不同 seed 不同。
    let (v3, a3) = init_latents(1235, video, audio);
    assert_ne!(v1, v3);
    assert_ne!(a1, a3);
    // 全部有限。
    assert!(v1.iter().chain(a1.iter()).all(|v| v.is_finite()));
}

// ---------------- 采样器（主机参考 vs Dit 逐位一致） ----------------

#[test]
fn host_sampler_unconditional_matches_dit_forward() {
    let base = dir("sampler");
    let (dit_path, _map) = write_dit_model(&base, "dit.safetensors");
    let (spec, mut sampler) = build_sampler(&dit_path);

    let mut rng = Rng::new(9_001);
    let context = rng.fill(5 * spec.text_dim, 0.5);
    let video = rng.fill(2 * 3 * 2 * 2, 1.0);
    let audio = rng.fill(4 * 2 * 4, 1.0);
    let (shift_v, shift_a) = sampler.shifts();

    let dit_index = Index::open(&dit_path).unwrap();
    let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
    for info in dit_index.tensors() {
        if info.name.starts_with("weight.") {
            let name = info.name.strip_prefix("weight.").unwrap();
            tensors.insert(name.to_owned(), decode(&dit_index, info));
        }
    }
    let dit = Dit::new(spec.clone(), tensors).unwrap();

    for sigma in [0.7, 0.3, 0.0] {
        let state = SampleState {
            context: context.as_slice(),
            video: video.as_slice(),
            video_shape: [2, 3, 2, 2],
            audio: audio.as_slice(),
            audio_shape: [4, 2, 4],
            conditions: &[],
            refiner: None,
        };
        let (sv, sa) = Sampler::step(&mut sampler, sigma, &state).unwrap();
        let trace = dit
            .forward(
                &context,
                &video,
                [2, 3, 2, 2],
                &audio,
                [4, 2, 4],
                sigma,
                shift_v,
                shift_a,
            )
            .unwrap();
        assert_eq!(sv, trace.video, "无条件视频速度须与 Dit::forward 逐位一致");
        assert_eq!(sa, trace.audio, "无条件音频速度须与 Dit::forward 逐位一致");
    }
}

#[test]
fn host_sampler_conditional_targets_only_and_finite() {
    let base = dir("sampler-cond");
    let (dit_path, _map) = write_dit_model(&base, "dit.safetensors");
    let (spec, mut sampler) = build_sampler(&dit_path);

    let mut rng = Rng::new(9_002);
    let context = rng.fill(4 * spec.text_dim, 0.5);
    let video = rng.fill(2 * 3 * 2 * 2, 1.0);
    let audio = rng.fill(4 * 2 * 4, 1.0);
    // 条件：参考静图（视频 [2,1,2,2]）+ 参考剪辑（视频 [2,2,2,2]）+ 独立参考音频 [4,2,2]。
    let picture = rng.fill(2 * 1 * 2 * 2, 1.0);
    let clip = rng.fill(2 * 2 * 2 * 2, 1.0);
    let ref_audio = rng.fill(4 * 2 * 2, 1.0);
    let conditions = [
        ConditionView {
            video: Some((picture.as_slice(), [2, 1, 2, 2])),
            audio: None,
        },
        ConditionView {
            video: Some((clip.as_slice(), [2, 2, 2, 2])),
            audio: Some((ref_audio.as_slice(), [4, 2, 2])),
        },
    ];
    let state = SampleState {
        context: context.as_slice(),
        video: video.as_slice(),
        video_shape: [2, 3, 2, 2],
        audio: audio.as_slice(),
        audio_shape: [4, 2, 4],
        conditions: &conditions,
        refiner: None,
    };
    let (sv, sa) = Sampler::step(&mut sampler, 0.5, &state).unwrap();
    // 速度只对应目标段（形状 = 目标 latent，不含条件段）。
    assert_eq!(sv.len(), 2 * 3 * 2 * 2);
    assert_eq!(sa.len(), 4 * 2 * 4);
    assert!(sv.iter().chain(sa.iter()).all(|v| v.is_finite()));
    // 无音轨的多帧剪辑仍保留全部视频行，不得当作静图或虚构配对音频。
    let mut silent = conditions;
    silent[1].audio = None;
    let (silent_video, silent_audio) = Sampler::step(
        &mut sampler,
        0.5,
        &SampleState {
            conditions: &silent,
            ..state
        },
    )
    .unwrap();
    assert_eq!(
        (silent_video.len(), silent_audio.len()),
        (video.len(), audio.len())
    );
    assert_ne!(silent_video, sv);
    assert_ne!(silent_audio, sa);
    // 条件内容改变 → 速度改变（条件确实注入）。
    let picture2 = rng.fill(2 * 1 * 2 * 2, 1.0);
    let conditions2 = [
        ConditionView {
            video: Some((picture2.as_slice(), [2, 1, 2, 2])),
            audio: None,
        },
        ConditionView {
            video: Some((clip.as_slice(), [2, 2, 2, 2])),
            audio: Some((ref_audio.as_slice(), [4, 2, 2])),
        },
    ];
    let state2 = SampleState {
        context: context.as_slice(),
        video: video.as_slice(),
        video_shape: [2, 3, 2, 2],
        audio: audio.as_slice(),
        audio_shape: [4, 2, 4],
        conditions: &conditions2,
        refiner: None,
    };
    let (sv2, _) = Sampler::step(&mut sampler, 0.5, &state2).unwrap();
    assert_ne!(sv, sv2, "条件注入必须影响速度");
}

/// 用 lavfi 生成 Ref2VA 素材（图/视频/音轨/独立音频）。
fn make_ref_media(base: &Path) {
    let tool = FfmpegTool::default_paths();
    let args = vec![
        "-v".to_owned(),
        "error".to_owned(),
        "-y".to_owned(),
        "-f".to_owned(),
        "lavfi".to_owned(),
        "-i".to_owned(),
        "color=c=gray:s=32x32:r=24".to_owned(),
        "-frames:v".to_owned(),
        "1".to_owned(),
        base.join("scene.png").display().to_string(),
    ];
    tool.run_ffmpeg(&args).unwrap();
    let args = vec![
        "-v".to_owned(),
        "error".to_owned(),
        "-y".to_owned(),
        "-f".to_owned(),
        "lavfi".to_owned(),
        "-i".to_owned(),
        "color=c=gray:s=32x32:r=24:d=0.5".to_owned(),
        "-an".to_owned(),
        "-c:v".to_owned(),
        "libx264".to_owned(),
        "-preset".to_owned(),
        "veryfast".to_owned(),
        "-pix_fmt".to_owned(),
        "yuv420p".to_owned(),
        base.join("motion.mp4").display().to_string(),
    ];
    tool.run_ffmpeg(&args).unwrap();
    for name in ["motion.wav", "voice.wav"] {
        let args = vec![
            "-v".to_owned(),
            "error".to_owned(),
            "-y".to_owned(),
            "-f".to_owned(),
            "lavfi".to_owned(),
            "-i".to_owned(),
            "sine=frequency=440:sample_rate=32000:duration=0.5".to_owned(),
            "-ac".to_owned(),
            "2".to_owned(),
            base.join(name).display().to_string(),
        ];
        tool.run_ffmpeg(&args).unwrap();
    }
}

// ---------------- 状态机：阶段序列与前置检查（不依赖 ffmpeg） ----------------

/// 由请求文件构造执行器（预算给足；hooks/save_latent 由调用方定）。
fn new_executor(
    base: &Path,
    dit: &Path,
    request_path: &Path,
    hooks: Box<dyn CacheHooks>,
    budget_bytes: usize,
    save_latent: Option<PathBuf>,
) -> Executor {
    let request = GenerateRequest::read(request_path).unwrap();
    let config = build_executor_config(
        base,
        dit,
        Some(build_prompt_host()),
        hooks,
        budget_bytes,
        save_latent,
        false,
    );
    Executor::new(request, config).unwrap()
}

/// base 目录下无本次临时文件残留（`.h3rt-demux.*`）。
fn no_temp_residue(base: &Path) -> bool {
    std::fs::read_dir(base)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .all(|name| !name.starts_with(".h3rt-demux."))
}

#[test]
fn executor_stage_sequence_pins_three_modes() {
    let base = dir("executor-stages");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let t2va = write_t2va_request(&base, 1);
    let pic = write_pic_request(&base, 1);
    let ref2va = write_ref_request(&base, 1);

    // T2VA：无输入 VAE（无 Encode 阶段）。
    let t2va_executor = new_executor(
        &base,
        &dit,
        &t2va,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    );
    assert_eq!(
        t2va_executor.stages(),
        &[
            Stage::Prompt,
            Stage::Sample,
            Stage::DecodeVideo,
            Stage::DecodeAudio,
            Stage::Mux
        ]
    );
    assert_eq!(t2va_executor.grid().frames, 39);
    assert_eq!(t2va_executor.token_total(), 0, "运行前打包 token 数为 0");
    assert!(!t2va_executor.cancelled());

    // 单参考图：有 EncodeVideo（图片条件），无 EncodeAudio。
    let pic_executor = new_executor(
        &base,
        &dit,
        &pic,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    );
    assert_eq!(
        pic_executor.stages(),
        &[
            Stage::Prompt,
            Stage::EncodeVideo,
            Stage::Sample,
            Stage::DecodeVideo,
            Stage::DecodeAudio,
            Stage::Mux
        ]
    );

    // Ref2VA（图 + 视频带音轨 + 独立音频）：全 7 阶段。
    let ref_executor = new_executor(
        &base,
        &dit,
        &ref2va,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    );
    assert_eq!(
        ref_executor.stages(),
        &[
            Stage::Prompt,
            Stage::EncodeVideo,
            Stage::EncodeAudio,
            Stage::Sample,
            Stage::DecodeVideo,
            Stage::DecodeAudio,
            Stage::Mux
        ]
    );
}

#[test]
fn sample_precheck_insufficient_budget_reports_device_error() {
    let base = dir("executor-budget");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_t2va_request(&base, 1);
    let mut executor = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        1,
        None,
    );
    let error = executor.run().unwrap_err();
    // 预算不足在 Sample 前置检查（BlockBudget::choose）报 Device 错误，
    // 文案带申请量/规划项/缺口；不静默降级。
    assert_eq!(error.stage, Stage::Sample);
    assert_eq!(error.source.kind(), Kind::Device);
    let message = error.source.to_string();
    assert!(message.contains("显存预算不足"), "{message}");
    assert!(message.contains("禁止删帧或降分辨率"), "{message}");
    // 失败清理：本次申请资源归零、无临时文件残留。
    assert_eq!(executor.live_allocations(), 0);
    assert_eq!(executor.live_bytes(), 0);
    assert!(no_temp_residue(&base));
}

#[test]
fn prompt_stage_context_shape_and_finite() {
    // 阶段产物形状固定值：context = [L, hidden]，hidden = DiT text_dim（16）。
    let mut rng = Rng::new(8_001);
    let pixels = rng.fill(32 * 32 * 3, 1.0);
    let host = build_prompt_host();
    let job = PromptJob {
        prompt: "测试提示词。",
        pictures: &[PictureInput {
            width: 32,
            height: 32,
            pixels: pixels.as_slice(),
            frame_index: 0,
        }],
        videos: &[],
        audios: 1,
    };
    let prepared = host.prepare(&job).unwrap();
    assert_eq!(host.hidden(), 16);
    assert_eq!(prepared.ids.len(), prepared.token_count);
    assert_eq!(prepared.tags.len(), prepared.token_count);
    assert!(
        prepared.ids.iter().any(|&id| id == IMAGE_PAD),
        "视觉占位必须在 ids 中"
    );
    let output = host.forward(&prepared).unwrap();
    assert_eq!(output.context.len(), prepared.token_count * 16);
    assert!(output.context.iter().all(|value| value.is_finite()));
    assert_eq!(output.token_count, prepared.token_count);
    // 纯文本 token 数（无素材）> 0，供 e2e token 对账。
    let tokenizer = Tokenizer::h3_file(&merges_path()).unwrap();
    let text = h3_prompt(&tokenizer, LabelSpec::default(), &[], "测试提示词。").unwrap();
    assert!(text.ids.len() > 0);
}

#[test]
fn prompt_host_gpu_cache_release_is_idempotent_on_host_reference() {
    // 主机参考后端没有 GPU 会话；这里锁定释放接口可重复调用且不改变前向
    // 结果。sm70 下同一接口会清空 Qwen/视觉塔 GPU 会话（由 Drop 归还显存），
    // run_prompt 的 forward 返回路径通过守卫自动触发。
    let host = build_prompt_host();
    let job = PromptJob {
        prompt: "测试提示词。",
        pictures: &[],
        videos: &[],
        audios: 0,
    };
    let before = host.encode(&job).unwrap();
    host.release_gpu_cache();
    host.release_gpu_cache();
    let after = host.encode(&job).unwrap();
    assert_eq!(before.context, after.context);
    assert_eq!(before.tags, after.tags);
}

// ---------------- 端到端 ----------------

/// 两次运行报告逐字段对账（可复现性）。
fn assert_reports_equal(
    a: &v100h3rt::pipeline::execute::GenerateReport,
    b: &v100h3rt::pipeline::execute::GenerateReport,
) {
    assert_eq!(a.mode, b.mode);
    assert_eq!(a.family, b.family);
    assert_eq!(a.stages, b.stages);
    assert_eq!(a.grid, b.grid);
    assert_eq!(a.frames_requested, b.frames_requested);
    assert_eq!(a.frames_actual, b.frames_actual);
    assert!((a.duration_secs - b.duration_secs).abs() < 1e-12);
    assert_eq!(a.audio_samples, b.audio_samples);
    assert_eq!(a.token_total, b.token_total);
    assert_eq!(a.chunk_choices, b.chunk_choices);
    assert_eq!(a.sigma_video, b.sigma_video);
    assert_eq!(a.non_finite_per_step, b.non_finite_per_step);
    assert_eq!(a.frames_padded, b.frames_padded);
    assert_eq!(a.samples_padded, b.samples_padded);
}

#[test]
fn e2e_t2va_stub_reproducible_and_token_reconciled() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("e2e-t2va");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_t2va_request(&base, 1234);
    let latent_a = base.join("latent-a.bin");
    let latent_b = base.join("latent-b.bin");

    let report_a = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        1 << 30,
        Some(latent_a.clone()),
    )
    .run()
    .unwrap();
    let report_b = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        1 << 30,
        Some(latent_b.clone()),
    )
    .run()
    .unwrap();

    // 同 seed 同网格：两次运行逐位一致（含 latent 输出文件字节）。
    assert_reports_equal(&report_a, &report_b);
    assert_eq!(
        std::fs::read(&latent_a).unwrap(),
        std::fs::read(&latent_b).unwrap(),
        "latent 输出须逐位一致"
    );

    let request = GenerateRequest::read(&request_path).unwrap();
    let grid = request.grid;
    let tokenizer = Tokenizer::h3_file(&merges_path()).unwrap();
    let text_tokens = h3_prompt(&tokenizer, LabelSpec::default(), &[], "测试提示词。")
        .unwrap()
        .ids
        .len();
    let pure_target = grid.video_tokens + 2 * grid.audio_t;
    // token 对账：T2VA 无条件行；总数 = 纯目标行 + 文本行（packed_tokens 同式）。
    assert_eq!(report_a.token_total, pure_target + text_tokens);
    assert_eq!(
        report_a.token_total,
        grid.packed_tokens(text_tokens, 0).unwrap() as usize
    );

    // 几何与时长对账。
    assert_eq!(report_a.mode, Mode::T2va);
    assert_eq!(report_a.family, Family::Ref2va);
    assert_eq!(report_a.frames_actual, grid.frames);
    assert_eq!(
        report_a.audio_samples,
        grid.audio_t * AudioDecoderConfig::tiny().samples_per_latent()
    );
    assert!((report_a.duration_secs - grid.frames as f64 / 24.0).abs() < 1e-12);
    assert!(report_a.non_finite_per_step.iter().all(|&count| count == 0));
    assert!(report_a.output.is_file(), "输出成品须存在");
    assert!(report_a.latent_output.as_ref().is_some_and(|p| p.is_file()));
    assert!(
        report_a
            .stages
            .iter()
            .all(|stage| !matches!(stage, Stage::EncodeVideo | Stage::EncodeAudio))
    );
    assert!(no_temp_residue(&base));

    // 不同 seed → latent 初值不同 → 输出不同。
    let other_request = write_t2va_request_named(&base, "t2va-seed2.json", 4321);
    let latent_c = base.join("latent-c.bin");
    new_executor(
        &base,
        &dit,
        &other_request,
        Box::new(MissHooks::default()),
        1 << 30,
        Some(latent_c.clone()),
    )
    .run()
    .unwrap();
    assert_ne!(
        std::fs::read(&latent_a).unwrap(),
        std::fs::read(&latent_c).unwrap()
    );
}

#[test]
fn e2e_reference_stub_full_pipeline() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("e2e-ref");
    make_ref_media(&base);
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_ref_request(&base, 999);
    let report = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    )
    .run()
    .unwrap();

    assert_eq!(report.mode, Mode::Reference);
    assert_eq!(report.family, Family::Ref2va);
    assert_eq!(report.stages.len(), 7, "Ref2VA 带音轨须全 7 阶段");
    let grid = report.grid;
    let pure_target = grid.video_tokens + 2 * grid.audio_t;
    assert!(
        report.token_total > pure_target,
        "参考条件行须计入 token 总数"
    );
    assert_eq!(report.frames_actual, grid.frames);
    assert!(report.output.is_file());
    assert!(no_temp_residue(&base));
}

#[test]
fn e2e_failure_cleanup_releases_and_clears() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("e2e-fail");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_pic_request(&base, 5);
    // 素材为垃圾字节 → Probe 失败于 Prompt 阶段（前置检查）。
    std::fs::write(base.join("scene.png"), b"not a png").unwrap();
    let mut executor = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    );
    let error = executor.run().unwrap_err();
    assert_eq!(error.stage, Stage::Prompt, "probe 失败须报 Prompt 阶段");
    assert!(error.source.to_string().contains("scene.png"), "{error}");
    // 失败清理：资源归零、临时文件清空、已有文件（请求/素材）不删。
    assert_eq!(executor.live_allocations(), 0);
    assert_eq!(executor.live_bytes(), 0);
    assert!(no_temp_residue(&base));
    assert!(request_path.is_file());
    assert!(base.join("scene.png").is_file());
}

#[test]
fn e2e_cancel_then_retry_no_residue() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("e2e-cancel");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_t2va_request(&base, 3);
    // 取消：唤醒等待者，run 在阶段边界返回取消错误。
    let mut cancelled = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    );
    cancelled.cancel();
    assert!(cancelled.cancelled());
    let error = cancelled.run().unwrap_err();
    assert_eq!(error.stage, Stage::Prompt, "取消检查点在阶段入口");
    assert!(error.source.to_string().contains("取消"), "{error}");
    assert_eq!(cancelled.live_allocations(), 0);
    // 取消后重试：新执行器同请求成功，无临时残留。
    let report = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    )
    .run()
    .unwrap();
    assert_eq!(report.frames_actual, 39);
    assert!(report.output.is_file());
    assert!(no_temp_residue(&base));
}

// ---------------- 缓存钩子（默认恒未命中 + 内存命中语义） ----------------

/// 计数：(lookups, stores, invalidations)。
type HookCounts = (usize, usize, usize);

/// 恒未命中钩子 + 可外部回读的共享计数（验证默认实现行为）。
struct CountingHooks {
    counts: std::sync::Arc<std::sync::Mutex<HookCounts>>,
}

impl CountingHooks {
    fn new() -> (Self, std::sync::Arc<std::sync::Mutex<HookCounts>>) {
        let counts = std::sync::Arc::new(std::sync::Mutex::new((0, 0, 0)));
        (
            Self {
                counts: counts.clone(),
            },
            counts,
        )
    }
    fn read(counts: &std::sync::Arc<std::sync::Mutex<HookCounts>>) -> HookCounts {
        *counts.lock().unwrap()
    }
}

impl CacheHooks for CountingHooks {
    fn lookup(&mut self, _key: &CacheKey) -> Option<Vec<u8>> {
        let mut counts = self.counts.lock().unwrap();
        counts.0 += 1;
        None
    }
    fn store(&mut self, _key: &CacheKey, _value: Vec<u8>) {
        let mut counts = self.counts.lock().unwrap();
        counts.1 += 1;
    }
    fn invalidate(&mut self, _slots: &[CacheSlot]) {
        let mut counts = self.counts.lock().unwrap();
        counts.2 += 1;
    }
}

#[test]
fn cache_hooks_default_miss_per_run() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("cache-miss");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_t2va_request(&base, 11);
    // T2VA 每 run 恰好 3 次查询（Prompt + Context + Refiner）且全部写回：
    // 任一命中都会减少 store 计数，故 stores == lookups == 3 证明恒未命中。
    for _ in 0..2 {
        let (hooks, counts) = CountingHooks::new();
        let request = GenerateRequest::read(&request_path).unwrap();
        let config = build_executor_config(
            &base,
            &dit,
            Some(build_prompt_host()),
            Box::new(hooks),
            1 << 30,
            None,
            false,
        );
        let mut executor = Executor::new(request, config).unwrap();
        executor.run().unwrap();
        assert_eq!(
            CountingHooks::read(&counts),
            (3, 3, 0),
            "T2VA 每 run：Prompt/Context/Refiner 各查一次、各存一次、零失效"
        );
    }
}

/// 内存缓存钩子。
///
/// 值 = 小端字节串；store 跨实例共享（Arc），支持第二 run 命中第一 run 写回。
struct MemHooks {
    store: std::sync::Arc<std::sync::Mutex<HashMap<CacheKey, Vec<u8>>>>,
    counts: std::sync::Arc<std::sync::Mutex<(usize, usize, usize, usize)>>,
}

impl MemHooks {
    /// 返回 (实例, 计数句柄)；计数 = (lookups, hits, stores, invalidations)。
    fn shared() -> (
        Self,
        std::sync::Arc<std::sync::Mutex<(usize, usize, usize, usize)>>,
    ) {
        let store = std::sync::Arc::new(std::sync::Mutex::new(HashMap::new()));
        let counts = std::sync::Arc::new(std::sync::Mutex::new((0, 0, 0, 0)));
        (
            Self {
                store,
                counts: counts.clone(),
            },
            counts,
        )
    }
    /// 共享同一存储与计数的第二实例（第二 run 用）。
    fn sharing(&self) -> Self {
        Self {
            store: self.store.clone(),
            counts: self.counts.clone(),
        }
    }
    fn read(
        counts: &std::sync::Arc<std::sync::Mutex<(usize, usize, usize, usize)>>,
    ) -> (usize, usize, usize, usize) {
        *counts.lock().unwrap()
    }
}

impl CacheHooks for MemHooks {
    fn lookup(&mut self, key: &CacheKey) -> Option<Vec<u8>> {
        {
            let mut counts = self.counts.lock().unwrap();
            counts.0 += 1;
        }
        let hit = self.store.lock().unwrap().get(key).cloned();
        if hit.is_some() {
            let mut counts = self.counts.lock().unwrap();
            counts.1 += 1;
        }
        hit
    }
    fn store(&mut self, key: &CacheKey, value: Vec<u8>) {
        let mut counts = self.counts.lock().unwrap();
        counts.2 += 1;
        drop(counts);
        self.store.lock().unwrap().insert(*key, value);
    }
    fn invalidate(&mut self, slots: &[CacheSlot]) {
        let mut counts = self.counts.lock().unwrap();
        counts.3 += 1;
        drop(counts);
        self.store
            .lock()
            .unwrap()
            .retain(|key, _| !slots.contains(&key.slot));
    }
}

#[test]
fn cache_hooks_memory_hit_second_run_identical() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("cache-hit");
    make_pic_media(&base);
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_pic_request(&base, 42);
    let (hooks, counts) = MemHooks::shared();
    let hooks_second = hooks.sharing();

    // 第一次 run：4 个槽位全 miss（Prompt/Context/Refiner + 1 参考图 Latent）。
    let report_a = {
        let request = GenerateRequest::read(&request_path).unwrap();
        let config = build_executor_config(
            &base,
            &dit,
            Some(build_prompt_host()),
            Box::new(hooks),
            1 << 30,
            None,
            false,
        );
        let mut executor = Executor::new(request, config).unwrap();
        executor.run().unwrap()
    };
    assert_eq!(
        MemHooks::read(&counts),
        (4, 0, 4, 0),
        "首 run 全 miss 且全写回"
    );

    // 第二次 run（新执行器、共享存储）：4 个槽位全 hit，报告逐位一致。
    let report_b = {
        let request = GenerateRequest::read(&request_path).unwrap();
        let config = build_executor_config(
            &base,
            &dit,
            Some(build_prompt_host()),
            Box::new(hooks_second),
            1 << 30,
            None,
            false,
        );
        let mut executor = Executor::new(request, config).unwrap();
        executor.run().unwrap()
    };
    assert_eq!(
        MemHooks::read(&counts),
        (8, 4, 4, 0),
        "次 run 全 hit、零新写回"
    );
    assert_reports_equal(&report_a, &report_b);
}

// ===========================================================================
// VAE 后端抽象（trait 一致性 + 计划层对照）
// ===========================================================================

/// 主机参考后端走管线 trait 与直接调用逐位一致。
#[test]
fn vae_backend_traits_match_direct_calls() {
    // 视频解码：trait 单片 planes == decode_full 输出（首帧 0、全帧）。
    let mut decoder = VideoDecoder::new(
        VideoDecoderConfig::tiny(),
        video_decoder_weights(),
        LatentStats::new(vec![0.0; 2], vec![1.0; 2]).unwrap(),
        32,
        16,
    )
    .unwrap();
    let latent = fill(42, 4);
    let shape = [2usize, 2, 1, 1];
    let mut collected = None;
    let total = <VideoDecoder as VideoDecoding>::decode_each_chunk(
        &mut decoder,
        &latent,
        shape,
        &mut |chunk| {
            collected = Some((chunk.first_frame, chunk.frames, chunk.planes.clone()));
            Ok(())
        },
    )
    .unwrap();
    let (first, frames, planes) = collected.expect("trait 须恰好移交一片");
    assert_eq!(first, 0);
    let full = decoder.decode_full(&latent, shape).unwrap();
    assert_eq!(total, full.frame_count());
    assert_eq!(frames, full.frame_count());
    assert_eq!(
        planes,
        full.as_slice().to_vec(),
        "trait 片平面须与 decode_full 逐位一致"
    );

    // 视频编码：trait 与固有方法逐位一致；输出长度对账编码计划 L。
    let mut encoder = VideoEncoder::new(
        VideoEncoderConfig::chunk_test(),
        video_encoder_weights(),
        LatentStats::new(vec![0.25, -0.5], vec![1.5, 2.0]).unwrap(),
    )
    .unwrap();
    let pixels = fill(21, 24 * 32 * 32 * 3);
    let via_trait = <VideoEncoder as VideoEncoding>::encode_clip(
        &mut encoder,
        &pixels,
        24,
        32,
        32,
        &EncodeMode::Mean,
    )
    .unwrap();
    let direct = encoder
        .encode_clip(&pixels, 24, 32, 32, &EncodeMode::Mean)
        .unwrap();
    assert_eq!(via_trait, direct, "编码 trait 与固有方法须逐位一致");
    let plan = VideoEncodePlan::new_clip(&VideoEncoderConfig::chunk_test(), 24, 32, 32).unwrap();
    assert_eq!(
        via_trait.len(),
        plan.latent_frames * plan.latent_h * plan.latent_w * 2,
        "主机 encode_clip 输出长度须等于计划 latent_frames × C × H/16 × W/16"
    );
    let picture = fill(22, 32 * 32 * 3);
    let pic_trait =
        <VideoEncoder as VideoEncoding>::encode_picture(&mut encoder, &picture, 32, 32).unwrap();
    assert_eq!(pic_trait, encoder.encode_picture(&picture, 32, 32).unwrap());
    assert_eq!(pic_trait.len(), 2 * 2 * 2);

    // 音频解码/编码：trait 与固有方法逐位一致。
    let mut adecoder = AudioDecoder::new(
        AudioDecoderConfig::tiny(),
        audio_decoder_weights(),
        LatentStats::new(vec![0.0; 4], vec![1.0; 4]).unwrap(),
    )
    .unwrap();
    let al = fill(7, 4 * 2 * 5);
    let a_shape = [4usize, 2, 5];
    let a_trait = <AudioDecoder as AudioDecoding>::decode(&mut adecoder, &al, a_shape).unwrap();
    let a_direct = adecoder.decode(&al, a_shape).unwrap();
    assert_eq!(a_trait.as_slice(), a_direct.as_slice());
    assert_eq!(
        a_trait.shape()[1],
        5 * AudioDecoderConfig::tiny().samples_per_latent()
    );
    // 计划层 required_context 与主机解码器同值。
    assert_eq!(
        required_context(&AudioDecoderConfig::tiny()),
        adecoder.required_context()
    );
    let mut aencoder = AudioEncoder::new(
        AudioEncoderConfig {
            latent_channels: 4,
            ..AudioEncoderConfig::tiny()
        },
        audio_tiny_encoder_weights(4),
        LatentStats::new(vec![0.0; 4], vec![1.0; 4]).unwrap(),
    )
    .unwrap();
    let waveform = fill(11, 2 * 100);
    let e_trait = <AudioEncoder as AudioEncoding>::encode(&mut aencoder, &waveform, 100).unwrap();
    assert_eq!(e_trait, aencoder.encode(&waveform, 100).unwrap());
    assert_eq!(e_trait.len(), 4 * 2 * 13, "音频编码补零到 13 latent 帧");
}

// ===========================================================================
// 异步封装（执行器挂接 e2e）
// ===========================================================================

/// T2VA：异步封装与同步路径报告一致、成品存在、无临时残留。
#[test]
fn e2e_t2va_async_mux_matches_sync() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    // 同步参考（独立目录，避免覆盖保护干扰）。
    let base_sync = dir("e2e-t2va-sync");
    let (dit_sync, _map) = write_dit_model(&base_sync, "dit.safetensors");
    let request_sync = write_t2va_request(&base_sync, 1234);
    let report_sync = new_executor(
        &base_sync,
        &dit_sync,
        &request_sync,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    )
    .run()
    .unwrap();

    // 异步封装（小容量队列走背压；同 seed 同请求）。
    let base_async = dir("e2e-t2va-async");
    let (dit_async, _map) = write_dit_model(&base_async, "dit.safetensors");
    let request_async = write_t2va_request(&base_async, 1234);
    let report_async = new_executor(
        &base_async,
        &dit_async,
        &request_async,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    )
    .with_async_mux(2, 2, false)
    .unwrap()
    .run()
    .unwrap();

    assert_reports_equal(&report_sync, &report_async);
    assert!(report_async.output.is_file(), "异步封装成品须存在");
    assert!(
        report_async.output.metadata().unwrap().len() > 0,
        "异步封装成品不得为空"
    );
    assert!(no_temp_residue(&base_sync));
    assert!(no_temp_residue(&base_async));
    let names: Vec<String> = std::fs::read_dir(&base_async)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        names.iter().all(|name| !name.starts_with(".h3rt-async-")),
        "异步临时 raw 流不得残留: {names:?}"
    );
}

/// 覆盖保护：`with_async_mux(overwrite=false)` 对已存在成品拒绝，不动文件。
#[test]
fn async_mux_overwrite_protection_rejects_existing_output() {
    let base = dir("async-mux-overwrite");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request = write_t2va_request(&base, 7);
    let out = base.join("out.mp4");
    std::fs::write(&out, b"keep").unwrap();
    let executor = new_executor(
        &base,
        &dit,
        &request,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    );
    let error = match executor.with_async_mux(2, 2, false) {
        Ok(_) => panic!("覆盖保护应拒绝已存在的成品"),
        Err(error) => error,
    };
    assert!(error.detail().contains("覆盖保护"), "{}", error.detail());
    assert_eq!(std::fs::read(&out).unwrap(), b"keep");
    // 容量为 0 拒绝（Spec）。
    let executor = new_executor(
        &base,
        &dit,
        &request,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
    );
    let error = match executor.with_async_mux(0, 2, true) {
        Ok(_) => panic!("容量为 0 应拒绝"),
        Err(error) => error,
    };
    assert_eq!(error.kind(), Kind::Spec);
}

/// 纯视频出口必须不调用音频解码器，且文件中不能有音轨。
#[test]
fn e2e_t2va_video_only() {
    if !ffmpeg_available() {
        return;
    }
    let base = dir("t2va-video-only");
    let (dit, _) = write_dit_model(&base, "dit.safetensors");
    let request = GenerateRequest::read(&write_t2va_request(&base, 77)).unwrap();
    let mut config = build_executor_config(
        &base,
        &dit,
        Some(build_prompt_host()),
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    config.audio_decoder = None;
    config.video_encoder = None;
    config.audio_encoder = None;
    let mut exec = Executor::new(request, config).unwrap();
    exec.video_only(false);
    let report = exec.run().unwrap();
    assert!(!report.stages.contains(&Stage::DecodeAudio));
    assert_eq!(report.audio_samples, 0);
    assert_eq!(report.frames_actual, 39);
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
        ])
        .arg(&report.output)
        .output()
        .unwrap();
    assert!(probe.status.success());
    assert_eq!(String::from_utf8(probe.stdout).unwrap().trim(), "video");
    assert!(no_temp_residue(&base));
}

// ===========================================================================
// 保存的提示词路径（generate --saved-prompt）
// ===========================================================================

/// 保存的提示词路径执行器（prompt_host = None；Prompt 阶段整体省略）。
fn new_saved_executor(
    base: &Path,
    dit: &Path,
    request_path: &Path,
    hooks: Box<dyn CacheHooks>,
    budget_bytes: usize,
    save_latent: Option<PathBuf>,
    save_wav: bool,
) -> Executor {
    let request = GenerateRequest::read(request_path).unwrap();
    let config = build_executor_config(base, dit, None, hooks, budget_bytes, save_latent, save_wav);
    Executor::new(request, config).unwrap()
}

/// 主机参考编码请求并保存提示词文件（config_digest 固定 b"digest"）。
fn encode_prompt_file(request_path: &Path, out: &Path) -> PathBuf {
    let request = GenerateRequest::read(request_path).unwrap();
    encode_to_file(
        &request,
        &build_prompt_host(),
        &FfmpegTool::default_paths(),
        "text.safetensors",
        b"digest",
        out,
        false,
    )
    .unwrap();
    out.to_path_buf()
}

/// 报告逐字段对账（排除 stages；保存的提示词路径比直接路径少 Prompt）。
fn assert_reports_equal_except_stages(
    a: &v100h3rt::pipeline::execute::GenerateReport,
    b: &v100h3rt::pipeline::execute::GenerateReport,
) {
    assert_eq!(a.mode, b.mode);
    assert_eq!(a.family, b.family);
    assert_eq!(a.grid, b.grid);
    assert_eq!(a.frames_requested, b.frames_requested);
    assert_eq!(a.frames_actual, b.frames_actual);
    assert!((a.duration_secs - b.duration_secs).abs() < 1e-12);
    assert_eq!(a.audio_samples, b.audio_samples);
    assert_eq!(a.token_total, b.token_total);
    assert_eq!(a.chunk_choices, b.chunk_choices);
    assert_eq!(a.sigma_video, b.sigma_video);
    assert_eq!(a.non_finite_per_step, b.non_finite_per_step);
    assert_eq!(a.frames_padded, b.frames_padded);
    assert_eq!(a.samples_padded, b.samples_padded);
}

#[test]
fn executor_reset_reuses_loaded_sampler_and_vaes_for_saved_prompts() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("reuse-saved-prompts");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let first_request_path = write_t2va_request_named(&base, "first.json", 1234);
    let first_prompt =
        encode_prompt_file(&first_request_path, &base.join("first-prompt.safetensors"));

    let first_request = GenerateRequest::read(&first_request_path).unwrap();
    let first_store = load_for_request(
        &first_prompt,
        &first_request,
        16,
        &FfmpegTool::default_paths(),
        None,
    )
    .unwrap();
    let mut executor = new_saved_executor(
        &base,
        &dit,
        &first_request_path,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    // 批量入口在首条执行前打开复用开关；reset 后同一 sampler/VAE/解码器
    // 实例继续服务下一条，不再构造 ExecutorConfig。
    executor.reuse_sampler_across_requests();
    executor
        .inject_saved_prompt(first_store.context, first_store.tags)
        .unwrap();
    let report1 = executor.run().unwrap();
    assert!(report1.output.is_file());

    let second_request_path = write_t2va_request_named(&base, "second.json", 4321);
    let body = std::fs::read_to_string(&second_request_path)
        .unwrap()
        .replace("测试提示词。", "第二个提示词。")
        .replace("out.mp4", "out2.mp4");
    std::fs::write(&second_request_path, body).unwrap();
    let second_prompt = encode_prompt_file(
        &second_request_path,
        &base.join("second-prompt.safetensors"),
    );
    let second_request = GenerateRequest::read(&second_request_path).unwrap();
    let second_store = load_for_request(
        &second_prompt,
        &second_request,
        16,
        &FfmpegTool::default_paths(),
        None,
    )
    .unwrap();

    executor
        .reset_for_request(second_request.clone(), None)
        .unwrap();
    executor
        .inject_saved_prompt(second_store.context, second_store.tags)
        .unwrap();
    let report2 = executor.run().unwrap();
    assert!(report2.output.is_file());
    assert_ne!(report1.output, report2.output);
    assert!(no_temp_residue(&base));
}

/// 批量生命周期计数：委托内部主机采样器，用共享计数器记录
/// `finish_request` / `release_session` 调用次数。
struct LifecycleSampler {
    inner: HostReferenceSampler,
    finished: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    released: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Sampler for LifecycleSampler {
    fn step(
        &mut self,
        sigma: f32,
        state: &SampleState<'_>,
    ) -> v100h3rt::error::Result<(Vec<f32>, Vec<f32>)> {
        self.inner.step(sigma, state)
    }

    fn refiner_artifact(&mut self, context: &[f32]) -> v100h3rt::error::Result<Vec<f32>> {
        self.inner.refiner_artifact(context)
    }

    fn finish_request(&mut self) -> v100h3rt::error::Result<()> {
        use std::sync::atomic::Ordering;
        self.finished.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn release_session(&mut self) {
        use std::sync::atomic::Ordering;
        self.released.fetch_add(1, Ordering::SeqCst);
    }

    fn spec(&self) -> ModelSpec {
        self.inner.spec()
    }

    fn shifts(&self) -> (f32, f32) {
        self.inner.shifts()
    }
}

/// 批量复用开关下的阶段收尾语义：启用复用时每条成功采样只标记请求完成
/// （`finish_request`，可复用后端据此保留权重、释放每请求工作区），不释放
/// 会话；未启用时维持原语义（直接释放会话、不标记完成）。
#[test]
fn batch_reuse_finishes_requests_without_releasing_session() {
    use std::sync::atomic::Ordering;
    let base = dir("batch-lifecycle");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let first_request_path = write_t2va_request_named(&base, "first.json", 1);
    let first_request = GenerateRequest::read(&first_request_path).unwrap();
    let mut config = build_executor_config(
        &base,
        &dit,
        Some(build_prompt_host()),
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    let (_spec, inner) = build_sampler(&dit);
    let finished = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let released = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    config.sampler = Box::new(LifecycleSampler {
        inner,
        finished: std::sync::Arc::clone(&finished),
        released: std::sync::Arc::clone(&released),
    });
    let mut executor = Executor::new(first_request, config).unwrap();

    // 未启用复用：采样后直接释放会话，不标记完成。
    executor.run().unwrap();
    assert_eq!(finished.load(Ordering::SeqCst), 0);
    assert_eq!(released.load(Ordering::SeqCst), 1);

    // 批量：首条前打开复用开关（与 generate-batch 同序），每条只 finish、
    // 不再 release；reset 切换第二条继续成功。
    executor.reuse_sampler_across_requests();
    let second_request_path = write_t2va_request_named(&base, "second.json", 2);
    let body = std::fs::read_to_string(&second_request_path)
        .unwrap()
        .replace("测试提示词。", "第二个提示词。")
        .replace("out.mp4", "out2.mp4");
    std::fs::write(&second_request_path, &body).unwrap();
    executor
        .reset_for_request(GenerateRequest::read(&second_request_path).unwrap(), None)
        .unwrap();
    executor.run().unwrap();
    // 首条（未复用）未 finish；批量第二条 finish 一次。
    assert_eq!(finished.load(Ordering::SeqCst), 1);
    assert_eq!(released.load(Ordering::SeqCst), 1);

    // 批量第三条：再次 reset + run，每条各 finish 一次、release 不增长。
    let third_request_path = write_t2va_request_named(&base, "third.json", 3);
    let body = std::fs::read_to_string(&third_request_path)
        .unwrap()
        .replace("测试提示词。", "第三个提示词。")
        .replace("out.mp4", "out3.mp4");
    std::fs::write(&third_request_path, &body).unwrap();
    executor
        .reset_for_request(GenerateRequest::read(&third_request_path).unwrap(), None)
        .unwrap();
    executor.run().unwrap();
    assert_eq!(finished.load(Ordering::SeqCst), 2);
    assert_eq!(released.load(Ordering::SeqCst), 1);
    assert!(no_temp_residue(&base));
}

#[test]
fn saved_prompt_stage_sequence_skips_prompt() {
    let base = dir("saved-stages");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let t2va = write_t2va_request(&base, 1);
    let pic = write_pic_request(&base, 1);
    let ref2va = write_ref_request(&base, 1);

    // T2VA：纯文本直接 Sample（无 Encode 阶段、无 Prompt 阶段）。
    let t2va_executor = new_saved_executor(
        &base,
        &dit,
        &t2va,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    assert_eq!(
        t2va_executor.stages(),
        &[
            Stage::Sample,
            Stage::DecodeVideo,
            Stage::DecodeAudio,
            Stage::Mux
        ]
    );

    // 单参考图：参考素材仍经 VAE 编码（条件 latent），无 Prompt 阶段。
    let pic_executor = new_saved_executor(
        &base,
        &dit,
        &pic,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    assert_eq!(
        pic_executor.stages(),
        &[
            Stage::EncodeVideo,
            Stage::Sample,
            Stage::DecodeVideo,
            Stage::DecodeAudio,
            Stage::Mux
        ]
    );

    // Ref2VA（图 + 视频带音轨 + 独立音频）：7 阶段去掉 Prompt = 6。
    let ref_executor = new_saved_executor(
        &base,
        &dit,
        &ref2va,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    assert_eq!(
        ref_executor.stages(),
        &[
            Stage::EncodeVideo,
            Stage::EncodeAudio,
            Stage::Sample,
            Stage::DecodeVideo,
            Stage::DecodeAudio,
            Stage::Mux
        ]
    );
    assert!(!ref_executor.stages().contains(&Stage::Prompt));
}

#[test]
fn saved_prompt_injection_validation() {
    let base = dir("saved-inject");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let t2va = write_t2va_request(&base, 1);
    let pic = write_pic_request(&base, 1);
    let text_dim = 16;

    // context 长度 ≠ L × text_dim → Shape。
    let mut executor = new_saved_executor(
        &base,
        &dit,
        &t2va,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    let error = executor
        .inject_saved_prompt(vec![0.0; text_dim + 1], vec![Tag::Text])
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);

    // L=0 → Shape。
    let mut executor = new_saved_executor(
        &base,
        &dit,
        &t2va,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    let error = executor
        .inject_saved_prompt(Vec::new(), Vec::new())
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);

    // 非有限值 → Tensor。
    let mut context = vec![0.0; text_dim];
    context[0] = f32::NAN;
    let mut executor = new_saved_executor(
        &base,
        &dit,
        &t2va,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    let error = executor
        .inject_saved_prompt(context, vec![Tag::Text])
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);

    // 含视觉参考时 tags 全 Text → Spec（校验先于素材 probe）。
    let mut executor = new_saved_executor(
        &base,
        &dit,
        &pic,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    let error = executor
        .inject_saved_prompt(vec![0.0; text_dim], vec![Tag::Text])
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);

    // 非保存路径（prompt_host = Some）注入 → Spec。
    let request = GenerateRequest::read(&t2va).unwrap();
    let config = build_executor_config(
        &base,
        &dit,
        Some(build_prompt_host()),
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    let mut executor = Executor::new(request, config).unwrap();
    let error = executor
        .inject_saved_prompt(vec![0.0; text_dim], vec![Tag::Text])
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);

    // 合法注入（T2VA 无素材）：校验 + 条件计划通过。
    let mut executor = new_saved_executor(
        &base,
        &dit,
        &t2va,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    executor
        .inject_saved_prompt(vec![0.5; text_dim], vec![Tag::Text])
        .unwrap();
}

#[test]
fn saved_prompt_load_for_request_t2va_rechecks() {
    let base = dir("saved-recheck");
    let (_dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_t2va_request(&base, 1234);
    let request = GenerateRequest::read(&request_path).unwrap();
    let tool = FfmpegTool::default_paths();
    let prompt_file = encode_prompt_file(&request_path, &base.join("prompt.safetensors"));
    let text_dim = 16;

    // 同一请求：可复用（不带/带匹配的 config_digest）。
    let store = load_for_request(&prompt_file, &request, text_dim, &tool, None).unwrap();
    assert!(store.tags.iter().all(|tag| *tag == Tag::Text));
    load_for_request(&prompt_file, &request, text_dim, &tool, Some(b"digest")).unwrap();

    // seed/steps/output 变化不影响已编码提示词 → 可复用。
    let mut changed = request.clone();
    changed.seed = 4321;
    changed.steps = 4;
    changed.output = PathBuf::from("other.mp4");
    load_for_request(&prompt_file, &changed, text_dim, &tool, None).unwrap();

    // 提示词文本变化 → Spec + 分量诊断 + 提示词文件路径。
    let mut changed = request.clone();
    changed.prompt = "另一条完全不同的提示词".to_owned();
    let error = load_for_request(&prompt_file, &changed, text_dim, &tool, None).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.to_string().contains("提示词文本"), "{error}");
    assert_eq!(
        error.path().map(String::from),
        Some(prompt_file.display().to_string())
    );

    // 文本模型变化 → Spec + 分量诊断 + 路径。
    let mut changed = request.clone();
    changed.models.text = "text2.safetensors".to_owned();
    let error = load_for_request(&prompt_file, &changed, text_dim, &tool, None).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.to_string().contains("文本模型"), "{error}");
    assert_eq!(
        error.path().map(String::from),
        Some(prompt_file.display().to_string())
    );

    // config_digest 变化 → 全值不符（Spec + 路径）。
    let error =
        load_for_request(&prompt_file, &request, text_dim, &tool, Some(b"other")).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.to_string().contains("input_fingerprint"), "{error}");
    assert_eq!(
        error.path().map(String::from),
        Some(prompt_file.display().to_string())
    );

    // hidden 与当前 DiT text_dim 不符 → Spec + 路径。
    let error = load_for_request(&prompt_file, &request, text_dim + 1, &tool, None).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert_eq!(
        error.path().map(String::from),
        Some(prompt_file.display().to_string())
    );
}

#[test]
fn e2e_saved_prompt_matches_direct() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    // 直接路径（带 Prompt 阶段）。
    let base_direct = dir("e2e-saved-direct");
    let (dit_direct, _map) = write_dit_model(&base_direct, "dit.safetensors");
    let request_direct = write_t2va_request(&base_direct, 1234);
    let latent_direct = base_direct.join("latent.bin");
    let report_direct = new_executor(
        &base_direct,
        &dit_direct,
        &request_direct,
        Box::new(MissHooks::default()),
        1 << 30,
        Some(latent_direct.clone()),
    )
    .run()
    .unwrap();

    // 保存路径：encode → 加载重核 → 注入 → 运行。
    let base_saved = dir("e2e-saved");
    let (dit_saved, _map) = write_dit_model(&base_saved, "dit.safetensors");
    let request_saved = write_t2va_request(&base_saved, 1234);
    let prompt_file = encode_prompt_file(&request_saved, &base_saved.join("prompt.safetensors"));
    let request = GenerateRequest::read(&request_saved).unwrap();
    let store = load_for_request(
        &prompt_file,
        &request,
        16,
        &FfmpegTool::default_paths(),
        None,
    )
    .unwrap();
    let latent_saved = base_saved.join("latent.bin");
    let mut executor = new_saved_executor(
        &base_saved,
        &dit_saved,
        &request_saved,
        Box::new(MissHooks::default()),
        1 << 30,
        Some(latent_saved.clone()),
        false,
    );
    executor
        .inject_saved_prompt(store.context, store.tags)
        .unwrap();
    let report_saved = executor.run().unwrap();

    // 同一请求与 seed：两路径 latent 逐位一致，报告除 stages 外逐字段一致。
    assert_eq!(
        std::fs::read(&latent_direct).unwrap(),
        std::fs::read(&latent_saved).unwrap(),
        "latent 输出须逐位一致"
    );
    assert_reports_equal_except_stages(&report_direct, &report_saved);
    assert_eq!(
        report_direct.stages,
        vec![
            Stage::Prompt,
            Stage::Sample,
            Stage::DecodeVideo,
            Stage::DecodeAudio,
            Stage::Mux
        ]
    );
    assert_eq!(
        report_saved.stages,
        vec![
            Stage::Sample,
            Stage::DecodeVideo,
            Stage::DecodeAudio,
            Stage::Mux
        ]
    );
    assert!(report_saved.output.is_file());
    assert!(no_temp_residue(&base_direct));
    assert!(no_temp_residue(&base_saved));

    // 改变 seed：提示词文件仍可复用（seed 不在指纹内），latent 不同。
    let request_seed2 = write_t2va_request_named(&base_saved, "t2va-seed2.json", 4321);
    let request2 = GenerateRequest::read(&request_seed2).unwrap();
    let store2 = load_for_request(
        &prompt_file,
        &request2,
        16,
        &FfmpegTool::default_paths(),
        None,
    )
    .unwrap();
    let latent_seed2 = base_saved.join("latent-seed2.bin");
    let mut executor2 = new_saved_executor(
        &base_saved,
        &dit_saved,
        &request_seed2,
        Box::new(MissHooks::default()),
        1 << 30,
        Some(latent_seed2.clone()),
        false,
    );
    executor2
        .inject_saved_prompt(store2.context, store2.tags)
        .unwrap();
    executor2.run().unwrap();
    assert_ne!(
        std::fs::read(&latent_saved).unwrap(),
        std::fs::read(&latent_seed2).unwrap(),
        "不同 seed 的 latent 须不同"
    );
}

#[test]
fn e2e_saved_prompt_reference_materials() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("e2e-saved-ref");
    make_ref_media(&base);
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_ref_request(&base, 999);
    let request = GenerateRequest::read(&request_path).unwrap();
    let tool = FfmpegTool::default_paths();
    let prompt_file = encode_prompt_file(&request_path, &base.join("prompt.safetensors"));

    // 加载重核通过；视觉参考的标签必须含 Vision。
    let store = load_for_request(&prompt_file, &request, 16, &tool, None).unwrap();
    assert!(
        store.tags.iter().any(|tag| *tag == Tag::Vision),
        "含视觉参考时标签须含 Vision"
    );

    // 保存路径运行：6 阶段（无 Prompt）+ 成品存在。
    let mut executor = new_saved_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    executor
        .inject_saved_prompt(store.context, store.tags)
        .unwrap();
    let report = executor.run().unwrap();
    assert_eq!(report.stages.len(), 6, "Ref2VA 保存路径 6 阶段");
    assert!(!report.stages.contains(&Stage::Prompt));
    assert!(report.output.is_file());
    assert!(no_temp_residue(&base));

    // 素材内容变化（scene.png → 红色）→ 拒绝复用（Spec + 路径）。
    let args = vec![
        "-v".to_owned(),
        "error".to_owned(),
        "-y".to_owned(),
        "-f".to_owned(),
        "lavfi".to_owned(),
        "-i".to_owned(),
        "color=c=red:s=32x32:r=24".to_owned(),
        "-frames:v".to_owned(),
        "1".to_owned(),
        base.join("scene.png").display().to_string(),
    ];
    tool.run_ffmpeg(&args).unwrap();
    let error = load_for_request(&prompt_file, &request, 16, &tool, None).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.to_string().contains("参考素材"), "{error}");
    assert_eq!(
        error.path().map(String::from),
        Some(prompt_file.display().to_string())
    );

    // 素材顺序变化（独立音频移到图前）→ 拒绝复用：`<Audio j>` 占位位置
    // 改变 ⇒ 编码结果改变，旧口径（视觉摘要 + 音频计数）无法区分。
    let models = models_json().replace("\"models\": ", ", \"models\": ");
    let body = concat!(
        "{ \"family\": \"ref2va\", \"prompt\": \"测试提示词。\", \"width\": 32, \"height\": 32, ",
        "\"frames\": 24, \"seed\": 999",
    )
    .to_owned()
        + &models
        + ", \"steps\": 2, \"references\": [{\"audio\": \"voice.wav\"}, "
        + "{\"picture\": \"scene.png\"}, {\"video\": \"motion.mp4\", \"soundtrack\": \"motion.wav\"}], "
        + "\"output\": \"out-reordered.mp4\" }";
    let reordered = base.join("ref-reordered.json");
    std::fs::write(&reordered, body).unwrap();
    let request_reordered = GenerateRequest::read(&reordered).unwrap();
    let error = load_for_request(&prompt_file, &request_reordered, 16, &tool, None).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.to_string().contains("参考素材"), "{error}");
    assert_eq!(
        error.path().map(String::from),
        Some(prompt_file.display().to_string())
    );
}

#[test]
fn saved_prompt_output_flags_and_windowing() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let text_dim = 16;

    // save-latent + save-wav：两文件须存在。
    let base_wav = dir("e2e-saved-wav");
    let (dit_wav, _map) = write_dit_model(&base_wav, "dit.safetensors");
    let request_wav = write_t2va_request(&base_wav, 42);
    let request = GenerateRequest::read(&request_wav).unwrap();
    let prompt_file = encode_prompt_file(&request_wav, &base_wav.join("prompt.safetensors"));
    let store = load_for_request(
        &prompt_file,
        &request,
        text_dim,
        &FfmpegTool::default_paths(),
        None,
    )
    .unwrap();
    let latent = base_wav.join("latent.bin");
    let mut executor = new_saved_executor(
        &base_wav,
        &dit_wav,
        &request_wav,
        Box::new(MissHooks::default()),
        1 << 30,
        Some(latent.clone()),
        true,
    );
    executor
        .inject_saved_prompt(store.context, store.tags)
        .unwrap();
    let report = executor.run().unwrap();
    assert!(latent.is_file(), "save-latent 文件须存在");
    assert!(
        report
            .wav_output
            .as_ref()
            .is_some_and(|path| path.is_file()),
        "save-wav 文件须存在"
    );
    assert!(report.audio_samples > 0, "带音轨运行须产出 PCM 样本");
    assert!(no_temp_residue(&base_wav));

    // video-only：无 DecodeAudio、无音频样本、成品无音轨。
    let base_video = dir("e2e-saved-video-only");
    let (dit_video, _map) = write_dit_model(&base_video, "dit.safetensors");
    let request_video = write_t2va_request(&base_video, 42);
    let request = GenerateRequest::read(&request_video).unwrap();
    let prompt_file = encode_prompt_file(&request_video, &base_video.join("prompt.safetensors"));
    let store = load_for_request(
        &prompt_file,
        &request,
        text_dim,
        &FfmpegTool::default_paths(),
        None,
    )
    .unwrap();
    let mut executor = new_saved_executor(
        &base_video,
        &dit_video,
        &request_video,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    );
    executor
        .inject_saved_prompt(store.context, store.tags)
        .unwrap();
    executor.video_only(false);
    let report = executor.run().unwrap();
    assert!(!report.stages.contains(&Stage::DecodeAudio));
    assert_eq!(report.audio_samples, 0);
    assert_eq!(report.frames_actual, 39);
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
        ])
        .arg(&report.output)
        .output()
        .unwrap();
    assert!(probe.status.success());
    assert_eq!(String::from_utf8(probe.stdout).unwrap().trim(), "video");
    assert!(no_temp_residue(&base_video));

    // 分窗（--window 等价）：多窗保存路径运行完成，窗汇总非空。
    let base_window = dir("e2e-saved-window");
    let (dit_window, _map) = write_dit_model(&base_window, "dit.safetensors");
    let request_window = write_t2va_request(&base_window, 42);
    let request = GenerateRequest::read(&request_window).unwrap();
    let prompt_file = encode_prompt_file(&request_window, &base_window.join("prompt.safetensors"));
    let store = load_for_request(
        &prompt_file,
        &request,
        text_dim,
        &FfmpegTool::default_paths(),
        None,
    )
    .unwrap();
    let plan = WindowPlan::build(request.grid, 2, 2, 7, 2).unwrap();
    let mut executor = new_saved_executor(
        &base_window,
        &dit_window,
        &request_window,
        Box::new(MissHooks::default()),
        1 << 30,
        None,
        false,
    )
    .with_windowing(plan)
    .unwrap();
    executor
        .inject_saved_prompt(store.context, store.tags)
        .unwrap();
    let report = executor.run().unwrap();
    assert!(!report.stages.contains(&Stage::Prompt));
    assert_eq!(
        report.window_summaries.len(),
        2,
        "T_v=12 / 窗 7 + 重叠 2 = 2 窗"
    );
    assert!(report.output.is_file());
    assert!(no_temp_residue(&base_window));
}
