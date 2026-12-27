//! 长视频分窗生成——主机侧测试（规划/噪声/融合/边界/执行器接线）。
//!
//! 合成小权重与执行器后端同 tests/pipeline.rs（同一 LCG 种子，值一致；
//! 规格张量复用 tests/common），模型保持极小、测试小而快。执行器端到端
//! 用例依赖 ffmpeg（与 pipeline 套件相同的 `ffmpeg_available()` 门控）。

mod common;

use common::*;

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use v100h3rt::config::ModelSpec;
use v100h3rt::media::tool::FfmpegTool;
use v100h3rt::pipeline::Grid;
use v100h3rt::pipeline::execute::{
    CacheHooks, Executor, ExecutorConfig, GenerateRequest, HostReferenceSampler, MissHooks, Mode,
    init_latents,
};
use v100h3rt::pipeline::prompt::PromptHost;
use v100h3rt::pipeline::window::{
    Boundary, BoundaryKind, WindowPlan, assemble, continuity_report, noise_window, window_weights,
};
use v100h3rt::text::bpe::{LabelSpec, Tokenizer, h3_prompt};
use v100h3rt::text::display::PATCH_VALUES;
use v100h3rt::text::qwen::{EmbedStore, Qwen, QwenConfig, QwenLayerWeights, QwenWeights};
use v100h3rt::text::vision::{BlockWeights, MergerWeights, Vision, VisionConfig, VisionWeights};
use v100h3rt::text::weights::f16_to_f32;
use v100h3rt::vae::audio::{
    AudioDecoder, AudioDecoderConfig, AudioDecoderWeights, AudioEncoder, AudioEncoderConfig,
    AudioEncoderHeadWeights, AudioEncoderWeights, EncoderBlockWeights, EncoderUnitWeights,
    ResBlockWeights, SnakeBetaWeights,
};
use v100h3rt::vae::latent::LatentStats;
use v100h3rt::vae::video::{
    EncoderLevelWeights, ResNetWeights, VideoDecoder, VideoDecoderConfig, VideoDecoderWeights,
    VideoEncoder, VideoEncoderConfig, VideoEncoderWeights, VitBlockWeights,
};
use v100h3rt::weights::budget::Budget;
use v100h3rt::weights::header::{DType, Index, TensorInfo};

/// 仓库内真实 LoRA 登记表（执行器配置需要；与 pipeline 套件同源）。
const CATALOG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/catalog/v100.json");

// ===========================================================================
// 合成小权重（与 tests/pipeline.rs 同种子同值）
// ===========================================================================

/// 确定性 LCG（同 tests/text.rs、tests/pipeline.rs）。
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
/// 与 tiny VAE 的 latent 通道对齐（与 tests/pipeline.rs 的 dit_tensors 相同）。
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

/// 按张量条目读数据区并解码为 f32（F32/F16/BF16；与 pipeline 套件同源）。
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

// ---------------- 提示词链路（Qwen / 视觉塔 / 词嵌入；与 pipeline 同种子） ----------------

fn merges_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/text/bpe/merges.txt")
}

fn qwen_config() -> QwenConfig {
    QwenConfig {
        vocab: 151_676,
        layers: 2,
        hidden: 16,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 16,
        ffn: 32,
        rope_freqs: 2,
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

// ---------------- VAE（与 pipeline 同种子） ----------------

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
    let hidden = 2 * latent;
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

/// 执行器配置（全部后端合成小权重；预算给足；与 pipeline 套件同构）。
fn build_executor_config(
    base: &Path,
    dit_path: &Path,
    hooks: Box<dyn CacheHooks>,
    user_budget_bytes: usize,
    save_latent: Option<PathBuf>,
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
        prompt_host: Some(build_prompt_host()),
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
        save_wav: false,
        mux_video_capacity: 64,
        mux_pcm_capacity: 16,
    }
}

// ---------------- 请求 fixture ----------------

fn models_json() -> String {
    concat!(
        "\"models\": {\"dit\": \"dit.safetensors\", \"text\": \"text.safetensors\", ",
        "\"video_vae\": \"video_vae.safetensors\", \"audio_vae\": \"audio_vae.safetensors\"}"
    )
    .to_owned()
}

/// 写 T2VA 请求（32×32 / 24 帧 → 网格 39/12/65；无素材，无 turbo）。
fn write_t2va_request(base: &Path, name: &str, seed: u64) -> PathBuf {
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

/// base 目录下无本次临时文件残留（`.h3rt-demux.*`）。
fn no_temp_residue(base: &Path) -> bool {
    std::fs::read_dir(base)
        .map(|entries| {
            !entries.flatten().any(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".h3rt-demux.")
            })
        })
        .unwrap_or(true)
}

/// 由请求构造执行器（预算给足；hooks/save_latent 由调用方定）。
fn new_executor(
    base: &Path,
    dit: &Path,
    request_path: &Path,
    hooks: Box<dyn CacheHooks>,
    save_latent: Option<PathBuf>,
) -> Executor {
    let request = GenerateRequest::read(request_path).unwrap();
    Executor::new(
        request,
        build_executor_config(base, dit, hooks, 1 << 30, save_latent),
    )
    .unwrap()
}

// ===========================================================================
// 规划：k 规则取整 + 单窗退化
// ===========================================================================

/// 32×32 / 24 帧的目标网格（执行器端到端同几何）：F=39、T_v=12、T_a=65。
fn small_grid() -> Grid {
    Grid::target(32, 32, 24).unwrap()
}

#[test]
fn plan_rounding_pins_k_rule() {
    let grid = small_grid();
    // max_t=12 ≥ T_v=12 → 单窗（窗 = 整个 Grid）。
    let plan = WindowPlan::build(grid, 2, 2, 12, 0).unwrap();
    assert_eq!(plan.window_count(), 1);
    let w = plan.window(0).unwrap();
    assert_eq!(
        (
            w.latent_start,
            w.latent_frames,
            w.frames,
            w.frame_start,
            w.frame_end,
            w.audio_start,
            w.audio_end,
        ),
        (0, 12, 39, 0, 39, 0, 65)
    );
    assert_eq!(plan.sub_grid(0).unwrap(), grid);

    // 取整公式：k_w=floor((max_t-2)/5)、T_w=5k_w+2、F_w=17k_w+5。
    let plan = WindowPlan::build(grid, 2, 2, 7, 2).unwrap(); // k_w=1 → T_w=7
    for window in plan.windows() {
        assert_eq!(window.latent_frames, 7);
        assert_eq!(window.frames, 22);
        // 帧数满足 k 规则 17k+5。
        assert_eq!(window.frames % 17, 5);
        assert_eq!(window.latent_frames % 5, 2);
    }
    // max_t=2 → k_w=0（最小窗 2 latent / 5 像素帧）；多窗不可行（步长须
    // 5 的倍数且 ≥1 → overlap ≡ 2 mod 5 与 overlap < 2 矛盾）。
    assert!(WindowPlan::build(grid, 2, 2, 2, 0).is_err());
    assert!(WindowPlan::build(grid, 2, 2, 2, 2).is_err());
    // max_t < 2 拒绝。
    assert!(WindowPlan::build(grid, 2, 2, 1, 0).is_err());
    assert!(WindowPlan::build(grid, 2, 2, 0, 0).is_err());
}

// ===========================================================================
// 规划：覆盖不变式（小/大几何）
// ===========================================================================

/// 断言规划的三条时间轴覆盖不变式（latent/像素帧/音频均连续无缺口、
/// 首 0 末到终点、帧数 k 规则、音频区间由帧区间导出）。
fn assert_plan_coverage(plan: &WindowPlan) {
    let grid = plan.grid();
    let windows = plan.windows();
    assert!(!windows.is_empty());
    assert_eq!(windows[0].latent_start, 0);
    assert_eq!(windows[0].frame_start, 0);
    assert_eq!(windows[0].audio_start, 0);
    for (i, window) in windows.iter().enumerate() {
        // k 规则可表示。
        assert_eq!(
            window.frames % 17,
            5,
            "窗 {i} 帧数 {} 非 17k+5",
            window.frames
        );
        assert_eq!(
            window.latent_frames % 5,
            2,
            "窗 {i} latent 帧 {} 非 5k+2",
            window.latent_frames
        );
        assert_eq!(
            17 * ((window.frames - 5) / 17) + 5,
            window.frames,
            "窗 {i} 帧数与 latent 帧不同 k"
        );
        // 起点周期对齐（latent ≡ 0 mod 5）。
        assert_eq!(
            window.latent_start % 5,
            0,
            "窗 {i} 起点 {latent:?} 未对齐",
            latent = window.latent_start
        );
        // 像素帧区间由起点导出（S(L0) = 17·(L0/5)，对齐点）。
        assert_eq!(
            window.frame_start,
            17 * (window.latent_start / 5),
            "窗 {i} 像素起点"
        );
        assert_eq!(
            window.frame_end,
            window.frame_start + window.frames,
            "窗 {i} 像素终点"
        );
        // 音频区间由帧区间经 Grid::audio_boundary 两端导出（唯一映射）。
        assert_eq!(
            window.audio_start,
            Grid::audio_boundary(window.frame_start),
            "窗 {i} 音频起点"
        );
        assert_eq!(
            window.audio_end,
            Grid::audio_boundary(window.frame_end),
            "窗 {i} 音频终点"
        );
        if i > 0 {
            let prev = &windows[i - 1];
            // 连续无缺口（三条轴），且严格升序。
            assert!(
                window.latent_start < prev.latent_start + prev.latent_frames,
                "窗 {i} latent 缺口"
            );
            assert!(
                window.latent_start > prev.latent_start,
                "窗 {i} latent 起点未升"
            );
            assert!(window.frame_start < prev.frame_end, "窗 {i} 像素缺口");
            assert!(window.frame_start > prev.frame_start, "窗 {i} 像素起点未升");
            assert!(window.audio_start < prev.audio_end, "窗 {i} 音频缺口");
            assert!(window.audio_start > prev.audio_start, "窗 {i} 音频起点未升");
        }
    }
    let last = &windows[windows.len() - 1];
    assert_eq!(
        last.latent_start + last.latent_frames,
        grid.video_t,
        "latent 未覆盖到终点"
    );
    assert_eq!(last.frame_end, grid.frames, "像素未覆盖到终点");
    assert_eq!(last.audio_end, grid.audio_t, "音频未覆盖到终点");
}

#[test]
fn plan_coverage_gapless_small_and_large_geometries() {
    // 小几何（执行器同网格）：max_t=7（T_w=7）、overlap=2 → 步长 5。
    let grid = small_grid();
    let plan = WindowPlan::build(grid, 2, 2, 7, 2).unwrap();
    assert_plan_coverage(&plan);
    // 固定住窗结构：[0,7)、[5,12)；像素 [0,22)、[17,39)；音频 [0,37)、[28,65)。
    assert_eq!(plan.window_count(), 2);
    assert_eq!(
        (
            plan.window(0).unwrap().latent_start,
            plan.window(0).unwrap().frame_start,
            plan.window(0).unwrap().frame_end,
            plan.window(0).unwrap().audio_start,
            plan.window(0).unwrap().audio_end,
        ),
        (0, 0, 22, 0, 37)
    );
    assert_eq!(
        (
            plan.window(1).unwrap().latent_start,
            plan.window(1).unwrap().frame_start,
            plan.window(1).unwrap().frame_end,
            plan.window(1).unwrap().audio_start,
            plan.window(1).unwrap().audio_end,
        ),
        (5, 17, 39, 28, 65)
    );

    // 大几何（10 分钟级）：1344×768 / 14400 帧。Grid::target 向上对齐
    // k=ceil(14395/17)=847 → F=14404、T_v=4237、T_a=(14404·5+1)/3=24007。
    let grid = Grid::target(1344, 768, 14400).unwrap();
    assert_eq!(
        (grid.frames, grid.video_t, grid.audio_t),
        (14404, 4237, 24007)
    );
    // max_t=122（T_w=122, k=24）、overlap=12 → 步长 110（≡0 mod 5）。
    let plan = WindowPlan::build(grid, 48, 84, 122, 12).unwrap();
    assert_plan_coverage(&plan);
    assert!(
        plan.window_count() > 10,
        "长视频须多窗，实际 {}",
        plan.window_count()
    );
    // 每窗 latent ≤ max_t。
    for window in plan.windows() {
        assert!(window.latent_frames <= 122);
        assert_eq!(window.frames, 17 * ((window.latent_frames - 2) / 5) + 5);
    }
    // 单窗退化（max_t ≥ T_v）：窗 = Grid。
    let plan = WindowPlan::build(grid, 48, 84, grid.video_t, 0).unwrap();
    assert_eq!(plan.window_count(), 1);
    assert_eq!(plan.sub_grid(0).unwrap(), grid);
}

#[test]
fn plan_tail_window_and_overlap_rules() {
    // 尾窗：T_v=27（32×32 / 90 帧）、max_t=12（T_w=12）、overlap=2 → 步长 10。
    // 整窗 [0,12)、[10,22)；T_v-T_w=15 非步长倍数 → 尾窗 [15,27)（Δ=5 ≥ overlap）。
    let grid = Grid::target(32, 32, 90).unwrap();
    assert_eq!((grid.frames, grid.video_t, grid.audio_t), (90, 27, 150));
    let plan = WindowPlan::build(grid, 2, 2, 12, 2).unwrap();
    assert_plan_coverage(&plan);
    let starts: Vec<usize> = plan.windows().iter().map(|w| w.latent_start).collect();
    assert_eq!(starts, vec![0, 10, 15]);
    // 尾窗与前窗重叠 12-5=7 latent 帧（> 名义 2，允许且仍 ≤ T_w/2）。
    let prev = plan.window(1).unwrap();
    let tail = plan.window(2).unwrap();
    assert_eq!(
        prev.latent_start + prev.latent_frames - tail.latent_start,
        7
    );

    // 步长非 5 倍数拒绝（overlap=3 → 步长 9）。
    assert!(WindowPlan::build(grid, 2, 2, 12, 3).is_err());
    // 零重叠多窗拒绝（overlap=0 → 步长 12 非 5 倍数）。
    assert!(WindowPlan::build(grid, 2, 2, 12, 0).is_err());
    // 2·overlap > T_w 拒绝（overlap=7, T_w=12 → 步长 5 合法但 14>12）。
    assert!(WindowPlan::build(grid, 2, 2, 12, 7).is_err());
    // overlap ≥ T_w 拒绝。
    assert!(WindowPlan::build(grid, 2, 2, 12, 12).is_err());
    // 尾窗三窗交叠拒绝：32×32 / 130 帧 → k=ceil(125/17)=8、F=141、T_v=42、
    // T_a=(141·5+1)/3=235。max_t=19（T_w=17）、overlap=7 → 步长 10；整窗
    // [0,17)、[10,27)、[20,37)；尾窗 [25,42) 的 Δ=25-20=5 < overlap=7
    // → 三窗交叠，拒绝。
    let grid = Grid::target(32, 32, 130).unwrap();
    assert_eq!((grid.frames, grid.video_t, grid.audio_t), (141, 42, 235));
    // max_t=19（T_w=17）、overlap=7 → 步长 10；整窗 [0,17)；尾窗 [15,32)
    // Δ=5 < overlap=7 → 三窗交叠，拒绝。
    let error = WindowPlan::build(grid, 2, 2, 19, 7).unwrap_err();
    assert!(error.to_string().contains("尾窗"), "{error}");
}

// ===========================================================================
// 噪声全局索引
// ===========================================================================

/// 逐步 SplitMix64+Box-Muller（execute::SplitMix64 同源序列）生成前 n 个 N(0,1)。
fn sequential_normals(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = v100h3rt::pipeline::execute::SplitMix64::new(seed);
    (0..n).map(|_| rng.next_normal()).collect()
}

#[test]
fn noise_global_index_pins_reference_stream() {
    let seed = 0xC0FFEE_1234_5678;
    let grid = small_grid(); // T_v=12, T_a=65
    let video_shape = [2usize, 12, 2, 2]; // C=2, H/16=2, W/16=2
    let audio_shape = [4usize, 2, 65]; // Ca=4
    let full = sequential_normals(
        seed,
        video_shape.iter().product::<usize>() + audio_shape.iter().product::<usize>(),
    );

    // 单窗规划（窗 = Grid）：noise_window 与 init_latents 逐位一致（全局流定义）。
    let plan = WindowPlan::build(grid, 2, 2, 12, 0).unwrap();
    let noise = noise_window(&plan, 0, seed, (video_shape, audio_shape)).unwrap();
    let (init_video, init_audio) = init_latents(seed, video_shape, audio_shape);
    let video_count = video_shape.iter().product::<usize>();
    assert_eq!(noise.len(), init_video.len() + init_audio.len());
    assert_eq!(
        noise[..video_count],
        init_video[..],
        "单窗视频噪声须与 init_latents 逐位一致"
    );
    assert_eq!(
        noise[video_count..],
        init_audio[..],
        "单窗音频噪声须与 init_latents 逐位一致"
    );
    // 与逐步参考流逐位一致（O(1) 直达式正确性固定住）。
    assert_eq!(
        noise[..],
        full[..],
        "全局流须与逐步 SplitMix64+Box-Muller 逐位一致"
    );
}

#[test]
fn noise_window_overlap_bitwise_equal_across_windows() {
    let seed = 0x5EED_F10;
    let grid = small_grid();
    // 2 窗重叠（overlap=2）：[0,7)、[5,12)。
    let plan = WindowPlan::build(grid, 2, 2, 7, 2).unwrap();
    let c = 2usize;
    let ca = 4usize;
    let noise0 = noise_window(&plan, 0, seed, ([c, 7, 2, 2], [ca, 2, 37])).unwrap();
    // 窗 1 = [5,12)：latent 帧数同样是 T_w=7（全局 7 帧落在局部 [0,7)）。
    let noise1 = noise_window(&plan, 1, seed, ([c, 7, 2, 2], [ca, 2, 37])).unwrap();

    // 重叠视频 latent 帧 [5,7)：窗 0 局部帧 [5,7) == 窗 1 局部帧 [0,2)。
    let spatial = 2 * 2;
    for t in 5..7 {
        for c_local in 0..c {
            let base0 = (c_local * 7 + t) * spatial;
            let base1 = (c_local * 7 + (t - 5)) * spatial;
            for k in 0..spatial {
                assert_eq!(
                    noise0[base0 + k],
                    noise1[base1 + k],
                    "重叠帧 {t} 噪声须逐位一致"
                );
            }
        }
    }
    // 重叠音频样本 [28,37)：窗 0 局部 [28,37) == 窗 1 局部 [0,9)。
    let video0_len = c * 7 * spatial;
    let video1_len = c * 7 * spatial;
    for s in 28..37 {
        for c_local in 0..ca {
            for side in 0..2 {
                let base0 = (c_local * 2 + side) * 37 + s;
                let base1 = (c_local * 2 + side) * 37 + (s - 28);
                // 窗噪声向量 = [视频段; 音频段]，音频局部索引须加视频段偏移。
                assert_eq!(
                    noise0[video0_len + base0],
                    noise1[video1_len + base1],
                    "重叠音频样本 {s} 噪声须逐位一致"
                );
            }
        }
    }
    // 非重叠区不得相等（不同全局位置 → 不同噪声；抽查）。
    assert_ne!(noise0[0], noise1[0]);
}

// ===========================================================================
// 融合权重
// ===========================================================================

/// 覆盖不变式：每个位置 $\sum_w w^{(w)}(g) = 1$（逐位；前窗权重按浮点
/// 补数 $1-w^{(n)}$ 计算，f32 加法回 1.0 可证严格）。
fn assert_weights_sum_one(video: &[Vec<f32>], audio: &[Vec<f32>]) {
    let t_v = video[0].len();
    for g in 0..t_v {
        let sum: f32 = video.iter().map(|row| row[g]).sum();
        assert_eq!(sum, 1.0f32, "视频帧 {g} 权重和须逐位等于 1（实得 {sum}）");
    }
    let t_a = audio[0].len();
    for s in 0..t_a {
        let sum: f32 = audio.iter().map(|row| row[s]).sum();
        assert_eq!(sum, 1.0f32, "音频样本 {s} 权重和须逐位等于 1（实得 {sum}）");
    }
}

#[test]
fn weights_overlap_ramp_pins_values_and_sum_one() {
    // 2 窗 O=2：[0,7)、[5,12)；视频交叠 [5,7)、音频交叠 [28,37)（O=9 样本）。
    let plan = WindowPlan::build(small_grid(), 2, 2, 7, 2).unwrap();
    let (video, audio) = window_weights(&plan, &[]).unwrap();
    assert_eq!(video.len(), 2);
    assert_eq!(video[0].len(), 12);
    assert_eq!(audio[0].len(), 65);
    // 独占区：前窗 [0,5) 权重 1、后窗 0；后窗独占 [7,12) 对称。
    assert!(video[0][0..5].iter().all(|&w| w == 1.0f32));
    assert!(video[1][0..5].iter().all(|&w| w == 0.0f32));
    assert!(video[1][7..12].iter().all(|&w| w == 1.0f32));
    assert!(video[0][7..12].iter().all(|&w| w == 0.0f32));
    // 交叠精确斜坡值：帧 5 后窗权重 0/2=0、帧 6 为 1/2=0.5。
    assert_eq!(video[0][5], 1.0f32);
    assert_eq!(video[1][5], 0.0f32);
    assert_eq!(video[0][6], 0.5f32);
    assert_eq!(video[1][6], 0.5f32);
    // 音频斜坡（O=9）：s=28 后窗 0、s=36 后窗 8/9（f32 除法）。
    assert_eq!(audio[0][28], 1.0f32);
    assert_eq!(audio[1][28], 0.0f32);
    assert_eq!(audio[0][36], 1.0f32 - 8.0f32 / 9.0);
    assert_eq!(audio[1][36], 8.0f32 / 9.0);
    assert!(audio[0][0..28].iter().all(|&w| w == 1.0f32));
    assert!(audio[1][37..65].iter().all(|&w| w == 1.0f32));
    // 覆盖不变式逐位成立（含独占区 1+0、交叠区补数对）。
    assert_weights_sum_one(&video, &audio);

    // 2 窗 O=7（尾窗重叠）：32×32 / 90 帧（T_v=27）、max_t=17 → T_w=17、
    // 步长 10 → 窗 [0,17)、[10,27)；视频交叠 [10,17)（O=7）、
    // 像素 [0,56)/[34,90) → 音频 [0,93)/[57,150)（交叠 O=36 样本）。
    let grid = Grid::target(32, 32, 90).unwrap();
    let plan = WindowPlan::build(grid, 2, 2, 17, 7).unwrap();
    assert_eq!(
        (
            plan.window(0).unwrap().audio_start,
            plan.window(0).unwrap().audio_end,
            plan.window(1).unwrap().audio_start,
            plan.window(1).unwrap().audio_end,
        ),
        (0, 93, 57, 150)
    );
    let (video, audio) = window_weights(&plan, &[]).unwrap();
    assert_eq!(video[0][10], 1.0f32);
    assert_eq!(video[1][10], 0.0f32);
    assert_eq!(video[1][11], 1.0f32 / 7.0);
    assert_eq!(video[1][16], 6.0f32 / 7.0);
    assert_eq!(video[0][16], 1.0f32 - 6.0f32 / 7.0);
    assert!(video[1][17..27].iter().all(|&w| w == 1.0f32));
    assert_eq!(audio[1][57], 0.0f32);
    assert_eq!(audio[0][57], 1.0f32);
    assert_eq!(audio[1][92], 35.0f32 / 36.0);
    assert_eq!(audio[0][92], 1.0f32 - 35.0f32 / 36.0);
    assert_weights_sum_one(&video, &audio);

    // 单窗规划：全部权重恒 1（分窗路径与不分窗逐位一致的前提之一）。
    let plan = WindowPlan::build(small_grid(), 2, 2, 12, 0).unwrap();
    let (video, audio) = window_weights(&plan, &[]).unwrap();
    assert!(video[0].iter().all(|&w| w == 1.0f32));
    assert!(audio[0].iter().all(|&w| w == 1.0f32));
}

#[test]
fn weights_semantic_boundary_rule() {
    let plan = WindowPlan::build(small_grid(), 2, 2, 7, 2).unwrap();
    let boundary = Boundary {
        global_frame: 6,
        kind: BoundaryKind::Semantic,
    };
    let (video, audio) = window_weights(&plan, &[boundary]).unwrap();
    // 边界帧只采用后窗：后窗权重 1、前窗 0（斜坡 0.5/0.5 被覆盖）。
    assert_eq!(video[1][6], 1.0f32);
    assert_eq!(video[0][6], 0.0f32);
    // 非边界交叠帧保持斜坡（帧 5 权重对 (1, 0) 不变）。
    assert_eq!(video[0][5], 1.0f32);
    assert_eq!(video[1][5], 0.0f32);
    // 边界帧对应音频区间 [A(S(6)), A(S(6)+1)) = [A(18), A(19)) = [30, 32)
    // 同规则：后窗 1、前窗 0。
    assert_eq!(audio[1][30], 1.0f32);
    assert_eq!(audio[0][30], 0.0f32);
    assert_eq!(audio[1][31], 1.0f32);
    assert_eq!(audio[0][31], 0.0f32);
    // 区间外的交叠样本保持斜坡（s=29 → 1/9）。
    assert_eq!(audio[1][29], 1.0f32 / 9.0);
    assert_eq!(audio[0][29], 1.0f32 - 1.0f32 / 9.0);
    // 边界样本仍在覆盖范围内，覆盖不变式保持。
    assert_weights_sum_one(&video, &audio);

    // Soft 边界仅记录，不改变权重。
    let soft = Boundary {
        global_frame: 6,
        kind: BoundaryKind::Soft,
    };
    let (video_soft, audio_soft) = window_weights(&plan, &[soft]).unwrap();
    let (video_plain, audio_plain) = window_weights(&plan, &[]).unwrap();
    assert_eq!(video_soft, video_plain);
    assert_eq!(audio_soft, audio_plain);

    // 边界帧越界拒绝（Spec）。
    let out_of_range = Boundary {
        global_frame: 12,
        kind: BoundaryKind::Semantic,
    };
    assert!(window_weights(&plan, &[out_of_range]).is_err());
}

// ===========================================================================
// 融合（assemble）
// ===========================================================================

#[test]
fn assemble_pins_blends_and_determinism() {
    let plan = WindowPlan::build(small_grid(), 2, 2, 7, 2).unwrap();
    let (video_weights, audio_weights) = window_weights(&plan, &[]).unwrap();

    // C=1 / Ca=1：窗 0 视频 7×4=28、窗 1 视频 7×4=28（[5,12) 同样 7 帧）、
    // 全视频 12×4=48；音频 2×37=74 / 2×37=74 / 全 2×65=130。
    let w0_video = fill(9_100, 28);
    let w1_video = fill(9_101, 28);
    let w0_audio = fill(9_102, 74);
    let w1_audio = fill(9_103, 74);
    let windows: &[(&[f32], &[f32])] = &[
        (w0_video.as_slice(), w0_audio.as_slice()),
        (w1_video.as_slice(), w1_audio.as_slice()),
    ];

    let (video, audio) = assemble(&plan, (&video_weights, &audio_weights), windows).unwrap();
    assert_eq!(video.len(), 48);
    assert_eq!(audio.len(), 130);

    // 独占区逐位恒等：帧 [0,5)（含边界帧 5，权重对 (1, 0)）取自窗 0；
    // 帧 [7,12) 取自窗 1。
    for g in 0..5 {
        assert_eq!(&video[g * 4..g * 4 + 4], &w0_video[g * 4..g * 4 + 4]);
    }
    assert_eq!(
        &video[20..24],
        &w0_video[20..24],
        "帧 5 权重 (1, 0) 须逐位取窗 0"
    );
    for g in 7..12 {
        let local = (g - 5) * 4;
        assert_eq!(&video[g * 4..g * 4 + 4], &w1_video[local..local + 4]);
    }
    // 交叠帧 6：按融合式逐元素 0.5·w0 + 0.5·w1（累加顺序：窗 0 后窗 1）。
    for k in 0..4 {
        let mut expected = 0.0f32;
        expected += 0.5 * w0_video[24 + k];
        expected += 0.5 * w1_video[4 + k];
        assert_eq!(video[24 + k], expected, "帧 6 第 {k} 元素融合值");
    }
    // 音频：s=0..28（含 s=28，权重对 (1, 0)）取窗 0；s=37..65 取窗 1。
    for s in 0..28usize {
        assert_eq!(audio[s], w0_audio[s]);
        assert_eq!(audio[65 + s], w0_audio[37 + s]);
    }
    assert_eq!(audio[28], w0_audio[28]);
    assert_eq!(audio[65 + 28], w0_audio[37 + 28]);
    for s in 37..65usize {
        let local = s - 28;
        assert_eq!(audio[s], w1_audio[local]);
        assert_eq!(audio[65 + s], w1_audio[37 + local]);
    }
    // 交叠样本 s=29..36：(1-wn)·w0 + wn·w1，wn=(s-28)/9（f32）。
    for s in 29..36usize {
        let wn = (s - 28) as f32 / 9.0;
        for (out_idx, src1, src0) in
            [(s, local1(s), s), (65 + s, 37 + local1(s), 37 + s)].into_iter()
        {
            let mut expected = 0.0f32;
            expected += (1.0 - wn) * w0_audio[src0];
            expected += wn * w1_audio[src1];
            assert_eq!(audio[out_idx], expected, "音频样本 {s} 融合值");
        }
    }

    // 确定性：两次融合逐位相同。
    let again = assemble(&plan, (&video_weights, &audio_weights), windows).unwrap();
    assert_eq!(video, again.0);
    assert_eq!(audio, again.1);

    // 错误条件：窗数不符（Spec）、窗切片长度错（Shape）。
    let short: &[(&[f32], &[f32])] = &[windows[0]];
    assert!(assemble(&plan, (&video_weights, &audio_weights), short).is_err());
    let bad_shape: &[(&[f32], &[f32])] = &[
        (w0_video.as_slice(), w0_audio.as_slice()),
        (&w1_video[..16], w1_audio.as_slice()),
    ];
    assert!(assemble(&plan, (&video_weights, &audio_weights), bad_shape).is_err());
}

/// 全局音频样本 s → 窗 1 局部样本（窗 1 起点 28）。
fn local1(s: usize) -> usize {
    s - 28
}

/// 从全局音频 latent（行主序 `[C, 2, S]`，f32）切出窗音频切片 `[C, 2, len]`：
/// 窗覆盖全局样本 `[start, start+len)`；侧 0 / 侧 1 各取一段后拼接
///（音频按声道侧优先，窗切片非单一连续子片）。
fn audio_window_slice(
    global: &[f32],
    channels: usize,
    s_total: usize,
    start: usize,
    len: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(channels * 2 * len);
    for c in 0..channels {
        for side in 0..2usize {
            let base = (c * 2 + side) * s_total + start;
            out.extend_from_slice(&global[base..base + len]);
        }
    }
    out
}

// ===========================================================================
// 连续性与声画同步报告
// ===========================================================================

#[test]
fn continuity_report_pins_stats_and_av_sync() {
    let plan = WindowPlan::build(small_grid(), 2, 2, 7, 2).unwrap();

    // 同一完整 latent 按窗切片 → 重叠区两窗逐位相同：rel-L2=0、余弦=1。
    let full_video = fill(9_200, 48);
    let full_audio = fill(9_201, 130);
    // 窗 0 全局帧 [0,7) / 样本 [0,37)；窗 1 全局帧 [5,12) / 样本 [28,65)。
    let v0 = &full_video[0..28];
    let v1 = &full_video[20..48];
    // 音频 [Ca, 2, S] 布局：窗切片 = 侧 0 / 侧 1 各取一段全局样本后拼接
    //（非单一连续子片）。
    let a0 = audio_window_slice(&full_audio, 1, 65, 0, 37);
    let a1 = audio_window_slice(&full_audio, 1, 65, 28, 37);
    let report = continuity_report(&plan, &[(v0, a0.as_slice()), (v1, a1.as_slice())]).unwrap();
    assert_eq!(report.pairs.len(), 1);
    let pair = &report.pairs[0];
    assert_eq!((pair.prev, pair.next), (0, 1));
    assert_eq!(pair.continuity.rel_l2_video, 0.0f64);
    assert_eq!(pair.continuity.cosine_video, 1.0f64);
    assert_eq!(pair.continuity.rel_l2_audio, 0.0f64);
    assert_eq!(pair.continuity.cosine_audio, 1.0f64);
    assert_eq!(pair.continuity.overlap_frames, 2);
    assert_eq!(pair.continuity.overlap_samples, 9);
    // 声画同步：每窗实际样本数 = 规划导出区间长度。
    assert_eq!(report.av_sync.len(), 2);
    assert!(report.av_sync.iter().all(|check| check.ok));
    assert_eq!(report.av_sync[0].expected_audio, (0, 37));
    assert_eq!(report.av_sync[1].expected_audio, (28, 65));
    assert_eq!(report.av_sync[1].actual_audio_samples, 37);

    // 不同数据 → rel-L2 > 0、余弦有界有限。
    let v1_other = fill(9_202, 28);
    let report = continuity_report(
        &plan,
        &[(v0, a0.as_slice()), (v1_other.as_slice(), a1.as_slice())],
    )
    .unwrap();
    let pair = &report.pairs[0];
    assert!(pair.continuity.rel_l2_video > 0.0);
    assert!(pair.continuity.cosine_video.is_finite());
    assert!(pair.continuity.cosine_video.abs() <= 1.0);
    assert!(report.av_sync.iter().all(|check| check.ok));

    // 窗 1 音频截断（60 元素 = 30 样本 ≠ 37）→ av_sync 报告违例（不报错）。
    let a1_truncated = fill(9_203, 60);
    let report =
        continuity_report(&plan, &[(v0, a0.as_slice()), (v1, a1_truncated.as_slice())]).unwrap();
    assert!(!report.av_sync[1].ok);
    assert_eq!(report.av_sync[1].actual_audio_samples, 30);
    assert!(report.av_sync[0].ok);

    // 窗数不符 → Spec。
    let only: &[(&[f32], &[f32])] = &[(v0, a0.as_slice())];
    assert!(continuity_report(&plan, only).is_err());
}

// ===========================================================================
// 执行器接线
// ===========================================================================

/// 不依赖 ffmpeg：规划网格/边界越界在接线处即被拒绝（Spec）。
#[test]
fn windowing_rejects_mismatched_spec() {
    let base = dir("window-spec");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_t2va_request(&base, "req.json", 7);

    // 规划网格（32×32 / 90 帧，T_v=27）≠ 请求网格（24 帧，T_v=12）→ Spec。
    let other_grid = Grid::target(32, 32, 90).unwrap();
    let plan = WindowPlan::build(other_grid, 2, 2, 9, 2).unwrap();
    let executor = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        None,
    );
    let error = executor.with_windowing(plan).err().unwrap();
    assert!(error.to_string().contains("不一致"), "{error}");

    // 边界帧 ≥ T_v → Spec。
    let executor = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        None,
    );
    let error = executor
        .with_boundaries(vec![Boundary {
            global_frame: 12,
            kind: BoundaryKind::Semantic,
        }])
        .err()
        .unwrap();
    assert!(error.to_string().contains("边界帧"), "{error}");
}

/// 单窗可容纳：分窗路径与不分窗路径逐位一致（latent 文件字节 + 报告字段）。
#[test]
fn e2e_windowed_single_window_bitwise_equal_to_plain() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("e2e-window-single");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_t2va_request(&base, "req.json", 2026);
    let latent_plain = base.join("latent-plain.bin");
    let latent_windowed = base.join("latent-windowed.bin");

    let report_plain = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        Some(latent_plain.clone()),
    )
    .run()
    .unwrap();
    // max_t=12 ≥ T_v=12 → 单窗规划（窗 = 整个 Grid）。
    let plan = WindowPlan::build(small_grid(), 2, 2, 12, 0).unwrap();
    let report_windowed = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        Some(latent_windowed.clone()),
    )
    .with_windowing(plan)
    .unwrap()
    .run()
    .unwrap();

    assert_eq!(
        std::fs::read(&latent_plain).unwrap(),
        std::fs::read(&latent_windowed).unwrap(),
        "单窗分窗路径须与不分窗路径 latent 输出逐位一致"
    );
    assert_eq!(report_plain.frames_actual, report_windowed.frames_actual);
    assert_eq!(report_plain.audio_samples, report_windowed.audio_samples);
    assert_eq!(report_plain.token_total, report_windowed.token_total);
    assert_eq!(report_plain.sigma_video, report_windowed.sigma_video);
    assert_eq!(
        report_plain.non_finite_per_step,
        report_windowed.non_finite_per_step
    );
    assert_eq!(report_plain.grid, report_windowed.grid);
    assert_eq!(report_plain.mode, report_windowed.mode);
    assert_eq!(report_plain.family, report_windowed.family);

    // 默认关闭：不分窗报告无逐窗汇总 / 连续性报告。
    assert!(report_plain.window_summaries.is_empty());
    assert!(report_plain.continuity.is_none());

    // 逐窗汇总：单窗 = 整个 Grid（token 总数 = 全网格布局）。
    assert_eq!(report_windowed.window_summaries.len(), 1);
    let summary = &report_windowed.window_summaries[0];
    assert_eq!(
        (
            summary.window,
            summary.latent_frames,
            summary.frames,
            summary.audio_samples,
            summary.steps
        ),
        (0, 12, 39, 65, 2)
    );
    assert_eq!(summary.token_total, report_plain.token_total);
    assert!(summary.non_finite_per_step.iter().all(|&n| n == 0));

    // 连续性报告：无相邻窗对；单窗声画同步 ok。
    let continuity = report_windowed
        .continuity
        .as_ref()
        .expect("分窗运行须产出连续性报告");
    assert!(continuity.pairs.is_empty());
    assert_eq!(continuity.av_sync.len(), 1);
    assert!(continuity.av_sync[0].ok);
    assert_eq!(continuity.av_sync[0].expected_audio, (0, 65));

    assert!(report_windowed.output.is_file());
    assert!(no_temp_residue(&base));
}

/// 重叠 2 窗端到端：逐窗汇总/连续性/声画同步/几何对账。
#[test]
fn e2e_windowed_overlap_two_windows() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("e2e-window-overlap");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_t2va_request(&base, "req.json", 3141);
    let latent = base.join("latent.bin");
    // max_t=7（T_w=7）、overlap=2 → 窗 [0,7)、[5,12)。
    let plan = WindowPlan::build(small_grid(), 2, 2, 7, 2).unwrap();
    let report = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        Some(latent.clone()),
    )
    .with_windowing(plan)
    .unwrap()
    .run()
    .unwrap();

    // 逐窗汇总：2 窗，每窗 token = 文本 + 窗纯目标（1 token/latent 帧）。
    assert_eq!(report.window_summaries.len(), 2);
    let tokenizer = Tokenizer::h3_file(&merges_path()).unwrap();
    let text_tokens = h3_prompt(&tokenizer, LabelSpec::default(), &[], "测试提示词。")
        .unwrap()
        .ids
        .len();
    assert_eq!(
        report.window_summaries[0].token_total,
        text_tokens + 7 + 2 * 37
    );
    // 两窗 latent 帧数同为 T_w=7（窗 1 = 全局 [5,12)），音频区间长度同为 37。
    assert_eq!(
        report.window_summaries[1].token_total,
        text_tokens + 7 + 2 * 37
    );
    assert!(
        report
            .window_summaries
            .iter()
            .all(|s| s.non_finite_per_step.iter().all(|&n| n == 0))
    );

    // 报告级 token 总数沿用全网格规划口径（precheck）。
    let grid = report.grid;
    assert_eq!(
        report.token_total,
        text_tokens + grid.video_tokens + 2 * grid.audio_t
    );

    // 几何与时长对账。
    assert_eq!(report.mode, Mode::T2va);
    assert_eq!(report.frames_actual, grid.frames);
    assert_eq!(
        report.audio_samples,
        grid.audio_t * AudioDecoderConfig::tiny().samples_per_latent()
    );
    assert!(report.non_finite_per_step.iter().all(|&n| n == 0));
    assert!(report.output.is_file());
    assert!(report.latent_output.as_ref().is_some_and(|p| p.is_file()));

    // 连续性：一对相邻窗（视频交叠 2 latent 帧、音频 9 样本）；
    // 逐窗声画同步全 ok。
    let continuity = report.continuity.as_ref().unwrap();
    assert_eq!(continuity.pairs.len(), 1);
    assert_eq!((continuity.pairs[0].prev, continuity.pairs[0].next), (0, 1));
    assert_eq!(continuity.pairs[0].continuity.overlap_frames, 2);
    assert_eq!(continuity.pairs[0].continuity.overlap_samples, 9);
    assert_eq!(
        continuity
            .av_sync
            .iter()
            .map(|check| (check.expected_audio, check.ok))
            .collect::<Vec<_>>(),
        vec![((0, 37), true), ((28, 65), true)]
    );

    assert!(no_temp_residue(&base));
}

/// 语义边界端到端：同 seed 下各窗输出不变，边界帧切换融合后 latent 不同。
#[test]
fn e2e_windowed_semantic_boundary_changes_fusion() {
    if !ffmpeg_available() {
        eprintln!("skip: ffmpeg/ffprobe 缺失");
        return;
    }
    let base = dir("e2e-window-boundary");
    let (dit, _map) = write_dit_model(&base, "dit.safetensors");
    let request_path = write_t2va_request(&base, "req.json", 4242);
    let latent_plain = base.join("latent-noboundary.bin");
    let latent_boundary = base.join("latent-boundary.bin");
    let plan = WindowPlan::build(small_grid(), 2, 2, 7, 2).unwrap();

    let report_plain = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        Some(latent_plain.clone()),
    )
    .with_windowing(plan.clone())
    .unwrap()
    .run()
    .unwrap();
    let report_boundary = new_executor(
        &base,
        &dit,
        &request_path,
        Box::new(MissHooks::default()),
        Some(latent_boundary.clone()),
    )
    .with_windowing(plan)
    .unwrap()
    .with_boundaries(vec![Boundary {
        global_frame: 6,
        kind: BoundaryKind::Semantic,
    }])
    .unwrap()
    .run()
    .unwrap();

    // 同 seed 同网格：各窗采样结果（逐窗汇总）不受边界影响。
    assert_eq!(
        report_plain.window_summaries,
        report_boundary.window_summaries
    );
    // 边界帧 6 由 0.5/0.5 切换为后窗独占 → 融合 latent 必变。
    assert_ne!(
        std::fs::read(&latent_plain).unwrap(),
        std::fs::read(&latent_boundary).unwrap(),
        "语义边界帧须切换融合权重到后窗，改变融合 latent"
    );
}
