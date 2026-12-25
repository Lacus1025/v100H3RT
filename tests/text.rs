//! 文本与视觉（BPE / 展示预处理 / 视觉塔 / MRoPE / Qwen / 权重装载）。
//!
//! 全部真实计算：tokenizer 用仓库内 merges.txt 数据资产；模型对照独立
//! f64 朴素参考（相对 L2 阈值写死在断言中）；TP4 重组等价与因果性
//! 逐位核对；INT4 源报「未接通」；权重走合成 FP16/BF16 safetensors
//! 与 weights::header::Index 行段解码。

mod common;
use common::*;

use std::path::Path;

use v100h3rt::error::{Error, Kind};
use v100h3rt::runtime::ffi::bindings::{OnecatSession, OnecatStream};
use v100h3rt::runtime::memory::DeviceSlice;
use v100h3rt::text::Tag;
use v100h3rt::text::bpe::{
    BPE_VOCAB_SIZE, IMAGE_PAD, LabelSpec, Material, Tokenizer, VISION_END, VISION_START, h3_prompt,
};
use v100h3rt::text::display::{
    DisplayOptions, Frame, OddTail, PATCH_VALUES, VisionGrid, patch_picture, patch_video,
};
use v100h3rt::text::gpu::{
    QwenRankShapes, causal_gqa_sdpa, gelu, layernorm_bias, load_qwen_rank_layer,
    load_qwen_rank_weights, load_vision_weights_f16, merger_concat2x2, mrope_rotate, rms_norm,
    vision_rope2d, vit_sdpa,
};
use v100h3rt::text::mrope;
use v100h3rt::text::qwen::{
    EmbedStore, Qwen, QwenConfig, QwenLayerWeights, QwenWeights, assemble_inputs,
};
use v100h3rt::text::vision::{BlockWeights, MergerWeights, Vision, VisionConfig, VisionWeights};
use v100h3rt::text::weights::{
    WeightSource, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, load_embeddings, load_qwen,
    load_vision,
};
use v100h3rt::weights::header::DType;

fn merges_path() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/text/bpe/merges.txt")
}

fn tokenizer() -> Tokenizer {
    Tokenizer::h3_file(&merges_path()).unwrap()
}

/// 确定性 LCG（测试权重/输入生成，不引入随机依赖）。
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    /// U(−1, 1)。
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    }
    fn mat(&mut self, rows: usize, cols: usize, amp: f32) -> Vec<f32> {
        (0..rows * cols).map(|_| self.next() * amp).collect()
    }
}

/// 相对 L2：||a − b|| / ||b||。
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let diff: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum();
    let norm: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum();
    diff.sqrt() / norm.sqrt()
}

// ============================================================
// BPE
// ============================================================

#[test]
fn bpe_real_vocab_size_and_h3_special_tokens() {
    let tokenizer = tokenizer();
    assert_eq!(tokenizer.vocab_size() as u32, BPE_VOCAB_SIZE);
    // H3 额外标记 151669..151675。
    assert_eq!(tokenizer.token_id("<d>"), Some(151_669));
    assert_eq!(tokenizer.token_id("</d>"), Some(151_670));
    assert_eq!(tokenizer.token_id("<|cutoff|>"), Some(151_671));
    // 附加标记编码：逐字匹配，单个 token。
    assert_eq!(tokenizer.encode("<d>"), vec![151_669]);
    // 视觉起止/图片占位是附加标记（Qwen 附加区 151643 起）：
    // 解码后重新编码必须逐位还原（round-trip）。
    for id in [VISION_START, VISION_END, IMAGE_PAD, 151_643, 151_675] {
        let text = tokenizer.decode(&[id]);
        assert!(!text.is_empty());
        assert_eq!(tokenizer.encode(&text), vec![id]);
    }
    // BPE 合并生效：编码短于字节数，且解码还原。
    let ids = tokenizer.encode("hello world 你好");
    assert!(ids.len() < "hello world 你好".len());
    assert!(ids.iter().all(|&id| id < BPE_VOCAB_SIZE));
    assert_eq!(tokenizer.decode(&ids), "hello world 你好");
}

#[test]
fn bpe_chinese_mixed_roundtrip_and_nfc() {
    let tokenizer = tokenizer();
    for text in [
        "混合中文与 English 文本，含标点！以及 2026 年。",
        "视频参考与音轨标签 <Picture 1>: 之后是提示词。",
        "Tab\t换行\n缩进  空格",
        "数学：x² + y² = z²，√2 ≈ 1.41421356",
    ] {
        let ids = tokenizer.encode(text);
        assert_eq!(tokenizer.decode(&ids), text, "round-trip: {text}");
    }
    // NFC：分解形 é 与合成形编码一致（NFC 归一化后同一 token 序列）。
    let decomposed = "e\u{301}";
    let composed = "\u{e9}";
    assert_eq!(tokenizer.encode(decomposed), tokenizer.encode(composed));
}

#[test]
fn bpe_rejects_wrong_vocab_size() {
    let dir = dir("bpe-wrong-vocab");
    // 截断 merges：词表大小不再是 151643。
    let text = std::fs::read_to_string(merges_path()).unwrap();
    let lines: Vec<&str> = text.lines().take(1000).collect();
    let short = lines.join("\n") + "\n";
    let path = std::path::Path::new(&dir).join("short-merges.txt");
    std::fs::write(&path, short).unwrap();
    let error = Tokenizer::h3_file(&path).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.detail().contains("151643"), "{}", error.detail());
}

// ============================================================
// H3 提示词
// ============================================================

#[test]
fn h3_prompt_pinned_ids_tags_and_positions() {
    let tokenizer = tokenizer();
    let grid = VisionGrid {
        height: 4,
        width: 2,
    }; // 8 patch → 2×1 = 2 token
    let video_grid = VisionGrid {
        height: 4,
        width: 4,
    }; // 16 patch → 2×2 = 4 token
    let materials = vec![
        Material::Picture { grid },
        Material::Picture { grid },
        Material::Video {
            grid: video_grid,
            times: vec![0.25, 1.25],
            audio: false,
        },
        Material::Audio,
    ];
    let prompt = h3_prompt(&tokenizer, LabelSpec::default(), &materials, "Rain.").unwrap();

    // 第一段标签固定值（mmh3 测试同口径，用真实词表核对移植正确性）。
    assert_eq!(
        &prompt.ids[..6],
        &[21_604, 3_826, 220, 16, 26_818, 220],
        "Picture 1 标签应与 mmh3 期望一致"
    );
    let pic1 = tokenizer.encode("<Picture 1>: ");
    assert_eq!(pic1.len(), 6, "标签 token 数");
    // 各标签/时间戳按本词表真实编码比较（数字 2 是字节还是合并 token
    // 取决于词表，不在此固定死）。
    let pic2 = tokenizer.encode("<Picture 2>: ");
    let video_label = tokenizer.encode("<Video 1>: ");
    let t1 = tokenizer.encode("<0.2 seconds>"); // 0.25 → "0.2"（半值偶舍）
    let t2 = tokenizer.encode("<1.2 seconds>"); // 1.25 → "1.2"
    let audio_label = tokenizer.encode("<Audio 1>: ");
    let rain = tokenizer.encode("Rain.");
    let pic_tokens = 2usize; // grid 4×2 → 2 占位
    let vid_tokens = 4usize; // grid 4×4 → 4 占位

    // 逐块排布：标签 + vision_start + 占位 + vision_end。
    let block1 = 6 + 1;
    assert_eq!(prompt.ids[6], VISION_START);
    assert_eq!(
        &prompt.ids[block1..block1 + pic_tokens],
        &[IMAGE_PAD, IMAGE_PAD]
    );
    assert_eq!(prompt.ids[block1 + pic_tokens], VISION_END);
    let label2 = block1 + pic_tokens + 1;
    assert_eq!(&prompt.ids[label2..label2 + pic2.len()], &pic2[..]);
    let block2 = label2 + pic2.len() + 1;
    assert_eq!(
        &prompt.ids[block2..block2 + pic_tokens],
        &[IMAGE_PAD, IMAGE_PAD]
    );
    assert_eq!(prompt.ids[block2 + pic_tokens], VISION_END);
    let video = block2 + pic_tokens + 1;
    assert_eq!(
        &prompt.ids[video..video + video_label.len()],
        &video_label[..]
    );
    let vblock1 = video + video_label.len() + t1.len() + 1;
    assert_eq!(
        &prompt.ids[video + video_label.len()..video + video_label.len() + t1.len()],
        &t1[..],
        "块 1 时间标签在起止标记之前"
    );
    assert_eq!(&prompt.ids[vblock1..vblock1 + vid_tokens], &[IMAGE_PAD; 4]);
    assert_eq!(prompt.ids[vblock1 + vid_tokens], VISION_END);
    let vblock2 = vblock1 + vid_tokens + 1 + t2.len() + 1;
    assert_eq!(
        &prompt.ids[vblock1 + vid_tokens + 1..vblock1 + vid_tokens + 1 + t2.len()],
        &t2[..]
    );
    assert_eq!(&prompt.ids[vblock2..vblock2 + vid_tokens], &[IMAGE_PAD; 4]);
    assert_eq!(prompt.ids[vblock2 + vid_tokens], VISION_END);
    let audio = vblock2 + vid_tokens + 1;
    assert_eq!(
        &prompt.ids[audio..audio + audio_label.len()],
        &audio_label[..]
    );
    assert_eq!(&prompt.ids[audio + audio_label.len()..], &rain[..]);

    // 视觉块起点与块时间戳：2 图 + 2 视频块。
    assert_eq!(prompt.vision_starts, vec![block1, block2, vblock1, vblock2]);
    assert_eq!(prompt.vision_starts[0], 7);
    assert_eq!(prompt.block_times, vec![0.25, 1.25]);

    // 标签序列：普通文本 1、视觉 0、音频标签 2，且不是全文本。
    assert_eq!(prompt.tags.len(), prompt.ids.len());
    assert_eq!(prompt.tags[0], Tag::Text);
    assert_eq!(prompt.tags[6], Tag::Vision);
    assert_eq!(prompt.tags[7], Tag::Vision);
    assert_eq!(prompt.tags[9], Tag::Vision);
    assert_eq!(prompt.tags[audio], Tag::Audio);
    let audio_positions: Vec<usize> = prompt
        .tags
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t == Tag::Audio)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        audio_positions,
        (audio..audio + audio_label.len()).collect::<Vec<_>>()
    );
    // 视觉标签只出现在四个块的起止标记与占位段。
    let vision_positions: Vec<usize> = prompt
        .tags
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t == Tag::Vision)
        .map(|(i, _)| i)
        .collect();
    // 每块 = vision_start + 占位段 + vision_end：占位起点 s、占位 n 个 →
    // 视觉标签占 s-1..s+n+1（含起止标记）。
    let expected_vision: Vec<usize> = [
        (block1, pic_tokens),
        (block2, pic_tokens),
        (vblock1, vid_tokens),
        (vblock2, vid_tokens),
    ]
    .into_iter()
    .flat_map(|(start, n)| (start - 1)..(start + n + 1))
    .collect();
    assert_eq!(vision_positions, expected_vision);

    // 位置：文本连续推进；视觉块起点 [n,n,n]，占位段按行/列展开。
    assert_eq!(prompt.positions[0], [0; 3]);
    assert_eq!(prompt.positions[6], [6; 3], "vision_start 与文本同位");
    assert_eq!(prompt.positions[7], [7; 3], "占位段起点");
    assert_eq!(
        prompt.positions[8],
        [7, 8, 7],
        "占位按行/列展开（高轴先行）"
    );
    assert_eq!(prompt.positions[9], [9; 3], "vision_end 越过块最大坐标");
    // 末尾提示词位置连续。
    let last = prompt.positions.len() - rain.len();
    let first = prompt.positions[last][0];
    for (offset, position) in prompt.positions[last..].iter().enumerate() {
        assert_eq!(*position, [first + offset; 3]);
    }
}

#[test]
fn h3_prompt_audio_track_label_before_video() {
    let tokenizer = tokenizer();
    let grid = VisionGrid {
        height: 2,
        width: 2,
    };
    // 视频带配对音轨：音轨标签在视频标签之前；编号跨素材计数。
    let materials = vec![
        Material::Video {
            grid,
            times: vec![0.25],
            audio: true,
        },
        Material::Audio,
    ];
    let prompt = h3_prompt(&tokenizer, LabelSpec::default(), &materials, "x").unwrap();
    let audio1 = tokenizer.encode("<Audio 1>: ");
    let video1 = tokenizer.encode("<Video 1>: ");
    let audio2 = tokenizer.encode("<Audio 2>: ");
    assert_eq!(
        &prompt.ids[..audio1.len()],
        &audio1[..],
        "音轨标签在视频标签之前"
    );
    assert_eq!(prompt.tags[0], Tag::Audio);
    let after_audio = audio1.len();
    assert_eq!(
        &prompt.ids[after_audio..after_audio + video1.len()],
        &video1[..]
    );
    // 独立音频编号为 2，位于提示词之前。
    let tail: Vec<u32> = audio2
        .iter()
        .chain(tokenizer.encode("x").iter())
        .copied()
        .collect();
    assert_eq!(&prompt.ids[prompt.ids.len() - tail.len()..], &tail[..]);
    assert_eq!(prompt.block_times, vec![0.25]);
}

#[test]
fn paired_tracks_share_numbering_but_not_the_standalone_limit() {
    let tokenizer = tokenizer();
    let grid = VisionGrid {
        height: 2,
        width: 2,
    };
    let mut media = vec![
        Material::Video {
            grid,
            times: vec![0.0],
            audio: true
        };
        3
    ];
    media.extend(vec![Material::Audio; 3]);
    let prompt = h3_prompt(&tokenizer, LabelSpec::default(), &media, "").unwrap();
    assert!(prompt.ids.ends_with(&tokenizer.encode("<Audio 6>: ")));
    media.push(Material::Audio);
    assert!(h3_prompt(&tokenizer, LabelSpec::default(), &media, "").is_err());
}

#[test]
fn h3_prompt_limits_and_errors() {
    let tokenizer = tokenizer();
    let grid = VisionGrid {
        height: 2,
        width: 2,
    };
    // 图超过 9 张 → 明确诊断。
    let materials: Vec<Material> = (0..10).map(|_| Material::Picture { grid }).collect();
    let error = h3_prompt(&tokenizer, LabelSpec::default(), &materials, "x").unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.detail().contains("9"), "{}", error.detail());
    // 视频块数为 0 → 错误。
    let error = h3_prompt(
        &tokenizer,
        LabelSpec::default(),
        &[Material::Video {
            grid,
            times: vec![],
            audio: false,
        }],
        "x",
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
}

// ============================================================
// 展示预处理
// ============================================================

fn frame_of(value: f32) -> Frame<'static> {
    let pixels = vec![value; 32 * 32 * 3];
    Frame {
        width: 32,
        height: 32,
        pixels: Box::leak(pixels.into_boxed_slice()),
    }
}

#[test]
fn display_picture_layout_and_normalization() {
    // 全 0.25 → 归一后全 −0.5。
    let media = patch_picture(&frame_of(0.25)).unwrap();
    assert_eq!(media.blocks, 1);
    assert_eq!(
        media.grid,
        VisionGrid {
            height: 2,
            width: 2
        }
    );
    assert_eq!(media.patches.len(), 4 * PATCH_VALUES);
    assert!(media.patches.iter().all(|&v| (v + 0.5).abs() < 1e-6));
    assert_eq!(media.frame_times, vec![0.0, 0.0]);
    assert_eq!(media.block_times, vec![0.0]);
    // 帧对补全：前一半（帧 0）与后一半（帧 1）逐位相同。
    let half = media.patches.len() / 2;
    assert_eq!(&media.patches[..half], &media.patches[half..]);
    // patch_order 固定值：2×2 组块行主序。
    let coords: Vec<(usize, usize)> = media.meta.iter().map(|m| (m.row, m.col)).collect();
    assert_eq!(coords, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);

    // 单像素图案固定住 (通道, 帧, 行, 列) 值序：
    // 仅像素 (y=0, x=1, c=1) 为 0.75（归一 0.5），其余 0.5（归一 0）。
    let mut pixels = vec![0.5f32; 32 * 32 * 3];
    pixels[(0 * 32 + 1) * 3 + 1] = 0.75;
    let frame = Frame {
        width: 32,
        height: 32,
        pixels: Box::leak(pixels.into_boxed_slice()),
    };
    let media = patch_picture(&frame).unwrap();
    let patch0 = &media.patches[..PATCH_VALUES];
    // 值序：3 通道 × 2 帧 × 16×16，每通道 512 = 2 帧 × 256。
    let c0 = &patch0[..512];
    let c1 = &patch0[512..1024];
    let c2 = &patch0[1024..];
    assert_eq!(c1[0 * 256 + 1], 0.5, "c=1 帧0 (y=0,x=1)");
    assert_eq!(c1[256 + 1], 0.5, "c=1 帧1 同像素（帧对补全）");
    assert!(
        c1.iter()
            .enumerate()
            .all(|(i, &v)| i == 1 || i == 256 + 1 || v == 0.0)
    );
    assert!(c0.iter().all(|&v| v == 0.0), "c=0 全 0");
    assert!(c2.iter().all(|&v| v == 0.0), "c=2 全 0");
}

#[test]
fn display_video_sampling_timestamps_and_odd_tail() {
    // 60 帧 @24fps：采样帧 0,12,24,36,48（5 帧）→ 奇数尾块。
    let frames: Vec<Frame<'static>> = (0..60).map(|i| frame_of((i as f32) * 0.008)).collect();
    let options = DisplayOptions {
        odd_tail: OddTail::DuplicateLast,
    };
    let media = patch_video(&frames, options).unwrap();
    assert_eq!(media.blocks, 3);
    assert_eq!(media.frame_times, vec![0.0, 0.5, 1.0, 1.5, 2.0]);
    assert_eq!(media.block_times, vec![0.25, 1.25, 2.25]);
    assert!(
        media
            .block_times
            .windows(2)
            .all(|w| (w[1] - w[0] - 1.0).abs() < 1e-6),
        "块间隔 1 秒"
    );
    assert_eq!(media.patches.len(), 3 * 4 * PATCH_VALUES);
    // 每块 4 个 patch，时间戳与网格坐标固定值。
    for block in 0..3 {
        let seg = &media.meta[block * 4..(block + 1) * 4];
        assert!(
            seg.iter()
                .all(|m| (m.timestamp - media.block_times[block]).abs() < 1e-6)
        );
        assert_eq!(
            seg.iter().map(|m| (m.row, m.col)).collect::<Vec<_>>(),
            vec![(0, 0), (0, 1), (1, 0), (1, 1)]
        );
    }
    // 数值核对：块 0 帧 0 = 0.0 → −1.0；帧 12 = 0.096 → −0.808。
    // 值序为 (通道, 帧, 16, 16)：每通道 512 = 2 帧 × 256。
    let first = &media.patches[..PATCH_VALUES];
    let expected1 = (0.096 - 0.5) / 0.5;
    for channel in 0..3 {
        let base = channel * (PATCH_VALUES / 3);
        assert!(
            first[base..base + 256]
                .iter()
                .all(|&v| (v + 1.0).abs() < 1e-6),
            "块 0 帧 0 全 −1.0"
        );
        assert!(
            first[base + 256..base + PATCH_VALUES / 3]
                .iter()
                .all(|&v| (v - expected1).abs() < 1e-6),
            "块 0 帧 12 全 −0.808"
        );
    }
    // 尾块两帧相同（复制末帧 48 → 0.384 → −0.232）。
    let last = &media.patches[(3 * 4 - 1) * PATCH_VALUES..];
    let expected_last = (0.384 - 0.5) / 0.5;
    assert!(last.iter().all(|&v| (v - expected_last).abs() < 1e-6));

    // DropLast：5 帧 → 2 块，尾帧丢弃。
    let media = patch_video(
        &frames,
        DisplayOptions {
            odd_tail: OddTail::DropLast,
        },
    )
    .unwrap();
    assert_eq!(media.blocks, 2);
    assert_eq!(media.block_times, vec![0.25, 1.25]);
    assert_eq!(media.patches.len(), 2 * 4 * PATCH_VALUES);
}

#[test]
fn display_rejects_bad_frames() {
    // 空序列。
    assert!(patch_video(&[], DisplayOptions::default()).is_err());
    // 尺寸不是 32 倍数。
    let pixels = vec![0.5f32; 24 * 32 * 3];
    let frame = Frame {
        width: 24,
        height: 32,
        pixels: Box::leak(pixels.into_boxed_slice()),
    };
    let error = patch_picture(&frame).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    // 像素数与尺寸不符。
    let frame = Frame {
        width: 32,
        height: 32,
        pixels: &[0.5; 100],
    };
    assert_eq!(patch_picture(&frame).unwrap_err().kind(), Kind::Shape);
}

// ============================================================
// 视觉塔
// ============================================================

/// tiny 视觉塔配置：3 层、2 头 × 16，语言宽 16。
fn tiny_vision_config() -> VisionConfig {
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

/// tiny 视觉塔权重（LCG，幅值 0.05）。
fn tiny_vision_weights(seed: u64) -> (VisionConfig, VisionWeights) {
    let config = tiny_vision_config();
    let hidden = 32usize;
    let group = 4 * hidden;
    let mut rng = Rng::new(seed);
    let mut block = || BlockWeights {
        norm1: rng.mat(1, hidden, 1.0),
        norm1_bias: rng.mat(1, hidden, 0.1),
        qkv: rng.mat(3 * hidden, hidden, 0.05),
        qkv_bias: rng.mat(1, 3 * hidden, 0.05),
        proj: rng.mat(hidden, hidden, 0.05),
        proj_bias: rng.mat(1, hidden, 0.05),
        norm2: rng.mat(1, hidden, 1.0),
        norm2_bias: rng.mat(1, hidden, 0.1),
        fc1: rng.mat(config.ffn, hidden, 0.05),
        fc1_bias: rng.mat(1, config.ffn, 0.05),
        fc2: rng.mat(hidden, config.ffn, 0.05),
        fc2_bias: rng.mat(1, hidden, 0.05),
    };
    let blocks: Vec<BlockWeights> = (0..config.layers).map(|_| block()).collect();
    let merger = MergerWeights {
        norm_dim: hidden,
        norm: rng.mat(1, hidden, 1.0),
        norm_bias: rng.mat(1, hidden, 0.1),
        fc1: rng.mat(group, group, 0.05),
        fc1_bias: rng.mat(1, group, 0.05),
        fc2: rng.mat(config.out_dim, group, 0.05),
        fc2_bias: rng.mat(1, config.out_dim, 0.05),
    };
    let deepstack = (0..3)
        .map(|_| MergerWeights {
            norm_dim: group,
            norm: rng.mat(1, group, 1.0),
            norm_bias: rng.mat(1, group, 0.1),
            fc1: rng.mat(group, group, 0.05),
            fc1_bias: rng.mat(1, group, 0.05),
            fc2: rng.mat(config.out_dim, group, 0.05),
            fc2_bias: rng.mat(1, config.out_dim, 0.05),
        })
        .collect();
    (
        config,
        VisionWeights {
            patch_proj: rng.mat(hidden, PATCH_VALUES, 0.05),
            patch_bias: rng.mat(1, hidden, 0.05),
            pos_embed: rng.mat(config.pos_grid * config.pos_grid, hidden, 0.05),
            blocks,
            merger,
            deepstack,
        },
    )
}

/// f64 朴素视觉塔参考（独立实现：统计/内积/旋转全 f64）。
fn ref_vision_forward(config: &VisionConfig, weights: &VisionWeights, patches: &[f64]) -> Vec<f64> {
    let hidden = config.hidden;
    let group = 4 * hidden;
    let tokens_grid = 2usize; // 网格 2×2 → 每块 1 token
    let n_patches = 4usize;

    // patch 嵌入 + 位置嵌入（双线性，f64）。
    let grid = config.pos_grid;
    let coord = |n: usize, i: usize| -> f64 {
        if n == 1 {
            return 0.0;
        }
        let end = (grid - 1) as f64;
        let step = end / (n - 1) as f64;
        if i < n / 2 {
            step * i as f64
        } else {
            end - step * (n - 1 - i) as f64
        }
    };
    let mut h = vec![0.0f64; n_patches * hidden];
    for p in 0..n_patches {
        let (row, col) = [(0, 0), (0, 1), (1, 0), (1, 1)][p];
        for o in 0..hidden {
            let mut value = weights.patch_bias[o] as f64;
            for (i, &w) in weights.patch_proj[o * PATCH_VALUES..(o + 1) * PATCH_VALUES]
                .iter()
                .zip(patches[p * PATCH_VALUES..(p + 1) * PATCH_VALUES].iter())
            {
                value += *i as f64 * w;
            }
            h[p * hidden + o] = value;
        }
        // 位置嵌入角点。
        let (rc, cc) = (coord(tokens_grid, row), coord(tokens_grid, col));
        let corner = |c: f64| {
            let f = c as usize;
            (f.min(grid - 1), c - f as f64)
        };
        let (top, down) = corner(rc);
        let (left, across) = corner(cc);
        let bottom = (top + 1).min(grid - 1);
        let right = (left + 1).min(grid - 1);
        let taps = [
            (top * grid + left, (1.0 - down) * (1.0 - across)),
            (top * grid + right, (1.0 - down) * across),
            (bottom * grid + left, down * (1.0 - across)),
            (bottom * grid + right, down * across),
        ];
        for o in 0..hidden {
            h[p * hidden + o] += taps
                .iter()
                .map(|&(e, w)| w * weights.pos_embed[e * hidden + o] as f64)
                .sum::<f64>();
        }
    }

    let n_v = config.head_dim / 4;
    let theta = config.rotary_theta as f64;
    let freqs: Vec<f64> = (0..n_v)
        .map(|j| theta.powf(-(j as f64 / n_v as f64)))
        .collect();

    let ln = |x: &mut [Vec<f64>], w: &[f32], b: &[f32], width: usize| {
        for row in x.iter_mut() {
            let mean = row.iter().sum::<f64>() / width as f64;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / width as f64;
            let inv = 1.0 / (var + config.ln_eps as f64).sqrt();
            for (v, (&ws, &bs)) in row.iter_mut().zip(w.iter().zip(b.iter())) {
                *v = (*v - mean) * inv * ws as f64 + bs as f64;
            }
        }
    };
    let rows_of = |flat: &[f64], width: usize| -> Vec<Vec<f64>> {
        flat.chunks(width).map(|c| c.to_vec()).collect()
    };
    let flatten =
        |rows: &[Vec<f64>]| -> Vec<f64> { rows.iter().flat_map(|r| r.iter().copied()).collect() };

    // Transformer 块。
    let mut h_rows = rows_of(&h, hidden);
    for layer in 0..config.layers {
        let block = &weights.blocks[layer];
        // 注意力。
        let mut n = h_rows.clone();
        ln(&mut n, &block.norm1, &block.norm1_bias, hidden);
        let qkv: Vec<Vec<f64>> = n
            .iter()
            .map(|row| {
                (0..3 * hidden)
                    .map(|o| {
                        row.iter()
                            .zip(&block.qkv[o * hidden..(o + 1) * hidden])
                            .map(|(x, w)| *x * *w as f64)
                            .sum::<f64>()
                            + block.qkv_bias[o] as f64
                    })
                    .collect()
            })
            .collect();
        let (inner, head_dim) = (hidden, config.head_dim);
        let mut q = vec![0.0f64; 4 * inner];
        let mut k = vec![0.0f64; 4 * inner];
        let mut v = vec![0.0f64; 4 * inner];
        for (t, row) in qkv.iter().enumerate() {
            q[t * inner..(t + 1) * inner].copy_from_slice(&row[..inner]);
            k[t * inner..(t + 1) * inner].copy_from_slice(&row[inner..2 * inner]);
            v[t * inner..(t + 1) * inner].copy_from_slice(&row[2 * inner..]);
        }
        // 二维旋转。
        let coords: [(f64, f64); 4] = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)];
        let rotate = |data: &mut [f64]| {
            let half = head_dim / 2;
            for t in 0..4 {
                let (row, col) = coords[t];
                for head in 0..config.heads {
                    let base = t * inner + head * head_dim;
                    for pair in 0..half {
                        let angle: f64 = if pair < n_v {
                            row * freqs[pair]
                        } else {
                            col * freqs[pair - n_v]
                        };
                        let (c, s) = (angle.cos(), angle.sin());
                        let (a, b) = (data[base + pair], data[base + pair + half]);
                        data[base + pair] = a * c - b * s;
                        data[base + pair + half] = a * s + b * c;
                    }
                }
            }
        };
        rotate(&mut q);
        rotate(&mut k);
        // 双向注意力。
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut attended = vec![0.0f64; 4 * inner];
        for head in 0..config.heads {
            for qt in 0..4 {
                let scores: Vec<f64> = (0..4)
                    .map(|kt| {
                        (0..head_dim)
                            .map(|d| {
                                q[qt * inner + head * head_dim + d]
                                    * k[kt * inner + head * head_dim + d]
                            })
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = exps.iter().sum();
                for d in 0..head_dim {
                    attended[qt * inner + head * head_dim + d] = exps
                        .iter()
                        .zip(0..4)
                        .map(|(&e, kt)| e * v[kt * inner + head * head_dim + d])
                        .sum::<f64>()
                        / total;
                }
            }
        }
        let proj: Vec<Vec<f64>> = (0..4)
            .map(|t| {
                (0..hidden)
                    .map(|o| {
                        (0..inner)
                            .map(|i| attended[t * inner + i] * block.proj[o * inner + i] as f64)
                            .sum::<f64>()
                            + block.proj_bias[o] as f64
                    })
                    .collect()
            })
            .collect();
        for t in 0..4 {
            for o in 0..hidden {
                h_rows[t][o] += proj[t][o];
            }
        }
        // FFN。
        let mut n = h_rows.clone();
        ln(&mut n, &block.norm2, &block.norm2_bias, hidden);
        let gelu = |x: f64| {
            let inner = 0.7978845608 * (x + 0.044715 * x.powi(3));
            0.5 * x * (1.0 + inner.tanh())
        };
        for t in 0..4 {
            let up: Vec<f64> = (0..config.ffn)
                .map(|o| {
                    n[t].iter()
                        .zip(&block.fc1[o * hidden..(o + 1) * hidden])
                        .map(|(x, w)| *x * *w as f64)
                        .sum::<f64>()
                        + block.fc1_bias[o] as f64
                })
                .collect();
            let act: Vec<f64> = up.iter().map(|&x| gelu(x)).collect();
            for o in 0..hidden {
                h_rows[t][o] += act
                    .iter()
                    .zip(&block.fc2[o * config.ffn..(o + 1) * config.ffn])
                    .map(|(x, w)| *x * *w as f64)
                    .sum::<f64>()
                    + block.fc2_bias[o] as f64;
            }
        }
    }

    // 主 merger：逐 patch LN → 2×2 拼接 → fc1 → gelu → fc2。
    let mut n = rows_of(&flatten(&h_rows), hidden);
    ln(
        &mut n,
        &weights.merger.norm,
        &weights.merger.norm_bias,
        hidden,
    );
    let concat = flatten(&n);
    let gelu = |x: f64| {
        let inner = 0.7978845608 * (x + 0.044715 * x.powi(3));
        0.5 * x * (1.0 + inner.tanh())
    };
    let up: Vec<f64> = (0..group)
        .map(|o| {
            concat
                .iter()
                .zip(&weights.merger.fc1[o * group..(o + 1) * group])
                .map(|(x, w)| *x * *w as f64)
                .sum::<f64>()
                + weights.merger.fc1_bias[o] as f64
        })
        .collect();
    let act: Vec<f64> = up.iter().map(|&x| gelu(x)).collect();
    let base: Vec<f64> = (0..config.out_dim)
        .map(|o| {
            act.iter()
                .zip(&weights.merger.fc2[o * group..(o + 1) * group])
                .map(|(x, w)| *x * *w as f64)
                .sum::<f64>()
                + weights.merger.fc2_bias[o] as f64
        })
        .collect();
    base
}

#[test]
fn vision_tiny_vs_f64_reference() {
    let (config, weights) = tiny_vision_weights(42);
    let mut rng = Rng::new(7);
    let patches_f32: Vec<f32> = rng.mat(4 * PATCH_VALUES, 1, 1.0);
    let patches_f64: Vec<f64> = patches_f32.iter().map(|&v| v as f64).collect();
    let meta = vec![
        v100h3rt::text::display::PatchMeta {
            timestamp: 0.25,
            row: 0,
            col: 0,
        },
        v100h3rt::text::display::PatchMeta {
            timestamp: 0.25,
            row: 0,
            col: 1,
        },
        v100h3rt::text::display::PatchMeta {
            timestamp: 0.25,
            row: 1,
            col: 0,
        },
        v100h3rt::text::display::PatchMeta {
            timestamp: 0.25,
            row: 1,
            col: 1,
        },
    ];
    let grid = VisionGrid {
        height: 2,
        width: 2,
    };
    let tower = Vision::new(config, weights.clone()).unwrap();
    let features = tower.encode(&patches_f32, &meta, &grid).unwrap();
    assert_eq!(features.tokens, 1);
    assert_eq!(features.base.len(), 16);
    assert_eq!(features.deepstack.len(), 3, "配置了 3 个源层");
    assert_eq!(
        features.token_meta,
        vec![(0.25, 0, 0)],
        "token 元数据：块时间戳 + 块坐标"
    );
    let reference = ref_vision_forward(&config, &weights, &patches_f64);
    let f32_ref: Vec<f32> = reference.iter().map(|&v| v as f32).collect();
    let diff = rel_l2(&features.base, &f32_ref);
    assert!(
        diff <= 2e-6,
        "f32 塔 vs f64 参考 rel-L2 = {diff}（2 层 tiny）"
    );
    // DeepStack 层 0/1 的形状。
    for set in &features.deepstack {
        assert_eq!(set.len(), 16);
    }
}

#[test]
fn vision_shape_mismatches_reported() {
    let (config, weights) = tiny_vision_weights(43);
    // 层数不符。
    let mut weights = weights;
    weights.blocks.pop();
    let error = Vision::new(config, weights).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    // patch 张量与元数据不符。
    let tower = Vision::new(config, tiny_vision_weights(43).1).unwrap();
    let grid = VisionGrid {
        height: 2,
        width: 2,
    };
    let meta = vec![
        v100h3rt::text::display::PatchMeta {
            timestamp: 0.0,
            row: 0,
            col: 0,
        };
        4
    ];
    let error = tower
        .encode(&[0.0; PATCH_VALUES], &meta, &grid)
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    // 网格边长非 2 倍数。
    let patches: Vec<f32> = vec![0.0; 4 * PATCH_VALUES];
    let error = tower
        .encode(
            &patches,
            &meta,
            &VisionGrid {
                height: 3,
                width: 2,
            },
        )
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
}

// ============================================================
// MRoPE
// ============================================================

#[test]
fn mrope_table_matches_manual_and_axes_in_order() {
    let freqs = mrope::inverse_frequencies(3, 1_000_000.0);
    assert_eq!(freqs, vec![1.0, 0.01, 0.0001]);
    // 两 token：坐标 (2, 3, 5) 与 (0, 0, 0)。
    let table = mrope::angles(&[[2.0, 3.0, 5.0], [0.0, 0.0, 0.0]], &freqs);
    assert_eq!(table.len(), 2 * 9);
    // 三轴按 时间 → 高 → 宽 依次，每轴 坐标 × 频率（与实现同一 f32 运算）。
    let expected = [
        2.0,
        2.0 * 0.01,
        2.0 * 0.0001,
        3.0,
        3.0 * 0.01,
        3.0 * 0.0001,
        5.0,
        5.0 * 0.01,
        5.0 * 0.0001,
    ];
    assert_eq!(&table[..9], &expected[..]);
    assert!(table[9..].iter().all(|&v| v == 0.0));
    // 大坐标线性（不钳位）：t = 1000。
    let table = mrope::angles(&[[1000.0, 0.0, 0.0]], &freqs);
    assert_eq!(table[0], 1000.0);
    assert_eq!(table[1], 1000.0 * 0.01);
    assert_eq!(table[2], 1000.0 * 0.0001);
}

#[test]
fn mrope_apply_axis_isolation() {
    let head_dim = 32usize;
    let n = 3usize; // half = 9，前缀 18，尾 14。
    // 仅时间轴第 1 对角度 = π/2：只旋转维度 (1, 10)。
    let mut q = vec![0.0f32; head_dim];
    q[1] = 1.0;
    q[10] = 1.0;
    q[20] = 7.0; // 尾部不变
    q[31] = 9.0; // 尾部不变
    let mut angles = vec![0.0f32; 3 * n];
    angles[1] = std::f32::consts::FRAC_PI_2;
    mrope::apply(&mut q, 1, head_dim, &angles).unwrap();
    assert!((q[1] + 1.0).abs() < 1e-6, "q[1] = cos−sin = −1");
    assert!((q[10] - 1.0).abs() < 1e-6);
    assert!((q[20] - 7.0).abs() < 1e-6, "尾部不变");
    assert!((q[31] - 9.0).abs() < 1e-6);
    // 高轴（第 2 组）第 0 对 = π/2：旋转维度 (3, 12)。
    let mut q = vec![0.0f32; head_dim];
    q[3] = 1.0;
    q[12] = 2.0;
    let mut angles = vec![0.0f32; 3 * n];
    angles[n] = std::f32::consts::FRAC_PI_2;
    mrope::apply(&mut q, 1, head_dim, &angles).unwrap();
    let (c, s) = (
        std::f32::consts::FRAC_PI_2.cos(),
        std::f32::consts::FRAC_PI_2.sin(),
    );
    assert!((q[3] - (1.0 * c - 2.0 * s)).abs() < 1e-6);
    assert!((q[12] - (1.0 * s + 2.0 * c)).abs() < 1e-6);
    // 前缀超过头维 → 错误。
    let mut head = vec![0.0f32; head_dim];
    assert!(mrope::apply(&mut head, 1, head_dim, &vec![0.0f32; 3 * 6]).is_err());
    // 角度长度不被 token 数整除 → 错误。
    let mut three_tokens = vec![0.0f32; 3 * head_dim];
    assert!(mrope::apply(&mut three_tokens, 1, head_dim, &vec![0.0f32; 8]).is_err());
}

// ============================================================
// Qwen
// ============================================================

/// tiny Qwen 配置（2 层、2 Q 头 / 1 KV 头）。
fn tiny_qwen_config() -> QwenConfig {
    QwenConfig {
        vocab: 64,
        layers: 2,
        hidden: 32,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 16,
        ffn: 32,
        rope_freqs: 2, // 前缀 12 ≤ 16
        rope_base: 100.0,
        rms_eps: 1e-6,
    }
}

/// TP4 tiny 配置（4 Q 头 / 4 KV 头，FFN 64 可整除；KV 头每卡 1）。
fn tp4_qwen_config() -> QwenConfig {
    QwenConfig {
        vocab: 64,
        layers: 2,
        hidden: 128,
        q_heads: 4,
        kv_heads: 4,
        head_dim: 32,
        ffn: 64,
        rope_freqs: 3, // 前缀 18 ≤ 32
        rope_base: 100.0,
        rms_eps: 1e-6,
    }
}

fn qwen_weights(config: &QwenConfig, seed: u64) -> QwenWeights {
    let mut rng = Rng::new(seed);
    let hidden = config.hidden;
    let q_inner = config.q_inner();
    let kv_inner = config.kv_inner();
    let ffn = config.ffn;
    QwenWeights {
        layers: (0..config.layers)
            .map(|_| {
                let _ = (hidden, q_inner, kv_inner, ffn);
                QwenLayerWeights {
                    input_ln: rng.mat(1, hidden, 1.0),
                    q_proj: rng.mat(q_inner, hidden, 0.05),
                    k_proj: rng.mat(kv_inner, hidden, 0.05),
                    v_proj: rng.mat(kv_inner, hidden, 0.05),
                    q_norm: rng.mat(1, config.head_dim, 1.0),
                    k_norm: rng.mat(1, config.head_dim, 1.0),
                    o_proj: rng.mat(hidden, q_inner, 0.05),
                    post_ln: rng.mat(1, hidden, 1.0),
                    gate: rng.mat(ffn, hidden, 0.05),
                    up: rng.mat(ffn, hidden, 0.05),
                    down: rng.mat(hidden, ffn, 0.05),
                }
            })
            .collect(),
    }
}

/// 输入与角度（5 token，位置各不相同）。
fn tiny_inputs() -> (Vec<f32>, Vec<f32>) {
    let config = tiny_qwen_config();
    let mut rng = Rng::new(99);
    let embeds = rng.mat(5, config.hidden, 0.5);
    let freqs = mrope::inverse_frequencies(config.rope_freqs, config.rope_base);
    let positions: Vec<[f32; 3]> = (0..5)
        .map(|i| [i as f32 * 2.0, i as f32, i as f32 + 3.0])
        .collect();
    (embeds, mrope::angles(&positions, &freqs))
}

/// f64 朴素 Qwen 参考（独立实现）。
fn ref_qwen_forward(
    config: &QwenConfig,
    weights: &QwenWeights,
    embeds: &[f32],
    angles: &[f32],
) -> Vec<f64> {
    let hidden = config.hidden;
    let q_inner = config.q_inner();
    let kv_inner = config.kv_inner();
    let head_dim = config.head_dim;
    let tokens = embeds.len() / hidden;
    let freqs = config.rope_freqs;
    let half = 3 * freqs;
    let norm = |x: &mut [Vec<f64>], w: &[f32], width: usize| {
        for row in x.iter_mut() {
            let mean = row.iter().map(|v| v * v).sum::<f64>() / width as f64;
            let inv = 1.0 / (mean + config.rms_eps as f64).sqrt();
            for (v, &ws) in row.iter_mut().zip(w) {
                *v = *v * inv * ws as f64;
            }
        }
    };
    // 行主序线性：w 形状 [outputs, row_width]（o_proj/down 行宽不等于
    // hidden，须显式传行宽）。
    let linear =
        |rows: &[Vec<f64>], w: &[f32], outputs: usize, row_width: usize| -> Vec<Vec<f64>> {
            rows.iter()
                .map(|row| {
                    (0..outputs)
                        .map(|o| {
                            row.iter()
                                .zip(&w[o * row_width..(o + 1) * row_width])
                                .map(|(x, ws)| *x * *ws as f64)
                                .sum()
                        })
                        .collect()
                })
                .collect()
        };
    let rope = |x: &mut [Vec<Vec<f64>>], angles: &[f32]| {
        for (t, head_rows) in x.iter_mut().enumerate() {
            for head in head_rows.iter_mut() {
                for pair in 0..half {
                    let angle = angles[t * half + pair] as f64;
                    let (c, s) = (angle.cos(), angle.sin());
                    let (a, b) = (head[pair], head[pair + half]);
                    head[pair] = a * c - b * s;
                    head[pair + half] = a * s + b * c;
                }
            }
        }
    };
    let rows_of = |flat: &[f64], width: usize| -> Vec<Vec<f64>> {
        flat.chunks(width).map(|c| c.to_vec()).collect()
    };
    let flatten =
        |rows: &[Vec<f64>]| -> Vec<f64> { rows.iter().flat_map(|r| r.iter().copied()).collect() };
    let per_head = |flat: &Vec<Vec<f64>>, inner: usize| -> Vec<Vec<Vec<f64>>> {
        flat.iter()
            .map(|row| row.chunks(inner).map(|c| c.to_vec()).collect())
            .collect()
    };

    let mut h: Vec<Vec<f64>> = rows_of(
        &embeds.iter().map(|&v| v as f64).collect::<Vec<f64>>(),
        hidden,
    );
    for w in &weights.layers {
        // 注意力。
        let mut n = h.clone();
        norm(&mut n, &w.input_ln, hidden);
        let q = linear(&n, &w.q_proj, q_inner, hidden);
        let k = linear(&n, &w.k_proj, kv_inner, hidden);
        let v = linear(&n, &w.v_proj, kv_inner, hidden);
        let mut qh = per_head(&q, head_dim);
        let mut kh = per_head(&k, head_dim);
        // 逐头 RMS。
        for (heads, scale) in [(&mut qh, &w.q_norm), (&mut kh, &w.k_norm)] {
            for row in heads.iter_mut().flatten() {
                let mean = row.iter().map(|x| x * x).sum::<f64>() / head_dim as f64;
                let inv = 1.0 / (mean + config.rms_eps as f64).sqrt();
                for (x, &ws) in row.iter_mut().zip(scale.iter()) {
                    *x = *x * inv * ws as f64;
                }
            }
        }
        rope(&mut qh, angles);
        rope(&mut kh, angles);
        // 因果 GQA。
        let group = config.group();
        let vh = per_head(&v, head_dim);
        let scale = 1.0 / (head_dim as f64).sqrt();
        // 注意力输出 [token][q 头][头维]。
        let mut attended = vec![vec![vec![0.0f64; head_dim]; config.q_heads]; tokens];
        for kv in 0..config.kv_heads {
            for local in 0..group {
                let q_head = kv * group + local;
                for qt in 0..tokens {
                    let scores: Vec<f64> = (0..=qt)
                        .map(|kt| {
                            qh[qt][q_head]
                                .iter()
                                .zip(&kh[kt][kv])
                                .map(|(a, b)| a * b)
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                    let total: f64 = exps.iter().sum();
                    for d in 0..head_dim {
                        attended[qt][q_head][d] = exps
                            .iter()
                            .zip(0..=qt)
                            .map(|(&e, kt)| e * vh[kt][kv][d])
                            .sum::<f64>()
                            / total;
                    }
                }
            }
        }
        // 按 token 组装 attended_flat [T, q_inner]（每 token 的各 Q 头拼接）。
        let mut attended_flat = vec![vec![0.0f64; q_inner]; tokens];
        for t in 0..tokens {
            for (qh_, head) in attended[t].iter().enumerate() {
                attended_flat[t][qh_ * head_dim..(qh_ + 1) * head_dim].copy_from_slice(head);
            }
        }
        // o_proj。
        let o = linear(&attended_flat, &w.o_proj, hidden, q_inner);
        for t in 0..tokens {
            for d in 0..hidden {
                h[t][d] += o[t][d];
            }
        }
        // FFN。
        let mut n = h.clone();
        norm(&mut n, &w.post_ln, hidden);
        let gate = linear(&n, &w.gate, config.ffn, hidden);
        let up = linear(&n, &w.up, config.ffn, hidden);
        let act: Vec<Vec<f64>> = gate
            .iter()
            .zip(up.iter())
            .map(|(g, u)| {
                g.iter()
                    .zip(u)
                    .map(|(&a, &b)| {
                        let silu = a / (1.0 + (-a).exp());
                        silu * b
                    })
                    .collect()
            })
            .collect();
        let down = linear(&act, &w.down, hidden, config.ffn);
        for t in 0..tokens {
            for d in 0..hidden {
                h[t][d] += down[t][d];
            }
        }
    }
    flatten(&h)
}

#[test]
fn qwen_tiny_vs_f64_reference() {
    let config = tiny_qwen_config();
    let weights = qwen_weights(&config, 1234);
    let qwen = Qwen::new(config, weights.clone()).unwrap();
    let (embeds, angles) = tiny_inputs();
    let got = qwen.forward(&embeds, &angles).unwrap();
    assert_eq!(got.len(), 5 * config.hidden);
    let reference = ref_qwen_forward(&config, &weights, &embeds, &angles);
    let f32_ref: Vec<f32> = reference.iter().map(|&v| v as f32).collect();
    let diff = rel_l2(&got, &f32_ref);
    assert!(
        diff <= 5e-6,
        "tiny Qwen（2 层）f32 vs f64 参考 rel-L2 = {diff}"
    );
}

#[test]
fn qwen_causality_future_perturbation() {
    let config = tiny_qwen_config();
    let weights = qwen_weights(&config, 5678);
    let qwen = Qwen::new(config, weights).unwrap();
    let (embeds, angles) = tiny_inputs();
    let base = qwen.forward(&embeds, &angles).unwrap();
    // 置乱未来 token（≥3）的嵌入：前 3 行输出必须逐位不变。
    let mut perturbed = embeds.clone();
    let hidden = config.hidden;
    for token in 3..5 {
        for (i, value) in perturbed[token * hidden..(token + 1) * hidden]
            .iter_mut()
            .enumerate()
        {
            *value = *value * -3.0 + 0.123 * (i as f32);
        }
    }
    let later = qwen.forward(&perturbed, &angles).unwrap();
    assert_eq!(
        &base[..3 * hidden],
        &later[..3 * hidden],
        "因果性：前 3 行逐位不变"
    );
    assert_ne!(
        &base[3 * hidden..],
        &later[3 * hidden..],
        "受扰行输出应改变"
    );
}

#[test]
fn qwen_tp4_shard_slices_and_recombine() {
    let config = tp4_qwen_config();
    let weights = qwen_weights(&config, 31415);
    let qwen = Qwen::new(config, weights.clone()).unwrap();

    // 切片覆盖：四卡 q_proj 行段恰好拼回全局一次。
    let mut covered = vec![false; weights.layers[0].q_proj.len()];
    let q_seg = config.q_inner() / 4;
    for rank in 0..4 {
        let shard = qwen.shard_of(rank, 0).unwrap();
        assert_eq!(shard.q_heads, config.q_heads / 4);
        assert_eq!(shard.kv_heads, config.kv_heads / 4);
        let start = rank * q_seg * config.hidden;
        assert_eq!(
            shard.q_proj,
            &weights.layers[0].q_proj[start..start + shard.q_proj.len()],
            "rank {rank} q_proj 行段"
        );
        for was in covered[start..start + shard.q_proj.len()].iter_mut() {
            assert!(!*was, "rank {rank} 与前面 rank 重叠");
            *was = true;
        }
        // 列区间覆盖。
        assert_eq!(shard.o_proj_cols, rank * q_seg..(rank + 1) * q_seg);
        assert_eq!(
            shard.down_cols,
            rank * (config.ffn / 4)..(rank + 1) * (config.ffn / 4)
        );
    }
    assert!(covered.iter().all(|&c| c), "四卡行段恰好覆盖一次");

    // 重组等价：整卡 forward vs 四卡 forward_tp4（每层两次归约，
    // 真实 TP4 顺序）；两者都须贴近独立 f64 参考（三角不等式上界）。
    let mut rng = Rng::new(2718);
    let embeds = rng.mat(6, config.hidden, 0.5);
    let freqs = mrope::inverse_frequencies(config.rope_freqs, config.rope_base);
    let positions: Vec<[f32; 3]> = (0..6)
        .map(|i| [i as f32, i as f32 * 0.5, i as f32 + 2.0])
        .collect();
    let angles = mrope::angles(&positions, &freqs);
    let whole = qwen.forward(&embeds, &angles).unwrap();
    let tp4 = qwen.forward_tp4(&embeds, &angles).unwrap();
    let reference = ref_qwen_forward(&config, &weights, &embeds, &angles);
    let f64_ref: Vec<f32> = reference.iter().map(|&v| v as f32).collect();
    // 阈值依据：两条路径都是 f32 存储 + f64 内积/归约，相对 f64 参考
    // 的差异量级 ~1e-7（f32 舍入）；1e-6 给 ~10× 余量，同时远高于
    // 任何语义错误（结构错配通常 rel-L2 ~1e-2 起）。
    const TOL: f64 = 1e-6;
    let diff_whole = rel_l2(&whole, &f64_ref);
    assert!(
        diff_whole <= TOL,
        "整卡 f32 vs f64 参考 rel-L2 = {diff_whole}"
    );
    let diff_tp4 = rel_l2(&tp4, &f64_ref);
    assert!(
        diff_tp4 <= TOL,
        "TP4 f32 部分增量重组 vs f64 参考 rel-L2 = {diff_tp4}"
    );
    let diff = rel_l2(&tp4, &whole);
    assert!(diff <= TOL, "TP4 重组 vs 整卡 rel-L2 = {diff}");
    // rank 越界 / 层越界 / 残差形状不符。
    assert!(qwen.attention_delta(4, 0, &embeds, &angles).is_err());
    assert!(qwen.ffn_delta(0, config.layers, &embeds).is_err());
    assert!(qwen.shard_of(0, 2).is_err());
    assert!(qwen.ffn_delta(0, 0, &[0.0; 3]).is_err());
}

#[test]
fn qwen_tp4_head_divisibility_error() {
    let config = QwenConfig {
        q_heads: 6,
        ..tp4_qwen_config()
    };
    assert!(config.check_tp4().is_err(), "Q 头 6 不能被 4 整除");
    let config = QwenConfig {
        ffn: 69,
        ..tp4_qwen_config()
    };
    assert!(config.check_tp4().is_err(), "FFN 69 不能被 4 整除");
    // 整卡 forward 不受 TP4 可整除性限制。
    let config = QwenConfig {
        q_heads: 6,
        kv_heads: 2,
        ..tiny_qwen_config()
    };
    assert!(config.check().is_ok());
}

// ============================================================
// 输入组装与词嵌入
// ============================================================

#[test]
fn assemble_inputs_row_segments_and_vision_fill() {
    let config = tiny_qwen_config();
    let mut rng = Rng::new(555);
    let table = rng.mat(config.vocab, config.hidden, 1.0);
    let store = EmbedStore::new(table.clone(), config.vocab, config.hidden).unwrap();
    // ids：3 文本 + 2 占位 + 1 文本。
    let ids = vec![3u32, 7, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, 11];
    let tags = vec![
        Tag::Text,
        Tag::Text,
        Tag::Vision,
        Tag::Vision,
        Tag::Vision,
        Tag::Text,
    ];
    let vision = rng.mat(3, config.hidden, 2.0);
    let embeds = assemble_inputs(&store, &ids, &tags, &vision).unwrap();
    assert_eq!(embeds.len(), 6 * config.hidden);
    // 文本行走词嵌入（行段取用）。
    for (token, id) in [(0, 3u32), (1, 7), (5, 11)] {
        let start = token * config.hidden;
        let row = &table[id as usize * config.hidden..(id as usize + 1) * config.hidden];
        assert_eq!(&embeds[start..start + config.hidden], row);
    }
    // 占位行按顺序取视觉特征。
    for (token, row) in [(2, 0usize), (3, 1), (4, 2)] {
        let start = token * config.hidden;
        assert_eq!(
            &embeds[start..start + config.hidden],
            &vision[row * config.hidden..(row + 1) * config.hidden]
        );
    }
    // 占位个数不符 → Shape。
    let error = assemble_inputs(&store, &ids, &tags, &vision[..config.hidden]).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    // 词嵌入行越界 → Shape。
    let ids = vec![config.vocab as u32];
    let tags = vec![Tag::Text];
    assert_eq!(
        assemble_inputs(&store, &ids, &tags, &[])
            .unwrap_err()
            .kind(),
        Kind::Shape
    );
}

// ============================================================
// 权重装载
// ============================================================

fn qwen_tensor_list(config: &QwenConfig, dtype: DType) -> Vec<Tensor> {
    let hidden = config.hidden;
    let q_inner = config.q_inner();
    let kv_inner = config.kv_inner();
    let ffn = config.ffn;
    let mut tensors: Vec<Tensor> = Vec::new();
    tensors.push((
        "model.embed_tokens.weight".to_owned(),
        dtype,
        vec![config.vocab, hidden],
    ));
    for layer in 0..config.layers {
        let p = format!("model.layers.{layer}");
        let block = [
            ("input_layernorm.weight", vec![hidden]),
            ("self_attn.q_proj.weight", vec![q_inner, hidden]),
            ("self_attn.k_proj.weight", vec![kv_inner, hidden]),
            ("self_attn.v_proj.weight", vec![kv_inner, hidden]),
            ("self_attn.q_norm.weight", vec![config.head_dim]),
            ("self_attn.k_norm.weight", vec![config.head_dim]),
            ("self_attn.o_proj.weight", vec![hidden, q_inner]),
            ("post_attention_layernorm.weight", vec![hidden]),
            ("mlp.gate_proj.weight", vec![ffn, hidden]),
            ("mlp.up_proj.weight", vec![ffn, hidden]),
            ("mlp.down_proj.weight", vec![hidden, ffn]),
        ];
        for (name, shape) in block {
            tensors.push((format!("{p}.{name}"), dtype, shape));
        }
    }
    tensors
}

fn qwen_tensor_values(config: &QwenConfig, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Rng::new(seed);
    let hidden = config.hidden;
    let q_inner = config.q_inner();
    let kv_inner = config.kv_inner();
    let ffn = config.ffn;
    let mut values = vec![rng.mat(config.vocab, hidden, 1.0)];
    for _layer in 0..config.layers {
        values.push(rng.mat(1, hidden, 1.0));
        values.push(rng.mat(q_inner, hidden, 0.05));
        values.push(rng.mat(kv_inner, hidden, 0.05));
        values.push(rng.mat(kv_inner, hidden, 0.05));
        values.push(rng.mat(1, config.head_dim, 1.0));
        values.push(rng.mat(1, config.head_dim, 1.0));
        values.push(rng.mat(hidden, q_inner, 0.05));
        values.push(rng.mat(1, hidden, 1.0));
        values.push(rng.mat(ffn, hidden, 0.05));
        values.push(rng.mat(ffn, hidden, 0.05));
        values.push(rng.mat(hidden, ffn, 0.05));
    }
    values
}

fn quantize_bytes(values: &[Vec<f32>], dtype: DType) -> Vec<u8> {
    let mut out = Vec::new();
    for value in values {
        for &v in value {
            let bits = match dtype {
                DType::BF16 => f32_to_bf16(v),
                DType::F16 => f32_to_f16(v),
                _ => unreachable!(),
            };
            out.extend_from_slice(&bits.to_le_bytes());
        }
    }
    out
}

fn write_weight_file(
    dir: &Path,
    file: &str,
    tensors: &[Tensor],
    values: &[Vec<f32>],
    dtype: DType,
) -> std::path::PathBuf {
    let (header, data_length) = emit_header(tensors);
    let data = quantize_bytes(values, dtype);
    assert_eq!(data.len(), data_length, "数据区长度应与头部登记一致");
    write_long(dir, file, &header, &data)
}

#[test]
fn weights_load_synthetic_bf16_and_fp16() {
    let config = tiny_qwen_config();
    let dir = dir("qwen-weights");
    let values = qwen_tensor_values(&config, 777);
    let bf16_path = write_weight_file(
        &dir,
        "qwen-bf16.safetensors",
        &qwen_tensor_list(&config, DType::BF16),
        &values,
        DType::BF16,
    );
    let f16_path = write_weight_file(
        &dir,
        "qwen-f16.safetensors",
        &qwen_tensor_list(&config, DType::F16),
        &values,
        DType::F16,
    );

    for (path, source, dtype) in [
        (
            bf16_path.clone(),
            WeightSource::Bf16(bf16_path.clone()),
            DType::BF16,
        ),
        (
            f16_path.clone(),
            WeightSource::Fp16(f16_path.clone()),
            DType::F16,
        ),
    ] {
        let decode = |v: f32| match dtype {
            DType::BF16 => bf16_to_f32(f32_to_bf16(v)),
            _ => f16_to_f32(f32_to_f16(v)),
        };
        let weights = load_qwen(&path, source.clone(), &config).unwrap();
        assert_eq!(weights.layers.len(), config.layers);
        // 数值固定值：装载值 = 源精度量化后的原值（逐元素）。
        let q_proj = &weights.layers[0].q_proj;
        let original = &values[2]; // embed + input_ln 之后的第 3 个张量 = 层 0 q_proj
        for (i, (got, want)) in q_proj.iter().zip(original).enumerate() {
            assert_eq!(*got, decode(*want), "q_proj[{i}] 应等于量化往返值");
        }
        // 词嵌入行段取用。
        let store = load_embeddings(&path, source, config.vocab, config.hidden).unwrap();
        assert_eq!(store.vocab(), config.vocab);
        let ids: [u32; 3] = [0, 1, config.vocab as u32 - 1];
        let rows = store.rows(&ids).unwrap();
        let embed = &values[0];
        for (t, &id) in ids.iter().enumerate() {
            for d in 0..config.hidden {
                assert_eq!(
                    rows[t * config.hidden + d],
                    decode(embed[id as usize * config.hidden + d]),
                    "embed 行 {id} 列 {d}"
                );
            }
        }
    }
    // id 越界。
    let store = load_embeddings(
        &bf16_path,
        WeightSource::Bf16(bf16_path.clone()),
        config.vocab,
        config.hidden,
    )
    .unwrap();
    assert_eq!(
        store.rows(&[config.vocab as u32]).unwrap_err().kind(),
        Kind::Shape
    );
}

#[test]
fn weights_load_reports_missing_key_and_bad_shape() {
    let config = tiny_qwen_config();
    let dir = dir("qwen-weights-bad");
    let tensors = qwen_tensor_list(&config, DType::BF16);
    let values = qwen_tensor_values(&config, 778);
    let o_proj = "model.layers.0.self_attn.o_proj.weight";
    let value_of = |name: &str| -> &Vec<f32> {
        &values[tensors.iter().position(|(n, _, _)| n == name).unwrap()]
    };
    // 缺键：删除层 0 的 o_proj。
    let mut missing = tensors.clone();
    missing.retain(|(name, _, _)| name != o_proj);
    let missing_values: Vec<Vec<f32>> = missing
        .iter()
        .map(|(name, _, _)| value_of(name).clone())
        .collect();
    let path = write_weight_file(
        &dir,
        "missing.safetensors",
        &missing,
        &missing_values,
        DType::BF16,
    );
    let error = load_qwen(&path, WeightSource::Bf16(path.clone()), &config).unwrap_err();
    assert_eq!(error.kind(), Kind::MissingKey);
    assert_eq!(error.key(), Some(o_proj));

    // 形状不符：o_proj 换成 [hidden, hidden + 1]（tiny 配置下 hidden == q_inner，
    // 须换元素数不同的形状才能真正触发）。
    let mut bad = qwen_tensor_list(&config, DType::BF16);
    for (name, _, shape) in bad.iter_mut() {
        if name == "model.layers.0.self_attn.o_proj.weight" {
            *shape = vec![config.hidden, config.hidden + 1];
        }
    }
    let mut bad_values = values.clone();
    bad_values[bad.iter().position(|(n, _, _)| n == o_proj).unwrap()] =
        Rng::new(779_001).mat(config.hidden, config.hidden + 1, 0.05);
    let path = write_weight_file(
        &dir,
        "bad-shape.safetensors",
        &bad,
        &bad_values,
        DType::BF16,
    );
    let error = load_qwen(&path, WeightSource::Bf16(path.clone()), &config).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
}

#[test]
fn weights_int4_convrot_is_unwired() {
    let config = tiny_qwen_config();
    let dir = dir("qwen-int4");
    let tensors = qwen_tensor_list(&config, DType::BF16);
    let values = qwen_tensor_values(&config, 779);
    let path = write_weight_file(&dir, "int4.safetensors", &tensors, &values, DType::BF16);
    let source = WeightSource::Int4ConvRot(path.clone());
    let expect_unwired = |error: &Error| {
        assert_eq!(error.kind(), Kind::Other, "{error}");
        assert!(error.detail().contains("未接通"), "{}", error.detail());
        assert_eq!(error.path(), Some(path.display().to_string().as_str()));
    };
    expect_unwired(&load_qwen(&path, source.clone(), &config).unwrap_err());
    expect_unwired(
        &load_embeddings(&path, source.clone(), config.vocab, config.hidden).unwrap_err(),
    );
    expect_unwired(&load_vision(&path, source.clone(), &tiny_vision_config()).unwrap_err());
}

#[test]
fn weights_load_vision_synthetic() {
    let config = tiny_vision_config();
    let dir = dir("vision-weights");
    let hidden = 32usize;
    let group = 4 * hidden;
    let mut tensors: Vec<Tensor> = vec![
        (
            "visual.patch_embed.proj.weight".to_owned(),
            DType::BF16,
            vec![hidden, PATCH_VALUES],
        ),
        (
            "visual.patch_embed.proj.bias".to_owned(),
            DType::BF16,
            vec![hidden],
        ),
        (
            "visual.pos_embed.weight".to_owned(),
            DType::BF16,
            vec![config.pos_grid * config.pos_grid, hidden],
        ),
    ];
    let mut values: Vec<Vec<f32>> = vec![
        Rng::new(101).mat(hidden, PATCH_VALUES, 0.05),
        Rng::new(102).mat(1, hidden, 0.05),
        Rng::new(103).mat(config.pos_grid * config.pos_grid, hidden, 0.05),
    ];
    for layer in 0..config.layers {
        let p = format!("visual.blocks.{layer}");
        let block = [
            ("norm1.weight", vec![hidden]),
            ("norm1.bias", vec![hidden]),
            ("attn.qkv.weight", vec![3 * hidden, hidden]),
            ("attn.qkv.bias", vec![3 * hidden]),
            ("attn.proj.weight", vec![hidden, hidden]),
            ("attn.proj.bias", vec![hidden]),
            ("norm2.weight", vec![hidden]),
            ("norm2.bias", vec![hidden]),
            ("mlp.linear_fc1.weight", vec![config.ffn, hidden]),
            ("mlp.linear_fc1.bias", vec![config.ffn]),
            ("mlp.linear_fc2.weight", vec![hidden, config.ffn]),
            ("mlp.linear_fc2.bias", vec![hidden]),
        ];
        for (name, shape) in block {
            tensors.push((format!("{p}.{name}"), DType::BF16, shape.clone()));
            let n: usize = shape.iter().product();
            values.push(Rng::new((200 + layer * 12 + tensors.len()) as u64).mat(1, n, 0.05));
        }
    }
    let mut merger = |prefix: &str, norm_dim: usize| {
        for (name, shape) in [
            ("norm.weight", vec![norm_dim]),
            ("norm.bias", vec![norm_dim]),
            ("linear_fc1.weight", vec![group, group]),
            ("linear_fc1.bias", vec![group]),
            ("linear_fc2.weight", vec![config.out_dim, group]),
            ("linear_fc2.bias", vec![config.out_dim]),
        ] {
            tensors.push((format!("{prefix}.{name}"), DType::BF16, shape.clone()));
            let n: usize = shape.iter().product();
            values.push(Rng::new((300 + tensors.len()) as u64).mat(1, n, 0.05));
        }
    };
    merger("visual.merger", hidden);
    for level in 0..3 {
        merger(&format!("visual.deepstack_merger_list.{level}"), group);
    }
    let path = write_weight_file(&dir, "vision.safetensors", &tensors, &values, DType::BF16);
    let weights = load_vision(&path, WeightSource::Bf16(path.clone()), &config).unwrap();
    assert_eq!(weights.blocks.len(), config.layers);
    assert_eq!(weights.deepstack.len(), 3);
    // 装载后可构造视觉塔并编码（形状自洽）。
    let tower = Vision::new(config, weights).unwrap();
    let meta = vec![
        v100h3rt::text::display::PatchMeta {
            timestamp: 0.0,
            row: 0,
            col: 0,
        };
        4
    ];
    let features = tower
        .encode(
            &vec![0.5; 4 * PATCH_VALUES],
            &meta,
            &VisionGrid {
                height: 2,
                width: 2,
            },
        )
        .unwrap();
    assert_eq!(features.tokens, 1);
}

// ---------------------------------------------------------------------------
// TP4 每卡权重装载（主机侧解码）与 H3 内核参数校验（默认构建）。
// 设备执行入口仅在 sm70 特性下存在；默认构建只做参数校验并返回
// 「无 GPU 后端」（禁止 CPU 回退）。
// ---------------------------------------------------------------------------

/// 独立 RNE f64 → FP16 参考（与装载器 f32 实现独立，tests/quant.rs 同式）。
fn ref_f16_bits(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = (((bits >> 63) & 1) as u16) << 15;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mut m = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return if m != 0 {
            sign | 0x7C00 | 0x0200
        } else {
            sign | 0x7C00
        };
    }
    if exp == 0 && m == 0 {
        return sign;
    }
    // 规范化为 1.m × 2^e（f64 次正规左移出隐含 1）。
    let mut e = exp - 1023;
    if exp == 0 {
        while m & 0x0010_0000_0000_0000 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x000F_FFFF_FFFF_FFFF;
    }
    if e < -35 {
        return sign; // 小于最小次正规的一半，恒舍入为 ±0
    }
    let target_exp = e + 15;
    if target_exp <= 0 {
        // 目标次正规：r = round((2^52 + m) × 2^(e−28))，r 为最小次正整倍数。
        let num = (1u64 << 52) + m;
        let shift = (28 - e) as u32;
        let half = 1u64 << (shift - 1);
        let mut r = num >> shift;
        let rem = num & ((1u64 << shift) - 1);
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        if r > 1023 {
            return sign | (1u16 << 10); // 舍入进位到最小正规 2^-14
        }
        return sign | (r as u16);
    }
    // 目标正规：10 位显式尾数，低 42 位参与 RNE。
    let keep = (m >> 42) as u16;
    let rest = m & 0x0000_03FF_FFFF_FFFF;
    let half = 1u64 << 41;
    let mut sig = keep;
    if rest > half || (rest == half && (sig & 1) == 1) {
        sig += 1;
        if sig == 0x400 {
            let target_exp = target_exp + 1;
            if target_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((target_exp as u16) << 10);
        }
    }
    sign | ((target_exp as u16) << 10) | sig
}

/// 原始 f32 → BF16（RNE，独立位运算）→ FP16（RNE，f64 路径）位模式。
/// 装载器解码的是「存储后的 BF16 值」，参考须先做同样的 BF16 量化往返。
fn ref_f16(v: &[f32]) -> Vec<u16> {
    v.iter()
        .map(|&x| {
            let bits = x.to_bits();
            let low = bits & 0xFFFF;
            let mut high = bits >> 16;
            if low > 0x8000 || (low == 0x8000 && high & 1 == 1) {
                high += 1;
            }
            ref_f16_bits(f32::from_bits((high as u32) << 16) as f64)
        })
        .collect()
}

#[test]
fn load_qwen_rank_layer_tp4_all_ranks() {
    let config = tp4_qwen_config();
    let dir = dir("qwen-rank-weights");
    let values = qwen_tensor_values(&config, 791);
    let path = write_weight_file(
        &dir,
        "rank-bf16.safetensors",
        &qwen_tensor_list(&config, DType::BF16),
        &values,
        DType::BF16,
    );
    let shapes = QwenRankShapes::from_config(&config).unwrap();
    let hidden = config.hidden;
    let q_inner = config.q_inner();
    let ffn = config.ffn;
    // values 布局：0 = embed；每层 11 张量顺序固定。
    const LN: usize = 0;
    const Q: usize = 1;
    const K: usize = 2;
    const V: usize = 3;
    const QN: usize = 4;
    const KN: usize = 5;
    const O: usize = 6;
    const POST: usize = 7;
    const GATE: usize = 8;
    const UP: usize = 9;
    const DOWN: usize = 10;
    for rank in 0..4 {
        let layer = load_qwen_rank_layer(&path, WeightSource::Bf16(path.clone()), &config, 1, rank)
            .unwrap();
        assert_eq!(layer.rank, rank);
        assert_eq!(layer.layer, 1);
        let t = |idx: usize| &values[1 + 11 + idx]; // 层 1
        assert_eq!(layer.input_ln, ref_f16(t(LN)));
        assert_eq!(layer.post_ln, ref_f16(t(POST)));
        assert_eq!(layer.q_norm, ref_f16(t(QN)));
        assert_eq!(layer.k_norm, ref_f16(t(KN)));
        // 行段：q/k/v/gate/up 各取 [rank·seg, (rank+1)·seg)。
        let row_seg = |src: &Vec<f32>, seg: usize| -> Vec<u16> {
            let all = ref_f16(src);
            all[rank * seg * hidden..(rank + 1) * seg * hidden].to_vec()
        };
        assert_eq!(layer.q_proj, row_seg(t(Q), shapes.q_seg));
        assert_eq!(layer.k_proj, row_seg(t(K), shapes.kv_seg));
        assert_eq!(layer.v_proj, row_seg(t(V), shapes.kv_seg));
        assert_eq!(layer.gate, row_seg(t(GATE), shapes.ffn_seg));
        assert_eq!(layer.up, row_seg(t(UP), shapes.ffn_seg));
        // 列段重排为连续 [hidden, seg]。
        let col_seg = |src: &Vec<f32>, cols: usize, seg: usize| -> Vec<u16> {
            let all = ref_f16(src);
            let rows = src.len() / cols;
            let mut out = Vec::with_capacity(rows * seg);
            for row in 0..rows {
                out.extend_from_slice(&all[row * cols + rank * seg..row * cols + (rank + 1) * seg]);
            }
            out
        };
        assert_eq!(layer.o_proj, col_seg(t(O), q_inner, q_inner / 4));
        assert_eq!(layer.down, col_seg(t(DOWN), ffn, ffn / 4));
        // 形状自洽（与 QwenShard 同形）。
        assert_eq!(layer.q_proj.len(), shapes.q_seg * hidden);
        assert_eq!(layer.k_proj.len(), shapes.kv_seg * hidden);
        assert_eq!(layer.o_proj.len(), hidden * (q_inner / 4));
        assert_eq!(layer.down.len(), hidden * (ffn / 4));
        assert_eq!(layer.input_ln.len(), hidden);
    }
    // 连续层区间装载 = 逐层装载（逐位）。
    let all = load_qwen_rank_weights(
        &path,
        WeightSource::Bf16(path.clone()),
        &config,
        0,
        0..config.layers,
    )
    .unwrap();
    assert_eq!(all.rank, 0);
    assert_eq!(all.layers.len(), config.layers);
    for layer in 0..config.layers {
        let one = load_qwen_rank_layer(&path, WeightSource::Bf16(path.clone()), &config, layer, 0)
            .unwrap();
        assert_eq!(all.layers[layer].q_proj, one.q_proj);
        assert_eq!(all.layers[layer].down, one.down);
        assert_eq!(all.layers[layer].input_ln, one.input_ln);
        assert_eq!(all.layers[layer].gate, one.gate);
    }
}

#[test]
fn load_qwen_rank_layer_int4_missing_description_rejected() {
    let config = tp4_qwen_config();
    let dir = dir("qwen-rank-int4");
    let values = qwen_tensor_values(&config, 792);
    let path = write_weight_file(
        &dir,
        "int4-bf16.safetensors",
        &qwen_tensor_list(&config, DType::BF16),
        &values,
        DType::BF16,
    );
    // BF16 伪装为 INT4 源不能通过伴随键检查。
    let error = load_qwen_rank_layer(
        &path,
        WeightSource::Int4ConvRot(path.clone()),
        &config,
        0,
        0,
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::MissingKey, "{}", error.detail());
    assert_eq!(
        error.key(),
        Some("model.layers.0.self_attn.q_proj.comfy_quant")
    );
    assert_eq!(error.path(), Some(path.display().to_string().as_str()));
    // 边界校验先于 INT4 拒绝：rank/层越界仍报 Spec。
    let err =
        load_qwen_rank_layer(&path, WeightSource::Bf16(path.clone()), &config, 0, 4).unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert_eq!(err.rank(), Some(4));
    let err =
        load_qwen_rank_layer(&path, WeightSource::Bf16(path.clone()), &config, 2, 0).unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert_eq!(err.layer(), Some(2));
}

/// GPU 视觉装载器的合成文件（形状按 `load_vision_weights_f16` 登记：
/// DeepStack norm_dim = 4×hidden，fc1 = [4h, 4h]，以 11 号权重头为准）。
fn vision_gpu_tensor_set(config: &VisionConfig, seed: u64) -> (Vec<Tensor>, Vec<Vec<f32>>) {
    let hidden = config.hidden;
    let inner = config.heads * config.head_dim;
    let h4 = 4 * hidden;
    let mut tensors: Vec<Tensor> = [
        ("visual.patch_embed.proj.weight", vec![hidden, PATCH_VALUES]),
        ("visual.patch_embed.proj.bias", vec![hidden]),
        (
            "visual.pos_embed.weight",
            vec![config.pos_grid * config.pos_grid, hidden],
        ),
    ]
    .into_iter()
    .map(|(n, s)| (n.to_owned(), DType::BF16, s))
    .collect();
    let mut values: Vec<Vec<f32>> = vec![
        Rng::new(seed).mat(hidden, PATCH_VALUES, 0.05),
        Rng::new(seed + 1).mat(1, hidden, 0.05),
        Rng::new(seed + 2).mat(config.pos_grid * config.pos_grid, hidden, 0.05),
    ];
    for layer in 0..config.layers {
        let p = format!("visual.blocks.{layer}");
        for (name, shape) in [
            ("norm1.weight", vec![hidden]),
            ("norm1.bias", vec![hidden]),
            ("attn.qkv.weight", vec![3 * inner, hidden]),
            ("attn.qkv.bias", vec![3 * inner]),
            ("attn.proj.weight", vec![hidden, inner]),
            ("attn.proj.bias", vec![hidden]),
            ("norm2.weight", vec![hidden]),
            ("norm2.bias", vec![hidden]),
            ("mlp.linear_fc1.weight", vec![config.ffn, hidden]),
            ("mlp.linear_fc1.bias", vec![config.ffn]),
            ("mlp.linear_fc2.weight", vec![hidden, config.ffn]),
            ("mlp.linear_fc2.bias", vec![hidden]),
        ] {
            tensors.push((format!("{p}.{name}"), DType::BF16, shape.clone()));
            let n: usize = shape.iter().product();
            values.push(
                Rng::new(seed + 100 + layer as u64 * 12 + tensors.len() as u64).mat(1, n, 0.05),
            );
        }
    }
    let mut push_merger = |prefix: &str, norm_dim: usize, fc1: Vec<usize>| {
        for (name, shape) in [
            ("norm.weight", vec![norm_dim]),
            ("norm.bias", vec![norm_dim]),
            ("linear_fc1.weight", fc1.clone()),
            ("linear_fc1.bias", vec![h4]),
            ("linear_fc2.weight", vec![config.out_dim, h4]),
            ("linear_fc2.bias", vec![config.out_dim]),
        ] {
            tensors.push((format!("{prefix}.{name}"), DType::BF16, shape.clone()));
            let n: usize = shape.iter().product();
            values.push(Rng::new(seed + 500 + tensors.len() as u64).mat(1, n, 0.05));
        }
    };
    push_merger("visual.merger", hidden, vec![h4, h4]);
    for level in 0..3 {
        push_merger(
            &format!("visual.deepstack_merger_list.{level}"),
            h4,
            vec![h4, h4],
        );
    }
    (tensors, values)
}

#[test]
fn load_vision_weights_f16_synthetic() {
    let config = tiny_vision_config();
    let dir = dir("vision-gpu-weights");
    let (tensors, values) = vision_gpu_tensor_set(&config, 4242);
    let path = write_weight_file(
        &dir,
        "vision-bf16.safetensors",
        &tensors,
        &values,
        DType::BF16,
    );
    let weights =
        load_vision_weights_f16(&path, WeightSource::Bf16(path.clone()), &config).unwrap();
    let hidden = config.hidden;
    let inner = config.heads * config.head_dim;
    assert_eq!(weights.patch_proj, ref_f16(&values[0]));
    assert_eq!(weights.patch_bias, ref_f16(&values[1]));
    assert_eq!(weights.pos_embed, ref_f16(&values[2]));
    let vi = |layer: usize, idx: usize| &values[3 + layer * 12 + idx];
    for layer in 0..config.layers {
        let block = &weights.blocks[layer];
        assert_eq!(block.norm1, ref_f16(vi(layer, 0)));
        assert_eq!(block.norm1_bias, ref_f16(vi(layer, 1)));
        // qkv 权重按 inner 行段拆 q/k/v；bias 同段。
        let qkv = ref_f16(vi(layer, 2));
        assert_eq!(&block.q, &qkv[..inner * hidden]);
        assert_eq!(&block.k, &qkv[inner * hidden..2 * inner * hidden]);
        assert_eq!(&block.v, &qkv[2 * inner * hidden..]);
        let qkv_bias = ref_f16(vi(layer, 3));
        assert_eq!(&block.q_bias, &qkv_bias[..inner]);
        assert_eq!(&block.k_bias, &qkv_bias[inner..2 * inner]);
        assert_eq!(&block.v_bias, &qkv_bias[2 * inner..]);
        assert_eq!(block.proj, ref_f16(vi(layer, 4)));
        assert_eq!(block.proj_bias, ref_f16(vi(layer, 5)));
        assert_eq!(block.norm2, ref_f16(vi(layer, 6)));
        assert_eq!(block.norm2_bias, ref_f16(vi(layer, 7)));
        assert_eq!(block.fc1, ref_f16(vi(layer, 8)));
        assert_eq!(block.fc1_bias, ref_f16(vi(layer, 9)));
        assert_eq!(block.fc2, ref_f16(vi(layer, 10)));
        assert_eq!(block.fc2_bias, ref_f16(vi(layer, 11)));
    }
    let m0 = 3 + config.layers * 12;
    assert_eq!(weights.merger.norm_dim, hidden);
    for (idx, field) in [
        (0, weights.merger.norm.clone()),
        (1, weights.merger.norm_bias.clone()),
        (2, weights.merger.fc1.clone()),
        (3, weights.merger.fc1_bias.clone()),
        (4, weights.merger.fc2.clone()),
        (5, weights.merger.fc2_bias.clone()),
    ] {
        assert_eq!(field, ref_f16(&values[m0 + idx]), "merger 字段 {idx}");
    }
    assert_eq!(weights.deepstack.len(), 3);
    for level in 0..3 {
        let d = &weights.deepstack[level];
        let base = m0 + (level + 1) * 6;
        assert_eq!(d.norm_dim, 4 * hidden, "deepstack {level}");
        assert_eq!(d.fc1.len(), 16 * hidden * hidden);
        assert_eq!(d.fc2.len(), config.out_dim * 4 * hidden);
        assert_eq!(d.norm, ref_f16(&values[base]), "deepstack {level} norm");
        assert_eq!(d.fc1, ref_f16(&values[base + 2]), "deepstack {level} fc1");
        assert_eq!(d.fc2, ref_f16(&values[base + 4]), "deepstack {level} fc2");
    }
}

#[test]
fn load_vision_int4_source_rejected() {
    let config = tiny_vision_config();
    let dir = dir("vision-gpu-int4");
    let (tensors, values) = vision_gpu_tensor_set(&config, 4243);
    let path = write_weight_file(&dir, "vision.safetensors", &tensors, &values, DType::BF16);
    let error = load_vision_weights_f16(&path, WeightSource::Int4ConvRot(path.clone()), &config)
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Other, "{}", error.detail());
    assert!(
        error.detail().contains("INT4 ConvRot 源不适用"),
        "{}",
        error.detail()
    );
    assert_eq!(error.path(), Some(path.display().to_string().as_str()));
}

/// 哑设备切片（主机侧指针，仅参数校验；默认构建不做设备执行）。
fn dslice(ptr: usize, bytes: usize, session: OnecatSession) -> DeviceSlice {
    DeviceSlice::from_raw(ptr as *const std::ffi::c_void, bytes, session)
}

const SESS_A: OnecatSession = 0x1000 as OnecatSession;
const SESS_B: OnecatSession = 0x2000 as OnecatSession;

/// 八个 H3 补充内核封装：参数校验负例 + 合法参数 → 默认构建「无 GPU 后端」。
#[test]
fn gpu_kernel_wrappers_validation_and_backend_missing() {
    let stream = OnecatStream::null();
    // rms_norm：零维 / 字节不符 / 跨设备 / 合法 → 后端缺失。
    let err = rms_norm(
        &dslice(0x1000, 32, SESS_A),
        &dslice(0x2000, 16, SESS_A),
        &dslice(0x3000, 32, SESS_A),
        0,
        8,
        1e-6,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("维度必须为正"));
    let err = rms_norm(
        &dslice(0x1000, 34, SESS_A),
        &dslice(0x2000, 16, SESS_A),
        &dslice(0x3000, 32, SESS_A),
        2,
        8,
        1e-6,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("input"));
    let err = rms_norm(
        &dslice(0x1000, 32, SESS_A),
        &dslice(0x2000, 16, SESS_B),
        &dslice(0x3000, 32, SESS_A),
        2,
        8,
        1e-6,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("同一设备"));
    let error = rms_norm(
        &dslice(0x1000, 32, SESS_A),
        &dslice(0x2000, 16, SESS_A),
        &dslice(0x3000, 32, SESS_A),
        2,
        8,
        1e-6,
        stream,
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Other);
    assert!(error.detail().contains("rms_norm"));
    assert!(error.detail().contains("默认构建无 GPU 后端"));
    // mrope_rotate：旋转前缀超过头维 / 角度表字节不符 / 合法。
    let err = mrope_rotate(
        &dslice(0x1000, 16, SESS_A),
        &dslice(0x2000, 20, SESS_A),
        1,
        1,
        8,
        5,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("旋转前缀"));
    let err = mrope_rotate(
        &dslice(0x1000, 32, SESS_A),
        &dslice(0x2000, 8, SESS_A),
        1,
        2,
        8,
        3,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("angles"));
    let error = mrope_rotate(
        &dslice(0x1000, 32, SESS_A),
        &dslice(0x2000, 12, SESS_A),
        1,
        2,
        8,
        3,
        stream,
    )
    .unwrap_err();
    assert!(error.detail().contains("mrope_rotate"));
    // causal_gqa_sdpa：GQA 不整除 / scale 非正非有限 / 字节不符 / 合法。
    // 切片字节数 = tokens×头数×头维×2（q/k/v/output）。
    let cg = |q_heads: usize, kv_heads: usize, tokens: usize, scale: f32| {
        causal_gqa_sdpa(
            &dslice(0x1000, tokens * q_heads * 8 * 2, SESS_A),
            &dslice(0x2000, tokens * kv_heads * 8 * 2, SESS_A),
            &dslice(0x3000, tokens * kv_heads * 8 * 2, SESS_A),
            &dslice(0x4000, tokens * q_heads * 8 * 2, SESS_A),
            tokens,
            q_heads,
            kv_heads,
            8,
            scale,
            stream,
        )
    };
    let err = cg(3, 2, 2, 0.5).unwrap_err();
    assert!(err.detail().contains("整除"));
    let err = cg(4, 2, 2, 0.0).unwrap_err();
    assert!(err.detail().contains("非正或非有限"));
    let err = cg(4, 2, 2, f32::NAN).unwrap_err();
    assert!(err.detail().contains("非正或非有限"));
    let err = causal_gqa_sdpa(
        &dslice(0x1000, 128, SESS_A),
        &dslice(0x2000, 64, SESS_A),
        &dslice(0x3000, 62, SESS_A),
        &dslice(0x4000, 128, SESS_A),
        2,
        4,
        2,
        8,
        0.5,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("v"));
    let error = cg(4, 2, 2, 0.5).unwrap_err();
    assert!(error.detail().contains("causal_gqa_sdpa"));
    // layernorm_bias / gelu：零维 / 合法。
    let err = layernorm_bias(
        &dslice(0x1000, 8, SESS_A),
        &dslice(0x2000, 8, SESS_A),
        &dslice(0x3000, 8, SESS_A),
        &dslice(0x4000, 8, SESS_A),
        0,
        4,
        1e-6,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("维度必须为正"));
    let error = layernorm_bias(
        &dslice(0x1000, 8, SESS_A),
        &dslice(0x2000, 8, SESS_A),
        &dslice(0x3000, 8, SESS_A),
        &dslice(0x4000, 8, SESS_A),
        1,
        4,
        1e-6,
        stream,
    )
    .unwrap_err();
    assert!(error.detail().contains("layernorm_bias"));
    let err = gelu(
        &dslice(0x1000, 0, SESS_A),
        &dslice(0x2000, 8, SESS_A),
        0,
        true,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("元素数必须为正"));
    let error = gelu(
        &dslice(0x1000, 8, SESS_A),
        &dslice(0x2000, 8, SESS_A),
        4,
        true,
        stream,
    )
    .unwrap_err();
    assert!(error.detail().contains("gelu"));
    // vit_sdpa：scale 非正 / 16 字节对齐 / 合法。
    let vs = |ptr: usize, scale: f32| {
        vit_sdpa(
            &dslice(ptr, 32, SESS_A),
            &dslice(0x2000, 32, SESS_A),
            &dslice(0x3000, 32, SESS_A),
            &dslice(0x4000, 12, SESS_A),
            &dslice(0x5000, 32, SESS_A),
            2,
            2,
            1,
            8,
            scale,
            stream,
        )
    };
    let err = vs(0x1000, -1.0).unwrap_err();
    assert!(err.detail().contains("非正或非有限"));
    let err = vs(0x1008, 0.5).unwrap_err();
    assert!(err.detail().contains("16 字节对齐"));
    let error = vs(0x1000, 0.5).unwrap_err();
    assert!(error.detail().contains("vit_sdpa"));
    // vision_rope2d：头维非 4 倍数 / freqs 字节不符 / 合法。
    let err = vision_rope2d(
        &dslice(0x1000, 14, SESS_A),
        &dslice(0x2000, 14, SESS_A),
        &dslice(0x3000, 4, SESS_A),
        &dslice(0x4000, 4, SESS_A),
        &dslice(0x5000, 7, SESS_A),
        1,
        1,
        7,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("不是 4 的倍数"));
    let err = vision_rope2d(
        &dslice(0x1000, 16, SESS_A),
        &dslice(0x2000, 16, SESS_A),
        &dslice(0x3000, 4, SESS_A),
        &dslice(0x4000, 4, SESS_A),
        &dslice(0x5000, 4, SESS_A),
        1,
        1,
        8,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("freqs"));
    let error = vision_rope2d(
        &dslice(0x1000, 16, SESS_A),
        &dslice(0x2000, 16, SESS_A),
        &dslice(0x3000, 4, SESS_A),
        &dslice(0x4000, 4, SESS_A),
        &dslice(0x5000, 8, SESS_A),
        1,
        1,
        8,
        stream,
    )
    .unwrap_err();
    assert!(error.detail().contains("vision_rope2d"));
    // merger_concat2x2：零维 / start 字节不符 / 合法。
    let mc = |x_bytes: usize, start_bytes: usize, out_bytes: usize| {
        merger_concat2x2(
            &dslice(0x1000, x_bytes, SESS_A),
            &dslice(0x2000, start_bytes, SESS_A),
            &dslice(0x3000, out_bytes, SESS_A),
            2,
            4,
            stream,
        )
    };
    let err = merger_concat2x2(
        &dslice(0x1000, 64, SESS_A),
        &dslice(0x2000, 8, SESS_A),
        &dslice(0x3000, 64, SESS_A),
        0,
        4,
        stream,
    )
    .unwrap_err();
    assert!(err.detail().contains("维度必须为正"));
    let err = mc(64, 4, 64).unwrap_err();
    assert!(err.detail().contains("start"));
    let error = mc(64, 8, 64).unwrap_err();
    assert!(error.detail().contains("merger_concat2x2"));
}
