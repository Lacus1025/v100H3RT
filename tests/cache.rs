//! 缓存与媒体（W2D）：条件编码、适配器与媒体缓存集成测试。
//!
//! 全部为真实计算：tiny Qwen 真实前向、真实 BPE 词表
//! 真实矩阵乘法双 GEMM vs 融合单 GEMM vs f64 参考、`lora::fuse`
//! 逐位对照、h3 音频解码器 `required_context`。固定值来自
//! 结构公式与 `vae`/`lora` 基线语义，不读真实权重。

use v100h3rt::cache::audio_seg::{AudioSegPlan, RATE};
use v100h3rt::cache::chunked_fuse::{ChunkedFusePlan, FusedGenerationCache, RowChunk};
use v100h3rt::cache::dual_gemm::{
    MountChoice, MountPlan, RankGroupKey, RankGroupPlan, col_dual_gemm, row_dual_gemm,
};
use v100h3rt::cache::latent::{
    LatentAsset, LatentCache, LatentEntry, LatentKey, SampleMode, SpatialGrid,
    normalization_fingerprint,
};
use v100h3rt::cache::mux::{
    Block, BoundedQueue, MuxPipeline, MuxState, Sink, StreamKind, audio_ts_ms, video_ts_ms,
};
use v100h3rt::cache::prefill_only::{KvPolicy, PrefillPolicy, validate, validate_catalog};
use v100h3rt::cache::prompt_bpe::{
    MaterialKey, PreprocessParams, PromptBpeCache, PromptKey, TokenizerVersion, entry_bytes,
};
use v100h3rt::cache::qwen_context::{ContextCache, ContextKey};
use v100h3rt::cache::refiner::{
    ConditionLayout, OutputScope, RefinerCache, RefinerKey, RefinerOutput,
};
use v100h3rt::cache::video_tile::{SeamCheck, TileJob, VaeDecode, VideoTilePipeline};
use v100h3rt::cache::{
    ByteBudget, CacheDomain, CacheKey, EvictionPolicy, Fingerprint, Generation, InvalidateScope,
    fingerprint_bytes,
};
use v100h3rt::error::{Error, Kind, Result};
use v100h3rt::lora::Scaling;
use v100h3rt::lora::fuse::{RANKS, ShardSpec, fuse_rank};
use v100h3rt::lora::parse::{Proj, Target};
use v100h3rt::text::bpe::{LabelSpec, Material, Tokenizer, h3_prompt};
use v100h3rt::text::display::VisionGrid;
use v100h3rt::text::qwen::{
    EmbedStore, Qwen, QwenConfig, QwenLayerWeights, QwenWeights, assemble_inputs,
};
use v100h3rt::text::{Tag, mrope, vision};
use v100h3rt::vae::TemporalPlan;
use v100h3rt::vae::audio::{
    AudioDecoder, AudioDecoderConfig, AudioDecoderWeights, ResBlockWeights, SnakeBetaWeights,
};
use v100h3rt::vae::latent::{AudioGrid, LatentStats, VideoGrid};
use v100h3rt::weights::load::{f16_to_f32_bits, f32_to_f16_bits};

/// 确定性 LCG 填充 [−1, 1)（与基线测试同式）。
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

/// 0.25 网格值（f32/FP16 精确可表示，范围 $[0, 0.25 \times \text{span})$）。
fn grid_values(n: usize, span: u64, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            0.25 * ((state % span) as f32)
        })
        .collect()
}

/// 合成内容指纹（不同 seed → 不同指纹）。
fn fp(seed: u64) -> Fingerprint {
    fingerprint_bytes(&seed.to_le_bytes())
}

/// 行主序矩阵乘法 $A[ar,ak] \cdot B[ak,bk]$（c 升序累加）。
fn matmul_f32(a: &[f32], ar: usize, ak: usize, b: &[f32], br: usize, bk: usize) -> Vec<f32> {
    debug_assert_eq!(br, ak, "内维须相等（A[ar,ak] · B[ak,bk]）");
    let mut out = vec![0.0f32; ar * bk];
    for i in 0..ar {
        for j in 0..bk {
            let mut acc = 0.0f32;
            for c in 0..ak {
                acc += a[i * ak + c] * b[c * bk + j];
            }
            out[i * bk + j] = acc;
        }
    }
    out
}

fn matmul_f64(a: &[f32], ar: usize, ak: usize, b: &[f32], br: usize, bk: usize) -> Vec<f64> {
    debug_assert_eq!(br, ak, "内维须相等（A[ar,ak] · B[ak,bk]）");
    let mut out = vec![0.0f64; ar * bk];
    for i in 0..ar {
        for j in 0..bk {
            let mut acc = 0.0f64;
            for c in 0..ak {
                acc += a[i * ak + c] as f64 * b[c * bk + j] as f64;
            }
            out[i * bk + j] = acc;
        }
    }
    out
}

/// 行主序 $[rows, cols]$ → $[cols, rows]$ 转置。
fn transpose_f32(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            out[col * rows + row] = data[row * cols + col];
        }
    }
    out
}

/// rel-L2（f64）。
fn rel_l2_f64(a: &[f64], b: &[f64]) -> f64 {
    let numerator: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum();
    let denominator: f64 = a.iter().map(|x| x * x).sum();
    if denominator == 0.0 {
        return 0.0;
    }
    (numerator / denominator).sqrt()
}

// ---------------------------------------------------------------------------
// 公共基元（CacheKey / Generation / ByteBudget / InvalidateScope）
// ---------------------------------------------------------------------------

#[test]
fn cache_key_composition_and_digest() {
    let a = CacheKey::empty()
        .fingerprint(fp(1))
        .version(7)
        .generation(3)
        .u64(99);
    let same = CacheKey::empty()
        .fingerprint(fp(1))
        .version(7)
        .generation(3)
        .u64(99);
    assert_eq!(a, same);
    assert_eq!(a.fingerprint_of(), same.fingerprint_of());
    assert_eq!(a.len(), 4);
    assert!(CacheKey::empty().is_empty());

    // 片段顺序敏感
    let swapped = CacheKey::empty()
        .version(7)
        .fingerprint(fp(1))
        .generation(3)
        .u64(99);
    assert_ne!(a, swapped);
    assert_ne!(a.fingerprint_of(), swapped.fingerprint_of());

    // 单片段载荷变化 → 键变化
    let b = CacheKey::empty()
        .fingerprint(fp(2))
        .version(7)
        .generation(3)
        .u64(99);
    assert_ne!(a, b);
    assert_ne!(a.fingerprint_of(), b.fingerprint_of());

    // 相同载荷、不同片段类型 → 键不同（类型标签参与摘要）
    assert_ne!(CacheKey::empty().version(1), CacheKey::empty().u64(1));

    // merge 嵌套 = 扁平追加
    let inner = CacheKey::empty().u64(5).u64(6);
    let merged = CacheKey::empty().fingerprint(fp(1)).merge(inner);
    let flat = CacheKey::empty().fingerprint(fp(1)).u64(5).u64(6);
    assert_eq!(merged, flat);
    assert_eq!(merged.fingerprint_of(), flat.fingerprint_of());
}

#[test]
fn generation_monotonic_invalidation() {
    let mut generation = Generation::new();
    assert_eq!(generation.current(), 0);
    generation.invalidate();
    assert_eq!(generation.current(), 1);
    generation.invalidate();
    assert_eq!(generation.current(), 2);
    assert!(generation.changed(&Generation::from(1)));
    assert!(!generation.changed(&Generation::from(2)));

    // u64 饱和：invalidate 保持原值（实际不可达，重建缓存）
    let mut max = Generation::from(u64::MAX);
    max.invalidate();
    assert_eq!(max.current(), u64::MAX);
}

#[test]
fn byte_budget_fifo_eviction() {
    let mut budget = ByteBudget::new(100, EvictionPolicy::Fifo).unwrap();
    budget.track(1, 40).unwrap();
    budget.track(2, 40).unwrap();
    assert_eq!(budget.used(), 80);
    assert_eq!(budget.free(), 20);

    // 第 3 条 30B → 110 > 100：FIFO 淘汰最旧 id1，用量 70
    budget.track(3, 30).unwrap();
    assert_eq!(budget.used(), 70);
    assert_eq!(budget.len(), 2);
    assert_eq!(budget.next_eviction(), Some(2));

    // release 释放记账
    assert_eq!(budget.release(2), 40);
    assert_eq!(budget.used(), 30);
    assert_eq!(budget.release(999), 0); // 未知 id
}

#[test]
fn byte_budget_lru_and_oversize_error() {
    // LRU：touch 后淘汰顺序跟随最后访问
    let mut lru = ByteBudget::new(100, EvictionPolicy::Lru).unwrap();
    lru.track(1, 50).unwrap();
    lru.track(2, 50).unwrap();
    lru.touch(1);
    let (victim, freed) = lru.evict_one().unwrap();
    assert_eq!((victim, freed), (2, 50));
    assert_eq!(lru.evict_one().unwrap().0, 1);
    assert_eq!(lru.evict_one(), None);

    // FIFO 忽略 touch
    let mut fifo = ByteBudget::new(100, EvictionPolicy::Fifo).unwrap();
    fifo.track(1, 50).unwrap();
    fifo.track(2, 50).unwrap();
    fifo.touch(2);
    assert_eq!(fifo.next_eviction(), Some(1));

    // 单条目超限：报申请量与规划上限，条目不留存
    let mut small = ByteBudget::new(100, EvictionPolicy::Fifo).unwrap();
    let err = small.track(9, 101).unwrap_err();
    assert_eq!(err.kind(), Kind::Other);
    assert!(err.detail().contains("101"));
    assert!(err.detail().contains("100"));
    assert!(small.is_empty());
    assert_eq!(small.used(), 0);

    // 上限为 0
    assert!(ByteBudget::new(0, EvictionPolicy::Fifo).is_err());
}

#[test]
fn invalidate_scope_presets() {
    // 纯提示词变化：+ （对照 lora::cache 的 prompt_generation 语义）
    let prompt = InvalidateScope::prompt_change();
    assert!(prompt.contains(CacheDomain::PromptBpe));
    assert!(prompt.contains(CacheDomain::QwenContext));
    assert!(!prompt.contains(CacheDomain::Refiner));
    assert_eq!(prompt.count(), 2);

    // 适配器切换：+ +，不含提示词缓存
    let adapter = InvalidateScope::adapter_change();
    assert!(adapter.contains(CacheDomain::Refiner));
    assert!(adapter.contains(CacheDomain::FusedWeights));
    assert!(adapter.contains(CacheDomain::DualGemm));
    assert!(!adapter.contains(CacheDomain::PromptBpe));
    assert!(!adapter.contains(CacheDomain::QwenContext));
    assert_eq!(adapter.count(), 3);

    // 条件变化
    let condition = InvalidateScope::condition_change();
    assert!(condition.contains(CacheDomain::Refiner));
    assert!(condition.contains(CacheDomain::LatentProjection));
    assert_eq!(condition.count(), 2);

    // 底模更换：全部 10 域
    let base = InvalidateScope::base_change();
    assert_eq!(base.count(), 10);
    for domain in [
        CacheDomain::PromptBpe,
        CacheDomain::PrefillConfig,
        CacheDomain::QwenContext,
        CacheDomain::Refiner,
        CacheDomain::LatentProjection,
        CacheDomain::FusedWeights,
        CacheDomain::DualGemm,
        CacheDomain::VideoTile,
        CacheDomain::AudioSegment,
        CacheDomain::Mux,
    ] {
        assert!(base.contains(domain));
    }

    // none / insert
    let mut scope = InvalidateScope::none();
    assert!(scope.is_empty());
    scope = scope.insert(CacheDomain::Mux);
    assert_eq!(scope.count(), 1);
}

// ---------------------------------------------------------------------------
// 提示词 BPE 缓存
// ---------------------------------------------------------------------------

#[test]
fn prompt_key_discrimination() {
    let labels = LabelSpec::default();
    let params = PreprocessParams::h3_default();
    let tok = TokenizerVersion::builtin_h3();
    let m1 = MaterialKey::picture(fp(11), (4, 4));
    let m2 = MaterialKey::video(fp(22), (6, 4), vec![0.0, 1.0], true);

    let key = PromptKey::new(
        "把图里的人换成猫",
        labels,
        params,
        vec![m1.clone(), m2.clone()],
        tok.clone(),
        1,
    );
    let same = PromptKey::new(
        "把图里的人换成猫",
        labels,
        params,
        vec![m1.clone(), m2.clone()],
        tok.clone(),
        1,
    );
    assert_eq!(key, same);
    assert_eq!(key.digest(), same.digest());

    // 改素材内容
    let changed = PromptKey::new(
        "把图里的人换成猫",
        labels,
        params,
        vec![MaterialKey::picture(fp(111), (4, 4)), m2.clone()],
        tok.clone(),
        1,
    );
    assert_ne!(key, changed);

    // 换素材顺序（标签编号随顺序变化，不做部分失效）
    let reordered = PromptKey::new(
        "把图里的人换成猫",
        labels,
        params,
        vec![m2.clone(), m1.clone()],
        tok.clone(),
        1,
    );
    assert_ne!(key, reordered);
    assert_ne!(key.cache_key(), reordered.cache_key());

    // 改裁剪参数
    let mut crop = params;
    crop.sample_stride = 6;
    let cropped = PromptKey::new(
        "把图里的人换成猫",
        labels,
        crop,
        vec![m1.clone(), m2.clone()],
        tok.clone(),
        1,
    );
    assert_ne!(key, cropped);

    // 改代次
    let newer = PromptKey::new(
        "把图里的人换成猫",
        labels,
        params,
        vec![m1.clone(), m2.clone()],
        tok.clone(),
        2,
    );
    assert_ne!(key, newer);

    // tokenizer 版本：仓库 merges 文件指纹 == 内置指纹（同内容）
    let repo_merges = std::path::Path::new("src/text/bpe/merges.txt");
    if repo_merges.exists() {
        let from_file = TokenizerVersion::file(repo_merges).unwrap();
        assert_eq!(from_file.fingerprint(), tok.fingerprint());
    }
    // 不同内容 → 不同版本指纹
    let path = std::env::temp_dir().join(format!("v100h3rt-cache-test-{}.txt", std::process::id()));
    std::fs::write(&path, "different merges content\n").unwrap();
    let other = TokenizerVersion::file(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_ne!(other.fingerprint(), tok.fingerprint());
    let different_tok = PromptKey::new("把图里的人换成猫", labels, params, vec![m1, m2], other, 1);
    assert_ne!(key, different_tok);
}

#[test]
fn prompt_bpe_cache_hit_and_invalidation() {
    let tokenizer = Tokenizer::h3().unwrap();
    let labels = LabelSpec::default();
    let grid = VisionGrid::for_picture(64, 64).unwrap();
    let materials = vec![Material::Picture { grid }];
    let tokens = h3_prompt(&tokenizer, labels, &materials, "一只猫").unwrap();
    assert!(!tokens.ids.is_empty());
    assert_eq!(tokens.vision_starts.len(), 1);

    let key_of = |prompt_text: &str, generation: u64| {
        PromptKey::new(
            prompt_text,
            labels,
            PreprocessParams::h3_default(),
            vec![MaterialKey::picture(fp(42), (grid.height, grid.width))],
            TokenizerVersion::builtin_h3(),
            generation,
        )
    };

    let entry = entry_bytes(&tokens);
    let key = key_of("一只猫", 1);
    let mut cache = PromptBpeCache::new(1 << 20).unwrap();
    assert!(cache.get(&key).is_none());
    cache.insert(key.clone(), tokens.clone()).unwrap();
    assert_eq!(cache.budget().used(), entry);
    assert_eq!(
        cache.get(&key).map(|t| t.ids.clone()),
        Some(tokens.ids.clone())
    );
    assert_eq!(cache.len(), 1);

    // 提示词变化 → 未命中（全键相等才命中）
    let other_prompt = key_of("一只狗", 1);
    assert!(cache.get(&other_prompt).is_none());

    // 代次切换：clear_before_generation 释放旧代次
    let gen2_key = key_of("一只猫", 2);
    cache.insert(gen2_key.clone(), tokens.clone()).unwrap();
    assert_eq!(cache.clear_before_generation(2), 1);
    assert!(cache.get(&key).is_none());
    assert!(cache.get(&gen2_key).is_some());

    // 字节预算 FIFO 淘汰：上限 2B−1，第二条进来淘汰第一条
    let mut small = PromptBpeCache::new(2 * entry - 1).unwrap();
    small.insert(key_of("甲", 1), tokens.clone()).unwrap();
    small.insert(key_of("乙", 1), tokens.clone()).unwrap();
    assert_eq!(small.len(), 1);
    assert!(small.get(&key_of("甲", 1)).is_none());
    assert!(small.get(&key_of("乙", 1)).is_some());
    assert_eq!(small.budget().used(), entry);

    // 单条目超预算：报申请量与上限，不留存
    let mut tiny = PromptBpeCache::new(entry - 1).unwrap();
    let err = tiny.insert(key_of("甲", 1), tokens.clone()).unwrap_err();
    assert_eq!(err.kind(), Kind::Other);
    assert!(err.detail().contains("申请"));
    assert!(err.detail().contains("上限"));
    assert!(tiny.is_empty());
}

// ---------------------------------------------------------------------------
// Qwen 只做因果 prefill 的配置与校验
// ---------------------------------------------------------------------------

/// tiny 配置（8Q/4KV，group 2，TP4 每卡 2Q/1KV）。
fn tiny_qwen_config() -> QwenConfig {
    QwenConfig {
        vocab: 64,
        layers: 2,
        hidden: 32,
        q_heads: 8,
        kv_heads: 4,
        head_dim: 16,
        ffn: 32,
        rope_freqs: 2,
        rope_base: 1000.0,
        rms_eps: 1e-6,
    }
}

#[test]
fn prefill_only_catalog_and_tiny_valid() {
    let policy = PrefillPolicy::required();

    // 真实规格：整卡 64Q/8KV（group 8），TP4 每卡 16Q/2KV
    let shards = validate_catalog(policy).unwrap();
    assert_eq!(shards.len(), 4);
    for (rank, shard) in shards.iter().enumerate() {
        assert_eq!(shard.rank, rank);
        assert_eq!(shard.q_heads(), 16);
        assert_eq!(shard.kv_heads(), 2);
        assert_eq!(shard.q_range, 16 * rank..16 * rank + 16);
        assert_eq!(shard.kv_range, 2 * rank..2 * rank + 2);
    }

    // tiny：8Q/4KV（group 2），每卡 2Q/1KV
    let tiny = tiny_qwen_config();
    let shards = validate(policy, &tiny, 4, Some(2)).unwrap();
    for (rank, shard) in shards.iter().enumerate() {
        assert_eq!(shard.q_range, 2 * rank..2 * rank + 2);
        assert_eq!(shard.kv_range, rank..rank + 1);
    }

    // 不指定期望 group 也通过
    assert!(validate(policy, &tiny, 4, None).is_ok());
}

#[test]
fn prefill_only_rejections() {
    let tiny = tiny_qwen_config();

    // 保存跨步 KV 被拒
    let persistent = PrefillPolicy {
        kv: KvPolicy::Persistent,
        ..PrefillPolicy::required()
    };
    let err = validate(persistent, &tiny, 4, Some(2)).unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert!(err.detail().contains("KV"));

    // 跳过 LM head 与 decode：任一为 true 被拒
    let lm = PrefillPolicy {
        lm_head: true,
        ..PrefillPolicy::required()
    };
    assert_eq!(
        validate(lm, &tiny, 4, Some(2)).unwrap_err().kind(),
        Kind::Spec
    );
    let decode = PrefillPolicy {
        decode: true,
        ..PrefillPolicy::required()
    };
    assert_eq!(
        validate(decode, &tiny, 4, Some(2)).unwrap_err().kind(),
        Kind::Spec
    );

    // GQA 比例错误：32Q/8KV（group 4）对期望 8 不符
    let wrong_group = QwenConfig {
        q_heads: 32,
        kv_heads: 8,
        ..tiny
    };
    assert!(validate(PrefillPolicy::required(), &wrong_group, 4, Some(8)).is_err());

    // GQA 不整除：8Q/3KV
    let bad_gqa = QwenConfig {
        q_heads: 8,
        kv_heads: 3,
        ..tiny
    };
    assert!(validate(PrefillPolicy::required(), &bad_gqa, 4, None).is_err());

    // catalog 在 TP3 下 Q 头 64 不能整除
    assert!(
        validate(
            PrefillPolicy::required(),
            &QwenConfig::catalog(),
            3,
            Some(8)
        )
        .is_err()
    );

    // rank 数为 0
    assert!(validate(PrefillPolicy::required(), &tiny, 0, None).is_err());
}

// ---------------------------------------------------------------------------
// Qwen 未归一化 context 与标签缓存
// ---------------------------------------------------------------------------

/// tiny Qwen 权重（LCG 填充）。
fn tiny_qwen_weights() -> QwenWeights {
    let config = tiny_qwen_config();
    let (hidden, q_inner, kv_inner, ffn) = (
        config.hidden,
        config.q_inner(),
        config.kv_inner(),
        config.ffn,
    );
    let layers = (0..config.layers)
        .map(|layer| {
            let s = |offset: u64| layer as u64 * 100 + offset;
            QwenLayerWeights {
                input_ln: fill(s(0), hidden),
                q_proj: fill(s(1), q_inner * hidden),
                k_proj: fill(s(2), kv_inner * hidden),
                v_proj: fill(s(3), kv_inner * hidden),
                q_norm: fill(s(4), config.head_dim),
                k_norm: fill(s(5), config.head_dim),
                o_proj: fill(s(6), hidden * q_inner),
                post_ln: fill(s(7), hidden),
                gate: fill(s(8), ffn * hidden),
                up: fill(s(9), ffn * hidden),
                down: fill(s(10), hidden * ffn),
            }
        })
        .collect();
    QwenWeights { layers }
}

/// 真实 BPE + tiny Qwen 前向造一个 context 条目。
fn build_context(
    prompt_text: &str,
    pictures: &[(u64, usize, usize)],
) -> (PromptKey, Vec<f32>, Vec<Tag>) {
    let tokenizer = Tokenizer::h3().unwrap();
    let labels = LabelSpec::default();
    let mut materials = Vec::new();
    let mut material_keys = Vec::new();
    for (seed, height, width) in pictures {
        let grid = VisionGrid::for_picture(*height, *width).unwrap();
        materials.push(Material::Picture { grid });
        material_keys.push(MaterialKey::picture(fp(*seed), (grid.height, grid.width)));
    }
    let tokens = h3_prompt(&tokenizer, labels, &materials, prompt_text).unwrap();

    // 词嵌入表须覆盖真实 H3 词表（最大 id 151675）
    let hidden = 32usize;
    let vocab = QwenConfig::catalog().vocab;
    let store = EmbedStore::new(fill(99, vocab * hidden), vocab, hidden).unwrap();
    let pads = tokens
        .ids
        .iter()
        .filter(|&&id| id == v100h3rt::text::bpe::IMAGE_PAD)
        .count();
    let vision_features = fill(55, pads * hidden);
    let embeds = assemble_inputs(&store, &tokens.ids, &tokens.tags, &vision_features).unwrap();

    let config = tiny_qwen_config();
    let model = Qwen::new(config, tiny_qwen_weights()).unwrap();
    let positions: Vec<[f32; 3]> = tokens
        .positions
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let angles = mrope::angles(
        &positions,
        &mrope::inverse_frequencies(config.rope_freqs, 1000.0),
    );
    let context = model.forward(&embeds, &angles).unwrap();
    assert_eq!(context.len(), tokens.ids.len() * hidden);

    let key = PromptKey::new(
        prompt_text,
        labels,
        PreprocessParams::h3_default(),
        material_keys,
        TokenizerVersion::builtin_h3(),
        1,
    );
    (key, context, tokens.tags)
}

#[test]
fn context_key_invalidation_matrix() {
    let (prompt, context, tags) = build_context("一只猫和一只狗", &[(11, 64, 64), (22, 96, 64)]);
    let base = fp(777);
    let vision_config = vision::VisionConfig::catalog();
    let key = ContextKey::new(base, prompt.clone(), &vision_config, 1);

    let mut cache = ContextCache::new(1 << 20).unwrap();
    let hidden = 32usize;
    cache
        .insert(key.clone(), context.clone(), hidden, tags.clone())
        .unwrap();
    let hit = cache.get(&key).unwrap();
    assert_eq!(hit.context, context);
    assert_eq!(hit.tags, tags);
    assert_eq!(hit.length(), context.len() / hidden);

    // LoRA 强度/适配器切换不失效：键无 LoRA 维度，同一键跨适配器上下文复用
    let key_in_adapter_context = |lora_generation: u64| -> ContextKey {
        let _lora_generation = lora_generation; // LoRA 状态不参与键
        ContextKey::new(base, prompt.clone(), &vision_config, 1)
    };
    assert_eq!(
        key_in_adapter_context(3).digest(),
        key_in_adapter_context(4).digest()
    );
    assert!(cache.get(&key_in_adapter_context(9)).is_some());

    // 改提示词 → 失效
    let (other_prompt, _, _) = build_context("一只猫和一只狐狸", &[(11, 64, 64), (22, 96, 64)]);
    let key_other_prompt = ContextKey::new(base, other_prompt, &vision_config, 1);
    assert!(cache.get(&key_other_prompt).is_none());

    // 改视觉素材内容 → 失效
    let (changed_material, _, _) = build_context("一只猫和一只狗", &[(13, 64, 64), (22, 96, 64)]);
    let key_changed = ContextKey::new(base, changed_material, &vision_config, 1);
    assert!(cache.get(&key_changed).is_none());

    // 素材顺序变化 → 失效
    let (swapped, _, _) = build_context("一只猫和一只狗", &[(22, 96, 64), (11, 64, 64)]);
    let key_swapped = ContextKey::new(base, swapped, &vision_config, 1);
    assert!(cache.get(&key_swapped).is_none());

    // 底模更换 → 失效
    let key_other_base = ContextKey::new(fp(888), prompt.clone(), &vision_config, 1);
    assert!(cache.get(&key_other_base).is_none());

    // 视觉塔结构变化 → 失效
    let mut other_vision = vision_config.clone();
    other_vision.ffn += 1;
    let key_other_vision = ContextKey::new(base, prompt.clone(), &other_vision, 1);
    assert!(cache.get(&key_other_vision).is_none());
}

#[test]
fn context_cache_generation_and_budget() {
    let (prompt_a, context_a, tags_a) = build_context("甲", &[(11, 64, 64)]);
    let (prompt_b, context_b, tags_b) = build_context("乙", &[(11, 64, 64)]);
    let base = fp(777);
    let vision_config = vision::VisionConfig::catalog();
    let hidden = 32usize;
    let key = |prompt: PromptKey, generation: u64| {
        ContextKey::new(base, prompt, &vision_config, generation)
    };

    // 代次语义（对照 lora::cache：prompt_generation 只随底模更换变化）
    let mut cache = ContextCache::new(1 << 20).unwrap();
    cache
        .insert(
            key(prompt_a.clone(), 1),
            context_a.clone(),
            hidden,
            tags_a.clone(),
        )
        .unwrap();
    cache
        .insert(
            key(prompt_b.clone(), 1),
            context_b.clone(),
            hidden,
            tags_b.clone(),
        )
        .unwrap();
    cache
        .insert(
            key(prompt_a.clone(), 2),
            context_a.clone(),
            hidden,
            tags_a.clone(),
        )
        .unwrap();
    assert_eq!(cache.len(), 3);
    assert_eq!(cache.clear_before_generation(2), 2);
    assert_eq!(cache.len(), 1);
    assert!(cache.get(&key(prompt_a.clone(), 1)).is_none());
    assert!(cache.get(&key(prompt_a, 2)).is_some());

    // 字节预算：条目 B = L×hidden×4 + L；上限 2.5B，插 4 条 → 前两条淘汰
    let entry_bytes = context_a.len() * 4 + tags_a.len();
    let mut small = ContextCache::new(2 * entry_bytes + entry_bytes / 2).unwrap();
    for text in ["一", "二", "三", "四"] {
        let (p, c, t) = build_context(text, &[(11, 64, 64)]);
        small.insert(key(p, 1), c, hidden, t).unwrap();
    }
    assert_eq!(small.len(), 2);
    assert_eq!(small.budget().used(), 2 * entry_bytes);
}

// ---------------------------------------------------------------------------
// Refiner 每条件只算一次缓存
// ---------------------------------------------------------------------------

#[test]
fn refiner_same_condition_across_steps() {
    let base = fp(1);
    let condition = fp(2);
    let layout = ConditionLayout {
        start: 100,
        end: 200,
        modality: 0,
    };
    let key = RefinerKey::new(base, 3, condition, layout).unwrap();
    let mut cache = RefinerCache::new(1 << 20).unwrap();
    assert!(cache.needs_compute(&key));

    cache
        .insert(
            OutputScope::RefinerCondition,
            key.clone(),
            RefinerOutput::new(fill(42, 100 * 32), 32),
        )
        .unwrap();
    assert!(!cache.needs_compute(&key));

    // 采样步 0..3：同一条件跨步命中（步号不在键里）
    for _step in 0..3 {
        let entry = cache.get(&key).unwrap();
        assert_eq!(entry.rows(), 100);
        assert_eq!(entry.bytes(), 100 * 32 * 4);
    }

    // 主干 block 输出明确不进本缓存（测试验证）
    let trunk_key = RefinerKey::new(
        base,
        3,
        fp(3),
        ConditionLayout {
            start: 0,
            end: 50,
            modality: 0,
        },
    )
    .unwrap();
    let err = cache
        .insert(
            OutputScope::TrunkBlock,
            trunk_key,
            RefinerOutput::new(fill(1, 50 * 32), 32),
        )
        .unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert!(err.detail().contains("主干"));
    assert_eq!(cache.len(), 1);
}

#[test]
fn refiner_adapter_and_condition_switch() {
    // 合成代次序列：适配器 A（gen 3）→ B（gen 4）→ 无适配器（gen 5）
    let base = fp(1);
    let condition = fp(2);
    let layout = ConditionLayout {
        start: 0,
        end: 64,
        modality: 0,
    };
    let mut cache = RefinerCache::new(1 << 20).unwrap();
    let key_a = RefinerKey::new(base, 3, condition, layout).unwrap();
    cache
        .insert(
            OutputScope::RefinerCondition,
            key_a.clone(),
            RefinerOutput::new(fill(1, 64 * 32), 32),
        )
        .unwrap();
    assert!(!cache.needs_compute(&key_a));

    // 适配器切换：refiner_generation 3 → 4，旧键自然失效
    let key_b = RefinerKey::new(base, 4, condition, layout).unwrap();
    assert_ne!(key_a.digest(), key_b.digest());
    assert!(cache.needs_compute(&key_b));
    cache
        .insert(
            OutputScope::RefinerCondition,
            key_b.clone(),
            RefinerOutput::new(fill(2, 64 * 32), 32),
        )
        .unwrap();
    // 旧代次条目仍驻留（按键区分，不互相覆盖）
    assert!(!cache.needs_compute(&key_a));
    assert_eq!(cache.len(), 2);

    // 条件 latent 变化 → 失效
    let key_c = RefinerKey::new(base, 4, fp(3), layout).unwrap();
    assert!(cache.needs_compute(&key_c));

    // 条件段布局变化 → 失效
    let key_d = RefinerKey::new(
        base,
        4,
        condition,
        ConditionLayout {
            start: 10,
            end: 64,
            modality: 0,
        },
    )
    .unwrap();
    assert!(cache.needs_compute(&key_d));

    // 底模更换 → 失效
    let key_e = RefinerKey::new(fp(9), 4, condition, layout).unwrap();
    assert!(cache.needs_compute(&key_e));

    // 空布局拒绝（构造与登记两侧）
    let empty = ConditionLayout {
        start: 5,
        end: 5,
        modality: 0,
    };
    assert!(RefinerKey::new(base, 4, condition, empty).is_err());
    let key_bad = RefinerKey {
        base,
        lora_generation: 4,
        condition,
        layout: empty,
        version: 1,
    };
    let err = cache
        .insert(
            OutputScope::RefinerCondition,
            key_bad,
            RefinerOutput::new(fill(3, 32), 32),
        )
        .unwrap_err();
    assert_eq!(err.kind(), Kind::Shape);
}

// ---------------------------------------------------------------------------
// 相同参考媒体 VAE latent 与静态输入投影缓存
// ---------------------------------------------------------------------------

#[test]
fn latent_key_discrimination_and_fingerprint() {
    let stats = LatentStats::new(vec![0.1, 0.2, 0.3, 0.4], vec![1.0, 1.1, 1.2, 1.3]).unwrap();
    let norm = normalization_fingerprint(&stats);

    // 统计量任一变化 → 归一化版本变化
    let stats_std = LatentStats::new(vec![0.1, 0.2, 0.3, 0.5], vec![1.0, 1.1, 1.2, 1.3]).unwrap();
    let stats_mean = LatentStats::new(vec![0.1, 0.2, 0.3, 0.4], vec![1.0, 1.1, 1.2, 1.4]).unwrap();
    assert_ne!(norm, normalization_fingerprint(&stats_std));
    assert_ne!(norm, normalization_fingerprint(&stats_mean));
    assert_eq!(norm, normalization_fingerprint(&stats));

    // 网格：只读引用 vae::latent 公开类型
    let video_grid = VideoGrid::new(5, 12, 20).unwrap();
    let spatial = SpatialGrid::from_video(&video_grid);
    assert_eq!(
        spatial,
        SpatialGrid {
            latent_frames: 5,
            latent_height: 12,
            latent_width: 20,
        }
    );
    let audio_grid = AudioGrid::new(10).unwrap();
    assert_eq!(
        SpatialGrid::from_audio(&audio_grid),
        SpatialGrid {
            latent_frames: 10,
            latent_height: 0,
            latent_width: 0,
        }
    );

    let key = LatentKey::new(fp(1), norm, fp(2), SampleMode::Full, spatial, 1);
    let same = LatentKey::new(fp(1), norm, fp(2), SampleMode::Full, spatial, 1);
    assert_eq!(key, same);
    assert_eq!(key.digest(), same.digest());

    // 键每字段变化 → 未命中
    assert_ne!(
        key,
        LatentKey::new(fp(9), norm, fp(2), SampleMode::Full, spatial, 1)
    ); // 内容
    assert_ne!(
        key,
        LatentKey::new(
            fp(1),
            normalization_fingerprint(&stats_std),
            fp(2),
            SampleMode::Full,
            spatial,
            1
        )
    ); // 归一化版本
    assert_ne!(
        key,
        LatentKey::new(fp(1), norm, fp(3), SampleMode::Full, spatial, 1)
    ); // 权重版本
    assert_ne!(
        key,
        LatentKey::new(fp(1), norm, fp(2), SampleMode::Tiled, spatial, 1)
    ); // 采样模式
    assert_ne!(
        key,
        LatentKey::new(
            fp(1),
            norm,
            fp(2),
            SampleMode::Full,
            SpatialGrid {
                latent_frames: 7,
                latent_height: 12,
                latent_width: 20,
            },
            1
        )
    ); // 空间网格
    assert_ne!(
        key,
        LatentKey::new(fp(1), norm, fp(2), SampleMode::Full, spatial, 2)
    ); // 代次
}

/// 主机参考的 LatentAsset 合成实现。
struct HostAsset {
    content: Fingerprint,
    grid: SpatialGrid,
    elements: usize,
}

impl LatentAsset for HostAsset {
    fn fingerprint(&self) -> Fingerprint {
        self.content
    }
    fn grid(&self) -> SpatialGrid {
        self.grid
    }
    fn bytes(&self) -> usize {
        self.elements * 2 // FP16
    }
}

#[test]
fn latent_cache_asset_trait_and_budget() {
    let stats = LatentStats::new(vec![0.0, 1.0], vec![1.0, 1.0]).unwrap();
    let norm = normalization_fingerprint(&stats);
    let grid = SpatialGrid {
        latent_frames: 2,
        latent_height: 4,
        latent_width: 4,
    };
    let entry_of = |content: Fingerprint| {
        (
            LatentKey::new(content, norm, fp(2), SampleMode::Tiled, grid, 1),
            LatentEntry::new(vec![0.0; 32], vec![1.0; 16], 4),
        )
    };
    let entry_bytes = 192usize; // (32 + 16) × 4

    // register_asset：键与资产一致才登记
    let asset = HostAsset {
        content: fp(5),
        grid,
        elements: 32,
    };
    let (key, entry) = entry_of(fp(5));
    let mut cache = LatentCache::new(1 << 20).unwrap();
    cache.register_asset(key.clone(), &asset, entry).unwrap();
    assert!(cache.get(&key).is_some());

    let (bad_content, _) = entry_of(fp(6));
    let (_, entry) = entry_of(fp(5));
    assert!(cache.register_asset(bad_content, &asset, entry).is_err());
    let (key, entry) = entry_of(fp(5));
    let bad_grid_asset = HostAsset {
        content: fp(5),
        grid: SpatialGrid {
            latent_frames: 9,
            ..grid
        },
        elements: 32,
    };
    assert!(cache.register_asset(key, &bad_grid_asset, entry).is_err());
    assert_eq!(cache.len(), 1);

    // 字节预算 FIFO 淘汰：上限 3B−1，第 3 条进来淘汰第 1 条
    let mut small = LatentCache::new(3 * entry_bytes - 1).unwrap();
    for seed in [5u64, 6, 7] {
        let asset = HostAsset {
            content: fp(seed),
            grid,
            elements: 32,
        };
        let (key, entry) = entry_of(fp(seed));
        small.register_asset(key, &asset, entry).unwrap();
    }
    assert_eq!(small.len(), 2);
    assert_eq!(small.budget().used(), 2 * entry_bytes);
    assert!(small.get(&entry_of(fp(5)).0).is_none());
    assert!(small.get(&entry_of(fp(7)).0).is_some());

    // 投影不是 hidden 整数倍
    let (key, _) = entry_of(fp(8));
    let bad = LatentEntry::new(vec![0.0; 8], vec![1.0; 10], 4);
    assert_eq!(cache.insert(key, bad).unwrap_err().kind(), Kind::Shape);
}

// ---------------------------------------------------------------------------
// 加载时分块融合 Turbo LoRA 计划
// ---------------------------------------------------------------------------

#[test]
fn chunked_fuse_partition_and_rank_mapping() {
    let spec = ShardSpec::new(16, 8, 8).unwrap(); // hidden 16, inner 8, ffn 8

    // 分片形状（与 lora::fuse 语义一致）
    let qkv = Target::main(0, Proj::QkvProj).unwrap();
    assert_eq!(spec.global(&qkv), (24, 16));
    assert_eq!(spec.per_rank_shape(&qkv), (6, 16));
    assert_eq!(spec.per_rank_elements(&qkv), 96);
    let out = Target::main(0, Proj::OutProj).unwrap();
    assert_eq!(spec.global(&out), (16, 8));
    assert_eq!(spec.per_rank_shape(&out), (16, 2));

    // 行块划分：覆盖不重叠、尾块
    let plan = ChunkedFusePlan::new(3).unwrap();
    assert_eq!(plan.row_chunks(6), vec![0..3, 3..6]);
    assert_eq!(plan.row_chunks(7), vec![0..3, 3..6, 6..7]);
    assert_eq!(plan.chunk_count(7), 3);
    assert!(ChunkedFusePlan::new(0).is_err());

    // qkv（3 段行分片，每段 8 行，每卡每段 2 行）rank 0：
    // 本地行 0,1 → 全局 0,1；2,3 → 全局 8,9；4,5 → 全局 16,17
    let chunks = plan.rank_chunks(&spec, &qkv, 0).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(
        chunks[0],
        RowChunk {
            local: 0..3,
            global: vec![0..2, 8..9],
        }
    );
    assert_eq!(
        chunks[1],
        RowChunk {
            local: 3..6,
            global: vec![9..10, 16..18],
        }
    );
    // rank 1：本地 0..3 → 全局 2,3,10
    let rank1 = plan.rank_chunks(&spec, &qkv, 1).unwrap();
    assert_eq!(rank1[0].global, vec![2..4, 10..11]);
    assert_eq!(rank1[1].global, vec![11..12, 18..20]);
    // 全局行数 = 本地行数（一行对一行）
    for chunk in &chunks {
        assert_eq!(chunk.global_len(), chunk.len());
    }

    // fc1（2 段，每段 8 行）rank 2：本地 0,1 → 全局 4,5；2,3 → 全局 12,13
    let fc1 = Target::main(0, Proj::Fc1).unwrap();
    let plan2 = ChunkedFusePlan::new(2).unwrap();
    let fc1_chunks = plan2.rank_chunks(&spec, &fc1, 2).unwrap();
    assert_eq!(fc1_chunks[0].global, vec![4..6]);
    assert_eq!(fc1_chunks[1].global, vec![12..14]);

    // 列段目标：全部行、全局 = 本地；列段规则与 lora::fuse 一致
    let out_chunks = plan.rank_chunks(&spec, &out, 1).unwrap();
    assert_eq!(out_chunks.len(), plan.chunk_count(16));
    for chunk in &out_chunks {
        assert_eq!(chunk.global, vec![chunk.local.clone()]);
    }
    assert_eq!(plan.column_shard(&spec, &out, 0).unwrap(), 0..2);
    assert_eq!(plan.column_shard(&spec, &out, 1).unwrap(), 2..4);
    assert_eq!(plan.column_shard(&spec, &out, 3).unwrap(), 6..8);
    assert_eq!(plan.rank_elements(&spec, &out), 32);

    // rank 越界
    assert!(plan.rank_chunks(&spec, &qkv, 4).is_err());
    assert!(plan.column_shard(&spec, &out, 4).is_err());
}

/// 分块逐行参考：文档公式的独立实现（每行独立、j 升序 f32 累加、
/// $W' = \mathrm{f16}(\mathrm{f32}(W) + g \sum_j B_j A_j)$），
/// 全局行映射取自 `plan.rank_chunks`、列段偏移取自 `plan.column_shard`。
fn chunked_row_reference(
    spec: &ShardSpec,
    plan: &ChunkedFusePlan,
    target: &Target,
    rank: usize,
    base: &[u16],
    a: &[f32],
    b: &[f32],
    g: f32,
) -> Vec<u16> {
    let (rows, cols) = spec.per_rank_shape(target);
    let (_, k) = spec.global(target);
    let col0 = match target.proj {
        Proj::OutProj | Proj::Fc2 => plan.column_shard(spec, target, rank).unwrap().start,
        _ => 0,
    };
    let lora_rank = a.len() / k;
    let chunks = plan.rank_chunks(spec, target, rank).unwrap();

    // 块划分覆盖 [0, rows) 不重叠
    let mut covered = vec![0usize; rows];
    for chunk in &chunks {
        for row in chunk.local.clone() {
            covered[row] += 1;
        }
    }
    assert!(
        covered.iter().all(|&count| count == 1),
        "{} 块划分须覆盖不重叠",
        target.name()
    );

    let mut out = vec![0u16; rows * cols];
    for chunk in &chunks {
        let mut global_rows: Vec<usize> = Vec::new();
        for range in &chunk.global {
            global_rows.extend(range.clone());
        }
        assert_eq!(global_rows.len(), chunk.local.len());
        for (offset, local_row) in chunk.local.clone().enumerate() {
            // 列段目标全局 = 本地（一行对一行）
            let global_row = if matches!(target.proj, Proj::QkvProj | Proj::Fc1) {
                global_rows[offset]
            } else {
                local_row
            };
            let b_row = &b[global_row * lora_rank..(global_row + 1) * lora_rank];
            let base_row = &base[local_row * cols..(local_row + 1) * cols];
            for c in 0..cols {
                let mut acc = 0.0f32;
                for j in 0..lora_rank {
                    acc += b_row[j] * a[j * k + col0 + c];
                }
                let total = f32::from_bits(f16_to_f32_bits(base_row[c])) + g * acc;
                out[local_row * cols + c] = f32_to_f16_bits(total);
            }
        }
    }
    out
}

#[test]
fn chunked_fuse_bitwise_equals_fuse_rank() {
    let spec = ShardSpec::new(16, 8, 8).unwrap();
    let g = 0.5f32;
    let targets = [
        Target::main(0, Proj::QkvProj).unwrap(), // 行段
        Target::main(1, Proj::OutProj).unwrap(), // 列段
        Target::main(2, Proj::Fc1).unwrap(),     // 行段
        Target::main(3, Proj::Fc2).unwrap(),     // 列段
    ];
    for target in targets {
        let (n, k) = spec.global(&target);
        let lora_rank = 5;
        let a = grid_values(lora_rank * k, 4, 101);
        let b = grid_values(n * lora_rank, 4, 202);
        let (rows, cols) = spec.per_rank_shape(&target);
        let base: Vec<u16> = grid_values(rows * cols, 4, 303)
            .iter()
            .map(|v| f32_to_f16_bits(*v))
            .collect();

        for rows_per_chunk in [2, 3, 5] {
            let plan = ChunkedFusePlan::new(rows_per_chunk).unwrap();
            for rank in 0..RANKS {
                let whole =
                    fuse_rank(&spec, &base, &a, &b, &target, rank, g, Scaling::Baked).unwrap();
                let chunked = chunked_row_reference(&spec, &plan, &target, rank, &base, &a, &b, g);
                assert_eq!(
                    chunked,
                    whole,
                    "{} rank {rank} rows_per_chunk {rows_per_chunk}：分块融合须与整块逐位一致",
                    target.name()
                );
            }
        }
    }
}

/// 按 `plan` 的块序把整块融合结果切成块登记。
fn supply_target(
    cache: &mut FusedGenerationCache,
    plan: &ChunkedFusePlan,
    spec: &ShardSpec,
    target: &Target,
    rank: usize,
    whole: &[u16],
) {
    let (_, cols) = spec.per_rank_shape(target);
    for (index, range) in plan
        .row_chunks(spec.per_rank_shape(target).0)
        .into_iter()
        .enumerate()
    {
        cache
            .supply_chunk(
                target,
                rank,
                index,
                whole[range.start * cols..range.end * cols].to_vec(),
            )
            .unwrap();
    }
}

#[test]
fn fused_generation_cache_switch_and_restore() {
    let spec = ShardSpec::new(16, 8, 8).unwrap();
    let plan = ChunkedFusePlan::new(4).unwrap();
    let qkv = Target::main(0, Proj::QkvProj).unwrap();
    let out = Target::main(0, Proj::OutProj).unwrap();
    let targets = [qkv, out];
    let rank = 0usize;
    let lora_rank = 5;

    let fused_bits = |target: &Target, seed: u64| -> Vec<u16> {
        let (n, k) = spec.global(target);
        let a = grid_values(lora_rank * k, 4, seed);
        let b = grid_values(n * lora_rank, 4, seed + 1);
        let (rows, cols) = spec.per_rank_shape(target);
        let base: Vec<u16> = grid_values(rows * cols, 4, seed + 2)
            .iter()
            .map(|v| f32_to_f16_bits(*v))
            .collect();
        fuse_rank(&spec, &base, &a, &b, target, rank, 0.5, Scaling::Baked).unwrap()
    };
    // 每代字节 = qkv 96×2 + out 32×2 = 256

    // --- A：未命中 → 供块 → 提交 → 切换 → 命中
    let mut cache = FusedGenerationCache::new(fp(77), spec.clone(), plan.clone(), 1 << 20).unwrap();
    let bits1 = vec![(qkv, fused_bits(&qkv, 11)), (out, fused_bits(&out, 22))];
    assert!(!cache.begin(1, &targets).unwrap().hit);
    for (target, bits) in &bits1 {
        supply_target(&mut cache, &plan, &spec, target, rank, bits);
    }
    cache.commit().unwrap();
    assert_eq!(cache.current(), Some(1));
    assert_eq!(cache.slice(&qkv).unwrap(), &bits1[0].1[..]);

    let bits2 = vec![(qkv, fused_bits(&qkv, 33)), (out, fused_bits(&out, 44))];
    assert!(!cache.begin(2, &targets).unwrap().hit);
    for (target, bits) in &bits2 {
        supply_target(&mut cache, &plan, &spec, target, rank, bits);
    }
    cache.commit().unwrap();
    assert_eq!(cache.current(), Some(2));
    assert_ne!(cache.slice(&qkv).unwrap(), &bits1[0].1[..]);

    // 切回 gen1：命中 → load_cached 与首次逐位一致
    assert!(cache.begin(1, &targets).unwrap().hit);
    assert!(cache.begin(2, &targets).is_err()); // 已有进行中的代次
    assert_eq!(cache.load_cached(&qkv).unwrap(), bits1[0].1);
    assert_eq!(cache.load_cached(&out).unwrap(), bits1[1].1);
    cache.commit().unwrap();
    assert_eq!(cache.current(), Some(1));

    // --- B：restore_base（重新指向基模，无 FP16 逆运算）
    let original_base: Vec<u16> = grid_values(96, 4, 7)
        .iter()
        .map(|v| f32_to_f16_bits(*v))
        .collect();
    cache.restore_base();
    assert_eq!(cache.current(), None);
    assert!(cache.slice(&qkv).is_none());
    assert_eq!(
        original_base,
        grid_values(96, 4, 7)
            .iter()
            .map(|v| f32_to_f16_bits(*v))
            .collect::<Vec<_>>()
    );
    // 恢复后旧代次仍驻留，可再次命中
    assert!(cache.begin(1, &targets).unwrap().hit);
    cache.restore_base();
    assert_eq!(cache.current(), None);

    // --- C：代次整体淘汰（上限 560 ≥ 2×256 < 3×256）
    let mut cache2 = FusedGenerationCache::new(fp(77), spec.clone(), plan.clone(), 560).unwrap();
    for generation in [1u64, 2, 3] {
        assert!(!cache2.begin(generation, &targets).unwrap().hit);
        for (target, seed) in [(qkv, 100 + generation), (out, 200 + generation)] {
            supply_target(
                &mut cache2,
                &plan,
                &spec,
                &target,
                rank,
                &fused_bits(&target, seed),
            );
        }
        cache2.commit().unwrap();
    }
    assert_eq!(cache2.resident_generations(), 2);
    assert!(!cache2.begin(1, &targets).unwrap().hit); // gen1 已被淘汰
    cache2.restore_base();
    assert!(cache2.begin(2, &targets).unwrap().hit);
    cache2.restore_base();
    assert!(cache2.begin(3, &targets).unwrap().hit);
    cache2.restore_base();
    // 重新供 gen1 → 淘汰 gen2
    assert!(!cache2.begin(1, &targets).unwrap().hit);
    for (target, seed) in [(qkv, 101), (out, 201)] {
        supply_target(
            &mut cache2,
            &plan,
            &spec,
            &target,
            rank,
            &fused_bits(&target, seed),
        );
    }
    cache2.commit().unwrap();
    assert_eq!(cache2.resident_generations(), 2);
    assert_eq!(cache2.current(), Some(1));
    assert!(!cache2.begin(2, &targets).unwrap().hit);

    // --- 错误路径
    let mut cache3 = FusedGenerationCache::new(fp(77), spec.clone(), plan, 1 << 20).unwrap();
    assert!(cache3.begin(1, &[qkv, qkv]).is_err()); // 重复目标
    let mut cache4 = FusedGenerationCache::new(fp(77), spec, plan, 1 << 20).unwrap();
    cache4.begin(1, &targets).unwrap();
    assert!(cache4.load_cached(&qkv).is_err()); // 非命中
    assert!(cache4.supply_chunk(&qkv, rank, 0, vec![0u16; 1]).is_err()); // 块位模式长度不符
    let (rows, cols) = spec.per_rank_shape(&qkv);
    let whole = fused_bits(&qkv, 55);
    let first = plan.row_chunks(rows)[0].clone();
    cache4
        .supply_chunk(
            &qkv,
            rank,
            0,
            whole[first.start * cols..first.end * cols].to_vec(),
        )
        .unwrap();
    // 块序错误（期望第 1 块，传入第 2 块）
    let second = plan.row_chunks(rows)[1].clone();
    assert!(
        cache4
            .supply_chunk(
                &qkv,
                rank,
                1,
                whole[second.start * cols..second.end * cols].to_vec()
            )
            .is_ok()
    );
    assert!(
        cache4
            .supply_chunk(
                &qkv,
                rank,
                1,
                whole[second.start * cols..second.end * cols].to_vec()
            )
            .is_err()
    );
    // 预期集合外的目标
    let other = Target::main(5, Proj::Fc1).unwrap();
    assert!(cache4.supply_chunk(&other, rank, 0, vec![1u16; 1]).is_err());
    // 不完整提交
    assert!(cache4.commit().is_err());
    // restore 清空进行中代次
    cache4.restore_base();
    assert_eq!(cache4.current(), None);
    assert!(cache4.slice(&qkv).is_none());
}

// ---------------------------------------------------------------------------
// 低秩双 GEMM 挂载候选
// ---------------------------------------------------------------------------

#[test]
fn dual_gemm_equivalence_row_and_column() {
    let g = 0.7f32;

    // --- 行段：N=12, K=8, r=3, T=3，4 卡每卡 N_r=3
    let (n, k, r, tokens) = (12usize, 8, 3, 3);
    let w = fill(11, n * k);
    let b = fill(22, n * r);
    let a = fill(33, r * k);
    let x = fill(44, tokens * k);

    // f64 参考：$Wx + g\,B(Ax)$（x 为 [tokens, k]，转置后参与乘法）
    let x_t = transpose_f32(&x, tokens, k);
    let ax64 = matmul_f64(&a, r, k, &x_t, k, tokens); // [r, tokens]
    let bax64 = matmul_f64(&b, n, r, &ax64_f32(&ax64), r, tokens); // [n, tokens]
    let w_t = transpose_f32(&w, n, k);
    let wx64 = matmul_f64(&x, tokens, k, &w_t, k, n); // [tokens, n]
    // 统一 [n, tokens] 布局（行 = 矩阵行，列 = token）
    let mut ref64 = Vec::with_capacity(tokens * n);
    for row in 0..n {
        for t in 0..tokens {
            ref64.push(wx64[t * n + row] + (g as f64) * bax64[row * tokens + t]);
        }
    }

    // f32 融合单 GEMM：$W' = W + gBA$ 后一次 GEMM
    let ba = matmul_f32(&b, n, r, &a, r, k); // [n, k]
    let w_prime: Vec<f32> = (0..n * k).map(|i| w[i] + g * ba[i]).collect();
    let wp_t = transpose_f32(&w_prime, n, k);
    let fused32 = transpose_f32(&matmul_f32(&x, tokens, k, &wp_t, k, n), tokens, n); // [n, tokens]

    // 四卡行段双 GEMM 局部和（卡 r 本地行段 → 全局行段 card·N_r + 本地行）
    let mut sum = vec![0.0f32; n * tokens];
    for card in 0..RANKS {
        let w_r = w[card * 3 * k..(card + 1) * 3 * k].to_vec();
        let b_r = b[card * 3 * r..(card + 1) * 3 * r].to_vec();
        let partial = row_dual_gemm(&w_r, &b_r, &a, &x, g, 3, r, k, tokens).unwrap();
        for (i, &value) in partial.iter().enumerate() {
            sum[card * 3 * tokens + i] += value;
        }
    }
    let sum64: Vec<f64> = sum.iter().map(|v| *v as f64).collect();
    assert!(
        rel_l2_f64(&sum64, &ref64) <= 1e-6,
        "行段双 GEMM SUM 与 f64 参考不符"
    );
    assert!(
        rel_l2_f64(
            &fused32.iter().map(|v| *v as f64).collect::<Vec<_>>(),
            &ref64
        ) <= 1e-6,
        "f32 融合单 GEMM 与 f64 参考不符"
    );
    assert!(
        rel_l2_f64(
            &sum64,
            &fused32.iter().map(|v| *v as f64).collect::<Vec<_>>()
        ) <= 1e-6,
        "行段双 GEMM SUM 与融合单 GEMM 不符"
    );

    // --- 列段：N=8, K=12, r=3, T=3，每卡 K_r=3（归约前叠加本卡贡献）
    let (n, k, r, tokens) = (8usize, 12, 3, 3);
    let w = fill(51, n * k);
    let b = fill(52, n * r);
    let a = fill(53, r * k);
    let x = fill(54, tokens * k);

    let x_t = transpose_f32(&x, tokens, k);
    let ax64 = matmul_f64(&a, r, k, &x_t, k, tokens);
    let ax32 = ax64_f32(&ax64);
    let bax64 = matmul_f64(&b, n, r, &ax32, r, tokens);
    let w_t = transpose_f32(&w, n, k);
    let wx64 = matmul_f64(&x, tokens, k, &w_t, k, n);
    // 统一 [n, tokens] 布局（行 = 矩阵行，列 = token）
    let mut ref64 = Vec::with_capacity(tokens * n);
    for row in 0..n {
        for t in 0..tokens {
            ref64.push(wx64[t * n + row] + (g as f64) * bax64[row * tokens + t]);
        }
    }

    let ba = matmul_f32(&b, n, r, &a, r, k); // [n, k]
    let w_prime: Vec<f32> = (0..n * k).map(|i| w[i] + g * ba[i]).collect();
    let wp_t = transpose_f32(&w_prime, n, k);
    let fused32 = transpose_f32(&matmul_f32(&x, tokens, k, &wp_t, k, n), tokens, n); // [n, tokens]

    let mut sum = vec![0.0f32; n * tokens];
    for card in 0..RANKS {
        let slice = |data: &[f32], row_dim: usize, cols: usize, k_slice: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; row_dim * k_slice];
            for i in 0..row_dim {
                for c in 0..k_slice {
                    out[i * k_slice + c] = data[i * cols + card * k_slice + c];
                }
            }
            out
        };
        let w_r = slice(&w, n, k, 3);
        let a_r = slice(&a, r, k, 3);
        let x_r = slice(&x, tokens, k, 3);
        let partial = col_dual_gemm(&w_r, &b, &a_r, &x_r, g, n, r, 3, tokens).unwrap();
        for i in 0..n * tokens {
            sum[i] += partial[i];
        }
    }
    let sum64: Vec<f64> = sum.iter().map(|v| *v as f64).collect();
    assert!(
        rel_l2_f64(&sum64, &ref64) <= 1e-6,
        "列段双 GEMM SUM 与 f64 参考不符"
    );
    assert!(
        rel_l2_f64(
            &fused32.iter().map(|v| *v as f64).collect::<Vec<_>>(),
            &ref64
        ) <= 1e-6,
        "列段 f32 融合单 GEMM 与 f64 参考不符"
    );
    assert!(
        rel_l2_f64(
            &sum64,
            &fused32.iter().map(|v| *v as f64).collect::<Vec<_>>()
        ) <= 1e-6,
        "列段双 GEMM SUM 与融合单 GEMM 不符"
    );
}

/// f64 矩阵转 f32（参考中间量喂 f32 路径用）。
fn ax64_f32(data: &[f64]) -> Vec<f32> {
    data.iter().map(|v| *v as f32).collect()
}

#[test]
fn dual_gemm_reduction_order_pin() {
    let g = 0.7f32;

    // --- 列段错误方式反例：全量 delta 每卡各加一次 → 归约后放大 4 倍
    let (n, k, r, tokens) = (8usize, 12, 3, 3);
    let w = fill(61, n * k);
    let b = fill(62, n * r);
    let a = fill(63, r * k);
    let x = fill(64, tokens * k);

    let x_t = transpose_f32(&x, tokens, k);
    let ax64 = matmul_f64(&a, r, k, &x_t, k, tokens);
    let bax64 = matmul_f64(&b, n, r, &ax64_f32(&ax64), r, tokens);
    let w_t = transpose_f32(&w, n, k);
    let wx64 = matmul_f64(&x, tokens, k, &w_t, k, n);
    // 统一 [n, tokens] 布局（行 = 矩阵行，列 = token）
    let mut ref64 = Vec::with_capacity(tokens * n);
    for row in 0..n {
        for t in 0..tokens {
            ref64.push(wx64[t * n + row] + (g as f64) * bax64[row * tokens + t]);
        }
    }

    // 正确方式
    let mut correct = vec![0.0f32; n * tokens];
    // 错误方式：每卡 local = W_r x_r + g·B(A_full X_full)
    let mut wrong = vec![0.0f32; n * tokens];
    let ax_full32 = matmul_f32(&a, r, k, &x_t, k, tokens);
    for card in 0..RANKS {
        let mut w_r = Vec::with_capacity(n * 3);
        for i in 0..n {
            for c in 0..3 {
                w_r.push(w[i * k + card * 3 + c]);
            }
        }
        let mut x_r = Vec::with_capacity(tokens * 3);
        for t in 0..tokens {
            for c in 0..3 {
                x_r.push(x[t * k + card * 3 + c]);
            }
        }
        let mut a_r = Vec::with_capacity(r * 3);
        for j in 0..r {
            for c in 0..3 {
                a_r.push(a[j * k + card * 3 + c]);
            }
        }
        let ok = col_dual_gemm(&w_r, &b, &a_r, &x_r, g, n, r, 3, tokens).unwrap();
        for i in 0..n * tokens {
            correct[i] += ok[i];
        }
        // 错误：delta 用全量 A·X（每卡重复叠加同一段）
        let full_delta = matmul_f32(&b, n, r, &ax_full32, r, tokens);
        for row in 0..n {
            for t in 0..tokens {
                let mut local = 0.0f32;
                for c in 0..3 {
                    local += w_r[row * 3 + c] * x_r[t * 3 + c];
                }
                wrong[row * tokens + t] += local + g * full_delta[row * tokens + t];
            }
        }
    }
    let rel_wrong = rel_l2_f64(&wrong.iter().map(|v| *v as f64).collect::<Vec<_>>(), &ref64);
    assert!(
        rel_wrong > 0.05,
        "全量 delta 每卡叠加应放大 4 倍（实测 rel-L2 {rel_wrong}）"
    );
    let rel_correct = rel_l2_f64(
        &correct.iter().map(|v| *v as f64).collect::<Vec<_>>(),
        &ref64,
    );
    assert!(rel_correct <= 1e-6);

    // --- 行段 delta 固定值：partial − W_r x = g B_r(Ax)（f64 参考）
    let (n, k, r, tokens) = (12usize, 8, 3, 3);
    let w = fill(71, n * k);
    let b = fill(72, n * r);
    let a = fill(73, r * k);
    let x = fill(74, tokens * k);
    let x_t = transpose_f32(&x, tokens, k);
    let ax64 = matmul_f64(&a, r, k, &x_t, k, tokens);
    let ax32 = ax64_f32(&ax64);
    for card in 0..RANKS {
        let w_r = w[card * 3 * k..(card + 1) * 3 * k].to_vec();
        let b_r = b[card * 3 * r..(card + 1) * 3 * r].to_vec();
        let partial = row_dual_gemm(&w_r, &b_r, &a, &x, g, 3, r, k, tokens).unwrap();
        let wr_t = transpose_f32(&w_r, 3, k);
        let wx_r = matmul_f32(&x, tokens, k, &wr_t, k, 3); // [tokens, 3]
        let ref_delta = matmul_f64(&b_r, 3, r, &ax32, r, tokens); // [3, tokens]
        for local_row in 0..3 {
            for t in 0..tokens {
                let delta = partial[local_row * tokens + t] - wx_r[t * 3 + local_row];
                let expected = g as f64 * ref_delta[local_row * tokens + t];
                assert!(
                    (delta as f64 - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                    "card {card} row {local_row} token {t}：delta 与 g·B_r(Ax) 不符"
                );
            }
        }
    }
}

#[test]
fn rank_groups_and_mount_exclusion() {
    let spec = ShardSpec::new(16, 8, 8).unwrap(); // qkv N=24, out N=16
    let mut plan = RankGroupPlan::new();

    // 同 rank + 同族 → 共享组
    let qkv0 = Target::main(0, Proj::QkvProj).unwrap();
    let qkv1 = Target::main(1, Proj::QkvProj).unwrap();
    let key0 = plan.register(&qkv0, 64, &spec).unwrap();
    let key1 = plan.register(&qkv1, 64, &spec).unwrap();
    assert_eq!(key0, key1);
    let group = plan.plan_of(&qkv0).unwrap();
    assert_eq!(group.intermediate(100), (100, 64)); // [tokens, rank]
    assert_eq!(group.delta(100), (100, 6)); // 行段：N/4 = 24/4
    assert_eq!(plan.group_of(&qkv1).unwrap(), &key0);

    // 列段族：delta 整卡 N
    let out0 = Target::main(0, Proj::OutProj).unwrap();
    plan.register(&out0, 64, &spec).unwrap();
    assert_eq!(plan.plan_of(&out0).unwrap().delta(100), (100, 16));

    // 不同 rank → 另组
    let fc1 = Target::main(0, Proj::Fc1).unwrap();
    plan.register(&fc1, 48, &spec).unwrap();
    let fc2 = Target::main(0, Proj::Fc2).unwrap();
    plan.register(&fc2, 48, &spec).unwrap();
    assert_eq!(plan.group_count(), 4); // qkv64, out64, fc1_48, fc2_48

    // 组顺序确定性（族序, rank）
    let keys: Vec<_> = plan.groups().map(|(key, _)| *key).collect();
    assert_eq!(
        keys,
        vec![
            RankGroupKey {
                rank: 64,
                family: Proj::QkvProj
            },
            RankGroupKey {
                rank: 64,
                family: Proj::OutProj
            },
            RankGroupKey {
                rank: 48,
                family: Proj::Fc1
            },
            RankGroupKey {
                rank: 48,
                family: Proj::Fc2
            },
        ]
    );

    // 同目标不同 rank 重复登记被拒；rank 0 被拒
    let err = plan.register(&qkv0, 32, &spec).unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert!(err.detail().contains("64"));
    assert!(plan.register(&fc2, 0, &spec).is_err());

    // MountChoice 互斥：同目标双挂报错，跨目标可各挂各的
    let mut mount = MountPlan::new();
    assert!(mount.is_empty());
    mount.mount(&qkv0, MountChoice::Fused).unwrap();
    assert_eq!(mount.choice(&qkv0), Some(MountChoice::Fused));
    let err = mount.mount(&qkv0, MountChoice::DualGemm).unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert!(err.detail().contains("互斥"));
    mount.mount(&out0, MountChoice::DualGemm).unwrap();
    assert_eq!(mount.choice(&out0), Some(MountChoice::DualGemm));
    assert_eq!(mount.len(), 2);
    assert!(mount.is_mounted(&qkv0));
}

// ---------------------------------------------------------------------------
// 视频 VAE 空间 tile 与时间 chunk 流水计划
// ---------------------------------------------------------------------------

#[test]
fn video_tile_chunks_and_overlap_reuse() {
    let pipeline = VideoTilePipeline::new(256, 5, 2, 4).unwrap();

    // 固定值：latent 37 → 7 chunks，相邻重叠各 2 帧 → 复用 12
    let chunks = pipeline.temporal_chunks(37);
    assert_eq!(
        chunks,
        vec![0..7, 5..12, 10..17, 15..22, 20..27, 25..32, 30..37]
    );
    assert_eq!(pipeline.overlap_reuses(37), 12);
    assert_eq!(pipeline.chunk_count(37), 7);

    // 与 TemporalPlan 语义一致（同一套帧区间公式）
    let plan = TemporalPlan::new(37);
    let padded = 37 + plan.pad_tokens;
    for (index, chunk) in chunks.iter().enumerate() {
        let (first, last) = TemporalPlan::chunk_tokens(index, padded);
        assert_eq!((chunk.start, chunk.end), (first, last));
    }

    // latent 12 → 2 chunks，复用 2；latent 7 → 1 chunk，复用 0
    assert_eq!(pipeline.temporal_chunks(12), vec![0..7, 5..12]);
    assert_eq!(pipeline.overlap_reuses(12), 2);
    assert_eq!(pipeline.temporal_chunks(7), vec![0..7]);
    assert_eq!(pipeline.overlap_reuses(7), 0);
    // 单帧 latent 走单独路径
    assert_eq!(pipeline.temporal_chunks(1), vec![0..1]);
    assert_eq!(
        pipeline.temporal_chunks(0),
        Vec::<std::ops::Range<usize>>::new()
    );

    // 构造约束
    assert!(VideoTilePipeline::new(24, 5, 2, 4).is_err()); // 非 SPATIAL_RATIO 倍数
    assert!(VideoTilePipeline::new(256, 5, 5, 4).is_err()); // 重叠 ≥ chunk
    assert!(VideoTilePipeline::new(256, 5, 2, 0).is_err()); // 卡数为 0
}

/// 合成解码器：返回任务标识（主机测试用）。
struct EchoDecoder;

impl VaeDecode for EchoDecoder {
    fn decode(&self, job: &TileJob) -> Vec<f32> {
        vec![job.chunk as f32, job.tile as f32, job.rank as f32]
    }
}

#[test]
fn video_tile_assignment_fuse_table_and_seam() {
    let pipeline = VideoTilePipeline::new(256, 5, 2, 4).unwrap();

    // 空间划分：384×640, overlap_min 32
    let (rows, cols) = pipeline.spatial(384, 640, 32);
    assert_eq!(rows.starts, vec![0, 128]);
    assert_eq!(rows.overlaps, vec![128]);
    assert_eq!(rows.length, 256);
    assert_eq!(cols.starts, vec![0, 192, 384]);
    assert_eq!(cols.overlaps, vec![64, 64]);
    // 轴长 ≤ tile：单 tile 覆盖全轴
    let (single, _) = pipeline.spatial(128, 640, 32);
    assert_eq!(single.starts, vec![0]);
    assert_eq!(single.length, 128);
    assert!(single.overlaps.is_empty());

    // 任务：2×3 tile × 2 chunk（latent 12）= 12，(chunk, tile) 序
    let jobs = pipeline.jobs(384, 640, 12, 32);
    assert_eq!(jobs.len(), 12);
    assert_eq!(
        jobs[0],
        TileJob {
            tile: 0,
            chunk: 0,
            rank: 0
        }
    );
    assert_eq!((jobs[5].tile, jobs[5].chunk), (5, 0));
    assert_eq!((jobs[6].tile, jobs[6].chunk), (0, 1));
    assert_eq!((jobs[11].tile, jobs[11].chunk), (5, 1));

    // tile → rank 轮转分配：任意两卡任务数差 ≤ 1
    let assigned = pipeline.assign(jobs.clone());
    for (index, job) in assigned.iter().enumerate() {
        assert_eq!(job.rank, index % 4);
    }
    assert_eq!(pipeline.rank_loads(&assigned), vec![3, 3, 3, 3]);

    // 预计算融合权重表
    let table = pipeline.fuse_weights(384, 640, 32);
    assert_eq!(table.height.len(), 1);
    assert_eq!(
        table.height[0],
        (0..128).map(|i| i as f32 / 128.0_f32).collect::<Vec<_>>()
    );
    assert_eq!(table.width.len(), 2);
    assert_eq!(
        table.width[0],
        (0..64).map(|i| i as f32 / 64.0_f32).collect::<Vec<_>>()
    );
    assert_eq!(table.width[1], table.width[0]);
    assert_eq!(table.time, vec![0.0_f32, 0.2, 0.4, 0.6, 0.8]); // FRAME_OVERLAP = 5

    // 接缝检查：默认关（不一致也过），开启后超容差报错
    let default_pipeline = VideoTilePipeline::new(256, 5, 2, 4).unwrap();
    assert!(
        default_pipeline
            .check_seam(&[1.0, 2.0], &[2.0, 4.0])
            .is_ok()
    );
    let strict = VideoTilePipeline::new(256, 5, 2, 4)
        .unwrap()
        .with_seam(SeamCheck {
            expect_equal: true,
            tolerance: 1e-4,
        });
    assert!(strict.check_seam(&[1.0, 2.0], &[2.0, 4.0]).is_err());
    assert!(strict.check_seam(&[1.0, 2.0, 3.0], &[1.0, 2.0]).is_err()); // 长度不符
    assert!(
        strict
            .check_seam(&[1.0, 2.0], &[1.0 + 1e-6, 2.0 + 1e-6])
            .is_ok()
    );
    assert_eq!(strict.seam().expect_equal, true);

    // trait 级抽象驱动：run 按任务序调用解码器
    let results = pipeline.run(&assigned, &EchoDecoder);
    assert_eq!(results.len(), 12);
    for (index, (job, canvas)) in results.iter().enumerate() {
        assert_eq!(*job, assigned[index]);
        assert_eq!(
            *canvas,
            vec![job.chunk as f32, job.tile as f32, job.rank as f32]
        );
    }
}

// ---------------------------------------------------------------------------
// 音频 VAE 分段卷积上下文计划
// ---------------------------------------------------------------------------

#[test]
fn audio_seg_segments_tail_and_index() {
    let plan = AudioSegPlan::new(3, 2, 2).unwrap();

    // 尾块非整除（10 = 3×3 + 1）
    let segments = plan.segments(10).unwrap();
    assert_eq!(segments.len(), 4);
    assert_eq!(
        segments.iter().map(|s| s.net.clone()).collect::<Vec<_>>(),
        vec![0..3, 3..6, 6..9, 9..10]
    );
    assert_eq!(
        segments.iter().map(|s| s.decode_len).collect::<Vec<_>>(),
        vec![7, 7, 7, 5]
    );
    // 填充帧（头/尾越界部分用首/末帧填充）
    assert_eq!(
        segments.iter().map(|s| s.front_fill).collect::<Vec<_>>(),
        vec![2, 0, 0, 0]
    );
    assert_eq!(
        segments.iter().map(|s| s.back_fill).collect::<Vec<_>>(),
        vec![0, 0, 1, 2]
    );
    // 尾块起点 = 全局索引 (n−1)×seg_frames = 9
    assert_eq!(segments[3].net.start, 9);

    // 全局样本索引：无缝、不重叠，总长 = Σ 净长 × R
    let (index, total) = plan.sample_index(10).unwrap();
    assert_eq!(index, vec![0..2400, 2400..4800, 4800..7200, 7200..8000]);
    assert_eq!(total, 8000);
    assert_eq!(total, 10 * RATE);
    for window in index.windows(2) {
        assert_eq!(window[0].end, window[1].start);
    }

    // 整除情形
    let full = plan.segments(12).unwrap();
    assert_eq!(full.len(), 4);
    assert_eq!(full[3].net, 9..12);
    assert_eq!(full[3].decode_len, 7);

    // 段间工作区复用：最大段解码长 × C × 2
    assert_eq!(plan.max_decode_frames(10).unwrap(), 7);
    assert_eq!(plan.workspace_elements(10, 4).unwrap(), 56);
    assert!(plan.workspace_elements(10, 0).is_err());

    // 错误路径
    assert!(plan.segments(0).is_err());
    assert!(AudioSegPlan::new(0, 2, 2).is_err());
}

/// h3 权重结构装载用全零 stub（与 tests/vae.rs 基线一致；from_parts 不校验数值）。
fn audio_h3_weights_stub() -> AudioDecoderWeights {
    let zero = |n: usize| vec![0.0f32; n];
    let snake = |c: usize| SnakeBetaWeights::new(zero(c), zero(c), zero(12), zero(12)).unwrap();
    let kernels = [3, 7, 11];
    let channels = [1024, 512, 256, 128, 64, 32, 16];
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

#[test]
fn audio_seg_from_decoder_real() {
    let stats = LatentStats::new(vec![0.0; 4], vec![1.0; 4]).unwrap();
    let decoder =
        AudioDecoder::new(AudioDecoderConfig::h3(), audio_h3_weights_stub(), stats).unwrap();

    // required_context 固定值（h3 结构反推，与总帧数无关）
    assert_eq!(decoder.required_context(), (25, 25));
    let plan = AudioSegPlan::from_decoder(&decoder, 8).unwrap();
    assert_eq!(plan.context_frames(), (25, 25));
    assert_eq!(plan.seg_frames(), 8);

    let segments = plan.segments(10).unwrap();
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].net, 0..8);
    assert_eq!(segments[0].decode_len, 8 + 50);
    assert_eq!(segments[0].front_fill, 25); // 首段前置全填充
    assert_eq!(segments[1].net, 8..10);
    assert_eq!(segments[1].decode_len, 2 + 50);
    assert_eq!(segments[1].back_fill, 25); // 末段后置全填充
    assert_eq!(plan.workspace_elements(10, 4).unwrap(), 58 * 4 * 2);
}

// ---------------------------------------------------------------------------
// 视频回传与 CPU 编码并行计划
// ---------------------------------------------------------------------------

#[test]
fn mux_reorder_and_backpressure() {
    // 时间戳重排：乱序完成 → 按时间戳输出
    let mut queue = BoundedQueue::<u8>::new(4).unwrap();
    queue.push(2, 10).unwrap();
    queue.push(0, 11).unwrap();
    queue.push(3, 12).unwrap();
    queue.push(1, 13).unwrap();
    assert_eq!(queue.out_of_order_events(), 2);
    assert_eq!(
        queue.pop().unwrap(),
        Block {
            timestamp: 0,
            payload: 11
        }
    );
    assert_eq!(queue.pop().unwrap().timestamp, 1);
    assert_eq!(queue.pop().unwrap().timestamp, 2);
    assert_eq!(queue.pop().unwrap().timestamp, 3);
    assert!(queue.pop().is_none());

    // 背压：溢出报错、不静默丢块
    let mut full = BoundedQueue::<u8>::new(1).unwrap();
    full.push(5, 1).unwrap();
    let err = full.push(3, 2).unwrap_err();
    assert_eq!(err.kind(), Kind::Other);
    assert!(err.detail().contains("溢出"));
    assert_eq!(full.len(), 1);
    assert_eq!(full.capacity(), 1);
    assert!(BoundedQueue::<u8>::new(0).is_err());

    // 时间戳公式固定值
    assert_eq!(video_ts_ms(0), 0);
    assert_eq!(video_ts_ms(1), 41);
    assert_eq!(video_ts_ms(2), 83);
    assert_eq!(video_ts_ms(24), 1000);
    assert_eq!(audio_ts_ms(0), 0);
    assert_eq!(audio_ts_ms(3200), 100);
    assert_eq!(audio_ts_ms(32000), 1000);

    // MuxPipeline：帧 2,0,1 乱序推 → 按时间戳序弹出
    let mut mux = MuxPipeline::new(8).unwrap();
    mux.push_video(2, vec![2]).unwrap();
    mux.push_video(0, vec![0]).unwrap();
    mux.push_video(1, vec![1]).unwrap();
    // 乱序事件 = 相邻下降次数：83→0 计 1，0→41 不计
    assert_eq!(mux.out_of_order(), (1, 0));
    assert_eq!(mux.pop_video().unwrap(), (0, vec![0]));
    assert_eq!(mux.pop_video().unwrap().0, 41);
    assert_eq!(mux.pop_video().unwrap().0, 83);

    // 视频队列满 → 背压
    let mut capped = MuxPipeline::new(2).unwrap();
    capped.push_video(0, vec![0]).unwrap();
    capped.push_video(1, vec![1]).unwrap();
    assert!(capped.push_video(2, vec![2]).is_err());
    assert_eq!(capped.video_len(), 2);
    // 音频独立：视频满不影响音频
    capped.push_audio(0, vec![9]).unwrap();
    assert_eq!(capped.audio_len(), 1);
}

/// 视频流恒失败的内存 Sink（失败隔离测试）。
struct FailingVideoSink {
    writes: Vec<(StreamKind, usize)>,
}

impl Sink for FailingVideoSink {
    fn write(&mut self, stream: StreamKind, block: &[u8]) -> Result<()> {
        self.writes.push((stream, block.len()));
        if stream == StreamKind::Video {
            Err(Error::io("视频写盘失败（模拟）"))
        } else {
            Ok(())
        }
    }
}

#[test]
fn mux_write_failure_isolation() {
    let mut mux = MuxPipeline::new(8).unwrap();
    mux.queue_write(StreamKind::Video, 0, vec![1, 2, 3])
        .unwrap();
    mux.queue_write(StreamKind::Audio, 100, vec![4, 5]).unwrap();
    mux.queue_write(StreamKind::Video, 200, vec![6]).unwrap();
    assert_eq!(mux.write_queue_len(), 3);

    let mut sink = FailingVideoSink { writes: Vec::new() };
    let failed = mux.flush_writes(&mut sink);

    // 音频写盘在两次视频失败之间照常执行
    assert_eq!(
        sink.writes,
        vec![
            (StreamKind::Video, 3),
            (StreamKind::Audio, 2),
            (StreamKind::Video, 1),
        ]
    );
    assert_eq!(failed.len(), 2);
    assert!(
        failed
            .iter()
            .all(|(stream, _, _)| *stream == StreamKind::Video)
    );
    assert_eq!(failed[0].1, 0);
    assert_eq!(failed[1].1, 200);
    assert!(failed[0].2.contains("视频"));
    assert_eq!(mux.write_queue_len(), 0);
    assert_eq!(mux.failures().len(), 2);
}

/// 恒成功的内存 Sink。
struct OkSink;

impl Sink for OkSink {
    fn write(&mut self, _stream: StreamKind, _block: &[u8]) -> Result<()> {
        Ok(())
    }
}

#[test]
fn mux_state_machine_transitions() {
    let mut mux = MuxPipeline::new(4).unwrap();
    assert_eq!(mux.state(), MuxState::Running);

    // 视频有块 → Running 不动
    let mut holding = MuxPipeline::new(4).unwrap();
    holding.push_video(0, vec![1]).unwrap();
    assert_eq!(holding.advance(), MuxState::Running);

    // 视频空 → VideoDrained（音频仍可到达，避免互相等待）
    mux.push_audio(0, vec![1]).unwrap();
    assert_eq!(mux.advance(), MuxState::VideoDrained);
    assert!(mux.push_video(0, vec![9]).is_err()); // 视频 drain 后不得再有视频
    mux.push_audio(3200, vec![2]).unwrap();
    assert_eq!(mux.advance(), MuxState::VideoDrained); // 音频非空不前进

    // 音频空 → AudioDrained
    assert!(mux.pop_audio().is_some());
    assert!(mux.pop_audio().is_some());
    assert_eq!(mux.advance(), MuxState::AudioDrained);

    // 写任务进行中 → AudioDrained 不动
    mux.queue_write(StreamKind::Audio, 0, vec![7]).unwrap();
    assert_eq!(mux.advance(), MuxState::AudioDrained);

    // 写任务完成 → Finalized
    mux.flush_writes(&mut OkSink);
    assert_eq!(mux.advance(), MuxState::Finalized);
    assert_eq!(mux.advance(), MuxState::Finalized); // 幂等

    // Finalized 后拒绝推送与写任务
    assert!(mux.push_audio(0, vec![]).is_err());
    assert!(mux.queue_write(StreamKind::Audio, 0, vec![]).is_err());
}
