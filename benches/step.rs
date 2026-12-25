//! 整步基准。
//!
//! 默认构建：主机参考基线。加载 tests/fixtures/dit_tiny.safetensors，
//! 固定确定性合成输入，`Dit::forward` 预热 3 步后测 10 步，打印每次 ms 与
//! 中位数。口径对齐 性能口径
//! 中位数/P90、分阶段独立记录）；但本基线是主机 f32 参考前向，**非 GPU 测量**，
//! 不得当作 4×V100 的耗时证据。GPU 基准需 `--features sm70`、真实 checkpoint
//! 与空闲卡，不占卡、不执行任何 GPU 代码。
//!
//! 输入约定（形状与 tests/fixtures/README.md 一致，去 batch 维）：
//! context [7, 64]、audio [32, 2, 9]、video [24, 7, 4, 6]，LCG 固定种子生成；
//! sigma 取 `Schedule::uniform(2, 12, 3)` 的首步值，shift 12/3 为 bench 固定
//! 常数（与 fixture 元数据 shift_video/shift_audio 一致，但本基线不读元数据）。
//!
//! 健壮性：fixture 缺失或装载失败 → 打印原因并返回，不 panic。

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use v100h3rt::config::ModelSpec;
use v100h3rt::dit::model::Dit;
use v100h3rt::error::Result;
use v100h3rt::metrics::median;
use v100h3rt::sampler::Schedule;
use v100h3rt::weights::header::Index;
use v100h3rt::weights::load::{decode_tensor, f16_to_f32_bits};

/// LCG 固定种子生成器（确定性合成输入用）。
///
/// 状态 64 位；`next_f32` 输出映射到 [-1, 1)。无错误条件。
struct Lcg(u64);

impl Lcg {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self) -> f32 {
        // 64 位 LCG 常量取自 Numerical Recipes 一类的公开实现，非项目约定。
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32 - 1.0
    }

    fn fill(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.next_f32()).collect()
    }
}

/// 装载 fixture 权重：`weight.` 前缀张量 → 剥前缀 → f32 映射（行主序）。
///
/// 逐张量 `decode_tensor`（FP16 位模式）后 `f16_to_f32_bits` 转 f32。
/// 错误条件：I/O 失败、数据区截断、源精度不受支持、源含非有限/上溢值
/// （fixture 应保持干净，出现即判装载失败）。
fn load_weights(
    index: &Index,
    keys: &[String],
) -> Result<(HashMap<String, Vec<f32>>, usize, usize)> {
    let mut weights = HashMap::new();
    let mut total_bytes = 0usize;
    for key in keys {
        let info = index.get(key).ok_or_else(|| {
            v100h3rt::error::Error::missing_key(key.clone()).with_key(key.clone())
        })?;
        let tensor = decode_tensor(index, info)?;
        if tensor.non_finite > 0 || tensor.overflow > 0 {
            return Err(v100h3rt::error::Error::other(format!(
                "{key} 含 {}/{} 个非有限/上溢值，fixture 应保持干净",
                tensor.non_finite, tensor.overflow
            ))
            .with_key(key.clone()));
        }
        let values: Vec<f32> = tensor
            .data
            .iter()
            .map(|&bits| f32::from_bits(f16_to_f32_bits(bits)))
            .collect();
        total_bytes += info.byte_count();
        weights.insert(key.strip_prefix("weight.").unwrap().to_owned(), values);
    }
    Ok((weights, keys.len(), total_bytes))
}

fn run() -> Result<()> {
    #[cfg(feature = "sm70")]
    {
        // 不占卡：sm70 只报告 GPU 基准状态，不执行任何 GPU 代码。
        println!("GPU 基准未验证（需 --features sm70、真实 checkpoint 与空闲卡）");
    }

    let fixture = Path::new("tests/fixtures/dit_tiny.safetensors");
    let index = Index::open(fixture)?;
    let spec = ModelSpec::from_header(&index)?;
    let keys: Vec<String> = index
        .tensors()
        .iter()
        .filter(|info| info.name.starts_with("weight."))
        .map(|info| info.name.clone())
        .collect();
    let (weights, key_count, weight_bytes) = load_weights(&index, &keys)?;
    let dit = Dit::new(spec, weights)?;

    let context_shape: [usize; 2] = [7, 64];
    let audio_shape: [usize; 3] = [32, 2, 9];
    let video_shape: [usize; 4] = [24, 7, 4, 6];
    // 固定种子顺序生成三份输入，保证每次运行输入逐位一致。
    let mut rng = Lcg::new(0x1234_5678_9ABC_DEF0);
    let context = rng.fill(context_shape.iter().product());
    let audio = rng.fill(audio_shape.iter().product());
    let video = rng.fill(video_shape.iter().product());

    // 首步 sigma 来自 Schedule::uniform(2, 12, 3)；shift 12/3 为 bench 固定常数。
    let schedule = Schedule::uniform(2, 12.0, 3.0);
    let sigma = schedule.video[0];
    let (shift_video, shift_audio) = (12.0, 3.0);

    println!("主机参考基线，非 GPU 测量（性能口径对齐：预热 3 步 + 测 10 步）");
    println!(
        "fixture: {}；权重 {} 张量 / {} 字节；T=67；context {context_shape:?}、audio {audio_shape:?}、video {video_shape:?}；sigma {sigma}（Schedule::uniform(2, 12, 3) 首步）；shift 12/3（bench 固定常数）",
        fixture.display(),
        key_count,
        weight_bytes
    );

    // 预热 3 步：同一确定性输入，丢弃结果与耗时。
    for _ in 0..3 {
        dit.forward(
            &context,
            &video,
            video_shape,
            &audio,
            audio_shape,
            sigma,
            shift_video,
            shift_audio,
        )?;
    }

    // 测 10 步：单次前向为主机墙钟，单位 ms。
    let mut samples = Vec::with_capacity(10);
    for run in 0..10 {
        let start = Instant::now();
        let trace = dit.forward(
            &context,
            &video,
            video_shape,
            &audio,
            audio_shape,
            sigma,
            shift_video,
            shift_audio,
        )?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let non_finite = trace
            .video
            .iter()
            .chain(trace.audio.iter())
            .filter(|value| !value.is_finite())
            .count();
        println!("  第 {run} 次: {ms:.3} ms（非有限数 {non_finite}）");
        samples.push(ms);
    }
    println!(
        "中位数: {:.3} ms（10 次，预热 3 次已丢弃）",
        median(&samples)
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        // fixture 缺失或装载失败：打印原因并返回，不 panic。
        eprintln!("step bench 终止: {error}");
    }
}
