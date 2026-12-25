//! 注意力主机参考基准（A 组）。
//!
//! **主机参考测量，非 GPU 证据， 对照真实内核**：本基准测的是
//! `attention::dense_reference`（f64 内部）与 `flash::flash_reference` /
//! `split_kv_reference`（f32 块逻辑）在 Mac CPU 上的墙钟，不得当作
//! 4×V100 的耗时证据。GPU 基准需 `--features sm70`、已构建的
//! `libh3rt_sm70.so` 与空闲卡。
//!
//! 口径：T ∈ {256, 1024}、heads = 4
//! head_dim = 128；dense / flash / split_kv(segments=4) 各预热 3 次 +
//! 测 10 次，`v100h3rt::metrics::median` 取中位数打印 ms。
//! 合成输入 LCG 固定种子自包含，不依赖 fixture。

use std::time::Instant;

use v100h3rt::metrics::median;
use v100h3rt::ops::attention::{AttentionBackend, attention_reference};

/// LCG 固定种子生成器（确定性合成输入用），风格同 benches/step.rs。
struct Lcg(u64);

impl Lcg {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self) -> f32 {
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

/// 预热 3 次 + 测 10 次，返回中位数 ms。
fn time_median_ms(mut run: impl FnMut()) -> f64 {
    for _ in 0..3 {
        run();
    }
    let mut samples = Vec::with_capacity(10);
    for i in 0..10 {
        let start = Instant::now();
        run();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        println!("  第 {i} 次: {ms:.3} ms");
        samples.push(ms);
    }
    median(&samples)
}

fn main() {
    let heads = 4usize;
    let head_dim = v100h3rt::ops::attention::HEAD_DIM;
    let scale = 1.0 / (head_dim as f64).sqrt();

    println!(
        "注意力主机参考基准：非 GPU 证据（待在目标机对照真实内核）；heads={heads}、head_dim={head_dim}、scale=1/√128；每后端预热 3 + 测 10 取中位数"
    );

    for tokens in [256usize, 1024usize] {
        let n = tokens * heads * head_dim;
        let mut rng = Lcg::new(0xa11a11a1c0ffee00 ^ (tokens as u64));
        let q = rng.fill(n);
        let k = rng.fill(n);
        let v = rng.fill(n);

        let backends: [(&str, AttentionBackend); 3] = [
            ("dense", AttentionBackend::Dense),
            ("flash", AttentionBackend::Flash),
            (
                "split_kv(segments=4)",
                AttentionBackend::SplitKv { segments: 4 },
            ),
        ];
        for (name, backend) in &backends {
            let tokens = tokens;
            println!("T={tokens}：{name}");
            let ms = time_median_ms(|| {
                let _ = attention_reference(&q, &k, &v, tokens, heads, backend, scale);
            });
            println!("  中位数: {ms:.3} ms（10 次，预热 3 次已丢弃）");
        }
    }
}
