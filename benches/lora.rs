//! 加载期分卡 LoRA 融合成本基准（`fuse_rank` 四 rank）。
//!
//! **主机测量，非 GPU 证据**：本基准测的是 `lora::fuse::fuse_rank`
//! （$W'_r = W_r + g\,BA$，FP32 累加后转 FP16）在 Mac CPU 上的加载期
//! 融合墙钟，不得当作 4×V100 的装载耗时证据。GPU 侧装载/传输证据需
//! 集成测试。
//!
//! 规模：合成小底模 hidden = 512、ffn = 1024、inner = 512（4 头 × 128
//! 维，与 A 组基准同构小规格）；目标取主干块 0 的 qkv_proj / out_proj /
//! fc1 / fc2 四类；合成 LoRA rank r ∈ {16, 64}，$g = 1$
//! （`Scaling::Baked`，`fuse_rank` 公开签名直接吃 A/B 切片，无需
//! catalog/指纹结构——按 tests/lora.rs 的构造方式最小化构造）。
//!
//! 口径：每 (目标, rank) 预热 3 次 + 测 10 次，
//! `v100h3rt::metrics::median` 取中位数打印 ms；近似 FLOPs 按
//! $2\cdot\text{nnz}_{BA}$ 口径——每 rank 只形成自己的一片，$BA$ 稠密，
//! 故 nnz 取该片元素数（rows×cols），为**估算**，不是实际 MAC 计数
//! （实际内层循环为 rows×cols×r 次乘加）。LCG 固定种子自包含生成，
//! 不依赖 fixture；确定性：同种子同输出数值。不读网络/文件，不接触
//! GPU 与 CUDA。

use std::time::Instant;

use v100h3rt::lora::Scaling;
use v100h3rt::lora::fuse::{ShardSpec, fuse_rank};
use v100h3rt::lora::parse::{Proj, Target};
use v100h3rt::metrics::median;
use v100h3rt::weights::load::f32_to_f16_bits;

/// LCG 固定种子生成器（确定性合成输入用），风格同 benches/attention.rs。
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

/// 预热 + 测量，返回中位数 ms（打印每次样本）。
fn time_median_ms(mut run: impl FnMut(), warmups: usize, samples: usize) -> f64 {
    for _ in 0..warmups {
        run();
    }
    let mut values = Vec::with_capacity(samples);
    for i in 0..samples {
        let start = Instant::now();
        run();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        println!("  第 {i} 次: {ms:.3} ms");
        values.push(ms);
    }
    median(&values)
}

fn main() {
    // 小底模：hidden 512、inner 512（4×128 同构）、ffn 1024，TP4 可整除。
    let spec = ShardSpec::new(512, 512, 1024).unwrap();
    let targets: [(Proj, &str); 4] = [
        (Proj::QkvProj, "qkv_proj"),
        (Proj::OutProj, "out_proj"),
        (Proj::Fc1, "fc1"),
        (Proj::Fc2, "fc2"),
    ];

    println!(
        "加载期分卡 LoRA 融合成本基准：主机测量，非 GPU 证据；\
         hidden=512、inner=512（4×128）、ffn=1024；r ∈ {{16, 64}}、g=1（Baked）；\
         每 (目标, rank) 预热 3 + 测 10 取中位数"
    );

    for rank_lora in [16usize, 64usize] {
        for (proj, label) in &targets {
            let target = Target::main(0, *proj).unwrap();
            let (n, k) = spec.global(&target);
            let (rows, cols) = spec.per_rank_shape(&target);
            let per_rank = rows * cols;
            let flops_est = 2.0 * per_rank as f64; // 2·nnz_BA 估算（每 rank 一片）

            let mut rng = Lcg::new(0x4d30a_f00d ^ ((rank_lora * 65536 + n) as u64));
            let a = rng.fill(rank_lora * k);
            let b = rng.fill(n * rank_lora);
            let bases: Vec<Vec<u16>> = (0..4)
                .map(|_| {
                    rng.fill(per_rank)
                        .iter()
                        .map(|&x| f32_to_f16_bits(x))
                        .collect()
                })
                .collect();

            println!(
                "r={rank_lora}：{label}（全局 {n}×{k}，每 rank {rows}×{cols}）：近似 FLOPs = 2·nnz_BA ≈ {flops_est:.3e}（估算，非实际 MAC 计数）"
            );
            for rank in 0..4 {
                let us_base = &bases[rank];
                println!("  rank {rank}：");
                let ms = time_median_ms(
                    || {
                        let _ =
                            fuse_rank(&spec, us_base, &a, &b, &target, rank, 1.0, Scaling::Baked);
                    },
                    3,
                    10,
                );
                println!("  中位 {ms:.3} ms（10 次，预热 3 次已丢弃）");
            }
        }
    }
}
