//! 稀疏注意力稀疏注意力——块选择路由开销基准。
//!
//! **主机测量，非 GPU 证据**：本基准测的是 `sparse::route`
//! 与 `mass::select`在 Mac CPU 上的**块选择路由**墙钟
//! 阈值/预算判定、选块列表构造），不含稀疏注意力执行（`execute_host`），
//! 不得当作 4×V100 的路由或算子耗时证据。GPU 侧证据需与
//! S0 内核集成测试。
//!
//! 口径：T ∈ {1024, 4096}、heads = 4、head_dim = 128（同
//! `attention::HEAD_DIM`）；每方法预热 3 次 + 测 10 次，
//! `v100h3rt::metrics::median` 取中位数打印 µs。同时打印实际所选块
//! 比例
//! `MassStats::ratio`）， 另打印池化补偿项占比（未选非空键块占比
//! = 1 − 所选比例，本规模 T 为块长 64 的整数倍、无空块）。
//!
//! 配置取各方法文档化默认值/测试固定值，不发明新参数语义
//! - Sol：`tau = 1.0`，块长 `SOL_BLOCK = 64`
//!   条件前缀 sink 恒选（`condition_queries_dense = true`）；
//! - SLA：`SlaConfig::default()`
//!   末步稠密），步 0 / 共 4 步；
//! - 窗口：`WindowConfig::default()`
//!   奇层平移、首尾各 1 帧锚点），层 0，视频网格 8×8 patch；
//! - Top-K：`TopKConfig::default()`（远端 k=8、线性邻域半径 1、保留条件）；
//! - Mass：`MassConfig::default()`（q=0.9、预算 [2,16]、保留条件）。
//!
//! 合成 Q/K 用 LCG 固定种子自包含生成（风格同 benches/attention.rs，
//! 不依赖 fixture）。确定性：同种子同输出数值。不读网络/文件，不接触
//! GPU 与 CUDA。

use std::time::Instant;

use v100h3rt::dit::layout::PackedLayout;
use v100h3rt::metrics::median;
use v100h3rt::ops::attention::HEAD_DIM;
use v100h3rt::ops::sparse::mass::{MassConfig, select as mass_select};
use v100h3rt::ops::sparse::runner::audit_device_plan;
use v100h3rt::ops::sparse::sla::SlaConfig;
use v100h3rt::ops::sparse::topk::TopKConfig;
use v100h3rt::ops::sparse::window::WindowConfig;
use v100h3rt::ops::sparse::{RouteContext, SparseMethod, TileMap, route};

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

/// 预热 + 测量，返回中位数 µs（打印每次样本）。
fn time_median_us(mut run: impl FnMut(), warmups: usize, samples: usize) -> f64 {
    for _ in 0..warmups {
        run();
    }
    let mut values = Vec::with_capacity(samples);
    for i in 0..samples {
        let start = Instant::now();
        run();
        let us = start.elapsed().as_secs_f64() * 1e6;
        println!("  第 {i} 次: {us:.1} µs");
        values.push(us);
    }
    median(&values)
}

/// 序列布局：text = T/16、audio = T/32 帧（T/16 token）→ 条件前缀
/// T/8；视频段 7T/8 token = 帧数 × 8 × 8（latent 16×16）。
fn layout_for(tokens: usize) -> (PackedLayout, [usize; 3]) {
    let text = tokens / 16;
    let audio_frames = tokens / 32;
    let frames = (tokens - text - 2 * audio_frames) / 64;
    (
        PackedLayout::build(text, frames, 16, 16, audio_frames).unwrap(),
        [frames, 8, 8],
    )
}

fn main() {
    let heads = 4usize;
    let dim = HEAD_DIM; // 128
    let scale = 1.0 / (dim as f64).sqrt();
    let block = 64usize; // SOL_BLOCK / SLA / 线性块统一块长

    println!(
        "E 组块选择路由开销基准：主机测量，非 GPU 证据（待在目标机对照真实内核）；\
         heads={heads}、head_dim={dim}、块长={block}；每方法预热 3 + 测 10 取中位数"
    );

    for tokens in [1024usize, 4096usize] {
        let (layout, grid) = layout_for(tokens);
        let prefix = tokens / 8;
        let tiles = TileMap::linear(tokens, block, prefix).unwrap();
        let video_tiles = TileMap::video(&layout, grid, [1, 2, 2], 32).unwrap();

        let mut rng = Lcg::new(0x50405_000_0000u64 ^ (tokens as u64));
        let n = tokens * heads * dim;
        let q = rng.fill(n);
        let k = rng.fill(n);

        println!(
            "T={tokens}：前缀 {prefix}（{} 块）、总块 {}、视频网格 {grid:?}（窗口 {} 块）",
            prefix.div_ceil(block),
            tiles.blocks(),
            video_tiles.blocks()
        );

        // Sol-Attn：统计阈值选路 + 池化补偿（块粒度）。
        let ctx = RouteContext::new(&q, &k, &tiles, &layout, heads, dim, scale as f32);
        let sel = route(&SparseMethod::Sol { tau: 1.0 }, &ctx).unwrap();
        let ratio = sel.ratio();
        println!("Sol（tau=1.0，Pooled 补偿）：");
        let us = time_median_us(
            || {
                let _ = route(&SparseMethod::Sol { tau: 1.0 }, &ctx);
            },
            3,
            10,
        );
        println!(
            "  中位 {us:.1} µs；所选块比例 {ratio:.4}；池化补偿项占比 {:.4}（= 1 − 所选比例，无空块）",
            1.0 - ratio
        );
        // E 组执行前设备计划开销（主机元数据构造：TileMap/选块 CSR/valid
        // mask；仍为主机测量，不含 CUDA H2D/内核，不是 GPU 证据）。
        let plan_us = time_median_us(
            || {
                let audit = audit_device_plan(&tiles, &sel, tokens, heads).unwrap();
                std::hint::black_box(audit);
            },
            3,
            10,
        );
        let plan_audit = audit_device_plan(&tiles, &sel, tokens, heads).unwrap();
        println!(
            "  SM70 设备计划（选块 CSR/TileMap/valid mask，主机构造）中位 {plan_us:.1} µs；选中项 {}、池化项 {}、有效 token {}",
            plan_audit.selected_entries, plan_audit.pooled_entries, plan_audit.valid_tokens
        );

        // SLA：默认步表步 0/共 4 步 = 稀疏步。
        let mut ctx_sla = RouteContext::new(&q, &k, &tiles, &layout, heads, dim, scale as f32);
        ctx_sla.step = 0;
        ctx_sla.steps = 4;
        let sla_method = SparseMethod::Sla {
            config: SlaConfig::default(),
        };
        let sel = route(&sla_method, &ctx_sla).unwrap();
        let ratio = sel.ratio();
        println!("SLA（默认配置，步 0/4 稀疏步，局部 ±2 + 条件/音频保护）：");
        let us = time_median_us(
            || {
                let _ = route(&sla_method, &ctx_sla);
            },
            3,
            10,
        );
        println!("  中位 {us:.1} µs；所选块比例 {ratio:.4}");

        // 三维滑动窗口：默认窗口（块 1×2×2、边距 [2,8,8]、层 0）。
        let ctx_win = RouteContext::new(&q, &k, &video_tiles, &layout, heads, dim, scale as f32);
        let win_cfg = WindowConfig::default();
        let sel = route(&SparseMethod::Window { config: win_cfg }, &ctx_win).unwrap();
        let ratio = sel.ratio();
        println!("三维滑窗（默认配置，层 0，窗口 + 首尾锚点）：");
        let us = time_median_us(
            || {
                let _ = route(&SparseMethod::Window { config: win_cfg }, &ctx_win);
            },
            3,
            10,
        );
        println!("  中位 {us:.1} µs；所选块比例 {ratio:.4}");

        // 动态 Top-K：默认（远端 k=8、线性邻域半径 1、保留条件）。
        let ctx = RouteContext::new(&q, &k, &tiles, &layout, heads, dim, scale as f32);
        let topk_cfg = TopKConfig::default();
        let sel = route(&SparseMethod::TopK { config: topk_cfg }, &ctx).unwrap();
        let ratio = sel.ratio();
        println!("动态 Top-K（默认配置，k=8、邻域半径 1）：");
        let us = time_median_us(
            || {
                let _ = route(&SparseMethod::TopK { config: topk_cfg }, &ctx);
            },
            3,
            10,
        );
        println!("  中位 {us:.1} µs；所选块比例 {ratio:.4}");

        // 累计概率质量：默认（q=0.9、预算 [2,16]、保留条件，token 粒度）。
        let mass_cfg = MassConfig::default();
        let (_, stats) = mass_select(&ctx, &mass_cfg).unwrap();
        println!("累计概率质量（默认配置，q=0.9、预算 [2, 16]，token 粒度）：");
        let us = time_median_us(
            || {
                let _ = mass_select(&ctx, &mass_cfg);
            },
            3,
            10,
        );
        println!(
            "  中位 {us:.1} µs；所选块比例（MassStats）{}；每行块数 min/mean/max = {}/{:.1}/{}（at_min/at_max = {}/{}，预算含条件 {} 块）",
            stats.ratio,
            stats.min_row_blocks,
            stats.mean_row_blocks,
            stats.max_row_blocks,
            stats.at_min,
            stats.at_max,
            tiles.prefix_tiles
        );
    }
}
