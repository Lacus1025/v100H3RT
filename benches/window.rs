//! 长视频分窗生成——主机侧规划与融合基准（harness = false）。
//!
//! **主机测量，非 GPU 证据**：本基准测的是 `pipeline::window` 的规划构建、
//! 噪声全局索引、融合权重与 `assemble` 融合在 Mac CPU 上的墙钟，不得当作
//! 4×V100 的生成耗时/显存证据。GPU 侧证据需与真实内核/执行器集成测试
//!
//! 规模（长视频 10 分钟）：24 fps / 14400 帧、画布 1280×704（720 不是 32
//! 的倍数无法成 Grid，取最近的合法画布 704）→ `Grid::target` 向上对齐
//! k=ceil(14395/17)=847：F=14404、T_v=4237、T_a=24007；latent 空间
//! 44×80。每窗最大 latent 预算 max_t=252（T_w=252、F_w=855）、overlap=12
//! → 步长 240 → 18 窗（含尾窗）。视频 latent C_v=24、音频 C_a=32。
//!
//! 口径（风格对齐 benches/attention.rs）：LCG 固定种子合成输入自包含，
//! 不依赖 fixture；每窗 latent 按窗切片填充一次（零拷贝借用），窗口噪声
//! 与 `assemble` 为 ms 级、各预热 2 + 测 5 控制总墙钟，规划/权重为 µs 级、
//! 各预热 3 + 测 10；`v100h3rt::metrics::median` 取中位数；融合吞吐 =
//! 输出 f32 字节数 / 中位时间（GB = 1e9）。

use std::time::Instant;

use v100h3rt::metrics::median;
use v100h3rt::pipeline::Grid;
use v100h3rt::pipeline::window::{WindowPlan, assemble, noise_window, window_weights};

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

/// 预热 + 测量，返回中位数 µs（µs 级操作用；打印每次样本）。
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

/// 预热 + 测量，返回中位数 ms（ms 级操作用；打印每次样本）。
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
    let width = 1280usize;
    let height = 704usize;
    let frames_req = 14_400usize; // 10 分钟 @ 24 fps
    let grid = Grid::target(width, height, frames_req).unwrap();
    let (latent_h, latent_w) = (height / 16, width / 16);
    let max_t = 252usize; // 每窗最大 latent 帧预算（T_w=252、F_w=855）
    let overlap = 12usize; // 步长 = 240（≡0 mod 5）
    let c_v = 24usize;
    let c_a = 32usize;
    let seed = 0xF100C0Ffee000001u64;

    let plan = WindowPlan::build(grid, latent_h, latent_w, max_t, overlap).unwrap();
    let window_count = plan.window_count();
    println!(
        "分窗规划/融合基准：主机测量，非 GPU 证据；{width}×{height} / {frames_req} 帧 → \
         Grid(F={}, T_v={}, T_a={})、latent {}×{}；max_t={max_t}、overlap={overlap} → {} 窗",
        grid.frames, grid.video_t, grid.audio_t, latent_h, latent_w, window_count
    );

    // 各窗 latent 形状（行主序 [C, T_w, H/16, W/16] / [Ca, 2, S_w]）。
    let window_shapes: Vec<([usize; 4], [usize; 3])> = plan
        .windows()
        .iter()
        .map(|window| {
            (
                [c_v, window.latent_frames, latent_h, latent_w],
                [c_a, 2, window.audio_end - window.audio_start],
            )
        })
        .collect();

    // 合成各窗 latent（LCG 固定种子，一次性填充；后续全部零拷贝借用）。
    let mut rng = Lcg::new(seed);
    let window_data: Vec<(Vec<f32>, Vec<f32>)> = window_shapes
        .iter()
        .map(|(video_shape, audio_shape)| {
            (
                rng.fill(video_shape.iter().product::<usize>()),
                rng.fill(audio_shape.iter().product::<usize>()),
            )
        })
        .collect();
    let windows: Vec<(&[f32], &[f32])> = window_data
        .iter()
        .map(|(video, audio)| (video.as_slice(), audio.as_slice()))
        .collect();

    // 1) 规划构建（µs）。
    let plan_us = time_median_us(
        || {
            let _ = WindowPlan::build(grid, latent_h, latent_w, max_t, overlap).unwrap();
        },
        3,
        10,
    );
    println!(
        "规划构建：中位 {plan_us:.1} µs（每窗摊销 {:.2} µs/窗，共 {} 窗）",
        plan_us / window_count as f64,
        window_count
    );

    // 2) 融合权重（µs）。
    let weights = window_weights(&plan, &[]).unwrap();
    let weights_us = time_median_us(
        || {
            let _ = window_weights(&plan, &[]);
        },
        3,
        10,
    );
    println!("融合权重（视频+音频全网格）：中位 {weights_us:.1} µs");

    // 3) 单窗噪声（全局索引；ms 级，预热 2 + 测 5 控制总墙钟）。
    let first = window_shapes[0];
    let noise_ms = time_median_ms(
        || {
            let _ = noise_window(&plan, 0, seed, first).unwrap();
        },
        2,
        5,
    );
    let noise_elements = first.0.iter().product::<usize>() + first.1.iter().product::<usize>();
    println!("单窗噪声（全局索引，{noise_elements} 元素）：中位 {noise_ms:.3} ms");

    // 4) assemble 融合（ms 级；吞吐 = 输出 f32 字节 / 中位时间，GB = 1e9）。
    let (video_weights, audio_weights) = &weights;
    let assemble_ms = time_median_ms(
        || {
            let _ = assemble(&plan, (video_weights, audio_weights), &windows).unwrap();
        },
        2,
        5,
    );
    let output_elements = c_v * grid.video_t * latent_h * latent_w + c_a * 2 * grid.audio_t;
    let throughput_gbs = (output_elements * 4) as f64 / (assemble_ms / 1e3) / 1e9;
    println!(
        "assemble 融合（{} 窗 → 完整 latent {} 元素）：中位 {assemble_ms:.3} ms、吞吐 {throughput_gbs:.2} GB/s",
        window_count, output_elements
    );
}
