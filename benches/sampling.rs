//! 少步采样求解器对照基准（F 组机制测量）。
//!
//! 固定“模型” = 闭式仿射速度场 $v(x, \sigma) = a\,x + k\,\sigma$（可解析
//! 积分，见 `sampler::multistep::AffineField`）。对比 uniform Euler 4 步 /
//! 8 步与 multistep 4 步 / 8 步（最后一步回退单步）的轨迹终点偏差（对
//! f64 解析解）与前向次数，打印每次 ms 与中位数（复用 `metrics::median`
//! 与 LCG 风格，口径对齐 benches/step.rs：预热 3 次 + 测 10 次）。
//!
//! 注意：主机闭式场测量，仅测求解器机制（轨迹更新成本），非 GPU/真实模型
//! 证据；“以同质量减少前向次数”需对照真实前向，本基准不宣称等价
//! 或加速收益。
//!
//! 输入：LCG 固定种子生成 64 维 f32 初始 latent；σ 表为均匀降序 1→0
//! （n+1 点，终点 0 不调用模型）。

use std::time::Instant;

use v100h3rt::metrics::median;
use v100h3rt::sampler::euler_step;
use v100h3rt::sampler::multistep::{AffineField, MultistepSolver};

/// LCG 固定种子生成器（确定性合成输入用，与 benches/step.rs 同风格）。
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
}

fn uniform_sigmas(steps: usize) -> Vec<f32> {
    (0..=steps)
        .map(|index| 1.0 - index as f32 / steps as f32)
        .collect()
}

fn run_euler(x0: &[f32], sigmas: &[f32], field: &AffineField) -> Vec<f32> {
    let mut latent = x0.to_vec();
    for step in 0..sigmas.len() - 1 {
        let velocity = field.velocity(&latent, sigmas[step]);
        euler_step(&mut latent, &velocity, sigmas[step], sigmas[step + 1]);
    }
    latent
}

fn run_multistep(
    x0: &[f32],
    sigmas: &[f32],
    field: &AffineField,
    solver: &MultistepSolver,
) -> Vec<f32> {
    let (mut trajectory, _) = solver.run(x0, sigmas, |_, x, sigma| field.velocity(x, sigma));
    trajectory.pop().expect("轨迹长 steps + 1，终点必然存在")
}

fn relative_l2(actual: &[f32], reference: &[f64]) -> f64 {
    let num: f64 = actual
        .iter()
        .zip(reference)
        .map(|(&value, &ref_value)| (value as f64 - ref_value).powi(2))
        .sum();
    let den: f64 = reference
        .iter()
        .map(|&ref_value| ref_value * ref_value)
        .sum();
    (num / den).sqrt()
}

/// 预热 3 次 + 测 10 次，返回每次 ms。
fn time_ms(mut run: impl FnMut() -> Vec<f32>) -> Vec<f64> {
    for _ in 0..3 {
        run();
    }
    (0..10)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect()
}

fn main() {
    let field = AffineField { a: 0.6, k: 1.0 };
    let mut rng = Lcg::new(0xF3E1_5EED);
    let dim = 64;
    let x0: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let x0_reference: Vec<f64> = x0.iter().map(|&value| value as f64).collect();

    for steps in [4usize, 8] {
        let sigmas = uniform_sigmas(steps);
        let exact = field.analytic(&x0_reference, sigmas[0] as f64, sigmas[steps] as f64);
        let solver = MultistepSolver::new(2, true).expect("multistep 求解器");

        let euler_times = time_ms(|| run_euler(&x0, &sigmas, &field));
        let multistep_times = time_ms(|| run_multistep(&x0, &sigmas, &field, &solver));

        let euler_end = run_euler(&x0, &sigmas, &field);
        let multistep_end = run_multistep(&x0, &sigmas, &field, &solver);
        let euler_error = relative_l2(&euler_end, &exact);
        let multistep_error = relative_l2(&multistep_end, &exact);

        println!("[sampling] 闭式仿射场 steps = {steps}，前向次数 = {steps}（终点 0 不调用模型）");
        println!(
            "[sampling] euler     每次 ms: [{}]，中位数 {:.4} ms，终点相对误差 {:.3e}",
            euler_times
                .iter()
                .map(|ms| format!("{ms:.3}"))
                .collect::<Vec<_>>()
                .join(", "),
            median(&euler_times),
            euler_error
        );
        println!(
            "[sampling] multistep 每次 ms: [{}]，中位数 {:.4} ms，终点相对误差 {:.3e}",
            multistep_times
                .iter()
                .map(|ms| format!("{ms:.3}"))
                .collect::<Vec<_>>()
                .join(", "),
            median(&multistep_times),
            multistep_error
        );
    }

    // “以同质量减少前向次数”测量入口：8 次前向 multistep vs 16 次前向
    // Euler（主机闭式场对照，非真实模型证据）。
    let sigmas8 = uniform_sigmas(8);
    let sigmas16 = uniform_sigmas(16);
    let exact = field.analytic(&x0_reference, 1.0, 0.0);
    let solver = MultistepSolver::new(2, true).expect("multistep 求解器");
    let ms8_error = relative_l2(&run_multistep(&x0, &sigmas8, &field, &solver), &exact);
    let euler16_error = relative_l2(&run_euler(&x0, &sigmas16, &field), &exact);
    println!(
        "[sampling] 前向次数对照：multistep 8 次前向终点相对误差 {:.3e} vs euler 16 次前向 {:.3e}",
        ms8_error, euler16_error
    );
}
