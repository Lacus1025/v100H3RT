//! 多步求解器对照路径。
//!
//! 按工作流定义核对的四个语义点：
//! - 首步：单步 Euler 起步 $x_1 = x_0 + \Delta\sigma_0\, v_0$；
//! - 中间步：用前一步速度历史做 σ 间隔加权二阶更新
//!   $$x_{i+1} = x_i + \Delta\sigma_i \left( v_i + \frac{\Delta\sigma_i}{2\,\Delta\sigma_{i-1}} \left( v_i - v_{i-1} \right) \right)$$
//!   （均匀步长时退化为二阶 Adams–Bashforth
//!   $x_i + \Delta\,(3v_i/2 - v_{i-1}/2)$）；
//! - 历史速度缓存：保存前若干步 v（深度 1/2）；video/audio 各自 σ 表但
//!   共享同一历史槽结构，按分支索引（`MultistepDriver`），历史不跨分支；
//! - 最后一步：可配回退单步 Euler（`final_single`）或二阶收尾。
//!
//! 本模块只提供求解器与对照测量入口：在闭式仿射场 `AffineField` 上与解析
//! 解和单步 Euler 对照，固定相对误差量级（f64 参考）。“以同质量减少前向
//! 次数”是的真实模型对照（benches/sampling.rs 给测量入口），此处
//! 不宣称等价。
//!
//! 单位：σ 无量纲；latent/velocity 为 host f32（生产语义），Euler 步与
//! `sampler::euler_step` 逐位一致，二阶修正项内部 f64 统计、f32 输出。

use crate::error::{Error, Result};
use crate::sampler::euler_step;

/// 多步求解器（单分支无状态执行入口）。
#[derive(Clone, Copy, Debug)]
pub struct MultistepSolver {
    /// 历史速度保留数（1 = 只用当前步 v，退化为 Euler；2 = 二阶差分）。
    history_depth: usize,
    /// 最后一步回退单步 Euler。
    final_single: bool,
}

impl MultistepSolver {
    /// 构造。
    ///
    /// 错误条件：history_depth ∉ {1, 2}
    /// 验证）。
    pub fn new(history_depth: usize, final_single: bool) -> Result<Self> {
        if history_depth < 1 || history_depth > 2 {
            return Err(Error::spec(format!(
                "history_depth {history_depth} 必须为 1 或 2（当前实现只支持一/二阶）"
            )));
        }
        Ok(Self {
            history_depth,
            final_single,
        })
    }

    /// 历史速度保留数。
    pub fn history_depth(&self) -> usize {
        self.history_depth
    }

    /// 最后一步是否回退单步 Euler。
    pub fn final_single(&self) -> bool {
        self.final_single
    }

    /// 跑完整轨迹（单分支）。
    ///
    /// `sigmas` 长 steps+1（起点 1、终点 0）；`velocity(step, x, sigma)` 为
    /// “模型”（闭式场或 `Dit::forward` 包装）。返回 (完整轨迹
    /// [x₀…x_steps], 模型调用次数 = steps，终点不调用)。
    /// 契约：`velocity` 返回与 `x0` 等长向量。
    pub fn run<F>(&self, x0: &[f32], sigmas: &[f32], mut velocity: F) -> (Vec<Vec<f32>>, usize)
    where
        F: FnMut(usize, &[f32], f32) -> Vec<f32>,
    {
        let steps = sigmas.len() - 1;
        let mut driver = MultistepDriver::new(self);
        let mut trajectory = Vec::with_capacity(steps + 1);
        trajectory.push(x0.to_vec());
        for step in 0..steps {
            let v = velocity(step, &trajectory[step], sigmas[step]);
            let next = driver.step_slot(0, step, steps, &trajectory[step], v, sigmas);
            trajectory.push(next);
        }
        (trajectory, steps)
    }
}

/// 双模态多步驱动：video/audio 各自 σ 表，历史槽共享结构（每分支一槽），
/// 按步号索引，历史不跨分支。
#[derive(Clone, Debug)]
pub struct MultistepDriver {
    history_depth: usize,
    final_single: bool,
    history: [Option<Vec<f32>>; 2],
}

impl MultistepDriver {
    /// 由求解器配置构造（空历史）。
    pub fn new(solver: &MultistepSolver) -> Self {
        Self {
            history_depth: solver.history_depth,
            final_single: solver.final_single,
            history: [None, None],
        }
    }

    /// 给定分支的单步更新（锁步：两分支同步步号，各调一次）。
    ///
    /// `total_steps` 用于判定最后一步；`sigmas` 为本分支 σ 表（长
    /// total_steps+1）；`v` 为本步速度（模型前向结果）。返回更新后的
    /// latent，并把 `v` 存入本分支历史槽。
    pub fn step(
        &mut self,
        branch: Branch,
        step: usize,
        total_steps: usize,
        x: &[f32],
        v: Vec<f32>,
        sigmas: &[f32],
    ) -> Vec<f32> {
        self.step_slot(branch as usize, step, total_steps, x, v, sigmas)
    }

    fn step_slot(
        &mut self,
        slot: usize,
        step: usize,
        total_steps: usize,
        x: &[f32],
        v: Vec<f32>,
        sigmas: &[f32],
    ) -> Vec<f32> {
        // 首步：单步 Euler 起步；最后一步可配回退单步。
        let single = step == 0 || (self.final_single && step + 1 == total_steps);
        let next = if !single && self.history_depth >= 2 {
            match self.history[slot].as_ref() {
                // 二阶 σ 间隔加权更新（f64 内部统计）。
                Some(prev_v) => {
                    let delta = sigmas[step + 1] as f64 - sigmas[step] as f64;
                    let delta_prev = sigmas[step] as f64 - sigmas[step - 1] as f64;
                    update_multistep(x, &v, prev_v, delta, delta_prev)
                }
                // 历史缺失（理论上首步后才可能缺）：安全回退单步 Euler。
                None => update_euler(x, &v, sigmas[step], sigmas[step + 1]),
            }
        } else {
            update_euler(x, &v, sigmas[step], sigmas[step + 1])
        };
        self.history[slot] = Some(v);
        next
    }
}

/// 双模态分支（历史槽索引）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Branch {
    Video = 0,
    Audio = 1,
}

/// 单步 Euler 更新：复用 `euler_step`，与其逐位一致（depth=1 时求解器
/// 退化为 Euler 基线）。
fn update_euler(x: &[f32], v: &[f32], sigma: f32, sigma_next: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    euler_step(&mut out, v, sigma, sigma_next);
    out
}

/// 二阶 σ 间隔加权更新：
/// $x + \Delta\sigma\,\big(v + \tfrac{\Delta\sigma}{2\,\Delta\sigma_{prev}}(v - v_{prev})\big)$。
fn update_multistep(x: &[f32], v: &[f32], prev_v: &[f32], delta: f64, delta_prev: f64) -> Vec<f32> {
    debug_assert_eq!(x.len(), v.len(), "latent 与速度必须等长");
    debug_assert_eq!(v.len(), prev_v.len(), "历史速度与当前速度必须等长");
    x.iter()
        .zip(v)
        .zip(prev_v)
        .map(|((&value, &slope), &prev_slope)| {
            let slope = slope as f64;
            let correction = delta / (2.0 * delta_prev) * (slope - prev_slope as f64);
            (value as f64 + delta * (slope + correction)) as f32
        })
        .collect()
}

/// 闭式仿射速度场（测试与基准用，可解析积分）。
///
/// $v(x, \sigma) = a\,x + k\,\sigma$（逐元素），ODE
/// $\mathrm{d}x/\mathrm{d}\sigma = a\,x + k\,\sigma$，解析解（自 σ₀ 出发，
/// $x(\sigma_0) = x_0$）：
/// $$x(\sigma) = k\left(-\frac{\sigma}{a} - \frac{1}{a^2}\right)
/// + e^{a(\sigma - \sigma_0)}\left(x_0 + k\left(\frac{\sigma_0}{a} + \frac{1}{a^2}\right)\right)$$
/// `a == 0` 退化为 $x(\sigma) = x_0 + k(\sigma^2 - \sigma_0^2)/2$。
#[derive(Clone, Copy, Debug)]
pub struct AffineField {
    /// 线性系数 a（dx/dσ = a·x + k·σ）。
    pub a: f64,
    /// σ 线性系数 k。
    pub k: f64,
}

impl AffineField {
    /// 本步速度（f32，生产语义）。
    pub fn velocity(&self, x: &[f32], sigma: f32) -> Vec<f32> {
        let sigma = sigma as f64;
        x.iter()
            .map(|&value| (self.a * value as f64 + self.k * sigma) as f32)
            .collect()
    }

    /// 解析解（f64 参考）。
    pub fn analytic(&self, x0: &[f64], sigma0: f64, sigma: f64) -> Vec<f64> {
        if self.a == 0.0 {
            return x0
                .iter()
                .map(|&value| value + 0.5 * self.k * (sigma * sigma - sigma0 * sigma0))
                .collect();
        }
        let inv_a = 1.0 / self.a;
        let growth = (self.a * (sigma - sigma0)).exp();
        x0.iter()
            .map(|&value| {
                let constant = value + self.k * (sigma0 * inv_a + inv_a * inv_a);
                self.k * (-sigma * inv_a - inv_a * inv_a) + growth * constant
            })
            .collect()
    }
}
