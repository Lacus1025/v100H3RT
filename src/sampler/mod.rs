//! 调度与积分＋ 少步采样与跨步缓存。
//!
//! `Schedule` / `euler_step` 保持公开 API
//! 均匀基础网格 linspace(1, 0, steps + 1) 上对音视频分别施加 shift：
//! sigma_m,i = time_shift_sigma(1 − i/steps, 1, s_m)，i = 0..=steps，
//! 元素为 sigma，终点 sigma = 0，终点不再调用模型。
//!
//! Euler 步：x += (sigma_next − sigma) · v，逐元素；两路速度来自同一次
//! 前向，更新前不能覆盖另一分支仍需读取的数据。
//!
//! 子模块（F 组，全部主机侧，默认构建无 CUDA、无服务器路径、无外部 crate）：
//! - `sigma_grid`：显式蒸馏网格与双路 shift 映射，强制时间点校验；
//! - `turbo`：四款目标机 Turbo 4/8 步完整预设、前向次数报告、预设切换
//!   refiner 代次；
//! - `multistep`：多步求解器对照路径
//!   一步可配）与闭式仿射速度场（测试/基准）；
//! - `modulation`：调制输入变化累计门控（TeaCache 思路）与可复用残差
//!   缓存；
//! - `first_block`：First Block Cache 四卡统一决策钩子与 reduction id
//!   协议；
//! - `block_group`：块组中段残差缓存
//!   字节上限）；
//! - `seer`：真实 σ 间隔的低阶差分外推（TaylorSeer 思路）；
//! - `cfg`：正负 CFG 两路批量/分段计划与分支条件/缓存隔离。
//!
//! 约束：
//! - steps ≥ 1（CLI 保证正数）；latent 与 velocity 等长，zip 以短者为准。
//! - 只做 FP16 主路径；主机参考用 f32，关键统计（相对范数、累计变化、间隔
//!   比）用 f64；本组模块是规划/主机参考，不提供生产 CPU 回退语义。
//! - 未标定的阈值、网格、强度示例一律外置为配置并标注“未标定， 采集”；
//!   不得据此宣称速度或质量收益。
//! - 的实际批量前向执行接引擎，此处只给计划与隔离语义。

pub mod block_group;
pub mod cfg;
pub mod cfg_runtime;
pub mod first_block;
pub mod hooks;
pub mod modulation;
pub mod multistep;
pub mod seer;
pub mod sigma_grid;
pub mod turbo;

use crate::dit::timestep::time_shift_sigma;

/// 音视频 sigma 序列，共享同一未 shift 网格，元素 i = 0..=steps，终点 0。
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

impl Schedule {
    /// 每步 i 的 sigma = time_shift_sigma(1 − i/steps, 1, shift)，分别生成两路。
    pub fn uniform(steps: usize, shift_video: f32, shift_audio: f32) -> Self {
        let branch = |shift: f32| {
            (0..=steps)
                .map(|index| time_shift_sigma(1.0 - index as f32 / steps as f32, 1.0, shift))
                .collect()
        };
        Self {
            video: branch(shift_video),
            audio: branch(shift_audio),
        }
    }

    /// 模型调用步数，video.len() − 1。
    pub fn steps(&self) -> usize {
        self.video.len() - 1
    }
}

/// 一步 Euler：x ← x + (sigma_next − sigma)·v，v 为流速度。
pub fn euler_step(latent: &mut [f32], velocity: &[f32], sigma: f32, sigma_next: f32) {
    let delta = sigma_next - sigma;
    for (value, &slope) in latent.iter_mut().zip(velocity) {
        *value += delta * slope;
    }
}
