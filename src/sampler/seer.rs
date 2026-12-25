//! 特征外推。
//!
//! 用真实 σ 间隔做低阶差分外推：保存前 p 步速度，预测当前步——
//! - 一阶：$v_{pred} = v_{t-1}$；
//! - 二阶：
//!   $$v_{pred} = v_{t-1} + \frac{\Delta\sigma_{cur}}{\Delta\sigma_{prev}} \left( v_{t-1} - v_{t-2} \right)$$
//!   其中 $\Delta\sigma_{cur} = \sigma_t - \sigma_{t-1}$，
//!   $\Delta\sigma_{prev} = \sigma_{t-1} - \sigma_{t-2}$。
//!
//! 三条件任一触发即执行完整前向刷新：
//! 1. 历史不足（已存步数 < order）；
//! 2. 步长突变（相邻 σ 间隔比 $|\Delta\sigma_{cur}/\Delta\sigma_{prev}|$
//!    超过 `ratio_limit` 或其倒数，二阶才检查）；
//! 3. 不稳定（外推残差相对范数
//!    $\|v_{pred} - v_{t-1}\| / \max(\|v_{t-1}\|, 10^{-12})$ 超过
//!    `residual_limit`）。
//!
//! 预测值作为该步速度进入历史链（Use 后调用方仍需 `record`），误差累积
//! 由残差门控抑制。
//!
//! `ratio_limit`/`residual_limit` 未标定，外置配置；
//! `disabled()` 恒刷新，不启用外推。

use crate::error::{Error, Result};

/// 刷新原因。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SeerRefreshReason {
    /// 外推未启用。
    Disabled,
    /// 历史不足（已存步数 < order）。
    InsufficientHistory,
    /// 步长突变：相邻 σ 间隔比越阈。
    StepJump { ratio: f64 },
    /// 不稳定：外推残差相对范数越阈。
    Unstable { residual_rel: f64 },
}

/// 外推决策。
#[derive(Clone, Debug, PartialEq)]
pub enum SeerDecision {
    /// 直接采用外推值（本步不执行前向）。
    Use {
        /// 外推速度（f32）。
        predicted: Vec<f32>,
        /// 外推残差相对范数（f64）。
        residual_rel: f64,
    },
    /// 执行完整前向刷新。
    Refresh(SeerRefreshReason),
}

/// 低阶差分外推器。
#[derive(Clone, Debug)]
pub struct SeerPredictor {
    enabled: bool,
    /// 差分阶数（1 或 2）。
    order: usize,
    /// 步长突变阈值（≥ 1；相邻间隔比上限，同时约束其倒数）。
    ratio_limit: f64,
    /// 不稳定阈值（≥ 0；外推残差相对范数上限）。
    residual_limit: f64,
    /// 最近 order 个速度（旧 → 新）。
    velocities: Vec<Vec<f32>>,
}

impl SeerPredictor {
    /// 禁用：恒刷新。
    ///
    /// 错误条件：order ∉ {1, 2}。
    pub fn disabled(order: usize) -> Result<Self> {
        check_order(order)?;
        Ok(Self {
            enabled: false,
            order,
            ratio_limit: 1.0,
            residual_limit: 0.0,
            velocities: Vec::new(),
        })
    }

    /// 启用外推。
    ///
    /// 错误条件：order ∉ {1, 2}；ratio_limit 非有限或 < 1；residual_limit
    /// 非有限或为负。
    pub fn new(order: usize, ratio_limit: f64, residual_limit: f64) -> Result<Self> {
        check_order(order)?;
        if !ratio_limit.is_finite() || ratio_limit < 1.0 {
            return Err(Error::spec(format!(
                "ratio_limit {ratio_limit} 必须为有限且 ≥ 1"
            )));
        }
        if !residual_limit.is_finite() || residual_limit < 0.0 {
            return Err(Error::spec(format!(
                "residual_limit {residual_limit} 必须为有限非负数"
            )));
        }
        Ok(Self {
            enabled: true,
            order,
            ratio_limit,
            residual_limit,
            velocities: Vec::new(),
        })
    }

    /// 预测当前步速度。
    ///
    /// `sigma_cur/sigma_prev/sigma_prev2` 为当前及前两步 σ（真实网格值，
    /// 二阶需要 prev2，一阶可传任意有限值）。
    ///
    /// 检查顺序：未启用 → 历史不足 → 步长突变（二阶）→ 外推 → 不稳定。
    pub fn predict(&self, sigma_cur: f64, sigma_prev: f64, sigma_prev2: f64) -> SeerDecision {
        if !self.enabled {
            return SeerDecision::Refresh(SeerRefreshReason::Disabled);
        }
        if self.velocities.len() < self.order {
            return SeerDecision::Refresh(SeerRefreshReason::InsufficientHistory);
        }
        let latest = &self.velocities[self.velocities.len() - 1];
        if self.order == 2 {
            let delta_cur = sigma_cur - sigma_prev;
            let delta_prev = sigma_prev - sigma_prev2;
            if delta_cur == 0.0 || delta_prev == 0.0 {
                // σ 非严格单调（间隔为 0）：视为步长突变。
                return SeerDecision::Refresh(SeerRefreshReason::StepJump {
                    ratio: f64::INFINITY,
                });
            }
            let ratio = (delta_cur / delta_prev).abs();
            if ratio > self.ratio_limit || ratio < 1.0 / self.ratio_limit {
                return SeerDecision::Refresh(SeerRefreshReason::StepJump { ratio });
            }
            let previous = &self.velocities[self.velocities.len() - 2];
            let scale = delta_cur / delta_prev;
            let predicted: Vec<f32> = latest
                .iter()
                .zip(previous)
                .map(|(&newer, &older)| {
                    let newer = newer as f64;
                    (newer + scale * (newer - older as f64)) as f32
                })
                .collect();
            let residual_rel = relative_norm(&predicted, latest);
            if residual_rel > self.residual_limit {
                return SeerDecision::Refresh(SeerRefreshReason::Unstable { residual_rel });
            }
            return SeerDecision::Use {
                predicted,
                residual_rel,
            };
        }
        // 一阶：直接沿用前一步速度（无 σ 间隔，无步长检查）。
        SeerDecision::Use {
            predicted: latest.clone(),
            residual_rel: 0.0,
        }
    }

    /// 记录本步速度（刷新后 = 模型前向结果；Use 后 = 外推值）。
    /// 历史只保留最近 order 个。
    pub fn record(&mut self, velocity: Vec<f32>) {
        self.velocities.push(velocity);
        if self.velocities.len() > self.order {
            self.velocities.remove(0);
        }
    }

    /// 已存历史步数。
    pub fn history_len(&self) -> usize {
        self.velocities.len()
    }
}

fn check_order(order: usize) -> Result<()> {
    if order < 1 || order > 2 {
        return Err(Error::spec(format!(
            "order {order} 必须为 1 或 2（当前实现只支持一/二阶差分）"
        )));
    }
    Ok(())
}

/// 外推残差相对范数：‖a − b‖ / max(‖b‖, 1e-12)（f64）。
fn relative_norm(predicted: &[f32], reference: &[f32]) -> f64 {
    let (mut numerator, mut denominator) = (0.0f64, 0.0f64);
    for (p, r) in predicted.iter().zip(reference.iter()) {
        let diff = *p as f64 - *r as f64;
        numerator += diff * diff;
        denominator += (*r as f64) * (*r as f64);
    }
    numerator.sqrt() / denominator.sqrt().max(1e-12)
}
