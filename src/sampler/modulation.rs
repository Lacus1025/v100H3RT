//! 调制输入变化累计门控与可复用残差缓存。
//!
//! 思路：每步计算“调制输入变化量”（时间嵌入/调制表相对上一步的相对
//! 变化）并累计；累计量 < 阈值时可复用上一主干残差（跳过本次前向），否则
//! 执行前向并清零累计。
//!
//! H3 的阈值按本项目单独采集和拟合——本模块只实现“累计 + 门控 + 阈值外
//! 置”机制：
//! - 阈值默认关闭（`ModulationGate::disabled()`，不启用跳过）；
//! - 采集模式：记录每步累计量序列，`take_record()` 返回 Vec（不落盘），供
//!   拟合；
//! - 不直接抄用其他模型系数：本模块不含任何硬编码阈值系数，测试验证“默认
//!   阈值下永不跳过”。
//!
//! `ResidualCache`：存上一主干 block_outputs，键 = 步号 + 条件代次；条件
//! 变化（代次 +1）或步号不连续即失效。
//!
//! 单位：相对变化/累计量为 f64（关键统计）；残差为 host f32。

use crate::error::{Error, Result};

/// 调制门控的单步决策。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateDecision {
    /// 跳过本次前向（复用上一主干残差）。默认关闭时恒为 false。
    pub skip: bool,
    /// 本步调制输入相对变化（相对 L2，f64；首步为 0）。
    pub delta: f64,
    /// 本步观察后的累计量。
    pub cumulative: f64,
}

/// 调制输入变化累计门控。
///
/// 语义：`observe` 时 $\delta_t = \|m_t - m_{t-1}\| / \max(\|m_{t-1}\|, 10^{-12})$
/// （相对 L2，f64），`cumulative += δ_t`；当 enabled 且 `cumulative < threshold`
/// 且存在上一步时 `skip = true`。skip 不重置累计；调用方真正执行前向后必须
/// 调 `note_forward` 清零。
pub struct ModulationGate {
    enabled: bool,
    threshold: f64,
    collecting: bool,
    cumulative: f64,
    last: Option<Vec<f64>>,
    record: Vec<f64>,
}

impl ModulationGate {
    /// 默认关闭：无论变化多小永不跳过（H3 阈值未采集，未标定）。
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            threshold: 0.0,
            collecting: false,
            cumulative: 0.0,
            last: None,
            record: Vec::new(),
        }
    }

    /// 启用门控：累计量 < 阈值跳过。
    ///
    /// `threshold` 为外置采集值。
    /// 错误条件：阈值非有限或为负。
    pub fn with_threshold(threshold: f64) -> Result<Self> {
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(Error::spec(format!(
                "门控阈值 {threshold} 必须为有限非负数"
            )));
        }
        Ok(Self {
            enabled: true,
            threshold,
            collecting: false,
            cumulative: 0.0,
            last: None,
            record: Vec::new(),
        })
    }

    /// 打开采集模式（disabled 或 with_threshold 上均可）。
    pub fn collecting(&mut self) -> &mut Self {
        self.collecting = true;
        self
    }

    /// 观察本步调制输入（时间嵌入/调制表，f64 切片）。
    ///
    /// 返回本步决策；调制维度变化（同预设内不应发生）视为完全变化
    /// （δ = 1.0）。
    pub fn observe(&mut self, modulation: &[f64]) -> GateDecision {
        let delta = match &self.last {
            None => 0.0,
            Some(prev) => {
                if prev.len() != modulation.len() {
                    1.0
                } else {
                    let (mut numerator, mut denominator) = (0.0f64, 0.0f64);
                    for (current, previous) in modulation.iter().zip(prev.iter()) {
                        let diff = current - previous;
                        numerator += diff * diff;
                        denominator += previous * previous;
                    }
                    numerator.sqrt() / denominator.sqrt().max(1e-12)
                }
            }
        };
        self.cumulative += delta;
        let skip = self.enabled && self.cumulative < self.threshold && self.last.is_some();
        if self.collecting {
            self.record.push(self.cumulative);
        }
        self.last = Some(modulation.to_vec());
        GateDecision {
            skip,
            delta,
            cumulative: self.cumulative,
        }
    }

    /// 本步前向已执行：清零累计。
    pub fn note_forward(&mut self) {
        self.cumulative = 0.0;
    }

    /// 取采集记录（各步观察后的累计量序列，顺序即步序）；非采集模式返回
    /// 空 Vec。取走后清空。
    pub fn take_record(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.record)
    }

    /// 门控是否启用（能力报告用）。
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }
}

/// 可复用主干残差缓存。
///
/// 存上一主干 block_outputs；键 = 步号 + 条件代次：仅当查询步号 = 已存步号
/// + 1 且条件代次相同时命中；条件变化（代次 +1）或步号不连续即失效。
/// 查询不消费缓存。
#[derive(Clone, Debug)]
pub struct ResidualCache {
    block_outputs: Option<Vec<Vec<f32>>>,
    step: usize,
    condition_generation: u64,
}

impl ResidualCache {
    /// 空缓存。
    pub fn new() -> Self {
        Self {
            block_outputs: None,
            step: 0,
            condition_generation: 0,
        }
    }

    /// 存入本步主干 block_outputs（调用方已执行前向后调用）。
    pub fn store(&mut self, step: usize, condition_generation: u64, block_outputs: &[Vec<f32>]) {
        self.block_outputs = Some(block_outputs.to_vec());
        self.step = step;
        self.condition_generation = condition_generation;
    }

    /// 查询上一主干残差是否可复用（步号连续且条件代次相同才命中）。
    pub fn get(&self, step: usize, condition_generation: u64) -> Option<&[Vec<f32>]> {
        self.block_outputs
            .as_ref()
            .filter(|_| step == self.step + 1 && condition_generation == self.condition_generation)
            .map(Vec::as_slice)
    }

    /// 条件变化（适配器/提示词条件切换等）：整体失效。
    pub fn invalidate(&mut self) {
        self.block_outputs = None;
    }
}
