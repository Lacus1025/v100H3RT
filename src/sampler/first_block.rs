//! First Block Cache。
//!
//! 首块正常执行，按首块残差变化（首块输出相对上一步的相对变化）决定是否
//! 跳过中间块，末端层仍重算。
//!
//! 四卡统一决定：决策量必须在进入任何归约前由所有 rank 得到一致值——决策
//! 在 step 开始、归约前，协议钩子 `DecisionHook`：输入 = 首块主机侧可读的
//! 标量摘要（`FirstBlockDigest`），输出 = 逐层重算计划（`BlockPlan`）；所有
//! rank 用同一摘要独立计算，结果必须一致（纯函数，`Sync` 可跨线程共享）。
//!
//! 跳步后的归约序列边界：跳过的层不发归约，但 reduction id 仍单调（可
//! 不连续）；`reduction_ids` 给出给定计划下本步的 id 序列（每重算层发 2
//! 个：attn、ffn，按层序），供主机固定值与引擎接线核对。
//!
//! 注意：跳过阈值未标定； `disabled()` 默认
//! 全重算，不开启跳块。

use crate::error::{Error, Result};

/// 首块主机侧可读的标量摘要（决策量）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstBlockDigest {
    /// 步号。
    pub step: usize,
    /// 首块输出相对上一步的相对变化（相对 L2，f64；首步为 0）。
    pub delta: f64,
}

impl FirstBlockDigest {
    /// 由上一步/本步首块输出计算相对变化（f64 相对 L2）。
    ///
    /// 长度不等视为完全变化（1.0）。
    pub fn relative_delta(prev: &[f32], current: &[f32]) -> f64 {
        if prev.len() != current.len() {
            return 1.0;
        }
        let (mut numerator, mut denominator) = (0.0f64, 0.0f64);
        for (cur, p) in current.iter().zip(prev.iter()) {
            let diff = *cur as f64 - *p as f64;
            numerator += diff * diff;
            denominator += (*p as f64) * (*p as f64);
        }
        numerator.sqrt() / denominator.sqrt().max(1e-12)
    }
}

/// 每步执行计划（哪些层重算）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockPlan {
    /// 逐层重算标志，长度 = 层数；首块与末端层恒为 true。
    pub recompute: Vec<bool>,
}

impl BlockPlan {
    /// 全重算计划。
    pub fn all(layers: usize) -> Self {
        Self {
            recompute: vec![true; layers],
        }
    }

    /// 参与归约的层数。
    pub fn active_layers(&self) -> usize {
        self.recompute
            .iter()
            .filter(|&&recompute| recompute)
            .count()
    }
}

/// 四卡统一决策钩子：同一摘要 → 同一决策。
///
/// 决策必须是 `(digest, layers)` 的纯函数，所有 rank 独立得到一致结果；
/// 实现须 `Sync`（跨 rank 线程共享）。
pub trait DecisionHook: Sync {
    /// 由决策量产出逐层重算计划。
    fn decide(&self, digest: &FirstBlockDigest, layers: usize) -> BlockPlan;
}

/// First Block Cache 策略（决策钩子实现）。
#[derive(Clone, Copy, Debug)]
pub struct FirstBlockPolicy {
    enabled: bool,
    /// 跳过阈值：delta < threshold 时跳过中间块
    /// 0 = 永不跳过）。
    skip_threshold: f64,
    /// 恒重算的前层数（≥ 1，含首块）。
    keep_front: usize,
    /// 恒重算的后层数（≥ 1，含末端层）。
    keep_tail: usize,
}

impl FirstBlockPolicy {
    /// 默认关闭：无论摘要如何一律全重算。
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            skip_threshold: 0.0,
            keep_front: 1,
            keep_tail: 1,
        }
    }

    /// 启用策略。
    ///
    /// 错误条件：阈值非有限或为负；keep_front/keep_tail 为 0。
    pub fn new(skip_threshold: f64, keep_front: usize, keep_tail: usize) -> Result<Self> {
        if !skip_threshold.is_finite() || skip_threshold < 0.0 {
            return Err(Error::spec(format!(
                "跳过阈值 {skip_threshold} 必须为有限非负数"
            )));
        }
        if keep_front == 0 || keep_tail == 0 {
            return Err(Error::spec(
                "keep_front/keep_tail 必须 ≥ 1（首块与末端层恒重算）",
            ));
        }
        Ok(Self {
            enabled: true,
            skip_threshold,
            keep_front,
            keep_tail,
        })
    }

    /// 策略是否启用（能力报告/执行钩子用）。
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }
}

impl DecisionHook for FirstBlockPolicy {
    fn decide(&self, digest: &FirstBlockDigest, layers: usize) -> BlockPlan {
        let skip_middle = self.enabled
            && layers > self.keep_front + self.keep_tail
            && digest.delta < self.skip_threshold;
        let recompute = (0..layers)
            .map(|layer| {
                let boundary = layer < self.keep_front || layer >= layers - self.keep_tail;
                boundary || !skip_middle
            })
            .collect();
        BlockPlan { recompute }
    }
}

/// 本步 reduction id 序列。
///
/// 约定：每个重算层按层序发 2 个归约（attn、ffn）；跳过的层不发归约；
/// id 自 `base` 起顺序分配。返回本步发出的 id 列表（严格单调递增，
/// 数量 = 2 × 重算层数；跳步时不连续但单调性保持）。
pub fn reduction_ids(plan: &BlockPlan, base: usize) -> Vec<usize> {
    let mut ids = Vec::new();
    let mut next = base;
    for &recompute in &plan.recompute {
        if recompute {
            ids.push(next);
            next += 1;
            ids.push(next);
            next += 1;
        }
    }
    ids
}
