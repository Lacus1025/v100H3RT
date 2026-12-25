//! 按块组缓存中段残差。
//!
//! 显式指定前后保留层数（前 k 层、后 m 层恒重算）、中间刷新间隔（每 r 步
//! 刷新一次中段缓存）、最大连续命中次数（连续命中达到 N 后下一次决策强制
//! 刷新，即至多允许 N 次连续命中）、缓存字节数上限（超上限淘汰最旧组，
//! 当前组恒驻留）。命中时中段层直接复用缓存残差（不发归约），前后段正常。
//!
//! 全部参数外置配置；保守默认 `no_cache()`
//! （每步刷新，无复用）。

use std::ops::Range;

use crate::error::{Error, Result};

/// 块组缓存配置。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockGroupConfig {
    /// 恒重算的前层数。
    pub keep_front: usize,
    /// 恒重算的后层数。
    pub keep_tail: usize,
    /// 每 r 步刷新一次中段缓存（r ≥ 1；r = 1 即每步刷新、无复用）。
    pub refresh_interval: usize,
    /// 最大连续命中：连续命中达到 N 后下一次决策强制刷新（N ≥ 1）。
    pub max_consecutive_hits: usize,
    /// 缓存字节数上限（0 = 不限）。
    pub byte_limit: usize,
}

impl BlockGroupConfig {
    /// 保守默认：无复用（每步刷新）、不限字节、前后保留 0。
    pub fn no_cache() -> Self {
        Self {
            keep_front: 0,
            keep_tail: 0,
            refresh_interval: 1,
            max_consecutive_hits: 1,
            byte_limit: 0,
        }
    }

    /// 参数校验。
    ///
    /// 错误条件：refresh_interval 或 max_consecutive_hits 为 0。
    pub fn validate(&self) -> Result<()> {
        if self.refresh_interval == 0 {
            return Err(Error::spec("refresh_interval 必须 ≥ 1"));
        }
        if self.max_consecutive_hits == 0 {
            return Err(Error::spec("max_consecutive_hits 必须 ≥ 1"));
        }
        Ok(())
    }
}

/// 本步中段决策。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupDecision {
    /// 中段复用缓存残差（不发归约）。
    pub reuse: bool,
    /// 原因。
    pub reason: GroupReason,
}

/// 决策原因。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupReason {
    /// 无中段层可缓存（layers ≤ keep_front + keep_tail）。
    NoMiddle,
    /// 缓存为空且非首步。
    Empty,
    /// 首步（无上一残差）。
    First,
    /// 刷新间隔达到（距上次刷新 ≥ r 步）。
    Interval,
    /// 连续命中达到上限（强制刷新）。
    HitLimit,
    /// 复用缓存（连续命中 +1）。
    Hit,
}

/// 一个中段缓存组（某刷新步的中段全部层残差）。
#[derive(Clone, Debug)]
pub struct Group {
    /// 组对应的步号。
    pub step: usize,
    /// 中段各层残差（host f32，行主序）。
    pub residuals: Vec<Vec<f32>>,
    /// 组字节数（FP16 计，供字节上限账目）。
    pub bytes: usize,
}

/// 块组中段残差缓存。
#[derive(Clone, Debug)]
pub struct BlockGroupCache {
    config: BlockGroupConfig,
    /// 按存储顺序（最旧在前）。
    groups: Vec<Group>,
    total_bytes: usize,
    consecutive_hits: usize,
    last_refresh_step: Option<usize>,
}

impl BlockGroupCache {
    /// 构造（先校验配置）。
    ///
    /// 错误条件：见 `BlockGroupConfig::validate`。
    pub fn new(config: BlockGroupConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            groups: Vec::new(),
            total_bytes: 0,
            consecutive_hits: 0,
            last_refresh_step: None,
        })
    }

    /// 中段层号区间 [keep_front, layers − keep_tail)；无中段返回 None。
    pub fn middle_range(&self, layers: usize) -> Option<Range<usize>> {
        if layers > self.config.keep_front + self.config.keep_tail {
            Some(self.config.keep_front..layers - self.config.keep_tail)
        } else {
            None
        }
    }

    /// 本步中段是否复用缓存（前端执行完、进入中段前调用）。
    ///
    /// 复用条件：中段存在、缓存非空、距上次刷新 < refresh_interval、
    /// 连续命中 < max_consecutive_hits。复用后连续命中 +1；非复用决策不
    /// 改变连续命中（刷新后由 `store` 清零）。
    pub fn plan(&mut self, step: usize, layers: usize) -> GroupDecision {
        if self.middle_range(layers).is_none() {
            return GroupDecision {
                reuse: false,
                reason: GroupReason::NoMiddle,
            };
        }
        if self.groups.is_empty() {
            let reason = if step == 0 {
                GroupReason::First
            } else {
                GroupReason::Empty
            };
            return GroupDecision {
                reuse: false,
                reason,
            };
        }
        if let Some(last) = self.last_refresh_step {
            if step - last >= self.config.refresh_interval {
                return GroupDecision {
                    reuse: false,
                    reason: GroupReason::Interval,
                };
            }
        }
        if self.consecutive_hits >= self.config.max_consecutive_hits {
            return GroupDecision {
                reuse: false,
                reason: GroupReason::HitLimit,
            };
        }
        self.consecutive_hits += 1;
        GroupDecision {
            reuse: true,
            reason: GroupReason::Hit,
        }
    }

    /// 中段执行完成后存入残差组（刷新路径；调用方已执行中段层）。
    ///
    /// `bytes` 为本组字节数；存入后若总字节超过 `byte_limit`，按最旧优先
    /// 淘汰（当前组恒驻留，允许容量超限一组）。返回淘汰组数。
    pub fn store(&mut self, step: usize, residuals: &[Vec<f32>], bytes: usize) -> usize {
        self.groups.push(Group {
            step,
            residuals: residuals.to_vec(),
            bytes,
        });
        self.total_bytes += bytes;
        self.last_refresh_step = Some(step);
        self.consecutive_hits = 0;
        let mut evicted = 0;
        while self.total_bytes > self.config.byte_limit && self.groups.len() > 1 {
            let old = self.groups.remove(0);
            self.total_bytes -= old.bytes;
            evicted += 1;
        }
        evicted
    }

    /// 取当前缓存组的中段残差（仅当本步 `plan` 为复用时有意义）。
    pub fn get(&self) -> Option<&[Vec<f32>]> {
        self.groups.last().map(|group| group.residuals.as_slice())
    }

    /// 当前连续命中次数。
    pub fn consecutive_hits(&self) -> usize {
        self.consecutive_hits
    }

    /// 缓存总字节数。
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// 缓存组数。
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// 配置（只读）。
    pub fn config(&self) -> &BlockGroupConfig {
        &self.config
    }
}
