//! 正负 CFG 两路计划与隔离。
//!
//! 仅在确有正负 CFG 两路时（请求带 guidance 且引导强度 > 1 且存在负条件）
//! 两路执行：
//! - 批量合并（`CfgMode::Batch`）：一次前向处理 [正; 负] 拼接，行不互相
//!   可见——靠 cu_seqlens 分段；
//! - 分段执行（`CfgMode::Segmented`）：先正后负，两次独立前向。
//!
//! BasicGuider 单路：引导强度 == 1 或无负条件 → 不创建负分支
//! （`CfgBatchPlan::none()` / `from_request` 返回单路），无负段、不分配
//! 负缓冲。
//!
//! 两路条件与缓存隔离：正负各用各的 context/tags/条件 latent
//! （`BranchKey`），跨分支查询恒未命中，禁止交叉复用（`CfgCache`）。
//!
//! 注意：本模块给计划与隔离语义；实际批量前向执行接引擎
//! 协调者），cu_seqlens 内容在此固定值供接线核对。

use std::ops::Range;

use crate::error::{Error, Result};

/// 执行模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfgMode {
    /// 批量合并：一次前向 [正; 负]，cu_seqlens 分段，行不互相可见。
    Batch,
    /// 分段执行：先正后负，两次独立前向。
    Segmented,
}

/// CFG 分支。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfgBranch {
    Pos,
    Neg,
}

/// 正负 CFG 计划。
#[derive(Clone, Debug, PartialEq)]
pub struct CfgBatchPlan {
    /// 两路执行模式；None = 单路（无负分支）。
    mode: Option<CfgMode>,
    /// 引导强度（单路时原样记录请求值）。
    scale: f32,
    pos_tokens: usize,
    /// 单路恒为 0。
    neg_tokens: usize,
}

impl CfgBatchPlan {
    /// 单路计划（无负分支、不分配负缓冲）。
    pub fn none() -> Self {
        Self {
            mode: None,
            scale: 1.0,
            pos_tokens: 0,
            neg_tokens: 0,
        }
    }

    /// 由请求参数构造计划。
    ///
    /// 两路条件：`strength > 1` 且 `has_negative`；否则单路（BasicGuider
    /// 不创建负分支，`neg_tokens` 忽略并记 0）。
    ///
    /// 错误条件：strength 非有限正数；pos_tokens 为 0；两路时 neg_tokens 为
    /// 0（有负条件就必须有负 token）。
    pub fn from_request(
        mode: CfgMode,
        strength: f32,
        has_negative: bool,
        pos_tokens: usize,
        neg_tokens: usize,
    ) -> Result<Self> {
        if !strength.is_finite() || strength <= 0.0 {
            return Err(Error::spec(format!("引导强度 {strength} 必须为有限正数")));
        }
        if pos_tokens == 0 {
            return Err(Error::spec("正条件 token 数必须为正"));
        }
        if !(strength > 1.0) || !has_negative {
            return Ok(Self {
                mode: None,
                scale: strength,
                pos_tokens,
                neg_tokens: 0,
            });
        }
        if neg_tokens == 0 {
            return Err(Error::spec("两路 CFG 的负条件 token 数必须为正"));
        }
        Ok(Self {
            mode: Some(mode),
            scale: strength,
            pos_tokens,
            neg_tokens,
        })
    }

    /// 是否两路（有负分支）。
    pub fn is_dual(&self) -> bool {
        self.mode.is_some()
    }

    /// 执行模式（单路返回 None）。
    pub fn mode(&self) -> Option<CfgMode> {
        self.mode
    }

    /// 引导强度。
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// 正条件 token 数。
    pub fn pos_tokens(&self) -> usize {
        self.pos_tokens
    }

    /// 负条件 token 数（单路恒 0）。
    pub fn neg_tokens(&self) -> usize {
        self.neg_tokens
    }

    /// 正路行段 [0, pos_tokens)（合并序列中的行范围）。
    pub fn pos_range(&self) -> Range<usize> {
        0..self.pos_tokens
    }

    /// 负路行段 [pos, pos+neg)；单路为 None（无负段）。
    pub fn neg_range(&self) -> Option<Range<usize>> {
        self.mode
            .map(|_| self.pos_tokens..self.pos_tokens + self.neg_tokens)
    }

    /// 合并后 token 总数（两路 = pos + neg；单路 = pos）。
    pub fn total_tokens(&self) -> usize {
        self.pos_tokens + self.neg_tokens
    }

    /// cu_seqlens 内容：单路 [0, p]；两路 [0, p, p+n]（[正; 负] 合并分段，
    /// 行不互相可见）。分段执行模式下单次前向用 `segment_cu_seqlens`。
    pub fn cu_seqlens(&self) -> Vec<usize> {
        if self.is_dual() {
            vec![0, self.pos_tokens, self.total_tokens()]
        } else {
            vec![0, self.pos_tokens]
        }
    }

    /// 分段执行：该分支独立前向的 cu_seqlens = [0, 分支 token 数]。
    pub fn segment_cu_seqlens(&self, branch: CfgBranch) -> Vec<usize> {
        let len = match branch {
            CfgBranch::Pos => self.pos_tokens,
            CfgBranch::Neg => self.neg_tokens,
        };
        vec![0, len]
    }

    /// 实际前向次数（单路 1；批量合并 1；分段执行 2）。
    pub fn forward_count(&self) -> usize {
        match self.mode {
            None => 1,
            Some(CfgMode::Batch) => 1,
            Some(CfgMode::Segmented) => 2,
        }
    }
}

/// 分支条件键（缓存隔离用）：条件代次 + tags 指纹 + 条件 latent 指纹。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BranchKey {
    pub context_generation: u64,
    pub tags_fingerprint: u64,
    pub latent_fingerprint: u64,
}

/// 单分支缓存条目。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BranchEntry {
    pub key: BranchKey,
    /// 条件 latent 字节数（诊断用）。
    pub bytes: usize,
}

/// 正负分支缓存（隔离：跨分支查询恒未命中，禁止交叉复用）。
#[derive(Clone, Debug, Default)]
pub struct CfgCache {
    pos: Option<BranchEntry>,
    neg: Option<BranchEntry>,
}

impl CfgCache {
    /// 空缓存（单路场景不写负分支，即不分配负缓冲）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 写入该分支缓存（同分支覆盖）。
    pub fn put(&mut self, branch: CfgBranch, key: BranchKey, bytes: usize) {
        let entry = BranchEntry { key, bytes };
        match branch {
            CfgBranch::Pos => self.pos = Some(entry),
            CfgBranch::Neg => self.neg = Some(entry),
        }
    }

    /// 查询：仅同分支且键相同才命中；跨分支永远未命中。
    pub fn get(&self, branch: CfgBranch, key: &BranchKey) -> Option<&BranchEntry> {
        let entry = match branch {
            CfgBranch::Pos => &self.pos,
            CfgBranch::Neg => &self.neg,
        };
        entry.as_ref().filter(|e| e.key == *key)
    }

    /// 清除该分支（条件代次变化/条件切换）。
    pub fn clear(&mut self, branch: CfgBranch) {
        match branch {
            CfgBranch::Pos => self.pos = None,
            CfgBranch::Neg => self.neg = None,
        }
    }

    /// 单路断言：无负段、不持有负缓冲。
    ///
    /// 错误条件：负分支有缓存条目。
    pub fn assert_single_path(&self) -> Result<()> {
        if self.neg.is_some() {
            return Err(Error::spec("单路 BasicGuider 不得持有负分支缓存"));
        }
        Ok(())
    }
}
