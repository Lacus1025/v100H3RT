//! Qwen 只做因果 prefill 的配置与校验。
//!
//! 对 `text::qwen` 的公开配置做静态检查（不运行模型）：
//! - KV 保留策略：不保存跨步 KV（[`KvPolicy::StepLocal`] 为唯一合法值；
//!   主干不能缓存跨步 KV——PIPELINE「DiT 与采样」）；
//! - GQA 头分布：真实规格整卡 64Q/8KV，TP4 下每卡 16Q/2KV，且 rank r 的
//!   Q 头段 $[16r,\,16r{+}16)$ 恰好映射到本地 KV 头段 $[2r,\,2r{+}2)$
//!   （每卡注意力自洽，与 `qwen::Qwen::shard_of` 的分片语义一致）；
//! - 跳过 LM head 与 decode：`lm_head`/`decode` 必须为 false
//!   （`qwen::Qwen` 输出未经最终 Norm 的 $[L, 5120]$，不跑 LM head、
//!   不做 decode、KV 只在单次前向内存在）。
//!
//! 校验对象是公开 [`QwenConfig`]：真实规格用 `QwenConfig::catalog()`，
//! tiny 规格可直接用公开字段构造（测试用）。

use std::ops::Range;

use crate::error::{Error, Result};
use crate::text::qwen::{self, QwenConfig};

/// TP4 逻辑 rank 数（与 `qwen::RANKS` 一致）。
pub const RANKS: usize = qwen::RANKS;

/// KV 保留策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPolicy {
    /// KV 只在单次前向内存在，前向结束即丢弃（prefill 唯一合法值）。
    StepLocal,
    /// 跨步/跨请求保存 KV（禁止：主干不能复用跨步 KV）。
    Persistent,
}

/// prefill-only 执行策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillPolicy {
    /// KV 保留策略（须为 [`KvPolicy::StepLocal`]）。
    pub kv: KvPolicy,
    /// 是否运行 LM head（须为 false）。
    pub lm_head: bool,
    /// 是否进入 decode（须为 false）。
    pub decode: bool,
}

impl PrefillPolicy {
    /// 唯一合法组合。
    pub fn required() -> Self {
        Self {
            kv: KvPolicy::StepLocal,
            lm_head: false,
            decode: false,
        }
    }
}

/// 一卡的 GQA 头分布。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadShard {
    /// 逻辑 rank。
    pub rank: usize,
    /// 本卡 Q 头段 $[start, end)$（左闭右开）。
    pub q_range: Range<usize>,
    /// 本卡 KV 头段 $[start, end)$。
    pub kv_range: Range<usize>,
}

impl HeadShard {
    /// 本卡 Q 头数。
    pub fn q_heads(&self) -> usize {
        self.q_range.len()
    }

    /// 本卡 KV 头数。
    pub fn kv_heads(&self) -> usize {
        self.kv_range.len()
    }
}

/// 静态校验：执行策略 + Qwen 公开配置。
///
/// 返回每卡头分布（长度 = `ranks`，TP4 为 4 份）。
///
/// 错误条件：
/// - `kv != StepLocal`（禁止跨步 KV）；
/// - `lm_head` 或 `decode` 为 true；
/// - `ranks` 为 0；
/// - 配置结构不自洽（`QwenConfig::check`：GQA 整除、旋转前缀不超头维等）；
/// - Q/KV 头数不能被 `ranks` 整除（TP4 即 64Q/8KV 整卡、每卡 16Q/2KV 的前提）；
/// - GQA 比例与 `expected_group`（`Some(g)`）不符（真实规格 8:1）；
/// - 某卡 Q 头段映射到的 KV 头段不是本地连续段（每卡注意力不自洽）。
pub fn validate(
    policy: PrefillPolicy,
    config: &QwenConfig,
    ranks: usize,
    expected_group: Option<usize>,
) -> Result<Vec<HeadShard>> {
    if policy.kv != KvPolicy::StepLocal {
        return Err(Error::spec(
            "prefill-only 禁止保存跨步 KV（KvPolicy::Persistent）",
        ));
    }
    if policy.lm_head {
        return Err(Error::spec(
            "prefill-only 跳过 LM head，lm_head 必须为 false",
        ));
    }
    if policy.decode {
        return Err(Error::spec("prefill-only 跳过 decode，decode 必须为 false"));
    }
    if ranks == 0 {
        return Err(Error::spec("rank 数须为正"));
    }
    config.check()?;
    if let Some(expected) = expected_group {
        if config.group() != expected {
            return Err(Error::spec(format!(
                "GQA 比例 {}/{}（group {}）与期望 {expected} 不符",
                config.q_heads,
                config.kv_heads,
                config.group()
            )));
        }
    }
    for (name, value) in [("Q 头", config.q_heads), ("KV 头", config.kv_heads)] {
        if value % ranks != 0 {
            return Err(Error::spec(format!(
                "prefill TP{ranks}：{name} {value} 不能被 {ranks} 整除"
            )));
        }
    }
    let group = config.group();
    let q_per = config.q_heads / ranks;
    let kv_per = config.kv_heads / ranks;
    let mut shards = Vec::with_capacity(ranks);
    for rank in 0..ranks {
        let q_range = rank * q_per..(rank + 1) * q_per;
        // GQA：Q 头 h 映射 KV 头 h/group。本卡 Q 段映射出的 KV 段必须
        // 恰好等于本卡 KV 头段（连续、无跨卡），否则每卡注意力不自洽。
        let kv_start = q_range.start / group;
        let kv_end = q_range.end.div_ceil(group);
        let expected_kv = rank * kv_per..(rank + 1) * kv_per;
        if (kv_start..kv_end) != expected_kv {
            return Err(Error::spec(format!(
                "rank {rank} 的 Q 头段 {q_range:?} 映射到 KV 头 {kv_start}..{kv_end}，不是本地段 {expected_kv:?}（每卡注意力不自洽）"
            )));
        }
        shards.push(HeadShard {
            rank,
            q_range,
            kv_range: kv_start..kv_end,
        });
    }
    Ok(shards)
}

/// 真实规格（catalog 11 号）校验：整卡 64Q/8KV（group 8），TP4 每卡 16Q/2KV。
pub fn validate_catalog(policy: PrefillPolicy) -> Result<Vec<HeadShard>> {
    validate(policy, &QwenConfig::catalog(), RANKS, Some(8))
}
