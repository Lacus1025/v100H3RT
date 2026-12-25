//! 代次缓存与生命周期（LoRA 规则 生命周期一节）。
//!
//! 缓存键 = 基模内容指纹 + 适配器指纹（完整内容，不是文件名）+ 强度位
//! 模式 + 分片方案 + 转换器版本（`CONVERTER_VERSION`）。按代次缓存本卡
//! 合并结果：每个条目只保存四个 rank 各自的融合片（`Target::name()` →
//! 位模式切片，顺序 = `all_targets()` 顺序），禁止缓存整份第二 DiT。
//!
//! 四卡同一代次完成预检、装载与提交：
//! 1. `begin(key)` 开代次（预检：键与基模一致、是否缓存命中）；
//! 2. 每 rank 装载本卡片：命中走 `load_rank_cached`，未命中由 rank 计算
//!    后经 `supply_rank` 登记；
//! 3. `commit()` 四卡到齐后提交切换；
//! 4. 任一 rank 失败 → `abort(failed_rank)`：所有 rank 停止使用该代次、
//!    释放部分结果，保留最后可用版本（`current`）继续服务，重新装载
//!    可用版本。
//!
//! 两类失效在接口上区分：
//! - `refiner_generation`：切换时 refiner 输出缓存失效（底模、适配器或
//!   强度位模式任一变化即 +1，含“有适配器 → 无适配器”）；
//! - `prompt_generation`：未修改 Qwen 的纯提示词编码仍可复用，只在基模
//!   更换（新建本缓存）时变化，适配器切换不动它。
//!
//! 切换序列 A→B→无适配器可重复；无适配器走基模路径（条目无融合数据，
//! 引擎从源分片恢复原始基模，避免 FP16 反复加减漂移）。

use crate::error::{Error, Result};
use crate::lora::fingerprint::{Fingerprint, Fnv128};
use crate::lora::parse::AdapterMeta;
use crate::weights::shard::{RANKS, ShardKind, ShardPlan};

/// 转换器版本：融合/分片语义变化时递增，使旧代次缓存全部失效。
pub const CONVERTER_VERSION: u32 = 1;
/// 默认条目容量（基模路径 + 若干适配器）。
pub const DEFAULT_MAX_ENTRIES: usize = 4;

/// 代次缓存键。
///
/// - `base`：底模完整内容指纹；
/// - `adapter`：适配器完整内容指纹，`None` = 无适配器（基模路径）；
/// - `strength_bits`：`strength.to_bits()`（无适配器固定 0）；
/// - `plan`：分片方案指纹（`plan_fingerprint`）；
/// - `converter`：`CONVERTER_VERSION`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub base: Fingerprint,
    pub adapter: Option<Fingerprint>,
    pub strength_bits: u32,
    pub plan: Fingerprint,
    pub converter: u32,
}

impl Key {
    pub fn new(
        base: Fingerprint,
        adapter: Option<Fingerprint>,
        strength: f32,
        plan: Fingerprint,
    ) -> Self {
        Self {
            base,
            adapter,
            strength_bits: strength.to_bits(),
            plan,
            converter: CONVERTER_VERSION,
        }
    }

    /// 无适配器（基模路径）键；强度不参与。
    pub fn base_only(base: Fingerprint, plan: Fingerprint) -> Self {
        Self::new(base, None, 0.0, plan)
    }

    pub fn from_adapter(
        base: Fingerprint,
        meta: &AdapterMeta,
        strength: f32,
        plan: Fingerprint,
    ) -> Self {
        Self::new(base, Some(meta.fingerprint), strength, plan)
    }
}

/// 分片方案的内容指纹（对 `ShardPlan` 全部分片确定性编码）。
pub fn plan_fingerprint(plan: &ShardPlan) -> Fingerprint {
    let mut state = Fnv128::new();
    let feed = |state: &mut Fnv128, bytes: &[u8]| {
        state.update(bytes);
        state.update(&[0xFF]);
    };
    feed(&mut state, &plan.ranks.to_le_bytes());
    for shard in &plan.shards {
        feed(&mut state, shard.key.as_bytes());
        let kind = match shard.kind {
            ShardKind::Replicate => 0u64,
            ShardKind::Columns => 1,
            ShardKind::SegmentedRows { segments } => 2 + segments as u64,
        };
        feed(&mut state, &kind.to_le_bytes());
        for dimension in &shard.per_rank_shape {
            feed(&mut state, &(*dimension as u64).to_le_bytes());
        }
        feed(&mut state, &(shard.per_rank_elements as u64).to_le_bytes());
        feed(&mut state, &(shard.per_rank_bytes as u64).to_le_bytes());
        feed(&mut state, &(shard.unclassified as u64).to_le_bytes());
        for rank_ops in &shard.ops {
            for op in rank_ops {
                feed(&mut state, &(op.src.start as u64).to_le_bytes());
                feed(&mut state, &(op.src.end as u64).to_le_bytes());
                feed(&mut state, &(op.dst.start as u64).to_le_bytes());
                feed(&mut state, &(op.dst.end as u64).to_le_bytes());
            }
        }
    }
    state.finish()
}

/// `begin` 的结果。
#[derive(Clone, Copy, Debug)]
pub struct Begin {
    pub key: Key,
    /// 条目已驻留：rank 走 `load_rank_cached`；否则走 `supply_rank`。
    pub hit: bool,
    /// 无适配器基模路径：无需装载，直接 `commit`。
    pub base_path: bool,
}

/// `commit` 的结果。
#[derive(Clone, Copy, Debug)]
pub struct Commit {
    pub key: Key,
    /// refiner 输出缓存是否因本次切换失效。
    pub refiner_invalidated: bool,
}

/// 一条已提交的代次。
#[derive(Clone, Debug)]
struct Entry {
    /// 每 rank 融合片（`Target::name()` → 位模式切片，顺序 = 目标顺序）；
    /// `None` = 基模路径（无融合数据）。
    fused: Option<[Vec<(String, Vec<u16>)>; RANKS]>,
}

/// 装载中的代次。
#[derive(Clone, Debug)]
struct Pending {
    key: Key,
    /// `None` = 基模路径；否则四卡槽位，逐 rank 填充。
    fused: Option<[Option<Vec<(String, Vec<u16>)>>; RANKS]>,
}

/// 单底模的代次缓存。
///
/// 所有权：持有各已提交条目的融合片（本卡视角，四 rank 各一片）；
/// 基模原始权重不在本结构内（由权重装载方持有，供“从源分片恢复”）。
/// 条目按提交顺序 FIFO 驱逐，容量 `max_entries`；当前代次始终驻留。
pub struct GenerationCache {
    base: Fingerprint,
    plan: Fingerprint,
    max_entries: usize,
    entries: Vec<(Key, Entry)>,
    current: Option<Key>,
    pending: Option<Pending>,
    refiner_generation: u64,
    prompt_generation: u64,
}

impl GenerationCache {
    /// 新建（默认条目容量）。`plan` 决定分片方案指纹，基模更换须新建。
    pub fn new(base: Fingerprint, plan: &ShardPlan) -> Self {
        Self::with_capacity(base, plan, DEFAULT_MAX_ENTRIES)
    }

    pub fn with_capacity(base: Fingerprint, plan: &ShardPlan, max_entries: usize) -> Self {
        Self {
            base,
            plan: plan_fingerprint(plan),
            max_entries: max_entries.max(1),
            entries: Vec::new(),
            current: None,
            pending: None,
            refiner_generation: 0,
            // 初始基模的提示词编码代次；本缓存内不随适配器切换变化。
            prompt_generation: 1,
        }
    }

    /// 计算某适配器 + 强度的代次键。
    pub fn key_for(&self, adapter: Option<Fingerprint>, strength: f32) -> Key {
        Key::new(self.base, adapter, strength, self.plan)
    }

    /// 无适配器（基模路径）代次键。
    pub fn base_key(&self) -> Key {
        Key::base_only(self.base, self.plan)
    }

    /// 请求边界开代次（预检：基模一致、是否命中）。
    ///
    /// 错误条件：已有未提交/未放弃的代次；键的基模指纹与本缓存不符。
    pub fn begin(&mut self, key: Key) -> Result<Begin> {
        if self.pending.is_some() {
            return Err(Error::spec("已有进行中的代次，需先 commit 或 abort"));
        }
        if key.base != self.base {
            return Err(Error::spec("代次键的基模指纹与本缓存不符"));
        }
        let hit = self.entries.iter().any(|(entry_key, _)| *entry_key == key);
        let base_path = key.adapter.is_none();
        self.pending = Some(Pending {
            key,
            fused: if base_path {
                None
            } else {
                Some(std::array::from_fn(|_| None))
            },
        });
        Ok(Begin {
            key,
            hit,
            base_path,
        })
    }

    /// 缓存命中时取本 rank 融合片（基模路径无事可做）。
    ///
    /// 错误条件：无进行中的代次；该 rank 已装载；非缓存命中（应走
    /// `supply_rank`）；rank 越界。
    pub fn load_rank_cached(&mut self, rank: usize) -> Result<()> {
        if rank >= RANKS {
            return Err(Error::spec(format!("rank {rank} 越界（0..{RANKS}）")).with_rank(rank));
        }
        let key = self
            .pending
            .as_ref()
            .ok_or_else(|| Error::spec("无进行中的代次"))?
            .key;
        if self.pending.as_ref().unwrap().fused.is_none() {
            return Ok(());
        }
        let entry = self
            .entries
            .iter()
            .find(|(entry_key, _)| *entry_key == key)
            .ok_or_else(|| Error::spec("非缓存命中，请用 supply_rank 提供融合结果"))?;
        let fused = entry
            .1
            .fused
            .as_ref()
            .ok_or_else(|| Error::spec("条目没有融合结果"))?;
        let pending = self.pending.as_mut().expect("上面已确认有进行中的代次");
        let slots = pending.fused.as_mut().expect("上面已确认非基模路径");
        let slot = &mut slots[rank];
        if slot.is_some() {
            return Err(Error::spec(format!("rank {rank} 已装载")).with_rank(rank));
        }
        *slot = Some(fused[rank].clone());
        Ok(())
    }

    /// 未命中时登记本 rank 融合结果。
    ///
    /// `slices` 为 `(Target::name(), 位模式切片)`，顺序与
    /// `all_targets()` 一致；切片形状须与分片方案每卡形状相同。
    ///
    /// 错误条件：无进行中的代次；基模路径（无需融合结果）；该 rank 已
    /// 装载；rank 越界。
    pub fn supply_rank(&mut self, rank: usize, slices: Vec<(String, Vec<u16>)>) -> Result<()> {
        if rank >= RANKS {
            return Err(Error::spec(format!("rank {rank} 越界（0..{RANKS}）")).with_rank(rank));
        }
        let pending = self
            .pending
            .as_mut()
            .ok_or_else(|| Error::spec("无进行中的代次"))?;
        let slots = pending
            .fused
            .as_mut()
            .ok_or_else(|| Error::spec("基模路径无需融合结果，直接 commit"))?;
        if slots[rank].is_some() {
            return Err(Error::spec(format!("rank {rank} 已装载")).with_rank(rank));
        }
        slots[rank] = Some(slices);
        Ok(())
    }

    /// 四卡到齐后提交代次并切换。
    ///
    /// 提交时：条目写入缓存（FIFO 驱逐，当前代次始终驻留）；若
    /// （适配器指纹, 强度位模式）相对上一代次变化，refiner 输出缓存失效
    /// （`refiner_generation` +1）；提示词编码代次不变（Qwen 未修改）。
    ///
    /// 错误条件：无进行中的代次；任一 rank 未完成装载。
    pub fn commit(&mut self) -> Result<Commit> {
        let pending = self
            .pending
            .take()
            .ok_or_else(|| Error::spec("无进行中的代次"))?;
        if let Some(slots) = &pending.fused {
            if let Some(missing) = slots.iter().position(Option::is_none) {
                self.pending = Some(pending);
                return Err(
                    Error::spec(format!("rank {missing} 未完成装载，禁止提交")).with_rank(missing)
                );
            }
        }
        let fused = pending.fused.map(|mut slots| {
            let mut out: [Vec<(String, Vec<u16>)>; RANKS] = std::array::from_fn(|_| Vec::new());
            for rank in 0..RANKS {
                out[rank] = slots[rank].take().expect("四卡到齐检查已在上面完成");
            }
            out
        });
        let refiner_invalidated = self.current.as_ref().map_or(true, |current| {
            current.adapter != pending.key.adapter
                || current.strength_bits != pending.key.strength_bits
        });

        self.entries.retain(|(key, _)| *key != pending.key);
        self.entries.push((pending.key, Entry { fused }));
        while self.entries.len() > self.max_entries {
            // 当前代次始终驻留（允许容量轻微超限一帧）。
            if self.entries[0].0 == pending.key {
                break;
            }
            self.entries.remove(0);
        }
        self.current = Some(pending.key);
        if refiner_invalidated {
            self.refiner_generation += 1;
        }
        Ok(Commit {
            key: pending.key,
            refiner_invalidated,
        })
    }

    /// 任一 rank 失败：停止使用该代次，释放部分结果（丢弃 pending），
    /// 最后可用版本（`current`）保持不变，供继续服务或重新装载。
    ///
    /// 错误条件：rank 越界；无进行中的代次。
    pub fn abort(&mut self, failed_rank: usize) -> Result<()> {
        if failed_rank >= RANKS {
            return Err(
                Error::spec(format!("rank {failed_rank} 越界（0..{RANKS}）"))
                    .with_rank(failed_rank),
            );
        }
        if self.pending.take().is_none() {
            return Err(Error::spec("无进行中的代次可放弃"));
        }
        Ok(())
    }

    /// 当前已提交代次键；`None` = 尚无任何代次（引擎用原始基模）。
    pub fn current(&self) -> Option<&Key> {
        self.current.as_ref()
    }

    /// 当前代次本 rank 的融合片（供引擎安装）；基模路径返回 `None`
    /// （引擎从源分片恢复原始基模）。
    pub fn current_slices(&self, rank: usize) -> Option<&[(String, Vec<u16>)]> {
        let key = self.current?;
        let entry = self
            .entries
            .iter()
            .find(|(entry_key, _)| *entry_key == key)?;
        entry.1.fused.as_ref().map(|fused| fused[rank].as_slice())
    }

    /// refiner 输出缓存代次（切换适配器/强度/基模路径即 +1）。
    pub fn refiner_generation(&self) -> u64 {
        self.refiner_generation
    }

    /// 提示词编码代次（只随基模更换变化，本缓存内恒定）。
    pub fn prompt_generation(&self) -> u64 {
        self.prompt_generation
    }

    /// 驻留条目数。
    pub fn entries(&self) -> usize {
        self.entries.len()
    }

    /// 某代次键的条目是否驻留（命中判断，供报告）。
    pub fn is_entry_resident(&self, key: &Key) -> bool {
        self.entries.iter().any(|(entry_key, _)| entry_key == key)
    }
}
