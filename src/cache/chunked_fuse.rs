//! 加载时分块融合 Turbo LoRA 计划。
//!
//! 已实现主机整块融合
//! `ShardSpec`/分片语义）。本模块给「分块融合」计划与代次缓存：
//! - [`ChunkedFusePlan { rows_per_chunk }`]：按行块融合（每块 FP32 累加后
//!   转 FP16）；每行独立累加（j 升序），块序不改变逐行结果，因此分块
//!   结果与整块 `fuse_rank` **逐位一致**（测试验证）；
//! - 块序 = 行号升序（确定性）；每卡持有片规则与 `lora::fuse` 一致：
//!   qkv/fc1 行段（每卡本地行 → 全局行可能跨段，见 [`RowChunk`]），
//!   out_proj/fc2 列段（全部行、本卡列段，见 [`column_shard`](ChunkedFusePlan::column_shard)）；
//! - [`FusedGenerationCache`]：按适配器代次缓存本卡合并结果（FP16 位
//!   模式）；四卡同代次 begin/supply/commit 纪律对齐
//!   `lora::cache::GenerationCache`；
//! - 切换从原始底模恢复：`restore_base` 清空当前代次，调用方**重新指向
//!   基模缓冲**（源分片原片）——禁止 FP16 逆运算（无 $W' - gBA$ 减回，
//!   测试验证「恢复后逐位 = 基模」）。
//!
//! 约束：纯主机计划层；不跑 GPU 内核；FP32 累加属内部数值处理，FP16
//! 转换复用 `weights::load::f32_to_f16_bits`。

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use crate::cache::{ByteBudget, EvictionPolicy, Fingerprint, KeyId};
use crate::error::{Error, Result};
use crate::lora::fuse::{RANKS, ShardSpec};
use crate::lora::parse::{Proj, Target};

/// 行块分块融合计划。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkedFusePlan {
    rows_per_chunk: usize,
}

impl ChunkedFusePlan {
    /// 新建。
    ///
    /// 错误条件：`rows_per_chunk` 为 0。
    pub fn new(rows_per_chunk: usize) -> Result<Self> {
        if rows_per_chunk == 0 {
            return Err(Error::spec("rows_per_chunk 须为正"));
        }
        Ok(Self { rows_per_chunk })
    }

    /// 每块行数。
    pub fn rows_per_chunk(&self) -> usize {
        self.rows_per_chunk
    }

    /// 行块划分：覆盖 $[0, rows)$、不重叠；尾块 ≤ `rows_per_chunk`。
    /// 块序 = 行号升序（确定性）。
    pub fn row_chunks(&self, rows: usize) -> Vec<Range<usize>> {
        (0..rows)
            .step_by(self.rows_per_chunk)
            .map(|start| start..(start + self.rows_per_chunk).min(rows))
            .collect()
    }

    /// 块数。
    pub fn chunk_count(&self, rows: usize) -> usize {
        rows.div_ceil(self.rows_per_chunk)
    }

    /// 一卡（`rank`）的行块列表：每块的本地行段 + 对应全局行段。
    ///
    /// - 行段目标（qkv/fc1）：每卡本地行按底模分段行索引映射全局行
    ///   （与 `lora::fuse::fuse_rank` 的逐行公式一致）；一块可跨段，
    ///   此时全局为多个不相交区间；
    /// - 列段目标（out_proj/fc2）：全部行、全局 = 本地（见
    ///   [`column_shard`](Self::column_shard)）。
    ///
    /// 错误条件：rank ≥ 4。
    pub fn rank_chunks(
        &self,
        spec: &ShardSpec,
        target: &Target,
        rank: usize,
    ) -> Result<Vec<RowChunk>> {
        if rank >= RANKS {
            return Err(Error::spec(format!("rank {rank} 越界（0..{RANKS}）")).with_rank(rank));
        }
        let (rows, _) = spec.per_rank_shape(target);
        let chunks = match target.proj {
            // 行段目标：按底模分段行索引映射全局行（与 lora::fuse::fuse_rank 一致）。
            Proj::QkvProj | Proj::Fc1 => {
                let segments = if target.proj == Proj::QkvProj { 3 } else { 2 };
                let total_rows = spec.global(target).0;
                let segment_rows = total_rows / segments;
                let rows_per_rank = segment_rows / RANKS;
                self.row_chunks(rows)
                    .into_iter()
                    .map(|local| {
                        let mut global: Vec<usize> = Vec::new();
                        for row in local.clone() {
                            let segment = row / rows_per_rank;
                            let within = row % rows_per_rank;
                            global.push(segment * segment_rows + rank * rows_per_rank + within);
                        }
                        RowChunk {
                            local,
                            global: merge_ranges(global),
                        }
                    })
                    .collect()
            }
            // 列段目标：全部行、全局 = 本地。
            Proj::OutProj | Proj::Fc2 => self
                .row_chunks(rows)
                .into_iter()
                .map(|local| RowChunk {
                    global: vec![local.clone()],
                    local,
                })
                .collect(),
        };
        Ok(chunks)
    }

    /// 列段目标（out_proj/fc2）：本卡列段 $[rank \cdot K/4,\ (rank{+}1) \cdot K/4)$
    /// （与 `lora::fuse::fuse_rank` 一致）。
    ///
    /// 错误条件：rank ≥ 4；目标不是列段矩阵。
    pub fn column_shard(
        &self,
        spec: &ShardSpec,
        target: &Target,
        rank: usize,
    ) -> Result<Range<usize>> {
        if rank >= RANKS {
            return Err(Error::spec(format!("rank {rank} 越界（0..{RANKS}）")).with_rank(rank));
        }
        let (_, k) = spec.global(target);
        Ok(rank * (k / RANKS)..(rank + 1) * (k / RANKS))
    }

    /// 每卡元素数（与 `ShardSpec::per_rank_elements` 一致）。
    pub fn rank_elements(&self, spec: &ShardSpec, target: &Target) -> usize {
        spec.per_rank_elements(target)
    }
}

/// 一个行块：本卡本地行段 + 对应全局行段（行段目标跨段时多个区间）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowChunk {
    /// 本卡本地行段（左闭右开，卡内切片坐标）。
    pub local: Range<usize>,
    /// 对应全局行段（升序、不相交）。
    pub global: Vec<Range<usize>>,
}

impl RowChunk {
    /// 本地行数。
    pub fn len(&self) -> usize {
        self.local.len()
    }

    /// 全局行数（= 本地行数；行段/列段目标都是一行对一行）。
    pub fn global_len(&self) -> usize {
        self.global.iter().map(|range| range.len()).sum()
    }
}

/// 把一个生成中一个目标的融合结果（一卡）。
#[derive(Clone, Debug)]
pub struct FusedSlice {
    /// 适配器代次。
    pub generation: u64,
    /// 目标矩阵身份。
    pub target: Target,
    /// 本卡融合 FP16 切片（位模式，行主序，形状 =
    /// `spec.per_rank_shape(target)`）。
    pub bits: Vec<u16>,
}

/// `begin` 的结果。
#[derive(Clone, Copy, Debug)]
pub struct Begin {
    /// 请求的代次。
    pub generation: u64,
    /// 该代次全部预期目标已驻留（走 `load_cached`）；否则走 `supply_chunk`。
    pub hit: bool,
}

/// 进行中的代次。
struct Pending {
    generation: u64,
    expect: Vec<Target>,
    hit: bool,
    /// target → (已登记位模式, 已登记块数)。
    supplied: HashMap<Target, (Vec<u16>, usize)>,
    /// 已 `load_cached` 的目标。
    loaded: Vec<Target>,
}

/// 按适配器代次缓存本卡合并结果。
///
/// 所有权：持有各驻留代次的融合片（本卡，FP16 位模式）；基模原始权重不
/// 持有（恢复 = 调用方重新指向源分片缓冲）。四卡同代次纪律对齐
/// `lora::cache::GenerationCache`：begin 预检 → 每目标 supply（或命中
/// load）→ commit 切换；失败代次丢弃、保留最后可用代次（`current`）。
/// 预算超限按代次整体淘汰（FIFO，当前代次始终驻留）。
pub struct FusedGenerationCache {
    base: Fingerprint,
    spec: ShardSpec,
    plan: ChunkedFusePlan,
    budget: ByteBudget,
    /// 代次 → (目标 → 融合片)。
    entries: BTreeMap<u64, HashMap<Target, FusedSlice>>,
    /// 提交顺序（FIFO 淘汰用）。
    order: Vec<u64>,
    /// (代次, 目标) → 预算条目 id。
    ids: HashMap<(u64, Target), KeyId>,
    pending: Option<Pending>,
    current: Option<u64>,
    next_id: KeyId,
}

impl FusedGenerationCache {
    /// 新建（字节上限，FIFO 代次淘汰）。
    ///
    /// 错误条件：上限为 0。
    pub fn new(
        base: Fingerprint,
        spec: ShardSpec,
        plan: ChunkedFusePlan,
        limit_bytes: usize,
    ) -> Result<Self> {
        Ok(Self {
            base,
            spec,
            plan,
            budget: ByteBudget::new(limit_bytes, EvictionPolicy::Fifo)?,
            entries: BTreeMap::new(),
            order: Vec::new(),
            ids: HashMap::new(),
            pending: None,
            current: None,
            next_id: 1,
        })
    }

    /// 底模内容指纹（本缓存绑定的底模）。
    pub fn base(&self) -> &Fingerprint {
        &self.base
    }

    /// 请求代次（预检：是否命中）。
    ///
    /// `expect_targets` 为本代次需融合的目标集合（引擎按 208 目标清单给
    /// 出）；命中 = 该代次已驻留且全部目标在列。
    ///
    /// 错误条件：已有进行中的代次；`expect_targets` 含重复目标。
    pub fn begin(&mut self, generation: u64, expect_targets: &[Target]) -> Result<Begin> {
        if self.pending.is_some() {
            return Err(Error::spec("已有进行中的代次，需先 commit 或 restore_base"));
        }
        let mut expect = Vec::with_capacity(expect_targets.len());
        for target in expect_targets {
            if expect.iter().any(|t| t == target) {
                return Err(Error::spec(format!("预期目标 {} 重复", target.name())));
            }
            expect.push(*target);
        }
        let hit = self
            .entries
            .get(&generation)
            .map(|slices| expect.iter().all(|t| slices.contains_key(t)))
            .unwrap_or(false);
        self.pending = Some(Pending {
            generation,
            expect,
            hit,
            supplied: HashMap::new(),
            loaded: Vec::new(),
        });
        Ok(Begin { generation, hit })
    }

    /// 命中时取本卡融合片（调用方负责复制到工作缓冲）。
    ///
    /// 错误条件：无进行中的代次；非命中（应走 `supply_chunk`）；目标不在
    /// 预期集合；该目标已取。
    pub fn load_cached(&mut self, target: &Target) -> Result<Vec<u16>> {
        let pending = self
            .pending
            .as_mut()
            .ok_or_else(|| Error::spec("无进行中的代次"))?;
        if !pending.hit {
            return Err(Error::spec("非缓存命中，请用 supply_chunk 提供分块结果"));
        }
        if !pending.expect.iter().any(|t| t == target) {
            return Err(Error::spec(format!(
                "目标 {} 不在本代次预期集合",
                target.name()
            )));
        }
        if pending.loaded.iter().any(|t| t == target) {
            return Err(Error::spec(format!("目标 {} 已取", target.name())));
        }
        pending.loaded.push(*target);
        let entry = self
            .entries
            .get(&pending.generation)
            .and_then(|slices| slices.get(target))
            .ok_or_else(|| Error::spec(format!("目标 {} 未驻留", target.name())))?;
        Ok(entry.bits.clone())
    }

    /// 未命中时登记一个目标的一块融合结果。
    ///
    /// `bits` = 本卡该块 FP16 位模式（行主序，块本地行数 × 每卡列数）。
    /// 块必须按 `plan` 的顺序登记（块序 = 行号升序）、覆盖全部行、不重叠
    /// （块数与每块行数由计划校验）。
    ///
    /// 错误条件：无进行中的代次；命中（应走 `load_cached`）；目标不在
    /// 预期集合；rank 越界；块序错误；块行数不符；位模式长度不符。
    pub fn supply_chunk(
        &mut self,
        target: &Target,
        rank: usize,
        chunk: usize,
        bits: Vec<u16>,
    ) -> Result<()> {
        if rank >= RANKS {
            return Err(Error::spec(format!("rank {rank} 越界（0..{RANKS}）")).with_rank(rank));
        }
        let pending = self
            .pending
            .as_mut()
            .ok_or_else(|| Error::spec("无进行中的代次"))?;
        if pending.hit {
            return Err(Error::spec("缓存命中，请用 load_cached 取融合片"));
        }
        if !pending.expect.iter().any(|t| t == target) {
            return Err(Error::spec(format!(
                "目标 {} 不在本代次预期集合",
                target.name()
            )));
        }
        let (rows, cols) = self.spec.per_rank_shape(target);
        let expected_chunks = self.plan.chunk_count(rows);
        if chunk >= expected_chunks {
            return Err(Error::spec(format!(
                "目标 {} 块 {chunk} 超出计划块数 {expected_chunks}",
                target.name()
            )));
        }
        let entry = pending.supplied.entry(*target).or_insert((Vec::new(), 0));
        if chunk != entry.1 {
            return Err(Error::spec(format!(
                "目标 {} 块序错误：传入第 {chunk} 块，期望第 {} 块（块序 = 行号升序）",
                target.name(),
                entry.1
            )));
        }
        let chunk_rows = self
            .plan
            .row_chunks(rows)
            .get(chunk)
            .map(|range| range.len())
            .unwrap_or(0);
        if bits.len() != chunk_rows * cols {
            return Err(Error::shape(format!(
                "目标 {} 第 {chunk} 块位模式 {} 个半字，期望 {}×{} = {}",
                target.name(),
                bits.len(),
                chunk_rows,
                cols,
                chunk_rows * cols
            )));
        }
        entry.0.extend_from_slice(&bits);
        entry.1 += 1;
        Ok(())
    }

    /// 四卡到齐后提交代次并切换。
    ///
    /// 错误条件：无进行中的代次；未命中时任一目标未登记完全部块。
    pub fn commit(&mut self) -> Result<()> {
        let mut pending = self
            .pending
            .take()
            .ok_or_else(|| Error::spec("无进行中的代次"))?;
        if !pending.hit {
            // 完整性预检（先收集全部问题，避免借/移交错）。
            let mut incomplete: Vec<String> = Vec::new();
            for target in &pending.expect {
                let expected_chunks = self.plan.chunk_count(self.spec.per_rank_shape(target).0);
                let elements = self.spec.per_rank_elements(target);
                match pending.supplied.get(target) {
                    None => incomplete.push(format!("目标 {} 未登记融合结果", target.name())),
                    Some((bits, supplied))
                        if *supplied != expected_chunks || bits.len() != elements =>
                    {
                        incomplete.push(format!(
                            "目标 {} 融合结果不完整（{} 块 / {} 元素，期望 {} 块 / {} 元素）",
                            target.name(),
                            supplied,
                            bits.len(),
                            expected_chunks,
                            elements
                        ));
                    }
                    Some(_) => {}
                }
            }
            if !incomplete.is_empty() {
                self.pending = Some(pending);
                return Err(Error::spec(format!(
                    "融合结果不完整：{}",
                    incomplete.join("；")
                )));
            }
        }
        if !pending.hit {
            let total_bytes: usize = pending
                .expect
                .iter()
                .map(|t| self.spec.per_rank_elements(t) * 2)
                .sum();
            self.reserve(pending.generation, total_bytes)?;
            for target in &pending.expect {
                let (bits, _) = pending
                    .supplied
                    .remove(target)
                    .expect("完整性检查已在上面完成");
                let id = self.next_id;
                self.next_id = self.next_id.saturating_add(1);
                let evicted = self.budget.track(id, bits.len() * 2)?;
                for evicted_id in evicted {
                    self.remove_by_id(evicted_id);
                }
                self.ids.insert((pending.generation, *target), id);
                self.entries.entry(pending.generation).or_default().insert(
                    *target,
                    FusedSlice {
                        generation: pending.generation,
                        target: *target,
                        bits,
                    },
                );
            }
            if !self.order.contains(&pending.generation) {
                self.order.push(pending.generation);
            }
        }
        self.current = Some(pending.generation);
        Ok(())
    }

    /// 从原始底模恢复（无适配器路径）：丢弃进行中的代次并清空当前代次。
    ///
    /// 调用方随后**重新指向基模缓冲**（源分片原片）继续服务。本接口不
    /// 做任何 FP16 逆运算（无 $W' - gBA$），避免反复加减漂移。
    pub fn restore_base(&mut self) {
        self.pending = None;
        self.current = None;
    }

    /// 当前已提交代次；`None` = 原始基模（调用方用源分片缓冲）。
    pub fn current(&self) -> Option<u64> {
        self.current
    }

    /// 当前代次的融合片（目标）；`None` = 无适配器或目标未驻留。
    pub fn slice(&self, target: &Target) -> Option<&[u16]> {
        let generation = self.current?;
        self.entries
            .get(&generation)
            .and_then(|slices| slices.get(target))
            .map(|entry| entry.bits.as_slice())
    }

    /// 驻留代次数。
    pub fn resident_generations(&self) -> usize {
        self.entries.len()
    }

    /// 字节预算视图。
    pub fn budget(&self) -> &ByteBudget {
        &self.budget
    }

    /// 预留预算：超限按代次整体淘汰（FIFO，当前代次与正在提交的代次
    /// 不淘汰）。
    ///
    /// 错误条件：无可淘汰代次且仍超限（报本次申请量与规划上限）。
    fn reserve(&mut self, generation: u64, total_bytes: usize) -> Result<()> {
        loop {
            if self.budget.used() + total_bytes <= self.budget.limit() {
                return Ok(());
            }
            let victim = self
                .order
                .iter()
                .copied()
                .find(|g| Some(*g) != self.current && *g != generation);
            match victim {
                Some(victim) => self.drop_generation(victim),
                None => {
                    return Err(Error::other(format!(
                        "代次 {generation} 的合并结果共 {total_bytes} 字节，超过预算上限 {} 字节（当前已用 {}），无可淘汰代次",
                        self.budget.limit(),
                        self.budget.used()
                    )));
                }
            }
        }
    }

    /// 整代次释放。
    fn drop_generation(&mut self, generation: u64) {
        if let Some(slices) = self.entries.remove(&generation) {
            for target in slices.keys() {
                if let Some(id) = self.ids.remove(&(generation, *target)) {
                    self.budget.release(id);
                }
            }
        }
        self.order.retain(|g| *g != generation);
    }

    /// 按条目 id 移除 (代次, 目标) 记账与融合片（预算淘汰联动；未知忽略）。
    fn remove_by_id(&mut self, id: KeyId) {
        let Some((generation, target)) = self
            .ids
            .iter()
            .find(|(_, entry_id)| **entry_id == id)
            .map(|(&(g, t), _)| (g, t))
        else {
            return;
        };
        self.ids.remove(&(generation, target));
        self.entries
            .get_mut(&generation)
            .and_then(|slices| slices.remove(&target));
    }
}

/// 把升序全局行号合并为不相交区间。
fn merge_ranges(mut rows: Vec<usize>) -> Vec<Range<usize>> {
    rows.sort_unstable();
    let mut out: Vec<Range<usize>> = Vec::new();
    for row in rows {
        match out.last_mut() {
            Some(range) if range.end == row => range.end = row + 1,
            _ => out.push(row..row + 1),
        }
    }
    out
}
