//! 按最后消费者事件规划显存 arena、FFN/注意力分块计划
//! 锁页双缓冲与 H2D 流水计划以及长视频计划/预算对齐。
//!
//! 全部为纯主机侧计划（无 GPU 符号、无 CUDA），永远可编译、可单测；设备侧
//! 执行在 sm70 路径。
//!
//! 接入点：
//! - `ArenaPlan`：tp4 的 scratch `Arena` 应按本计划的槽位与生命周期一次性
//!   分配；`slot_of`/`slots` 是纯数据类型，执行器只读，不反查；
//! - `LayerPhases`/`LayerAlignment`：engine 每层提交阶段事件时按
//!   `events` 序号打点（compute/comm 流各自 Fence），跨流复用以事件为准；
//! - `H2dPipelinePlan`/`PipelineOverlapPlan`：`weights::load::load_rank_to_device`
//!   的锁页双缓冲与解包/H2D/GPU 三阶段顺序契约；
//! - `InterLayerPipeline`：层组预取与层间流水的事件顺序，使预取与下一层
//!   非隐藏依赖计算重叠。
//!
//! 约束：
//! - 事件按序号全序；同一槽位内，新写入开始之前旧读必须完成。用事件依赖
//!   表达：张量生命区间 $[\text{write\_event},\ \text{last\_read\_event}]$
//!   不重叠，或重叠时消费者（读）事件在前——同事件内先读后写由计算流
//!   顺序保证安全（同一 stream 内读操作先于写操作完成）；
//! - 禁止异步读写重叠：两张量若 $A.\text{last\_read} > B.\text{write}$
//!   且 $B.\text{last\_read} > A.\text{write}$（真正的异步交叠），强制
//!   同槽时报错（`build_with_hints` 负例）；
//! - 只做 FP16；张量字节一律 16 字节对齐；热路径（每层迭代）不新增分配。

use std::ops::Range;

use crate::error::{Error, Result};
use crate::weights::budget::Budget;

/// FP16 元素数的 16 字节对齐字节数：$\lceil 2n / 16 \rceil \cdot 16$。
pub fn fp16_bytes(elements: usize) -> usize {
    (elements * 2 + 15) & !15
}

/// 阶段事件（按 `ArenaPlan::events` 中的序号全序）。
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    /// 阶段名（诊断用），如 `qkv_proj`、`comm_attn`。
    pub label: &'static str,
}

impl Event {
    pub fn new(label: &'static str) -> Self {
        Self { label }
    }
}

/// 一个临时张量的生命周期规格。
///
/// 形状/布局：字节数为 16 字节对齐的连续区间（槽内偏移由执行器排布）。
/// 单位：字节。`write_event` 是写入开始的阶段事件序号，
/// `last_read_event` 是最后一次读取发生的阶段事件序号；生命区间为
/// $[\text{write\_event},\ \text{last\_read\_event}]$（含端点）。
/// 所有权：纯数据；同一张量可在多个层迭代中复用（每层重新走事件）。
/// 错误条件（[`TempSpec::new`]）：字节为 0 或未 16 字节对齐；
/// 写事件晚于最后读事件。
#[derive(Clone, Debug, PartialEq)]
pub struct TempSpec {
    pub name: String,
    pub bytes: usize,
    pub write_event: usize,
    pub last_read_event: usize,
}

impl TempSpec {
    pub fn new(
        name: impl Into<String>,
        bytes: usize,
        write_event: usize,
        last_read_event: usize,
    ) -> Result<Self> {
        let name = name.into();
        if bytes == 0 {
            return Err(Error::shape(format!("{name}: 临时张量字节数为 0")));
        }
        if bytes % 16 != 0 {
            return Err(Error::shape(format!(
                "{name}: 临时张量字节数 {bytes} 未 16 字节对齐"
            )));
        }
        if write_event > last_read_event {
            return Err(Error::spec(format!(
                "{name}: 写事件 {write_event} 晚于最后读事件 {last_read_event}"
            )));
        }
        Ok(Self {
            name,
            bytes,
            write_event,
            last_read_event,
        })
    }

    /// 两临时张量能否共用同一槽位。
    ///
    /// 规则：旧读在新写开始之前完成。`last_read <= 对方
    /// write` 视为安全（同事件内同一计算流先读后写）；否则若双向都成立
    /// “对方读晚于自己写”，即真正的异步交叠，不安全。
    pub fn shares_slot_with(&self, other: &TempSpec) -> bool {
        self.last_read_event <= other.write_event || other.last_read_event <= self.write_event
    }
}

/// 一个槽位：固定容量 + 按写入事件升序的占用者（临时张量下标）。
#[derive(Clone, Debug, PartialEq)]
pub struct Slot {
    /// 槽容量（字节）= 占用者中最大字节数。
    pub capacity: usize,
    /// 占用者（临时张量下标），按 write_event 升序。
    pub occupants: Vec<usize>,
}

/// 一层的 arena 计划。
///
/// 形状/布局：`slots` 是 arena 一次性大块分配的槽位表，槽容量 16 字节
/// 对齐，偏移由执行器按序排布（`total_slot_bytes` 为整块字节数）。
/// 单位：字节。
/// 所有权：纯数据，可跨线程共享；不拥有显存。
/// 错误条件见 [`ArenaPlan::build_with_hints`]。
#[derive(Clone, Debug, PartialEq)]
pub struct ArenaPlan {
    pub events: Vec<Event>,
    pub temps: Vec<TempSpec>,
    /// 每个临时张量所在槽位下标。
    pub slot_of: Vec<usize>,
    pub slots: Vec<Slot>,
    /// 活跃峰值：任一事件同时存活的临时张量数（槽数下界）。
    pub max_live: usize,
    /// 峰值临时字节：任一事件同时存活的临时张量字节和（不含常驻
    /// hidden，后者由调用方按 $2 \cdot T \cdot \text{hidden}$ 另计）。
    pub peak_bytes: usize,
    /// 槽容量和（= 一次性大块分配字节数，恒 ≥ peak_bytes；当最大张量
    /// 装不进任何兼容槽时会比活跃峰值多一个专用槽）。
    pub total_slot_bytes: usize,
}

/// 并查集：找根（路径压平）。
fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
        root = parent[root];
    }
    while parent[x] != root {
        (x, parent[x]) = (parent[x], root);
    }
    root
}

impl ArenaPlan {
    /// 无强制同槽要求的最优打包（槽数下界 = 活跃峰值；受槽容量约束时
    /// 可能多出专用槽，见 `total_slot_bytes` 注释）。
    pub fn build(events: Vec<Event>, temps: Vec<TempSpec>) -> Result<Self> {
        Self::build_with_hints(events, temps, &[])
    }

    /// 带强制同槽要求（hints：临时张量下标对）的打包。
    ///
    /// 负例：hint 的两张量异步交叠（读后写违例）时返回
    /// `Spec` 错误，带两名字与各自事件序号。
    ///
    /// 错误条件：事件序号越界；`TempSpec` 非法；hint 下标越界或自指；
    /// hint 内两两异步交叠（违反“旧读在新写开始前完成”）。
    pub fn build_with_hints(
        events: Vec<Event>,
        temps: Vec<TempSpec>,
        hints: &[(usize, usize)],
    ) -> Result<Self> {
        let event_count = events.len();
        for temp in &temps {
            if temp.write_event >= event_count || temp.last_read_event >= event_count {
                return Err(Error::spec(format!(
                    "{}: 事件序号超出事件表长度 {event_count}",
                    temp.name
                )));
            }
        }
        // hint 校验 + 并查集成组。
        let mut parent: Vec<usize> = (0..temps.len()).collect();
        for &(a, b) in hints {
            if a >= temps.len() || b >= temps.len() || a == b {
                return Err(Error::spec(format!(
                    "hint ({a}, {b}) 下标越界或自指（临时张量表长 {}）",
                    temps.len()
                )));
            }
            if !temps[a].shares_slot_with(&temps[b]) {
                return Err(Error::spec(format!(
                    "强制同槽违例：{} [{}..={}] 与 {} [{}..={}] 异步交叠，旧读未在新写开始前完成",
                    temps[a].name,
                    temps[a].write_event,
                    temps[a].last_read_event,
                    temps[b].name,
                    temps[b].write_event,
                    temps[b].last_read_event
                )));
            }
            let (ra, rb) = (find_root(&mut parent, a), find_root(&mut parent, b));
            if ra != rb {
                parent[ra] = rb;
            }
        }

        // 按组打包：组内成员共享一个槽；组按最小 write_event 排序，
        // 同写事件按生命区间短者优先、字节大者优先（确定性）。
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut seen: Vec<bool> = vec![false; temps.len()];
        for i in 0..temps.len() {
            if seen[i] {
                continue;
            }
            let root = find_root(&mut parent, i);
            let mut group: Vec<usize> = Vec::new();
            for j in i..temps.len() {
                if !seen[j] && find_root(&mut parent, j) == root {
                    group.push(j);
                    seen[j] = true;
                }
            }
            group.sort_by_key(|&j| (temps[j].write_event, temps[j].last_read_event));
            groups.push(group);
        }
        groups.sort_by_key(|g| {
            let first = g[0];
            (
                temps[first].write_event,
                temps[first].last_read_event,
                std::cmp::Reverse(temps[first].bytes),
            )
        });

        let mut slots: Vec<Slot> = Vec::new();
        let mut slot_of = vec![0usize; temps.len()];
        for group in &groups {
            let group_bytes = group.iter().map(|&i| temps[i].bytes).max().unwrap();
            let group_write = group.iter().map(|&i| temps[i].write_event).min().unwrap();
            let mut best = None;
            for (s, slot) in slots.iter().enumerate() {
                let Some(&last) = slot.occupants.last() else {
                    continue;
                };
                if temps[last].last_read_event <= group_write && slot.capacity >= group_bytes {
                    let gap = slot.capacity - group_bytes;
                    if best.map_or(true, |(_, g)| gap < g) {
                        best = Some((s, gap));
                    }
                }
            }
            let slot = match best {
                Some((s, _)) => s,
                None => {
                    slots.push(Slot {
                        capacity: group_bytes,
                        occupants: Vec::with_capacity(group.len()),
                    });
                    slots.len() - 1
                }
            };
            for &i in group {
                slot_of[i] = slot;
                slots[slot].occupants.push(i);
            }
        }

        let live_at = |e: usize| -> usize {
            temps
                .iter()
                .filter(|t| t.write_event <= e && e <= t.last_read_event)
                .count()
        };
        let bytes_at = |e: usize| -> usize {
            temps
                .iter()
                .filter(|t| t.write_event <= e && e <= t.last_read_event)
                .map(|t| t.bytes)
                .sum()
        };
        let plan = Self {
            max_live: (0..event_count.max(1)).map(live_at).max().unwrap_or(0),
            peak_bytes: (0..event_count.max(1)).map(bytes_at).max().unwrap_or(0),
            total_slot_bytes: slots.iter().map(|s| s.capacity).sum(),
            events,
            temps,
            slot_of,
            slots,
        };
        plan.verify()?;
        Ok(plan)
    }

    /// 重新校验全部约束（执行器接入前的最后一道主机侧检查）。
    ///
    /// 错误条件：槽内相邻占用者异步交叠；容量小于占用者字节；
    /// 活跃峰值/峰值字节与重新计算不符。
    pub fn verify(&self) -> Result<()> {
        for (s, slot) in self.slots.iter().enumerate() {
            if slot.capacity
                < slot
                    .occupants
                    .iter()
                    .map(|&i| self.temps[i].bytes)
                    .max()
                    .unwrap_or(0)
            {
                return Err(Error::spec(format!("槽 {s} 容量小于占用者最大字节")));
            }
            for pair in slot.occupants.windows(2) {
                let (a, b) = (self.temps[pair[0]].clone(), self.temps[pair[1]].clone());
                if !a.shares_slot_with(&b) {
                    return Err(Error::spec(format!(
                        "槽 {s} 异步读写重叠：{} 与 {}（禁止在新写入开始前旧读未完成）",
                        a.name, b.name
                    )));
                }
            }
        }
        let event_count = self.events.len().max(1);
        let live = (0..event_count)
            .map(|e| self.live_at(e).len())
            .max()
            .unwrap_or(0);
        let bytes = (0..event_count)
            .map(|e| self.live_bytes_at(e))
            .max()
            .unwrap_or(0);
        if live != self.max_live || bytes != self.peak_bytes {
            return Err(Error::spec(format!(
                "峰值字段与重新计算不符（live {live} vs {}，bytes {bytes} vs {}）",
                self.max_live, self.peak_bytes
            )));
        }
        Ok(())
    }

    /// 事件 `event` 上存活的临时张量下标（按张量表顺序）。
    pub fn live_at(&self, event: usize) -> Vec<usize> {
        (0..self.temps.len())
            .filter(|&i| {
                self.temps[i].write_event <= event && event <= self.temps[i].last_read_event
            })
            .collect()
    }

    /// 事件 `event` 上存活临时张量的字节和（不含常驻 hidden）。
    pub fn live_bytes_at(&self, event: usize) -> usize {
        self.live_at(event)
            .iter()
            .map(|&i| self.temps[i].bytes)
            .sum()
    }

    /// 事件 `event` 的槽位时间线：(槽位, 临时张量名, 字节)。
    pub fn slot_timeline(&self, event: usize) -> Vec<(usize, &str, usize)> {
        self.live_at(event)
            .iter()
            .map(|&i| {
                (
                    self.slot_of[i],
                    self.temps[i].name.as_str(),
                    self.temps[i].bytes,
                )
            })
            .collect()
    }
}

/// 一层六阶段（参照 TP4 规则 与 tp4.rs scratch 槽表）的事件序号。
///
/// 阶段序列：qkv 投影 → 拆头/SDPA → out_proj → comm → FFN → comm。
/// 每个阶段一个事件（comm 为原地 SUM + 门控残差，不新增临时张量）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerPhases {
    /// qkv 投影（写 QKV 本地 [T, 3·inner/4]）。
    pub qkv: usize,
    /// 拆头（读 QKV，写 Q/K/V 各 [T, inner/4]；同事件先读后写）。
    pub split: usize,
    /// SDPA（读 Q/K/V，写注意力输出 [T, inner/4]，本地头）。
    pub sdpa: usize,
    /// out_proj（读注意力输出，GEMM beta=1 累加进注意力 delta [T, hidden]）。
    pub out_proj: usize,
    /// 注意力归约（原地 SUM + 门控残差进 hidden）。
    pub comm_attn: usize,
    /// fc1（写本地 fc1 输出 [T, 2·ffn/4]）。
    pub fcnorm_fc1: usize,
    /// swiglu + fc2（读 fc1，写 swiglu 中间 [T, ffn/4]，GEMM beta=1
    /// 累加进 FFN delta [T, hidden]）。
    pub swiglu_fc2: usize,
    /// FFN 归约。
    pub comm_ffn: usize,
}

impl LayerPhases {
    /// 标准（不分块）一层事件表：8 个事件。
    pub const fn standard() -> Self {
        Self {
            qkv: 0,
            split: 1,
            sdpa: 2,
            out_proj: 3,
            comm_attn: 4,
            fcnorm_fc1: 5,
            swiglu_fc2: 6,
            comm_ffn: 7,
        }
    }
}

/// 标准一层临时张量表（字节公式与 `weights::budget` 一致）：
///
/// - QKV：$2 \cdot T \cdot 3\,\text{inner}/4$；
/// - Q/K/V 与注意力输出：$2 \cdot T \cdot \text{inner}/4$（每卡本地头）；
/// - 注意力 delta 与 FFN delta：$2 \cdot T \cdot \text{hidden}$（SUM 缓冲）；
/// - fc1：$2 \cdot T \cdot 2\,\text{ffn}/4$；swiglu 中间：$2 \cdot T \cdot \text{ffn}/4$。
///
/// 错误条件：tokens/hidden/inner/ffn/ranks 为 0（TempSpec 字节 0 或
/// 未对齐时报 Shape）。
pub fn standard_layer_temps(
    tokens: usize,
    hidden: usize,
    inner: usize,
    ffn: usize,
    ranks: usize,
) -> Result<(Vec<Event>, Vec<TempSpec>)> {
    let phases = LayerPhases::standard();
    let two = |elements: usize| elements * 2;
    let local = inner / ranks;
    let events = vec![
        Event::new("qkv_proj"),
        Event::new("split_heads"),
        Event::new("sdpa"),
        Event::new("out_proj"),
        Event::new("comm_attn"),
        Event::new("fcnorm_fc1"),
        Event::new("swiglu_fc2"),
        Event::new("comm_ffn"),
    ];
    let temps = vec![
        TempSpec::new("qkv", two(tokens * 3 * local), phases.qkv, phases.split)?,
        TempSpec::new("q", two(tokens * local), phases.split, phases.sdpa)?,
        TempSpec::new("k", two(tokens * local), phases.split, phases.sdpa)?,
        TempSpec::new("v", two(tokens * local), phases.split, phases.sdpa)?,
        TempSpec::new(
            "attn_out",
            two(tokens * local),
            phases.sdpa,
            phases.out_proj,
        )?,
        TempSpec::new(
            "attn_delta",
            two(tokens * hidden),
            phases.out_proj,
            phases.comm_attn,
        )?,
        TempSpec::new(
            "fc1",
            two(tokens * 2 * ffn / ranks),
            phases.fcnorm_fc1,
            phases.swiglu_fc2,
        )?,
        TempSpec::new(
            "swiglu_out",
            two(tokens * ffn / ranks),
            phases.swiglu_fc2,
            phases.swiglu_fc2,
        )?,
        TempSpec::new(
            "ffn_delta",
            two(tokens * hidden),
            phases.swiglu_fc2,
            phases.comm_ffn,
        )?,
    ];
    Ok((events, temps))
}

/// 标准一层 arena 计划（不分块）。
pub fn standard_layer_plan(
    tokens: usize,
    hidden: usize,
    inner: usize,
    ffn: usize,
    ranks: usize,
) -> Result<ArenaPlan> {
    let (events, temps) = standard_layer_temps(tokens, hidden, inner, ffn, ranks)?;
    ArenaPlan::build(events, temps)
}

/// FFN 按 token 分块计划。
///
/// 规则固定值：分块只切计算、不切通信——每个块写完整局部输出的连续切片
/// 整段局部输出写完后**只做一次**归约（通信次数 = 1/层，与整段归约
/// 相同；若改成分块通信必须重新记录通信次数，见 TP4 规则）。
/// 分块边界必须落在 token 上（块长整除，尾块取余）。
///
/// 与 arena 的对接：块缓冲复用同一 FFN 槽——块 $i$ 的 fc1/swiglu
/// 临时量生命区间 $[\text{e}_{2i},\ \text{e}_{2i+1}]$ 互不重叠，全部落进
/// 同一槽（容量 = 最大块字节）；`ffn_delta` 为整段 [T, hidden]，从首块
/// 写入活到整段归约（见 [`chunked_layer_plan`]）。
#[derive(Clone, Debug, PartialEq)]
pub struct FfnChunkPlan {
    pub tokens: usize,
    pub chunk: usize,
    /// token 区间（左闭右开），顺序不重叠、覆盖 $[0,\ \text{tokens})$。
    pub ranges: Vec<Range<usize>>,
    /// 归约次数（恒为 1：先写完整局部输出再做一次归约）。
    pub comm_count: usize,
}

impl FfnChunkPlan {
    /// 错误条件：tokens 或 chunk 为 0。
    pub fn new(tokens: usize, chunk: usize) -> Result<Self> {
        if tokens == 0 || chunk == 0 {
            return Err(Error::spec(format!(
                "FFN 分块计划 tokens={tokens} chunk={chunk}，两者必须 ≥ 1"
            )));
        }
        let mut ranges = Vec::new();
        let mut start = 0;
        while start < tokens {
            let end = std::cmp::min(start + chunk, tokens);
            ranges.push(start..end);
            start = end;
        }
        Ok(Self {
            tokens,
            chunk,
            ranges,
            comm_count: 1,
        })
    }

    /// 覆盖性：顺序、不重叠、边界落在 token 上、覆盖全段。
    pub fn is_partition(&self) -> bool {
        let mut next = 0;
        self.ranges.iter().all(|range| {
            let ok = range.start == next && range.end <= self.tokens;
            next = range.end.max(next);
            ok
        }) && next == self.tokens
    }

    /// 块数。
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// FFN 阶段事件序号：每块两事件（fc1 块 $i$ 在 `fcnorm_fc1 + 2i`，
    /// swiglu+fc2 块 $i$ 在 `+2i+1`），末事件为整段归约。
    pub fn phase_events(&self, fcnorm_fc1: usize) -> Vec<usize> {
        let n = self.ranges.len();
        (0..2 * n)
            .map(|i| fcnorm_fc1 + i)
            .chain(std::iter::once(fcnorm_fc1 + 2 * n))
            .collect()
    }
}

/// FFN 分块（含尾块）的一层事件与临时张量表。
///
/// 事件：0..4 固定（qkv/split/sdpa/out_proj/comm_attn）；每块两事件
/// （fc1 块 $i$ 写 `fc1_c{i}`，swiglu+fc2 块 $i$ 写 `swiglu_c{i}` 并把
/// 局部输出累加进整段 `ffn_delta`）；末事件 `comm_ffn`（唯一归约）。
pub fn chunked_layer_plan(
    tokens: usize,
    hidden: usize,
    inner: usize,
    ffn: usize,
    ranks: usize,
    ffn_chunk_tokens: usize,
) -> Result<ArenaPlan> {
    let chunk_plan = FfnChunkPlan::new(tokens, ffn_chunk_tokens)?;
    let phases = LayerPhases::standard();
    let two = |elements: usize| elements * 2;
    let local = inner / ranks;
    let n = chunk_plan.ranges.len();
    let mut events = vec![
        Event::new("qkv_proj"),
        Event::new("split_heads"),
        Event::new("sdpa"),
        Event::new("out_proj"),
        Event::new("comm_attn"),
    ];
    for _ in 0..n {
        events.push(Event::new("fc1_chunk"));
        events.push(Event::new("swiglu_fc2_chunk"));
    }
    events.push(Event::new("comm_ffn"));
    let comm_ffn = events.len() - 1;

    let mut temps = vec![
        TempSpec::new("qkv", two(tokens * 3 * local), phases.qkv, phases.split)?,
        TempSpec::new("q", two(tokens * local), phases.split, phases.sdpa)?,
        TempSpec::new("k", two(tokens * local), phases.split, phases.sdpa)?,
        TempSpec::new("v", two(tokens * local), phases.split, phases.sdpa)?,
        TempSpec::new(
            "attn_out",
            two(tokens * local),
            phases.sdpa,
            phases.out_proj,
        )?,
        TempSpec::new(
            "attn_delta",
            two(tokens * hidden),
            phases.out_proj,
            phases.comm_attn,
        )?,
    ];
    // ffn_delta：整段 [T, hidden]，首块 swiglu+fc2 写入 → 整段归约读取。
    let delta_write = phases.fcnorm_fc1 + 1;
    for (i, range) in chunk_plan.ranges.iter().enumerate() {
        let c = range.len();
        let fc1_event = phases.fcnorm_fc1 + 2 * i;
        let fc2_event = fc1_event + 1;
        temps.push(TempSpec::new(
            format!("fc1_c{i}"),
            two(c * 2 * ffn / ranks),
            fc1_event,
            fc2_event,
        )?);
        temps.push(TempSpec::new(
            format!("swiglu_c{i}"),
            two(c * ffn / ranks),
            fc2_event,
            fc2_event,
        )?);
    }
    temps.push(TempSpec::new(
        "ffn_delta",
        two(tokens * hidden),
        delta_write,
        comm_ffn,
    )?);
    ArenaPlan::build(events, temps)
}

/// 注意力按查询行分块计划。
///
/// 与 E 组局部窗口的明确区分：每个查询块使用**全长 K/V 与全局 softmax
/// 范围**（块内行只看自己序列段内的全部键，绝不只看块邻域）；分块只
/// 切投影/输出工作集，不改注意力语义。E 组（Sol-Attn/SLA/窗口）是显式
/// 选块/掩码的近似路径，默认关闭，与本计划互斥使用。
#[derive(Clone, Debug, PartialEq)]
pub struct AttnChunkPlan {
    pub tokens: usize,
    /// 查询块长（可配）。
    pub query_chunk: usize,
    /// 查询行区间（左闭右开），覆盖 $[0,\ \text{tokens})$。
    pub ranges: Vec<Range<usize>>,
    /// 恒为 true：每块用全长 K/V 与全局 softmax 范围。
    pub full_kv: bool,
}

impl AttnChunkPlan {
    /// 错误条件：tokens 或 query_chunk 为 0。
    pub fn new(tokens: usize, query_chunk: usize) -> Result<Self> {
        if tokens == 0 || query_chunk == 0 {
            return Err(Error::spec(format!(
                "注意力分块计划 tokens={tokens} query_chunk={query_chunk}，两者必须 ≥ 1"
            )));
        }
        let mut ranges = Vec::new();
        let mut start = 0;
        while start < tokens {
            let end = std::cmp::min(start + query_chunk, tokens);
            ranges.push(start..end);
            start = end;
        }
        Ok(Self {
            tokens,
            query_chunk,
            ranges,
            full_kv: true,
        })
    }

    /// 块数。
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
}

/// 主机稠密 SDPA 参考（f64，段内全局 softmax，段间不可见）。
///
/// 形状/布局：`q`/`k`/`v` 均为 $[T,\ \text{heads},\ \text{head\_dim}]$
/// 行主序（像素主序：行 → 头 → 维）。`cu` 为序列段边界
/// $[0,\ s_1,\ \dots,\ T]$。缩放 $1/\sqrt{\text{head\_dim}}$；softmax
/// 先减行最大值再归一化（f64）。
/// 单位：f64。返回与 `q` 同形状的输出。
/// 错误条件：`q`/`k`/`v` 长度不一致或不是 $T \cdot \text{heads} \cdot
/// \text{head\_dim}$；`cu` 空、不从 0 开始或递减；head_dim 为 0。
pub fn dense_sdpa_reference(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    cu: &[usize],
    head_dim: usize,
) -> Result<Vec<f64>> {
    let (_tokens, heads) = check_sdpa_inputs(q, k, v, cu, head_dim)?;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0f64; q.len()];
    for segment in cu.windows(2) {
        let (a, b) = (segment[0], segment[1]);
        if a == b {
            continue;
        }
        for t in a..b {
            for h in 0..heads {
                let scores = row_scores(q, k, t, h, a, b, head_dim, heads, scale);
                write_row(&mut out, v, t, h, a, b, &scores, head_dim, heads);
            }
        }
    }
    Ok(out)
}

/// 按查询行分块的 SDPA（f64 参考）：每块用全长 K/V 与全局 softmax
/// 范围，逐行与 [`dense_sdpa_reference`] 同式（块只改变行的处理顺序）。
///
/// 形状/布局/单位/错误条件同 [`dense_sdpa_reference`]；`plan.tokens`
/// 必须等于 `cu` 总长。
pub fn chunked_sdpa_reference(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    cu: &[usize],
    head_dim: usize,
    plan: &AttnChunkPlan,
) -> Result<Vec<f64>> {
    let (tokens, heads) = check_sdpa_inputs(q, k, v, cu, head_dim)?;
    if plan.tokens != tokens {
        return Err(Error::shape(format!(
            "分块计划 tokens={} 与 cu 总长 {tokens} 不符",
            plan.tokens
        )));
    }
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0f64; q.len()];
    for range in &plan.ranges {
        for t in range.clone() {
            // 全局 softmax 范围 = t 所在段全长。
            let segment = cu
                .windows(2)
                .find(|w| w[0] <= t && t < w[1])
                .ok_or_else(|| Error::shape(format!("查询行 {t} 不在任何段内")))?;
            let (a, b) = (segment[0], segment[1]);
            for h in 0..heads {
                let scores = row_scores(q, k, t, h, a, b, head_dim, heads, scale);
                write_row(&mut out, v, t, h, a, b, &scores, head_dim, heads);
            }
        }
    }
    Ok(out)
}

/// SDPA 输入校验，返回 (tokens, heads)。
fn check_sdpa_inputs(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    cu: &[usize],
    head_dim: usize,
) -> Result<(usize, usize)> {
    if q.len() != k.len() || q.len() != v.len() || head_dim == 0 {
        return Err(Error::shape("q/k/v 长度不一致或 head_dim 为 0"));
    }
    let tokens = *cu.last().ok_or_else(|| Error::shape("cu 为空"))?;
    if cu.first() != Some(&0) || cu.windows(2).any(|w| w[0] > w[1]) {
        return Err(Error::shape("cu 必须从 0 开始且非递减"));
    }
    let per_token = q.len() / tokens.max(1);
    if tokens * per_token != q.len() || per_token % head_dim != 0 || per_token / head_dim == 0 {
        return Err(Error::shape("q 长度不是 T×heads×head_dim"));
    }
    Ok((tokens, per_token / head_dim))
}

/// 查询行 t（头 h）对段 $[a, b)$ 的打分：$q_t \cdot k_s^\top /
/// \sqrt{d}$，f64 内积。
fn row_scores(
    q: &[f64],
    k: &[f64],
    t: usize,
    h: usize,
    a: usize,
    b: usize,
    head_dim: usize,
    heads: usize,
    scale: f64,
) -> Vec<f64> {
    let q_row = &q[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
    let mut scores = Vec::with_capacity(b - a);
    for s in a..b {
        let k_row = &k[(s * heads + h) * head_dim..(s * heads + h + 1) * head_dim];
        let mut dot = 0f64;
        for d in 0..head_dim {
            dot += q_row[d] * k_row[d];
        }
        scores.push(dot * scale);
    }
    scores
}

/// 行最大值减除 + 归一化后加权求和 V，写入输出行。
fn write_row(
    out: &mut [f64],
    v: &[f64],
    t: usize,
    h: usize,
    a: usize,
    b: usize,
    scores: &[f64],
    head_dim: usize,
    heads: usize,
) {
    let max_score = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = scores.iter().map(|s| (s - max_score).exp()).sum();
    let o_row = &mut out[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
    for d in 0..head_dim {
        let mut acc = 0f64;
        for (i, s) in (a..b).enumerate() {
            let p = (scores[i] - max_score).exp() / sum;
            let v_row = &v[(s * heads + h) * head_dim..(s * heads + h + 1) * head_dim];
            acc += p * v_row[d];
        }
        o_row[d] = acc;
    }
}

/// 锁页双缓冲与独立拷贝流的计划层。
///
/// 纪律：N 张量 × 2 槽，张量 $i$ 用槽 $i \bmod 2$；槽位复用必须以
/// 事件确认为准——上一占用者 $i-2$ 的 h2d 完成事件（confirm）早于
/// 本张量写入开始（decode/gather），即
/// $\text{confirm}(i-2) < \text{decode}(i)$。CPU 解包、H2D 与 GPU 计算
/// 的三阶段重叠见 [`PipelineOverlapPlan`]。
///
/// 形状/布局：事件序号全局递增（主机侧计划序，不是墙钟）。单位：序号/
/// 字节。所有权：纯数据。执行在 sm70 路径（`load_rank_to_device` 已有
/// 锁页双缓冲 + 独立 copy 流 + 事件确认；本计划是其顺序契约，未上机
/// 验证）。
#[derive(Clone, Debug, PartialEq)]
pub struct H2dTensorPlan {
    /// 张量键（诊断用）。
    pub key: String,
    /// 本张量设备字节数（16 字节对齐，≤ 槽容量）。
    pub bytes: usize,
    /// 锁页槽位（0/1）。
    pub slot: usize,
    /// CPU 解包/gather 完成（写入该槽）的事件序号。
    pub decode_event: usize,
    /// h2d 提交（copy 流）的事件序号。
    pub h2d_event: usize,
    /// h2d 完成确认（copy 流事件）的事件序号。
    pub confirm_event: usize,
}

/// N 张量 × 双槽的 H2D 流水线计划。
#[derive(Clone, Debug, PartialEq)]
pub struct H2dPipelinePlan {
    pub slot_capacity: usize,
    pub tensors: Vec<H2dTensorPlan>,
}

impl H2dPipelinePlan {
    /// 生成事件：每张量 3 事件（decode/h2d/confirm），全局递增；槽位
    /// $i \bmod 2$。
    ///
    /// 错误条件：张量为空；张量字节为 0、未 16 字节对齐或超过
    /// `slot_capacity`（错误带键与本次申请量/槽容量）。
    pub fn build(tensors: &[(&str, usize)], slot_capacity: usize) -> Result<Self> {
        if tensors.is_empty() {
            return Err(Error::spec("H2D 流水线计划至少需要一个张量"));
        }
        let mut plans = Vec::with_capacity(tensors.len());
        for (i, (key, bytes)) in tensors.iter().enumerate() {
            if *bytes == 0 || *bytes % 16 != 0 {
                return Err(Error::shape(format!(
                    "{key}: 字节 {bytes} 为 0 或未 16 字节对齐"
                )));
            }
            if *bytes > slot_capacity {
                return Err(Error::shape(format!(
                    "{key}: 本次申请 {bytes} 字节超出锁页槽容量 {slot_capacity} 字节"
                )));
            }
            plans.push(H2dTensorPlan {
                key: (*key).to_owned(),
                bytes: *bytes,
                slot: i % 2,
                decode_event: 3 * i,
                h2d_event: 3 * i + 1,
                confirm_event: 3 * i + 2,
            });
        }
        let plan = Self {
            slot_capacity,
            tensors: plans,
        };
        plan.verify()?;
        Ok(plan)
    }

    /// 顺序校验：decode < h2d < confirm（同张量）；同槽复用时
    /// confirm(i−2) < decode(i)（事件确认后才复用槽位）。
    pub fn verify(&self) -> Result<()> {
        for tensor in &self.tensors {
            if !(tensor.decode_event < tensor.h2d_event && tensor.h2d_event < tensor.confirm_event)
            {
                return Err(Error::spec(format!(
                    "{}: decode/h2d/confirm 事件顺序违例",
                    tensor.key
                )));
            }
            if tensor.bytes > self.slot_capacity {
                return Err(Error::spec(format!("{}: 字节超槽容量", tensor.key)));
            }
        }
        for i in 2..self.tensors.len() {
            let (prev, cur) = (&self.tensors[i - 2], &self.tensors[i]);
            if prev.slot == cur.slot && !(prev.confirm_event < cur.decode_event) {
                return Err(Error::spec(format!(
                    "{}: 槽 {} 在 {} 的 confirm({}) 完成前被 {} 复用",
                    cur.key, cur.slot, prev.key, prev.confirm_event, cur.key
                )));
            }
        }
        Ok(())
    }
}

/// CPU 解包 / H2D / GPU 计算三阶段重叠计划与顺序校验。
///
/// 重叠语义：张量 $i$ 的 CPU 解包（cpu 流）可与张量 $i-1$ 的 h2d
/// （copy 流）及张量 $i-2$ 的 GPU 消费（compute 流）同时进行——三者
/// 在不同流、不共享数据依赖；唯一硬依赖是槽复用纪律
/// （`confirm(i-2) < decode(i)`，已含在 [`H2dPipelinePlan`]）与
/// GPU 消费依赖本张量 confirm（$\text{gpu\_use}(i)$ 依赖
/// $\text{confirm}(i)$）。
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineOverlapPlan {
    /// 事件表：(流, 张量下标, 阶段)，阶段 ∈ {unpack, h2d, gpu_use}。
    pub events: Vec<(&'static str, usize, &'static str)>,
    /// 允许的重叠对：(事件下标, 事件下标)——两事件在不同流且无数据
    /// 依赖，可同时执行。
    pub overlaps: Vec<(usize, usize)>,
}

impl PipelineOverlapPlan {
    /// 由 H2D 计划生成三阶段重叠计划。
    ///
    /// 事件序（提交序）：每张量依次 unpack/h2d/gpu_use（序号
    /// $3i, 3i+1, 3i+2$）；重叠对为
    /// $\text{unpack}(i+1)$ ∥ $\text{h2d}(i)$ 与
    /// $\text{unpack}(i+2)$ ∥ $\text{gpu\_use}(i)$（槽复用纪律仍由
    /// confirm 事件约束 gpu_use 之前的写入）。
    pub fn build(pipeline: &H2dPipelinePlan) -> Self {
        let n = pipeline.tensors.len();
        let mut events = Vec::new();
        for i in 0..n {
            events.push(("cpu", i, "unpack"));
            events.push(("copy", i, "h2d"));
            events.push(("compute", i, "gpu_use"));
        }
        let mut overlaps = Vec::new();
        for i in 0..n {
            if i + 1 < n {
                overlaps.push((3 * (i + 1), 3 * i + 1)); // unpack(i+1) ∥ h2d(i)
            }
            if i + 2 < n {
                overlaps.push((3 * (i + 2), 3 * i + 2)); // unpack(i+2) ∥ gpu_use(i)
            }
        }
        Self { events, overlaps }
    }

    /// 顺序校验：重叠对必须分属不同流；同张量阶段序 unpack < h2d <
    /// gpu_use；gpu_use(i) 的提交排在 h2d(i) 之后（confirm 在计划层由
    /// H2dPipelinePlan 固定住）。
    pub fn verify(&self) -> Result<()> {
        for &(a, b) in &self.overlaps {
            if self.events[a].0 == self.events[b].0 {
                return Err(Error::spec(format!(
                    "重叠对 ({a}, {b}) 在同一流 {}，不构成重叠",
                    self.events[a].0
                )));
            }
        }
        for tensor in 0..(self.events.len() / 3) {
            let (e0, e1, e2) = (3 * tensor, 3 * tensor + 1, 3 * tensor + 2);
            if !(self.events[e0].2 == "unpack"
                && self.events[e1].2 == "h2d"
                && self.events[e2].2 == "gpu_use")
            {
                return Err(Error::spec(format!("张量 {tensor} 阶段表顺序违例")));
            }
        }
        Ok(())
    }
}

/// 层间流水事件。
///
/// 流：compute（计算流）/ comm（NVLink 通信流）/ copy（PCIe 拷贝流）。
/// 顺序语义：`order` 为提交序（全局递增）；`waits` 记录跨流依赖——
/// 本事件开始前必须等到的事件下标（事件完成，不是提交）。
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineEvent {
    pub label: &'static str,
    pub stream: &'static str,
    pub order: usize,
    /// 跨流等待的事件下标（同一流内的顺序由 stream 自身保证，不重复
    /// 记录）。
    pub waits: Vec<usize>,
}

/// 当前层 comm 与下一层准备的流水计划。
///
/// 纪律：下一层 qkv 依赖当前层 comm 完成（qkv 读当前层归约后的
/// hidden），**不得**提前；下一层非隐藏依赖计算（adaln 表、调制表、
/// 时间嵌入）可与当前层 comm 重叠（不读 hidden）。层组权重预取
/// 走 copy 流，同样只依赖“下一组不再被当前组消费”，见
/// `offload::layer_swap`。
#[derive(Clone, Debug, PartialEq)]
pub struct InterLayerPipeline {
    pub events: Vec<PipelineEvent>,
}

impl InterLayerPipeline {
    /// 标准两层尾段：L 的 swiglu+fc2 → L 的 comm_ffn → N 的 adaLN/
    /// 调制准备 → N 的 qkv。事件下标 0..3。
    ///
    /// 重叠：事件 2（N_prep，compute）与事件 1（L_comm，comm）并行；
    /// 事件 3（N_qkv，compute）等待事件 1 完成（跨流）。
    pub fn build() -> Self {
        let events = vec![
            PipelineEvent {
                label: "L_swiglu_fc2",
                stream: "compute",
                order: 0,
                waits: Vec::new(),
            },
            PipelineEvent {
                label: "L_comm_ffn",
                stream: "comm",
                order: 1,
                // 同进程提交序：L_comm 提交在 L_swiglu_fc2 之后；comm
                // 流等待计算流事件由执行器 Fence 表达，计划层记为等待。
                waits: vec![0],
            },
            PipelineEvent {
                label: "N_adaln_prep",
                stream: "compute",
                order: 2,
                // 不读 hidden：与 L_comm 重叠，只受 compute 流内顺序
                // （L_swiglu_fc2 之后）约束。
                waits: Vec::new(),
            },
            PipelineEvent {
                label: "N_qkv",
                stream: "compute",
                order: 3,
                // 读 L 归约后的 hidden：必须等 L_comm 完成（跨流）。
                waits: vec![1],
            },
        ];
        Self { events }
    }

    /// 顺序校验：waits 下标合法且 order 更早；同一流内 order 递增；
    /// N_qkv 必须等待 L_comm（隐藏依赖不可提前）。
    pub fn verify(&self) -> Result<()> {
        for (i, event) in self.events.iter().enumerate() {
            if event.order != i {
                return Err(Error::spec(format!(
                    "事件 {i} 的提交序 {} 不连续",
                    event.order
                )));
            }
            for &w in &event.waits {
                if w >= i {
                    return Err(Error::spec(format!("事件 {i} 等待了晚于自身的事件 {w}")));
                }
            }
        }
        let qkv = self
            .events
            .iter()
            .position(|e| e.label == "N_qkv")
            .ok_or_else(|| Error::spec("缺少 N_qkv 事件"))?;
        let comm = self
            .events
            .iter()
            .position(|e| e.label == "L_comm_ffn")
            .ok_or_else(|| Error::spec("缺少 L_comm_ffn 事件"))?;
        if !self.events[qkv].waits.contains(&comm) {
            return Err(Error::spec(
                "N_qkv 读当前层归约后的 hidden，必须等待 L_comm_ffn 完成",
            ));
        }
        Ok(())
    }

    /// 可重叠的事件对（不同流、无互相等待）：(L_comm, N_adaln_prep)。
    /// 可重叠的事件对（不同流、无互相等待）：(L_comm, N_adaln_prep)。
    pub fn overlap_pairs(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for i in 0..self.events.len() {
            for j in (i + 1)..self.events.len() {
                let (a, b) = (&self.events[i], &self.events[j]);
                if a.stream != b.stream && !a.waits.contains(&j) && !b.waits.contains(&i) {
                    pairs.push((i, j));
                }
            }
        }
        pairs
    }
}

/// 长视频“计划 vs 预算”对齐。
///
/// 给定 T（如 32768）与网格（本模块只用到 T；段布局见 `dit::layout`），
/// 输出完整一层的槽位时间线与峰值字节，并与 `weights::budget` 的
/// attention/ffn 阶段字节对账。公式一致性固定值
/// 本地 QKV $2 \cdot T \cdot 3\,\text{inner}/4$（T=32768、inner=7168
/// 时 352,321,536 字节）、本地 fc1 $2 \cdot T \cdot 2\,\text{ffn}/4$
/// （469,762,048 字节）。
#[derive(Clone, Debug, PartialEq)]
pub struct LayerAlignment {
    pub plan: ArenaPlan,
    pub tokens: usize,
    pub hidden_bytes: usize,
    /// 每事件一行：(事件序号, 阶段名, 存活临时张量 (名, 字节), 临时字节和)。
    pub timeline: Vec<(usize, String, Vec<(String, usize)>, usize)>,
    /// 整层峰值临时字节（任一事件，不含 hidden）。
    pub peak_temp_bytes: usize,
    /// 整层峰值（含 hidden）。
    pub peak_with_hidden: usize,
}

impl LayerAlignment {
    /// 由任意一层计划生成时间线（不分块/分块通用）。
    pub fn from_plan(plan: ArenaPlan, tokens: usize, hidden: usize) -> Self {
        let hidden_bytes = fp16_bytes(tokens * hidden);
        let mut timeline = Vec::with_capacity(plan.events.len());
        for (e, event) in plan.events.iter().enumerate() {
            let live: Vec<(String, usize)> = plan
                .live_at(e)
                .iter()
                .map(|&i| (plan.temps[i].name.clone(), plan.temps[i].bytes))
                .collect();
            timeline.push((
                e,
                event.label.to_owned(),
                live.clone(),
                live.iter().map(|(_, b)| *b).sum(),
            ));
        }
        let peak_temp_bytes = plan.peak_bytes;
        Self {
            peak_with_hidden: peak_temp_bytes + hidden_bytes,
            plan,
            tokens,
            hidden_bytes,
            timeline,
            peak_temp_bytes,
        }
    }
}

/// “计划 vs 预算”对账结果。
///
/// 关系固定值（T=32768、inner=7168、ffn=14336、hidden=5376）
/// - 每张量公式与权重预算表一致；
/// - attention：预算阶段 = hidden + 2·本地QKV + 注意力输出（QKV 原始
///   缓冲与 Q/K/V 三数组双计的上界）；计划峰值（含 hidden）= 该上界
///   减去一份注意力输出（计划中 QKV 与输出从不同时存活），差额恒为
///   $2 \cdot T \cdot \text{inner}/4$（不分块时）；
/// - ffn：预算阶段 = hidden + 本地 fc1；计划峰值（含 hidden）另含
///   swiglu 中间与 FFN delta（SUM 缓冲，复用注意力 delta 槽），分块时
///   本地 fc1 换为最大块字节 $c \cdot \text{ffn}$。
#[derive(Clone, Debug, PartialEq)]
pub struct Reconciliation {
    pub budget_attention: usize,
    pub budget_ffn: usize,
    pub plan_attention_peak: usize,
    pub plan_ffn_peak: usize,
    /// attention 上界与计划峰值之差（≥ 0）。
    pub attention_gap: usize,
    /// ffn 计划峰值超出预算阶段的字节（= swiglu + delta − 分块节省，
    /// 可为 0 或正；计划如实报告实际生命周期）。
    pub ffn_over: i128,
    /// FFN 分块节省（相对整段 fc1）：$(T - c_{\max}) \cdot \text{ffn}$
    /// （分块时），整段为 0。
    pub ffn_chunk_saving: usize,
}

/// 从预算的阶段表取阶段字节。
fn budget_phase(budget: &Budget, name: &str) -> Result<usize> {
    budget
        .phases
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, b)| *b)
        .ok_or_else(|| Error::spec(format!("预算阶段表缺少 {name}")))
}

/// 计划 vs 预算对账。
///
/// 峰值口径：attention 取事件 1..=3（split/sdpa/out_proj）的最大存活
/// 临时字节 + hidden；ffn 取事件 5.. 的最大存活临时字节 + hidden。
/// 公式固定值：不分块时计划 fc1 字节必须等于
/// `budget_ffn − hidden`（= $2 \cdot T \cdot 2\,\text{ffn}/4$）；本地
/// QKV 必须等于 $2 \cdot T \cdot 3\,\text{inner}/4$（由 q 张量字节
/// 反推 inner 后复核）。
///
/// 错误条件：预算缺阶段；计划缺 qkv/q/fc1 张量；事件表不足 8 个事件；
/// 不分块时 fc1 与公式不符。
pub fn reconcile(budget: &Budget, alignment: &LayerAlignment) -> Result<Reconciliation> {
    let plan = &alignment.plan;
    if plan.events.len() < 8 {
        return Err(Error::spec(format!(
            "一层计划事件数 {} 不足 8，无法定位 attention/ffn 阶段",
            plan.events.len()
        )));
    }
    let hidden_bytes = alignment.hidden_bytes;
    let attention_peak = (1..=3).map(|e| plan.live_bytes_at(e)).max().unwrap_or(0) + hidden_bytes;
    let ffn_peak = (5..plan.events.len())
        .map(|e| plan.live_bytes_at(e))
        .max()
        .unwrap_or(0)
        + hidden_bytes;
    let qkv = plan
        .temps
        .iter()
        .find(|t| t.name == "qkv")
        .ok_or_else(|| Error::spec("计划缺少 qkv 临时张量"))?
        .bytes;
    let q = plan
        .temps
        .iter()
        .find(|t| t.name == "q")
        .ok_or_else(|| Error::spec("计划缺少 q 临时张量"))?
        .bytes;
    // 公式一致性：本地 QKV $2 T \cdot 3\,\text{inner}/r$ 恰好是本卡
    // Q $2 T \cdot \text{inner}/r$ 的 3 倍（qkv = 3q），与 rank 数无关。
    if 3 * q != qkv {
        return Err(Error::spec(format!(
            "本地 QKV 计划 {} 与公式 3×本卡Q = {} 不符",
            qkv,
            3 * q
        )));
    }
    let fc1_temp = plan
        .temps
        .iter()
        .find(|t| t.name == "fc1" || t.name.starts_with("fc1_c"))
        .ok_or_else(|| Error::spec("计划缺少 fc1 临时张量"))?
        .bytes;
    let budget_attention = budget_phase(budget, "attention")?;
    let budget_ffn = budget_phase(budget, "ffn")?;
    let full_fc1 = budget_ffn.saturating_sub(hidden_bytes); // ffn = hidden + 整段 fc1
    let chunked = plan.temps.iter().any(|t| t.name.starts_with("fc1_c"));
    if !chunked && fc1_temp != full_fc1 {
        return Err(Error::spec(format!(
            "不分块 fc1 计划 {} 与 固定值 {}（预算 ffn − hidden）不符",
            fc1_temp, full_fc1
        )));
    }
    Ok(Reconciliation {
        budget_attention,
        budget_ffn,
        plan_attention_peak: attention_peak,
        plan_ffn_peak: ffn_peak,
        attention_gap: budget_attention.saturating_sub(attention_peak),
        ffn_over: ffn_peak as i128 - budget_ffn as i128,
        ffn_chunk_saving: full_fc1.saturating_sub(fc1_temp),
    })
}
