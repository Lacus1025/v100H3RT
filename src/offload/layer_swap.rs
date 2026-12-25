//! 按层组交换 DiT 权重计划。
//!
//! 与的关系：是**跨阶段**卸载（Qwen/VAE/DiT 整块换出）
//! 本模块是 **Sample 阶段内**按层组交换 DiT 权重——常驻放不下全部
//! 50 层时，按层组换出/换入，下一组提前预取（PCIe 与当前组计算重叠）。
//!
//! 纪律（生成管线）：
//! - 四卡同序：层组号 → 交换序列在四个 rank 上完全相同（单一共享序列，
//!   rank 只决定缓冲地址，不改变顺序）；
//! - 预取点 = 当前组最后消费者事件之前一个固定间隔（`prefetch_gap`）；
//! - 常驻足够时关闭（`disabled`），零交换；
//! - PCIe 等待由 `pcie_wait_us` 记录。
//!
//! 纯主机侧计划；执行（copy 流 H2D + compute 流消费）在 sm70 路径，
//! 未上机验证。

use std::ops::Range;

use crate::error::{Error, Result};

/// 单个层组的交换调度。
#[derive(Clone, Debug, PartialEq)]
pub struct GroupSchedule {
    /// 层组号（交换序列中的位置，四卡相同）。
    pub group: usize,
    /// 本组层号区间（左闭右开）。
    pub layer_range: Range<usize>,
    /// 换入（H2D）开始事件序号（copy 流）。
    pub load_event: usize,
    /// 本组最后消费者事件序号（compute 流）。
    pub last_consumer_event: usize,
    /// 换出（释放设备副本）事件序号，必须晚于最后消费者。
    pub free_event: usize,
    /// 下一组的预取事件 = 本组最后消费者 − `prefetch_gap`（末组为 None）。
    pub next_prefetch_event: Option<usize>,
}

/// 层组交换总计划。
///
/// 形状/布局：事件序号全局递增；PCIe 传输在 copy 流、消费在 compute
/// 流，事件只表达顺序与依赖，不表达墙钟。单位：序号。
/// 所有权：纯数据，四卡共享同一份计划。
/// 错误条件见 [`LayerGroupSwapPlan::build`]。
#[derive(Clone, Debug, PartialEq)]
pub struct LayerGroupSwapPlan {
    /// 关闭时 true（常驻足够，零交换）。
    pub enabled: bool,
    /// DiT 层数（主干 50）。
    pub layers: usize,
    /// 常驻层数（不交换）。
    pub resident_layers: usize,
    /// 每组交换的层数。
    pub swap_group_size: usize,
    /// 预取提前量（事件数）。
    pub prefetch_gap: usize,
    pub groups: Vec<GroupSchedule>,
    /// 每步 PCIe 等待（µs）；计划层为 None， 实测填充。
    pub pcie_wait_us: Option<f64>,
}

impl LayerGroupSwapPlan {
    /// 构建交换计划。
    ///
    /// 事件布局：前 `resident_layers` 层常驻；交换组 g 的
    /// `load_event = 2g`、`last_consumer_event = 2g + 1`、
    /// `free_event = 2g + 2`（下一组 load 紧跟本组 free，保证四卡同序
    /// 的锁步序列 0,1,2,…）；`next_prefetch_event = last_consumer −
    /// prefetch_gap`（末组为 None）。
    ///
    /// 错误条件：layers 为 0；resident_layers ≥ layers（此时应走
    /// `disabled`）；swap_group_size 为 0；prefetch_gap > 1（预取点不得
    /// 早于本组 load 事件）。
    pub fn build(
        layers: usize,
        resident_layers: usize,
        swap_group_size: usize,
        prefetch_gap: usize,
    ) -> Result<Self> {
        if layers == 0 {
            return Err(Error::spec("层组交换计划层数为 0"));
        }
        if resident_layers >= layers {
            return Err(Error::spec(format!(
                "常驻 {resident_layers} 层已覆盖全部 {layers} 层，应使用 disabled（零交换）"
            )));
        }
        if swap_group_size == 0 {
            return Err(Error::spec("swap_group_size 为 0"));
        }
        if prefetch_gap > 1 {
            return Err(Error::spec(format!(
                "prefetch_gap {prefetch_gap} 超过 1，预取点会早于本组 load 事件"
            )));
        }
        let swap_layers = layers - resident_layers;
        let group_count = swap_layers.div_ceil(swap_group_size);
        let mut groups = Vec::with_capacity(group_count);
        for g in 0..group_count {
            let start = resident_layers + g * swap_group_size;
            let end = std::cmp::min(start + swap_group_size, layers);
            groups.push(GroupSchedule {
                group: g,
                layer_range: start..end,
                load_event: 2 * g,
                last_consumer_event: 2 * g + 1,
                free_event: 2 * g + 2,
                next_prefetch_event: if g + 1 < group_count {
                    Some(2 * g + 1 - prefetch_gap)
                } else {
                    None
                },
            });
        }
        let plan = Self {
            enabled: true,
            layers,
            resident_layers,
            swap_group_size,
            prefetch_gap,
            groups,
            pcie_wait_us: None,
        };
        plan.verify()?;
        Ok(plan)
    }

    /// 常驻足够：关闭交换（零交换、零事件）。
    pub fn disabled(layers: usize, resident_layers: usize) -> Self {
        Self {
            enabled: false,
            layers,
            resident_layers,
            swap_group_size: 0,
            prefetch_gap: 0,
            groups: Vec::new(),
            pcie_wait_us: None,
        }
    }

    /// 交换序列（层组号）：四卡相同。
    pub fn swap_order(&self) -> Vec<usize> {
        self.groups.iter().map(|g| g.group).collect()
    }

    /// 四个 rank 各自的交换序列。
    pub fn swap_order_per_rank(&self, ranks: usize) -> Vec<Vec<usize>> {
        let order = self.swap_order();
        vec![order; ranks]
    }

    /// 顺序校验：组间 load < last_consumer < free 严格递增；预取点不
    /// 早于本组 load 且晚于上一组 free；关闭时零交换。
    pub fn verify(&self) -> Result<()> {
        if !self.enabled {
            if !self.groups.is_empty() {
                return Err(Error::spec("关闭的计划不应有交换组"));
            }
            return Ok(());
        }
        let mut last_free = 0usize;
        for (i, group) in self.groups.iter().enumerate() {
            if group.layer_range.start < self.resident_layers {
                return Err(Error::spec(format!(
                    "组 {} 层区间起点 {} 侵入常驻区",
                    group.group, group.layer_range.start
                )));
            }
            if !(group.load_event < group.last_consumer_event
                && group.last_consumer_event < group.free_event)
            {
                return Err(Error::spec(format!("组 {} 事件顺序违例", group.group)));
            }
            if group.free_event <= last_free {
                return Err(Error::spec(format!(
                    "组 {} free 事件未晚于上一组",
                    group.group
                )));
            }
            if let Some(prefetch) = group.next_prefetch_event {
                if prefetch < group.load_event {
                    return Err(Error::spec(format!(
                        "组 {} 预取事件 {prefetch} 早于本组 load {}",
                        group.group, group.load_event
                    )));
                }
            }
            last_free = group.free_event;
            if i + 1 < self.groups.len() {
                let next = &self.groups[i + 1];
                if next.load_event < group.free_event {
                    return Err(Error::spec(format!(
                        "组 {} load 未等上一组 free（四卡锁步违例）",
                        next.group
                    )));
                }
            }
        }
        Ok(())
    }
}
