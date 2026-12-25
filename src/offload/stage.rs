//! 按阶段卸载计划。
//!
//! 阶段表与 [`Stage`](super::Stage) 一致（Prompt/EncodeVideo/EncodeAudio/
//! Sample/DecodeVideo/DecodeAudio/Mux），每阶段给出 GPU 驻留清单与切换时
//! 保留数据（对照 生成管线“驻留与内存”表）。
//!
//! 纪律（生成管线）：
//! - 只读权重丢弃 GPU 副本，不保留设备缓冲（权重回主机不拷回：主机映射
//!   文件是只读后备）；只回传需要跨阶段保留的数据（主机侧
//!   context/tags/latent/PCM 等）；
//! - 上阶段最后一个消费者事件完成 + 结果回传（D2H）+ 四卡确认释放后，
//!   才能加载下一阶段（事件顺序：last_consumer < d2h_i < release_j <
//!   next_load）；
//! - 取消时唤醒所有等待者、等本次已提交工作完成后再回收（
//!   [`CancelPlan`]）。
//!
//! 纯主机侧计划（无 GPU 符号）；执行器按本计划
//! 打点与回收，未上机验证。

use super::Stage;
use crate::error::{Error, Result};

/// 切换时需要跨阶段保留的数据类型（主机侧）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetainKind {
    /// 提示词 context（Qwen 未归一化 [L, 5120]）。
    Context,
    /// 每 token 模态标签。
    Tags,
    /// 素材索引（稳定 ID 与绑定关系）。
    MediaIndex,
    /// 归一化条件 latent（视频/音频）。
    NormLatent,
    /// 条件坐标（空间网格与时间轴）。
    Coordinates,
    /// 目标 latent（采样输出）。
    TargetLatent,
    /// 生成元数据（帧数、时长、种子）。
    Metadata,
    /// PCM 与时间戳（音频）。
    Pcm,
    /// 临时视频流 / 成品与复现报告。
    Output,
}

/// 一条保留项。
#[derive(Clone, Debug, PartialEq)]
pub struct RetainItem {
    pub kind: RetainKind,
    /// 主机侧字节（0 = 结构保留、字节由执行时定）。
    pub bytes: usize,
}

/// 单阶段计划。
#[derive(Clone, Debug, PartialEq)]
pub struct StagePlan {
    pub stage: Stage,
    /// GPU 驻留清单（阶段内只读权重 + 工作区）。
    pub gpu_resident: Vec<&'static str>,
    /// 切换时保留（回传主机）的数据清单。
    pub retain: Vec<RetainItem>,
}

/// 阶段间转换的事件顺序计划。
///
/// 事件序号全局递增（`StageOffloadPlan::events` 长度即事件总数）：
/// - `last_consumer`：上阶段最后一个消费者事件（计算流）；
/// - `d2h`：结果回传（copy 流，跨阶段保留数据）；
/// - `rank_release`：四卡各自的释放确认事件（设备内存归零确认）；
/// - `next_load`：下一阶段装载开始（权重 H2D / 映射建立）。
///
/// 顺序固定值：`last_consumer < d2h_i < rank_release_j < next_load`。
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub from: Stage,
    pub to: Stage,
    pub last_consumer: usize,
    pub d2h: Vec<usize>,
    pub rank_release: [usize; 4],
    pub next_load: usize,
}

/// 阶段卸载总计划。
#[derive(Clone, Debug, PartialEq)]
pub struct StageOffloadPlan {
    pub stages: Vec<StagePlan>,
    /// 事件总数（顺序由下标表达）。
    pub event_count: usize,
    /// 相邻阶段的转换（数量 = stages.len() − 1）。
    pub transitions: Vec<Transition>,
    /// 只读权重是否一律丢弃 GPU 副本（恒 true：不保留设备缓冲、不回拷）。
    pub drop_gpu_weights: bool,
}

impl StageOffloadPlan {
    /// 由阶段序列生成规范事件计划。
    ///
    /// 每阶段占事件：1（阶段开始，权重装载/映射）；每次转换占事件：
    /// 1（last_consumer）+ 保留项数（d2h，逐条）+ 4（rank_release）+
    /// 1（next_load 并入下阶段开始事件，不额外计）。
    ///
    /// 错误条件：阶段序列为空。
    pub fn build(stages: &[Stage]) -> Result<Self> {
        if stages.is_empty() {
            return Err(Error::spec("阶段卸载计划至少需要一个阶段"));
        }
        let plans: Vec<StagePlan> = stages
            .iter()
            .map(|stage| match stage {
                Stage::Prompt => StagePlan {
                    stage: *stage,
                    gpu_resident: vec!["视觉塔", "语言层（前 50 层）"],
                    retain: vec![
                        RetainItem {
                            kind: RetainKind::Context,
                            bytes: 0,
                        },
                        RetainItem {
                            kind: RetainKind::Tags,
                            bytes: 0,
                        },
                        RetainItem {
                            kind: RetainKind::MediaIndex,
                            bytes: 0,
                        },
                    ],
                },
                Stage::EncodeVideo => StagePlan {
                    stage: *stage,
                    gpu_resident: vec!["视频 VAE 编码器", "tile 工作区"],
                    retain: vec![
                        RetainItem {
                            kind: RetainKind::NormLatent,
                            bytes: 0,
                        },
                        RetainItem {
                            kind: RetainKind::Coordinates,
                            bytes: 0,
                        },
                    ],
                },
                Stage::EncodeAudio => StagePlan {
                    stage: *stage,
                    gpu_resident: vec!["音频 VAE 编码器"],
                    retain: vec![
                        RetainItem {
                            kind: RetainKind::NormLatent,
                            bytes: 0,
                        },
                        RetainItem {
                            kind: RetainKind::Coordinates,
                            bytes: 0,
                        },
                    ],
                },
                Stage::Sample => StagePlan {
                    stage: *stage,
                    gpu_resident: vec!["TP4 DiT（含已融合 LoRA）", "采样工作区"],
                    retain: vec![
                        RetainItem {
                            kind: RetainKind::TargetLatent,
                            bytes: 0,
                        },
                        RetainItem {
                            kind: RetainKind::Metadata,
                            bytes: 0,
                        },
                    ],
                },
                Stage::DecodeVideo => StagePlan {
                    stage: *stage,
                    gpu_resident: vec!["视频 VAE 解码器", "tile 工作区"],
                    retain: vec![RetainItem {
                        kind: RetainKind::Output,
                        bytes: 0,
                    }],
                },
                Stage::DecodeAudio => StagePlan {
                    stage: *stage,
                    gpu_resident: vec!["音频 VAE 解码器"],
                    retain: vec![RetainItem {
                        kind: RetainKind::Pcm,
                        bytes: 0,
                    }],
                },
                Stage::Mux => StagePlan {
                    stage: *stage,
                    gpu_resident: Vec::new(),
                    retain: vec![
                        RetainItem {
                            kind: RetainKind::Output,
                            bytes: 0,
                        },
                        RetainItem {
                            kind: RetainKind::Metadata,
                            bytes: 0,
                        },
                    ],
                },
            })
            .collect();

        // 事件排布：阶段 0 从事件 0 开始；转换 k 在阶段 k 开始事件后占
        // $1 + n_k + 4$ 个事件（last_consumer, d2h×n_k, rank_release×4），
        // 阶段 k+1 的开始事件（= next_load）紧随其后。
        let retain_count = |k: usize| plans[k].retain.len();
        let mut stage_start = Vec::with_capacity(stages.len());
        stage_start.push(0);
        for k in 0..stages.len() - 1 {
            stage_start.push(stage_start[k] + 1 + 1 + retain_count(k) + 4);
        }
        let total = *stage_start.last().unwrap() + 1;

        let mut transitions = Vec::new();
        for k in 0..stages.len() - 1 {
            let base = stage_start[k] + 1;
            let last_consumer = base;
            let d2h: Vec<usize> = (0..retain_count(k)).map(|i| base + 1 + i).collect();
            let cursor = base + 1 + retain_count(k);
            let rank_release = [cursor, cursor + 1, cursor + 2, cursor + 3];
            let next_load = stage_start[k + 1];
            transitions.push(Transition {
                from: stages[k],
                to: stages[k + 1],
                last_consumer,
                d2h,
                rank_release,
                next_load,
            });
        }

        let plan = Self {
            stages: plans,
            event_count: total,
            transitions,
            drop_gpu_weights: true,
        };
        plan.verify()?;
        Ok(plan)
    }

    /// 顺序校验：每次转换
    /// `last_consumer < d2h_i < rank_release_j < next_load`，且转换之间
    /// 事件严格递增不交叠。
    pub fn verify(&self) -> Result<()> {
        let mut last_used = 0usize;
        for (k, transition) in self.transitions.iter().enumerate() {
            let from = self.stages[k].stage;
            let to = self.stages[k + 1].stage;
            if transition.from != from || transition.to != to {
                return Err(Error::spec(format!(
                    "转换 {k} 阶段对 ({from:?} → {to:?}) 与计划不符"
                )));
            }
            if transition.last_consumer < last_used {
                return Err(Error::spec(format!(
                    "转换 {k} last_consumer 事件 {} 早于前一转换已用事件",
                    transition.last_consumer
                )));
            }
            for &e in &transition.d2h {
                if e <= transition.last_consumer {
                    return Err(Error::spec(format!(
                        "转换 {k}: d2h 事件 {e} 未晚于 last_consumer {}",
                        transition.last_consumer
                    )));
                }
            }
            for &e in &transition.rank_release {
                for &d in &transition.d2h {
                    if e <= d {
                        return Err(Error::spec(format!(
                            "转换 {k}: rank_release 事件 {e} 未晚于 d2h 事件 {d}"
                        )));
                    }
                }
            }
            if transition.rank_release[0] <= transition.last_consumer {
                return Err(Error::spec(format!(
                    "转换 {k}: rank_release 未晚于 last_consumer"
                )));
            }
            if transition.next_load <= transition.rank_release[3] {
                return Err(Error::spec(format!(
                    "转换 {k}: next_load {} 未晚于四卡释放确认",
                    transition.next_load
                )));
            }
            last_used = transition.next_load;
        }
        // 事件总数覆盖所有转换。
        if self.event_count < last_used {
            return Err(Error::spec("事件总数不足，未覆盖全部转换"));
        }
        Ok(())
    }

    /// 阶段 `stage` 的下标。
    pub fn stage_index(&self, stage: Stage) -> Option<usize> {
        self.stages.iter().position(|p| p.stage == stage)
    }
}

/// 取消语义计划。
///
/// 取消时：唤醒所有等待者（每个等待者一个 cancel 事件），等本次已提交
/// 工作完成（每个提交工作一个 confirm 事件）后再回收。顺序固定值
/// `cancel < wake_i`（全部等待者）、`confirm_i < reclaim_i`（先完成再
/// 回收）、`reclaim_i` 全部晚于 `cancel`。
#[derive(Clone, Debug, PartialEq)]
pub struct CancelPlan {
    /// 取消事件序号。
    pub cancel: usize,
    /// 等待者唤醒事件（每个等待者一个）。
    pub wakes: Vec<usize>,
    /// 已提交工作的完成确认事件（与 `reclaims` 同序）。
    pub confirms: Vec<usize>,
    /// 资源回收事件（与 `confirms` 同序）。
    pub reclaims: Vec<usize>,
}

impl CancelPlan {
    /// 生成规范取消计划：事件序 cancel, wake×w, confirm×n, reclaim×n
    /// （从 `base` 序号起）。
    pub fn build(waiters: usize, submitted_works: usize, base: usize) -> Self {
        let cancel = base;
        let wakes: Vec<usize> = (0..waiters).map(|i| base + 1 + i).collect();
        let confirms: Vec<usize> = (0..submitted_works)
            .map(|i| base + 1 + waiters + i)
            .collect();
        let reclaims: Vec<usize> = (0..submitted_works)
            .map(|i| base + 1 + waiters + submitted_works + i)
            .collect();
        Self {
            cancel,
            wakes,
            confirms,
            reclaims,
        }
    }

    /// 顺序校验：cancel < wake_i；confirm_i < reclaim_i；reclaim_i >
    /// cancel；wakes 与 confirms 不交叠。
    pub fn verify(&self) -> Result<()> {
        for &w in &self.wakes {
            if w <= self.cancel {
                return Err(Error::spec(format!(
                    "取消唤醒事件 {w} 未晚于取消事件 {}",
                    self.cancel
                )));
            }
        }
        for (i, &c) in self.confirms.iter().enumerate() {
            let r = self.reclaims[i];
            if r <= c {
                return Err(Error::spec(format!(
                    "回收事件 {r} 未晚于第 {i} 个已提交工作确认 {c}"
                )));
            }
            if r <= self.cancel {
                return Err(Error::spec(format!(
                    "回收事件 {r} 未晚于取消事件 {}",
                    self.cancel
                )));
            }
        }
        for &w in &self.wakes {
            if self.confirms.contains(&w) || self.reclaims.contains(&w) {
                return Err(Error::spec(format!("唤醒事件 {w} 与确认/回收事件交叠")));
            }
        }
        Ok(())
    }
}
