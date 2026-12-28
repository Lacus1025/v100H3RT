//! 四卡引擎。
//!
//! 功能：
//! - `CommRendezvous`：每个原地 SUM 边界上四 rank 的锁步会合（纯 Rust，
//!   Send+Sync，主机可测）；
//! - `StepPlan` / `Phase` / `SampleOutput`：单步计划（σ 序列、阶段顺序）与
//!   采样输出；
//! - `BufferStep` / `layer_buffer_schedule` / `check_buffer_schedule`：TP4
//!   热循环缓冲分配/释放纪律的纯主机描述与校验（TP4 规则“先释放上一阶段
//!   临时量再复用，跨流以事件为准”）；
//! - `euler_step_dual`：双分支主机 Euler 更新（两分支速度来自同一次前向，
//!   各走各的 σ 序列）；
//! - `Engine`（`sm70`）：四工作线程各持一个 `RankContext`（逻辑 rank 0..3，
//!   device_id = rank；`CUDA_VISIBLE_DEVICES` 由调用方传，本项目不检查、不
//!   终止、不驱逐其他用户的 GPU 进程，不替用户调度显卡）；driver = 调用线
//!   程，持有 `Group` 与每 rank 跨流 `Fence`，单驱动线程锁步提交集合通信。
//!
//! 约束：
//! - 只做 FP16 路径；FP32 累加属于内部数值处理；
//! - reduction id 严格单调递增，乱序/重复/缺号均为错误；
//! - 所有 rank 共用同一输入（模型契约）；refiner 的 SUM 也走 rendezvous
//!   （reduction id 0..2×refiner_layers）；每主干步 2×主干层数 次整段归约
//!   （TP4 规则，真实规格为 100 次）；
//! - 释放逆序：driver 先 Group 后 Fence；worker 先 tp4（内含设备权重）后
//!   RankContext（会话）；线程 join 失败补记 abort；
//! - 峰值显存、NCCL/cuBLAS 库工作区与端到端数值需在目标 V100 上验证。

// ---------------------------------------------------------------------------
// 非门控部分：纯主机，默认构建可编译可测。
// ---------------------------------------------------------------------------

use std::collections::{HashMap, VecDeque};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use crate::dit::tp4::{LatentMode, ReductionMode};
use crate::error::{Error, Result};
use crate::runtime::comm::{CollectivePayload, CommBackend};
use crate::runtime::memory::DeviceSlice;
use crate::sampler::{Schedule, euler_step};

/// 采样阶段（固定顺序，见 `StepPlan::phase_order`）。
///
/// 一步内每个主干层依次经过 Qkv → Sdpa → OutProj → CommAttn → Ffn →
/// CommFfn；Sampling 为终层投影、解包与本步 Euler 更新。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// QKV 投影（含拆分、Q/K 逐头 RMSNorm、旋转）。
    Qkv,
    /// 双向稠密注意力（整段相互可见）。
    Sdpa,
    /// 输出投影（每卡持列段）。
    OutProj,
    /// 注意力支路原地 SUM 与门控残差。
    CommAttn,
    /// FFN（fc1 → SwiGLU → fc2）。
    Ffn,
    /// FFN 支路原地 SUM 与门控残差。
    CommFfn,
    /// 终层投影、解包与本步 Euler 更新。
    Sampling,
}

impl Phase {
    /// 阶段时间顺序键（校验缓冲事件序列用）。
    const fn order_key(self) -> u8 {
        match self {
            Phase::Qkv => 0,
            Phase::Sdpa => 1,
            Phase::OutProj => 2,
            Phase::CommAttn => 3,
            Phase::Ffn => 4,
            Phase::CommFfn => 5,
            Phase::Sampling => 6,
        }
    }
}

/// 单步计划（纯主机）：σ 序列（终点 0，终点不再调模型）、Euler 更新计划、
/// 阶段顺序。
///
/// 形状：`video`/`audio` 各长 steps+1。单位：σ 无量纲。
/// 所有权：独占两份 σ 序列（自有数据，可跨线程共享引用）。
/// 错误条件：见 `new`。
pub struct StepPlan {
    steps: usize,
    video: Vec<f32>,
    audio: Vec<f32>,
}

impl StepPlan {
    /// 构造 `steps` 步的计划。
    ///
    /// σ 取 `sampler::Schedule::uniform`：$\sigma_{m,i} =
    /// \mathrm{time\_shift\_sigma}(1 - i / N, 1, s_m)$，i = 0..=steps，终
    /// 点 σ = 0，终点不再调用模型（模型调用步数 = steps）。
    ///
    /// 错误条件：`steps == 0`，或任一 shift 非有限正数 → `Kind::Spec`。
    pub fn new(steps: usize, shift_video: f32, shift_audio: f32) -> Result<Self> {
        if steps == 0 {
            return Err(Error::spec("steps 必须为正（0 步不调用模型）"));
        }
        validate_shift("shift_video", shift_video)?;
        validate_shift("shift_audio", shift_audio)?;
        let schedule = Schedule::uniform(steps, shift_video, shift_audio);
        Ok(Self {
            steps,
            video: schedule.video,
            audio: schedule.audio,
        })
    }

    /// 采样步数（= 模型调用次数）。
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// (video, audio) σ 序列，各长 steps+1，终点 0（来自
    /// `sampler::Schedule::uniform`）。
    pub fn sigmas(&self) -> (&[f32], &[f32]) {
        (&self.video, &self.audio)
    }

    /// 一步内的阶段顺序。
    pub fn phase_order(&self) -> &'static [Phase] {
        step_event_order()
    }
}

/// 校验 shift 为有限正数。
fn validate_shift(name: &str, value: f32) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(Error::spec(format!("{name} 必须为有限正数，实际 {value}")))
    }
}

/// 采样输出（host f32，行主序）。
pub struct SampleOutput {
    /// [C, F, H, W]
    pub video: Vec<f32>,
    /// [C, 2, S]
    pub audio: Vec<f32>,
}

/// 四 rank 锁步会合（纯 Rust，Send+Sync，主机可测）。
///
/// 协议：每个原地 SUM 边界前，四个 rank 先在自己 compute 流上入队到 SUM
/// 边界为止的本地工作，然后调用 `wait(rank, id, buf, count)`（阻塞到本次
/// 归约完成，或 abort 返回带 rank 上下文的 Err）。driver 对每个 reduction
/// 调用 `drive(id, submit)`：阻塞至四 rank 到齐，读取各 rank 缓冲（rank
/// 序），恰好调用 `submit` 一次（driver 在其中提交集合通信与跨流 Fence），
/// 成功后放行所有等待者；`submit` 失败或任一 rank 出错（引擎调用
/// `abort`）时，所有等待者得 Err（带 rank 上下文）。
///
/// driver 自身即 rank 0 的场景（主机测试）用 `wait_driver` 登记 rank 0
/// 到达并阻塞至其余三 rank 到齐，再调 `drive`；引擎场景中 rank 0 的
/// `wait(0, …)` 由 rank 0 工作线程调用，driver 直接 `drive`（drive 内部
/// 阻塞至四 rank 到齐，即 driver 的到齐门禁）。
///
/// 校验：
/// - `rank` 必须在 0..4，否则 Spec（带 rank 上下文）；
/// - `reduction` 必须等于期望值（当前未完成 + 已完成），乱序/重复/缺号
///   均为 Spec（带 rank 上下文）；
/// - `count` 以先到者为准，其余必须一致，不一致 → 内部 abort，所有等待
///   者 Err（带 rank 上下文）；
/// - 每个 reduction 的 `submit` 恰好一次，重复提交报错；
/// - `abort` 之后一切 wait/drive 均拒绝。
///
/// 单位：`count` 为元素数（FP16）。
/// 所有权：`buf` 为非拥有视图，生命周期由 rank 侧设备缓冲保证；本结构
/// 独占状态机，无外部资源。
pub struct CommRendezvous {
    state: Mutex<State>,
    cv: Condvar,
}

#[derive(Clone, Copy, Debug)]
struct Arrival {
    payload: CollectivePayload,
}

struct State {
    /// 下一个期望的 reduction id。
    expected: u64,
    /// 已完成的归约数。
    completed: u64,
    /// 当前 reduction 各 rank 的到齐信息。
    arrived: [Option<Arrival>; 4],
    arrived_count: usize,
    /// 先到者报出的（负载类别, 主尺寸），其余必须一致。
    signature: Option<(u8, usize)>,
    /// driver 正在调用 submit（防重复提交）。
    submitting: bool,
    /// abort 后的失败 rank（None = 正常）。
    aborted: Option<usize>,
}

impl CommRendezvous {
    /// 新建会合（无已完成归约，未 abort）。
    pub fn new() -> Self {
        Self {
            state: Mutex::new(State {
                expected: 0,
                completed: 0,
                arrived: [None; 4],
                arrived_count: 0,
                signature: None,
                submitting: false,
                aborted: None,
            }),
            cv: Condvar::new(),
        }
    }

    /// 所有 rank（含 rank 0）入队完本地工作后调用。
    ///
    /// `buf` 为本 rank 归约缓冲；`count` 为元素数（FP16），四 rank 必须
    /// 一致，不一致报错。阻塞至本次归约完成（driver submit 成功）返回
    /// Ok；abort 返回带 rank 上下文的 Err。
    ///
    /// 错误条件：已 abort；`rank` 越界；`reduction` 不匹配（乱序/重复/
    /// 缺号）；重复到达；count 不一致（触发 abort，带 rank 上下文）。
    pub fn wait(&self, rank: usize, reduction: u64, buf: DeviceSlice, count: usize) -> Result<()> {
        self.wait_payload(rank, reduction, CollectivePayload::Sum { buf, count })
    }

    /// 通用集合负载版 wait：登记到齐并阻塞至驱动提交完成。
    ///
    /// 形状/所有权/错误条件同 wait；payload 为 Sum/ReduceScatter/AllGather/
    /// RingExchange 之一，四 rank 必须同类别同主尺寸。
    pub fn wait_payload(
        &self,
        rank: usize,
        reduction: u64,
        payload: CollectivePayload,
    ) -> Result<()> {
        let mut state = self.lock();
        let registered = self.register(&mut state, rank, reduction, payload);
        // 登记到齐后放行可能在等“到齐”的 driver（wait_driver / drive），
        // 再阻塞等待本次归约完成（通知在持锁下进行，醒来者需重检条件）。
        // 登记失败（count 不一致已置 abort）同样通知，等待者醒来见 abort。
        self.cv.notify_all();
        registered?;
        self.wait_until_done(state, rank, reduction)
    }

    /// 非阻塞到齐登记：校验与 `wait` 的登记段完全一致
    ///（rank 范围、reduction 匹配、重复到达、count 一致），登记后立即返回
    /// 不等待归约完成；配对 `wait_completed`。
    ///
    /// 协议不变量：到齐登记仍严格按 reduction id 顺序（登记 id 必须等于
    /// 当前期望值），driver 仍对每个 id 恰好提交一次——本方法不引入
    /// 双驱动或乱序，只把“登记”与“等待”拆开。
    ///
    /// 错误条件：同 `wait` 的登记段（已 abort / rank 越界 / id 乱序 /
    /// 重复到达 / count 不一致，均带 rank 上下文）。
    pub fn arrive(
        &self,
        rank: usize,
        reduction: u64,
        buf: DeviceSlice,
        count: usize,
    ) -> Result<()> {
        self.arrive_payload(rank, reduction, CollectivePayload::Sum { buf, count })
    }

    /// 通用集合负载版非阻塞到齐登记（配对 wait_completed）。
    pub fn arrive_payload(
        &self,
        rank: usize,
        reduction: u64,
        payload: CollectivePayload,
    ) -> Result<()> {
        let mut state = self.lock();
        let registered = self.register(&mut state, rank, reduction, payload);
        // 与 wait 一致：登记失败（count 不一致已置 abort）也通知等待者。
        self.cv.notify_all();
        registered
    }

    /// 阻塞至 reduction `reduction` 完成（driver 提交成功、expected 前进）
    /// 或 abort。
    ///
    /// 语义：`state.expected != reduction` 即返回 Ok（到齐登记后 expected
    /// 只会从 `reduction` 前进到 `reduction+1`，即“已完成”情形；若调用方
    /// 在登记前调用且 expected 落后，行为未定义——协议要求先 arrive 后
    /// wait_completed）。
    ///
    /// 错误条件：已 abort（带 rank 上下文）；`rank` 越界（Spec）。
    pub fn wait_completed(&self, rank: usize, reduction: u64) -> Result<()> {
        if rank >= 4 {
            return Err(
                Error::spec(format!("rendezvous: rank {rank} 超出范围 0..4")).with_rank(rank),
            );
        }
        let mut state = self.lock();
        if let Some(failed) = state.aborted {
            return Err(aborted_error(failed, rank, "wait_completed"));
        }
        loop {
            if let Some(failed) = state.aborted {
                return Err(aborted_error(failed, rank, "wait_completed"));
            }
            if state.expected != reduction {
                return Ok(());
            }
            state = self.cv.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// 到齐登记（`wait`/`arrive` 共用的登记段，语义与校验不变）。
    ///
    /// count 不一致时置 abort 并返回带 rank 上下文的 Err（调用方负责
    /// `notify_all`，登记成功与失败路径均需放行等待者）。
    fn register(
        &self,
        state: &mut State,
        rank: usize,
        reduction: u64,
        payload: CollectivePayload,
    ) -> Result<()> {
        if let Some(failed) = state.aborted {
            return Err(aborted_error(failed, rank, "wait"));
        }
        if rank >= state.arrived.len() {
            return Err(
                Error::spec(format!("rendezvous: rank {rank} 超出范围 0..4")).with_rank(rank),
            );
        }
        if reduction != state.expected {
            return Err(Error::spec(format!(
                "rendezvous: rank {rank} reduction id {reduction} 乱序/重复/缺号（期望 {}）",
                state.expected
            ))
            .with_rank(rank));
        }
        if state.arrived[rank].is_some() {
            return Err(Error::spec(format!(
                "rendezvous: rank {rank} reduction {reduction} 重复到达"
            ))
            .with_rank(rank));
        }
        let tag = payload.tag();
        let count = payload.primary_count();
        match state.signature {
            Some((first_tag, c)) if first_tag != tag || c != count => {
                state.aborted = Some(rank);
                let message = if first_tag == tag {
                    format!(
                        "rendezvous: rank {rank} reduction {reduction} 元素数 {count} 与先到者 {c} 不一致，中止整组"
                    )
                } else {
                    format!(
                        "rendezvous: rank {rank} reduction {reduction} 负载类别 {tag} 与先到者 {first_tag} 不一致，中止整组"
                    )
                };
                return Err(Error::other(message).with_rank(rank));
            }
            None => state.signature = Some((tag, count)),
            Some(_) => {}
        }
        state.arrived[rank] = Some(Arrival { payload });
        state.arrived_count += 1;
        Ok(())
    }

    /// driver 自身即 rank 0 的场景（主机测试）：登记 rank 0 到达并阻塞至
    /// 其余三 rank 到齐（或 abort）；之后调用 `drive(id, submit)`。
    ///
    /// `buf`/`count` 语义同 `wait`（rank 固定为 0）。校验同 `wait`。
    ///
    /// 错误条件：已 abort；`reduction` 不匹配；重复到达；count 不一致
    /// （触发 abort）。
    pub fn wait_driver(&self, reduction: u64, buf: DeviceSlice, count: usize) -> Result<()> {
        self.wait_driver_payload(reduction, CollectivePayload::Sum { buf, count })
    }

    /// 通用负载版 driver 自到齐（主机测试/驱动预到齐用）。
    pub fn wait_driver_payload(&self, reduction: u64, payload: CollectivePayload) -> Result<()> {
        let mut state = self.lock();
        if let Some(failed) = state.aborted {
            return Err(aborted_error(failed, 0, "wait_driver"));
        }
        if reduction != state.expected {
            return Err(Error::spec(format!(
                "rendezvous: driver reduction id {reduction} 乱序/重复/缺号（期望 {}）",
                state.expected
            ))
            .with_rank(0));
        }
        if state.arrived[0].is_some() {
            return Err(
                Error::spec(format!("rendezvous: rank 0 reduction {reduction} 重复到达"))
                    .with_rank(0),
            );
        }
        let tag = payload.tag();
        let count = payload.primary_count();
        match state.signature {
            Some((first_tag, c)) if first_tag != tag || c != count => {
                state.aborted = Some(0);
                drop(state);
                self.cv.notify_all();
                return Err(Error::other(format!(
                    "rendezvous: rank 0 reduction {reduction} 元素数 {count} 与先到者 {c} 不一致，中止整组"
                ))
                .with_rank(0));
            }
            None => state.signature = Some((tag, count)),
            Some(_) => {}
        }
        state.arrived[0] = Some(Arrival { payload });
        state.arrived_count += 1;
        // 登记到齐后放行可能在等“到齐”的 waiter（对称于 wait）。
        self.cv.notify_all();
        loop {
            if let Some(failed) = state.aborted {
                return Err(aborted_error(failed, 0, "wait_driver"));
            }
            if state.arrived_count == state.arrived.len() {
                return Ok(());
            }
            state = self.cv.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// 仅 driver（rank 0）：在 wait(0, …)（或 rank 0 工作线程的
    /// wait(0, …)）之后调用。`submit(bufs, count)` 收到四 rank 缓冲（按
    /// rank 序）；每个 reduction 恰好一次，重复调用报错。
    ///
    /// 阻塞至四 rank 到齐；到齐后恰好调用 submit 一次；成功则推进归约并
    /// 放行所有等待者；失败则中止整组（所有等待者得 Err）并返回 submit
    /// 的错。
    ///
    /// 错误条件：已 abort；`reduction` 不匹配；重复提交；submit 自身错误。
    pub fn drive(
        &self,
        reduction: u64,
        submit: impl FnOnce(&[DeviceSlice; 4], usize) -> Result<()>,
    ) -> Result<()> {
        self.drive_payload(reduction, |payloads| {
            let mut bufs: [DeviceSlice; 4] = [DeviceSlice::from_raw(
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
            ); 4];
            let mut count: Option<usize> = None;
            for (rank, payload) in payloads.iter().enumerate() {
                let (buf, c) = payload.as_sum().ok_or_else(|| {
                    Error::spec(format!(
                        "rendezvous: rank {rank} reduction {reduction} 为非 Sum 负载，须用 drive_payload"
                    ))
                })?;
                bufs[rank] = buf;
                count = Some(c);
            }
            submit(&bufs, count.expect("四 rank 已到齐"))
        })
    }

    /// 通用集合负载版 drive：四 rank 到齐后恰好调用 submit 一次，传入按
    /// rank 序的 [CollectivePayload; 4]；成功推进 expected/completed，失败
    /// 中止整组并唤醒所有等待者。
    pub fn drive_payload(
        &self,
        reduction: u64,
        submit: impl FnOnce(&[CollectivePayload; 4]) -> Result<()>,
    ) -> Result<()> {
        let mut state = self.lock();
        if let Some(failed) = state.aborted {
            return Err(aborted_error(failed, 0, "drive"));
        }
        if reduction != state.expected {
            return Err(Error::spec(format!(
                "rendezvous: drive reduction id {reduction} 乱序/重复/缺号（期望 {}）",
                state.expected
            ))
            .with_rank(0));
        }
        if state.submitting {
            return Err(Error::spec(format!(
                "rendezvous: reduction {reduction} 正在提交中（重复 drive）"
            ))
            .with_rank(0));
        }
        while state.arrived_count < state.arrived.len() && state.aborted.is_none() {
            state = self.cv.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        if let Some(failed) = state.aborted {
            return Err(aborted_error(failed, 0, "drive"));
        }
        let payloads: [CollectivePayload; 4] = std::array::from_fn(|rank| {
            state.arrived[rank]
                .expect("四 rank 到齐必有 Arrival")
                .payload
        });
        state.submitting = true;
        drop(state);
        let result = submit(&payloads);
        let mut state = self.lock();
        state.submitting = false;
        match result {
            Ok(()) => {
                state.completed += 1;
                state.expected += 1;
                state.arrived = [None; 4];
                state.arrived_count = 0;
                state.signature = None;
                drop(state);
                self.cv.notify_all();
                Ok(())
            }
            Err(err) => {
                if state.aborted.is_none() {
                    state.aborted = Some(0);
                }
                drop(state);
                self.cv.notify_all();
                Err(err)
            }
        }
    }

    /// 任一 rank 出错时由引擎调用：放行所有等待者（Err，带 rank 上下文）；
    /// 其后 wait/drive 均拒绝。幂等，首个失败 rank 为准。
    pub fn abort(&self, failed_rank: usize) {
        let mut state = self.lock();
        if state.aborted.is_none() {
            state.aborted = Some(failed_rank);
        }
        drop(state);
        self.cv.notify_all();
    }

    /// 已完成（整组通过）的归约数（主机测试断言用）。
    pub fn completed(&self) -> u64 {
        self.lock().completed
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// 阻塞至本次归约完成（expected 前进）或 abort。
    fn wait_until_done(
        &self,
        mut state: MutexGuard<'_, State>,
        rank: usize,
        reduction: u64,
    ) -> Result<()> {
        loop {
            if let Some(failed) = state.aborted {
                return Err(aborted_error(failed, rank, "wait"));
            }
            if state.expected != reduction {
                return Ok(());
            }
            state = self.cv.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// 已中止错误（带失败 rank 与本 rank 上下文）。
fn aborted_error(failed_rank: usize, this_rank: usize, op: &str) -> Error {
    Error::other(format!(
        "rendezvous: {op} 已中止（失败 rank {failed_rank}，本 rank {this_rank}）"
    ))
    .with_rank(this_rank)
}

// ---------------------------------------------------------------------------
// TP4 缓冲分配/释放纪律（纯主机描述与校验）。
// ---------------------------------------------------------------------------

/// 缓冲分配/释放事件（纯主机描述，按时间顺序）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferStep {
    /// 事件发生的阶段。
    pub phase: Phase,
    /// 缓冲标识（同一描述内稳定，诊断用）。
    pub name: &'static str,
    /// 分配或释放。
    pub event: BufferEvent,
}

/// 缓冲事件类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferEvent {
    /// 分配（层开始/阶段开始）。
    Allocate,
    /// 释放（最后消费者完成之后，跨流以事件为准）。
    Release,
}

/// TP4 单层热循环缓冲事件序列（纯主机描述，时间顺序）。
///
/// 语义（TP4 规则“先释放上一阶段临时量再复用，跨流以事件为准”）：
/// - 层缓冲 `hidden` 最先分配、最后释放；
/// - 跨阶段缓冲在最后消费者完成后释放，且释放先于下一阶段的新分配：
///   `qkv` 在 Sdpa 分配 `attn` 前释放；`attn` 在 OutProj 分配
///   `delta_attn` 前释放；`delta_attn` 于 CommAttn 释放；`delta_ffn` 于
///   CommFfn 释放；
/// - 同阶段内分配且释放的缓冲按分配逆序释放（释放 = 分配的逆序）：Ffn
///   的 `swiglu`、`fc1`；
/// - 终层投影就地复用 `hidden` 缓冲（输出每行只依赖对应输入行），不引入
///   额外 final 缓冲；该缓冲最终内容为速度，Sampling 末释放。
pub fn layer_buffer_schedule() -> &'static [BufferStep] {
    &[
        BufferStep {
            phase: Phase::Qkv,
            name: "hidden",
            event: BufferEvent::Allocate,
        },
        BufferStep {
            phase: Phase::Qkv,
            name: "qkv",
            event: BufferEvent::Allocate,
        },
        BufferStep {
            phase: Phase::Qkv,
            name: "mod",
            event: BufferEvent::Allocate,
        },
        BufferStep {
            phase: Phase::Qkv,
            name: "mod",
            event: BufferEvent::Release,
        },
        BufferStep {
            phase: Phase::Sdpa,
            name: "qkv",
            event: BufferEvent::Release,
        },
        BufferStep {
            phase: Phase::Sdpa,
            name: "attn",
            event: BufferEvent::Allocate,
        },
        BufferStep {
            phase: Phase::OutProj,
            name: "attn",
            event: BufferEvent::Release,
        },
        BufferStep {
            phase: Phase::OutProj,
            name: "delta_attn",
            event: BufferEvent::Allocate,
        },
        BufferStep {
            phase: Phase::CommAttn,
            name: "delta_attn",
            event: BufferEvent::Release,
        },
        BufferStep {
            phase: Phase::Ffn,
            name: "delta_ffn",
            event: BufferEvent::Allocate,
        },
        BufferStep {
            phase: Phase::Ffn,
            name: "fc1",
            event: BufferEvent::Allocate,
        },
        BufferStep {
            phase: Phase::Ffn,
            name: "swiglu",
            event: BufferEvent::Allocate,
        },
        BufferStep {
            phase: Phase::Ffn,
            name: "swiglu",
            event: BufferEvent::Release,
        },
        BufferStep {
            phase: Phase::Ffn,
            name: "fc1",
            event: BufferEvent::Release,
        },
        BufferStep {
            phase: Phase::CommFfn,
            name: "delta_ffn",
            event: BufferEvent::Release,
        },
        BufferStep {
            phase: Phase::Sampling,
            name: "hidden",
            event: BufferEvent::Release,
        },
    ]
}

/// 校验缓冲分配/释放事件序列（纯主机）。
///
/// 检查项（TP4 规则“先释放上一阶段临时量再复用，跨流以事件为准”）：
/// 1. 阶段单调：事件序列中阶段号单调不减（时间顺序合法）；
/// 2. 分配/释放配对：每个缓冲恰好分配一次、恰好释放一次，且释放在分配
///    之后；
/// 3. 同阶段栈纪律：同一阶段内分配且释放的缓冲，按该阶段分配逆序释放
///    （释放 = 分配的逆序）；
/// 4. 阶段间先释放再复用：某阶段之前分配、在该阶段内释放的缓冲，必须释
///    放在该阶段首个分配事件之前（最后消费者完成后才能复用其显存）。
///
/// 形状：事件序列（时间顺序）。错误条件：任一检查失败 → `Kind::Spec`
/// （带缓冲名/阶段）。
pub fn check_buffer_schedule(events: &[BufferStep]) -> Result<()> {
    let mut alloc_index: HashMap<&'static str, usize> = HashMap::new();
    let mut released: HashMap<&'static str, bool> = HashMap::new();
    let mut last_phase: Option<Phase> = None;
    for (index, step) in events.iter().enumerate() {
        if let Some(last) = last_phase {
            if step.phase.order_key() < last.order_key() {
                return Err(Error::spec(format!(
                    "缓冲序列：阶段顺序异常（{:?} 出现在 {:?} 之后）",
                    step.phase, last
                )));
            }
        }
        last_phase = Some(step.phase);
        match step.event {
            BufferEvent::Allocate => {
                if alloc_index.contains_key(step.name) {
                    return Err(Error::spec(format!(
                        "缓冲序列：缓冲 {:?} 重复分配",
                        step.name
                    )));
                }
                if released.get(step.name).copied().unwrap_or(false) {
                    return Err(Error::spec(format!(
                        "缓冲序列：缓冲 {:?} 释后又分配",
                        step.name
                    )));
                }
                alloc_index.insert(step.name, index);
                released.insert(step.name, false);
            }
            BufferEvent::Release => {
                match alloc_index.get(step.name) {
                    None => {
                        return Err(Error::spec(format!(
                            "缓冲序列：缓冲 {:?} 先释放后分配（或未分配）",
                            step.name
                        )));
                    }
                    Some(a) if *a > index => {
                        return Err(Error::spec(format!(
                            "缓冲序列：缓冲 {:?} 释放在分配之前",
                            step.name
                        )));
                    }
                    Some(_) => {}
                }
                if released.get(step.name).copied().unwrap_or(false) {
                    return Err(Error::spec(format!(
                        "缓冲序列：缓冲 {:?} 重复释放",
                        step.name
                    )));
                }
                released.insert(step.name, true);
            }
        }
    }
    for (name, done) in &released {
        if !done {
            return Err(Error::spec(format!("缓冲序列：缓冲 {:?} 未释放", name)));
        }
    }

    // 规则 3 与 4：逐阶段检查。
    for phase in [
        Phase::Qkv,
        Phase::Sdpa,
        Phase::OutProj,
        Phase::CommAttn,
        Phase::Ffn,
        Phase::CommFfn,
        Phase::Sampling,
    ] {
        let steps: Vec<(usize, &BufferStep)> = events
            .iter()
            .enumerate()
            .filter(|(_, s)| s.phase == phase)
            .collect();
        let allocs: Vec<&str> = steps
            .iter()
            .filter(|(_, s)| s.event == BufferEvent::Allocate)
            .map(|(_, s)| s.name)
            .collect();
        let releases: Vec<&str> = steps
            .iter()
            .filter(|(_, s)| s.event == BufferEvent::Release)
            .map(|(_, s)| s.name)
            .collect();
        // 规则 3：同阶段分配且释放的缓冲，释放序 == 分配逆序。
        let same_phase_releases: Vec<&str> = releases
            .iter()
            .copied()
            .filter(|n| allocs.contains(n))
            .collect();
        let mut expected: Vec<&str> = allocs
            .iter()
            .copied()
            .filter(|n| same_phase_releases.contains(n))
            .collect();
        expected.reverse();
        if same_phase_releases != expected {
            return Err(Error::spec(format!(
                "缓冲序列：阶段 {:?} 释放序 {:?} 不是分配序 {:?} 的逆序",
                phase, same_phase_releases, expected
            )));
        }
        // 规则 4：先前阶段分配的缓冲在本阶段释放，必须早于本阶段首个分配。
        if let Some((first_alloc_index, _)) =
            steps.iter().find(|(_, s)| s.event == BufferEvent::Allocate)
        {
            for (index, s) in &steps {
                if s.event == BufferEvent::Release {
                    if let Some(a) = alloc_index.get(s.name) {
                        if *a < *first_alloc_index && *index > *first_alloc_index {
                            return Err(Error::spec(format!(
                                "缓冲序列：阶段 {:?} 先分配新缓冲后释放 {:?}，违反先释放再复用",
                                phase, s.name
                            )));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// 双分支主机 Euler 更新（纯主机）。
///
/// 两分支速度来自同一次前向（同一步）；视频走视频分支 σ 序列，音频走音
/// 频分支 σ 序列；每 rank 独立更新自己那份 latent 副本。
///
/// 形状/布局：latent 与 velocity 均为行主序 f32，各对应等长（视频
/// [C,F,H,W]，音频 [C,2,S]）。单位：σ 无量纲。
/// 所有权：latent 就地更新；velocity 只读。
/// 错误条件：latent 与 velocity 长度不符（`Kind::Shape`）。
///
/// 实现说明：两分支 latent 为互不重叠的缓冲，速度为只读输入，各分支更
/// 新只读本分支旧 latent 与本步速度，更新过程中不会覆盖另一分支仍需读
/// 取的数据。
pub fn euler_step_dual(
    video_latent: &mut [f32],
    audio_latent: &mut [f32],
    vel_video: &[f32],
    vel_audio: &[f32],
    sigma_video: f32,
    sigma_next_video: f32,
    sigma_audio: f32,
    sigma_next_audio: f32,
) -> Result<()> {
    if video_latent.len() != vel_video.len() {
        return Err(Error::shape(format!(
            "euler: 视频 latent {} 元素与速度 {} 元素长度不符",
            video_latent.len(),
            vel_video.len()
        )));
    }
    if audio_latent.len() != vel_audio.len() {
        return Err(Error::shape(format!(
            "euler: 音频 latent {} 元素与速度 {} 元素长度不符",
            audio_latent.len(),
            vel_audio.len()
        )));
    }
    euler_step(video_latent, vel_video, sigma_video, sigma_next_video);
    euler_step(audio_latent, vel_audio, sigma_audio, sigma_next_audio);
    Ok(())
}

// ---------------------------------------------------------------------------
// C 组运行时计划（纯主机，默认构建可编译可测）。
// ---------------------------------------------------------------------------

/// 引擎选项纯主机数据；
/// `Engine::with_options` 传入，
/// 默认 = 基线：整段归约 + 主机打包 latent + LocalP2p + 事件池 2）。
///
/// 形状/布局：无。所有权：纯数据（Copy）。
/// 错误条件：见 `validate`。
#[derive(Clone, Copy, Debug)]
pub struct EngineOptions {
    /// 事件池大小
    /// 最小 2；池内事件跨层/跨步/跨请求循环复用）。
    pub event_pool_size: usize,
    /// 归约模式
    /// 互斥，引擎层只开其一）。
    pub reduction: ReductionMode,
    /// latent 模式。
    pub latent: LatentMode,
    /// 通信后端
    /// `CommBackend::select`）。
    pub comm_backend: CommBackend,
    /// 固定形状 CUDA Graph 捕获/实例化/重放
    /// 默认关闭；与 ring_kv/实验归约互斥）。
    pub graphs: bool,
    /// 环形 K/V partial 交换 + 在线归并
    /// 与 graphs/实验归约互斥）。
    pub ring_kv: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            event_pool_size: 2,
            reduction: ReductionMode::WholeSegment,
            latent: LatentMode::HostPack,
            comm_backend: CommBackend::LocalP2p,
            graphs: false,
            ring_kv: false,
        }
    }
}

impl EngineOptions {
    /// 校验（`Engine::with_options` 入口）。
    ///
    /// 错误条件：`event_pool_size < 2`（Spec，每归约需 c2m/m2c 两个 Fence
    /// 并行在借）；`Nccl` 后端非显式（Spec，选择规则见 `CommBackend::select`）。
    pub fn validate(&self) -> Result<()> {
        if self.event_pool_size < 2 {
            return Err(Error::spec(format!(
                "EngineOptions: event_pool_size {} 过小（每归约需 c2m/m2c 两个 Fence 并行在借，最小 2）",
                self.event_pool_size
            )));
        }
        // LocalP2p = 默认（explicit=false 合法）；Nccl = 显式请求（explicit=true）。
        self.comm_backend
            .select(self.comm_backend != CommBackend::LocalP2p)?;
        if self.graphs && (self.reduction != ReductionMode::WholeSegment || self.ring_kv) {
            return Err(Error::spec(
                "EngineOptions: graphs只与 WholeSegment 基线组合，且与 ring_kv 互斥（默认只启用一个候选）",
            ));
        }
        if self.ring_kv && (self.reduction != ReductionMode::WholeSegment || self.graphs) {
            return Err(Error::spec(
                "EngineOptions: ring_kv只与 WholeSegment 基线组合，且与 graphs 互斥（默认只启用一个候选）",
            ));
        }
        Ok(())
    }
}

/// 事件池纯主机模型（驱动 FencePool 的计划/测试镜像）。
///
/// 语义：池内事件按“free 队首分配、队尾回收”循环复用（跨层/跨步/跨
/// 请求）；耗尽或重复回收均为错误。sm70 侧 `FencePool` 与本模型同纪律。
///
/// 形状：`size` 个槽位。单位：槽位序号。
/// 所有权：纯数据。
/// 错误条件：`size == 0`（Spec）；耗尽/双释放（Other，报告已分配/池大小）。
pub struct EventPoolPlan {
    size: usize,
    free: VecDeque<usize>,
    allocated: Vec<bool>,
    /// 分配顺序全记录（测试断言用）。
    pub alloc_order: Vec<usize>,
}

impl EventPoolPlan {
    pub fn new(size: usize) -> Result<Self> {
        if size == 0 {
            return Err(Error::spec("EventPoolPlan: 池大小必须为正"));
        }
        Ok(Self {
            size,
            free: ((0..size) as std::ops::Range<usize>).rev().collect(),
            allocated: vec![false; size],
            alloc_order: Vec::new(),
        })
    }

    /// 池大小。
    pub const fn size(&self) -> usize {
        self.size
    }

    /// 分配一个事件（取 free 队首）；耗尽报“已分配 N/池 N”。
    pub fn alloc(&mut self) -> Result<usize> {
        let id = self.free.pop_front().ok_or_else(|| {
            let used = self.allocated.iter().filter(|a| **a).count();
            Error::other(format!(
                "EventPoolPlan: 池耗尽（已分配 {used}/池 {}）",
                self.size
            ))
        })?;
        self.allocated[id] = true;
        self.alloc_order.push(id);
        Ok(id)
    }

    /// 回收一个事件（追加 free 队尾）；未分配/越界 → Other。
    pub fn free(&mut self, id: usize) -> Result<()> {
        if id >= self.size || !self.allocated[id] {
            return Err(Error::other(format!(
                "EventPoolPlan: 槽位 {id} 未分配（重复回收或越界，池 {}）",
                self.size
            )));
        }
        self.allocated[id] = false;
        self.free.push_back(id);
        Ok(())
    }

    /// 当前可分配槽位数。
    pub fn free_len(&self) -> usize {
        self.free.len()
    }
}

/// worker 心跳/超时计划（纯主机；worker 心跳/超时检测的计划层）。
///
/// 语义：worker 每 `worker_interval_us` 更新一次心跳时间戳；检测线程每
/// `check_interval_us` 调 `check_timeouts`；某 rank 距上次心跳严格超过
/// `timeout_us` 即报告（边界相等不算超时）。`None` = 该 worker 尚未上报
/// 心跳（线程未起/刚起，不报告；调用方应另行核线程存活）。时间戳单位
/// µs，饱和减（时钟回拨不 panic）。
///
/// 形状：`last_beat` 长 4（rank 序）。单位：µs。
/// 所有权：纯数据（Copy）。
/// 错误条件：`new` 校验（Spec）；`check_timeouts` 长度不是 4（Spec）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeartbeatPlan {
    worker_interval_us: u64,
    check_interval_us: u64,
    timeout_us: u64,
}

impl HeartbeatPlan {
    /// 构造（三个间隔均为正 µs，`timeout_us > worker_interval_us`）。
    pub fn new(worker_interval_us: u64, check_interval_us: u64, timeout_us: u64) -> Result<Self> {
        if worker_interval_us == 0 || check_interval_us == 0 || timeout_us == 0 {
            return Err(Error::spec("HeartbeatPlan: 间隔必须为正 µs"));
        }
        if timeout_us <= worker_interval_us {
            return Err(Error::spec(format!(
                "HeartbeatPlan: timeout_us {timeout_us} 必须大于 worker_interval_us {worker_interval_us}（否则心跳必然超时）"
            )));
        }
        Ok(Self {
            worker_interval_us,
            check_interval_us,
            timeout_us,
        })
    }

    pub const fn worker_interval_us(&self) -> u64 {
        self.worker_interval_us
    }

    pub const fn check_interval_us(&self) -> u64 {
        self.check_interval_us
    }

    pub const fn timeout_us(&self) -> u64 {
        self.timeout_us
    }

    /// 检测超时（rank 升序）：`now - last_beat > timeout_us` 才报告。
    ///
    /// 错误条件：`last_beat.len() != 4`（Spec）。
    pub fn check_timeouts(&self, now: u64, last_beat: &[Option<u64>]) -> Result<Vec<usize>> {
        if last_beat.len() != 4 {
            return Err(Error::spec(format!(
                "HeartbeatPlan: last_beat 长度 {}（需 4，rank 序）",
                last_beat.len()
            )));
        }
        Ok((0..4)
            .filter_map(|rank| match last_beat[rank] {
                Some(beat) if now.saturating_sub(beat) > self.timeout_us => Some(rank),
                _ => None,
            })
            .collect())
    }
}

/// 请求生命周期状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestState {
    /// 空闲（可 start_build）。
    Idle,
    /// 构建中（Build 下发 → BuildDone）。
    Building,
    /// 活跃（可采样；fail/cancel 前必须在此态）。
    Active,
    /// 失败（需 recover 后重建）。
    Failed,
    /// 取消（需 recover 后重建）。
    Cancelled,
}

/// 请求生命周期状态机。
///
/// 转换（非法转换 → Spec）：
/// - `Idle → start_build → Building → finish_build → Active`；
/// - `Active → complete → Idle`（completed+1）；
/// - `Building/Active → fail → Failed`（failed+1）；
/// - `Building/Active → cancel → Cancelled`（cancelled+1）；
/// - `Failed/Cancelled → recover → Idle`（Idle 上 recover 为 no-op）。
///
/// 所有权：纯数据。错误条件：见各方法。
#[derive(Clone, Copy, Debug)]
pub struct RequestLifecycle {
    state: RequestState,
    completed: usize,
    failed: usize,
    cancelled: usize,
}

impl RequestLifecycle {
    pub fn new() -> Self {
        Self {
            state: RequestState::Idle,
            completed: 0,
            failed: 0,
            cancelled: 0,
        }
    }

    /// 当前状态。
    pub const fn state(&self) -> RequestState {
        self.state
    }

    /// `Idle → Building`；Building/Active/Failed/Cancelled 均拒绝
    ///（Failed/Cancelled 须先 recover）。
    pub fn start_build(&mut self) -> Result<()> {
        match self.state {
            RequestState::Idle => {
                self.state = RequestState::Building;
                Ok(())
            }
            other => Err(Error::spec(format!(
                "RequestLifecycle: {other:?} 时不能 start_build（须先 recover 或处于 Idle）"
            ))),
        }
    }

    /// `Building → Active`。
    pub fn finish_build(&mut self) -> Result<()> {
        if self.state == RequestState::Building {
            self.state = RequestState::Active;
            Ok(())
        } else {
            Err(Error::spec(format!(
                "RequestLifecycle: {:?} 时不能 finish_build（须 Building）",
                self.state
            )))
        }
    }

    /// `Active → Idle`（一次采样完成，completed+1）。
    pub fn complete(&mut self) -> Result<()> {
        if self.state == RequestState::Active {
            self.state = RequestState::Idle;
            self.completed += 1;
            Ok(())
        } else {
            Err(Error::spec(format!(
                "RequestLifecycle: {:?} 时不能 complete（须 Active）",
                self.state
            )))
        }
    }

    /// `Building/Active → Failed`（failed+1）。
    pub fn fail(&mut self) -> Result<()> {
        if self.state == RequestState::Building || self.state == RequestState::Active {
            self.state = RequestState::Failed;
            self.failed += 1;
            Ok(())
        } else {
            Err(Error::spec(format!(
                "RequestLifecycle: {:?} 时不能 fail（须 Building/Active）",
                self.state
            )))
        }
    }

    /// `Building/Active → Cancelled`（cancelled+1）。
    pub fn cancel(&mut self) -> Result<()> {
        if self.state == RequestState::Building || self.state == RequestState::Active {
            self.state = RequestState::Cancelled;
            self.cancelled += 1;
            Ok(())
        } else {
            Err(Error::spec(format!(
                "RequestLifecycle: {:?} 时不能 cancel（须 Building/Active）",
                self.state
            )))
        }
    }

    /// `Failed/Cancelled → Idle`；Idle 上为 no-op；Building/Active 拒绝。
    pub fn recover(&mut self) -> Result<()> {
        match self.state {
            RequestState::Failed | RequestState::Cancelled => {
                self.state = RequestState::Idle;
                Ok(())
            }
            RequestState::Idle => Ok(()),
            other => Err(Error::spec(format!(
                "RequestLifecycle: {other:?} 时不能 recover（须 Failed/Cancelled）"
            ))),
        }
    }

    pub const fn completed(&self) -> usize {
        self.completed
    }

    pub const fn failed(&self) -> usize {
        self.failed
    }

    pub const fn cancelled(&self) -> usize {
        self.cancelled
    }
}

impl Default for RequestLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

/// 形状桶：同桶命中执行计划缓存，不重算计划。
///
/// 形状：token 数 × 头数 × FFN 内维 × 空间/时间网格（latent 帧×高×宽）。
/// 单位：元素数/网格维数。所有权：纯数据（Copy，可作 HashMap 键）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShapeBucket {
    pub tokens: usize,
    pub heads: usize,
    pub ffn: usize,
    pub grid: [usize; 3],
}

/// tp4 热路径 scratch 槽位序数表（= `tp4::scratch_alloc_order()` 的 0..26
/// 下标，形状无关；形状相关尺寸在 build 时由 arena 按形状算出）。
const TP4_SCRATCH_SLOT_TABLE: &[usize] = &[
    0,  // Hidden
    1,  // Norm
    2,  // Qkv
    3,  // Q
    4,  // K
    5,  // V
    6,  // AttnOut
    7,  // AttnDelta
    8,  // Fc1
    9,  // SwigluOut
    10, // FfnDelta
    11, // Rows
    12, // RowsHead
    13, // Angles
    14, // CuSeqlens
    15, // ModTable
    16, // HeadModTable
    17, // TimeEmb
    18, // TextStates
    19, // Context
    20, // PackVideo
    21, // PackAudio
    22, // LatentVideo
    23, // LatentAudio
    24, // VelVideo
    25, // VelAudio
];

/// 单步事件顺序（= `StepPlan::phase_order`，固定）。
pub fn step_event_order() -> &'static [Phase] {
    &[
        Phase::Qkv,
        Phase::Sdpa,
        Phase::OutProj,
        Phase::CommAttn,
        Phase::Ffn,
        Phase::CommFfn,
        Phase::Sampling,
    ]
}

/// 执行计划：分块长度、cu_seqlens 内容、事件顺序
/// scratch 槽表。
///
/// 同一 `ShapeBucket` + 同一 `rows_per_chunk` 的计划**逐字段相等**
///填充行策略
/// 见 `PaddingPlan`（填充段标记 + softmax 排除 + 时间坐标冻结，计划层；
/// 内核级掩码未接入，执行缺口如实标注）。
///
/// 形状/布局：`cu_seqlens` 单序列 `[0, padded_tokens]`（i32）。
/// 单位：行/元素。所有权：自有数据。
/// 错误条件：`tokens == 0` 或 `rows_per_chunk == 0`（Spec）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecPlan {
    /// 每块行数（= min(rows_per_chunk, tokens)）。
    pub chunk_rows: usize,
    /// 填充后 token 数（向上取整到 chunk_rows 倍数）。
    pub padded_tokens: usize,
    /// cu_seqlens 内容（单序列 `[0, padded_tokens]`）。
    pub cu_seqlens: Vec<i32>,
    /// 步内事件顺序（固定阶段序）。
    pub event_order: Vec<Phase>,
    /// scratch 槽表（26 槽序数，形状无关）。
    pub scratch_slots: Vec<usize>,
}

impl ExecPlan {
    /// 为形状桶构建计划。
    ///
    /// `rows_per_chunk`：请求每块行数（必须为正）。
    /// 错误条件：`rows_per_chunk == 0`；`bucket.tokens == 0`（Spec）。
    pub fn build(bucket: &ShapeBucket, rows_per_chunk: usize) -> Result<Self> {
        if rows_per_chunk == 0 {
            return Err(Error::spec("ExecPlan: rows_per_chunk 必须为正"));
        }
        if bucket.tokens == 0 {
            return Err(Error::spec("ExecPlan: tokens 必须为正"));
        }
        let chunk_rows = rows_per_chunk.min(bucket.tokens);
        let padding = PaddingPlan::new(bucket.tokens, chunk_rows)?;
        Ok(Self {
            chunk_rows,
            padded_tokens: padding.padded_tokens(),
            cu_seqlens: vec![0, padding.padded_tokens() as i32],
            event_order: step_event_order().to_vec(),
            scratch_slots: TP4_SCRATCH_SLOT_TABLE.to_vec(),
        })
    }
}

/// 执行计划缓存：桶键命中不重算计划。
///
/// 形状：桶 → 计划映射。所有权：自有 map。
/// 错误条件：`builder` 失败原样返回（Spec/Shape）。
#[derive(Clone, Debug)]
pub struct PlanCache {
    map: HashMap<ShapeBucket, ExecPlan>,
    hits: usize,
    misses: usize,
}

impl PlanCache {
    pub fn new() -> Self {
        Self {
            map: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// 命中返回缓存计划（不重算，hits+1）；未命中按 `builder(bucket)`
    /// 构建并缓存（misses+1）。
    pub fn get_or_build<F>(&mut self, bucket: &ShapeBucket, builder: F) -> Result<&ExecPlan>
    where
        F: FnOnce(&ShapeBucket) -> Result<ExecPlan>,
    {
        if self.map.contains_key(bucket) {
            self.hits += 1;
            return Ok(self.map.get(bucket).expect("contains_key 命中必有值"));
        }
        let plan = builder(bucket)?;
        self.misses += 1;
        self.map.insert(*bucket, plan);
        Ok(self.map.get(bucket).expect("刚插入必有值"))
    }

    pub const fn hits(&self) -> usize {
        self.hits
    }

    pub const fn misses(&self) -> usize {
        self.misses
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

impl Default for PlanCache {
    fn default() -> Self {
        Self::new()
    }
}

/// 填充行策略：tokens 非整块时 pad 到块边界。
///
/// 红线（任务约定）：填充行**不得进入 softmax 或改变时间坐标**——
/// `softmax_weight(pad 行) = 0`（权重为零即被 softmax 排除）、
/// `time_row(pad 行) = 最后有效行`（时间坐标冻结，不随填充外推）。
/// 计划层实现 + 测试固定值；内核级掩码（softmax 排除/时间冻结）未接入
/// 执行路径。
///
/// 形状：`tokens` 行 + `chunk` 行/块 → `padded = ceil(tokens/chunk)·chunk`。
/// 单位：行。所有权：纯数据（Copy）。
/// 错误条件：`tokens == 0` 或 `chunk == 0`（Spec）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaddingPlan {
    tokens: usize,
    chunk: usize,
}

impl PaddingPlan {
    pub fn new(tokens: usize, chunk: usize) -> Result<Self> {
        if tokens == 0 || chunk == 0 {
            return Err(Error::spec("PaddingPlan: tokens 与 chunk 必须为正"));
        }
        Ok(Self { tokens, chunk })
    }

    /// 有效行数（= tokens）。
    pub const fn valid_rows(&self) -> usize {
        self.tokens
    }

    /// 填充后总行数（块倍数）。
    pub fn padded_tokens(&self) -> usize {
        self.tokens.div_ceil(self.chunk) * self.chunk
    }

    /// 填充行数（= padded − tokens）。
    pub fn pad_rows(&self) -> usize {
        self.padded_tokens() - self.tokens
    }

    /// 行 `row` 是否为填充行（`tokens ≤ row < padded`）。
    pub fn is_pad_row(&self, row: usize) -> bool {
        row >= self.tokens && row < self.padded_tokens()
    }

    /// 行 `row` 的 softmax 权重：有效行 1.0，填充行 0.0（排除出 softmax）。
    ///
    /// 越界（`row ≥ padded`）按填充处理（0.0）——计划层不外推。
    pub fn softmax_weight(&self, row: usize) -> f32 {
        if row < self.tokens { 1.0 } else { 0.0 }
    }

    /// 行 `row` 的时间行索引：有效行自身，填充行冻结到最后有效行
    /// （`tokens − 1`）；越界同冻结。
    pub fn time_row(&self, row: usize) -> usize {
        row.min(self.tokens - 1)
    }
}

/// 每步传输计划（纯主机）：主机打包 vs GPU 常驻的 D2H/H2D 字节固定值。
///
/// 记 `E = (video_elements + audio_elements) × 2 字节`（FP16）：
/// - `HostPack`（现有路径）：每步 D2H = latent + vel = `2E`；
///   每步 H2D = pack + 更新后 latent = `2E`；
/// - `GpuResident`：latent 常驻设备缓冲改为 patch-packed 序（build 时主机
///   pack 一次），每步直接作为 patch GEMM 输入；vel 不回传，Euler 由设备
///   内核 `h3rt_euler_update_fp16` 在 patch 序上更新（交换 sigma 实参实现
///   取负）；故每步 latent/vel/pack 的 D2H = H2D = 0。
///
/// 形状/布局：latent/vel/pack 均为 FP16 元素流。单位：字节。
/// 所有权：纯数据（Copy）。
/// 错误条件：元素数溢出（Shape）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuResidentPlan {
    mode: LatentMode,
    video_elements: usize,
    audio_elements: usize,
}

impl GpuResidentPlan {
    pub fn new(mode: LatentMode, video_elements: usize, audio_elements: usize) -> Result<Self> {
        if video_elements
            .checked_add(audio_elements)
            .and_then(|v| v.checked_mul(2))
            .is_none()
        {
            return Err(Error::shape("GpuResidentPlan: 元素字节数溢出"));
        }
        Ok(Self {
            mode,
            video_elements,
            audio_elements,
        })
    }

    pub const fn mode(&self) -> LatentMode {
        self.mode
    }

    /// 每步 D2H 字节（见结构文档）。
    pub fn step_d2h_bytes(&self) -> usize {
        let e = (self.video_elements + self.audio_elements) * 2;
        match self.mode {
            LatentMode::HostPack => e * 2,
            LatentMode::GpuResident => 0,
        }
    }

    /// 每步 H2D 字节（见结构文档）。
    pub fn step_h2d_bytes(&self) -> usize {
        let e = (self.video_elements + self.audio_elements) * 2;
        match self.mode {
            LatentMode::HostPack => e * 2,
            LatentMode::GpuResident => 0,
        }
    }

    /// `steps` 步累计 D2H 字节。
    pub fn total_d2h_bytes(&self, steps: usize) -> usize {
        self.step_d2h_bytes() * steps
    }

    /// `steps` 步累计 H2D 字节。
    pub fn total_h2d_bytes(&self, steps: usize) -> usize {
        self.step_h2d_bytes() * steps
    }
}

// ---------------------------------------------------------------------------
// sm70 门控部分：四卡引擎编排（driver = 调用线程，单驱动线程锁步）。
// ---------------------------------------------------------------------------

#[cfg(feature = "sm70")]
use std::panic::AssertUnwindSafe;
#[cfg(feature = "sm70")]
use std::path::Path;
#[cfg(feature = "sm70")]
use std::sync::Arc;
#[cfg(feature = "sm70")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "sm70")]
use std::sync::mpsc;
#[cfg(feature = "sm70")]
use std::thread::{self, JoinHandle};
#[cfg(feature = "sm70")]
use std::time::{Duration, Instant};

#[cfg(feature = "sm70")]
use crate::dit::tp4::{PhaseTiming, Tp4Options, Tp4Request};
#[cfg(feature = "sm70")]
use crate::metrics::{PhaseUs, RunReport, StepMetrics};
#[cfg(feature = "sm70")]
use crate::runtime::comm::{AbortFlag, Group};
#[cfg(feature = "sm70")]
use crate::runtime::device::RankContext;
#[cfg(feature = "sm70")]
use crate::runtime::events::Fence;
#[cfg(feature = "sm70")]
use crate::runtime::ffi::WORLD_SIZE;
#[cfg(feature = "sm70")]
use crate::runtime::ffi::bindings::{OnecatDtype, OnecatSession};
#[cfg(feature = "sm70")]
use crate::runtime::ffi::c;
#[cfg(feature = "sm70")]
use crate::weights::header::Index;
#[cfg(feature = "sm70")]
use crate::weights::load::Loader;
#[cfg(feature = "sm70")]
use crate::weights::shard::ShardPlan;

/// 会话句柄的跨线程包装（私有）。
///
/// 安全理由：`OnecatSession` 是裸指针，会话生命周期由工作线程持有的
/// `RankContext` 保证（worker 退出前不销毁）；driver 只用它建组与建
/// Fence（只读，不销毁），符合单驱动线程锁步设计：driver 使用期间
/// 会话必然存活，且 driver 先于 worker 释放 Group（engine 保证顺序）。
#[cfg(feature = "sm70")]
struct SendSession(OnecatSession);

#[cfg(feature = "sm70")]
unsafe impl Send for SendSession {}

/// driver 发给 worker 的命令（单通道，严格锁步）。
#[cfg(feature = "sm70")]
enum WorkerCmd {
    /// 构建本 rank 的 tp4 请求（worker 自开权重、上传设备权重；refiner
    /// 的 SUM 也走 rendezvous，reduction id 0..2×refiner_layers）。
    Build {
        reuse_weights: bool,
        pack: Option<crate::weights::stream_pack::Key>,
        mount: Option<Arc<crate::lora::gpu::Mount>>,
        prefix: Option<Arc<crate::dit::tp4::Prefix>>,
        path: String,
        plan: ShardPlan,
        context: Arc<Vec<f32>>,
        video: Arc<Vec<f32>>,
        audio: Arc<Vec<f32>>,
        video_shape: [usize; 4],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
        /// 选项（worker 调 `build_with_options`）。
        options: Tp4Options,
        abort: Arc<AbortFlag>,
        rendezvous: Arc<CommRendezvous>,
    },
    /// 一步前向（内部逐层入队本地工作，并以 rendezvous.wait 锁步等待）。
    Step { sigma: f32, profile: bool },
    /// 设备端 Euler 更新
    /// 读回主机，latent 不写回——两分支各自 σ 序列）。
    EulerDevice {
        sigma_video: f32,
        sigma_next_video: f32,
        sigma_audio: f32,
        sigma_next_audio: f32,
    },
    /// 主机 Euler 更新后的 latent 写回（worker h2d + 跨流顺序）。
    WriteLatent { video: Vec<f32>, audio: Vec<f32> },
    /// 读回最终 latent（rank 0）。
    ReadLatent,
    /// 读回 refiner 文本态。
    ReadRefiner,
    /// 释放本 rank 的请求工作区（仅保留已融合权重，供下一 Build 复用）。
    FreeRequest,
    /// 结束 worker 循环（driver 拆除时）。
    Shutdown,
}

/// worker 回给 driver 的消息（共享单回复通道）。
#[cfg(feature = "sm70")]
enum WorkerMsg {
    /// 会话句柄就绪（每个 worker 的第一条消息，Build 之前）。
    Session(usize, Result<SendSession>),
    /// 构建完成：(load µs, token 数)。
    BuildDone(usize, Result<(f64, usize)>),
    /// 一步完成：(视频速度, 音频速度, 本步阶段计时)；速度为 f32 latent
    /// 布局（视频 [C,F,H,W]、音频 [C,2,S]），已回传主机。
    StepDone(usize, Result<(Vec<f32>, Vec<f32>, PhaseTiming)>),
    /// latent 写回完成。
    WriteDone(usize, Result<()>),
    /// latent 读回：(视频 latent, 音频 latent)。
    Latent(usize, Result<(Vec<f32>, Vec<f32>)>),
    /// refiner 文本态读回（rank 0；f32 行主序 `[L, hidden]`）。
    Refiner(usize, Result<Vec<f32>>),
    /// 请求工作区释放完成。
    FreeDone(usize, Result<()>),
    /// 本 rank 失败（错误带 rank 上下文）。
    Failed(usize, Error),
}

#[cfg(feature = "sm70")]
impl WorkerMsg {
    /// 本消息所属 rank。
    fn rank(&self) -> usize {
        match self {
            WorkerMsg::Session(rank, _)
            | WorkerMsg::BuildDone(rank, _)
            | WorkerMsg::StepDone(rank, _)
            | WorkerMsg::WriteDone(rank, _)
            | WorkerMsg::Latent(rank, _)
            | WorkerMsg::Refiner(rank, _)
            | WorkerMsg::FreeDone(rank, _)
            | WorkerMsg::Failed(rank, _) => *rank,
        }
    }
}

/// worker 命令处理结果。
#[cfg(feature = "sm70")]
enum HandleOutcome {
    /// 回复 driver，继续循环。
    Reply(WorkerMsg),
    /// 构建成功：存 tp4 请求并回复。
    Built(Tp4Request, WorkerMsg),
    /// 结束 worker 循环（Shutdown 或回复通道关闭）。
    Exit,
}

/// 一个 worker 线程的句柄（命令通道 + join 句柄）。
#[derive(Debug)]
#[cfg(feature = "sm70")]
struct WorkerSlot {
    cmd: mpsc::Sender<WorkerCmd>,
    handle: Option<JoinHandle<()>>,
}

/// 事件池（driver 持有，每 rank 一个）：归约边界跨流 Fence 的循环
/// 复用池。
///
/// 纪律（与纯主机 `EventPoolPlan` 同）：free 队首分配、队尾回收；耗尽或
/// 重复回收报错。驱动每归约从池中取 c2m/m2c 两个 Fence（compute→comm
/// 与 comm→compute 打点），用完归还；池大小 2（默认）时行为与旧
/// `RankFences` 完全一致。事件隶属会话，池必须先于会话释放（engine
/// Drop 顺序保证：worker 持有会话，Engine drop 时先拆 live 与池后
/// shutdown worker）。
///
/// 形状：`size` 个 CUDA event。单位：槽位序号。
/// 所有权：独占 `size` 个 event。
/// 错误条件：event 创建失败（Device）；耗尽/双回收（Other）。
#[cfg(feature = "sm70")]
struct FencePool {
    fences: Vec<Fence>,
    free: VecDeque<usize>,
    allocated: Vec<bool>,
}

#[cfg(feature = "sm70")]
impl FencePool {
    /// 在会话上建 `size` 个事件。
    fn new(session: OnecatSession, size: usize) -> Result<Self> {
        let mut fences = Vec::with_capacity(size);
        for _ in 0..size {
            fences.push(Fence::new(session)?);
        }
        Ok(Self {
            fences,
            free: (0..size).rev().collect(),
            allocated: vec![false; size],
        })
    }

    /// 取一个 Fence；耗尽报“已分配 N/池 N”。
    fn alloc(&mut self) -> Result<usize> {
        let id = self.free.pop_front().ok_or_else(|| {
            let used = self.allocated.iter().filter(|a| **a).count();
            Error::other(format!(
                "FencePool: 池耗尽（已分配 {used}/池 {}）",
                self.fences.len()
            ))
        })?;
        self.allocated[id] = true;
        Ok(id)
    }

    /// 归还一个 Fence；未分配/越界报错（双回收）。
    fn free(&mut self, id: usize) -> Result<()> {
        if id >= self.fences.len() || !self.allocated[id] {
            return Err(Error::other(format!(
                "FencePool: 槽位 {id} 未分配（重复回收或越界，池 {}）",
                self.fences.len()
            )));
        }
        self.allocated[id] = false;
        self.free.push_back(id);
        Ok(())
    }

    fn fence(&self, id: usize) -> &Fence {
        &self.fences[id]
    }
}

/// 每请求锁步状态
/// worker/会话/事件池保留，下一请求可继续）。
///
/// Drop 顺序即拆组顺序：`group`（通信端点，逆序销毁）随结构释放；
/// `rendezvous`/`abort` 为 Arc（worker 仍持克隆，置 abort 后 worker 的
/// in-flight 等待立即得 Err 回到命令循环）。
#[cfg(feature = "sm70")]
struct RequestLive {
    /// 本请求锁步会合（reduction id 自 0 起：refiner 段 + 每步）。
    rendezvous: Arc<CommRendezvous>,
    /// 本请求组中止旗标（Group 内置）。
    abort: Arc<AbortFlag>,
    /// 本请求通信组（LocalP2p 或显式 Nccl）。
    group: Group,
    /// 取消旗标（driver 在驱动检查点轮询；worker 不直接读——由 driver
    /// abort 会合放行，见 `Engine::cancel`）。
    cancel: Arc<AtomicBool>,
    /// 每 rank 主机 latent 副本（HostPack 模式 Euler 用；GpuResident 为
    /// 空 vec，latent 常驻设备）。
    latents: [(Vec<f32>, Vec<f32>); 4],
    video_shape: [usize; 4],
    audio_shape: [usize; 3],
    shift_video: f32,
    shift_audio: f32,
    tokens: usize,
    /// load 最慢卡耗时（µs）。
    load_us: f64,
    /// 下一个待驱动的 reduction id。
    next_reduction: u64,
    /// 生命周期状态机。
    lifecycle: RequestLifecycle,
}

/// 四卡引擎：四工作线程各持一个 RankContext
/// 0..3，device_id = rank；`CUDA_VISIBLE_DEVICES` 由调用方传，不检查/
/// 不终止/不驱逐他人进程）；driver = 调用线程；所有 rank 共用同一输入
///（模型契约）。
///
/// 常驻 vs 每请求
/// - **常驻**（`Engine::new`/`with_options` 一次建立，跨请求复用）：四个
///   worker 线程、每 rank 会话（RankContext 内）、每 rank 事件池
///   （`FencePool`，池内事件跨层/跨步/跨请求循环复用）；
/// - **每请求**（`RequestLive`）：锁步会合（reduction id 自 0 起）、
///   通信组、取消旗标
///   主机 latent 副本（HostPack 模式）、归约进度与生命周期状态。
/// 失败/取消只拆每请求部分（abort 全组唤醒 worker → worker 回到命令
/// 循环 → 下一请求 `sample_request` 重建组与 tp4），常驻线程/会话/
/// 事件池不动——一次失败清理后下一请求可继续。
///
/// 形状：无（编排器）。单位：无。
/// 所有权：四个 worker 线程、共享回复通道、会话句柄副本（不销毁）、
/// 每 rank 事件池、TP4 计划与权重路径、每请求 `RequestLive`。
/// 错误条件：见 `new` / `sample` / `sample_request`；失败时报首个失败
/// rank（带 rank 上下文），中止本请求全组，拆本请求资源。
#[cfg(feature = "sm70")]
pub struct Engine {
    mount: Option<Arc<crate::lora::gpu::Mount>>,
    prefix: Option<Arc<crate::dit::tp4::Prefix>>,
    workers: [WorkerSlot; 4],
    replies: mpsc::Receiver<WorkerMsg>,
    /// 原始会话句柄副本（不销毁；真实释放走各 worker 的 RankContext）。
    sessions: [OnecatSession; 4],
    /// 每 rank 事件池（常驻；大小 = `options.event_pool_size`）。
    fence_pools: [FencePool; 4],
    /// 引擎选项。
    options: EngineOptions,
    /// 本模型的 TP4 计划（常驻；每请求 Build 复用）。
    plan: ShardPlan,
    /// 权重文件路径（常驻；每请求 Build 复用）。
    index_path: String,
    layers: usize,
    per_rank_keys: usize,
    per_rank_bytes: usize,
    per_rank_main_bytes: usize,
    /// 当前请求的锁步状态（None = 无请求或已拆）。
    live: Option<RequestLive>,
}

/// 校验 `Engine::new` 输入（纯检查，无设备操作）。
///
/// 错误条件：plan.ranks 不是 4 / shift 非有限正数 → `Kind::Spec`；latent
/// 长度与形状不符、通道与规格不符、context 非 text_dim 倍数 →
/// `Kind::Shape`。
#[cfg(feature = "sm70")]
fn validate_inputs(
    plan: &ShardPlan,
    context: &[f32],
    video: &[f32],
    video_shape: [usize; 4],
    audio: &[f32],
    audio_shape: [usize; 3],
    shift_video: f32,
    shift_audio: f32,
) -> Result<()> {
    if plan.ranks != WORLD_SIZE {
        return Err(Error::spec(format!(
            "Engine 需要 {WORLD_SIZE} 卡 TP4，plan.ranks = {}",
            plan.ranks
        )));
    }
    validate_shift("shift_video", shift_video)?;
    validate_shift("shift_audio", shift_audio)?;
    let [video_c, frames, height, width] = video_shape;
    let video_expect = video_c
        .checked_mul(frames)
        .and_then(|v| v.checked_mul(height))
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| Error::shape("video_shape 元素数溢出"))?;
    if video.len() != video_expect {
        return Err(Error::shape(format!(
            "video latent {} 元素与形状 {:?}（{} 元素）不符",
            video.len(),
            video_shape,
            video_expect
        ))
        .with_shape(video_shape.to_vec()));
    }
    if video_c != plan.spec.video_channels {
        return Err(Error::shape(format!(
            "video 通道 {video_c} 与规格 video_channels {} 不符",
            plan.spec.video_channels
        )));
    }
    let [audio_c, sides, samples] = audio_shape;
    if sides != 2 {
        return Err(Error::shape(format!(
            "audio_shape[1] 必须为 2（立体声），实际 {sides}"
        )));
    }
    let audio_expect = audio_c
        .checked_mul(sides)
        .and_then(|v| v.checked_mul(samples))
        .ok_or_else(|| Error::shape("audio_shape 元素数溢出"))?;
    if audio.len() != audio_expect {
        return Err(Error::shape(format!(
            "audio latent {} 元素与形状 {:?}（{} 元素）不符",
            audio.len(),
            audio_shape,
            audio_expect
        ))
        .with_shape(audio_shape.to_vec()));
    }
    if audio_c != plan.spec.audio_channels {
        return Err(Error::shape(format!(
            "audio 通道 {audio_c} 与规格 audio_channels {} 不符",
            plan.spec.audio_channels
        )));
    }
    if plan.spec.text_dim == 0 || context.len() % plan.spec.text_dim != 0 {
        return Err(Error::shape(format!(
            "context 元素数 {} 不是 text_dim {} 的倍数",
            context.len(),
            plan.spec.text_dim
        )));
    }
    Ok(())
}

/// worker 线程主体（rank 固定，device_id = rank）。
///
/// 顺序：RankContext::new（本线程）→ 回送会话句柄 → 命令循环（Build /
/// Step / EulerDevice / WriteLatent / ReadLatent / FreeRequest /
/// Shutdown）→ 退出时逆序释放（暂存权重 → tp4 → RankContext）。
///
/// 常驻语义：线程跨请求存活（Shutdown 或命令通道关闭才退出）；每个
/// Build 携带**本请求**的 abort/rendezvous Arc（无条件更新）并替换 tp4
///（旧请求设备资源随旧 tp4 释放）；FreeRequest 只释放请求工作区、暂存
/// 已融合权重供下一 Build。panic 被捕获：drop tp4 与暂存权重（设备状态
/// 知，强制下次 Build 重建）+ 记 abort + rendezvous.abort + 回 Failed，
/// 然后**继续命令循环**等待下一请求（不退出常驻线程）。
#[cfg(feature = "sm70")]
fn worker_main(rank: usize, cmd_rx: mpsc::Receiver<WorkerCmd>, reply_tx: mpsc::Sender<WorkerMsg>) {
    let ctx = match RankContext::new(rank, rank as i32) {
        Ok(ctx) => ctx,
        Err(err) => {
            let _ = reply_tx.send(WorkerMsg::Session(rank, Err(err)));
            return;
        }
    };
    if reply_tx
        .send(WorkerMsg::Session(rank, Ok(SendSession(ctx.session()))))
        .is_err()
    {
        // driver 已离开：释放并退出。
        drop(ctx);
        return;
    }
    let mut tp4: Option<Tp4Request> = None;
    let mut abort: Option<Arc<AbortFlag>> = None;
    let mut rendezvous: Option<Arc<CommRendezvous>> = None;
    let mut built = false;
    // FreeRequest 释放后暂存的已融合权重（下一 Build 直接复用）。
    let mut retained_weights: Option<crate::weights::load::DeviceRankWeights> = None;
    loop {
        let cmd = match cmd_rx.recv() {
            Ok(cmd) => cmd,
            Err(_) => break,
        };
        // Build 携带 abort / rendezvous（首次收到时留存，供 panic 处理）。
        if let WorkerCmd::Build {
            abort: cmd_abort,
            rendezvous: cmd_rdv,
            ..
        } = &cmd
        {
            abort = Some(Arc::clone(cmd_abort));
            rendezvous = Some(Arc::clone(cmd_rdv));
        }
        match std::panic::catch_unwind(AssertUnwindSafe(|| {
            if matches!(cmd, WorkerCmd::FreeRequest) {
                // 释放本 rank 请求工作区：只移交已融合权重供下一 Build，
                // 热缓冲/arena 随 tp4 释放。
                return match tp4.take() {
                    Some(request) => {
                        retained_weights = Some(request.into_weights());
                        HandleOutcome::Reply(WorkerMsg::FreeDone(rank, Ok(())))
                    }
                    None => HandleOutcome::Reply(WorkerMsg::FreeDone(
                        rank,
                        Err(Error::other(format!(
                            "rank {rank}：FreeRequest 时无在途 tp4（未构建或已释放）"
                        ))
                        .with_rank(rank)),
                    )),
                };
            }
            let retained = if let WorkerCmd::Build { reuse_weights, .. } = &cmd {
                retained_weights.take().or_else(|| {
                    tp4.take()
                        .filter(|_| *reuse_weights)
                        .map(Tp4Request::into_weights)
                })
            } else {
                None
            };
            handle_command(cmd, rank, &ctx, tp4.as_mut(), retained)
        })) {
            Ok(HandleOutcome::Reply(msg)) => {
                if let WorkerMsg::Failed(_, err) = &msg {
                    eprintln!("TP4 worker {rank}: {err}");
                    if let Some(rdv) = &rendezvous {
                        rdv.abort(rank);
                    }
                    if let Some(flag) = &abort {
                        flag.mark_failed(rank);
                    }
                }
                if reply_tx.send(msg).is_err() {
                    break;
                }
            }
            Ok(HandleOutcome::Built(request, msg)) => {
                tp4 = Some(request);
                built = true;
                if reply_tx.send(msg).is_err() {
                    break;
                }
            }
            Ok(HandleOutcome::Exit) => break,
            Err(_) => {
                let stage = if built { "已构建" } else { "未构建" };
                // panic 不退出常驻线程——drop tp4 强制下次 Build 重建。
                tp4 = None;
                // panic 后设备状态未知，暂存权重一并作废，强制完整重建。
                retained_weights = None;
                built = false;
                if let Some(flag) = abort.as_ref() {
                    flag.mark_failed(rank);
                }
                if let Some(rdv) = rendezvous.as_ref() {
                    rdv.abort(rank);
                }
                if reply_tx
                    .send(WorkerMsg::Failed(
                        rank,
                        Error::other(format!("rank {rank} 工作线程 panic（{stage}）"))
                            .with_rank(rank),
                    ))
                    .is_err()
                {
                    break;
                }
            }
        }
    }
    // 逆序释放：先 tp4（设备权重 + 热缓冲）与暂存权重（设备缓冲），
    // 后 RankContext（会话与内置流）。
    drop(tp4);
    drop(retained_weights);
    drop(ctx);
}

/// 处理一条 worker 命令（panic 由 worker 循环捕获并转 Failed）。
///
/// 错误条件：tp4 未构建时收到 Step/WriteLatent/ReadLatent（Other，带 rank
/// 上下文）；各 tp4 调用失败（带 rank 上下文，并记 abort）。
#[cfg(feature = "sm70")]
fn handle_command(
    cmd: WorkerCmd,
    rank: usize,
    ctx: &RankContext,
    tp4: Option<&mut Tp4Request>,
    retained: Option<crate::weights::load::DeviceRankWeights>,
) -> HandleOutcome {
    // abort / rendezvous 由 Build 命令携带（Arc 克隆取出，供 fail 闭包与
    // Build 分支共用）。
    let abort_flag: Option<Arc<AbortFlag>> = match &cmd {
        WorkerCmd::Build { abort, .. } => Some(Arc::clone(abort)),
        _ => None,
    };
    let rendezvous_arc: Option<Arc<CommRendezvous>> = match &cmd {
        WorkerCmd::Build { rendezvous, .. } => Some(Arc::clone(rendezvous)),
        _ => None,
    };
    let fail = |err: Error| {
        if let Some(flag) = abort_flag.as_ref() {
            flag.mark_failed(rank);
        }
        if let Some(rdv) = rendezvous_arc.as_ref() {
            rdv.abort(rank);
        }
        WorkerMsg::Failed(rank, err)
    };
    let no_request =
        || fail(Error::other(format!("rank {rank}：tp4 请求尚未构建")).with_rank(rank));
    match cmd {
        WorkerCmd::Build {
            reuse_weights: _,
            pack,
            mount,
            prefix,
            path,
            plan,
            context,
            video,
            audio,
            video_shape,
            audio_shape,
            shift_video,
            shift_audio,
            options,
            abort: _,
            rendezvous: _,
        } => {
            let build_rdv = rendezvous_arc.clone().expect("Build 命令必携带 rendezvous");
            match build_rank(
                retained,
                mount.as_deref(),
                prefix.as_deref(),
                pack,
                rank,
                ctx,
                &build_rdv,
                &path,
                &plan,
                context,
                video,
                audio,
                video_shape,
                audio_shape,
                shift_video,
                shift_audio,
                options,
            ) {
                Ok((request, load_us, tokens)) => {
                    HandleOutcome::Built(request, WorkerMsg::BuildDone(rank, Ok((load_us, tokens))))
                }
                Err(err) => HandleOutcome::Reply(fail(err)),
            }
        }
        WorkerCmd::Step { sigma, profile } => {
            let request = match tp4 {
                Some(request) => request,
                None => return HandleOutcome::Reply(no_request()),
            };
            // GpuResident 模式 vel 不读回主机
            // 设备端 Euler），StepDone 携空 vec。
            if request.latent_mode() == LatentMode::GpuResident {
                match request.step(sigma) {
                    Ok(()) => HandleOutcome::Reply(WorkerMsg::StepDone(
                        rank,
                        Ok((Vec::new(), Vec::new(), request.last_step_phases())),
                    )),
                    Err(err) => HandleOutcome::Reply(fail(err.with_rank(rank))),
                }
            } else {
                let mut vel_video = vec![0.0f32; request.video_elements()];
                let mut vel_audio = vec![0.0f32; request.audio_elements()];
                let result = request
                    .step_with_profile(sigma, profile)
                    .and_then(|_| request.read_velocity_video(&mut vel_video))
                    .and_then(|_| request.read_velocity_audio(&mut vel_audio))
                    .map(|_| (vel_video, vel_audio, request.last_step_phases()));
                match result {
                    Ok((vel_video, vel_audio, phases)) => HandleOutcome::Reply(
                        WorkerMsg::StepDone(rank, Ok((vel_video, vel_audio, phases))),
                    ),
                    Err(err) => HandleOutcome::Reply(fail(err.with_rank(rank))),
                }
            }
        }
        WorkerCmd::EulerDevice {
            sigma_video,
            sigma_next_video,
            sigma_audio,
            sigma_next_audio,
        } => {
            let request = match tp4 {
                Some(request) => request,
                None => return HandleOutcome::Reply(no_request()),
            };
            match request.write_latent_gpu(
                sigma_video,
                sigma_next_video,
                sigma_audio,
                sigma_next_audio,
            ) {
                Ok(()) => HandleOutcome::Reply(WorkerMsg::WriteDone(rank, Ok(()))),
                Err(err) => HandleOutcome::Reply(fail(err.with_rank(rank))),
            }
        }
        WorkerCmd::WriteLatent { video, audio } => {
            let request = match tp4 {
                Some(request) => request,
                None => return HandleOutcome::Reply(no_request()),
            };
            match request.write_latent(&video, &audio) {
                Ok(()) => HandleOutcome::Reply(WorkerMsg::WriteDone(rank, Ok(()))),
                Err(err) => HandleOutcome::Reply(fail(err.with_rank(rank))),
            }
        }
        WorkerCmd::ReadLatent => {
            let request = match tp4 {
                Some(request) => request,
                None => return HandleOutcome::Reply(no_request()),
            };
            let mut video = vec![0.0f32; request.video_elements()];
            let mut audio = vec![0.0f32; request.audio_elements()];
            let result = request
                .read_latent_video(&mut video)
                .and_then(|_| request.read_latent_audio(&mut audio));
            match result {
                Ok(()) => HandleOutcome::Reply(WorkerMsg::Latent(rank, Ok((video, audio)))),
                Err(err) => HandleOutcome::Reply(fail(err.with_rank(rank))),
            }
        }
        WorkerCmd::ReadRefiner => {
            let request = match tp4 {
                Some(request) => request,
                None => return HandleOutcome::Reply(no_request()),
            };
            let expected = request.text_tokens() * request.spec().hidden;
            let mut refiner = vec![0.0f32; expected];
            match request.read_refiner(&mut refiner) {
                Ok(()) => HandleOutcome::Reply(WorkerMsg::Refiner(rank, Ok(refiner))),
                Err(err) => HandleOutcome::Reply(fail(err.with_rank(rank))),
            }
        }
        WorkerCmd::FreeRequest => {
            // worker 循环在分发前直接处理；到此处说明调用序被破坏。
            HandleOutcome::Reply(fail(
                Error::other(format!("rank {rank}：FreeRequest 不应进入 handle_command"))
                    .with_rank(rank),
            ))
        }
        WorkerCmd::Shutdown => HandleOutcome::Exit,
    }
}

/// 构建本 rank 的 tp4 请求（worker 线程，Build 命令内）。
///
/// 顺序：自开 Index → Loader → load_rank_to_device（copy 流）→
/// Tp4Request::build_with_options
/// rendezvous，reduction id 0..2×refiner_layers）。
///
/// 返回：(tp4 请求, 本 rank load 耗时 µs, token 数)。
#[cfg(feature = "sm70")]
fn build_rank(
    retained: Option<crate::weights::load::DeviceRankWeights>,
    mount: Option<&crate::lora::gpu::Mount>,
    prefix: Option<&crate::dit::tp4::Prefix>,
    pack: Option<crate::weights::stream_pack::Key>,
    rank: usize,
    ctx: &RankContext,
    rendezvous: &Arc<CommRendezvous>,
    path: &str,
    plan: &ShardPlan,
    context: Arc<Vec<f32>>,
    video: Arc<Vec<f32>>,
    audio: Arc<Vec<f32>>,
    video_shape: [usize; 4],
    audio_shape: [usize; 3],
    shift_video: f32,
    shift_audio: f32,
    options: Tp4Options,
) -> Result<(Tp4Request, f64, usize)> {
    let t0 = Instant::now();
    let weights = if let Some(w) = retained {
        w
    } else {
        let index = Index::open(Path::new(path)).map_err(|err| err.with_rank(rank))?;
        let mut loader = Loader::new(&index, plan).map_err(|err| err.with_rank(rank))?;
        loader
            .load_configured(
                plan,
                ctx.session(),
                ctx.copy_stream(),
                mount,
                pack.map(|key| key.open(rank)).transpose()?,
            )
            .map_err(|e| e.with_rank(rank))?
    };
    eprintln!(
        "DiT rank {rank} 权重就绪 {:.3}s",
        t0.elapsed().as_secs_f64()
    );
    let request = Tp4Request::build_inner(
        rank,
        &plan.spec,
        plan,
        weights,
        ctx,
        rendezvous,
        context.as_slice(),
        video.as_slice(),
        video_shape,
        audio.as_slice(),
        audio_shape,
        shift_video,
        shift_audio,
        &options,
        prefix,
    )
    .map_err(|err| {
        rendezvous.abort(rank);
        err.with_rank(rank)
    })?;
    let tokens = request.tokens();
    let load_us = t0.elapsed().as_secs_f64() * 1e6;
    Ok((request, load_us, tokens))
}

/// 驱动一个 reduction：四 rank 到齐后提交跨流 Fence 与原地 SUM（单驱动
/// 线程锁步，集合通信只由 driver 提交）。
///
/// 跨流 Fence 从每 rank `FencePool` 临时取用（c2m/m2c 各一），用完
/// 归还（失败路径同样归还）；池大小 2 时与旧固定双 Fence 行为一致。
/// submit 顺序：每 rank `c2m.record(compute)` + `c2m.wait(comm)` →
/// `group.sum_sessions`（四 rank comm 流原地 SUM）→ 每 rank
/// `m2c.record(comm)` + `m2c.wait(compute)`。任一步失败即返回 Err（带
/// rank 上下文），rendezvous 将中止整组；取 Fence 失败（池耗尽）直接
/// 返回 Err（不进 rendezvous.drive，不提交归约）。
#[cfg(feature = "sm70")]
fn drive_reduction(
    rendezvous: &CommRendezvous,
    group: &Group,
    pools: &mut [FencePool; 4],
    sessions: &[OnecatSession; 4],
    reduction: u64,
) -> Result<()> {
    // 取 c2m/m2c（全或无：中途失败归还已取部分并返回）。
    let mut c2m: [Option<usize>; 4] = [None; 4];
    let mut m2c: [Option<usize>; 4] = [None; 4];
    let mut alloc_err: Option<Error> = None;
    for rank in 0..WORLD_SIZE {
        if alloc_err.is_none() {
            match pools[rank].alloc() {
                Ok(id) => c2m[rank] = Some(id),
                Err(err) => alloc_err = Some(err),
            }
        }
        if alloc_err.is_none() {
            match pools[rank].alloc() {
                Ok(id) => m2c[rank] = Some(id),
                Err(err) => alloc_err = Some(err),
            }
        }
    }
    let drive_result = match alloc_err {
        Some(err) => Err(err),
        None => {
            let c2m: [usize; 4] = std::array::from_fn(|i| c2m[i].expect("分配成功必有值"));
            let m2c: [usize; 4] = std::array::from_fn(|i| m2c[i].expect("分配成功必有值"));
            rendezvous.drive_payload(reduction, |payloads| {
                // 归约前：等本 rank compute 流工作完成（本地工作已入队至
                // SUM 边界）。
                for rank in 0..WORLD_SIZE {
                    let compute = unsafe { c::onecat_session_compute_stream(sessions[rank]) };
                    let comm = unsafe { c::onecat_session_comm_stream(sessions[rank]) };
                    let status = unsafe { c::onecat_session_bind_thread(sessions[rank]) };
                    if !status.is_ok() { return Err(crate::runtime::ffi::status_error(status, "绑定归约设备").with_rank(rank)); }
                    let fence = pools[rank].fence(c2m[rank]);
                    if let Err(err) = fence.record(compute) {
                        return Err(err.with_rank(rank));
                    }
                    if let Err(err) = fence.wait(comm) {
                        return Err(err.with_rank(rank));
                    }
                }
                // 按负载真实提交对应集合
                // ring KV）。rendezvous 已校验四 rank 类别与主尺寸一致。
                match payloads[0] {
                    CollectivePayload::Sum { .. } => {
                        let mut bufs: [DeviceSlice; 4] = [payloads[0]
                            .as_sum()
                            .expect("Sum 负载")
                            .0; 4];
                        let mut count = 0usize;
                        for (rank, payload) in payloads.iter().enumerate() {
                            let (buf, c) = payload.as_sum().ok_or_else(|| {
                                Error::spec(format!(
                                    "drive_reduction: rank {rank} reduction {reduction} 负载类别与 rank 0 不一致"
                                ))
                                .with_rank(rank)
                            })?;
                            bufs[rank] = buf;
                            count = c;
                        }
                        group.sum_sessions(
                            sessions,
                            &bufs,
                            count,
                            OnecatDtype::ONECAT_DTYPE_FP16,
                        )?;
                    }
                    CollectivePayload::ReduceScatter { .. } => {
                        let mut segs = [[DeviceSlice::from_raw(
                            std::ptr::null(),
                            0,
                            std::ptr::null_mut(),
                        ); 4]; 4];
                        let mut scratch: [DeviceSlice; 4] = [segs[0][0]; 4];
                        let mut seg_bytes = 0usize;
                        for (rank, payload) in payloads.iter().enumerate() {
                            match payload {
                                CollectivePayload::ReduceScatter {
                                    local_segs,
                                    scratch: sc,
                                    seg_bytes: bytes,
                                } => {
                                    segs[rank] = *local_segs;
                                    scratch[rank] = *sc;
                                    seg_bytes = *bytes;
                                }
                                _ => {
                                    return Err(Error::spec(format!(
                                        "drive_reduction: rank {rank} reduction {reduction} 非 ReduceScatter 负载"
                                    ))
                                    .with_rank(rank));
                                }
                            }
                        }
                        group.reduce_scatter_ring(sessions, &segs, &scratch, seg_bytes)?;
                    }
                    CollectivePayload::AllGather { .. } => {
                        let empty = DeviceSlice::from_raw(
                            std::ptr::null(),
                            0,
                            std::ptr::null_mut(),
                        );
                        let mut send: [DeviceSlice; 4] = [empty; 4];
                        let mut recv: [DeviceSlice; 4] = [empty; 4];
                        let mut send_count = 0usize;
                        for (rank, payload) in payloads.iter().enumerate() {
                            match payload {
                                CollectivePayload::AllGather {
                                    send: s,
                                    recv: r,
                                    send_count: c,
                                } => {
                                    send[rank] = *s;
                                    recv[rank] = *r;
                                    send_count = *c;
                                }
                                _ => {
                                    return Err(Error::spec(format!(
                                        "drive_reduction: rank {rank} reduction {reduction} 非 AllGather 负载"
                                    ))
                                    .with_rank(rank));
                                }
                            }
                        }
                        group.all_gather_rows(
                            sessions,
                            &send,
                            &recv,
                            send_count,
                            OnecatDtype::ONECAT_DTYPE_FP16,
                        )?;
                    }
                    CollectivePayload::RingExchange { .. } => {
                        let empty = DeviceSlice::from_raw(
                            std::ptr::null(),
                            0,
                            std::ptr::null_mut(),
                        );
                        let mut m = [[empty; 4]; 4];
                        let mut l = [[empty; 4]; 4];
                        let mut o = [[empty; 4]; 4];
                        let mut m_bytes = 0usize;
                        let mut l_bytes = 0usize;
                        let mut o_bytes = 0usize;
                        for (rank, payload) in payloads.iter().enumerate() {
                            match payload {
                                CollectivePayload::RingExchange {
                                    m: mm,
                                    l: ll,
                                    o: oo,
                                    m_bytes: mb,
                                    l_bytes: lb,
                                    o_bytes: ob,
                                } => {
                                    m[rank] = *mm;
                                    l[rank] = *ll;
                                    o[rank] = *oo;
                                    m_bytes = *mb;
                                    l_bytes = *lb;
                                    o_bytes = *ob;
                                }
                                _ => {
                                    return Err(Error::spec(format!(
                                        "drive_reduction: rank {rank} reduction {reduction} 非 RingExchange 负载"
                                    ))
                                    .with_rank(rank));
                                }
                            }
                        }
                        group.ring_kv_exchange(
                            sessions, &m, &l, &o, m_bytes, l_bytes, o_bytes,
                        )?;
                    }
                }
                // 归约后：让 compute 流等待归约结果（后续 compute 读归约值）。
                for rank in 0..WORLD_SIZE {
                    let comm = unsafe { c::onecat_session_comm_stream(sessions[rank]) };
                    let compute = unsafe { c::onecat_session_compute_stream(sessions[rank]) };
                    let status = unsafe { c::onecat_session_bind_thread(sessions[rank]) };
                    if !status.is_ok() { return Err(crate::runtime::ffi::status_error(status, "绑定归约设备").with_rank(rank)); }
                    let fence = pools[rank].fence(m2c[rank]);
                    if let Err(err) = fence.record(comm) {
                        return Err(err.with_rank(rank));
                    }
                    if let Err(err) = fence.wait(compute) {
                        return Err(err.with_rank(rank));
                    }
                }
                Ok(())
            })
        }
    };
    // 归还（成功与失败路径都归还；归还失败不覆盖原始错误）。
    for rank in 0..WORLD_SIZE {
        for id in [c2m[rank], m2c[rank]].into_iter().flatten() {
            let _ = pools[rank].free(id);
        }
    }
    drive_result
}

/// 向所有 worker 发 Shutdown 并依序 join；join 失败补记 abort（线程异常
/// 退出时可能未及上报）。命令发送器留在 Engine 内（随 Engine 释放），
/// worker 收到 Shutdown 即退出，无需关闭通道。
#[cfg(feature = "sm70")]
/// Engine 构造前的拆除（new 阶段，操作 `Vec<WorkerSlot>`）。
#[cfg(feature = "sm70")]
fn new_teardown(
    workers: &mut Vec<WorkerSlot>,
    rendezvous: &CommRendezvous,
    abort: &Arc<AbortFlag>,
    err: Error,
) -> Error {
    let failed = err.rank().unwrap_or(0);
    rendezvous.abort(failed);
    abort.mark_failed(failed);
    for slot in workers.iter() {
        let _ = slot.cmd.send(WorkerCmd::Shutdown);
    }
    for (rank, slot) in workers.iter_mut().enumerate() {
        if let Some(handle) = slot.handle.take() {
            if handle.join().is_err() {
                abort.mark_failed(rank);
            }
        }
    }
    err
}

/// 阶段计时（tp4 `PhaseTiming`（7 项 f32 µs）→ metrics `PhaseUs`（f64 µs））。
///
/// `load` 置 0：build 阶段装载耗时已并入报告权重摘要文本（`build_report`）；
/// `sampling` 置 0：由 driver 在 `sample` 中按主机时钟另行累加。
#[cfg(feature = "sm70")]
fn to_phase_us(timing: &PhaseTiming) -> PhaseUs {
    PhaseUs {
        load: 0.0,
        refiner: timing.refiner_us as f64,
        qkv: timing.qkv_us as f64,
        sdpa: timing.sdpa_us as f64,
        out_proj: timing.out_proj_us as f64,
        comm_attn: timing.comm_attn_us as f64,
        ffn: timing.ffn_us as f64,
        comm_ffn: timing.comm_ffn_us as f64,
        sampling: 0.0,
    }
}

#[cfg(feature = "sm70")]
impl Engine {
    /// 建四个**常驻**工作线程 + 每 rank 事件池，并立即启动请求 #1（建组 +
    /// Build + refiner 归约）。`Engine::new` 为默认选项入口
    /// LocalP2p + 事件池 2）。
    ///
    /// 冻结接口（main.rs）：`Engine::new(index, plan, context, video,
    /// video_shape, audio, audio_shape, shift_video, shift_audio)` →
    /// `engine.sample(steps)`。每个 worker 自行打开权重文件并上传本 rank
    /// 设备权重（冻结接口 C）；输入所有 rank 共用同一份（模型契约）；
    /// refiner 的 SUM 走 rendezvous（reduction id 0..2×refiner_layers，
    /// driver 依次驱动）。
    ///
    /// 所有权：成功时 Engine 持有四个常驻 worker、会话、事件池、TP4 计划
    /// 与请求 #1 的锁步状态。错误条件：同 `with_options`；失败时拆除全部
    /// 已建资源（含 worker）并返回带 rank 上下文的错误。
    pub fn new(
        index: &Index,
        plan: &ShardPlan,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
    ) -> Result<Self> {
        Self::with_options(
            index,
            plan,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            shift_video,
            shift_audio,
            &EngineOptions::default(),
        )
    }

    /// 带选项建引擎：常驻资源（worker/会话/事件池）一次
    /// 建立，随后启动请求 #1（见 `start_request`）。
    ///
    /// 错误条件：`options` 校验失败（Spec）；输入校验失败（Spec/Shape）；
    /// worker 线程创建失败；会话创建失败；事件池创建失败；组建失败（按
    /// `options.comm_backend`）；Build 命令下发失败；refiner 归约失败（任
    /// rank）；BuildDone 不一致。失败时拆除全部已建资源（含 worker）并
    /// 返回带 rank 上下文的错误。
    pub fn with_options(
        index: &Index,
        plan: &ShardPlan,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
        options: &EngineOptions,
    ) -> Result<Self> {
        Self::with_mount(
            index,
            plan,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            shift_video,
            shift_audio,
            options,
            None,
            None,
        )
    }

    pub(crate) fn with_mount(
        index: &Index,
        plan: &ShardPlan,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
        options: &EngineOptions,
        mount: Option<Arc<crate::lora::gpu::Mount>>,
        prefix: Option<Arc<crate::dit::tp4::Prefix>>,
    ) -> Result<Self> {
        options.validate()?;
        validate_inputs(
            plan,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            shift_video,
            shift_audio,
        )?;
        // 建组前的临时会合/旗标（仅 new 阶段错误路径拆除用；请求级
        // rendezvous/abort 在 start_request 内新建）。
        let setup_rdv = Arc::new(CommRendezvous::new());
        let setup_abort = Arc::new(AbortFlag::new());

        // 1) 派生四个常驻 worker 线程（各线程建自己的会话）。
        let (reply_tx, replies) = mpsc::channel::<WorkerMsg>();
        let mut workers: Vec<WorkerSlot> = Vec::with_capacity(WORLD_SIZE);
        for rank in 0..WORLD_SIZE {
            let (cmd_tx, cmd_rx) = mpsc::channel();
            let reply = reply_tx.clone();
            let handle = thread::Builder::new()
                .name(format!("h3rt-rank-{rank}"))
                .spawn(move || worker_main(rank, cmd_rx, reply))
                .map_err(|err| {
                    Error::other(format!("rank {rank} 工作线程创建失败: {err}")).with_rank(rank)
                })?;
            workers.push(WorkerSlot {
                cmd: cmd_tx,
                handle: Some(handle),
            });
        }
        drop(reply_tx);

        // 2) 收齐四个会话句柄（session 建在 worker 线程，组建在 driver
        //    线程）。
        let mut session_slots: [Option<SendSession>; 4] = [None, None, None, None];
        for _ in 0..WORLD_SIZE {
            let msg = replies.recv().map_err(|err| {
                new_teardown(
                    &mut workers,
                    &setup_rdv,
                    &setup_abort,
                    Error::other(format!("worker 回复通道关闭: {err}")),
                )
            })?;
            match msg {
                WorkerMsg::Session(rank, Ok(session))
                    if rank < WORLD_SIZE && session_slots[rank].is_none() =>
                {
                    session_slots[rank] = Some(session);
                }
                WorkerMsg::Session(_, Err(err)) => {
                    return Err(new_teardown(&mut workers, &setup_rdv, &setup_abort, err));
                }
                WorkerMsg::Failed(_, err) => {
                    return Err(new_teardown(&mut workers, &setup_rdv, &setup_abort, err));
                }
                other => {
                    return Err(new_teardown(
                        &mut workers,
                        &setup_rdv,
                        &setup_abort,
                        Error::other(format!(
                            "rank {} 期望 Session 消息，实际收到其他消息",
                            other.rank()
                        )),
                    ));
                }
            }
        }
        let mut sessions = [OnecatSession::default(); 4];
        for i in 0..WORLD_SIZE {
            sessions[i] = session_slots[i].take().expect("已收齐 4 条 Session 消息").0;
        }

        // 3) 每 rank 事件池（常驻，跨请求复用）。
        let mut pool_slots: [Option<FencePool>; 4] = [None, None, None, None];
        for rank in 0..WORLD_SIZE {
            pool_slots[rank] = Some(
                FencePool::new(sessions[rank], options.event_pool_size)
                    .map_err(|err| new_teardown(&mut workers, &setup_rdv, &setup_abort, err))?,
            );
        }
        let fence_pools: [FencePool; 4] =
            std::array::from_fn(|i| pool_slots[i].take().expect("已建好 4 份事件池"));

        let mut engine = Self {
            mount,
            prefix,
            workers: workers.try_into().expect("固定 4 个 worker"),
            replies,
            sessions,
            fence_pools,
            options: *options,
            plan: plan.clone(),
            index_path: index.path().to_string_lossy().into_owned(),
            layers: plan.spec.layers,
            per_rank_keys: plan.shards.len(),
            per_rank_bytes: plan.per_rank_weight_bytes,
            per_rank_main_bytes: plan.per_rank_main_bytes,
            live: None,
        };

        // 4) 启动请求 #1（建组 + Build + refiner + BuildDone）；失败则拆
        //    请求并退出 worker（new 尚未返回，整个引擎拆除）。
        if let Err(err) = engine.start_request(
            false,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            shift_video,
            shift_audio,
        ) {
            return Err(err);
        }
        Ok(engine)
    }

    /// 启动一个请求：新建 rendezvous/abort/取消旗标 + 按
    /// `options.comm_backend` 建组+ 下发 Build
    /// `Tp4Options`，worker 调 `build_with_options`）+ 驱动 refiner 归约 +
    /// 收齐 BuildDone → `live` 置 Active。
    ///
    /// 生命周期：Idle → Building → Active（`RequestLifecycle`）。失败时拆
    /// 本请求（abort 全组 + drain 过期回复 + drop 组）并返回带 rank
    /// 上下文的错误；常驻资源（worker/会话/事件池）保留。
    fn start_request(
        &mut self,
        reuse_weights: bool,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
    ) -> Result<()> {
        validate_inputs(
            &self.plan,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            shift_video,
            shift_audio,
        )?;
        let rendezvous = Arc::new(CommRendezvous::new());
        let cancel = Arc::new(AtomicBool::new(false));
        let mut lifecycle = RequestLifecycle::new();
        lifecycle.start_build()?;

        let group = Group::create_backend(self.options.comm_backend, &self.sessions);
        let group = match group {
            Ok(group) => group,
            Err(err) => {
                rendezvous.abort(err.rank().unwrap_or(0));
                let _ = lifecycle.fail();
                return Err(err);
            }
        };
        let abort = group.abort_flag_arc();

        let tp4_options = Tp4Options {
            reduction: self.options.reduction,
            latent: self.options.latent,
            graphs: self.options.graphs,
            ring_kv: self.options.ring_kv,
        };
        let context = Arc::new(context.to_vec());
        let video = Arc::new(video.to_vec());
        let audio = Arc::new(audio.to_vec());
        let outcome = (|| -> Result<(f64, usize)> {
            let pack = if reuse_weights {
                None
            } else {
                crate::weights::stream_pack::Key::new(
                    "dit",
                    &format!(
                        "{:?}:{:?}",
                        crate::weights::prepack::shard_plan_fingerprint(&self.plan),
                        self.mount.as_ref().map(|m| &m.meta.entry)
                    ),
                    Path::new(&self.index_path),
                    self.mount
                        .as_ref()
                        .map(|m| (m.meta.path.as_path(), m.strength.to_bits())),
                )?
            };
            // Build 命令（输入所有 rank 共用同一份 Arc）。
            for rank in 0..WORLD_SIZE {
                let cmd = WorkerCmd::Build {
                    reuse_weights,
                    pack: pack.clone(),
                    mount: self.mount.clone(),
                    prefix: self.prefix.clone(),
                    path: self.index_path.clone(),
                    plan: self.plan.clone(),
                    context: context.clone(),
                    video: video.clone(),
                    audio: audio.clone(),
                    video_shape,
                    audio_shape,
                    shift_video,
                    shift_audio,
                    options: tp4_options,
                    abort: abort.clone(),
                    rendezvous: rendezvous.clone(),
                };
                if self.workers[rank].cmd.send(cmd).is_err() {
                    return Err(Error::other(format!(
                        "rank {rank} Build 命令下发失败（worker 已离开）"
                    ))
                    .with_rank(rank));
                }
            }
            // 驱动 refiner 归约（worker 的 wait 发生在 build 内；id
            // 0..2×refiner_layers）。
            let refiner_reductions = 2 * self.plan.spec.refiner_layers as u64;
            for reduction in 0..refiner_reductions {
                self.drive_request_reduction(&rendezvous, &group, reduction)?;
            }
            // 收齐四条 BuildDone（rank 序）。
            let mut load_us = 0.0f64;
            let mut tokens: Option<usize> = None;
            for (rank, msg) in self.recv_round()?.into_iter().enumerate() {
                match msg {
                    WorkerMsg::BuildDone(rank_at, Ok((us, tok))) if rank_at == rank => {
                        load_us = load_us.max(us);
                        match tokens {
                            None => tokens = Some(tok),
                            Some(existing) if existing == tok => {}
                            Some(existing) => {
                                return Err(Error::other(format!(
                                    "rank {} token 数 {tok} 与 rank 0 的 {existing} 不一致",
                                    rank_at
                                ))
                                .with_rank(rank_at));
                            }
                        }
                    }
                    WorkerMsg::BuildDone(_, Err(err)) => return Err(err),
                    WorkerMsg::Failed(_, err) => return Err(err),
                    other => {
                        return Err(Error::other(format!(
                            "rank {} 期望 BuildDone 消息，实际收到其他消息",
                            other.rank()
                        )));
                    }
                }
            }
            Ok((load_us, tokens.expect("已收齐 4 条 BuildDone 消息")))
        })();
        match outcome {
            Ok((load_us, tokens)) => {
                lifecycle.finish_build()?;
                let gpu_resident = self.options.latent == LatentMode::GpuResident;
                self.live = Some(RequestLive {
                    rendezvous,
                    abort,
                    group,
                    cancel,
                    // HostPack：每 rank 主机 latent 副本（Euler 用）；
                    // GpuResident：latent 常驻设备，主机副本为空 vec。
                    latents: std::array::from_fn(|_| {
                        if gpu_resident {
                            (Vec::new(), Vec::new())
                        } else {
                            (video.to_vec(), audio.to_vec())
                        }
                    }),
                    video_shape,
                    audio_shape,
                    shift_video,
                    shift_audio,
                    tokens,
                    load_us,
                    next_reduction: 2 * self.plan.spec.refiner_layers as u64,
                    lifecycle,
                });
                Ok(())
            }
            Err(err) => {
                // 拆本请求：abort 全组（唤醒 worker 的 in-flight wait）→
                // drain 过期回复 → group 随作用域结束而 drop。
                let failed = err.rank().unwrap_or(0);
                rendezvous.abort(failed);
                abort.mark_failed(failed);
                let _ = lifecycle.fail();
                self.drain_until_quiet(32, Duration::from_millis(500));
                Err(err)
            }
        }
    }

    /// 驱动在途请求的一个 reduction（组/会合取自 live，事件池取自常驻
    /// 池）。
    fn drive_request_reduction(
        &mut self,
        rendezvous: &CommRendezvous,
        group: &Group,
        reduction: u64,
    ) -> Result<()> {
        drive_reduction(
            rendezvous,
            group,
            &mut self.fence_pools,
            &self.sessions,
            reduction,
        )
    }

    /// steps 步 Euler 采样（对当前 Active 请求；steps ≥ 1；终点 σ=0 不再
    /// 调模型；每步两分支速度来自同一次前向；更新前不覆盖另一分支仍需
    /// 读取的数据）。只有 rank 0 写结果。
    ///
    /// 驱动检查点（Step 下发/归约驱动/最终读回前）轮询取消旗标
    ///（`Engine::cancel`）；命中即拆本请求（lifecycle → Cancelled）并
    /// 返回错误，常驻资源保留。：`LatentMode::GpuResident` 时 Euler
    /// 由设备端完成（`WorkerCmd::EulerDevice`，vel 不读回、latent 不写
    /// 回），HostPack 走现有 driver 主机路径。：Chunked 模式每步驱动
    /// `2×layers×chunk_count(tokens)` 次归约（tp4 worker 按
    /// `chunked_id` 同序到齐）。
    ///
    /// 返回：(rank 0 最终 latent，本次运行报告 `metrics::RunReport`)；
    /// 成功后请求 lifecycle → Idle（`live` 保留，供报告与下次
    /// `sample_request` 拆除）。
    /// 失败：报首个失败 rank（带 rank 上下文），拆本请求（abort 全组 +
    /// drain + drop 组），常驻资源保留。
    ///
    /// 计时口径：`wall_ms` 为 driver 主机时钟
    /// 全部回传完成，已含等待所有流）；`phases` 为四 rank
    /// `tp4.last_step_phases()` 逐元素 max，其中 `sampling` 为 driver 主
    /// 机侧 Euler + 写回耗时（GpuResident 为 EulerDevice 下发 + 等待）。
    pub fn sample(&mut self, steps: usize) -> Result<(SampleOutput, RunReport)> {
        let (shift_video, shift_audio, tokens) = {
            let live = self.live_active()?;
            (live.shift_video, live.shift_audio, live.tokens)
        };
        let plan = StepPlan::new(steps, shift_video, shift_audio)?;
        let (sigma_video, sigma_audio) = plan.sigmas();
        let per_step = self.reductions_per_step(tokens);
        let gpu_resident = self.options.latent == LatentMode::GpuResident;
        let mut per_step_metrics: Vec<StepMetrics> = Vec::with_capacity(steps);

        for i in 0..steps {
            if self.cancelled() {
                return Err(
                    self.teardown_request(Error::other("请求已取消（Engine::cancel）"), true)
                );
            }
            let t0 = Instant::now();
            // 下发 Step（sigma 取视频分支；音频分支 σ 由 tp4 内部按 shift
            // 处理，Euler 更新由 driver 用两条 σ 序列完成）。
            for rank in 0..WORLD_SIZE {
                if self.workers[rank]
                    .cmd
                    .send(WorkerCmd::Step {
                        sigma: sigma_video[i],
                        profile: true,
                    })
                    .is_err()
                {
                    return Err(self.teardown_request(
                        Error::other(format!("rank {rank} Step 命令下发失败（worker 已离开）")),
                        false,
                    ));
                }
            }
            // 驱动本步全部归约
            // 段序与 tp4 worker 的到齐序一致）。
            let base = {
                let live = self.live_active()?;
                live.next_reduction
            };
            for reduction in base..base + per_step {
                if self.cancelled() {
                    return Err(
                        self.teardown_request(Error::other("请求已取消（Engine::cancel）"), true)
                    );
                }
                if let Err(err) = self.drive_current(reduction) {
                    return Err(self.teardown_request(err, false));
                }
            }
            {
                let live = self.live_active()?;
                live.next_reduction = base + per_step;
            }

            // 收齐四 rank 的速度（f32 latent 布局）与本步阶段计时
            //（GpuResident 模式为空 vec，driver 不做主机侧 Euler）。
            let mut vel_video: Vec<Vec<f32>> = Vec::with_capacity(WORLD_SIZE);
            let mut vel_audio: Vec<Vec<f32>> = Vec::with_capacity(WORLD_SIZE);
            let mut timings: Vec<PhaseTiming> = Vec::with_capacity(WORLD_SIZE);
            for (rank, msg) in self
                .recv_round()
                .map_err(|err| self.teardown_request(err, false))?
                .into_iter()
                .enumerate()
            {
                match msg {
                    WorkerMsg::StepDone(rank_at, Ok((vv, va, phases))) if rank_at == rank => {
                        vel_video.push(vv);
                        vel_audio.push(va);
                        timings.push(phases);
                    }
                    WorkerMsg::StepDone(_, Err(err)) => {
                        return Err(self.teardown_request(err, false));
                    }
                    WorkerMsg::Failed(_, err) => return Err(self.teardown_request(err, false)),
                    other => {
                        return Err(self.teardown_request(
                            Error::other(format!(
                                "rank {} 期望 StepDone 消息，实际收到其他消息",
                                other.rank()
                            )),
                            false,
                        ));
                    }
                }
            }

            // Euler 更新：HostPack = driver 主机侧 euler_step_dual +
            // WriteLatent；GpuResident = 设备端内核（EulerDevice）。
            let t_mid = Instant::now();
            if gpu_resident {
                for rank in 0..WORLD_SIZE {
                    if self.workers[rank]
                        .cmd
                        .send(WorkerCmd::EulerDevice {
                            sigma_video: sigma_video[i],
                            sigma_next_video: sigma_video[i + 1],
                            sigma_audio: sigma_audio[i],
                            sigma_next_audio: sigma_audio[i + 1],
                        })
                        .is_err()
                    {
                        return Err(self.teardown_request(
                            Error::other(format!(
                                "rank {rank} EulerDevice 命令下发失败（worker 已离开）"
                            )),
                            false,
                        ));
                    }
                }
            } else {
                // driver 主机侧 Euler：每 rank 独立更新自己那份（两分支
                // 速度来自同一次前向，各走各的 σ 序列；先算新值再写回，
                // 不跨分支覆盖）。
                let live = self.live_active()?;
                for rank in 0..WORLD_SIZE {
                    if let Err(err) = euler_step_dual(
                        &mut live.latents[rank].0,
                        &mut live.latents[rank].1,
                        &vel_video[rank],
                        &vel_audio[rank],
                        sigma_video[i],
                        sigma_video[i + 1],
                        sigma_audio[i],
                        sigma_audio[i + 1],
                    ) {
                        return Err(self.teardown_request(err.with_rank(rank), false));
                    }
                }
                for rank in 0..WORLD_SIZE {
                    let (video, audio) = {
                        let live = self.live_active()?;
                        (live.latents[rank].0.clone(), live.latents[rank].1.clone())
                    };
                    if self.workers[rank]
                        .cmd
                        .send(WorkerCmd::WriteLatent { video, audio })
                        .is_err()
                    {
                        return Err(self.teardown_request(
                            Error::other(format!(
                                "rank {rank} WriteLatent 命令下发失败（worker 已离开）"
                            )),
                            false,
                        ));
                    }
                }
            }
            for (rank, msg) in self
                .recv_round()
                .map_err(|err| self.teardown_request(err, false))?
                .into_iter()
                .enumerate()
            {
                match msg {
                    WorkerMsg::WriteDone(rank_at, Ok(())) if rank_at == rank => {}
                    WorkerMsg::WriteDone(_, Err(err)) => {
                        return Err(self.teardown_request(err, false));
                    }
                    WorkerMsg::Failed(_, err) => return Err(self.teardown_request(err, false)),
                    other => {
                        return Err(self.teardown_request(
                            Error::other(format!(
                                "rank {} 期望 WriteDone 消息，实际收到其他消息",
                                other.rank()
                            )),
                            false,
                        ));
                    }
                }
            }

            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let sampling_us = t_mid.elapsed().as_secs_f64() * 1e6;
            let mut phases = to_phase_us(&timings[0]);
            for rank in 1..WORLD_SIZE {
                phases = phases.max(&to_phase_us(&timings[rank]));
            }
            phases.sampling += sampling_us;
            per_step_metrics.push(StepMetrics {
                step: i,
                wall_ms,
                phases,
            });
        }

        // rank 0 读回最终 latent（两模式 latent 都在设备上；HostPack 的
        // 主机副本只供主机侧 Euler）。
        if self.cancelled() {
            return Err(self.teardown_request(Error::other("请求已取消（Engine::cancel）"), true));
        }
        if self.workers[0].cmd.send(WorkerCmd::ReadLatent).is_err() {
            return Err(self.teardown_request(
                Error::other("rank 0 ReadLatent 命令下发失败（worker 已离开）"),
                false,
            ));
        }
        let msg = self
            .recv_msg()
            .map_err(|err| self.teardown_request(err, false))?;
        let (video, audio) = match msg {
            WorkerMsg::Latent(0, Ok((video, audio))) => (video, audio),
            WorkerMsg::Latent(_, Err(err)) => return Err(self.teardown_request(err, false)),
            WorkerMsg::Failed(_, err) => return Err(self.teardown_request(err, false)),
            other => {
                return Err(self.teardown_request(
                    Error::other(format!(
                        "rank 0 期望 Latent 消息，实际收到其他消息（rank {}）",
                        other.rank()
                    )),
                    false,
                ));
            }
        };

        let report = self.build_report(steps, &per_step_metrics);

        // 请求完成（lifecycle → Idle；live 保留至下次 sample_request/Drop）。
        let live = self.live_active()?;
        live.lifecycle.complete()?;
        Ok((SampleOutput { video, audio }, report))
    }

    // =========================================================================
    // 每步驱动 API
    // =========================================================================

    /// 一次采样步
    /// 上传本步输入 latent（四卡 `WriteLatent`）→ 下发 `Step{sigma_video}`
    /// → 锁步驱动本步全部 SUM → 收齐四卡速度并校验位同 → 返回速度
    ///（视频 [C,F,H,W]、音频 [C,2,S]，已取负，语义同 `read_velocity_*`）。
    ///
    /// 与 [`sample`](Self::sample) 的契约差别：主机侧 Euler 与 latent 更新
    /// 由调用方（执行器）完成，引擎不更新设备 latent；下一次 `step_once`
    /// 由调用方用新 latent 覆盖（`WriteLatent`）。音频分支 σ 由 tp4 内部
    /// 按 `shift_audio` 从视频 σ 换算（与 `sample` 一致）。
    ///
    /// 形状/单位：latent 为 f32 行主序（同 build）；sigma 为有限视频分支 σ。
    /// 所有权：只读借用输入；返回自有速度。
    /// 错误条件：无在途请求/非 Active（Other）；GpuResident 模式
    ///（Spec——其 Euler 在设备端，与调用方主机 Euler 契约冲突）；sigma
    /// 非有限（Spec）；latent 形状不符（Shape）；命令下发/归约/worker
    /// 失败（带 rank 上下文；失败时拆本请求，见 `teardown_request`）。
    pub fn step_once(
        &mut self,
        video: &[f32],
        audio: &[f32],
        sigma_video: f32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if !sigma_video.is_finite() {
            return Err(self.teardown_request(
                Error::spec(format!("step_once: sigma {} 非有限", sigma_video)),
                false,
            ));
        }
        if self.options.latent != LatentMode::HostPack {
            return Err(self.teardown_request(
                Error::spec(
                    "step_once 仅支持 HostPack 模式（GpuResident 的设备端 Euler 与调用方主机 Euler 契约冲突）",
                ),
                false,
            ));
        }
        let live = self.live_active()?;
        let video_expect = live.video_shape.iter().product::<usize>();
        let audio_expect = live.audio_shape.iter().product::<usize>();
        let video_shape = live.video_shape;
        let audio_shape = live.audio_shape;
        if video.len() != video_expect {
            return Err(self.teardown_request(
                Error::shape(format!(
                    "step_once: 视频 latent {} 元素 ≠ 计划形状 {:?} 的 {} 元素",
                    video.len(),
                    video_shape,
                    video_expect
                )),
                false,
            ));
        }
        if audio.len() != audio_expect {
            return Err(self.teardown_request(
                Error::shape(format!(
                    "step_once: 音频 latent {} 元素 ≠ 计划形状 {:?} 的 {} 元素",
                    audio.len(),
                    audio_shape,
                    audio_expect
                )),
                false,
            ));
        }

        // 1) 上传本步输入 latent（四卡同一份；模型契约「输入所有 rank 共用同一份」）。
        for rank in 0..WORLD_SIZE {
            if self.workers[rank]
                .cmd
                .send(WorkerCmd::WriteLatent {
                    video: video.to_vec(),
                    audio: audio.to_vec(),
                })
                .is_err()
            {
                return Err(self.teardown_request(
                    Error::other(format!(
                        "rank {rank} WriteLatent 命令下发失败（worker 已离开）"
                    )),
                    false,
                ));
            }
        }
        for (rank, msg) in self
            .recv_round()
            .map_err(|err| self.teardown_request(err, false))?
            .into_iter()
            .enumerate()
        {
            match msg {
                WorkerMsg::WriteDone(rank_at, Ok(())) if rank_at == rank => {}
                WorkerMsg::WriteDone(_, Err(err)) => return Err(self.teardown_request(err, false)),
                WorkerMsg::Failed(_, err) => return Err(self.teardown_request(err, false)),
                other => {
                    return Err(self.teardown_request(
                        Error::other(format!(
                            "rank {rank} 期望 WriteDone 消息，实际收到其他消息（rank {}）",
                            other.rank()
                        )),
                        false,
                    ));
                }
            }
        }

        // 2) 下发前向（sigma = 视频分支；音频分支由 tp4 按 shift 换算）。
        for rank in 0..WORLD_SIZE {
            if self.cancelled() {
                return Err(
                    self.teardown_request(Error::other("请求已取消（Engine::cancel）"), true)
                );
            }
            if self.workers[rank]
                .cmd
                .send(WorkerCmd::Step {
                    sigma: sigma_video,
                    profile: false,
                })
                .is_err()
            {
                return Err(self.teardown_request(
                    Error::other(format!("rank {rank} Step 命令下发失败（worker 已离开）")),
                    false,
                ));
            }
        }

        // 3) 锁步驱动本步全部归约（id 单调；与 sample 的 per_step 口径一致）。
        let tokens = self.live_active()?.tokens;
        let per_step = self.reductions_per_step(tokens);
        let base = self.live_active()?.next_reduction;
        for reduction in base..base + per_step {
            if self.cancelled() {
                return Err(
                    self.teardown_request(Error::other("请求已取消（Engine::cancel）"), true)
                );
            }
            if let Err(err) = self.drive_current(reduction) {
                return Err(self.teardown_request(err, false));
            }
        }
        let live = self.live_active()?;
        live.next_reduction = base + per_step;

        // 4) 收齐四卡速度。
        let mut vel_video: Vec<Vec<f32>> = Vec::with_capacity(WORLD_SIZE);
        let mut vel_audio: Vec<Vec<f32>> = Vec::with_capacity(WORLD_SIZE);
        for (rank, msg) in self
            .recv_round()
            .map_err(|err| self.teardown_request(err, false))?
            .into_iter()
            .enumerate()
        {
            match msg {
                WorkerMsg::StepDone(rank_at, Ok((vv, va, _))) if rank_at == rank => {
                    vel_video.push(vv);
                    vel_audio.push(va);
                }
                WorkerMsg::StepDone(_, Err(err)) => return Err(self.teardown_request(err, false)),
                WorkerMsg::Failed(_, err) => return Err(self.teardown_request(err, false)),
                other => {
                    return Err(self.teardown_request(
                        Error::other(format!(
                            "rank {rank} 期望 StepDone 消息，实际收到其他消息（rank {}）",
                            other.rank()
                        )),
                        false,
                    ));
                }
            }
        }

        for rank in 0..WORLD_SIZE {
            for (name, values) in [("video", &vel_video[rank]), ("audio", &vel_audio[rank])] {
                if let Some(i) = values.iter().position(|v| !v.is_finite()) {
                    return Err(self.teardown_request(
                        Error::tensor(
                            name,
                            format!("rank {rank} 速度第 {i} 项非有限：{}", values[i]),
                        ),
                        false,
                    ));
                }
            }
        }
        // 5) 校验 TP4 不变量：整段归约后各卡速度位同（否则残差已分歧，
        //    后续 Euler 会放大差异；严格拒绝而非平均）。
        for rank in 1..WORLD_SIZE {
            if vel_video[rank] != vel_video[0] || vel_audio[rank] != vel_audio[0] {
                return Err(self.teardown_request(
                    Error::other(format!(
                        "rank {rank} 速度与 rank 0 不一致（TP4 全归约不变量被破坏；\
                         检查归约计划与通信后端）"
                    )),
                    false,
                ));
            }
        }
        let (vel_video, vel_audio) = (vel_video.swap_remove(0), vel_audio.swap_remove(0));
        Ok((vel_video, vel_audio))
    }

    /// 读回 refiner 文本态。
    ///
    /// 请求 Active 且 build 完成后可用；不改变请求状态
    /// 循环前调用一次）。
    ///
    /// 错误条件：无在途请求/非 Active（Other）；rank 0 读回失败
    ///（带 rank 上下文；失败时拆本请求）。
    pub fn refiner_output(&mut self) -> Result<Vec<f32>> {
        self.live_active()?;
        if self.workers[0].cmd.send(WorkerCmd::ReadRefiner).is_err() {
            return Err(self.teardown_request(
                Error::other("rank 0 ReadRefiner 命令下发失败（worker 已离开）"),
                false,
            ));
        }
        let msg = self
            .recv_msg()
            .map_err(|err| self.teardown_request(err, false))?;
        match msg {
            WorkerMsg::Refiner(0, Ok(values)) => Ok(values),
            WorkerMsg::Refiner(_, Err(err)) => return Err(self.teardown_request(err, false)),
            WorkerMsg::Failed(_, err) => return Err(self.teardown_request(err, false)),
            other => {
                return Err(self.teardown_request(
                    Error::other(format!(
                        "rank 0 期望 Refiner 消息，实际收到其他消息（rank {}）",
                        other.rank()
                    )),
                    false,
                ));
            }
        }
    }

    /// 标记在途请求完成
    /// 最终 latent 在调用方主机侧）。
    ///
    /// 错误条件：无在途请求/非 Active（Other）。完成后 `live` 保留至
    /// `sample_request`（拆旧建新）或 `Drop`（尽力拆除）。
    pub fn complete_request(&mut self) -> Result<()> {
        let live = self.live_active()?;
        live.lifecycle.complete()?;
        Ok(())
    }

    /// 释放一条已完成请求的每请求设备资源：各 rank 仅保留已融合权重
    /// （供下一 Build 复用），热缓冲/arena 与 driver 侧 `live` 释放；
    /// 常驻权重、工作线程、会话与事件池不动。
    ///
    /// 批量复用路径在采样结束后、VAE 解码前调用：VAE 权重与解码工作区
    /// 须落在腾出的显存内，不能叠加在常驻 DiT 权重与请求工作区之上。
    ///
    /// 错误条件：无在途请求 / 请求未完成（Other）。释放后新请求只能经
    /// `reuse_for_request` / `sample_request` / `next_window` 建立。
    pub(crate) fn release_request_workspace(&mut self) -> Result<()> {
        let live = self
            .live
            .as_ref()
            .ok_or_else(|| Error::other("release_request_workspace: 无在途请求（live 为空）"))?;
        if live.lifecycle.state() != RequestState::Idle {
            return Err(Error::other(format!(
                "release_request_workspace: 请求未完成（当前 {:?}；须先 complete_request）",
                live.lifecycle.state()
            )));
        }
        for rank in 0..WORLD_SIZE {
            if self.workers[rank].cmd.send(WorkerCmd::FreeRequest).is_err() {
                return Err(Error::other(format!(
                    "rank {rank} FreeRequest 命令下发失败（worker 已离开）"
                ))
                .with_rank(rank));
            }
        }
        // 收齐四条 FreeDone（rank 序）。
        for (rank, msg) in self.recv_round()?.into_iter().enumerate() {
            match msg {
                WorkerMsg::FreeDone(rank_at, Ok(())) if rank_at == rank => {}
                WorkerMsg::FreeDone(_, Err(err)) => return Err(err),
                WorkerMsg::Failed(_, err) => return Err(err),
                other => {
                    return Err(Error::other(format!(
                        "rank {} 期望 FreeDone 消息，实际收到其他消息",
                        other.rank()
                    )));
                }
            }
        }
        self.live = None;
        Ok(())
    }

    /// 同一次生成的异形子窗。前窗速度全部读回后才可切换，模型与适配器不变。
    pub(crate) fn next_window(
        &mut self,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        sv: f32,
        sa: f32,
    ) -> Result<()> {
        self.complete_request()?;
        self.live.take();
        self.start_request(
            true,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            sv,
            sa,
        )
    }

    /// 在同一底模与 LoRA 上切换到下一条请求：保留四卡设备权重，只重建
    /// 通信组、前缀/refiner/热缓冲并重算新 context 的 refiner。
    ///
    /// 供批量生成在同一进程内复用 DiT 权重；普通单请求仍走
    /// [`Engine::sample_request`] 的完整生命周期。上一请求须已完成、失败
    /// 或取消；若仍 Active 直接拒绝。
    pub(crate) fn reuse_for_request(
        &mut self,
        prefix: Option<Arc<crate::dit::tp4::Prefix>>,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
    ) -> Result<()> {
        if let Some(live) = self.live.as_ref() {
            if live.lifecycle.state() == RequestState::Active {
                return Err(Error::spec(
                    "reuse_for_request: 存在进行中的请求，须先完成（sample）或取消（cancel）后再提交新请求",
                ));
            }
        }
        if self.live.take().is_some() {
            self.drain_until_quiet(8, Duration::from_millis(50));
        }
        self.prefix = prefix;
        self.start_request(
            true,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            shift_video,
            shift_audio,
        )
    }

    /// 提交新请求并采样：拆除上一请求
    /// Cancelled）→ `start_request`（新输入）→ `sample(steps)`。
    ///
    /// 错误条件：上一请求仍 Active（Spec——须先 `sample` 完成或
    /// `cancel` 后由 driver 拆除）；输入/建组/构建/采样失败（同
    /// `start_request` / `sample`）。
    pub fn sample_request(
        &mut self,
        steps: usize,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
    ) -> Result<(SampleOutput, RunReport)> {
        if let Some(live) = self.live.as_ref() {
            if live.lifecycle.state() == RequestState::Active {
                return Err(Error::spec(
                    "sample_request: 存在进行中的请求，须先完成（sample）或取消（cancel）后再提交新请求",
                ));
            }
        }
        // 拆除上一请求（Completed 无残留回复；Failed/Cancelled 失败时已
        // 拆——双保险 drain）。
        if self.live.take().is_some() {
            self.drain_until_quiet(8, Duration::from_millis(50));
        }
        self.start_request(
            false,
            context,
            video,
            video_shape,
            audio,
            audio_shape,
            shift_video,
            shift_audio,
        )?;
        self.sample(steps)
    }

    /// 请求取消：置取消旗标；driver 在下一驱动检查点停止驱动并拆
    /// 本请求（abort 唤醒所有 worker，worker 回到命令循环），常驻
    /// 线程/会话/事件池保留供下一请求。幂等；无在途请求或非 Active
    /// 时为 no-op。
    pub fn cancel(&mut self) {
        if let Some(live) = self.live.as_ref() {
            if live.lifecycle.state() == RequestState::Active {
                live.cancel.store(true, Ordering::SeqCst);
            }
        }
    }

    /// 在途请求必须存在且 Active（返回可变引用）。
    fn live_active(&mut self) -> Result<&mut RequestLive> {
        let live = self.live.as_mut().ok_or_else(|| {
            Error::other("无在途请求（Engine::new 失败或请求已拆除；用 sample_request 提交）")
        })?;
        if live.lifecycle.state() != RequestState::Active {
            return Err(Error::other(format!(
                "请求非 Active（当前 {:?}）；用 sample_request 提交新请求",
                live.lifecycle.state()
            )));
        }
        Ok(live)
    }

    /// 每步驱动归约数：
    /// - WholeSegment 基线：2×layers（attn SUM、ffn SUM）；
    /// - 分段：2×layers×块数；
    /// - RsAg：4×layers（每层 RS(attn)、AG、RS(ffn)、AG）；
    /// - SeqParallel：4×layers + 1（每层 AG/RS/AG/RS + 终层 AG）；
    /// - ring_kv（独立于归约模式）：3×layers（每层 ring 交换 + 2 SUM）。
    fn reductions_per_step(&self, tokens: usize) -> u64 {
        let per_layer_sums = match self.options.reduction {
            ReductionMode::Chunked(plan) => {
                return 2 * self.layers as u64 * plan.chunk_count(tokens) as u64;
            }
            ReductionMode::RsAg => 4 * self.layers as u64,
            ReductionMode::SeqParallel => 4 * self.layers as u64 + 1,
            ReductionMode::WholeSegment => 2 * self.layers as u64,
        };
        if self.options.ring_kv {
            3 * self.layers as u64
        } else {
            per_layer_sums
        }
    }

    /// 取消旗标是否已置位（无在途请求视为未取消）。
    fn cancelled(&self) -> bool {
        self.live
            .as_ref()
            .map(|live| live.cancel.load(Ordering::SeqCst))
            .unwrap_or(false)
    }

    /// 驱动在途请求的一个 reduction（组/会合取自 live，事件池取自常驻
    /// 池，会话为常驻句柄）。
    fn drive_current(&mut self, reduction: u64) -> Result<()> {
        let live = self
            .live
            .as_ref()
            .expect("drive_current 仅在请求 Active 时调用");
        drive_reduction(
            &live.rendezvous,
            &live.group,
            &mut self.fence_pools,
            &self.sessions,
            reduction,
        )
    }

    /// 拆在途请求：abort
    /// 全组（唤醒所有 worker 的 wait）→ 记失败 rank → drain 过期回复
    ///（worker in-flight 命令被唤醒返回后可能留下 Failed 消息）→ drop
    /// 请求（组随 drop 逆序释放端点）。
    ///
    /// 说明：端点销毁与设备侧工作并发（abort 后 worker 的 in-flight
    /// 命令可能仍有未完成流上工作）；1CatRT comm destroy 语义对 pending
    /// 工作的处理留核对。
    fn teardown_request(&mut self, err: Error, cancel: bool) -> Error {
        if let Some(live) = self.live.as_ref() {
            let failed = err.rank().unwrap_or(0);
            live.rendezvous.abort(failed);
            live.abort.mark_failed(failed);
        }
        self.drain_until_quiet(32, Duration::from_millis(500));
        if let Some(mut live) = self.live.take() {
            if cancel {
                let _ = live.lifecycle.cancel();
            } else {
                let _ = live.lifecycle.fail();
            }
            // live（含 group）在此 drop：端点逆序释放。
        }
        err
    }

    /// drain 过期回复：abort 唤醒后 worker 的 in-flight 命令返回可能留下
    /// Failed 消息；收到通道安静（一次 recv 超时无消息，说明 worker 已回
    /// 命令循环）或收满 max_msgs 为止。
    fn drain_until_quiet(&mut self, max_msgs: usize, quiet: Duration) {
        let mut count = 0;
        while count < max_msgs {
            match self.replies.recv_timeout(quiet) {
                Ok(_) => count += 1,
                Err(mpsc::RecvTimeoutError::Timeout) => break,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }

    /// 退出常驻 worker（发 Shutdown 并依序 join；join 失败仅打印——此时
    /// 无请求级 abort 旗标可记，请求级失败已在 teardown_request 记）。
    fn shutdown_all(&mut self) {
        for slot in self.workers.iter() {
            let _ = slot.cmd.send(WorkerCmd::Shutdown);
        }
        for (rank, slot) in self.workers.iter_mut().enumerate() {
            if let Some(handle) = slot.handle.take() {
                if handle.join().is_err() {
                    eprintln!("h3rt: rank {rank} worker join 失败（线程异常退出）");
                }
            }
        }
    }

    /// 四个发送者共享一个通道，收齐后按逻辑 rank 排序，不能假设到达顺序。
    fn recv_round(&mut self) -> Result<[WorkerMsg; WORLD_SIZE]> {
        let mut slots = std::array::from_fn::<_, WORLD_SIZE, _>(|_| None);
        for _ in 0..WORLD_SIZE {
            let msg = self.recv_msg()?;
            if let WorkerMsg::Failed(_, err) = msg {
                return Err(err);
            }
            let rank = msg.rank();
            if rank >= WORLD_SIZE || slots[rank].replace(msg).is_some() {
                return Err(Error::other(format!("一轮回复中 rank {rank} 越界或重复")));
            }
        }
        Ok(slots.map(|m| m.expect("已收齐不同 rank")))
    }

    /// 收一条 worker 回复（通道关闭 = worker 异常）。
    fn recv_msg(&mut self) -> Result<WorkerMsg> {
        self.replies
            .recv()
            .map_err(|err| Error::other(format!("worker 回复通道关闭: {err}")))
    }

    /// 组装运行报告。
    fn build_report(&self, steps: usize, per_step: &[StepMetrics]) -> RunReport {
        // 形状/装载耗时属请求级。
        let live = self
            .live
            .as_ref()
            .expect("build_report 仅在请求 Active 时调用");
        let hardware = "4×Tesla V100 SXM2 16GB（逻辑 rank 0..3，device_id = rank，\
                        由调用方 CUDA_VISIBLE_DEVICES 决定可见集合）；驱动/库版本与\
                        运行水位待在目标机验证";
        let weights_summary = format!(
            "每卡 {} 键 / {} 字节，主干 {} 字节（load 最慢卡 {:.0} µs）",
            self.per_rank_keys, self.per_rank_bytes, self.per_rank_main_bytes, live.load_us
        );
        let shapes = format!(
            "T={}，video=[{},{},{},{}]，audio=[{},{},{}]",
            live.tokens,
            live.video_shape[0],
            live.video_shape[1],
            live.video_shape[2],
            live.video_shape[3],
            live.audio_shape[0],
            live.audio_shape[1],
            live.audio_shape[2]
        );
        let unverified = vec![
            "GPU 实跑（Engine 全链路、每步 2×主干层数 次原地 SUM、四线程锁步）——待在目标机验证",
            "驱动/库版本（nvidia-smi/nvcc）——待在目标机验证",
            "峰值显存（设备峰值查询 API 未核对）——待在目标机验证",
            "NCCL/cuBLAS 库工作区——待在目标机验证",
        ]
        .into_iter()
        .map(std::string::ToString::to_string)
        .collect();
        RunReport::new(
            hardware,
            weights_summary,
            shapes,
            steps,
            per_step.to_vec(),
            None,
            unverified,
        )
    }
}

#[cfg(feature = "sm70")]
impl Drop for Engine {
    /// 尽力释放（drop 不报错）：先拆在途请求（abort + drain + drop 组），
    /// 再退出 worker（join 同步各流），事件池随结构释放（Fence Drop 尽力
    /// 同步后销毁事件）。
    fn drop(&mut self) {
        if self.live.is_some() {
            let _ = self.teardown_request(Error::other("Engine 释放（尽力而为，不报错）"), false);
        }
        self.shutdown_all();
    }
}
