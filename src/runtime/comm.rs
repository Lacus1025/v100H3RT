//! 四卡归约。
//!
//! `Group::create`：为四个 rank 的会话建立本地 P2P 通信端点（单进程四
//! 线程、同节点 NVLink，对应 `onecat_comm_create_local_p2p`）。
//! `Group::sum`：**原地 SUM**（send == recv，默认 LOCAL_P2P；不使用针对
//! LLM 残差顺序的融合版本）。一次调用由驱动线程在同一逻辑步上依次向四个
//! rank 的通信流提交各自的原地 all-reduce（`bufs[i] = Σ buf`），四卡结果一致。
//!
//! 约束：
//! - 每次 `sum` 核对元素数（>0）与类型（FP16/FP32），以及每个 rank 缓冲
//!   的长度是否等于 `count × 元素字节`。
//! - 单 rank 失败时中止整组：失败 rank 记下 rank 上下文并写入组中止旗标；
//!   其余 rank 下一次提交前检查旗标，直接报错、不再入队。跨线程的错误
//!   传播（线程 join 失败）由 engine 调 `mark_failed` 补记。
//! - 提交必须锁步：一次 `sum` 覆盖全部四个 rank，集合通信不能由单个 rank
//!   缺席；因此本 API 由单一驱动线程调用，而非四个线程各调一次。若将来
//!   改为四线程各自提交本 rank，需引入按逻辑步的同步，属于 engine 范畴。
//!
//! `AbortFlag` 是纯 Rust 旗标，默认构建即可单测。
//!
//! 通信计划与后端：
//! - `SegmentPlan` / `check_message_capacity`：原地 SUM 容量计划。
//!   当前 LOCAL_P2P 每卡处理一个连续区间，前后跨卡事件排序。计划中的
//!   16 MiB 为计划对照值，不代表当前实际传输分块。
//! - `CommBackend { LocalP2p, Nccl }`：两个 SUM 后端，默认
//!   `LocalP2p`，只启用一个。NCCL 分组
//!   语义与 LOCAL_P2P 不同（见 `Group::create_backend` 文档），不得混称。
//! - `RsAgPlan` / `ring_rs_schedule`：ReduceScatter + 本地残差/调制
//!   Norm + AllGather 计划；ring RS 由 send/recv 组合（`Group::reduce_scatter_ring`）。
//! - `SeqParallelPlan`：序列并行计划，不叠加四路 Ulysses 与四路 TP；
//!   执行路径为 sm70 骨架，待在目标机验证。
//! - `RingKvPlan` / `ring_online_merge`：环形 K/V 交换 + 精确在线
//!   归并候选（主机 f32 参考；默认关闭）。
//!
//! 锁步约定（所有 rank 参与同一逻辑轮次）：一个 reduction id = 一个逻辑
//! 轮次。无论整段归约、分段流水还是其他协议，四个 rank 必须用**同一 id** 到齐，driver
//! 对每个 id 恰好提交一次；id 全局严格单调。任何后端/计划不得引入双驱动
//! 或乱序。

use std::sync::atomic::{AtomicI32, Ordering};

#[cfg(feature = "sm70")]
use super::device::RankContext;
#[cfg(feature = "sm70")]
use super::ffi::bindings::{OnecatComm, OnecatDtype, OnecatSession};
#[cfg(feature = "sm70")]
use super::ffi::c;
#[cfg(feature = "sm70")]
use super::ffi::status_error;
#[cfg(feature = "sm70")]
use super::ffi::{FP16_BYTES, FP32_BYTES, WORLD_SIZE};
use super::memory::DeviceSlice;
use crate::error::{Error, Result};
use std::ops::Range;
#[cfg(feature = "sm70")]
use std::sync::Arc;

/// 组中止旗标。
///
/// 形状：单个原子 i32（-1 正常，否则失败 rank）。
/// 所有权：`Group` 持有，可跨线程读。
/// 错误条件：无（只记不校验）。
pub struct AbortFlag {
    failed: AtomicI32,
}

impl Default for AbortFlag {
    /// 初始为“正常”（-1，非任何 rank）。
    fn default() -> Self {
        Self {
            failed: AtomicI32::new(Self::NONE),
        }
    }
}

impl std::fmt::Debug for AbortFlag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AbortFlag")
            .field("failed_rank", &self.failed_rank())
            .finish()
    }
}

impl AbortFlag {
    const NONE: i32 = -1;

    /// 新建（正常）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 记失败 rank；返回是否本次为**首个**上报者（供 engine 打日志）。
    pub fn mark_failed(&self, rank: usize) -> bool {
        self.failed
            .compare_exchange(Self::NONE, rank as i32, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }

    /// 首个失败 rank（无失败返回 None）。
    pub fn failed_rank(&self) -> Option<usize> {
        let value = self.failed.load(Ordering::SeqCst);
        (value >= 0).then_some(value as usize)
    }
}

/// 四 rank 通信组。
///
/// 形状：4 个本地 P2P 端点，顺序与 `RankContext` 列表一致。
/// 单位：无。
/// 所有权：独占 4 个端点；Drop 逆序销毁（先于各 rank 会话）。`abort` 为
/// `Arc<AbortFlag>`，供工作线程与 driver 共享失败标记（engine 场景：
/// session 建在工作线程、组建在 driver 线程）。
/// 错误条件：rank 数不是 4；库返回非 OK。
#[cfg(feature = "sm70")]
#[derive(Debug)]
pub struct Group {
    comms: Vec<OnecatComm>,
    abort: Arc<AbortFlag>,
    /// 建组后端：LocalP2p（默认）或 Nccl（显式选择）。
    backend: CommBackend,
}

#[cfg(feature = "sm70")]
impl Group {
    /// 为四个 rank 建组（本地 P2P）。
    ///
    /// 错误条件：`ranks.len() != 4`；端点创建失败（错误带 rank 上下文）。
    pub fn create(ranks: &[&RankContext]) -> Result<Self> {
        if ranks.len() != WORLD_SIZE {
            return Err(Error::spec(format!(
                "TP4 通信组需要 {WORLD_SIZE} 个 rank，实际 {}",
                ranks.len()
            )));
        }
        let sessions: Vec<OnecatSession> = ranks.iter().map(|r| r.session()).collect();
        let mut comms: Vec<OnecatComm> = vec![std::ptr::null_mut(); WORLD_SIZE];
        let status = unsafe {
            c::onecat_comm_create_local_p2p(
                sessions.as_ptr(),
                WORLD_SIZE as i32,
                comms.as_mut_ptr(),
            )
        };
        if !status.is_ok() {
            return Err(status_error(
                status,
                &format!("本地 P2P 通信组创建失败（world {WORLD_SIZE}）"),
            ));
        }
        if comms.iter().any(|comm| comm.is_null()) {
            for comm in comms.iter().filter(|c| !c.is_null()) {
                unsafe { c::onecat_comm_destroy(*comm) };
            }
            return Err(Error::device("通信组创建成功但返回了空端点"));
        }
        Ok(Self {
            comms,
            abort: Arc::new(AbortFlag::new()),
            backend: CommBackend::LocalP2p,
        })
    }

    /// 本组建组后端。
    pub fn backend(&self) -> CommBackend {
        self.backend
    }

    /// 中止旗标。
    pub fn abort_flag(&self) -> &AbortFlag {
        &self.abort
    }

    /// 记失败 rank（engine 在发现线程异常时调用）；返回是否首个上报。
    pub fn mark_failed(&self, rank: usize) -> bool {
        self.abort.mark_failed(rank)
    }

    /// 首个失败 rank。
    pub fn failed_rank(&self) -> Option<usize> {
        self.abort.failed_rank()
    }

    /// 原地 SUM：每个 rank 在**自己的**通信流上提交 `bufs[i] = Σ buf`。
    ///
    /// 形状/布局：每个 `bufs[i]` 为 `count` 个连续元素的同一逻辑缓冲。
    /// 单位：`count` 为元素数。
    /// 所有权：缓冲由各 rank 自己持有（本函数只读句柄）。
    /// 错误条件：rank 数/缓冲数不是 4；`count == 0`；dtype 不是
    /// FP16/FP32；缓冲长度不符；缓冲不在对应 rank 的设备上；组已中止；库返回非 OK。
    pub fn sum(
        &self,
        ranks: &[&RankContext],
        bufs: &[DeviceSlice],
        count: usize,
        dtype: OnecatDtype,
    ) -> Result<()> {
        if ranks.len() != WORLD_SIZE || bufs.len() != WORLD_SIZE {
            return Err(Error::spec(format!(
                "sum: 需要 {WORLD_SIZE} 个 rank 与 {WORLD_SIZE} 个缓冲，实际 {} / {}",
                ranks.len(),
                bufs.len()
            )));
        }
        let elem_bytes = match dtype {
            OnecatDtype::ONECAT_DTYPE_FP16 => FP16_BYTES,
            OnecatDtype::ONECAT_DTYPE_FP32 => FP32_BYTES,
            other => {
                return Err(Error::shape(format!(
                    "sum: 不支持的 dtype {other:?}（仅 FP16/FP32）"
                )));
            }
        };
        if count == 0 {
            return Err(Error::shape("sum: 元素数必须为正"));
        }
        let bytes = count
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::shape("sum: 字节数溢出"))?;
        for (i, buf) in bufs.iter().enumerate() {
            let actual = buf.len();
            if actual != bytes {
                return Err(Error::shape(format!(
                    "sum: rank {i} 缓冲 {actual} 字节与 count×元素字节 = {bytes} 不符",
                ))
                .with_rank(i));
            }
            // 跨 rank 的缓冲必须各自位于本 rank 的会话（设备）上，
            // 而不是四个缓冲同设备（TP4 四卡各不相同）。
            if buf.session() != ranks[i].session() {
                return Err(Error::device(format!(
                    "sum: rank {i} 的缓冲不在该 rank 的会话（设备）上"
                ))
                .with_rank(i));
            }
        }
        if let Some(failed) = self.failed_rank() {
            return Err(Error::device(format!(
                "sum: 组已中止（失败 rank {failed}），不再提交归约"
            )));
        }
        for (i, rank) in ranks.iter().enumerate() {
            let status = unsafe {
                c::onecat_comm_all_reduce(
                    self.comms[i],
                    bufs[i].as_ptr(),
                    bufs[i].as_mut_ptr(),
                    count,
                    dtype,
                    rank.comm_stream(),
                )
            };
            if !status.is_ok() {
                self.abort.mark_failed(i);
                return Err(status_error(
                    status,
                    &format!("rank {i} 原地 all-reduce SUM（{count} 元素）"),
                )
                .with_rank(i));
            }
        }
        Ok(())
    }

    /// 全组栅栏（步边界用；每个 rank 在自己的通信流上）。
    pub fn barrier(&self, ranks: &[&RankContext]) -> Result<()> {
        if ranks.len() != WORLD_SIZE {
            return Err(Error::spec(format!(
                "barrier: 需要 {WORLD_SIZE} 个 rank，实际 {}",
                ranks.len()
            )));
        }
        if let Some(failed) = self.failed_rank() {
            return Err(Error::device(format!(
                "barrier: 组已中止（失败 rank {failed}）"
            )));
        }
        for (i, rank) in ranks.iter().enumerate() {
            let status = unsafe { c::onecat_comm_barrier(self.comms[i], rank.comm_stream()) };
            if !status.is_ok() {
                self.abort.mark_failed(i);
                return Err(status_error(status, &format!("rank {i} 通信栅栏")).with_rank(i));
            }
        }
        Ok(())
    }

    /// 由四个 session 句柄建组（engine 场景：session 建在工作线程、组建在
    /// driver 线程）。
    ///
    /// 形状：`sessions` 为 4 个会话句柄，顺序即 rank 0..3。
    /// 所有权：端点归本组；session 句柄不被消费（会话生命周期由工作线程
    /// 的 RankContext 保证，必须先于本组释放）。
    /// 错误条件：句柄数不是 4 → Spec；端点创建失败 → Device（库调用是
    /// 集合性的，错误无 rank 上下文，与 `create` 一致）。
    pub fn create_sessions(sessions: &[OnecatSession]) -> Result<Self> {
        if sessions.len() != WORLD_SIZE {
            return Err(Error::spec(format!(
                "TP4 通信组需要 {WORLD_SIZE} 个会话，实际 {}",
                sessions.len()
            )));
        }
        let mut comms: Vec<OnecatComm> = vec![std::ptr::null_mut(); WORLD_SIZE];
        let status = unsafe {
            c::onecat_comm_create_local_p2p(
                sessions.as_ptr(),
                WORLD_SIZE as i32,
                comms.as_mut_ptr(),
            )
        };
        if !status.is_ok() {
            return Err(status_error(
                status,
                &format!("本地 P2P 通信组创建失败（world {WORLD_SIZE}）"),
            ));
        }
        if comms.iter().any(|comm| comm.is_null()) {
            for comm in comms.iter().filter(|comm| !comm.is_null()) {
                unsafe { c::onecat_comm_destroy(*comm) };
            }
            return Err(Error::device("通信组创建成功但返回了空端点"));
        }
        Ok(Self {
            comms,
            abort: Arc::new(AbortFlag::new()),
            backend: CommBackend::LocalP2p,
        })
    }

    /// 按后端建组。
    ///
    /// - `LocalP2p`：等价 `create_sessions`（`onecat_comm_create_local_p2p`，
    ///   单进程四会话一次建成四端点）。
    /// - `Nccl`：NCCL 分组语义（**与 LOCAL_P2P 不同，不得混称**）：
    ///   driver 调一次 `onecat_comm_get_nccl_unique_id`（128 字节，头文件
    ///   无 session 参数；单进程下由 driver 线程调用，设备上下文行为留
    ///   核对），再对每个 rank 的会话各调一次
    ///   `onecat_comm_create(sess, rank, 4, rank, 4, uid, NULL, &comm)`
    ///   （world>1 且 uid 非空 → NCCL 后端；库运行时 dlopen
    ///   `libnccl.so.2`）。NCCL 集合由每个 rank 的 comm 在其通信流上承接，
    ///   单驱动线程依次对四个 comm 入队同一次集合（NCCL 分组语义：所有
    ///   rank 的 comm 必须入队同一集合，传输由 NCCL 内部线程完成）；
    ///   而 LOCAL_P2P 的提交是“四次 kernel launch + 设备侧旗标锁步”
    ///   （每 rank 的 kernel 本身参与设备屏障，零主机往返）。
    ///
    /// 形状：`sessions` 为 4 个会话句柄（顺序即 rank）。
    /// 所有权：端点归本组；session 句柄不消费。
    /// 错误条件：`Nccl` 非显式（Spec，见 `CommBackend::select`）；句柄数
    /// 不是 4（Spec）；库返回非 OK（Device；NCCL 缺库时库报 dlopen 失败，
    /// 提示文案见 `CommBackend::unavailable_hint`）。
    pub fn create_backend(backend: CommBackend, sessions: &[OnecatSession]) -> Result<Self> {
        match backend {
            CommBackend::LocalP2p => Self::create_sessions(sessions),
            CommBackend::Nccl => {
                backend.select(true)?;
                if sessions.len() != WORLD_SIZE {
                    return Err(Error::spec(format!(
                        "NCCL 通信组需要 {WORLD_SIZE} 个会话，实际 {}",
                        sessions.len()
                    )));
                }
                let mut uid = [0u8; super::ffi::NCCL_ID_BYTES];
                let status = unsafe { c::onecat_comm_get_nccl_unique_id(uid.as_mut_ptr()) };
                if !status.is_ok() {
                    return Err(status_error(status, "生成 NCCL unique ID（rank 0）"));
                }
                let mut comms: Vec<OnecatComm> = vec![std::ptr::null_mut(); WORLD_SIZE];
                for (i, session) in sessions.iter().enumerate() {
                    let status = unsafe {
                        c::onecat_comm_create(
                            *session,
                            i as i32,
                            WORLD_SIZE as i32,
                            i as i32,
                            WORLD_SIZE as i32,
                            uid.as_ptr(),
                            std::ptr::null(),
                            &mut comms[i],
                        )
                    };
                    if !status.is_ok() {
                        for comm in comms.iter().filter(|comm| !comm.is_null()) {
                            unsafe { c::onecat_comm_destroy(*comm) };
                        }
                        return Err(status_error(
                            status,
                            &format!("rank {i} NCCL 通信端点创建（world {WORLD_SIZE}）"),
                        )
                        .with_rank(i));
                    }
                }
                if comms.iter().any(|comm| comm.is_null()) {
                    for comm in comms.iter().filter(|comm| !comm.is_null()) {
                        unsafe { c::onecat_comm_destroy(*comm) };
                    }
                    return Err(Error::device("NCCL 通信组创建成功但返回了空端点"));
                }
                Ok(Self {
                    comms,
                    abort: Arc::new(AbortFlag::new()),
                    backend,
                })
            }
        }
    }

    /// ring ReduceScatter。
    ///
    /// 语义：每 rank 的完整 `[T, H]` 列段部分和 `P_r` 已切成 4 个行段视图
    /// `local_segs[r][i]`（行段 `G_i` = 行 `[i·T/4, (i+1)·T/4)`，连续
    /// `seg_bytes` 字节）。执行 `ring_rs_schedule` 的 3 轮调度：每轮 rank r
    /// 在通信流上 recv（来自 `(r-1) mod 4`）→ `onecat_add_fp16` 累加进本地
    /// 段 `r` → send（发本地段 `(r+round+1) mod 4` 的当前部分和给
    /// `(r+round+1) mod 4`）。发送段与接收对端均随轮次轮换（恒发
    /// `(r+1)` 段 / 恒收 `(r-1)` 会重复计数或漏收——主机模拟测试固定值）。
    /// 3 轮后 `local_segs[r][r]` = `Σ_s P_s[G_r]`。
    ///
    /// 锁步：由 driver 线程按轮对四个 rank 顺序入队（单驱动者红线）；
    /// send/recv 为流入队（主机侧非阻塞），单流顺序无自死锁；
    /// send/recv 的流语义（NVLink mailbox/LL）未与实物核对，** 必验**。
    ///
    /// 形状：`local_segs[r][i]` 与 `scratch[r]` 均为 `seg_bytes` 字节
    /// （FP16，行主序行段）。单位：字节。
    /// 所有权：视图非拥有；scratch 必须与 local 段不同地址。
    /// 错误条件：会话数不是 4；`seg_bytes == 0`；组已中止；库返回非 OK
    ///（带 rank 上下文）。
    pub fn reduce_scatter_ring(
        &self,
        sessions: &[OnecatSession],
        local_segs: &[[DeviceSlice; 4]],
        scratch: &[DeviceSlice],
        seg_bytes: usize,
    ) -> Result<()> {
        if sessions.len() != WORLD_SIZE
            || local_segs.len() != WORLD_SIZE
            || scratch.len() != WORLD_SIZE
        {
            return Err(Error::spec(format!(
                "reduce_scatter_ring: 需要 {WORLD_SIZE} 会话/本地段组/scratch，实际 {}/{}/{}",
                sessions.len(),
                local_segs.len(),
                scratch.len()
            )));
        }
        if seg_bytes == 0 {
            return Err(Error::shape("reduce_scatter_ring: 行段字节必须为正"));
        }
        if let Some(failed) = self.failed_rank() {
            return Err(Error::device(format!(
                "reduce_scatter_ring: 组已中止（失败 rank {failed}），不再提交"
            )));
        }
        for round in 0..WORLD_SIZE - 1 {
            // 1) 先由四个 rank 投递 recv（host 侧登记接收缓冲）。
            for r in 0..WORLD_SIZE {
                let stream = unsafe { c::onecat_session_comm_stream(sessions[r]) };
                let status = unsafe {
                    c::onecat_comm_recv(
                        self.comms[r],
                        scratch[r].as_mut_ptr(),
                        seg_bytes,
                        // 接收对端随轮次轮换：第 round 轮来自 (r+3-round) mod 4。
                        ((r + WORLD_SIZE - 1 - round) % WORLD_SIZE) as i32,
                        stream,
                    )
                };
                if !status.is_ok() {
                    self.abort.mark_failed(r);
                    return Err(status_error(
                        status,
                        &format!("rank {r} ring RS 第 {round} 轮 recv"),
                    )
                    .with_rank(r));
                }
            }
            // 2) 再入队 send（native 侧把对端拷贝与接收流等待排序）。
            for r in 0..WORLD_SIZE {
                let stream = unsafe { c::onecat_session_comm_stream(sessions[r]) };
                let status = unsafe {
                    c::onecat_comm_send(
                        self.comms[r],
                        // 发送段随轮次轮换（与 ring_rs_schedule 一致；恒发
                        // (r+1) 段会重复计数）。
                        local_segs[r][(r + round + 1) % WORLD_SIZE].as_ptr(),
                        seg_bytes,
                        ((r + round + 1) % WORLD_SIZE) as i32,
                        stream,
                    )
                };
                if !status.is_ok() {
                    self.abort.mark_failed(r);
                    return Err(status_error(
                        status,
                        &format!("rank {r} ring RS 第 {round} 轮 send"),
                    )
                    .with_rank(r));
                }
            }
            // 3) 最后在接收流上累加进本地段 r（排在 recv 等待之后）。
            let numel = seg_bytes / FP16_BYTES;
            for r in 0..WORLD_SIZE {
                let stream = unsafe { c::onecat_session_comm_stream(sessions[r]) };
                let status = unsafe {
                    c::onecat_add_fp16(
                        local_segs[r][r].as_ptr(),
                        scratch[r].as_ptr(),
                        local_segs[r][r].as_mut_ptr(),
                        numel as i64,
                        stream,
                    )
                };
                if !status.is_ok() {
                    self.abort.mark_failed(r);
                    return Err(status_error(
                        status,
                        &format!("rank {r} ring RS 第 {round} 轮累加"),
                    )
                    .with_rank(r));
                }
            }
        }
        Ok(())
    }

    /// AllGather 半程：每 rank 发送自己
    /// `send_count` 个元素的首维行段，每 rank 收到四段按 rank 序拼接的
    /// 完整行（`send_count × 4` 元素）。
    ///
    /// 形状：`send[i]` 为 `send_count` 元素；`recv[i]` 为 `send_count × 4`
    /// 元素（FP16/FP32 由 dtype）。单位：元素数。
    /// 所有权：视图非拥有；`recv` 可覆盖 `send`（同 rank 内首段即自己）。
    /// 错误条件：会话数不是 4；`send_count == 0`；组已中止；库返回非 OK
    ///（带 rank 上下文）。
    pub fn all_gather_rows(
        &self,
        sessions: &[OnecatSession],
        send: &[DeviceSlice],
        recv: &[DeviceSlice],
        send_count: usize,
        dtype: OnecatDtype,
    ) -> Result<()> {
        if sessions.len() != WORLD_SIZE || send.len() != WORLD_SIZE || recv.len() != WORLD_SIZE {
            return Err(Error::spec(format!(
                "all_gather_rows: 需要 {WORLD_SIZE} 会话与 send/recv，实际 {}/{}/{}",
                sessions.len(),
                send.len(),
                recv.len()
            )));
        }
        if send_count == 0 {
            return Err(Error::shape("all_gather_rows: send_count 必须为正"));
        }
        if let Some(failed) = self.failed_rank() {
            return Err(Error::device(format!(
                "all_gather_rows: 组已中止（失败 rank {failed}），不再提交"
            )));
        }
        for r in 0..WORLD_SIZE {
            let stream = unsafe { c::onecat_session_comm_stream(sessions[r]) };
            let status = unsafe {
                c::onecat_comm_all_gather(
                    self.comms[r],
                    send[r].as_ptr(),
                    recv[r].as_mut_ptr(),
                    send_count,
                    dtype,
                    stream,
                )
            };
            if !status.is_ok() {
                self.abort.mark_failed(r);
                return Err(status_error(status, &format!("rank {r} all-gather")).with_rank(r));
            }
        }
        Ok(())
    }

    /// 环形 K/V（softmax partial）交换：3 跳后每卡持全部 4 个 group 槽位。
    ///
    /// 形状/布局：m_slots[r][j]/l_slots[r][j] 为 f32 [T, H/4]，
    /// o_slots[r][j] 为 f16 [T, H/4, D]；r = rank，j = group 槽位。
    /// 本卡自己的 group 槽位 j == r 不移动；每跳 hop：
    /// 发送 slot = (r - hop) mod 4 给 (r+1) mod 4，从 (r+3) mod 4
    /// 接收对方同 slot 内容写入本卡 slot = (r - 1 - hop) mod 4。
    /// 单位：字节（m/l 为 FP32 字节数，o 为 FP16 字节数）。
    /// 所有权：视图非拥有；三组数组均位于对应 rank 会话。
    /// 错误条件：会话/数组不是 4；任一字节数为 0 或槽位长度不符；组已中止；
    /// 库返回非 OK（带 rank 上下文）。
    pub fn ring_kv_exchange(
        &self,
        sessions: &[OnecatSession],
        m_slots: &[[DeviceSlice; 4]; 4],
        l_slots: &[[DeviceSlice; 4]; 4],
        o_slots: &[[DeviceSlice; 4]; 4],
        m_bytes: usize,
        l_bytes: usize,
        o_bytes: usize,
    ) -> Result<()> {
        if sessions.len() != WORLD_SIZE {
            return Err(Error::spec(format!(
                "ring_kv_exchange: 需要 {WORLD_SIZE} 会话，实际 {}",
                sessions.len()
            )));
        }
        if m_bytes == 0 || l_bytes == 0 || o_bytes == 0 {
            return Err(Error::shape("ring_kv_exchange: m/l/o 槽位字节必须为正"));
        }
        for r in 0..WORLD_SIZE {
            for slot in 0..WORLD_SIZE {
                for (name, view, bytes) in [
                    ("m", m_slots[r][slot], m_bytes),
                    ("l", l_slots[r][slot], l_bytes),
                    ("o", o_slots[r][slot], o_bytes),
                ] {
                    if view.len() != bytes {
                        return Err(Error::shape(format!(
                            "ring_kv_exchange: rank {r} slot {slot} {name} 视图 {} 字节与期望 {bytes} 不符",
                            view.len()
                        ))
                        .with_rank(r));
                    }
                    if view.session() != sessions[r] {
                        return Err(Error::device(format!(
                            "ring_kv_exchange: rank {r} slot {slot} {name} 不在该 rank 会话上"
                        ))
                        .with_rank(r));
                    }
                }
            }
        }
        if let Some(failed) = self.failed_rank() {
            return Err(Error::device(format!(
                "ring_kv_exchange: 组已中止（失败 rank {failed}），不再提交"
            )));
        }
        for hop in 0..WORLD_SIZE - 1 {
            let recv_slot = |r: usize| (r + WORLD_SIZE - 1 - hop) % WORLD_SIZE;
            let recv_from = |r: usize| (r + WORLD_SIZE - 1) % WORLD_SIZE;
            let send_slot = |r: usize| (r + WORLD_SIZE - hop) % WORLD_SIZE;
            let send_peer = |r: usize| (r + 1) % WORLD_SIZE;
            // 先投递 recv。
            for r in 0..WORLD_SIZE {
                let stream = unsafe { c::onecat_session_comm_stream(sessions[r]) };
                let slot = recv_slot(r);
                let peer = recv_from(r) as i32;
                for (kind, view, bytes) in [
                    ("m", m_slots[r][slot], m_bytes),
                    ("l", l_slots[r][slot], l_bytes),
                    ("o", o_slots[r][slot], o_bytes),
                ] {
                    let status = unsafe {
                        c::onecat_comm_recv(self.comms[r], view.as_mut_ptr(), bytes, peer, stream)
                    };
                    if !status.is_ok() {
                        self.abort.mark_failed(r);
                        return Err(status_error(
                            status,
                            &format!("rank {r} ring KV hop {hop} {kind} recv"),
                        )
                        .with_rank(r));
                    }
                }
            }
            // 再入队 send。
            for r in 0..WORLD_SIZE {
                let stream = unsafe { c::onecat_session_comm_stream(sessions[r]) };
                let slot = send_slot(r);
                let peer = send_peer(r) as i32;
                for (kind, view, bytes) in [
                    ("m", m_slots[r][slot], m_bytes),
                    ("l", l_slots[r][slot], l_bytes),
                    ("o", o_slots[r][slot], o_bytes),
                ] {
                    let status = unsafe {
                        c::onecat_comm_send(self.comms[r], view.as_ptr(), bytes, peer, stream)
                    };
                    if !status.is_ok() {
                        self.abort.mark_failed(r);
                        return Err(status_error(
                            status,
                            &format!("rank {r} ring KV hop {hop} {kind} send"),
                        )
                        .with_rank(r));
                    }
                }
            }
        }
        Ok(())
    }

    /// 原地 SUM 的 session 版：`bufs[i]` 必须位于 `sessions[i]` 的设备；
    /// 通信流取 `onecat_session_comm_stream(sessions[i])`。
    ///
    /// 形状/布局：每个 `bufs[i]` 为 `count` 个连续元素的同一逻辑缓冲。
    /// 单位：`count` 为元素数。
    /// 所有权：缓冲由各 rank 自己持有（本函数只读句柄）；session 句柄由
    /// 工作线程持有，不消费。
    /// 错误条件：rank 数/缓冲数不是 4；`count == 0`；dtype 不是
    /// FP16/FP32；缓冲长度不符；缓冲不在对应 rank 的设备上；组已中止；
    /// 库返回非 OK（与 `sum` 一致，失败 rank 带 rank 上下文）。
    pub fn sum_sessions(
        &self,
        sessions: &[OnecatSession],
        bufs: &[DeviceSlice],
        count: usize,
        dtype: OnecatDtype,
    ) -> Result<()> {
        if sessions.len() != WORLD_SIZE || bufs.len() != WORLD_SIZE {
            return Err(Error::spec(format!(
                "sum: 需要 {WORLD_SIZE} 个会话与 {WORLD_SIZE} 个缓冲，实际 {} / {}",
                sessions.len(),
                bufs.len()
            )));
        }
        let elem_bytes = match dtype {
            OnecatDtype::ONECAT_DTYPE_FP16 => FP16_BYTES,
            OnecatDtype::ONECAT_DTYPE_FP32 => FP32_BYTES,
            other => {
                return Err(Error::shape(format!(
                    "sum: 不支持的 dtype {other:?}（仅 FP16/FP32）"
                )));
            }
        };
        if count == 0 {
            return Err(Error::shape("sum: 元素数必须为正"));
        }
        let bytes = count
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::shape("sum: 字节数溢出"))?;
        for (i, buf) in bufs.iter().enumerate() {
            let actual = buf.len();
            if actual != bytes {
                return Err(Error::shape(format!(
                    "sum: rank {i} 缓冲 {actual} 字节与 count×元素字节 = {bytes} 不符",
                ))
                .with_rank(i));
            }
            // 跨 rank 的缓冲必须各自位于本 rank 的会话（设备）上，
            // 而不是四个缓冲同设备（TP4 四卡各不相同）。
            if buf.session() != sessions[i] {
                return Err(Error::device(format!(
                    "sum: rank {i} 的缓冲不在该 rank 的会话（设备）上"
                ))
                .with_rank(i));
            }
        }
        if let Some(failed) = self.failed_rank() {
            return Err(Error::device(format!(
                "sum: 组已中止（失败 rank {failed}），不再提交归约"
            )));
        }
        for (i, session) in sessions.iter().enumerate() {
            let stream = unsafe { c::onecat_session_comm_stream(*session) };
            let status = unsafe {
                c::onecat_comm_all_reduce(
                    self.comms[i],
                    bufs[i].as_ptr(),
                    bufs[i].as_mut_ptr(),
                    count,
                    dtype,
                    stream,
                )
            };
            if !status.is_ok() {
                self.abort.mark_failed(i);
                return Err(status_error(
                    status,
                    &format!("rank {i} 原地 all-reduce SUM（{count} 元素）"),
                )
                .with_rank(i));
            }
        }
        Ok(())
    }

    /// 中止旗标 `Arc`（供工作线程与 driver 共享失败标记）。
    pub fn abort_flag_arc(&self) -> Arc<AbortFlag> {
        Arc::clone(&self.abort)
    }
}

#[cfg(feature = "sm70")]
impl Drop for Group {
    /// 逆序释放端点；必须先于 rank 会话销毁（Group 生命周期短于会话由
    /// engine 保证）。
    fn drop(&mut self) {
        for comm in self.comms.iter().rev() {
            if !comm.is_null() {
                unsafe { c::onecat_comm_destroy(*comm) };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// C 组纯主机计划（默认构建可编译可测）。
// ---------------------------------------------------------------------------

/// 1CatRT 参考计划的分段字节数，仅用于容量报告。项目内 NVLink SUM 不使用暂存槽。
pub const P2P_INTERNAL_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// 设计包络：源码注释声称单次 launch 支持 “100M+ elems”（≥1 亿元素）。
/// 取 1 亿 × 4 B（FP32 最坏情形）= 400 MiB 为计划侧包络；库未提供硬上限
/// 查询接口，超包络不等于错误，只表示计划侧包络检查失去保证。
pub const P2P_DESIGN_MESSAGE_BYTES: usize = 100_000_000 * 4;

/// 原地 SUM 消息分段计划。
///
/// 调用侧不拆消息；按 `P2P_INTERNAL_CHUNK_BYTES` 计算的参考段数不等于实际 launch 数。
/// 形状：`total_bytes = count × 每元素字节`。单位：字节。
/// 所有权：纯数据（Copy）。
/// 错误条件：字节数为 0。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentPlan {
    /// 单次直传结论（恒真；保留字段供能力报告输出）。
    pub single_call: bool,
    /// 消息总字节。
    pub total_bytes: usize,
    /// 按参考计划 16 MiB 计算的段数（报告字段）。
    pub internal_chunks: usize,
}

impl SegmentPlan {
    /// 为一个 `bytes` 字节的消息建计划。
    ///
    /// 错误条件：`bytes == 0`（Shape）。
    pub fn for_message(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::shape("SegmentPlan: 消息字节数必须为正"));
        }
        Ok(Self {
            single_call: true,
            total_bytes: bytes,
            internal_chunks: bytes.div_ceil(P2P_INTERNAL_CHUNK_BYTES),
        })
    }

    /// 消息是否在设计包络内（报告字段，非硬限制）。
    pub fn within_design_envelope(&self) -> bool {
        self.total_bytes <= P2P_DESIGN_MESSAGE_BYTES
    }
}

/// 单次原地 SUM 容量断言。
///
/// 形状：`count` 个元素 × `elem_bytes` 字节/元素。单位：`count` 为元素数。
/// 所有权：无。
/// 错误条件：`count == 0`；每元素字节不是 2/4；字节数溢出（Shape）。
/// 成功时返回该消息的分段计划（内部段数供报告）。
pub fn check_message_capacity(count: usize, elem_bytes: usize) -> Result<SegmentPlan> {
    if count == 0 {
        return Err(Error::shape("check_message_capacity: 元素数必须为正"));
    }
    if elem_bytes != 2 && elem_bytes != 4 {
        return Err(Error::shape(format!(
            "check_message_capacity: 仅支持 FP16/FP32，实际每元素 {elem_bytes} 字节"
        )));
    }
    let total = count
        .checked_mul(elem_bytes)
        .ok_or_else(|| Error::shape("check_message_capacity: 字节数溢出"))?;
    SegmentPlan::for_message(total)
}

/// SUM 后端。默认 `LocalP2p`；只开一个，按测量选择
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommBackend {
    /// NVLink 全网格 P2P 原地 SUM（`onecat_comm_create_local_p2p`）。
    LocalP2p,
    /// NCCL SUM 对照后端（`onecat_comm_get_nccl_unique_id` +
    /// `onecat_comm_create`；库运行时 dlopen `libnccl.so.2`，编译期不链接）。
    Nccl,
}

/// 后端能力报告条目
/// 实际选用、禁用原因”）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendCapability {
    /// 已编入本构建（sm70 门控；两个后端在 sm70 下同时编译）。
    pub compiled: bool,
    /// 运行时依赖说明。
    pub dependency: &'static str,
    /// 是否为默认选择。
    pub default: bool,
    /// 未默认选用的原因（None = 当前默认）。
    pub disabled_reason: Option<&'static str>,
}

impl CommBackend {
    /// 默认后端。
    pub const fn default() -> Self {
        Self::LocalP2p
    }

    /// 能力报告条目。
    pub fn capability(&self) -> BackendCapability {
        match self {
            Self::LocalP2p => BackendCapability {
                compiled: true,
                dependency: "项目内 native/onecat_comm（NVLink 全网格 LOCAL_P2P；无 P2P 时返回 UNSUPPORTED，不做 host-mapped 回退）",
                default: true,
                disabled_reason: None,
            },
            Self::Nccl => BackendCapability {
                compiled: true,
                dependency: "系统 libnccl.so.2（项目内 onecat_nvlink.cu 运行期 dlopen 解析，编译期不链接）",
                default: false,
                disabled_reason: Some(
                    "默认只启用 LocalP2p；NCCL 属对照后端，待在目标机验证大消息测量",
                ),
            },
        }
    }

    /// 选择入口：`LocalP2p` 默认可选；`Nccl` 必须显式请求（`explicit`
    /// 为真），否则返回 Spec（错误写明选择规则）。
    ///
    /// 错误条件：`Nccl` 且非显式 → Spec。
    pub fn select(&self, explicit: bool) -> Result<()> {
        match self {
            Self::LocalP2p => Ok(()),
            Self::Nccl => {
                if explicit {
                    Ok(())
                } else {
                    Err(Error::spec(
                        "Nccl 后端必须显式选择；默认只启用 LocalP2p，NCCL 用于待在目标机验证的大消息测量",
                    ))
                }
            }
        }
    }

    /// 后端不可用时的静态错误文案（主机侧提示；实际运行时失败仍报库
    /// 状态码 + last_error 原文）。
    pub fn unavailable_hint(&self) -> &'static str {
        match self {
            Self::LocalP2p => {
                "LOCAL_P2P 不可用：本机四卡无 NVLink/P2P 全网格（onecat_comm_has_nvlink_p2p=false），native/onecat_comm 返回 UNSUPPORTED（无 host-mapped 回退）"
            }
            Self::Nccl => {
                "NCCL 不可用：native/onecat_comm 运行期 dlopen 解析系统 libnccl.so.2，未找到该库（编译期不链接，无法在构建期发现）"
            }
        }
    }
}

/// 四卡集合负载。
///
/// 所有视图均为非拥有 DeviceSlice；Sum 的 count 为元素数，其余尺寸为
/// 元素数/字节数（按字段名）。驱动线程从 [CollectivePayload; 4] 按 rank
/// 取实际缓冲提交到 Group，不再把任何集合简化成空回调。
#[derive(Clone, Copy, Debug)]
pub enum CollectivePayload {
    /// 整段原地 SUM。
    Sum { buf: DeviceSlice, count: usize },
    /// ring ReduceScatter：rank r 的 4 个完整行列段视图 + 接收 scratch。
    ReduceScatter {
        local_segs: [DeviceSlice; 4],
        scratch: DeviceSlice,
        seg_bytes: usize,
    },
    /// AllGather：本 rank 行段（send）与完整重建目标（recv）。
    AllGather {
        send: DeviceSlice,
        recv: DeviceSlice,
        send_count: usize,
    },
    /// 环形 K/V（partial m/l/o）交换槽位：本 rank 自己的 4 个 group
    /// 槽位视图（m/l f32、o f16）；driver 按 rank 行拼成
    /// `Group::ring_kv_exchange` 的 `[rank][slot]` 表。
    RingExchange {
        m: [DeviceSlice; 4],
        l: [DeviceSlice; 4],
        o: [DeviceSlice; 4],
        m_bytes: usize,
        l_bytes: usize,
        o_bytes: usize,
    },
}

impl CollectivePayload {
    /// 负载类别标签（四 rank 必须一致）。
    pub fn tag(&self) -> u8 {
        match self {
            CollectivePayload::Sum { .. } => 0,
            CollectivePayload::ReduceScatter { .. } => 1,
            CollectivePayload::AllGather { .. } => 2,
            CollectivePayload::RingExchange { .. } => 3,
        }
    }

    /// 负载主尺寸（用于四 rank 一致性校验；Sum 为元素数）。
    pub fn primary_count(&self) -> usize {
        match self {
            CollectivePayload::Sum { count, .. } => *count,
            CollectivePayload::ReduceScatter { seg_bytes, .. } => *seg_bytes,
            CollectivePayload::AllGather { send_count, .. } => *send_count,
            CollectivePayload::RingExchange { m_bytes, .. } => *m_bytes,
        }
    }

    /// 负载是否为原位 SUM（旧 wait/count 路径兼容）。
    pub fn as_sum(&self) -> Option<(DeviceSlice, usize)> {
        match self {
            CollectivePayload::Sum { buf, count } => Some((*buf, *count)),
            _ => None,
        }
    }
}

/// 某层对输入行完整性的要求。
///
/// 结论（“不能直接省略下一层所需行”）：QKV 投影**前**每层需要完整行
/// （注意力 KV 来自全序列，双向可见）；投影**后**（分支 delta 计算与本地
/// 残差/调制/Norm）只需本卡负责的行段。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerInputNeed {
    /// 需要完整序列行（QKV 投影前 / 注意力前）。
    Full,
    /// 行段即可（投影后、行局部算子）。
    RowShard,
}

/// 集合通信类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveKind {
    /// ReduceScatter：每卡得到自己负责行段的归约和。
    ReduceScatter,
    /// AllGather：每卡重建完整行。
    AllGather,
}

/// 一个层内集合通信操作（计划层描述）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollectiveOp {
    pub kind: CollectiveKind,
    /// 每卡单次消息字节数（FP16）。
    pub message_bytes: usize,
}

/// ReduceScatter + 本地残差/调制/Norm + AllGather 试验计划。
///
/// 协议骨架
/// 开其一）：每主干层——out_proj（本地列段部分和，全行）→ ReduceScatter
/// （按行切，每卡只归约自己负责的行段，等价 RS）→ 本卡对自己行段做门控
/// 残差（本地残差/调制/Norm 只用本卡行段）→ AllGather（重建完整 hidden，
/// 供注意力读全序列 KV）→ 注意力/FFN → FFN 支路同样 RS → 本地门控 → AG。
///
/// 与整段原地 all-reduce 的差异
/// - 通信量相同量级（RS+AG 总流量 ≈ allreduce 总流量），**单消息小一半**：
///   每卡单消息 `T·H/4` 元素，不是 `T·H`；
/// - 峰值预算差异：本地残差/调制/Norm 只需行段工作缓冲 `[T/4, H]`
///   （allreduce 路径为 `[T, H]`），通信缓冲同为 `T·H`。
///
/// 形状：`tokens` = T（必须被 4 整除），`hidden` = H。单位：字节（FP16）。
/// 所有权：纯数据（Copy）。
/// 错误条件：T/H 为 0；T 不能被 4 整除（Spec）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RsAgPlan {
    tokens: usize,
    hidden: usize,
}

impl RsAgPlan {
    pub fn new(tokens: usize, hidden: usize) -> Result<Self> {
        if tokens == 0 || hidden == 0 {
            return Err(Error::spec("RsAgPlan: tokens 与 hidden 必须为正"));
        }
        if tokens % 4 != 0 {
            return Err(Error::spec(format!(
                "RsAgPlan: tokens {tokens} 不能被 4 整除（行段需均匀切给 4 卡）"
            )));
        }
        if tokens.checked_mul(hidden).is_none() {
            return Err(Error::spec("RsAgPlan: tokens×hidden 溢出"));
        }
        Ok(Self { tokens, hidden })
    }

    /// token 总数 T。
    pub const fn tokens(&self) -> usize {
        self.tokens
    }

    /// 每卡负责的行段 `[start, end)`（行段长度 `T/4`）。
    ///
    /// 错误条件：`rank >= 4`（Spec）。
    pub fn row_segment(&self, rank: usize) -> Result<Range<usize>> {
        if rank >= 4 {
            return Err(Error::spec(format!("RsAgPlan: rank {rank} 越界")));
        }
        let per = self.tokens / 4;
        Ok(rank * per..(rank + 1) * per)
    }

    /// 每卡单次消息元素数（`T·H/4`）。
    pub fn message_elements(&self) -> usize {
        self.tokens * self.hidden / 4
    }

    /// 每卡单次消息字节数（FP16；单消息比整段 all-reduce 小一半）。
    pub fn message_bytes(&self) -> usize {
        self.message_elements() * 2
    }

    /// 每层集合通信序列。
    pub fn per_layer_ops(&self) -> [CollectiveOp; 4] {
        [
            CollectiveOp {
                kind: CollectiveKind::ReduceScatter,
                message_bytes: self.message_bytes(),
            },
            CollectiveOp {
                kind: CollectiveKind::AllGather,
                message_bytes: self.message_bytes(),
            },
            CollectiveOp {
                kind: CollectiveKind::ReduceScatter,
                message_bytes: self.message_bytes(),
            },
            CollectiveOp {
                kind: CollectiveKind::AllGather,
                message_bytes: self.message_bytes(),
            },
        ]
    }

    /// QKV 投影前的输入要求（完整行：注意力 KV 来自全序列）。
    pub const fn need_before_qkv(&self) -> LayerInputNeed {
        LayerInputNeed::Full
    }

    /// 投影后（分支 delta / 本地残差）的输入要求（行段即可）。
    pub const fn need_after_projection(&self) -> LayerInputNeed {
        LayerInputNeed::RowShard
    }

    /// 本地残差/调制/Norm 的行段工作缓冲字节（`[T/4, H]` FP16）。
    pub fn local_work_bytes(&self) -> usize {
        self.message_bytes()
    }

    /// allreduce 路径同位置缓冲字节（`[T, H]` FP16，对照用）。
    pub fn full_work_bytes(&self) -> usize {
        self.tokens * self.hidden * 2
    }
}

/// ring ReduceScatter 单步调度。
///
/// 1CatRT 库未导出裸 ReduceScatter 符号（2026-12-25 核对），ring RS 由
/// `onecat_comm_send/recv` 组合：每 rank 持完整 `[T, H]` 列段部分和
/// `P_r`，切成 4 个行段 `G_i`。W-1 = 3 轮后，rank r 的本地段 `G_r` 等于
/// `Σ_s P_s[G_r]`。
///
/// 规则（第 `round` 轮，round = 0..2）：rank r 把**本地段
/// `(r+round+1) mod 4` 的当前部分和**发给 `(r+round+1) mod 4`（对方把
/// 它累加进自己的本地段），并从 `(r+round+3) mod 4` 接收对方发的段
/// `r`，累加进自己的本地段 `r`。发送段必须随轮次轮换：若每轮恒发
/// `(r+1)` 段，同一原始值会被反复累加到同一本地段（重复计数——主机
/// 模拟测试固定值）。send/recv 为流入队（主机侧非阻塞），单流顺序无自
/// 死锁；round=1 时收发对端重合（`(r+2) mod 4`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingRsStep {
    /// 轮次（0..W-1）。
    pub round: usize,
    /// 发送的本地段下标（`=(r+round+1) mod 4`，随轮次轮换）。
    pub send_seg: usize,
    /// 发送对端（`=(r+round+1) mod 4`）。
    pub send_peer: usize,
    /// 接收来源（`=(r+round+3) mod 4`）。
    pub recv_from: usize,
    /// 接收后累加进本地段的下标（`=r`）。
    pub add_seg: usize,
}

/// 生成 rank `rank` 的 W-1 轮调度（world 固定 4）。
///
/// 错误条件：`rank >= 4` 或 `world != 4`（Spec）。
pub fn ring_rs_schedule(rank: usize, world: usize) -> Result<Vec<RingRsStep>> {
    if world != 4 {
        return Err(Error::spec(format!(
            "ring_rs_schedule: world 固定 4（TP4），实际 {world}"
        )));
    }
    if rank >= world {
        return Err(Error::spec(format!("ring_rs_schedule: rank {rank} 越界")));
    }
    Ok((0..world - 1)
        .map(|round| RingRsStep {
            round,
            send_seg: (rank + round + 1) % world,
            send_peer: (rank + round + 1) % world,
            recv_from: (rank + world - 1 - round) % world,
            add_seg: rank,
        })
        .collect())
}

/// 序列并行试验计划。
///
/// 红线：单独给出每段张量布局、重分布
/// 与峰值预算；**不直接叠加四路 Ulysses 与四路 TP**，暂只实现“行分片 +
/// 注意力段集合通信”计划。执行路径为 sm70 骨架，待在目标机验证。
///
/// 每主干层集合通信点
/// 1. `before_qkv`：QKV 投影前 all-gather 回全序列（注意力需要全序列
///    KV；投影本身行局部，但计划层把通信点标在 QKV 投影前）；
/// 2. `after_attn_out_proj`：注意力 out_proj 本地部分和后按行重分布回本卡
///    行段；
/// 3. `after_ffn_out_proj`：FFN 支路 out_proj 本地部分和后同样 RS 回行段。
/// 注意力段本身无通信（每卡对全序列做本卡 heads/4 个完整头，与基线一致）。
///
/// 形状：`tokens` = T（必须被 4 整除），`hidden` = H。单位：字节（FP16）。
/// 所有权：纯数据（Copy）。
/// 错误条件：T/H 为 0；T 不能被 4 整除（Spec）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqParallelPlan {
    tokens: usize,
    hidden: usize,
}

/// 序列并行层内集合通信点。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqCollectivePoint {
    pub kind: CollectiveKind,
    /// 层内位置。
    pub position: &'static str,
    /// 每卡单次消息字节数（FP16）。
    pub message_bytes: usize,
}

impl SeqParallelPlan {
    pub fn new(tokens: usize, hidden: usize) -> Result<Self> {
        if tokens == 0 || hidden == 0 {
            return Err(Error::spec("SeqParallelPlan: tokens 与 hidden 必须为正"));
        }
        if tokens % 4 != 0 {
            return Err(Error::spec(format!(
                "SeqParallelPlan: tokens {tokens} 不能被 4 整除（序列分片需均匀切给 4 卡）"
            )));
        }
        if tokens.checked_mul(hidden).is_none() {
            return Err(Error::spec("SeqParallelPlan: tokens×hidden 溢出"));
        }
        Ok(Self { tokens, hidden })
    }

    /// 每卡序列分片行段 `[start, end)`（长度 `T/4`）。
    ///
    /// 错误条件：`rank >= 4`（Spec）。
    pub fn row_shard(&self, rank: usize) -> Result<Range<usize>> {
        if rank >= 4 {
            return Err(Error::spec(format!("SeqParallelPlan: rank {rank} 越界")));
        }
        let per = self.tokens / 4;
        Ok(rank * per..(rank + 1) * per)
    }

    /// 全序列 hidden 缓冲峰值字节（`T·H` FP16）。
    pub fn peak_full_bytes(&self) -> usize {
        self.tokens * self.hidden * 2
    }

    /// 分片激活峰值字节（`T/4·H` FP16；= 全序列的 1/4）。
    pub fn peak_shard_bytes(&self) -> usize {
        self.peak_full_bytes() / 4
    }

    /// 每层集合通信点。
    ///
    /// 修正（数值正确性）：attn RS 后 hidden 只剩本卡行段有效，而 FFN 的
    /// fc2 是列并行，其他 rank 没有本卡行段的输入，不能直接对
    /// after_ffn_out_proj 做行归约；必须在 FFN 前再加一次 AllGather 重建
    /// 全序列。每层真实序列：AG(before_qkv) → 全序列 QKV/SDPA/out_proj →
    /// RS(after_attn_out_proj) → 本卡行段门控 → AG(before_ffn) → 全序列
    /// FFN → RS(after_ffn_out_proj) → 本卡行段门控；最后一层后再做一次
    /// 终层 AG 供 final norm 与速度投影读取全序列（每步集合数 4L+1）。
    pub fn per_layer_points(&self) -> Vec<SeqCollectivePoint> {
        let bytes = self.tokens * self.hidden / 4 * 2;
        vec![
            SeqCollectivePoint {
                kind: CollectiveKind::AllGather,
                position: "before_qkv",
                message_bytes: bytes,
            },
            SeqCollectivePoint {
                kind: CollectiveKind::ReduceScatter,
                position: "after_attn_out_proj",
                message_bytes: bytes,
            },
            SeqCollectivePoint {
                kind: CollectiveKind::AllGather,
                position: "before_ffn",
                message_bytes: bytes,
            },
            SeqCollectivePoint {
                kind: CollectiveKind::ReduceScatter,
                position: "after_ffn_out_proj",
                message_bytes: bytes,
            },
        ]
    }

    /// 每层每卡集合消息总字节（4 个点之和）。
    pub fn per_layer_comm_bytes(&self) -> usize {
        self.per_layer_points()
            .iter()
            .map(|p| p.message_bytes)
            .sum()
    }
}

/// 环形 K/V 交换 + 精确在线归并候选。
///
/// 进入前**显式重排 heads 与 token 分布**：全局头 `h` 归 rank
/// `h / (H/4)`，卡内局部头 `h mod (H/4)`；每卡持自己
/// 1/4 头的**完整序列** K/V。禁止把四卡不同头直接当同一头的序列片段。
///
/// 注意力计算后，每卡得到自己 1/4 头的局部 softmax 部分
/// `(m, l, o)`（f32 统计），沿 4 卡环交换 3 跳（每卡每跳发送自己的 1/4
/// 头部分，收到上一卡转发的部分），用按段最大值重缩放的在线归并得精确
/// 全头结果：
///
/// $$
/// \tilde o = \frac{\sum_j e^{m_j - M}\, o_j}{\sum_j e^{m_j - M}\, l_j},
/// \qquad M = \max_j m_j,\quad j \in \{0,1,2,3\}
/// $$
///
/// `RingPartial` 的未归一加权和。若各卡 `o_j` 先归一为 `o_j/l_j`，本式
/// 等价于 $\sum_j l_j e^{m_j-M} o_j / \sum_j l_j e^{m_j-M}$。）
///
/// 形状：`tokens` × `heads` × `head_dim`。单位：字节（m/l FP32，o FP16）。
/// 所有权：纯数据（Copy）。
/// 错误条件：T/H/D 为 0；H 不能被 4 整除（Spec）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingKvPlan {
    tokens: usize,
    heads: usize,
    head_dim: usize,
}

impl RingKvPlan {
    pub fn new(tokens: usize, heads: usize, head_dim: usize) -> Result<Self> {
        if tokens == 0 || heads == 0 || head_dim == 0 {
            return Err(Error::spec("RingKvPlan: tokens/heads/head_dim 必须为正"));
        }
        if heads % 4 != 0 {
            return Err(Error::spec(format!(
                "RingKvPlan: 头数 {heads} 不能被 4 整除（每卡持 1/4 头）"
            )));
        }
        if tokens
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(head_dim))
            .is_none()
        {
            return Err(Error::spec("RingKvPlan: 形状积溢出"));
        }
        Ok(Self {
            tokens,
            heads,
            head_dim,
        })
    }

    /// 每卡头数（`H/4`）。
    pub const fn heads_per_rank(&self) -> usize {
        self.heads / 4
    }

    /// 全局头 `head` 的属主 rank（重排映射；显式重排，非隐式）。
    ///
    /// 错误条件：`head >= heads`（Spec）。
    pub fn head_owner(&self, head: usize) -> Result<usize> {
        if head >= self.heads {
            return Err(Error::spec(format!(
                "RingKvPlan: 头 {head} 越界（共 {}）",
                self.heads
            )));
        }
        Ok(head / self.heads_per_rank())
    }

    /// 全局头 `head` 在属主卡上的局部头号（`head mod H/4`）。
    ///
    /// 错误条件：`head >= heads`（Spec）。
    pub fn local_head(&self, head: usize) -> Result<usize> {
        if head >= self.heads {
            return Err(Error::spec(format!(
                "RingKvPlan: 头 {head} 越界（共 {}）",
                self.heads
            )));
        }
        Ok(head % self.heads_per_rank())
    }

    /// 逆映射：`(rank, local)` → 全局头（`rank·H/4 + local`）。
    ///
    /// 错误条件：越界（Spec）。
    pub fn global_head_of(&self, rank: usize, local: usize) -> Result<usize> {
        if rank >= 4 || local >= self.heads_per_rank() {
            return Err(Error::spec(format!(
                "RingKvPlan: (rank {rank}, local {local}) 越界（每卡 {} 头）",
                self.heads_per_rank()
            )));
        }
        Ok(rank * self.heads_per_rank() + local)
    }

    /// 每卡单次跳动的消息字节：1/4 头部分 = m（f32）+ l（f32）
    /// + o（f16），各 `T × H/4`（o 为 `T × H/4 × head_dim`）。
    pub fn hop_message_bytes(&self) -> usize {
        let per_head_tokens = self.tokens * self.heads_per_rank();
        per_head_tokens * 4 + per_head_tokens * 4 + per_head_tokens * self.head_dim * 2
    }

    /// 每卡环形交换总字节：3 跳 × 单跳消息（每卡收发 3 次 × 1/4 头部分）。
    pub fn comm_bytes_per_rank(&self) -> usize {
        3 * self.hop_message_bytes()
    }
}

/// 单卡某 1/4 头的局部 softmax 部分。
///
/// 长度（行主序，token × 本地头）：`m`/`l` 为 `T × H/4`，`o` 为
/// `T × H/4 × head_dim`。定义（与稠密注意力一致）：对头 h、token t，
/// `s = q·k / √D`：`m = max_i s[t,i]`，`l = Σ_i exp(s[t,i] − m)`，
/// `o = Σ_i exp(s[t,i] − m)·v[i]`（未除 l 的加权和）。
#[derive(Clone, Debug)]
pub struct RingPartial {
    pub m: Vec<f32>,
    pub l: Vec<f32>,
    pub o: Vec<f32>,
}

/// 环形在线归并
///
/// $$
/// \tilde o_{t,h} = \frac{\sum_j e^{m_j - M} o_j}{\sum_j e^{m_j - M} l_j},
/// \quad M = \max_j m_j
/// $$
///
/// （`o_j` 为 `RingPartial` 的未归一加权和；若各卡 `o_j` 先归一为
/// `o_j/l_j`，本式等价于 $\sum_j l_j e^{m_j-M} o_j / \sum_j l_j e^{m_j-M}$。
/// 单段情形（仅属主组非零）重缩放因子约去，结果 = 属主组 `o/l`。）
/// j 遍历四卡（四组头）；头 h 属主 rank `h/(H/4)`，其余卡该头部分为
/// `l = 0`（交换后每卡拿到全部四组部分，非属主组 l=0 不影响归并）。
/// 分母为 0（所有 `l_j = 0`）时该头输出 0。
///
/// 形状：输出 `T × H × head_dim` f32（行主序，头序全局）。
/// 所有权：输入只读，输出为新分配。
/// 错误条件：长度与 (T, H, head_dim) 不符（Shape）。
pub fn ring_online_merge(
    partials: [RingPartial; 4],
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    if heads % 4 != 0 {
        return Err(Error::shape(format!(
            "ring_online_merge: 头数 {heads} 不能被 4 整除"
        )));
    }
    let hpr = heads / 4;
    let n = tokens * hpr;
    let no = n * head_dim;
    for j in 0..4 {
        if partials[j].m.len() != n || partials[j].l.len() != n || partials[j].o.len() != no {
            return Err(Error::shape(format!(
                "ring_online_merge: rank {j} 部分长度 (m={}, l={}, o={}) 与 T×H/4[={n}] / T×H/4×D[={no}] 不符",
                partials[j].m.len(),
                partials[j].l.len(),
                partials[j].o.len()
            )));
        }
    }
    let mut out = vec![0.0f32; tokens * heads * head_dim];
    for t in 0..tokens {
        for h in 0..heads {
            let local = h % hpr;
            let row = t * hpr + local;
            let m_max = partials[0].m[row]
                .max(partials[1].m[row])
                .max(partials[2].m[row])
                .max(partials[3].m[row]);
            let mut num = vec![0.0f32; head_dim];
            let mut den = 0.0f32;
            for j in 0..4 {
                // 非属主组 l = 0，分子/分母自然为 0；属主组正常参与。
                // o_j 未归一（Σ exp(s−m_j)·v）：分子为按段最大值重缩放的
                // 加权和，分母为重缩放的 l，相除得归一化注意力。
                let rescale = (partials[j].m[row] - m_max).exp();
                den += rescale * partials[j].l[row];
                for d in 0..head_dim {
                    num[d] += rescale * partials[j].o[row * head_dim + d];
                }
            }
            if den > 0.0 {
                let inv = 1.0 / den;
                let o_row = &mut out[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
                for d in 0..head_dim {
                    o_row[d] = num[d] * inv;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::AbortFlag;
    use super::CollectivePayload;
    use crate::runtime::memory::DeviceSlice;

    #[test]
    fn abort_flag_starts_clean() {
        let flag = AbortFlag::new();
        assert!(flag.failed_rank().is_none());
    }

    #[test]
    fn abort_flag_first_failure_wins() {
        let flag = AbortFlag::new();
        assert!(flag.mark_failed(2));
        assert!(!flag.mark_failed(0));
        assert_eq!(flag.failed_rank(), Some(2));
    }

    #[test]
    fn abort_flag_records_after_abort() {
        let flag = AbortFlag::new();
        flag.mark_failed(3);
        assert_eq!(flag.failed_rank(), Some(3));
    }

    /// 哑缓冲（主机测试用；不同 rank 指针不同，便于断言 rank 序）。
    fn dummy_view(rank: usize, bytes: usize) -> DeviceSlice {
        DeviceSlice::from_raw(
            (0x1000usize + rank * 0x1000) as *const std::ffi::c_void,
            bytes,
            std::ptr::null_mut(),
        )
    }

    /// 集合负载：tag 固定值、主尺寸取值、as_sum 仅 Sum 为 Some。
    #[test]
    fn collective_payload_tag_and_dimensions() {
        let buf = dummy_view(0, 128);
        let sum = CollectivePayload::Sum { buf, count: 64 };
        assert_eq!(sum.tag(), 0);
        assert_eq!(sum.primary_count(), 64, "Sum 主尺寸 = 元素数");
        match sum.as_sum() {
            Some((b, c)) => {
                assert_eq!(b.len(), 128, "as_sum 应回传 Sum 缓冲");
                assert_eq!(c, 64, "as_sum 应回传 Sum 元素数");
            }
            None => panic!("Sum 负载 as_sum 不得为 None"),
        }

        let rs = CollectivePayload::ReduceScatter {
            local_segs: [
                dummy_view(1, 32),
                dummy_view(2, 32),
                dummy_view(3, 32),
                dummy_view(4, 32),
            ],
            scratch: dummy_view(5, 32),
            seg_bytes: 32,
        };
        assert_eq!(rs.tag(), 1);
        assert_eq!(rs.primary_count(), 32, "RS 主尺寸 = 行段字节");
        assert!(rs.as_sum().is_none());

        let ag = CollectivePayload::AllGather {
            send: dummy_view(6, 32),
            recv: dummy_view(7, 128),
            send_count: 16,
        };
        assert_eq!(ag.tag(), 2);
        assert_eq!(ag.primary_count(), 16, "AG 主尺寸 = 发送元素数");
        assert!(ag.as_sum().is_none());

        let ring = CollectivePayload::RingExchange {
            m: std::array::from_fn(|slot| dummy_view(8 + slot, 8)),
            l: std::array::from_fn(|slot| dummy_view(12 + slot, 8)),
            o: std::array::from_fn(|slot| dummy_view(16 + slot, 8)),
            m_bytes: 8,
            l_bytes: 8,
            o_bytes: 8,
        };
        assert_eq!(ring.tag(), 3);
        assert_eq!(ring.primary_count(), 8, "Ring 主尺寸 = m 槽位字节");
        assert!(ring.as_sum().is_none());
    }
}
