//! 设备所有权。
//!
//! `RankContext`：每个工作线程绑定一个逻辑 rank（0..3），创建一个 1CatRT
//! 会话并持有会话内置的 compute/copy/comm 三条流。
//!
//! 约束：
//! - `CUDA_VISIBLE_DEVICES` 由调用方显式传入/设置；本模块不检查、不终止、
//!   不驱逐其他用户的 GPU 进程，不替用户调度显卡。
//! - `device_id` 是调用方在当前可见设备集合内的序号（0 起）。
//! - 会话绑定创建它的线程（`session_bind_thread`），故 `RankContext`
//!   不实现 `Send`：rank 之间传递数据走显存与通信端点，不走句柄。
//! - 释放逆序：先同步三条流（尽力而为，忽略错误），再销毁会话；
//!   会话销毁时其内置流随之释放。

#[cfg(feature = "sm70")]
use super::ffi::bindings::{OnecatSession, OnecatStream};
#[cfg(feature = "sm70")]
use super::ffi::c;
#[cfg(feature = "sm70")]
use super::ffi::status_error;
#[cfg(feature = "sm70")]
use crate::error::{Error, Result};

/// 一个 rank 的设备上下文。
///
/// 形状：无（句柄集合）。单位：无。所有权：独占会话及其内置流。
/// 错误条件：会话创建或线程绑定失败。
#[cfg(feature = "sm70")]
pub struct RankContext {
    rank: usize,
    session: OnecatSession,
    compute: OnecatStream,
    copy: OnecatStream,
    comm: OnecatStream,
}

#[cfg(feature = "sm70")]
impl RankContext {
    /// 为逻辑 rank 创建会话并取内置流。
    ///
    /// 形状/布局：无。单位：`device_id` 为可见设备序号。
    /// 所有权：本结构独占 `session`。
    /// 错误条件：`rank >= 4`（规格错误）；库返回非 OK（设备错误）。
    pub fn new(rank: usize, device_id: i32) -> Result<Self> {
        if rank >= super::ffi::WORLD_SIZE {
            return Err(Error::spec(format!("rank {rank} 超出 TP4 范围 0..4")).with_rank(rank));
        }
        let mut session: OnecatSession = std::ptr::null_mut();
        let status = unsafe { c::onecat_session_create(device_id, &mut session) };
        if !status.is_ok() {
            return Err(status_error(
                status,
                &format!("rank {rank} 创建会话（device_id {device_id}）"),
            )
            .with_rank(rank));
        }
        let status = unsafe { c::onecat_session_bind_thread(session) };
        if !status.is_ok() {
            unsafe { c::onecat_session_destroy(session) };
            return Err(status_error(status, &format!("rank {rank} 会话绑定线程")).with_rank(rank));
        }
        let compute = unsafe { c::onecat_session_compute_stream(session) };
        let copy = unsafe { c::onecat_session_copy_stream(session) };
        let comm = unsafe { c::onecat_session_comm_stream(session) };
        Ok(Self {
            rank,
            session,
            compute,
            copy,
            comm,
        })
    }

    /// 逻辑 rank（0..3）。
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// 会话句柄（仅用于资源创建；生命周期以本结构为准）。
    pub fn session(&self) -> OnecatSession {
        self.session
    }

    /// 计算流：GEMM、归一化、注意力、FFN 等提交到此。
    pub const fn compute_stream(&self) -> OnecatStream {
        self.compute
    }

    /// 拷贝流：主机与设备间传输提交到此。
    pub const fn copy_stream(&self) -> OnecatStream {
        self.copy
    }

    /// 通信流：all-reduce 等集合通信提交到此。
    pub const fn comm_stream(&self) -> OnecatStream {
        self.comm
    }

    /// 同步三条流（阶段边界或测试用；不做全设备同步）。
    pub fn sync(&self) -> Result<()> {
        for (stream, name) in [
            (self.compute, "compute"),
            (self.copy, "copy"),
            (self.comm, "comm"),
        ] {
            let status = unsafe { c::onecat_stream_sync(stream) };
            if !status.is_ok() {
                return Err(
                    status_error(status, &format!("rank {} 同步 {name} 流", self.rank))
                        .with_rank(self.rank),
                );
            }
        }
        Ok(())
    }
}

#[cfg(feature = "sm70")]
impl Drop for RankContext {
    /// 逆序释放：先尽力同步三条流（异步工作结束后再销毁会话），再销毁会话。
    fn drop(&mut self) {
        let _ = self.sync();
        unsafe { c::onecat_session_destroy(self.session) };
    }
}
