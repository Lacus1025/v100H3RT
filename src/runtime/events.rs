//! 流依赖。
//!
//! `Fence`：一个带计时的 CUDA event，用于跨流排序与计时。
//! `Timer`：成对 Fence，`start/stop` 在流上记录，`elapsed_us` 读耗时。
//!
//! 语义：
//! - `record(stream)`：在该流当前位置打点，之后同流工作天然晚于打点。
//! - `wait(stream)`：让 `stream` 等待打点完成；用于跨流复用显存——
//!   等待“最后消费者”的打点，而不是全设备同步。
//! - 计时用 event（库 event 均按 `enable_timing=true` 创建）；
//!   `elapsed_us` 只同步结束事件，不牵连其他流。
//!
//! 生命周期：事件隶属创建它的会话，Drop 时先尽力同步再销毁（先于会话释放）。

#[cfg(feature = "sm70")]
use super::ffi::bindings::{OnecatEvent, OnecatSession, OnecatStream};
#[cfg(feature = "sm70")]
use super::ffi::c;
#[cfg(feature = "sm70")]
use super::ffi::status_error;
#[cfg(feature = "sm70")]
use crate::error::Result;

/// 一个流打点（event 包装）。
///
/// 形状：无。单位：无（`elapsed_us` 输出微秒）。
/// 所有权：独占 event，隶属创建它的会话（库无“事件所属会话”查询入口，
/// 故不保存会话句柄）；不实现 `Send`（与 `RankContext` 同线程语义，跨线程
/// 传递数据走显存不走句柄）。
/// 错误条件：库返回非 OK。
#[cfg(feature = "sm70")]
pub struct Fence {
    event: OnecatEvent,
}

#[cfg(feature = "sm70")]
impl Fence {
    /// 在会话上创建计时事件。
    pub fn new(session: OnecatSession) -> Result<Self> {
        let mut event: OnecatEvent = std::ptr::null_mut();
        let status = unsafe { c::onecat_event_create(session, true, &mut event) };
        if !status.is_ok() {
            return Err(status_error(status, "创建事件"));
        }
        Ok(Self { event })
    }

    /// 在 `stream` 当前位置打点。
    pub fn record(&self, stream: OnecatStream) -> Result<()> {
        let status = unsafe { c::onecat_event_record(self.event, stream) };
        if !status.is_ok() {
            return Err(status_error(status, "记录事件"));
        }
        Ok(())
    }

    /// 让 `stream` 等待本打点（跨流排序，非全设备同步）。
    pub fn wait(&self, stream: OnecatStream) -> Result<()> {
        let status = unsafe { c::onecat_stream_wait_event(stream, self.event) };
        if !status.is_ok() {
            return Err(status_error(status, "等待事件"));
        }
        Ok(())
    }

    /// CPU 等待打点完成（阶段边界用；会阻塞当前线程）。
    pub fn sync(&self) -> Result<()> {
        let status = unsafe { c::onecat_event_sync(self.event) };
        if !status.is_ok() {
            return Err(status_error(status, "同步事件"));
        }
        Ok(())
    }

    /// 非阻塞查询是否完成。
    pub fn is_ready(&self) -> Result<bool> {
        let mut ready = false;
        let status = unsafe { c::onecat_event_query(self.event, &mut ready) };
        if !status.is_ok() {
            return Err(status_error(status, "查询事件"));
        }
        Ok(ready)
    }

    /// 裸 event 句柄（`Timer` 内部使用）。
    pub(crate) const fn raw(&self) -> OnecatEvent {
        self.event
    }
}

#[cfg(feature = "sm70")]
impl Drop for Fence {
    /// 逆序释放：先尽力同步（忽略错误），再销毁事件；必须先于会话。
    fn drop(&mut self) {
        let _ = self.sync();
        unsafe { c::onecat_event_destroy(self.event) };
    }
}

/// 一对计时事件。
///
/// 单位：微秒（f32，库精度）。
/// 所有权：独占两个 event，隶属 `session`。
/// 错误条件：`elapsed_us` 在 stop 未完成前返回错误。
#[cfg(feature = "sm70")]
pub struct Timer {
    start: Fence,
    end: Fence,
    session: OnecatSession,
}

#[cfg(feature = "sm70")]
impl Timer {
    /// 在会话上创建。
    pub fn new(session: OnecatSession) -> Result<Self> {
        let start = Fence::new(session)?;
        let end = Fence::new(session)?;
        Ok(Self {
            start,
            end,
            session,
        })
    }

    /// 在 `stream` 打开始点。
    pub fn start(&self, stream: OnecatStream) -> Result<()> {
        self.start.record(stream)
    }

    /// 在 `stream` 打结束点。
    pub fn stop(&self, stream: OnecatStream) -> Result<()> {
        self.end.record(stream)
    }

    /// 读两次打点间的耗时（微秒）。会同步结束事件，不牵连其他流。
    pub fn elapsed_us(&self) -> Result<f32> {
        self.end.sync()?;
        let mut us = 0.0f32;
        let status =
            unsafe { c::onecat_event_elapsed_us(self.start.raw(), self.end.raw(), &mut us) };
        if !status.is_ok() {
            return Err(status_error(status, "读取事件耗时"));
        }
        Ok(us)
    }

    /// 所属会话。
    pub fn session(&self) -> OnecatSession {
        self.session
    }
}
