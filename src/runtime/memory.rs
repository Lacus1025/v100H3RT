//! 显存生命周期。
//!
//! 三层结构：
//! - `ArenaPlan`：纯主机侧的布局计划（永远可编译、可单测）。记录每个张量
//!   的形状、每元素字节、16 字节对齐后的字节数与累计偏移。
//! - `DeviceBuf`：会话显存指针的所有者（sm70）。分配失败时错误里带本次
//!   申请量；安全接口额外校验长度与所属设备。
//! - `Arena`：一次大块分配 + 按计划切出的子视图（sm70）。阶段开始时
//!   分配、阶段结束时释放；热路径（每层迭代）禁止新增分配。
//!
//! 跨流复用协议：张量在流 A 上的最后一次消费记录 `Fence`，之后任何流 B
//! 写同一地址前必须 `fence.wait(stream B)`（等待最后消费者）。事件本身
//! 不拷贝数据，只保证顺序，避免每层全设备同步。

use std::ffi::c_void;

use crate::error::{Error, Result};

use super::ffi::align16;
use super::ffi::bindings::OnecatSession;
#[cfg(feature = "sm70")]
use super::ffi::bindings::OnecatStream;
use super::ffi::check_dims;
#[cfg(feature = "sm70")]
use super::ffi::expect_len;

/// 布局计划中的一个张量条目。
#[derive(Debug, Clone)]
pub struct ArenaEntry {
    /// 张量名（诊断用）。
    pub name: String,
    /// 形状（行主序维度）。
    pub shape: Vec<usize>,
    /// 每元素字节数（FP16 为 2）。
    pub bytes_per_elem: usize,
    /// 未对齐字节数。
    pub raw_bytes: usize,
    /// 16 字节对齐后字节数。
    pub aligned_bytes: usize,
    /// 在大块内的字节偏移（已对齐）。
    pub offset: usize,
}

/// 主机侧显存布局计划。
///
/// 形状/布局：条目按追加顺序排布，偏移 16 字节对齐；`total_bytes` 为
/// 对应一次大块分配的字节数。单位：字节。
/// 所有权：纯数据，可跨线程共享。
/// 错误条件：空形状、含 0 维、字节数溢出。
#[derive(Debug, Clone, Default)]
pub struct ArenaPlan {
    entries: Vec<ArenaEntry>,
    total_bytes: usize,
}

impl ArenaPlan {
    /// 新建空计划。
    pub fn new() -> Self {
        Self::default()
    }

    /// 追加一个张量条目，返回条目下标。
    ///
    /// 形状/布局：`shape` 行主序；`bytes_per_elem` 为元素字节。
    /// 错误条件：见结构体文档。
    pub fn add(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        bytes_per_elem: usize,
    ) -> Result<usize> {
        let name = name.into();
        if bytes_per_elem == 0 {
            return Err(Error::shape(format!("{name:?}: 每元素字节数为 0")));
        }
        let raw_bytes = check_dims(&name, &shape, bytes_per_elem)?;
        let aligned_bytes = align16(raw_bytes);
        if self.total_bytes.checked_add(aligned_bytes).is_none() {
            return Err(Error::shape(format!("{name}: 计划总字节溢出")));
        }
        let offset = self.total_bytes;
        self.total_bytes += aligned_bytes;
        self.entries.push(ArenaEntry {
            name,
            shape,
            bytes_per_elem,
            raw_bytes,
            aligned_bytes,
            offset,
        });
        Ok(self.entries.len() - 1)
    }

    /// 为不同时存活的张量登记已有槽内的视图，offset 单位字节。
    /// 仅供已按流顺序核对读写生存期的调度器；越界或非 16 字节对齐时报错。
    #[cfg(any(test, feature = "sm70"))]
    pub(crate) fn alias(
        &mut self,
        name: String,
        shape: Vec<usize>,
        bpe: usize,
        parent: usize,
        offset: usize,
    ) -> Result<()> {
        let src = self
            .entries
            .get(parent)
            .ok_or_else(|| Error::shape("工作区来源槽越界"))?;
        let raw_bytes = check_dims(&name, &shape, bpe)?;
        if bpe == 0
            || offset % 16 != 0
            || offset
                .checked_add(raw_bytes)
                .is_none_or(|end| end > src.raw_bytes)
        {
            return Err(Error::shape(format!("{name} 工作区偏移或容量错误")));
        }
        self.entries.push(ArenaEntry {
            name,
            shape,
            bytes_per_elem: bpe,
            raw_bytes,
            aligned_bytes: align16(raw_bytes),
            offset: src.offset + offset,
        });
        Ok(())
    }

    /// 条目数量。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 取条目。
    pub fn entry(&self, idx: usize) -> &ArenaEntry {
        &self.entries[idx]
    }

    /// 大块总字节数（一次分配量）。
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

/// 显存的非拥有视图（指针 + 长度 + 所属会话）。
///
/// 形状/布局：连续字节区间，行主序解释由调用方负责。单位：字节。
/// 所有权：不拥有内存，生命周期必须不超过来源分配。
/// 错误条件：无（构造即视图；长度/设备校验发生在算子入口）。
#[derive(Copy, Clone, Debug)]
pub struct DeviceSlice {
    ptr: *const c_void,
    len: usize,
    session: OnecatSession,
}

unsafe impl Send for DeviceSlice {}
unsafe impl Sync for DeviceSlice {}

impl DeviceSlice {
    /// 由裸指针构造视图（runtime 内部使用；算子入口会再校验长度）。
    pub const fn from_raw(ptr: *const c_void, len: usize, session: OnecatSession) -> Self {
        Self { ptr, len, session }
    }

    /// 只读指针。
    pub const fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    /// 可写指针（调用方保证同一时刻只有一个流在写）。
    pub const fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    /// 字节长度。
    pub const fn len(&self) -> usize {
        self.len
    }

    /// 所属会话（即所属设备）。
    pub const fn session(&self) -> OnecatSession {
        self.session
    }
}

/// 校验一组视图都属于同一会话（同一设备）。
pub fn same_device(view: &[DeviceSlice]) -> Result<()> {
    if let Some(first) = view.first() {
        let session = first.session();
        if view.iter().all(|s| s.session() == session) {
            Ok(())
        } else {
            Err(Error::device("同一算子的张量必须来自同一设备（会话）"))
        }
    } else {
        Ok(())
    }
}

/// 会话显存的所有者。
///
/// 形状/布局：连续字节区间。单位：字节。
/// 所有权：独占一个 `vram_alloc` 分配；Drop 时 `vram_free`（会话销毁前）。
/// 错误条件：库返回非 OK（显存不足时错误带本次申请量）。
#[cfg(feature = "sm70")]
pub struct DeviceBuf {
    ptr: *mut c_void,
    len: usize,
    session: OnecatSession,
}

#[cfg(feature = "sm70")]
unsafe impl Send for DeviceBuf {}

#[cfg(feature = "sm70")]
impl DeviceBuf {
    /// 分配 `bytes` 字节显存（库返回 2 字节对齐以上地址；16 字节由调用方
    /// 通过 `Arena` 的偏移保证子视图对齐）。
    ///
    /// 注意：`vram_alloc` 的对齐保证未与实物核对，需要 16 字节对齐的子视图
    /// 一律走 `Arena`（偏移按 16 字节排布）；单独分配后直接作为 SDPA 四
    /// 指针使用的场景在验证。
    ///
    /// 形状/布局：连续 `bytes` 字节。单位：字节。
    /// 所有权：本结构独占分配，`session` 只需比它活得更久。
    /// 错误条件：库返回非 OK（错误带申请量）。
    pub fn alloc(session: OnecatSession, bytes: usize) -> Result<Self> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let status = unsafe { super::ffi::c::onecat_vram_alloc(session, bytes, &mut ptr) };
        if !status.is_ok() {
            return Err(super::ffi::status_error(
                status,
                &format!("显存分配失败（本次申请 {bytes} 字节）"),
            ));
        }
        Ok(Self {
            ptr,
            len: bytes,
            session,
        })
    }

    /// 取非拥有视图。
    pub const fn view(&self) -> DeviceSlice {
        DeviceSlice::from_raw(self.ptr, self.len, self.session)
    }

    /// 只读指针。
    pub const fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    /// 可写指针。
    pub const fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// 字节长度。
    pub const fn len(&self) -> usize {
        self.len
    }

    /// 所属会话。
    pub const fn session(&self) -> OnecatSession {
        self.session
    }
}

#[cfg(feature = "sm70")]
impl Drop for DeviceBuf {
    /// 逆序释放：先于所属会话销毁；同一指针无其他引用（Rust 独占语义）。
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe { super::ffi::c::onecat_vram_free(self.session, self.ptr) };
        }
    }
}

/// 一次大块分配 + 计划子视图。
///
/// 形状/布局：`plan` 决定的条目偏移。单位：字节。
/// 所有权：独占整块显存；`slice` 视图不得比本结构活得久。
/// 错误条件：整块分配失败（错误带申请量与计划总字节）。
#[cfg(feature = "sm70")]
pub struct Arena {
    base: DeviceBuf,
    plan: ArenaPlan,
}

#[cfg(feature = "sm70")]
impl Arena {
    /// 按计划在会话上一次性分配整块显存。
    ///
    /// 错误条件：计划总字节为 0 或库返回非 OK。
    pub fn alloc_from(plan: ArenaPlan, session: OnecatSession) -> Result<Self> {
        let total = plan.total_bytes();
        if total == 0 {
            return Err(Error::shape("Arena: 计划为空，无字节可分配"));
        }
        let base = DeviceBuf::alloc(session, total)?;
        let plan_bytes = plan.total_bytes();
        debug_assert_eq!(base.len(), plan_bytes);
        Ok(Self { base, plan })
    }

    /// 计划总字节（= 本次申请量）。
    pub fn total_bytes(&self) -> usize {
        self.plan.total_bytes()
    }

    /// 取条目视图。
    ///
    /// 错误条件：下标越界。
    pub fn slice(&self, idx: usize) -> Result<DeviceSlice> {
        let entry = self
            .plan
            .entries
            .get(idx)
            .ok_or_else(|| Error::shape(format!("Arena: 条目 {idx} 越界")))?;
        let ptr = self.base.as_ptr() as usize + entry.offset;
        Ok(DeviceSlice::from_raw(
            ptr as *const c_void,
            entry.raw_bytes,
            self.base.session(),
        ))
    }

    /// 所属会话。
    pub fn session(&self) -> OnecatSession {
        self.base.session()
    }

    /// 整块指针（调试用）。
    pub fn as_ptr(&self) -> *const c_void {
        self.base.as_ptr()
    }
}

/// 主机 -> 设备异步拷贝（拷贝流上）。
///
/// 形状/布局：`src` 全部字节拷入 `dst` 前缀。单位：字节。
/// 所有权：不转移；完成后源主机内存可立即复用（流序由调用方保证）。
/// 错误条件：长度不符；库返回非 OK。
#[cfg(feature = "sm70")]
pub fn copy_h2d(dst: &DeviceSlice, src: &[u8], stream: OnecatStream) -> Result<()> {
    expect_len(src.len(), dst.len(), "copy_h2d")?;
    let status = unsafe {
        super::ffi::c::onecat_memcpy_h2d_async(
            dst.as_mut_ptr(),
            src.as_ptr() as *const c_void,
            src.len(),
            stream,
        )
    };
    if !status.is_ok() {
        return Err(super::ffi::status_error(
            status,
            &format!("copy_h2d（{} 字节）", src.len()),
        ));
    }
    Ok(())
}

/// 设备 -> 主机异步拷贝（拷贝流上）。
///
/// 错误条件：长度不符；库返回非 OK。
#[cfg(feature = "sm70")]
pub fn copy_d2h(dst: &mut [u8], src: &DeviceSlice, stream: OnecatStream) -> Result<()> {
    expect_len(dst.len(), src.len(), "copy_d2h")?;
    let status = unsafe {
        super::ffi::c::onecat_memcpy_d2h_async(
            dst.as_mut_ptr() as *mut c_void,
            src.as_ptr(),
            dst.len(),
            stream,
        )
    };
    if !status.is_ok() {
        return Err(super::ffi::status_error(
            status,
            &format!("copy_d2h（{} 字节）", dst.len()),
        ));
    }
    Ok(())
}

/// 设备 -> 设备异步拷贝（同会话，任意流）。
///
/// 错误条件：长度不符；两个视图不同设备；库返回非 OK。
#[cfg(feature = "sm70")]
pub fn copy_d2d(dst: &DeviceSlice, src: &DeviceSlice, stream: OnecatStream) -> Result<()> {
    expect_len(dst.len(), src.len(), "copy_d2d")?;
    same_device(&[*dst, *src])?;
    let status = unsafe {
        super::ffi::c::onecat_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), dst.len(), stream)
    };
    if !status.is_ok() {
        return Err(super::ffi::status_error(
            status,
            &format!("copy_d2d（{} 字节）", dst.len()),
        ));
    }
    Ok(())
}

#[test]
fn arena_alias_checks_offsets_without_increasing_peak() {
    let mut plan = ArenaPlan::new();
    plan.add("hidden", vec![7, 64], 2).unwrap();
    let norm = plan.add("norm", vec![7, 3 * 16], 2).unwrap();
    let before = plan.total_bytes();
    for i in 0..3 {
        plan.alias(format!("qkv{i}"), vec![7, 16], 2, norm, i * 224)
            .unwrap();
        assert_eq!(plan.entry(2 + i).offset, plan.entry(norm).offset + i * 224);
    }
    for offset in [1, 464, usize::MAX - 15] {
        assert!(
            plan.alias("invalid".into(), vec![7, 16], 2, norm, offset)
                .is_err()
        );
    }
    assert_eq!(plan.len(), 5);
    assert_eq!(plan.total_bytes(), before);
}
