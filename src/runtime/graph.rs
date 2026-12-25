//! 固定形状 CUDA Graph 捕获。
//!
//! 功能：
//! - `GraphShape` / `GraphPlan` / `Generation`：纯主机计划（形状键、捕获
//!   段、外置参数表、适配器代次计数）；
//! - `GraphCache`（sm70）：1CatRT 固定桶 graph 缓存 API 的安全封装。
//!
//! 约束：
//! - **先只捕获无通信的计算段**（如 refiner 段、单层计算段）：捕获期间
//!   worker 不得调用 rendezvous——集合通信的 driver 提交在图外，锁步协议
//!   不能进图。
//! - 重建触发：形状键变化、外置参数槽地址变化、适配器代次变化。本模块
//!   只定义代次计数接口（`Generation::bump`），不依赖 lora 模块。
//! - 库内部完成 `cudaStreamBeginCapture(Relaxed)`/`EndCapture`/
//!   `InstantiateWithFlags`（2026-12-25 只读核对 `graph_cache.cpp`，
//!   `bucket_key` 为 u64，重复 key 覆盖实例）；捕获必须用非默认流。
//! - 形状键用 FNV-1a 64（本项目自实现，无外部 crate）。
//! - GPU 捕获、实例化与重放需在目标机验证；`record` 失败时结束捕获，
//!   同 key 的实例需重新捕获覆盖。
//!   核对。

#[cfg(feature = "sm70")]
use crate::error::{Error, Result};

#[cfg(feature = "sm70")]
use super::ffi::bindings::{OnecatGraphCache, OnecatSession, OnecatStream};
#[cfg(feature = "sm70")]
use super::ffi::c;
#[cfg(feature = "sm70")]
use super::ffi::status_error;

/// FNV-1a 64 位哈希（形状键用；无外部 crate）。
pub fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

/// 形状键材料。
///
/// 形状/布局：无（标量集合）。单位：元素数/网格维数。
/// 所有权：纯数据（Copy）。
/// 错误条件：无（键推导纯函数）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphShape {
    pub tokens: usize,
    pub heads: usize,
    pub ffn: usize,
    /// 空间/时间网格（latent 帧×高×宽的 patch 网格）。
    pub grid: [usize; 3],
}

impl GraphShape {
    /// 形状键（u64，直接作 `bucket_key`）：FNV-1a 64，按固定字段序
    /// 追加小端字节（tokens, heads, ffn, grid[0..3]）。
    pub fn shape_key(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for value in [
            self.tokens,
            self.heads,
            self.ffn,
            self.grid[0],
            self.grid[1],
            self.grid[2],
        ] {
            hash = fnv1a64(hash, &(value as u64).to_le_bytes());
        }
        hash
    }
}

/// 外置参数槽：不烤进图、每次 launch 前由调用方填充的值。
///
/// 形状：名字（诊断）+ 当前设备地址。单位：地址为字节偏移。
/// 所有权：纯数据（Copy）。
/// 错误条件：无。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamRef {
    pub name: &'static str,
    /// 当前设备地址（变化即触发重建）。
    pub address: usize,
}

/// 固定形状图计划。
///
/// 形状/布局：`shape_key` 为桶键；`capture_segment` 标记捕获段（诊断）；
/// `external_params` 为外置参数表。单位：无。
/// 所有权：纯数据。
/// 错误条件：无（构造纯函数）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphPlan {
    pub shape_key: u64,
    pub capture_segment: &'static str,
    pub external_params: Vec<ParamRef>,
}

impl GraphPlan {
    /// 由形状与捕获段名建计划（外置参数表初始为空）。
    pub fn new(shape: &GraphShape, capture_segment: &'static str) -> Self {
        Self {
            shape_key: shape.shape_key(),
            capture_segment,
            external_params: Vec::new(),
        }
    }

    /// 追加一个外置参数槽。
    pub fn with_param(mut self, name: &'static str, address: usize) -> Self {
        self.external_params.push(ParamRef { name, address });
        self
    }

    /// 以 tag（如 layer×2+segment）混入桶键：FNV-1a 64 追加 8 字节小端，
    /// 保证同一形状下不同层/捕获段拥有独立 bucket_key。
    pub fn tagged(mut self, tag: u64) -> Self {
        self.shape_key = fnv1a64(self.shape_key, &tag.to_le_bytes());
        self
    }

    /// 不消耗 self 的桶键混合（键诊断/单测用）。
    pub fn key_with_tag(shape_key: u64, tag: u64) -> u64 {
        fnv1a64(shape_key, &tag.to_le_bytes())
    }
}

/// 适配器代次计数（lora `refiner_generation` 思想；不依赖 lora 模块）。
///
/// 切换适配器/强度时 `bump` 一次；与缓存代次不等即触发重建。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Generation {
    count: u64,
}

impl Generation {
    /// 新建（代次 0）。
    pub fn new() -> Self {
        Self { count: 0 }
    }

    /// 代次 +1（适配器变化时）。
    pub fn bump(&mut self) {
        self.count += 1;
    }

    /// 当前代次值。
    pub const fn value(&self) -> u64 {
        self.count
    }
}

/// 重建触发原因。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebuildReason {
    /// 形状键变化（T/heads/ffn/grid 任一变化）。
    ShapeChanged,
    /// 外置参数表（名字或地址）变化。
    ParamAddressChanged,
    /// 适配器代次变化。
    GenerationChanged,
}

impl GraphPlan {
    /// 与已缓存计划比对：需要重建时返回原因（优先级：形状 → 参数 → 代次）。
    pub fn needs_rebuild(
        &self,
        cached: &GraphPlan,
        generation: &Generation,
        cached_generation: u64,
    ) -> Option<RebuildReason> {
        if self.shape_key != cached.shape_key {
            Some(RebuildReason::ShapeChanged)
        } else if self.external_params != cached.external_params {
            Some(RebuildReason::ParamAddressChanged)
        } else if generation.value() != cached_generation {
            Some(RebuildReason::GenerationChanged)
        } else {
            None
        }
    }
}

/// 固定桶 graph 缓存（sm70）：封装 1CatRT `OnecatGraphCache`。
///
/// 形状/布局：无（句柄 + 库内桶表）。单位：无。
/// 所有权：独占一个缓存；桶内实例随缓存释放。捕获段内**不得包含通信**
///（见模块约束）；捕获必须在非默认流上。
/// 错误条件：库返回非 OK（`record` 回调错误原样返回）。
#[cfg(feature = "sm70")]
#[derive(Debug)]
pub struct GraphCache {
    cache: OnecatGraphCache,
}

#[cfg(feature = "sm70")]
impl GraphCache {
    /// 在会话上建缓存。
    pub fn new(session: OnecatSession) -> Result<Self> {
        let mut cache: OnecatGraphCache = std::ptr::null_mut();
        let status = unsafe { c::onecat_graph_cache_create(session, &mut cache) };
        if !status.is_ok() {
            return Err(status_error(status, "graph 缓存创建"));
        }
        if cache.is_null() {
            return Err(Error::device("graph 缓存创建成功但返回空句柄"));
        }
        Ok(Self { cache })
    }

    /// 捕获一个**无通信**计算段：`begin_capture` → `record()`（回调把该段
    /// 计算入队到 `stream`）→ `end_capture(shape_key)`。重复 shape_key 覆盖
    /// 旧实例。
    ///
    /// `record` 失败时仍以同一 key 结束捕获（库要求 end 与 begin 配对，
    /// 否则流卡在捕获模式）；此时桶内实例不完整，调用方必须重捕覆盖，
    /// 不得直接 launch。
    pub fn capture(
        &self,
        stream: OnecatStream,
        plan: &GraphPlan,
        record: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let status = unsafe { c::onecat_graph_begin_capture(self.cache, stream) };
        if !status.is_ok() {
            return Err(status_error(status, "graph begin capture"));
        }
        let record_result = record();
        let end_status = unsafe { c::onecat_graph_end_capture(self.cache, plan.shape_key, stream) };
        if let Err(err) = record_result {
            return Err(err);
        }
        if !end_status.is_ok() {
            return Err(status_error(end_status, "graph end capture/实例化"));
        }
        Ok(())
    }

    /// 桶内是否已有该形状键的实例。
    pub fn has(&self, plan: &GraphPlan) -> bool {
        unsafe { c::onecat_graph_has(self.cache, plan.shape_key) }
    }

    /// 在 `stream` 上重放已捕获的段（形状键未命中时库报错）。
    pub fn launch(&self, plan: &GraphPlan, stream: OnecatStream) -> Result<()> {
        let status = unsafe { c::onecat_graph_launch(self.cache, plan.shape_key, stream) };
        if !status.is_ok() {
            return Err(status_error(status, "graph launch（形状键未命中或库错误）"));
        }
        Ok(())
    }

    /// 桶内实例数（诊断/报告用）。
    pub fn count(&self) -> u32 {
        unsafe { c::onecat_graph_count(self.cache) }
    }
}

#[cfg(feature = "sm70")]
impl Drop for GraphCache {
    fn drop(&mut self) {
        if !self.cache.is_null() {
            unsafe { c::onecat_graph_cache_destroy(self.cache) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FNV-1a 64 固定值与链式性质：seed 0 下 "a" = 0x610000000A4D3；
    /// 分段追加与一次追加同值。
    #[test]
    fn fnv1a64_pins() {
        assert_eq!(fnv1a64(0, b""), 0);
        assert_eq!(fnv1a64(0, b"a"), 0x6100_0000_a4d3);
        let seed = 0xcbf2_9ce4_8422_2325u64;
        assert_eq!(
            fnv1a64(fnv1a64(seed, b"ab"), b"cd"),
            fnv1a64(seed, b"abcd"),
            "分段 FNV 必须等于一次 FNV"
        );
    }

    /// shape_key：同形状确定、异形状不同（逐字段敏感）。
    #[test]
    fn shape_key_deterministic_and_distinct() {
        let shape = GraphShape {
            tokens: 32768,
            heads: 56,
            ffn: 14336,
            grid: [4, 22, 44],
        };
        assert_eq!(shape.shape_key(), shape.shape_key());
        for mut other in [shape, shape, shape, shape] {
            let base = other.shape_key();
            other.tokens += 1;
            assert_ne!(other.shape_key(), base, "tokens 变化必须改键");
            other = shape;
            other.heads += 1;
            assert_ne!(other.shape_key(), base, "heads 变化必须改键");
            other = shape;
            other.ffn += 1;
            assert_ne!(other.shape_key(), base, "ffn 变化必须改键");
            other = shape;
            other.grid[0] += 1;
            assert_ne!(other.shape_key(), base, "grid 变化必须改键");
        }
    }

    /// tagged：不同层/段 tag 混出不同桶键，且与 key_with_tag 一致；
    /// 不污染原计划键。
    #[test]
    fn tagged_bucket_keys_distinct() {
        let shape = GraphShape {
            tokens: 1024,
            heads: 4,
            ffn: 64,
            grid: [1, 2, 3],
        };
        let base_key = shape.shape_key();
        let plan = GraphPlan::new(&shape, "layer_seg_a");
        assert_eq!(plan.shape_key, base_key, "new() 保持形状键");
        assert_eq!(
            plan.tagged(7).shape_key,
            GraphPlan::key_with_tag(base_key, 7),
        );
        assert_ne!(
            GraphPlan::new(&shape, "layer_seg_a").tagged(7).shape_key,
            base_key,
        );
        assert_ne!(
            GraphPlan::new(&shape, "layer_seg_a").tagged(7).shape_key,
            GraphPlan::new(&shape, "layer_seg_a").tagged(8).shape_key,
            "同形状不同层/段必须不同桶键"
        );
        // 不同捕获段名不参与桶键（段区分只靠 tag）：同名同 tag 同键。
        assert_eq!(
            GraphPlan::new(&shape, "layer_seg_a").tagged(1).shape_key,
            GraphPlan::new(&shape, "layer_seg_b").tagged(1).shape_key,
        );
    }
}
