//! 位置缓存。
//!
//! 缓存位置网格、sin/cos、模态行索引与 cu_seqlens；键包含完整条件段、
//! 坐标和设备；时间相关值逐步更新。
//!
//! 设计（决策 D5）：
//! - `PositionKey { device_id, segments, grid, rope_half, modality_rows }`，
//!   手动实现 Hash/Eq（`ConditionSegmentKind` 经 match 转变体标签 u8，
//!   带索引参数（关键帧/参考编号）一并参与哈希，与 Eq 定义一致）。
//! - 条目分静态层与时间层：
//!   - 静态层（构建一次、命中复用、不随步骤重算）：
//!     `grid_coords` `[T, 3]` f32、`sin_cos` `[T, rope_half, 2]` f32
//!     （轴主序：3 坐标 × 频率数，每频率对存 [sin, cos]）、
//!     `cu_seqlens` `[0, T]` i32（设备端预置一次即可）；
//!   - 时间层：`time_rows` `[T]` u32（每 token 的 AdaLN 调制行，随步骤
//!     变化）、`time_coords` `[T]` f32（每 token 的时间坐标，滑窗等
//!     场景随步骤变化）；`update_time` 原地更新且 `generation += 1`。
//! - 键变化即整体失效：新键新条目，旧条目不并入（条目间互不引用）。
//! - `update_time` 未命中报 `Err`（须先 `get_or_build` 构建）。
//!
//! `T` 为条件段覆盖的总 token 数：段必须连续覆盖 `[0, T)`（允许零长段，
//! `T > 0`）；构建时校验 `modality_rows` 长度 = `T`。token 索引按行主序
//! （F 主、次 H、次 W）映射网格坐标；`T` 超过网格体积 `F·H·W` 时回绕
//! 旋转角与 `dit::layout::PackedLayout::rope_angles` 同式：
//! 坐标（f32）× 逆频率（f32），sin/cos 用 f32 计算。

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use crate::dit::layout::{ConditionSegment, ConditionSegmentKind};
use crate::error::{Error, Result};

/// 位置缓存键：完整条件段 + 坐标 + 设备（D5）。
///
/// - `device_id`：目标设备编号（调用方显式传 CUDA_VISIBLE_DEVICES，
///   设备不同即视为不同键）；
/// - `segments`：完整条件段列表（须连续覆盖 `[0, T)`）；
/// - `grid`：目标视频 latent 网格 `[F, H, W]`；
/// - `rope_half`：旋转前缀半维 = 3 × 频率数（`2·rope_half ≤ head_dim`）；
/// - `modality_rows`：每 token 的模态行索引（长度 = T）。
#[derive(Clone, Debug)]
pub struct PositionKey {
    pub device_id: i32,
    pub segments: Vec<ConditionSegment>,
    pub grid: [usize; 3],
    pub rope_half: usize,
    pub modality_rows: Vec<u32>,
}

impl PositionKey {
    /// 条件段覆盖的总 token 数（末段 end）。
    ///
    /// 错误条件：段列表为空；段不连续（首段 start ≠ 0 或相邻段错位）。
    pub fn total_tokens(&self) -> Result<usize> {
        if self.segments.is_empty() {
            return Err(Error::shape("PositionKey: 条件段为空，无法确定 token 数"));
        }
        let mut cursor = 0usize;
        for seg in &self.segments {
            if seg.start != cursor {
                return Err(Error::shape(format!(
                    "PositionKey: 条件段不连续覆盖 [0, T)：期望 start={cursor}，实际 start={}",
                    seg.start
                )));
            }
            cursor = seg.end;
        }
        Ok(cursor)
    }
}

/// 手动 Eq：逐字段比较；`ConditionSegmentKind` 直接走其派生 PartialEq
/// （含带索引参数的变体），与手动 Hash 的语义一致。
impl PartialEq for PositionKey {
    fn eq(&self, other: &Self) -> bool {
        self.device_id == other.device_id
            && self.segments == other.segments
            && self.grid == other.grid
            && self.rope_half == other.rope_half
            && self.modality_rows == other.modality_rows
    }
}

impl Eq for PositionKey {}

/// 手动 Hash：`ConditionSegmentKind` 经 match 转变体标签 u8（带索引参数
/// 一并参与哈希）+ start/end，再 hash 其余字段。
impl Hash for PositionKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.device_id.hash(state);
        for seg in &self.segments {
            let (tag, index) = match seg.kind {
                ConditionSegmentKind::Text => (0u8, 0usize),
                ConditionSegmentKind::KeyframeVideo(n) => (1, n),
                ConditionSegmentKind::KeyframeAudio(n) => (2, n),
                ConditionSegmentKind::ReferenceVideo(n) => (3, n),
                ConditionSegmentKind::ReferenceAudio(n) => (4, n),
                ConditionSegmentKind::Audio => (5, 0),
                ConditionSegmentKind::Video => (6, 0),
            };
            tag.hash(state);
            index.hash(state);
            seg.start.hash(state);
            seg.end.hash(state);
        }
        self.grid.hash(state);
        self.rope_half.hash(state);
        self.modality_rows.hash(state);
    }
}

/// 位置缓存条目：静态层 + 时间层。
///
/// 静态层构建一次后命中复用（不随步骤重算）；时间层由 `update_time`
/// 原地更新。所有向量行主序，形状见模块头。
#[derive(Clone, Debug)]
pub struct PositionEntry {
    /// 每 token 网格坐标 `[T, 3]` f32（F/H/W 轴）。
    pub grid_coords: Vec<f32>,
    /// sin/cos 表 `[T, rope_half, 2]` f32（轴主序，每频率对 [sin, cos]）。
    pub sin_cos: Vec<f32>,
    /// 双向整段边界 `[0, T]` i32（设备端 cu_seqlens，长度 2）。
    pub cu_seqlens: Vec<i32>,
    /// 每 token AdaLN 调制行 `[T]` u32（时间层，逐步更新）。
    pub time_rows: Vec<u32>,
    /// 每 token 时间坐标 `[T]` f32（时间层，逐步更新）。
    pub time_coords: Vec<f32>,
    /// 时间层更新代数（构建后为 0，每次 `update_time` 加 1）。
    pub generation: u64,
}

/// 位置缓存（D5）：键 → 条目；键变化即整体失效（新键新条目）。
#[derive(Default)]
pub struct PositionCache {
    entries: HashMap<PositionKey, PositionEntry>,
}

impl PositionCache {
    /// 空缓存。无错误条件。
    pub fn new() -> Self {
        Self::default()
    }

    /// 条目数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 键是否已构建。
    pub fn contains(&self, key: &PositionKey) -> bool {
        self.entries.contains_key(key)
    }

    /// 只读查条目（未构建返回 `None`；不触发构建、不变更代数）。
    pub fn entry(&self, key: &PositionKey) -> Option<&PositionEntry> {
        self.entries.get(key)
    }

    /// 命中 → 返回既有条目（静态层不重算，`inv_freqs` 被忽略）；
    /// 未命中 → 构建静态层并插入（`generation = 0`，时间层为零值，
    /// 调用方须在首步前 `update_time`）。
    ///
    /// 构建时校验：段连续覆盖 `[0, T)` 且 `T > 0`；`grid` 各维为正；
    /// `rope_half` 是 3 的正倍数（= 3 × 频率数）；`inv_freqs` 长度 =
    /// `rope_half / 3`；`modality_rows` 长度 = `T`。
    /// 错误条件：上述任一校验失败。
    pub fn get_or_build(&mut self, key: &PositionKey, inv_freqs: &[f32]) -> Result<&PositionEntry> {
        if self.entries.contains_key(key) {
            return Ok(self.entries.get(key).expect("刚检查过必须存在"));
        }
        let t = key.total_tokens()?;
        if t == 0 {
            return Err(Error::shape("PositionCache: 条件段覆盖 token 数为 0"));
        }
        if key.grid.iter().any(|&d| d == 0) {
            return Err(Error::shape(format!(
                "PositionCache: grid 含 0 维（grid={:?}）",
                key.grid
            )));
        }
        if key.rope_half == 0 || key.rope_half % 3 != 0 {
            return Err(Error::shape(format!(
                "PositionCache: rope_half {} 不是 3 的正倍数（应为 3×频率数）",
                key.rope_half
            )));
        }
        let freqs = key.rope_half / 3;
        if inv_freqs.len() != freqs {
            return Err(Error::shape(format!(
                "PositionCache: inv_freqs 长度 {} 与频率数 {freqs} 不符",
                inv_freqs.len()
            )));
        }
        if key.modality_rows.len() != t {
            return Err(Error::shape(format!(
                "PositionCache: modality_rows 长度 {} 与 token 数 {t} 不符",
                key.modality_rows.len()
            )));
        }
        let entry = Self::build_entry(key, t, freqs, inv_freqs);
        self.entries.insert((*key).clone(), entry);
        Ok(self.entries.get(key).expect("刚插入的条目必须存在"))
    }

    /// 原地更新时间层（每步调用）：`time_rows`/`time_coords` 长度必须
    /// = T，成功后 `generation += 1`。
    ///
    /// 错误条件：键未构建（先 `get_or_build`）；输入长度 ≠ T。
    pub fn update_time(
        &mut self,
        key: &PositionKey,
        time_rows: &[u32],
        time_coords: &[f32],
    ) -> Result<()> {
        let entry = self.entries.get_mut(key).ok_or_else(|| {
            Error::other("PositionCache: update_time 未命中（请先 get_or_build 构建）")
        })?;
        let t = entry.cu_seqlens[1] as usize;
        if time_rows.len() != t || time_coords.len() != t {
            return Err(Error::shape(format!(
                "PositionCache: update_time 输入长度不符（time_rows={}, time_coords={}, 期望 {t}）",
                time_rows.len(),
                time_coords.len()
            )));
        }
        entry.time_rows.copy_from_slice(time_rows);
        entry.time_coords.copy_from_slice(time_coords);
        entry.generation += 1;
        Ok(())
    }

    /// 构建静态层条目（时间层为零值初值）。
    fn build_entry(key: &PositionKey, t: usize, freqs: usize, inv_freqs: &[f32]) -> PositionEntry {
        let [gf, gh, gw] = key.grid;
        let plane = gh * gw;
        let mut grid_coords = vec![0.0f32; t * 3];
        let mut sin_cos = vec![0.0f32; t * key.rope_half * 2];
        for tok in 0..t {
            // 行主序（F 主、次 H、次 W）；超过网格体积时回绕。
            let f = (tok / plane) % gf;
            let h = (tok / gw) % gh;
            let w = tok % gw;
            grid_coords[tok * 3] = f as f32;
            grid_coords[tok * 3 + 1] = h as f32;
            grid_coords[tok * 3 + 2] = w as f32;
            for axis in 0..3 {
                let coord = grid_coords[tok * 3 + axis];
                for (j, &inv) in inv_freqs.iter().enumerate() {
                    let angle = coord * inv;
                    let (s, c) = angle.sin_cos();
                    let base = tok * key.rope_half * 2 + (axis * freqs + j) * 2;
                    sin_cos[base] = s;
                    sin_cos[base + 1] = c;
                }
            }
        }
        PositionEntry {
            grid_coords,
            sin_cos,
            cu_seqlens: vec![0, t as i32],
            time_rows: vec![0; t],
            time_coords: vec![0.0; t],
            generation: 0,
        }
    }
}
