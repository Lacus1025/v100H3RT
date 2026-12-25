//! 稀疏路由跨步复用。
//!
/// 只缓存块索引（`Selection`，即选块列表），Q/K/V 每步重算：调用方每步
/// 重算池化打分并测得 σ（池化分数分布标准差，`score_sigma`），经
/// `SelectionList::try_reuse` 判定复用/重算。
///
/// 失效条件（逐项）：
/// - 切条件：`RouteKey.condition_id` 或 `condition_tokens` 变化；
/// - 切步表：`RouteKey.schedule_id` 变化（或显式 `invalidate`）；
/// - 切网格：`RouteKey.video_grid` 变化；
/// - 漂移：|σ − σ₀| / max(σ₀, 1e-8) > `drift_threshold`；
/// - 步数：复用步数达到 `max_reuse_steps`。
///
/// 确定性：判定只依赖 (缓存, key, σ, 配置)。
use crate::dit::layout::{PackedLayout, SegmentKind};

use super::Selection;

/// 复用配置。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReuseConfig {
    /// 最大复用步数（0 = 不复用，每步重算）。
    pub max_reuse_steps: usize,
    /// σ 漂移阈值：|σ−σ₀|/max(σ₀,1e-8) 超过即失效。
    pub drift_threshold: f64,
}

impl Default for ReuseConfig {
    /// 文档化默认值（未标定）：最多复用 2 步，σ 相对漂移 25%。
    fn default() -> Self {
        Self {
            max_reuse_steps: 2,
            drift_threshold: 0.25,
        }
    }
}

/// 路由键：条件 / 步表 / 网格标识（任一变化 → 缓存失效）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteKey {
    /// 条件长度（text+audio token 数）。
    pub condition_tokens: usize,
    /// 视频网格（latent 帧, patch 行, patch 列）。
    pub video_grid: [usize; 3],
    /// 条件内容标识（调用方提供，如提示词字节哈希）。
    pub condition_id: u64,
    /// 步表标识（调用方提供，如 σ 调度哈希）。
    pub schedule_id: u64,
}

impl RouteKey {
    /// 由布局构造默认键（条件/步表标识为零，调用方有对应标识时须覆盖）。
    pub fn from_layout(layout: &PackedLayout, grid: [usize; 3]) -> Self {
        let text = layout.segment(SegmentKind::Text);
        let audio = layout.segment(SegmentKind::Audio);
        Self {
            condition_tokens: text.len() + audio.len(),
            video_grid: grid,
            condition_id: 0,
            schedule_id: 0,
        }
    }
}

/// 跨步选块列表缓存。只存块索引，不存 Q/K/V。
pub struct SelectionList {
    config: ReuseConfig,
    selection: Option<Selection>,
    sigma: f64,
    key: Option<RouteKey>,
    reuse_steps: usize,
    reused_total: usize,
    invalidated_total: usize,
}

impl SelectionList {
    pub fn new(config: ReuseConfig) -> Self {
        Self {
            config,
            selection: None,
            sigma: 0.0,
            key: None,
            reuse_steps: 0,
            reused_total: 0,
            invalidated_total: 0,
        }
    }

    /// 尝试复用缓存选块列表。
    ///
    /// 有效条件（全部满足才返回 `Some`）：有缓存；key 未切
    /// （条件/步表/网格）；复用步数 < `max_reuse_steps`；σ 漂移
    /// 未超阈值。命中时复用步数 +1。失效时累计失效计数并返回
    /// `None`（调用方重算后 `store`）。
    pub fn try_reuse(&mut self, key: &RouteKey, sigma: f64) -> Option<&Selection> {
        let previous = self.key?;
        let steps_ok = self.reuse_steps < self.config.max_reuse_steps;
        let drift = (sigma - self.sigma).abs() / self.sigma.max(1e-8);
        let drift_ok = drift <= self.config.drift_threshold;
        if previous != *key || !steps_ok || !drift_ok {
            self.selection = None;
            self.key = None;
            self.invalidated_total += 1;
            return None;
        }
        if self.selection.is_some() {
            self.reuse_steps += 1;
            self.reused_total += 1;
        }
        self.selection.as_ref()
    }

    /// 存储重算后的选块列表（开始新的复用窗口）。
    pub fn store(&mut self, selection: Selection, sigma: f64, key: RouteKey) {
        self.selection = Some(selection);
        self.sigma = sigma;
        self.key = Some(key);
        self.reuse_steps = 0;
    }

    /// 显式失效（切条件/切步表/切网格后调用）。
    pub fn invalidate(&mut self) {
        if self.selection.is_some() {
            self.invalidated_total += 1;
        }
        self.selection = None;
        self.key = None;
        self.reuse_steps = 0;
    }

    pub fn is_cached(&self) -> bool {
        self.selection.is_some()
    }

    /// 当前窗口已复用步数。
    pub fn reuse_steps(&self) -> usize {
        self.reuse_steps
    }

    /// 累计复用次数。
    pub fn reused_total(&self) -> usize {
        self.reused_total
    }

    /// 累计失效次数。
    pub fn invalidated_total(&self) -> usize {
        self.invalidated_total
    }

    /// 缓存的 σ（首次存储时的池化分数标准差）。
    pub fn sigma(&self) -> f64 {
        self.sigma
    }
}

/// 池化分数分布标准差。
///
/// 每头、每查询块、每键块各一个池化分数 = 池化 Q · 池化 K × scale
/// （f64），对全部分数取总体标准差（population std）。
/// 单位：分数的标准差。错误条件：无（空块映射返回 0）。
pub fn score_sigma(
    q: &[f32],
    k: &[f32],
    tiles: &super::TileMap,
    heads: usize,
    dim: usize,
    scale: f32,
) -> f64 {
    if heads == 0 || dim == 0 || tiles.blocks() == 0 {
        return 0.0;
    }
    // 逐头池化分数，累计和与平方和。
    let blocks = tiles.blocks();
    let scale64 = scale as f64;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for head in 0..heads {
        let pooled = super::pool_qk(q, k, heads, head, dim, tiles);
        for query_block in 0..blocks {
            for key_block in 0..blocks {
                let score: f64 = pooled.0[query_block]
                    .iter()
                    .zip(&pooled.1[key_block])
                    .map(|(&c, &b)| c * b)
                    .sum::<f64>()
                    * scale64;
                sum += score;
                sum_sq += score * score;
                count += 1;
            }
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum / count as f64;
    (sum_sq / count as f64 - mean * mean).max(0.0).sqrt()
}
