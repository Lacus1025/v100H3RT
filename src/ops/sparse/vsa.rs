//! VSA-H3（FastVideo 训练的 VSA 平铺，4×4×4 视频块）。
//!
/// 移植自项目内登记的 mmh3（MIT，`Copyright (c) 2026 Yoshimasa Niwa`）
/// `crates/mmh3-core/src/dit/vsa.rs`，按本项目 `PackedLayout` 适配；许可与
/// 来源见 `tests/fixtures/LICENSE-mmh3`、`tests/fixtures/NOTICE-mmh3`。
///
/// 平铺：视频前的段（文本、音频）各切成 ≤ `VSA_TILE`(64) token 的 tile；
/// 视频 patch 按 4×4×4（latent 帧, patch 行, patch 列）立方分组，网格
/// 远端边缘更小；序列按立方序执行（见 `VsaPlan::order`）。每头对每
/// tile 用 tile 均值查询/键打分：前缀查询 tile 看全部 tile；视频查询
/// tile 看全部前缀 tile + 分数最高的 `kept` 个视频 tile
/// （kept = ceil((1−sparsity)·视频 tile 数)，至少 1，FastH3 训练值
/// 0.9；并列小块号优先，升序返回）。
///
/// 门控粗分支：`gate · softmax(全 tile 分数) · 池化值` 加到查询 tile
/// 每行；gate 是块输入的**学习投影**。当前权重清单没有该投影：显式
/// 请求门控路径（`SparseMethod::Vsa { gated: true }` 或
/// `VsaHostExecutor::gated(None, …)`）返回“缺失资产：VSA 门控投影”，
/// 禁止伪造；无门控基础路径可运行。
///
/// 用法：调用方用 `VsaPlan::reorder` 把 Q/K/V 重排为立方序，执行
/// 执行器，再用 `restore` 还原输出。
use crate::dit::layout::PackedLayout;
use crate::error::{Error, Result};

use super::missing_asset;
use super::pool_head;
use super::{Compensation, Permutation, RouteContext, Selection, SparseExecutor, TileMap};

/// VSA tile 长上限（FastVideo）。
pub const VSA_TILE: usize = 64;
/// 视频立方 (latent 帧, patch 行, patch 列)。
pub const VSA_CUBE: [usize; 3] = [4, 4, 4];
/// FastH3 训练丢弃的视频 tile 比例。
pub const FASTH3_SPARSITY: f64 = 0.9;

/// VSA 平铺计划：打包序列切成 tile，视频按立方序。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VsaPlan {
    /// 每个 tile 的首 token（tile 序）。
    pub tile_starts: Vec<usize>,
    /// 每个 tile 的 token 数（≤ VSA_TILE）。
    pub tile_lengths: Vec<usize>,
    /// 视频前的 tile 数。
    pub prefix_tiles: usize,
    /// 视频首 token。
    pub video_start: usize,
    /// 视频 tile 序位置 → 视频段内 token 索引。
    pub video_order: Vec<usize>,
    /// 全序列置换（tile 序位置 → packed 行号）。
    order: Permutation,
}

impl VsaPlan {
    /// 构造平铺计划。
    ///
    /// 参数：`grid = [latent 帧, patch 行, patch 列]`。
    /// 错误条件：grid 维度为零；grid 乘积 ≠ 视频段长。
    pub fn build(layout: &PackedLayout, grid: [usize; 3]) -> Result<Self> {
        if grid.iter().any(|&d| d == 0) {
            return Err(Error::shape(format!("视频网格含零维 {grid:?}")));
        }
        let video = layout.segment(crate::dit::layout::SegmentKind::Video);
        if grid.iter().product::<usize>() != video.len() {
            return Err(Error::shape(format!(
                "视频网格乘积 {} ≠ 视频段长 {}",
                grid.iter().product::<usize>(),
                video.len()
            ))
            .with_shape(grid.to_vec()));
        }
        let mut tile_starts = Vec::new();
        let mut tile_lengths = Vec::new();
        for segment in &layout.segments {
            if segment.kind == crate::dit::layout::SegmentKind::Video || segment.is_empty() {
                continue;
            }
            for start in (segment.start..segment.end).step_by(VSA_TILE) {
                tile_starts.push(start);
                tile_lengths.push((segment.end - start).min(VSA_TILE));
            }
        }
        let prefix_tiles = tile_starts.len();
        let [frames, rows, cols] = grid;
        let mut video_order = Vec::with_capacity(video.len());
        let mut start = video.start;
        for frame_tile in (0..frames).step_by(VSA_CUBE[0]) {
            for row_tile in (0..rows).step_by(VSA_CUBE[1]) {
                for column_tile in (0..cols).step_by(VSA_CUBE[2]) {
                    let before = video_order.len();
                    for frame in frame_tile..(frame_tile + VSA_CUBE[0]).min(frames) {
                        for row in row_tile..(row_tile + VSA_CUBE[1]).min(rows) {
                            for col in column_tile..(column_tile + VSA_CUBE[2]).min(cols) {
                                video_order.push((frame * rows + row) * cols + col);
                            }
                        }
                    }
                    let length = video_order.len() - before;
                    tile_starts.push(start);
                    tile_lengths.push(length);
                    start += length;
                }
            }
        }
        // 全序列置换：前缀不动，视频按立方序，其余不动。
        let tokens = layout.len();
        let mut order = (0..tokens).collect::<Vec<_>>();
        for (pos, &index) in video_order.iter().enumerate() {
            order[video.start + pos] = video.start + index;
        }
        let order = Permutation::new(order)?;
        Ok(Self {
            tile_starts,
            tile_lengths,
            prefix_tiles,
            video_start: video.start,
            video_order,
            order,
        })
    }

    pub fn tiles(&self) -> usize {
        self.tile_starts.len()
    }

    pub fn video_tiles(&self) -> usize {
        self.tiles() - self.prefix_tiles
    }

    /// `sparsity` 下每个视频查询 tile 保留的视频 tile 数（FastVideo 计数）。
    pub fn kept_tiles(&self, sparsity: f64) -> usize {
        let tiles = self.video_tiles();
        (((1.0 - sparsity) * tiles as f64).ceil() as usize).clamp(1, tiles.max(1))
    }

    /// 全序列置换（tile 序位置 → packed 行号）。
    pub fn order(&self) -> &Permutation {
        &self.order
    }

    /// packed 序 → 立方序（行宽 `width`）。错误条件：行数不符。
    pub fn reorder(&self, rows: &[f32], width: usize) -> Result<Vec<f32>> {
        self.order.apply_rows(rows, width)
    }

    /// 立方序 → packed 序（`reorder` 的逆）。
    pub fn restore(&self, rows: &[f32], width: usize) -> Result<Vec<f32>> {
        self.order.restore_rows(rows, width)
    }

    /// 转成 `TileMap`（序列为立方序，带 order 置换）。
    pub fn tile_map(&self, tokens: usize) -> TileMap {
        TileMap {
            shape: super::TileShape::VideoCube {
                frame: VSA_CUBE[0],
                row: VSA_CUBE[1],
                col: VSA_CUBE[2],
            },
            tile_starts: self.tile_starts.clone(),
            tile_lengths: self.tile_lengths.clone(),
            prefix_tiles: self.prefix_tiles,
            tokens,
            video_grid: None,
            block_grid: [0, 0, 0],
            block_counts: [0, 0, 0],
            order: Some(self.order.clone()),
        }
    }
}

/// 查询 tile token 级注意的 tile（升序）：前缀查询 tile 看全部；视频
/// 查询 tile 看全部前缀 tile + 分数最高的 `kept` 个视频 tile。
///
/// 并列：小块号优先（分数 total_cmp 降序 + tile 号升序）。
pub fn select_tiles(
    scores: &[f64],
    query_tile: usize,
    prefix_tiles: usize,
    kept: usize,
) -> Vec<usize> {
    let tiles = scores.len();
    if query_tile < prefix_tiles || kept >= tiles - prefix_tiles {
        return (0..tiles).collect();
    }
    let mut video: Vec<usize> = (prefix_tiles..tiles).collect();
    video.sort_by(|&left, &right| {
        scores[right]
            .total_cmp(&scores[left])
            .then(left.cmp(&right))
    });
    video.truncate(kept);
    video.sort_unstable();
    (0..prefix_tiles).chain(video).collect()
}

/// 路由 → `Selection`（块粒度，每头独立表，排除补偿）。
///
/// 形状：`ctx.q/ctx.k` 须已按 `VsaPlan::reorder` 重排为立方序。
/// 错误条件：TileMap 不是 VSA 平铺（前缀 ≤ 64 线性 + 4×4×4 视频立方）；
/// sparsity 不在 [0, 1)（sparsity = 0 → 全覆盖，与稠密一致）。
pub fn select(ctx: &RouteContext<'_>, sparsity: f64) -> Result<Selection> {
    if !(0.0 <= sparsity && sparsity < 1.0) {
        return Err(Error::spec(format!(
            "VSA sparsity 必须在 [0, 1)，实为 {sparsity}"
        )));
    }
    let tiles = ctx.tiles;
    let blocks = tiles.blocks();
    let prefix = tiles.prefix_tiles;
    if prefix == 0 || blocks <= prefix {
        return Err(Error::spec("VSA 平铺需要前缀 tile 与视频 tile"));
    }
    let scale64 = ctx.scale as f64;
    let kept =
        (((1.0 - sparsity) * (blocks - prefix) as f64).ceil() as usize).clamp(1, blocks - prefix);
    let mut tables = Vec::with_capacity(ctx.heads);
    for head in 0..ctx.heads {
        let (centroid, block_key) = super::pool_qk(ctx.q, ctx.k, ctx.heads, head, ctx.dim, tiles);
        let mut table = Vec::with_capacity(blocks);
        for query_tile in 0..blocks {
            if query_tile < prefix || kept >= blocks - prefix {
                table.push((0..blocks).collect());
                continue;
            }
            let scores: Vec<f64> = (0..blocks)
                .map(|tile| {
                    centroid[query_tile]
                        .iter()
                        .zip(&block_key[tile])
                        .map(|(&c, &b)| c * b)
                        .sum::<f64>()
                        * scale64
                })
                .collect();
            table.push(select_tiles(&scores, query_tile, prefix, kept));
        }
        tables.push(table);
    }
    Selection::block(tables, blocks, Compensation::Excluded)
}

/// 执行器：主机参考（f32 存储 / f64 归约）。
///
/// `gate = Some` 启用门控粗分支：每查询 tile 每行加
/// `gate[t,h,d] · coarse[h,tile,d]`，coarse = softmax(全 tile 池化分数)
/// · 池化值（f64）。gate 为 `[tokens, heads, dim]` 行主序 f32，与
/// Q/K/V 同序（立方序）。
#[derive(Clone, Debug)]
pub struct VsaHostExecutor {
    gate: Option<Vec<f32>>,
}

impl VsaHostExecutor {
    /// 无门控基础路径。
    pub fn base() -> Self {
        Self { gate: None }
    }

    /// 显式请求门控粗分支。
    ///
    /// `gate`：门控投影输出 `[tokens, heads, dim]` f32（须与 Q/K/V 同序）。
    /// 错误条件：`None` → 缺失资产：VSA 门控投影（当前清单无该权重，
    /// 禁止伪造）；长度不符 → `Kind::Shape`。
    pub fn gated(gate: Option<Vec<f32>>, tokens: usize, heads: usize, dim: usize) -> Result<Self> {
        let gate = gate.ok_or_else(|| missing_asset("VSA 门控投影"))?;
        if gate.len() != tokens * heads * dim {
            return Err(Error::shape(format!(
                "VSA gate 长度 {} ≠ tokens·heads·dim {}",
                gate.len(),
                tokens * heads * dim
            )));
        }
        Ok(Self { gate: Some(gate) })
    }
}

impl SparseExecutor for VsaHostExecutor {
    fn execute_host(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        tiles: &TileMap,
        selection: &Selection,
        heads: usize,
        dim: usize,
        scale: f32,
    ) -> Result<usize> {
        let inner_products =
            super::execute_host_ref(q, k, v, out, tiles, selection, heads, dim, scale)?;
        let Some(gate) = &self.gate else {
            return Ok(inner_products);
        };
        if gate.len() != q.len() {
            return Err(Error::shape(format!(
                "VSA gate 长度 {} ≠ 序列张量长度 {}",
                gate.len(),
                q.len()
            )));
        }
        // 门控粗分支：coarse = softmax(全 tile 池化分数)·池化值。
        let per = heads * dim;
        let tokens = q.len() / per;
        if tokens != tiles.tokens {
            return Err(Error::shape("VSA gate 粗分支 token 数不符"));
        }
        let scale64 = scale as f64;
        for head in 0..heads {
            let stats = pool_head(q, k, v, heads, head, dim, tiles);
            for query_tile in 0..tiles.blocks() {
                let scores: Vec<f64> = (0..tiles.blocks())
                    .map(|tile| {
                        stats.centroid[query_tile]
                            .iter()
                            .zip(&stats.block_key[tile])
                            .map(|(&c, &b)| c * b)
                            .sum::<f64>()
                            * scale64
                    })
                    .collect();
                let maximum = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - maximum).exp()).collect();
                let total: f64 = weights.iter().sum();
                if total == 0.0 {
                    continue;
                }
                let coarse: Vec<f64> = (0..dim)
                    .map(|d| {
                        weights
                            .iter()
                            .zip(&stats.value_sum)
                            .map(|(w, row)| w * row[d])
                            .sum::<f64>()
                            / total
                    })
                    .collect();
                for token in tiles.tile_range(query_tile) {
                    let base = (token * heads + head) * dim;
                    for d in 0..dim {
                        let sum = out[base + d] as f64 + gate[base + d] as f64 * coarse[d];
                        out[base + d] = sum as f32;
                    }
                }
            }
        }
        Ok(inner_products)
    }
}
