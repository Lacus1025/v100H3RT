//! 动态 Top-K 块选择。
//!
/// 按层、头、查询块的池化 Q/K 打分（打分分块计算：每查询块对每键块
/// 只用池化 Q·池化 K 一次 dim 内积，禁止生成完整分数矩阵）：
/// - 局部邻域恒保留：视频块坐标 ± `neighborhood`（同帧 ± 邻帧、
///   同块行/列 ± 1）；线性映射用 `neighborhood[0]` 作块号半径；
/// - 全局条件恒保留：text+audio 前缀键块（`keep_condition`）；
/// - 高分远端块：其余块按池化分数取 Top-K（`k` 可配），确定性并列
///   排序：分数降序（`total_cmp`），同分小块号优先。
///
/// 未选块排除（softmax 只覆盖已选块）。确定性：块号升序收集。
///
/// 错误条件：无（k = 0 时只保留邻域与条件）。
use crate::error::Result;

use super::pool_qk;
use super::{Compensation, RouteContext, Selection};

/// Top-K 块选择配置。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopKConfig {
    /// 每 (头, 查询块) 保留的高分远端块数。
    pub k: usize,
    /// 局部邻域半径（视频块坐标 帧/行/列）；线性映射用第一分量。
    pub neighborhood: [i32; 3],
    /// 保留全局条件（text+audio 前缀键块）。
    pub keep_condition: bool,
}

impl Default for TopKConfig {
    /// 文档化默认值（未标定）：远端 8 块，邻域 ±(1,1,1)，保留条件。
    fn default() -> Self {
        Self {
            k: 8,
            neighborhood: [1, 1, 1],
            keep_condition: true,
        }
    }
}

/// 路由 → `Selection`（块粒度，每头独立表，排除补偿）。
pub fn select(ctx: &RouteContext<'_>, config: &TopKConfig) -> Result<Selection> {
    let tiles = ctx.tiles;
    let blocks = tiles.blocks();
    let prefix = tiles.prefix_tiles;
    let [nf, nr, nc] = config.neighborhood.map(|n| n.max(0) as usize);
    let mut tables = Vec::with_capacity(ctx.heads);
    for head in 0..ctx.heads {
        let (centroid, block_key) = pool_qk(ctx.q, ctx.k, ctx.heads, head, ctx.dim, tiles);
        let mut table = Vec::with_capacity(blocks);
        for query_block in 0..blocks {
            // 恒选：局部邻域 + 全局条件。
            let mut kept = vec![false; blocks];
            if let Some([qf, qr, qc]) = tiles.block_coords(query_block) {
                for kf in (qf.saturating_sub(nf)..=(qf + nf)).filter(|&f| f < tiles.block_counts[0])
                {
                    for kr in
                        (qr.saturating_sub(nr)..=(qr + nr)).filter(|&r| r < tiles.block_counts[1])
                    {
                        for kc in (qc.saturating_sub(nc)..=(qc + nc))
                            .filter(|&c| c < tiles.block_counts[2])
                        {
                            let block = prefix
                                + (kf * tiles.block_counts[1] + kr) * tiles.block_counts[2]
                                + kc;
                            kept[block] = true;
                        }
                    }
                }
            } else {
                // 线性映射：块号半径 neighborhood[0]。
                let lo = query_block.saturating_sub(nf);
                let hi = (query_block + nf + 1).min(blocks);
                for block in lo..hi {
                    kept[block] = true;
                }
            }
            if config.keep_condition {
                for block in 0..prefix {
                    kept[block] = true;
                }
            }
            // 远端 Top-K（池化分数，确定性并列：分数降序、小块号优先）。
            if config.k > 0 {
                let mut remote: Vec<(f64, usize)> = (0..blocks)
                    .filter(|&block| !kept[block])
                    .map(|block| {
                        let score: f64 = centroid[query_block]
                            .iter()
                            .zip(&block_key[block])
                            .map(|(&c, &b)| c * b)
                            .sum::<f64>()
                            * (ctx.scale as f64);
                        (score, block)
                    })
                    .collect();
                remote.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                for (_, block) in remote.iter().take(config.k) {
                    kept[*block] = true;
                }
            }
            let row_selection: Vec<usize> = (0..blocks).filter(|&b| kept[b]).collect();
            table.push(row_selection);
        }
        tables.push(table);
    }
    Selection::block(tables, blocks, Compensation::Excluded)
}
