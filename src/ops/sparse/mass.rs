//! 累计概率质量选择。
//!
/// 按每行（查询 token）、每头：键块级打分 = token Q · 池化 K
/// （每键块一次 dim 内积，禁止生成完整分数矩阵），softmax 归一化为
/// 概率，按概率降序（并列：小块号优先）累加，直到累计概率质量 ≥
/// `quality`（保留质量阈值 q，如 0.9）；保留块数受最小/最大块数
/// 预算 `min_blocks`/`max_blocks` 约束（对非条件块；条件前缀在
/// `keep_condition` 下恒保留，不占用质量）。
///
/// 输出 token 粒度 `Selection`（每查询 token 一行）。统计 `MassStats`
/// 记录实际所选比例、每行块数分布摘要与调度开销（选块/计算耗时，
/// 主机墙钟，只记录不承诺）。
///
/// 确定性：概率用 `total_cmp` 降序、同概率小块号优先；补足/截断按
/// 块号升序。错误条件：`quality ∉ (0, 1]`；`min_blocks > max_blocks`。
use std::time::Instant;

use crate::error::{Error, Result};

use super::pool_qk;
use super::{RouteContext, Selection};

/// 累计概率质量选择配置。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassConfig {
    /// 每行保留质量阈值 q ∈ (0, 1]。
    pub quality: f32,
    /// 最小块数预算（非条件块）。
    pub min_blocks: usize,
    /// 最大块数预算（非条件块）。
    pub max_blocks: usize,
    /// 恒保留条件前缀（text+audio 键块）。
    pub keep_condition: bool,
}

impl Default for MassConfig {
    /// 文档化默认值（未标定）：q = 0.9，预算 [2, 16]，保留条件。
    fn default() -> Self {
        Self {
            quality: 0.9,
            min_blocks: 2,
            max_blocks: 16,
            keep_condition: true,
        }
    }
}

/// 选择统计：实际所选比例、分布摘要与调度开销。
#[derive(Clone, Copy, Debug)]
pub struct MassStats {
    /// 已选 (头, 行) 块三元组数。
    pub selected_triples: usize,
    /// 总三元组数。
    pub total_triples: usize,
    /// 实际所选比例 selected / total。
    pub ratio: f64,
    /// 每行（查询 token）块数分布摘要。
    pub min_row_blocks: usize,
    pub max_row_blocks: usize,
    pub mean_row_blocks: f64,
    /// 达到分布最小/最大值的行数。
    pub at_min: usize,
    pub at_max: usize,
    /// 选块耗时（µs，主机墙钟；只记录，不承诺）。
    pub select_us: f64,
    /// 计算耗时（µs，由调用方执行后填写；只记录，不承诺）。
    pub execute_us: f64,
}

impl MassStats {
    /// 填写计算耗时（执行器调用后，主机墙钟）。
    pub fn mark_executed(&mut self, duration: std::time::Duration) {
        self.execute_us = duration.as_secs_f64() * 1e6;
    }
}

/// 路由 → `Selection`（token 粒度，排除补偿）+ 统计。
pub fn select(ctx: &RouteContext<'_>, config: &MassConfig) -> Result<(Selection, MassStats)> {
    if !(0.0 < config.quality && config.quality <= 1.0) {
        return Err(Error::spec(format!(
            "质量阈值 q 必须在 (0, 1]，实为 {}",
            config.quality
        )));
    }
    if config.min_blocks > config.max_blocks {
        return Err(Error::spec(format!(
            "最小块数 {} > 最大块数 {}",
            config.min_blocks, config.max_blocks
        )));
    }
    let tiles = ctx.tiles;
    let blocks = tiles.blocks();
    let prefix = tiles.prefix_tiles;
    let scale64 = ctx.scale as f64;
    let started = Instant::now();
    let tokens = tiles.tokens;
    let mut tables = Vec::with_capacity(ctx.heads);
    let mut row_counts: Vec<usize> = Vec::with_capacity(tokens * ctx.heads);
    for head in 0..ctx.heads {
        let (_centroid, block_key) = pool_qk(ctx.q, ctx.k, ctx.heads, head, ctx.dim, tiles);
        let mut table = Vec::with_capacity(tokens);
        for token in 0..tokens {
            // token 对每键块的池化分数。
            let base = (token * ctx.heads + head) * ctx.dim;
            let mut order: Vec<(f64, usize)> = (0..blocks)
                .map(|block| {
                    let score: f64 = (0..ctx.dim)
                        .map(|d| ctx.q[base + d] as f64 * block_key[block][d])
                        .sum::<f64>()
                        * scale64;
                    (score, block)
                })
                .collect();
            // 并列：同分小块号优先（total_cmp 降序 + 块号升序）。
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let maximum = order[0].0;
            let total: f64 = order.iter().map(|(score, _)| (score - maximum).exp()).sum();
            // 按概率序累加质量，仅对非条件块。
            let mut mass = 0.0f64;
            let mut kept: Vec<usize> = Vec::new();
            for (score, block) in order.iter() {
                if *block < prefix {
                    continue;
                }
                let p = probability_of(*score, maximum, total);
                mass += p;
                kept.push(*block);
                if mass >= config.quality as f64 {
                    break;
                }
            }
            // 预算截断/补足（非条件块）。
            if kept.len() > config.max_blocks {
                kept.truncate(config.max_blocks);
            }
            if kept.len() < config.min_blocks {
                for block in 0..blocks {
                    if block < prefix || kept.contains(&block) {
                        continue;
                    }
                    kept.push(block);
                    if kept.len() == config.min_blocks {
                        break;
                    }
                }
            }
            if config.keep_condition {
                kept.extend(0..prefix);
            }
            kept.sort_unstable();
            kept.dedup();
            row_counts.push(kept.len());
            table.push(kept);
        }
        tables.push(table);
    }
    let select_us = started.elapsed().as_secs_f64() * 1e6;
    let selection = Selection::token(tables, blocks)?;
    let total_triples = tokens * blocks * ctx.heads;
    let selected: usize = row_counts.iter().sum();
    let min_row = row_counts.iter().copied().min().unwrap_or(0);
    let max_row = row_counts.iter().copied().max().unwrap_or(0);
    let stats = MassStats {
        selected_triples: selected,
        total_triples,
        ratio: selected as f64 / total_triples.max(1) as f64,
        min_row_blocks: min_row,
        max_row_blocks: max_row,
        mean_row_blocks: selected as f64 / row_counts.len().max(1) as f64,
        at_min: row_counts.iter().filter(|&&c| c == min_row).count(),
        at_max: row_counts.iter().filter(|&&c| c == max_row).count(),
        select_us,
        execute_us: 0.0,
    };
    Ok((selection, stats))
}

/// softmax 概率（f64，最大值减除）。
fn probability_of(score: f64, maximum: f64, total: f64) -> f64 {
    (score - maximum).exp() / total
}
