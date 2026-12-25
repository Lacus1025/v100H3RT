//! Sol-Attn：免训练块稀疏注意力（arXiv 2607.24027）。
//!
//! 移植自项目内登记的 mmh3（MIT）`crates/mmh3-core/src/dit/sparse.rs` 的
//! 算法与 CPU 参考，按本项目 `PackedLayout` 适配。来源与许可保留在
//! `tests/fixtures/NOTICE-mmh3`、`tests/fixtures/LICENSE-mmh3`：mmh3 版权
//! `Copyright (c) 2026 Yoshimasa Niwa`，MIT License；该 CPU 参考遵循
//! ComfyKitchen Sol-Attn（Apache-2.0，`Copyright (c) 2025 Comfy Org`）。
//!
//! 规则：token 成 64 块（见 `SOL_BLOCK`）。每查询块按头路由一个键块子集，
//! 其余键块各贡献一个池化项（`Selection::compensation = Pooled`，由
//! 主机执行器计算），使 softmax 仍覆盖全序列。键块路由条件：
//!
//! - 池化分数超过该查询块池化分数分布的 τσ：
//!   阈值 = τ·sqrt(Σ_d c_d²·v_d·scale² + 1e-6)，c_d 为查询块池化值，
//!   v_d 为（中心化）键块池化值的方差；池化分数 = 池化查询·池化键×scale
//!   （键块均值先减去全局块均值 M 中心化，与 mmh3 一致）；
//! - 对角块（块号 ± 1）恒选；
//! - 条件前缀键块（text+audio 段）恒选（`Sinks::key_blocks`）；
//! - 稠密查询块（`Sinks::query_blocks`）恒选全部。
//!
//! 确定性：块号升序收集；并列由阈值严格不等式（>）决定，无需 tie-break。
//!
//! 错误条件：`tau < 0` 或 NaN（`tau = 0` → 全覆盖，与稠密一致）；
//! TileMap 与序列长不符。

use crate::error::{Error, Result};

use super::pool_qk;
use super::{Compensation, RouteContext, Selection, Sinks};

/// Sol-Attn 线性块长（mmh3 默认）。
pub const SOL_BLOCK: usize = 64;

/// 路由：统计阈值选路 → `Selection`（块粒度，`Pooled` 补偿）。
///
/// 形状：`ctx.q/ctx.k` 为 `[tokens, heads, dim]` 行主序 f32；返回选择的
/// 每表行数 = 块数。单位：阈值为标准差倍数。
pub fn select(ctx: &RouteContext<'_>, tau: f32, sinks: &Sinks) -> Result<Selection> {
    if tau.is_nan() || tau < 0.0 {
        return Err(Error::spec(format!(
            "Sol-Attn tau 必须为有限非负值，实为 {tau}"
        )));
    }
    let tiles = ctx.tiles;
    let blocks = tiles.blocks();
    if blocks == 0 {
        return Err(Error::shape("TileMap 无块"));
    }
    // τ = 0：无阈值门控，全覆盖（零稀疏度，与稠密一致）。
    if tau == 0.0 {
        return Ok(Selection::full(blocks, blocks, Compensation::Pooled));
    }
    let scale64 = ctx.scale as f64;
    let mut tables = Vec::with_capacity(ctx.heads);
    for head in 0..ctx.heads {
        // 查询块均值 C 与键块均值 B（f64）。
        let (centroid, block_key) = pool_qk(ctx.q, ctx.k, ctx.heads, head, ctx.dim, tiles);
        // 全局键块均值 M（各块等权，含尾块），B 中心化。
        let key_mean: Vec<f64> = (0..ctx.dim)
            .map(|d| block_key.iter().map(|row| row[d]).sum::<f64>() / blocks as f64)
            .collect();
        let centered: Vec<Vec<f64>> = block_key
            .iter()
            .map(|row| row.iter().zip(&key_mean).map(|(&b, &m)| b - m).collect())
            .collect();
        // 中心化键块池化值的逐维方差 v_d（等权）。
        let variance: Vec<f64> = (0..ctx.dim)
            .map(|d| centered.iter().map(|row| row[d] * row[d]).sum::<f64>() / blocks as f64)
            .collect();
        let mut table = Vec::with_capacity(blocks);
        for query_block in 0..blocks {
            // 阈值 = τ·sqrt(Σ_d c_d²·v_d·scale² + 1e-6)。
            let spread: f64 = centroid[query_block]
                .iter()
                .zip(&variance)
                .map(|(&c, &v)| c * c * v)
                .sum::<f64>();
            let threshold = tau as f64 * (spread * scale64 * scale64 + 1e-6).sqrt();
            let in_query_sinks =
                (sinks.query_blocks.0..sinks.query_blocks.1).contains(&query_block);
            let mut row_selection = Vec::new();
            for key_block in 0..blocks {
                let pooled: f64 = centroid[query_block]
                    .iter()
                    .zip(&centered[key_block])
                    .map(|(&c, &b)| c * b)
                    .sum::<f64>()
                    * scale64;
                let in_key_sinks = (sinks.key_blocks.0..sinks.key_blocks.1).contains(&key_block);
                if pooled > threshold
                    || query_block.abs_diff(key_block) <= 1
                    || in_key_sinks
                    || in_query_sinks
                {
                    row_selection.push(key_block);
                }
            }
            table.push(row_selection);
        }
        tables.push(table);
    }
    Selection::block(tables, blocks, Compensation::Pooled)
}
