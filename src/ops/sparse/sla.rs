//! H3 SLA 路由：分块规则与步数配置。
//!
//! 缺口标注：Raylight 的 h3_sla.py 与 _h3_sla_block_map.py 本机
//! 不可得（清单未包含）；本实现的块规则与步数表为显式配置结构
//! `SlaConfig` + 文档化默认值，拿到服务器脚本后按标定。禁止依赖
//! Triton（本模块纯主机逻辑）。
//!
//! 规则（每步、每层）：
/// - 步数表：前 `dense_first_steps` 步与末 `dense_last_steps` 步强制稠密；
///   `step_override` 可给出逐步显式表（sparse[step]）。
/// - 稀疏步：查询块 ± `local_blocks` 局部窗口（含对角块）；
/// - 条件前缀（text+audio 键块）恒可见（`protect_condition`）；
/// - 音频保护：audio 段键块恒可见（`protect_audio`）。
///
/// 选块只依赖块结构（不使用 Q/K 打分），确定性：块号升序。
///
/// 错误条件：TileMap 不是线性块或块长与配置不符；步表长度 ≠ steps；
/// step ≥ steps。
use crate::dit::layout::SegmentKind;
use crate::error::{Error, Result};

use super::{Compensation, RouteContext, Selection, TileShape};

/// H3 SLA 块规则与步数配置。
#[derive(Clone, Debug, PartialEq)]
pub struct SlaConfig {
    /// 线性块长（token/块），须与 `TileMap::linear` 的块长一致。
    pub block_size: usize,
    /// 局部窗口半径（块数，含对角块）。
    pub local_blocks: usize,
    /// 条件前缀（text+audio）恒可见。
    pub protect_condition: bool,
    /// 音频保护：audio 段键块恒可见。
    pub protect_audio: bool,
    /// 前 n 步强制稠密。
    pub dense_first_steps: usize,
    /// 末 m 步强制稠密。
    pub dense_last_steps: usize,
    /// 显式步表：`sparse[step]`；Some 时长度必须等于 steps。
    pub step_override: Option<Vec<bool>>,
}

impl Default for SlaConfig {
    /// 文档化默认值（服务器脚本缺失，待标定）：64 token 块、对角 ± 2
    /// 局部窗口、条件与音频保护、末步稠密。
    fn default() -> Self {
        Self {
            block_size: 64,
            local_blocks: 2,
            protect_condition: true,
            protect_audio: true,
            dense_first_steps: 0,
            dense_last_steps: 1,
            step_override: None,
        }
    }
}

/// `steps` 步中的第 `step` 步是否稀疏。
///
/// 错误条件：`step ≥ steps`；显式步表长度 ≠ steps。
pub fn is_sparse_step(config: &SlaConfig, step: usize, steps: usize) -> Result<bool> {
    if step >= steps {
        return Err(Error::spec(format!("SLA 步号 {step} ≥ steps {steps}")));
    }
    match &config.step_override {
        Some(table) => {
            if table.len() != steps {
                return Err(Error::spec(format!(
                    "SLA 步表长度 {} ≠ steps {steps}",
                    table.len()
                )));
            }
            Ok(table[step])
        }
        None => {
            if step < config.dense_first_steps {
                return Ok(false);
            }
            if config.dense_last_steps > 0 && step >= steps.saturating_sub(config.dense_last_steps)
            {
                return Ok(false);
            }
            Ok(true)
        }
    }
}

/// 路由 → `Selection`（块粒度，排除补偿）。
///
/// 稠密步返回全覆盖选择；稀疏步为 局部窗口 ∪ 条件前缀 ∪ 音频块。
pub fn select(ctx: &RouteContext<'_>, config: &SlaConfig) -> Result<Selection> {
    let tiles = ctx.tiles;
    let block_size = match tiles.shape {
        TileShape::Linear { size } => size,
        _ => return Err(Error::spec("SLA 路由要求线性块映射（TileShape::Linear）")),
    };
    if block_size != config.block_size {
        return Err(Error::spec(format!(
            "SLA 配置块长 {} ≠ TileMap 块长 {block_size}",
            config.block_size
        )));
    }
    let blocks = tiles.blocks();
    if !is_sparse_step(config, ctx.step, ctx.steps)? {
        return Ok(Selection::full(blocks, blocks, Compensation::Excluded));
    }
    // 音频 / 条件键块范围（线性均匀块）。
    let audio = ctx.layout.segment(SegmentKind::Audio);
    let audio_blocks = (
        audio.start.div_ceil(block_size),
        audio.end.div_ceil(block_size),
    );
    let video_start = ctx.layout.segment(SegmentKind::Video).start;
    let condition_blocks = (0, video_start.div_ceil(block_size));
    let mut table = Vec::with_capacity(blocks);
    for query_block in 0..blocks {
        let lo = query_block.saturating_sub(config.local_blocks);
        let hi = (query_block + config.local_blocks + 1).min(blocks);
        let mut row_selection: Vec<usize> = (lo..hi).collect();
        if config.protect_condition {
            row_selection.extend(condition_blocks.0..condition_blocks.1);
        }
        if config.protect_audio {
            row_selection.extend(audio_blocks.0..audio_blocks.1);
        }
        row_selection.sort_unstable();
        row_selection.dedup();
        table.push(row_selection);
    }
    Selection::block(vec![table], blocks, Compensation::Excluded)
}
