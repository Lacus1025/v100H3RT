//! 稀疏注意力：稀疏注意力与视频 token 压缩。
//!
//! 功能：
//! - 公共接口：`TileMap`（token → 块映射，块形状可配：64 线性 token、
//!   4×4×4 视频 token、128 多形状盒）、`Selection`（每查询块的已选键块
//!   列表，含补偿项标记）、`Permutation`（正逆置换，VSA/Veda 重排/还原
//!   行）、`SelectionList`、`SparseExecutor`
//!   trait。
//! - 主机参考执行器 `HostReferenceExecutor`：真正只算已选块（未选块按
//!   算法补偿语义处理），不生成完整分数矩阵，不对分数加掩码。
//! - 统一开关：`SparseMethod` 枚举（Sol{tau}/Sla/Window/TopK/Mass/Vsa/
//!   Veda）与 `SparsePolicy` 联合策略；稀疏算法默认关闭。
//!
//! 约束
//! - FP16 主路径；主机参考为 f32 存储、f64 打分/归约（内部数值处理）。
//!   禁止生产 CPU 回退语义——本模块是“稀疏算法与块选择”的执行体，
//!   将来 SM70 内核实现同一 trait。
//! - 没有对应权重的算法在显式请求时报告缺失资产（`missing_asset`）：
//!   VSA 门控投影、 Veda 预测器，禁止伪造权重。
//! - 确定性并列排序：打分用 `total_cmp`，同分小块号优先；空块保护
//!   （空查询块/空选块列表不 panic，输出为零行）。
//! - 稀疏度为零（全覆盖配置）时必须与稠密参考逐高精度一致。
//!
//! 形状/布局约定：Q/K/V/输出均为 `[tokens, heads, dim]` 行主序；
//! 主机参考形态为 f32（参考精度），设备形态为 FP16（见
//! `SparseExecutor::execute_device`）。块编号在各自 `TileMap` 内升序。

pub mod device;
pub mod mass;
pub mod merge;
pub mod reuse;
pub mod runner;
pub mod sla;
pub mod sol;
pub mod topk;
pub mod veda;
pub mod vsa;
pub mod window;

use crate::dit::layout::PackedLayout;
use crate::dit::layout::SegmentKind;
use crate::error::{Error, Result};
use crate::runtime::ffi::backend_missing;
use crate::runtime::ffi::bindings::OnecatStream;
use crate::runtime::ffi::{FP16_BYTES, check_dims, expect_aligned16};
use crate::runtime::memory::DeviceSlice;
use crate::runtime::memory::same_device;

/// 缺失资产错误：detail 统一以“缺失资产：”开头并含资产名。
///
/// 所有权：错误值归调用方；`key` 字段携带资产名便于跨 rank 报告。
pub fn missing_asset(name: impl Into<String>) -> Error {
    let name = name.into();
    Error::other(format!("缺失资产：{name}")).with_key(name)
}

/// 块形状（可配）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileShape {
    /// 线性块：每块 `size` 个连续 token。
    Linear { size: usize },
    /// 视频三维块：(latent 帧数, patch 行数, patch 列数)。
    VideoCube {
        frame: usize,
        row: usize,
        col: usize,
    },
    /// Veda 128 token 盒：t·h·w == 128。
    VedaBox { t: usize, h: usize, w: usize },
}

/// 正逆置换（重排/还原行，VSA 立方序 / Veda tile 序）。
///
/// `order[pos] = packed 行号`：tile 序位置 `pos` 对应 packed 序行 `order[pos]`。
/// 行宽 `width` 的行按行整体搬运，所有权归调用方。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Permutation {
    order: Vec<usize>,
    inverse: Vec<usize>,
}

impl Permutation {
    /// 由正置换构造。错误条件：行号越界、重复（非双射）。
    pub fn new(order: Vec<usize>) -> Result<Self> {
        let n = order.len();
        if order.iter().any(|&row| row >= n) {
            return Err(Error::shape(format!("置换行号越界（序列长 {n}）")));
        }
        let mut inverse = vec![usize::MAX; n];
        for (pos, &row) in order.iter().enumerate() {
            if inverse[row] != usize::MAX {
                return Err(Error::shape(format!("置换行 {row} 重复（位置 {pos}）")));
            }
            inverse[row] = pos;
        }
        Ok(Self { order, inverse })
    }

    /// 恒等置换。
    pub fn identity(tokens: usize) -> Self {
        Self {
            order: (0..tokens).collect(),
            inverse: (0..tokens).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub fn is_identity(&self) -> bool {
        self.order.iter().enumerate().all(|(pos, &row)| pos == row)
    }

    /// tile 序位置 → packed 行号。
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// packed 行号 → tile 序位置。
    pub fn inverse(&self) -> &[usize] {
        &self.inverse
    }

    /// packed 序 → tile 序（按行 gather）。
    ///
    /// 形状：`rows` 为 `[n, width]` 行主序，返回同形。
    /// 错误条件：`rows.len() ≠ n·width`。
    pub fn apply_rows(&self, rows: &[f32], width: usize) -> Result<Vec<f32>> {
        let n = self.order.len();
        if rows.len() != n * width {
            return Err(Error::shape(format!(
                "置换行宽不符：{} 元素 ≠ {n}×{width}",
                rows.len()
            )));
        }
        Ok(self
            .order
            .iter()
            .flat_map(|&row| rows[row * width..(row + 1) * width].to_vec())
            .collect())
    }

    /// tile 序 → packed 序（`apply_rows` 的逆）。
    pub fn restore_rows(&self, rows: &[f32], width: usize) -> Result<Vec<f32>> {
        let n = self.order.len();
        if rows.len() != n * width {
            return Err(Error::shape(format!(
                "置换行宽不符：{} 元素 ≠ {n}×{width}",
                rows.len()
            )));
        }
        let mut out = vec![0.0f32; rows.len()];
        for (pos, &row) in self.order.iter().enumerate() {
            out[row * width..(row + 1) * width]
                .copy_from_slice(&rows[pos * width..(pos + 1) * width]);
        }
        Ok(out)
    }
}

/// token → 块映射（块形状可配，含越界尾块）。
///
/// 块 `i` 覆盖序列位置 `[tile_starts[i], tile_starts[i] + tile_lengths[i])`，
/// 左闭右开，升序、不重叠、可含零长块（Veda 网格边缘盒）。条件前缀
/// （文本+音频）块排在最前，块数 `prefix_tiles`。
///
/// 布局约定：
/// - `Linear`：均匀线性块；`block_counts = [总块数, 1, 1]`，`block_grid = [0, 0, 0]`。
/// - `VideoCube`：视频段按 (帧, 行, 列) 盒划分，块按 帧→行→列 升序（与
///   packed 行序一致，块是连续区间）；前缀按 `prefix_block` 线性切分。
/// - `video_grid = Some([latent 帧, patch 行, patch 列])`；`block_counts`
///   为各轴块数（含尾块）；`block_grid` 为块尺寸（网格单位）。
/// - `order = Some`：序列为 tile 序（VSA 立方序 / Veda tile 序），
///   `order[pos]` = packed 行号；调用方先用 `apply_rows` 重排输入，
///   执行后用 `restore_rows` 还原输出。
#[derive(Clone, Debug)]
pub struct TileMap {
    pub shape: TileShape,
    pub tile_starts: Vec<usize>,
    pub tile_lengths: Vec<usize>,
    /// 条件前缀（文本+音频）块数，块 0..prefix_tiles。
    pub prefix_tiles: usize,
    /// 序列长度 T。
    pub tokens: usize,
    /// 视频网格；仅视频块形状为 Some。
    pub video_grid: Option<[usize; 3]>,
    /// 块尺寸（网格单位）；Linear 为 [0, 0, 0]。
    pub block_grid: [usize; 3],
    /// 各轴块数（含尾块）；Linear 为 [总块数, 1, 1]。
    pub block_counts: [usize; 3],
    /// Some：序列序 → packed 行（tile 序）。
    pub order: Option<Permutation>,
}

impl TileMap {
    /// 线性块映射。
    ///
    /// 参数：`tokens` 序列长，`block_size` 每块 token 数，`prefix_tokens`
    /// （text+audio）条件前缀长度。错误条件：`block_size = 0`、
    /// `prefix_tokens > tokens`。
    pub fn linear(tokens: usize, block_size: usize, prefix_tokens: usize) -> Result<Self> {
        if block_size == 0 {
            return Err(Error::shape("线性块长必须为正"));
        }
        if prefix_tokens > tokens {
            return Err(Error::shape(format!(
                "前缀 {prefix_tokens} 超出序列长 {tokens}"
            )));
        }
        let blocks = tokens.div_ceil(block_size);
        let tile_starts: Vec<usize> = (0..blocks).map(|b| b * block_size).collect();
        // 尾块截断到序列长。
        let tile_lengths: Vec<usize> = (0..blocks)
            .map(|b| ((b + 1) * block_size).min(tokens) - b * block_size)
            .collect();
        Ok(Self {
            shape: TileShape::Linear { size: block_size },
            tile_starts,
            tile_lengths,
            prefix_tiles: prefix_tokens.div_ceil(block_size),
            tokens,
            video_grid: None,
            block_grid: [0, 0, 0],
            block_counts: [blocks, 1, 1],
            order: None,
        })
    }

    /// 视频三维块映射：前缀（文本+音频各段）
    /// 按 `prefix_block` 线性切分，视频段按 (帧, 行, 列) 盒切分。
    ///
    /// 参数：`grid = [latent 帧, patch 行, patch 列]`，`block` 块尺寸（同单位）。
    /// 错误条件：grid/block 维度为零；grid 乘积 ≠ 视频段长（`Kind::Shape`，附 grid）。
    pub fn video(
        layout: &PackedLayout,
        grid: [usize; 3],
        block: [usize; 3],
        prefix_block: usize,
    ) -> Result<Self> {
        if grid.iter().any(|&d| d == 0) || block.iter().any(|&d| d == 0) {
            return Err(Error::shape(format!(
                "视频网格或块尺寸含零维（grid={grid:?}, block={block:?}）"
            ))
            .with_shape(grid.to_vec()));
        }
        if prefix_block == 0 {
            return Err(Error::shape("前缀块长必须为正"));
        }
        let video = layout.segment(SegmentKind::Video);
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
            if segment.kind == SegmentKind::Video || segment.is_empty() {
                continue;
            }
            for start in (segment.start..segment.end).step_by(prefix_block) {
                tile_starts.push(start);
                tile_lengths.push((segment.end - start).min(prefix_block));
            }
        }
        let prefix_tiles = tile_starts.len();
        let [frames, rows, cols] = grid;
        let [bf, br, bc] = block;
        for f in (0..frames).step_by(bf) {
            for r in (0..rows).step_by(br) {
                for c in (0..cols).step_by(bc) {
                    let start = video.start + (f * rows + r) * cols + c;
                    let end_f = (f + bf).min(frames);
                    let end_r = (r + br).min(rows);
                    let end_c = (c + bc).min(cols);
                    let end = video.start + (end_f * rows + end_r) * cols + end_c;
                    tile_starts.push(start);
                    tile_lengths.push(end - start);
                }
            }
        }
        Ok(Self {
            shape: TileShape::VideoCube {
                frame: bf,
                row: br,
                col: bc,
            },
            tile_starts,
            tile_lengths,
            prefix_tiles,
            tokens: layout.len(),
            video_grid: Some(grid),
            block_grid: block,
            block_counts: [frames.div_ceil(bf), rows.div_ceil(br), cols.div_ceil(bc)],
            order: None,
        })
    }

    /// 块总数。
    pub fn blocks(&self) -> usize {
        self.tile_lengths.len()
    }

    /// 条件前缀 token 数。
    pub fn prefix_tokens(&self) -> usize {
        if self.prefix_tiles == 0 {
            0
        } else {
            self.tile_starts[self.prefix_tiles]
        }
    }

    /// 每块 token 数（网格单位块 = 帧·行·列）。
    pub fn block_tokens(&self) -> usize {
        match self.shape {
            TileShape::Linear { size } => size,
            TileShape::VideoCube { frame, row, col } => frame * row * col,
            TileShape::VedaBox { t, h, w } => t * h * w,
        }
    }

    /// token → 块号（二分；`token < tokens`）。
    pub fn token_tile(&self, token: usize) -> usize {
        debug_assert!(token < self.tokens);
        self.tile_starts.partition_point(|&start| start <= token) - 1
    }

    /// 块 → token 范围 `[start, end)`（可空）。
    pub fn tile_range(&self, tile: usize) -> std::ops::Range<usize> {
        let start = self.tile_starts[tile];
        start..start + self.tile_lengths[tile]
    }

    /// 视频块 → (帧, 行, 列) 块坐标；Linear 映射返回 None。
    pub fn block_coords(&self, tile: usize) -> Option<[usize; 3]> {
        if self.video_grid.is_none() || tile < self.prefix_tiles {
            return None;
        }
        let index = tile - self.prefix_tiles;
        let [_fb, fr, fc] = self.block_counts;
        Some([index / (fr * fc), (index / fc) % fr, index % fc])
    }

    /// 视频块的盒范围：每轴 `[lo, hi)`（网格单位，已截断到网格）。
    pub fn block_grid_range(&self, tile: usize) -> Option<[[usize; 2]; 3]> {
        let coords = self.block_coords(tile)?;
        let [grid_f, grid_r, grid_c] = self.video_grid?;
        let [bf, br, bc] = self.block_grid;
        Some([
            [coords[0] * bf, ((coords[0] + 1) * bf).min(grid_f)],
            [coords[1] * br, ((coords[1] + 1) * br).min(grid_r)],
            [coords[2] * bc, ((coords[2] + 1) * bc).min(grid_c)],
        ])
    }

    /// 全覆盖（稠密）选择：每行选全部键块。
    pub fn full_selection(&self) -> Selection {
        Selection::full(self.blocks(), self.blocks(), Compensation::Excluded)
    }
}

/// 查询行粒度。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Granularity {
    /// 每行一个查询块。
    Block,
    /// 每行一个查询 token。
    Token,
}

/// 未选键块的处理方式（补偿项标记）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Compensation {
    /// 未选块排除：softmax 只覆盖已选块。
    #[default]
    Excluded,
    /// 未选块各贡献一个池化项
    /// 打分 = 池化查询·池化键（块级中心化）× scale，权重 = 块长，
    /// 值 = 块值之和，使 softmax 仍覆盖全序列。
    Pooled,
}

/// 每查询块的已选键块列表（含补偿项标记）。
///
/// `tables[head][row]`：键块号，升序、去重；头维为 1 表示所有头共享
/// `tables[0]`。`row` 为查询块号（`Granularity::Block`）或查询 token 号
/// （`Granularity::Token`，序列序）。
///
/// `key_blocks`：键块总数（块号上界）。`None` 表示每头独立 tile 映射
/// 行号与块号上界由各头自己的 tiling 决定，由对应执行器
/// 校验；`ratio()` 对 `None` 返回 0（改用 `veda::VedaRoute::ratio`）。
#[derive(Clone, Debug)]
pub struct Selection {
    pub tables: Vec<Vec<Vec<usize>>>,
    pub granularity: Granularity,
    pub compensation: Compensation,
    pub key_blocks: Option<usize>,
}

impl Selection {
    /// 块粒度选择（每表行数 = 查询块数，须一致）。
    ///
    /// 错误条件见 `validate`（构造时即校验）。
    pub fn block(
        tables: Vec<Vec<Vec<usize>>>,
        key_blocks: usize,
        compensation: Compensation,
    ) -> Result<Self> {
        let selection = Self {
            tables,
            granularity: Granularity::Block,
            compensation,
            key_blocks: Some(key_blocks),
        };
        selection.validate_any_heads()?;
        Ok(selection)
    }

    /// token 粒度选择（每表行数 = 查询 token 数，须一致），排除补偿。
    pub fn token(tables: Vec<Vec<Vec<usize>>>, key_blocks: usize) -> Result<Self> {
        let selection = Self {
            tables,
            granularity: Granularity::Token,
            compensation: Compensation::Excluded,
            key_blocks: Some(key_blocks),
        };
        selection.validate_any_heads()?;
        Ok(selection)
    }

    /// 每头独立 tile 映射的选择（Veda）：行号/块号上界由执行器内 tiling 校验。
    pub fn per_head_tiling(tables: Vec<Vec<Vec<usize>>>) -> Result<Self> {
        let selection = Self {
            tables,
            granularity: Granularity::Block,
            compensation: Compensation::Excluded,
            key_blocks: None,
        };
        selection.validate_any_heads()?;
        Ok(selection)
    }

    /// 稠密全覆盖选择（`rows` 行 × 全部 `key_blocks` 键块）。
    pub fn full(rows: usize, key_blocks: usize, compensation: Compensation) -> Self {
        let table = (0..rows).map(|_| (0..key_blocks).collect()).collect();
        Self {
            tables: vec![table],
            granularity: Granularity::Block,
            compensation,
            key_blocks: Some(key_blocks),
        }
    }

    /// 头 `head`、行 `row` 的已选键块（升序）。
    pub fn row(&self, head: usize, row: usize) -> &[usize] {
        &self.tables[head % self.tables.len()][row]
    }

    /// 头 `head` 的行数。
    pub fn table_rows(&self, head: usize) -> usize {
        self.tables[head % self.tables.len()].len()
    }

    /// 内部一致性校验（`heads` 为注意力头数）。
    ///
    /// 错误条件：表为空；头维不是 1 或 `heads`；任一表无查询行；行内
    /// 块号不严格升序或 ≥ 键块上界（`key_blocks = Some` 时）；
    /// `key_blocks = Some` 时各表行数不一致。
    pub fn validate(&self, heads: usize) -> Result<()> {
        if heads == 0 {
            return Err(Error::shape("注意力头数必须为正"));
        }
        self.check_tables(heads)
    }

    fn validate_any_heads(&self) -> Result<()> {
        self.check_tables(self.tables.len())
    }

    fn check_tables(&self, heads: usize) -> Result<()> {
        if self.tables.is_empty() {
            return Err(Error::shape("Selection 表为空"));
        }
        if self.tables.len() != 1 && self.tables.len() != heads {
            return Err(Error::shape(format!(
                "Selection 头维 {} ≠ 1 且 ≠ heads {heads}",
                self.tables.len()
            )));
        }
        let mut uniform_rows = None;
        for (h, table) in self.tables.iter().enumerate() {
            if table.is_empty() {
                return Err(Error::shape(format!("头 {h} 的 Selection 无查询行")));
            }
            if let Some(rows) = uniform_rows {
                if self.key_blocks.is_some() && table.len() != rows {
                    return Err(Error::shape(format!(
                        "头 {h} 行数 {} ≠ 首表行数 {rows}",
                        table.len()
                    )));
                }
            } else {
                uniform_rows = Some(table.len());
            }
            for (r, row) in table.iter().enumerate() {
                let mut previous = None;
                for &block in row {
                    if let Some(prev) = previous {
                        if block <= prev {
                            return Err(Error::shape(format!(
                                "头 {h} 行 {r} 块号未严格升序（{prev}, {block}）"
                            )));
                        }
                    }
                    if let Some(upper) = self.key_blocks {
                        if block >= upper {
                            return Err(Error::shape(format!(
                                "头 {h} 行 {r} 块号 {block} 越界（键块数 {upper}）"
                            )));
                        }
                    }
                    previous = Some(block);
                }
            }
        }
        Ok(())
    }

    /// 已选块比例：已选三元组 / 总三元组。
    pub fn ratio(&self) -> f64 {
        let key_blocks = match self.key_blocks {
            Some(blocks) if blocks > 0 => blocks,
            _ => return 0.0,
        };
        let rows = self.tables[0].len();
        let selected: usize = self
            .tables
            .iter()
            .flat_map(|table| table.iter().map(Vec::len))
            .sum();
        selected as f64 / (self.tables.len() * rows * key_blocks) as f64
    }
}

/// 恒选块范围（条件前缀 / 稠密查询行）。
///
/// 区间均为块号 `[lo, hi)`，左闭右开。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sinks {
    /// 所有查询都 token 级注意的键块（条件前缀：文本+音频）。
    pub key_blocks: (usize, usize),
    /// 注意全部键块的稠密查询块。
    pub query_blocks: (usize, usize),
}

impl Sinks {
    /// H3 T2VA 布局：所有查询看到 text+audio 前缀；text 与 audio 查询稠密。
    /// 查询行恒选”覆盖整个条件前缀，调用方可用自定义 Sinks 收窄。）
    pub fn for_prefix(prefix_tiles: usize) -> Self {
        Self {
            key_blocks: (0, prefix_tiles),
            query_blocks: (0, prefix_tiles),
        }
    }
}

/// 稀疏算法（统一开关，默认关闭——见 `SparsePolicy::dense`）。
#[derive(Clone, Debug, PartialEq)]
pub enum SparseMethod {
    /// Sol-Attn：64 token 块、统计阈值 τσ 选路 + 池化补偿。
    /// `tau` 为标准差阈值（越大越稀疏；0 = 全覆盖，与稠密一致）。
    Sol { tau: f32 },
    /// H3 SLA 路由（服务器脚本缺失，显式配置 + 文档化默认值）。
    Sla { config: sla::SlaConfig },
    /// 三维滑动窗口（帧/行/列，层间平移，边界裁剪，首尾锚点）。
    Window { config: window::WindowConfig },
    /// 动态 Top-K 块选择（局部邻域 + 全局条件 + 高分远端块）。
    TopK { config: topk::TopKConfig },
    /// 累计概率质量选择（每行变长块数，最小/最大预算）。
    Mass { config: mass::MassConfig },
    /// VSA-H3：4×4×4 视频块 + 按稀疏度选块。
    /// `gated = true` 显式请求门控粗分支——当前清单没有门控投影权重，
    /// 报“缺失资产：VSA 门控投影”，禁止伪造。
    Vsa { sparsity: f64, gated: bool },
    /// Veda：128 token 多形状块 + 分层分头预测器。
    /// 预测器权重当前清单未包含，需经 `RouteContext::veda_predictor` 注入。
    Veda {
        sparsity: f64,
        reference_sparsity: f64,
    },
}

/// 层/头/步/序列长度联合策略。
///
/// 阈值参数全部外置，不做隐式调参；固定模型后再标定。
#[derive(Clone, Debug)]
pub struct SparsePolicy {
    /// `None` = 稀疏关闭（稠密基线）。
    pub method: Option<SparseMethod>,
    /// 前 n 步强制稠密。
    pub dense_first_steps: usize,
    /// 末 m 步强制稠密。
    pub dense_last_steps: usize,
    /// 序列短于该长度走稠密。
    pub min_tokens: usize,
    /// 条件查询全可见（text+audio 查询行稠密）；应传入
    /// `RouteContext::condition_queries_dense`。
    pub condition_queries_dense: bool,
    /// 每层覆盖率（`record_layer` 填充）。
    layer_coverage: Vec<f64>,
}

impl Default for SparsePolicy {
    /// 默认稠密（稀疏算法关闭）。
    fn default() -> Self {
        Self::dense()
    }
}

impl SparsePolicy {
    /// 稠密基线：稀疏关闭，条件查询全可见。
    pub fn dense() -> Self {
        Self {
            method: None,
            dense_first_steps: 0,
            dense_last_steps: 0,
            min_tokens: 0,
            condition_queries_dense: true,
            layer_coverage: Vec::new(),
        }
    }

    /// 启用稀疏方法。
    pub fn new(
        method: SparseMethod,
        dense_first_steps: usize,
        dense_last_steps: usize,
        min_tokens: usize,
        condition_queries_dense: bool,
    ) -> Self {
        Self {
            method: Some(method),
            dense_first_steps,
            dense_last_steps,
            min_tokens,
            condition_queries_dense,
            layer_coverage: Vec::new(),
        }
    }

    /// `steps` 步中的第 `step` 步（序列长 `tokens`）是否执行稀疏。
    ///
    /// 稠密条件：方法关闭；`steps = 0`；`tokens < min_tokens`；
    /// `step < dense_first_steps`；`step ≥ steps − dense_last_steps`。
    pub fn should_be_sparse(&self, step: usize, steps: usize, tokens: usize) -> bool {
        if self.method.is_none() || steps == 0 || tokens < self.min_tokens {
            return false;
        }
        if step < self.dense_first_steps {
            return false;
        }
        if self.dense_last_steps > 0 && step >= steps.saturating_sub(self.dense_last_steps) {
            return false;
        }
        true
    }

    /// 记录每层覆盖率：`layer_coverage[layer] = ratio`。
    pub fn record_layer(&mut self, layer: usize, ratio: f64) {
        if layer >= self.layer_coverage.len() {
            self.layer_coverage.resize(layer + 1, 0.0);
        }
        self.layer_coverage[layer] = ratio;
    }

    /// 每层覆盖率表（`layers` 行；未记录层为 0 = 稠密）。
    pub fn layer_coverage(&self, layers: usize) -> Vec<f64> {
        self.layer_coverage
            .iter()
            .take(layers)
            .cloned()
            .chain(std::iter::repeat(0.0).take(layers))
            .take(layers)
            .collect()
    }
}

/// 路由输入（全部参考形态，f32）。
pub struct RouteContext<'a> {
    /// `[tokens, heads, dim]` 行主序查询。
    pub q: &'a [f32],
    /// `[tokens, heads, dim]` 行主序键。
    pub k: &'a [f32],
    /// 块映射（序列序；tile 序时输入须已重排）。
    pub tiles: &'a TileMap,
    /// 序列布局（段范围）。
    pub layout: &'a PackedLayout,
    pub heads: usize,
    pub dim: usize,
    /// 打分缩放（通常 1/√dim；Veda 内部用 1/√dim，不受此影响）。
    pub scale: f32,
    /// 层号（层间平移/分层预测用）。
    pub layer: usize,
    /// 当前步 / 总步数（步表用）。
    pub step: usize,
    pub steps: usize,
    /// 条件查询全可见。
    pub condition_queries_dense: bool,
    /// 预测器；方法为 Veda 且为 `None` → 缺失资产。
    pub veda_predictor: Option<&'a veda::VedaPredictor>,
}

impl<'a> RouteContext<'a> {
    /// 基本路由输入（无步表、无预测器）。
    pub fn new(
        q: &'a [f32],
        k: &'a [f32],
        tiles: &'a TileMap,
        layout: &'a PackedLayout,
        heads: usize,
        dim: usize,
        scale: f32,
    ) -> Self {
        Self {
            q,
            k,
            tiles,
            layout,
            heads,
            dim,
            scale,
            layer: 0,
            step: 0,
            steps: 1,
            condition_queries_dense: true,
            veda_predictor: None,
        }
    }
}

/// 统一路由入口：`SparseMethod` → `Selection`。
///
/// 错误条件：
/// - 各算法参数非法（如 Sol `tau < 0`、Mass 预算倒挂）；
/// - `Vsa { gated: true }` → 缺失资产：VSA 门控投影；
/// - `Veda` 且 `ctx.veda_predictor = None` → 缺失资产：Veda 预测器。
pub fn route(method: &SparseMethod, ctx: &RouteContext<'_>) -> Result<Selection> {
    match method {
        SparseMethod::Sol { tau } => {
            let sinks = if ctx.condition_queries_dense {
                Sinks::for_prefix(ctx.tiles.prefix_tiles)
            } else {
                Sinks {
                    key_blocks: (0, ctx.tiles.prefix_tiles),
                    query_blocks: (0, 0),
                }
            };
            sol::select(ctx, *tau, &sinks)
        }
        SparseMethod::Sla { config } => sla::select(ctx, config),
        SparseMethod::Window { config } => window::select(ctx, config),
        SparseMethod::TopK { config } => topk::select(ctx, config),
        SparseMethod::Mass { config } => mass::select(ctx, config).map(|(selection, _)| selection),
        SparseMethod::Vsa { sparsity, gated } => {
            if *gated {
                return Err(missing_asset("VSA 门控投影"));
            }
            vsa::select(ctx, *sparsity)
        }
        SparseMethod::Veda {
            sparsity,
            reference_sparsity,
        } => {
            let result = veda::select(ctx, *sparsity, *reference_sparsity)?;
            Ok(result.selection)
        }
    }
}

/// 稀疏注意力执行器。
///
/// 契约：给定 Q/K/V `[tokens, heads, dim]` 与 `Selection`，写输出
/// `[tokens, heads, dim]`。实现必须实际跳过未选键块计算（不得对完整
/// 分数矩阵加掩码）；未选块按 `Selection::compensation` 语义处理。
/// 确定性：同一输入必得同一输出。
pub trait SparseExecutor {
    /// 主机参考执行（必须实现）。
    ///
    /// 形状/布局：q/k/v/out 均为 `[tokens, heads, dim]` 行主序 f32
    /// （参考精度）；`tokens = q.len() / (heads·dim)`。
    /// 单位：返回值为 token 级打分内积计数（FLOP 计数器；稠密 = T²）。
    /// 所有权：`out` 由本函数完整写入（所有头所有行）。
    /// 错误条件：heads/dim 为零；长度不是 heads·dim 倍数；q/k/v/out
    /// 长度互不一致；`Selection` 校验失败（行号、块范围、升序）；
    /// 每头 tile 映射选择（`key_blocks = None`）用错执行器。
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
    ) -> Result<usize>;

    /// S0 内核执行。
    ///
    /// 形状/布局：q/k/v/out 为设备端 `[tokens, heads, 128]` FP16，指针
    /// 16 字节对齐；`selection` 为主机路由器输出（块索引），内核据此
    /// 跳块；`stream` 上入队。所有权：缓冲归调用方。
    /// 默认实现：无 GPU 后端（不是 CPU 回退——参考形态是 `execute_host`）。
    fn execute_device(
        &self,
        q: &DeviceSlice,
        k: &DeviceSlice,
        v: &DeviceSlice,
        out: &DeviceSlice,
        tiles: &TileMap,
        selection: &Selection,
        tokens: usize,
        heads: usize,
        scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = (q, k, v, out, tiles, selection, tokens, heads, scale, stream);
        Err(backend_missing("sparse.execute_device"))
    }
}

/// 主机参考执行器（E 组通用）：f32 存储、f64 打分/归约。
///
/// 逐查询行只遍历已选键块；`Pooled` 补偿时对每个未选非空键块补一个
/// 池化项（一次 dim 内积）。返回 token 级内积计数。
#[derive(Clone, Copy, Debug)]
pub struct HostReferenceExecutor;

impl SparseExecutor for HostReferenceExecutor {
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
        execute_host_ref(q, k, v, out, tiles, selection, heads, dim, scale)
    }
}

/// S0 稀疏注意力执行器。
///
/// 设备接口固定 head_dim = 128、Q/K/V/输出 `[tokens, heads, 128]` FP16；
/// `execute_device` 将 TileMap/Selection/valid mask 转换为设备计划后启动
/// `native/sm70/sparse.cu` 的块稀疏内核。默认构建保留参数校验并返回
/// `backend_missing("sparse.execute_device")`；绝不回退到主机计算。
#[derive(Clone, Copy, Debug, Default)]
pub struct Sm70SparseExecutor;

impl Sm70SparseExecutor {
    fn validate_device(
        q: &DeviceSlice,
        k: &DeviceSlice,
        v: &DeviceSlice,
        out: &DeviceSlice,
        tokens: usize,
        heads: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if tokens == 0 || heads == 0 {
            return Err(Error::shape(format!(
                "sparse.execute_device: tokens/heads 必须为正（tokens={tokens}, heads={heads}）"
            )));
        }
        let _ = stream;
        let expected = check_dims("sparse q/k/v/out", &[tokens, heads, 128], FP16_BYTES)?;
        for (name, view) in [("q", q), ("k", k), ("v", v), ("out", out)] {
            if view.len() != expected {
                return Err(Error::shape(format!(
                    "sparse.execute_device {name}: 实际 {} 字节，期望 {expected} 字节",
                    view.len()
                )));
            }
            expect_aligned16(name, view.as_ptr())?;
        }
        same_device(&[*q, *k, *v, *out])
    }
}

impl SparseExecutor for Sm70SparseExecutor {
    fn execute_host(
        &self,
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _out: &mut [f32],
        _tiles: &TileMap,
        _selection: &Selection,
        _heads: usize,
        _dim: usize,
        _scale: f32,
    ) -> Result<usize> {
        Err(Error::other(
            "Sm70SparseExecutor 只提供 SM70 设备执行；主机参考请用 HostReferenceExecutor",
        ))
    }

    fn execute_device(
        &self,
        q: &DeviceSlice,
        k: &DeviceSlice,
        v: &DeviceSlice,
        out: &DeviceSlice,
        tiles: &TileMap,
        selection: &Selection,
        tokens: usize,
        heads: usize,
        scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        Self::validate_device(q, k, v, out, tokens, heads, stream)?;
        if !scale.is_finite() {
            return Err(Error::spec(format!(
                "sparse.execute_device: scale 必须有限，实为 {scale}"
            )));
        }
        let plan = device::prepare_uniform(tiles, selection, tokens, heads)?;
        #[cfg(feature = "sm70")]
        {
            if stream.is_null() {
                return Err(Error::spec("sparse.execute_device: stream 不得为空"));
            }
            return device::launch_prepared(&plan, q, k, v, out, scale, stream);
        }
        #[cfg(not(feature = "sm70"))]
        {
            let _ = (plan, q, k, v, out, scale, stream);
            Err(backend_missing("sparse.execute_device"))
        }
    }
}

/// Veda 的 S0 执行器：保留每头 tiling / token 置换，设备计划通过
/// `token_order` 在 tile 序与 packed 行之间 gather/scatter。
pub struct VedaDeviceExecutor {
    route: veda::VedaRoute,
}

impl VedaDeviceExecutor {
    pub fn new(route: veda::VedaRoute) -> Self {
        Self { route }
    }

    pub fn route(&self) -> &veda::VedaRoute {
        &self.route
    }
}

impl SparseExecutor for VedaDeviceExecutor {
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
        veda::VedaHostExecutor::new(self.route.clone())
            .execute_host(q, k, v, out, tiles, selection, heads, dim, scale)
    }

    fn execute_device(
        &self,
        q: &DeviceSlice,
        k: &DeviceSlice,
        v: &DeviceSlice,
        out: &DeviceSlice,
        _tiles: &TileMap,
        selection: &Selection,
        tokens: usize,
        heads: usize,
        scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        Sm70SparseExecutor::validate_device(q, k, v, out, tokens, heads, stream)?;
        if !scale.is_finite() {
            return Err(Error::spec(format!(
                "veda.execute_device: scale 必须有限，实为 {scale}"
            )));
        }
        let plan = device::prepare_veda(&self.route, selection, tokens, heads)?;
        #[cfg(feature = "sm70")]
        {
            if stream.is_null() {
                return Err(Error::spec("veda.execute_device: stream 不得为空"));
            }
            return device::launch_prepared(&plan, q, k, v, out, scale, stream);
        }
        #[cfg(not(feature = "sm70"))]
        {
            let _ = (plan, q, k, v, out, scale, stream);
            Err(backend_missing("sparse.execute_device"))
        }
    }
}

/// 每头池化统计：块均值/块和，f64 累加（O(tokens·dim) 每头一次）。
pub(crate) struct PoolStats {
    /// `[blocks][dim]` 查询块均值。
    pub centroid: Vec<Vec<f64>>,
    /// `[blocks][dim]` 键块均值。
    pub block_key: Vec<Vec<f64>>,
    /// `[blocks][dim]` 值和。
    pub value_sum: Vec<Vec<f64>>,
}

/// 头 `head` 的池化统计。
pub(crate) fn pool_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    head: usize,
    dim: usize,
    tiles: &TileMap,
) -> PoolStats {
    let (centroid, block_key) = pool_qk(q, k, heads, head, dim, tiles);
    let blocks = tiles.blocks();
    let mut value_sum = vec![vec![0.0f64; dim]; blocks];
    for block in 0..blocks {
        for token in tiles.tile_range(block) {
            let base = (token * heads + head) * dim;
            for d in 0..dim {
                value_sum[block][d] += v[base + d] as f64;
            }
        }
    }
    PoolStats {
        centroid,
        block_key,
        value_sum,
    }
}

/// 头 `head` 的查询/键块均值（f64 累加）； 选块打分共用。
pub(crate) fn pool_qk(
    q: &[f32],
    k: &[f32],
    heads: usize,
    head: usize,
    dim: usize,
    tiles: &TileMap,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let blocks = tiles.blocks();
    let mut centroid = vec![vec![0.0f64; dim]; blocks];
    let mut block_key = vec![vec![0.0f64; dim]; blocks];
    for block in 0..blocks {
        let length = tiles.tile_lengths[block] as f64;
        for token in tiles.tile_range(block) {
            let base = (token * heads + head) * dim;
            for d in 0..dim {
                centroid[block][d] += q[base + d] as f64;
                block_key[block][d] += k[base + d] as f64;
            }
        }
        if length > 0.0 {
            for d in 0..dim {
                centroid[block][d] /= length;
                block_key[block][d] /= length;
            }
        }
    }
    (centroid, block_key)
}

/// 主机参考稀疏注意力核心（`HostReferenceExecutor` 与各算法执行器共用）。
///
/// `Compensation::Pooled` 时的池化项公式（与 mmh3 Sol-Attn 一致）：
/// - 每头统计：块键均值 `B[b,d]`、查询块均值 `C[qb,d]`、块值和
///   `S[b,d]`、全局键均值 `M[d] = (1/B)·Σ_b B[b,d]`（各块等权，含尾块）。
/// - 已选键 token `j`：打分 = (q_t · (k_j − M)) × scale（中心化只是
///   行内常数平移，softmax 不变）。
/// - 未选非空键块 `b`：打分 = (C_qb · (B_b − M)) × scale，权重 = 块长，
///   值 = S_b。
/// - 每行 softmax 用 f64 最大值减除，加权归约；无项（空选块列表）时
///   输出零行（空块保护）。
pub(crate) fn execute_host_ref(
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
    if heads == 0 || dim == 0 {
        return Err(Error::shape(format!(
            "heads/dim 必须为正（heads={heads}, dim={dim}）"
        )));
    }
    let per = heads * dim;
    for (name, tensor) in [("q", q), ("k", k), ("v", v), ("out", out)] {
        if tensor.len() % per != 0 {
            return Err(Error::shape(format!(
                "{name} 长度 {} 不是 heads·dim={per} 的倍数",
                tensor.len()
            )));
        }
    }
    let tokens = q.len() / per;
    if k.len() != q.len() || v.len() != q.len() || out.len() != q.len() {
        return Err(Error::shape(format!(
            "q/k/v/out 长度不一致（q={}, k={}, v={}, out={}）",
            q.len(),
            k.len(),
            v.len(),
            out.len()
        )));
    }
    if tokens != tiles.tokens {
        return Err(Error::shape(format!(
            "token 数 {tokens} ≠ TileMap.tokens {}",
            tiles.tokens
        )));
    }
    selection.validate(heads)?;
    if selection.key_blocks.is_none() {
        return Err(Error::shape(
            "每头 tile 映射选择（Veda）必须用 veda::VedaHostExecutor",
        ));
    }
    let key_blocks = selection.key_blocks.unwrap();
    if key_blocks != tiles.blocks() {
        return Err(Error::shape(format!(
            "Selection 键块数 {key_blocks} ≠ TileMap 块数 {}",
            tiles.blocks()
        )));
    }
    for head in 0..heads {
        let rows = selection.table_rows(head);
        let expected = match selection.granularity {
            Granularity::Block => tiles.blocks(),
            Granularity::Token => tokens,
        };
        if rows != expected {
            return Err(Error::shape(format!(
                "头 {head} 查询行数 {rows} ≠ 期望 {expected}（{:?}）",
                selection.granularity
            )));
        }
    }

    let pooled = selection.compensation == Compensation::Pooled;
    struct PooledHead {
        key_mean: Vec<f64>,
        pooled: Vec<Vec<f64>>,
        value_sum: Vec<Vec<f64>>,
    }
    let mut pooled_heads: Vec<PooledHead> = Vec::new();
    if pooled {
        let scale64 = scale as f64;
        for head in 0..heads {
            let stats = pool_head(q, k, v, heads, head, dim, tiles);
            let blocks = tiles.blocks().max(1);
            let key_mean: Vec<f64> = (0..dim)
                .map(|d| stats.block_key.iter().map(|row| row[d]).sum::<f64>() / blocks as f64)
                .collect();
            let pooled_scores: Vec<Vec<f64>> = (0..stats.centroid.len())
                .map(|qb| {
                    (0..stats.block_key.len())
                        .map(|kb| {
                            (0..dim)
                                .map(|d| {
                                    stats.centroid[qb][d] * (stats.block_key[kb][d] - key_mean[d])
                                })
                                .sum::<f64>()
                                * scale64
                        })
                        .collect()
                })
                .collect();
            pooled_heads.push(PooledHead {
                key_mean,
                pooled: pooled_scores,
                value_sum: stats.value_sum,
            });
        }
    }

    let scale64 = scale as f64;
    let mut inner_products = 0usize;
    for head in 0..heads {
        let table = &selection.tables[head % selection.tables.len()];
        for row in 0..table.len() {
            let row_blocks = &table[row];
            // 已选集合：池化补偿按“未选非空块”逐项计算，须逐位构建，
            // 不得按已选块数比例近似（全选择时零未选块，直接全真）。
            let selected_flag: Vec<bool> = if row_blocks.len() == key_blocks {
                vec![true; key_blocks]
            } else {
                let mut flag = vec![false; key_blocks];
                for &b in row_blocks {
                    flag[b] = true;
                }
                flag
            };
            let query_block = if selection.granularity == Granularity::Block {
                Some(row)
            } else {
                None
            };
            let token_range = match selection.granularity {
                Granularity::Block => tiles.tile_range(row),
                Granularity::Token => row..row + 1,
            };
            for token in token_range {
                let q_base = (token * heads + head) * dim;
                let q_row: Vec<f64> = (0..dim).map(|d| q[q_base + d] as f64).collect();
                // 已选键 token：逐个打分（实际跳过未选块）。
                let mut terms: Vec<(f64, f64, Vec<f64>)> = Vec::new();
                for &kb in row_blocks {
                    for other in tiles.tile_range(kb) {
                        let base = (other * heads + head) * dim;
                        let score: f64 = if pooled {
                            let ph = &pooled_heads[head];
                            (0..dim)
                                .map(|d| q_row[d] * (k[base + d] as f64 - ph.key_mean[d]))
                                .sum::<f64>()
                                * scale64
                        } else {
                            (0..dim)
                                .map(|d| q_row[d] * (k[base + d] as f64))
                                .sum::<f64>()
                                * scale64
                        };
                        let value: Vec<f64> = (0..dim).map(|d| v[base + d] as f64).collect();
                        terms.push((score, 1.0, value));
                        inner_products += 1;
                    }
                }
                if pooled {
                    let ph = &pooled_heads[head];
                    let query_block = query_block.unwrap_or_else(|| tiles.token_tile(token));
                    for kb in 0..key_blocks {
                        if selected_flag[kb] || tiles.tile_lengths[kb] == 0 {
                            continue;
                        }
                        let score = ph.pooled[query_block][kb];
                        let value = ph.value_sum[kb].clone();
                        terms.push((score, tiles.tile_lengths[kb] as f64, value));
                        inner_products += 1;
                    }
                }
                if terms.is_empty() {
                    // 空选块列表：输出零行（空块保护，文档化行为）。
                    let base = (token * heads + head) * dim;
                    for d in 0..dim {
                        out[base + d] = 0.0;
                    }
                    continue;
                }
                let maximum = terms
                    .iter()
                    .map(|term| term.0)
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut denominator = 0.0f64;
                let mut numerator = vec![0.0f64; dim];
                for (score, weight, value) in &terms {
                    let probability = (score - maximum).exp();
                    denominator += probability * weight;
                    for (sum, v_d) in numerator.iter_mut().zip(value) {
                        // 池化项的 value 已按块求和，只有分母需要乘块长。
                        *sum += probability * v_d;
                    }
                }
                let base = (token * heads + head) * dim;
                for d in 0..dim {
                    out[base + d] = (numerator[d] / denominator) as f32;
                }
            }
        }
    }
    Ok(inner_products)
}
