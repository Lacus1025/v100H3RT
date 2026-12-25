//! Veda（128 token 多形状块 + 蒸馏预测器选块，arXiv 2605.30325）。
//!
/// 移植自项目内登记的 mmh3（MIT，`Copyright (c) 2026 Yoshimasa Niwa`）
/// `crates/mmh3-core/src/dit/veda.rs`，按本项目布局适配；许可与来源见
/// `tests/fixtures/LICENSE-mmh3`、`tests/fixtures/NOTICE-mmh3`。 T2VA
/// 只有目标视频段（无关键帧/参考段），
/// `reference_sparsity` 参数保留但当前无参考块时为空操作
/// 参考段后启用）。
///
/// 平铺：`TileShape`（t·h·w == 128）把视频网格 (帧, 行, 列) 切成盒，
/// 盒序 行盒 → 列盒 → 帧盒（外到内），盒内 token 按 packed 序；网格
/// 边缘盒更小。其余行（文本、音频）为全局 tile（序列序、每 tile 128
/// 行），放在 span tile 之后。
///
/// 预测器：每头把每个视频 tile 的 Q/K 池化为 均值/最大/最小 三段，
/// 经学习投影映射 `pooled·P + mean`（FP8 E4M3 值 × 头缩放，BF16
/// 舍入），用映射后的向量打分视频查询 tile × 视频键 tile。选择：
/// 每个视频列块（参考块 + 生成块）内按预算
/// `(1 − sparsity)·n²/columns` 取最高分（Bresenham 在查询 tile 间摊
/// 分，均值 = 预算），自身 tile 恒保留（计入预算），空 tile 永不
/// 选中；全局键 tile 恒可见，全局查询 tile 看全部非空 tile。
///
/// 预测器权重当前清单未包含：`VedaPredictor::open` 缺文件、
/// `from_safetensors` 缺元数据键/缺张量 → 明确“缺失资产”错误；
/// 合成预测器（`synthetic`，测试/合成用例）走同一接口验证网格计划。
use std::path::Path;

use crate::dit::layout::{PackedLayout, SegmentKind};
use crate::error::{Error, Result};
use crate::json;
use crate::weights::header::{DType, Index};

use super::missing_asset;
use super::{
    Compensation, Granularity, Permutation, RouteContext, Selection, SparseExecutor, TileMap,
};

/// Veda tile 长（t·h·w）。
pub const VEDA_TILE: usize = 128;
/// 发布预测器训练丢弃的视频 tile 比例。
pub const VEDA_SPARSITY: f64 = 0.9;
/// 预测器包格式标识（与 mmh3 一致）。
const BUNDLE_FORMAT: &str = "miowtion-veda-predictor-v1";

/// 128 token 盒形状 (帧, 行, 列)：t·h·w == 128。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileShape {
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

impl TileShape {
    pub fn new(t: usize, h: usize, w: usize) -> Option<Self> {
        (t * h * w == VEDA_TILE).then_some(TileShape { t, h, w })
    }

    /// 解析 `8x4x4` 形式。
    pub fn parse(text: &str) -> Option<Self> {
        let mut extents = text.split('x').map(|value| value.parse::<usize>().ok());
        let shape = Self::new(extents.next()??, extents.next()??, extents.next()??)?;
        extents.next().is_none().then_some(shape)
    }

    pub fn transposed(self) -> Self {
        TileShape {
            t: self.t,
            h: self.w,
            w: self.h,
        }
    }

    fn extents(self) -> [usize; 3] {
        [self.t, self.h, self.w]
    }

    /// `grid` 上该形状的 tile 数（含边缘盒）。
    pub fn tiles(self, grid: [usize; 3]) -> usize {
        grid.iter()
            .zip(self.extents())
            .map(|(&size, extent)| size.div_ceil(extent))
            .product()
    }

    fn spread(self) -> f64 {
        let extents = self.extents();
        *extents.iter().max().unwrap() as f64 / *extents.iter().min().unwrap() as f64
    }
}

/// 全部 2 的幂形状（按 (t, h, w) 升序）。
fn all_shapes() -> Vec<TileShape> {
    let exponent = VEDA_TILE.trailing_zeros();
    let mut shapes = Vec::new();
    for i in 0..=exponent {
        for j in 0..=exponent - i {
            shapes.push(TileShape::new(1 << i, 1 << j, 1 << (exponent - i - j)).unwrap());
        }
    }
    shapes.sort();
    shapes
}

/// `grid` 上 padding 最少的形状：tile 数最少、最接近立方、首个。
/// 网格装不下的形状只在没有任何装得下时参与。
pub fn least_padding_shape(grid: [usize; 3]) -> TileShape {
    let shapes = all_shapes();
    let fitting: Vec<TileShape> = shapes
        .iter()
        .copied()
        .filter(|shape| shape.t <= grid[0] && shape.h <= grid[1] && shape.w <= grid[2])
        .collect();
    let candidates = if fitting.is_empty() { shapes } else { fitting };
    candidates
        .into_iter()
        .min_by(|left, right| {
            left.tiles(grid)
                .cmp(&right.tiles(grid))
                .then(left.spread().total_cmp(&right.spread()))
                .then(left.cmp(right))
        })
        .unwrap()
}

/// 目标网格 (帧, 行, 列) 的每层每头形状计划。
#[derive(Clone, Debug, PartialEq)]
pub struct TilePlan {
    pub name: String,
    /// 计划搜索的目标网格。
    pub grid: [usize; 3],
    pub shapes: Vec<TileShape>,
    /// 每层每头的形状索引（`shapes` 内）。
    pub head_shape: Vec<Vec<usize>>,
}

impl TilePlan {
    /// 行列互换的转置计划。
    pub fn transposed(&self) -> Self {
        TilePlan {
            name: format!("{}_T", self.name),
            grid: [self.grid[0], self.grid[2], self.grid[1]],
            shapes: self.shapes.iter().map(|shape| shape.transposed()).collect(),
            head_shape: self.head_shape.clone(),
        }
    }

    /// 一层使用的不同形状（升序）与用它的头列表（分层分头）。
    pub fn head_groups(&self, layer: usize) -> Vec<(usize, Vec<usize>)> {
        let row = &self.head_shape[layer];
        let mut used: Vec<usize> = row.clone();
        used.sort_unstable();
        used.dedup();
        used.into_iter()
            .map(|shape| {
                let heads = (0..row.len()).filter(|&head| row[head] == shape).collect();
                (shape, heads)
            })
            .collect()
    }
}

/// 在计划（含转置）里选最贴近目标网格的：先宽高比、再帧数、再
/// padding。返回 (计划, 是否精确网格)。同成本取首个。
pub fn select_plan(plans: &[TilePlan], grid: [usize; 3]) -> Option<(TilePlan, bool)> {
    let aspect = |grid: [usize; 3]| (grid[2] as f64 / grid[1] as f64).ln();
    let target = aspect(grid);
    let cost = |plan: &TilePlan| {
        let distance = ((aspect(plan.grid) - target).abs() * 1000.0).round() as u64;
        let padding: usize = plan.shapes.iter().map(|shape| shape.tiles(grid)).sum();
        (distance, plan.grid[0].abs_diff(grid[0]), padding)
    };
    let candidates = plans
        .iter()
        .cloned()
        .chain(plans.iter().map(TilePlan::transposed));
    let mut best: Option<TilePlan> = None;
    for plan in candidates {
        if best.as_ref().is_none_or(|best| cost(&plan) < cost(best)) {
            best = Some(plan);
        }
    }
    best.map(|plan| {
        let exact = plan.grid == grid;
        (plan, exact)
    })
}

/// FP8 E4M3 (fn) 字节值（无 Inf）。
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 3) & 0xF) as i32;
    let mantissa = (bits & 0x7) as f32;
    if exponent == 0xF && bits & 0x7 == 0x7 {
        return f32::NAN;
    }
    if exponent == 0 {
        return sign * mantissa / 8.0 * 2f32.powi(-6);
    }
    sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
}

/// BF16 舍入（最近偶数）：预测器权重的舍入链。
fn bf16_round(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    f32::from_bits(bits + 0x7FFF + lsb & 0xFFFF0000)
}

/// 一层预测器的查询/键投影：`[heads, 3·dim, dim]` FP8 值 + 每头缩放。
#[derive(Clone, Debug)]
pub struct Projection {
    pub fp8: Vec<u8>,
    pub scales: Vec<f32>,
}

impl Projection {
    /// 预测器实际使用的权重值：FP8 × 头缩放，BF16 舍入。
    pub fn weight(&self, dim: usize, head: usize, row: usize, column: usize) -> f32 {
        let value = self.fp8[(head * 3 * dim + row) * dim + column];
        let scaled = fp8_e4m3_to_f32(value) * self.scales[head];
        bf16_round(scaled)
    }
}

/// Veda 预测器包：投影 + 训练时的 tile 计划。
#[derive(Clone, Debug)]
pub struct VedaPredictor {
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// 预测器训练保留的视频 tile 比例。
    pub keep_ratio: f64,
    pub plans: Vec<TilePlan>,
    /// 每层的 (查询投影, 键投影)。
    pub projections: Vec<[Projection; 2]>,
}

impl VedaPredictor {
    /// 打开预测器文件。
    ///
    /// 错误条件：文件不存在/不可读 → 缺失资产：Veda 预测器（附路径）；
    /// 头部或内容不符 → 同错误（附键/形状上下文）。
    pub fn open(path: &Path) -> Result<Self> {
        let path_text = path.display().to_string();
        let index = Index::open(path).map_err(|error| {
            missing_asset("Veda 预测器")
                .with_path(path_text.clone())
                .with_key(error.key().unwrap_or("file"))
        })?;
        Self::from_safetensors(&index).map_err(|error| error.with_path(path_text))
    }

    /// 从 safetensors 头索引构建。
    ///
    /// 校验：元数据 `format = miowtion-veda-predictor-v1`、
    /// `num_layers`/`num_heads`/`head_dim`/`keep_ratio`/
    /// `dtype = float8_e4m3fn`、`plans` JSON；每层
    /// `layers.{l}.proj_{q,k}` 为 `[heads, 3·dim, dim]` F8E4M3、
    /// `.__scale` 为 `[heads]` F32；张量总数 = 4·layers。
    /// 错误条件：缺文件（经 `open`）、缺元数据键、缺张量/形状不符、
    /// 计划不覆盖 layers×heads → 缺失资产：Veda 预测器（附键名）或
    /// `Kind::Spec`。
    pub fn from_safetensors(index: &Index) -> Result<Self> {
        let metadata = |key: &str| -> Result<&str> {
            index
                .metadata()
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_str())
                .ok_or_else(|| missing_asset("Veda 预测器").with_key(format!("metadata.{key}")))
        };
        if metadata("format")? != BUNDLE_FORMAT {
            return Err(Error::spec(format!(
                "不是 Veda 预测器（格式 {BUNDLE_FORMAT}）"
            )));
        }
        let number = |key: &str| -> Result<usize> {
            metadata(key)?
                .parse()
                .map_err(|_| Error::spec(format!("{key} 不是数字")))
        };
        let (layers, heads, head_dim) = (
            number("num_layers")?,
            number("num_heads")?,
            number("head_dim")?,
        );
        if layers == 0 || heads == 0 || head_dim == 0 {
            return Err(Error::spec("Veda 预测器 layers/heads/head_dim 必须为正"));
        }
        let keep_ratio: f64 = metadata("keep_ratio")?
            .parse()
            .map_err(|_| Error::spec("keep_ratio 不是数字"))?;
        if metadata("dtype")? != "float8_e4m3fn" {
            return Err(Error::spec(format!(
                "本项目读取 FP8 Veda 预测器，实为 {}",
                metadata("dtype")?
            )));
        }
        let plans = parse_plans(metadata("plans")?)?;
        if plans.is_empty() {
            return Err(missing_asset("Veda 预测器").with_key("metadata.plans"));
        }
        for plan in &plans {
            if plan.head_shape.len() != layers
                || plan.head_shape.iter().any(|row| {
                    row.len() != heads || row.iter().any(|&shape| shape >= plan.shapes.len())
                })
            {
                return Err(Error::spec(format!(
                    "计划 {} 不覆盖 {layers} × {heads} 头",
                    plan.name
                )));
            }
        }
        let mut projections = Vec::with_capacity(layers);
        for layer in 0..layers {
            let projection = |which: &str| -> Result<Projection> {
                let name = format!("layers.{layer}.{which}");
                let shape = vec![heads, 3 * head_dim, head_dim];
                let fp8 = read_tensor(index, &name, DType::F8E4M3, &shape)?;
                let scale_name = format!("{name}.__scale");
                let scales = read_tensor(index, &scale_name, DType::F32, &[heads])?;
                let scales: Vec<f32> = scales
                    .chunks_exact(4)
                    .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                    .collect();
                Ok(Projection { fp8, scales })
            };
            projections.push([projection("proj_q")?, projection("proj_k")?]);
        }
        if index.tensors().len() != 4 * layers {
            return Err(Error::spec(format!(
                "Veda 预测器张量数 {} ≠ 4·layers {}",
                index.tensors().len(),
                4 * layers
            )));
        }
        Ok(VedaPredictor {
            layers,
            heads,
            head_dim,
            keep_ratio,
            plans,
            projections,
        })
    }

    /// 合成预测器（测试/合成用例）：确定性伪随机 FP8 值，不是真实蒸馏
    /// 结果；接口与 `from_safetensors` 产物一致。
    pub fn synthetic(
        layers: usize,
        heads: usize,
        head_dim: usize,
        keep_ratio: f64,
        plans: Vec<TilePlan>,
    ) -> Self {
        let projections = (0..layers)
            .map(|_| {
                [
                    Projection::synthetic(heads, head_dim),
                    Projection::synthetic(heads, head_dim),
                ]
            })
            .collect();
        Self {
            layers,
            heads,
            head_dim,
            keep_ratio,
            plans,
            projections,
        }
    }
}

impl Projection {
    /// 合成投影（测试）：确定性 FP8 字节（避开 NaN 模式 0x7F/0xFF），
    /// 缩放 0.5。
    pub fn synthetic(heads: usize, dim: usize) -> Self {
        let count = heads * 3 * dim * dim;
        let fp8: Vec<u8> = (0..count)
            .map(|i| {
                let byte = (((i as u64).wrapping_mul(2654435761) >> 24) % 0x7E) as u8;
                byte
            })
            .collect();
        Self {
            fp8,
            scales: vec![0.5; heads],
        }
    }
}

/// 读单个张量的原始字节（与登记 dtype/形状核对）。
///
/// 错误条件：缺键 → 缺失资产：Veda 预测器（附键名）；dtype/形状不符 →
/// 同错误；I/O 失败 → `Kind::Io`。
fn read_tensor(index: &Index, name: &str, dtype: DType, shape: &[usize]) -> Result<Vec<u8>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};

    let info = index
        .get(name)
        .filter(|info| info.dtype == dtype && info.shape == shape)
        .ok_or_else(|| {
            missing_asset("Veda 预测器").with_key(format!("{name}（期望 {:?} {shape:?}）", dtype))
        })?;
    let path_text = index.path().display().to_string();
    let mut file = File::open(index.path()).map_err(|error| {
        Error::io(error.to_string())
            .with_path(path_text.clone())
            .with_key(name.to_owned())
    })?;
    let start = index.file_offset(info);
    let bytes = info.byte_count();
    file.seek(SeekFrom::Start(start as u64)).map_err(|error| {
        Error::io(error.to_string())
            .with_path(path_text.clone())
            .with_key(name.to_owned())
    })?;
    let mut data = vec![0u8; bytes];
    file.read_exact(&mut data).map_err(|error| {
        Error::io(format!("Veda 预测器张量读取失败: {error}"))
            .with_path(path_text.clone())
            .with_key(name.to_owned())
    })?;
    Ok(data)
}

fn parse_plans(text: &str) -> Result<Vec<TilePlan>> {
    let invalid = |name: &str| format!("tile 计划 {name} 非法");
    let value =
        json::parse(text).map_err(|error| Error::spec(format!("tile 计划 JSON: {error}")))?;
    let members = value
        .as_object()
        .ok_or_else(|| Error::spec("tile 计划不是对象"))?;
    members
        .iter()
        .map(|(name, plan)| {
            let grid: Vec<usize> = plan
                .get("grid")
                .and_then(json::Value::as_array)
                .ok_or_else(|| Error::spec(invalid(name)))?
                .iter()
                .map(|size| size.as_u64().map(|size| size as usize))
                .collect::<Option<_>>()
                .ok_or_else(|| Error::spec(invalid(name)))?;
            let shapes = plan
                .get("shapes")
                .and_then(json::Value::as_array)
                .ok_or_else(|| Error::spec(invalid(name)))?
                .iter()
                .map(|shape| shape.as_str().and_then(TileShape::parse))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| Error::spec(invalid(name)))?;
            let head_shape = plan
                .get("head_shape")
                .and_then(json::Value::as_array)
                .ok_or_else(|| Error::spec(invalid(name)))?
                .iter()
                .map(|row| {
                    row.as_array()?
                        .iter()
                        .map(|shape| shape.as_u64().map(|shape| shape as usize))
                        .collect::<Option<Vec<_>>>()
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| Error::spec(invalid(name)))?;
            let name = plan
                .get("geometry")
                .and_then(json::Value::as_str)
                .unwrap_or(name)
                .to_owned();
            Ok(TilePlan {
                grid: grid.try_into().map_err(|_| Error::spec(invalid(&name)))?,
                name,
                shapes,
                head_shape,
            })
        })
        .collect()
}

/// 布局的切分计划（一个 tile 形状）：目标 span tile + 全局 tile。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VedaTiling {
    /// tile 序位置 → packed 行。
    pub order: Vec<usize>,
    /// 每 tile 首位置（tile 序）。
    pub tile_starts: Vec<usize>,
    /// 每 tile 行数（≤ 128，可为 0）。
    pub tile_lengths: Vec<usize>,
    /// 参考 span tile 数。
    pub reference_tiles: usize,
    /// span tile 数（参考 + 目标）。
    pub video_tiles: usize,
    pub reference_tokens: usize,
    pub target_tokens: usize,
}

impl VedaTiling {
    /// 目标 span 用 `shape` 切分，其余行（文本、音频）为全局 tile。
    ///
    /// 错误条件：grid 乘积 ≠ 视频段长。
    pub fn new(layout: &PackedLayout, grid: [usize; 3], shape: TileShape) -> Result<Self> {
        let video = layout.segment(SegmentKind::Video);
        if grid.iter().product::<usize>() != video.len() {
            return Err(Error::shape(format!(
                "视频网格乘积 {} ≠ 视频段长 {}",
                grid.iter().product::<usize>(),
                video.len()
            ))
            .with_shape(grid.to_vec()));
        }
        let [frames, rows, cols] = grid;
        let TileShape { t, h, w } = shape;
        let mut tiling = Self {
            order: Vec::with_capacity(layout.len()),
            tile_starts: Vec::new(),
            tile_lengths: Vec::new(),
            reference_tiles: 0,
            video_tiles: 0,
            reference_tokens: 0,
            target_tokens: video.len(),
        };
        let mut covered = vec![false; layout.len()];
        // 目标 span：行盒 → 列盒 → 帧盒。
        for row_box in (0..rows).step_by(h) {
            for column_box in (0..cols).step_by(w) {
                for frame_box in (0..frames).step_by(t) {
                    let first = tiling.order.len();
                    for frame in frame_box..(frame_box + t).min(frames) {
                        for row in row_box..(row_box + h).min(rows) {
                            for column in column_box..(column_box + w).min(cols) {
                                let packed = video.start + (frame * rows + row) * cols + column;
                                tiling.order.push(packed);
                                covered[packed] = true;
                            }
                        }
                    }
                    tiling.tile_starts.push(first);
                    tiling.tile_lengths.push(tiling.order.len() - first);
                }
            }
        }
        tiling.video_tiles = tiling.tile_starts.len();
        // 全局 tile：其余行按序列序、每 128 行。
        let global: Vec<usize> = (0..layout.len()).filter(|&row| !covered[row]).collect();
        for chunk in global.chunks(VEDA_TILE) {
            tiling.tile_starts.push(tiling.order.len());
            tiling.tile_lengths.push(chunk.len());
            tiling.order.extend_from_slice(chunk);
        }
        Ok(tiling)
    }

    pub fn tiles(&self) -> usize {
        self.tile_starts.len()
    }

    pub fn global_tiles(&self) -> usize {
        self.tiles() - self.video_tiles
    }

    fn rows(&self, tile: usize) -> std::ops::Range<usize> {
        self.tile_starts[tile]..self.tile_starts[tile] + self.tile_lengths[tile]
    }

    /// 转成 `TileMap`（tile 序，带 order 置换）；供执行器做形状校验。
    pub fn tile_map(&self, tokens: usize) -> TileMap {
        TileMap {
            shape: super::TileShape::VedaBox { t: 0, h: 0, w: 0 },
            tile_starts: self.tile_starts.clone(),
            tile_lengths: self.tile_lengths.clone(),
            prefix_tiles: 0,
            tokens,
            video_grid: None,
            block_grid: [0, 0, 0],
            block_counts: [0, 0, 0],
            order: Some(
                Permutation::new(self.order.clone())
                    .unwrap_or_else(|_| Permutation::identity(tokens)),
            ),
        }
    }
}

/// 列块内每个视频查询 tile 保留的键块数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Keep {
    /// 全部有行 tile。
    All,
    /// 多数查询 tile `low` 个，Bresenham 模式选中的 `high` 个。
    Budget {
        low: usize,
        high: usize,
        fraction: f64,
    },
}

/// 一个视频键块列块 `[start, end)` 及其保留规则。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnBlock {
    pub start: usize,
    pub end: usize,
    pub keep: Keep,
}

impl ColumnBlock {
    /// 查询 tile `row` 在本块至多保留的 tile 数（空 tile 永不保留）。
    pub fn allowed(&self, row: usize) -> usize {
        match self.keep {
            Keep::All => self.end - self.start,
            Keep::Budget {
                low,
                high,
                fraction,
            } => {
                let extra =
                    (((row + 1) as f64) * fraction).floor() > (row as f64 * fraction).floor();
                if extra { high } else { low }
            }
        }
    }
}

/// `columns` 个 tile、`tokens` 个 token、稀疏度 `sparsity` 的保留规则：
/// 预算 = (1 − sparsity)·n²/columns，n = ceil(tokens/128)（padding tile
/// 不抬高预算）。
fn keep(sparsity: f64, tokens: usize, columns: usize) -> Keep {
    let ratio = 1.0 - sparsity;
    if ratio >= 1.0 {
        return Keep::All;
    }
    let ideal = tokens.div_ceil(VEDA_TILE) as f64;
    let budget = ratio * ideal * ideal / columns.max(1) as f64;
    if budget >= columns as f64 {
        return Keep::All;
    }
    let low = (budget.floor() as usize).clamp(1, columns);
    // 与 Veda 一致：2.3 − 2 给 0.3（先 round 再除，避免浮点噪声）。
    let fraction = ((budget - low as f64).clamp(0.0, 1.0) * 1e12).round() / 1e12;
    Keep::Budget {
        low,
        high: (low + 1).min(columns),
        fraction,
    }
}

/// tiling 的列块：参考（若切分）在前，然后目标。
pub fn column_blocks(
    tiling: &VedaTiling,
    sparsity: f64,
    reference_sparsity: f64,
) -> Vec<ColumnBlock> {
    let mut blocks = Vec::new();
    if tiling.reference_tiles > 0 {
        blocks.push(ColumnBlock {
            start: 0,
            end: tiling.reference_tiles,
            keep: keep(
                reference_sparsity,
                tiling.reference_tokens,
                tiling.reference_tiles,
            ),
        });
    }
    let columns = tiling.video_tiles - tiling.reference_tiles;
    blocks.push(ColumnBlock {
        start: tiling.reference_tiles,
        end: tiling.video_tiles,
        keep: keep(sparsity, tiling.target_tokens, columns),
    });
    blocks
}

/// 视频查询 tile `row` 对全部视频 tile 的 `scores`（f32）保留的视频键
/// tile（升序）：块内最高分，自身 tile 恒保留，并列小块号优先，空
/// tile 永不保留。
pub fn select_video_tiles(
    scores: &[f32],
    row: usize,
    tiling: &VedaTiling,
    blocks: &[ColumnBlock],
) -> Vec<usize> {
    let mut kept = Vec::new();
    for block in blocks {
        let mut candidates: Vec<(f32, usize)> = (block.start..block.end)
            .filter_map(|tile| {
                if tile == row {
                    Some((f32::INFINITY, tile))
                } else if tiling.tile_lengths[tile] > 0 {
                    Some((scores[tile], tile))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
        candidates.truncate(block.allowed(row));
        kept.extend(candidates.into_iter().map(|(_, tile)| tile));
    }
    kept.sort_unstable();
    kept
}

/// 查询 tile `query` token 级注意的全部 tile（升序）：视频查询 tile =
/// 保留的视频 tile + 全部非空全局 tile；全局查询 tile = 全部非空 tile。
pub fn attended_tiles(tiling: &VedaTiling, query: usize, kept_video: &[usize]) -> Vec<usize> {
    let all_rows = |tile: &usize| tiling.tile_lengths[*tile] > 0;
    if query >= tiling.video_tiles {
        return (0..tiling.tiles()).filter(all_rows).collect();
    }
    kept_video
        .iter()
        .copied()
        .chain((tiling.video_tiles..tiling.tiles()).filter(all_rows))
        .collect()
}

/// 预测器视角的一个头：每个视频 tile 的投影向量 `[video tiles, dim]`
/// （均值/最大/最小池化 → `pooled·P + mean`）。
pub fn predicted_tiles(
    x: &[f32],
    heads: usize,
    head: usize,
    tiling: &VedaTiling,
    projection: &Projection,
) -> Vec<f32> {
    let dim = x.len() / (tiling.order.len() * heads);
    let mut out = Vec::with_capacity(tiling.video_tiles * dim);
    for tile in 0..tiling.video_tiles {
        let mut pooled = vec![0.0f32; 3 * dim];
        let rows = tiling.rows(tile);
        if !rows.is_empty() {
            for index in 0..dim {
                let values = rows
                    .clone()
                    .map(|position| x[(tiling.order[position] * heads + head) * dim + index]);
                let sum: f64 = values.clone().map(f64::from).sum();
                pooled[index] = (sum / rows.len() as f64) as f32;
                pooled[dim + index] = values.clone().fold(f32::MIN, f32::max);
                pooled[2 * dim + index] = values.fold(f32::MAX, f32::min);
            }
        }
        for column in 0..dim {
            let projected: f64 = (0..3 * dim)
                .map(|row| pooled[row] as f64 * projection.weight(dim, head, row, column) as f64)
                .sum();
            out.push((projected + pooled[column] as f64) as f32);
        }
    }
    out
}

/// 路由结果：选择 + 每形状 tiling + 保留计数。
#[derive(Clone, Debug)]
pub struct VedaRoute {
    /// 每头表、块号在该头 tiling 编号内（`Selection::key_blocks = None`）。
    pub selection: Selection,
    /// 每形状索引的 tiling（`None` = 该形状本层未用）。
    pub tilings: Vec<Option<VedaTiling>>,
    /// 每头的形状索引（计划 head_shape[layer]）。
    pub head_shape: Vec<usize>,
    /// 视频查询 tile 保留的视频 tile 总数。
    pub kept: usize,
    /// 本层投影（预测器）。
    pub projections: [Projection; 2],
    pub sparsity: f64,
    pub reference_sparsity: f64,
}

impl VedaRoute {
    /// 每层覆盖率：每头 (保留 tile 行) 占总 (tile × tile) 的比例。
    pub fn ratio(&self) -> f64 {
        let mut selected = 0usize;
        let mut total = 0usize;
        for (head, table) in self.selection.tables.iter().enumerate() {
            let shape = self.head_shape[head % self.head_shape.len()];
            let tiling = self
                .tilings
                .get(shape)
                .and_then(|t| t.as_ref())
                .expect("每形状 tiling");
            let tiles = tiling.tiles();
            for row in table {
                selected += row.len();
            }
            total += tiles * tiles;
        }
        selected as f64 / total.max(1) as f64
    }
}

/// 路由：预测器选块 → `VedaRoute`。
///
/// 形状：`ctx.q/ctx.k` 为 `[tokens, heads, dim]` 行主序 f32（packed 序；
/// 执行时按各头 tiling 的 order 取行）。错误条件：无预测器 →
/// 缺失资产：Veda 预测器；计划不覆盖网格 → 缺失资产：Veda 预测器 tile
/// 计划；层/头超出预测器 → `Kind::Spec`；TileMap 无视频网格 →
/// `Kind::Spec`。
pub fn select(ctx: &RouteContext<'_>, sparsity: f64, reference_sparsity: f64) -> Result<VedaRoute> {
    if !(0.0 <= sparsity && sparsity < 1.0)
        || !(0.0 <= reference_sparsity && reference_sparsity < 1.0)
    {
        return Err(Error::spec(format!(
            "Veda sparsity 必须在 [0, 1)（sparsity={sparsity}, reference={reference_sparsity}）"
        )));
    }
    let predictor = ctx
        .veda_predictor
        .ok_or_else(|| missing_asset("Veda 预测器"))?;
    let grid = ctx
        .tiles
        .video_grid
        .ok_or_else(|| Error::spec("Veda 需要 TileMap.video_grid（视频块映射）"))?;
    if ctx.layer >= predictor.layers {
        return Err(Error::spec(format!(
            "层 {} 超出预测器层数 {}",
            ctx.layer, predictor.layers
        ))
        .with_layer(ctx.layer));
    }
    if ctx.heads != predictor.heads || ctx.dim != predictor.head_dim {
        return Err(Error::spec(format!(
            "预测器规格 {} 头 × {} ≠ 路由 {} 头 × {}",
            predictor.heads, predictor.head_dim, ctx.heads, ctx.dim
        )));
    }
    let (plan, _exact) = select_plan(&predictor.plans, grid)
        .ok_or_else(|| missing_asset("Veda 预测器 tile 计划").with_shape(grid.to_vec()))?;
    let head_shape = plan.head_shape[ctx.layer].clone();
    let mut tilings: Vec<Option<VedaTiling>> = vec![None; plan.shapes.len()];
    for &shape in &head_shape {
        if tilings[shape].is_none() {
            tilings[shape] = Some(VedaTiling::new(ctx.layout, grid, plan.shapes[shape])?);
        }
    }
    let projections = predictor.projections[ctx.layer].clone();
    let scale = (ctx.dim as f64).sqrt().recip() as f32;
    let mut tables = Vec::with_capacity(ctx.heads);
    let mut kept_total = 0usize;
    for head in 0..ctx.heads {
        let tiling = tilings[head_shape[head]].as_ref().expect("每形状 tiling");
        let blocks = column_blocks(tiling, sparsity, reference_sparsity);
        let queries = predicted_tiles(ctx.q, ctx.heads, head, tiling, &projections[0]);
        let keys = predicted_tiles(ctx.k, ctx.heads, head, tiling, &projections[1]);
        let mut table = Vec::with_capacity(tiling.tiles());
        for query_tile in 0..tiling.tiles() {
            let kept = if query_tile < tiling.video_tiles {
                let pooled = &queries[query_tile * ctx.dim..(query_tile + 1) * ctx.dim];
                let scores: Vec<f32> = keys
                    .chunks_exact(ctx.dim)
                    .map(|other| {
                        let dot: f32 = pooled.iter().zip(other).map(|(a, b)| a * b).sum();
                        dot * scale
                    })
                    .collect();
                let kept = select_video_tiles(&scores, query_tile, tiling, &blocks);
                kept_total += kept.len();
                kept
            } else {
                Vec::new()
            };
            table.push(attended_tiles(tiling, query_tile, &kept));
        }
        tables.push(table);
    }
    let selection = Selection::per_head_tiling(tables)?;
    Ok(VedaRoute {
        selection,
        tilings,
        head_shape,
        kept: kept_total,
        projections,
        sparsity,
        reference_sparsity,
    })
}

/// 执行器：持有每头 tiling。
///
/// `execute_host` 的 `tiles` 参数仅用于 token 数校验（本层任一
/// `VedaTiling::tile_map` 即可）；块号按各头自己的 tiling 编号。
/// 打分缩放用 1/√dim（Veda 约定，不受 `scale` 参数影响）。
pub struct VedaHostExecutor {
    route: VedaRoute,
}

impl VedaHostExecutor {
    pub fn new(route: VedaRoute) -> Self {
        Self { route }
    }

    pub fn route(&self) -> &VedaRoute {
        &self.route
    }
}

impl SparseExecutor for VedaHostExecutor {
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
        _scale: f32,
    ) -> Result<usize> {
        let route = &self.route;
        if heads == 0 || dim == 0 {
            return Err(Error::shape("heads/dim 必须为正"));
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
            return Err(Error::shape("q/k/v/out 长度不一致"));
        }
        if selection.granularity != Granularity::Block
            || selection.compensation != Compensation::Excluded
            || selection.key_blocks.is_some()
        {
            return Err(Error::shape(
                "Veda 执行器要求块粒度、排除补偿、每头 tile 映射选择",
            ));
        }
        if selection.tables.len() != heads {
            return Err(Error::shape(format!(
                "Veda 选择表头维 {} ≠ heads {heads}",
                selection.tables.len()
            )));
        }
        let scale = (dim as f64).sqrt().recip();
        let mut inner_products = 0usize;
        for head in 0..heads {
            let tiling = route
                .tilings
                .get(route.head_shape[head])
                .and_then(|t| t.as_ref())
                .expect("每形状 tiling");
            if tokens != tiling.order.len() {
                return Err(Error::shape(format!(
                    "token 数 {tokens} ≠ tiling 行数 {}",
                    tiling.order.len()
                )));
            }
            let table = &selection.tables[head];
            if table.len() != tiling.tiles() {
                return Err(Error::shape(format!(
                    "头 {head} 行数 {} ≠ tiling tile 数 {}",
                    table.len(),
                    tiling.tiles()
                )));
            }
            for query_tile in 0..tiling.tiles() {
                // 路由表行已是完整注意 tile 列表（视频 tile = 保留视频 +
                // 全部非空全局；全局 tile = 全部非空），直接展开 token，
                // 不再调 attended_tiles，避免全局 tile 重复计入。
                let keys: Vec<usize> = table[query_tile]
                    .iter()
                    .flat_map(|tile| tiling.rows(*tile).map(|position| tiling.order[position]))
                    .collect();
                for position in tiling.rows(query_tile) {
                    let token = tiling.order[position];
                    let q_base = (token * heads + head) * dim;
                    let logits: Vec<f64> = keys
                        .iter()
                        .map(|&other| {
                            let base = (other * heads + head) * dim;
                            (0..dim)
                                .map(|d| q[q_base + d] as f64 * (k[base + d] as f64))
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    inner_products += keys.len();
                    if keys.is_empty() {
                        for d in 0..dim {
                            out[q_base + d] = 0.0;
                        }
                        continue;
                    }
                    let maximum = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> =
                        logits.iter().map(|logit| (logit - maximum).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for d in 0..dim {
                        let sum: f64 = keys
                            .iter()
                            .zip(&weights)
                            .map(|(&other, weight)| {
                                weight * (v[(other * heads + head) * dim + d] as f64)
                            })
                            .sum();
                        out[q_base + d] = (sum / total) as f32;
                    }
                }
            }
        }
        let _ = tiles;
        Ok(inner_products)
    }
}
