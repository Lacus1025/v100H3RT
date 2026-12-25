//! 视频 VAE 空间 tile 与时间 chunk 流水计划。
//!
//! 对照 `vae::mod` 已实现的 tile 工具（只读引用 `split_tiles` /
//! `TemporalPlan` 语义）：
//! - [`VideoTilePipeline { tile_px, time_chunk, overlap }`]：
//!   - 重叠上下文复用：相邻时间 chunk 共享边界 latent（`overlap` 个 latent
//!   帧）只算一次——[`overlap_reuses`](VideoTilePipeline::overlap_reuses)
//!   给出复用帧数（= 相邻 chunk 区间交之和，常规情形 $(\text{chunks}{-}1)
//!   \times overlap$，测试固定值）；
//!   - 预计算融合权重表：空间高/宽方向与时间方向用线性权重
//!   （位置 / 重叠跨度，与 `vae::video` 的融合语义一致——空间
//!   `row/extent`、时间 `frame/FRAME_OVERLAP`），
//!   [`fuse_weights`](VideoTilePipeline::fuse_weights) 预计算整张表，
//!     测试固定值；
//!   - tile → rank 分配：全部（空间 tile × 时间 chunk）任务按 (chunk, tile)
//!     顺序轮转分卡，任意两卡任务数差 ≤ 1；
//!   - 接缝检查钩子 [`SeamCheck { expect_equal }`]（默认关）：开启时校验
//!     相邻 tile/chunk 接缝区（线性融合一致性），关闭不校验；
//! - VAE 解码调用走 trait 签名级抽象（[`VaeDecode`]）：设备后端
//!   填充实现，本模块只规划、不解码（主机测试用合成实现）。
//!
//! 约束：纯主机计划层；不假设 GPU 存在；tile 几何与 `vae::split_tiles` /
//! `TemporalPlan` 的语义保持一致（同一套帧数规则 $F = 17k+5$、
//! $T_v = 5k+2$，见 `vae::latent`）。

use std::ops::Range;

use crate::error::{Error, Result};
use crate::vae::{FRAME_OVERLAP, SPATIAL_RATIO, TemporalPlan, TileAxis, split_tiles};

/// VAE 解码抽象（签名级）。
///
/// 主机测试用合成实现； 设备后端实现同一签名
/// 传递，本签名不变）。
pub trait VaeDecode {
    /// 解码一个 tile 任务（空间 tile × 时间 chunk），返回本 tile 的 canvas
    /// （像素值，通道优先，布局与 `vae::video` 的 canvas 一致）。
    fn decode(&self, job: &TileJob) -> Vec<f32>;
}

/// 一个 tile 解码任务（空间 tile × 时间 chunk）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileJob {
    /// 空间 tile 索引（行主序：tile_row × cols + tile_col）。
    pub tile: usize,
    /// 时间 chunk 索引。
    pub chunk: usize,
    /// 分配的 rank（`assign` 填充；规划前为 0）。
    pub rank: usize,
}

/// 接缝检查钩子（默认关）。
#[derive(Clone, Copy, Debug)]
pub struct SeamCheck {
    /// 是否校验接缝一致性（默认 false）。
    pub expect_equal: bool,
    /// 容差（rel-L2 上限，`expect_equal` 时生效）。
    pub tolerance: f32,
}

impl Default for SeamCheck {
    fn default() -> Self {
        Self {
            expect_equal: false,
            tolerance: 1e-4,
        }
    }
}

impl SeamCheck {
    /// 校验相邻块重叠区的实测值与期望（线性融合）一致。
    ///
    /// `expect_equal = false` 时直接通过（不校验）。
    ///
    /// 错误条件：长度不符；开启且 rel-L2 > tolerance。
    pub fn check(&self, observed: &[f32], expected: &[f32]) -> Result<()> {
        if !self.expect_equal {
            return Ok(());
        }
        if observed.len() != expected.len() {
            return Err(Error::shape(format!(
                "接缝检查长度不符：{}/{}",
                observed.len(),
                expected.len()
            )));
        }
        let rel = rel_l2_f32(observed, expected);
        if rel > self.tolerance {
            return Err(Error::other(format!(
                "接缝检查失败：rel-L2 {rel} 超过容差 {}",
                self.tolerance
            )));
        }
        Ok(())
    }
}

/// 融合权重表（预计算、确定性）。
///
/// 空间方向按边界逐条给权重序列（`split_tiles` 的越界重叠可能不均匀）；
/// 时间方向重叠统一为 `FRAME_OVERLAP` 帧（`vae::video::emit_canvas` 的
/// 线性权重）。
#[derive(Clone, Debug, PartialEq)]
pub struct FuseTable {
    /// 高方向每个边界的权重序列（长度 = 该边界重叠像素数，升序 i/extent）。
    pub height: Vec<Vec<f32>>,
    /// 宽方向每个边界的权重序列。
    pub width: Vec<Vec<f32>>,
    /// 时间方向权重序列（长度 FRAME_OVERLAP，frame/extent）。
    pub time: Vec<f32>,
}

/// 空间 tile + 时间 chunk 流水计划。
#[derive(Clone, Debug)]
pub struct VideoTilePipeline {
    /// 空间 tile 边长（像素，SPATIAL_RATIO 倍数）。
    tile_px: usize,
    /// 时间 chunk 起始 latent 帧数（`vae::CHUNK_TOKENS` = 5）。
    time_chunk: usize,
    /// 时间重叠 latent 帧数（`vae::CHUNK_OVERLAP_TOKENS` = 2）。
    overlap: usize,
    /// 卡数。
    ranks: usize,
    /// 接缝检查钩子（默认关）。
    seam: SeamCheck,
}

impl VideoTilePipeline {
    /// 新建。
    ///
    /// 错误条件：tile_px 为 0 或非 SPATIAL_RATIO 倍数；overlap ≥ time_chunk；
    /// ranks 为 0。
    pub fn new(tile_px: usize, time_chunk: usize, overlap: usize, ranks: usize) -> Result<Self> {
        if tile_px == 0 || !tile_px.is_multiple_of(SPATIAL_RATIO) {
            return Err(Error::shape(format!(
                "tile 边长 {tile_px} 须为 {SPATIAL_RATIO} 的正倍数"
            )));
        }
        if time_chunk == 0 || overlap >= time_chunk {
            return Err(Error::shape(format!(
                "时间 chunk {time_chunk} 须为正且重叠 {overlap} 小于 chunk"
            )));
        }
        if ranks == 0 {
            return Err(Error::spec("卡数须为正"));
        }
        Ok(Self {
            tile_px,
            time_chunk,
            overlap,
            ranks,
            seam: SeamCheck::default(),
        })
    }

    /// 开启/关闭接缝检查。
    pub fn with_seam(mut self, seam: SeamCheck) -> Self {
        self.seam = seam;
        self
    }

    pub fn tile_px(&self) -> usize {
        self.tile_px
    }

    pub fn time_chunk(&self) -> usize {
        self.time_chunk
    }

    pub fn overlap(&self) -> usize {
        self.overlap
    }

    pub fn ranks(&self) -> usize {
        self.ranks
    }

    pub fn seam(&self) -> &SeamCheck {
        &self.seam
    }

    /// 空间 tile 划分（高/宽像素轴）——复用 `vae::split_tiles` 语义。
    pub fn spatial(
        &self,
        pixel_height: usize,
        pixel_width: usize,
        overlap_min: usize,
    ) -> (TileAxis, TileAxis) {
        (
            split_tiles(pixel_height, self.tile_px, overlap_min),
            split_tiles(pixel_width, self.tile_px, overlap_min),
        )
    }

    /// 时间 chunk 列表：chunk i 的 latent 帧区间 $[first, last)$（含重叠）。
    ///
    /// 与 `TemporalPlan::chunk_tokens` 语义一致（末尾补末帧副本使各片完整，
    /// 区间裁剪到补零后的总帧数）。单帧 latent（frames == 1）走 `vae::video`
    /// 的单独路径，此处给一个 $[0, 1)$ 的单 chunk 计划。
    pub fn temporal_chunks(&self, latent_frames: usize) -> Vec<Range<usize>> {
        if latent_frames == 0 {
            return Vec::new();
        }
        if latent_frames == 1 {
            return vec![0..1];
        }
        let plan = TemporalPlan::new(latent_frames);
        let padded = latent_frames + plan.pad_tokens;
        (0..plan.chunks)
            .map(|chunk| {
                let (first, last) = TemporalPlan::chunk_tokens(chunk, padded);
                first..last
            })
            .collect()
    }

    /// chunk 数（`temporal_chunks` 长度）。
    pub fn chunk_count(&self, latent_frames: usize) -> usize {
        self.temporal_chunks(latent_frames).len()
    }

    /// 重叠上下文复用帧数：相邻 chunk 区间交之和（共享的边界 latent
    /// 只算一次，不重复解码）。
    ///
    /// 固定值：latent 37 → 12（6 边界 × 2）；latent 12 → 2；latent 7 → 0。
    pub fn overlap_reuses(&self, latent_frames: usize) -> usize {
        let chunks = self.temporal_chunks(latent_frames);
        chunks
            .windows(2)
            .map(|pair| pair[0].end.saturating_sub(pair[1].start))
            .sum()
    }

    /// 全部解码任务（(chunk, tile) 顺序，rank 未填）。
    ///
    /// 任务数 = 高 tile 数 × 宽 tile 数 × chunk 数。
    pub fn jobs(
        &self,
        pixel_height: usize,
        pixel_width: usize,
        latent_frames: usize,
        overlap_min: usize,
    ) -> Vec<TileJob> {
        let (rows, cols) = self.spatial(pixel_height, pixel_width, overlap_min);
        let tiles_per_chunk = rows.starts.len() * cols.starts.len();
        let mut jobs = Vec::with_capacity(tiles_per_chunk * self.chunk_count(latent_frames));
        for (chunk_index, _range) in self.temporal_chunks(latent_frames).into_iter().enumerate() {
            for tile_row in 0..rows.starts.len() {
                for tile_col in 0..cols.starts.len() {
                    jobs.push(TileJob {
                        tile: tile_row * cols.starts.len() + tile_col,
                        chunk: chunk_index,
                        rank: 0,
                    });
                }
            }
        }
        jobs
    }

    /// tile → rank 分配：按任务序轮转（确定性）。
    ///
    /// 负载均衡固定值：任意两卡任务数差 ≤ 1。
    pub fn assign(&self, jobs: Vec<TileJob>) -> Vec<TileJob> {
        jobs.into_iter()
            .enumerate()
            .map(|(index, mut job)| {
                job.rank = index % self.ranks;
                job
            })
            .collect()
    }

    /// 各卡任务数（诊断/负载均衡核对）。
    pub fn rank_loads(&self, jobs: &[TileJob]) -> Vec<usize> {
        let mut loads = vec![0usize; self.ranks];
        for job in jobs {
            if job.rank < self.ranks {
                loads[job.rank] += 1;
            }
        }
        loads
    }

    /// 预计算融合权重表。
    pub fn fuse_weights(
        &self,
        pixel_height: usize,
        pixel_width: usize,
        overlap_min: usize,
    ) -> FuseTable {
        let (rows, cols) = self.spatial(pixel_height, pixel_width, overlap_min);
        FuseTable {
            height: rows
                .overlaps
                .iter()
                .map(|&extent| linear_weights(extent))
                .collect(),
            width: cols
                .overlaps
                .iter()
                .map(|&extent| linear_weights(extent))
                .collect(),
            time: linear_weights(FRAME_OVERLAP),
        }
    }

    /// 按 (chunk, tile) 顺序驱动解码（trait 级抽象入口）。
    ///
    /// `decoder` 换成设备后端实现；本方法只保证任务顺序与分卡。
    pub fn run(&self, jobs: &[TileJob], decoder: &dyn VaeDecode) -> Vec<(TileJob, Vec<f32>)> {
        jobs.iter().map(|job| (*job, decoder.decode(job))).collect()
    }

    /// 接缝检查（钩子；默认关）。
    pub fn check_seam(&self, observed: &[f32], expected: &[f32]) -> Result<()> {
        self.seam.check(observed, expected)
    }
}

/// 线性融合权重：位置 $i$ / 跨度 extent，$i = 0..\text{extent}{-}1$
/// （升序；与 `vae::blend_weighted` 的调用方式一致）。
fn linear_weights(extent: usize) -> Vec<f32> {
    (0..extent).map(|i| i as f32 / extent as f32).collect()
}

/// rel-L2（f32 输入）。
fn rel_l2_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() {
        return 0.0;
    }
    let numerator: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let d = *x as f64 - *y as f64;
            d * d
        })
        .sum();
    let denominator: f64 = a.iter().map(|x| (*x as f64) * (*x as f64)).sum();
    if denominator == 0.0 {
        return 0.0;
    }
    (numerator / denominator).sqrt() as f32
}
