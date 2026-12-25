//! 图片/视频展示预处理。
//!
//! 把静图与 24 fps 参考视频变成视觉塔的输入：
//! - 静图补成帧对（两帧槽位填同一张图，mmh3 `vision.rs`，MIT）；
//! - 参考视频每 12 帧取一帧（24 fps → 2 fps），按双帧块编码，每块一个
//!   时间戳（秒）= 块内两帧时间的中点（与 mmh3 测试例 0.25/1.25 的块
//!   时间一致）；`DuplicateLast` 尾块的复制帧取下一帧位的时间（虚拟帧，
//!   保持 0.5 s 网格），尾块时间戳规则「待对照服务器 comfy 源码」；
//! - 视觉块按 2 帧 × 16×16 patch 编码，patch 排列先时间块、块内
//!   `VisionGrid::patch_order`（2×2 空间块行主序、块内行主序，mmh3，MIT），
//!   每个 patch 的值序为 (通道, 帧, 行, 列)，像素 [0, 1] 归一到 [−1, 1]
//!   （`(v − 0.5) / 0.5`）；
//! - 输出 patch 张量 `[P, 3·2·16·16]`（空间 merge 前的原始排布）与逐
//!   patch (时间戳, 网格坐标) 元数据；空间 merge 为 2 由视觉塔 merger 完成。
//!
//! 约束：
//! - 帧尺寸必须是 32（patch 16 × merge 2）的正倍数；
//! - 对应音轨不进本模块（音频波形不进 Qwen），音轨标签由 [crate::text::bpe]
//!   在视频标签之前输出；
//! - 帧时间按 24 fps 均匀网格计算（秒，f32）：第 i 帧 = i / 24。
//!
//! 错误条件：帧数或尺寸为零；双帧块两帧尺寸不一致；patch 数与网格不符。

use crate::error::{Error, Result};

/// patch 边长（像素）。
pub const PATCH: usize = 16;
/// merger 把多少 patch 边合并成一个语言 token。
pub const MERGE: usize = 2;
/// 一个视觉块的时间帧数。
pub const TEMPORAL: usize = 2;
/// 单 patch 值数：通道 × 帧 × patch 行 × patch 列。
pub const PATCH_VALUES: usize = 3 * TEMPORAL * PATCH * PATCH;
/// 源视频帧率。
pub const SOURCE_FPS: f32 = 24.0;
/// 参考视频采样步长：每 12 帧取一帧（24 fps → 2 fps）。
pub const SAMPLE_STRIDE: usize = 12;

/// patch 的行、列网格（每边 patch 数）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionGrid {
    pub height: usize,
    pub width: usize,
}

impl VisionGrid {
    /// 由像素尺寸构造；边长必须是 32 的正倍数（否则 merge 后不成整块）。
    /// 错误条件：任一边为 0 或不是 32 的倍数。
    pub fn for_picture(height: usize, width: usize) -> Result<Self> {
        if height % (PATCH * MERGE) != 0 || width % (PATCH * MERGE) != 0 {
            return Err(Error::shape(format!(
                "展示尺寸 {height}×{width} 的边长必须是 {} 的倍数",
                PATCH * MERGE
            )));
        }
        Ok(Self {
            height: height / PATCH,
            width: width / PATCH,
        })
    }

    /// patch 总数。
    pub fn patches(&self) -> usize {
        self.height * self.width
    }

    /// merger 输出的语言 token 数（每 2×2 patch 一个）。
    pub fn tokens(&self) -> usize {
        self.patches() / (MERGE * MERGE)
    }

    /// 视觉塔内的 patch 顺序：2×2 块行主序，块内 (行, 列) 行主序
    /// （mmh3 `VisionGrid::patch_order`，MIT）。
    pub fn patch_order(&self) -> Vec<(usize, usize)> {
        let mut order = Vec::with_capacity(self.patches());
        for block_row in 0..self.height / MERGE {
            for block_column in 0..self.width / MERGE {
                for row in 0..MERGE {
                    for column in 0..MERGE {
                        order.push((block_row * MERGE + row, block_column * MERGE + column));
                    }
                }
            }
        }
        order
    }
}

/// 一帧 RGB 像素 `[0, 1]`，行主序 `[height × width × 3]`。
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [f32],
}

impl Frame<'_> {
    /// 校验尺寸与像素数一致。
    /// 错误条件：尺寸为 0；像素数不是 width×height×3。
    fn check(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(Error::shape("帧尺寸不能为 0"));
        }
        if self.pixels.len() != self.width * self.height * 3 {
            return Err(Error::shape(format!(
                "像素 {} 不是 {}×{}×3",
                self.pixels.len(),
                self.width,
                self.height
            )));
        }
        Ok(())
    }
}

/// 采样后帧数为奇数时，尾块只有一个帧，按此策略处理。
///
/// `DuplicateLast`（默认）：末帧复制成第二帧槽位（与静图「补成帧对」同构，
/// mmh3 可读处仅覆盖静图情形；视频尾块规则「待对照服务器 comfy 源码」）。
/// `DropLast`：丢弃末帧，少一个块。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OddTail {
    DuplicateLast,
    DropLast,
}

/// 展示预处理选项。
#[derive(Clone, Copy, Debug)]
pub struct DisplayOptions {
    pub odd_tail: OddTail,
}

impl Default for DisplayOptions {
    fn default() -> Self {
        Self {
            odd_tail: OddTail::DuplicateLast,
        }
    }
}

/// 逐 patch 元数据。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchMeta {
    /// 所在双帧块的时间戳（秒）。
    pub timestamp: f32,
    /// patch 在网格内的行（0..grid.height）。
    pub row: usize,
    /// patch 在网格内的列（0..grid.width）。
    pub col: usize,
}

/// 展示预处理输出。
#[derive(Clone, Debug)]
pub struct MediaPatches {
    /// 每块的空间网格（所有块相同）。
    pub grid: VisionGrid,
    /// 双帧块数。
    pub blocks: usize,
    /// patch 张量 `[blocks × grid.patches(), PATCH_VALUES]`，行主序：
    /// 先时间块、块内 `patch_order`，值序 (通道, 帧, 行, 列)，[−1, 1]。
    pub patches: Vec<f32>,
    /// 逐 patch 元数据，与 patches 同序。
    pub meta: Vec<PatchMeta>,
    /// 每采样帧的时间（秒）：视频为采样帧序列，静图为 [0.0, 0.0]。
    pub frame_times: Vec<f32>,
    /// 每块时间戳（秒），长度 = blocks；提示词时间戳标签用其一。
    pub block_times: Vec<f32>,
}

impl MediaPatches {
    /// 每块的语言 token 数。
    pub fn tokens_per_block(&self) -> usize {
        self.grid.tokens()
    }

    /// 语言 token 总数（blocks × tokens_per_block）。
    pub fn tokens(&self) -> usize {
        self.blocks * self.grid.tokens()
    }

    /// 每 patch 值数（[PATCH_VALUES]）。
    pub fn values_per_patch(&self) -> usize {
        PATCH_VALUES
    }
}

/// 单帧对（双帧块）的 patch 排布，两帧同尺寸。
fn patchify_pair(grid: &VisionGrid, first: &Frame<'_>, second: &Frame<'_>, output: &mut Vec<f32>) {
    debug_assert_eq!((first.height, first.width), (second.height, second.width));
    for (row, column) in grid.patch_order() {
        for channel in 0..3 {
            for frame in [first, second] {
                for y in 0..PATCH {
                    for x in 0..PATCH {
                        let index =
                            ((row * PATCH + y) * frame.width + (column * PATCH + x)) * 3 + channel;
                        let value = frame.pixels[index];
                        output.push((value - 0.5) / 0.5);
                    }
                }
            }
        }
    }
}

/// 静图展示：补成帧对（两槽位同图），单块，时间戳 0 秒。
///
/// 输出 `[grid.patches(), PATCH_VALUES]` 与逐 patch 元数据（时间戳 0.0）。
/// 错误条件：尺寸不是 32 的倍数。
pub fn patch_picture(frame: &Frame<'_>) -> Result<MediaPatches> {
    frame.check()?;
    let grid = VisionGrid::for_picture(frame.height, frame.width)?;
    let mut patches = Vec::with_capacity(grid.patches() * PATCH_VALUES);
    patchify_pair(&grid, frame, frame, &mut patches);
    let meta = grid
        .patch_order()
        .into_iter()
        .map(|(row, col)| PatchMeta {
            timestamp: 0.0,
            row,
            col,
        })
        .collect();
    Ok(MediaPatches {
        grid,
        blocks: 1,
        patches,
        meta,
        frame_times: vec![0.0, 0.0],
        block_times: vec![0.0],
    })
}

/// 参考视频展示：24 fps 帧序列，每 12 帧取一帧，按双帧块编码。
///
/// 采样帧 i 的时间 = 12i / 24 = 0.5i 秒；块 b 的时间戳为块内两帧时间的
/// 中点（0.25 + b 秒；`DuplicateLast` 尾块的复制帧取下一帧位时间
/// 0.5(b+1) 秒）。尾块按 `options.odd_tail` 处理。
///
/// 输出 `[blocks × grid.patches(), PATCH_VALUES]` 与逐 patch 元数据。
/// 错误条件：帧序列为空；任一帧尺寸不是 32 的倍数或尺寸不一致。
pub fn patch_video(frames: &[Frame<'_>], options: DisplayOptions) -> Result<MediaPatches> {
    if frames.is_empty() {
        return Err(Error::spec("参考视频帧序列为空"));
    }
    for frame in frames {
        frame.check()?;
    }
    let (height, width) = (frames[0].height, frames[0].width);
    for frame in frames {
        if (frame.height, frame.width) != (height, width) {
            return Err(Error::shape("参考视频帧尺寸不一致"));
        }
    }
    let grid = VisionGrid::for_picture(height, width)?;

    // 每 SAMPLE_STRIDE 帧取一帧。
    let sampled: Vec<usize> = (0..frames.len()).step_by(SAMPLE_STRIDE).collect();
    let blocks = match options.odd_tail {
        OddTail::DuplicateLast => (sampled.len() + 1) / 2,
        OddTail::DropLast => sampled.len() / 2,
    };
    if blocks == 0 {
        return Err(Error::spec("参考视频采样后不足一个双帧块"));
    }

    let frame_time = |index: usize| index as f32 / SOURCE_FPS;
    // 相邻采样帧间隔（秒）：每 SAMPLE_STRIDE 源帧取一帧。
    let step = SAMPLE_STRIDE as f32 / SOURCE_FPS;
    let block_frames = |block: usize| -> (usize, usize, bool) {
        let first = sampled[2 * block];
        let duplicated = 2 * block + 1 >= sampled.len();
        let second = sampled[(2 * block + 1).min(sampled.len() - 1)];
        (first, second, duplicated)
    };
    let mut block_times = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let (first, second, duplicated) = block_frames(block);
        // 复制帧取下一帧位的时间（虚拟帧）：尾块时间戳保持块网格中点。
        let second_time = if duplicated {
            frame_time(first) + step
        } else {
            frame_time(second)
        };
        block_times.push((frame_time(first) + second_time) / 2.0);
    }

    let mut patches = Vec::with_capacity(blocks * grid.patches() * PATCH_VALUES);
    let mut meta = Vec::with_capacity(blocks * grid.patches());
    let order = grid.patch_order();
    for block in 0..blocks {
        let (first, second, _duplicated) = block_frames(block);
        let first = &frames[first];
        let second = &frames[second];
        patchify_pair(&grid, first, second, &mut patches);
        for &(row, col) in &order {
            meta.push(PatchMeta {
                timestamp: block_times[block],
                row,
                col,
            });
        }
    }

    let frame_times = sampled.iter().map(|&sample| frame_time(sample)).collect();
    Ok(MediaPatches {
        grid,
        blocks,
        patches,
        meta,
        frame_times,
        block_times,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picture_side_must_be_multiple_of_32() {
        assert!(VisionGrid::for_picture(30, 32).is_err());
        assert_eq!(
            VisionGrid::for_picture(64, 32).unwrap(),
            VisionGrid {
                height: 4,
                width: 2
            }
        );
    }

    #[test]
    fn picture_patches_normalize_and_repeat_temporal_slots() {
        // 全 0.25 的 32×32 图：归一后全 −0.5。
        let pixels = vec![0.25f32; 32 * 32 * 3];
        let boxed: &'static [f32] = Box::leak(pixels.into_boxed_slice());
        let frame = Frame {
            width: 32,
            height: 32,
            pixels: boxed,
        };
        let media = patch_picture(&frame).unwrap();
        assert_eq!(media.blocks, 1);
        assert_eq!(
            media.grid,
            VisionGrid {
                height: 2,
                width: 2
            }
        );
        assert_eq!(media.patches.len(), 4 * PATCH_VALUES);
        assert!(
            media
                .patches
                .iter()
                .all(|&value| (value + 0.5).abs() < 1e-6)
        );
        // 帧对补全：每个 patch（值序 通道×帧×16×16，每通道 2×256）
        // 的帧 0 与帧 1 逐位相同。
        let patch0 = &media.patches[..PATCH_VALUES];
        for channel in 0..3 {
            let base = channel * TEMPORAL * PATCH * PATCH;
            let per_frame = PATCH * PATCH;
            assert_eq!(
                &patch0[base..base + per_frame],
                &patch0[base + per_frame..base + 2 * per_frame]
            );
        }
        assert_eq!(media.frame_times, vec![0.0, 0.0]);
        assert_eq!(media.block_times, vec![0.0]);
        // 元数据网格坐标覆盖 2×2。
        let coords: Vec<(usize, usize)> = media.meta.iter().map(|m| (m.row, m.col)).collect();
        assert_eq!(coords, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
        assert!(media.meta.iter().all(|m| m.timestamp == 0.0));
    }
}
