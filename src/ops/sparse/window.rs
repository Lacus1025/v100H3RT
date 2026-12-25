//! 三维滑动窗口：按潜空间帧、行、列划分窗口。
//!
/// 规则（每层）：
/// - 窗口 = 查询块的盒范围每侧外扩 `margin`（token 单位），再按层号
///   平移 `shift`（块单位）：偏移 = shift[axis]·(layer % shift_period)
///   （Swin 式层间平移，shift_period = 2 时偶层不动、奇层平移）；
/// - 边界裁剪：窗口范围截断到网格边缘；
/// - 首尾锚点：前 `anchor_frames.0` 帧与后 `anchor_frames.1` 帧的块
///   恒选；
/// - 条件前缀（text+audio）查询块稠密，其键块恒可见；
/// - 窗口 + 锚点覆盖全网格时退化为稠密：返回与稠密一致的选块列表
///   （全覆盖选择）。
///
/// 确定性：块号升序。默认参数为文档化取值，固定模型后按标定。
///
/// 错误条件：TileMap 不是视频块映射或块尺寸与配置不符；
/// shift_period = 0；anchor 超过帧数。
use crate::error::{Error, Result};

use super::{Compensation, RouteContext, Selection, TileShape};

/// 三维滑动窗口配置。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowConfig {
    /// 块尺寸 (latent 帧, patch 行, patch 列)，须与 TileMap 一致。
    pub block: [usize; 3],
    /// 窗口半边距（token 单位）：窗口 = 查询块盒每侧外扩该边距。
    pub margin: [usize; 3],
    /// 层间平移（块单位），偏移 = shift[axis]·(layer % shift_period)。
    pub shift: [i32; 3],
    /// 平移周期（层数），须为正。
    pub shift_period: usize,
    /// 首/尾锚点帧数（帧块的块恒选）。
    pub anchor_frames: (usize, usize),
}

impl Default for WindowConfig {
    /// 文档化默认值（未标定）：1×2×2 块，帧边距 2、空间边距 8 token，
    /// 奇数层平移 (0,1,1) 块，首尾各 1 帧锚点。
    fn default() -> Self {
        Self {
            block: [1, 2, 2],
            margin: [2, 8, 8],
            shift: [0, 1, 1],
            shift_period: 2,
            anchor_frames: (1, 1),
        }
    }
}

/// 路由 → `Selection`（块粒度，排除补偿）。
pub fn select(ctx: &RouteContext<'_>, config: &WindowConfig) -> Result<Selection> {
    let tiles = ctx.tiles;
    match tiles.shape {
        TileShape::VideoCube { frame, row, col } => {
            if [frame, row, col] != config.block {
                return Err(Error::spec(format!(
                    "窗口配置块尺寸 {:?} ≠ TileMap 块尺寸 [{frame}, {row}, {col}]",
                    config.block
                )));
            }
        }
        _ => {
            return Err(Error::spec(
                "三维窗口要求视频块映射（TileShape::VideoCube）",
            ));
        }
    }
    if config.shift_period == 0 {
        return Err(Error::spec("窗口 shift_period 必须为正"));
    }
    let grid = tiles
        .video_grid
        .ok_or_else(|| Error::spec("三维窗口要求 TileMap.video_grid（视频块映射）"))?;
    let [frames, rows, cols] = grid;
    let anchor_first = config.anchor_frames.0.min(frames);
    let anchor_last = config.anchor_frames.1.min(frames);
    if config.anchor_frames.0 > frames || config.anchor_frames.1 > frames {
        return Err(Error::spec(format!(
            "锚点帧数 {:?} 超过网格帧数 {frames}",
            config.anchor_frames
        )));
    }
    let blocks = tiles.blocks();
    let prefix = tiles.prefix_tiles;
    // 层间平移（块单位）→ token 单位偏移。
    let phase = (ctx.layer % config.shift_period) as i32;
    let offset: [i64; 3] = [0, 1, 2]
        .map(|axis| config.shift[axis] as i64 * phase as i64 * config.block[axis] as i64)
        .try_into()
        .unwrap();

    // 全覆盖快速路径：首/末视频查询块的窗口范围都覆盖整个网格。
    let covers_grid = [0, 1, 2].iter().all(|&axis| {
        let margin = config.margin[axis] as i64;
        let block = config.block[axis] as i64;
        let grid_len = grid[axis] as i64;
        let first = (0i64 - margin + offset[axis], block + margin + offset[axis]);
        let count = tiles.block_counts[axis] as i64;
        let last = (
            (count - 1) * block - margin + offset[axis],
            count * block + margin + offset[axis],
        );
        first.0 <= 0 && first.1 >= grid_len && last.0 <= 0 && last.1 >= grid_len
    });
    if covers_grid {
        // 窗口覆盖全网格：退化为稠密（与稠密一致的选块列表）。
        return Ok(Selection::full(blocks, blocks, Compensation::Excluded));
    }

    let mut table = Vec::with_capacity(blocks);
    for query_block in 0..blocks {
        if query_block < prefix {
            // 条件查询行稠密。
            table.push((0..blocks).collect());
            continue;
        }
        let [qf, qr, qc] = tiles.block_coords(query_block).unwrap();
        let [box_f0, box_f1] = [
            qf * config.block[0],
            ((qf + 1) * config.block[0]).min(frames),
        ];
        let [box_r0, box_r1] = [qr * config.block[1], ((qr + 1) * config.block[1]).min(rows)];
        let [box_c0, box_c1] = [qc * config.block[2], ((qc + 1) * config.block[2]).min(cols)];
        // 窗口范围（含平移，边界裁剪）。
        let clip = |lo: i64, hi: i64, len: usize| -> (i64, i64) {
            (lo.clamp(0, len as i64), hi.clamp(0, len as i64))
        };
        let (wf0, wf1) = clip(
            box_f0 as i64 - config.margin[0] as i64 + offset[0],
            box_f1 as i64 + config.margin[0] as i64 + offset[0],
            frames,
        );
        let (wr0, wr1) = clip(
            box_r0 as i64 - config.margin[1] as i64 + offset[1],
            box_r1 as i64 + config.margin[1] as i64 + offset[1],
            rows,
        );
        let (wc0, wc1) = clip(
            box_c0 as i64 - config.margin[2] as i64 + offset[2],
            box_c1 as i64 + config.margin[2] as i64 + offset[2],
            cols,
        );
        let intersects = |b_lo: usize, b_hi: usize, w_lo: i64, w_hi: i64| {
            (b_lo as i64) < w_hi && (b_hi as i64) > w_lo
        };
        let mut row_selection = Vec::new();
        for key_block in prefix..blocks {
            let [kf, kr, kc] = tiles.block_coords(key_block).unwrap();
            let box_f = (
                kf * config.block[0],
                ((kf + 1) * config.block[0]).min(frames),
            );
            let box_r = (kr * config.block[1], ((kr + 1) * config.block[1]).min(rows));
            let box_c = (kc * config.block[2], ((kc + 1) * config.block[2]).min(cols));
            let in_window = intersects(box_f.0, box_f.1, wf0, wf1)
                && intersects(box_r.0, box_r.1, wr0, wr1)
                && intersects(box_c.0, box_c.1, wc0, wc1);
            // 首尾锚点帧。
            let in_anchor = intersects(box_f.0, box_f.1, 0, anchor_first as i64)
                || intersects(
                    box_f.0,
                    box_f.1,
                    (frames - anchor_last) as i64,
                    frames as i64,
                );
            if in_window || in_anchor {
                row_selection.push(key_block);
            }
        }
        table.push(row_selection);
    }
    Selection::block(vec![table], blocks, Compensation::Excluded)
}
