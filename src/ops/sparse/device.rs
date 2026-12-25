//! SM70 稀疏执行器的设备计划构造、ABI 与启动封装。
//!
//! 功能：
//! - 把统一 `TileMap` + `Selection`或 Veda 每头 tiling
//!   转换为设备端计划：每头 tile 边界、每 `(head, position)` 的选块 CSR
//!   Pooled 补偿的未选非空块 CSR、有效 token mask、查询 tile 映射与 token 顺序。
//! - 仅在 `feature = "sm70"` 下分配项目内 `Arena`/`DeviceBuf` 并调用自包含内核
//!   `native/sm70/sparse.cu::h3rt_sparse_attention_fp16`；默认构建不引用任何
//!   CUDA 或外部符号。
//!
//! 约束：
//! - 设备主路径只接收 `[tokens, heads, 128]` FP16 Q/K/V/输出；辅助池化统计
//!   为内核内部 FP32 累加缓冲，不改变输入输出精度。
//! - 未选块不进入 token 级 QK 循环；Pooled 时仅每个未选非空块追加一个池化项。
//! - 空块（`tile_lengths == 0`）与 `valid_mask == 0` 的 token 永不参与打分；
//!   空选块行输出零。条件前缀块与对角块由路由器写入 Selection，计划构造不删。
//! - 无 CPU 回退：默认构建的 `Sm70SparseExecutor::execute_device` 返回
//!   `backend_missing`，主机参考只由 `HostReferenceExecutor::execute_host` 提供。

use crate::error::{Error, Result};
use crate::ops::attention::HEAD_DIM;
use crate::ops::sparse::veda::VedaRoute;
use crate::ops::sparse::{Compensation, Granularity, Selection, TileMap};

/// 设备端稀疏计划审计摘要。
///
/// 单位：计数为元素/项数量。所有权：独立值；错误条件见构造函数。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevicePlanAudit {
    pub tokens: usize,
    pub heads: usize,
    pub max_key_blocks: usize,
    /// 每 `(head, token)` 选中键块项总数（含空块项）。
    pub selected_entries: usize,
    /// 选中列表里 tile 长度为 0 的项数（内核会空块保护跳过）。
    pub selected_empty_blocks: usize,
    /// Pooled 补偿未选非空块项数；Excluded 为 0。
    pub pooled_entries: usize,
    /// 有效序列位置数（`valid_mask != 0`）。
    pub valid_tokens: usize,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct PreparedLaunch {
    pub tokens: usize,
    pub heads: usize,
    pub max_key_blocks: usize,
    pub prefix_tiles: usize,
    pub pooled: bool,
    pub head_key_blocks: Vec<i32>,
    pub tile_starts: Vec<i32>,
    pub tile_lengths: Vec<i32>,
    pub selection_ptr: Vec<i32>,
    pub selection_blocks: Vec<i32>,
    pub pooled_ptr: Vec<i32>,
    pub pooled_blocks: Vec<i32>,
    pub valid_mask: Vec<u8>,
    pub query_tiles: Vec<i32>,
    pub token_order: Option<Vec<i32>>,
    pub pooled_workspace_floats: usize,
    pub audit: DevicePlanAudit,
}

fn to_i32(name: &str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::shape(format!("{name} = {value} 超出设备端 i32 范围")))
}

fn checked_mul(name: &str, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::shape(format!("{name}: {a}×{b} 溢出")))
}

fn checked_pooled_workspace(heads: usize, blocks: usize) -> Result<usize> {
    let stat = checked_mul("池化统计元素", heads, blocks)?;
    let stat = checked_mul("池化统计元素", stat, HEAD_DIM)?;
    let three_stats = stat
        .checked_mul(3)
        .ok_or_else(|| Error::shape("池化统计元素溢出"))?;
    let key_mean = checked_mul("池化全局 K 均值", heads, HEAD_DIM)?;
    let score = checked_mul("池化打分", heads, blocks)?;
    let score = checked_mul("池化打分", score, blocks)?;
    three_stats
        .checked_add(key_mean)
        .and_then(|value| value.checked_add(score))
        .ok_or_else(|| Error::shape("池化工作区元素数溢出"))
}

/// 统一 `TileMap` + `Selection` 的设备计划。
///
/// 错误条件：tokens/heads/key_blocks 越界或为 0；Selection 与 TileMap/heads/
/// granularity 不一致；Pooled 工作区大小溢出。
pub(crate) fn prepare_uniform(
    tiles: &TileMap,
    selection: &Selection,
    tokens: usize,
    heads: usize,
) -> Result<PreparedLaunch> {
    if tokens == 0 || heads == 0 {
        return Err(Error::shape(format!(
            "稀疏设备计划：tokens/heads 必须为正（tokens={tokens}, heads={heads}）"
        )));
    }
    if tiles.tokens != tokens {
        return Err(Error::shape(format!(
            "稀疏设备计划：tokens {tokens} ≠ TileMap.tokens {}",
            tiles.tokens
        )));
    }
    let blocks = tiles.blocks();
    if blocks == 0 {
        return Err(Error::shape("稀疏设备计划：TileMap 无键块"));
    }
    selection.validate(heads)?;
    let key_blocks = selection.key_blocks.ok_or_else(|| {
        Error::shape("每头 tiling 的 Selection 必须走 Veda 设备计划（prepare_veda）")
    })?;
    if key_blocks != blocks {
        return Err(Error::shape(format!(
            "稀疏设备计划：Selection 键块数 {key_blocks} ≠ TileMap 块数 {blocks}"
        )));
    }
    for head in 0..heads {
        let rows = selection.table_rows(head);
        let expected = match selection.granularity {
            Granularity::Block => blocks,
            Granularity::Token => tokens,
        };
        if rows != expected {
            return Err(Error::shape(format!(
                "稀疏设备计划：头 {head} 行数 {rows} ≠ 期望 {expected}（{:?}）",
                selection.granularity
            )));
        }
    }
    let pooled = selection.compensation == Compensation::Pooled;
    let blocks_i32 = to_i32("key_blocks", blocks)?;
    let _ = to_i32("tokens", tokens)?;
    let _ = to_i32("heads", heads)?;
    let prefix_tiles = tiles.prefix_tiles.min(blocks);

    let mut head_key_blocks = Vec::with_capacity(heads);
    let mut tile_starts = Vec::with_capacity(heads * blocks);
    let mut tile_lengths = Vec::with_capacity(heads * blocks);
    for _ in 0..heads {
        head_key_blocks.push(blocks_i32);
        for block in 0..blocks {
            tile_starts.push(to_i32("tile_start", tiles.tile_starts[block])?);
            tile_lengths.push(to_i32("tile_length", tiles.tile_lengths[block])?);
        }
    }

    // 有效 token mask 与每个位置所属 tile。TileMap 允许空块与不连续槽位。
    let mut valid_mask = vec![0u8; tokens];
    let mut position_tile = vec![0usize; tokens];
    for block in 0..blocks {
        for token in tiles.tile_range(block) {
            if token < tokens {
                valid_mask[token] = 1;
                position_tile[token] = block;
            }
        }
    }
    for token in 0..tokens {
        if valid_mask[token] == 0 {
            // 未被 tile 覆盖的位置仍归入二分映射，但 valid=0 不参与计算。
            position_tile[token] = tiles.token_tile(token);
        }
    }
    let valid_tokens = valid_mask.iter().filter(|&&v| v != 0).count();

    let mut selection_ptr = Vec::with_capacity(heads * tokens + 1);
    let mut selection_blocks = Vec::new();
    let mut pooled_ptr = Vec::with_capacity(if pooled { heads * tokens + 1 } else { 0 });
    let mut pooled_blocks = Vec::new();
    let mut query_tiles = Vec::with_capacity(heads * tokens);
    let mut selected_empty_blocks = 0usize;
    selection_ptr.push(0i32);
    if pooled {
        pooled_ptr.push(0i32);
    }
    for head in 0..heads {
        let table = &selection.tables[head % selection.tables.len()];
        for token in 0..tokens {
            let qrow = match selection.granularity {
                Granularity::Block => position_tile[token],
                Granularity::Token => token,
            };
            let row = &table[qrow];
            for &block in row {
                if tiles.tile_lengths[block] == 0 {
                    selected_empty_blocks += 1;
                }
                selection_blocks.push(to_i32("selected block", block)?);
            }
            selection_ptr.push(to_i32("selection nnz", selection_blocks.len())?);
            if pooled {
                let mut cursor = 0usize;
                let mut selected_index = 0usize;
                while selected_index < row.len() {
                    let selected = row[selected_index];
                    while cursor < selected {
                        if tiles.tile_lengths[cursor] > 0 {
                            pooled_blocks.push(to_i32("pooled block", cursor)?);
                        }
                        cursor += 1;
                    }
                    cursor = cursor.max(selected + 1);
                    selected_index += 1;
                }
                while cursor < blocks {
                    if tiles.tile_lengths[cursor] > 0 {
                        pooled_blocks.push(to_i32("pooled block", cursor)?);
                    }
                    cursor += 1;
                }
                pooled_ptr.push(to_i32("pooled nnz", pooled_blocks.len())?);
            }
            query_tiles.push(to_i32("query tile", position_tile[token])?);
        }
    }

    let pooled_workspace_floats = if pooled {
        checked_pooled_workspace(heads, blocks)?
    } else {
        0
    };
    let audit = DevicePlanAudit {
        tokens,
        heads,
        max_key_blocks: blocks,
        selected_entries: selection_blocks.len(),
        selected_empty_blocks,
        pooled_entries: pooled_blocks.len(),
        valid_tokens,
    };
    Ok(PreparedLaunch {
        tokens,
        heads,
        max_key_blocks: blocks,
        prefix_tiles,
        pooled,
        head_key_blocks,
        tile_starts,
        tile_lengths,
        selection_ptr,
        selection_blocks,
        pooled_ptr,
        pooled_blocks,
        valid_mask,
        query_tiles,
        token_order: None,
        pooled_workspace_floats,
        audit,
    })
}

/// 统一的设备计划审计入口（主机纯计算，默认构建也可调用）。
pub fn audit_uniform_plan(
    tiles: &TileMap,
    selection: &Selection,
    tokens: usize,
    heads: usize,
) -> Result<DevicePlanAudit> {
    Ok(prepare_uniform(tiles, selection, tokens, heads)?.audit)
}

/// 每头 tiling 设备计划的审计入口（主机纯计算）。
pub fn audit_veda_plan(
    route: &VedaRoute,
    selection: &Selection,
    tokens: usize,
    heads: usize,
) -> Result<DevicePlanAudit> {
    Ok(prepare_veda(route, selection, tokens, heads)?.audit)
}

/// Veda 每头 tiling 的设备计划：支持不同头不同块数；`token_order` 把
/// tile 序位置映射回 packed 行，内核按头 gather Q/K/V 并 scatter 输出。
pub(crate) fn prepare_veda(
    route: &VedaRoute,
    selection: &Selection,
    tokens: usize,
    heads: usize,
) -> Result<PreparedLaunch> {
    if tokens == 0 || heads == 0 {
        return Err(Error::shape("Veda 设备计划：tokens/heads 必须为正"));
    }
    if selection.granularity != Granularity::Block
        || selection.compensation != Compensation::Excluded
        || selection.key_blocks.is_some()
    {
        return Err(Error::shape(
            "Veda 设备计划要求块粒度、排除补偿、每头 tiling 选择",
        ));
    }
    if selection.tables.len() != heads {
        return Err(Error::shape(format!(
            "Veda 设备计划：Selection 表头维 {} ≠ heads {heads}",
            selection.tables.len()
        )));
    }
    if route.head_shape.len() < heads {
        return Err(Error::shape(format!(
            "Veda 设备计划：head_shape 行数 {} < heads {heads}",
            route.head_shape.len()
        )));
    }

    struct HeadTiling<'a> {
        starts: &'a [usize],
        lengths: &'a [usize],
        order: &'a [usize],
        table: &'a [Vec<usize>],
    }
    let mut per_head = Vec::with_capacity(heads);
    let mut max_blocks = 0usize;
    for head in 0..heads {
        let shape = route.head_shape[head];
        let tiling = route
            .tilings
            .get(shape)
            .and_then(|value| value.as_ref())
            .ok_or_else(|| Error::shape(format!("Veda 设备计划：头 {head} 缺 tiling {shape}")))?;
        if tiling.order.len() != tokens || tiling.tile_starts.len() != tiling.tile_lengths.len() {
            return Err(Error::shape(format!(
                "Veda 设备计划：头 {head} order {} ≠ tokens {tokens} 或 tile 边界长度不一致",
                tiling.order.len()
            )));
        }
        if tiling.order.iter().any(|&row| row >= tokens) {
            return Err(Error::shape(format!(
                "Veda 设备计划：头 {head} order 行号越界"
            )));
        }
        let table = &selection.tables[head];
        if table.len() != tiling.tiles() {
            return Err(Error::shape(format!(
                "Veda 设备计划：头 {head} 表行数 {} ≠ tiling tile 数 {}",
                table.len(),
                tiling.tiles()
            )));
        }
        for (row, blocks) in table.iter().enumerate() {
            for &block in blocks {
                if block >= tiling.tiles() {
                    return Err(Error::shape(format!(
                        "Veda 设备计划：头 {head} 行 {row} 块 {block} 越界（{}）",
                        tiling.tiles()
                    )));
                }
            }
        }
        max_blocks = max_blocks.max(tiling.tiles());
        per_head.push(HeadTiling {
            starts: &tiling.tile_starts,
            lengths: &tiling.tile_lengths,
            order: &tiling.order,
            table,
        });
    }
    if max_blocks == 0 {
        return Err(Error::shape("Veda 设备计划：tiling 无块"));
    }
    let _ = to_i32("max_key_blocks", max_blocks)?;
    let mut head_key_blocks = Vec::with_capacity(heads);
    let mut tile_starts = vec![0i32; heads * max_blocks];
    let mut tile_lengths = vec![0i32; heads * max_blocks];
    let mut selection_ptr = Vec::with_capacity(heads * tokens + 1);
    let mut selection_blocks = Vec::new();
    let mut valid_mask = vec![0u8; tokens];
    let mut query_tiles = vec![0i32; heads * tokens];
    let mut token_order = vec![0i32; heads * tokens];
    let mut selected_empty_blocks = 0usize;
    selection_ptr.push(0i32);

    for (head, tiling) in per_head.iter().enumerate() {
        let blocks = tiling.starts.len();
        head_key_blocks.push(to_i32("head_key_blocks", blocks)?);
        for block in 0..blocks {
            tile_starts[head * max_blocks + block] = to_i32("tile_start", tiling.starts[block])?;
            tile_lengths[head * max_blocks + block] = to_i32("tile_length", tiling.lengths[block])?;
        }
        let mut position_tile = vec![usize::MAX; tokens];
        for (pos, &token) in tiling.order.iter().enumerate() {
            token_order[head * tokens + pos] = to_i32("token_order", token)?;
            valid_mask[pos] = 1;
        }
        for (block, &start) in tiling.starts.iter().enumerate() {
            let end = start
                .checked_add(tiling.lengths[block])
                .filter(|&end| end <= tokens)
                .ok_or_else(|| {
                    Error::shape(format!("Veda 设备计划：头 {head} 块 {block} 范围越界"))
                })?;
            for pos in start..end {
                if position_tile[pos] != usize::MAX {
                    return Err(Error::shape(format!(
                        "Veda 设备计划：头 {head} 位置 {pos} 被多个块覆盖"
                    )));
                }
                position_tile[pos] = block;
            }
        }
        for pos in 0..tokens {
            let tile = position_tile[pos];
            if tile != usize::MAX {
                query_tiles[head * tokens + pos] = to_i32("query_tile", tile)?;
                let row = &tiling.table[tile];
                for &block in row {
                    if tiling.lengths[block] == 0 {
                        selected_empty_blocks += 1;
                    }
                    selection_blocks.push(to_i32("selected block", block)?);
                }
            }
            selection_ptr.push(to_i32("selection nnz", selection_blocks.len())?);
        }
    }

    let valid_tokens = valid_mask.iter().filter(|&&v| v != 0).count();
    let audit = DevicePlanAudit {
        tokens,
        heads,
        max_key_blocks: max_blocks,
        selected_entries: selection_blocks.len(),
        selected_empty_blocks,
        pooled_entries: 0,
        valid_tokens,
    };
    Ok(PreparedLaunch {
        tokens,
        heads,
        max_key_blocks: max_blocks,
        prefix_tiles: 0,
        pooled: false,
        head_key_blocks,
        tile_starts,
        tile_lengths,
        selection_ptr,
        selection_blocks,
        pooled_ptr: Vec::new(),
        pooled_blocks: Vec::new(),
        valid_mask,
        query_tiles,
        token_order: Some(token_order),
        pooled_workspace_floats: 0,
        audit,
    })
}

#[cfg(feature = "sm70")]
mod launch {
    use super::*;
    use std::ffi::c_void;

    use crate::runtime::ffi::bindings::OnecatStream;
    use crate::runtime::ffi::{FP16_BYTES, c, status_error};
    use crate::runtime::memory::{Arena, ArenaPlan, DeviceSlice, copy_h2d, same_device};

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub(super) struct H3rtSparseAttentionDesc {
        pub q: *const c_void,
        pub k: *const c_void,
        pub v: *const c_void,
        pub output: *mut c_void,
        pub tile_starts: *const i32,
        pub tile_lengths: *const i32,
        pub head_key_blocks: *const i32,
        pub selection_ptr: *const i32,
        pub selection_blocks: *const i32,
        pub pooled_ptr: *const i32,
        pub pooled_blocks: *const i32,
        pub valid_mask: *const u8,
        pub query_tiles: *const i32,
        pub token_order: *const i32,
        pub workspace: *mut c_void,
        pub tokens: i32,
        pub heads: i32,
        pub max_key_blocks: i32,
        pub prefix_tiles: i32,
        pub compensation_pooled: i32,
        pub softmax_scale: f32,
        pub stream: *mut c_void,
    }

    unsafe extern "C" {
        pub fn h3rt_sparse_attention_fp16(desc: *const H3rtSparseAttentionDesc) -> i32;
    }

    fn raw_bytes<T>(slice: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
        }
    }

    #[derive(Default)]
    struct Slots {
        head_key_blocks: usize,
        tile_starts: usize,
        tile_lengths: usize,
        selection_ptr: usize,
        selection_blocks: usize,
        pooled_ptr: Option<usize>,
        pooled_blocks: Option<usize>,
        valid_mask: usize,
        query_tiles: usize,
        token_order: Option<usize>,
        workspace: Option<usize>,
    }

    pub(super) fn execute(
        plan: &PreparedLaunch,
        q: &DeviceSlice,
        k: &DeviceSlice,
        v: &DeviceSlice,
        out: &DeviceSlice,
        scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        if !scale.is_finite() {
            return Err(Error::spec(format!(
                "稀疏设备缩放必须是有限数，实为 {scale}"
            )));
        }
        let expected = crate::runtime::ffi::check_dims(
            "q/k/v/out",
            &[plan.tokens, plan.heads, HEAD_DIM],
            FP16_BYTES,
        )?;
        for (name, view) in [("q", q), ("k", k), ("v", v), ("out", out)] {
            if view.len() != expected {
                return Err(Error::shape(format!(
                    "稀疏设备 {name}: 实际 {} 字节，期望 {expected} 字节",
                    view.len()
                )));
            }
            crate::runtime::ffi::expect_aligned16(name, view.as_ptr())?;
        }
        same_device(&[*q, *k, *v, *out])?;
        if stream.is_null() {
            return Err(Error::spec("稀疏设备执行要求非空 stream"));
        }

        let mut arena_plan = ArenaPlan::new();
        let mut slots = Slots::default();
        slots.head_key_blocks =
            arena_plan.add("head_key_blocks", vec![plan.head_key_blocks.len()], 4)?;
        slots.tile_starts = arena_plan.add("tile_starts", vec![plan.tile_starts.len()], 4)?;
        slots.tile_lengths = arena_plan.add("tile_lengths", vec![plan.tile_lengths.len()], 4)?;
        slots.selection_ptr = arena_plan.add("selection_ptr", vec![plan.selection_ptr.len()], 4)?;
        // 空选块列表时仍分配一个哨兵元素，保证 ABI 非空指针。
        slots.selection_blocks = arena_plan.add(
            "selection_blocks",
            vec![plan.selection_blocks.len().max(1)],
            4,
        )?;
        if plan.pooled {
            slots.pooled_ptr =
                Some(arena_plan.add("pooled_ptr", vec![plan.pooled_ptr.len()], 4)?);
            slots.pooled_blocks =
                Some(arena_plan.add("pooled_blocks", vec![plan.pooled_blocks.len().max(1)], 4)?);
            slots.workspace =
                Some(arena_plan.add("pooled_workspace", vec![plan.pooled_workspace_floats], 4)?);
        }
        slots.valid_mask = arena_plan.add("valid_mask", vec![plan.valid_mask.len()], 1)?;
        slots.query_tiles = arena_plan.add("query_tiles", vec![plan.query_tiles.len()], 4)?;
        if let Some(order) = &plan.token_order {
            slots.token_order = Some(arena_plan.add("token_order", vec![order.len()], 4)?);
        }
        let arena = Arena::alloc_from(arena_plan, q.session())?;

        let hkb = arena.slice(slots.head_key_blocks)?;
        copy_h2d(&hkb, raw_bytes(&plan.head_key_blocks), stream)?;
        let ts = arena.slice(slots.tile_starts)?;
        copy_h2d(&ts, raw_bytes(&plan.tile_starts), stream)?;
        let tl = arena.slice(slots.tile_lengths)?;
        copy_h2d(&tl, raw_bytes(&plan.tile_lengths), stream)?;
        let sp = arena.slice(slots.selection_ptr)?;
        copy_h2d(&sp, raw_bytes(&plan.selection_ptr), stream)?;
        let sb = arena.slice(slots.selection_blocks)?;
        if plan.selection_blocks.is_empty() {
            copy_h2d(&sb, raw_bytes(&[0i32]), stream)?;
        } else {
            copy_h2d(&sb, raw_bytes(&plan.selection_blocks), stream)?;
        }
        let valid = arena.slice(slots.valid_mask)?;
        copy_h2d(&valid, &plan.valid_mask, stream)?;
        let qt = arena.slice(slots.query_tiles)?;
        copy_h2d(&qt, raw_bytes(&plan.query_tiles), stream)?;
        let order = match slots.token_order {
            Some(slot) => {
                let view = arena.slice(slot)?;
                if let Some(values) = &plan.token_order {
                    copy_h2d(&view, raw_bytes(values), stream)?;
                }
                Some(view)
            }
            None => None,
        };
        let pp = match slots.pooled_ptr {
            Some(slot) => {
                let view = arena.slice(slot)?;
                copy_h2d(&view, raw_bytes(&plan.pooled_ptr), stream)?;
                Some(view)
            }
            None => None,
        };
        let pb = match slots.pooled_blocks {
            Some(slot) => {
                let view = arena.slice(slot)?;
                if plan.pooled_blocks.is_empty() {
                    copy_h2d(&view, raw_bytes(&[0i32]), stream)?;
                } else {
                    copy_h2d(&view, raw_bytes(&plan.pooled_blocks), stream)?;
                }
                Some(view)
            }
            None => None,
        };
        let workspace = match slots.workspace {
            Some(slot) => Some(arena.slice(slot)?),
            None => None,
        };

        let desc = H3rtSparseAttentionDesc {
            q: q.as_ptr(),
            k: k.as_ptr(),
            v: v.as_ptr(),
            output: out.as_mut_ptr(),
            tile_starts: ts.as_ptr() as *const i32,
            tile_lengths: tl.as_ptr() as *const i32,
            head_key_blocks: hkb.as_ptr() as *const i32,
            selection_ptr: sp.as_ptr() as *const i32,
            selection_blocks: sb.as_ptr() as *const i32,
            pooled_ptr: pp
                .as_ref()
                .map_or(std::ptr::null(), |view| view.as_ptr() as *const i32),
            pooled_blocks: pb
                .as_ref()
                .map_or(std::ptr::null(), |view| view.as_ptr() as *const i32),
            valid_mask: valid.as_ptr() as *const u8,
            query_tiles: qt.as_ptr() as *const i32,
            token_order: order
                .as_ref()
                .map_or(std::ptr::null(), |view| view.as_ptr() as *const i32),
            workspace: workspace
                .as_ref()
                .map_or(std::ptr::null_mut(), |view| view.as_mut_ptr()),
            tokens: plan.tokens as i32,
            heads: plan.heads as i32,
            max_key_blocks: plan.max_key_blocks as i32,
            prefix_tiles: plan.prefix_tiles as i32,
            compensation_pooled: i32::from(plan.pooled),
            softmax_scale: scale,
            stream: stream.as_raw(),
        };
        let status = unsafe { h3rt_sparse_attention_fp16(&desc) };
        if status != 0 {
            return Err(Error::device(format!(
                "sparse_attention_fp16: h3rt 内核失败（状态 {status}）"
            )));
        }
        // Arena 的所有权在本函数结束释放；同步本流，确保内核不再读取临时计划。
        let sync = unsafe { c::onecat_stream_sync(stream) };
        if !sync.is_ok() {
            return Err(status_error(sync, "sparse_attention_fp16 工作区同步"));
        }
        Ok(())
    }
}

#[cfg(feature = "sm70")]
pub(crate) fn launch_prepared(
    plan: &PreparedLaunch,
    q: &crate::runtime::memory::DeviceSlice,
    k: &crate::runtime::memory::DeviceSlice,
    v: &crate::runtime::memory::DeviceSlice,
    out: &crate::runtime::memory::DeviceSlice,
    scale: f32,
    stream: crate::runtime::ffi::bindings::OnecatStream,
) -> Result<()> {
    launch::execute(plan, q, k, v, out, scale, stream)
}
