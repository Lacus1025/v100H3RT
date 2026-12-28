//! 稀疏注意力稀疏注意力与视频 token 压缩测试。
//!
//! 全部走主机参考执行（f32 存储 / f64 打分），真实计算、无固定输出：
//! - 公共接口：TileMap 块边界/尾块/前缀块、Permutation 双射往返、
//!   空块保护（空查询块/空选块列表输出零行、不 panic）；
//! - 确定性并列：完全相等的打分 → 选块顺序稳定（两次运行相同，
//!   同分小块号优先）；
//! - 跳过证明：执行器内积计数等于已选块量级（严格小于稠密；
//!   零稀疏度时等于稠密）；
//! - 稠密对照：零稀疏度输出 vs 朴素 f64 稠密参考 rel-L2 ≤ 1e-6；
//! - Sol-Attn：τ=0 稠密对照、τ 选路固定值（sink/对角）
//!   Pooled 与 Excluded 补偿差异；
//! - SLA：步数表固定值 + 选块固定值（音频保护/条件保护/末步稠密）；
//! - 三维窗口：选块固定值、层间平移、窗口覆盖全网格退化为稠密；
//! - Top-K：选块固定值 + 确定性并列 + 执行计数；
//! - 累计概率质量：选块固定值与统计、全质量稠密对照、与对照；
//! - VSA：平铺/置换固定值、缺失资产错误（VSA 门控投影）、执行；
//! - Veda：形状/计划/tiling/保留预算固定值、合成预测器文件加载
//!   与缺失资产、路由执行（零稀疏稠密对照）；
//! - 联合策略：步/长度门控、每层覆盖率；
//! - 跨步复用：复用次数固定值 + 失效条件逐项覆盖；
//! - 合并还原：恒等路径逐位一致、合并组固定值、还原行数。

mod common;

use std::time::Instant;

use common::{Tensor, emit_header, write_long};
use v100h3rt::dit::layout::PackedLayout;
use v100h3rt::error::Kind;
use v100h3rt::ops::sparse::mass::{MassConfig, select as mass_select};
use v100h3rt::ops::sparse::merge::{MergeConfig, MergeMetric, build_plan};
use v100h3rt::ops::sparse::reuse::{ReuseConfig, RouteKey, SelectionList, score_sigma};
use v100h3rt::ops::sparse::runner::{
    PlannedSparse, SparseRunner, audit_device_plan, audit_veda_device_plan,
};
use v100h3rt::ops::sparse::sla::{SlaConfig, is_sparse_step};
use v100h3rt::ops::sparse::topk::TopKConfig;
use v100h3rt::ops::sparse::veda::TileShape as VedaBox;
use v100h3rt::ops::sparse::veda::{
    TilePlan, VedaHostExecutor, VedaPredictor, VedaTiling, attended_tiles, column_blocks,
    least_padding_shape, select as veda_select, select_plan, select_video_tiles,
};
use v100h3rt::ops::sparse::vsa::{VsaHostExecutor, VsaPlan};
use v100h3rt::ops::sparse::window::WindowConfig;
use v100h3rt::ops::sparse::{
    Compensation, Granularity, HostReferenceExecutor, Permutation, RouteContext, Selection,
    Sm70SparseExecutor, SparseExecutor, SparseMethod, SparsePolicy, TileMap, TileShape,
    VedaDeviceExecutor, route,
};
use v100h3rt::runtime::ffi::bindings::OnecatStream;
use v100h3rt::runtime::memory::DeviceSlice;
use v100h3rt::weights::header::DType;

/// 公共 fixture：text 6 + audio 8 + video 16，T = 30，视频网格 [4, 2, 2]。
fn layout_small() -> PackedLayout {
    PackedLayout::build(6, 4, 4, 4, 4).unwrap()
}

/// VSA fixture：text 64 + audio 32 + video 128，T = 224，视频网格 [8, 4, 4]。
fn layout_vsa() -> PackedLayout {
    PackedLayout::build(64, 8, 8, 8, 16).unwrap()
}

/// Veda fixture：text 8 + audio 8 + video 1024，T = 1040，视频网格 [16, 8, 8]。
fn layout_veda() -> PackedLayout {
    PackedLayout::build(8, 16, 16, 16, 4).unwrap()
}

fn zeros(n: usize) -> Vec<f32> {
    vec![0.0f32; n]
}

/// 确定性伪随机序列（LCG），取值 [−1, 1)。
fn lcg_values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.max(1);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f64 / 0x0100_0000 as f64 * 2.0 - 1.0
        })
        .map(|x| x as f32)
        .collect()
}

/// 朴素 f64 参考：只在给定键 token 集合上打分（不加掩码，不生成
/// 未指定键的分数）。`keys` 为空时输出零行（与执行器空块保护一致）。
fn partial_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    dim: usize,
    scale: f64,
    keys: &[usize],
) -> Vec<f32> {
    let tokens = q.len() / (heads * dim);
    let mut out = vec![0.0f32; q.len()];
    for t in 0..tokens {
        for h in 0..heads {
            let qb = (t * heads + h) * dim;
            let q_row: Vec<f64> = (0..dim).map(|d| q[qb + d] as f64).collect();
            let scores: Vec<f64> = keys
                .iter()
                .map(|&j| {
                    let kb = (j * heads + h) * dim;
                    (0..dim).map(|d| q_row[d] * (k[kb + d] as f64)).sum::<f64>() * scale
                })
                .collect();
            if keys.is_empty() {
                continue;
            }
            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = scores.iter().map(|s| (s - mx).exp()).sum();
            for d in 0..dim {
                let sum: f64 = keys
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| {
                        let kb = (j * heads + h) * dim;
                        (scores[i] - mx).exp() * (v[kb + d] as f64)
                    })
                    .sum();
                out[qb + d] = (sum / total) as f32;
            }
        }
    }
    out
}

/// 朴素 f64 稠密参考（全序列 softmax）。
fn dense_ref(q: &[f32], k: &[f32], v: &[f32], heads: usize, dim: usize, scale: f64) -> Vec<f32> {
    let tokens = q.len() / (heads * dim);
    partial_ref(q, k, v, heads, dim, scale, &(0..tokens).collect::<Vec<_>>())
}

/// 相对 L2 误差（分母取 max(1e-12, ‖b‖)）。
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let diff: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum();
    let norm: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum();
    diff.sqrt() / norm.sqrt().max(1e-12)
}

/// 路由上下文（层 0、步 0/总 1 步、条件查询全可见、无预测器）。
fn ctx<'a>(
    q: &'a [f32],
    k: &'a [f32],
    tiles: &'a TileMap,
    layout: &'a PackedLayout,
    heads: usize,
    dim: usize,
) -> RouteContext<'a> {
    RouteContext::new(
        q,
        k,
        tiles,
        layout,
        heads,
        dim,
        (dim as f64).sqrt().recip() as f32,
    )
}

/// `Selection` 不含 PartialEq：逐字段比较（确定性测试用）。
fn same_selection(a: &Selection, b: &Selection) -> bool {
    a.tables == b.tables
        && a.granularity == b.granularity
        && a.compensation == b.compensation
        && a.key_blocks == b.key_blocks
}

/// 主机参考执行器对给定选择应报告的内积计数（FLOP 计数器）。
///
/// Excluded：每行 = 行内查询行数 × Σ(已选块长)；
/// Pooled：另加每个未选非空块一个池化项（每查询行 +1）。
fn expected_inner(tiles: &TileMap, selection: &Selection, heads: usize) -> usize {
    let key_blocks = selection.key_blocks.unwrap_or(tiles.blocks());
    let per_table = |table: &Vec<Vec<usize>>| {
        let mut count = 0usize;
        for (row, row_blocks) in table.iter().enumerate() {
            let row_tokens = match selection.granularity {
                Granularity::Block => tiles.tile_lengths[row],
                Granularity::Token => 1,
            };
            let selected: usize = row_blocks.iter().map(|&b| tiles.tile_lengths[b]).sum();
            count += row_tokens * selected;
            if selection.compensation == Compensation::Pooled {
                let unselected_nonempty = (0..key_blocks)
                    .filter(|&b| !row_blocks.contains(&b) && tiles.tile_lengths[b] > 0)
                    .count();
                count += row_tokens * unselected_nonempty;
            }
        }
        count
    };
    if selection.tables.len() == heads {
        selection.tables.iter().map(|t| per_table(t)).sum()
    } else {
        heads * per_table(&selection.tables[0])
    }
}

#[test]
fn tile_map_linear_boundaries_and_errors() {
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    assert_eq!(tiles.blocks(), 5);
    assert_eq!(tiles.tile_starts, vec![0, 6, 12, 18, 24]);
    assert_eq!(tiles.tile_lengths, vec![6, 6, 6, 6, 6]);
    assert_eq!(tiles.prefix_tiles, 2);
    assert_eq!(tiles.prefix_tokens(), 12);
    assert_eq!(tiles.block_counts, [5, 1, 1]);
    assert_eq!(tiles.token_tile(0), 0);
    assert_eq!(tiles.token_tile(11), 1);
    assert_eq!(tiles.token_tile(12), 2);
    assert_eq!(tiles.token_tile(29), 4);

    // 尾块截断：30 不是 8 的倍数。
    let tail = TileMap::linear(30, 8, 12).unwrap();
    assert_eq!(tail.blocks(), 4);
    assert_eq!(tail.tile_lengths, vec![8, 8, 8, 6]);
    assert_eq!(tail.prefix_tiles, 2); // ceil(12/8)
    assert_eq!(tail.tile_range(3), 24..30);
    assert_eq!(tail.token_tile(24), 3);
    assert_eq!(tail.token_tile(29), 3);

    assert!(TileMap::linear(10, 0, 0).is_err()); // 块长为零
    assert!(TileMap::linear(10, 4, 12).is_err()); // 前缀超出序列长
}

#[test]
fn permutation_roundtrip_and_validation() {
    let perm = Permutation::new(vec![2, 0, 1]).unwrap();
    assert_eq!(perm.inverse(), &[1usize, 2, 0]);
    let rows = vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
    let reordered = perm.apply_rows(&rows, 2).unwrap();
    assert_eq!(reordered, vec![4.0, 5.0, 0.0, 1.0, 2.0, 3.0]);
    assert_eq!(perm.restore_rows(&reordered, 2).unwrap(), rows);
    assert!(Permutation::identity(3).is_identity());
    assert!(!perm.is_identity());
    assert!(Permutation::new(vec![0, 0]).is_err()); // 重复（非双射）
    assert!(Permutation::new(vec![0, 2]).is_err()); // 行号越界
    assert!(perm.apply_rows(&rows, 3).is_err()); // 行宽不符
}

#[test]
fn empty_block_protection_outputs_zero_rows() {
    // 手造块映射：24 token，块 [0,8) [8,8)（空）[16,24)。
    let tiles = TileMap {
        shape: TileShape::Linear { size: 8 },
        tile_starts: vec![0, 8, 16],
        tile_lengths: vec![8, 0, 8],
        prefix_tiles: 1,
        tokens: 24,
        video_grid: None,
        block_grid: [0, 0, 0],
        block_counts: [3, 1, 1],
        order: None,
    };
    let heads = 2;
    let dim = 4;
    let n = 24 * heads * dim;
    let q = lcg_values(n, 21);
    let k = lcg_values(n, 22);
    let v = lcg_values(n, 23);
    let selection = Selection::block(
        vec![
            vec![vec![0], vec![], vec![2]],
            vec![vec![0], vec![], vec![2]],
        ],
        3,
        Compensation::Excluded,
    )
    .unwrap();
    let mut out = vec![0.0f32; n];
    let count = HostReferenceExecutor
        .execute_host(&q, &k, &v, &mut out, &tiles, &selection, heads, dim, 0.5)
        .unwrap();
    // 空选块行不产生内积：每头 8×8 + 0 + 8×8 = 128。
    assert_eq!(count, expected_inner(&tiles, &selection, heads));
    assert_eq!(count, 256);
    // 空选块列表（查询块 1）：token 8..16 输出零行。
    for t in 8..16 {
        for h in 0..heads {
            for d in 0..dim {
                assert_eq!(out[(t * heads + h) * dim + d], 0.0);
            }
        }
    }
    // 非空行与“只在已选键上打分”的 f64 参考一致。
    let ref_a = partial_ref(&q, &k, &v, heads, dim, 0.5, &(0..8).collect::<Vec<_>>());
    let ref_b = partial_ref(&q, &k, &v, heads, dim, 0.5, &(16..24).collect::<Vec<_>>());
    for t in 0..8 {
        assert!(
            rel_l2(
                &out[t * heads * dim..(t + 1) * heads * dim],
                &ref_a[t * heads * dim..(t + 1) * heads * dim]
            ) <= 1e-6,
            "token {t}"
        );
    }
    for t in 16..24 {
        assert!(
            rel_l2(
                &out[t * heads * dim..(t + 1) * heads * dim],
                &ref_b[t * heads * dim..(t + 1) * heads * dim]
            ) <= 1e-6,
            "token {t}"
        );
    }

    // token 粒度：单个查询 token 空选块列表同样输出零行。
    let tiles16 = TileMap::linear(16, 8, 0).unwrap();
    let m = 16 * dim;
    let q2 = lcg_values(m, 31);
    let k2 = lcg_values(m, 32);
    let v2 = lcg_values(m, 33);
    let mut rows = vec![vec![0usize, 1]; 16];
    rows[5] = vec![];
    let sel2 = Selection::token(vec![rows], 2).unwrap();
    let mut out2 = vec![0.0f32; m];
    let count2 = HostReferenceExecutor
        .execute_host(&q2, &k2, &v2, &mut out2, &tiles16, &sel2, 1, dim, 0.5)
        .unwrap();
    assert_eq!(count2, 15 * 16);
    assert!(out2[5 * dim..(5 + 1) * dim].iter().all(|&x| x == 0.0));
    let ref_c = partial_ref(&q2, &k2, &v2, 1, dim, 0.5, &(0..16).collect::<Vec<_>>());
    assert!(rel_l2(&out2[0..dim], &ref_c[0..dim]) <= 1e-6);
}

#[test]
fn sol_tau_selection_pinned_and_deterministic() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 6, 12).unwrap(); // 5 块，前缀 2 块（12 token）
    let dim = 4;
    let zeros = zeros(30 * dim);
    // 全零打分：阈值 = τ·√(0+1e-6) = τ·1e-3 > 0，只有
    // 条件前缀（键块 0..2）与对角块（±1）被选。
    let c1 = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    let sel1 = route(&SparseMethod::Sol { tau: 1.0 }, &c1).unwrap();
    let c2 = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    let sel2 = route(&SparseMethod::Sol { tau: 1.0 }, &c2).unwrap();
    assert!(same_selection(&sel1, &sel2)); // 确定性
    assert_eq!(sel1.compensation, Compensation::Pooled);
    let table = &sel1.tables[0];
    assert_eq!(table[0], vec![0, 1, 2, 3, 4]);
    assert_eq!(table[1], vec![0, 1, 2, 3, 4]);
    assert_eq!(table[2], vec![0, 1, 2, 3]);
    assert_eq!(table[3], vec![0, 1, 2, 3, 4]);
    assert_eq!(table[4], vec![0, 1, 3, 4]);
    // 池化补偿：未选块每查询行补一个池化项，计数固定值。
    let v = lcg_values(30 * dim, 43);
    let mut out = vec![0.0f32; 30 * dim];
    let count = HostReferenceExecutor
        .execute_host(&zeros, &zeros, &v, &mut out, &tiles, &sel1, 1, dim, 0.5)
        .unwrap();
    assert_eq!(count, expected_inner(&tiles, &sel1, 1));
    assert_eq!(count, 840); // < 30²，真正跳过未选块
    assert!(out.iter().all(|x| x.is_finite()));

    // 参数校验：tau 负/NaN。
    let c3 = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    assert_eq!(
        route(&SparseMethod::Sol { tau: -1.0 }, &c3)
            .unwrap_err()
            .kind(),
        Kind::Spec
    );
    assert_eq!(
        route(&SparseMethod::Sol { tau: f32::NAN }, &c3)
            .unwrap_err()
            .kind(),
        Kind::Spec
    );
}

#[test]
fn sol_tau_zero_matches_dense_reference() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    let heads = 2;
    let dim = 8;
    let n = 30 * heads * dim;
    let q = lcg_values(n, 51);
    let k = lcg_values(n, 52);
    let v = lcg_values(n, 53);
    let c = ctx(&q, &k, &tiles, &layout, heads, dim);
    let sel = route(&SparseMethod::Sol { tau: 0.0 }, &c).unwrap();
    assert_eq!(sel.compensation, Compensation::Pooled);
    assert_eq!(sel.tables[0][0], (0..5).collect::<Vec<_>>()); // 全覆盖
    assert_eq!(sel.ratio(), 1.0);
    let mut out = vec![0.0f32; n];
    let count = HostReferenceExecutor
        .execute_host(&q, &k, &v, &mut out, &tiles, &sel, heads, dim, c.scale)
        .unwrap();
    assert_eq!(count, 30 * 30 * heads); // 零稀疏度 = 稠密计数
    let dense = dense_ref(&q, &k, &v, heads, dim, c.scale as f64);
    assert!(rel_l2(&out, &dense) <= 1e-6);
}

#[test]
fn sol_pooled_preserves_constant_values_with_short_tail() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 4, 12).unwrap();
    let qk = vec![0.; 30];
    let v = vec![2.; 30];
    let c = ctx(&qk, &qk, &tiles, &layout, 1, 1);
    let sel = route(&SparseMethod::Sol { tau: 1. }, &c).unwrap();
    assert!(sel.ratio() < 1.);
    let mut out = vec![0.; 30];
    HostReferenceExecutor
        .execute_host(&qk, &qk, &v, &mut out, &tiles, &sel, 1, 1, c.scale)
        .unwrap();
    assert_eq!(out, v);
}

#[test]
fn sol_pooled_compensation_differs_from_excluded() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    let dim = 4;
    let n = 30 * dim;
    let q = lcg_values(n, 61);
    let k = lcg_values(n, 62);
    let v = lcg_values(n, 63);
    let c = ctx(&q, &k, &tiles, &layout, 1, dim);
    // 大 τ（1e6）：池化分数远低于阈值，选路只剩 sink/对角。
    let sel = route(&SparseMethod::Sol { tau: 1e6 }, &c).unwrap();
    assert_eq!(sel.tables[0][2], vec![0, 1, 2, 3]);
    assert_eq!(sel.tables[0][4], vec![0, 1, 3, 4]);
    assert!(sel.tables[0].iter().any(|row| row.len() < 5));
    let mut out_pooled = vec![0.0f32; n];
    let count = HostReferenceExecutor
        .execute_host(&q, &k, &v, &mut out_pooled, &tiles, &sel, 1, dim, c.scale)
        .unwrap();
    assert_eq!(count, expected_inner(&tiles, &sel, 1));
    assert!(count < 30 * 30);
    // 同一表、排除补偿：softmax 只覆盖已选块，输出必须不同
    // （Pooled 的池化项携带未选块的值贡献）。
    let sel_ex = Selection::block(sel.tables.clone(), 5, Compensation::Excluded).unwrap();
    let mut out_ex = vec![0.0f32; n];
    let count_ex = HostReferenceExecutor
        .execute_host(&q, &k, &v, &mut out_ex, &tiles, &sel_ex, 1, dim, c.scale)
        .unwrap();
    assert_eq!(count_ex, expected_inner(&tiles, &sel_ex, 1));
    assert!(rel_l2(&out_pooled, &out_ex) > 1e-3);
}

#[test]
fn sla_step_table_gates_steps() {
    let default = SlaConfig::default();
    assert_eq!(is_sparse_step(&default, 0, 4).unwrap(), true);
    assert_eq!(is_sparse_step(&default, 2, 4).unwrap(), true);
    assert_eq!(is_sparse_step(&default, 3, 4).unwrap(), false); // 末步稠密
    assert!(is_sparse_step(&default, 4, 4).is_err()); // step ≥ steps

    let stepped = SlaConfig {
        dense_first_steps: 2,
        dense_last_steps: 1,
        ..SlaConfig::default()
    };
    for (step, expected) in [(0, false), (1, false), (2, true), (3, true), (4, false)] {
        assert_eq!(
            is_sparse_step(&stepped, step, 5).unwrap(),
            expected,
            "step {step}"
        );
    }

    let override_cfg = SlaConfig {
        step_override: Some(vec![true, false, true, false]),
        ..SlaConfig::default()
    };
    assert_eq!(is_sparse_step(&override_cfg, 0, 4).unwrap(), true);
    assert_eq!(is_sparse_step(&override_cfg, 1, 4).unwrap(), false);
    let bad_len = SlaConfig {
        step_override: Some(vec![true, false, true]),
        ..SlaConfig::default()
    };
    assert!(is_sparse_step(&bad_len, 0, 4).is_err()); // 步表长度 ≠ steps
}

#[test]
fn sla_selection_window_condition_audio() {
    let layout = layout_small(); // text 0..6，audio 6..14，video 14..30
    let tiles = TileMap::linear(30, 4, 12).unwrap(); // 8 块，前缀 3 块
    let dim = 4;
    let zeros = zeros(30 * dim);
    let audio_cfg = SlaConfig {
        block_size: 4,
        local_blocks: 1,
        protect_condition: false,
        protect_audio: true,
        dense_first_steps: 0,
        dense_last_steps: 0,
        step_override: None,
    };
    // 音频块 = {2, 3}（audio 6..14 / 块长 4）。
    let c = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    let sel = route(
        &SparseMethod::Sla {
            config: audio_cfg.clone(),
        },
        &c,
    )
    .unwrap();
    assert_eq!(sel.compensation, Compensation::Excluded);
    assert_eq!(sel.row(0, 6), &[2usize, 3, 5, 6, 7]); // 局部 [5,7] ∪ 音频
    assert_eq!(sel.row(0, 0), &[0usize, 1, 2, 3]); // 局部 {0,1} ∪ 音频

    // 条件保护：text+audio 前缀键块 {0,1,2} 恒选。
    let cond_cfg = SlaConfig {
        protect_condition: true,
        ..audio_cfg.clone()
    };
    let sel2 = route(&SparseMethod::Sla { config: cond_cfg }, &c).unwrap();
    assert_eq!(sel2.row(0, 6), &[0usize, 1, 2, 3, 5, 6, 7]);

    // 末步稠密：dense_last_steps = 1 且 steps = 1 → 全覆盖。
    let dense_cfg = SlaConfig {
        dense_last_steps: 1,
        ..audio_cfg
    };
    let sel3 = route(&SparseMethod::Sla { config: dense_cfg }, &c).unwrap();
    assert_eq!(sel3.row(0, 7), (0..8).collect::<Vec<_>>());
    assert_eq!(sel3.ratio(), 1.0);

    // SLA 要求线性块映射。
    let video_tiles = TileMap::video(&layout, [4, 2, 2], [1, 1, 1], 4).unwrap();
    let cv = ctx(&zeros, &zeros, &video_tiles, &layout, 1, dim);
    let err = route(
        &SparseMethod::Sla {
            config: SlaConfig::default(),
        },
        &cv,
    )
    .unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
}

#[test]
fn window_selection_pinned() {
    let layout = PackedLayout::build(16, 6, 4, 4, 4).unwrap(); // T = 48，网格 [6,2,2]
    let tiles = TileMap::video(&layout, [6, 2, 2], [1, 1, 1], 4).unwrap();
    assert_eq!(tiles.blocks(), 30); // 前缀 6 + 视频 24
    assert_eq!(tiles.prefix_tiles, 6);
    let dim = 4;
    let zeros = zeros(48 * dim);
    let c = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    let base = WindowConfig {
        block: [1, 1, 1],
        margin: [0, 0, 0],
        shift: [0, 0, 0],
        shift_period: 2,
        anchor_frames: (1, 1),
    };
    let sel = route(&SparseMethod::Window { config: base }, &c).unwrap();
    // 查询块（帧 2，行 0，列 0）= 块 14：窗口 = 自身块 + 首/尾锚点帧。
    assert_eq!(sel.row(0, 14), &[6usize, 7, 8, 9, 14, 26, 27, 28, 29]);
    // 查询块（帧 5，行 0，列 0）= 块 26。
    assert_eq!(sel.row(0, 26), &[6usize, 7, 8, 9, 26, 27, 28, 29]);
    // 条件前缀查询行稠密。
    assert_eq!(sel.row(0, 0), (0..30).collect::<Vec<_>>());

    // 边界裁剪：帧边距 2 → 窗口 [5,6) 外扩后截断到网格 [3,6)。
    let margin_cfg = WindowConfig {
        margin: [2, 0, 0],
        ..base
    };
    let sel2 = route(&SparseMethod::Window { config: margin_cfg }, &c).unwrap();
    assert_eq!(sel2.row(0, 26), &[6usize, 7, 8, 9, 18, 22, 26, 27, 28, 29]);
}

#[test]
fn window_layer_shift_and_dense_degeneration() {
    let layout = PackedLayout::build(16, 6, 4, 4, 4).unwrap();
    let tiles = TileMap::video(&layout, [6, 2, 2], [1, 1, 1], 4).unwrap();
    let dim = 4;
    let zeros = zeros(48 * dim);
    let shift_cfg = WindowConfig {
        block: [1, 1, 1],
        margin: [0, 0, 0],
        shift: [1, 0, 0],
        shift_period: 2,
        anchor_frames: (1, 1),
    };
    let mut c = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    let sel0 = route(&SparseMethod::Window { config: shift_cfg }, &c).unwrap();
    assert_eq!(sel0.row(0, 6), &[6usize, 7, 8, 9, 26, 27, 28, 29]);

    // 层 1：帧轴平移 +1 → 窗口移到帧 1。
    c.layer = 1;
    let sel1 = route(&SparseMethod::Window { config: shift_cfg }, &c).unwrap();
    assert_eq!(sel1.row(0, 6), &[6usize, 7, 8, 9, 10, 26, 27, 28, 29]);
    assert_ne!(sel1.row(0, 6), sel0.row(0, 6));

    // 层 2 与层 0 同相位。
    c.layer = 2;
    let sel2 = route(&SparseMethod::Window { config: shift_cfg }, &c).unwrap();
    assert_eq!(sel2.row(0, 6), sel0.row(0, 6));

    // 窗口 + 边距覆盖全网格 → 退化为稠密（全覆盖选择）。
    let full_cfg = WindowConfig {
        margin: [6, 16, 16],
        anchor_frames: (0, 0),
        ..shift_cfg
    };
    c.layer = 0;
    let sel3 = route(&SparseMethod::Window { config: full_cfg }, &c).unwrap();
    for row in 0..30 {
        assert_eq!(sel3.row(0, row).len(), 30, "row {row}");
    }
    assert_eq!(sel3.row(0, 24), (0..30).collect::<Vec<_>>());
}

#[test]
fn topk_selection_pinned_and_deterministic() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 4, 12).unwrap(); // 8 块（末块 2 token），前缀 3
    let dim = 4;
    let zeros = zeros(30 * dim);
    let cfg = TopKConfig {
        k: 1,
        neighborhood: [2, 0, 0],
        keep_condition: true,
    };
    let c1 = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    let sel1 = route(&SparseMethod::TopK { config: cfg }, &c1).unwrap();
    let c2 = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    let sel2 = route(&SparseMethod::TopK { config: cfg }, &c2).unwrap();
    assert!(same_selection(&sel1, &sel2)); // 确定性：同分小块号优先
    // 线性邻域半径 2：块 qb 恒选 [max(0,qb−2), min(8,qb+3))；
    // 条件前缀块 0..3；远端零分并列取小块号（k=1）。
    assert_eq!(sel1.row(0, 0), &[0usize, 1, 2, 3]);
    assert_eq!(sel1.row(0, 1), &[0usize, 1, 2, 3, 4]);
    assert_eq!(sel1.row(0, 2), &[0usize, 1, 2, 3, 4, 5]);
    assert_eq!(sel1.row(0, 3), &[0usize, 1, 2, 3, 4, 5, 6]);
    assert_eq!(sel1.row(0, 4), (0..8).collect::<Vec<_>>());
    assert_eq!(sel1.row(0, 6), (0..8).collect::<Vec<_>>());
    assert_eq!(sel1.row(0, 7), &[0usize, 1, 2, 3, 5, 6, 7]);

    // k = 0：只保留邻域与条件。
    let no_remote = TopKConfig { k: 0, ..cfg };
    let sel3 = route(&SparseMethod::TopK { config: no_remote }, &c1).unwrap();
    assert_eq!(sel3.row(0, 0), &[0usize, 1, 2]);
    assert_eq!(sel3.row(0, 7), &[0usize, 1, 2, 5, 6, 7]);

    // 随机打分：执行计数等于已选块量级，严格小于稠密。
    let n = 30 * dim;
    let q = lcg_values(n, 71);
    let k = lcg_values(n, 72);
    let v = lcg_values(n, 73);
    let c3 = ctx(&q, &k, &tiles, &layout, 1, dim);
    let sel4 = route(&SparseMethod::TopK { config: cfg }, &c3).unwrap();
    let mut out = vec![0.0f32; n];
    let count = HostReferenceExecutor
        .execute_host(&q, &k, &v, &mut out, &tiles, &sel4, 1, dim, c3.scale)
        .unwrap();
    assert_eq!(count, expected_inner(&tiles, &sel4, 1));
    assert!(count < 30 * 30);
    assert!(out.iter().all(|x| x.is_finite()));
}

#[test]
fn mass_selection_pinned_and_stats() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 4, 12).unwrap(); // 块 5 = token 20..24
    let dim = 4;
    let n = 30 * dim;
    let mut q = vec![0.0f32; n];
    let mut k = vec![0.0f32; n];
    for t in 20..24 {
        q[t * dim] = 10.0; // 高分查询：q = [10,0,0,0]
        k[t * dim] = 5.0; // 块 5 键均值 = [5,0,0,0]
    }
    let v = lcg_values(n, 81);
    let cfg = MassConfig {
        quality: 0.9,
        min_blocks: 1,
        max_blocks: 3,
        keep_condition: true,
    };
    let c = ctx(&q, &k, &tiles, &layout, 1, dim);
    let (sel, stats) = mass_select(&c, &cfg).unwrap();
    // 高分行（token 20..24）：质量 1 集中在块 5 + 条件前缀。
    assert_eq!(sel.row(0, 20), &[0usize, 1, 2, 5]);
    // 零分行：概率并列 → 小块号优先，max 预算截断到 3 个非条件块。
    assert_eq!(sel.row(0, 0), &[0usize, 1, 2, 3, 4, 5]);
    assert_eq!(sel.granularity, Granularity::Token);
    assert_eq!(stats.min_row_blocks, 4);
    assert_eq!(stats.max_row_blocks, 6);
    assert_eq!(stats.at_min, 4);
    assert_eq!(stats.at_max, 26);
    assert_eq!(stats.selected_triples, 4 * 4 + 26 * 6);
    assert_eq!(stats.total_triples, 30 * 8);
    assert_eq!(stats.ratio, 172.0 / 240.0);
    assert!(stats.select_us >= 0.0);

    // 执行计数与所选块一致；计时记录（只记录不承诺）。
    let mut out = vec![0.0f32; n];
    let started = Instant::now();
    let count = HostReferenceExecutor
        .execute_host(&q, &k, &v, &mut out, &tiles, &sel, 1, dim, c.scale)
        .unwrap();
    let mut stats2 = stats;
    stats2.mark_executed(started.elapsed());
    assert_eq!(count, 4 * 16 + 26 * 24);
    assert!(stats2.execute_us > 0.0);
    assert!(out.iter().all(|x| x.is_finite()));

    // 与固定 Top-K 对照：mass 每行块数变长（{4,6}）
    // 固定 Top-K 存在 5 块行而 mass 没有。
    let topk_cfg = TopKConfig {
        k: 1,
        neighborhood: [2, 0, 0],
        keep_condition: true,
    };
    let sel_topk = route(&SparseMethod::TopK { config: topk_cfg }, &c).unwrap();
    let mass_sizes: Vec<usize> = (0..30).map(|t| sel.row(0, t).len()).collect();
    assert!(mass_sizes.iter().all(|&s| s == 4 || s == 6));
    assert_eq!(sel_topk.row(0, 1).len(), 5);
    assert!(!mass_sizes.contains(&5));
}

#[test]
fn mass_full_quality_matches_dense_and_param_errors() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 4, 12).unwrap();
    let dim = 4;
    let zeros = zeros(30 * dim);
    let v = lcg_values(30 * dim, 91);
    // quality = 1.0、无预算 → 每行选全部块 → 稠密。
    let cfg = MassConfig {
        quality: 1.0,
        min_blocks: 0,
        max_blocks: 8,
        keep_condition: true,
    };
    let c = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    let (sel, stats) = mass_select(&c, &cfg).unwrap();
    assert_eq!(stats.ratio, 1.0);
    let mut out = vec![0.0f32; 30 * dim];
    let count = HostReferenceExecutor
        .execute_host(&zeros, &zeros, &v, &mut out, &tiles, &sel, 1, dim, c.scale)
        .unwrap();
    assert_eq!(count, 30 * 30);
    let dense = dense_ref(&zeros, &zeros, &v, 1, dim, c.scale as f64);
    assert!(rel_l2(&out, &dense) <= 1e-6);

    // 参数校验：预算倒挂、质量越界。
    let c2 = ctx(&zeros, &zeros, &tiles, &layout, 1, dim);
    let bad = |config: &MassConfig| mass_select(&c2, config).unwrap_err().kind();
    assert_eq!(
        bad(&MassConfig {
            min_blocks: 3,
            max_blocks: 2,
            ..cfg
        }),
        Kind::Spec
    );
    assert_eq!(
        bad(&MassConfig {
            quality: 0.0,
            ..cfg
        }),
        Kind::Spec
    );
    assert_eq!(
        bad(&MassConfig {
            quality: 1.1,
            ..cfg
        }),
        Kind::Spec
    );
}

#[test]
fn vsa_plan_tiling_and_permutation() {
    let layout = layout_vsa(); // video 96..224，网格 [8,4,4]
    let plan = VsaPlan::build(&layout, [8, 4, 4]).unwrap();
    assert_eq!(plan.tiles(), 4);
    assert_eq!(plan.prefix_tiles, 2);
    assert_eq!(plan.video_tiles(), 2);
    assert_eq!(plan.tile_starts, vec![0, 64, 96, 160]);
    assert_eq!(plan.tile_lengths, vec![64, 32, 64, 64]);
    assert_eq!(&plan.video_order[..4], &[0usize, 1, 2, 3]);
    assert_eq!(plan.video_order.len(), 128);
    assert_eq!(plan.kept_tiles(0.9), 1);
    assert_eq!(plan.kept_tiles(0.0), 2);
    // 网格被立方整除 → 恒等置换。
    assert!(plan.order().is_identity());

    // 网格不被立方整除 → 非平凡置换（边缘立方更小）。
    let layout2 = PackedLayout::build(12, 4, 10, 10, 2).unwrap(); // video 16..116，网格 [4,5,5]
    let plan2 = VsaPlan::build(&layout2, [4, 5, 5]).unwrap();
    assert_eq!(plan2.prefix_tiles, 2);
    assert_eq!(plan2.tiles(), 6);
    assert_eq!(plan2.tile_lengths, vec![12, 4, 64, 16, 16, 4]);
    assert_eq!(&plan2.video_order[64..68], &[4usize, 9, 14, 19]);
    assert_eq!(plan2.order().order()[80], 20); // tile 序位置 80 → packed 行 20
    assert_eq!(plan2.order().inverse()[20], 80);

    // reorder/restore 往返。
    let rows = lcg_values(116 * 4, 101);
    let reordered = plan2.reorder(&rows, 4).unwrap();
    assert_eq!(plan2.restore(&reordered, 4).unwrap(), rows);

    // 网格乘积 ≠ 视频段长 → 形状错误。
    assert!(VsaPlan::build(&layout, [8, 4, 3]).is_err());
}

#[test]
fn vsa_gated_path_reports_missing_asset() {
    let layout = layout_vsa();
    let plan = VsaPlan::build(&layout, [8, 4, 4]).unwrap();
    let tiles = plan.tile_map(224);
    let zeros = zeros(224 * 16);
    let c = ctx(&zeros, &zeros, &tiles, &layout, 2, 8);
    // 显式请求门控粗分支 → 缺失资产：VSA 门控投影（禁止伪造权重）。
    let err = route(
        &SparseMethod::Vsa {
            sparsity: 0.5,
            gated: true,
        },
        &c,
    )
    .unwrap_err();
    assert_eq!(err.kind(), Kind::Other);
    assert_eq!(err.key(), Some("VSA 门控投影"));
    assert!(err.detail().contains("缺失资产"));
    // 执行器构造同一路径。
    let err2 = VsaHostExecutor::gated(None, 224, 2, 8).unwrap_err();
    assert_eq!(err2.key(), Some("VSA 门控投影"));
    assert!(err2.detail().contains("缺失资产"));
    // 门控长度不符 → 形状错误。
    assert!(VsaHostExecutor::gated(Some(vec![0.0; 100]), 224, 2, 8).is_err());
}

#[test]
fn vsa_selection_and_host_execution() {
    let layout = layout_vsa();
    let plan = VsaPlan::build(&layout, [8, 4, 4]).unwrap();
    let tiles = plan.tile_map(224);
    let heads = 2;
    let dim = 8;
    let width = heads * dim;
    // 零打分：前缀查询 tile 看全部；视频查询 tile = 前缀 + 并列最小的 tile 2。
    let zeros = zeros(224 * width);
    let cz = ctx(&zeros, &zeros, &tiles, &layout, heads, dim);
    let sel0 = route(
        &SparseMethod::Vsa {
            sparsity: 0.9,
            gated: false,
        },
        &cz,
    )
    .unwrap();
    assert_eq!(sel0.compensation, Compensation::Excluded);
    assert_eq!(sel0.row(0, 0), &[0usize, 1, 2, 3]);
    assert_eq!(sel0.row(1, 1), &[0usize, 1, 2, 3]);
    assert_eq!(sel0.row(0, 2), &[0usize, 1, 2]);
    assert_eq!(sel0.row(1, 3), &[0usize, 1, 2]);
    // sparsity = 0 → 全覆盖。
    let sel_full = route(
        &SparseMethod::Vsa {
            sparsity: 0.0,
            gated: false,
        },
        &cz,
    )
    .unwrap();
    assert_eq!(sel_full.row(0, 2), &[0usize, 1, 2, 3]);
    assert_eq!(sel_full.row(1, 3), &[0usize, 1, 2, 3]);

    // 随机数据：重排为立方序后执行，计数与已选块一致且小于稠密。
    let n = 224 * width;
    let q = lcg_values(n, 111);
    let k = lcg_values(n, 112);
    let v = lcg_values(n, 113);
    let qr = plan.reorder(&q, width).unwrap();
    let kr = plan.reorder(&k, width).unwrap();
    let vr = plan.reorder(&v, width).unwrap();
    let c = ctx(&qr, &kr, &tiles, &layout, heads, dim);
    let sel = route(
        &SparseMethod::Vsa {
            sparsity: 0.9,
            gated: false,
        },
        &c,
    )
    .unwrap();
    let mut out = vec![0.0f32; n];
    let count = HostReferenceExecutor
        .execute_host(&qr, &kr, &vr, &mut out, &tiles, &sel, heads, dim, c.scale)
        .unwrap();
    assert_eq!(count, expected_inner(&tiles, &sel, heads));
    assert!(count < 224 * 224 * heads);
    assert!(out.iter().all(|x| x.is_finite()));
    // 零稀疏度：计数等于稠密，输出与 f64 稠密参考一致。
    let sel_d = route(
        &SparseMethod::Vsa {
            sparsity: 0.0,
            gated: false,
        },
        &c,
    )
    .unwrap();
    let mut out_d = vec![0.0f32; n];
    let count_d = HostReferenceExecutor
        .execute_host(
            &qr, &kr, &vr, &mut out_d, &tiles, &sel_d, heads, dim, c.scale,
        )
        .unwrap();
    assert_eq!(count_d, 224 * 224 * heads);
    let dense = dense_ref(&qr, &kr, &vr, heads, dim, c.scale as f64);
    assert!(rel_l2(&out_d, &dense) <= 1e-6);
    // restore 回 packed 序（往返健全性）。
    let restored = plan.restore(&out, width).unwrap();
    assert_eq!(restored.len(), n);
}

#[test]
fn veda_tile_shapes_and_plan_selection() {
    assert_eq!(VedaBox::new(8, 4, 4), Some(VedaBox { t: 8, h: 4, w: 4 }));
    assert_eq!(VedaBox::new(8, 4, 5), None); // 乘积 ≠ 128
    assert_eq!(VedaBox::new(0, 4, 32), None);
    assert_eq!(VedaBox::parse("8x4x4"), VedaBox::new(8, 4, 4));
    assert_eq!(VedaBox::parse("8x4"), None);
    assert_eq!(VedaBox::parse("8x4x4x2"), None);
    assert_eq!(
        VedaBox::new(4, 8, 4).unwrap().transposed(),
        VedaBox { t: 4, h: 4, w: 8 }
    );
    assert_eq!(VedaBox::new(8, 4, 4).unwrap().tiles([16, 8, 8]), 8);
    assert_eq!(VedaBox::new(8, 4, 4).unwrap().tiles([16, 9, 16]), 24);

    assert_eq!(
        least_padding_shape([1, 16, 16]),
        VedaBox { t: 1, h: 8, w: 16 }
    );
    assert_eq!(
        least_padding_shape([2, 12, 21]),
        VedaBox { t: 2, h: 8, w: 8 }
    );

    let plan = TilePlan {
        name: "p1".into(),
        grid: [16, 9, 16],
        shapes: vec![VedaBox { t: 8, h: 4, w: 4 }, VedaBox { t: 4, h: 8, w: 4 }],
        head_shape: vec![vec![0, 1], vec![1, 0]],
    };
    let (best, exact) = select_plan(std::slice::from_ref(&plan), [16, 9, 16]).unwrap();
    assert!(exact);
    assert_eq!(best.name, "p1");
    let (best2, exact2) = select_plan(std::slice::from_ref(&plan), [19, 12, 21]).unwrap();
    assert!(!exact2);
    assert_eq!(best2.name, "p1");
    // 目标网格转置 → 转置计划胜出。
    let (best3, _) = select_plan(std::slice::from_ref(&plan), [16, 21, 12]).unwrap();
    assert_eq!(best3.name, "p1_T");

    // 分层分头分组。
    let grouped = TilePlan {
        name: "g".into(),
        grid: [16, 8, 8],
        shapes: vec![VedaBox { t: 8, h: 4, w: 4 }, VedaBox { t: 4, h: 8, w: 4 }],
        head_shape: vec![vec![0, 1, 1, 0]],
    };
    assert_eq!(
        grouped.head_groups(0),
        vec![(0, vec![0, 3]), (1, vec![1, 2])]
    );
}

#[test]
fn veda_tiling_column_blocks_and_tile_selection() {
    let layout = layout_veda(); // video 16..1040，网格 [16,8,8]
    let shape = VedaBox { t: 8, h: 4, w: 4 };
    let tiling = VedaTiling::new(&layout, [16, 8, 8], shape).unwrap();
    assert_eq!(tiling.video_tiles, 8);
    assert_eq!(tiling.tiles(), 9);
    assert_eq!(tiling.global_tiles(), 1);
    assert_eq!(tiling.tile_lengths[0..8], [128usize; 8]);
    assert_eq!(tiling.tile_lengths[8], 16); // text+audio 全局 tile
    assert_eq!(tiling.tile_starts[8], 8 * 128);
    assert_eq!(tiling.order[0], 16);
    assert!(Permutation::new(tiling.order.clone()).is_ok());
    // 网格乘积不符 → 形状错误。
    assert!(VedaTiling::new(&layout, [16, 8, 7], shape).is_err());

    // 手造 tiling：第 5 个 tile 为空。
    let t_empty = VedaTiling {
        order: (0..256).collect(),
        tile_starts: vec![0, 64, 128, 192, 256],
        tile_lengths: vec![64, 64, 64, 64, 0],
        reference_tiles: 0,
        video_tiles: 5,
        reference_tokens: 0,
        target_tokens: 256,
    };
    // sparsity 0.5 → 预算 = 0.5·2²/5 = 0.4 < 1 → low 1 / high 2，
    // fraction = (0.4−1).clamp(0,1) = 0（与 Veda 参考一致：预算不足 1
    // 时没有 Bresenham 余量，每行都取 low）。
    let blocks = column_blocks(&t_empty, 0.5, 0.5);
    assert_eq!(blocks.len(), 1);
    assert_eq!((blocks[0].start, blocks[0].end), (0, 5));
    assert_eq!(blocks[0].allowed(0), 1);
    assert_eq!(blocks[0].allowed(1), 1);
    assert_eq!(blocks[0].allowed(2), 1);
    assert_eq!(blocks[0].allowed(4), 1);
    // sparsity 0 → 全保留。
    let full = column_blocks(&t_empty, 0.0, 0.0);
    assert_eq!(full[0].allowed(3), 5);

    // 预算 ≥ 1 有 Bresenham 余量：10 满 tile、1280 token、sparsity 0.75
    // → 预算 0.25·10²/10 = 2.5 → low 2 / high 3 / fraction 0.5，
    // 10 行共 25（与 Veda 参考 budgets_spread 测试一致）。
    let t_full = VedaTiling {
        order: (0..1280).collect(),
        tile_starts: (0..10).map(|b| b * 128).collect(),
        tile_lengths: vec![128; 10],
        reference_tiles: 0,
        video_tiles: 10,
        reference_tokens: 0,
        target_tokens: 1280,
    };
    let b25 = column_blocks(&t_full, 0.75, 0.75);
    assert_eq!(b25[0].allowed(0), 2);
    assert_eq!(b25[0].allowed(1), 3);
    let kept: usize = (0..10).map(|row| b25[0].allowed(row)).sum();
    assert_eq!(kept, 25);

    // 视频 tile 选择：自身 tile 恒保留、空 tile 永不选中
    // （预算 0.4 时 allowed(行)=1，只剩自身 tile）。
    let scores = [0.0f32, 5.0, 1.0, 9.0, 0.0];
    assert_eq!(select_video_tiles(&scores, 2, &t_empty, &blocks), vec![2]);
    assert_eq!(select_video_tiles(&scores, 0, &t_empty, &blocks), vec![0]);
    // 空 tile 4 给巨大分数也必须被排除。
    let huge = [0.0f32, 5.0, 1.0, 9.0, 1e6];
    assert_eq!(select_video_tiles(&huge, 2, &t_empty, &blocks), vec![2]);

    // 预算 ≥ 1 选高分远端 tile（t_full：10 满 tile，allowed(0)=2、
    // allowed(1)=3）；并列分小块号优先。
    let scores10 = [0.0f32, 5.0, 1.0, 9.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(select_video_tiles(&scores10, 0, &t_full, &b25), vec![0, 3]);
    assert_eq!(
        select_video_tiles(&scores10, 1, &t_full, &b25),
        vec![1, 3, 5]
    );

    // attended_tiles：视频查询 = 保留 tile + 非空全局 tile；全局查询 = 全部非空。
    assert_eq!(attended_tiles(&t_empty, 2, &[2, 3]), vec![2, 3]);
    let t_global = VedaTiling {
        order: (0..260).collect(),
        tile_starts: vec![0, 64, 128, 192, 256, 256],
        tile_lengths: vec![64, 64, 64, 64, 4, 0],
        reference_tiles: 0,
        video_tiles: 5,
        reference_tokens: 0,
        target_tokens: 260,
    };
    assert_eq!(attended_tiles(&t_global, 5, &[]), vec![0, 1, 2, 3, 4]);
}

#[test]
fn veda_predictor_safetensors_loading_and_missing_assets() {
    let dir = common::dir("sparse-veda");
    let tensors = vec![
        ("layers.0.proj_q".to_string(), DType::F8E4M3, vec![2, 12, 4]),
        ("layers.0.proj_q.__scale".to_string(), DType::F32, vec![2]),
        ("layers.0.proj_k".to_string(), DType::F8E4M3, vec![2, 12, 4]),
        ("layers.0.proj_k.__scale".to_string(), DType::F32, vec![2]),
    ];
    let plans_json =
        r#""{\"p1\":{\"grid\":[16,8,8],\"shapes\":[\"8x4x4\"],\"head_shape\":[[0,0]]}}""#;
    // safetensors 约定：__metadata__ 值必须为字符串。
    let metadata = vec![
        ("format", r#""miowtion-veda-predictor-v1""#),
        ("num_layers", r#""1""#),
        ("num_heads", r#""2""#),
        ("head_dim", r#""4""#),
        ("keep_ratio", r#""0.1""#),
        ("dtype", r#""float8_e4m3fn""#),
        ("plans", plans_json),
    ];
    // FP8 0x38 = 1.0，缩放 0.5 → BF16 舍入后 0.5。
    let data = {
        let mut bytes = Vec::new();
        bytes.extend(std::iter::repeat(0x38u8).take(96));
        bytes.extend_from_slice(&0.5f32.to_le_bytes());
        bytes.extend_from_slice(&0.5f32.to_le_bytes());
        bytes.extend(std::iter::repeat(0x38u8).take(96));
        bytes.extend_from_slice(&0.5f32.to_le_bytes());
        bytes.extend_from_slice(&0.5f32.to_le_bytes());
        bytes
    };
    let (tensor_json, data_len) = emit_header(&tensors);
    let meta_json = metadata
        .iter()
        .map(|(key, value)| format!("\"{key}\":{value}"))
        .collect::<Vec<_>>()
        .join(",");
    // emit_header 输出以 `}}` 结尾（末张量 + 外层），只剥各一层。
    let inner = &tensor_json[1..tensor_json.len() - 1];
    let header = format!("{{\"__metadata__\":{{{meta_json}}},{inner}}}");
    assert_eq!(data.len(), data_len);
    let path = write_long(&dir, "predictor.safetensors", &header, &data);
    let predictor = VedaPredictor::open(&path).unwrap();
    assert_eq!(
        (predictor.layers, predictor.heads, predictor.head_dim),
        (1, 2, 4)
    );
    assert_eq!(predictor.keep_ratio, 0.1);
    assert_eq!(predictor.plans[0].name, "p1");
    assert_eq!(
        predictor.plans[0].shapes,
        vec![VedaBox { t: 8, h: 4, w: 4 }]
    );
    assert_eq!(predictor.plans[0].head_shape, vec![vec![0, 0]]);
    assert_eq!(predictor.projections[0][0].weight(4, 0, 0, 0), 0.5f32);
    assert_eq!(predictor.projections[0][1].weight(4, 1, 11, 3), 0.5f32);

    // 缺文件 → 缺失资产（附路径）。
    let missing = VedaPredictor::open(&dir.join("nope.safetensors")).unwrap_err();
    assert!(missing.detail().contains("缺失资产"));
    assert_eq!(missing.key(), Some("file"));
    assert!(missing.path().is_some());

    // 缺 plans 元数据 → 缺失资产（附键名）。
    let metadata_noplan = &metadata[..6];
    let meta_json2 = metadata_noplan
        .iter()
        .map(|(key, value)| format!("\"{key}\":{value}"))
        .collect::<Vec<_>>()
        .join(",");
    let header2 = format!("{{\"__metadata__\":{{{meta_json2}}},{inner}}}");
    let path2 = write_long(&dir, "no_plans.safetensors", &header2, &data);
    let err = VedaPredictor::open(&path2).unwrap_err();
    assert!(err.detail().contains("缺失资产"));
    assert_eq!(err.key(), Some("metadata.plans"));

    // 缺张量 → 缺失资产（附张量键）。
    let tensors_no_k: Vec<Tensor> = tensors
        .iter()
        .filter(|(name, _, _)| name != "layers.0.proj_k")
        .cloned()
        .collect();
    let (tensor_json3, data_len3) = emit_header(&tensors_no_k);
    let inner3 = &tensor_json3[1..tensor_json3.len() - 1];
    let header3 = format!("{{\"__metadata__\":{{{meta_json}}},{inner3}}}");
    let mut data3 = Vec::new();
    data3.extend(std::iter::repeat(0x38u8).take(96));
    data3.extend_from_slice(&0.5f32.to_le_bytes());
    data3.extend_from_slice(&0.5f32.to_le_bytes());
    data3.extend_from_slice(&0.5f32.to_le_bytes()); // proj_k.__scale
    data3.extend_from_slice(&0.5f32.to_le_bytes());
    assert_eq!(data3.len(), data_len3);
    let path3 = write_long(&dir, "no_proj_k.safetensors", &header3, &data3);
    let err3 = VedaPredictor::open(&path3).unwrap_err();
    assert!(err3.detail().contains("缺失资产"));
    assert!(err3.key().unwrap().contains("layers.0.proj_k"));

    // 格式不符 → 规格错误。
    let metadata_badfmt = vec![
        ("format", r#""not-veda""#),
        ("num_layers", r#""1""#),
        ("num_heads", r#""2""#),
        ("head_dim", r#""4""#),
        ("keep_ratio", r#""0.1""#),
        ("dtype", r#""float8_e4m3fn""#),
        ("plans", plans_json),
    ];
    let meta_json4 = metadata_badfmt
        .iter()
        .map(|(key, value)| format!("\"{key}\":{value}"))
        .collect::<Vec<_>>()
        .join(",");
    let header4 = format!("{{\"__metadata__\":{{{meta_json4}}},{inner}}}");
    let path4 = write_long(&dir, "bad_format.safetensors", &header4, &data);
    let err4 = VedaPredictor::open(&path4).unwrap_err();
    assert_eq!(err4.kind(), Kind::Spec);
    assert!(err4.detail().contains("不是 Veda 预测器"));
}

#[test]
fn veda_route_predictor_and_host_execution() {
    let layout = layout_veda(); // T = 1040
    let tiles = TileMap::video(&layout, [16, 8, 8], [1, 1, 1], 4).unwrap();
    let heads = 2;
    let dim = 4;
    let n = 1040 * heads * dim;
    let plan = TilePlan {
        name: "p1".into(),
        grid: [16, 8, 8],
        shapes: vec![VedaBox { t: 8, h: 4, w: 4 }],
        head_shape: vec![vec![0, 0]],
    };
    // 合成预测器走同一接口（非真实蒸馏权重，测试网格计划）。
    let predictor = VedaPredictor::synthetic(1, heads, dim, 0.1, vec![plan]);
    let q = lcg_values(n, 121);
    let k = lcg_values(n, 122);
    let v = lcg_values(n, 123);
    let scale = (dim as f64).sqrt().recip() as f32;
    let c = ctx(&q, &k, &tiles, &layout, heads, dim);

    // 未注入预测器 → 缺失资产：Veda 预测器。
    let err = route(
        &SparseMethod::Veda {
            sparsity: 0.5,
            reference_sparsity: 0.5,
        },
        &c,
    )
    .unwrap_err();
    assert_eq!(err.key(), Some("Veda 预测器"));
    assert!(err.detail().contains("缺失资产"));

    let mut c = c;
    c.veda_predictor = Some(&predictor);

    // 零稀疏度 → 全部 tile 保留：稠密计数与稠密参考一致。
    let route0 = veda_select(&c, 0.0, 0.0).unwrap();
    assert_eq!(route0.selection.row(0, 0).len(), 9);
    assert_eq!(route0.selection.row(1, 8).len(), 9);
    assert_eq!(route0.ratio(), 1.0);
    let mut out = vec![0.0f32; n];
    let count = VedaHostExecutor::new(route0.clone())
        .execute_host(
            &q,
            &k,
            &v,
            &mut out,
            &tiles,
            &route0.selection,
            heads,
            dim,
            scale,
        )
        .unwrap();
    assert_eq!(count, 1040 * 1040 * heads);
    let dense = dense_ref(&q, &k, &v, heads, dim, scale as f64);
    assert!(rel_l2(&out, &dense) <= 1e-6);

    // sparsity 0.9 → 预算 0.1·8²/8 = 0.8 < 1：low 1、fraction 0，
    // 每视频 tile 只保留自身 tile；保留计数、覆盖率与内积计数固定值。
    let route1 = veda_select(&c, 0.9, 0.9).unwrap();
    assert_eq!(route1.kept, 16); // 每头 8 个视频 tile × 1
    assert_eq!(route1.ratio(), 50.0 / 162.0);
    let mut out1 = vec![0.0f32; n];
    let count1 = VedaHostExecutor::new(route1.clone())
        .execute_host(
            &q,
            &k,
            &v,
            &mut out1,
            &tiles,
            &route1.selection,
            heads,
            dim,
            scale,
        )
        .unwrap();
    // 每头：1024 视频查询 × (128 自身 + 16 全局) + 16 全局查询 × 1040
    // = 164096；两头 = 328192。
    assert_eq!(count1, 328192);
    assert!(count1 < 1040 * 1040 * heads);
    assert!(out1.iter().all(|x| x.is_finite()));

    // 每头 tiling 选择不能走通用主机执行器。
    let err2 = HostReferenceExecutor
        .execute_host(
            &q,
            &k,
            &v,
            &mut out1,
            &tiles,
            &route1.selection,
            heads,
            dim,
            scale,
        )
        .unwrap_err();
    assert!(err2.detail().contains("VedaHostExecutor"));
}

#[test]
fn policy_step_and_length_gating() {
    let dense_policy = SparsePolicy::default();
    assert!(!dense_policy.should_be_sparse(2, 5, 1040)); // 默认关闭

    let policy = SparsePolicy::new(SparseMethod::Sol { tau: 1.0 }, 1, 1, 100, true);
    // steps = 6：首步与末步稠密。
    assert!(!policy.should_be_sparse(0, 6, 1040));
    for step in 1..5 {
        assert!(policy.should_be_sparse(step, 6, 1040), "step {step}");
    }
    assert!(!policy.should_be_sparse(5, 6, 1040));
    // 短序列 → 稠密。
    assert!(!policy.should_be_sparse(2, 6, 50));
    // steps = 0 → 稠密。
    assert!(!policy.should_be_sparse(0, 0, 1040));
}

#[test]
fn policy_layer_coverage_record() {
    let mut policy = SparsePolicy::new(SparseMethod::Sol { tau: 1.0 }, 0, 0, 0, true);
    policy.record_layer(0, 0.5);
    policy.record_layer(1, 0.25);
    assert_eq!(policy.layer_coverage(3), vec![0.5, 0.25, 0.0]);
    assert_eq!(policy.layer_coverage(1), vec![0.5]);

    // 覆盖率来自真实路由：零稀疏 = 1.0，大 τ < 1.0。
    let layout = layout_small();
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    let zeros = zeros(30 * 4);
    let c = ctx(&zeros, &zeros, &tiles, &layout, 1, 4);
    let sel_full = route(&SparseMethod::Sol { tau: 0.0 }, &c).unwrap();
    assert_eq!(sel_full.ratio(), 1.0);
    let sel_sparse = route(&SparseMethod::Sol { tau: 1e6 }, &c).unwrap();
    assert_eq!(sel_sparse.ratio(), 23.0 / 25.0);
    policy.record_layer(0, sel_full.ratio());
    policy.record_layer(2, sel_sparse.ratio());
    assert_eq!(policy.layer_coverage(3), vec![1.0, 0.25, 23.0 / 25.0]);
}

#[test]
fn reuse_window_step_pinning() {
    let config = ReuseConfig {
        max_reuse_steps: 2,
        drift_threshold: 0.25,
    };
    let key = RouteKey {
        condition_tokens: 12,
        video_grid: [4, 2, 2],
        condition_id: 7,
        schedule_id: 1,
    };
    let sel = Selection::full(5, 5, Compensation::Excluded);
    let mut list = SelectionList::new(config);
    // 空缓存 → 直接 None（不计失效）。
    assert!(list.try_reuse(&key, 1.0).is_none());
    assert_eq!(list.invalidated_total(), 0);
    assert!(!list.is_cached());

    list.store(sel.clone(), 1.0, key);
    assert!(list.is_cached());
    assert!(list.try_reuse(&key, 1.05).is_some()); // 漂移 5%
    assert_eq!(list.reuse_steps(), 1);
    assert!(list.try_reuse(&key, 1.1).is_some()); // 漂移 10%
    assert_eq!(list.reuse_steps(), 2);
    assert_eq!(list.reused_total(), 2);
    // 复用步数用尽 → 失效。
    assert!(list.try_reuse(&key, 1.0).is_none());
    assert_eq!(list.invalidated_total(), 1);
    assert!(!list.is_cached());
    // 重算存储 → 新窗口。
    list.store(sel.clone(), 1.0, key);
    assert!(list.try_reuse(&key, 1.0).is_some());
    assert_eq!(list.reused_total(), 3);
    assert_eq!(list.sigma(), 1.0);
}

#[test]
fn reuse_invalidation_conditions() {
    let config = ReuseConfig {
        max_reuse_steps: 4,
        drift_threshold: 0.25,
    };
    let key = RouteKey {
        condition_tokens: 12,
        video_grid: [4, 2, 2],
        condition_id: 7,
        schedule_id: 1,
    };
    let sel = Selection::full(5, 5, Compensation::Excluded);

    // 路由键任一字段变化 → 失效。
    let check_key_change = |changed: RouteKey| {
        let mut list = SelectionList::new(config);
        list.store(sel.clone(), 1.0, key);
        assert!(list.try_reuse(&key, 1.0).is_some());
        assert!(list.try_reuse(&changed, 1.0).is_none(), "key {changed:?}");
    };
    check_key_change(RouteKey {
        condition_id: 8,
        ..key
    });
    check_key_change(RouteKey {
        condition_tokens: 13,
        ..key
    });
    check_key_change(RouteKey {
        video_grid: [4, 2, 3],
        ..key
    });
    check_key_change(RouteKey {
        schedule_id: 2,
        ..key
    });

    // σ 漂移：25% 边界有效，100% 超限。
    let mut list = SelectionList::new(config);
    list.store(sel.clone(), 1.0, key);
    assert!(list.try_reuse(&key, 1.25).is_some());
    assert!(list.try_reuse(&key, 1.0).is_some());
    list.store(sel.clone(), 1.0, key);
    assert!(list.try_reuse(&key, 2.0).is_none());

    // max_reuse_steps = 0 → 不复用。
    let no_reuse = ReuseConfig {
        max_reuse_steps: 0,
        drift_threshold: 0.25,
    };
    let mut list2 = SelectionList::new(no_reuse);
    list2.store(sel.clone(), 1.0, key);
    assert!(list2.try_reuse(&key, 1.0).is_none());

    // 显式失效。
    let mut list3 = SelectionList::new(config);
    list3.store(sel.clone(), 1.0, key);
    list3.invalidate();
    assert!(!list3.is_cached());
    assert_eq!(list3.invalidated_total(), 1);

    // 漂移度量：零分数 σ = 0，随机分数 σ > 0。
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    let zeros = zeros(30 * 4);
    assert_eq!(score_sigma(&zeros, &zeros, &tiles, 1, 4, 0.5), 0.0);
    let q = lcg_values(30 * 4, 131);
    let k = lcg_values(30 * 4, 132);
    assert!(score_sigma(&q, &k, &tiles, 1, 4, 0.5) > 0.0);
}

#[test]
fn merge_zero_rate_is_identity_bitwise() {
    let layout = layout_small();
    let dim = 8;
    let hidden = lcg_values(30 * dim, 141);
    // 阈值 > 1（余弦上界）→ 永不合并 → 恒等路径。
    let config = MergeConfig {
        threshold: 2.0,
        ..MergeConfig::default()
    };
    let plan = build_plan(&config, &layout, [4, 2, 2], &hidden, None).unwrap();
    assert!(plan.is_identity());
    assert_eq!(plan.merge_rate(), 0.0);
    assert_eq!(plan.merged_tokens, 30);
    assert_eq!(plan.original_tokens, 30);
    let applied = plan.apply(&hidden, dim).unwrap();
    assert_eq!(applied, hidden); // 逐位一致
    let restored = plan.restore(&applied, dim).unwrap();
    assert_eq!(restored, hidden);
    let broadcast = plan.restore_broadcast(&applied, dim).unwrap();
    assert_eq!(broadcast, hidden);
}

#[test]
fn merge_groups_residuals_and_restore() {
    let layout = layout_small(); // video 14..30，网格 [4,2,2]
    let dim = 4;
    let a = [1.0f32, 0.0, 0.0, 0.0];
    let b = [0.0f32, 1.0, 0.0, 0.0];
    let cvec = [0.0f32, 0.0, 1.0, 0.0];
    let e1 = [1.0f32, 0.1, 0.0, 0.0];
    let e2 = [1.0f32, 0.12, 0.0, 0.0];
    let mut hidden = vec![0.0f32; 30 * dim];
    let mut set_row = |token: usize, row: [f32; 4]| {
        hidden[token * dim..token * dim + 4].copy_from_slice(&row);
    };
    set_row(0, a); // text
    set_row(6, a); // audio：同内容也不合并（非视频段）
    set_row(7, a);
    set_row(14, a); // 帧 0
    set_row(15, a);
    set_row(16, b);
    set_row(17, cvec);
    set_row(18, a); // 帧 1：A 与 E1/E2 余弦 ≈ 0.999 → 同组
    set_row(19, b);
    set_row(20, e1);
    set_row(21, e2);
    let frame2 = [
        [1.0f32, 0.0, 0.0, 0.001],
        [0.001, 1.0, 0.0, 0.0],
        [0.0, 0.001, 1.0, 0.0],
        [0.0, 0.0, 0.001, 1.0],
    ];
    for (i, row) in frame2.iter().enumerate() {
        set_row(22 + i, *row); // 帧 2：两两正交
    }
    for token in 26..30 {
        set_row(token, a); // 帧 3：4 个 A
    }
    let config = MergeConfig {
        metric: MergeMetric::Cosine,
        threshold: 0.98,
        block: [1, 4, 4],
        max_members: 4,
    };
    let plan = build_plan(&config, &layout, [4, 2, 2], &hidden, None).unwrap();
    // 3 个合并组共省 1+2+3 = 6 行：30 → 24。
    assert_eq!(plan.merged_tokens, 24);
    assert_eq!(plan.original_tokens, 30);
    // 合并组固定值：{14,15}、{18,20,21}、{26,27,28,29}。
    assert_eq!(plan.members[plan.origin[14]], vec![14, 15]);
    assert_eq!(plan.members[plan.origin[18]], vec![18, 20, 21]);
    assert_eq!(plan.members[plan.origin[26]], vec![26, 27, 28, 29]);
    assert_eq!(plan.quality[plan.origin[14]], 1.0);
    assert!(plan.quality[plan.origin[18]] > 0.99);
    assert_eq!(plan.members[plan.origin[16]], vec![16]);
    // 音频/文本排除。
    assert_eq!(plan.members[plan.origin[6]], vec![6]);
    assert_ne!(plan.origin[6], plan.origin[7]);

    // 合并行值 = 成员行 f32 均值（聚合中心）。
    let applied = plan.apply(&hidden, dim).unwrap();
    assert_eq!(applied.len(), 24 * dim);
    let g14 = plan.origin[14];
    assert_eq!(
        &applied[g14 * dim..g14 * dim + 4],
        [1.0f32, 0.0, 0.0, 0.0].as_slice()
    );
    let g18 = plan.origin[18];
    let expected_center = [
        (1.0f32 + 1.0 + 1.0) / 3.0,
        (0.0f32 + 0.1 + 0.12) / 3.0,
        0.0,
        0.0,
    ];
    assert_eq!(
        &applied[g18 * dim..g18 * dim + 4],
        expected_center.as_slice()
    );

    // 还原：恒等行逐位恢复，近似行误差 ≤ 1e-6，行数还原。
    let restored = plan.restore(&applied, dim).unwrap();
    assert_eq!(restored.len(), 30 * dim);
    for token in [14usize, 15, 16, 17, 26, 27, 28, 29] {
        assert_eq!(
            &restored[token * dim..token * dim + 4],
            &hidden[token * dim..token * dim + 4]
        );
    }
    for token in [18usize, 20, 21] {
        let diff = rel_l2(
            &restored[token * dim..token * dim + 4],
            &hidden[token * dim..token * dim + 4],
        );
        assert!(diff <= 1e-6, "token {token} diff {diff}");
    }
    // restore_broadcast：纯位置展开（成员共享同一行）。
    let broadcast = plan.restore_broadcast(&applied, dim).unwrap();
    assert_eq!(
        &broadcast[18 * dim..18 * dim + 4],
        expected_center.as_slice()
    );
    assert_eq!(
        &broadcast[20 * dim..20 * dim + 4],
        expected_center.as_slice()
    );

    // 组上限：max_members = 2。
    let capped = build_plan(
        &MergeConfig {
            max_members: 2,
            ..config
        },
        &layout,
        [4, 2, 2],
        &hidden,
        None,
    )
    .unwrap();
    // 超限组只保留行序前 2 名，其余退回单行：省 1+1+1 = 3 → 27。
    assert_eq!(capped.merged_tokens, 27);
    assert_eq!(capped.members[capped.origin[26]], vec![26, 27]);
    assert_eq!(capped.members[capped.origin[28]], vec![28]);
    assert_eq!(capped.members[capped.origin[18]], vec![18, 20]);
    assert_eq!(capped.members[capped.origin[21]], vec![21]);

    // Qk 度量：与隐藏态余弦给出相同分组。
    let qk = hidden.clone(); // 单头 [30, 1, 4]
    let plan_qk = build_plan(
        &MergeConfig {
            metric: MergeMetric::Qk,
            ..config
        },
        &layout,
        [4, 2, 2],
        &hidden,
        Some((&qk, &qk)),
    )
    .unwrap();
    assert_eq!(plan_qk.origin, plan.origin);
    assert_eq!(plan_qk.merged_tokens, plan.merged_tokens);
    // Qk 度量缺 q/k → 参数错误。
    let err = build_plan(
        &MergeConfig {
            metric: MergeMetric::Qk,
            ..config
        },
        &layout,
        [4, 2, 2],
        &hidden,
        None,
    )
    .unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
}

#[test]
fn executor_contract_validation_errors() {
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    let dim = 4;
    let data = zeros(30 * dim);
    let sel = Selection::block(
        vec![vec![vec![0], vec![1], vec![2], vec![3], vec![4]]],
        5,
        Compensation::Excluded,
    )
    .unwrap();
    let mut out = vec![0.0f32; 30 * dim];

    // token 数与 TileMap 不符 → 形状错误。
    let short = zeros(24 * dim);
    let err = HostReferenceExecutor
        .execute_host(&short, &short, &short, &mut out, &tiles, &sel, 1, dim, 0.5)
        .unwrap_err();
    assert_eq!(err.kind(), Kind::Shape);

    // 键块数与 TileMap 块数不符。
    let mismatch = Selection::block(
        vec![vec![vec![0], vec![1], vec![2], vec![3]]],
        4,
        Compensation::Excluded,
    )
    .unwrap();
    let err2 = HostReferenceExecutor
        .execute_host(
            &data, &data, &data, &mut out, &tiles, &mismatch, 1, dim, 0.5,
        )
        .unwrap_err();
    assert!(err2.detail().contains("键块数"));

    // 表内校验：非严格升序 / 块号越界 / 空表。
    assert!(Selection::block(vec![vec![vec![0, 0]]], 5, Compensation::Excluded).is_err());
    assert!(Selection::block(vec![vec![vec![5]]], 5, Compensation::Excluded).is_err());
    assert!(Selection::block(vec![], 5, Compensation::Excluded).is_err());

    // 每头 tiling 选择（key_blocks = None）要求 Veda 执行器。
    let per_head = Selection::per_head_tiling(vec![vec![vec![0]]]).unwrap();
    let err3 = HostReferenceExecutor
        .execute_host(
            &data, &data, &data, &mut out, &tiles, &per_head, 1, dim, 0.5,
        )
        .unwrap_err();
    assert!(err3.detail().contains("VedaHostExecutor"));

    // execute_device：默认构建无 GPU 后端。
    let slice = DeviceSlice::from_raw(std::ptr::null(), 30 * dim * 2, std::ptr::null_mut());
    let err4 = HostReferenceExecutor
        .execute_device(
            &slice,
            &slice,
            &slice,
            &slice,
            &tiles,
            &sel,
            30,
            1,
            0.5,
            OnecatStream(std::ptr::null_mut()),
        )
        .unwrap_err();
    assert!(err4.detail().contains("sparse.execute_device"));
}

// ---------------------------------------------------------------------------
// S0 设备计划 / 统一执行接线
// ---------------------------------------------------------------------------

#[test]
fn sparse_device_plan_passes_tiles_selection_mask_and_empty_guard() {
    // 3 块：0..8 有效、8..16 为空块、16..24 有效；选块表覆盖空选行与
    // 选中空块（内核按 length==0 跳过）。
    let tiles = TileMap {
        shape: TileShape::Linear { size: 8 },
        tile_starts: vec![0, 8, 16],
        tile_lengths: vec![8, 0, 8],
        prefix_tiles: 1,
        tokens: 24,
        video_grid: None,
        block_grid: [0, 0, 0],
        block_counts: [3, 1, 1],
        order: None,
    };
    let selection = Selection::block(
        vec![vec![vec![0, 1], vec![], vec![2]]],
        3,
        Compensation::Pooled,
    )
    .unwrap();
    let audit = audit_device_plan(&tiles, &selection, 24, 2).unwrap();
    assert_eq!(audit.tokens, 24);
    assert_eq!(audit.heads, 2);
    assert_eq!(audit.max_key_blocks, 3);
    // 每头：token 0..8 行选 [0,1]（8×2=16 项），8..16 空选行 0 项，
    // 16..24 行选 [2]（8 项）→ 24 项/头，两头 48 项；其中块 1 为选中空块
    // 8 次/头 → 16 次。
    assert_eq!(audit.selected_entries, 48);
    assert_eq!(audit.selected_empty_blocks, 16);
    // Pooled 未选非空块：行 0 缺 {2}、行 1 缺 {0,2}、行 2 缺 {0}；
    // 每头 (8×1 + 8×2 + 8×1)=32，两头 64；空块永不计入池化项。
    assert_eq!(audit.pooled_entries, 64);
    // 空块覆盖的 8 个位置 valid_mask=0。
    assert_eq!(audit.valid_tokens, 16);

    // 默认构建：新 SM70 执行器对有形状输入的调用返回后端缺失，不 CPU 回退。
    let bytes = 24 * 2 * 128 * 2;
    let slice = DeviceSlice::from_raw(std::ptr::null(), bytes, std::ptr::null_mut());
    let err = Sm70SparseExecutor
        .execute_device(
            &slice,
            &slice,
            &slice,
            &slice,
            &tiles,
            &selection,
            24,
            2,
            0.5,
            OnecatStream(std::ptr::null_mut()),
        )
        .unwrap_err();
    assert!(err.detail().contains("sparse.execute_device"));
}

#[test]
fn sparse_runner_wires_sol_reuse_and_policy_dense_gate() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    let dim = 4;
    let n = 30 * dim;
    let q = lcg_values(n, 501);
    let k = lcg_values(n, 502);
    let v = lcg_values(n, 503);
    let policy = SparsePolicy::new(SparseMethod::Sol { tau: 1e6 }, 0, 0, 0, true);
    let mut runner = SparseRunner::new(
        policy,
        Some(ReuseConfig {
            max_reuse_steps: 2,
            drift_threshold: 0.5,
        }),
        None,
    );
    let key = RouteKey {
        condition_tokens: 12,
        video_grid: [4, 2, 2],
        condition_id: 91,
        schedule_id: 7,
    };
    let mut reports = Vec::new();
    for step in 0..4 {
        let mut c = ctx(&q, &k, &tiles, &layout, 1, dim);
        c.step = step;
        c.steps = 4;
        let mut out = vec![0.0f32; n];
        let report = runner
            .execute_host(&HostReferenceExecutor, &c, Some(key), &v, &mut out)
            .unwrap();
        assert!(!report.dense_fallback);
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(report.ratio < 1.0);
        reports.push(report);
    }
    // 首次路由；随后两片复用到预算上限；第 4 步失效并重算。
    assert!(!reports[0].reused_selection);
    assert!(reports[1].reused_selection);
    assert!(reports[2].reused_selection);
    assert!(!reports[3].reused_selection);
    assert_eq!(reports[0].inner_products, reports[1].inner_products);
    assert_eq!(reports[0].inner_products, reports[2].inner_products);
    assert!(reports[0].inner_products < 30 * 30);

    // 末步强制稠密，执行内积回到 T² 且覆盖率 1.0。
    let dense_policy = SparsePolicy::new(SparseMethod::Sol { tau: 1e6 }, 0, 1, 0, true);
    let mut dense_runner = SparseRunner::new(dense_policy, None, None);
    let mut c = ctx(&q, &k, &tiles, &layout, 1, dim);
    c.step = 3;
    c.steps = 4;
    let mut out = vec![0.0f32; n];
    let report = dense_runner
        .execute_host(&HostReferenceExecutor, &c, None, &v, &mut out)
        .unwrap();
    assert!(report.dense_fallback);
    assert_eq!(report.ratio, 1.0);
    assert_eq!(report.inner_products, 30 * 30);
    let dense = dense_ref(&q, &k, &v, 1, dim, c.scale as f64);
    assert!(rel_l2(&out, &dense) <= 1e-6);
}

#[test]
fn sparse_runner_reports_missing_vsa_gate_and_veda_predictor_assets() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    let q = zeros(30 * 4);
    let k = zeros(30 * 4);
    let c = ctx(&q, &k, &tiles, &layout, 1, 4);

    let mut vsa = SparseRunner::new(
        SparsePolicy::new(
            SparseMethod::Vsa {
                sparsity: 0.5,
                gated: true,
            },
            0,
            0,
            0,
            true,
        ),
        None,
        None,
    );
    let err = vsa.plan(&c, None).unwrap_err();
    assert_eq!(err.key(), Some("VSA 门控投影"));
    assert!(err.detail().contains("缺失资产"));

    let mut veda = SparseRunner::new(
        SparsePolicy::new(
            SparseMethod::Veda {
                sparsity: 0.5,
                reference_sparsity: 0.5,
            },
            0,
            0,
            0,
            true,
        ),
        None,
        None,
    );
    let err = veda.plan(&c, None).unwrap_err();
    assert_eq!(err.key(), Some("Veda 预测器"));
    assert!(err.detail().contains("缺失资产"));
}

#[test]
fn sparse_runner_veda_device_plan_keeps_per_head_tiling_and_order() {
    let layout = layout_veda();
    let tiles = TileMap::video(&layout, [16, 8, 8], [1, 1, 1], 4).unwrap();
    let heads = 2;
    let dim = 4;
    let n = 1040 * heads * dim;
    let q = lcg_values(n, 511);
    let k = lcg_values(n, 512);
    let plan = TilePlan {
        name: "p1".into(),
        grid: [16, 8, 8],
        shapes: vec![VedaBox { t: 8, h: 4, w: 4 }],
        head_shape: vec![vec![0, 0]],
    };
    let predictor = VedaPredictor::synthetic(1, heads, dim, 0.1, vec![plan]);
    let mut c = ctx(&q, &k, &tiles, &layout, heads, dim);
    c.veda_predictor = Some(&predictor);
    let route = veda_select(&c, 0.9, 0.9).unwrap();
    let audit = audit_veda_device_plan(&route, &route.selection, 1040, heads).unwrap();
    let mut expected_entries = 0usize;
    for head in 0..heads {
        let tiling = route.tilings[route.head_shape[head]].as_ref().unwrap();
        for (query_tile, row) in route.selection.tables[head].iter().enumerate() {
            expected_entries += row.len() * tiling.tile_lengths[query_tile];
        }
    }
    assert_eq!(audit.valid_tokens, 1040);
    assert_eq!(audit.selected_entries, expected_entries);
    assert_eq!(audit.pooled_entries, 0);
    assert_eq!(audit.selected_empty_blocks, 0);

    // 默认构建下 Veda 设备执行器同样只报后端缺失。
    let bytes = 1040 * heads * 128 * 2;
    let slice = DeviceSlice::from_raw(std::ptr::null(), bytes, std::ptr::null_mut());
    let err = VedaDeviceExecutor::new(route.clone())
        .execute_device(
            &slice,
            &slice,
            &slice,
            &slice,
            &tiles,
            &route.selection,
            1040,
            heads,
            0.5,
            OnecatStream(std::ptr::null_mut()),
        )
        .unwrap_err();
    assert!(err.detail().contains("sparse.execute_device"));
}

#[test]
fn sparse_runner_e10_merges_video_rows_executes_and_restores() {
    let layout = layout_small();
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    let heads = 1;
    let dim = 4;
    let n = 30 * heads * dim;
    let q = lcg_values(n, 521);
    let k = lcg_values(n, 522);
    let v = lcg_values(n, 523);
    let mut hidden = vec![0.0f32; n];
    for token in 14..30 {
        hidden[token * dim] = 1.0;
    }
    let config = MergeConfig {
        metric: MergeMetric::Cosine,
        threshold: 0.99,
        block: [1, 4, 4],
        max_members: 4,
    };
    let c = ctx(&q, &k, &tiles, &layout, heads, dim);
    let mut runner = SparseRunner::new(SparsePolicy::dense(), None, Some(config));
    let mut out = vec![0.0f32; n];
    let report = runner
        .execute_host_with_merge(
            &HostReferenceExecutor,
            &c,
            None,
            &v,
            &mut out,
            &hidden,
            [4, 2, 2],
        )
        .unwrap();
    let merge = report.merge.expect("合并执行应返回合并摘要");
    assert!(!merge.identity);
    assert_eq!(merge.original_tokens, 30);
    assert!(merge.merged_tokens < 30);
    assert!(merge.merge_rate > 0.0);
    assert!(matches!(report.planned, PlannedSparse::Common(_)));

    // 主机对照：按同一计划合并 Q/K/V → 在合并序列上稠密注意力 → 位置展开。
    let plan = build_plan(&config, &layout, [4, 2, 2], &hidden, None).unwrap();
    let qm = plan.apply_with_width(&q, heads * dim).unwrap();
    let km = plan.apply_with_width(&k, heads * dim).unwrap();
    let vm = plan.apply_with_width(&v, heads * dim).unwrap();
    let merged_dense = dense_ref(&qm, &km, &vm, heads, dim, c.scale as f64);
    let expected = plan
        .restore_broadcast_with_width(&merged_dense, heads * dim)
        .unwrap();
    assert!(rel_l2(&out, &expected) <= 1e-6, "合并/还原应匹配主机对照");

    // 合并率为零：逐位走普通稠密执行路径。
    let identity_cfg = MergeConfig {
        threshold: 2.0,
        ..config
    };
    let mut identity_runner = SparseRunner::new(SparsePolicy::dense(), None, Some(identity_cfg));
    let mut identity_out = vec![0.0f32; n];
    let identity_report = identity_runner
        .execute_host_with_merge(
            &HostReferenceExecutor,
            &c,
            None,
            &v,
            &mut identity_out,
            &hidden,
            [4, 2, 2],
        )
        .unwrap();
    assert!(identity_report.merge.unwrap().identity);
    let mut dense_out = vec![0.0f32; n];
    HostReferenceExecutor
        .execute_host(
            &q,
            &k,
            &v,
            &mut dense_out,
            &tiles,
            &tiles.full_selection(),
            heads,
            dim,
            c.scale,
        )
        .unwrap();
    assert_eq!(identity_out, dense_out);
}

#[test]
fn sparse_runner_device_path_rejects_merge_config_explicitly() {
    // 合并只接主机参考执行；设备路径配置合并必须显式报错
    // 不得静默忽略合并语义。
    let layout = layout_small();
    let tiles = TileMap::linear(30, 6, 12).unwrap();
    let q = zeros(30 * 4);
    let k = zeros(30 * 4);
    // dim 须为 128 以越过 head_dim 前置校验，直达合并显式拒绝。
    let c = ctx(&q, &k, &tiles, &layout, 1, 128);
    let config = MergeConfig {
        metric: MergeMetric::Cosine,
        threshold: 0.99,
        block: [1, 4, 4],
        max_members: 4,
    };
    let mut runner = SparseRunner::new(SparsePolicy::dense(), None, Some(config));
    let bytes = 30 * 1 * 128 * 2;
    let slice = DeviceSlice::from_raw(std::ptr::null(), bytes, std::ptr::null_mut());
    let err = runner
        .execute_device_slices(
            &Sm70SparseExecutor,
            &c,
            None,
            &slice,
            &slice,
            &slice,
            &slice,
            OnecatStream(std::ptr::null_mut()),
        )
        .unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert!(err.detail().contains("token 合并"));
}
