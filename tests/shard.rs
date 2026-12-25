//! 分片规划与峰值预算。
//!
//! 逐元素验证：用带行列编号的矩阵重组四卡分片，核对全局覆盖、每卡写入
//! 与卡上布局；真实规格用稀疏文件复核主干每卡字节数与 TP4 规则 的
//! rank 1 行区间；两头样例报告头数不可整除；预算按 TP4 规则 公式逐项固定住。

mod common;
use common::*;

use std::path::{Path, PathBuf};

use v100h3rt::config::ModelSpec;
use v100h3rt::error::Kind;
use v100h3rt::weights::budget::{Budget, RESERVE_BYTES};
use v100h3rt::weights::header::{DType, Index};
use v100h3rt::weights::shard::{RANKS, ShardKind, ShardPlan, TensorShard};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/dit_tiny.safetensors"
);

fn value(row: usize, col: usize) -> f32 {
    (row * 1000 + col) as f32
}

/// 与 TP4 兼容的小规格：hidden 64、4 头 × 16（inner 64）、FFN 128、
/// 主干 1 层、refiner 1 层、旋转频率 2（前缀 12）。全部 F32，
/// 使 row×1000+col 可精确表示，供逐元素重组验证。
fn tp4_tensors() -> Vec<Tensor> {
    let hidden = 64;
    let head_dim = 16;
    let ffn = 128;
    let mut tensors: Vec<Tensor> = Vec::new();
    let top = [
        ("video_patch_proj.weight", vec![hidden, 16]),
        ("video_patch_proj.bias", vec![hidden]),
        ("audio_patch_proj.weight", vec![hidden, 8]),
        ("audio_patch_proj.bias", vec![hidden]),
        ("condition_proj.weight", vec![hidden, 16]),
        ("condition_proj.bias", vec![hidden]),
        ("adaln_t_table", vec![16, 4]),
        ("rope.inv_freq", vec![2]),
        ("token_refiner.final_norm.weight", vec![hidden]),
        ("final_layer.norm.weight", vec![hidden]),
        ("final_layer.adaln_proj.linear.weight", vec![2 * hidden, 4]),
        ("final_layer.adaln_proj.linear.bias", vec![2 * hidden]),
        ("final_layer.video_out.weight", vec![16, hidden]),
        ("final_layer.video_out.bias", vec![16]),
        ("final_layer.audio_out.weight", vec![8, hidden]),
        ("final_layer.audio_out.bias", vec![8]),
    ];
    for (name, shape) in top {
        tensors.push((format!("weight.{name}"), DType::F32, shape));
    }
    let block = [
        ("attn.qkv_proj.weight", vec![3 * hidden, hidden]),
        ("attn.q_norm.weight", vec![head_dim]),
        ("attn.k_norm.weight", vec![head_dim]),
        ("attn.out_proj.weight", vec![hidden, hidden]),
        ("mlp.fc1.weight", vec![2 * ffn, hidden]),
        ("mlp.fc2.weight", vec![hidden, ffn]),
        ("norm1.weight", vec![hidden]),
        ("norm2.weight", vec![hidden]),
    ];
    for (name, shape) in &block {
        tensors.push((format!("weight.blocks.0.{name}"), DType::F32, shape.clone()));
    }
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.weight".to_owned(),
        DType::F32,
        vec![3 * 6 * hidden, 4],
    ));
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.bias".to_owned(),
        DType::F32,
        vec![3 * 6 * hidden],
    ));
    for (name, shape) in &block {
        tensors.push((
            format!("weight.token_refiner.blocks.0.{name}"),
            DType::F32,
            shape.clone(),
        ));
    }
    tensors
}

/// 写真实数据文件：每个二维张量按 value(row, col) 填充，一维按 value(i, 0)。
fn write_matrix_file(
    dir: &Path,
    tensors: &[Tensor],
    value: impl Fn(usize, usize) -> f32,
) -> PathBuf {
    let (header, data_length) = emit_header(tensors);
    let mut data = vec![0u8; data_length];
    let mut offset = 0usize;
    for (name, dtype, shape) in tensors {
        assert!(matches!(dtype, DType::F32), "{name} 重组测试需 F32");
        if shape.len() == 1 {
            for row in 0..shape[0] {
                let at = offset + row * 4;
                data[at..at + 4].copy_from_slice(&value(row, 0).to_le_bytes());
            }
        } else if shape.len() == 2 {
            let cols = shape[1];
            for row in 0..shape[0] {
                for col in 0..cols {
                    let at = offset + (row * cols + col) * 4;
                    data[at..at + 4].copy_from_slice(&value(row, col).to_le_bytes());
                }
            }
        }
        offset += shape.iter().product::<usize>() * dtype.size_in_bytes();
    }
    write_long(dir, "values.safetensors", &header, &data)
}

/// 按 CopyOp 组装每卡缓冲并核对三点：非复制张量的四卡 src 区间恰好
/// 覆盖全局一次；每卡槽位恰好写入一次；卡上内容与期望布局逐元素一致。
fn check_reassembly(
    tensors: &[Tensor],
    shard: &TensorShard,
    value: impl Fn(usize, usize) -> f32,
    expected: impl Fn(usize, usize, usize) -> f32,
) {
    let shape = tensors
        .iter()
        .find(|(name, _, _)| name == &shard.key)
        .unwrap()
        .2
        .clone();
    let cols = *shape.last().unwrap();
    let total = shape.iter().product::<usize>();
    let global = |element: usize| value(element / cols, element % cols);

    if shard.kind != ShardKind::Replicate {
        let mut src_hits = vec![0u8; total];
        for rank_ops in &shard.ops {
            for op in rank_ops {
                for index in op.src.clone() {
                    src_hits[index] += 1;
                }
            }
        }
        assert!(
            src_hits.iter().all(|&hit| hit == 1),
            "{}：全局元素应由四卡合计恰好加载一次",
            shard.key
        );
    }

    let card_cols = *shard.per_rank_shape.last().unwrap();
    for (rank, rank_ops) in shard.ops.iter().enumerate() {
        let mut buf = vec![f32::NAN; shard.per_rank_elements];
        let mut hits = vec![0u8; shard.per_rank_elements];
        for op in rank_ops {
            assert_eq!(op.src.len(), op.dst.len(), "{} rank {rank}", shard.key);
            for i in 0..op.src.len() {
                let from = op.src.start + i;
                let to = op.dst.start + i;
                assert!(from < total, "{} rank {rank} src 越界", shard.key);
                assert!(
                    to < shard.per_rank_elements,
                    "{} rank {rank} dst 越界",
                    shard.key
                );
                buf[to] = global(from);
                hits[to] += 1;
            }
        }
        assert!(
            hits.iter().all(|&hit| hit == 1),
            "{}：卡 {rank} 每槽应恰好写入一次",
            shard.key
        );
        for (linear, &got) in buf.iter().enumerate() {
            let want = expected(rank, linear / card_cols, linear % card_cols);
            assert_eq!(got, want, "{}：卡 {rank} 槽 {linear}", shard.key);
        }
    }
}

#[test]
fn rebuilds_sharded_matrices_elementwise() {
    let base = dir("shard_values");
    let tensors = tp4_tensors();
    let path = write_matrix_file(&base, &tensors, value);
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (64, 64, 4, 16, 128)
    );
    assert_eq!((spec.layers, spec.refiner_layers), (1, 1));
    let plan = ShardPlan::build(&index, &spec).unwrap();

    assert_eq!(plan.ranks, RANKS);
    // 8 个大矩阵 + 8 个 Norm + 2 个 AdaLN + 16 个顶层复制张量。
    assert_eq!(plan.shards.len(), 34);

    // 段行分片：qkv 每段 64 行每卡 16 行，fc1 每段 128 行每卡 32 行。
    for key in [
        "weight.blocks.0.attn.qkv_proj.weight",
        "weight.token_refiner.blocks.0.attn.qkv_proj.weight",
    ] {
        let shard = plan.get(key).unwrap();
        assert_eq!(shard.kind, ShardKind::SegmentedRows { segments: 3 });
        assert_eq!(shard.per_rank_shape, vec![48, 64]);
        check_reassembly(&tensors, shard, value, |rank, row, col| {
            let (seg, offset) = (row / 16, row % 16);
            value(seg * 64 + rank * 16 + offset, col)
        });
    }
    for key in [
        "weight.blocks.0.mlp.fc1.weight",
        "weight.token_refiner.blocks.0.mlp.fc1.weight",
    ] {
        let shard = plan.get(key).unwrap();
        assert_eq!(shard.kind, ShardKind::SegmentedRows { segments: 2 });
        // 每段 128 行，每卡 32 行，两段堆叠为 64 行。
        assert_eq!(shard.per_rank_shape, vec![64, 64]);
        check_reassembly(&tensors, shard, value, |rank, row, col| {
            let (seg, offset) = (row / 32, row % 32);
            value(seg * 128 + rank * 32 + offset, col)
        });
    }
    // 列分片：out_proj 每卡 16 列，fc2 每卡 32 列。
    for key in [
        "weight.blocks.0.attn.out_proj.weight",
        "weight.token_refiner.blocks.0.attn.out_proj.weight",
    ] {
        let shard = plan.get(key).unwrap();
        assert_eq!(shard.kind, ShardKind::Columns);
        assert_eq!(shard.per_rank_shape, vec![64, 16]);
        check_reassembly(&tensors, shard, value, |rank, row, col| {
            value(row, rank * 16 + col)
        });
    }
    for key in [
        "weight.blocks.0.mlp.fc2.weight",
        "weight.token_refiner.blocks.0.mlp.fc2.weight",
    ] {
        let shard = plan.get(key).unwrap();
        assert_eq!(shard.kind, ShardKind::Columns);
        assert_eq!(shard.per_rank_shape, vec![64, 32]);
        check_reassembly(&tensors, shard, value, |rank, row, col| {
            value(row, rank * 32 + col)
        });
    }

    // 复制张量每卡保留完整内容。
    for key in [
        "weight.blocks.0.norm1.weight",
        "weight.blocks.0.attn.q_norm.weight",
        "weight.blocks.0.adaln_proj.linear.weight",
        "weight.adaln_t_table",
        "weight.condition_proj.weight",
        "weight.final_layer.video_out.bias",
    ] {
        let shard = plan.get(key).unwrap();
        assert_eq!(shard.kind, ShardKind::Replicate);
        assert!(!shard.unclassified);
        check_reassembly(&tensors, shard, value, |_rank, row, col| value(row, col));
    }

    // 字节账目：主干只计 is_main 层（本例 1 层）；refiner 大矩阵同尺寸另计。
    let big_layer = 6144 + 2048 + 8192 + 4096;
    assert_eq!(plan.per_rank_main_bytes, big_layer);
    assert_eq!(
        plan.per_rank_weight_bytes,
        plan.per_rank_main_bytes
            + big_layer
            + plan.per_rank_replicated_bytes
            + plan.per_rank_unclassified_bytes
    );
    assert_eq!(plan.per_rank_unclassified_bytes, 0);
    assert!(plan.per_rank_replicated_bytes > 0);
}

#[test]
fn real_spec_main_bytes_and_shapes() {
    let base = dir("shard_real_spec");
    let tensors = real_spec_tensors();
    let (header, data_length) = emit_header(&tensors);
    let path = write_sparse(&base, "real.safetensors", &header, data_length);
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (5376, 7168, 56, 128, 14336)
    );
    assert_eq!((spec.layers, spec.refiner_layers), (50, 1));

    let plan = ShardPlan::build(&index, &spec).unwrap();
    // TP4 规则：B_w = 50(4·5376·7168 + 3·5376·14336)·2/4。
    assert_eq!(plan.per_rank_main_bytes, 9_633_792_000);
    assert_eq!(
        plan.get("weight.blocks.0.attn.qkv_proj.weight")
            .unwrap()
            .per_rank_shape,
        vec![5376, 5376]
    );
    assert_eq!(
        plan.get("weight.blocks.0.attn.out_proj.weight")
            .unwrap()
            .per_rank_shape,
        vec![5376, 1792]
    );
    assert_eq!(
        plan.get("weight.blocks.0.mlp.fc1.weight")
            .unwrap()
            .per_rank_shape,
        vec![7168, 5376]
    );
    assert_eq!(
        plan.get("weight.blocks.0.mlp.fc2.weight")
            .unwrap()
            .per_rank_shape,
        vec![5376, 3584]
    );
    // 末层与首层同构。
    assert_eq!(
        plan.get("weight.blocks.49.mlp.fc1.weight")
            .unwrap()
            .per_rank_shape,
        vec![7168, 5376]
    );

    // TP4 规则 示例：rank 1 取 QKV 半开行区间 [1792,3584)、[8960,10752)、[16128,17920)。
    let qkv = plan.get("weight.blocks.0.attn.qkv_proj.weight").unwrap();
    let ops: Vec<_> = qkv.ops[1].iter().map(|op| op.src.clone()).collect();
    assert_eq!(
        ops,
        vec![
            1792 * 5376..3584 * 5376,
            8960 * 5376..10752 * 5376,
            16128 * 5376..17920 * 5376
        ]
    );

    // 合计含 refiner 四层大矩阵（同主干单层字节数）。
    assert_eq!(
        plan.per_rank_weight_bytes,
        9_633_792_000 + 192_675_840 + 134_582_512
    );
    assert_eq!(plan.per_rank_unclassified_bytes, 0);
}

#[test]
fn fixture_reports_heads_not_divisible() {
    let index = Index::open(Path::new(FIXTURE)).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    let error = ShardPlan::build(&index, &spec).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(
        error.detail().contains("头数 2 不能被 4 整除"),
        "{}",
        error.detail()
    );
    assert!(error.path().is_some());
}

#[test]
fn build_rejects_ffn_not_divisible() {
    let base = dir("shard_ffn");
    let changed = set_shape_many(
        tp4_tensors(),
        &[
            ("weight.blocks.0.mlp.fc1.weight", vec![252, 64]),
            ("weight.blocks.0.mlp.fc2.weight", vec![64, 126]),
            (
                "weight.token_refiner.blocks.0.mlp.fc1.weight",
                vec![252, 64],
            ),
            (
                "weight.token_refiner.blocks.0.mlp.fc2.weight",
                vec![64, 126],
            ),
        ],
    );
    let (_, index) = open_index(&base, "ffn126.safetensors", &changed);
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(spec.ffn, 126);
    let error = ShardPlan::build(&index, &spec).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(
        error.detail().contains("FFN 宽度 126 不能被 4 整除"),
        "{}",
        error.detail()
    );
}

#[test]
fn budget_pins_tp4_formula() {
    let base = dir("shard_budget");
    let tensors = real_spec_tensors();
    let (header, data_length) = emit_header(&tensors);
    let path = write_sparse(&base, "real.safetensors", &header, data_length);
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    let plan = ShardPlan::build(&index, &spec).unwrap();
    let budget = Budget::estimate(&plan, 32768);

    // TP4 规则 组件（T=32768、FP16）：hidden 336 MiB、本地 QKV 336 MiB、本地 fc1 448 MiB。
    let hidden_bytes = 2 * 32768 * 5376;
    let local_qkv = 2 * 32768 * 3 * 7168 / 4;
    let attention_out = 2 * 32768 * 7168 / 4;
    let local_fc1 = 2 * 32768 * 2 * 14336 / 4;
    assert_eq!(
        (hidden_bytes, local_qkv, attention_out, local_fc1),
        (352_321_536, 352_321_536, 117_440_512, 469_762_048)
    );

    let phase = |name: &str| budget.phases.iter().find(|(n, _)| *n == name).unwrap();
    // load：最大每卡张量（fc1，77070336 字节）双缓冲。
    assert_eq!(phase("load").1, 154_140_672);
    assert_eq!(
        phase("refiner").1,
        hidden_bytes + 2 * local_qkv + attention_out + local_fc1
    );
    assert_eq!(
        phase("attention").1,
        hidden_bytes + 2 * local_qkv + attention_out
    );
    assert_eq!(phase("ffn").1, hidden_bytes + local_fc1);
    // 合成规格视频特征 64、音频 32 通道（见 common::real_spec_tensors）。
    assert_eq!(
        phase("output").1,
        hidden_bytes + 2 * 32768 * 64 + 2 * 32768 * 32
    );

    // 常驻含主干与 refiner 大矩阵；复制字节含合成音视频维度。
    assert_eq!(budget.resident, 9_961_050_352);
    assert_eq!(budget.resident_main, 9_633_792_000);
    assert_eq!(budget.resident_replicated, 134_582_512);
    assert_eq!(budget.resident_unclassified, 0);
    assert_eq!(budget.comm, 0);
    assert_eq!(budget.library, 0);
    assert_eq!(budget.reserve, RESERVE_BYTES);
    assert_eq!(RESERVE_BYTES, 1 << 30);
    let max_phase = budget.phases.iter().map(|(_, bytes)| *bytes).max().unwrap();
    assert_eq!(max_phase, phase("refiner").1);
    assert_eq!(
        budget.peak,
        budget.resident + max_phase + budget.comm + budget.reserve
    );
    assert!(budget.unknown.iter().any(|item| item.contains("NCCL")));
}

#[test]
fn budget_counts_unclassified_never_zero() {
    let base = dir("shard_unclassified");
    let tensors = push(tp4_tensors(), "weight.extra.keep", DType::F32, vec![64]);
    let (_, index) = open_index(&base, "extra.safetensors", &tensors);
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(spec.unclassified, vec!["weight.extra.keep".to_owned()]);
    let plan = ShardPlan::build(&index, &spec).unwrap();
    let shard = plan.get("weight.extra.keep").unwrap();
    assert!(shard.unclassified);
    assert_eq!(shard.kind, ShardKind::Replicate);
    assert_eq!(plan.per_rank_unclassified_bytes, 128);
    let budget = Budget::estimate(&plan, 32768);
    assert_eq!(budget.resident_unclassified, 128);
    assert_eq!(budget.resident, plan.per_rank_weight_bytes);
    assert!(budget.resident > 0);
}

// ---------------------------------------------------------------------------
// 独立投影键 → 装载时融合（plan 级；逐位一致性在 tests/quant.rs）。
// ---------------------------------------------------------------------------

/// 独立键版本：qkv 拆 q/k/v、fc1 拆 gate/up（每段 [64/128, 64]）。
fn tp4_independent_tensors() -> Vec<Tensor> {
    let mut tensors: Vec<Tensor> = tp4_tensors()
        .into_iter()
        .filter(|(key, _, _)| {
            !key.ends_with("attn.qkv_proj.weight") && !key.ends_with("mlp.fc1.weight")
        })
        .collect();
    for block in ["blocks.", "token_refiner.blocks."] {
        for (name, rows) in [
            ("attn.q_proj.weight", 64usize),
            ("attn.k_proj.weight", 64),
            ("attn.v_proj.weight", 64),
            ("mlp.gate_proj.weight", 128),
            ("mlp.up_proj.weight", 128),
        ] {
            tensors.push((
                format!("weight.{block}0.{name}"),
                DType::F32,
                vec![rows, 64],
            ));
        }
    }
    tensors
}

#[test]
fn a06_plan_fuses_independent_keys() {
    let base = dir("shard_a06");
    let fused = tp4_tensors();
    let independent = tp4_independent_tensors();
    let (_, index_f) = open_index(&base, "fused.safetensors", &fused);
    let spec = ModelSpec::from_header(&index_f).unwrap();
    let plan_f = ShardPlan::build(&index_f, &spec).unwrap();
    // 融合键存在的文件：fuse_from 为空（直接读，禁止再拆再拼）。
    for block in ["weight.blocks.0.", "weight.token_refiner.blocks.0."] {
        assert!(
            plan_f
                .get(&format!("{block}attn.qkv_proj.weight"))
                .unwrap()
                .fuse_from
                .is_empty()
        );
        assert!(
            plan_f
                .get(&format!("{block}mlp.fc1.weight"))
                .unwrap()
                .fuse_from
                .is_empty()
        );
    }

    // 独立键文件：规划记录段序 Q|K|V、gate|up（重排只在装载阶段）。
    let (_, index_i) = open_index(&base, "indep.safetensors", &independent);
    let plan_i = ShardPlan::build(&index_i, &spec).unwrap();
    for block in ["weight.blocks.0.", "weight.token_refiner.blocks.0."] {
        let qkv = plan_i.get(&format!("{block}attn.qkv_proj.weight")).unwrap();
        assert_eq!(
            qkv.fuse_from,
            vec![
                format!("{block}attn.q_proj.weight"),
                format!("{block}attn.k_proj.weight"),
                format!("{block}attn.v_proj.weight"),
            ]
        );
        let fc1 = plan_i.get(&format!("{block}mlp.fc1.weight")).unwrap();
        assert_eq!(
            fc1.fuse_from,
            vec![
                format!("{block}mlp.gate_proj.weight"),
                format!("{block}mlp.up_proj.weight"),
            ]
        );
        assert!(
            plan_i
                .get(&format!("{block}attn.out_proj.weight"))
                .unwrap()
                .fuse_from
                .is_empty()
        );
        assert!(
            plan_i
                .get(&format!("{block}mlp.fc2.weight"))
                .unwrap()
                .fuse_from
                .is_empty()
        );
        // 融合分片每卡字节与融合文件一致（独立段不另占账目）。
        assert_eq!(
            qkv.per_rank_bytes,
            plan_f
                .get(&format!("{block}attn.qkv_proj.weight"))
                .unwrap()
                .per_rank_bytes
        );
        assert_eq!(fc1.per_rank_shape, vec![64, 64]);
        assert_eq!(qkv.per_rank_shape, vec![48, 64]);
    }
    assert_eq!(
        plan_i.per_rank_weight_bytes, plan_f.per_rank_weight_bytes,
        "独立键与融合键的每卡常驻账目相同"
    );

    // 缺一个独立键：报该键（MissingKey）。
    let mut missing = independent.clone();
    missing.retain(|(key, _, _)| key != "weight.blocks.0.attn.v_proj.weight");
    let (_, index_m) = open_index(&base, "missing.safetensors", &missing);
    let error = ShardPlan::build(&index_m, &spec).unwrap_err();
    assert_eq!(error.kind(), Kind::MissingKey);
    assert_eq!(error.key(), Some("weight.blocks.0.attn.v_proj.weight"));

    // 独立键形状不符：报该键（Shape）。
    let mut wrong = independent.clone();
    for (key, _, shape) in wrong.iter_mut() {
        if key == "weight.blocks.0.mlp.up_proj.weight" {
            shape[0] = 127;
        }
    }
    let (_, index_w) = open_index(&base, "wrong.safetensors", &wrong);
    let error = ShardPlan::build(&index_w, &spec).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert_eq!(error.key(), Some("weight.blocks.0.mlp.up_proj.weight"));
}
