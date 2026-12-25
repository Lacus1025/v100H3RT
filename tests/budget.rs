//! 9.467 GiB 对账。
//!
//! 从 catalog/v100.json 的 2 号 Ref2VA schema（532 张量，按层归并形状×数量）
//! 构造真实规格表，逐张量计算每卡 FP16 常驻（主干+refiner 大矩阵 TP4 分片、
//! 其余复制、16 字节对齐），固定住精确字节数，并断言与 catalog/v100.json 的
//! 9.467 GiB 估值差值在 0.5% 以内。 固定的主干 9,633,792,000 字节不改动
//! 此处只扩展。

mod common;
use common::*;

use std::collections::BTreeMap;

use v100h3rt::config::ModelSpec;
use v100h3rt::error::Kind;
use v100h3rt::json::Value;
use v100h3rt::weights::budget::{
    BigRule, BlockBudget, Budget, REF2VA_CATALOG, REF2VA_ESTIMATE_GIB, catalog_resident,
};
use v100h3rt::weights::header::{DType, Index};
use v100h3rt::weights::shard::ShardPlan;

const CATALOG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/catalog/v100.json");

// 固定值（2 号 Ref2VA，每卡 FP16、16 字节对齐）
// main = 50 层 × 192,675,840 B（qkv 57,802,752 + out_proj 19,267,584 +
//       fc1 77,070,336 + fc2 38,535,168，与固定值及 TP4 规则 公式一致）
const MAIN: usize = 9_633_792_000;
// refiner = 2 层 × 192,675,840 B（同主干单层维度）
const REFINER: usize = 385_351_680;
// 复制 = 主干块 Norm/AdaLN（88,192,000）+ refiner 块 Norm（44,032）
//      + 顶层单例（58,066,736，含 condition_proj 55,050,240 的大头）
const REPLICATED: usize = 146_302_768;
const TOTAL: usize = 10_165_446_448; // = 9.4673098 GiB

/// 把 catalog 模式表展开为带 `weight.` 前缀的具体张量表（供稀疏文件）。
fn expand_catalog() -> Vec<Tensor> {
    let mut tensors = Vec::new();
    for entry in REF2VA_CATALOG {
        for layer in 0..entry.count {
            let name = entry.pattern.replacen('#', &layer.to_string(), 1);
            tensors.push((format!("weight.{name}"), entry.dtype, entry.shape.to_vec()));
        }
    }
    tensors
}

/// 解析 "F32[1025,8]" 为 (dtype, 形状)。
fn split_spec(spec: &str) -> (DType, Vec<usize>) {
    let bracket = spec.find('[').unwrap();
    let dtype = DType::from_name(&spec[..bracket]).unwrap();
    let dims = spec[bracket + 1..spec.len() - 1]
        .split(',')
        .map(|item| item.parse::<usize>().unwrap())
        .collect();
    (dtype, dims)
}

#[test]
fn catalog_table_matches_v100_json() {
    let text = std::fs::read_to_string(CATALOG).unwrap();
    let value = v100h3rt::json::parse(&text).unwrap();
    let files = value.get("files").and_then(Value::as_array).unwrap();
    let entry = &files[1];
    assert_eq!(
        entry.get("path").and_then(Value::as_str),
        Some("diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors")
    );
    assert_eq!(
        entry.get("bytes").and_then(Value::as_u64),
        Some(40_225_724_176)
    );
    assert_eq!(entry.get("tensor_count").and_then(Value::as_u64), Some(532));
    let schema = entry.get("schema").and_then(Value::as_object).unwrap();

    // JSON → (pattern, (dtype, shape, count))
    let mut from_json: BTreeMap<String, (DType, Vec<usize>, usize)> = BTreeMap::new();
    for (pattern, table) in schema {
        let table = table.as_object().unwrap();
        assert_eq!(table.len(), 1, "{pattern} 应只有一种精度");
        for (spec, count) in table {
            let (dtype, shape) = split_spec(spec);
            from_json.insert(
                pattern.clone(),
                (dtype, shape, count.as_u64().unwrap() as usize),
            );
        }
    }

    // 常量表 → 同一结构
    let mut from_const: BTreeMap<String, (DType, Vec<usize>, usize)> = BTreeMap::new();
    let mut total = 0usize;
    let mut dtype_counts: BTreeMap<DType, usize> = BTreeMap::new();
    for entry in REF2VA_CATALOG {
        total += entry.count;
        *dtype_counts.entry(entry.dtype).or_insert(0) += entry.count;
        let inserted = from_const.insert(
            entry.pattern.to_owned(),
            (entry.dtype, entry.shape.to_vec(), entry.count),
        );
        assert!(inserted.is_none(), "{} 重复", entry.pattern);
    }
    assert_eq!(total, 532);
    assert_eq!(from_json.len(), 34);
    assert_eq!(
        from_const, from_json,
        "常量表必须与 catalog/v100.json 逐条一致"
    );

    // 精度计数与 catalog dtypes 字段一致：F32×10、BF16×420、F16×102。
    assert_eq!(*dtype_counts.get(&DType::F32).unwrap(), 10);
    assert_eq!(*dtype_counts.get(&DType::BF16).unwrap(), 420);
    assert_eq!(*dtype_counts.get(&DType::F16).unwrap(), 102);
    assert_eq!(dtype_counts.len(), 3);

    // 大矩阵规则划分：主干 4 类 ×50 + refiner 4 类 ×2，其余全部复制。
    let big: Vec<_> = REF2VA_CATALOG
        .iter()
        .filter(|entry| entry.big_rule().is_some())
        .collect();
    assert_eq!(big.len(), 8);
    for entry in &big {
        let rule = if entry.pattern.contains("qkv_proj") || entry.pattern.contains("fc1") {
            BigRule::RowSplit
        } else {
            BigRule::ColSplit
        };
        assert_eq!(entry.big_rule(), Some(rule));
    }
}

#[test]
fn catalog_resident_pins_exact_bytes() {
    let resident = catalog_resident(REF2VA_CATALOG).unwrap();
    assert_eq!(resident.main, MAIN);
    assert_eq!(resident.refiner, REFINER);
    assert_eq!(resident.replicated, REPLICATED);
    assert_eq!(resident.total, TOTAL);
    // 与固定的主干字节一致（不改动，只扩展）。
    assert_eq!(MAIN, 9_633_792_000);
}

#[test]
fn catalog_resident_reconciles_inventory_estimate() {
    let resident = catalog_resident(REF2VA_CATALOG).unwrap();
    let estimate = REF2VA_ESTIMATE_GIB * (1u64 << 30) as f64;
    let diff = (resident.total as f64 - estimate).abs();
    // catalog 估算的 9.467 GiB 是按 GiB 三位小数四舍五入的估值；精确值
    // 10,165,446,448 B = 9.4673098 GiB，差额 332,600 B（0.0033%），
    // 远小于 0.5%。若未来超出，须逐项列出对齐/refiner/复制口径原因。
    assert!(
        diff / estimate < 0.005,
        "与 9.467 GiB 估值差 {diff} B（{estimate:.0} B 的 {}%）超过 0.5%",
        diff / estimate * 100.0
    );
    assert!(diff < 1_000_000.0, "差额 {diff} B 超过 1 MB，需复核口径");
}

#[test]
fn catalog_matches_shard_plan_on_real_header() {
    // 用 catalog 表构造 37.46 GiB 稀疏文件（真实头长，数据区不落盘），
    // 走 Index → ModelSpec → ShardPlan 全链路，核对与 catalog_resident
    // 的独立计算一致。
    let base = dir("budget_real");
    let tensors = expand_catalog();
    assert_eq!(tensors.len(), 532);
    let (header, data_length) = emit_header(&tensors);
    let path = write_sparse(&base, "ref2va.safetensors", &header, data_length);
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (5376, 7168, 56, 128, 14336)
    );
    assert_eq!((spec.layers, spec.refiner_layers), (50, 2));
    assert_eq!(
        (spec.text_dim, spec.video_channels, spec.audio_channels),
        (5120, 24, 32)
    );
    assert_eq!(
        (spec.adaln_grid, spec.adaln_rank, spec.rope_frequencies),
        (1025, 8, 16)
    );
    assert!(spec.dtypes_known);
    assert!(spec.diagnostics.is_empty());
    assert!(spec.unclassified.is_empty());

    let plan = ShardPlan::build(&index, &spec).unwrap();
    assert_eq!(plan.per_rank_main_bytes, MAIN);
    assert_eq!(plan.per_rank_weight_bytes, TOTAL);
    assert_eq!(plan.per_rank_replicated_bytes, REPLICATED);
    assert_eq!(plan.per_rank_unclassified_bytes, 0);
    assert_eq!(plan.per_rank_quant_aux_bytes, 0);
    // 每卡大矩阵形状（TP4 规则）。
    assert_eq!(
        plan.get("weight.blocks.0.attn.qkv_proj.weight")
            .unwrap()
            .per_rank_shape,
        vec![5376, 5376]
    );
    assert_eq!(
        plan.get("weight.blocks.0.mlp.fc1.weight")
            .unwrap()
            .per_rank_shape,
        vec![7168, 5376]
    );
    assert_eq!(
        plan.get("weight.token_refiner.blocks.1.mlp.fc2.weight")
            .unwrap()
            .per_rank_shape,
        vec![5376, 3584]
    );
}

// ====================================================================
// 按用户显存预算选择块长（BlockBudget::choose）
//
// 固定值口径（T=1024、hidden=256、inner=512、ffn=2048、r=4）
//   hidden_b = 2·T·hidden        = 524,288
//   本地 QKV  = 2·T·3·inner/r    = 786,432
//   注意力硬门槛 = 2·QKV + hidden = 2,097,152
//   FFN 每 token = (4ffn+2ffn)/r = 3,072
//   注意力每查询 = 2·inner/r     = 256
//   tile 峰值单元 = 16×16×7×24×2 = 86,016
// ====================================================================

/// 手工预算：resident 1 GB + 两个非保留阶段（refiner/output）。
fn b04_budget() -> Budget {
    Budget {
        resident: 1_000_000_000,
        resident_main: 0,
        resident_replicated: 0,
        resident_unclassified: 0,
        phases: vec![("refiner", 3_000_000), ("output", 4_000_000)],
        comm: 0,
        library: 0,
        reserve: 0,
        peak: 0,
        unknown: vec![],
    }
}

/// 预算公式固定值（κ=0.10，固定项 1,193,000,000，余量恰够注意力门槛）。
#[test]
fn b04_choose_formula_pins() {
    let bb = BlockBudget::new(1024, 256, 512, 2048, 4, 16, 16);
    let resident = b04_budget();
    let user = 1_193_000_000 + 2_097_152; // fixed + 注意力硬门槛
    let (choices, bd) = bb
        .choose(
            user, &resident, 50_000_000, 10_000_000, 20_000_000, 5_000_000,
        )
        .unwrap();

    // 固定项：base 1,080,000,000 + 碎片 ⌈0.10·base⌉ 108,000,000 + 库 5M。
    assert_eq!(bd.resident, 1_000_000_000);
    assert_eq!(bd.reference_media, 50_000_000);
    assert_eq!(bd.comm, 10_000_000);
    assert_eq!(bd.load_peak, 20_000_000);
    assert_eq!(bd.fragmentation, 108_000_000);
    assert_eq!(bd.library_space, 5_000_000);
    assert_eq!(bd.fixed, 1_193_000_000);
    assert_eq!(bd.remainder, 2_097_152);

    // 块长：FFN ⌊(R−2·hidden_b)·r/(6·ffn)⌋ = ⌊1,048,576/3,072⌋ = 341；
    // 注意力查询 ⌊(R−hidden_b−QKV)·r/(2·inner)⌋ = 3,072 夹到 T=1024。
    assert_eq!(choices.ffn_chunk, 341);
    assert_eq!(choices.attn_query_chunk, 1024);
    assert_eq!(choices.tiles, 1);

    // 预估水位：FFN 峰 2,096,128、注意力峰 2,097,152、tile 86,016。
    assert_eq!(
        bd.estimated,
        vec![
            ("load", 20_000_000),
            ("attention", 2_097_152),
            ("ffn", 2_096_128),
            ("decode_video", 86_016),
            ("refiner", 3_000_000),
            ("output", 4_000_000),
        ]
    );
    assert_eq!(bd.estimated_peak, 20_000_000);
    assert!(
        bd.actual.is_none(),
        "实际水位待在目标机验证时填写，计划层为 None"
    );
    assert!(!bd.unknown.is_empty(), "库空间/实测项单列 unknown");
}

/// 边界固定值（注意力门槛差 1 字节、固定项差 1 字节都报错）。
#[test]
fn b04_choose_boundary_off_by_one() {
    let bb = BlockBudget::new(1024, 256, 512, 2048, 4, 16, 16);
    let resident = b04_budget();

    // 余量 = 2,097,151 < 注意力硬门槛 2,097,152 → 报错。
    let error = bb
        .choose(
            1_195_097_151,
            &resident,
            50_000_000,
            10_000_000,
            20_000_000,
            5_000_000,
        )
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Device, "预算不足报 Device（禁止降级）");
    assert!(
        error.detail().contains("2097152"),
        "报告需求 {} 字节",
        error.detail()
    );
    assert!(
        error.detail().contains("2097151"),
        "报告实际余量 {}",
        error.detail()
    );

    // fixed − 1 = 1,192,999,999 → 缺口 1 字节。
    let error = bb
        .choose(
            1_192_999_999,
            &resident,
            50_000_000,
            10_000_000,
            20_000_000,
            5_000_000,
        )
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Device);
    assert!(
        error.detail().contains("缺口 1 字节"),
        "缺口固定值：{}",
        error.detail()
    );
}

/// tile 峰值门槛（latent_h=400 → 25 tile，2,150,400 字节 > 余量）。
#[test]
fn b04_choose_tile_gate() {
    let mut bb = BlockBudget::new(1024, 256, 512, 2048, 4, 400, 16);
    bb.fragmentation_coeff = 0.0;
    let mut resident = b04_budget();
    resident.resident = 1_000_000;
    resident.phases.clear();
    // fixed = 1,000,000；余量 2,098,152 过注意力门槛（2,097,152），
    // 但 25 tile × 86,016 = 2,150,400 > 余量 → 报错。
    let error = bb.choose(3_098_152, &resident, 0, 0, 0, 0).unwrap_err();
    assert_eq!(error.kind(), Kind::Device);
    assert!(
        error.detail().contains("2150400"),
        "tile 峰值固定值：{}",
        error.detail()
    );
    assert!(
        error.detail().contains("25 tile"),
        "tile 数固定值：{}",
        error.detail()
    );
}

/// 参数校验负例（碎片系数越界/非有限、维度为 0）。
#[test]
fn b04_choose_param_validation() {
    let resident = b04_budget();
    for kappa in [-0.1_f64, 1.1, f64::NAN] {
        let mut bb = BlockBudget::new(1024, 256, 512, 2048, 4, 16, 16);
        bb.fragmentation_coeff = kappa;
        let error = bb.choose(4_000_000_000, &resident, 0, 0, 0, 0).unwrap_err();
        assert_eq!(error.kind(), Kind::Spec, "κ={kappa} 越界报 Spec");
    }
    for bad in [
        BlockBudget::new(0, 256, 512, 2048, 4, 16, 16),
        BlockBudget::new(1024, 0, 512, 2048, 4, 16, 16),
        BlockBudget::new(1024, 256, 0, 2048, 4, 16, 16),
        BlockBudget::new(1024, 256, 512, 0, 4, 16, 16),
        BlockBudget::new(1024, 256, 512, 2048, 0, 16, 16),
    ] {
        let error = bad
            .choose(4_000_000_000, &resident, 0, 0, 0, 0)
            .unwrap_err();
        assert_eq!(error.kind(), Kind::Spec, "零维度报 Spec：{error:?}");
    }
}

/// 碎片系数影响单调性（κ↑ → FFN 块长严格递减；查询块长恒为 T）。
#[test]
fn b04_fragmentation_monotonic() {
    let mut resident = b04_budget();
    resident.resident = 1_000_000;
    resident.phases.clear();
    let user = 3_777_152; // base 1,120,000 之上余 2,657,152
    let mut prev = usize::MAX;
    for kappa in [0.0_f64, 0.1, 0.3, 0.5] {
        let mut bb = BlockBudget::new(1024, 256, 512, 2048, 4, 16, 16);
        bb.fragmentation_coeff = kappa;
        let (choices, bd) = bb
            .choose(user, &resident, 100_000, 10_000, 10_000, 0)
            .unwrap();
        // 固定值：frag = κ·1,120,000 → R = 2,657,152 − frag；
        // ffn_chunk = ⌊(R−1,048,576)/3,072⌋ = 523/487/414/341。
        assert!(
            choices.ffn_chunk < prev,
            "κ={kappa} 块长应严格递减（{prev} → {}）",
            choices.ffn_chunk
        );
        assert_eq!(
            choices.attn_query_chunk, 1024,
            "κ={kappa} 查询块长夹到 T（门槛一过窗口即空）"
        );
        prev = choices.ffn_chunk;
        // 碎片与余量随 κ 单调。
        assert_eq!(bd.fragmentation, (kappa * 1_120_000.0).ceil() as usize);
    }
    assert_eq!(prev, 341, "κ=0.5 末值固定值");
}
