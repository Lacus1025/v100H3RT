//! arena 规划、FFN 分块、注意力分块、H2D 双缓冲计划与计划/预算对账测试。
//!
//! 全部主机侧真实计算：区间不重叠与复用峰值、分块覆盖与通信
//! 次数、分块 == 不分块（f64 稠密参考逐位）、双槽生命周期
//! 事件序、层间流水重叠对，以及与 budget.rs 的 attention/ffn 阶段对账。

use std::ops::Range;

use v100h3rt::arena::{
    ArenaPlan, AttnChunkPlan, FfnChunkPlan, H2dPipelinePlan, InterLayerPipeline, LayerAlignment,
    PipelineOverlapPlan, TempSpec, chunked_layer_plan, dense_sdpa_reference, standard_layer_plan,
};
use v100h3rt::error::Kind;
use v100h3rt::weights::budget::Budget;

/// 真实规格（TP4 规则）：T=32768、hidden=5376、inner=7168、ffn=14336、4 卡。
const T: usize = 32_768;
const HIDDEN: usize = 5_376;
const INNER: usize = 7_168;
const FFN: usize = 14_336;
const RANKS: usize = 4;

/// 本地 QKV 固定值：$2 \cdot T \cdot 3\,\text{inner}/4$。
const QKV_BYTES: usize = 2 * T * 3 * INNER / RANKS; // = 352,321,536
/// 本地 fc1 固定值：$2 \cdot T \cdot 2\,\text{ffn}/4$。
const FC1_BYTES: usize = 2 * T * 2 * FFN / RANKS; // = 469,762,048
/// 每卡 hidden 字节：$2 \cdot T \cdot \text{hidden}$。
const HIDDEN_BYTES: usize = 2 * T * HIDDEN; // = 352,321,536

fn standard_plan() -> ArenaPlan {
    standard_layer_plan(T, HIDDEN, INNER, FFN, RANKS).unwrap()
}

/// TempSpec 的 16B 对齐与事件顺序校验。
#[test]
fn temp_spec_validates_alignment_and_order() {
    assert_eq!(
        TempSpec::new("zero", 0, 0, 1).unwrap_err().kind(),
        Kind::Shape
    );
    assert_eq!(
        TempSpec::new("odd", 17, 0, 1).unwrap_err().kind(),
        Kind::Shape
    );
    assert_eq!(
        TempSpec::new("late", 32, 3, 2).unwrap_err().kind(),
        Kind::Spec,
        "写事件晚于最后读必须报 Spec"
    );
    let ok = TempSpec::new("ok", 32, 2, 2).unwrap();
    assert_eq!((ok.bytes, ok.write_event, ok.last_read_event), (32, 2, 2));
}

/// 槽位共享判定——同事件先读后写安全，真正异步交叠不安全。
#[test]
fn shares_slot_with_read_before_write_rule() {
    // A 在事件 2 完成最后读，B 在事件 2 开始写：同计算流先读后写，安全。
    let a = TempSpec::new("a", 64, 0, 2).unwrap();
    let b = TempSpec::new("b", 64, 2, 5).unwrap();
    assert!(a.shares_slot_with(&b), "读(≤2) 先于写(2) 应可同槽");
    assert!(b.shares_slot_with(&a));

    // A[2,5] 与 B[3,4]：双向“对方读晚于自己写”，异步交叠，禁止同槽。
    let c = TempSpec::new("c", 64, 2, 5).unwrap();
    let d = TempSpec::new("d", 64, 3, 4).unwrap();
    assert!(!c.shares_slot_with(&d), "异步交叠禁止同槽");
    assert!(!d.shares_slot_with(&c));
}

/// 给定阶段序列的最优打包——复用次数最大化。
///
/// 构造平移序列 $t_i = [i,\ i+\text{span}-1]$：事件 $e$ 上恰有 `span`
/// 张量存活（活跃峰值 = span）；由于“同事件先读后写”安全，$t_i$ 与
/// $t_{i+\text{span}-1}$（端点相接）可共享槽，最大严格交叠团为
/// `span − 1` 个——最优打包恰为 `span − 1` 个槽。取
/// `count = (span − 1) × m` 时每槽占用者恰为 `m`（周期 `span − 1`）。
#[test]
fn uniform_sequence_slots_equal_active_peak() {
    for (span, count) in [(2usize, 8usize), (3, 6usize), (4, 9usize), (5, 8usize)] {
        let events: Vec<_> = (0..count + span)
            .map(|_| v100h3rt::arena::Event::new("phase"))
            .collect();
        let temps: Vec<_> = (0..count)
            .map(|i| TempSpec::new(format!("t{i}"), 1024, i, i + span - 1).unwrap())
            .collect();
        let plan = ArenaPlan::build(events, temps.clone()).unwrap();
        assert_eq!(plan.max_live, span, "活跃峰值应等于序列宽度");
        assert_eq!(
            plan.slots.len(),
            span - 1,
            "槽数应等于最大严格交叠团（端点相接可共享，复用最大化）"
        );
        for slot in &plan.slots {
            assert_eq!(slot.occupants.len(), count / (span - 1), "每槽占用者数相等");
            // 同槽相邻占用者的生命区间不得交叠。
            for pair in slot.occupants.windows(2) {
                assert!(
                    temps[pair[0]].shares_slot_with(&temps[pair[1]]),
                    "槽内占用者必须可共享"
                );
            }
        }
        assert_eq!(plan.total_slot_bytes, (span - 1) * 1024);
        assert_eq!(
            plan.peak_bytes,
            span * 1024,
            "峰值字节 = 峰值存活字节和（含端点相接）"
        );
        plan.verify().unwrap();
    }

    // 对照：真实规格不分块一层，活跃峰值 4 且槽数 4（第 4 槽由 fc1
    // 容量驱动，见 standard_layer_plan_pins_slots_and_peaks）——“槽数
    // = 活跃峰值”在标准层序列上成立。
    let real = standard_plan();
    assert_eq!(real.max_live, real.slots.len(), "标准层槽数 == 活跃峰值");
}

/// 负例：hint 强制两张异步交叠张量同槽必须报 Spec（带两名字）。
#[test]
fn hint_forced_async_overlap_rejected() {
    let events: Vec<_> = (0..6)
        .map(|_| v100h3rt::arena::Event::new("phase"))
        .collect();
    let temps = vec![
        TempSpec::new("alpha", 256, 2, 5).unwrap(),
        TempSpec::new("beta", 256, 3, 4).unwrap(),
    ];
    let error = ArenaPlan::build_with_hints(events, temps, &[(0, 1)]).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    let detail = error.detail();
    assert!(detail.contains("alpha"), "错误应带张量名: {detail}");
    assert!(detail.contains("beta"), "错误应带张量名: {detail}");
}

/// 真实规格不分块一层的槽位与峰值固定值。
#[test]
fn standard_layer_plan_pins_slots_and_peaks() {
    let plan = standard_plan();
    assert_eq!(plan.events.len(), 8);
    assert_eq!(plan.temps.len(), 9);

    // 固定值：本地 QKV 与本地 fc1 字节。
    let qkv = plan.temps.iter().find(|t| t.name == "qkv").unwrap();
    let fc1 = plan.temps.iter().find(|t| t.name == "fc1").unwrap();
    assert_eq!(qkv.bytes, QKV_BYTES, "本地 QKV 固定值");
    assert_eq!(fc1.bytes, FC1_BYTES, "本地 fc1 固定值");
    assert_eq!(QKV_BYTES, 352_321_536);
    assert_eq!(FC1_BYTES, 469_762_048);
    assert_eq!(HIDDEN_BYTES, 352_321_536);

    // 4 槽最优打包：s0 装 QKV/Q/注意力 delta/swiglu
    // FFN delta（容量 352,321,536）；s1 装 K + 注意力输出（117,440,512
    // 精确适配优先）；s2 装 V；s3 装 fc1（469,762,048，任何既有槽都装
    // 不下）。
    assert_eq!(plan.slots.len(), 4, "最优槽数");
    assert_eq!(plan.total_slot_bytes, 1_056_964_608, "一次性大块分配字节");
    assert_eq!(plan.peak_bytes, 1_056_964_608, "峰值临时字节（事件 6）");
    assert_eq!(plan.max_live, 4, "活跃峰值（事件 1：QKV+Q+K+V）");
    plan.verify().unwrap();

    // 逐槽占用者固定值（按张量名集合比较，不依赖槽内顺序）。
    let names = |slot: usize| {
        let mut names: Vec<&str> = plan.slots[slot]
            .occupants
            .iter()
            .map(|&i| plan.temps[i].name.as_str())
            .collect();
        names.sort_unstable();
        names
    };
    assert_eq!(
        names(0),
        ["attn_delta", "ffn_delta", "q", "qkv", "swiglu_out"]
    );
    assert_eq!(names(1), ["attn_out", "k"]);
    assert_eq!(names(2), ["v"]);
    assert_eq!(names(3), ["fc1"]);
    assert_eq!(plan.slots[0].capacity, 352_321_536);
    assert_eq!(plan.slots[1].capacity, 117_440_512);
    assert_eq!(plan.slots[2].capacity, 117_440_512);
    assert_eq!(plan.slots[3].capacity, FC1_BYTES);

    // 时间线抽查：事件 1 存活 QKV+Q+K+V；事件 6 存活 fc1+swiglu+ffn_delta。
    let live1: Vec<(usize, &str, usize)> = plan.slot_timeline(1);
    assert_eq!(live1.len(), 4);
    assert_eq!(plan.live_bytes_at(1), 2 * QKV_BYTES);
    let live6 = plan.slot_timeline(6);
    assert_eq!(live6.len(), 3);
    assert_eq!(plan.live_bytes_at(6), plan.peak_bytes);
}

/// 篡改计划后 verify 必须失败（执行器接入前最后一道检查）。
#[test]
fn plan_verify_detects_tampering() {
    let mut plan = standard_plan();
    // 篡改 1：峰值字段与重算不符。
    plan.max_live = 99;
    assert_eq!(plan.verify().unwrap_err().kind(), Kind::Spec);
    plan.max_live = 4;

    // 篡改 2：槽内塞入异步交叠的占用者（qkv[0,1] 与 fc1[5,6] 本身可
    // 共享，改为把 fc1 与 q 塞进同槽并让 q 的生命区间覆盖 fc1 写入——
    // 直接构造：槽 3 容量调小触发“容量小于占用者”）。
    let mut plan2 = standard_plan();
    plan2.slots[3].capacity = 16;
    assert_eq!(plan2.verify().unwrap_err().kind(), Kind::Spec);

    // 篡改 3：构造真正交叠的占用者对（attn_delta[3,4] 与 fc1[5,6] 可
    // 共享）。先验证非交叠对可同槽通过 verify。
    let events: Vec<_> = (0..6).map(|_| v100h3rt::arena::Event::new("p")).collect();
    let temps = vec![
        TempSpec::new("x", 64, 1, 4).unwrap(),
        TempSpec::new("y", 64, 5, 5).unwrap(), // x.lr=4 ≤ y.write=5，非交叠
    ];
    let plan3 = ArenaPlan::build(events, temps).unwrap();
    assert_eq!(plan3.slots.len(), 1, "非交叠对自动同槽");
    assert!(plan3.verify().is_ok(), "非交叠对同槽应通过 verify");
    let events4 = (0..6).map(|_| v100h3rt::arena::Event::new("p")).collect();
    let temps4 = vec![
        TempSpec::new("x", 64, 1, 4).unwrap(),
        TempSpec::new("y", 64, 2, 5).unwrap(), // x.lr=4 > y.write=2 且 y.lr=5 > x.write=1
    ];
    let mut plan4 = ArenaPlan::build(events4, temps4).unwrap();
    assert_eq!(plan4.slots.len(), 2, "异步交叠不得自动同槽");
    plan4.slots[0].occupants = vec![0, 1];
    assert_eq!(
        plan4.verify().unwrap_err().kind(),
        Kind::Spec,
        "强制交叠同槽必须被 verify 拒绝"
    );
}

/// FFN 分块计划——覆盖性、尾块、通信次数恒 1。
#[test]
fn ffn_chunk_plan_partitions_with_tail() {
    let full = FfnChunkPlan::new(32_768, 16_384).unwrap();
    assert_eq!(full.ranges, vec![0..16_384, 16_384..32_768]);
    assert!(full.is_partition());
    assert_eq!(full.len(), 2);
    assert!(!full.is_empty());

    let tail = FfnChunkPlan::new(100, 30).unwrap();
    assert_eq!(
        tail.ranges,
        vec![
            Range { start: 0, end: 30 },
            Range { start: 30, end: 60 },
            Range { start: 60, end: 90 },
            Range {
                start: 90,
                end: 100
            }
        ],
        "尾块取余（32 token）"
    );
    assert!(tail.is_partition());

    // 规则固定值：分块只切计算不切通信——每个块写完整局部输出后整段只做
    // 一次归约（通信次数 = 1/层，与整段归约相同）。
    for (tokens, chunk) in [(32_768, 16_384), (100, 30), (1, 1), (8, 7)] {
        let plan = FfnChunkPlan::new(tokens, chunk).unwrap();
        assert_eq!(plan.comm_count, 1, "通信次数必须恒为 1（{tokens}/{chunk}）");
        assert!(plan.is_partition());
    }
    assert_eq!(FfnChunkPlan::new(0, 8).unwrap_err().kind(), Kind::Spec);
    assert_eq!(FfnChunkPlan::new(8, 0).unwrap_err().kind(), Kind::Spec);
}

/// × 对接：FFN 分块的块缓冲复用同一槽，整段 delta 从首块活到
/// 整段归约。固定值：4 槽、总槽字节 822,083,584、峰值 704,643,072。
#[test]
fn chunked_layer_plan_reuses_slots_and_pins() {
    let plan = chunked_layer_plan(T, HIDDEN, INNER, FFN, RANKS, 16_384).unwrap();
    assert_eq!(plan.events.len(), 10, "5 固定 + 2×2 块 + 1 整段归约");
    assert_eq!(plan.events[9].label, "comm_ffn", "唯一归约在末事件");

    assert_eq!(plan.slots.len(), 4, "分块后槽数不变（块缓冲复用）");
    assert_eq!(plan.total_slot_bytes, 822_083_584, "槽容量和固定值");
    assert_eq!(plan.peak_bytes, 704_643_072, "峰值临时字节（事件 1 与 6）");
    assert_eq!(plan.max_live, 4);
    plan.verify().unwrap();

    // 事件 6（首块 swiglu+fc2）：fc1_c0 + swiglu_c0 + ffn_delta 同时存活。
    assert_eq!(
        plan.live_bytes_at(6),
        234_881_024 + 117_440_512 + HIDDEN_BYTES
    );
    // 事件 7（次块 fc1）：次块 fc1 与整段 delta 共存（次块 fc1 与首块
    // swiglu 已释放 → 可复用，但容量装不下 469,762,048 的整段 fc1，
    // 分块后无需）。
    assert_eq!(plan.live_bytes_at(7), 234_881_024 + HIDDEN_BYTES);

    // 块张量固定值：块 16,384 token → fc1 块 2·16384·2·14336/4。
    let fc1_c0 = plan.temps.iter().find(|t| t.name == "fc1_c0").unwrap();
    assert_eq!(fc1_c0.bytes, 234_881_024);
    let delta = plan.temps.iter().find(|t| t.name == "ffn_delta").unwrap();
    assert_eq!(
        (delta.write_event, delta.last_read_event),
        (6, 9),
        "整段 delta 首块写入 → 整段归约"
    );
    assert_eq!(delta.bytes, HIDDEN_BYTES);
}

/// 注意力按查询行分块计划——覆盖性与全长 K/V 标记。
#[test]
fn attn_chunk_plan_partitions() {
    let plan = AttnChunkPlan::new(8, 3).unwrap();
    assert_eq!(plan.ranges, vec![0..3, 3..6, 6..8], "含尾块");
    assert!(plan.full_kv, "每块必须用全长 K/V 与全局 softmax 范围");
    assert_eq!(plan.len(), 3);

    let single = AttnChunkPlan::new(5, 5).unwrap();
    assert_eq!(single.ranges, vec![0..5]);
    assert_eq!(AttnChunkPlan::new(0, 3).unwrap_err().kind(), Kind::Spec);
    assert_eq!(AttnChunkPlan::new(3, 0).unwrap_err().kind(), Kind::Spec);
}

/// 确定性值源（LCG）：f64，范围约 ±4。
fn lcg(index: usize) -> f64 {
    let x = (index as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((x >> 11) % 4000) as f64 / 1000.0 - 2.0
}

/// 分块 SDPA == 不分块 SDPA
/// 顺序不变，块只改变行的处理顺序）。
#[test]
fn chunked_sdpa_equals_dense_reference() {
    // T=8、2 头 × 4 维、两段 [0,5)/[5,8)：段内全局 softmax、段间不可见。
    let (tokens, heads, head_dim) = (8usize, 2usize, 4usize);
    let cu = vec![0usize, 5, 8];
    let flat = tokens * heads * head_dim;
    let q: Vec<f64> = (0..flat).map(lcg).collect();
    let k: Vec<f64> = (0..flat).map(|i| lcg(i + 7_919)).collect();
    let v: Vec<f64> = (0..flat).map(|i| lcg(i + 10_472_3)).collect();

    let dense = dense_sdpa_reference(&q, &k, &v, &cu, head_dim).unwrap();
    for chunk in [2usize, 3, 8] {
        let plan = AttnChunkPlan::new(tokens, chunk).unwrap();
        let got =
            v100h3rt::arena::chunked_sdpa_reference(&q, &k, &v, &cu, head_dim, &plan).unwrap();
        assert_eq!(got, dense, "chunk={chunk} 分块结果必须逐位等于不分块");
    }
}

/// 负例：局部窗口（只看块邻域）与全长 K/V 语义不同——证明本计划
/// 不是 E 组局部窗口路径。
#[test]
fn local_window_differs_from_full_kv() {
    let (tokens, heads, head_dim) = (8usize, 2usize, 4usize);
    let cu = vec![0usize, 8];
    let flat = tokens * heads * head_dim;
    let q: Vec<f64> = (0..flat).map(lcg).collect();
    let k: Vec<f64> = (0..flat).map(|i| lcg(i + 7_919)).collect();
    let v: Vec<f64> = (0..flat).map(|i| lcg(i + 10_472_3)).collect();

    let dense = dense_sdpa_reference(&q, &k, &v, &cu, head_dim).unwrap();

    // 测试内独立实现：查询行 t 只看块 [3,6) 内的键（局部窗口，错误语义）。
    let block = 3..6usize;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut differs = false;
    for t in 0..tokens {
        for h in 0..heads {
            let q_row = &q[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
            let scores: Vec<f64> = block
                .clone()
                .map(|s| {
                    let k_row = &k[(s * heads + h) * head_dim..(s * heads + h + 1) * head_dim];
                    let mut dot = 0.0;
                    for dd in 0..head_dim {
                        dot += q_row[dd] * k_row[dd];
                    }
                    dot * scale
                })
                .collect();
            let sum: f64 = scores.iter().map(|s| s.exp()).sum();
            let windowed: Vec<f64> = (0..head_dim)
                .map(|d| {
                    let mut acc = 0.0;
                    for (i, s) in block.clone().enumerate() {
                        acc += (scores[i].exp() / sum) * v[(s * heads + h) * head_dim + d];
                    }
                    acc
                })
                .collect();
            let o_row = &dense[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
            if o_row
                .iter()
                .zip(&windowed)
                .any(|(a, b)| (a - b).abs() > 1e-9)
            {
                differs = true;
                break;
            }
        }
    }
    assert!(differs, "局部窗口结果必须与全长 K/V 全局 softmax 不同");
}

/// SDPA 输入校验负例。
#[test]
fn sdpa_input_validation() {
    let cu = vec![0usize, 8];
    const FLAT: usize = 8 * 2 * 4;
    let q: Vec<f64> = (0..FLAT).map(lcg).collect();
    let k = q.clone();
    assert_eq!(
        dense_sdpa_reference(&q, &k, &[0.0; FLAT - 1], &cu, 4)
            .unwrap_err()
            .kind(),
        Kind::Shape
    );
    assert_eq!(
        dense_sdpa_reference(&q, &k, &q, &cu, 0).unwrap_err().kind(),
        Kind::Shape
    );
    assert_eq!(
        dense_sdpa_reference(&q, &k, &q, &[], 4).unwrap_err().kind(),
        Kind::Shape
    );
    let bad_cu = vec![1usize, 8];
    assert_eq!(
        dense_sdpa_reference(&q, &k, &q, &bad_cu, 4)
            .unwrap_err()
            .kind(),
        Kind::Shape
    );

    // 分块计划 tokens 与 cu 总长不符。
    let plan = AttnChunkPlan::new(7, 3).unwrap();
    assert_eq!(
        v100h3rt::arena::chunked_sdpa_reference(&q, &k, &q, &cu, 4, &plan)
            .unwrap_err()
            .kind(),
        Kind::Shape
    );
}

/// H2D 双缓冲计划——事件序、槽位 i mod 2、confirm(i−2) < decode(i)。
#[test]
fn h2d_pipeline_event_order_and_slot_reuse() {
    let tensors = [
        ("t0", 4096usize),
        ("t1", 2048),
        ("t2", 4096),
        ("t3", 2048),
        ("t4", 320),
    ];
    let plan = H2dPipelinePlan::build(&tensors, 4096).unwrap();
    assert_eq!(plan.slot_capacity, 4096);
    assert_eq!(plan.tensors.len(), 5);
    for (i, tensor) in plan.tensors.iter().enumerate() {
        assert_eq!(tensor.slot, i % 2, "双槽轮转");
        assert_eq!(tensor.decode_event, 3 * i);
        assert_eq!(tensor.h2d_event, 3 * i + 1);
        assert_eq!(tensor.confirm_event, 3 * i + 2);
        assert!(tensor.decode_event < tensor.h2d_event && tensor.h2d_event < tensor.confirm_event);
    }
    // 槽复用纪律：槽 0 上 confirm(t0)=2 < decode(t2)=6、confirm(t2)=8 < decode(t4)=12。
    for i in 2..plan.tensors.len() {
        let (prev, cur) = (&plan.tensors[i - 2], &plan.tensors[i]);
        assert_eq!(prev.slot, cur.slot);
        assert!(
            prev.confirm_event < cur.decode_event,
            "槽位在 {} 的 confirm({}) 完成前不得被 {} 复用",
            prev.key,
            prev.confirm_event,
            cur.key
        );
    }
    plan.verify().unwrap();
}

/// H2D 计划构造负例（错误带键与本次申请量/槽容量）。
#[test]
fn h2d_pipeline_validation_errors() {
    let empty: &[(&str, usize)] = &[];
    assert_eq!(
        H2dPipelinePlan::build(empty, 4096).unwrap_err().kind(),
        Kind::Spec
    );

    let bad_zero = H2dPipelinePlan::build(&[("zero", 0usize)], 4096).unwrap_err();
    assert_eq!(bad_zero.kind(), Kind::Shape);
    assert!(bad_zero.detail().contains("zero"));

    let bad_align = H2dPipelinePlan::build(&[("odd", 17usize)], 4096).unwrap_err();
    assert_eq!(bad_align.kind(), Kind::Shape);

    let bad_cap = H2dPipelinePlan::build(&[("big", 8192usize)], 4096).unwrap_err();
    assert_eq!(bad_cap.kind(), Kind::Shape);
    let detail = bad_cap.detail();
    assert!(detail.contains("big"), "{detail}");
    assert!(detail.contains("8192"), "错误应带本次申请量: {detail}");
    assert!(detail.contains("4096"), "错误应带槽容量: {detail}");
}

/// 篡改事件序后 verify 必须失败。
#[test]
fn h2d_pipeline_tamper_verify() {
    let mut plan =
        H2dPipelinePlan::build(&[("a", 256usize), ("b", 256), ("c", 256)], 4096).unwrap();
    // 篡改：tensor 2 的 decode 提前到 confirm(0) 之前（槽复用违例）。
    plan.tensors[2].decode_event = 0;
    assert_eq!(plan.verify().unwrap_err().kind(), Kind::Spec);

    // 篡改：同张量 h2d 早于 decode。
    let mut plan2 = H2dPipelinePlan::build(&[("a", 256usize)], 4096).unwrap();
    plan2.tensors[0].h2d_event = 0;
    assert_eq!(plan2.verify().unwrap_err().kind(), Kind::Spec);
}

/// 三阶段重叠计划——重叠对必须跨流，阶段表顺序固定值。
#[test]
fn pipeline_overlap_plan_pins() {
    let pipeline =
        H2dPipelinePlan::build(&[("a", 256usize), ("b", 256), ("c", 256), ("d", 256)], 4096)
            .unwrap();
    let overlap = PipelineOverlapPlan::build(&pipeline);
    assert_eq!(overlap.events.len(), 12);
    for (i, (stream, tensor, phase)) in overlap.events.iter().enumerate() {
        let expected = match i % 3 {
            0 => ("cpu", "unpack"),
            1 => ("copy", "h2d"),
            _ => ("compute", "gpu_use"),
        };
        assert_eq!((*stream, *phase), expected, "事件 {i} 阶段表");
        assert_eq!(*tensor, i / 3);
    }
    // 重叠对：unpack(i+1) ∥ h2d(i)、unpack(i+2) ∥ gpu_use(i)。
    assert_eq!(
        overlap.overlaps,
        vec![(3, 1), (6, 2), (6, 4), (9, 5), (9, 7)],
        "重叠对固定值（4 张量）"
    );
    for &(a, b) in &overlap.overlaps {
        assert_ne!(overlap.events[a].0, overlap.events[b].0, "重叠对必须跨流");
    }
    overlap.verify().unwrap();

    // 负例：同流重叠对。
    let mut bad = overlap.clone();
    bad.overlaps = vec![(0, 3)]; // cpu ∥ cpu
    assert_eq!(bad.verify().unwrap_err().kind(), Kind::Spec);
}

/// （可选逐层预取）：当前层 comm 与下一层非隐藏依赖计算重叠；
/// N_qkv 必须等待 L_comm。
#[test]
fn inter_layer_pipeline_overlap_pins() {
    let plan = InterLayerPipeline::build();
    assert_eq!(plan.events.len(), 4);
    assert_eq!(plan.events[0].label, "L_swiglu_fc2");
    assert_eq!(plan.events[1].label, "L_comm_ffn");
    assert_eq!(plan.events[1].stream, "comm");
    assert_eq!(plan.events[2].label, "N_adaln_prep");
    assert_eq!(plan.events[3].label, "N_qkv");
    assert_eq!(
        plan.events[3].waits,
        vec![1usize],
        "N_qkv 读当前层归约后的 hidden"
    );

    // 可重叠对只有 (L_comm, N_adaln_prep)：comm 流 × compute 流、互不等待。
    assert_eq!(plan.overlap_pairs(), vec![(1, 2)]);
    plan.verify().unwrap();

    // 负例：去掉 N_qkv 的等待 → verify 拒绝（隐藏依赖不可提前）。
    let mut bad = plan.clone();
    bad.events[3].waits.clear();
    assert_eq!(bad.verify().unwrap_err().kind(), Kind::Spec);
}

/// 手工构造预算（字段全 pub）：对账用的 attention/ffn 阶段取
/// 固定值。$B_{\text{attention}} = \text{hidden} + 2\,\text{QKV}_{\text{local}}
/// + \text{attn\_out}$、$B_{\text{ffn}} = \text{hidden} + \text{fc1}_{\text{local}}$。
fn m12_budget() -> Budget {
    let attention = HIDDEN_BYTES + 2 * QKV_BYTES + 2 * T * INNER / RANKS; // = 1,174,405,120
    let ffn = HIDDEN_BYTES + FC1_BYTES; // = 822,083,584
    assert_eq!(attention, 1_174_405_120, "固定值不得动");
    assert_eq!(ffn, 822_083_584, "固定值不得动");
    Budget {
        resident: 0,
        resident_main: 0,
        resident_replicated: 0,
        resident_unclassified: 0,
        phases: vec![
            ("load", 0),
            ("refiner", 0),
            ("attention", attention),
            ("ffn", ffn),
            ("output", 0),
        ],
        comm: 0,
        library: 0,
        reserve: 0,
        peak: 0,
        unknown: vec![],
    }
}

/// 不分块计划的槽位时间线与预算对账固定值。
#[test]
fn m12_reconcile_unchunked() {
    let plan = standard_plan();
    let alignment = LayerAlignment::from_plan(plan, T, HIDDEN);
    assert_eq!(alignment.hidden_bytes, HIDDEN_BYTES);
    assert_eq!(alignment.timeline.len(), 8, "每事件一行时间线");
    for (e, label, live, bytes) in &alignment.timeline {
        assert_eq!(*bytes, live.iter().map(|(_, b)| b).sum::<usize>());
        assert_eq!(*label, standard_plan().events[*e].label);
        assert_eq!(
            *bytes,
            standard_plan().live_bytes_at(*e),
            "行字节和 == 存活字节"
        );
    }
    assert_eq!(alignment.peak_temp_bytes, 1_056_964_608);
    assert_eq!(alignment.peak_with_hidden, 1_409_286_144, "峰值 + hidden");

    let rec = v100h3rt::arena::reconcile(&m12_budget(), &alignment).unwrap();
    assert_eq!(rec.budget_attention, 1_174_405_120);
    assert_eq!(rec.budget_ffn, 822_083_584);
    // attention：预算上界 = hidden + 2·QKV + 输出；计划峰值（含 hidden）
    // = 该上界减一份注意力输出（QKV 与输出从不同时存活）→ 差额恒为
    // 2·T·inner/4 = 117,440,512。
    assert_eq!(rec.plan_attention_peak, 1_056_964_608);
    assert_eq!(rec.attention_gap, 117_440_512);
    // ffn：计划峰值（含 hidden）另含 swiglu + delta → 超出预算阶段
    // 587,202,560（= 234,881,024 + 352,321,536）。
    assert_eq!(rec.plan_ffn_peak, 1_409_286_144);
    assert_eq!(rec.ffn_over, 587_202_560);
    assert_eq!(rec.ffn_chunk_saving, 0, "不分块无节省");
}

/// FFN 分块的复用与节省固定值（与 budget ffn 阶段对账）。
#[test]
fn m12_reconcile_chunked_saving() {
    let plan = chunked_layer_plan(T, HIDDEN, INNER, FFN, RANKS, 16_384).unwrap();
    let alignment = LayerAlignment::from_plan(plan, T, HIDDEN);
    assert_eq!(alignment.timeline.len(), 10);
    assert_eq!(alignment.peak_temp_bytes, 704_643_072);
    assert_eq!(alignment.peak_with_hidden, 1_056_964_608);

    let rec = v100h3rt::arena::reconcile(&m12_budget(), &alignment).unwrap();
    assert_eq!(rec.attention_gap, 117_440_512, "attention 差额与分块无关");
    // ffn 计划峰值（含 hidden）= 704,643,072 + hidden；超出预算阶段
    // 234,881,024（= swiglu 块，delta 已含在 2·hidden 口径内）。
    assert_eq!(rec.plan_ffn_peak, 1_056_964_608);
    assert_eq!(rec.ffn_over, 234_881_024);
    // 分块节省 = 整段 fc1 − 最大块 = 469,762,048 − 234,881,024。
    assert_eq!(rec.ffn_chunk_saving, 234_881_024);
}

/// 负例：预算阶段与计划公式不符必须报错。
#[test]
fn m12_reconcile_rejects_inconsistent_budget() {
    let alignment = LayerAlignment::from_plan(standard_plan(), T, HIDDEN);
    // 预算 ffn 阶段少 16 字节 → 不分块 fc1 与 预算 ffn − hidden 不符。
    let mut budget = m12_budget();
    let ffn_slot = budget.phases.iter().position(|(n, _)| *n == "ffn").unwrap();
    budget.phases[ffn_slot].1 -= 16;
    assert_eq!(
        v100h3rt::arena::reconcile(&budget, &alignment)
            .unwrap_err()
            .kind(),
        Kind::Spec
    );

    // 预算缺 attention 阶段。
    let mut budget2 = m12_budget();
    budget2.phases.retain(|(n, _)| *n != "attention");
    assert_eq!(
        v100h3rt::arena::reconcile(&budget2, &alignment)
            .unwrap_err()
            .kind(),
        Kind::Spec
    );
}
