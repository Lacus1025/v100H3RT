//! 能力报告集成测试。
//!
//! 默认构建运行：`cargo test --test capability`。
//! 覆盖：60 项恰好各出现一次且分组正确；sm70 门控条目 compiled=false；
//! 稠密基线被选用；禁用项 disabled_reason 非空；render 确定性（同配置
//! 两次 collect 渲染逐位相同）；配置驱动的选择切换（注意力/通信/归约/
//! latent/稀疏/采样与缓存策略/）；缺省配置不 panic。

use v100h3rt::cache::dual_gemm::MountChoice;
use v100h3rt::capability::{CapabilityConfig, CapabilityReport, SM70_OFF};
use v100h3rt::dit::tp4::{LatentMode, PipelinePlan, ReductionMode};
use v100h3rt::ops::attention::AttentionBackend;
use v100h3rt::ops::sparse::mass::MassConfig;
use v100h3rt::ops::sparse::merge::MergeConfig;
use v100h3rt::ops::sparse::reuse::ReuseConfig;
use v100h3rt::ops::sparse::{SparseMethod, SparsePolicy};
use v100h3rt::runtime::comm::CommBackend;
use v100h3rt::sampler::block_group::BlockGroupConfig;
use v100h3rt::sampler::cfg::{CfgBatchPlan, CfgMode};

/// 60 项能力清单。
const ALL_IDS: [&str; 60] = [
    "A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09", "A10", "B01", "B02", "B03",
    "B04", "B05", "B06", "B07", "B08", "B09", "B10", "C01", "C02", "C03", "C04", "C05", "C06",
    "C07", "C08", "C09", "C10", "D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09",
    "D10", "E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "E10", "F01", "F02",
    "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10",
];

/// sm70 门控条目（设备执行路径位于 cfg(feature = "sm70")；默认构建必须
/// compiled=false 且原因 “sm70 feature 未启用”）。
const SM70_GATED: [&str; 16] = [
    "A01", "A02", "A03", "A04", "A07", "A08", "B02", "B06", "C01", "C02", "C03", "C04", "C05",
    "C07", "C08", "C09",
];

/// 执行计划默认配置下被选用的条目（稠密基线 + 基线路径 + 各默认选择）。
const SELECTED_BY_DEFAULT: [&str; 15] = [
    "A01", "A04", "A06", "A07", "A08", "A09", "B01", "B02", "B04", "B05", "B06", "C01", "C09",
    "D02", "D06",
];

#[test]
fn all_60_items_exactly_once_and_grouped() {
    let report = CapabilityReport::collect_default();
    let items = report.items();
    assert_eq!(items.len(), 60, "必须恰好枚举 60 项（A01–F10）");
    for (expected, item) in ALL_IDS.iter().zip(items.iter()) {
        assert_eq!(item.id, *expected, "条目顺序必须按分组顺序");
        assert!(!item.name.is_empty(), "{expected}: 名称不得为空");
        assert!(!item.dependency.is_empty(), "{expected}: 依赖说明不得为空");
    }
    let mut ids: Vec<&str> = items.iter().map(|item| item.id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 60, "每项恰好出现一次");
    for id in ALL_IDS {
        assert!(report.item(id).is_some(), "{id} 必须可按编号取到");
    }
    assert!(report.item("Z01").is_none(), "清单外编号必须取不到");
}

#[test]
fn sm70_gated_items_uncompiled_in_default_build() {
    let report = CapabilityReport::collect_default();
    for &id in SM70_GATED.iter() {
        let item = report.item(id).unwrap();
        assert!(
            !item.compiled,
            "{id}: sm70 门控条目在默认构建必须 compiled=false"
        );
        assert_eq!(
            item.disabled_reason,
            Some(SM70_OFF),
            "{id}: 未编译原因必须为 “sm70 feature 未启用”"
        );
    }
    // 其余主机侧条目在默认构建必须已编译。
    for item in report.items() {
        if !SM70_GATED.contains(&item.id) {
            assert!(item.compiled, "{}: 主机侧条目在默认构建必须已编译", item.id);
        }
    }
    // 主机侧实现（pipeline::window）在默认构建可用，默认关闭。
    let f10 = report.item("F10").unwrap();
    assert!(f10.compiled);
    assert!(f10.selected.is_none());
    assert!(f10.disabled_reason.unwrap().contains("默认关闭"));
}

#[test]
fn dense_baseline_and_baseline_paths_selected() {
    let report = CapabilityReport::collect_default();
    // 稠密基线必须被当前执行计划选用。
    let a01 = report.item("A01").unwrap();
    assert!(a01.selected.is_some(), "A01 稠密基线必须被选用");
    assert!(a01.selected.unwrap().contains("Dense"));
    // 默认选用集合精确固定住（随配置项反映真实执行计划默认）。
    for item in report.items() {
        let expected = SELECTED_BY_DEFAULT.contains(&item.id);
        assert_eq!(
            item.selected.is_some(),
            expected,
            "{}: 默认选用状态不符（期望 selected={}）",
            item.id,
            expected
        );
    }
}

#[test]
fn reasons_consistent_with_compiled_and_selected() {
    let report = CapabilityReport::collect_default();
    for item in report.items() {
        if item.disabled_reason.is_none() {
            assert!(item.compiled, "{}: 无禁用原因但未编译", item.id);
            assert!(item.selected.is_some(), "{}: 无禁用原因但未选用", item.id);
        }
        if !item.compiled || item.selected.is_none() {
            assert!(
                item.disabled_reason.is_some(),
                "{}: 未编译/未选用必须给出禁用原因",
                item.id
            );
        }
    }
}

#[test]
fn render_deterministic_and_complete() {
    let first = CapabilityReport::collect_default().render();
    let second = CapabilityReport::collect(&CapabilityConfig::default()).render();
    assert_eq!(first, second, "同配置两次 collect 的渲染必须逐位相同");
    for id in ALL_IDS {
        assert!(first.contains(id), "渲染输出缺少 {id}");
    }
    for header in ["## A ", "## B ", "## C ", "## D ", "## E ", "## F "] {
        assert!(first.contains(header), "渲染输出缺少分组表头 {header:?}");
    }
    assert!(first.contains("依赖尚未验证"), "GPU 事实必须标注为未验证");
    assert!(first.contains(SM70_OFF), "sm70 门控条目必须给出统一原因");
    assert!(first.contains("随配置"), "配置驱动选用必须注明“随配置”");
}

#[test]
fn config_driven_selection_switches() {
    // A 组：注意力后端切换 → 选用随之切换（选择逻辑非恒等）。
    let mut cfg = CapabilityConfig::default();
    cfg.attention = AttentionBackend::Flash;
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("A02").unwrap().selected.is_some());
    assert!(report.item("A01").unwrap().selected.is_none());
    assert!(report.item("A03").unwrap().selected.is_none());
    assert!(report.render().contains("attention=Flash"));

    cfg.attention = AttentionBackend::SplitKv { segments: 4 };
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("A03").unwrap().selected.is_some());
    assert!(report.item("A02").unwrap().selected.is_none());
    assert!(report.render().contains("SplitKv(4)"));

    // C 组：通信后端切换。
    cfg.comm_backend = CommBackend::Nccl;
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("C02").unwrap().selected.is_some());
    assert!(report.item("C01").unwrap().selected.is_none());

    // 互斥：归约模式切换。
    cfg.reduction = ReductionMode::Chunked(PipelinePlan::new(1024).unwrap());
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("C03").unwrap().selected.is_some());
    assert!(report.item("B02").unwrap().selected.is_none());
    assert!(report.item("C04").unwrap().selected.is_none());

    cfg.reduction = ReductionMode::RsAg;
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("B02").unwrap().selected.is_none());
    assert!(report.item("C03").unwrap().selected.is_none());
    assert!(report.item("C04").unwrap().selected.is_some());
    assert!(report.item("C05").unwrap().selected.is_none());
    assert!(report.render().contains("RsAg(C04)"));

    cfg.reduction = ReductionMode::SeqParallel;
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("B02").unwrap().selected.is_none());
    assert!(report.item("C03").unwrap().selected.is_none());
    assert!(report.item("C04").unwrap().selected.is_none());
    assert!(report.item("C05").unwrap().selected.is_some());
    assert!(report.render().contains("SeqParallel(C05)"));

    // 候选开关：显式开启才在报告中选用（互斥由引擎选项层保证）。
    cfg.reduction = ReductionMode::WholeSegment;
    cfg.ring_kv = true;
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("C06").unwrap().selected.is_some());
    assert!(report.item("C07").unwrap().selected.is_none());
    assert!(report.render().contains("ring_kv=on"));

    cfg.ring_kv = false;
    cfg.graphs = true;
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("C06").unwrap().selected.is_none());
    assert!(report.item("C07").unwrap().selected.is_some());
    assert!(report.render().contains("graphs=on"));

    // latent 模式切换。
    cfg.latent_mode = LatentMode::GpuResident;
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("C08").unwrap().selected.is_some());
    assert!(report.render().contains("GpuResident(C08)"));

    // 稀疏注意力：稀疏方法切换 → 选用、 随之挂上、其余落选。
    cfg.sparse = SparsePolicy::new(SparseMethod::Sol { tau: 2.0 }, 1, 1, 512, true);
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("E01").unwrap().selected.is_some());
    assert!(report.item("E08").unwrap().selected.is_some());
    for id in ["E02", "E03", "E04", "E05", "E06", "E07"] {
        assert!(
            report.item(id).unwrap().selected.is_none(),
            "{id} 不得与 Sol 同选"
        );
    }
    // 未挂（None）时不选用，即使稀疏已启用。
    assert!(report.item("E09").unwrap().selected.is_none());
    assert!(report.item("E10").unwrap().selected.is_none());
    assert!(report.render().contains("sparse=Sol(tau=2)"));

    // 门控路径：缺失资产，显式请求也不得报为已选用。
    cfg.sparse = SparsePolicy::new(
        SparseMethod::Vsa {
            sparsity: 0.9,
            gated: true,
        },
        0,
        0,
        0,
        true,
    );
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("E06").unwrap().selected.is_none());
    assert!(
        report
            .item("E06")
            .unwrap()
            .disabled_reason
            .unwrap()
            .starts_with("缺失资产：VSA 门控投影"),
        "Vsa 门控必须报缺失资产"
    );

    // 无门控基础路径：可选用。
    cfg.sparse = SparsePolicy::new(
        SparseMethod::Vsa {
            sparsity: 0.9,
            gated: false,
        },
        0,
        0,
        0,
        true,
    );
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("E06").unwrap().selected.is_some());

    // Veda：预测器缺失，永不选用。
    cfg.sparse = SparsePolicy::new(
        SparseMethod::Veda {
            sparsity: 0.5,
            reference_sparsity: 0.5,
        },
        0,
        0,
        0,
        true,
    );
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("E07").unwrap().selected.is_none());
    assert!(
        report
            .item("E07")
            .unwrap()
            .disabled_reason
            .unwrap()
            .starts_with("缺失资产：Veda 预测器"),
        "Veda 必须报缺失资产"
    );

    // 挂上后选用。
    cfg.sparse_reuse = Some(ReuseConfig {
        max_reuse_steps: 2,
        drift_threshold: 0.25,
    });
    cfg.token_merge = Some(MergeConfig::default());
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("E09").unwrap().selected.is_some());
    assert!(report.item("E10").unwrap().selected.is_some());
    // 零复用步数 = 不复用。
    cfg.sparse_reuse = Some(ReuseConfig {
        max_reuse_steps: 0,
        drift_threshold: 0.25,
    });
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("E09").unwrap().selected.is_none());

    // F 组：各开关启用后逐一选用。
    cfg.turbo_active = true;
    cfg.multistep_active = true;
    cfg.distill_grid_active = true;
    cfg.modulation_gate_enabled = true;
    cfg.first_block_active = true;
    cfg.block_group = BlockGroupConfig {
        keep_front: 2,
        keep_tail: 2,
        refresh_interval: 4,
        max_consecutive_hits: 8,
        byte_limit: 1 << 30,
    };
    cfg.seer_active = true;
    cfg.cfg_plan = CfgBatchPlan::from_request(CfgMode::Batch, 4.0, true, 100, 20).unwrap();
    cfg.upscale_active = true;
    let report = CapabilityReport::collect(&cfg);
    for id in [
        "F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09",
    ] {
        assert!(
            report.item(id).unwrap().selected.is_some(),
            "{id} 启用后必须选用"
        );
    }

    // 互斥：挂载方式切换。
    cfg.lora_mount = MountChoice::DualGemm;
    let report = CapabilityReport::collect(&cfg);
    assert!(report.item("D07").unwrap().selected.is_some());
    assert!(report.item("D06").unwrap().selected.is_none());
}

#[test]
fn exclusive_groups_select_exactly_one() {
    // 注意力与线性算子：全部注意力状态下恰好一个被选用。
    for attention in [
        AttentionBackend::Dense,
        AttentionBackend::Flash,
        AttentionBackend::SplitKv { segments: 2 },
    ] {
        let mut cfg = CapabilityConfig::default();
        cfg.attention = attention;
        let report = CapabilityReport::collect(&cfg);
        let selected = ["A01", "A02", "A03"]
            .iter()
            .filter(|id| report.item(*id).unwrap().selected.is_some())
            .count();
        assert_eq!(selected, 1, "A 组必须恰好一个选用（{attention:?}）");
    }
    // 全部通信状态下恰好一个被选用。
    for comm in [CommBackend::LocalP2p, CommBackend::Nccl] {
        let mut cfg = CapabilityConfig::default();
        cfg.comm_backend = comm;
        let report = CapabilityReport::collect(&cfg);
        let selected = ["C01", "C02"]
            .iter()
            .filter(|id| report.item(*id).unwrap().selected.is_some())
            .count();
        assert_eq!(selected, 1, "C01/C02 必须恰好一个选用（{comm:?}）");
    }
    // 互斥：每种归约模式恰好一个被选用
    // 已接入，选用随配置；GPU 侧尚未验证在依赖注记中如实标注）。
    for reduction in [
        ReductionMode::WholeSegment,
        ReductionMode::Chunked(PipelinePlan::new(64).unwrap()),
        ReductionMode::RsAg,
        ReductionMode::SeqParallel,
    ] {
        let mut cfg = CapabilityConfig::default();
        cfg.reduction = reduction;
        let report = CapabilityReport::collect(&cfg);
        let selected = ["B02", "C03", "C04", "C05"]
            .iter()
            .filter(|id| report.item(*id).unwrap().selected.is_some())
            .count();
        assert_eq!(
            selected, 1,
            "B02/C03/C04/C05 互斥（{reduction:?}）：必须恰好一个选用，实际 {selected}"
        );
    }
    // 全部挂载方式下恰好一个被选用。
    for mount in [MountChoice::Fused, MountChoice::DualGemm] {
        let mut cfg = CapabilityConfig::default();
        cfg.lora_mount = mount;
        let report = CapabilityReport::collect(&cfg);
        let selected = ["D06", "D07"]
            .iter()
            .filter(|id| report.item(*id).unwrap().selected.is_some())
            .count();
        assert_eq!(selected, 1, "D06/D07 必须恰好一个选用（{mount:?}）");
    }
}

#[test]
fn default_config_no_panic() {
    // 缺省配置收集与渲染不 panic。
    let report = CapabilityReport::collect_default();
    let _ = report.render();
    assert_eq!(report.items().len(), 60);
    // 配置全字段取非默认值亦不 panic。
    let mut cfg = CapabilityConfig::default();
    cfg.attention = AttentionBackend::SplitKv { segments: 1 };
    cfg.comm_backend = CommBackend::Nccl;
    cfg.reduction = ReductionMode::RsAg;
    cfg.latent_mode = LatentMode::GpuResident;
    cfg.sparse = SparsePolicy::new(
        SparseMethod::Mass {
            config: MassConfig::default(),
        },
        2,
        2,
        1024,
        true,
    );
    cfg.sparse_reuse = Some(ReuseConfig::default());
    cfg.token_merge = Some(MergeConfig::default());
    cfg.turbo_active = true;
    cfg.multistep_active = true;
    cfg.distill_grid_active = true;
    cfg.first_block_active = true;
    cfg.seer_active = true;
    cfg.upscale_active = true;
    cfg.windowed_active = true;
    let report = CapabilityReport::collect(&cfg);
    let _ = report.render();
    assert_eq!(report.items().len(), 60);
}
