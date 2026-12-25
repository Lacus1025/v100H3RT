//! 统一能力报告。
//!
//! 报告逐项列出各功能路径的编译状态、外部依赖、当前选用变体与不可用原因。
//! 主机侧条目在默认构建中可用；设备执行条目由 `sm70` feature 控制。
//!
//! 每个 [`CapabilityItem`] 包含：
//! - `compiled`：代码路径是否在本构建中存在；
//! - `dependency`：硬件、权重或库依赖；
//! - `selected`：当前执行计划选用的变体，`None` 表示未选用；
//! - `disabled_reason`：不可用或未选用的原因。
//!
//! 选择结果只读取 [`CapabilityConfig`]；输出不依赖时间、随机数或哈希遍历序。

use crate::cache::dual_gemm::MountChoice;
use crate::dit::tp4::{LatentMode, ReductionMode};
use crate::engine::EngineOptions;
use crate::ops::attention::AttentionBackend;
use crate::ops::sparse::merge::MergeConfig;
use crate::ops::sparse::reuse::ReuseConfig;
use crate::ops::sparse::{SparseMethod, SparsePolicy};
use crate::runtime::comm::CommBackend;
use crate::sampler::block_group::BlockGroupConfig;
use crate::sampler::cfg::CfgBatchPlan;

/// sm70 门控条目在默认构建下未编译的统一原因文案。
pub const SM70_OFF: &str = "sm70 feature 未启用";

/// 能力报告条目。字段语义见模块文档。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityItem {
    /// 功能标识。
    pub id: &'static str,
    /// 人类可读名称。
    pub name: &'static str,
    /// 已编译（见结构体文档）。
    pub compiled: bool,
    /// 外部依赖说明（见结构体文档）。
    pub dependency: &'static str,
    /// 实际选用（见结构体文档）。
    pub selected: Option<&'static str>,
    /// 禁用原因（见结构体文档）。
    pub disabled_reason: Option<&'static str>,
}

/// 能力报告的执行计划选择项（全部为现有公开类型/值）。
///
/// [`Default`] 对应 [`EngineOptions::default()`] 与各子系统的默认关闭状态。
///
/// 配置驱动项在 [`CapabilityItem::selected`] 中注明“随配置”；本结构体不校验
/// 互斥规则（校验在引擎/CLI 层，见 `EngineOptions::validate`、
/// `CommBackend::select`）。
#[derive(Clone, Debug)]
pub struct CapabilityConfig {
    /// 注意力后端。
    pub attention: AttentionBackend,
    /// 通信后端。
    pub comm_backend: CommBackend,
    /// 归约模式。
    pub reduction: ReductionMode,
    /// latent 模式。
    pub latent_mode: LatentMode,
    /// 固定形状 CUDA Graph 捕获/重放开关；仅用于 WholeSegment，且与 `ring_kv` 互斥。
    pub graphs: bool,
    /// 环形 K/V partial 交换与在线归并开关；仅用于 WholeSegment，且与 `graphs` 互斥。
    pub ring_kv: bool,
    /// 稀疏注意力策略。
    pub sparse: SparsePolicy,
    /// 稀疏路由跨步复用（`None` = 未挂；`max_reuse_steps = 0` 不复用）。
    pub sparse_reuse: Option<ReuseConfig>,
    /// 视频 token 合并（`None` = 关，合并率零走恒等路径）。
    pub token_merge: Option<MergeConfig>,
    /// 是否有 Turbo 预设生效（`false` = 均匀网格基线）。
    pub turbo_active: bool,
    /// 多步求解器对照路径是否生效（`false` = 单步 Euler 基线）。
    pub multistep_active: bool,
    /// 显式蒸馏 σ 网格是否生效（`false` = 均匀网格基线）。
    pub distill_grid_active: bool,
    /// 是否启用调制输入变化累计门控。
    pub modulation_gate_enabled: bool,
    /// 是否启用 First Block Cache。
    pub first_block_active: bool,
    /// 块组残差缓存配置（`no_cache()` = 每步刷新、无复用）。
    pub block_group: BlockGroupConfig,
    /// 是否启用特征外推。
    pub seer_active: bool,
    /// 正负 CFG 计划（读 `CfgBatchPlan::is_dual`；单路 = 不创建负分支）。
    pub cfg_plan: CfgBatchPlan,
    /// LoRA 挂载方式（互斥；当前装载路径为加载期融合）。
    pub lora_mount: MountChoice,
    /// 低分辨率上采样路径是否生效（默认直接目标分辨率生成）。
    pub upscale_active: bool,
    /// 是否启用长视频分窗生成。
    pub windowed_active: bool,
}

impl Default for CapabilityConfig {
    fn default() -> Self {
        let options = EngineOptions::default();
        Self {
            attention: AttentionBackend::default(),
            comm_backend: options.comm_backend,
            reduction: options.reduction,
            latent_mode: options.latent,
            graphs: options.graphs,
            ring_kv: options.ring_kv,
            sparse: SparsePolicy::default(),
            sparse_reuse: None,
            token_merge: None,
            turbo_active: false,
            multistep_active: false,
            distill_grid_active: false,
            modulation_gate_enabled: false,
            first_block_active: false,
            block_group: BlockGroupConfig::no_cache(),
            seer_active: false,
            cfg_plan: CfgBatchPlan::none(),
            lora_mount: MountChoice::Fused,
            upscale_active: false,
            windowed_active: false,
        }
    }
}

/// 能力报告。
pub struct CapabilityReport {
    items: Vec<CapabilityItem>,
    header: String,
}

impl CapabilityReport {
    /// 按执行计划配置收集全部 60 项。
    ///
    /// 选择逻辑只读 `config` 中真实计划/配置结构的值（注意力后端、通信后端、
    /// 归约模式、稀疏策略、Turbo/F 组开关、LoRA 挂载方式）；不猜测、不引入
    /// 配置之外的状态。确定性：同构建同配置必得同一报告。
    pub fn collect(config: &CapabilityConfig) -> Self {
        let items: Vec<CapabilityItem> = [
            attention_items(config),
            b_items(config),
            c_items(config),
            d_items(config),
            e_items(config),
            f_items(config),
        ]
        .into_iter()
        .flatten()
        .collect();
        debug_assert_eq!(
            items.len(),
            60,
            "能力报告必须恰好枚举 60 项能力清单（A01–F10）一次"
        );
        Self {
            items,
            header: build_header(config),
        }
    }

    /// 以执行计划默认配置收集（等价于 `collect(&CapabilityConfig::default())`）。
    pub fn collect_default() -> Self {
        Self::collect(&CapabilityConfig::default())
    }

    /// 渲染人类可读表（按 A/B/C/D/E/F 分组，每行一项，状态标记
    /// ✓/✗ 与禁用原因）。输出确定性：同输入逐位相同。
    pub fn render(&self) -> String {
        let mut out = String::from("# 能力报告\n");
        out.push_str(&self.header);
        out.push('\n');
        let groups = [
            ("A", "稠密注意力与线性算子（A01–A10）"),
            ("B", "显存、装载与数据传输（B01–B10）"),
            ("C", "四卡通信与运行时（C01–C10）"),
            ("D", "条件编码、适配器与媒体（D01–D10）"),
            ("E", "稀疏注意力与视频 token 压缩（E01–E10）"),
            ("F", "少步采样、跨步缓存与分辨率策略（F01–F10）"),
        ];
        for (letter, title) in groups {
            out.push_str(&format!("## {letter} {title}\n"));
            for item in self.items.iter().filter(|i| i.id.starts_with(letter)) {
                out.push_str(&format!(
                    "{:>4}  {} | compiled:{} | selected:{} | reason:{}\n",
                    item.id,
                    item.name,
                    if item.compiled { "✓" } else { "✗" },
                    item.selected.unwrap_or("–"),
                    item.disabled_reason.unwrap_or("–"),
                ));
            }
        }
        out
    }

    /// 全部条目。
    pub fn items(&self) -> &[CapabilityItem] {
        &self.items
    }

    /// 按编号取条目。
    pub fn item(&self, id: &str) -> Option<&CapabilityItem> {
        self.items.iter().find(|item| item.id == id)
    }
}

// ---------------------------------------------------------------------------
// 分组收集（每项的 compiled / dependency / selected / disabled_reason）
// ---------------------------------------------------------------------------

/// 主机侧条目：默认构建已编译；未选用时给原因，选用时原因为空。
fn host_item(
    id: &'static str,
    name: &'static str,
    selected: Option<&'static str>,
    unselected_reason: Option<&'static str>,
    dependency: &'static str,
) -> CapabilityItem {
    CapabilityItem {
        id,
        name,
        compiled: true,
        dependency,
        selected,
        disabled_reason: if selected.is_none() {
            unselected_reason
        } else {
            None
        },
    }
}

/// sm70 门控条目：默认构建未编译（原因 `SM70_OFF`）；sm70 构建下再按选用
/// 状态给原因。
fn sm70_item(
    id: &'static str,
    name: &'static str,
    selected: Option<&'static str>,
    unselected_reason: Option<&'static str>,
    dependency: &'static str,
) -> CapabilityItem {
    let compiled = cfg!(feature = "sm70");
    let reason = if !compiled {
        Some(SM70_OFF)
    } else if selected.is_none() {
        unselected_reason
    } else {
        None
    };
    CapabilityItem {
        id,
        name,
        compiled,
        dependency,
        selected,
        disabled_reason: reason,
    }
}

/// 稠密注意力与线性算子。
fn attention_items(cfg: &CapabilityConfig) -> Vec<CapabilityItem> {
    // 只打开一个候选：Dense / Flash / SplitKv 三态，选用与落选原因
    // 成对给出（静态文案，覆盖全部配置状态）。
    let (a01_sel, a01_why, a02_sel, a02_why, a03_sel, a03_why) = match cfg.attention {
        AttentionBackend::Dense => (
            Some("Dense（随配置）"),
            None,
            None,
            Some("默认只启用一个候选：Dense 已选用（随配置）"),
            None,
            Some("默认只启用一个候选：Dense 已选用（随配置）"),
        ),
        AttentionBackend::Flash => (
            None,
            Some("默认只启用一个候选：Flash 已选用（随配置）"),
            Some("Flash（随配置）"),
            None,
            None,
            Some("默认只启用一个候选：Flash 已选用（随配置）"),
        ),
        AttentionBackend::SplitKv { .. } => (
            None,
            Some("默认只启用一个候选：SplitKv 已选用（随配置）"),
            None,
            Some("默认只启用一个候选：SplitKv 已选用（随配置）"),
            Some("SplitKv（split-KV partial+merge，随配置）"),
            None,
        ),
    };
    vec![
        sm70_item(
            "A01",
            "varlen SDPA（稠密基线）",
            a01_sel,
            a01_why,
            "lib1cat_sm70.so · onecat_vision_varlen_sdpa_fp16（sm70）；4×V100 NVLink、内核数值：依赖尚未验证；主机 f64 契约参考在默认构建可用",
        ),
        sm70_item(
            "A02",
            "Volta 分块 Flash Attention",
            a02_sel,
            a02_why,
            "native/sm70/flash.cu → libh3rt_sm70（单独编译，不在默认构建内）；sm70 构建；内核数值未对照 dense_reference（待在目标机验证）",
        ),
        sm70_item(
            "A03",
            "split-KV",
            a03_sel,
            a03_why,
            "同 A02（flash.cu partial+merge）；split-KV 工作区由计划给出（split_kv_workspace_bytes），限制额外工作区",
        ),
        sm70_item(
            "A04",
            "QKV 拆头 + Q/K RMSNorm + 3D RoPE 融合",
            Some("基线算子（每主干层；无独立转置）"),
            None,
            "native/sm70/qk_rope.cu → libh3rt_sm70（单独编译，不在默认构建内）；sm70 构建；尾部 32 维与 V 原样",
        ),
        host_item(
            "A05",
            "位置缓存",
            None,
            Some("未接入执行路径（默认关闭；缓存体已可用）"),
            "无外部依赖（主机侧缓存；键含完整条件段、坐标、设备；静态层/时间层分离，时间相关值逐步更新）",
        ),
        host_item(
            "A06",
            "QKV/Gate-Up 装载时融合",
            Some("Loader 默认路径（装载时重排）"),
            None,
            "无外部依赖（装载期重排，与独立投影逐位一致；依赖真实权重投影键独立，Ref2VA 已对照）",
        ),
        sm70_item(
            "A07",
            "残差门控 + RMSNorm + AdaLN 融合",
            Some("基线算子（每主干层；归约结束后执行）"),
            None,
            "native/sm70/adaln.cu → libh3rt_sm70（单独编译，不在默认构建内）；sm70 构建；保留未归一化残差供下一支路",
        ),
        sm70_item(
            "A08",
            "SwiGLU 融合",
            Some("基线算子（每主干层）"),
            None,
            "lib1cat_sm70.so · onecat_silu_and_mul_fp16（sm70）；kernel 语义已对照 rmsnorm.cu；尾块块内处理",
        ),
        host_item(
            "A09",
            "cuBLASLt 算法表",
            Some("cuBLAS 回退路径（Lt 查询端点未接入，恒 Fallback）"),
            None,
            "1CatRT 未暴露 cuBLASLt 查询接口（符号表已核对）；查询端点恒返回已知正确的 cuBLAS 回退；cuBLAS 运行时：依赖尚未验证",
        ),
        host_item(
            "A10",
            "AdaLN 批量投影",
            None,
            Some("未接入执行路径（默认关闭；计划与主机参考已可用）"),
            "无外部依赖（主机侧计划 + f32 参考；只算实际时间行；终层 adaln 不纳入批量）",
        ),
    ]
}

/// 显存、装载与数据传输。
fn b_items(cfg: &CapabilityConfig) -> Vec<CapabilityItem> {
    // （整段归约基线）与互斥：选用随 reduction 配置。
    let (b02_sel, b02_why) = match cfg.reduction {
        ReductionMode::WholeSegment => (Some("整段归约基线（每支路一次 SUM，随配置）"), None),
        ReductionMode::Chunked(_) => (
            None,
            Some("与 C03/C04/C05 互斥（默认只启用一个）：Chunked 已选用（随配置）"),
        ),
        ReductionMode::RsAg => (
            None,
            Some("与 C03/C04/C05 互斥（默认只启用一个）：RsAg 显式开启"),
        ),
        ReductionMode::SeqParallel => (
            None,
            Some("与 C03/C04/C05 互斥（默认只启用一个）：SeqParallel 显式开启"),
        ),
    };
    vec![
        host_item(
            "B01",
            "arena 规划",
            Some("tp4 scratch 分配（ArenaPlan + scratch 纪律）"),
            None,
            "无外部依赖（主机侧计划；已接入 tp4 scratch 分配；禁止异步读写重叠，16 字节对齐）",
        ),
        sm70_item(
            "B02",
            "FFN token 分块（整段归约基线）",
            b02_sel,
            b02_why,
            "sm70 构建（tp4 执行）；分块计划（含尾块）在默认构建可用；先写完整局部输出再做一次归约",
        ),
        host_item(
            "B03",
            "查询行分块投影",
            None,
            Some(
                "未接入执行路径（默认关闭；完整保留 K/V 与全局 softmax 范围；执行在 sm70 侧，待在目标机验证）",
            ),
            "无外部依赖（主机侧计划；与 E 组局部窗口分开；填充不进入 softmax）",
        ),
        host_item(
            "B04",
            "显存预算块长",
            Some("generate 前置检查（BlockBudget::choose；不足报申请量与规划项）"),
            None,
            "无外部依赖（主机侧预算估算 + 块长选择；库工作区待在目标机测量单列 unknown；实际水位待在目标机验证）",
        ),
        host_item(
            "B05",
            "顺序读分片 / rank 段转换",
            Some("Loader 默认路径（流式读 + rank 段转换）"),
            None,
            "无外部依赖（流式装载，只解码当前 rank 源区间，禁止先展开完整张量）；真实规格 9.6 GB/卡装载待在目标机验证（待在目标机验证）",
        ),
        sm70_item(
            "B06",
            "锁页双缓冲 + 拷贝流",
            Some("load_rank_to_device（锁页双缓冲 + 独立拷贝流）"),
            None,
            "sm70 构建（事件确认后才复用槽位）；onecat_pinned_alloc/vram_alloc 对齐与显存上限：依赖尚未验证",
        ),
        host_item(
            "B07",
            "预转换权重包",
            None,
            Some("默认关闭（可选缓存包；仅在用户预转换落盘后启用）"),
            "无外部依赖（包/manifest/FNV-128 内容哈希/磁盘配额/原子发布；包是构建产物，不提交仓库）",
        ),
        host_item(
            "B08",
            "按阶段卸载",
            None,
            Some("未接入执行路径（默认关闭；执行器在 sm70 侧，待在目标机验证）"),
            "无外部依赖（主机侧计划；只读权重丢弃 GPU 副本）",
        ),
        host_item(
            "B09",
            "按层组权重交换",
            None,
            Some("常驻足够时关闭（默认关闭；常驻容量不足时启用，待在目标机验证）"),
            "无外部依赖（主机侧计划；四卡同序、下一组提前预取）；PCIe 等待待在目标机测量",
        ),
        host_item(
            "B10",
            "分块写回 / 调试 trace",
            None,
            Some("生产默认不保留中间层副本（capacity=0 禁用；调试时显式开启）"),
            "无外部依赖（有界 CPU 队列 + 分块原子写盘；满队列 Reject/DropOldest 均记录计数，禁止静默丢弃）",
        ),
    ]
}

/// 四卡通信与运行时。
fn c_items(cfg: &CapabilityConfig) -> Vec<CapabilityItem> {
    // 只开一个：选用随 comm_backend 配置。
    let (c01_sel, c01_why, c02_sel, c02_why) = match cfg.comm_backend {
        CommBackend::LocalP2p => (
            Some("LOCAL_P2P（默认，随配置）"),
            None,
            None,
            Some("默认只开 LocalP2p；NCCL 属对照后端，按待在目标机大消息测量结果选择"),
        ),
        CommBackend::Nccl => (
            None,
            Some("默认只启用一个：NCCL 已显式选用（随配置）"),
            Some("NCCL（显式请求，随配置）"),
            None,
        ),
    };
    // 与互斥：选用随 reduction 配置。
    let (c03_sel, c03_why) = match cfg.reduction {
        ReductionMode::WholeSegment => (
            None,
            Some("与 B02/C04/C05 互斥（默认只启用一个）：整段归约基线已选用（随配置）"),
        ),
        ReductionMode::Chunked(_) => (
            Some("Chunked 行分片流水（每 chunk 一次 SUM，随配置）"),
            None,
        ),
        ReductionMode::RsAg => (
            None,
            Some("与 B02/C04/C05 互斥（默认只启用一个）：RsAg 显式开启"),
        ),
        ReductionMode::SeqParallel => (
            None,
            Some("与 B02/C04/C05 互斥（默认只启用一个）：SeqParallel 显式开启"),
        ),
    };
    // 执行骨架已接入
    // 选用随 reduction 配置，与互斥。
    let (c04_sel, c04_why) = match cfg.reduction {
        ReductionMode::RsAg => (
            Some("ReduceScatter+AllGather 试验（显式开启，随配置）"),
            None,
        ),
        ReductionMode::WholeSegment => (
            None,
            Some("与 B02/C03/C05 互斥（默认只启用一个）：整段归约基线已选用（随配置）"),
        ),
        ReductionMode::Chunked(_) => (
            None,
            Some("与 B02/C03/C05 互斥（默认只启用一个）：Chunked 已选用（随配置）"),
        ),
        ReductionMode::SeqParallel => (
            None,
            Some("与 B02/C03/C05 互斥（默认只启用一个）：SeqParallel 显式开启"),
        ),
    };
    let (c05_sel, c05_why) = match cfg.reduction {
        ReductionMode::SeqParallel => (Some("TP4 序列并行（显式开启，随配置）"), None),
        ReductionMode::WholeSegment => (
            None,
            Some("与 B02/C03/C04 互斥（默认只启用一个）：整段归约基线已选用（随配置）"),
        ),
        ReductionMode::Chunked(_) => (
            None,
            Some("与 B02/C03/C04 互斥（默认只启用一个）：Chunked 已选用（随配置）"),
        ),
        ReductionMode::RsAg => (
            None,
            Some("与 B02/C03/C04 互斥（默认只启用一个）：RsAg 显式开启"),
        ),
    };
    // 候选开关（仅 WholeSegment 基线；引擎选项层互斥校验）。
    let (c06_sel, c06_why) = if cfg.ring_kv {
        (Some("环形 K/V 交换 + 在线归并（显式开启，随配置）"), None)
    } else {
        (
            None,
            Some("默认关闭（候选；仅 WholeSegment 基线，与 C07 互斥，默认只启用一个）"),
        )
    };
    let (c07_sel, c07_why) = if cfg.graphs {
        (
            Some("固定形状 CUDA Graph 捕获/重放（显式开启，随配置）"),
            None,
        )
    } else {
        (
            None,
            Some("默认关闭（候选；仅 WholeSegment 基线，与 C06 互斥，默认只启用一个）"),
        )
    };
    // 随 latent_mode：默认主机打包（对照路径）。
    let (c08_sel, c08_why) = match cfg.latent_mode {
        LatentMode::HostPack => (
            None,
            Some("默认主机打包路径（HostPack）；GpuResident 需 目标机 native 构建内核（未编译）"),
        ),
        LatentMode::GpuResident => (
            Some("GpuResident（latent 常驻 + 设备 Euler，随配置）"),
            None,
        ),
    };
    vec![
        sm70_item(
            "C01",
            "NVLink LOCAL_P2P 原地 SUM",
            c01_sel,
            c01_why,
            "项目内 native/onecat_comm/onecat_nvlink.cu · onecat_comm_create_local_p2p（NVLink 全网格 P2P + peer 原生原子要求；无 P2P 时返回 UNSUPPORTED，无 host-mapped 回退）；GPU 侧 NVLink 与锁步提交：依赖尚未验证；SegmentPlan/容量断言在默认构建可用",
        ),
        sm70_item(
            "C02",
            "NCCL SUM 对照后端",
            c02_sel,
            c02_why,
            "libnccl.so.2（项目内 native/onecat_comm 运行期 dlopen 解析，编译期不链接）；库存在性与 NCCL 分组语义：依赖尚未验证；单线程多卡提交按 NCCL 分组语义处理，不与 LOCAL_P2P 混称",
        ),
        sm70_item(
            "C03",
            "行分片流水归约",
            c03_sel,
            c03_why,
            "sm70 构建（tp4 分块执行；每段一个 reduction id，严格单调）；PipelinePlan 在默认构建可用",
        ),
        sm70_item(
            "C04",
            "ReduceScatter+AllGather 试验",
            c04_sel,
            c04_why,
            "执行骨架已接入（tp4::step_inner_sharded：每层 RS→本卡行段门控→AG→FFN→RS→本卡行段门控→AG，每步 4L；GPU 侧待在目标机验证）；无裸 ReduceScatter 符号，ring RS 由 send/recv 组合（项目内 native/onecat_comm，待在目标机验证）；主机侧计划（RsAgPlan/ring 调度）在默认构建可用",
        ),
        sm70_item(
            "C05",
            "TP4 序列并行",
            c05_sel,
            c05_why,
            "执行骨架已接入（tp4::step_inner_sharded：每层 AG→RS→行段门控→AG→RS→行段门控 + 终层 AG，每步 4L+1；GPU 侧待在目标机验证）；暂不叠加四路 Ulysses 与四路 TP；不需要全序列的区间保留分片激活",
        ),
        host_item(
            "C06",
            "环形 K/V 交换 + 在线归并",
            c06_sel,
            c06_why,
            "无外部依赖（主机 f32 参考 + 计划；精确在线归并，不得把四卡不同头当同一头的序列片段）；sm70 执行由项目内 native/onecat_comm/ring_kv.cu 三内核（sdpa_partial/ring_kv_merge/ring_kv_pack_local）+ Group::ring_kv_exchange（待在目标机验证）",
        ),
        sm70_item(
            "C07",
            "CUDA Graph 捕获",
            c07_sel,
            c07_why,
            "项目内 native/onecat_comm/onecat_graph.cu（自包含 graph cache API；bucket_key u64，GraphPlan::tagged 按层/段混入桶键，重复 key 覆盖）；只捕获无通信计算段（段 A：mod_table/norm1/qkv/prepare_qkv/sdpa/out_proj，段 B：gated/norm2/fc1/swiglu/fc2）；GPU 捕获/实例化/重放：依赖尚未验证",
        ),
        sm70_item(
            "C08",
            "GPU 常驻 latent + Euler",
            c08_sel,
            c08_why,
            "h3rt_euler_update_fp16 内核由 目标机 native 构建提供，未编译（待在目标机验证）；sm70 构建；去除每步 D2H/主机打包/H2D",
        ),
        sm70_item(
            "C09",
            "四卡常驻线程 / 事件池",
            Some("四卡常驻线程 + 事件池（引擎默认）"),
            None,
            "sm70 构建（引擎四常驻 worker 线程 + 每 rank 事件池）；失败广播、超时、取消与请求隔离：执行侧待在目标机验证；主机侧计划镜像在默认构建可用",
        ),
        host_item(
            "C10",
            "形状分桶 / 执行计划缓存",
            None,
            Some("未接入执行路径（默认关闭；计划层已就位，待在目标机验证）"),
            "无外部依赖（主机侧形状分桶 + 执行计划缓存；缓存实际分段长度与有效 mask；填充行不得进入 softmax 或改变时间坐标）",
        ),
    ]
}

/// 条件编码、适配器与媒体。
fn d_items(cfg: &CapabilityConfig) -> Vec<CapabilityItem> {
    // 互斥：当前装载路径为加载期融合，随 lora_mount 配置。
    let (d06_sel, d06_why, d07_sel, d07_why) = match cfg.lora_mount {
        MountChoice::Fused => (
            Some("加载期融合（整块基线，每卡分片）"),
            None,
            None,
            Some("与 D06 互斥：加载期融合已选用（当前装载路径）；高频切换场景显式启用双 GEMM"),
        ),
        MountChoice::DualGemm => (
            None,
            Some("与 D07 互斥：双 GEMM 已选用（随配置）；切换从原始底模恢复"),
            Some("低秩双 GEMM（按实际 rank 分组，归约前叠加本卡贡献，随配置）"),
            None,
        ),
    };
    let not_wired = "未接入执行路径（执行器缓存钩子默认恒未命中；执行器接入）";
    vec![
        host_item(
            "D01",
            "提示词 BPE 缓存",
            None,
            Some(not_wired),
            "无外部依赖（主机侧缓存；键 = 源内容指纹 + 裁剪 + 素材顺序 + tokenizer 版本；任一素材变化整体失效）",
        ),
        host_item(
            "D02",
            "Qwen 因果 prefill-only",
            Some("Qwen 因果 prefill（基线行为：无 LM head、无 decode、KV 单次前向）"),
            None,
            "真实规格 GQA 头分布（每卡 64Q/8KV，TP4 每卡 16Q/2KV，Q 段 [16r,16r+16) → KV 段 [2r,2r+2)）；Qwen checkpoint 数值：依赖尚未验证",
        ),
        host_item(
            "D03",
            "Qwen context 缓存",
            None,
            Some(not_wired),
            "无外部依赖（主机侧缓存；键嵌套 D01 提示词键，LoRA 指纹永不进入键；视觉条件及其顺序变化必须失效）",
        ),
        host_item(
            "D04",
            "Refiner 每条件缓存",
            None,
            Some(not_wired),
            "无外部依赖（主机侧缓存；键 = 底模指纹 + LoRA 代次 + 条件身份；每条件只算一次，不能跨步复用主干输出）",
        ),
        host_item(
            "D05",
            "latent / 静态投影缓存",
            None,
            Some(not_wired),
            "无外部依赖（主机侧缓存；键 = latent 指纹 + 归一化/权重/采样/空间网格版本）",
        ),
        host_item(
            "D06",
            "加载期分块融合",
            d06_sel,
            d06_why,
            "Turbo 四适配器 × 208 目标（内容指纹已对照）；真实维度融合成本待在目标机实测；分块结果与整块逐位一致",
        ),
        host_item(
            "D07",
            "低秩双 GEMM",
            d07_sel,
            d07_why,
            "无外部依赖（主机侧计划 + f32 双 GEMM 参考，rel-L2 误差目标约 1e-6）；按目标矩阵实际 rank 分组；推理侧执行在 sm70 侧（待在目标机验证）",
        ),
        host_item(
            "D08",
            "视频 tile 流水",
            None,
            Some("未接入执行路径（默认关闭；计划已可用；执行器在 sm70 侧，待在目标机验证）"),
            "无外部依赖（主机侧计划；重叠上下文复用、融合权重表预计算、按需跨卡分发独立 tile）",
        ),
        host_item(
            "D09",
            "音频分段计划",
            None,
            Some("未接入执行路径（默认关闭；计划已可用；执行器在 sm70 侧，待在目标机验证）"),
            "无外部依赖（主机侧计划；每段保留卷积上下文（前/后各 25 帧）、工作区复用、按全局样本索引拼接）",
        ),
        host_item(
            "D10",
            "回传 / 编码并行计划",
            None,
            Some("未接入执行路径（默认关闭；计划已可用；执行器在 sm70 侧，待在目标机验证）"),
            "无外部依赖（主机侧计划；双有界队列、时间戳重排、异步写盘；音频完成后再封装，避免互相等待）",
        ),
    ]
}

/// 稀疏注意力与视频 token 压缩。
fn e_items(cfg: &CapabilityConfig) -> Vec<CapabilityItem> {
    // 选一或关：选用随 sparse.method；Vsa 门控与 Veda 因缺失资产
    // 永远不可选用（显式请求报缺失资产，禁止伪造权重）。
    let selected: [Option<&'static str>; 7] = match cfg.sparse.method {
        None => [None; 7],
        Some(SparseMethod::Sol { .. }) => [
            Some("Sol（64 token 块 + τ 阈值 + 池化补偿，随配置）"),
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        Some(SparseMethod::Sla { .. }) => [
            None,
            Some("H3 SLA 路由（分块规则 + 步数配置，随配置）"),
            None,
            None,
            None,
            None,
            None,
        ],
        Some(SparseMethod::Window { .. }) => [
            None,
            None,
            Some("三维滑动窗口（窗口 + 层间平移 + 首尾锚点，随配置）"),
            None,
            None,
            None,
            None,
        ],
        Some(SparseMethod::TopK { .. }) => [
            None,
            None,
            None,
            Some("动态 Top-K（局部邻域 + 全局条件 + 高分远端，随配置）"),
            None,
            None,
            None,
        ],
        Some(SparseMethod::Mass { .. }) => [
            None,
            None,
            None,
            None,
            Some("累计概率质量（token 粒度变长块数，随配置）"),
            None,
            None,
        ],
        Some(SparseMethod::Vsa { gated, .. }) if gated => [None; 7],
        Some(SparseMethod::Vsa { .. }) => [
            None,
            None,
            None,
            None,
            None,
            Some("VSA（无门控基础路径，4×4×4 块，随配置）"),
            None,
        ],
        Some(SparseMethod::Veda { .. }) => [None; 7],
    };
    let reason = |index: usize| -> Option<&'static str> {
        if selected[index].is_some() {
            return None;
        }
        match cfg.sparse.method {
            None => Some("稀疏算法默认关闭（SparsePolicy::dense()，method=None）"),
            Some(SparseMethod::Vsa { gated, .. }) if gated && index == 5 => {
                Some("缺失资产：VSA 门控投影（当前清单无对应权重；显式请求报缺失资产，禁止伪造）")
            }
            Some(SparseMethod::Veda { .. }) if index == 6 => {
                Some("缺失资产：Veda 预测器（当前清单未包含预测器；显式请求报缺失资产）")
            }
            _ => Some("E01–E07 各组选一或关（当前选用见报告头部）"),
        }
    };
    let e_base: [(&'static str, &'static str, &'static str); 7] = [
        (
            "E01",
            "Sol-Attn",
            "mmh3 参考（MIT）移植；SM70 稀疏执行器未接入（execute_device 报 backend_missing，待在目标机验证）；主机参考在默认构建可用",
        ),
        (
            "E02",
            "H3 SLA 路由",
            "Raylight h3_sla.py/_h3_sla_block_map.py 未包含在仓库中（显式配置结构 + 文档化默认值）；块规则与步数表待取得参考脚本后标定（待在目标机验证）；不依赖 Triton",
        ),
        (
            "E03",
            "三维滑动窗口",
            "无外部依赖（主机侧路由器；窗口 + 层间平移 + 边界裁剪 + 首尾锚点；窗口覆盖全网格时退化为稠密）",
        ),
        (
            "E04",
            "动态 Top-K",
            "无外部依赖（主机侧路由器；分块 Q/K 池化打分，禁止完整分数矩阵；确定性并列排序）",
        ),
        (
            "E05",
            "累计概率质量",
            "无外部依赖（主机侧路由器；按每行保留质量决定变长块数；记录实际所选比例与调度开销）",
        ),
        (
            "E06",
            "VSA-H3",
            "当前清单无门控投影权重（缺失资产：VSA 门控投影，禁止伪造）；无门控基础路径可用；4×4×4 视频块、立方序置换",
        ),
        (
            "E07",
            "Veda",
            "当前清单未包含预测器（缺失资产：Veda 预测器，显式请求报缺失资产）；128 token 多形状块、网格计划与参考预算校验可用",
        ),
    ];
    let mut items = e_base
        .iter()
        .enumerate()
        .map(|(index, &(id, name, dependency))| {
            host_item(id, name, selected[index], reason(index), dependency)
        })
        .collect::<Vec<_>>();
    // 联合策略：只挂到启用的路由器（稀疏关闭时不选用）。
    items.push(host_item(
        "E08",
        "层/头/步/序列长联合策略",
        if cfg.sparse.method.is_some() {
            Some("层/头/步/序列长联合策略（随配置）")
        } else {
            None
        },
        Some("稀疏关闭（策略参数已就位：首末步稠密、短序列禁用、条件查询全可见；固定模型后再标定，待在目标机验证）"),
        "无外部依赖（策略参数全部外置，不做隐式调参；每层覆盖率记录；固定模型后再标定）",
    ));
    // 跨步复用：只挂到支持它的路由器（未挂/零步数 = 不复用）。
    items.push(match &cfg.sparse_reuse {
        None => host_item(
            "E09",
            "稀疏路由跨步复用",
            None,
            Some("默认不复用（每步重算；路由器接入后启用）"),
            "无外部依赖（只缓存块索引，Q/K/V 每步重算；切条件/步表/网格失效）；最大复用步数与漂移阈值未标定（待在目标机验证）",
        ),
        Some(c) if c.max_reuse_steps == 0 => host_item(
            "E09",
            "稀疏路由跨步复用",
            None,
            Some("最大复用步数 0（每步重算）"),
            "无外部依赖（只缓存块索引，Q/K/V 每步重算；切条件/步表/网格失效）；最大复用步数与漂移阈值未标定（待在目标机验证）",
        ),
        Some(_) => host_item(
            "E09",
            "稀疏路由跨步复用",
            Some("跨步复用（只缓存块索引，Q/K/V 重算，随配置）"),
            None,
            "无外部依赖（只缓存块索引，Q/K/V 每步重算；切条件/步表/网格失效）；最大复用步数与漂移阈值未标定（待在目标机验证）",
        ),
    });
    // 初次单独对照：默认关，合并率零走恒等路径。
    items.push(match &cfg.token_merge {
        None => host_item(
            "E10",
            "视频 token 合并",
            None,
            Some("默认关闭（合并率零走恒等路径；初次单独对照）"),
            "无外部依赖（仅目标视频局部相邻行；保留原始残差、位置映射与聚合质量；排除音频、文字和参考）",
        ),
        Some(_) => host_item(
            "E10",
            "视频 token 合并",
            Some("视频 token 相似度合并（仅目标视频局部相邻行，随配置）"),
            None,
            "无外部依赖（仅目标视频局部相邻行；保留原始残差、位置映射与聚合质量；排除音频、文字和参考）",
        ),
    });
    items
}

/// 少步采样、跨步缓存与分辨率策略。
fn f_items(cfg: &CapabilityConfig) -> Vec<CapabilityItem> {
    let mut items: Vec<CapabilityItem> = Vec::new();
    let mut push = |selected: Option<&'static str>,
                    unselected_reason: Option<&'static str>,
                    id: &'static str,
                    name: &'static str,
                    dependency: &'static str| {
        items.push(host_item(id, name, selected, unselected_reason, dependency));
    };
    push(
        if cfg.turbo_active {
            Some("Turbo 4/8 步预设（绑定家族/sigma/强度/引导/求解器，随配置）")
        } else {
            None
        },
        Some("Turbo 预设默认关闭（均匀网格基线；4 步 Turbo 未标定，默认关闭）"),
        "F01",
        "Turbo 4/8 步预设",
        "Turbo 四适配器（各 208 对已对照，4/4/8/4 步）；蒸馏 σ 网格 / 强制时间点 / 引导强度：依赖未采集（待在目标机验证）；当前实现为均匀网格对照基线，不得宣称与目标机等价",
    );
    push(
        if cfg.multistep_active {
            Some("res_multistep 对照路径（随配置）")
        } else {
            None
        },
        Some("默认单步 Euler 基线（对照路径未启用）"),
        "F02",
        "多步求解器对照",
        "无外部依赖（主机侧求解器；闭式仿射场对照解析解与 Euler，测试误差目标约 1e-6）；同质量真实模型对照待在目标机验证（benches/sampling.rs 入口）",
    );
    push(
        if cfg.distill_grid_active {
            Some("显式蒸馏网格（双路 shift 映射，随配置）")
        } else {
            None
        },
        Some("默认均匀网格（蒸馏网格与强制时间点未采集，待在目标机验证）"),
        "F03",
        "非均匀保留时间点",
        "无外部依赖（显式蒸馏网格或双路 shift 映射；端点 1→0、严格单调递减；拒绝跳过适配器强制时间点）；四款 Turbo 蒸馏网格未采集（待在目标机验证）",
    );
    push(
        if cfg.modulation_gate_enabled {
            Some("调制输入变化累计门控（阈值外置，随配置）")
        } else {
            None
        },
        Some("默认关闭（H3 阈值未采集、未标定；当前实现永不跳过，测试验证）"),
        "F04",
        "调制变化门控",
        "H3 阈值按本项目单独采集和拟合（未标定，待在目标机验证；不得直接抄用其他模型系数）；ResidualCache（步号 + 条件代次键）已可用",
    );
    push(
        if cfg.first_block_active {
            Some("First Block Cache（四卡统一决策钩子，随配置）")
        } else {
            None
        },
        Some("默认全重算（跳过阈值未标定，待在目标机验证；四卡统一决策钩子已就位）"),
        "F05",
        "First Block Cache",
        "跳过阈值未标定（待在目标机验证）；决策量须在进入任何归约前由四卡得到一致值（DecisionHook 纯函数、Sync）；跳步后 reduction id 单调（可间断）",
    );
    push(
        if cfg.block_group != BlockGroupConfig::no_cache() {
            Some("块组残差缓存（前后保留 + 刷新间隔 + 连续命中上限，随配置）")
        } else {
            None
        },
        Some("默认无复用（每步刷新；参数外置、未标定，待在目标机验证）"),
        "F06",
        "块组残差缓存",
        "全部参数外置（前后保留层数、刷新间隔、最大连续命中、字节上限；未标定，待在目标机验证）；超限淘汰按 ByteBudget 纪律",
    );
    push(
        if cfg.seer_active {
            Some("低阶差分外推（真实 σ 间隔，随配置）")
        } else {
            None
        },
        Some("默认全刷新（步长/残差阈值未标定，待在目标机验证）"),
        "F07",
        "特征外推",
        "ratio_limit/residual_limit 未标定（待在目标机验证）；真实 σ 间隔低阶差分；历史不足/步长突变/不稳定触发完整前向刷新",
    );
    push(
        if cfg.cfg_plan.is_dual() {
            Some("正负 CFG 两路（批量/分段计划，随配置）")
        } else {
            None
        },
        Some("默认单路（BasicGuider 不创建负分支；两路仅在强度 > 1 且存在负条件时）"),
        "F08",
        "CFG 两路计划",
        "无外部依赖（两路条件与缓存隔离 BranchKey/CfgCache 已就位；跨分支查询恒未命中）；实际批量前向接引擎（待在目标机验证）",
    );
    push(
        if cfg.upscale_active {
            Some("3D latent upscaler（catalog 6 号，3×，随配置）")
        } else {
            None
        },
        Some("默认直接目标分辨率生成（初次单独对照；生产 FP16 在 sm70 侧，待在目标机验证）"),
        "F09",
        "3D latent upscaler",
        "6 号 safetensors（322 张量 / 690,560,432 字节，对照 catalog）；缺口 F09-1/2/3（块内组合、mean·std 统计、3× 与插值语义）待对照 LBH 源码（待在目标机验证）；主机参考在默认构建可用",
    );
    push(
        if cfg.windowed_active {
            Some("长视频分窗生成（滑动窗 + 噪声全局索引 + 线性斜坡融合，随配置）")
        } else {
            None
        },
        Some("默认关闭（初次单独对照；`--window` 显式开启，多窗重叠须 ≡ 2 (mod 5)）"),
        "F10",
        "长视频分窗生成",
        "无外部依赖（主机侧规划/融合/连续性 + 声画同步报告在 `pipeline::window`，13 项测试 + benches/window.rs）；真实长视频条件时序对齐与数值对照待在目标机验证；长视频计划-预算对账在默认构建可用",
    );
    items
}

/// 报告头部：构建形态 + 选择依据（随配置）+ 诚实规则注记。
fn build_header(cfg: &CapabilityConfig) -> String {
    let build = if cfg!(feature = "sm70") {
        "sm70（GPU 路径已编译；实际运行、显存与数值仍待在目标机验证）"
    } else {
        "default（仅主机侧；sm70 feature 未启用）"
    };
    let attention = match cfg.attention {
        AttentionBackend::Dense => "Dense".to_owned(),
        AttentionBackend::Flash => "Flash".to_owned(),
        AttentionBackend::SplitKv { segments } => format!("SplitKv({segments})"),
    };
    let comm = match cfg.comm_backend {
        CommBackend::LocalP2p => "LocalP2p",
        CommBackend::Nccl => "Nccl",
    };
    let reduction = match cfg.reduction {
        ReductionMode::WholeSegment => "WholeSegment(B02)",
        ReductionMode::Chunked(_) => "Chunked(C03)",
        ReductionMode::RsAg => "RsAg(C04)",
        ReductionMode::SeqParallel => "SeqParallel(C05)",
    };
    let latent = match cfg.latent_mode {
        LatentMode::HostPack => "HostPack",
        LatentMode::GpuResident => "GpuResident(C08)",
    };
    let sparse = match &cfg.sparse.method {
        None => "off".to_owned(),
        Some(SparseMethod::Sol { tau }) => format!("Sol(tau={tau})"),
        Some(SparseMethod::Sla { .. }) => "Sla".to_owned(),
        Some(SparseMethod::Window { .. }) => "Window".to_owned(),
        Some(SparseMethod::TopK { .. }) => "TopK".to_owned(),
        Some(SparseMethod::Mass { .. }) => "Mass".to_owned(),
        Some(SparseMethod::Vsa { sparsity, gated }) => {
            format!("Vsa(sparsity={sparsity},gated={gated})")
        }
        Some(SparseMethod::Veda {
            sparsity,
            reference_sparsity,
        }) => {
            format!("Veda(sparsity={sparsity},reference_sparsity={reference_sparsity})")
        }
    };
    let mount = match cfg.lora_mount {
        MountChoice::Fused => "Fused(D06)",
        MountChoice::DualGemm => "DualGemm(D07)",
    };
    format!(
        "构建：{build}\n\
         选择依据（随配置）：attention={attention}, comm={comm}, reduction={reduction}, latent={latent}, ring_kv={}, graphs={}, sparse={sparse}, turbo={}, mount={mount}\n\
         诚实注记：主机无法验证的 GPU 事实（NVLink、NCCL 库、cuBLASLt、真实显存、内核数值）一律报告为“依赖尚未验证”，不冒充已验证。\n",
        if cfg.ring_kv { "on" } else { "off" },
        if cfg.graphs { "on" } else { "off" },
        if cfg.turbo_active { "on" } else { "off" },
    )
}
