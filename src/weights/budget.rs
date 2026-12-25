//! 峰值估算。
//!
//! `Budget::estimate` 逐 rank 汇总常驻、临时、通信、库工作区和安全余量，
//! 列出未知项。禁止查询其他用户进程，预算不得当作显存占用检查。
//!
//! 临时阶段均为 FP16，`tokens` 为打包序列总行数 T（各阶段按 T 上界估算）：
//!
//! - `load`：最大每卡张量的两倍；
//! - `refiner`：hidden + 本地 QKV×2（融合缓冲与 Q/K/V 三数组同时存在）+
//!   注意力输出 + 本地 fc1（refiner 实际只跑文本行，按 T 上界）；
//! - `attention`：hidden + 本地 QKV×2 + 注意力输出。K/V 保留完整序列，
//!   完整分数矩阵（T²×本地头数）禁止生成；
//! - `ffn`：hidden（SUM 归约缓冲）+ 本地 fc1；按行切块可降低此峰值；
//! - `output`：hidden + 视频特征行 + 音频通道行（只选目标段，按 T 上界）。
//!
//! $$B_{peak}=B_{resident}+\max_{p}\sum_{i\in live(p)}B_i+B_{comm}+B_{reserve}$$
//!
//! 库开销（NCCL/cuBLAS 工作区）待在目标机测量，单列为未知项，不计入 `peak`。
//!
//! 真实规格对账：`REF2VA_CATALOG` 转录 catalog/v100.json 的 2 号
//! Ref2VA schema（532 张量，按层归并形状×数量），`catalog_resident` 逐
//! 张量计算每卡 FP16 常驻（主干/refiner 大矩阵按 TP4 分片、其余复制、
//! 16 字节对齐），与 catalog/v100.json 的 9.467 GiB/卡估值对账。

use crate::error::{Error, Result};
use crate::weights::header::DType;
use crate::weights::shard::ShardPlan;

/// 预留量初值，可按测量调整。
pub const RESERVE_BYTES: usize = 1 << 30;

/// 单 rank 的显存预算。所有值单位为字节。
#[derive(Clone, Debug, PartialEq)]
pub struct Budget {
    /// 每卡常驻权重（FP16、16 字节对齐）。
    pub resident: usize,
    /// 其中主干四层大矩阵。
    pub resident_main: usize,
    /// 其中复制张量。
    pub resident_replicated: usize,
    /// 其中未分类张量（单列，禁止计为零）。
    pub resident_unclassified: usize,
    /// 各临时阶段峰值：(阶段名, 字节)。
    pub phases: Vec<(&'static str, usize)>,
    /// 额外通信缓冲；原地 SUM 不额外占位，NCCL 内部计入库开销。
    pub comm: usize,
    /// 库工作区；待在目标机测量，恒为 0 并列入 unknown。
    pub library: usize,
    /// 安全余量。
    pub reserve: usize,
    /// peak = resident + max(阶段) + comm + reserve。
    pub peak: usize,
    /// 待在目标机测量项。
    pub unknown: Vec<String>,
}

impl Budget {
    /// 由分片方案估算单 rank 预算。`tokens` 为打包序列总行数。
    pub fn estimate(plan: &ShardPlan, tokens: usize) -> Self {
        let hidden = plan.spec.hidden;
        let inner = plan.spec.inner;
        let ffn = plan.spec.ffn;
        let two = |elements: usize| elements * 2;

        let hidden_bytes = two(tokens * hidden);
        let local_qkv_bytes = two(tokens * 3 * inner / plan.ranks);
        let attention_out_bytes = two(tokens * inner / plan.ranks);
        let local_fc1_bytes = two(tokens * 2 * ffn / plan.ranks);

        let max_shard = plan
            .shards
            .iter()
            .map(|shard| shard.per_rank_bytes)
            .max()
            .unwrap_or(0);

        let output_bytes = hidden_bytes
            + two(tokens * plan.spec.video_patch_features())
            + two(tokens * plan.spec.audio_channels);
        let refiner_bytes =
            hidden_bytes + 2 * local_qkv_bytes + attention_out_bytes + local_fc1_bytes;
        let attention_bytes = hidden_bytes + 2 * local_qkv_bytes + attention_out_bytes;
        let ffn_bytes = hidden_bytes + local_fc1_bytes;

        let phases = vec![
            ("load", 2 * max_shard),
            ("refiner", refiner_bytes),
            ("attention", attention_bytes),
            ("ffn", ffn_bytes),
            ("output", output_bytes),
        ];
        let max_phase = phases.iter().map(|(_, bytes)| *bytes).max().unwrap_or(0);
        let comm = 0;
        let peak = plan.per_rank_weight_bytes + max_phase + comm + RESERVE_BYTES;

        Self {
            resident: plan.per_rank_weight_bytes,
            resident_main: plan.per_rank_main_bytes,
            resident_replicated: plan.per_rank_replicated_bytes,
            resident_unclassified: plan.per_rank_unclassified_bytes,
            phases,
            comm,
            library: 0,
            reserve: RESERVE_BYTES,
            peak,
            unknown: vec![
                "NCCL/cuBLAS 库工作区待在目标机测量".to_owned(),
                "load 双缓冲大小以目标机装载测量为准".to_owned(),
            ],
        }
    }
}

/// 真实规格张量条目（转录自 catalog/v100.json 2 号 Ref2VA schema，
/// 532 张量，按层归并形状×数量；`#` 为层号占位）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogEntry {
    /// 模式键（无前缀；`blocks.#.` → 主干 0..49，`token_refiner.blocks.#.`
    /// → refiner 0..1）。
    pub pattern: &'static str,
    pub dtype: DType,
    /// 行主序形状。
    pub shape: &'static [usize],
    /// 该模式的张量数。
    pub count: usize,
}

/// 2 号 Ref2VA（minimax_h3_ref2va_pruned_bf16.safetensors，37.463 GiB，
/// 532 张量；文件名标 BF16，实际 F32×10、BF16×420、F16×102 混合）。
pub const REF2VA_CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        pattern: "adaln_t_table",
        dtype: DType::F32,
        shape: &[1025, 8],
        count: 1,
    },
    CatalogEntry {
        pattern: "audio_patch_proj.bias",
        dtype: DType::F32,
        shape: &[5376],
        count: 1,
    },
    CatalogEntry {
        pattern: "audio_patch_proj.weight",
        dtype: DType::F32,
        shape: &[5376, 32],
        count: 1,
    },
    CatalogEntry {
        pattern: "blocks.#.adaln_proj.linear.bias",
        dtype: DType::F16,
        shape: &[96768],
        count: 50,
    },
    CatalogEntry {
        pattern: "blocks.#.adaln_proj.linear.weight",
        dtype: DType::F16,
        shape: &[96768, 8],
        count: 50,
    },
    CatalogEntry {
        pattern: "blocks.#.attn.k_norm.weight",
        dtype: DType::BF16,
        shape: &[128],
        count: 50,
    },
    CatalogEntry {
        pattern: "blocks.#.attn.q_norm.weight",
        dtype: DType::BF16,
        shape: &[128],
        count: 50,
    },
    CatalogEntry {
        pattern: "blocks.#.attn.out_proj.weight",
        dtype: DType::BF16,
        shape: &[5376, 7168],
        count: 50,
    },
    CatalogEntry {
        pattern: "blocks.#.attn.qkv_proj.weight",
        dtype: DType::BF16,
        shape: &[21504, 5376],
        count: 50,
    },
    CatalogEntry {
        pattern: "blocks.#.mlp.fc1.weight",
        dtype: DType::BF16,
        shape: &[28672, 5376],
        count: 50,
    },
    CatalogEntry {
        pattern: "blocks.#.mlp.fc2.weight",
        dtype: DType::BF16,
        shape: &[5376, 14336],
        count: 50,
    },
    CatalogEntry {
        pattern: "blocks.#.norm1.weight",
        dtype: DType::BF16,
        shape: &[5376],
        count: 50,
    },
    CatalogEntry {
        pattern: "blocks.#.norm2.weight",
        dtype: DType::BF16,
        shape: &[5376],
        count: 50,
    },
    CatalogEntry {
        pattern: "condition_proj.bias",
        dtype: DType::BF16,
        shape: &[5376],
        count: 1,
    },
    CatalogEntry {
        pattern: "condition_proj.weight",
        dtype: DType::BF16,
        shape: &[5376, 5120],
        count: 1,
    },
    CatalogEntry {
        pattern: "final_layer.adaln_proj.linear.bias",
        dtype: DType::F16,
        shape: &[10752],
        count: 1,
    },
    CatalogEntry {
        pattern: "final_layer.adaln_proj.linear.weight",
        dtype: DType::F16,
        shape: &[10752, 8],
        count: 1,
    },
    CatalogEntry {
        pattern: "final_layer.audio_out.bias",
        dtype: DType::F32,
        shape: &[32],
        count: 1,
    },
    CatalogEntry {
        pattern: "final_layer.audio_out.weight",
        dtype: DType::F32,
        shape: &[32, 5376],
        count: 1,
    },
    CatalogEntry {
        pattern: "final_layer.norm.weight",
        dtype: DType::BF16,
        shape: &[5376],
        count: 1,
    },
    CatalogEntry {
        pattern: "final_layer.video_out.bias",
        dtype: DType::F32,
        shape: &[96],
        count: 1,
    },
    CatalogEntry {
        pattern: "final_layer.video_out.weight",
        dtype: DType::F32,
        shape: &[96, 5376],
        count: 1,
    },
    CatalogEntry {
        pattern: "rope.inv_freq",
        dtype: DType::F32,
        shape: &[16],
        count: 1,
    },
    CatalogEntry {
        pattern: "token_refiner.blocks.#.attn.k_norm.weight",
        dtype: DType::BF16,
        shape: &[128],
        count: 2,
    },
    CatalogEntry {
        pattern: "token_refiner.blocks.#.attn.q_norm.weight",
        dtype: DType::BF16,
        shape: &[128],
        count: 2,
    },
    CatalogEntry {
        pattern: "token_refiner.blocks.#.attn.out_proj.weight",
        dtype: DType::BF16,
        shape: &[5376, 7168],
        count: 2,
    },
    CatalogEntry {
        pattern: "token_refiner.blocks.#.attn.qkv_proj.weight",
        dtype: DType::BF16,
        shape: &[21504, 5376],
        count: 2,
    },
    CatalogEntry {
        pattern: "token_refiner.blocks.#.mlp.fc1.weight",
        dtype: DType::BF16,
        shape: &[28672, 5376],
        count: 2,
    },
    CatalogEntry {
        pattern: "token_refiner.blocks.#.mlp.fc2.weight",
        dtype: DType::BF16,
        shape: &[5376, 14336],
        count: 2,
    },
    CatalogEntry {
        pattern: "token_refiner.blocks.#.norm1.weight",
        dtype: DType::BF16,
        shape: &[5376],
        count: 2,
    },
    CatalogEntry {
        pattern: "token_refiner.blocks.#.norm2.weight",
        dtype: DType::BF16,
        shape: &[5376],
        count: 2,
    },
    CatalogEntry {
        pattern: "token_refiner.final_norm.weight",
        dtype: DType::BF16,
        shape: &[5376],
        count: 1,
    },
    CatalogEntry {
        pattern: "video_patch_proj.bias",
        dtype: DType::F32,
        shape: &[5376],
        count: 1,
    },
    CatalogEntry {
        pattern: "video_patch_proj.weight",
        dtype: DType::F32,
        shape: &[5376, 96],
        count: 1,
    },
];

/// TP4 大矩阵分片规则（与 TP4 规则、shard.rs 一致）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BigRule {
    /// qkv（3 段）/fc1（2 段）：每卡取 rows/4 行。
    RowSplit,
    /// out_proj/fc2：每卡全行、取 cols/4 列。
    ColSplit,
}

impl CatalogEntry {
    /// 是否主干/refiner 大矩阵及其 TP4 分片规则；其余张量（复制）为 None。
    pub fn big_rule(&self) -> Option<BigRule> {
        let in_block = self.pattern.starts_with("blocks.#.")
            || self.pattern.starts_with("token_refiner.blocks.#.");
        if !in_block {
            return None;
        }
        match self.pattern {
            p if p.ends_with("attn.qkv_proj.weight") || p.ends_with("mlp.fc1.weight") => {
                Some(BigRule::RowSplit)
            }
            p if p.ends_with("attn.out_proj.weight") || p.ends_with("mlp.fc2.weight") => {
                Some(BigRule::ColSplit)
            }
            _ => None,
        }
    }

    /// 是否 refiner 张量。
    pub fn is_refiner(&self) -> bool {
        self.pattern.starts_with("token_refiner.")
    }

    /// 单实例元素数（受检乘法）。
    pub fn elements(&self) -> Option<usize> {
        self.shape
            .iter()
            .try_fold(1usize, |total, &dimension| total.checked_mul(dimension))
    }
}

/// 真实规格表的每卡 FP16 常驻账目（字节）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogResident {
    /// 主干大矩阵（TP4 分片）。
    pub main: usize,
    /// refiner 大矩阵（TP4 分片）。
    pub refiner: usize,
    /// 复制张量（Norm、AdaLN、输入输出投影、位置表等）。
    pub replicated: usize,
    /// main + refiner + replicated。
    pub total: usize,
}

fn align16(bytes: usize) -> usize {
    (bytes + 15) & !15
}

/// 大矩阵每卡元素数。
///
/// 错误条件：形状不是 2 维；行分片行数不能被 4 整除 / 列分片列数不能被
/// 4 整除（Spec，带张量模式）。
fn big_per_rank_elements(shape: &[usize], rule: BigRule, pattern: &str) -> Result<usize> {
    let [rows, cols] = shape else {
        return Err(Error::spec(format!(
            "{pattern} 大矩阵形状应为 2 维，实际 {shape:?}"
        )));
    };
    match rule {
        BigRule::RowSplit => {
            if rows % 4 != 0 {
                return Err(Error::spec(format!(
                    "{pattern} 行数 {rows} 不能被 4 整除（段行分片）"
                )));
            }
            Ok(rows / 4 * cols)
        }
        BigRule::ColSplit => {
            if cols % 4 != 0 {
                return Err(Error::spec(format!(
                    "{pattern} 列数 {cols} 不能被 4 整除（列分片）"
                )));
            }
            Ok(rows * cols / 4)
        }
    }
}

/// 由真实规格表计算每卡 FP16 常驻字节（16 字节对齐，与 shard.rs 一致）：
///
/// $$B_{resident}=\sum_{\text{大矩阵}}\mathrm{align}_{16}\!\left(\tfrac{1}{4}nk\cdot 2\right)\cdot c
/// +\sum_{\text{复制}}\mathrm{align}_{16}(n\cdot 2)\cdot c$$
///
/// 错误条件：形状之积溢出、大矩阵分片不整除（Spec）。
pub fn catalog_resident(entries: &[CatalogEntry]) -> Result<CatalogResident> {
    let mut main = 0usize;
    let mut refiner = 0usize;
    let mut replicated = 0usize;
    for entry in entries {
        let elements = entry
            .elements()
            .ok_or_else(|| Error::spec(format!("{} 形状之积溢出", entry.pattern)))?;
        match entry.big_rule() {
            Some(rule) => {
                let per_rank = big_per_rank_elements(entry.shape, rule, entry.pattern)?;
                let bytes = align16(per_rank * 2) * entry.count;
                if entry.is_refiner() {
                    refiner += bytes;
                } else {
                    main += bytes;
                }
            }
            None => {
                replicated += align16(elements * 2) * entry.count;
            }
        }
    }
    let total = main + refiner + replicated;
    Ok(CatalogResident {
        main,
        refiner,
        replicated,
        total,
    })
}

/// catalog/v100.json 2 号目标 FP16 估值：9.467 GiB/卡
/// 通信、激活与库工作区；原 8.972 GiB 仅覆盖 50 层大矩阵）。
pub const REF2VA_ESTIMATE_GIB: f64 = 9.467;

/// 视频解码 tile 参数（生成管线 解码与输出：256 像素空间 tile、
/// 7 latent 时间片；空间压缩 16 → tile = 16×16 latent 像素）。
pub const DECODE_TILE_LATENT_PX: usize = 16;
pub const DECODE_TILE_LATENT_SLICES: usize = 7;

/// 一个 256px 空间 tile × 7 latent 时间片 × 24 通道 FP16 的字节数：
/// $16 \cdot 16 \cdot 7 \cdot 24 \cdot 2 = 86,016$。
pub const DECODE_TILE_BYTES: usize =
    DECODE_TILE_LATENT_PX * DECODE_TILE_LATENT_PX * DECODE_TILE_LATENT_SLICES * 24 * 2;

/// 按用户显存预算选择块长的输入。
///
/// 形状/布局：纯数值（字节/行数）。单位：字节、token 行。
/// 所有权：值类型。
/// 错误条件：`choose` 内校验（tokens/hidden/inner/ffn/ranks 为 0、
/// 碎片系数越界、预算不足）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockBudget {
    /// 打包序列总行数 T。
    pub tokens: usize,
    pub hidden: usize,
    pub inner: usize,
    pub ffn: usize,
    /// TP rank 数（4）。
    pub ranks: usize,
    /// 视频 latent 网格高/宽（tile 数用）。
    pub latent_h: usize,
    pub latent_w: usize,
    /// 碎片系数 $\kappa \in [0, 1]$（可配，默认 0.10）：
    /// $\text{frag} = \lceil \kappa \cdot B_{\text{base}} \rceil$。
    pub fragmentation_coeff: f64,
}

impl BlockBudget {
    /// 碎片系数默认 0.10。
    pub fn new(
        tokens: usize,
        hidden: usize,
        inner: usize,
        ffn: usize,
        ranks: usize,
        latent_h: usize,
        latent_w: usize,
    ) -> Self {
        Self {
            tokens,
            hidden,
            inner,
            ffn,
            ranks,
            latent_h,
            latent_w,
            fragmentation_coeff: 0.10,
        }
    }
}

/// 块长选择结果。
///
/// 形状/布局：token 行数。单位：行。
/// 所有权：值类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkChoices {
    /// FFN token 块长（含尾块由 `FfnChunkPlan` 展开）。
    pub ffn_chunk: usize,
    /// 注意力查询块长。
    pub attn_query_chunk: usize,
    /// 视频解码空间 tile 数 $\lceil h/16 \rceil \cdot \lceil w/16 \rceil$。
    pub tiles: usize,
}

/// 预算明细。
///
/// 单位：字节。
/// 形状/布局：`estimated` 为 (阶段名, 预估峰值字节) 列表。
/// 所有权：值类型。
#[derive(Clone, Debug, PartialEq)]
pub struct BudgetBreakdown {
    /// 常驻权重（`Budget::resident`）。
    pub resident: usize,
    /// 引用素材（条件 latent/投影，主机侧常驻 + GPU 侧注入）。
    pub reference_media: usize,
    /// 通信缓冲。
    pub comm: usize,
    /// 加载峰值（双缓冲暂存）。
    pub load_peak: usize,
    /// 碎片（系数 × 基础固定项）。
    pub fragmentation: usize,
    /// 库空间（unknown，单列；调用方估算）。
    pub library_space: usize,
    /// fixed = resident + reference_media + comm + load_peak +
    /// fragmentation + library_space。
    pub fixed: usize,
    /// remainder = user_budget − fixed。
    pub remainder: usize,
    /// 预估阶段水位。
    pub estimated: Vec<(&'static str, usize)>,
    /// 各阶段预估峰值的最大值（arena 一次性分配量下界）。
    pub estimated_peak: usize,
    /// 实际水位。
    pub actual: Option<usize>,
    /// 待在目标机测量项。
    pub unknown: Vec<String>,
}

impl BlockBudget {
    /// 按用户显存预算选择块长。
    ///
    /// 公式
    /// - $\text{hidden}_b = 2 T \cdot \text{hidden}$；
    /// - 本地 QKV $\text{qkv}_b = 2 T \cdot 3\,\text{inner}/r$；
    /// - 基础固定项 $B_{\text{base}} = \text{resident} + \text{reference}
    ///   + \text{comm} + \text{load\_peak}$；
    /// - 碎片 $\text{frag} = \lceil \kappa \cdot B_{\text{base}} \rceil$；
    /// - $\text{fixed} = B_{\text{base}} + \text{frag} + \text{library}$；
    /// - 余量 $R = \text{user\_budget} - \text{fixed}$；
    /// - 注意力
    ///   $\text{attn}(a) = \max(2\,\text{qkv}_b,\ \text{qkv}_b + 2 a
    ///   \cdot \text{inner}/r) + \text{hidden}_b$；
    /// - FFN
    ///   $\text{ffn}(c) = 2\,\text{hidden}_b + c \cdot
    ///   (4\,\text{ffn} + 2\,\text{ffn})/r$；
    /// - tile 峰值 $\text{tile}(t) = t \cdot \text{DECODE\_TILE\_BYTES}$。
    ///
    /// 选择：$c = \lfloor (R - 2\,\text{hidden}_b) \cdot r /
    /// (6\,\text{ffn}) \rfloor$、$a = \lfloor (R - \text{hidden}_b -
    /// \text{qkv}_b) \cdot r / (2\,\text{inner}) \rfloor$，均夹到
    /// $[1, T]$；tile 数由 latent 网格定，其峰值也须 ≤ R。
    ///
    /// 预算不足时**报错**（带本次申请量、规划 fixed 与缺口），禁止删帧
    /// 降画质或静默降级。
    ///
    /// 错误条件：tokens/hidden/inner/ffn/ranks 为 0；碎片系数不在
    /// $[0,1]$ 或非有限；attention 硬门槛 $2\,\text{qkv}_b +
    /// \text{hidden}_b > R$（连 Q/K/V + hidden 都放不下）；tile 峰值
    /// 超 R；余量为负（预算不足，报告缺口）。
    pub fn choose(
        &self,
        user_budget_bytes: usize,
        resident: &Budget,
        reference_media: usize,
        comm_bytes: usize,
        load_peak: usize,
        library_space: usize,
    ) -> Result<(ChunkChoices, BudgetBreakdown)> {
        if self.tokens == 0
            || self.hidden == 0
            || self.inner == 0
            || self.ffn == 0
            || self.ranks == 0
        {
            return Err(Error::spec("BlockBudget 维度为 0"));
        }
        if !self.fragmentation_coeff.is_finite()
            || self.fragmentation_coeff < 0.0
            || self.fragmentation_coeff > 1.0
        {
            return Err(Error::spec(format!(
                "碎片系数 {} 必须在 [0, 1] 且有限",
                self.fragmentation_coeff
            )));
        }
        let r = self.ranks;
        let tokens = self.tokens;
        let hidden_b = 2 * tokens * self.hidden;
        let qkv_b = 2 * tokens * 3 * self.inner / r;

        let base = resident.resident + reference_media + comm_bytes + load_peak;
        let fragmentation = (self.fragmentation_coeff * base as f64).ceil() as usize;
        let fixed = base + fragmentation + library_space;
        if fixed > user_budget_bytes {
            let gap = fixed - user_budget_bytes;
            return Err(Error::device(format!(
                "显存预算不足：本次申请 {user_budget_bytes} 字节，规划固定项 {fixed} 字节（常驻 {} + 引用素材 {reference_media} + 通信 {comm_bytes} + 加载峰值 {load_peak} + 碎片 {fragmentation} + 库空间 {library_space}），缺口 {gap} 字节；禁止删帧或降分辨率",
                resident.resident,
            )));
        }
        let remainder = user_budget_bytes - fixed;

        // 注意力硬门槛（与查询块长无关的双计峰值）。
        let attn_hard = 2 * qkv_b + hidden_b;
        if attn_hard > remainder {
            return Err(Error::device(format!(
                "显存预算不足：注意力阶段需要 {attn_hard} 字节（hidden {hidden_b} + 本地 QKV 双计 {}），余量仅 {remainder} 字节；禁止删帧或降分辨率",
                2 * qkv_b
            )));
        }

        // tile 峰值。
        let tiles = self.latent_h.div_ceil(DECODE_TILE_LATENT_PX)
            * self.latent_w.div_ceil(DECODE_TILE_LATENT_PX);
        let tile_peak = tiles * DECODE_TILE_BYTES;
        if tile_peak > remainder {
            return Err(Error::device(format!(
                "显存预算不足：视频解码 tile 峰值 {tile_peak} 字节（{tiles} tile × {DECODE_TILE_BYTES}）超出余量 {remainder} 字节；禁止删帧或降分辨率"
            )));
        }

        // FFN 块长（计划口径：2·hidden + c·(4ffn+2ffn)/r ≤ R）。
        let per_token = (4 * self.ffn + 2 * self.ffn) / r;
        let ffn_headroom = remainder.saturating_sub(2 * hidden_b);
        let mut ffn_chunk = ffn_headroom / per_token.max(1);
        if ffn_chunk == 0 {
            ffn_chunk = 1;
        }
        if ffn_chunk > tokens {
            ffn_chunk = tokens;
        }
        // FFN 峰值必须 ≤ R（c=1 兜底后再校）。
        let ffn_peak = 2 * hidden_b + ffn_chunk * per_token;
        if ffn_peak > remainder {
            return Err(Error::device(format!(
                "显存预算不足：FFN 单块峰值 {ffn_peak} 字节超出余量 {remainder} 字节；禁止删帧或降分辨率"
            )));
        }

        // 注意力查询块长。
        let attn_headroom = remainder - hidden_b - qkv_b;
        let per_query = 2 * self.inner / r;
        let mut attn_query_chunk = attn_headroom / per_query.max(1);
        if attn_query_chunk == 0 {
            attn_query_chunk = 1;
        }
        if attn_query_chunk > tokens {
            attn_query_chunk = tokens;
        }

        let attn_peak = (2 * qkv_b).max(qkv_b + 2 * attn_query_chunk * self.inner / r) + hidden_b;
        let choices = ChunkChoices {
            ffn_chunk,
            attn_query_chunk,
            tiles,
        };
        let estimated: Vec<(&'static str, usize)> = vec![
            ("load", load_peak),
            ("attention", attn_peak),
            ("ffn", ffn_peak),
            ("decode_video", tile_peak),
        ]
        .into_iter()
        .chain(
            resident
                .phases
                .iter()
                .filter(|(n, _)| !["load", "attention", "ffn"].contains(n))
                .map(|(n, b)| (*n, *b)),
        )
        .collect();
        let estimated_peak = estimated.iter().map(|(_, b)| *b).max().unwrap_or(0);
        let breakdown = BudgetBreakdown {
            resident: resident.resident,
            reference_media,
            comm: comm_bytes,
            load_peak,
            fragmentation,
            library_space,
            fixed,
            remainder,
            estimated,
            estimated_peak,
            actual: None,
            unknown: vec![
                "NCCL/cuBLAS 库工作区待在目标机测量（library_space 为调用方估算，单列）".to_owned(),
                "实际显存水位待在目标机实测后填充（actual = None）".to_owned(),
            ],
        };
        Ok((choices, breakdown))
    }
}
