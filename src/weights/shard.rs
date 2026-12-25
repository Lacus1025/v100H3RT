//! 分片规划。
//!
//! `ShardPlan::build` 按 TP4 规则 切分：逻辑 Q/K/V 按头分三段，gate/up 按两段，
//! 行并行矩阵（out_proj、fc2）逐行取列；Norm、位置表与输入输出投影先复制。
//! 每段记录源区间与目标偏移，全部以元素计（源精度 → 卡上 FP16）。
//!
//! 每卡布局：
//! - 段行分片（qkv、fc1）：卡上按段顺序堆叠，每段 `段行数/4` 行；
//! - 列分片（out_proj、fc2）：卡上保留全部行，列取 `[rank×每卡列, (rank+1)×每卡列)`；
//! - 复制张量：每卡一份完整拷贝。
//!
//! 完整主干每层 out_proj 与 fc2 后分别原地 SUM。
//!
//! 量化与
//! - 量化张量（I8 权重 + U8 `comfy_quant` 描述 + F32 `weight_scale`）的
//!   辅助张量标 `TensorRole::QuantDescription/QuantScale`：加载时随对应
//!   权重读取并校验，不占每卡常驻账目；
//! - 装载时融合：若 checkpoint 用独立投影键（q/k/v 或 gate/up）而非
//!   融合矩阵，规划时把独立键记入 `TensorShard::fuse_from`，装载阶段按
//!   行主序段序 Q|K|V、gate|up 重排成融合矩阵；已有融合键的文件直接
//!   读（`fuse_from` 为空），禁止对已融合权重再次拆分拼接。

use std::ops::Range;

use crate::config::ModelSpec;
use crate::error::{Error, Result};
use crate::weights::header::{DType, Index};

/// TP4 逻辑 rank 数。本项目固定四卡，不做其他 rank 数规划。
pub const RANKS: usize = 4;

/// 张量在文件中的角色。
///
/// `Weight` 分配每卡 FP16 缓冲并计入常驻账目；量化辅助张量只是对应
/// I8 权重的装载输入（描述与 scale），主机侧读取，不占 GPU 常驻。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorRole {
    Weight,
    /// U8 `comfy_quant` 描述。
    QuantDescription,
    /// F32 `weight_scale` 缩放。
    QuantScale,
}

/// 分片方式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardKind {
    /// 整张量复制到每卡。
    Replicate,
    /// 每卡取连续列段（行并行，计算后原地 SUM）。
    Columns,
    /// 每段各取等行数（QKV 三段、fc1 两段）。
    SegmentedRows { segments: usize },
}

/// 一段连续元素拷贝。`src` 是全局张量（源精度）内的元素偏移，`dst` 是
/// 每卡缓冲（FP16）内的元素偏移；长度相同。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyOp {
    pub src: Range<usize>,
    pub dst: Range<usize>,
}

impl CopyOp {
    pub fn len(&self) -> usize {
        self.src.len()
    }

    pub fn is_empty(&self) -> bool {
        self.src.is_empty()
    }
}

/// 单张量的分片方案。`ops[r]` 是第 r 卡的拷贝段列表。
#[derive(Clone, Debug, PartialEq)]
pub struct TensorShard {
    /// 全局键（含统一前缀）。
    pub key: String,
    pub kind: ShardKind,
    /// 每卡逻辑形状，行主序；复制张量与全局形状相同。
    pub per_rank_shape: Vec<usize>,
    /// 每卡元素数。
    pub per_rank_elements: usize,
    /// 每卡字节数，目标精度 FP16 并按 16 字节对齐。
    pub per_rank_bytes: usize,
    pub ops: Vec<Vec<CopyOp>>,
    /// 未分类张量：默认复制，报告中单列，禁止计为零。
    pub unclassified: bool,
    /// 张量角色（见 TensorRole）。
    pub role: TensorRole,
    /// 装载时融合：独立投影键列表（段序，Q|K|V 或 gate|up）；
    /// 空 = 直接读融合键，装载时不做重排。
    pub fuse_from: Vec<String>,
}

/// 全权重集的每卡分片方案。四卡字节数相同（对称分片）。
#[derive(Clone, Debug, PartialEq)]
pub struct ShardPlan {
    pub spec: ModelSpec,
    pub ranks: usize,
    pub shards: Vec<TensorShard>,
    /// 每卡常驻权重字节（FP16、对齐后累加）。
    pub per_rank_weight_bytes: usize,
    /// 其中主干四层大矩阵（qkv/out_proj/fc1/fc2 × 层数），供公式复核。
    pub per_rank_main_bytes: usize,
    /// 其中复制张量。
    pub per_rank_replicated_bytes: usize,
    /// 其中未分类张量。
    pub per_rank_unclassified_bytes: usize,
    /// 量化辅助张量（描述/scale）：只增不改的独立账目，不计入
    /// per_rank_weight_bytes（它们不是 GPU 常驻权重）。
    pub per_rank_quant_aux_bytes: usize,
}

impl ShardPlan {
    /// 构建 TP4 分片方案。
    ///
    /// 错误条件：rank 数不是 4；头数（或 FFN 宽度）不能被 4 整除；
    /// 规格中的键在索引里缺失。
    pub fn build(index: &Index, spec: &ModelSpec) -> Result<Self> {
        if RANKS != 4 {
            return Err(Error::other("分片规划只支持 4 卡"));
        }
        let path = index.path().display().to_string();
        if spec.heads % RANKS != 0 {
            return Err(Error::spec(format!(
                "头数 {} 不能被 {RANKS} 整除，无法做 TP4 分片",
                spec.heads
            ))
            .with_path(path));
        }
        if spec.ffn % RANKS != 0 {
            return Err(Error::spec(format!(
                "FFN 宽度 {} 不能被 {RANKS} 整除，无法做 TP4 分片",
                spec.ffn
            ))
            .with_path(path));
        }

        let inner = spec.inner;
        let hidden = spec.hidden;
        let ffn = spec.ffn;
        let heads_per_rank = spec.heads / RANKS;
        let inner_per_rank = heads_per_rank * spec.head_dim; // inner / RANKS
        let ffn_per_rank = ffn / RANKS;

        let mut shards = Vec::new();
        let mut main_bytes = 0usize;
        let mut replicated_bytes = 0usize;
        let mut unclassified_bytes = 0usize;

        // 主干与 refiner 的块矩阵：refiner 同构，按实际维度分片。
        // 块键要带规格前缀（样例为 weight.），与顶层键保持一致。
        for (block_prefix, is_main) in [("blocks.", true), ("token_refiner.blocks.", false)] {
            for layer in 0..if is_main {
                spec.layers
            } else {
                spec.refiner_layers
            } {
                let base = format!("{}{block_prefix}{layer}.", spec.prefix);
                let qkv_key = format!("{base}attn.qkv_proj.weight");
                let qkv_fuse = Self::independent_fuse(
                    index,
                    &base,
                    &qkv_key,
                    &[
                        "attn.q_proj.weight",
                        "attn.k_proj.weight",
                        "attn.v_proj.weight",
                    ],
                    inner,
                    hidden,
                )?;
                shards.push(Self::segmented_rows(
                    &qkv_key,
                    3,
                    inner,
                    hidden,
                    inner_per_rank,
                    qkv_fuse,
                )?);
                let out_key = format!("{base}attn.out_proj.weight");
                shards.push(Self::columns(&out_key, hidden, inner, inner_per_rank)?);
                let fc1_key = format!("{base}mlp.fc1.weight");
                // fc1 为 [2×ffn, hidden]：gate/up 各 ffn 行，段行数取 ffn。
                let fc1_fuse = Self::independent_fuse(
                    index,
                    &base,
                    &fc1_key,
                    &["mlp.gate_proj.weight", "mlp.up_proj.weight"],
                    ffn,
                    hidden,
                )?;
                shards.push(Self::segmented_rows(
                    &fc1_key,
                    2,
                    ffn,
                    hidden,
                    ffn_per_rank,
                    fc1_fuse,
                )?);
                let fc2_key = format!("{base}mlp.fc2.weight");
                shards.push(Self::columns(&fc2_key, hidden, ffn, ffn_per_rank)?);
                if is_main {
                    let per_layer = (inner_per_rank * 3 * hidden
                        + hidden * inner_per_rank
                        + ffn_per_rank * 2 * hidden
                        + hidden * ffn_per_rank)
                        * 2;
                    main_bytes += per_layer;
                }
                for relative in [
                    "attn.q_norm.weight",
                    "attn.k_norm.weight",
                    "norm1.weight",
                    "norm2.weight",
                ] {
                    let key = format!("{base}{relative}");
                    shards.push(Self::replicate(index, &key, false)?);
                }
                if is_main {
                    for relative in ["adaln_proj.linear.weight", "adaln_proj.linear.bias"] {
                        let key = format!("{base}{relative}");
                        shards.push(Self::replicate(index, &key, false)?);
                    }
                }
            }
        }

        // 顶层：先复制（输入输出投影、Norm、位置表、最终层）。
        let top = [
            "video_patch_proj.weight",
            "video_patch_proj.bias",
            "condition_proj.weight",
            "condition_proj.bias",
            "adaln_t_table",
            "rope.inv_freq",
            "token_refiner.final_norm.weight",
            "final_layer.norm.weight",
            "final_layer.adaln_proj.linear.weight",
            "final_layer.adaln_proj.linear.bias",
            "final_layer.video_out.weight",
            "final_layer.video_out.bias",
        ];
        for relative in top {
            let key = format!("{}{relative}", spec.prefix);
            shards.push(Self::replicate(index, &key, false)?);
        }
        if spec.audio_channels > 0 {
            for relative in [
                "audio_patch_proj.weight",
                "audio_patch_proj.bias",
                "final_layer.audio_out.weight",
                "final_layer.audio_out.bias",
            ] {
                let key = format!("{}{relative}", spec.prefix);
                shards.push(Self::replicate(index, &key, false)?);
            }
        }

        // 未分类张量：复制并单列。
        for key in &spec.unclassified {
            shards.push(Self::replicate(index, key, true)?);
        }

        // 角色与账目：量化辅助张量单独列，不占常驻权重字节。
        for shard in &mut shards {
            shard.role = Self::role_of(index, &shard.key);
        }
        let mut quant_aux_bytes = 0usize;
        for shard in &shards {
            if shard.role == TensorRole::Weight {
                if shard.unclassified {
                    unclassified_bytes += shard.per_rank_bytes;
                } else if shard.kind == ShardKind::Replicate {
                    replicated_bytes += shard.per_rank_bytes;
                }
            } else {
                quant_aux_bytes += shard.per_rank_bytes;
            }
        }
        let weight_bytes = shards
            .iter()
            .filter(|shard| shard.role == TensorRole::Weight)
            .map(|shard| shard.per_rank_bytes)
            .sum();

        Ok(Self {
            spec: spec.clone(),
            ranks: RANKS,
            per_rank_weight_bytes: weight_bytes,
            per_rank_main_bytes: main_bytes,
            per_rank_replicated_bytes: replicated_bytes,
            per_rank_unclassified_bytes: unclassified_bytes,
            per_rank_quant_aux_bytes: quant_aux_bytes,
            shards,
        })
    }

    /// 张量角色判定：I8 量化权重伴随 U8 `{stem}.comfy_quant` 描述与
    /// F32 `{stem}.weight_scale` 缩放（catalog 命名约定）。辅助张量只在
    /// 装载阶段读取并校验，不占每卡常驻账目。
    fn role_of(index: &Index, key: &str) -> TensorRole {
        let Some(info) = index.get(key) else {
            return TensorRole::Weight;
        };
        if info.dtype == DType::U8 && key.ends_with(".comfy_quant") {
            return TensorRole::QuantDescription;
        }
        if info.dtype == DType::F32 && key.ends_with(".weight_scale") {
            let stem = &key[..key.len() - "_scale".len()];
            if index
                .get(stem)
                .is_some_and(|weight| weight.dtype == DType::I8)
            {
                return TensorRole::QuantScale;
            }
        }
        TensorRole::Weight
    }

    /// 独立投影 → 装载时融合。
    ///
    /// 融合键存在 → 返回空列表（直接读，禁止再拆再拼）；融合键缺失但
    /// 独立键（q/k/v 或 gate/up，同 `rows×cols`、F32/F16/BF16）齐全 →
    /// 返回目标段序的键列表，装载阶段重排；独立键不齐 → 报第一个缺失
    /// 的独立键（MissingKey）。
    fn independent_fuse(
        index: &Index,
        base: &str,
        fused_key: &str,
        parts: &[&str],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<String>> {
        if index.get(fused_key).is_some() {
            return Ok(Vec::new());
        }
        for part in parts {
            let key = format!("{base}{part}");
            match index.get(&key) {
                None => {
                    return Err(Error::missing_key(key.clone())
                        .with_path(index.path().display().to_string()));
                }
                Some(info) => {
                    if info.shape != vec![rows, cols] {
                        return Err(Error::shape(format!(
                            "{key} 期望 [{rows}, {cols}]（独立投影），实际 {:?}",
                            info.shape
                        ))
                        .with_key(key)
                        .with_path(index.path().display().to_string()));
                    }
                }
            }
        }
        Ok(parts.iter().map(|part| format!("{base}{part}")).collect())
    }

    /// 段行分片：全局 `[segments×段行数, cols]`，每卡每段 `rows_per_rank` 行，
    /// 卡上按段顺序堆叠为 `[segments×rows_per_rank, cols]`。
    fn segmented_rows(
        key: &str,
        segments: usize,
        segment_rows: usize,
        cols: usize,
        rows_per_rank: usize,
        fuse_from: Vec<String>,
    ) -> Result<TensorShard> {
        if segment_rows % RANKS != 0 || rows_per_rank * RANKS != segment_rows {
            return Err(Error::spec(format!(
                "{key} 段行数 {segment_rows} 不能被 {RANKS} 整除"
            )));
        }
        let per_rank_rows = segments * rows_per_rank;
        let per_rank_elements = per_rank_rows * cols;
        let mut ops = Vec::with_capacity(RANKS);
        for rank in 0..RANKS {
            let mut rank_ops = Vec::with_capacity(segments);
            for segment in 0..segments {
                let src_start = (segment * segment_rows + rank * rows_per_rank) * cols;
                let dst_start = (segment * rows_per_rank) * cols;
                let len = rows_per_rank * cols;
                rank_ops.push(CopyOp {
                    src: src_start..src_start + len,
                    dst: dst_start..dst_start + len,
                });
            }
            ops.push(rank_ops);
        }
        Ok(TensorShard {
            key: key.to_owned(),
            kind: ShardKind::SegmentedRows { segments },
            per_rank_shape: vec![per_rank_rows, cols],
            per_rank_elements,
            per_rank_bytes: Self::fp16_aligned(per_rank_elements),
            ops,
            unclassified: false,
            role: TensorRole::Weight,
            fuse_from,
        })
    }

    /// 列分片：全局 `[rows, cols]`，每卡全行、列段 `[rank×cols_per_rank, …)`，
    /// 卡上形状 `[rows, cols_per_rank]`。每行一段拷贝。
    fn columns(key: &str, rows: usize, cols: usize, cols_per_rank: usize) -> Result<TensorShard> {
        if cols % RANKS != 0 || cols_per_rank * RANKS != cols {
            return Err(Error::spec(format!(
                "{key} 列数 {cols} 不能被 {RANKS} 整除"
            )));
        }
        let per_rank_elements = rows * cols_per_rank;
        let mut ops = Vec::with_capacity(RANKS);
        for rank in 0..RANKS {
            let mut rank_ops = Vec::with_capacity(rows);
            for row in 0..rows {
                let src_start = row * cols + rank * cols_per_rank;
                let dst_start = row * cols_per_rank;
                rank_ops.push(CopyOp {
                    src: src_start..src_start + cols_per_rank,
                    dst: dst_start..dst_start + cols_per_rank,
                });
            }
            ops.push(rank_ops);
        }
        Ok(TensorShard {
            key: key.to_owned(),
            kind: ShardKind::Columns,
            per_rank_shape: vec![rows, cols_per_rank],
            per_rank_elements,
            per_rank_bytes: Self::fp16_aligned(per_rank_elements),
            ops,
            unclassified: false,
            role: TensorRole::Weight,
            fuse_from: Vec::new(),
        })
    }

    fn replicate(index: &Index, key: &str, unclassified: bool) -> Result<TensorShard> {
        let info = index
            .get(key)
            .ok_or_else(|| Error::missing_key(key).with_path(index.path().display().to_string()))?;
        let elements = info.element_count();
        let mut ops = Vec::with_capacity(RANKS);
        for _ in 0..RANKS {
            ops.push(vec![CopyOp {
                src: 0..elements,
                dst: 0..elements,
            }]);
        }
        Ok(TensorShard {
            key: key.to_owned(),
            kind: ShardKind::Replicate,
            per_rank_shape: info.shape.clone(),
            per_rank_elements: elements,
            per_rank_bytes: Self::fp16_aligned(elements),
            ops,
            unclassified,
            role: TensorRole::Weight,
            fuse_from: Vec::new(),
        })
    }

    fn fp16_aligned(elements: usize) -> usize {
        (elements * 2 + 15) & !15
    }

    pub fn get(&self, key: &str) -> Option<&TensorShard> {
        self.shards.iter().find(|shard| shard.key == key)
    }
}
