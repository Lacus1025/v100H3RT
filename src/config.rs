//! 模型规格。
//!
//! `ModelSpec::from_header` 只由权重头推导，不读数据区：先剥离统一前缀
//! （样例为 `weight.`），再按 模型契约 推断维度，核对层号连续与每层形状一致。
//! `diagnostics` 供 inspect 展示；`check_sample` 是 sample 路径的拒绝条件。

use std::collections::HashSet;

use crate::error::{Error, Result};
use crate::weights::header::{DType, Index};

/// 归一化 epsilon，模型契约 固定 1e-5。
pub const NORM_EPS: f32 = 1e-5;
/// 视频 latent 按 1×2×2 打包，每通道 4 个特征。
pub const PATCH_AREA: usize = 4;

/// 从权重头推导的模型规格。所有维度都是元素数，不含精度。
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSpec {
    /// 已剥离的统一前缀，如 `weight.`。
    pub prefix: String,
    /// 隐藏宽度，主干各层的行向量宽度。
    pub hidden: usize,
    /// 注意力头数。
    pub heads: usize,
    /// 每头维度。
    pub head_dim: usize,
    /// 注意力内维 heads × head_dim；qkv/out_proj 用它，可与 hidden 不同。
    pub inner: usize,
    /// FFN 中间宽度；fc1 输出为两倍。
    pub ffn: usize,
    /// 主干层数。
    pub layers: usize,
    /// 文本 refiner 层数。
    pub refiner_layers: usize,
    /// 文本条件宽度。
    pub text_dim: usize,
    /// 视频 latent 通道数。
    pub video_channels: usize,
    /// 音频 latent 通道数，0 表示权重里没有音频分支。
    pub audio_channels: usize,
    /// adaln_t_table 行数，覆盖 t ∈ [0, 1]。
    pub adaln_grid: usize,
    /// 时间嵌入坐标宽度。
    pub adaln_rank: usize,
    /// 每轴 RoPE 频率个数；旋转前缀为 6 × 该值。
    pub rope_frequencies: usize,
    /// final_layer.video_out 的输出头数，目标为 1。
    pub video_out_heads: usize,
    /// 权重含 VSA 门控投影。
    pub vsa_gated: bool,
    /// 浮点权重或结构完整的 I8 投影组；描述内容由 Loader 另行校验。
    pub dtypes_known: bool,
    /// inspect 诊断；不为空时 sample 会拒绝。
    pub diagnostics: Vec<String>,
    /// 前缀内未被规格消费的权重键，按字典序。
    pub unclassified: Vec<String>,
}

impl ModelSpec {
    /// 由权重头推导规格。
    ///
    /// 错误条件：缺 `video_patch_proj.weight`、`blocks.0.*` 或 `token_refiner`；
    /// 层号不连续；层内缺键或形状与第 0 层不一致；qkv 行数不能被 3×头维整除；
    /// 旋转前缀超出头维；adaln 表或投影维度不符。
    pub fn from_header(index: &Index) -> Result<Self> {
        let path = index.path().display().to_string();
        let fail = |error: Error| error.with_path(path.clone());
        // 统一前缀：样例把权重键放在 weight. 下。用多个锚点键投票，
        // 避免锚点本身缺失时误判。
        let anchors = [
            "blocks.0.attn.q_norm.weight",
            "adaln_t_table",
            "condition_proj.weight",
            "final_layer.norm.weight",
        ];
        let count = |prefix: &str| {
            anchors
                .iter()
                .filter(|anchor| index.get(&format!("{prefix}{anchor}")).is_some())
                .count()
        };
        let prefix = if count("weight.") > count("") {
            "weight."
        } else {
            ""
        };
        let name = |relative: &str| format!("{prefix}{relative}");
        let tensor = |relative: &str| -> Result<&crate::weights::header::TensorInfo> {
            index
                .get(&name(relative))
                .ok_or_else(|| Error::missing_key(name(relative)))
                .map_err(fail)
        };

        // 隐藏宽度与视频通道数。
        let video_patch = tensor("video_patch_proj.weight")?;
        let (hidden, video_features) = match video_patch.shape.as_slice() {
            [hidden, features] if *features > 0 => (*hidden, *features),
            shape => {
                return Err(fail(
                    Error::shape(format!(
                        "video_patch_proj.weight 应为 2 维 [hidden, {}×视频通道]，实际 {:?}",
                        PATCH_AREA, shape
                    ))
                    .with_key(name("video_patch_proj.weight"))
                    .with_shape(shape.to_vec()),
                ));
            }
        };
        if video_features % PATCH_AREA != 0 {
            return Err(fail(Error::spec(format!(
                "video_patch_proj.weight 第二维 {video_features} 不是 {} 的倍数",
                PATCH_AREA
            ))));
        }
        let video_channels = video_features / PATCH_AREA;

        // 头维与头数。
        let q_norm = tensor("blocks.0.attn.q_norm.weight")?;
        let head_dim = match q_norm.shape.as_slice() {
            [head_dim] if *head_dim > 0 => *head_dim,
            shape => {
                return Err(fail(
                    Error::shape(format!(
                        "blocks.0.attn.q_norm.weight 应为一维 [头维]，实际 {:?}",
                        shape
                    ))
                    .with_key(name("blocks.0.attn.q_norm.weight"))
                    .with_shape(shape.to_vec()),
                ));
            }
        };
        let qkv = tensor("blocks.0.attn.qkv_proj.weight")?;
        let (qkv_rows, qkv_cols) = match qkv.shape.as_slice() {
            [rows, cols] => (*rows, *cols),
            shape => {
                return Err(fail(
                    Error::shape(format!(
                        "blocks.0.attn.qkv_proj.weight 应为 2 维，实际 {:?}",
                        shape
                    ))
                    .with_key(name("blocks.0.attn.qkv_proj.weight"))
                    .with_shape(shape.to_vec()),
                ));
            }
        };
        let inner = match qkv_rows.checked_div(3) {
            Some(rows) if rows % head_dim == 0 && rows / head_dim > 0 => rows,
            _ => {
                return Err(fail(Error::spec(format!(
                    "qkv_proj 行数 {qkv_rows} 不能被 3×头维 {} 整除",
                    3 * head_dim
                ))));
            }
        };
        let heads = inner / head_dim;
        if qkv_cols != hidden {
            return Err(fail(Error::spec(format!(
                "qkv_proj 形状 [{qkv_rows}, {qkv_cols}] 的输入维与 hidden {hidden} 不符"
            ))));
        }

        // FFN 宽度。
        let fc2 = tensor("blocks.0.mlp.fc2.weight")?;
        let fc1 = tensor("blocks.0.mlp.fc1.weight")?;
        let ffn = match fc2.shape.as_slice() {
            [hidden_, cols] if *hidden_ == hidden => *cols,
            shape => {
                return Err(fail(
                    Error::shape(format!(
                        "blocks.0.mlp.fc2.weight 期望 [{hidden}, ffn]，实际 {:?}",
                        shape
                    ))
                    .with_key(name("blocks.0.mlp.fc2.weight"))
                    .with_shape(shape.to_vec()),
                ));
            }
        };
        if fc1.shape != [2 * ffn, hidden] {
            return Err(fail(Error::spec(format!(
                "blocks.0.mlp.fc1.weight 期望 [{}×ffn, {hidden}]，实际 {:?}",
                2, fc1.shape
            ))));
        }

        // 时间表与频率。
        let table = tensor("adaln_t_table")?;
        let (adaln_grid, adaln_rank) = match table.shape.as_slice() {
            [grid, rank] if *grid >= 2 && *rank >= 1 => (*grid, *rank),
            shape => {
                return Err(fail(
                    Error::shape(format!(
                        "adaln_t_table 应为 2 维 [grid≥2, rank≥1]，实际 {:?}",
                        shape
                    ))
                    .with_key(name("adaln_t_table"))
                    .with_shape(shape.to_vec()),
                ));
            }
        };
        let inv_freq = tensor("rope.inv_freq")?;
        let rope_frequencies = match inv_freq.shape.as_slice() {
            [count] if *count >= 1 => *count,
            shape => {
                return Err(fail(
                    Error::shape(format!("rope.inv_freq 应为一维 [频率数]，实际 {:?}", shape))
                        .with_key(name("rope.inv_freq"))
                        .with_shape(shape.to_vec()),
                ));
            }
        };
        if rope_frequencies * 6 > head_dim {
            return Err(fail(Error::spec(format!(
                "旋转前缀 {}×{rope_frequencies} 超出头维 {head_dim}",
                6
            ))));
        }

        // 主干层：层号连续，每层键齐全且形状与期望一致。
        let layers = (0..)
            .take_while(|layer| {
                index
                    .get(&name(&format!("blocks.{layer}.norm1.weight")))
                    .is_some()
            })
            .count();
        if layers == 0 {
            return Err(fail(Error::missing_key(name("blocks.0.norm1.weight"))));
        }
        let block_keys: [(&str, Vec<usize>); 10] = [
            ("attn.qkv_proj.weight", vec![3 * inner, hidden]),
            ("attn.q_norm.weight", vec![head_dim]),
            ("attn.k_norm.weight", vec![head_dim]),
            ("attn.out_proj.weight", vec![hidden, inner]),
            ("mlp.fc1.weight", vec![2 * ffn, hidden]),
            ("mlp.fc2.weight", vec![hidden, ffn]),
            ("norm1.weight", vec![hidden]),
            ("norm2.weight", vec![hidden]),
            // 行索引 = 时间×模态数(3) + 模态，每模态 6 块 × hidden。
            ("adaln_proj.linear.weight", vec![3 * 6 * hidden, adaln_rank]),
            ("adaln_proj.linear.bias", vec![3 * 6 * hidden]),
        ];
        for layer in 0..layers {
            for (relative, expected) in block_keys.iter() {
                Self::expect_block_tensor(
                    index,
                    &name(&format!("blocks.{layer}.{relative}")),
                    expected,
                    layer,
                    &path,
                )?;
            }
        }

        // 文本 refiner：同构层（无 adaln），外加 final_norm。
        let refiner_layers = (0..)
            .take_while(|layer| {
                index
                    .get(&name(&format!("token_refiner.blocks.{layer}.norm1.weight")))
                    .is_some()
            })
            .count();
        if refiner_layers == 0 {
            return Err(fail(Error::missing_key(name(
                "token_refiner.blocks.0.norm1.weight",
            ))));
        }
        let refiner_keys = &block_keys[..8];
        for layer in 0..refiner_layers {
            for (relative, expected) in refiner_keys.iter() {
                Self::expect_block_tensor(
                    index,
                    &name(&format!("token_refiner.blocks.{layer}.{relative}")),
                    expected,
                    layer,
                    &path,
                )?;
            }
        }
        Self::expect_shape(
            index,
            &name("token_refiner.final_norm.weight"),
            &[hidden],
            &path,
        )?;

        // 文本条件。
        let condition = tensor("condition_proj.weight")?;
        let text_dim = match condition.shape.as_slice() {
            [rows, cols] if *rows == hidden => *cols,
            shape => {
                return Err(fail(
                    Error::shape(format!(
                        "condition_proj.weight 期望 [{hidden}, text_dim]，实际 {:?}",
                        shape
                    ))
                    .with_key(name("condition_proj.weight"))
                    .with_shape(shape.to_vec()),
                ));
            }
        };
        Self::expect_shape(index, &name("condition_proj.bias"), &[hidden], &path)?;

        // 音频分支缺失时记录诊断，不中断 inspect。
        let has_audio = index.get(&name("audio_patch_proj.weight")).is_some();
        let audio_channels = if has_audio {
            let info = index.get(&name("audio_patch_proj.weight")).unwrap();
            let channels = match info.shape.as_slice() {
                [rows, cols] if *rows == hidden && *cols > 0 => *cols,
                shape => {
                    return Err(fail(
                        Error::shape(format!(
                            "audio_patch_proj.weight 期望 [{hidden}, 音频通道]，实际 {:?}",
                            shape
                        ))
                        .with_key(name("audio_patch_proj.weight"))
                        .with_shape(shape.to_vec()),
                    ));
                }
            };
            Self::expect_shape(index, &name("audio_patch_proj.bias"), &[hidden], &path)?;
            channels
        } else {
            0
        };

        // 最终层。
        Self::expect_shape(index, &name("final_layer.norm.weight"), &[hidden], &path)?;
        Self::expect_shape(
            index,
            &name("final_layer.adaln_proj.linear.weight"),
            &[2 * hidden, adaln_rank],
            &path,
        )?;
        Self::expect_shape(
            index,
            &name("final_layer.adaln_proj.linear.bias"),
            &[2 * hidden],
            &path,
        )?;
        let video_out = tensor("final_layer.video_out.weight")?;
        let video_out_rows =
            match video_out.shape.as_slice() {
                [rows, cols] if *cols == hidden => *rows,
                shape => return Err(fail(
                    Error::shape(format!(
                        "final_layer.video_out.weight 期望 [视频特征×头数, {hidden}]，实际 {:?}",
                        shape
                    ))
                    .with_key(name("final_layer.video_out.weight"))
                    .with_shape(shape.to_vec()),
                )),
            };
        if video_out_rows == 0 || video_out_rows % video_features != 0 {
            return Err(fail(Error::spec(format!(
                "final_layer.video_out 行数 {video_out_rows} 不是视频特征 {video_features} 的倍数"
            ))));
        }
        let video_out_heads = video_out_rows / video_features;
        Self::expect_shape(
            index,
            &name("final_layer.video_out.bias"),
            &[video_out_rows],
            &path,
        )?;

        // 诊断与未分类键。
        let mut diagnostics = Vec::new();
        if !has_audio {
            diagnostics
                .push("缺少音频分支（audio_patch_proj），inspect 可展示，sample 拒绝".to_owned());
        }
        let vsa_gated = index
            .get(&name("blocks.0.attn.to_gate_compress.weight"))
            .is_some();
        if vsa_gated {
            diagnostics.push(
                "检测到 VSA 门控投影（blocks.0.attn.to_gate_compress.weight），当前实现不支持"
                    .to_owned(),
            );
        }
        if video_out_heads > 1 {
            diagnostics.push(format!(
                "final_layer.video_out 为 {video_out_heads} 个输出头（多步头），当前实现只支持单头"
            ));
        }

        let mut consumed = HashSet::new();
        for relative in [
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
        ] {
            consumed.insert(name(relative));
        }
        if has_audio {
            for relative in [
                "audio_patch_proj.weight",
                "audio_patch_proj.bias",
                "final_layer.audio_out.weight",
                "final_layer.audio_out.bias",
            ] {
                consumed.insert(name(relative));
            }
        }
        for layer in 0..layers {
            for (relative, _) in block_keys.iter() {
                consumed.insert(name(&format!("blocks.{layer}.{relative}")));
            }
        }
        for layer in 0..refiner_layers {
            for (relative, _) in refiner_keys.iter() {
                consumed.insert(name(&format!("token_refiner.blocks.{layer}.{relative}")));
            }
        }
        let mut unclassified: Vec<String> = index
            .tensors()
            .iter()
            .filter(|tensor| {
                tensor.name.starts_with(prefix) && !consumed.contains(tensor.name.as_str())
            })
            .map(|tensor| tensor.name.clone())
            .collect();
        unclassified.sort();

        // 仅凭头识别清单 1/4 号的主干投影三元组。不能仅凭后缀放行 U8，
        // 也不在 inspect 时读取数据区；量化描述内容和 scale 数值仍由 Loader 校验。
        let mut quant_keys = HashSet::new();
        for layer in 0..layers {
            for proj in ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"] {
                let stem = name(&format!("blocks.{layer}.{proj}"));
                let (Some(w), Some(desc), Some(scale)) = (
                    index.get(&format!("{stem}.weight")),
                    index.get(&format!("{stem}.comfy_quant")),
                    index.get(&format!("{stem}.weight_scale")),
                ) else {
                    continue;
                };
                if w.dtype == DType::I8
                    && w.shape.len() == 2
                    && desc.dtype == DType::U8
                    && matches!(desc.shape.as_slice(), [n] if *n > 0)
                    && scale.dtype == DType::F32
                    && scale.shape == [w.shape[0], 1]
                {
                    quant_keys.insert(w.name.as_str());
                    quant_keys.insert(desc.name.as_str());
                }
            }
        }
        let mut unknown_dtypes: Vec<String> = index
            .tensors()
            .iter()
            .filter(|tensor| {
                tensor.name.starts_with(prefix)
                    && !matches!(tensor.dtype, DType::F16 | DType::BF16 | DType::F32)
                    && !quant_keys.contains(tensor.name.as_str())
            })
            .map(|tensor| format!("{}: {:?}", tensor.name, tensor.dtype))
            .collect();
        unknown_dtypes.sort();
        let dtypes_known = unknown_dtypes.is_empty();
        if !dtypes_known {
            diagnostics.push(format!(
                "权重含未识别精度或缩放（仅支持 F16/BF16/F32 或带完整描述与逐行缩放的 I8 主干投影）：{}",
                unknown_dtypes.join("，")
            ));
        }

        Ok(Self {
            prefix: prefix.to_owned(),
            hidden,
            inner,
            heads,
            head_dim,
            ffn,
            layers,
            refiner_layers,
            text_dim,
            video_channels,
            audio_channels,
            adaln_grid,
            adaln_rank,
            rope_frequencies,
            video_out_heads,
            vsa_gated,
            dtypes_known,
            diagnostics,
            unclassified,
        })
    }

    /// sample 前置检查：单头、无 VSA 门控、有音频分支、精度已知。
    pub fn check_sample(&self) -> Result<()> {
        if self.audio_channels == 0 {
            return Err(Error::spec("权重缺少音频分支，sample 需要 T2VA"));
        }
        if self.video_out_heads != 1 {
            return Err(Error::spec(format!(
                "final_layer.video_out 为 {} 个输出头，当前实现只支持单头",
                self.video_out_heads
            )));
        }
        if self.vsa_gated {
            return Err(Error::spec("权重含 VSA 门控，当前实现不支持"));
        }
        if !self.dtypes_known {
            return Err(Error::spec(
                "权重含未识别精度或缩放，仅支持 F16/BF16/F32 或带完整描述与逐行缩放的 I8 主干投影",
            ));
        }
        Ok(())
    }

    fn expect_block_tensor(
        index: &Index,
        name: &str,
        expected: &[usize],
        layer: usize,
        path: &str,
    ) -> Result<()> {
        let info = index.get(name).ok_or_else(|| {
            Error::missing_key(name)
                .with_layer(layer)
                .with_path(path.to_owned())
        })?;
        if info.shape.as_slice() != expected {
            return Err(
                Error::shape(format!("期望 {:?}，实际 {:?}", expected, info.shape))
                    .with_key(name)
                    .with_shape(info.shape.clone())
                    .with_layer(layer)
                    .with_path(path.to_owned()),
            );
        }
        Ok(())
    }

    fn expect_shape(index: &Index, name: &str, expected: &[usize], path: &str) -> Result<()> {
        let info = index
            .get(name)
            .ok_or_else(|| Error::missing_key(name).with_path(path.to_owned()))?;
        if info.shape.as_slice() != expected {
            return Err(
                Error::shape(format!("期望 {:?}，实际 {:?}", expected, info.shape))
                    .with_key(name)
                    .with_shape(info.shape.clone())
                    .with_path(path.to_owned()),
            );
        }
        Ok(())
    }

    /// 每头旋转前缀维度（三轴 × 前后半区配对）。
    pub fn rope_prefix(&self) -> usize {
        self.rope_frequencies * 6
    }

    /// 视频打包特征宽度。
    pub fn video_patch_features(&self) -> usize {
        self.video_channels * PATCH_AREA
    }
}
