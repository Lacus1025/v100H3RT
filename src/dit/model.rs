//! 单步前向（主机参考）。
//!
//! `Dit::forward` 组合布局、时间条件、输入投影、主干和终层，计算顺序与
//! mmh3-cpu 的 `forward` 一致。主机侧以 f32 存储，内积、RMS 平方和与
//! softmax 的 max/sum 统计使用 f64，结果写回 f32。
//!
//! 约定：
//! - 主干逐层计算，每层只保留当前层 hidden 缓冲；trace 用每层结束时的克隆，
//!   不是额外驻留缓冲。
//! - refiner 结果缓存属于引擎层，本项每次前向现算。
//! - 文件末尾的主机参考算子与 `ops/` 中的设备算子在数值语义上对应。

use std::collections::HashMap;

use crate::config::{ModelSpec, NORM_EPS};
use crate::dit::{block, head, layout, patch, refiner, timestep};
use crate::error::{Error, Result};

/// 权重容器：键为剥离统一前缀后的名字（如 `blocks.0.attn.qkv_proj.weight`），
/// 值为 f32 切片（行主序，元素数等于规格形状之积）。
///
/// 构造时校验 `ModelSpec` 需要的全部键：缺失报 `MissingKey`，元素数与规格推导
/// 的形状不符报 `Shape`。校验通过后 `get` 是常规路径，不会失败。
pub struct Weights {
    spec: ModelSpec,
    data: HashMap<String, Vec<f32>>,
}

impl Weights {
    /// 由 键→f32 映射 构造（映射所有权移入）。多余键忽略（登记在
    /// `ModelSpec::unclassified`）。错误条件：缺键（MissingKey）、形状不符（Shape）。
    pub fn new(spec: ModelSpec, tensors: HashMap<String, Vec<f32>>) -> Result<Self> {
        let data = tensors;
        for name in expected_names(&spec) {
            let shape =
                expected_shape(&spec, &name).unwrap_or_else(|| panic!("期望键 {name} 无形状"));
            let count = shape.iter().product::<usize>();
            let values = data
                .get(&name)
                .ok_or_else(|| Error::missing_key(name.clone()).with_key(name.clone()))?;
            if values.len() != count {
                return Err(Error::shape(format!(
                    "{name} 期望 {shape:?}（{} 元素），实际 {} 元素",
                    count,
                    values.len()
                ))
                .with_key(name)
                .with_shape(shape));
            }
        }
        Ok(Self { spec, data })
    }

    /// 取键对应的 f32 切片。错误条件：键不在规格内或未提供（MissingKey）；
    /// 形状不符（Shape，防御性，构造时已校验）。
    pub fn get(&self, name: &str) -> Result<&[f32]> {
        let shape = expected_shape(&self.spec, name).ok_or_else(|| Error::missing_key(name))?;
        let values = self
            .data
            .get(name)
            .ok_or_else(|| Error::missing_key(name))?;
        debug_assert_eq!(values.len(), shape.iter().product::<usize>());
        Ok(values)
    }
}

/// 规格需要的全部权重键（固定顺序，用于构造校验）。
fn expected_names(spec: &ModelSpec) -> Vec<String> {
    let mut names = [
        "condition_proj.weight",
        "condition_proj.bias",
        "video_patch_proj.weight",
        "video_patch_proj.bias",
        "adaln_t_table",
        "rope.inv_freq",
        "token_refiner.final_norm.weight",
        "final_layer.norm.weight",
        "final_layer.adaln_proj.linear.weight",
        "final_layer.adaln_proj.linear.bias",
        "final_layer.video_out.weight",
        "final_layer.video_out.bias",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    if spec.audio_channels > 0 {
        names.extend(
            [
                "audio_patch_proj.weight",
                "audio_patch_proj.bias",
                "final_layer.audio_out.weight",
                "final_layer.audio_out.bias",
            ]
            .into_iter()
            .map(str::to_owned),
        );
    }
    for layer in 0..spec.layers {
        for relative in [
            "attn.qkv_proj.weight",
            "attn.q_norm.weight",
            "attn.k_norm.weight",
            "attn.out_proj.weight",
            "mlp.fc1.weight",
            "mlp.fc2.weight",
            "norm1.weight",
            "norm2.weight",
            "adaln_proj.linear.weight",
            "adaln_proj.linear.bias",
        ] {
            names.push(format!("blocks.{layer}.{relative}"));
        }
    }
    for layer in 0..spec.refiner_layers {
        for relative in [
            "attn.qkv_proj.weight",
            "attn.q_norm.weight",
            "attn.k_norm.weight",
            "attn.out_proj.weight",
            "mlp.fc1.weight",
            "mlp.fc2.weight",
            "norm1.weight",
            "norm2.weight",
        ] {
            names.push(format!("token_refiner.blocks.{layer}.{relative}"));
        }
    }
    names
}

/// 键的规格推导形状；规格外键返回 None。
fn expected_shape(spec: &ModelSpec, name: &str) -> Option<Vec<usize>> {
    if name.starts_with("blocks.") {
        return layer_shapes(spec, "blocks.", name);
    }
    if name.starts_with("token_refiner.blocks.") {
        return layer_shapes(spec, "token_refiner.blocks.", name);
    }
    let hidden = spec.hidden;
    let features = spec.video_patch_features();
    let out_rows = features * spec.video_out_heads;
    let has_audio = spec.audio_channels > 0;
    match name {
        "condition_proj.weight" => Some(vec![hidden, spec.text_dim]),
        "condition_proj.bias" => Some(vec![hidden]),
        "video_patch_proj.weight" => Some(vec![hidden, features]),
        "video_patch_proj.bias" => Some(vec![hidden]),
        "audio_patch_proj.weight" if has_audio => Some(vec![hidden, spec.audio_channels]),
        "audio_patch_proj.bias" if has_audio => Some(vec![hidden]),
        "adaln_t_table" => Some(vec![spec.adaln_grid, spec.adaln_rank]),
        "rope.inv_freq" => Some(vec![spec.rope_frequencies]),
        "token_refiner.final_norm.weight" => Some(vec![hidden]),
        "final_layer.norm.weight" => Some(vec![hidden]),
        "final_layer.adaln_proj.linear.weight" => Some(vec![2 * hidden, spec.adaln_rank]),
        "final_layer.adaln_proj.linear.bias" => Some(vec![2 * hidden]),
        "final_layer.video_out.weight" => Some(vec![out_rows, hidden]),
        "final_layer.video_out.bias" => Some(vec![out_rows]),
        "final_layer.audio_out.weight" if has_audio => Some(vec![spec.audio_channels, hidden]),
        "final_layer.audio_out.bias" if has_audio => Some(vec![spec.audio_channels]),
        _ => None,
    }
}

/// 主干或 refiner 层键的形状。`prefix` 为 `blocks.` 或 `token_refiner.blocks.`
/// （含尾点）；adaln 投影只有主干层有。
fn layer_shapes(spec: &ModelSpec, prefix: &str, name: &str) -> Option<Vec<usize>> {
    let rest = name.strip_prefix(prefix)?;
    let (index, relative) = rest.split_once('.')?;
    let index = index.parse::<usize>().ok()?;
    let limit = if prefix == "blocks." {
        spec.layers
    } else {
        spec.refiner_layers
    };
    if index >= limit {
        return None;
    }
    let hidden = spec.hidden;
    Some(match (relative, prefix) {
        ("attn.qkv_proj.weight", _) => vec![3 * spec.inner, hidden],
        ("attn.q_norm.weight", _) | ("attn.k_norm.weight", _) => vec![spec.head_dim],
        ("attn.out_proj.weight", _) => vec![hidden, spec.inner],
        ("mlp.fc1.weight", _) => vec![2 * spec.ffn, hidden],
        ("mlp.fc2.weight", _) => vec![hidden, spec.ffn],
        ("norm1.weight", _) | ("norm2.weight", _) => vec![hidden],
        ("adaln_proj.linear.weight", "blocks.") => vec![3 * 6 * hidden, spec.adaln_rank],
        ("adaln_proj.linear.bias", "blocks.") => vec![3 * 6 * hidden],
        _ => return None,
    })
}

/// 从调制表取一个 chunk 向量。
///
/// 表布局 [row][chunk][hidden]；row = 时间步索引 × 模态数（主干 3）或时间步
/// 索引（终层无模态维）。
pub(crate) fn vector(
    values: &[f32],
    row: usize,
    chunks: usize,
    chunk: usize,
    hidden: usize,
) -> &[f32] {
    let start = (row * chunks + chunk) * hidden;
    &values[start..start + hidden]
}

/// 单次前向的输出与 golden 比较用的中间态。
///
/// - `text_states` [L, hidden]：细化后的文本状态；
/// - `block_outputs` 按层顺序的主干输出，每层 [T, hidden]；
/// - `video`/`audio` 是速度（已取负），布局与前向输入相同。
#[derive(Debug)]
pub struct DitTrace {
    pub text_states: Vec<f32>,
    pub block_outputs: Vec<Vec<f32>>,
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

/// 一个 T2VA DiT：持有规格与权重（构造时所有权移入）。
pub struct Dit {
    spec: ModelSpec,
    weights: Weights,
}

impl Dit {
    /// 构造。错误条件：规格过不了 sample 前置检查（缺音频分支、多步输出头、
    /// VSA 门控、未识别精度）；权重缺键或形状不符。
    pub fn new(spec: ModelSpec, tensors: HashMap<String, Vec<f32>>) -> Result<Self> {
        spec.check_sample()?;
        let weights = Weights::new(spec.clone(), tensors)?;
        Ok(Self { spec, weights })
    }

    /// 单步前向，返回音视频速度与中间态。
    ///
    /// 输入（均行主序、无 batch 维）：
    /// - `context` [L, text_dim] 文本条件；
    /// - `video` [C, F, H, W] 视频 latent，通道在首维，H/W 偶数；`video_shape` 同；
    /// - `audio` [C, 2, S] 音频 latent，顺序为（通道、声道侧、帧）；`audio_shape` 同；
    /// - `sigma` 本步视频分支 σ（已是传给模型的 σ，不重复变换）；
    /// - `shift_video`/`shift_audio` 两分支的指数流 shift 常数。
    ///
    /// 计算顺序（与 mmh3-cpu forward 一致）：布局 → 步时间步 → 时间嵌入 →
    /// 旋转角度 → 调制行 → 文本细化 → 按段组装 hidden（text|audio|video）→
    /// 逐层主干 → 终层投影、解包、取负。
    ///
    /// 错误条件：输入元素数与声明形状或规格通道不符；视频高/宽为奇数（Shape）；
    /// 缺权重。
    pub fn forward(
        &self,
        context: &[f32],
        video: &[f32],
        video_shape: [usize; 4],
        audio: &[f32],
        audio_shape: [usize; 3],
        sigma: f32,
        shift_video: f32,
        shift_audio: f32,
    ) -> Result<DitTrace> {
        let spec = &self.spec;
        let weights = &self.weights;
        let [c, f, h, w] = video_shape;
        let [audio_c, sides, s] = audio_shape;
        check_shape("video", video, &[c, f, h, w])?;
        check_shape("audio", audio, &[audio_c, sides, s])?;
        if c != spec.video_channels {
            return Err(Error::shape(format!(
                "视频通道 {c} 与规格 video_channels {} 不符",
                spec.video_channels
            )));
        }
        if audio_c != spec.audio_channels {
            return Err(Error::shape(format!(
                "音频通道 {audio_c} 与规格 audio_channels {} 不符",
                spec.audio_channels
            )));
        }
        if sides != 2 {
            return Err(Error::shape(format!(
                "音频声道侧维为 {sides}，当前实现只支持立体声 2"
            )));
        }
        if h % 2 != 0 || w % 2 != 0 {
            return Err(Error::shape(format!(
                "视频 latent 高/宽 {h}×{w} 必须为偶数"
            )));
        }
        if spec.text_dim == 0 || context.len() % spec.text_dim != 0 {
            return Err(Error::shape(format!(
                "context 元素数 {} 不是 text_dim {} 的倍数",
                context.len(),
                spec.text_dim
            )));
        }
        let text_tokens = context.len() / spec.text_dim;

        let layout = layout::PackedLayout::build(text_tokens, f, h, w, s)?;
        let timesteps = timestep::StepTimesteps::build(sigma, shift_video, shift_audio);
        let time_embedding = timesteps.time_embedding(
            weights.get("adaln_t_table")?,
            spec.adaln_grid,
            spec.adaln_rank,
        );
        let angles = layout.rope_angles(weights.get("rope.inv_freq")?);
        let rows = layout.modulation_rows(&timesteps);

        // 文本细化只依赖 context，在组装序列前完成。
        let text_states = refiner::refine_text(weights, spec, context)?;
        let audio_rows = linear(
            &patch::pack_audio(audio, audio_c, sides, s),
            weights.get("audio_patch_proj.weight")?,
            Some(weights.get("audio_patch_proj.bias")?),
            spec.audio_channels,
            spec.hidden,
        );
        let video_rows = linear(
            &patch::pack_video(video, c, f, h, w),
            weights.get("video_patch_proj.weight")?,
            Some(weights.get("video_patch_proj.bias")?),
            spec.video_patch_features(),
            spec.hidden,
        );
        let mut hidden = Vec::with_capacity(layout.len() * spec.hidden);
        for segment in &layout.segments {
            match segment.kind {
                layout::SegmentKind::Text => hidden.extend_from_slice(&text_states),
                layout::SegmentKind::Audio => hidden.extend_from_slice(&audio_rows),
                layout::SegmentKind::Video => hidden.extend_from_slice(&video_rows),
            }
        }
        if hidden.len() != layout.len() * spec.hidden {
            return Err(Error::shape(format!(
                "hidden 元素数 {} 与布局 {} 行 × hidden {} 不符",
                hidden.len(),
                layout.len(),
                spec.hidden
            )));
        }

        // 主干：逐层计算，只保留当前层缓冲；trace 是每层结束时的克隆。
        let mut block_outputs = Vec::with_capacity(spec.layers);
        for layer in 0..spec.layers {
            hidden = block::forward(
                weights,
                spec,
                layer,
                &hidden,
                &rows,
                &angles,
                &time_embedding,
            )?;
            block_outputs.push(hidden.clone());
        }

        // 终层：只选 video/audio 段，调制、投影、解包，取负得速度。
        let (velocity_video, velocity_audio) = head::project_velocity(
            weights,
            spec,
            &hidden,
            &layout,
            &timesteps,
            &time_embedding,
            video_shape,
            audio_shape,
        )?;

        Ok(DitTrace {
            text_states,
            block_outputs,
            video: velocity_video,
            audio: velocity_audio,
        })
    }
}

/// 校验输入元素数等于声明形状之积。
fn check_shape(name: &str, data: &[f32], shape: &[usize]) -> Result<()> {
    let count = shape
        .iter()
        .try_fold(1usize, |total, &dimension| total.checked_mul(dimension))
        .ok_or_else(|| Error::shape(format!("{name} 形状 {shape:?} 元素数溢出")))?;
    if data.len() != count {
        return Err(Error::shape(format!(
            "{name} 元素数 {} 与形状 {shape:?}（{} 元素）不符",
            data.len(),
            count
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 主机参考算子：单步前向的数值（f32 存储、f64 统计），与 ops/GPU 算子
// 一一对应；GPU 路径接入后本节可降为仅测试使用。
// ---------------------------------------------------------------------------

/// 行主序线性层：out[m, o] = Σ_k x[m, k]·w[o, k] + b[o]。
///
/// `w` 为 [outputs, width] 行主序，`b` 为 [outputs]（None 表示无 bias）。
/// 内积用 f64，bias 在归约后以 f32 加一次（与参考一致）。
pub(crate) fn linear(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    width: usize,
    outputs: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len() / width * outputs);
    for row in x.chunks_exact(width) {
        for (o, w_row) in w.chunks_exact(width).enumerate() {
            let dot: f64 = row
                .iter()
                .zip(w_row)
                .map(|(left, right)| *left as f64 * *right as f64)
                .sum();
            out.push(dot as f32 + b.map_or(0.0, |bias| bias[o]));
        }
    }
    out
}

/// 逐行 RMSNorm 原地：x ← x · rsqrt(mean(x²) + ε) · w。
///
/// 平方和统计用 f64；逐元素先写回 f32 再乘 w（f32），与参考逐位一致。
pub(crate) fn rms_norm(x: &mut [f32], width: usize, w: &[f32]) {
    for row in x.chunks_exact_mut(width) {
        let mean_square = row
            .iter()
            .map(|&value| value as f64 * value as f64)
            .sum::<f64>()
            / width as f64;
        let inverse = 1.0 / (mean_square + NORM_EPS as f64).sqrt();
        for (value, &scale) in row.iter_mut().zip(w) {
            *value = (*value as f64 * inverse) as f32 * scale;
        }
    }
}

/// 双向稠密注意力：所有 token 互相可见，无因果遮罩。
///
/// q/k/v 均为 [T, heads×head_dim]；scale = 1/√head_dim；softmax 先减行 max，
/// max/sum 统计用 f64。
pub(crate) fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let inner = heads * head_dim;
    let tokens = q.len() / inner;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; q.len()];
    let mut scores = vec![0.0f64; tokens];
    for head in 0..heads {
        let row =
            |token: usize| token * inner + head * head_dim..token * inner + (head + 1) * head_dim;
        for query_token in 0..tokens {
            let query_row = &q[row(query_token)];
            for (key_token, score) in scores.iter_mut().enumerate() {
                let key_row = &k[row(key_token)];
                *score = query_row
                    .iter()
                    .zip(key_row)
                    .map(|(left, right)| *left as f64 * *right as f64)
                    .sum::<f64>()
                    * scale;
            }
            let maximum = scores.iter().cloned().fold(f64::MIN, f64::max);
            let mut total = 0.0f64;
            for score in scores.iter_mut() {
                *score = (*score - maximum).exp();
                total += *score;
            }
            let out_range = row(query_token);
            for dimension in 0..head_dim {
                let sum: f64 = (0..tokens)
                    .map(|key_token| {
                        scores[key_token]
                            * v[key_token * inner + head * head_dim + dimension] as f64
                    })
                    .sum();
                out[out_range.start + dimension] = (sum / total) as f32;
            }
        }
    }
    out
}

/// 原地 RoPE：每 token 每头对维度 (i, i+half)（i < half）按角度
/// `angles[token·half + i]` 旋转，尾部 head_dim − 2×half 维不变。
///
/// `angles` 为 [T, 3×rope_frequencies]，时间、高、宽三轴依次排列；V 不旋转。
pub(crate) fn apply_rope(x: &mut [f32], heads: usize, head_dim: usize, angles: &[f32]) {
    let tokens = x.len() / (heads * head_dim);
    let half = angles.len() / tokens;
    for (token, token_data) in x.chunks_exact_mut(heads * head_dim).enumerate() {
        for head in token_data.chunks_exact_mut(head_dim) {
            for (pair, &angle) in angles[token * half..(token + 1) * half].iter().enumerate() {
                let (sine, cosine) = angle.sin_cos();
                let (first, second) = (head[pair], head[pair + half]);
                head[pair] = first * cosine - second * sine;
                head[pair + half] = first * sine + second * cosine;
            }
        }
    }
}

/// qkv 投影 → 拆 Q/K/V → Q/K 逐头 RMSNorm → 可选 RoPE → 注意力 → out_proj。
///
/// 返回 [T, hidden]。`angles` 只有主干传 Some（有 RoPE），refiner 传 None。
/// 错误条件：该层缺权重。
pub(crate) fn self_attention(
    hidden: &[f32],
    weights: &Weights,
    prefix: &str,
    spec: &ModelSpec,
    angles: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let inner = spec.inner;
    let qkv = linear(
        hidden,
        weights.get(&format!("{prefix}.attn.qkv_proj.weight"))?,
        None,
        spec.hidden,
        3 * inner,
    );
    let tokens = qkv.len() / (3 * inner);
    let mut q = Vec::with_capacity(tokens * inner);
    let mut k = Vec::with_capacity(tokens * inner);
    let mut v = Vec::with_capacity(tokens * inner);
    for row in qkv.chunks_exact(3 * inner) {
        q.extend_from_slice(&row[..inner]);
        k.extend_from_slice(&row[inner..2 * inner]);
        v.extend_from_slice(&row[2 * inner..]);
    }
    rms_norm(
        &mut q,
        spec.head_dim,
        weights.get(&format!("{prefix}.attn.q_norm.weight"))?,
    );
    rms_norm(
        &mut k,
        spec.head_dim,
        weights.get(&format!("{prefix}.attn.k_norm.weight"))?,
    );
    if let Some(angles) = angles {
        apply_rope(&mut q, spec.heads, spec.head_dim, angles);
        apply_rope(&mut k, spec.heads, spec.head_dim, angles);
    }
    Ok(linear(
        &attention(&q, &k, &v, spec.heads, spec.head_dim),
        weights.get(&format!("{prefix}.attn.out_proj.weight"))?,
        None,
        inner,
        spec.hidden,
    ))
}

/// FFN：fc1 → 前半 gate、后半 up，SiLU(gate)·up → fc2。返回 [T, hidden]。
/// 错误条件：该层缺权重。
pub(crate) fn feed_forward(
    hidden: &[f32],
    weights: &Weights,
    prefix: &str,
    spec: &ModelSpec,
) -> Result<Vec<f32>> {
    let projected = linear(
        hidden,
        weights.get(&format!("{prefix}.mlp.fc1.weight"))?,
        None,
        spec.hidden,
        2 * spec.ffn,
    );
    let mut activated = Vec::with_capacity(hidden.len() / spec.hidden * spec.ffn);
    for row in projected.chunks_exact(2 * spec.ffn) {
        for (&gate, &up) in row[..spec.ffn].iter().zip(&row[spec.ffn..]) {
            activated.push(silu(gate) * up);
        }
    }
    Ok(linear(
        &activated,
        weights.get(&format!("{prefix}.mlp.fc2.weight"))?,
        None,
        spec.ffn,
        spec.hidden,
    ))
}

/// f32 的 SiLU，与参考一致：x / (1 + e^(−x))。
pub(crate) fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}
