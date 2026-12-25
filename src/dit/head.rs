//! 最终投影。
//!
//! `project_velocity`：只选 video/audio 段行 → RMSNorm(final_layer.norm) →
//! 终层调制 → 各自带 bias 的输出投影 → 解包回 latent 布局 → 整体取负一次
//! 得到速度。
//!
//! 终层调制：adaln_proj.linear（权重 [2×hidden, rank]、bias [2×hidden]）把
//! time_embedding 映射为 [n_t, 2×hidden]；无模态维，video/audio 各用自己的
//! 时间步索引，chunk 0 = shift、1 = scale。

use crate::config::ModelSpec;
use crate::dit::layout::{PackedLayout, SegmentKind};
use crate::dit::model::{Weights, linear, rms_norm, vector};
use crate::dit::patch::{unpack_audio, unpack_video};
use crate::dit::timestep::StepTimesteps;
use crate::error::Result;

/// 终层投影，返回（视频速度，音频速度）。
///
/// - `hidden` [T, hidden] 主干输出；
/// - `layout`/`timesteps`/`time_embedding` 与前向输入配套；
/// - `video_shape` [C, F, H, W]、`audio_shape` [C, 2, S] 与前向输入一致；
/// - 速度布局与输入 latent 相同，已整体取负一次。
///
/// 错误条件：缺权重（T2VA 布局必有 video/audio 两段，段缺失不在此报错）。
pub fn project_velocity(
    weights: &Weights,
    spec: &ModelSpec,
    hidden: &[f32],
    layout: &PackedLayout,
    timesteps: &StepTimesteps,
    time_embedding: &[f32],
    video_shape: [usize; 4],
    audio_shape: [usize; 3],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let hidden_width = spec.hidden;
    let modulation = linear(
        time_embedding,
        weights.get("final_layer.adaln_proj.linear.weight")?,
        Some(weights.get("final_layer.adaln_proj.linear.bias")?),
        spec.adaln_rank,
        2 * hidden_width,
    );
    let project = |kind: SegmentKind, output: &str, outputs: usize| -> Result<Vec<f32>> {
        let segment = layout.segment(kind);
        let mut rows = hidden[segment.start * hidden_width..segment.end * hidden_width].to_vec();
        rms_norm(
            &mut rows,
            hidden_width,
            weights.get("final_layer.norm.weight")?,
        );
        let row = timesteps.index_of(kind);
        let shift = vector(&modulation, row, 2, 0, hidden_width);
        let scale = vector(&modulation, row, 2, 1, hidden_width);
        for row in rows.chunks_exact_mut(hidden_width) {
            for index in 0..hidden_width {
                row[index] = row[index] * (1.0 + scale[index]) + shift[index];
            }
        }
        Ok(linear(
            &rows,
            weights.get(&format!("final_layer.{output}.weight"))?,
            Some(weights.get(&format!("final_layer.{output}.bias"))?),
            hidden_width,
            outputs,
        ))
    };
    let [c, f, h, w] = video_shape;
    let [audio_c, sides, s] = audio_shape;
    let video_rows = project(
        SegmentKind::Video,
        "video_out",
        spec.video_patch_features() * spec.video_out_heads,
    )?;
    let video = unpack_video(&video_rows, c, f, h, w)
        .into_iter()
        .map(|value| -value)
        .collect();
    let audio_rows = project(SegmentKind::Audio, "audio_out", spec.audio_channels)?;
    let audio = unpack_audio(&audio_rows, audio_c, sides, s)
        .into_iter()
        .map(|value| -value)
        .collect();
    Ok((video, audio))
}
