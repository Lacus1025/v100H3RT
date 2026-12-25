//! 阶段所有权。执行器须等最后消费者事件完成才能切换，详见 生成管线。
//!
//! 子模块（纯主机侧计划，供 sm70 执行器接入）：
//! - [`stage`]：按阶段卸载计划
//!   取消唤醒）；
//! - [`layer_swap`]：Sample 阶段内按层组交换 DiT 权重
//!   提前预取、常驻足够时零交换）。

pub mod layer_swap;
pub mod stage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Prompt,
    EncodeVideo,
    EncodeAudio,
    Sample,
    DecodeVideo,
    DecodeAudio,
    Mux,
}

/// 文生视频跳过输入 VAE。素材侧音频与画面可独立存在。
pub fn schedule(has_visual: bool, has_audio: bool) -> Vec<Stage> {
    use Stage::*;
    let mut stages = vec![Prompt];
    if has_visual {
        stages.push(EncodeVideo);
    }
    if has_audio {
        stages.push(EncodeAudio);
    }
    stages.extend([Sample, DecodeVideo, DecodeAudio, Mux]);
    stages
}
