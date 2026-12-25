//! H3 音视频推理库。生成规划和实际 GPU 执行分离。

pub mod arena;
pub mod cache;
pub mod capability;
pub mod config;
pub mod dit;
pub mod engine;
pub mod error;
pub mod io;
pub mod json;
pub mod lora;
pub mod media;
pub mod metrics;
pub mod offload;
pub mod ops;
pub mod pipeline;
pub mod runtime;
pub mod sampler;
pub mod text;
pub mod trace;
pub mod upscale;
pub mod vae;
pub mod weights;
