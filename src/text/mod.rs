//! 文本与视觉（Qwen3VL 提示词编码器，主机参考实现）。
//!
//! 链路：原始 BPE（[bpe]）→ 图片/视频展示预处理（[display]）→ 视觉塔
//! （[vision]，f32 主机参考）→ 交错 MRoPE 角度表（[mrope]）→ 50 层 Qwen 因果
//! prefill（[qwen]，输出未经最终 Norm 的 `[L, 5120]` 与逐 token 模态标签）。
//! 权重装载见 [weights]（主机参考）与 [gpu]（每卡 TP4 分片 + GPU 执行入口）：
//! FP16/BF16 safetensors 走 `weights::header::Index` 按行段解码；INT4
//! ConvRot（11 号真实文件）的真实解包算法在 `weights::convrot`，登记布局
//! 核验（nibble 排列/符号编码）是缺口，未核验拒绝装载。
//!
//! 约束：
//! - 主机参考计算用 f32（内积、softmax 归约用 f64），接口按「可整体替换为
//!   设备后端」设计：词嵌入按行段取用，不得整份复制进设备；视觉塔与语言层
//!   的执行体都可换成 GPU 内核，输入输出布局不变。
//! - 结构参数（层数、头数、宽度）按 catalog/v100.json 的 11 号 schema 与
//!   生成管线「两条条件路径」第 1 条实现；真实 checkpoint 的键、
//!   缩放因子、数值一律不猜测，缺口记录在各模块文档与报告中。
//! - 不能复用聊天模板或句向量；标签串、采样与 DeepStack 融合中未对照服务器
//!   源码的默认值在各处显式参数化并注明「待对照 comfy 源码」。

pub mod bpe;
pub mod display;
pub mod gpu;
pub mod mrope;
pub mod qwen;
pub mod vision;
pub mod weights;

/// 每个上下文 token 的模态标签， 管线据此决定 DiT 侧的调制行与时间条件。
///
/// 数值固定（PIPELINE「视觉占位为 0、普通文本为 1，不能全设为文本」）：
/// - `Vision` = 0：视觉起止标记（151652/151653）与图片占位（151655）；
/// - `Text` = 1：提示词与 Picture/Video/Audio 标签、时间戳标签；
/// - `Audio` = 2：配对音轨与独立音频的 `<Audio j>: ` 标签（H3 无音频塔，
///   波形不进 Qwen，只有文本标签）。
///
/// 标签到 DiT 调制行的具体映射（文本/视觉随视频时间、音频标签随音频时间）
/// 待对照 comfy/ldm/minimax/model.py 核对。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    Vision,
    Text,
    Audio,
}

impl Tag {
    /// 固定数值，即标签序列可直接存为 u8 的位置。
    pub fn as_usize(self) -> usize {
        self as usize
    }
}

#[cfg(feature = "sm70")]
pub(crate) mod vision_gpu;
