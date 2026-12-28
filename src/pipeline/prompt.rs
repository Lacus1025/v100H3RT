//! 提示词链路：主机参考与 sm70 多模态 TP4 后端。
//!
//! 纯文本生产路径：主机分词和词嵌入组装 → GPU TP4 prefill → 释放设备会话。
//! 主机参考链路（生成管线「两条条件路径」第 1 条）：
//! 原始 BPE（`text::bpe::h3_prompt`，不套对话模板）→ 图片/视频展示预处理
//! （`text::display`，2 帧块 + 16×16 patch + 2×2 merge，参考视频每 12 帧取一帧）
//! → 视觉塔（`text::vision`，f32 主机参考）→ 交错 MRoPE 角度表（`text::mrope`）
//! → Qwen 因果 prefill（`text::qwen`，输出未经最终 Norm 的 `[L, hidden]` 与
//! 逐 token 模态标签）。
//!
//! 分段
//! - [`PromptHost::prepare`]：展示 + 视觉塔 + BPE，产出 [`PreparedPrompt`]
//! - [`PromptHost::forward`]：MRoPE + 词嵌入组装 + Qwen prefill
//!   未归一化 context 与标签）。
//!
//! 约束：
//! - 主机参考计算 f32（内积/softmax 归约 f64）；接口按可整体替换为设备后端设计；
//! - 音频波形不进 Qwen：配对音轨与独立音频只贡献 `<Audio j>: ` 文本标签
//!   （音轨标签在视频标签之前，见 `h3_prompt`）；
//! - 素材顺序 = `pictures`（参考图）→ `videos` → 独立音频
//!   （计数），与请求的稳定 ID 语义一致；
//! - 标签串/模板默认值待对照服务器 comfy 源码，由 `LabelSpec` 参数化；
//! - 视觉占位标签为 0、普通文本为 1、音频标签为 2（不能全设为文本）。
//!
//! 形状/单位：
//! - 输入像素 f32 [0, 1]，行主序 W×H×3；时间单位秒；
//! - 输出 context `[L, hidden]`（hidden = Qwen 隐藏宽，即 DiT text_dim）；
//! - `positions` 为逐 token 整数 (时间, 高, 宽)，供 MRoPE。

#[cfg(feature = "sm70")]
use std::cell::{Cell, RefCell};

use crate::error::{Error, Result};
use crate::text::Tag;
use crate::text::bpe::{LabelSpec, Material, Tokenizer, h3_prompt};
use crate::text::display::{
    DisplayOptions, Frame, PatchMeta, VisionGrid, patch_picture, patch_video,
};
use crate::text::mrope;
use crate::text::qwen::{EmbedStore, Qwen};
use crate::text::vision::Vision;

/// 提示词侧静图（参考图；已解复用并缩放到各自画布）。
///
/// 形状：`pixels` 为 f32 [0, 1] 行主序 W×H×3。单位：像素。
#[derive(Clone, Copy, Debug)]
pub struct PictureInput<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [f32],
    /// 绑定目标像素帧号（参考图 = 0，仅 DiT 侧使用）。
    pub frame_index: usize,
}

/// 提示词侧参考视频（已解复用为 24 fps 帧序列）。
///
/// 形状：`frames` 每帧 f32 [0, 1] 行主序 W×H×3。单位：帧（24 fps）。
#[derive(Clone, Copy, Debug)]
pub struct VideoInput<'a> {
    pub width: usize,
    pub height: usize,
    pub frames: &'a [&'a [f32]],
    /// 有配对音轨（`<Audio j>: ` 标签在视频标签之前）。
    pub has_soundtrack: bool,
}

/// 一次提示词编码任务。
///
/// 素材顺序：`pictures`（参考图）→ `videos` → 独立音频
/// （计数），与请求素材数组的稳定 ID 顺序一致。
///
/// 所有权：非拥有视图；生命周期由调用方持有的像素缓冲保证（同一函数内）。
#[derive(Clone, Copy, Debug)]
pub struct PromptJob<'a> {
    pub prompt: &'a str,
    pub pictures: &'a [PictureInput<'a>],
    pub videos: &'a [VideoInput<'a>],
    /// 独立音频条数（只有标签，波形不进 Qwen）。
    pub audios: usize,
}

/// 展示 + 视觉塔 + BPE 之后的中间产物（Qwen 前向之前）。
///
/// 缓存粒度：BPE ids、patch 视觉特征与时间戳都是 Qwen 之外的确定性
/// 产物，可整体缓存（序列化见 `execute::PreparedPromptBytes`）。
///
/// 形状：`ids`/`tags`/`positions` 长度 `token_count`；`vision` 为
/// `[占位数, hidden]`（占位段顺序与 ids 中 IMAGE_PAD 顺序一致）。
/// 单位：token、秒。所有权：独立持有。
#[derive(Clone, Debug)]
pub struct PreparedPrompt {
    pub ids: Vec<u32>,
    pub tags: Vec<Tag>,
    pub positions: Vec<[usize; 3]>,
    pub block_times: Vec<f32>,
    pub vision: Vec<f32>,
    /// 视觉占位顺序的三层特征，每层 [pads, hidden]。
    pub deepstack: Vec<Vec<f32>>,
    /// 视觉塔实际输入顺序的逐素材摘要（纯 T2VA 时为空）。
    pub digests: Vec<MaterialDigest>,
    pub token_count: usize,
}

/// 一个素材实际送入视觉塔的输入摘要（展示预处理结果，prepare 阶段计算）。
///
/// 形状：`grid` 为展示网格（每边 patch 数）；`content` 为展示后 patch
/// 张量的 FNV-1a。所有权：值类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaterialDigest {
    /// 展示网格（每边 patch 数）。
    pub grid: VisionGrid,
    /// 源帧数（静图 1；视频 = 解复用帧数）。
    pub frames: usize,
    /// 是否带配对音轨（影响标签顺序）。
    pub has_soundtrack: bool,
    /// 展示后 patch 张量的 FNV-1a（`execute::f32_fingerprint`）。
    pub content: u64,
}

/// 提示词编码结果。
///
/// 形状：`context` 行主序 `[L, hidden]`；`tags` 与 `positions` 长度 L。
/// 单位：token。所有权：独立持有（与输入像素解耦）。
#[derive(Clone, Debug)]
pub struct PromptOutput {
    /// 未经最终 Norm 的 context `[L, hidden]`。
    pub context: Vec<f32>,
    /// 逐 token 模态标签（Vision=0 / Text=1 / Audio=2）。
    pub tags: Vec<Tag>,
    /// 逐 token (时间, 高, 宽) 整数位置。
    pub positions: Vec<[usize; 3]>,
    /// 视觉块时间戳（秒），与提示词 `block_times` 一致。
    pub block_times: Vec<f32>,
    /// token 总数 L。
    pub token_count: usize,
}

#[derive(Clone, Debug)]
enum PromptBackend {
    Reference {
        vision: Vision,
        qwen: Qwen,
    },
    #[cfg(feature = "sm70")]
    TextGpu {
        config: crate::text::qwen::QwenConfig,
        source: crate::text::weights::WeightSource,
    },
}

/// 主机负责分词与输入组装；生产文本后端只在 Prompt 阶段持有 GPU 权重。
///
/// 所有权：`PromptHost` 独占 tokenizer、后端与词嵌入；sm70 下 Qwen 四卡会话
/// 与视觉塔权重在首次使用时惰性装载；批量编码显式开启保留后跨提示词共用，
/// 单条 `generate` 默认在 `forward` 返回时释放，避免 Prompt→Sample 显存叠加。
/// 错误条件：展示尺寸不是 32 倍数；视觉特征与占位数不符；id 越界；
/// 配置/权重不自洽（构造时已校验，见各组件）。
pub struct PromptHost {
    labels: LabelSpec,
    tokenizer: Tokenizer,
    backend: PromptBackend,
    embeds: EmbedStore,
    /// sm70 批量编码复用的四卡 Qwen 会话；首次 forward 按需装载，之后只
    /// 重算当前提示词的 prefill，不再打开/上传模型权重。
    #[cfg(feature = "sm70")]
    gpu_qwen: RefCell<crate::text::gpu::QwenTp4Runtime>,
    /// sm70 视觉塔权重同样跨提示词复用。
    #[cfg(feature = "sm70")]
    gpu_vision: RefCell<Option<crate::text::gpu::VisionWeightsF16>>,
    /// 仅批量编码显式保持 GPU 会话；单条 generate 在 forward 返回时释放。
    #[cfg(feature = "sm70")]
    retain_gpu_cache: Cell<bool>,
}

impl std::fmt::Debug for PromptHost {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PromptHost")
            .field("hidden", &self.hidden())
            .field("backend", &self.backend)
            .finish()
    }
}

impl Clone for PromptHost {
    fn clone(&self) -> Self {
        Self {
            labels: self.labels.clone(),
            tokenizer: self.tokenizer.clone(),
            backend: self.backend.clone(),
            embeds: self.embeds.clone(),
            // 克隆出的主机拥有独立缓存；GPU 会话/视觉权重按需重新装载。
            #[cfg(feature = "sm70")]
            gpu_qwen: RefCell::new(crate::text::gpu::QwenTp4Runtime::default()),
            #[cfg(feature = "sm70")]
            gpu_vision: RefCell::new(None),
            #[cfg(feature = "sm70")]
            retain_gpu_cache: Cell::new(false),
        }
    }
}

impl PromptHost {
    pub fn new(
        labels: LabelSpec,
        tokenizer: Tokenizer,
        vision: Vision,
        qwen: Qwen,
        embeds: EmbedStore,
    ) -> Self {
        Self {
            labels,
            tokenizer,
            backend: PromptBackend::Reference { vision, qwen },
            embeds,
            #[cfg(feature = "sm70")]
            gpu_qwen: RefCell::new(crate::text::gpu::QwenTp4Runtime::default()),
            #[cfg(feature = "sm70")]
            gpu_vision: RefCell::new(None),
            #[cfg(feature = "sm70")]
            retain_gpu_cache: Cell::new(false),
        }
    }

    /// 视觉塔与文本 TP4：持有词表与源文件路径，推理时按层装入四卡；未登记量化布局直接拒绝。
    #[cfg(feature = "sm70")]
    pub fn text_gpu(
        config: crate::text::qwen::QwenConfig,
        source: crate::text::weights::WeightSource,
    ) -> Result<Self> {
        use crate::text::weights::{WeightSource, load_embeddings};
        config.check()?;
        config.check_tp4()?;
        let (path, embedding_source) = match &source {
            WeightSource::Int4ConvRot(path) => {
                if crate::weights::convrot::Int4Layout::registered_layout().is_none() {
                    return Err(Error::spec(
                        "Qwen INT4 ConvRot 布局未核验，需原始打包实现与数值对照",
                    )
                    .with_path(path.display().to_string()));
                }
                (path, WeightSource::Bf16(path.clone()))
            }
            WeightSource::Bf16(path) | WeightSource::Fp16(path) => (path, source.clone()),
        };
        let embeds = load_embeddings(path, embedding_source, config.vocab, config.hidden)?;
        Ok(Self {
            labels: LabelSpec::default(),
            tokenizer: Tokenizer::h3()?,
            backend: PromptBackend::TextGpu { config, source },
            embeds,
            gpu_qwen: RefCell::new(crate::text::gpu::QwenTp4Runtime::default()),
            gpu_vision: RefCell::new(None),
            retain_gpu_cache: Cell::new(false),
        })
    }

    /// Qwen 隐藏宽（= DiT text_dim）。
    pub fn hidden(&self) -> usize {
        match &self.backend {
            PromptBackend::Reference { qwen, .. } => qwen.config().hidden,
            #[cfg(feature = "sm70")]
            PromptBackend::TextGpu { config, .. } => config.hidden,
        }
    }

    /// 仅在批量编码时显式开启跨提示词 GPU 缓存复用。单条 `generate`
    /// 不调用此方法：`forward` 返回时自动释放 Qwen/视觉塔会话，确保进入
    /// DiT Sample 前文本编码器占用的显存已经归还。
    pub fn retain_gpu_cache_across_prompts(&self) {
        #[cfg(feature = "sm70")]
        self.retain_gpu_cache.set(true);
    }

    /// 立即释放 Qwen/视觉塔 GPU 缓存；主机参考后端为 no-op。sm70 下
    /// 会话 Drop 会同步流并释放设备权重/显存。
    pub fn release_gpu_cache(&self) {
        #[cfg(feature = "sm70")]
        {
            *self.gpu_qwen.borrow_mut() = crate::text::gpu::QwenTp4Runtime::default();
            *self.gpu_vision.borrow_mut() = None;
        }
    }

    /// 词表行数（校验用）。
    pub fn vocab(&self) -> usize {
        self.embeds.vocab()
    }

    /// 展示预处理 + 视觉塔 + BPE（Qwen 之前）。
    ///
    /// 顺序：素材展示（逐素材，顺序与 `h3_prompt` 的占位顺序一致）→
    /// 视觉塔（逐素材拼接）→ BPE 标签与视觉占位（不套对话模板）→
    /// 占位数与视觉特征数核对。
    ///
    /// 错误条件：素材超限（`h3_prompt`）；展示失败；视觉特征数 ≠ 占位数
    /// （Shape）。
    pub fn prepare(&self, job: &PromptJob<'_>) -> Result<PreparedPrompt> {
        self.prepare_ordered(job, &[])
    }

    /// 展示 + 视觉塔 + BPE（按请求参考列表定序，Qwen 之前）。
    ///
    /// 视图/素材定序见 [`views_and_materials`]；本方法在其上补视觉塔
    /// 特征与占位核对。
    pub(super) fn prepare_ordered(
        &self,
        job: &PromptJob<'_>,
        refs: &[super::Reference],
    ) -> Result<PreparedPrompt> {
        let views = display_views(job)?;
        let (views, materials) = views_and_materials(views, job, refs)?;
        let (vision_features, deepstack) = self.vision_features(&views)?;
        let tokens = h3_prompt(&self.tokenizer, self.labels, &materials, job.prompt)?;
        let pads = tokens
            .ids
            .iter()
            .filter(|&&id| id == crate::text::bpe::IMAGE_PAD)
            .count();
        if vision_features.len() != pads * self.hidden() {
            return Err(Error::shape(format!(
                "视觉特征 {} 不是占位 {pads} × hidden {}",
                vision_features.len(),
                self.hidden()
            )));
        }
        let token_count = tokens.ids.len();
        Ok(PreparedPrompt {
            ids: tokens.ids,
            tags: tokens.tags,
            positions: tokens.positions,
            block_times: tokens.block_times,
            vision: vision_features,
            deepstack,
            digests: material_digests(&views),
            token_count,
        })
    }

    /// MRoPE + 词嵌入组装 + Qwen prefill（消费 [`PreparedPrompt`]）。
    ///
    /// 错误条件：标签数与 token 数不符；视觉特征数 ≠ 占位数
    /// （`assemble_inputs`）；角度表不符（`Qwen::forward`）。
    pub fn forward(&self, prepared: &PreparedPrompt) -> Result<PromptOutput> {
        // 单条路径（未显式开启批量复用）在任何返回路径都释放 GPU 缓存；
        // 尤其保证 Prompt→Sample 之间 Qwen 显存先于 DiT 权重释放。
        #[cfg(feature = "sm70")]
        let _gpu_release = (!self.retain_gpu_cache.get()).then(|| GpuCacheReleaseGuard(self));
        let positions: Vec<[f32; 3]> = prepared
            .positions
            .iter()
            .map(|[t, h, w]| [*t as f32, *h as f32, *w as f32])
            .collect();
        let embeds = crate::text::qwen::assemble_inputs(
            &self.embeds,
            &prepared.ids,
            &prepared.tags,
            &prepared.vision,
        )?;
        let context = match &self.backend {
            PromptBackend::Reference { qwen, .. } => {
                let config = qwen.config();
                let inv_freqs = mrope::inverse_frequencies(config.rope_freqs, config.rope_base);
                qwen.forward(&embeds, &mrope::angles(&positions, &inv_freqs))?
            }
            #[cfg(feature = "sm70")]
            PromptBackend::TextGpu { config, source } => {
                if !prepared.vision.is_empty() && prepared.deepstack.len() != 3 {
                    return Err(Error::shape("Qwen3-VL 需要三层 DeepStack 特征"));
                }
                let mut deep = Vec::new();
                for features in &prepared.deepstack {
                    if features.len() != prepared.vision.len() {
                        return Err(Error::shape("DeepStack 特征长度与视觉占位不符"));
                    }
                    let mut rows = vec![0u16; embeds.len()];
                    for ((i, _), src) in prepared
                        .ids
                        .iter()
                        .enumerate()
                        .filter(|(_, id)| **id == crate::text::bpe::IMAGE_PAD)
                        .zip(features.chunks_exact(config.hidden))
                    {
                        for (dst, &v) in rows[i * config.hidden..].iter_mut().zip(src) {
                            *dst = crate::weights::load::f32_to_f16_bits(v);
                        }
                    }
                    deep.push(rows);
                }
                self.gpu_qwen
                    .borrow_mut()
                    .encode(config, source, &embeds, &positions, &deep)?
            }
        };
        Ok(PromptOutput {
            context,
            tags: prepared.tags.clone(),
            positions: prepared.positions.clone(),
            block_times: prepared.block_times.clone(),
            token_count: prepared.ids.len(),
        })
    }

    /// 编码一次提示词（全链路，等价 `prepare` + `forward`）。
    pub fn encode(&self, job: &PromptJob<'_>) -> Result<PromptOutput> {
        let prepared = self.prepare(job)?;
        self.forward(&prepared)
    }

    /// 视觉塔（逐素材；token 序 = 块 → 块行 → 块列，拼接后与占位段一致）。
    fn vision_features(&self, views: &[MaterialView]) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let mut base = Vec::new();
        let mut deep: Vec<Vec<f32>> = Vec::new();
        #[cfg(feature = "sm70")]
        let mut vision_cache = self.gpu_vision.borrow_mut();
        for view in views {
            let encoded = match &self.backend {
                PromptBackend::Reference { vision, .. } => {
                    vision.encode(&view.patches, &view.meta, &view.grid)?
                }
                #[cfg(feature = "sm70")]
                PromptBackend::TextGpu { source, .. } => {
                    use crate::text::weights::WeightSource::*;
                    let path = match source {
                        Int4ConvRot(p) | Bf16(p) | Fp16(p) => p,
                    };
                    let source = match source {
                        Int4ConvRot(_) => Bf16(path.clone()),
                        other => other.clone(),
                    };
                    if vision_cache.is_none() {
                        *vision_cache = Some(crate::text::gpu::load_vision_weights_f16(
                            path,
                            source,
                            &crate::text::vision::VisionConfig::catalog(),
                        )?);
                    }
                    let w = vision_cache.as_ref().expect("上方已按需装载视觉塔权重");
                    crate::text::vision_gpu::encode(w, &view.patches, &view.meta, &view.grid)?
                }
            };
            base.extend(encoded.base);
            deep.resize_with(encoded.deepstack.len(), Vec::new);
            for (dst, src) in deep.iter_mut().zip(encoded.deepstack) {
                dst.extend(src);
            }
        }
        Ok((base, deep))
    }
}

/// 单条提示词前向返回时自动释放 GPU 文本/视觉权重；批量编码显式保留时
/// 不创建该守卫。
#[cfg(feature = "sm70")]
struct GpuCacheReleaseGuard<'a>(&'a PromptHost);

#[cfg(feature = "sm70")]
impl Drop for GpuCacheReleaseGuard<'_> {
    fn drop(&mut self) {
        self.0.release_gpu_cache();
    }
}

/// 展示预处理（逐素材；顺序：静图 → 视频，与 BPE 占位顺序一致）。
///
/// 纯函数（无后端依赖）：像素形状不符报 Shape，参考视频帧序列为空报
/// Spec。`generate --saved-prompt` 的素材摘要重算也走这里。
fn display_views(job: &PromptJob<'_>) -> Result<Vec<MaterialView>> {
    let mut views: Vec<MaterialView> = Vec::with_capacity(job.pictures.len() + job.videos.len());
    for picture in job.pictures {
        if picture.pixels.len() != picture.width * picture.height * 3 {
            return Err(Error::shape(format!(
                "静图像素 {} 不是 {}×{}×3",
                picture.pixels.len(),
                picture.width,
                picture.height
            )));
        }
        let frame = Frame {
            width: picture.width,
            height: picture.height,
            pixels: picture.pixels,
        };
        let media = patch_picture(&frame)?;
        views.push(MaterialView {
            kind: MaterialKind::Picture,
            patches: media.patches,
            meta: media.meta,
            grid: media.grid,
            frames: 1,
        });
    }
    for video in job.videos {
        if video.frames.is_empty() {
            return Err(Error::spec("参考视频帧序列为空"));
        }
        for frame in video.frames {
            if frame.len() != video.width * video.height * 3 {
                return Err(Error::shape(format!(
                    "参考视频帧像素 {} 不是 {}×{}×3",
                    frame.len(),
                    video.width,
                    video.height
                )));
            }
        }
        let frames: Vec<Frame<'_>> = video
            .frames
            .iter()
            .map(|pixels| Frame {
                width: video.width,
                height: video.height,
                pixels,
            })
            .collect();
        let mut media = patch_video(&frames, DisplayOptions::default())?;
        // H3 补齐奇数尾帧时同时复制原时间戳。
        if media.frame_times.len() % 2 == 1 {
            let t = *media.frame_times.last().unwrap();
            let start = media.meta.len() - media.grid.patches();
            for p in &mut media.meta[start..] {
                p.timestamp = t;
            }
        }
        views.push(MaterialView {
            kind: MaterialKind::Video {
                has_soundtrack: video.has_soundtrack,
            },
            patches: media.patches,
            meta: media.meta,
            grid: media.grid,
            frames: video.frames.len(),
        });
    }
    Ok(views)
}

/// 按请求参考列表重排展示视图与 BPE 素材（图/剪辑交错，音频只进素材）。
///
/// `refs` 为空时保持 job 序（静图 → 视频 → 独立音频计数）。
/// 错误条件：参考列表与视觉素材数不符（Shape）。
fn views_and_materials(
    views: Vec<MaterialView>,
    job: &PromptJob<'_>,
    refs: &[super::Reference],
) -> Result<(Vec<MaterialView>, Vec<Material>)> {
    if refs.is_empty() {
        let materials = materials_of(&views, job.audios);
        return Ok((views, materials));
    }
    use super::Reference;
    let mut views = views;
    let clips = views.split_off(job.pictures.len());
    let (mut pics, mut clips) = (views.into_iter(), clips.into_iter());
    let mut ordered = Vec::new();
    let mut materials = Vec::new();
    for item in refs {
        let view = match item {
            Reference::Audio(_) => {
                materials.push(Material::Audio);
                continue;
            }
            Reference::Picture(_) => pics.next(),
            Reference::Clip { .. } => clips.next(),
        }
        .ok_or_else(|| Error::shape("参考列表与视觉素材数不符"))?;
        materials.extend(materials_of(std::slice::from_ref(&view), 0));
        ordered.push(view);
    }
    Ok((ordered, materials))
}

/// 一个视觉素材的展示预处理结果（类型 + patch 张量 + 元数据 + 网格）。
struct MaterialView {
    /// 视频带音轨（标签顺序用）；静图为 false。
    kind: MaterialKind,
    patches: Vec<f32>,
    meta: Vec<PatchMeta>,
    grid: VisionGrid,
    /// 源帧数（静图 1；视频 = 解复用帧数）。
    frames: usize,
}

#[derive(Clone, Copy)]
enum MaterialKind {
    Picture,
    Video { has_soundtrack: bool },
}

/// 展示视图 → BPE 素材（顺序即占位顺序；每块时间戳取块首 patch）。
fn materials_of(views: &[MaterialView], audios: usize) -> Vec<Material> {
    let mut materials: Vec<Material> = Vec::with_capacity(views.len() + audios);
    for view in views {
        match view.kind {
            MaterialKind::Picture => materials.push(Material::Picture { grid: view.grid }),
            MaterialKind::Video { has_soundtrack } => {
                let blocks = view.meta.len() / view.grid.patches();
                let times = (0..blocks)
                    .map(|block| view.meta[block * view.grid.patches()].timestamp)
                    .collect::<Vec<_>>();
                materials.push(Material::Video {
                    grid: view.grid,
                    times,
                    audio: has_soundtrack,
                });
            }
        }
    }
    for _ in 0..audios {
        materials.push(Material::Audio);
    }
    materials
}

/// 展示视图 → 素材摘要（顺序即视觉塔实际输入顺序）。
fn material_digests(views: &[MaterialView]) -> Vec<MaterialDigest> {
    views
        .iter()
        .map(|view| MaterialDigest {
            grid: view.grid,
            frames: view.frames,
            has_soundtrack: match view.kind {
                MaterialKind::Video { has_soundtrack } => has_soundtrack,
                MaterialKind::Picture => false,
            },
            content: super::execute::f32_fingerprint(&view.patches),
        })
        .collect()
}

/// 参考素材「实际视觉预处理输入」摘要（不跑视觉塔、不跑 Qwen、
/// 不加载任何模型权重）。
///
/// 顺序即视觉塔实际输入顺序（参考列表序，图/剪辑交错），与
/// `prepare_ordered` 的 `digests` 逐位一致；供 `prompt_store` 在
/// encode-prompt 与 generate --saved-prompt 两端用同一口径重算指纹。
///
/// 错误条件：展示失败（Shape/Spec，与 `PromptHost::prepare` 一致）；
/// 参考列表与视觉素材数不符（Shape）。
pub fn reference_digests(
    job: &PromptJob<'_>,
    refs: &[super::Reference],
) -> Result<Vec<MaterialDigest>> {
    let views = display_views(job)?;
    let (ordered, _materials) = views_and_materials(views, job, refs)?;
    Ok(material_digests(&ordered))
}
