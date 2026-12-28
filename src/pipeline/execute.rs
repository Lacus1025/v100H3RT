//! 生成执行器（状态机）。
//!
//! 功能：
//! - [`GenerateRequest`]：解析 examples/*.json 同构请求（三种模式：
//!   文生音视频 T2VA / 首帧尾帧 FL / 多素材参考 Ref2VA）；几何与时间沿用
//!   [`Grid`]（$k=\lceil\max(F_{req}-5,0)/17\rceil$、$F=17k+5$、
//!   $T_v=5k+2$、$T_a=\operatorname{round}(40F/24)$）；
//! - [`Executor`]：阶段序列按 `offload::schedule(has_visual, has_audio)`
//!   （Prompt → EncodeVideo → EncodeAudio → Sample → DecodeVideo →
//!   DecodeAudio → Mux），每阶段 前置检查（模型/素材/预算，
//!   `BlockBudget::choose` 接入：预算不足报申请量与规划项）→ 执行（主机
//!   参考路径）→ 阶段产物交接（按 `offload::stage::StageOffloadPlan` 的
//!   「切换时保留」清单）→ 后检查（非有限值、形状对账）；
//! - [`Sampler`]：采样执行器接口；默认实现 [`HostReferenceSampler`] 为主机
//!   f32 稠密前向，`sm70` 由四卡引擎实现同一接口；
//! - [`CacheHooks`]：prompt/context/refiner/latent 四类缓存钩子，默认使用
//!   始终未命中的 [`MissHooks`]，可替换为 `src/cache` 中的实现；
//! - 可复现噪声：seed → 确定性 latent 初值（[`SplitMix64`] + Box-Muller）。
//!
//! 约束：
//! - 只做 FP16 生产语义；主机参考路径只允许在测试与显式 `--host-reference`
//!   调试开关下运行，不是生产 CPU 回退；sm70 缺失时生产路径报错；
//! - 不检查、不终止、不驱逐其他用户 GPU 进程；`CUDA_VISIBLE_DEVICES`
//!   由调用方传（本模块主机侧不接触设备）；
//! - 任一阶段失败：释放本次申请的资源、清理本次临时文件（不删已有文件），
//!   错误带阶段名与本次申请量（[`StageError`]）；
//! - 取消：[`Executor::cancel`] 置位后在阶段/步边界唤醒（`offload::stage::
//!   CancelPlan` 语义：cancel < wake_i、confirm_i < reclaim_i；主机参考为
//!   同步检查点，GPU 已提交工作以事件等待后再回收）；
//! - 模型权重与媒体素材由调用方提供；测试使用合成小权重。
//!
//! 形状/单位约定：
//! - 像素 f32 [0, 1] 行主序 W×H×3；latent f32 行主序（视频 [C,F,H,W]、
//!   音频 [C,2,S]）；时间单位秒；24 fps / 32 kHz 双声道；
//! - 目标视频 latent 网格 [video_channels, T_v, H/16, W/16]，目标音频
//!   [audio_channels, 2, T_a]（T_v/T_a 见 Grid）；
//! - 条件 latent 保留原始网格与有效时长（不缩放、不替代）。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::config::ModelSpec;
use crate::dit::block::forward as block_forward;
use crate::dit::layout::{ConditionSegmentKind, ConditionalLayout, KeyframeShape, ReferenceShape};
use crate::dit::model::{Dit, Weights, linear, rms_norm, vector};
use crate::dit::patch::{pack_audio, pack_video, unpack_audio, unpack_video};
use crate::dit::refiner::refine_text;
use crate::dit::timestep::ConditionalStepTimesteps;
use crate::error::{Error, Result};
use crate::lora::parse::Catalog;
use crate::media::async_mux::{AsyncMuxConfig, AsyncMuxPipeline};
use crate::media::demux::{self, AudioDemux, VideoDemux};
use crate::media::mux::{MuxPlan, Muxer, PcmChunk, VideoChunk};
use crate::media::tool::FfmpegTool;
use crate::offload::stage::StageOffloadPlan;
use crate::offload::{Stage, schedule};
use crate::pipeline::prompt::{PictureInput, PromptHost, PromptJob, VideoInput};
use crate::pipeline::window::{
    Boundary, ContinuityAndSyncReport, WindowPlan, assemble, continuity_report, noise_window,
    window_weights,
};
use crate::pipeline::{Family, Grid, Reference};
use crate::sampler::{Schedule, euler_step};
use crate::text::Tag;
use crate::text::bpe::{MAX_AUDIOS, MAX_PICTURES, MAX_VIDEOS};
use crate::vae::audio::{AudioDecoder, AudioEncoder, AudioWaveform};
use crate::vae::inputs;
use crate::vae::video::{EncodeMode, VideoDecoder, VideoEncoder};
use crate::weights::budget::{BlockBudget, Budget, ChunkChoices};

/// 逻辑 TP4 rank 数（预算口径固定四卡）。
const RANKS: usize = 4;

// ===========================================================================
// 可复现噪声
// ===========================================================================

/// SplitMix64 确定性随机数生成器（噪声初值，不引入随机依赖）。
///
/// 四卡同初值约定：四个 rank 用同一 seed 生成同一 latent 初值
/// 引擎按 rank 分发同一初值（模型契约「输入所有 rank 共用同一份」）。
///
/// 形状/布局：无状态外字段。单位：u64/f64/f32。
/// 所有权：独占。错误条件：无。
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// 标准 SplitMix64 步进：
    /// $z = \mathrm{finalizer}(\texttt{state} \mathrel{+}= \gamma)$，
    /// $\gamma = \mathtt{0x9E3779B97F4A7C15}$。
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// U(0, 1)，53 位精度。
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// 标准正态 N(0, 1)（Box-Muller；只取余弦支，正弦支丢弃，
    /// 序列由 seed 唯一确定）。
    pub fn next_normal(&mut self) -> f32 {
        let u1 = 1.0 - self.next_f64();
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        (radius * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

/// 目标 latent 初值（可复现噪声）：
/// 视频 `[C, F, H, W]`、音频 `[C, 2, S]`，均为 N(0, 1) f32 行主序。
///
/// 固定值约定：同 seed 同形状两次调用逐位相同；不同 seed 结果不同。
pub fn init_latents(
    seed: u64,
    video_shape: [usize; 4],
    audio_shape: [usize; 3],
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = SplitMix64::new(seed);
    let video: Vec<f32> = (0..video_shape.iter().product::<usize>())
        .map(|_| rng.next_normal())
        .collect();
    let audio: Vec<f32> = (0..audio_shape.iter().product::<usize>())
        .map(|_| rng.next_normal())
        .collect();
    (video, audio)
}

// ===========================================================================
// 请求
// ===========================================================================

/// 请求的两种模式（生成管线「两种请求」）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// 文生音视频：不带参考素材，跳过输入 VAE。
    T2va,
    /// 多素材参考：多图、视频、音轨。
    Reference,
}

/// 请求的四个模型路径（相对 catalog 根）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Models {
    pub dit: String,
    pub text: String,
    pub video_vae: String,
    pub audio_vae: String,
}

/// Turbo 加速器（可选）：路径（相对 catalog 根）+ 强度。
#[derive(Clone, Debug, PartialEq)]
pub struct TurboSpec {
    pub path: String,
    /// 有限正数；强度位模式进缓存键（LoRA 代次）。
    pub strength: f32,
}

/// 生成请求（examples/*.json 同构）。
///
/// 形状/单位：像素（32 倍数）、帧（24 fps）、样本（32 kHz）、字节路径。
/// 所有权：独立持有；素材/输出路径相对 `base_dir`（请求文件目录），
/// 模型路径相对 catalog 根（执行器配置提供）。
/// 错误条件：见 `read`（字段缺失/类型不符/几何非法/素材超限）。
#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub family: Family,
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    /// 用户请求帧数（未对齐）。
    pub frames_req: usize,
    pub seed: u64,
    pub steps: usize,
    pub models: Models,
    pub turbo: Option<TurboSpec>,
    /// 按素材数组顺序（稳定 ID 从 1 编号）。
    pub references: Vec<Reference>,
    /// 成品输出路径（相对请求文件目录）。
    pub output: PathBuf,
    /// 目标时间网格（`Grid::target` 已对齐）。
    pub grid: Grid,
    /// 请求文件所在目录（素材/输出路径基准）。
    base_dir: PathBuf,
}

impl GenerateRequest {
    /// 解析请求文件。
    ///
    /// 校验（失败均带字段名/路径诊断）：
    /// - 未知顶层字段、缺失必需字段（family/prompt/width/height/frames/
    ///   seed/steps/models/output）、类型不符（family 只接受 "ref2va"）；
    /// - 几何：宽高为正 32 倍数、帧数为正（`Grid::target`）；steps ≥ 1；
    /// - models 四项非空且为相对路径；turbo 强度为有限正数；
    /// - 素材上限：图 ≤ 9、视频 ≤ 3、独立音频 ≤ 3（超限明确诊断）；
    ///   每个素材对象恰好一个 picture/video/audio 键（soundtrack 只随
    ///   video 出现）。
    ///
    /// 错误条件：文件不可读（Io）；JSON 损坏（Header，带 offset）；
    /// 上述任一校验失败（Spec/Shape，带字段名）。
    pub fn read(path: &Path) -> Result<Self> {
        let base_dir = path.parent().map(PathBuf::from).unwrap_or_default();
        let text = std::fs::read_to_string(path).map_err(|error| {
            Error::io(format!("读取请求失败: {error}")).with_path(path.display().to_string())
        })?;
        let root = crate::json::parse(&text).map_err(|error| {
            Error::header(format!(
                "请求 JSON 解析失败：{}（offset {}）",
                error.message, error.offset
            ))
        })?;
        let entries = root
            .as_object()
            .ok_or_else(|| Error::header("请求 JSON 顶层必须是对象"))?;

        let mut family = None;
        let mut prompt: Option<String> = None;
        let mut width = None;
        let mut height = None;
        let mut frames = None;
        let mut seed: Option<u64> = None;
        let mut steps = None;
        let mut models = None;
        let mut turbo = None;
        let mut references: Vec<Reference> = Vec::new();
        let mut output = None;

        for (name, value) in entries {
            match name.as_str() {
                "family" => family = Some(parse_family(value, path)?),
                "prompt" => {
                    prompt = Some(
                        value
                            .as_str()
                            .ok_or_else(|| {
                                Error::spec(format!("prompt 必须是字符串")).with_key(name.clone())
                            })?
                            .to_owned(),
                    )
                }
                "width" => width = Some(parse_uint(value, name, path)?),
                "height" => height = Some(parse_uint(value, name, path)?),
                "frames" => frames = Some(parse_uint(value, name, path)?),
                "seed" => seed = Some(parse_u64(value, name, path)?),
                "steps" => steps = Some(parse_uint(value, name, path)?),
                "models" => models = Some(parse_models(value, path)?),
                "turbo" => turbo = Some(parse_turbo(value, path)?),
                "references" => references = parse_references(value, path)?,
                "output" => output = Some(parse_rel_path(value, name, path)?),
                other => {
                    return Err(
                        Error::spec(format!("未知请求字段 {other:?}")).with_key(other.to_owned())
                    );
                }
            }
        }

        let family = family.ok_or_else(|| Error::spec("缺少请求字段 family"))?;
        let prompt = prompt.ok_or_else(|| Error::spec("缺少请求字段 prompt"))?;
        let width = width.ok_or_else(|| Error::spec("缺少请求字段 width"))?;
        let height = height.ok_or_else(|| Error::spec("缺少请求字段 height"))?;
        let frames = frames.ok_or_else(|| Error::spec("缺少请求字段 frames"))?;
        let seed = seed.ok_or_else(|| Error::spec("缺少请求字段 seed"))?;
        let steps = steps.ok_or_else(|| Error::spec("缺少请求字段 steps"))?;
        let models = models.ok_or_else(|| Error::spec("缺少请求字段 models"))?;
        let output = output.ok_or_else(|| Error::spec("缺少请求字段 output"))?;

        if steps == 0 {
            return Err(Error::spec("steps 必须为正（0 步不调用模型）"));
        }
        let grid = Grid::target(width, height, frames)?;

        Ok(Self {
            family,
            prompt,
            width,
            height,
            frames_req: frames,
            seed,
            steps,
            models,
            turbo,
            references,
            output,
            grid,
            base_dir,
        })
    }

    /// 模式（由参考素材存在性决定）。
    pub fn mode(&self) -> Mode {
        if !self.references.is_empty() {
            Mode::Reference
        } else {
            Mode::T2va
        }
    }

    /// 是否需要输入视觉 VAE（图片/视频参考）。
    pub fn has_visual(&self) -> bool {
        self.references
            .iter()
            .any(|reference| !matches!(reference, Reference::Audio(_)))
    }

    /// 是否需要输入音频 VAE（独立音频或配对音轨）。
    pub fn has_audio(&self) -> bool {
        self.references.iter().any(|reference| match reference {
            Reference::Audio(_) => true,
            Reference::Clip { soundtrack, .. } => soundtrack.is_some(),
            Reference::Picture(_) => false,
        })
    }

    /// 素材数组中各类型数量（图/视频/独立音频）。
    pub fn reference_counts(&self) -> (usize, usize, usize) {
        let (mut pictures, mut videos, mut audios) = (0usize, 0usize, 0usize);
        for reference in &self.references {
            match reference {
                Reference::Picture(_) => pictures += 1,
                Reference::Clip { .. } => videos += 1,
                Reference::Audio(_) => audios += 1,
            }
        }
        (pictures, videos, audios)
    }

    /// 相对请求文件目录解析路径。
    pub fn resolve(&self, relative: &Path) -> PathBuf {
        if relative.is_absolute() {
            relative.to_path_buf()
        } else {
            self.base_dir.join(relative)
        }
    }

    /// 请求文件目录。
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// 输出路径（绝对化）。
    pub fn output_abs(&self) -> PathBuf {
        self.resolve(&self.output)
    }

    /// 素材文件是否存在（Prompt 前置检查用；逐个带路径诊断）。
    pub fn check_media_files(&self) -> Result<()> {
        let check = |path: &Path| -> Result<()> {
            if path.is_file() {
                Ok(())
            } else {
                Err(Error::io(format!("素材文件不存在: {}", path.display()))
                    .with_path(path.display().to_string()))
            }
        };
        for reference in &self.references {
            match reference {
                Reference::Picture(path) => check(&self.resolve(path))?,
                Reference::Clip { video, soundtrack } => {
                    check(&self.resolve(video))?;
                    if let Some(soundtrack) = soundtrack {
                        check(&self.resolve(soundtrack))?;
                    }
                }
                Reference::Audio(path) => check(&self.resolve(path))?,
            }
        }
        Ok(())
    }

    /// Turbo 与 catalog 登记核对（家族 + 步数；未登记禁止静默忽略）。
    ///
    /// 错误条件：请求带 turbo 但适配器未登记在 catalog（Spec，带路径）；
    /// (family, steps) 不匹配（Spec，带双方值）。
    pub fn validate_turbo(&self, catalog: &Catalog) -> Result<()> {
        let Some(turbo) = &self.turbo else {
            return Ok(());
        };
        let entry = catalog.entry(&turbo.path).ok_or_else(|| {
            Error::spec(format!(
                "turbo 适配器 {} 未登记在 catalog（禁止静默忽略）",
                turbo.path
            ))
        })?;
        if entry.family != self.family || entry.steps != self.steps {
            return Err(Error::spec(format!(
                "Turbo 与底模家族或采样步数不匹配（适配器 {:?}/{} 步，请求 {:?}/{} 步）",
                entry.family, entry.steps, self.family, self.steps
            )));
        }
        Ok(())
    }
}

fn parse_family(value: &crate::json::Value, path: &Path) -> Result<Family> {
    match value.as_str() {
        Some("ref2va") => Ok(Family::Ref2va),
        _ => Err(Error::spec(format!(
            "family 必须是 \"ref2va\"，实际 {:?}",
            value.as_str().unwrap_or("<非字符串>")
        ))
        .with_path(path.display().to_string())),
    }
}

fn parse_u64(value: &crate::json::Value, key: &str, path: &Path) -> Result<u64> {
    value.as_u64().ok_or_else(|| {
        Error::spec(format!("{key} 必须是非负整数"))
            .with_key(key.to_owned())
            .with_path(path.display().to_string())
    })
}

fn parse_uint(value: &crate::json::Value, key: &str, path: &Path) -> Result<usize> {
    parse_u64(value, key, path)?.try_into().map_err(|_| {
        Error::spec(format!("{key} 超出 usize 范围"))
            .with_key(key.to_owned())
            .with_path(path.display().to_string())
    })
}

fn parse_rel_path(value: &crate::json::Value, key: &str, path: &Path) -> Result<PathBuf> {
    let text = value
        .as_str()
        .ok_or_else(|| Error::spec(format!("{key} 必须是字符串路径")).with_key(key.to_owned()))?;
    if text.is_empty() {
        return Err(Error::spec(format!("{key} 路径不能为空")).with_key(key.to_owned()));
    }
    let relative = Path::new(text);
    if relative.is_absolute() {
        return Err(Error::spec(format!(
            "{key} 必须是相对路径（相对 {} 所在目录）",
            path.display()
        ))
        .with_key(key.to_owned()));
    }
    Ok(relative.to_path_buf())
}

fn parse_models(value: &crate::json::Value, path: &Path) -> Result<Models> {
    let entries = value
        .as_object()
        .ok_or_else(|| Error::spec("models 必须是对象").with_path(path.display().to_string()))?;
    let mut dit = None;
    let mut text = None;
    let mut video_vae = None;
    let mut audio_vae = None;
    for (name, item) in entries {
        let item = item
            .as_str()
            .ok_or_else(|| Error::spec(format!("models.{name} 必须是字符串路径")))?;
        if item.is_empty() {
            return Err(Error::spec(format!("models.{name} 路径不能为空")));
        }
        if Path::new(item).is_absolute() {
            return Err(Error::spec(format!(
                "models.{name} 必须是相对路径（相对 catalog 根）"
            )));
        }
        match name.as_str() {
            "dit" => dit = Some(item.to_owned()),
            "text" => text = Some(item.to_owned()),
            "video_vae" => video_vae = Some(item.to_owned()),
            "audio_vae" => audio_vae = Some(item.to_owned()),
            other => {
                return Err(
                    Error::spec(format!("未知 models 字段 {other:?}")).with_key(other.to_owned())
                );
            }
        }
    }
    Ok(Models {
        dit: dit.ok_or_else(|| Error::spec("models 缺少 dit"))?,
        text: text.ok_or_else(|| Error::spec("models 缺少 text"))?,
        video_vae: video_vae.ok_or_else(|| Error::spec("models 缺少 video_vae"))?,
        audio_vae: audio_vae.ok_or_else(|| Error::spec("models 缺少 audio_vae"))?,
    })
}

fn parse_turbo(value: &crate::json::Value, path: &Path) -> Result<TurboSpec> {
    let entries = value
        .as_object()
        .ok_or_else(|| Error::spec("turbo 必须是对象").with_path(path.display().to_string()))?;
    let mut turbo_path = None;
    let mut strength = None;
    for (name, item) in entries {
        match name.as_str() {
            "path" => {
                let text = item
                    .as_str()
                    .ok_or_else(|| Error::spec("turbo.path 必须是字符串路径"))?;
                if text.is_empty() || Path::new(text).is_absolute() {
                    return Err(Error::spec(
                        "turbo.path 必须是非空相对路径（相对 catalog 根）",
                    ));
                }
                turbo_path = Some(text.to_owned());
            }
            "strength" => {
                let number = item
                    .as_f64()
                    .ok_or_else(|| Error::spec("turbo.strength 必须是数字"))?;
                let value = number as f32;
                if !value.is_finite() || value <= 0.0 {
                    return Err(Error::spec(format!(
                        "turbo.strength {value} 必须是有限正数"
                    )));
                }
                strength = Some(value);
            }
            other => {
                return Err(
                    Error::spec(format!("未知 turbo 字段 {other:?}")).with_key(other.to_owned())
                );
            }
        }
    }
    Ok(TurboSpec {
        path: turbo_path.ok_or_else(|| Error::spec("turbo 缺少 path"))?,
        strength: strength.ok_or_else(|| Error::spec("turbo 缺少 strength"))?,
    })
}

fn parse_references(value: &crate::json::Value, path: &Path) -> Result<Vec<Reference>> {
    let items = value.as_array().ok_or_else(|| {
        Error::spec("references 必须是数组").with_path(path.display().to_string())
    })?;
    let mut references = Vec::new();
    for (position, item) in items.iter().enumerate() {
        let entries = item.as_object().ok_or_else(|| {
            Error::spec(format!("references[{position}] 必须是对象"))
                .with_path(path.display().to_string())
        })?;
        let mut picture = None;
        let mut clip_video = None;
        let mut soundtrack = None;
        let mut audio = None;
        for (name, field) in entries {
            match name.as_str() {
                "picture" => {
                    if picture.is_some() {
                        return Err(Error::spec(format!("references[{position}].picture 重复")));
                    }
                    picture = Some(field.as_str().ok_or_else(|| {
                        Error::spec(format!("references[{position}].picture 必须是字符串"))
                    })?);
                }
                "video" => {
                    if clip_video.is_some() {
                        return Err(Error::spec(format!("references[{position}].video 重复")));
                    }
                    clip_video = Some(field.as_str().ok_or_else(|| {
                        Error::spec(format!("references[{position}].video 必须是字符串"))
                    })?);
                }
                "soundtrack" => {
                    if soundtrack.is_some() {
                        return Err(Error::spec(format!(
                            "references[{position}].soundtrack 重复"
                        )));
                    }
                    soundtrack = Some(field.as_str().ok_or_else(|| {
                        Error::spec(format!("references[{position}].soundtrack 必须是字符串"))
                    })?);
                }
                "audio" => {
                    if audio.is_some() {
                        return Err(Error::spec(format!("references[{position}].audio 重复")));
                    }
                    audio = Some(field.as_str().ok_or_else(|| {
                        Error::spec(format!("references[{position}].audio 必须是字符串"))
                    })?);
                }
                other => {
                    return Err(Error::spec(format!(
                        "references[{position}] 未知字段 {other:?}"
                    )));
                }
            }
        }
        let mut kinds = 0usize;
        for present in [picture.is_some(), clip_video.is_some(), audio.is_some()] {
            if present {
                kinds += 1;
            }
        }
        if kinds != 1 {
            if soundtrack.is_some() && clip_video.is_none() {
                return Err(Error::spec(format!(
                    "references[{position}].soundtrack 只随 video 出现（素材对象须恰好一个 picture/video/audio 键，实际 {kinds}）"
                )));
            }
            return Err(Error::spec(format!(
                "references[{position}] 必须恰好一个 picture/video/audio 键（实际 {kinds}）"
            )));
        }
        if soundtrack.is_some() && clip_video.is_none() {
            return Err(Error::spec(format!(
                "references[{position}].soundtrack 只随 video 出现（音轨随视频对象绑定）"
            )));
        }
        let reference = match (picture, clip_video, audio) {
            (Some(text), None, None) => Reference::Picture(PathBuf::from(text)),
            (None, Some(text), None) => Reference::Clip {
                video: PathBuf::from(text),
                soundtrack: soundtrack.map(PathBuf::from),
            },
            (None, None, Some(text)) => Reference::Audio(PathBuf::from(text)),
            _ => unreachable!("kinds == 1"),
        };
        references.push(reference);
    }
    // 上限（超限明确诊断；音轨随视频绑定，不占独立音频名额）。
    let (pictures, videos, audios) = (
        references
            .iter()
            .filter(|r| matches!(r, Reference::Picture(_)))
            .count(),
        references
            .iter()
            .filter(|r| matches!(r, Reference::Clip { .. }))
            .count(),
        references
            .iter()
            .filter(|r| matches!(r, Reference::Audio(_)))
            .count(),
    );
    if pictures > MAX_PICTURES {
        return Err(Error::spec(format!(
            "对照素材超限：图 {pictures} 张 > 上限 {MAX_PICTURES}"
        )));
    }
    if videos > MAX_VIDEOS {
        return Err(Error::spec(format!(
            "对照素材超限：视频 {videos} 段 > 上限 {MAX_VIDEOS}"
        )));
    }
    if audios > MAX_AUDIOS {
        return Err(Error::spec(format!(
            "对照素材超限：独立音频 {audios} 条 > 上限 {MAX_AUDIOS}"
        )));
    }
    Ok(references)
}

// ===========================================================================
// 缓存钩子
// ===========================================================================

/// 缓存槽位。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheSlot {
    /// 提示词 BPE + 视觉 patch + 时间戳。
    Prompt,
    /// Qwen 未归一化 context 与标签。
    Context,
    /// 每条件 refiner 输出。
    Refiner,
    /// 条件 VAE latent 与静态投影。
    Latent,
}

/// 缓存键：槽位 + 内容指纹
/// 完整键结构：源内容、裁剪、顺序、tokenizer 版本等）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub slot: CacheSlot,
    pub fingerprint: u64,
}

/// 缓存钩子。
///
/// 执行器在阶段入口查询（命中 → 复用缓存产物、跳过重算），阶段成功后
/// 写回；条件/代次变化时失效相关槽位。
///
/// 值约定：f32 小端字节串（context / refiner / latent）；Prompt 槽位为
/// [`PreparedPromptBytes`]（ids/tags/positions/视觉特征序列化）。
///
/// 用缓存与媒体 `src/cache` 的具体实现替换（本模块不依赖其具体类型）。
pub trait CacheHooks {
    /// 命中查询：命中返回缓存值，未命中返回 None。
    fn lookup(&mut self, key: &CacheKey) -> Option<Vec<u8>>;
    /// 阶段成功后的写回。
    fn store(&mut self, key: &CacheKey, value: Vec<u8>);
    /// 失效：清除给定槽位（如 LoRA 代次切换清 Refiner、视觉条件变化清
    /// Prompt + Context、网格/权重版本变化清 Latent）。
    fn invalidate(&mut self, slots: &[CacheSlot]);
}

/// 默认实现：恒未命中（不存储、不失效），只记录查询计数。
#[derive(Clone, Copy, Default, Debug)]
pub struct MissHooks {
    pub lookups: usize,
    pub stores: usize,
    pub invalidations: usize,
}

impl CacheHooks for MissHooks {
    fn lookup(&mut self, _key: &CacheKey) -> Option<Vec<u8>> {
        self.lookups += 1;
        None
    }
    fn store(&mut self, _key: &CacheKey, _value: Vec<u8>) {
        self.stores += 1;
    }
    fn invalidate(&mut self, _slots: &[CacheSlot]) {
        self.invalidations += 1;
    }
}

/// FNV-1a 64 位指纹。
pub fn fnv1a(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &byte in data {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// f32 序列指纹（按小端字节流 FNV-1a，无分配；context/refiner 缓存键用）。
/// f32 内容指纹（FNV-1a；refiner 缓存键 / GPU 采样器 context 一致性用）。
pub(crate) fn f32_fingerprint(values: &[f32]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for value in values {
        for &byte in &value.to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    hash
}

/// f32 切片 → 小端字节串。
fn f32_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// 小端字节串 → f32 切片（长度须为 4 的倍数）。
fn f32_from_bytes(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(Error::spec(format!(
            "缓存值 {} 字节不是 4 字节（f32）整数倍",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

// ===========================================================================
// 采样器接口
// ===========================================================================

/// 一个参考条件的 latent 视图（每步重新注入干净值）。
///
/// 形状：视频 latent `[C, L, H, W]`、音频 latent `[Ca, 2, A]`，行主序 f32
/// （已归一化）。单位：latent 帧。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConditionView<'a> {
    pub video: Option<(&'a [f32], [usize; 4])>,
    pub audio: Option<(&'a [f32], [usize; 3])>,
}

/// 一次采样前向的输入视图（行主序 f32，无 batch 维）。
///
/// 形状：context `[L, text_dim]`；目标视频 `[C, F, H, W]`；目标音频
/// `[Ca, 2, S]`；条件 latent 见 [`ConditionView`]。
/// 所有权：非拥有视图；`refiner` 为 refiner 产物（text 细化态
/// `[L, hidden]`，执行器 Refiner 槽位或现算）。
#[derive(Clone, Copy, Debug)]
pub struct SampleState<'a> {
    pub context: &'a [f32],
    pub video: &'a [f32],
    pub video_shape: [usize; 4],
    pub audio: &'a [f32],
    pub audio_shape: [usize; 3],
    /// 参考条件（顺序与 ConditionalLayout 的参考列表一致）。
    pub conditions: &'a [ConditionView<'a>],
    /// refiner 产物（None = 由实现现算）。
    pub refiner: Option<&'a [f32]>,
}

/// 采样执行器接口。
///
/// 默认实现为 [`HostReferenceSampler`]；`sm70` 构建由
/// `engine::Engine` 提供四卡实现。
pub trait Sampler {
    /// 批量请求切换前更新目标形状（视频 `[C,T,H,W]`、音频 `[C,2,S]`）。
    /// 模型权重与设备会话保留；动态形状后端按需覆盖。
    fn configure_request_shapes(
        &mut self,
        _video_shape: [usize; 4],
        _audio_shape: [usize; 3],
    ) -> Result<()> {
        Ok(())
    }
    /// 在 refiner 建立前绑定首窗时间维（视频帧、每声道音频 latent 数）。动态形状后端无需操作。
    fn set_window_shape(&mut self, _video_t: usize, _audio_t: usize) {}
    /// 在 refiner 前登记条件。借用请求内 [C,T,H,W] / [C,2,S] 与逐词标签，后端自行持有打包副本。
    fn prepare_conditions(
        &mut self,
        _views: &[ConditionView<'_>],
        _keys: &[KeyframeShape],
        _refs: &[ReferenceShape],
        _tags: &[Tag],
        _seed: u64,
    ) -> Result<()> {
        Ok(())
    }

    /// 一次采样步（sigma = 当前步视频分支 σ，未 shift 的模型输入）：
    /// 返回目标段速度（视频 `[C, F, H, W]`、音频 `[Ca, 2, S]`，已取负）。
    fn step(&mut self, sigma: f32, state: &SampleState<'_>) -> Result<(Vec<f32>, Vec<f32>)>;

    /// refiner 产物：给定 context 的 text 细化态 `[L, hidden]`
    fn refiner_artifact(&mut self, context: &[f32]) -> Result<Vec<f32>>;

    /// 一条请求采样成功结束：让可复用后端把当前请求标记为完成、释放
    /// 每请求设备资源（保留已装载权重与常驻会话），供下一请求切换。
    fn finish_request(&mut self) -> Result<()> {
        Ok(())
    }

    /// 采样阶段退出时释放设备会话（包括错误返回）；输出 latent 已归执行器所有。
    fn release_session(&mut self) {}

    /// 绑定的底模规格（预算与形状对账用）。
    fn spec(&self) -> ModelSpec;

    /// 两条 shift（视频/音频分支指数流常数）。
    fn shifts(&self) -> (f32, f32);
}

/// 主机参考采样器：f32 稠密前向（测试/离线参考，非生产回退）。
///
/// - 无条件（T2VA）：走 `dit::model::Dit::forward`（复用的成熟路径）；
/// - 带条件：统一条件前向 [`forward_with_conditions`]（`dit::block` /
///   `dit::refiner` / `dit::patch` 原语 + `ConditionalLayout`；条件每步
///   重新注入干净 latent；速度只对应目标段）——无条件时与
///   `Dit::forward` 逐位一致。
///
/// 形状/单位：同 [`SampleState`]。所有权：构造时移入规格与权重（克隆一份
/// 给 `Dit`）。错误条件：输入形状与规格不符（Shape）；缺权重（MissingKey）。
pub struct HostReferenceSampler {
    spec: ModelSpec,
    weights: Weights,
    dit: Dit,
    shift_video: f32,
    shift_audio: f32,
    /// refiner 缓存（context 指纹 → text 细化态）。
    cached_refiner: Option<(u64, Vec<f32>)>,
}

impl HostReferenceSampler {
    /// 构造（规格须通过 sample 前置检查；权重须完整）。
    ///
    /// 默认 shift 取 `sampler::turbo::DEFAULT_SHIFT_VIDEO/AUDIO`（12/3，
    /// 均匀网格对照基线，非蒸馏宣称；可用 `with_shifts` 覆盖）。
    pub fn new(spec: ModelSpec, tensors: HashMap<String, Vec<f32>>) -> Result<Self> {
        let weights = Weights::new(spec.clone(), tensors.clone())?;
        let dit = Dit::new(spec.clone(), tensors)?;
        Ok(Self {
            spec,
            weights,
            dit,
            shift_video: crate::sampler::turbo::DEFAULT_SHIFT_VIDEO,
            shift_audio: crate::sampler::turbo::DEFAULT_SHIFT_AUDIO,
            cached_refiner: None,
        })
    }

    /// 覆盖两条 shift（有限正数）。
    pub fn with_shifts(mut self, shift_video: f32, shift_audio: f32) -> Result<Self> {
        for (name, value) in [("shift_video", shift_video), ("shift_audio", shift_audio)] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::spec(format!("{name} 必须为有限正数，实际 {value}")));
            }
        }
        self.shift_video = shift_video;
        self.shift_audio = shift_audio;
        Ok(self)
    }

    /// 统一条件前向。
    ///
    /// 顺序：布局（`ConditionalLayout`）→ 条件时间步（钳位）→ 时间嵌入 →
    /// 旋转角 → 调制行 → 文本细化（refiner）→ 逐段投影组装 hidden →
    /// 逐层主干 → 终层投影（目标段）→ 解包 → 取负。
    pub fn forward_with_conditions(
        &self,
        sigma: f32,
        state: &SampleState<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let spec = &self.spec;
        let weights = &self.weights;
        let [c, f, h, w] = state.video_shape;
        let [audio_c, sides, s] = state.audio_shape;
        check_latent_shape("video", state.video, &[c, f, h, w])?;
        check_latent_shape("audio", state.audio, &[audio_c, sides, s])?;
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
        if spec.text_dim == 0 || state.context.len() % spec.text_dim != 0 {
            return Err(Error::shape(format!(
                "context 元素数 {} 不是 text_dim {} 的倍数",
                state.context.len(),
                spec.text_dim
            )));
        }
        let text_tokens = state.context.len() / spec.text_dim;

        let mut references: Vec<ReferenceShape> = Vec::new();
        // 条件 → 布局形状（顺序即注入顺序；管线不产生关键帧段）。
        for condition in state.conditions {
            let (video, audio) = (condition.video, condition.audio);
            let shape = match (video, audio) {
                (Some((_, [_, frames, h, w])), Some((_, [_, _, a]))) => ReferenceShape::Video {
                    latent_frames: frames,
                    latent_height: h,
                    latent_width: w,
                    audio_frames: a,
                },
                (Some((_, [_, frames, h, w])), None) => {
                    if frames != 1 {
                        ReferenceShape::Video {
                            latent_frames: frames,
                            latent_height: h,
                            latent_width: w,
                            audio_frames: 0,
                        }
                    } else {
                        ReferenceShape::Picture {
                            latent_height: h,
                            latent_width: w,
                        }
                    }
                }
                (None, Some((_, [_, _, a]))) => ReferenceShape::Audio { audio_frames: a },
                (None, None) => {
                    return Err(Error::shape("参考条件缺少视频与音频 latent"));
                }
            };
            references.push(shape);
        }
        let layout = ConditionalLayout::build(text_tokens, f, h, w, s, &[], &references)?;

        let timesteps = ConditionalStepTimesteps::build(sigma, self.shift_video, self.shift_audio);
        let time_embedding = timesteps.time_embedding(
            weights.get("adaln_t_table")?,
            spec.adaln_grid,
            spec.adaln_rank,
        );
        let angles = layout.rope_angles(weights.get("rope.inv_freq")?);
        let rows = layout.modulation_rows(&timesteps);

        // 文本细化（refiner 产物优先，缺省现算）。
        let hidden = spec.hidden;
        let text_states = match state.refiner {
            Some(cached) if cached.len() == text_tokens * hidden => {
                if cached.iter().any(|value| !value.is_finite()) {
                    return Err(Error::tensor("refiner 缓存", "含非有限值"));
                }
                cached.to_vec()
            }
            _ => refine_text(weights, spec, state.context)?,
        };

        // 逐段组装 hidden（顺序 = layout.segments；参考条件段行由段号 n
        // 定位到 conditions 中第 n 个参考条件，与布局构造同源）。
        let mut sequence = Vec::with_capacity(layout.len() * hidden);
        for segment in &layout.segments {
            let segment_rows: Vec<f32> = match segment.kind {
                ConditionSegmentKind::Text => text_states.clone(),
                ConditionSegmentKind::ReferenceVideo(n) => {
                    let (latent, shape) = condition_video(state, n)?;
                    project_video(latent, shape[1], shape[2], shape[3], c, weights, spec)?
                }
                ConditionSegmentKind::KeyframeVideo(_) | ConditionSegmentKind::KeyframeAudio(_) => {
                    return Err(Error::shape("布局含关键帧段，但管线只产生参考条件"));
                }
                ConditionSegmentKind::ReferenceAudio(n) => {
                    let (latent, shape) = condition_audio(state, n)?;
                    project_audio(latent, shape[2], audio_c, weights, spec)?
                }
                ConditionSegmentKind::Audio => {
                    project_audio(state.audio, s, audio_c, weights, spec)?
                }
                ConditionSegmentKind::Video => {
                    project_video(state.video, f, h, w, c, weights, spec)?
                }
            };
            if segment_rows.len() != segment.len() * hidden {
                return Err(Error::shape(format!(
                    "段 {:?} 行数 {} 与布局 {} 不符",
                    segment.kind,
                    segment_rows.len() / hidden,
                    segment.len()
                )));
            }
            sequence.extend_from_slice(&segment_rows);
        }
        if sequence.len() != layout.len() * hidden {
            return Err(Error::shape(format!(
                "hidden 元素数 {} 与布局 {} 行 × hidden {} 不符",
                sequence.len(),
                layout.len(),
                hidden
            )));
        }

        // 主干：逐层计算（终层投影用主干输出，与 Dit::forward 同式）。
        let mut hidden_states = sequence;
        for layer in 0..spec.layers {
            hidden_states = block_forward(
                weights,
                spec,
                layer,
                &hidden_states,
                &rows,
                &angles,
                &time_embedding,
            )?;
        }

        // 终层：只投影目标段（与 dit::head::project_velocity 同式，
        // 条件布局段版本）。
        let modulation = linear(
            &time_embedding,
            weights.get("final_layer.adaln_proj.linear.weight")?,
            Some(weights.get("final_layer.adaln_proj.linear.bias")?),
            spec.adaln_rank,
            2 * hidden,
        );
        let project_target = |kind: ConditionSegmentKind,
                              output: &str,
                              outputs: usize,
                              rows: &[f32]|
         -> Result<Vec<f32>> {
            let segment = layout.segment(kind);
            if rows.len() != layout.len() * hidden {
                return Err(Error::shape(format!("目标段 {output} 输入行数与布局不符")));
            }
            let mut normed = rows[segment.start * hidden..segment.end * hidden].to_vec();
            rms_norm(&mut normed, hidden, weights.get("final_layer.norm.weight")?);
            let row = timesteps.index_of(kind);
            let shift = vector(&modulation, row, 2, 0, hidden);
            let scale = vector(&modulation, row, 2, 1, hidden);
            for line in normed.chunks_exact_mut(hidden) {
                for (index, value) in line.iter_mut().enumerate() {
                    *value = *value * (1.0 + scale[index]) + shift[index];
                }
            }
            Ok(linear(
                &normed,
                weights.get(&format!("final_layer.{output}.weight"))?,
                Some(weights.get(&format!("final_layer.{output}.bias"))?),
                hidden,
                outputs,
            ))
        };
        let video_rows = project_target(
            ConditionSegmentKind::Video,
            "video_out",
            spec.video_patch_features() * spec.video_out_heads,
            &hidden_states,
        )?;
        let video = unpack_video(&video_rows, c, f, h, w)
            .into_iter()
            .map(|value| -value)
            .collect();
        let audio_rows = project_target(
            ConditionSegmentKind::Audio,
            "audio_out",
            spec.audio_channels,
            &hidden_states,
        )?;
        let audio = unpack_audio(&audio_rows, audio_c, sides, s)
            .into_iter()
            .map(|value| -value)
            .collect();
        Ok((video, audio))
    }
}

/// 段号 → 状态条件（`ReferenceVideo(n)` / `ReferenceAudio(n)` ↔ 第 n 个
/// 参考条件；独立音频参考没有视频 latent，但占用参考序号。布局构造同源）。
fn condition_video<'a>(state: &SampleState<'a>, n: usize) -> Result<(&'a [f32], [usize; 4])> {
    let condition = state
        .conditions
        .get(n)
        .ok_or_else(|| Error::shape(format!("参考条件 {n} 超出条件数量")))?;
    condition
        .video
        .ok_or_else(|| Error::shape(format!("参考条件 {n} 缺少视频 latent")))
}

/// 条件音频段 → latent（`ReferenceAudio(n)`）。
fn condition_audio<'a>(state: &SampleState<'a>, n: usize) -> Result<(&'a [f32], [usize; 3])> {
    let condition = state
        .conditions
        .get(n)
        .ok_or_else(|| Error::shape(format!("参考条件 {n} 超出条件数量")))?;
    condition
        .audio
        .ok_or_else(|| Error::shape(format!("参考条件 {n} 缺少音频 latent")))
}

fn project_video(
    latent: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
    weights: &Weights,
    spec: &ModelSpec,
) -> Result<Vec<f32>> {
    check_latent_shape("video latent", latent, &[channels, frames, height, width])?;
    let packed = pack_video(latent, channels, frames, height, width);
    Ok(linear(
        &packed,
        weights.get("video_patch_proj.weight")?,
        Some(weights.get("video_patch_proj.bias")?),
        spec.video_patch_features(),
        spec.hidden,
    ))
}

fn project_audio(
    latent: &[f32],
    frames: usize,
    channels: usize,
    weights: &Weights,
    spec: &ModelSpec,
) -> Result<Vec<f32>> {
    check_latent_shape("audio latent", latent, &[channels, 2, frames])?;
    let packed = pack_audio(latent, channels, 2, frames);
    Ok(linear(
        &packed,
        weights.get("audio_patch_proj.weight")?,
        Some(weights.get("audio_patch_proj.bias")?),
        spec.audio_channels,
        spec.hidden,
    ))
}

pub(super) fn check_latent_shape(name: &str, data: &[f32], shape: &[usize]) -> Result<()> {
    let count = shape
        .iter()
        .try_fold(1usize, |total, &dimension| total.checked_mul(dimension))
        .ok_or_else(|| Error::shape(format!("{name} 形状 {shape:?} 元素数溢出")))?;
    if data.len() != count {
        return Err(Error::shape(format!(
            "{name} 元素数 {} 与形状 {shape:?}（{count} 元素）不符",
            data.len()
        )));
    }
    Ok(())
}

impl Sampler for HostReferenceSampler {
    fn step(&mut self, sigma: f32, state: &SampleState<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        if state.conditions.is_empty() {
            return self
                .dit
                .forward(
                    state.context,
                    state.video,
                    state.video_shape,
                    state.audio,
                    state.audio_shape,
                    sigma,
                    self.shift_video,
                    self.shift_audio,
                )
                .map(|trace| (trace.video, trace.audio));
        }
        self.forward_with_conditions(sigma, state)
    }

    fn refiner_artifact(&mut self, context: &[f32]) -> Result<Vec<f32>> {
        let fingerprint = f32_fingerprint(context);
        if let Some((cached_fingerprint, cached)) = &self.cached_refiner {
            if *cached_fingerprint == fingerprint {
                return Ok(cached.clone());
            }
        }
        let artifact = refine_text(&self.weights, &self.spec, context)?;
        self.cached_refiner = Some((fingerprint, artifact.clone()));
        Ok(artifact)
    }

    fn spec(&self) -> ModelSpec {
        self.spec.clone()
    }

    fn shifts(&self) -> (f32, f32) {
        (self.shift_video, self.shift_audio)
    }
}

// ===========================================================================
// VAE 后端抽象
// ===========================================================================

/// 视频解码的一个输出片。
///
/// 形状/布局：`planes` 为通道优先 `[3, frames, H, W]`，f32 [0, 1]
///（与 `VideoFrames` 平面序一致）。单位：像素帧 / 像素值。
/// 所有权：解码器移交数据（回调消费）。
#[derive(Clone, Debug)]
pub struct DecodedVideoChunk {
    /// 本片首输出像素帧（全局帧序）。
    pub first_frame: usize,
    /// 本片输出像素帧数。
    pub frames: usize,
    /// `[3, frames, H, W]` f32 [0, 1]。
    pub planes: Vec<f32>,
}

/// 视频 VAE 解码后端。
///
/// 错误条件：形状不符；设备错误（sm70，带内核名）；回调错误
///（停止提交后续片，在途工作由后端同步后回收）。
///
/// 不要求 `Send`：GPU 后端持有线程绑定的设备会话（裸指针），执行器
/// 在单一 driver 线程上驱动，后端不跨线程迁移。
pub trait VideoDecoding {
    /// 逐时间片解码：回调按时间序收到各片（首帧连续、无空洞）。
    /// 返回：实际输出像素帧总数。
    fn decode_each_chunk(
        &mut self,
        latent: &[f32],
        shape: [usize; 4],
        on_chunk: &mut dyn FnMut(DecodedVideoChunk) -> Result<()>,
    ) -> Result<usize>;
}

/// 音频 VAE 解码后端。
pub trait AudioDecoding {
    /// 解码：latent [C, 2, F] f32（已归一化）→ [2, F·R] f32 [−1, 1]。
    fn decode(&mut self, latent: &[f32], shape: [usize; 3]) -> Result<AudioWaveform>;

    /// 分段解码：默认退化为完整解码；GPU 后端可按段长限制工作区。
    fn decode_segmented(
        &mut self,
        latent: &[f32],
        shape: [usize; 3],
        _segment_frames: usize,
    ) -> Result<AudioWaveform> {
        self.decode(latent, shape)
    }
}

/// 视频 VAE 编码后端（主机参考或 sm70 GPU）。
pub trait VideoEncoding {
    /// 静图 [H, W, 3] f32 [0, 1] → [C, 1, H/16, W/16] 已归一化 latent。
    fn encode_picture(&mut self, picture: &[f32], height: usize, width: usize) -> Result<Vec<f32>>;
    /// 剪辑 [F, H, W, 3] f32 [0, 1] → [C, L, H/16, W/16] 已归一化 latent。
    fn encode_clip(
        &mut self,
        pixels: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        mode: &EncodeMode,
    ) -> Result<Vec<f32>>;
}

/// 音频 VAE 编码后端（主机参考或 sm70 GPU）。
pub trait AudioEncoding {
    /// 波形 [2, samples] f32 [−1, 1] → [C, 2, F] 已归一化 latent。
    fn encode(&mut self, waveform: &[f32], samples: usize) -> Result<Vec<f32>>;
}

// ===========================================================================
// 阶段错误与报告
// ===========================================================================

/// 阶段失败（带阶段名与本次申请量；资源与临时文件已由执行器清理）。
#[derive(Clone, Debug, PartialEq)]
pub struct StageError {
    pub stage: Stage,
    pub source: Error,
    /// 本阶段前置检查登记的申请量（字节；预算不足时即 BlockBudget 报告值）。
    pub requested_bytes: usize,
}

impl std::fmt::Display for StageError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "阶段 {:?} 失败（本次申请 {} 字节）：{}",
            self.stage, self.requested_bytes, self.source
        )
    }
}

impl std::error::Error for StageError {}

/// 生成报告（复现报告的一部分；成品与 latent 输出路径在内）。
#[derive(Clone, Debug, PartialEq)]
pub struct GenerateReport {
    pub mode: Mode,
    pub family: Family,
    pub stages: Vec<Stage>,
    pub grid: Grid,
    /// 用户请求帧数。
    pub frames_requested: usize,
    /// 实际输出帧数（解码后按目标时长裁剪/补齐）。
    pub frames_actual: usize,
    /// 实际时长（秒）= frames_actual / 24。
    pub duration_secs: f64,
    /// 最终 PCM 每声道样本数。
    pub audio_samples: usize,
    /// 打包 token 总数（Sample 布局）。
    pub token_total: usize,
    /// 预算选择结果（BlockBudget）。
    pub chunk_choices: ChunkChoices,
    /// 视频分支 sigma 轨迹（steps + 1，终点 0）。
    pub sigma_video: Vec<f32>,
    /// 每步非有限值计数（video + audio；分窗时为该步各窗之和）。
    pub non_finite_per_step: Vec<usize>,
    /// 分窗逐窗阶段汇总。
    pub window_summaries: Vec<WindowSummary>,
    /// 连续性与声画同步报告。
    pub continuity: Option<ContinuityAndSyncReport>,
    pub output: PathBuf,
    pub latent_output: Option<PathBuf>,
    pub wav_output: Option<PathBuf>,
    /// 解码帧数与目标帧数的差（负 = 补齐帧数）。
    pub frames_padded: isize,
    /// PCM 样本数与目标的差（负 = 补齐样本数）。
    pub samples_padded: isize,
}

/// 分窗执行的逐窗阶段汇总。
#[derive(Clone, Debug, PartialEq)]
pub struct WindowSummary {
    /// 窗序号（与 `WindowPlan::windows` 时间序一致）。
    pub window: usize,
    /// 窗 latent 帧数（$5k+2$）。
    pub latent_frames: usize,
    /// 窗像素帧数（$17k+5$）。
    pub frames: usize,
    /// 窗音频样本区间长度（由帧区间经 `Grid::audio_boundary` 导出）。
    pub audio_samples: usize,
    /// 窗打包 token 总数（该窗 Sample 布局：文本 + 条件 + 目标段）。
    pub token_total: usize,
    /// 采样步数（与请求 steps 相同）。
    pub steps: usize,
    /// 该窗每步非有限值计数（video + audio）。
    pub non_finite_per_step: Vec<usize>,
}

// ===========================================================================
// 执行器
// ===========================================================================

/// 条件 latent 产物（Encode 阶段交接给 Sample）。
#[derive(Clone, Debug)]
struct ConditionArtifact {
    video: Option<(Vec<f32>, [usize; 4])>,
    audio: Option<(Vec<f32>, [usize; 3])>,
}

/// 视觉条件计划（Prompt 前置检查产出：画布 + 帧数）。
#[derive(Clone, Debug)]
pub struct VisualConditionPlan {
    /// 素材路径（相对请求文件目录已解析）。
    pub path: PathBuf,
    /// 目标画布（宽, 高，像素）。
    pub canvas: (usize, usize),
    /// 解码帧数（静图 = 1）。
    pub frames: usize,
}

/// 音频条件计划。
#[derive(Clone, Debug)]
pub struct AudioConditionPlan {
    /// 素材路径（相对请求文件目录已解析）。
    pub path: PathBuf,
    /// 每声道样本数（0 = 不限，按素材全长）。
    pub max_samples: usize,
    /// 挂接的条件产物槽位：Some(视觉产物下标) = 配对音轨（挂到该剪辑
    /// 产物上）；None = 独立音频（按 audio_plans 顺序追加为独立产物）。
    pub slot: Option<usize>,
}

/// 条件计划（probe 素材 → 画布/帧数/样本数）。
///
/// 顺序（即条件产物顺序，与 DiT 布局条件序一致）：参考素材（数组序，
/// 图与剪辑交错）；音轨随所属剪辑计划，独立音频按数组序追加。素材
/// 诊断：图片/剪辑须有视频流，音轨/独立音频须有音频流（错误带路径）。
///
/// 形状/单位：`canvas` 像素、`frames` 24 fps 帧、`max_samples` 32 kHz
/// 每声道样本。错误条件：工具缺失（Io）；素材无可用流（Spec，带路径）；
/// 参考视频不足 5 帧（Shape）。
pub fn plan_prompt_conditions(
    request: &GenerateRequest,
    tool: &FfmpegTool,
) -> Result<(Vec<VisualConditionPlan>, Vec<AudioConditionPlan>)> {
    let grid = &request.grid;
    let mut visual_plans: Vec<VisualConditionPlan> = Vec::new();
    let mut audio_plans: Vec<AudioConditionPlan> = Vec::new();
    for reference in &request.references {
        match reference {
            Reference::Picture(path) => {
                let path = request.resolve(path);
                let probe = demux::probe_media(tool, &path)?;
                if !probe.is_video || probe.width == 0 || probe.height == 0 {
                    return Err(
                        Error::spec(format!("参考图素材无视频画布: {}", path.display()))
                            .with_path(path.display().to_string()),
                    );
                }
                // 参考图按目标面积/短边上限等比缩小，32 对齐，禁止放大。
                let canvas = inputs::reference_image_size(
                    probe.width,
                    probe.height,
                    request.width,
                    request.height,
                )?;
                visual_plans.push(VisualConditionPlan {
                    path,
                    canvas,
                    frames: 1,
                });
            }
            Reference::Clip { video, soundtrack } => {
                let video_path = request.resolve(video);
                let probe = demux::probe_media(tool, &video_path)?;
                if !probe.is_video || probe.width == 0 || probe.height == 0 {
                    return Err(Error::spec(format!(
                        "参考视频素材无视频画布: {}",
                        video_path.display()
                    ))
                    .with_path(video_path.display().to_string()));
                }
                // 参考视频画布走 adapt_canvas（面积上限 768×1344，禁止放大）。
                let canvas = inputs::reference_video_size(probe.width, probe.height)?;
                // 参考视频：先限制目标长度再向下对齐 17k+5（少于 5 帧报错）。
                let frames = demux::reference_frames(grid, probe.duration_secs)?;
                visual_plans.push(VisualConditionPlan {
                    path: video_path,
                    canvas,
                    frames,
                });
                if let Some(soundtrack) = soundtrack {
                    let soundtrack_path = request.resolve(soundtrack);
                    let probe = demux::probe_media(tool, &soundtrack_path)?;
                    if !probe.is_audio {
                        return Err(Error::spec(format!(
                            "音轨素材无音频流: {}",
                            soundtrack_path.display()
                        ))
                        .with_path(soundtrack_path.display().to_string()));
                    }
                    // 音轨挂到刚登记的剪辑产物（下标 = 视觉产物数 − 1）。
                    audio_plans.push(AudioConditionPlan {
                        path: soundtrack_path,
                        max_samples: 0,
                        slot: Some(visual_plans.len() - 1),
                    });
                }
            }
            Reference::Audio(path) => {
                let path = request.resolve(path);
                let probe = demux::probe_media(tool, &path)?;
                if !probe.is_audio {
                    return Err(
                        Error::spec(format!("独立音频素材无音频流: {}", path.display()))
                            .with_path(path.display().to_string()),
                    );
                }
                audio_plans.push(AudioConditionPlan {
                    path,
                    max_samples: 0,
                    slot: None,
                });
            }
        }
    }
    Ok((visual_plans, audio_plans))
}

/// 解复用视频素材（跑 ffmpeg → 读文件 → 校验字节数 → 转 f32 帧）。
///
/// 不含解码缓存与临时文件登记：读出的 raw 临时文件由调用方删除。
/// 返回 `frames` 帧的像素（f32 [0, 1]，行主序 W×H×3），帧数 = 计划帧数
/// （静图 1 帧；剪辑 = 17k+5 对齐帧数）。
///
/// 错误条件：工具缺失/非零退出（Io，带路径）；解复用输出读取失败（Io）；
/// 字节数 ≠ 帧数 × 单帧字节（Shape，带素材路径）。
pub fn demux_video_frames(
    tool: &FfmpegTool,
    plan: &VisualConditionPlan,
    out: &Path,
) -> Result<Vec<Vec<f32>>> {
    let frames = plan.frames;
    let demux_plan = VideoDemux {
        input: plan.path.clone(),
        out: out.to_path_buf(),
        width: plan.canvas.0,
        height: plan.canvas.1,
        max_frames: frames,
        still: frames == 1,
    };
    tool.run_ffmpeg(&demux_plan.args())?;
    let bytes = std::fs::read(out).map_err(|error| {
        Error::io(format!("读取解复用输出失败: {error}")).with_path(out.display().to_string())
    })?;
    let frame_bytes = plan.canvas.0 * plan.canvas.1 * 3;
    if bytes.len() != frames * frame_bytes {
        return Err(Error::shape(format!(
            "解复用得到 {} 字节 ≠ {} 帧 × {} 字节（{}）",
            bytes.len(),
            frames,
            frame_bytes,
            plan.path.display()
        )));
    }
    Ok(bytes
        .chunks_exact(frame_bytes)
        .map(|chunk| chunk.iter().map(|byte| *byte as f32 / 255.0).collect())
        .collect())
}

/// 执行器配置。
///
/// 形状/单位：字节（预算）、chunk（队列容量）、样本（音频解码率）。
/// 所有权：移入执行器。错误条件：见 `Executor::new`。
pub struct ExecutorConfig {
    /// 模型相对路径基准。
    pub catalog_root: PathBuf,
    /// Turbo 登记表（catalog/v100.json）；请求带 turbo 时必读。
    pub lora_catalog: PathBuf,
    /// FFmpeg 工具链（路径可配）。
    pub tool: FfmpegTool,
    /// 提示词链路主机参考。`None` = 保存的提示词路径（`generate
    /// --saved-prompt`）：Prompt 阶段整体省略，context/tags 由
    /// [`Executor::inject_saved_prompt`] 注入。
    pub prompt_host: Option<PromptHost>,
    /// 视频 VAE 编码器（条件 latent）。
    pub video_encoder: Option<VideoEncoder>,
    /// 音频 VAE 编码器（条件 latent）。
    pub audio_encoder: Option<AudioEncoder>,
    /// 视频 VAE 解码器（目标 latent → 帧）。
    pub video_decoder: VideoDecoder,
    /// 音频 VAE 解码器（目标 latent → PCM）。
    pub audio_decoder: Option<AudioDecoder>,
    /// 音频解码器每 latent 帧样本数（生产 = 800，即 32 kHz；
    /// 主机参考按所用解码器配置）。
    pub audio_samples_per_latent: usize,
    /// 采样器（默认 [`HostReferenceSampler`]）。
    pub sampler: Box<dyn Sampler>,
    /// 缓存钩子（默认 [`MissHooks`]，恒未命中）。
    pub hooks: Box<dyn CacheHooks>,
    /// 单 rank 显存预算（`BlockBudget::choose` 的用户预算）。
    pub user_budget_bytes: usize,
    /// 每卡常驻预算。
    pub resident: Budget,
    /// 是否校验 catalog_root 下模型文件存在
    /// 默认 false；sm70 路径应为 true）。
    pub check_model_files: bool,
    /// 可选：采样后 latent 输出（`io::write_output`）。
    pub save_latent: Option<PathBuf>,
    /// 可选：WAV 输出。
    pub save_wav: bool,
    /// 封装队列容量（视频帧 / PCM 段）。
    pub mux_video_capacity: usize,
    pub mux_pcm_capacity: usize,
}

impl std::fmt::Debug for ExecutorConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExecutorConfig")
            .field("catalog_root", &self.catalog_root)
            .field("lora_catalog", &self.lora_catalog)
            .field("tool", &self.tool)
            .field("prompt_host", &self.prompt_host)
            .field("user_budget_bytes", &self.user_budget_bytes)
            .field("resident", &self.resident)
            .field("check_model_files", &self.check_model_files)
            .field("save_latent", &self.save_latent)
            .field("save_wav", &self.save_wav)
            .field("mux_video_capacity", &self.mux_video_capacity)
            .field("mux_pcm_capacity", &self.mux_pcm_capacity)
            .field("sampler", &"Box<dyn Sampler>（主机参考或 sm70 引擎）")
            .field("hooks", &"Box<dyn CacheHooks>（默认 MissHooks）")
            .finish()
    }
}

/// 生成执行器（状态机）。
///
/// 阶段序列 = `offload::schedule(has_visual, has_audio)`；每阶段
/// 前置检查 → 执行 → 交接（按 `StageOffloadPlan` 保留清单）→ 后检查。
///
/// 所有权：独占配置；运行后资源计数归零、临时文件清空。
/// 错误条件：见 `Executor::new` / `run`。
pub struct Executor {
    request: GenerateRequest,
    config: ExecutorConfig,
    stages: Vec<Stage>,
    stage_plan: StageOffloadPlan,
    cancel: AtomicBool,
    resources: Resources,
    // GPU 后端覆盖。Some 时对应阶段走 GPU 后端
    // 否则走 config 中的主机参考（默认构建只有主机参考，这里恒为 None）。
    // 所有权：独占后端会话/权重；运行结束或失败时随执行器释放。
    // 生产 T2VA：只存逻辑设备号与音频分段长度，设备权重不跨阶段驻留。
    #[cfg(feature = "sm70")]
    staged_vae: Option<(i32, usize)>,
    gpu_video_decoder: Option<Box<dyn VideoDecoding>>,
    gpu_audio_decoder: Option<Box<dyn AudioDecoding>>,
    gpu_video_encoder: Option<Box<dyn VideoEncoding>>,
    gpu_audio_encoder: Option<Box<dyn AudioEncoding>>,
    /// 异步封装流水
    /// 否则走同步 [`Muxer`]）。默认 None（主机参考/默认构建）。
    async_mux: Option<AsyncMuxPipeline>,
    silent: Option<bool>,
    silent_raw: Option<PathBuf>,
    // Prompt 交接产物
    visual_plans: Vec<VisualConditionPlan>,
    audio_plans: Vec<AudioConditionPlan>,
    // 解码缓存（Prompt 解复用一次，Encode 复用）
    decoded_pixels: HashMap<String, Vec<Vec<f32>>>,
    decoded_waveforms: HashMap<String, (Vec<f32>, usize)>,
    context: Option<Vec<f32>>,
    tags: Option<Vec<Tag>>,
    token_count: usize,
    // Encode 交接产物
    condition_artifacts: Vec<ConditionArtifact>,
    // Sample 交接产物
    target_video: Option<(Vec<f32>, [usize; 4])>,
    target_audio: Option<(Vec<f32>, [usize; 3])>,
    token_total: usize,
    chunk_choices: ChunkChoices,
    sigma_video: Vec<f32>,
    non_finite_per_step: Vec<usize>,
    // 分窗
    windowing: Option<WindowPlan>,
    boundaries: Vec<Boundary>,
    window_summaries: Vec<WindowSummary>,
    continuity: Option<ContinuityAndSyncReport>,
    // Decode 交接产物
    muxer: Muxer,
    frames_actual: usize,
    audio_samples: usize,
    frames_padded: isize,
    samples_padded: isize,
    latent_output: Option<PathBuf>,
    wav_output: Option<PathBuf>,
    run_index: usize,
    /// 批量模式：采样成功后不释放 sampler 会话，下一条请求复用已装载权重。
    reuse_sampler: bool,
}

/// 资源账目（本次请求；失败时全部释放 + 清理临时文件）。
#[derive(Default, Debug)]
struct Resources {
    allocations: Vec<(String, usize)>,
    temp_files: Vec<PathBuf>,
}

impl Resources {
    fn allocate(&mut self, name: &str, bytes: usize) {
        self.allocations.push((name.to_owned(), bytes));
    }

    fn release_all(&mut self) {
        self.allocations.clear();
    }

    fn live_allocations(&self) -> usize {
        self.allocations.len()
    }

    fn live_bytes(&self) -> usize {
        self.allocations.iter().map(|(_, bytes)| *bytes).sum()
    }

    fn register_temp(&mut self, path: PathBuf) {
        self.temp_files.push(path);
    }

    /// 清理本次临时文件（不删已有文件：只删登记过的路径）。
    fn clear_temp_files(&mut self) {
        for path in &self.temp_files {
            if path.is_file() {
                let _ = std::fs::remove_file(path);
            }
        }
        self.temp_files.clear();
    }
}

impl Executor {
    /// 构造执行器。
    ///
    /// 校验：
    /// - 阶段序列非空（schedule 恒含 Prompt/Sample/...，不会为空）；
    /// - `StageOffloadPlan::build` 事件顺序；
    /// - 请求带 turbo 时读 catalog 并核对（家族/步数；catalog 缺失报
    ///   路径错误）；
    /// - 封装器画布 = 目标画布。
    ///
    /// 错误条件：catalog 不可读/未登记（Spec/Io，带路径）；画布为 0
    /// （Spec）。
    pub fn new(request: GenerateRequest, config: ExecutorConfig) -> Result<Self> {
        let mut stages = schedule(request.has_visual(), request.has_audio());
        // 保存的提示词路径（无提示词后端）：省略 Prompt 阶段，
        // context/tags 由 `inject_saved_prompt` 注入。
        if config.prompt_host.is_none() {
            stages.retain(|stage| *stage != Stage::Prompt);
        }
        let stage_plan = StageOffloadPlan::build(&stages)?;
        if request.turbo.is_some() {
            let catalog = Catalog::load(&config.lora_catalog)?;
            request.validate_turbo(&catalog)?;
        }
        let muxer = Muxer::new(
            config.tool.clone(),
            config.mux_video_capacity,
            config.mux_pcm_capacity,
            request.width,
            request.height,
        )?;
        Ok(Self {
            request,
            config,
            stages,
            stage_plan,
            cancel: AtomicBool::new(false),
            resources: Resources::default(),
            #[cfg(feature = "sm70")]
            staged_vae: None,
            gpu_video_decoder: None,
            gpu_audio_decoder: None,
            gpu_video_encoder: None,
            gpu_audio_encoder: None,
            async_mux: None,
            silent: None,
            silent_raw: None,
            visual_plans: Vec::new(),
            audio_plans: Vec::new(),
            decoded_pixels: HashMap::new(),
            decoded_waveforms: HashMap::new(),
            context: None,
            tags: None,
            token_count: 0,
            condition_artifacts: Vec::new(),
            target_video: None,
            target_audio: None,
            token_total: 0,
            chunk_choices: ChunkChoices {
                ffn_chunk: 0,
                attn_query_chunk: 0,
                tiles: 0,
            },
            sigma_video: Vec::new(),
            non_finite_per_step: Vec::new(),
            windowing: None,
            boundaries: Vec::new(),
            window_summaries: Vec::new(),
            continuity: None,
            muxer,
            frames_actual: 0,
            audio_samples: 0,
            frames_padded: 0,
            samples_padded: 0,
            latent_output: None,
            wav_output: None,
            run_index: 0,
            reuse_sampler: false,
        })
    }

    /// 阶段序列（T2VA 无 Encode 阶段；按素材决定）。
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// 阶段卸载计划。
    pub fn stage_plan(&self) -> &StageOffloadPlan {
        &self.stage_plan
    }

    /// 目标网格。
    pub fn grid(&self) -> &Grid {
        &self.request.grid
    }

    /// 打包 token 总数（Sample 阶段布局；运行前为 0）。
    pub fn token_total(&self) -> usize {
        self.token_total
    }

    /// 缓存钩子查询计数（MissHooks 用；默认恒未命中）。
    pub fn hooks(&self) -> &dyn CacheHooks {
        self.config.hooks.as_ref()
    }

    /// 启用长视频分窗生成。
    ///
    /// 校验：规划的网格/latent 空间维须与本请求一致（不一致报 Spec）。
    /// 启用后 Sample 阶段按规划逐窗采样：每窗子 Grid + 完整条件集 +
    /// 全局噪声索引（`window::noise_window`）+ 现有 Sampler trait，最后按
    /// 线性斜坡权重融合成完整 latent（`window::assemble`），并产出逐窗
    /// 汇总（`GenerateReport::window_summaries`）与连续性/声画同步报告
    /// （`GenerateReport::continuity`）。目标可单窗容纳时与不分窗路径逐位
    /// 一致（测试验证）。
    ///
    /// 错误条件：规划网格或 latent 空间与请求不符（Spec，带双方值）。
    pub fn with_windowing(mut self, plan: WindowPlan) -> Result<Self> {
        self.install_window_plan(plan)?;
        Ok(self)
    }

    fn install_window_plan(&mut self, plan: WindowPlan) -> Result<()> {
        if plan.grid() != &self.request.grid {
            return Err(Error::spec(format!(
                "分窗规划网格与请求网格不一致（规划 {:?} / 请求 {:?}）",
                plan.grid(),
                self.request.grid
            )));
        }
        let (latent_h, latent_w) = plan.latent_spatial();
        let (request_h, request_w) = (self.request.height / 16, self.request.width / 16);
        if (latent_h, latent_w) != (request_h, request_w) {
            return Err(Error::spec(format!(
                "分窗规划 latent 空间 {latent_h}×{latent_w} 与请求画布 {request_h}×{request_w} 不一致"
            )));
        }
        let first = plan.sub_grid(0)?;
        self.config
            .sampler
            .set_window_shape(first.video_t, first.audio_t);
        self.windowing = Some(plan);
        Ok(())
    }

    /// 启用批量采样器的跨请求复用：每条成功后保留 sampler 会话（DiT
    /// 已装载权重），由 [`Executor::reset_for_request`] 切换到下一条。
    /// VAE 编解码器不跨请求常驻：每条按需上传、阶段结束/解码后释放。
    pub fn reuse_sampler_across_requests(&mut self) {
        self.reuse_sampler = true;
    }

    /// 切换到下一条保存的提示词请求，同时保留已装载的模型权重（四卡
    /// 权重常驻；GPU VAE 编解码器每条请求按需上传、用完释放）。仅在此前
    /// [`Executor::run`] 成功、无残留分配时允许。
    ///
    /// 模型路径/turbo 必须与构造执行器时一致；调用方负责整批预检。
    /// `window` 为可选的 `(max_latent_t, overlap)`，与单条 `--window` 同义。
    pub fn reset_for_request(
        &mut self,
        request: GenerateRequest,
        window: Option<(usize, usize)>,
    ) -> Result<()> {
        if self.resources.live_allocations() != 0 {
            return Err(Error::other(
                "Executor::reset_for_request 需要上一条请求完整结束且资源已释放",
            ));
        }
        // 上一条异步封装正常已在 Mux::finish 取走；异常情况下 Drop 会取消。
        drop(self.async_mux.take());

        let spec = self.config.sampler.spec();
        let video_shape = [
            spec.video_channels,
            request.grid.video_t,
            request.height / 16,
            request.width / 16,
        ];
        let audio_shape = [spec.audio_channels, 2, request.grid.audio_t];
        self.config
            .sampler
            .configure_request_shapes(video_shape, audio_shape)?;

        let window_plan = match window {
            Some((max_t, overlap)) => Some(WindowPlan::build(
                request.grid,
                request.height / 16,
                request.width / 16,
                max_t,
                overlap,
            )?),
            None => None,
        };
        let mut stages = schedule(request.has_visual(), request.has_audio());
        if self.config.prompt_host.is_none() {
            stages.retain(|stage| *stage != Stage::Prompt);
        }
        let stage_plan = StageOffloadPlan::build(&stages)?;
        let muxer = Muxer::new(
            self.config.tool.clone(),
            self.config.mux_video_capacity,
            self.config.mux_pcm_capacity,
            request.width,
            request.height,
        )?;

        self.request = request;
        self.stages = stages;
        self.stage_plan = stage_plan;
        self.cancel = AtomicBool::new(false);
        self.resources = Resources::default();
        self.silent = None;
        self.silent_raw = None;
        self.visual_plans.clear();
        self.audio_plans.clear();
        self.decoded_pixels.clear();
        self.decoded_waveforms.clear();
        self.context = None;
        self.tags = None;
        self.token_count = 0;
        self.condition_artifacts.clear();
        self.target_video = None;
        self.target_audio = None;
        self.token_total = 0;
        self.chunk_choices = ChunkChoices {
            ffn_chunk: 0,
            attn_query_chunk: 0,
            tiles: 0,
        };
        self.sigma_video.clear();
        self.non_finite_per_step.clear();
        self.windowing = None;
        self.boundaries.clear();
        self.window_summaries.clear();
        self.continuity = None;
        self.muxer = muxer;
        self.frames_actual = 0;
        self.audio_samples = 0;
        self.frames_padded = 0;
        self.samples_padded = 0;
        self.latent_output = None;
        self.wav_output = None;
        self.reuse_sampler = true;

        if let Some(plan) = window_plan {
            println!(
                "分窗：{} 窗，每窗 ≤{} latent 帧，重叠 {} latent 帧",
                plan.window_count(),
                plan.max_t(),
                plan.overlap()
            );
            self.install_window_plan(plan)?;
        }
        Ok(())
    }

    /// 设置语义变化标记。
    ///
    /// 仅分窗执行时生效：`Semantic` 边界帧在融合时只采用后窗输出（含该帧
    /// 音频样本区间）；`Soft` 边界仅记录。未启用分窗时本设置不产生作用。
    ///
    /// 错误条件：边界帧 ≥ 目标 latent 帧数（Spec，带值）。
    pub fn with_boundaries(mut self, boundaries: Vec<Boundary>) -> Result<Self> {
        for boundary in &boundaries {
            if boundary.global_frame >= self.request.grid.video_t {
                return Err(Error::spec(format!(
                    "分窗：边界帧 {} ≥ 目标 latent 帧数 {}",
                    boundary.global_frame, self.request.grid.video_t
                )));
            }
        }
        self.boundaries = boundaries;
        Ok(self)
    }

    /// 当前分窗规划（默认 None = 不分窗）。
    pub fn windowing(&self) -> Option<&WindowPlan> {
        self.windowing.as_ref()
    }

    // =========================================================================
    // GPU 后端与异步封装（sm70 生产路径；默认构建只用主机参考）
    // =========================================================================

    /// 挂接视频 VAE GPU 解码后端。挂接后 DecodeVideo 阶段走
    /// `decode_each_chunk` 逐片流式；否则用 config 的主机参考。
    ///
    /// 所有权：移入后端（其设备会话随执行器运行/释放）。
    pub fn with_gpu_video_decoder(mut self, backend: Box<dyn VideoDecoding>) -> Self {
        self.gpu_video_decoder = Some(backend);
        self
    }

    /// 挂接音频 VAE GPU 解码后端。挂接后 DecodeAudio 走 GPU 分段解码。
    pub fn with_gpu_audio_decoder(mut self, backend: Box<dyn AudioDecoding>) -> Self {
        self.gpu_audio_decoder = Some(backend);
        self
    }

    /// 挂接视频 VAE GPU 编码后端（参考图片/剪辑的条件 latent）。
    pub fn with_gpu_video_encoder(mut self, backend: Box<dyn VideoEncoding>) -> Self {
        self.gpu_video_encoder = Some(backend);
        self
    }

    /// 挂接音频 VAE GPU 编码后端（条件 latent）。
    pub fn with_gpu_audio_encoder(mut self, backend: Box<dyn AudioEncoding>) -> Self {
        self.gpu_audio_encoder = Some(backend);
        self
    }

    /// 启用异步封装流水：DecodeVideo/DecodeAudio 逐片/逐段推入有界
    /// 队列（背压），Mux 阶段在独立工作线程 drain + FFmpeg + probe + 原子改名。
    ///
    /// 计划（`MuxPlan`）由本方法按请求画布/帧数/音频样本数与 `base_dir`
    /// 构造；`overwrite` 为覆盖保护（false 时成品已存在即拒绝）。
    ///
    /// 错误条件：配置非法（`Kind::Spec`）；覆盖保护拒绝（`Kind::Io`，带路径）；
    /// 工作线程创建失败（`Kind::Other`）。失败时不创建任何文件。
    pub fn with_async_mux(
        mut self,
        video_capacity: usize,
        pcm_capacity: usize,
        overwrite: bool,
    ) -> Result<Self> {
        let base = self.request.base_dir();
        let plan = MuxPlan {
            video_raw: base.join(format!(".h3rt-async-video.{}", std::process::id())),
            pcm_raw: base.join(format!(".h3rt-async-pcm.{}", std::process::id())),
            width: self.request.width,
            height: self.request.height,
            frames: self.request.grid.frames,
            samples: self.request.grid.audio_t * self.config.audio_samples_per_latent,
            out_mp4: self.request.output_abs(),
            out_wav: self
                .config
                .save_wav
                .then(|| self.request.output_abs().with_extension("wav")),
        };
        let config = AsyncMuxConfig {
            tool: self.config.tool.clone(),
            plan,
            video_capacity,
            pcm_capacity,
            overwrite,
        };
        self.async_mux = Some(AsyncMuxPipeline::spawn(config)?);
        Ok(self)
    }

    /// 取消：唤醒所有等待者（阶段/步边界检查点）。
    ///
    /// 语义（`offload::stage::CancelPlan`）：cancel < wake_i（全部等待者）、
    /// confirm_i < reclaim_i（先完成再回收）。主机参考为同步检查点：
    /// 当前步完成后在下一检查点返回取消错误，资源随之清理。
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// 已取消。
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// 资源账目（测试/诊断：失败后应归零）。
    pub fn live_allocations(&self) -> usize {
        self.resources.live_allocations()
    }

    pub fn live_bytes(&self) -> usize {
        self.resources.live_bytes()
    }

    /// 只解码视频。保留 DiT 联合 latent；不解码音轨，不产生 WAV。
    /// overwrite 为 false 时，目标已存在则封装失败，旧文件保持不变。
    pub fn video_only(&mut self, overwrite: bool) {
        self.silent = Some(overwrite);
        self.stages.retain(|s| *s != Stage::DecodeAudio);
    }

    /// 注入 `encode-prompt` 保存的 context/tags（保存的提示词路径，
    /// `prompt_host = None`）。
    ///
    /// 须在 `run()` 之前调用。校验：
    /// - 仅保存的提示词路径允许（prompt_host 必须为 None）；
    /// - L = tags 长度 > 0；context 长度 = L × text_dim（采样器 spec）；
    ///   数值全有限；
    /// - 请求含视觉参考时 tags 不能全为 Text（与 Prompt 后检查一致）；
    /// - 预计算条件计划（Encode 阶段依赖；正常路径由 Prompt 前置检查
    ///   完成，保存的提示词路径没有 Prompt 阶段）。
    ///
    /// 错误条件：非保存路径（Spec）；L=0/长度不符（Shape，带值）；
    /// 非有限值（Tensor）；全文本标签（Spec）；条件 probe 失败
    /// （同 Prompt 前置检查，带路径）。
    pub fn inject_saved_prompt(&mut self, context: Vec<f32>, tags: Vec<Tag>) -> Result<()> {
        if self.config.prompt_host.is_some() {
            return Err(Error::spec(
                "inject_saved_prompt 仅用于保存的提示词路径（prompt_host 必须为 None）",
            ));
        }
        let text_dim = self.config.sampler.spec().text_dim;
        let token_count = tags.len();
        if token_count == 0 {
            return Err(Error::shape("保存的提示词 token 数 L=0"));
        }
        let expected = token_count
            .checked_mul(text_dim)
            .ok_or_else(|| Error::shape("保存的提示词 context 元素数溢出"))?;
        if context.len() != expected {
            return Err(Error::shape(format!(
                "保存的提示词 context {} 元素 ≠ {} token × text_dim {text_dim}",
                context.len(),
                token_count
            )));
        }
        let non_finite = context.iter().filter(|value| !value.is_finite()).count();
        if non_finite > 0 {
            return Err(Error::tensor(
                "context",
                format!("含 {non_finite} 个非有限值"),
            ));
        }
        if self.request.has_visual() && tags.iter().all(|tag| *tag == Tag::Text) {
            return Err(Error::spec(
                "保存的提示词标签全为文本（视觉占位必须为 Vision，不能全设为文本）",
            ));
        }
        // 条件计划（正常路径由 Prompt 前置检查计算；本路径在注入时预做）。
        self.plan_conditions()?;
        self.context = Some(context);
        self.tags = Some(tags);
        self.token_count = token_count;
        Ok(())
    }

    /// 运行完整状态机。
    ///
    /// 阶段序列：Prompt → (EncodeVideo) → (EncodeAudio) → Sample →
    /// DecodeVideo → DecodeAudio → Mux。任一阶段失败：清理本次临时文件、
    /// 释放本次资源，返回 [`StageError`]（带阶段名与申请量）。
    ///
    /// 错误条件：见各阶段前置/后检查；取消（`Kind::Other`，带阶段名）。
    pub fn run(&mut self) -> std::result::Result<GenerateReport, StageError> {
        // 索引遍历：阶段执行需要 &mut self，不能持有 self.stages 的借用。
        let stages = self.stages.clone();
        for stage in &stages {
            if self.cancelled() {
                return Err(self.fail(*stage, Error::other("请求已取消（Executor::cancel）"), 0));
            }
            let start = std::time::Instant::now();
            eprintln!("生成阶段：{stage:?}");
            let requested = match self.precheck(*stage) {
                Ok(requested) => requested,
                Err(source) => return Err(self.fail(*stage, source, 0)),
            };
            let result = self.execute_stage(*stage);
            eprintln!("阶段计时 {stage:?} {:.3} s", start.elapsed().as_secs_f64());
            if let Err(source) = result {
                return Err(self.fail(*stage, source, requested));
            }
        }
        // 全部阶段完成：资源应已逐阶段释放。
        if self.resources.live_allocations() != 0 {
            self.resources.release_all();
            return Err(self.fail(
                Stage::Mux,
                Error::other("运行结束仍有未释放资源（内部错误）"),
                0,
            ));
        }
        Ok(GenerateReport {
            mode: self.request.mode(),
            family: self.request.family,
            stages: self.stages.clone(),
            grid: self.request.grid,
            frames_requested: self.request.frames_req,
            frames_actual: self.frames_actual,
            duration_secs: self.frames_actual as f64 / demux::TARGET_FPS,
            audio_samples: self.audio_samples,
            token_total: self.token_total,
            chunk_choices: self.chunk_choices,
            sigma_video: self.sigma_video.clone(),
            non_finite_per_step: self.non_finite_per_step.clone(),
            window_summaries: self.window_summaries.clone(),
            continuity: self.continuity.clone(),
            output: self.request.output_abs(),
            latent_output: self.latent_output.clone(),
            wav_output: self.wav_output.clone(),
            frames_padded: self.frames_padded,
            samples_padded: self.samples_padded,
        })
    }

    /// 失败清理（释放本次资源 + 清理本次临时文件，不删已有文件）。
    fn fail(&mut self, stage: Stage, source: Error, requested_bytes: usize) -> StageError {
        self.resources.clear_temp_files();
        self.resources.release_all();
        StageError {
            stage,
            source,
            requested_bytes,
        }
    }

    /// 前置检查（模型/素材/预算）；返回本阶段登记的申请量（字节）。
    fn precheck(&mut self, stage: Stage) -> Result<usize> {
        match stage {
            Stage::Prompt => {
                self.request.check_media_files()?;
                if self.config.check_model_files {
                    self.check_model_files()?;
                }
                self.plan_conditions()?;
                // 申请量：提示词链路工作区（估算：token × hidden × f32）。
                let estimate = self.request.prompt.len() * 4 * 4;
                self.resources
                    .allocate("Prompt: 提示词链路工作区", estimate);
                Ok(estimate)
            }
            Stage::EncodeVideo => {
                self.request.check_media_files()?;
                let estimate: usize = self
                    .visual_plans
                    .iter()
                    .map(|plan| plan.frames * plan.canvas.0 * plan.canvas.1 * 3 * 4)
                    .sum();
                self.resources
                    .allocate("EncodeVideo: 条件视频 latent", estimate);
                Ok(estimate)
            }
            Stage::EncodeAudio => {
                self.request.check_media_files()?;
                let estimate: usize = self
                    .audio_plans
                    .iter()
                    .map(|plan| plan.max_samples * 2 * 4)
                    .sum();
                self.resources
                    .allocate("EncodeAudio: 条件音频 latent", estimate);
                Ok(estimate)
            }
            Stage::Sample => self.precheck_sample(),
            Stage::DecodeVideo => {
                let estimate =
                    self.request.width * self.request.height * 3 * 4 * self.request.grid.frames;
                self.resources.allocate("DecodeVideo: 帧队列", estimate);
                Ok(estimate)
            }
            Stage::DecodeAudio => {
                let estimate =
                    self.request.grid.audio_t * self.config.audio_samples_per_latent * 2 * 4;
                self.resources.allocate("DecodeAudio: PCM 队列", estimate);
                Ok(estimate)
            }
            Stage::Mux => {
                // 封装前置：FFmpeg 工具链可用（缺失报「工具缺失」）。
                self.config.tool.check()?;
                let mut estimate =
                    self.request.width * self.request.height * 3 * self.request.grid.frames;
                if self.silent.is_none() {
                    estimate +=
                        self.request.grid.audio_t * self.config.audio_samples_per_latent * 2 * 2;
                }
                self.resources.allocate("Mux: 临时流 + 成品", estimate);
                Ok(estimate)
            }
        }
    }

    fn check_model_files(&self) -> Result<()> {
        for (name, relative) in [
            ("dit", self.request.models.dit.as_str()),
            ("text", self.request.models.text.as_str()),
            ("video_vae", self.request.models.video_vae.as_str()),
            ("audio_vae", self.request.models.audio_vae.as_str()),
        ] {
            if name == "audio_vae" && self.silent.is_some() && !self.request.has_audio() {
                continue;
            }
            let path = self.config.catalog_root.join(relative);
            if !path.is_file() {
                return Err(
                    Error::io(format!("模型文件不存在: {name} -> {}", path.display()))
                        .with_path(path.display().to_string()),
                );
            }
        }
        Ok(())
    }

    /// 条件计划（probe 素材 → 画布/帧数/样本数）。
    ///
    /// 顺序（即条件产物顺序，与 DiT 布局条件序一致）：参考素材（数组序，
    /// 图与剪辑交错）；音轨随所属剪辑计划，独立音频按数组序追加。素材
    /// 诊断：图片/剪辑须有视频流，音轨/独立音频须有音频流（错误带路径）。
    fn plan_conditions(&mut self) -> Result<()> {
        let (visual_plans, audio_plans) = plan_prompt_conditions(&self.request, &self.config.tool)?;
        self.visual_plans.clear();
        self.audio_plans.clear();
        self.visual_plans.extend(visual_plans);
        self.audio_plans.extend(audio_plans);
        Ok(())
    }

    fn precheck_sample(&mut self) -> Result<usize> {
        // token 总数（实际总行数：文本 + 条件 + 2·T_a + T_v·(H/32)·(W/32)）。
        let context = self
            .context
            .as_ref()
            .ok_or_else(|| Error::spec("Sample 前缺少 Prompt 交接产物（context）"))?;
        let text_tokens = context
            .len()
            .checked_div(self.config.sampler.spec().text_dim)
            .ok_or_else(|| Error::shape("context 元素数不是 text_dim 倍数"))?;
        let references = self.condition_layout_shapes()?;
        let grid = &self.request.grid;
        let layout = ConditionalLayout::build(
            text_tokens,
            grid.video_t,
            self.request.height / 16,
            self.request.width / 16,
            grid.audio_t,
            &[],
            &references,
        )?;
        self.token_total = layout.len();
        // 对账：目标段 = grid 的纯目标行数。
        let target_rows = layout.segment(ConditionSegmentKind::Video).len()
            + layout.segment(ConditionSegmentKind::Audio).len();
        let expected_target = grid.video_tokens + 2 * grid.audio_t;
        if target_rows != expected_target {
            return Err(Error::shape(format!(
                "目标段行数 {target_rows} ≠ Grid 纯目标 {expected_target}（token 对账失败）"
            )));
        }

        // 预算（BlockBudget::choose：不足报申请量与规划项）。
        let spec = self.config.sampler.spec();
        let reference_media: usize = self
            .condition_artifacts
            .iter()
            .map(|artifact| {
                artifact
                    .video
                    .as_ref()
                    .map(|(latent, _)| latent.len() * 2)
                    .unwrap_or(0)
                    + artifact
                        .audio
                        .as_ref()
                        .map(|(latent, _)| latent.len() * 2)
                        .unwrap_or(0)
            })
            .sum();
        // 全局 token 仍按完整网格报告，设备工作区只需装下最大的单窗。
        let (peak_tokens, peak_t) = if let Some(plan) = &self.windowing {
            let max = plan
                .windows()
                .iter()
                .map(|w| w.video_tokens + 2 * (w.audio_end - w.audio_start))
                .max()
                .ok_or_else(|| Error::shape("空分窗计划"))?;
            (
                layout.len() - target_rows + max,
                plan.window(0)?.latent_frames,
            )
        } else {
            (layout.len(), grid.video_t)
        };
        let budget = BlockBudget::new(
            peak_tokens,
            spec.hidden,
            spec.inner,
            spec.ffn,
            RANKS,
            self.request.height / 16,
            self.request.width / 16,
        );
        let reference_media =
            reference_media + (layout.len() - target_rows - text_tokens) * spec.hidden * 2;
        let (choices, _breakdown) = budget.choose(
            self.config.user_budget_bytes,
            &self.config.resident,
            reference_media,
            0,
            0,
            0,
        )?;
        self.chunk_choices = choices;

        // 目标 latent 元素数 = C × T_v × (H/16) × (W/16)（申请量按 FP16
        // 规划口径 ×2 字节）。
        let video_elements = spec
            .video_channels
            .checked_mul(peak_t)
            .and_then(|n| n.checked_mul(self.request.height / 16))
            .and_then(|n| n.checked_mul(self.request.width / 16))
            .ok_or_else(|| Error::shape("目标视频 latent 元素数溢出"))?;
        let requested = video_elements * 2;
        self.resources
            .allocate("Sample: 目标 latent（FP16 规划口径）", requested);
        Ok(requested)
    }

    /// 参考布局形状（按交接产物顺序）。
    fn condition_layout_shapes(&self) -> Result<Vec<ReferenceShape>> {
        let mut references = Vec::new();
        for artifact in &self.condition_artifacts {
            let (video, audio) = (&artifact.video, &artifact.audio);
            let shape = match (video, audio) {
                (Some((_, [_, frames, h, w])), Some((_, [_, _, a]))) => ReferenceShape::Video {
                    latent_frames: *frames,
                    latent_height: *h,
                    latent_width: *w,
                    audio_frames: *a,
                },
                (Some((_, [_, frames, h, w])), None) => {
                    if *frames != 1 {
                        ReferenceShape::Video {
                            latent_frames: *frames,
                            latent_height: *h,
                            latent_width: *w,
                            audio_frames: 0,
                        }
                    } else {
                        ReferenceShape::Picture {
                            latent_height: *h,
                            latent_width: *w,
                        }
                    }
                }
                (None, Some((_, [_, _, a]))) => ReferenceShape::Audio { audio_frames: *a },
                (None, None) => {
                    return Err(Error::shape("参考条件缺少视频与音频 latent"));
                }
            };
            references.push(shape);
        }
        Ok(references)
    }

    #[cfg(feature = "sm70")]
    pub(crate) fn stage_vae(&mut self, device: i32, segment_frames: usize) -> Result<()> {
        if device < 0 || segment_frames == 0 {
            return Err(Error::spec("VAE 逻辑卡号须非负、音频分段帧数须为正"));
        }
        self.staged_vae = Some((device, segment_frames));
        Ok(())
    }

    /// 执行一个阶段（主机参考路径）。
    fn execute_stage(&mut self, stage: Stage) -> Result<()> {
        match stage {
            Stage::Prompt => self.run_prompt(),
            Stage::EncodeVideo => {
                #[cfg(feature = "sm70")]
                if self.staged_vae.is_some() {
                    use crate::vae::{
                        gpu::video_encode::VideoEncoderGpu,
                        latent::LatentStats,
                        video::{VideoEncoderConfig, VideoEncoderWeights},
                    };
                    let index = crate::weights::header::Index::open(
                        &self
                            .config
                            .catalog_root
                            .join(&self.request.models.video_vae),
                    )?;
                    let c = VideoEncoderConfig::h3();
                    let stats = LatentStats::from_index(&index, c.latent_channels)?;
                    let w = VideoEncoderWeights::from_index(&index, &c)?;
                    self.gpu_video_encoder =
                        Some(Box::new(VideoEncoderGpu::new_tp4(&w, c, &stats)?));
                }
                // VAE 编码器阶段结束即释放：不与常驻 DiT 权重叠加（批量
                // 请求每条按需重新上传）。
                let result = self.run_encode_video();
                #[cfg(feature = "sm70")]
                if self.staged_vae.is_some() {
                    self.gpu_video_encoder = None;
                }
                result
            }
            Stage::EncodeAudio => {
                #[cfg(feature = "sm70")]
                if self.staged_vae.is_some() {
                    let (device, _) = self.staged_vae.expect("上方已检查 staged_vae");
                    use crate::vae::{
                        audio::{AudioEncoderConfig, AudioEncoderWeights},
                        gpu::audio_encode::AudioEncoderGpu,
                        latent::LatentStats,
                    };
                    let index = crate::weights::header::Index::open(
                        &self
                            .config
                            .catalog_root
                            .join(&self.request.models.audio_vae),
                    )?;
                    let c = AudioEncoderConfig::h3();
                    let stats = LatentStats::from_index(&index, c.latent_channels)?;
                    let w = AudioEncoderWeights::from_index(&index, &c)?;
                    self.gpu_audio_encoder =
                        Some(Box::new(AudioEncoderGpu::new(device, &w, c, &stats)?));
                }
                // VAE 编码器阶段结束即释放（同视频编码器）。
                let result = self.run_encode_audio();
                #[cfg(feature = "sm70")]
                if self.staged_vae.is_some() {
                    self.gpu_audio_encoder = None;
                }
                result
            }
            Stage::Sample => {
                let mut result = self.run_sample();
                if result.is_ok() && self.reuse_sampler {
                    if let Err(error) = self.config.sampler.finish_request() {
                        result = Err(error);
                    }
                }
                if result.is_err() || !self.reuse_sampler {
                    self.config.sampler.release_session();
                }
                result
            }
            Stage::DecodeVideo => self.run_decode_video(),
            Stage::DecodeAudio => self.run_decode_audio(),
            Stage::Mux => self.run_mux(),
        }
    }

    // ---------------- Prompt ----------------

    fn run_prompt(&mut self) -> Result<()> {
        if self.config.prompt_host.is_none() {
            return Err(Error::spec(
                "Prompt 阶段缺少提示词后端（保存的提示词路径应省略本阶段）",
            ));
        }
        // 解复用（真实 FFmpeg 参数数组；缺失报「工具缺失」）。两阶段：
        // 先克隆计划逐个解复用（demux 需要 &mut self，不能持有 self.visual_plans
        // 借用），把帧缓冲收进稳定缓冲；再借稳定缓冲构造输入视图
        // （PictureInput/VideoInput）——持旧帧不可变借用时不能向同一缓冲 push。
        let mut pixel_buffers: Vec<Vec<Vec<f32>>> = Vec::with_capacity(self.visual_plans.len());
        for plan in self.visual_plans.clone() {
            pixel_buffers.push(self.demux_video(&plan)?);
        }
        let mut picture_inputs: Vec<PictureInput> = Vec::new();
        let mut video_inputs: Vec<VideoInput> = Vec::new();
        // 先建参考视频切片（借 pixel_buffers），再建输入视图：
        // VideoInput.frames 是 &'a [&'a [f32]]，不能向同一缓冲 push 时持旧借用。
        let mut clip_slices: Vec<Vec<&[f32]>> = Vec::new();
        for (index, plan) in self.visual_plans.iter().enumerate() {
            if plan.frames > 1 {
                let frames = &pixel_buffers[index];
                clip_slices.push(frames.iter().map(|frame| frame.as_slice()).collect());
            }
        }
        let mut clip_index = 0;
        for (index, plan) in self.visual_plans.iter().enumerate() {
            let frames = &pixel_buffers[index];
            if plan.frames == 1 {
                picture_inputs.push(PictureInput {
                    width: plan.canvas.0,
                    height: plan.canvas.1,
                    pixels: &frames[0],
                    frame_index: 0,
                });
            } else {
                let slices = &clip_slices[clip_index];
                clip_index += 1;
                video_inputs.push(VideoInput {
                    width: plan.canvas.0,
                    height: plan.canvas.1,
                    frames: slices,
                    has_soundtrack: self.audio_plans.iter().any(|a| a.slot == Some(index)),
                });
            }
        }
        // 素材顺序：参考图 → 参考视频 → 独立音频（计数）；
        // 音轨标签随视频素材（h3_prompt 统一编号，音轨在视频标签之前）。
        let has_visual = !picture_inputs.is_empty() || !video_inputs.is_empty();
        let pictures = picture_inputs;
        let audios = self
            .audio_plans
            .iter()
            .filter(|plan| plan.slot.is_none())
            .count();
        let job = PromptJob {
            prompt: &self.request.prompt,
            pictures: &pictures,
            videos: &video_inputs,
            audios,
        };

        // 缓存钩子：Prompt 槽位→ Context 槽位。
        let prompt_key = CacheKey {
            slot: CacheSlot::Prompt,
            fingerprint: self.prompt_fingerprint(&job),
        };
        let prepared = match self.config.hooks.lookup(&prompt_key) {
            Some(bytes) => PreparedPromptBytes::from_bytes(&bytes)?.inner,
            None => {
                let host = self
                    .config
                    .prompt_host
                    .as_ref()
                    .expect("前置检查已确认 Some");
                let prepared = host.prepare_ordered(&job, &self.request.references)?;
                self.config
                    .hooks
                    .store(&prompt_key, PreparedPromptBytes::to_bytes(&prepared));
                prepared
            }
        };
        let hidden = self
            .config
            .prompt_host
            .as_ref()
            .expect("前置检查已确认 Some")
            .hidden();
        let context_key = CacheKey {
            slot: CacheSlot::Context,
            fingerprint: prompt_key.fingerprint ^ (hidden as u64),
        };
        let context = match self.config.hooks.lookup(&context_key) {
            Some(bytes) => f32_from_bytes(&bytes)?,
            None => {
                let host = self
                    .config
                    .prompt_host
                    .as_ref()
                    .expect("前置检查已确认 Some");
                let output = host.forward(&prepared)?;
                self.config
                    .hooks
                    .store(&context_key, f32_to_bytes(&output.context));
                output.context
            }
        };

        // 后检查：形状 + 非有限 + 标签不能全为文本。
        if context.len() != prepared.token_count * hidden {
            return Err(Error::shape(format!(
                "Prompt 交接：context {} 元素 ≠ {} token × {hidden}",
                context.len(),
                prepared.token_count
            )));
        }
        let non_finite = context.iter().filter(|value| !value.is_finite()).count();
        if non_finite > 0 {
            return Err(Error::tensor(
                "context",
                format!("含 {non_finite} 个非有限值"),
            ));
        }
        if has_visual && prepared.tags.iter().all(|tag| *tag == Tag::Text) {
            return Err(Error::spec(
                "Prompt 标签全为文本（视觉占位必须为 Vision，不能全设为文本）",
            ));
        }

        self.context = Some(context);
        self.tags = Some(prepared.tags);
        self.token_count = prepared.token_count;
        self.resources.release_all();
        Ok(())
    }

    fn prompt_fingerprint(&self, job: &PromptJob<'_>) -> u64 {
        let mut data = format!(
            "prompt-v2:{:?}:{:?}:",
            self.request.models.text, self.request.references
        )
        .into_bytes();
        data.extend_from_slice(self.request.prompt.as_bytes());
        data.extend_from_slice(&self.request.seed.to_le_bytes());
        for picture in job.pictures {
            data.extend_from_slice(&f32_fingerprint(picture.pixels).to_le_bytes());
            data.extend_from_slice(&(picture.width as u64).to_le_bytes());
            data.extend_from_slice(&(picture.height as u64).to_le_bytes());
        }
        for video in job.videos {
            data.extend_from_slice(&video.width.to_le_bytes());
            data.extend_from_slice(&video.height.to_le_bytes());
            for frame in video.frames {
                data.extend_from_slice(&f32_fingerprint(frame).to_le_bytes());
            }
            data.extend_from_slice(&(video.frames.len() as u64).to_le_bytes());
        }
        data.extend_from_slice(&(job.audios as u64).to_le_bytes());
        fnv1a(&data)
    }

    /// 解复用视频素材（缓存到 decoded_pixels；临时文件登记 + 失败清理）。
    ///
    /// 返回 `frames` 帧的像素（f32 [0, 1]，行主序 W×H×3），帧数 = 计划帧数
    /// （静图 1 帧；剪辑 = 17k+5 对齐帧数）。
    fn demux_video(&mut self, plan: &VisualConditionPlan) -> Result<Vec<Vec<f32>>> {
        let frames = plan.frames;
        let cache_key = format!("{}:{:?}", plan.path.display(), plan.canvas);
        if let Some(cached) = self.decoded_pixels.get(&cache_key) {
            if cached.len() >= frames {
                return Ok(cached[..frames].to_vec());
            }
        }
        let out = self.next_temp_path(".raw");
        self.resources.register_temp(out.clone());
        let pixels = demux_video_frames(&self.config.tool, plan, &out)?;
        let _ = std::fs::remove_file(&out);
        self.decoded_pixels.insert(cache_key, pixels.clone());
        Ok(pixels)
    }

    /// 解复用音频素材（缓存到 decoded_waveforms；[2, samples] f32 [-1, 1]）。
    /// 解复用音频素材（缓存到 decoded_waveforms；[2, samples] f32 [-1, 1]，
    /// 通道优先；samples 为每声道样本数，32 kHz）。
    fn demux_audio(&mut self, plan: &AudioConditionPlan) -> Result<(Vec<f32>, usize)> {
        let cache_key = plan.path.display().to_string();
        if let Some(cached) = self.decoded_waveforms.get(&cache_key) {
            return Ok(cached.clone());
        }
        let out = self.next_temp_path(".pcm");
        self.resources.register_temp(out.clone());
        let demux_plan = AudioDemux {
            input: plan.path.clone(),
            out: out.clone(),
            max_samples: plan.max_samples,
        };
        self.config.tool.run_ffmpeg(&demux_plan.args())?;
        let bytes = std::fs::read(&out).map_err(|error| {
            Error::io(format!("读取解复用输出失败: {error}")).with_path(out.display().to_string())
        })?;
        if bytes.len() % 4 != 0 {
            return Err(Error::shape(format!(
                "音频解复用 {} 字节不是双声道 s16le 的 4 字节整数倍",
                bytes.len()
            )));
        }
        let samples = bytes.len() / 4;
        // s16le 交织 → 通道优先 [2, samples] f32 [-1, 1]。
        let mut waveform = vec![0.0f32; 2 * samples];
        for side in 0..2 {
            for (index, sample) in bytes.chunks_exact(4).enumerate() {
                let value = i16::from_le_bytes([sample[side * 2], sample[side * 2 + 1]]);
                waveform[side * samples + index] = value as f32 / 32768.0;
            }
        }
        let _ = std::fs::remove_file(&out);
        self.decoded_waveforms
            .insert(cache_key, (waveform.clone(), samples));
        Ok((waveform, samples))
    }

    fn next_temp_path(&mut self, suffix: &str) -> PathBuf {
        let path = self.request.base_dir().join(format!(
            ".h3rt-demux.{}.{}{}",
            std::process::id(),
            self.run_index,
            suffix
        ));
        self.run_index += 1;
        path
    }

    // ---------------- EncodeVideo ----------------

    fn run_encode_video(&mut self) -> Result<()> {
        let channels = self.config.sampler.spec().video_channels;
        let mut artifacts = Vec::new();
        // 计划克隆后逐个解复用：demux 需要 &mut self，不能持有 self.visual_plans 借用。
        for plan in self.visual_plans.clone() {
            let frames = self.demux_video(&plan)?;
            // 缓存钩子：Latent 槽位——键含媒体内容 + 画布 + 帧数。
            let key = CacheKey {
                slot: CacheSlot::Latent,
                fingerprint: frames
                    .iter()
                    .fold(self.media_fingerprint(&plan, "video"), |hash, f| {
                        hash.rotate_left(7) ^ f32_fingerprint(f)
                    }),
            };
            let (latent, shape) = match self.config.hooks.lookup(&key) {
                Some(bytes) => {
                    let mut shape = [0usize; 4];
                    for (index, dimension) in shape.iter_mut().enumerate() {
                        let start = index * 4;
                        let chunk = bytes
                            .get(start..start + 4)
                            .ok_or_else(|| Error::spec("视频 latent 缓存缺少维度前缀"))?;
                        *dimension = u32::from_le_bytes(chunk.try_into().unwrap()) as usize;
                    }
                    let values = f32_from_bytes(&bytes[16..])?;
                    check_latent_shape("视频 latent 缓存", &values, &shape)?;
                    (values, shape)
                }
                None => {
                    let pixels: Vec<f32> = frames
                        .iter()
                        .flat_map(|frame| frame.iter().copied())
                        .collect();
                    // 静图 → 单 latent 帧 [C, 1, H/16, W/16]；片段 →
                    // $L=\lceil F/17\rceil\cdot5-3$ latent 帧（17 帧分块、
                    // 确定性 mean 模式）。GPU 后端挂接时走设备路径。
                    let latent = self.encode_video_pixels(
                        &pixels,
                        plan.frames,
                        plan.canvas.1,
                        plan.canvas.0,
                    )?;
                    let latent_frames = if plan.frames == 1 {
                        1
                    } else {
                        plan.frames.div_ceil(crate::vae::CLIP_LENGTH) * crate::vae::CHUNK_TOKENS
                            - crate::vae::TOKEN_DROP
                    };
                    let shape = [
                        channels,
                        latent_frames,
                        plan.canvas.1 / 16,
                        plan.canvas.0 / 16,
                    ];
                    check_latent_shape("条件视频 latent", &latent, &shape)?;
                    let bytes = latent_cache_bytes(&shape, &latent);
                    self.config.hooks.store(&key, bytes);
                    (latent, shape)
                }
            };
            require_finite("条件视频 latent", &latent)?;
            artifacts.push(ConditionArtifact {
                video: Some((latent, shape)),
                audio: None,
            });
        }
        self.condition_artifacts = artifacts;
        self.resources.release_all();
        Ok(())
    }

    /// 条件视频编码（GPU 后端挂接时走设备，否则主机参考）。
    ///
    /// `pixels` = [F, H, W, 3] f32 [0, 1]；`frames = 1` 走静图路径。
    fn encode_video_pixels(
        &mut self,
        pixels: &[f32],
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        if frames == 1 {
            match self.gpu_video_encoder.as_deref_mut() {
                Some(encoder) => encoder.encode_picture(pixels, height, width),
                None => self
                    .config
                    .video_encoder
                    .as_ref()
                    .ok_or_else(|| Error::spec("该模式未配置 video_encoder"))?
                    .encode_picture(pixels, height, width),
            }
        } else {
            match self.gpu_video_encoder.as_deref_mut() {
                Some(encoder) => {
                    encoder.encode_clip(pixels, frames, height, width, &EncodeMode::Mean)
                }
                None => self
                    .config
                    .video_encoder
                    .as_ref()
                    .ok_or_else(|| Error::spec("该模式未配置 video_encoder"))?
                    .encode_clip(pixels, frames, height, width, &EncodeMode::Mean),
            }
        }
    }

    /// 条件音频编码（GPU 后端挂接时走设备，否则主机参考）。
    ///
    /// `waveform` = [2, samples] f32 [−1, 1]（32 kHz 双声道）。
    fn encode_audio_waveform(&mut self, waveform: &[f32], samples: usize) -> Result<Vec<f32>> {
        match self.gpu_audio_encoder.as_deref_mut() {
            Some(encoder) => encoder.encode(waveform, samples),
            None => self
                .config
                .audio_encoder
                .as_ref()
                .ok_or_else(|| Error::spec("该模式未配置 audio_encoder"))?
                .encode(waveform, samples),
        }
    }

    fn media_fingerprint(&self, plan: &VisualConditionPlan, kind: &str) -> u64 {
        let mut data = plan.path.display().to_string().into_bytes();
        data.extend_from_slice(&(plan.canvas.0 as u64).to_le_bytes());
        data.extend_from_slice(&(plan.canvas.1 as u64).to_le_bytes());
        data.extend_from_slice(&(plan.frames as u64).to_le_bytes());
        data.extend_from_slice(kind.as_bytes());
        fnv1a(&data)
    }

    // ---------------- EncodeAudio ----------------

    fn run_encode_audio(&mut self) -> Result<()> {
        let channels = self.config.sampler.spec().audio_channels;
        // 同 EncodeVideo：克隆计划避免与 &mut self 解复用调用冲突。
        for plan in self.audio_plans.clone() {
            let (waveform, samples) = self.demux_audio(&plan)?;
            let key = CacheKey {
                slot: CacheSlot::Latent,
                fingerprint: {
                    let mut data = plan.path.display().to_string().into_bytes();
                    data.extend_from_slice(&(samples as u64).to_le_bytes());
                    data.extend_from_slice(b"audio");
                    data.extend_from_slice(&f32_fingerprint(&waveform).to_le_bytes());
                    fnv1a(&data)
                },
            };
            let (latent, shape) = match self.config.hooks.lookup(&key) {
                Some(bytes) => {
                    let mut shape = [0usize; 3];
                    for (index, dimension) in shape.iter_mut().enumerate() {
                        let start = index * 4;
                        let chunk = bytes
                            .get(start..start + 4)
                            .ok_or_else(|| Error::spec("音频 latent 缓存缺少维度前缀"))?;
                        *dimension = u32::from_le_bytes(chunk.try_into().unwrap()) as usize;
                    }
                    let values = f32_from_bytes(&bytes[12..])?;
                    check_latent_shape("音频 latent 缓存", &values, &shape)?;
                    (values, shape)
                }
                None => {
                    // GPU 后端挂接时走设备，否则主机参考。
                    let latent = self.encode_audio_waveform(&waveform, samples)?;
                    // 输出 [C, 2, F]（F = ⌈samples/rate⌉，编码器右补零对齐）。
                    let frames = latent.len() / (2 * channels);
                    let shape = [channels, 2, frames];
                    check_latent_shape("条件音频 latent", &latent, &shape)?;
                    let bytes = latent_cache_bytes(&shape, &latent);
                    self.config.hooks.store(&key, bytes);
                    (latent, shape)
                }
            };
            require_finite("条件音频 latent", &latent)?;
            // 音轨挂到计划登记的剪辑产物；独立音频按数组序追加（DiT 布局
            // 参考条件序号 = 产物顺序）。
            match plan.slot {
                Some(slot) => self.condition_artifacts[slot].audio = Some((latent, shape)),
                None => self.condition_artifacts.push(ConditionArtifact {
                    video: None,
                    audio: Some((latent, shape)),
                }),
            }
        }
        // 两个 VAE 分阶段运行。按原始数组序恢复独立音频的位置，配对音轨已经随视频绑定。
        let mut standalone = self
            .condition_artifacts
            .split_off(self.visual_plans.len())
            .into_iter();
        let mut visual = std::mem::take(&mut self.condition_artifacts).into_iter();
        for item in &self.request.references {
            let artifact = if matches!(item, Reference::Audio(_)) {
                standalone.next()
            } else {
                visual.next()
            };
            self.condition_artifacts
                .push(artifact.ok_or_else(|| Error::shape("参考素材与编码产物数不一致"))?);
        }
        self.resources.release_all();
        Ok(())
    }

    // ---------------- Sample ----------------

    fn run_sample(&mut self) -> Result<()> {
        // 分窗：设置 windowing 后走逐窗采样+融合路径；
        // 未设置时保持下述单网格路径逐位不变。
        if let Some(plan) = self.windowing.clone() {
            return self.run_sample_windowed(&plan);
        }
        let context = self
            .context
            .clone()
            .ok_or_else(|| Error::spec("Sample 前缺少 Prompt 交接产物（context）"))?;
        let grid = &self.request.grid;
        let spec = self.config.sampler.spec();
        let video_shape = [
            spec.video_channels,
            grid.video_t,
            self.request.height / 16,
            self.request.width / 16,
        ];
        let audio_shape = [spec.audio_channels, 2, grid.audio_t];

        // 条件视图（顺序与布局一致）。
        let mut conditions: Vec<ConditionView> = Vec::new();
        for artifact in &self.condition_artifacts {
            conditions.push(ConditionView {
                video: artifact
                    .video
                    .as_ref()
                    .map(|(latent, shape)| (latent.as_slice(), *shape)),
                audio: artifact
                    .audio
                    .as_ref()
                    .map(|(latent, shape)| (latent.as_slice(), *shape)),
            });
        }

        // refiner。
        let refs = self.condition_layout_shapes()?;
        self.config.sampler.prepare_conditions(
            &conditions,
            &[],
            &refs,
            self.tags.as_deref().unwrap_or_default(),
            self.request.seed,
        )?;
        let refiner_key = CacheKey {
            slot: CacheSlot::Refiner,
            fingerprint: f32_fingerprint(&context),
        };
        let refiner = match self.config.hooks.lookup(&refiner_key) {
            Some(bytes) => {
                let values = f32_from_bytes(&bytes)?;
                if values.len() != context.len() / spec.text_dim * spec.hidden {
                    return Err(Error::spec(format!(
                        "refiner 缓存长度 {} 与 context 推导不符（缓存损坏）",
                        values.len()
                    )));
                }
                values
            }
            None => {
                let artifact = self.config.sampler.refiner_artifact(&context)?;
                self.config
                    .hooks
                    .store(&refiner_key, f32_to_bytes(&artifact));
                artifact
            }
        };

        // 可复现噪声（四卡同初值约定）。
        let (mut video_latent, mut audio_latent) =
            init_latents(self.request.seed, video_shape, audio_shape);

        // sigma 轨迹（均匀网格 + 双分支 shift；终点 0，终点不再调模型）。
        let (shift_video, shift_audio) = self.config.sampler.shifts();
        let schedule = Schedule::uniform(self.request.steps, shift_video, shift_audio);
        self.sigma_video = schedule.video.clone();

        let mut non_finite_per_step = Vec::with_capacity(self.request.steps);
        for step_index in 0..self.request.steps {
            eprintln!("DiT 步 {}/{}", step_index + 1, self.request.steps);
            if self.cancelled() {
                return Err(Error::other("请求已取消（Executor::cancel）"));
            }
            let state = SampleState {
                context: context.as_slice(),
                video: video_latent.as_slice(),
                video_shape,
                audio: audio_latent.as_slice(),
                audio_shape,
                conditions: conditions.as_slice(),
                refiner: Some(refiner.as_slice()),
            };
            let (velocity_video, velocity_audio) = self
                .config
                .sampler
                .step(schedule.video[step_index], &state)?;
            let non_finite = velocity_video
                .iter()
                .chain(velocity_audio.iter())
                .filter(|value| !value.is_finite())
                .count();
            non_finite_per_step.push(non_finite);
            if non_finite > 0 {
                return Err(Error::tensor(
                    "velocity",
                    format!("第 {step_index} 步速度含 {non_finite} 个非有限值"),
                ));
            }
            euler_step(
                &mut video_latent,
                &velocity_video,
                schedule.video[step_index],
                schedule.video[step_index + 1],
            );
            euler_step(
                &mut audio_latent,
                &velocity_audio,
                schedule.audio[step_index],
                schedule.audio[step_index + 1],
            );
        }
        require_finite("目标视频 latent", &video_latent)?;
        require_finite("目标音频 latent", &audio_latent)?;

        // 可选 latent 输出（采样结果，io::write_output 原子落盘）。
        // 形状约定与 Request/io 一致：视频 [C, F, H, W]、音频 [Ca, 2, S]。
        if let Some(path) = &self.config.save_latent {
            crate::io::write_output(
                path,
                &video_latent,
                video_shape,
                &audio_latent,
                audio_shape,
                self.request.steps,
                shift_video,
                shift_audio,
            )?;
            self.latent_output = Some(path.clone());
        }

        self.target_video = Some((video_latent, video_shape));
        self.target_audio = Some((audio_latent, audio_shape));
        self.non_finite_per_step = non_finite_per_step;
        self.resources.release_all();
        Ok(())
    }

    // ---------------- Sample ----------------

    /// 分窗采样路径。
    ///
    /// 每窗：子 Grid 形状（`plan.sub_grid`）+ 全局噪声初值
    /// （`window::noise_window`，同一全局 latent 位置逐位一致）+ 完整条件集
    /// 与 refiner 上下文。同形复用；异形重建工作区和 refiner，保留主干权重。
    /// 每个非末步完成全部窗后同步重叠区；末步留独立输出计算连续性。
    /// 全部窗完成后：连续性/声画同步报告（`window::continuity_report`，
    /// 基于各窗输出 latent）→ 线性斜坡权重融合（`window::assemble`，
    /// 语义边界规则经 `self.boundaries` 生效）→ 完整 latent 交接给 Decode。
    ///
    /// 当前实现把完整条件集注入每窗；参考剪辑的时间子段裁剪尚未启用。
    ///
    /// 资源口径：precheck_sample 按最大子窗规划设备工作区；结束统一 release_all。
    fn run_sample_windowed(&mut self, plan: &WindowPlan) -> Result<()> {
        let context = self
            .context
            .clone()
            .ok_or_else(|| Error::spec("Sample 前缺少 Prompt 交接产物（context）"))?;
        let grid = plan.grid();
        let spec = self.config.sampler.spec();
        let (latent_h, latent_w) = plan.latent_spatial();
        let text_tokens = context
            .len()
            .checked_div(spec.text_dim)
            .ok_or_else(|| Error::shape("context 元素数不是 text_dim 倍数"))?;

        // 条件视图。
        let mut conditions: Vec<ConditionView> = Vec::new();
        for artifact in &self.condition_artifacts {
            conditions.push(ConditionView {
                video: artifact
                    .video
                    .as_ref()
                    .map(|(latent, shape)| (latent.as_slice(), *shape)),
                audio: artifact
                    .audio
                    .as_ref()
                    .map(|(latent, shape)| (latent.as_slice(), *shape)),
            });
        }

        // refiner
        // 后续窗复用同一产物，不重算）。
        let refs = self.condition_layout_shapes()?;
        self.config.sampler.prepare_conditions(
            &conditions,
            &[],
            &refs,
            self.tags.as_deref().unwrap_or_default(),
            self.request.seed,
        )?;
        let refiner_key = CacheKey {
            slot: CacheSlot::Refiner,
            fingerprint: f32_fingerprint(&context),
        };
        let refiner = match self.config.hooks.lookup(&refiner_key) {
            Some(bytes) => {
                let values = f32_from_bytes(&bytes)?;
                if values.len() != context.len() / spec.text_dim * spec.hidden {
                    return Err(Error::spec(format!(
                        "refiner 缓存长度 {} 与 context 推导不符（缓存损坏）",
                        values.len()
                    )));
                }
                values
            }
            None => {
                let artifact = self.config.sampler.refiner_artifact(&context)?;
                self.config
                    .hooks
                    .store(&refiner_key, f32_to_bytes(&artifact));
                artifact
            }
        };

        // sigma 轨迹（与不分窗路径同一均匀网格 + 双分支 shift；每窗共用）。
        let (shift_video, shift_audio) = self.config.sampler.shifts();
        let schedule = Schedule::uniform(self.request.steps, shift_video, shift_audio);
        self.sigma_video = schedule.video.clone();

        let references = self.condition_layout_shapes()?;
        let window_count = plan.window_count();
        let mut window_latents: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(window_count);
        let mut window_summaries: Vec<WindowSummary> = Vec::with_capacity(window_count);
        let mut non_finite_per_step: Vec<usize> = vec![0; self.request.steps];

        for window_index in 0..window_count {
            if self.cancelled() {
                return Err(Error::other("请求已取消（Executor::cancel）"));
            }
            let window = plan.window(window_index)?;
            let sub = plan.sub_grid(window_index)?;
            let video_shape = [
                spec.video_channels,
                window.latent_frames,
                latent_h,
                latent_w,
            ];
            let audio_shape = [spec.audio_channels, 2, sub.audio_t];

            // 可复现噪声（全局索引；四卡同初值约定沿用）。
            let noise = noise_window(
                plan,
                window_index,
                self.request.seed,
                (video_shape, audio_shape),
            )?;
            let video_count = video_shape.iter().product::<usize>();
            let (video_latent, audio_latent) =
                (noise[..video_count].to_vec(), noise[video_count..].to_vec());

            // 逐窗阶段汇总（该窗 Sample 布局 token 总数）。
            let layout = ConditionalLayout::build(
                text_tokens,
                sub.video_t,
                latent_h,
                latent_w,
                sub.audio_t,
                &[],
                &references,
            )?;
            window_summaries.push(WindowSummary {
                window: window_index,
                latent_frames: window.latent_frames,
                frames: window.frames,
                audio_samples: sub.audio_t,
                token_total: layout.len(),
                steps: self.request.steps,
                non_finite_per_step: Vec::with_capacity(self.request.steps),
            });
            window_latents.push((video_latent, audio_latent));
        }

        let weights = window_weights(plan, &self.boundaries)?;
        // 同一步内窗之间相互独立。按音频长度分组，交替遍历以减少跨步重建工作区。
        let mut order: Vec<_> = (0..window_count).collect();
        let first_audio = window_summaries[0].audio_samples;
        order.sort_by_key(|&i| window_summaries[i].audio_samples != first_audio);
        for step_index in 0..self.request.steps {
            for &window_index in &order {
                let sub = plan.sub_grid(window_index)?;
                let video_shape = [spec.video_channels, sub.video_t, latent_h, latent_w];
                let audio_shape = [spec.audio_channels, 2, sub.audio_t];
                let (video_latent, audio_latent) = &mut window_latents[window_index];
                eprintln!(
                    "DiT 步 {}/{} 窗 {}/{}",
                    step_index + 1,
                    self.request.steps,
                    window_index + 1,
                    window_count
                );
                if self.cancelled() {
                    return Err(Error::other("请求已取消（Executor::cancel）"));
                }
                let state = SampleState {
                    context: context.as_slice(),
                    video: video_latent.as_slice(),
                    video_shape,
                    audio: audio_latent.as_slice(),
                    audio_shape,
                    conditions: conditions.as_slice(),
                    refiner: Some(refiner.as_slice()),
                };
                let (velocity_video, velocity_audio) = self
                    .config
                    .sampler
                    .step(schedule.video[step_index], &state)?;
                let non_finite = velocity_video
                    .iter()
                    .chain(velocity_audio.iter())
                    .filter(|value| !value.is_finite())
                    .count();
                non_finite_per_step[step_index] += non_finite;
                window_summaries[window_index]
                    .non_finite_per_step
                    .push(non_finite);
                if non_finite > 0 {
                    return Err(Error::tensor(
                        "velocity",
                        format!(
                            "第 {step_index} 步（窗 {window_index}）速度含 {non_finite} 个非有限值"
                        ),
                    ));
                }
                euler_step(
                    video_latent,
                    &velocity_video,
                    schedule.video[step_index],
                    schedule.video[step_index + 1],
                );
                euler_step(
                    audio_latent,
                    &velocity_audio,
                    schedule.audio[step_index],
                    schedule.audio[step_index + 1],
                );
                require_finite("分窗视频 latent", video_latent)?;
                require_finite("分窗音频 latent", audio_latent)?;
            }
            if step_index + 1 < self.request.steps {
                crate::pipeline::window::sync_overlaps(plan, &weights, &mut window_latents);
                order.reverse();
            }
        }

        // 连续性与声画同步（独立检验；基于各窗输出 latent，先于融合）。
        let windows_slices: Vec<(&[f32], &[f32])> = window_latents
            .iter()
            .map(|(video, audio)| (video.as_slice(), audio.as_slice()))
            .collect();
        let continuity = Some(continuity_report(plan, &windows_slices)?);

        // 融合（线性斜坡权重 + 语义边界规则；确定性）。
        let (video_latent, audio_latent) =
            assemble(plan, (&weights.0, &weights.1), &windows_slices)?;
        let video_shape = [spec.video_channels, grid.video_t, latent_h, latent_w];
        let audio_shape = [spec.audio_channels, 2, grid.audio_t];
        require_finite("目标视频 latent", &video_latent)?;
        require_finite("目标音频 latent", &audio_latent)?;

        // 可选 latent 输出（融合结果，形状 = 全网格）。
        if let Some(path) = &self.config.save_latent {
            crate::io::write_output(
                path,
                &video_latent,
                video_shape,
                &audio_latent,
                audio_shape,
                self.request.steps,
                shift_video,
                shift_audio,
            )?;
            self.latent_output = Some(path.clone());
        }

        self.target_video = Some((video_latent, video_shape));
        self.target_audio = Some((audio_latent, audio_shape));
        self.non_finite_per_step = non_finite_per_step;
        self.window_summaries = window_summaries;
        self.continuity = continuity;
        self.resources.release_all();
        Ok(())
    }

    // ---------------- DecodeVideo ----------------

    fn run_decode_video(&mut self) -> Result<()> {
        let (latent, shape) = self
            .target_video
            .clone()
            .ok_or_else(|| Error::spec("DecodeVideo 前缺少 Sample 交接产物"))?;
        let target = self.request.grid.frames;
        let mut raw = if self.silent.is_some() {
            self.config.tool.check()?;
            let path = self.next_temp_path(".rgb");
            let file = std::fs::File::create_new(&path).map_err(|e| Error::io(e.to_string()))?;
            self.resources.register_temp(path.clone());
            self.silent_raw = Some(path);
            Some(file)
        } else {
            None
        };
        // 同步、异步只区分帧的接收方，不改变解码设备。局部会话在返回时
        // 释放；批量请求间不缓存 VAE：DiT 权重常驻，VAE 权重与解码工作区
        // 叠加其上有 OOM 风险，每条请求按需重新上传（采样结束已释放
        // 本请求 DiT 工作区，见 Sampler::finish_request）。
        #[cfg(feature = "sm70")]
        let mut session = match self.staged_vae {
            Some((device, _)) => {
                let start = std::time::Instant::now();
                let gpu = self.config.video_decoder.upload(device)?;
                eprintln!("子项计时 VAE上传 {:.3} s", start.elapsed().as_secs_f64());
                Some(gpu)
            }
            None => None,
        };
        let decoder = self.gpu_video_decoder.as_deref_mut();
        #[cfg(feature = "sm70")]
        let decoder = match session.as_mut() {
            Some(gpu) => Some(gpu as &mut (dyn VideoDecoding + 'static)),
            None => decoder,
        };
        let host_decoder = &self.config.video_decoder;
        let async_mux = &mut self.async_mux;
        let muxer = &mut self.muxer;
        let plane = self.request.width * self.request.height;
        let mut push = |chunk: VideoChunk| {
            if let Some(file) = &mut raw {
                use std::io::Write;
                file.write_all(&chunk.bytes)
                    .map_err(|e| Error::io(e.to_string()))
            } else {
                match async_mux.as_mut() {
                    Some(pipeline) => pipeline.push_video(chunk),
                    None => muxer.push_video(chunk),
                }
            }
        };
        let mut actual = 0usize;
        let mut pushed = 0usize;
        let mut last_frame: Option<Vec<u8>> = None;
        let mut non_finite = 0usize;
        let result =
            Self::decode_video_target(decoder, host_decoder, &latent, shape, &mut |chunk| {
                if chunk.first_frame != actual {
                    return Err(Error::other(format!(
                        "视频解码片乱序：期望首帧 {actual}，实际 {}",
                        chunk.first_frame
                    )));
                }
                non_finite += chunk
                    .planes
                    .iter()
                    .filter(|value| !value.is_finite())
                    .count();
                let frames_u8 = Self::chunk_to_u8_frames(&chunk.planes, chunk.frames, plane);
                let frame_count = frames_u8.len();
                for (offset, bytes) in frames_u8.into_iter().enumerate() {
                    let global = chunk.first_frame + offset;
                    if global >= target {
                        break;
                    }
                    if offset + 1 == frame_count || global + 1 == target {
                        last_frame = Some(bytes.clone());
                    }
                    push(VideoChunk {
                        index: global,
                        bytes,
                    })?;
                    pushed += 1;
                }
                actual += chunk.frames;
                Ok(())
            });
        if non_finite > 0 {
            return Err(Error::tensor(
                "解码视频",
                format!("含 {non_finite} 个非有限值"),
            ));
        }
        result?;
        if actual == 0 {
            return Err(Error::shape("视频解码产出 0 帧"));
        }
        self.frames_padded = target as isize - actual as isize;
        if pushed < target {
            // 补齐 = 复制最后一个解码帧（与同步路径同语义）。
            let last = last_frame
                .clone()
                .ok_or_else(|| Error::shape("视频解码无已推帧，不能补齐"))?;
            for index in pushed..target {
                push(VideoChunk {
                    index,
                    bytes: last.clone(),
                })?;
            }
        }
        self.frames_actual = target;
        self.resources.release_all();
        Ok(())
    }

    /// 逐片视频解码。
    fn decode_video_target(
        decoder: Option<&mut (dyn VideoDecoding + 'static)>,
        host: &VideoDecoder,
        latent: &[f32],
        shape: [usize; 4],
        on_chunk: &mut dyn FnMut(DecodedVideoChunk) -> Result<()>,
    ) -> Result<usize> {
        if let Some(decoder) = decoder {
            return decoder.decode_each_chunk(latent, shape, on_chunk);
        }
        // 主机参考：decode_full 输出 [3, F, H, W] f32 [0, 1] 作单片移交。
        let frames = host.decode_full(latent, shape)?;
        let total = frames.frame_count();
        let mut planes = Vec::with_capacity(frames.as_slice().len());
        planes.extend_from_slice(frames.as_slice());
        on_chunk(DecodedVideoChunk {
            first_frame: 0,
            frames: total,
            planes,
        })?;
        Ok(total)
    }

    /// 解码片 `[3, frames, H, W]` f32 [0, 1] → 逐帧 u8 交错 `[H, W, 3]`
    ///（与同步路径同一量化：`round(clamp(v,0,1)·255)`）。
    fn chunk_to_u8_frames(planes: &[f32], frames: usize, plane: usize) -> Vec<Vec<u8>> {
        let quant = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let mut out: Vec<Vec<u8>> = (0..frames).map(|_| Vec::new()).collect();
        // 每帧独立读取通道优先平面并写交错 RGB24；GPU 下一片提交前由
        // CPU 多核并行完成，避免单线程逐像素阻塞。
        std::thread::scope(|scope| {
            for (frame, slot) in out.iter_mut().enumerate() {
                scope.spawn(move || {
                    let r = &planes[frame * plane..(frame + 1) * plane];
                    let g = &planes[(frames + frame) * plane..(frames + frame + 1) * plane];
                    let b = &planes[(2 * frames + frame) * plane..(2 * frames + frame + 1) * plane];
                    let mut bytes = vec![0u8; plane * 3];
                    for (pixel, ((&rv, &gv), &bv)) in
                        r.iter().zip(g.iter()).zip(b.iter()).enumerate()
                    {
                        let at = pixel * 3;
                        bytes[at] = quant(rv);
                        bytes[at + 1] = quant(gv);
                        bytes[at + 2] = quant(bv);
                    }
                    *slot = bytes;
                });
            }
        });
        out
    }

    // ---------------- DecodeAudio ----------------

    fn decode_audio_target(&mut self, latent: &[f32], shape: [usize; 3]) -> Result<AudioWaveform> {
        #[cfg(feature = "sm70")]
        if let Some((device, segment)) = self.staged_vae {
            // 局部会话在返回时释放；批量请求间不缓存 VAE（同视频解码）。
            return self
                .config
                .audio_decoder
                .as_ref()
                .ok_or_else(|| Error::spec("该模式未配置 audio_decoder"))?
                .upload(device)?
                .decode_segmented(latent, shape, segment);
        }
        match self.gpu_audio_decoder.as_deref_mut() {
            Some(decoder) => decoder.decode(latent, shape),
            None => self
                .config
                .audio_decoder
                .as_ref()
                .ok_or_else(|| Error::spec("该模式未配置 audio_decoder"))?
                .decode(latent, shape),
        }
    }

    fn run_decode_audio(&mut self) -> Result<()> {
        let (latent, shape) = self
            .target_audio
            .clone()
            .ok_or_else(|| Error::spec("DecodeAudio 前缺少 Sample 交接产物"))?;
        // GPU 解码后端优先，否则主机参考。
        let waveform = self.decode_audio_target(&latent, shape)?;
        require_finite("解码音频", waveform.as_slice())?;
        let actual = waveform.shape()[1];
        // 目标样本数 = T_a × 解码率（生产解码率 800 即 32 kHz）。
        let target = self.request.grid.audio_t * self.config.audio_samples_per_latent;
        self.samples_padded = target as isize - actual as isize;
        let target = target.min(actual);
        self.audio_samples = target;
        // PCM 分段入队（有界队列；时间戳 = 起始样本索引）。
        // 段长取 ⌈样本/容量⌉，保证段数 ≤ 容量（不触发有界队列拒绝）。
        let chunk_samples = target.div_ceil(self.config.mux_pcm_capacity).max(1);
        // 异步封装挂接时：PCM 段推入有界队列
        // 封装在 Mux 阶段 finish——「音频完成后再封装」）。
        if self.async_mux.is_some() {
            return self.decode_audio_async(&waveform, target, chunk_samples);
        }
        let mut cursor = 0usize;
        while cursor < target {
            let count = chunk_samples.min(target - cursor);
            let mut bytes = Vec::with_capacity(count * 4);
            for sample in 0..count {
                for side in 0..2 {
                    let value = waveform.channel(side)[cursor + sample];
                    let value = (value.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            self.muxer.push_pcm(PcmChunk {
                start_sample: cursor,
                bytes,
            })?;
            cursor += count;
        }
        self.resources.release_all();
        Ok(())
    }

    /// PCM 段推入异步封装有界队列。
    ///
    /// 计划样本数 = `grid.audio_t × 解码率`（`with_async_mux` 固定）；实际
    /// 解码短于计划时以静音（零）补齐到计划长度（`samples_padded < 0`
    /// 已在上游记录），长于计划时截断（与同步路径 `min` 语义一致）。
    fn decode_audio_async(
        &mut self,
        waveform: &AudioWaveform,
        target: usize,
        chunk_samples: usize,
    ) -> Result<()> {
        let mut pipeline = self
            .async_mux
            .take()
            .ok_or_else(|| Error::spec("异步封装流水丢失（内部错误）"))?;
        let result = (|| -> Result<()> {
            let plan_samples = pipeline.config().plan.samples;
            let real = target.min(plan_samples);
            let mut cursor = 0usize;
            while cursor < real {
                let count = chunk_samples.min(real - cursor);
                let mut bytes = Vec::with_capacity(count * 4);
                for sample in 0..count {
                    for side in 0..2 {
                        let value = waveform.channel(side)[cursor + sample];
                        let value = (value.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
                pipeline.push_pcm(PcmChunk {
                    start_sample: cursor,
                    bytes,
                })?;
                cursor += count;
            }
            if plan_samples > real {
                // 静音补齐（双声道 s16le 零值）。
                while cursor < plan_samples {
                    let count = chunk_samples.min(plan_samples - cursor);
                    pipeline.push_pcm(PcmChunk {
                        start_sample: cursor,
                        bytes: vec![0u8; count * 4],
                    })?;
                    cursor += count;
                }
            }
            Ok(())
        })();
        self.async_mux = Some(pipeline);
        result?;
        self.resources.release_all();
        Ok(())
    }
    // ---------------- Mux ----------------

    fn mux_video_only(&mut self, overwrite: bool) -> Result<()> {
        let raw = self
            .silent_raw
            .take()
            .ok_or_else(|| Error::spec("缺少视频原始帧"))?;
        let output = self.request.output_abs();
        let tmp = output.with_extension(format!("{}.tmp.mp4", std::process::id()));
        std::fs::File::create_new(&tmp).map_err(|e| Error::io(e.to_string()))?;
        self.resources.register_temp(tmp.clone());
        let size = format!("{}x{}", self.request.width, self.request.height);
        let args = [
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &size,
            "-framerate",
            "24",
            "-i",
            &raw.to_string_lossy(),
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            &tmp.to_string_lossy(),
        ]
        .map(String::from);
        let tool = &self.config.tool;
        tool.run(&tool.ffmpeg, &args)?;
        let args = [
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,nb_read_frames",
            "-of",
            "csv=p=0",
            &tmp.to_string_lossy(),
        ]
        .map(String::from);
        let (probe, _) = tool.run(&tool.ffprobe, &args)?;
        if String::from_utf8_lossy(&probe).trim()
            != format!(
                "{},{},{}",
                self.request.width, self.request.height, self.request.grid.frames
            )
        {
            return Err(Error::spec(format!(
                "视频帧或尺寸不符：{}",
                String::from_utf8_lossy(&probe)
            )));
        }
        if overwrite {
            std::fs::rename(&tmp, &output)
        } else {
            std::fs::hard_link(&tmp, &output)
        }
        .map_err(|e| Error::io(e.to_string()))?;
        self.resources.clear_temp_files();
        self.resources.release_all();
        Ok(())
    }

    fn run_mux(&mut self) -> Result<()> {
        if let Some(overwrite) = self.silent {
            return self.mux_video_only(overwrite);
        }
        // 异步封装挂接时：工作线程 drain + 写临时流 + FFmpeg + probe +
        // 原子改名（计划由 `with_async_mux` 固定）；否则同步 Muxer 路径。
        let (plan, report) = if let Some(pipeline) = self.async_mux.take() {
            let plan = pipeline.config().plan.clone();
            let report = pipeline.finish()?;
            (plan, report)
        } else {
            let plan = MuxPlan {
                video_raw: self.next_temp_path(".vraw"),
                pcm_raw: self.next_temp_path(".praw"),
                width: self.request.width,
                height: self.request.height,
                frames: self.request.grid.frames,
                samples: self.audio_samples,
                out_mp4: self.request.output_abs(),
                out_wav: self
                    .config
                    .save_wav
                    .then(|| self.request.output_abs().with_extension("wav")),
            };
            self.resources.register_temp(plan.video_raw.clone());
            self.resources.register_temp(plan.pcm_raw.clone());
            let report = self.muxer.run(&plan)?;
            (plan, report)
        };
        if let Some(wav) = report.wav {
            self.wav_output = Some(wav);
        }
        // 后检查：probe 实测帧数/画布/音轨长度已按 plan 验证（Muxer 内部
        // validate_probe），此处再对账一次（防御性）。
        if report.probe.video_frames != plan.frames
            || (report.probe.video_width, report.probe.video_height) != (plan.width, plan.height)
        {
            return Err(Error::spec("Mux 后检查：probe 实测与计划不符"));
        }
        self.resources.release_all();
        Ok(())
    }
}

/// 提示词 prepared 序列化（Prompt 槽位缓存值）。
#[derive(Clone, Debug)]
struct PreparedPromptBytes {
    inner: crate::pipeline::prompt::PreparedPrompt,
}

impl PreparedPromptBytes {
    fn to_bytes(prepared: &crate::pipeline::prompt::PreparedPrompt) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(prepared.token_count as u64).to_le_bytes());
        for id in &prepared.ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        for tag in &prepared.tags {
            out.push(tag.as_usize() as u8);
        }
        for [t, h, w] in &prepared.positions {
            out.extend_from_slice(&(*t as u64).to_le_bytes());
            out.extend_from_slice(&(*h as u64).to_le_bytes());
            out.extend_from_slice(&(*w as u64).to_le_bytes());
        }
        // block_times 数量（u32，与 from_bytes 的约定一致）。
        out.extend_from_slice(&(prepared.block_times.len() as u32).to_le_bytes());
        for seconds in &prepared.block_times {
            out.extend_from_slice(&seconds.to_bits().to_le_bytes());
        }
        // digests 数量（u64）；每项 = u32LE grid.height + u32LE grid.width
        // + u32LE frames + u8 has_soundtrack + u64LE content。
        out.extend_from_slice(&(prepared.digests.len() as u64).to_le_bytes());
        for digest in &prepared.digests {
            out.extend_from_slice(&(digest.grid.height as u32).to_le_bytes());
            out.extend_from_slice(&(digest.grid.width as u32).to_le_bytes());
            out.extend_from_slice(&(digest.frames as u32).to_le_bytes());
            out.push(digest.has_soundtrack as u8);
            out.extend_from_slice(&digest.content.to_le_bytes());
        }
        out.push(prepared.deepstack.len() as u8);
        out.extend(f32_to_bytes(&prepared.vision));
        for level in &prepared.deepstack {
            out.extend(f32_to_bytes(level));
        }
        out
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut cursor = 0usize;
        let mut take = |count: usize| -> Result<&[u8]> {
            let end = cursor
                .checked_add(count)
                .ok_or_else(|| Error::spec("prepared 缓存越界"))?;
            if end > bytes.len() {
                return Err(Error::spec("prepared 缓存越界"));
            }
            let slice = &bytes[cursor..end];
            cursor = end;
            Ok(slice)
        };
        let token_count = u64::from_le_bytes(
            take(8)?
                .try_into()
                .map_err(|_| Error::spec("prepared 缓存损坏"))?,
        ) as usize;
        let ids: Vec<u32> = (0..token_count)
            .map(|_| {
                let chunk = take(4)?;
                Ok(u32::from_le_bytes(
                    chunk
                        .try_into()
                        .map_err(|_| Error::spec("prepared 缓存损坏"))?,
                ))
            })
            .collect::<Result<_>>()?;
        let tags: Vec<Tag> = (0..token_count)
            .map(|_| {
                let slice = take(1)?;
                let byte = slice[0];
                match byte {
                    0 => Ok(Tag::Vision),
                    1 => Ok(Tag::Text),
                    2 => Ok(Tag::Audio),
                    _ => Err(Error::spec("prepared 缓存标签越界")),
                }
            })
            .collect::<Result<_>>()?;
        let positions: Vec<[usize; 3]> = (0..token_count)
            .map(|_| {
                let t = u64::from_le_bytes(
                    take(8)?
                        .try_into()
                        .map_err(|_| Error::spec("prepared 缓存损坏"))?,
                ) as usize;
                let h = u64::from_le_bytes(
                    take(8)?
                        .try_into()
                        .map_err(|_| Error::spec("prepared 缓存损坏"))?,
                ) as usize;
                let w = u64::from_le_bytes(
                    take(8)?
                        .try_into()
                        .map_err(|_| Error::spec("prepared 缓存损坏"))?,
                ) as usize;
                Ok([t, h, w])
            })
            .collect::<Result<_>>()?;
        // block_times 数量（u32，to_bytes 约定）；视觉特征占尾部剩余。
        let block_count = u32::from_le_bytes(
            take(4)?
                .try_into()
                .map_err(|_| Error::spec("prepared 缓存损坏"))?,
        ) as usize;
        let mut block_times = Vec::with_capacity(block_count);
        for _ in 0..block_count {
            let bits = u32::from_le_bytes(
                take(4)?
                    .try_into()
                    .map_err(|_| Error::spec("prepared 缓存损坏"))?,
            );
            block_times.push(f32::from_bits(bits));
        }
        // digests 数量（u64，to_bytes 约定）；每项 21 字节，越界即报错。
        let digest_count = u64::from_le_bytes(
            take(8)?
                .try_into()
                .map_err(|_| Error::spec("prepared 缓存损坏"))?,
        ) as usize;
        let mut digests = Vec::with_capacity(digest_count);
        for _ in 0..digest_count {
            let grid_height = u32::from_le_bytes(
                take(4)?
                    .try_into()
                    .map_err(|_| Error::spec("prepared 缓存损坏"))?,
            ) as usize;
            let grid_width = u32::from_le_bytes(
                take(4)?
                    .try_into()
                    .map_err(|_| Error::spec("prepared 缓存损坏"))?,
            ) as usize;
            let frames = u32::from_le_bytes(
                take(4)?
                    .try_into()
                    .map_err(|_| Error::spec("prepared 缓存损坏"))?,
            ) as usize;
            let has_soundtrack = take(1)?[0] != 0;
            let content = u64::from_le_bytes(
                take(8)?
                    .try_into()
                    .map_err(|_| Error::spec("prepared 缓存损坏"))?,
            );
            digests.push(crate::pipeline::prompt::MaterialDigest {
                grid: crate::text::display::VisionGrid {
                    height: grid_height,
                    width: grid_width,
                },
                frames,
                has_soundtrack,
                content,
            });
        }
        let levels = take(1)?[0] as usize;
        let data = &bytes[cursor..];
        if !matches!(levels, 0 | 3)
            || data.len() % (4 * (levels + 1)) != 0
            || (levels > 0 && data.is_empty())
        {
            return Err(Error::shape("视觉特征缓存损坏"));
        }
        let size = data.len() / (levels + 1);
        let vision = f32_from_bytes(&data[..size])?;
        let deepstack = (1..=levels)
            .map(|i| f32_from_bytes(&data[i * size..(i + 1) * size]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            inner: crate::pipeline::prompt::PreparedPrompt {
                token_count,
                ids,
                tags,
                positions,
                block_times,
                vision,
                deepstack,
                digests,
            },
        })
    }
}

/// latent 缓存字节（4 字节维度前缀 + f32 值）。
fn latent_cache_bytes(shape: &[usize], latent: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for dimension in shape {
        out.extend_from_slice(&(*dimension as u32).to_le_bytes());
    }
    out.extend(f32_to_bytes(latent));
    out
}

fn require_finite(name: &str, values: &[f32]) -> Result<()> {
    let bad = values.iter().filter(|value| !value.is_finite()).count();
    if bad > 0 {
        return Err(Error::tensor(name, format!("含 {bad} 个非有限值")));
    }
    Ok(())
}

#[cfg(test)]
mod artifact_tests {
    #[test]
    fn prepared_visual_cache_preserves_deepstack() {
        use super::{PreparedPromptBytes, Tag};
        let prompt = crate::pipeline::prompt::PreparedPrompt {
            token_count: 1,
            ids: vec![crate::text::bpe::IMAGE_PAD],
            tags: vec![Tag::Vision],
            positions: vec![[1, 2, 3]],
            block_times: vec![0.25],
            vision: vec![1., 2.],
            deepstack: vec![vec![3., 4.], vec![5., 6.], vec![7., 8.]],
            digests: Vec::new(),
        };
        let mut bytes = PreparedPromptBytes::to_bytes(&prompt);
        let decoded = PreparedPromptBytes::from_bytes(&bytes).unwrap().inner;
        assert_eq!(decoded.vision, prompt.vision);
        assert_eq!(decoded.deepstack, prompt.deepstack);
        bytes.pop();
        assert!(PreparedPromptBytes::from_bytes(&bytes).is_err());
    }

    #[test]
    fn prepared_bytes_roundtrip_preserves_digests() {
        use super::PreparedPromptBytes;
        use crate::pipeline::prompt::MaterialDigest;
        use crate::text::Tag;
        use crate::text::display::VisionGrid;
        let prompt = crate::pipeline::prompt::PreparedPrompt {
            token_count: 1,
            ids: vec![crate::text::bpe::IMAGE_PAD],
            tags: vec![Tag::Vision],
            positions: vec![[1, 2, 3]],
            block_times: vec![],
            vision: vec![1.],
            deepstack: Vec::new(),
            digests: vec![
                MaterialDigest {
                    grid: VisionGrid {
                        height: 2,
                        width: 3,
                    },
                    frames: 1,
                    has_soundtrack: false,
                    content: 0xABCD,
                },
                MaterialDigest {
                    grid: VisionGrid {
                        height: 4,
                        width: 5,
                    },
                    frames: 17,
                    has_soundtrack: true,
                    content: 0x12345678,
                },
            ],
        };
        let bytes = PreparedPromptBytes::to_bytes(&prompt);
        let decoded = PreparedPromptBytes::from_bytes(&bytes).unwrap().inner;
        assert_eq!(decoded.digests, prompt.digests);
        assert_eq!(decoded.ids, prompt.ids);
        assert_eq!(decoded.tags, prompt.tags);
        assert_eq!(decoded.positions, prompt.positions);
        assert_eq!(decoded.block_times, prompt.block_times);
        assert_eq!(decoded.vision, prompt.vision);
        assert_eq!(decoded.deepstack, prompt.deepstack);
        assert_eq!(decoded.token_count, prompt.token_count);
        // 截断 digests 段（首项只剩 17/21 字节）→ 越界报错。
        let prefix_len = PreparedPromptBytes::to_bytes(&crate::pipeline::prompt::PreparedPrompt {
            digests: Vec::new(),
            ..prompt.clone()
        })
        .len();
        let truncated = &bytes[..prefix_len + 8 + 17];
        assert!(PreparedPromptBytes::from_bytes(truncated).is_err());
    }
    use super::Executor;

    #[test]
    fn parallel_chunk_rgb_matches_scalar_quantization() {
        let (frames, plane) = (7usize, 17usize);
        let planes: Vec<f32> = (0..3 * frames * plane)
            .map(|i| {
                let raw = ((i * 37) % 131) as f32 / 100.0 - 0.15;
                raw
            })
            .collect();
        let got = Executor::chunk_to_u8_frames(&planes, frames, plane);
        assert_eq!(got.len(), frames);
        for frame in 0..frames {
            let mut expected = Vec::with_capacity(plane * 3);
            for pixel in 0..plane {
                for channel in 0..3 {
                    let value = planes[(channel * frames + frame) * plane + pixel];
                    expected.push((value.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            }
            assert_eq!(got[frame], expected, "frame {frame}");
        }
    }
}
