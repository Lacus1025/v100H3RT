//! GPU 生成执行器（sm70）：生成状态机 → 四卡引擎 + GPU VAE + 异步封装。
//!
//! - [`GpuSampler`]：在 [`engine::Engine`] 上实现 [`execute::Sampler`]——
//!   引擎在首次 `refiner_artifact` 调用时惰性建立（需要 Prompt 阶段的
//!   context；refiner 于 build 执行一次，设备文本态读回返回）；每步走
//!   `Engine::step_once`（latent 上传 → Step → 锁步 SUM → 速度收齐 +
//!   全 rank 位同校验）；主机侧 Euler 留在执行器；
//!   多素材参考在 refiner 前打包，分窗按子网格建引擎，同形状复用；
//! - [`build_gpu_executor`]：生产 generate 可调用入口——DiT 从权重头推导
//!   规格 + TP4 分片计划（不兼容报原因）+ GPU VAE（h3 登记结构；统计从
//!   权重文件 `latents_mean/std` 读）+ 可选异步封装；缺外部权重报
//!   带路径错误，不替代。
//!
//! 约束（与项目总约束一致）：
//! - 仅 FP16 数据路径，FP32 内部累加；无生产 CPU 回退；
//! - 不检查 / 不终止 / 不驱逐其他用户 GPU 进程；`CUDA_VISIBLE_DEVICES`
//!   由调用方传（DiT 四卡 = 逻辑 rank 0..3；VAE 用
//!   [`GpuGenerateOptions::vae_device_id`]，视频 TP4 根卡须为 0）；
//! - 生产路径需要四卡都持有本 rank 的 TP4 数据与通信组。

use std::path::{Path, PathBuf};

use crate::config::ModelSpec;
use crate::engine::Engine;
use crate::error::{Error, Result};
use crate::media::tool::FfmpegTool;
use crate::pipeline::execute::{
    Executor, ExecutorConfig, GenerateRequest, SampleState, Sampler, TurboSpec, f32_fingerprint,
};
use crate::pipeline::prompt::PromptHost;
use crate::sampler::turbo::{DEFAULT_SHIFT_AUDIO, DEFAULT_SHIFT_VIDEO};
use crate::vae::audio::{AudioDecoder, AudioDecoderConfig, AudioDecoderWeights};
use crate::vae::latent::{LatentStats, SAMPLES_PER_LATENT_FRAME};
use crate::vae::video::{VideoDecoder, VideoDecoderConfig, VideoDecoderWeights};
use crate::weights::budget::Budget;
use crate::weights::header::Index;
use crate::weights::shard::ShardPlan;

/// Ref2VA 8步生产路径的默认蒸馏适配器（catalog 已登记）。
/// 显式 `turbo` 仍优先；省略时 Ref2VA+8步自动挂载该 LoRA，强度 1.0。
pub const DEFAULT_REF8V11_LORA: &str =
    "loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors";

/// 只构建生产同款 DiT 四卡引擎（含权重装载、LoRA 融合包解析与 refiner），
/// 不执行采样；返回构建墙钟毫秒。供 `profile_step --load-only` 使用。
#[cfg(feature = "sm70")]
pub fn profile_dit_load(
    request: &GenerateRequest,
    catalog_root: &Path,
    lora_catalog: &Path,
) -> Result<f64> {
    let dit_path = catalog_root.join(request.models.dit.as_str());
    let index = Index::open(&dit_path)?;
    let spec = ModelSpec::from_header(&index)?;
    spec.check_sample()?;
    let plan = ShardPlan::build(&index, &spec)?;
    let grid = request.grid;
    let video_shape = [
        spec.video_channels,
        grid.video_t,
        request.height / 16,
        request.width / 16,
    ];
    let audio_shape = [spec.audio_channels, 2, grid.audio_t];
    let context = vec![0.0f32; 32 * spec.text_dim];
    let video = vec![0.0f32; video_shape.iter().product::<usize>()];
    let audio = vec![0.0f32; audio_shape.iter().product::<usize>()];
    let effective_turbo = request.turbo.clone().or_else(|| {
        (request.family == crate::pipeline::Family::Ref2va && request.steps == 8).then_some(
            TurboSpec {
                path: DEFAULT_REF8V11_LORA.to_owned(),
                strength: 1.0,
            },
        )
    });
    let mut mount = None;
    if let Some(turbo) = &effective_turbo {
        let catalog = crate::lora::parse::Catalog::load(lora_catalog)?;
        request.validate_turbo(&catalog)?;
        let adapter = Index::open(&catalog_root.join(&turbo.path))?;
        let dims = crate::lora::fuse::ShardSpec::new(spec.hidden, spec.inner, spec.ffn)?;
        let meta = crate::lora::parse::AdapterMeta::open(&adapter, &catalog, &turbo.path, &dims)?;
        let preset = match (meta.family(), meta.steps()) {
            (crate::pipeline::Family::Ref2va, 8) => crate::lora::Turbo::Ref8V11,
            _ => return Err(Error::spec("GPU生成仅接入已登记的8步Turbo适配器")),
        };
        preset.validate(request.family, request.steps)?;
        meta.validate(request.family, preset)?;
        mount = Some(std::sync::Arc::new(crate::lora::gpu::Mount {
            meta,
            dims,
            strength: turbo.strength,
        }));
    }
    let start = std::time::Instant::now();
    let engine = Engine::with_mount(
        &index,
        &plan,
        &context,
        &video,
        video_shape,
        &audio,
        audio_shape,
        DEFAULT_SHIFT_VIDEO,
        DEFAULT_SHIFT_AUDIO,
        &Default::default(),
        mount,
        None,
    )?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    drop(engine);
    Ok(ms)
}

/// GPU 采样器：四卡引擎逐步驱动。
///
/// 所有权：构造时移入规格/分片计划/形状/shift；引擎惰性建立后独占。
/// 错误条件：见 [`Sampler`] 各方法与 `build_engine`。
pub struct GpuSampler {
    spec: ModelSpec,
    index_path: String,
    plan: ShardPlan,
    video_shape: [usize; 4],
    audio_shape: [usize; 3],
    shift_video: f32,
    shift_audio: f32,
    /// 引擎（首次 `refiner_artifact` 时建立）。
    engine: Option<Engine>,
    /// 当前引擎请求建立时的形状（用于批量切换请求时判断是否需重建请求工作区）。
    engine_video_shape: Option<[usize; 4]>,
    engine_audio_shape: Option<[usize; 3]>,
    prefix: Option<std::sync::Arc<crate::dit::tp4::Prefix>>,
    mount: Option<std::sync::Arc<crate::lora::gpu::Mount>>,
    /// build 时 context 指纹（None = 未建引擎）。
    context_fingerprint: Option<u64>,
    /// refiner 缓存。
    cached_refiner: Option<(u64, Vec<f32>)>,
    /// 当前引擎请求已成功完成，下一次 `refiner_artifact` 需切换到新请求。
    request_finished: bool,
}

impl GpuSampler {
    /// 构造（无设备操作；仅校验形状/规格一致性）。
    ///
    /// `index`/`plan` 来自调用方的 DiT 权重头推导与 `ShardPlan::build`；
    /// 引擎在首次 `refiner_artifact(context)` 时建立（需要 Prompt 阶段的
    /// context——refiner 于 build 执行一次并烘焙进设备）。
    ///
    /// 错误条件：latent 形状含 0 维或通道与规格不符（Shape）。
    pub fn new(
        index: &Index,
        plan: &ShardPlan,
        spec: &ModelSpec,
        video_shape: [usize; 4],
        audio_shape: [usize; 3],
        shift_video: f32,
        shift_audio: f32,
    ) -> Result<Self> {
        if spec.video_channels != video_shape[0] {
            return Err(Error::shape(format!(
                "video_shape 通道 {} ≠ spec video_channels {}",
                video_shape[0], spec.video_channels
            )));
        }
        if spec.audio_channels != audio_shape[0] {
            return Err(Error::shape(format!(
                "audio_shape 通道 {} ≠ spec audio_channels {}",
                audio_shape[0], spec.audio_channels
            )));
        }
        if video_shape.iter().any(|&dimension| dimension == 0)
            || audio_shape.iter().any(|&dimension| dimension == 0)
        {
            return Err(Error::shape(format!(
                "latent 形状不能含 0 维（视频 {:?}、音频 {:?}）",
                video_shape, audio_shape
            )));
        }
        Ok(Self {
            spec: spec.clone(),
            index_path: index.path().display().to_string(),
            plan: plan.clone(),
            video_shape,
            audio_shape,
            shift_video,
            shift_audio,
            engine: None,
            engine_video_shape: None,
            engine_audio_shape: None,
            prefix: None,
            mount: None,
            context_fingerprint: None,
            cached_refiner: None,
            request_finished: false,
        })
    }

    /// 建立引擎（`refiner_artifact` 内）：占位 latent（全零；首步由执行器
    /// 的实际噪声 latent 经 `step_once` 的 `WriteLatent` 覆盖，build 只作
    /// 形状校验）+ context（refiner build 段执行）。
    fn build_engine(&mut self, context: &[f32]) -> Result<()> {
        let zero_video = vec![0.0f32; self.video_shape.iter().product::<usize>()];
        let zero_audio = vec![0.0f32; self.audio_shape.iter().product::<usize>()];
        let start = std::time::Instant::now();
        let reused = self.engine.is_some();
        if let Some(engine) = self.engine.as_mut() {
            // 保留四卡已上传权重，只重建通信组、Prefix 工作区与 refiner。
            engine.reuse_for_request(
                self.prefix.clone(),
                context,
                &zero_video,
                self.video_shape,
                &zero_audio,
                self.audio_shape,
                self.shift_video,
                self.shift_audio,
            )?;
        } else {
            let index = Index::open(Path::new(&self.index_path))?;
            let engine = Engine::with_mount(
                &index,
                &self.plan,
                context,
                &zero_video,
                self.video_shape,
                &zero_audio,
                self.audio_shape,
                self.shift_video,
                self.shift_audio,
                &Default::default(),
                self.mount.clone(),
                self.prefix.clone(),
            )?;
            self.engine = Some(engine);
        }
        if reused {
            eprintln!(
                "子项计时 DiT复用已装载权重与refiner重建 {:.3} s",
                start.elapsed().as_secs_f64()
            );
        } else {
            eprintln!(
                "子项计时 DiT加载与refiner {:.3} s",
                start.elapsed().as_secs_f64()
            );
        }
        self.engine_video_shape = Some(self.video_shape);
        self.engine_audio_shape = Some(self.audio_shape);
        self.request_finished = false;
        Ok(())
    }
}

impl Sampler for GpuSampler {
    fn configure_request_shapes(
        &mut self,
        video_shape: [usize; 4],
        audio_shape: [usize; 3],
    ) -> Result<()> {
        if video_shape[0] != self.spec.video_channels {
            return Err(Error::shape(format!(
                "video_shape 通道 {} ≠ spec video_channels {}",
                video_shape[0], self.spec.video_channels
            )));
        }
        if audio_shape[0] != self.spec.audio_channels {
            return Err(Error::shape(format!(
                "audio_shape 通道 {} ≠ spec audio_channels {}",
                audio_shape[0], self.spec.audio_channels
            )));
        }
        if video_shape.iter().any(|&dimension| dimension == 0)
            || audio_shape.iter().any(|&dimension| dimension == 0)
        {
            return Err(Error::shape(format!(
                "latent 形状不能含 0 维（视频 {video_shape:?}、音频 {audio_shape:?}）"
            )));
        }
        self.video_shape = video_shape;
        self.audio_shape = audio_shape;
        Ok(())
    }

    fn prepare_conditions(
        &mut self,
        views: &[crate::pipeline::execute::ConditionView<'_>],
        keys: &[crate::dit::layout::KeyframeShape],
        refs: &[crate::dit::layout::ReferenceShape],
        tags: &[crate::text::Tag],
        seed: u64,
    ) -> Result<()> {
        use crate::dit::{patch, timestep::VIDEO_CONDITION_TIMESTEP as aug};
        if views.len() != keys.len() + refs.len() {
            return Err(Error::shape("条件数量与网格数不符"));
        }
        if views.is_empty() {
            // T2VA 的干净前缀；批量切到无条件请求时不能沿用上一请求的
            // 参考素材 Prefix。
            self.prefix = None;
            return Ok(());
        }
        let mut rows = Vec::new();
        for view in views {
            if let Some((data, shape)) = view.video {
                super::execute::check_latent_shape("视频条件", data, &shape)?;
                if shape[0] != self.spec.video_channels
                    || shape.contains(&0)
                    || shape[2] % 2 != 0
                    || shape[3] % 2 != 0
                {
                    return Err(Error::shape("视频条件通道或网格不符"));
                }
            }
            if let Some((data, shape)) = view.audio {
                super::execute::check_latent_shape("音频条件", data, &shape)?;
                if shape[0] != self.spec.audio_channels || shape[1] != 2 || shape[2] == 0 {
                    return Err(Error::shape("音频条件通道或帧数不符"));
                }
            }
            let audio = view
                .audio
                .map(|(x, [c, s, t])| patch::pack_audio(x, c, s, t))
                .unwrap_or_default();
            let mut video = view
                .video
                .map(|(x, [c, t, h, w])| patch::pack_video(x, c, t, h, w))
                .unwrap_or_default();
            let mut rng = crate::pipeline::execute::SplitMix64::new(seed);
            for x in &mut video {
                *x = aug * *x + (1. - aug) * rng.next_normal();
            }
            rows.push((audio, video));
        }
        self.prefix = Some(std::sync::Arc::new(crate::dit::tp4::Prefix {
            keys: keys.to_vec(),
            refs: refs.to_vec(),
            tags: tags.to_vec(),
            rows,
        }));
        Ok(())
    }
    fn set_window_shape(&mut self, video_t: usize, audio_t: usize) {
        self.video_shape[1] = video_t;
        self.audio_shape[2] = audio_t;
    }
    fn step(&mut self, sigma: f32, state: &SampleState<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        if state.conditions.len() != self.prefix.as_ref().map_or(0, |p| p.rows.len()) {
            return Err(Error::shape("采样条件与引擎不符"));
        }
        let context_fingerprint = self.context_fingerprint.ok_or_else(|| {
            Error::other("GpuSampler 引擎未建立（须先调用 refiner_artifact；执行器保证该顺序）")
        })?;
        if f32_fingerprint(state.context) != context_fingerprint {
            return Err(Error::spec(
                "step context 与引擎 build 时 context 不符（refiner 已按 build 时 context 烘焙）",
            ));
        }
        // 全局音频边界按 5/3 取整，相邻窗可能相差一个音频时间点。禁止补零改变注意力。
        if state.audio_shape != self.audio_shape
            && state.audio_shape[..2] == self.audio_shape[..2]
            && state.audio_shape[2].abs_diff(self.audio_shape[2]) == 1
        {
            self.engine
                .as_mut()
                .ok_or_else(|| Error::other("缺少分窗引擎"))?
                .next_window(
                    state.context,
                    state.video,
                    state.video_shape,
                    state.audio,
                    state.audio_shape,
                    self.shift_video,
                    self.shift_audio,
                )?;
            self.audio_shape = state.audio_shape;
        }
        if state.video_shape != self.video_shape || state.audio_shape != self.audio_shape {
            return Err(Error::shape("采样形状与分窗引擎不符"));
        }
        if state.refiner.is_none() {
            return Err(Error::spec(
                "GPU 采样器要求 refiner 产物在场（执行器在采样循环前计算；\
                 引擎 build 时已烘焙同一 context 的 refiner，本值仅对账）",
            ));
        }
        let engine = self.engine.as_mut().ok_or_else(|| {
            Error::other("GpuSampler 引擎未建立（须先调用 refiner_artifact；执行器保证该顺序）")
        })?;
        let start = std::time::Instant::now();
        let velocity = engine.step_once(state.video, state.audio, sigma)?;
        eprintln!(
            "DiT 前向（含传输与校验） {:.3} s",
            start.elapsed().as_secs_f64()
        );
        Ok(velocity)
    }

    fn refiner_artifact(&mut self, context: &[f32]) -> Result<Vec<f32>> {
        if self.spec.text_dim == 0 || context.len() % self.spec.text_dim != 0 {
            return Err(Error::shape(format!(
                "context 元素数 {} 不是 text_dim {} 的倍数",
                context.len(),
                self.spec.text_dim
            )));
        }
        let fingerprint = f32_fingerprint(context);
        let shapes_changed = self.engine_video_shape != Some(self.video_shape)
            || self.engine_audio_shape != Some(self.audio_shape);
        let context_changed = self.context_fingerprint != Some(fingerprint);
        let need_new_request =
            self.engine.is_none() || self.request_finished || context_changed || shapes_changed;
        if need_new_request {
            if self.engine.is_some() && !self.request_finished && context_changed {
                return Err(Error::spec(
                    "refiner context 已变化（引擎按旧 context 建立；需新请求重建）",
                ));
            }
            self.build_engine(context)?;
            self.context_fingerprint = Some(fingerprint);
            self.cached_refiner = None;
        } else if let Some((cached_fp, cached)) = &self.cached_refiner {
            if *cached_fp == fingerprint {
                return Ok(cached.clone());
            }
        }
        let engine = self
            .engine
            .as_mut()
            .expect("engine 为 None 时已 build_engine，否则已存在");
        let values = engine.refiner_output()?;
        let expected = context.len() / self.spec.text_dim * self.spec.hidden;
        if values.len() != expected {
            return Err(Error::shape(format!(
                "refiner 文本态长度 {} ≠ context 推导 {}（L × hidden）",
                values.len(),
                expected
            )));
        }
        self.cached_refiner = Some((fingerprint, values.clone()));
        Ok(values)
    }

    fn finish_request(&mut self) -> Result<()> {
        if let Some(engine) = self.engine.as_mut() {
            engine.complete_request()?;
            // 保留四卡已融合权重，释放本请求热缓冲/arena 与 driver 侧
            // live；随后的 VAE 解码（与 DiT 同卡叠加）不与之抢显存。
            engine.release_request_workspace()?;
            self.request_finished = true;
        }
        Ok(())
    }

    fn release_session(&mut self) {
        self.engine = None;
        self.engine_video_shape = None;
        self.engine_audio_shape = None;
        self.prefix = None;
        self.context_fingerprint = None;
        self.cached_refiner = None;
        self.request_finished = false;
    }

    fn spec(&self) -> ModelSpec {
        self.spec.clone()
    }

    fn shifts(&self) -> (f32, f32) {
        (self.shift_video, self.shift_audio)
    }
}

/// 异步封装参数。
#[derive(Clone, Copy, Debug)]
pub struct AsyncMuxOptions {
    /// 在途视频 chunk 容量（> 0）。
    pub video_capacity: usize,
    /// 在途 PCM 段容量（> 0）。
    pub pcm_capacity: usize,
    /// 是否允许覆盖已存在成品（false = 覆盖保护拒绝）。
    pub overwrite: bool,
}

/// GPU 生成选项（生产入口；sm70）。
///
/// 所有权：`prompt_host` 移入执行器配置（保存的提示词路径为 None）；
/// 其余为值。
#[derive(Clone, Debug)]
pub struct GpuGenerateOptions {
    /// 模型相对路径基准（`request.models` 之下）。
    pub catalog_root: PathBuf,
    /// Turbo 登记表（catalog/v100.json）；8 步请求据此校验家族、步数和文件。
    pub lora_catalog: PathBuf,
    /// FFmpeg 工具链（Mux 阶段 / 素材 probe）。
    pub tool: FfmpegTool,
    /// 提示词前端（生产 CLI 用 PromptHost::text_gpu，DiT 消费其 context）；
    /// 保存的提示词路径为 None（不构造文本后端、不需要 backend-config）。
    pub prompt_host: Option<PromptHost>,
    /// VAE 设备 id（须落在调用方 `CUDA_VISIBLE_DEVICES` 可见集合内）。
    pub vae_device_id: i32,
    /// 视频解码 tile 边长（像素；训练尺寸 256，生产默认 288）。
    pub video_tile_size: usize,
    /// 相邻 tile 最小重叠像素数（32）。
    pub video_tile_overlap_min: usize,
    /// 音频解码分段长（latent 帧；生产按显存选，默认 32）。
    pub audio_segment_frames: usize,
    /// 单 rank 显存预算（`BlockBudget::choose` 用户预算）。
    pub user_budget_bytes: usize,
    /// 可选：采样后 latent 输出路径。
    pub save_latent: Option<PathBuf>,
    /// 可选：WAV 输出。
    pub save_wav: bool,
    /// Some(是否覆盖输出) 启用纯视频封装，不加载音频 VAE；与异步音视频封装互斥。
    pub video_only: Option<bool>,
    /// 异步封装（None = 同步 Muxer 路径）。
    pub async_mux: Option<AsyncMuxOptions>,
}

/// 生产 generate 可调用入口（sm70）：请求 → 执行器
///
/// 顺序：
/// 1. 请求解析已校验请求（family 只接受 ref2va、素材上限、几何）；
/// 2. DiT：`Index::open` → `ModelSpec::from_header` → `check_sample` →
///    `ShardPlan::build`（TP4 不兼容报原因）；
/// 3. 目标形状由 `Grid` 导出（与执行器 Sample 阶段布局一致）；
/// 4. GPU VAE（h3 登记结构；统计自权重文件 `latents_mean/std`）；
/// 5. `ExecutorConfig`（主机参考 VAE 与 GPU 后端共用同一份已装载权重，
///    作排错对照的独立稠密路径；`check_model_files = true`）→
///    `Executor::new` → `stage_vae` → 可选 `with_async_mux`。
///
/// 错误条件：模型文件不可读（Io，带路径）；头解析 /
/// 规格 / TP4 不兼容（带诊断）；VAE 权重形状不符 / 统计缺键
///（Shape/MissingKey，带键与路径）；设备会话建立 / 权重上传失败
///（Device，带张量名与字节数）。缺外部权重时报路径，不替代。
pub fn build_gpu_executor(
    request: GenerateRequest,
    options: GpuGenerateOptions,
) -> Result<Executor> {
    // 2) DiT：头 → 规格 → sample 预检 → TP4 分片计划。
    let dit_path = options.catalog_root.join(request.models.dit.as_str());
    let index = Index::open(&dit_path)?;
    let spec = ModelSpec::from_header(&index)?;
    spec.check_sample()?;
    let plan = ShardPlan::build(&index, &spec)?;

    // 3) 目标形状（与执行器 Sample 阶段布局一致）。
    let grid = request.grid;
    let video_shape = [
        spec.video_channels,
        grid.video_t,
        request.height / 16,
        request.width / 16,
    ];
    let audio_shape = [spec.audio_channels, 2, grid.audio_t];
    let mut sampler = GpuSampler::new(
        &index,
        &plan,
        &spec,
        video_shape,
        audio_shape,
        DEFAULT_SHIFT_VIDEO,
        DEFAULT_SHIFT_AUDIO,
    )?;
    let effective_turbo = request.turbo.clone().or_else(|| {
        (request.family == crate::pipeline::Family::Ref2va && request.steps == 8).then_some(
            TurboSpec {
                path: DEFAULT_REF8V11_LORA.to_owned(),
                strength: 1.0,
            },
        )
    });
    if let Some(turbo) = &effective_turbo {
        let catalog = crate::lora::parse::Catalog::load(&options.lora_catalog)?;
        request.validate_turbo(&catalog)?;
        // GPU 生产路径接入的 8 步蒸馏预设：Ref2VA → Ref8 v1.1。
        let adapter = Index::open(&options.catalog_root.join(&turbo.path))?;
        let dims = crate::lora::fuse::ShardSpec::new(spec.hidden, spec.inner, spec.ffn)?;
        let meta = crate::lora::parse::AdapterMeta::open(&adapter, &catalog, &turbo.path, &dims)?;
        // 预设由实际登记的适配器家族/步数选择；默认自动挂载也走同一校验。
        let preset = match (meta.family(), meta.steps()) {
            (crate::pipeline::Family::Ref2va, 8) => crate::lora::Turbo::Ref8V11,
            // 4 步等未接 GPU 执行路径的登记适配器仍显式拒绝。
            _ => return Err(Error::spec("GPU生成仅接入已登记的8步Turbo适配器")),
        };
        preset.validate(request.family, request.steps)?;
        meta.validate(request.family, preset)?;
        sampler.mount = Some(std::sync::Arc::new(crate::lora::gpu::Mount {
            meta,
            dims,
            strength: turbo.strength,
        }));
        eprintln!(
            "Turbo {preset:?}: uniform Euler, shift video={DEFAULT_SHIFT_VIDEO} audio={DEFAULT_SHIFT_AUDIO}, strength={}",
            turbo.strength
        );
    }
    drop(index);

    // 4) GPU VAE（h3 登记结构；统计自权重文件）。
    let video_vae_path = options.catalog_root.join(request.models.video_vae.as_str());
    let video_index = Index::open(&video_vae_path)?;
    let vdec_config = VideoDecoderConfig::h3();
    let vdec_weights = VideoDecoderWeights::from_index(&video_index, &vdec_config)?;
    let vstats = LatentStats::from_index(&video_index, vdec_config.latent_channels)?;

    let mut video_decoder_host = VideoDecoder::new(
        vdec_config,
        vdec_weights,
        vstats.clone(),
        options.video_tile_size,
        options.video_tile_overlap_min,
    )?;

    video_decoder_host.pack = crate::weights::stream_pack::Key::new(
        "vae",
        &format!("tp4:{vdec_config:?}"),
        &video_vae_path,
        None,
    )?;
    drop(video_index);

    let audio_decoder_host = if options.video_only.is_some() {
        None
    } else {
        let audio_vae_path = options.catalog_root.join(request.models.audio_vae.as_str());
        let audio_index = Index::open(&audio_vae_path)?;
        let cfg = AudioDecoderConfig::h3();
        let weights = AudioDecoderWeights::from_index(&audio_index, &cfg)?;
        let stats = LatentStats::from_index(&audio_index, cfg.latent_channels)?;
        Some(AudioDecoder::new(cfg, weights, stats)?)
    };

    // 5) 执行器配置（主机参考 VAE 作对照；预算用分片计划实值）。
    let config = ExecutorConfig {
        catalog_root: options.catalog_root,
        lora_catalog: options.lora_catalog,
        tool: options.tool,
        prompt_host: options.prompt_host,
        video_encoder: None,
        audio_encoder: None,
        video_decoder: video_decoder_host,
        audio_decoder: audio_decoder_host,
        audio_samples_per_latent: SAMPLES_PER_LATENT_FRAME,
        sampler: Box::new(sampler),
        hooks: Box::new(crate::pipeline::execute::MissHooks::default()),
        user_budget_bytes: options.user_budget_bytes,
        // 每卡常驻 = 分片计划实值（FP16 权重字节）；激活 / 通信 / 库工作区
        // 细分未对账，占位 0。
        resident: Budget {
            resident: plan.per_rank_weight_bytes,
            resident_main: plan.per_rank_main_bytes,
            resident_replicated: plan.per_rank_replicated_bytes,
            resident_unclassified: plan.per_rank_unclassified_bytes,
            phases: Vec::new(),
            comm: 0,
            library: 0,
            reserve: 0,
            peak: 0,
            unknown: Vec::new(),
        },
        check_model_files: true,
        save_latent: options.save_latent,
        save_wav: options.save_wav,
        mux_video_capacity: 64,
        mux_pcm_capacity: 16,
    };
    let mut executor = Executor::new(request, config)?;

    // 只在相应解码阶段上传。无条件 T2VA 不创建任何设备编码器。
    executor.stage_vae(options.vae_device_id, options.audio_segment_frames)?;
    if let Some(overwrite) = options.video_only {
        if options.async_mux.is_some() {
            return Err(Error::spec("纯视频模式与音视频异步封装互斥"));
        }
        executor.video_only(overwrite);
    } else if let Some(async_mux) = options.async_mux {
        executor = executor.with_async_mux(
            async_mux.video_capacity,
            async_mux.pcm_capacity,
            async_mux.overwrite,
        )?;
    }
    Ok(executor)
}
