//! inspect、sample 与 generate 命令行入口。
//!
//! - `inspect` 校验权重头与模型规格，并报告 TP4 兼容性；
//! - `sample` 执行显式 latent 输入输出的单步或多步采样；
//! - `generate` 解析请求与素材，按阶段运行文本、VAE、DiT 和媒体封装管线。
//!
//! 默认构建提供主机侧检查与 `--host-reference` 调试路径；生产生成需要
//! `--features sm70`。退出码：成功 0，参数/请求/校验失败 1，执行失败 2。
//! `CUDA_VISIBLE_DEVICES` 由调用方设置，程序不检查、终止或驱逐其他用户进程。

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use v100h3rt::capability::CapabilityReport;
use v100h3rt::config::ModelSpec;
use v100h3rt::config::NORM_EPS;
#[cfg(not(feature = "sm70"))]
use v100h3rt::error::Error;
use v100h3rt::io::Request;
#[cfg(feature = "sm70")]
use v100h3rt::io::write_output;
use v100h3rt::media::tool::FfmpegTool;
use v100h3rt::pipeline::execute::{
    Executor, ExecutorConfig, GenerateRequest, HostReferenceSampler,
};
#[cfg(feature = "sm70")]
use v100h3rt::pipeline::gpu::{AsyncMuxOptions, GpuGenerateOptions, build_gpu_executor};
use v100h3rt::pipeline::prompt::PromptHost;
use v100h3rt::pipeline::prompt_store;
use v100h3rt::pipeline::window::WindowPlan;
use v100h3rt::pipeline::{Family, Reference};
use v100h3rt::text::bpe::{LabelSpec, Tokenizer};
use v100h3rt::text::qwen::{Qwen, QwenConfig};
use v100h3rt::text::vision::{Vision, VisionConfig};
use v100h3rt::text::weights::{WeightSource, load_embeddings, load_qwen, load_vision};
use v100h3rt::vae::audio::{
    AudioDecoder, AudioDecoderConfig, AudioDecoderWeights, AudioEncoder, AudioEncoderConfig,
    AudioEncoderWeights,
};
use v100h3rt::vae::latent::LatentStats;
use v100h3rt::vae::video::{
    EncoderLevel, VideoDecoder, VideoDecoderConfig, VideoDecoderWeights, VideoEncoder,
    VideoEncoderConfig, VideoEncoderWeights,
};
use v100h3rt::weights::budget::Budget;
use v100h3rt::weights::header::Index;
use v100h3rt::weights::shard::{RANKS, ShardPlan};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--version")
        || args.first().map(String::as_str) == Some("-V")
    {
        println!("v100h3rt {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if args.first().map(String::as_str) == Some("--help")
        || args.first().map(String::as_str) == Some("-h")
    {
        print_help();
        return ExitCode::SUCCESS;
    }
    if args
        .get(1)
        .map(|arg| arg == "--help" || arg == "-h")
        .unwrap_or(false)
        && matches!(
            args.first().map(String::as_str),
            Some(
                "inspect"
                    | "sample"
                    | "generate"
                    | "encode-prompt"
                    | "encode-prompts"
                    | "generate-batch"
                    | "capability"
            )
        )
    {
        print_help();
        return ExitCode::SUCCESS;
    }
    match args.first().map(String::as_str) {
        Some("inspect") => run_inspect(&args[1..]),
        Some("sample") => run_sample(&args[1..]),
        Some("generate") => run_generate(&args[1..]),
        Some("encode-prompt") => run_encode(&args[1..]),
        Some("encode-prompts") => run_encode_prompts(&args[1..]),
        Some("generate-batch") => run_generate_batch(&args[1..]),
        Some("capability") => run_capability(),
        _ => {
            print_help();
            ExitCode::FAILURE
        }
    }
}

fn print_help() {
    eprintln!(
        "v100h3rt {} — H3 音视频生成（4×V100 / TP4 / FP16）",
        env!("CARGO_PKG_VERSION")
    );
    eprintln!("用法：");
    eprintln!("  v100h3rt inspect --weights <model.safetensors> [--tokens <T>]");
    eprintln!("  v100h3rt sample  --weights <...> --input <...> --steps <N> --output <...>");
    eprintln!("  v100h3rt generate --model-dir <models> --prompt <文本> --output <out.mp4>");
    eprintln!("        [--width 832] [--height 480] [--frames 81] [--steps 8] [--seed 42]");
    eprintln!(
        "        [--reference-image <png>]... [--image <png>]... [--video <mp4>]... [--audio <wav>]..."
    );
    eprintln!("        [--lora <safetensors>] [--lora-strength 1.0] [--overwrite]");
    eprintln!(
        "        [--budget <bytes>] [--window <max_latent_t>[:overlap]] [--saved-prompt <prompt.safetensors>]"
    );
    eprintln!("  v100h3rt generate --request <request.json> --catalog-root <models>");
    eprintln!("        [--lora-catalog <catalog.json>] [--budget <bytes>] [--host-reference]");
    eprintln!("        [--backend-config <json>] [--ffmpeg <bin>] [--ffprobe <bin>]");
    eprintln!(
        "        [--save-latent <path>] [--save-wav | --video-only] [--overwrite] [--saved-prompt <prompt.safetensors>]"
    );
    eprintln!("  v100h3rt encode-prompt --request <request.json> --catalog-root <models> \\");
    eprintln!("        --backend-config <json> --output <prompt.safetensors>");
    eprintln!("        [--ffmpeg <bin>] [--ffprobe <bin>] [--overwrite] [--host-reference]");
    eprintln!(
        "  v100h3rt encode-prompt --model-dir <models> --prompt <文本> --backend-config <json> \\"
    );
    eprintln!("        --output <prompt.safetensors> [--width 832] [--height 480] [--frames 81]");
    eprintln!(
        "        [--reference-image <png>]... [--image <png>]... [--video <mp4>]... [--audio <wav>]..."
    );
    eprintln!("        [--ffmpeg <bin>] [--ffprobe <bin>] [--overwrite] [--host-reference]");
    eprintln!("  v100h3rt encode-prompts --requests-dir <dir> --output-dir <prompt-bank> \\");
    eprintln!(
        "        --catalog-root <models> --backend-config <json> [--ffmpeg <bin>] [--ffprobe <bin>]"
    );
    eprintln!("        [--overwrite] [--host-reference]");
    eprintln!("  v100h3rt generate-batch --prompt-dir <prompt-bank> --catalog-root <models> \\");
    eprintln!(
        "        [--output-dir <videos>] [--budget <bytes>] [--window <max_latent_t>[:overlap]]"
    );
    eprintln!(
        "        [--lora-catalog <catalog.json>] [--backend-config <json>] [--ffmpeg <bin>] [--ffprobe <bin>]"
    );
    eprintln!("        [--save-wav | --video-only] [--overwrite] [--host-reference]");
    eprintln!("  v100h3rt capability");
    eprintln!("  v100h3rt --help | --version");
    eprintln!(
        "说明：--reference-image 与 --image 均作为 Ref2VA 参考图片；不带任何参考素材时执行纯文生音视频（T2VA）。"
    );
    eprintln!(
        "说明：encode-prompt 只跑提示词链路并保存 context，不加载 DiT/VAE/采样器、不生成视频；"
    );
    eprintln!("默认构建仅 --host-reference 调试路径，sm70 构建走 GPU 提示词链路。");
    eprintln!(
        "说明：generate --saved-prompt <prompt.safetensors> 复用 encode-prompt 的保存结果：\
         跳过文本编码阶段（不加载 Qwen/视觉塔/词嵌入），请求仍负责参考素材、\
         几何、seed、steps、output 与模型路径；提示词文本/文本模型/参考素材\
         变化时拒绝复用（seed/steps/output 等采样参数可改）。"
    );
    eprintln!(
        "说明：encode-prompts 对 --requests-dir 下的全部 *.json 请求逐条编码，输出自包含的提示词目录；\
         generate-batch 从该目录批量加载 context，完成采样、VAE 解码与封装，默认写到 <prompt-bank>/outputs/<id>.mp4。"
    );
    eprintln!("示例：先 encode-prompt 保存提示词，再 generate --saved-prompt 复用：");
    eprintln!("  v100h3rt encode-prompt --request <request.json> --catalog-root <models> \\");
    eprintln!("        --backend-config <json> --output <prompt.safetensors>");
    eprintln!("  v100h3rt generate --request <request.json> --catalog-root <models> \\");
    eprintln!(
        "        --saved-prompt <prompt.safetensors> --budget 16000000000 [--output <out.mp4>]"
    );
    eprintln!("示例：批量编码后再批量生成：");
    eprintln!("  v100h3rt encode-prompts --requests-dir requests --output-dir prompt-bank \\");
    eprintln!("        --catalog-root <models> --backend-config <json>");
    eprintln!("  v100h3rt generate-batch --prompt-dir prompt-bank --catalog-root <models> \\");
    eprintln!("        --output-dir videos --budget 16000000000");
}

struct Options {
    weights: String,
    tokens: usize,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut weights = None;
    let mut tokens = 32768usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                weights = Some(value(args, &mut i, "--weights")?);
            }
            "--tokens" => {
                let text = value(args, &mut i, "--tokens")?;
                tokens = text
                    .parse::<usize>()
                    .ok()
                    .filter(|t| *t > 0)
                    .ok_or_else(|| "tokens 必须为正整数".to_owned())?;
            }
            other => return Err(format!("未知参数 {other}")),
        }
        // 标志已连同取值一起消费，跳到下一个参数。
        i += 1;
    }
    weights
        .map(|weights| Options { weights, tokens })
        .ok_or_else(|| "缺少 --weights".to_owned())
}

fn value(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("缺少 {flag} 的取值"))
}

struct SampleOptions {
    weights: String,
    input: String,
    steps: usize,
    output: String,
}

fn parse_sample_options(args: &[String]) -> Result<SampleOptions, String> {
    let mut weights = None;
    let mut input = None;
    let mut steps = None;
    let mut output = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                weights = Some(value(args, &mut i, "--weights")?);
            }
            "--input" => {
                input = Some(value(args, &mut i, "--input")?);
            }
            "--steps" => {
                let text = value(args, &mut i, "--steps")?;
                steps = Some(
                    text.parse::<usize>()
                        .ok()
                        .filter(|s| *s > 0)
                        .ok_or_else(|| "steps 必须为正整数".to_owned())?,
                );
            }
            "--output" => {
                output = Some(value(args, &mut i, "--output")?);
            }
            other => return Err(format!("未知参数 {other}")),
        }
        // 标志已连同取值一起消费，跳到下一个参数。
        i += 1;
    }
    Ok(SampleOptions {
        weights: weights.ok_or_else(|| "缺少 --weights".to_owned())?,
        input: input.ok_or_else(|| "缺少 --input".to_owned())?,
        steps: steps.ok_or_else(|| "缺少 --steps".to_owned())?,
        output: output.ok_or_else(|| "缺少 --output".to_owned())?,
    })
}

fn run_sample(args: &[String]) -> ExitCode {
    let options = match parse_sample_options(args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("sample: {message}");
            return ExitCode::FAILURE;
        }
    };

    let index = match Index::open(Path::new(&options.weights)) {
        Ok(index) => index,
        Err(error) => {
            eprintln!("sample: 打开权重失败：{error}");
            return ExitCode::FAILURE;
        }
    };
    let spec = match ModelSpec::from_header(&index) {
        Ok(spec) => spec,
        Err(error) => {
            eprintln!("sample: 规格推导失败：{error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = spec.check_sample() {
        eprintln!("sample: 规格检查失败：{error}");
        return ExitCode::FAILURE;
    }
    let plan = match ShardPlan::build(&index, &spec) {
        Ok(plan) => plan,
        Err(error) => {
            // 诊断风格对齐 inspect 的 ✗ 行；sample 路径不兼容即失败。
            eprintln!("sample: TP4 兼容性：");
            eprintln!("  ✗ {}", error.detail());
            return ExitCode::FAILURE;
        }
    };

    let input = Path::new(&options.input);
    let request = match Request::read(input) {
        Ok(request) => request,
        Err(error) => {
            eprintln!("sample: 读取 request 失败：{error}");
            return ExitCode::FAILURE;
        }
    };
    // 交叉校验：Request 只保留展平 vec，context 宽度 E 需回到 request 文件头
    // 读取（只读头，不读数据区）。
    let request_index = match Index::open(input) {
        Ok(request_index) => request_index,
        Err(error) => {
            eprintln!("sample: 读取 request 头失败：{error}");
            return ExitCode::FAILURE;
        }
    };
    let context_width = request_index
        .get("input.context")
        .and_then(|tensor| tensor.shape.get(2).copied())
        .unwrap_or(0);
    if context_width != spec.text_dim {
        eprintln!(
            "sample: request context 宽度 {context_width} 与权重 text_dim {} 不符",
            spec.text_dim
        );
        return ExitCode::FAILURE;
    }
    if request.video_shape[0] != spec.video_channels {
        eprintln!(
            "sample: request 视频通道 {} 与权重视频通道 {} 不符",
            request.video_shape[0], spec.video_channels
        );
        return ExitCode::FAILURE;
    }
    if spec.audio_channels == 0 {
        eprintln!("sample: 权重无音频分支，不能采样带音频的 request");
        return ExitCode::FAILURE;
    }
    if request.audio_shape[0] != spec.audio_channels {
        eprintln!(
            "sample: request 音频通道 {} 与权重音频通道 {} 不符",
            request.audio_shape[0], spec.audio_channels
        );
        return ExitCode::FAILURE;
    }

    match engine_sample(&options, &index, &plan, &request) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // 错误带 rank 上下文时由 Display 一并打印。
            eprintln!("sample: {error}");
            ExitCode::FAILURE
        }
    }
}

/// `inspect` 的权重格式摘要：只依据文件头与元数据，不读取大矩阵。
fn print_storage_format(index: &Index) {
    use std::collections::BTreeMap;
    use v100h3rt::weights::header::DType;

    let mut counts: BTreeMap<DType, usize> = BTreeMap::new();
    for tensor in index.tensors() {
        *counts.entry(tensor.dtype).or_insert(0) += 1;
    }
    let dtypes = counts
        .iter()
        .map(|(dtype, count)| format!("{dtype:?}×{count}"))
        .collect::<Vec<_>>()
        .join("、");
    println!("权重格式（仅头部）：");
    println!(
        "  文件 {}，张量 {} 个，数据区 {}",
        index.path().display(),
        index.tensors().len(),
        human(index.data_length())
    );
    println!("  原始存储精度：{dtypes}");

    let metadata = index.metadata();
    let mut markers: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, value) in metadata {
        for (label, needle) in [
            ("int8_tensorwise", "int8_tensorwise"),
            ("convrot_w4a4", "convrot_w4a4"),
            ("w6a8_int8", "w6a8_int8"),
            ("fp8_scaled", "fp8_scaled"),
        ] {
            if value.contains(needle) {
                *markers.entry(label).or_insert(0) += 1;
            }
        }
    }
    if !markers.is_empty() {
        let summary = markers
            .iter()
            .map(|(label, count)| format!("{label}×{count}"))
            .collect::<Vec<_>>()
            .join("、");
        println!("  登记量化描述：{summary}");
    }
    if !metadata.is_empty() {
        println!(
            "  元数据键：{}",
            metadata
                .iter()
                .map(|(key, _)| key.as_str())
                .collect::<Vec<_>>()
                .join("、")
        );
    }
}

/// 引擎采样入口。对 engine/metrics 的引用全部在 sm70 门控块内：默认构建
/// 不链接 GPU 引擎，在任何设备操作之前即报不可用（预期行为，不 panic）。
fn engine_sample(
    options: &SampleOptions,
    index: &Index,
    plan: &ShardPlan,
    request: &Request,
) -> v100h3rt::error::Result<()> {
    #[cfg(not(feature = "sm70"))]
    {
        // 默认构建不引用 engine/metrics：显式消费各参数（避免死代码告警）。
        let _ = (options.steps, options.output.as_str(), index, plan, request);
        return Err(Error::other(
            "sample 需要 --features sm70 构建（原生后端说明见 原生后端实现），\
             且需要真实 checkpoint 与 request；本构建只支持 inspect",
        ));
    }

    #[cfg(feature = "sm70")]
    {
        let mut engine = v100h3rt::engine::Engine::new(
            index,
            plan,
            request.context.as_slice(),
            request.video.as_slice(),
            request.video_shape,
            request.audio.as_slice(),
            request.audio_shape,
            request.shift_video,
            request.shift_audio,
        )?;
        let (output, report) = engine.sample(options.steps)?;
        write_output(
            Path::new(&options.output),
            &output.video,
            request.video_shape,
            &output.audio,
            request.audio_shape,
            options.steps,
            request.shift_video,
            request.shift_audio,
        )?;
        println!("{}", report.render());
        Ok(())
    }
}

fn run_inspect(args: &[String]) -> ExitCode {
    let options = match parse_options(args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
    };

    let index = match Index::open(Path::new(&options.weights)) {
        Ok(index) => index,
        Err(error) => {
            eprintln!("打开权重失败：{error}");
            return ExitCode::FAILURE;
        }
    };
    print_storage_format(&index);
    let spec = match ModelSpec::from_header(&index) {
        Ok(spec) => spec,
        Err(error) => {
            eprintln!("规格推导失败：{error}");
            return ExitCode::FAILURE;
        }
    };

    print_identification(&spec);

    let plan = match ShardPlan::build(&index, &spec) {
        Ok(plan) => Some(plan),
        Err(error) => {
            println!("\nTP4 兼容性：");
            println!("  ✗ {}", error.detail());
            None
        }
    };

    if let Some(plan) = &plan {
        print_compatibility(&plan);
        print_weights(&plan);
    }
    if let Some(plan) = &plan {
        let budget = Budget::estimate(plan, options.tokens);
        print_budget(&budget, options.tokens);
    }

    if !spec.diagnostics.is_empty() {
        println!("\n诊断：");
        for item in &spec.diagnostics {
            println!("  - {item}");
        }
    }
    if !spec.unclassified.is_empty() {
        println!("\n未分类权重（{} 项，按复制计）：", spec.unclassified.len());
        for key in &spec.unclassified {
            println!("  - {key}");
        }
    }

    ExitCode::SUCCESS
}

fn print_identification(spec: &ModelSpec) {
    println!("模型识别：");
    println!(
        "  hidden {}，inner {}，{} 头 × {}，FFN {}",
        spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn
    );
    println!(
        "  主干 {} 层，refiner {} 层，文本 {} 维",
        spec.layers, spec.refiner_layers, spec.text_dim
    );
    println!(
        "  视频 {} 通道，音频 {} 通道，adaln 表 {}×{}，频率 {}（旋转前缀 {}）",
        spec.video_channels,
        spec.audio_channels,
        spec.adaln_grid,
        spec.adaln_rank,
        spec.rope_frequencies,
        spec.rope_prefix()
    );
    println!(
        "  输出头 {}，前缀 {:?}，epsilon {NORM_EPS:e}",
        spec.video_out_heads, spec.prefix
    );
}

fn print_compatibility(plan: &ShardPlan) {
    println!("\nTP4 兼容性：");
    println!(
        "  ✓ 头数 {} 可整除（每卡 {} 头）",
        plan.spec.heads,
        plan.spec.heads / RANKS
    );
    println!(
        "  ✓ FFN {} 可整除（每卡 {}）",
        plan.spec.ffn,
        plan.spec.ffn / RANKS
    );
}

fn print_weights(plan: &ShardPlan) {
    println!("\n每卡权重（FP16、16 字节对齐）：");
    println!("  主干大矩阵  {}", human(plan.per_rank_main_bytes));
    println!("  复制张量    {}", human(plan.per_rank_replicated_bytes));
    if plan.per_rank_unclassified_bytes > 0 {
        println!("  未分类      {}", human(plan.per_rank_unclassified_bytes));
    }
    println!("  每卡合计    {}", human(plan.per_rank_weight_bytes));
}

fn print_budget(budget: &Budget, tokens: usize) {
    println!("\n预算（T={tokens}，FP16）：");
    println!("  常驻        {}", human(budget.resident));
    let (phase, bytes) = budget
        .phases
        .iter()
        .max_by_key(|(_, bytes)| *bytes)
        .copied()
        .unwrap_or(("无", 0));
    println!("  临时峰值    {}（{phase}）", human(bytes));
    for (name, bytes) in &budget.phases {
        println!("    {name:<8} {}", human(*bytes));
    }
    println!("  通信        {}（原地 SUM）", human(budget.comm));
    println!("  安全余量    {}", human(budget.reserve));
    println!("  单卡峰值    {}", human(budget.peak));
    for item in &budget.unknown {
        println!("  待在目标机测量：{item}");
    }
}

fn human(bytes: usize) -> String {
    let gib = bytes as f64 / (1 << 30) as f64;
    if bytes >= 1 << 30 {
        format!("{gib:.3} GiB")
    } else {
        format!("{:.1} MiB", bytes as f64 / (1 << 20) as f64)
    }
}

// ===========================================================================
// generate：请求 → 校验 → 阶段计划 → 执行
// ===========================================================================
//
// 退出码：0 = 成功；1 = 参数/请求/校验失败；2 = 执行失败（含“GPU 执行
// 未接通”）。生产路径不静默跑 CPU 回退；主机参考前向只在
// 显式 --host-reference 调试开关下允许（且须 --backend-config 显式声明
// 结构，不猜 checkpoint）。不检查/不终止/不驱逐其他用户 GPU 进程；
// CUDA_VISIBLE_DEVICES 由调用方传。

#[derive(Clone, Debug)]
struct DirectGenerateOptions {
    prompt: String,
    width: usize,
    height: usize,
    frames: usize,
    steps: usize,
    seed: u64,
    output: String,
    images: Vec<String>,
    videos: Vec<String>,
    audios: Vec<String>,
    lora: Option<String>,
    lora_strength: f32,
}

#[derive(Clone, Debug)]
enum GenerateSource {
    Request(String),
    Direct(DirectGenerateOptions),
}

struct GenerateOptions {
    source: GenerateSource,
    catalog_root: String,
    lora_catalog: Option<String>,
    ffmpeg: Option<String>,
    ffprobe: Option<String>,
    budget: usize,
    host_reference: bool,
    backend_config: Option<String>,
    /// 保存的提示词文件（`encode-prompt` 输出；跳过 Prompt 阶段）。
    saved_prompt: Option<String>,
    save_latent: Option<String>,
    save_wav: bool,
    video_only: bool,
    /// 分窗：每窗最大 latent 帧 + 重叠 latent 帧。
    window: Option<(usize, usize)>,
    overwrite: bool,
}

/// capability：逐项能力报告
/// 已编译 / 依赖 / 实际选用 / 禁用原因）。默认执行计划配置（选择随配置）。
fn run_capability() -> ExitCode {
    let report = CapabilityReport::collect_default();
    println!("{}", report.render());
    ExitCode::SUCCESS
}

fn parse_generate_options(args: &[String]) -> Result<GenerateOptions, String> {
    let mut request = None;
    let mut prompt = None;
    let mut width = 832usize;
    let mut height = 480usize;
    let mut frames = 81usize;
    let mut steps = 8usize;
    let mut seed = 0u64;
    let mut output = None;
    let mut images = Vec::new();
    let mut videos = Vec::new();
    let mut audios = Vec::new();
    let mut lora = None;
    let mut lora_strength = None;
    let mut direct_seen = false;
    let mut catalog_root = None;
    let mut lora_catalog = None;
    let mut ffmpeg = None;
    let mut ffprobe = None;
    let mut budget = 0usize;
    let mut host_reference = false;
    let mut backend_config = None;
    let mut saved_prompt = None;
    let mut save_latent = None;
    let mut save_wav = false;
    let mut video_only = false;
    let mut window = None;
    let mut overwrite = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--request" => request = Some(value(args, &mut i, "--request")?),
            "--catalog-root" | "--model-dir" => {
                catalog_root = Some(value(args, &mut i, "--model-dir/--catalog-root")?)
            }
            "--prompt" => {
                direct_seen = true;
                prompt = Some(value(args, &mut i, "--prompt")?);
            }
            "--width" => {
                direct_seen = true;
                width = parse_positive_usize(&value(args, &mut i, "--width")?, "width")?;
            }
            "--height" => {
                direct_seen = true;
                height = parse_positive_usize(&value(args, &mut i, "--height")?, "height")?;
            }
            "--frames" => {
                direct_seen = true;
                frames = parse_positive_usize(&value(args, &mut i, "--frames")?, "frames")?;
            }
            "--steps" => {
                direct_seen = true;
                steps = parse_positive_usize(&value(args, &mut i, "--steps")?, "steps")?;
            }
            "--seed" => {
                direct_seen = true;
                let text = value(args, &mut i, "--seed")?;
                seed = text
                    .parse::<u64>()
                    .map_err(|_| "seed 必须是非负整数（u64）".to_owned())?;
            }
            "--output" => {
                direct_seen = true;
                output = Some(value(args, &mut i, "--output")?);
            }
            "--reference-image" => {
                direct_seen = true;
                images.push(value(args, &mut i, "--reference-image")?);
            }
            "--image" => {
                direct_seen = true;
                images.push(value(args, &mut i, "--image")?);
            }
            "--video" => {
                direct_seen = true;
                videos.push(value(args, &mut i, "--video")?);
            }
            "--audio" => {
                direct_seen = true;
                audios.push(value(args, &mut i, "--audio")?);
            }
            "--lora" => {
                direct_seen = true;
                lora = Some(value(args, &mut i, "--lora")?);
            }
            "--lora-strength" => {
                direct_seen = true;
                let text = value(args, &mut i, "--lora-strength")?;
                let strength = text
                    .parse::<f32>()
                    .map_err(|_| "lora-strength 必须是有限正数".to_owned())?;
                if !strength.is_finite() || strength <= 0.0 {
                    return Err("lora-strength 必须是有限正数".to_owned());
                }
                lora_strength = Some(strength);
            }
            "--lora-catalog" => lora_catalog = Some(value(args, &mut i, "--lora-catalog")?),
            "--ffmpeg" => ffmpeg = Some(value(args, &mut i, "--ffmpeg")?),
            "--ffprobe" => ffprobe = Some(value(args, &mut i, "--ffprobe")?),
            "--budget" => {
                let text = value(args, &mut i, "--budget")?;
                budget = text
                    .parse::<usize>()
                    .ok()
                    .filter(|b| *b > 0)
                    .ok_or_else(|| "budget 必须为正整数（字节）".to_owned())?;
            }
            "--host-reference" => host_reference = true,
            "--backend-config" => backend_config = Some(value(args, &mut i, "--backend-config")?),
            "--saved-prompt" => saved_prompt = Some(value(args, &mut i, "--saved-prompt")?),
            "--save-latent" => save_latent = Some(value(args, &mut i, "--save-latent")?),
            "--save-wav" => save_wav = true,
            "--video-only" => video_only = true,
            "--overwrite" | "--force" => overwrite = true,
            "--window" => {
                let text = value(args, &mut i, "--window")?;
                let (max_t_text, overlap_text) = match text.split_once(':') {
                    Some((max_t, overlap)) => (max_t, overlap),
                    // 重叠缺省 2（多窗合法重叠须 ≡ 2 (mod 5)，2 为最小值）。
                    None => (text.as_str(), "2"),
                };
                let max_t = max_t_text
                    .parse::<usize>()
                    .ok()
                    .filter(|t| *t >= 2)
                    .ok_or_else(|| "--window 每窗最大 latent 帧须为 ≥2 的整数".to_owned())?;
                let overlap = overlap_text
                    .parse::<usize>()
                    .ok()
                    .ok_or_else(|| "--window 重叠须为非负整数（缺省 2）".to_owned())?;
                window = Some((max_t, overlap));
            }
            other => return Err(format!("未知参数 {other}")),
        }
        // 标志已连同取值一起消费，跳到下一个参数。
        i += 1;
    }
    let source = if let Some(request) = request {
        if direct_seen {
            return Err("--request 不能与命令行生成参数混用（请把高级配置写入 JSON）".to_owned());
        }
        GenerateSource::Request(request)
    } else {
        if lora_strength.is_some() && lora.is_none() {
            return Err("--lora-strength 需要同时指定 --lora".to_owned());
        }
        GenerateSource::Direct(DirectGenerateOptions {
            prompt: prompt.ok_or_else(|| "缺少 --prompt".to_owned())?,
            width,
            height,
            frames,
            steps,
            seed,
            output: output.ok_or_else(|| "缺少 --output".to_owned())?,
            images,
            videos,
            audios,
            lora,
            lora_strength: lora_strength.unwrap_or(1.0),
        })
    };
    if video_only && save_wav {
        return Err("--video-only 不能与 --save-wav 同用".into());
    }
    Ok(GenerateOptions {
        source,
        catalog_root: catalog_root.ok_or_else(|| "缺少 --model-dir/--catalog-root".to_owned())?,
        lora_catalog,
        ffmpeg,
        ffprobe,
        budget,
        host_reference,
        backend_config,
        saved_prompt,
        save_latent,
        save_wav,
        video_only,
        window,
        overwrite,
    })
}

fn parse_positive_usize(text: &str, name: &str) -> Result<usize, String> {
    text.parse::<usize>()
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("{name} 必须为正整数"))
}

/// encode-prompt 选项：`source` 与 generate 相同（`--request` 或直接参数
/// 二选一）；`output` 是提示词文件（safetensors），与请求 JSON 里的视频
/// output 无关。
struct EncodeOptions {
    source: GenerateSource,
    catalog_root: String,
    ffmpeg: Option<String>,
    ffprobe: Option<String>,
    host_reference: bool,
    backend_config: String,
    output: String,
    overwrite: bool,
}

/// 解析 encode-prompt 参数（手写 while 循环，风格与 `parse_generate_options`
/// 相同）。
///
/// 错误条件：未知参数；`--request` 与直接参数同现；直接模式缺 `--prompt`；
/// 缺 `--output`/`--backend-config`/`--catalog-root`；width/height/frames
/// 非正整数。直接参数默认 width 832、height 480、frames 81（与 generate
/// 相同）；seed/steps 不暴露为 flag（请求 JSON 固定填 0/8）。
fn parse_encode_options(args: &[String]) -> Result<EncodeOptions, String> {
    let mut request = None;
    let mut prompt = None;
    let mut width = 832usize;
    let mut height = 480usize;
    let mut frames = 81usize;
    let mut output = None;
    let mut images = Vec::new();
    let mut videos = Vec::new();
    let mut audios = Vec::new();
    let mut direct_seen = false;
    let mut catalog_root = None;
    let mut ffmpeg = None;
    let mut ffprobe = None;
    let mut host_reference = false;
    let mut backend_config = None;
    let mut overwrite = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--request" => request = Some(value(args, &mut i, "--request")?),
            "--catalog-root" | "--model-dir" => {
                catalog_root = Some(value(args, &mut i, "--model-dir/--catalog-root")?)
            }
            "--prompt" => {
                direct_seen = true;
                prompt = Some(value(args, &mut i, "--prompt")?);
            }
            "--width" => {
                direct_seen = true;
                width = parse_positive_usize(&value(args, &mut i, "--width")?, "width")?;
            }
            "--height" => {
                direct_seen = true;
                height = parse_positive_usize(&value(args, &mut i, "--height")?, "height")?;
            }
            "--frames" => {
                direct_seen = true;
                frames = parse_positive_usize(&value(args, &mut i, "--frames")?, "frames")?;
            }
            "--output" => output = Some(value(args, &mut i, "--output")?),
            "--reference-image" => {
                direct_seen = true;
                images.push(value(args, &mut i, "--reference-image")?);
            }
            "--image" => {
                direct_seen = true;
                images.push(value(args, &mut i, "--image")?);
            }
            "--video" => {
                direct_seen = true;
                videos.push(value(args, &mut i, "--video")?);
            }
            "--audio" => {
                direct_seen = true;
                audios.push(value(args, &mut i, "--audio")?);
            }
            "--ffmpeg" => ffmpeg = Some(value(args, &mut i, "--ffmpeg")?),
            "--ffprobe" => ffprobe = Some(value(args, &mut i, "--ffprobe")?),
            "--host-reference" => host_reference = true,
            "--backend-config" => backend_config = Some(value(args, &mut i, "--backend-config")?),
            "--overwrite" | "--force" => overwrite = true,
            other => return Err(format!("未知参数 {other}")),
        }
        // 标志已连同取值一起消费，跳到下一个参数。
        i += 1;
    }
    let source = if let Some(request) = request {
        if direct_seen {
            return Err("--request 不能与命令行生成参数混用（请把高级配置写入 JSON）".to_owned());
        }
        GenerateSource::Request(request)
    } else {
        GenerateSource::Direct(DirectGenerateOptions {
            prompt: prompt.ok_or_else(|| "缺少 --prompt".to_owned())?,
            width,
            height,
            frames,
            // 编码不采样：seed/steps 不暴露，请求 JSON 固定填 0/8。
            steps: 8,
            seed: 0,
            // 编码不生成视频；请求 output 仅作占位（临时请求随即丢弃）。
            output: output.clone().ok_or_else(|| "缺少 --output".to_owned())?,
            images,
            videos,
            audios,
            lora: None,
            lora_strength: 1.0,
        })
    };
    Ok(EncodeOptions {
        source,
        catalog_root: catalog_root.ok_or_else(|| "缺少 --catalog-root".to_owned())?,
        ffmpeg,
        ffprobe,
        host_reference,
        backend_config: backend_config.ok_or_else(|| "缺少 --backend-config".to_owned())?,
        output: output.ok_or_else(|| "缺少 --output".to_owned())?,
        overwrite,
    })
}

/// 批量提示词目录的格式标识与清单文件名。
const BATCH_FORMAT: &str = "v100h3rt-batch-v1";
const BATCH_MANIFEST_NAME: &str = "batch.json";

/// 批量编码选项：读取 `requests_dir` 下的全部 `*.json` 请求，把编码结果
/// 与规范化请求快照写入 `output_dir`。
struct EncodePromptsOptions {
    requests_dir: String,
    output_dir: String,
    catalog_root: String,
    ffmpeg: Option<String>,
    ffprobe: Option<String>,
    host_reference: bool,
    backend_config: String,
    overwrite: bool,
}

fn parse_encode_prompts_options(args: &[String]) -> Result<EncodePromptsOptions, String> {
    let mut requests_dir = None;
    let mut output_dir = None;
    let mut catalog_root = None;
    let mut ffmpeg = None;
    let mut ffprobe = None;
    let mut host_reference = false;
    let mut backend_config = None;
    let mut overwrite = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--requests-dir" => requests_dir = Some(value(args, &mut i, "--requests-dir")?),
            "--output-dir" => output_dir = Some(value(args, &mut i, "--output-dir")?),
            "--catalog-root" | "--model-dir" => {
                catalog_root = Some(value(args, &mut i, "--model-dir/--catalog-root")?)
            }
            "--ffmpeg" => ffmpeg = Some(value(args, &mut i, "--ffmpeg")?),
            "--ffprobe" => ffprobe = Some(value(args, &mut i, "--ffprobe")?),
            "--host-reference" => host_reference = true,
            "--backend-config" => backend_config = Some(value(args, &mut i, "--backend-config")?),
            "--overwrite" | "--force" => overwrite = true,
            other => return Err(format!("未知参数 {other}")),
        }
        i += 1;
    }
    Ok(EncodePromptsOptions {
        requests_dir: requests_dir.ok_or_else(|| "缺少 --requests-dir".to_owned())?,
        output_dir: output_dir.ok_or_else(|| "缺少 --output-dir".to_owned())?,
        catalog_root: catalog_root.ok_or_else(|| "缺少 --catalog-root".to_owned())?,
        ffmpeg,
        ffprobe,
        host_reference,
        backend_config: backend_config.ok_or_else(|| "缺少 --backend-config".to_owned())?,
        overwrite,
    })
}

/// 批量生成选项：从提示词目录读取 manifest、请求快照与 context，逐条
/// 采样、解码、封装。输出默认为 `<prompt-dir>/outputs/<id>.mp4`。
struct GenerateBatchOptions {
    prompt_dir: String,
    output_dir: Option<String>,
    catalog_root: String,
    lora_catalog: Option<String>,
    ffmpeg: Option<String>,
    ffprobe: Option<String>,
    budget: usize,
    host_reference: bool,
    backend_config: Option<String>,
    save_wav: bool,
    video_only: bool,
    window: Option<(usize, usize)>,
    overwrite: bool,
}

fn parse_generate_batch_options(args: &[String]) -> Result<GenerateBatchOptions, String> {
    let mut prompt_dir = None;
    let mut output_dir = None;
    let mut catalog_root = None;
    let mut lora_catalog = None;
    let mut ffmpeg = None;
    let mut ffprobe = None;
    let mut budget = 0usize;
    let mut host_reference = false;
    let mut backend_config = None;
    let mut save_wav = false;
    let mut video_only = false;
    let mut window = None;
    let mut overwrite = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt-dir" => prompt_dir = Some(value(args, &mut i, "--prompt-dir")?),
            "--output-dir" => output_dir = Some(value(args, &mut i, "--output-dir")?),
            "--catalog-root" | "--model-dir" => {
                catalog_root = Some(value(args, &mut i, "--model-dir/--catalog-root")?)
            }
            "--lora-catalog" => lora_catalog = Some(value(args, &mut i, "--lora-catalog")?),
            "--ffmpeg" => ffmpeg = Some(value(args, &mut i, "--ffmpeg")?),
            "--ffprobe" => ffprobe = Some(value(args, &mut i, "--ffprobe")?),
            "--budget" => {
                let text = value(args, &mut i, "--budget")?;
                budget = text
                    .parse::<usize>()
                    .ok()
                    .filter(|b| *b > 0)
                    .ok_or_else(|| "budget 必须为正整数（字节）".to_owned())?;
            }
            "--host-reference" => host_reference = true,
            "--backend-config" => backend_config = Some(value(args, &mut i, "--backend-config")?),
            "--save-wav" => save_wav = true,
            "--video-only" => video_only = true,
            "--overwrite" | "--force" => overwrite = true,
            "--window" => {
                let text = value(args, &mut i, "--window")?;
                let (max_t_text, overlap_text) = match text.split_once(':') {
                    Some((max_t, overlap)) => (max_t, overlap),
                    None => (text.as_str(), "2"),
                };
                let max_t = max_t_text
                    .parse::<usize>()
                    .ok()
                    .filter(|t| *t >= 2)
                    .ok_or_else(|| "--window 每窗最大 latent 帧须为 ≥2 的整数".to_owned())?;
                let overlap = overlap_text
                    .parse::<usize>()
                    .ok()
                    .ok_or_else(|| "--window 重叠须为非负整数（缺省 2）".to_owned())?;
                window = Some((max_t, overlap));
            }
            other => return Err(format!("未知参数 {other}")),
        }
        i += 1;
    }
    if video_only && save_wav {
        return Err("--video-only 不能与 --save-wav 同用".into());
    }
    Ok(GenerateBatchOptions {
        prompt_dir: prompt_dir.ok_or_else(|| "缺少 --prompt-dir".to_owned())?,
        output_dir,
        catalog_root: catalog_root.ok_or_else(|| "缺少 --model-dir/--catalog-root".to_owned())?,
        lora_catalog,
        ffmpeg,
        ffprobe,
        budget,
        host_reference,
        backend_config,
        save_wav,
        video_only,
        window,
        overwrite,
    })
}

#[derive(Clone, Debug)]
struct BatchManifestJob {
    id: String,
    prompt: String,
    request: String,
}

/// 直接命令行参数生成的临时请求文件；执行结束前保持其目录存在，
/// 使 `GenerateRequest` 的相对素材路径基准始终有效。
struct TempRequest {
    dir: PathBuf,
}

impl Drop for TempRequest {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn json_quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn absolute_lexical(path: &str, cwd: &Path) -> Result<PathBuf, String> {
    let input = Path::new(path);
    let joined = if input.is_absolute() {
        input.to_path_buf()
    } else {
        cwd.join(input)
    };
    let mut normalized = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    Ok(normalized)
}

fn relative_path(from_dir: &Path, target: &Path) -> Result<String, String> {
    let from: Vec<_> = from_dir.components().collect();
    let to: Vec<_> = target.components().collect();
    let mut common = 0usize;
    while common < from.len() && common < to.len() && from[common] == to[common] {
        common += 1;
    }
    if common == 0 {
        return Err(format!(
            "无法把 {} 表示为 {} 的相对路径",
            target.display(),
            from_dir.display()
        ));
    }
    let mut out = PathBuf::new();
    for _ in common..from.len() {
        out.push("..");
    }
    for component in &to[common..] {
        out.push(component.as_os_str());
    }
    let text = out.to_string_lossy().replace('\\', "/");
    if text.is_empty() {
        Ok(".".to_owned())
    } else {
        Ok(text)
    }
}

fn rel_model_path(root: &Path, path: &Path) -> Result<String, String> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| format!("模型 {} 不在模型目录 {} 内", path.display(), root.display()))?;
    let mut parts = Vec::new();
    for component in relative.components() {
        match component {
            Component::Normal(part) => parts.push(part.to_string_lossy().into_owned()),
            _ => return Err(format!("模型路径 {} 含非法分量", relative.display())),
        }
    }
    if parts.is_empty() {
        return Err("模型相对路径为空".to_owned());
    }
    Ok(parts.join("/"))
}

fn model_candidates(root: &Path, subdir: &str) -> Vec<PathBuf> {
    let mut dirs = vec![root.join(subdir)];
    if subdir.is_empty() {
        dirs = vec![root.to_path_buf()];
    }
    let mut out = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file()
                && path
                    .extension()
                    .map(|ext| ext.eq_ignore_ascii_case("safetensors"))
                    .unwrap_or(false)
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn pick_model(
    root: &Path,
    subdir: &str,
    preferred: &[&str],
    required_tokens: &[&str],
    label: &str,
) -> Result<PathBuf, String> {
    for name in preferred {
        let path = root.join(subdir).join(name);
        if path.is_file() {
            return Ok(path);
        }
    }
    let mut candidates = model_candidates(root, subdir);
    if !required_tokens.is_empty() {
        candidates.retain(|path| {
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            required_tokens.iter().all(|token| name.contains(token))
        });
    }
    candidates.first().cloned().ok_or_else(|| {
        format!(
            "自动识别 {label} 失败：在 {} 下未找到匹配的 safetensors 文件",
            root.join(subdir).display()
        )
    })
}

fn discover_direct_models(
    root: &Path,
    family: v100h3rt::pipeline::Family,
    video_only: bool,
) -> Result<v100h3rt::pipeline::execute::Models, String> {
    use v100h3rt::pipeline::Family;
    let dit = match family {
        Family::Ref2va => pick_model(
            root,
            "diffusion_models",
            &[
                "minimax_h3_ref2va_pruned_bf16.safetensors",
                "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            ],
            &["minimax_h3_ref2va_"],
            "Ref2VA DiT",
        ),
    }?;
    let text = pick_model(
        root,
        "text_encoders",
        &["qwen3vl_32b_minimax_h3_int4_convrot.safetensors"],
        &["qwen"],
        "Qwen 文本编码器",
    )?;
    let video_vae = pick_model(
        root,
        "vae",
        &["minimax_h3_video_vae_fp16.safetensors"],
        &["video"],
        "视频 VAE",
    )?;
    // JSON v1 要求四个相对路径。纯视频仅保留清单路径，不探测或依赖音频文件。
    let audio_name = "minimax_h3_audio_vae_fp32.safetensors";
    let audio_vae = if video_only {
        root.join("vae").join(audio_name)
    } else {
        pick_model(root, "vae", &[audio_name], &["audio"], "音频 VAE")?
    };
    Ok(v100h3rt::pipeline::execute::Models {
        dit: rel_model_path(root, &dit)?,
        text: rel_model_path(root, &text)?,
        video_vae: rel_model_path(root, &video_vae)?,
        audio_vae: rel_model_path(root, &audio_vae)?,
    })
}

fn find_file_recursive(root: &Path, target_name: &str, depth: usize) -> Option<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return None;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in &entries {
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .map(|name| name.to_string_lossy() == target_name)
                .unwrap_or(false)
        {
            return Some(path);
        }
    }
    if depth == 0 {
        return None;
    }
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_file_recursive(&path, target_name, depth - 1) {
                return Some(found);
            }
        }
    }
    None
}

fn resolve_lora_path(root: &Path, input: &str, cwd: &Path) -> Result<String, String> {
    let raw = Path::new(input);
    let direct = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        root.join(raw)
    };
    let path = if direct.is_file() {
        direct
    } else if !raw.is_absolute() && root.join("loras").join(raw).is_file() {
        root.join("loras").join(raw)
    } else if let Some(name) = raw.file_name().and_then(|name| name.to_str()) {
        find_file_recursive(root, name, 3).ok_or_else(|| {
            format!(
                "Turbo LoRA 文件不存在：{}（已在 {} 下查找）",
                input,
                root.display()
            )
        })?
    } else {
        let absolute = absolute_lexical(input, cwd)?;
        if absolute.is_file() {
            absolute
        } else {
            return Err(format!("Turbo LoRA 文件不存在：{input}"));
        }
    };
    let absolute_root = absolute_lexical(&root.to_string_lossy(), cwd)?;
    let absolute_path = absolute_lexical(&path.to_string_lossy(), cwd)?;
    rel_model_path(&absolute_root, &absolute_path)
}

fn build_direct_request(
    direct: &DirectGenerateOptions,
    model_dir: &str,
    video_only: bool,
) -> Result<(GenerateRequest, TempRequest), String> {
    let cwd = std::env::current_dir().map_err(|error| format!("读取当前目录失败：{error}"))?;
    let root = absolute_lexical(model_dir, &cwd)?;
    if !root.is_dir() {
        return Err(format!("模型目录不存在或不是目录：{}", root.display()));
    }

    let images = direct.images.clone();
    let has_references =
        !images.is_empty() || !direct.videos.is_empty() || !direct.audios.is_empty();
    let family = v100h3rt::pipeline::Family::Ref2va;
    let models = discover_direct_models(&root, family, video_only)?;
    let turbo = match &direct.lora {
        Some(lora) => Some((resolve_lora_path(&root, lora, &cwd)?, direct.lora_strength)),
        None => None,
    };

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let temp_dir =
        std::env::temp_dir().join(format!("v100h3rt-request-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&temp_dir).map_err(|error| format!("创建临时请求目录失败：{error}"))?;
    let temp = TempRequest { dir: temp_dir };
    let to_request_path = |path: &str| -> Result<String, String> {
        let absolute = absolute_lexical(path, &cwd)?;
        relative_path(&temp.dir, &absolute)
    };

    let output_abs = absolute_lexical(&direct.output, &cwd)?;
    if output_abs.is_dir() {
        let _ = std::fs::remove_dir_all(&temp.dir);
        return Err(format!("输出路径是目录：{}", output_abs.display()));
    }
    let output_rel = relative_path(&temp.dir, &output_abs)?;
    let mut fields = vec![
        format!("\"family\":{}", json_quote("ref2va")),
        format!("\"prompt\":{}", json_quote(&direct.prompt)),
        format!("\"width\":{}", direct.width),
        format!("\"height\":{}", direct.height),
        format!("\"frames\":{}", direct.frames),
        format!("\"seed\":{}", direct.seed),
        format!("\"steps\":{}", direct.steps),
        format!(
            "\"models\":{{\"dit\":{},\"text\":{},\"video_vae\":{},\"audio_vae\":{}}}",
            json_quote(&models.dit),
            json_quote(&models.text),
            json_quote(&models.video_vae),
            json_quote(&models.audio_vae)
        ),
        format!("\"output\":{}", json_quote(&output_rel)),
    ];
    if let Some((path, strength)) = turbo {
        fields.push(format!(
            "\"turbo\":{{\"path\":{},\"strength\":{}}}",
            json_quote(&path),
            strength
        ));
    }
    if has_references {
        let mut references = Vec::new();
        for picture in &images {
            references.push(format!(
                "{{\"picture\":{}}}",
                json_quote(&to_request_path(picture)?)
            ));
        }
        for video in &direct.videos {
            references.push(format!(
                "{{\"video\":{}}}",
                json_quote(&to_request_path(video)?)
            ));
        }
        for audio in &direct.audios {
            references.push(format!(
                "{{\"audio\":{}}}",
                json_quote(&to_request_path(audio)?)
            ));
        }
        fields.push(format!("\"references\":[{}]", references.join(",")));
    }
    let body = format!("{{{}}}", fields.join(","));
    let request_path = temp.dir.join("request.json");
    std::fs::write(&request_path, body).map_err(|error| format!("写入临时请求失败：{error}"))?;
    let mut request = GenerateRequest::read(&request_path).map_err(|error| error.to_string())?;
    // 临时目录退出即删，报告中的成品路径不能再通过该目录的 .. 解析。
    request.output = output_abs;
    Ok((request, temp))
}

fn ensure_output_available(
    request: &GenerateRequest,
    options: &GenerateOptions,
) -> Result<(), String> {
    if options.overwrite {
        return Ok(());
    }
    let mut paths = vec![request.output_abs()];
    if options.save_wav {
        paths.push(request.output_abs().with_extension("wav"));
    }
    if let Some(latent) = &options.save_latent {
        let cwd = std::env::current_dir().map_err(|error| format!("读取当前目录失败：{error}"))?;
        paths.push(absolute_lexical(latent, &cwd)?);
    }
    for path in paths {
        if path.exists() {
            return Err(format!(
                "输出文件已存在：{}；使用 --overwrite 允许替换（失败时保留旧文件）",
                path.display()
            ));
        }
    }
    Ok(())
}

/// 生成预检查（素材文件 + 模型文件 + turbo 登记）。
///
/// `lora_catalog` 为 None 时用默认 `catalog/v100.json`；`video_only` 时
/// 无音频请求可缺音频 VAE。
fn validate_generate_preflight(
    request: &GenerateRequest,
    catalog_root: &str,
    lora_catalog: Option<&str>,
    video_only: bool,
) -> Result<(), String> {
    request
        .check_media_files()
        .map_err(|error| error.to_string())?;
    let root = Path::new(catalog_root);
    for (name, relative) in [
        ("dit", &request.models.dit),
        ("text", &request.models.text),
        ("video_vae", &request.models.video_vae),
        ("audio_vae", &request.models.audio_vae),
    ] {
        if video_only && !request.has_audio() && name == "audio_vae" {
            continue;
        }
        let path = root.join(relative);
        if !path.is_file() {
            return Err(format!("模型文件缺失（models.{name}）：{}", path.display()));
        }
    }
    if request.turbo.is_some() {
        let catalog_path = lora_catalog.unwrap_or("catalog/v100.json");
        let catalog = v100h3rt::lora::parse::Catalog::load(Path::new(catalog_path))
            .map_err(|error| format!("读取 LoRA 登记表 {catalog_path} 失败：{error}"))?;
        request
            .validate_turbo(&catalog)
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

/// `--backend-config` `text` 段的规范化摘要（generate --saved-prompt 带
/// backend-config 时，用于重核 input_fingerprint 全值）。
///
/// 只解析 JSON，不装载任何权重。
/// 错误条件：config 不可读 / JSON 解析失败 / `text` 不是对象（文案与
/// `load_encode_text_backend` 一致）。
fn text_config_digest(config_path: &Path) -> Result<Vec<u8>, String> {
    let config_text = std::fs::read_to_string(config_path)
        .map_err(|error| format!("backend-config 不可读：{error}"))?;
    let root = v100h3rt::json::parse(&config_text)
        .map_err(|error| format!("backend-config JSON 解析失败：{error}"))?;
    let text_cfg = json_object(&root, "text")?;
    Ok(prompt_store::config_digest(text_cfg))
}

/// `--saved-prompt` 加载 + 校验（GPU/VAE 资源初始化之前）。
///
/// 顺序：请求 DiT 头（只读头，推导 text_dim）→ 提示词文件读取与结构
/// 校验（format/形状/有限值/L>0/E==text_dim）→ 标签与 input_fingerprint
/// 逐分量重核（提示词文本/文本模型/参考素材实际视觉预处理输入；带
/// backend-config 时再核全值）。详见 `prompt_store::load_for_request`。
///
/// 错误条件：DiT 头不可读（带路径）；提示词文件不可读/结构不符（带
/// 提示词文件路径）；分量不符（Spec，带提示词文件路径与分量）。
fn load_saved_prompt(
    options: &GenerateOptions,
    request: &GenerateRequest,
) -> Result<Option<prompt_store::PromptStore>, String> {
    let Some(path) = &options.saved_prompt else {
        return Ok(None);
    };
    let cwd = std::env::current_dir().map_err(|error| format!("读取当前目录失败：{error}"))?;
    let prompt_path = absolute_lexical(path, &cwd)?;
    // DiT 头：只读头部推导 text_dim，不装载权重。
    let dit_path = Path::new(&options.catalog_root).join(&request.models.dit);
    let index = Index::open(&dit_path).map_err(|error| format!("打开 DiT 权重失败：{error}"))?;
    let spec =
        ModelSpec::from_header(&index).map_err(|error| format!("DiT 规格推导失败：{error}"))?;
    let text_dim = spec.text_dim;
    drop(index);
    // 带 --backend-config 时，额外重核 input_fingerprint 全值（文本配置段）。
    let config_digest = match options.backend_config.as_deref() {
        Some(config_path) => Some(text_config_digest(Path::new(config_path))?),
        None => None,
    };
    let tool = match (&options.ffmpeg, &options.ffprobe) {
        (Some(ffmpeg), Some(ffprobe)) => FfmpegTool::with_paths(ffmpeg.clone(), ffprobe.clone()),
        (Some(ffmpeg), None) => FfmpegTool::with_paths(ffmpeg.clone(), "ffprobe"),
        (None, Some(ffprobe)) => FfmpegTool::with_paths("ffmpeg", ffprobe.clone()),
        (None, None) => FfmpegTool::default_paths(),
    };
    let store = prompt_store::load_for_request(
        &prompt_path,
        request,
        text_dim,
        &tool,
        config_digest.as_deref(),
    )
    .map_err(|error| error.to_string())?;
    eprintln!(
        "复用保存的提示词：{}（L={}，hidden={}；跳过文本编码）",
        prompt_path.display(),
        store.token_count,
        store.hidden
    );
    Ok(Some(store))
}

fn run_generate(args: &[String]) -> ExitCode {
    let options = match parse_generate_options(args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("generate: {message}");
            return ExitCode::from(1);
        }
    };
    // 解析 + 校验（家族/几何/素材上限/turbo 强度/跨家族混用，均带诊断）。
    let mut _request_temp: Option<TempRequest> = None;
    let request = match &options.source {
        GenerateSource::Request(path) => match GenerateRequest::read(Path::new(path)) {
            Ok(request) => request,
            Err(error) => {
                eprintln!("generate: {error}");
                return ExitCode::from(1);
            }
        },
        GenerateSource::Direct(direct) => {
            match build_direct_request(direct, &options.catalog_root, options.video_only) {
                Ok((request, temp)) => {
                    _request_temp = Some(temp);
                    request
                }
                Err(error) => {
                    eprintln!("generate: {error}");
                    return ExitCode::from(1);
                }
            }
        }
    };
    if let Err(message) = ensure_output_available(&request, &options) {
        eprintln!("generate: {message}");
        return ExitCode::from(1);
    }
    if let Err(message) = validate_generate_preflight(
        &request,
        &options.catalog_root,
        options.lora_catalog.as_deref(),
        options.video_only,
    ) {
        eprintln!("generate: 预检查失败：{message}");
        return ExitCode::from(1);
    }
    // --saved-prompt：在任何 GPU/VAE 资源初始化之前读取并校验提示词文件
    // （只读 DiT 头推导 text_dim；素材侧只做 probe/解复用/展示预处理）。
    let saved_prompt = match load_saved_prompt(&options, &request) {
        Ok(store) => store,
        Err(message) => {
            eprintln!("generate: {message}");
            return ExitCode::from(1);
        }
    };
    let started = Instant::now();
    print_stage_plan(&request);
    let mut executor = if options.host_reference {
        match build_host_executor(&request, &options) {
            Ok(executor) => executor,
            Err(message) => {
                eprintln!("generate: {message}");
                return ExitCode::from(1);
            }
        }
    } else {
        #[cfg(not(feature = "sm70"))]
        {
            // 默认构建无 GPU 后端：停在执行之前，不静默跑 CPU。
            println!("GPU 执行需要 --features sm70 构建（项目内 native 运行时与 CUDA 工具链）");
            println!(
                "主机参考前向仅允许 --host-reference 调试开关（且须 --backend-config 声明结构）"
            );
            println!("CUDA_VISIBLE_DEVICES 由调用方传；本 CLI 不调度显卡、不动其他用户进程");
            return ExitCode::from(2);
        }
        #[cfg(feature = "sm70")]
        {
            match build_gpu_generate_executor(&request, &options) {
                Ok(executor) => executor,
                Err(message) => {
                    eprintln!("generate: {message}");
                    return ExitCode::from(1);
                }
            }
        }
    };
    if let Some(store) = &saved_prompt {
        match executor.inject_saved_prompt(store.context.clone(), store.tags.clone()) {
            Ok(()) => {}
            Err(error) => {
                eprintln!("generate: 注入保存的提示词失败：{error}");
                return ExitCode::from(1);
            }
        }
    }
    if options.host_reference && options.video_only {
        executor.video_only(options.overwrite);
    }
    eprintln!("阶段计时 初始化 {:.3} s", started.elapsed().as_secs_f64());
    match executor.run() {
        Ok(report) => {
            print_generate_report(&report);
            println!("  耗时：{:.3} s", started.elapsed().as_secs_f64());
            ExitCode::SUCCESS
        }
        Err(stage_error) => {
            eprintln!(
                "generate: 阶段 {:?} 执行失败：{}",
                stage_error.stage, stage_error.source
            );
            if stage_error.requested_bytes > 0 {
                eprintln!("  本次申请：{} 字节", stage_error.requested_bytes);
            }
            eprintln!("  耗时：{:.3} s", started.elapsed().as_secs_f64());
            ExitCode::from(2)
        }
    }
}

/// 阶段计划打印（mode/家族/网格/阶段序列/素材/输出）。
fn print_stage_plan(request: &GenerateRequest) {
    println!(
        "请求：family {:?}，mode {:?}，\"{}\"",
        request.family,
        request.mode(),
        request.prompt
    );
    println!(
        "  几何：{}×{}，请求 {} 帧 → 网格 F={}, T_v={}, T_a={}，视频 token {}",
        request.width,
        request.height,
        request.frames_req,
        request.grid.frames,
        request.grid.video_t,
        request.grid.audio_t,
        request.grid.video_tokens
    );
    if let Some(turbo) = &request.turbo {
        println!("  turbo：{}（strength {}）", turbo.path, turbo.strength);
    }
    let (pictures, clips, audios) = request.reference_counts();
    if pictures + clips + audios > 0 {
        println!("  素材：图 {pictures}，剪辑 {clips}，独立音频 {audios}");
    }
    println!("  输出：{}", request.output_abs().display());
}

/// 运行报告打印。
fn print_generate_report(report: &v100h3rt::pipeline::execute::GenerateReport) {
    println!("执行完成：");
    println!("  mode {:?}，family {:?}", report.mode, report.family);
    println!(
        "  阶段：{}",
        report
            .stages
            .iter()
            .map(|stage| format!("{stage:?}"))
            .collect::<Vec<_>>()
            .join(" → ")
    );
    println!(
        "  帧 {}（请求 {}），音频 {} 样本，token {}",
        report.frames_actual, report.frames_requested, report.audio_samples, report.token_total
    );
    println!("  输出：{}", report.output.display());
    if let Some(latent) = &report.latent_output {
        println!("  latent：{}", latent.display());
    }
    if let Some(wav) = &report.wav_output {
        println!("  wav：{}", wav.display());
    }
    if !report.window_summaries.is_empty() {
        println!("  分窗：");
        for summary in &report.window_summaries {
            println!(
                "    窗 {}：latent {} 帧 / 像素 {} 帧 / 音频 {} 样本 / token {} / {} 步",
                summary.window,
                summary.latent_frames,
                summary.frames,
                summary.audio_samples,
                summary.token_total,
                summary.steps
            );
        }
        if let Some(continuity) = &report.continuity {
            for pair in &continuity.pairs {
                println!(
                    "    窗 {}→{} 重叠区：视频 rel-L2 {:.2e} / 余弦 {:.6}，音频 rel-L2 {:.2e} / 余弦 {:.6}",
                    pair.prev,
                    pair.next,
                    pair.continuity.rel_l2_video,
                    pair.continuity.cosine_video,
                    pair.continuity.rel_l2_audio,
                    pair.continuity.cosine_audio
                );
            }
            for (window_index, check) in continuity.av_sync.iter().enumerate() {
                if !check.ok {
                    println!(
                        "    窗 {} 声画同步 ✗：规划音频区间 [ {}, {} )，实际 {} 样本",
                        window_index,
                        check.expected_audio.0,
                        check.expected_audio.1,
                        check.actual_audio_samples
                    );
                }
            }
        }
    }
}

// ===========================================================================
// encode-prompt：请求 → 校验 → 提示词后端 → 编码 + 保存
// ===========================================================================
//
// 退出码：0 = 成功；1 = 参数/请求/校验失败；2 = 执行（编码）失败。只跑
// 提示词链路（解复用 + 展示预处理、视觉塔、BPE、MRoPE、Qwen prefill），
// 不加载 DiT/VAE/采样器，不生成视频；不检查/不终止/不驱逐其他用户 GPU
// 进程，CUDA_VISIBLE_DEVICES 由调用方传。

fn run_encode(args: &[String]) -> ExitCode {
    let options = match parse_encode_options(args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("encode-prompt: {message}");
            return ExitCode::from(1);
        }
    };
    // 构建门控：默认构建且未带 --host-reference 时提前失败（不读任何文件）。
    if !options.host_reference {
        #[cfg(not(feature = "sm70"))]
        {
            println!("GPU 执行需要 --features sm70 构建（项目内 native 运行时与 CUDA 工具链）");
            println!(
                "主机参考前向仅允许 --host-reference 调试开关（且须 --backend-config 声明结构）"
            );
            println!("CUDA_VISIBLE_DEVICES 由调用方传；本 CLI 不调度显卡、不动其他用户进程");
            return ExitCode::from(2);
        }
    }
    // 构造/读取请求（与 run_generate 相同；直接模式 seed/steps 固定 0/8）。
    let mut _request_temp: Option<TempRequest> = None;
    let request = match &options.source {
        GenerateSource::Request(path) => match GenerateRequest::read(Path::new(path)) {
            Ok(request) => request,
            Err(error) => {
                eprintln!("encode-prompt: {error}");
                return ExitCode::from(1);
            }
        },
        GenerateSource::Direct(direct) => {
            match build_direct_request(direct, &options.catalog_root, false) {
                Ok((request, temp)) => {
                    _request_temp = Some(temp);
                    request
                }
                Err(error) => {
                    eprintln!("encode-prompt: {error}");
                    return ExitCode::from(1);
                }
            }
        }
    };
    // 输出文件检查（提示词文件，与请求 JSON 的视频 output 无关）。
    let cwd = match std::env::current_dir() {
        Ok(cwd) => cwd,
        Err(error) => {
            eprintln!("encode-prompt: 读取当前目录失败：{error}");
            return ExitCode::from(1);
        }
    };
    let output_abs = match absolute_lexical(&options.output, &cwd) {
        Ok(path) => path,
        Err(error) => {
            eprintln!("encode-prompt: {error}");
            return ExitCode::from(1);
        }
    };
    if output_abs.is_dir() {
        eprintln!("encode-prompt: 输出路径是目录：{}", output_abs.display());
        return ExitCode::from(1);
    }
    if output_abs.exists() && !options.overwrite {
        eprintln!(
            "encode-prompt: 输出文件已存在：{}；使用 --overwrite 允许替换（失败时保留旧文件）",
            output_abs.display()
        );
        return ExitCode::from(1);
    }
    if let Err(message) = validate_generate_preflight(&request, &options.catalog_root, None, false)
    {
        eprintln!("encode-prompt: 预检查失败：{message}");
        return ExitCode::from(1);
    }
    let started = Instant::now();
    // 构造提示词后端（只解析 config + 读 DiT 头，不装载权重）。
    let config_path = Path::new(&options.backend_config);
    let catalog_root = Path::new(&options.catalog_root);
    let (prompt_host, config_digest) = if options.host_reference {
        match build_host_prompt_host(config_path, catalog_root, &request) {
            Ok(backend) => backend,
            Err(message) => {
                eprintln!("encode-prompt: {message}");
                return ExitCode::from(1);
            }
        }
    } else {
        #[cfg(feature = "sm70")]
        {
            match build_gpu_prompt_host(config_path, catalog_root, &request) {
                Ok(backend) => backend,
                Err(message) => {
                    eprintln!("encode-prompt: {message}");
                    return ExitCode::from(1);
                }
            }
        }
        #[cfg(not(feature = "sm70"))]
        {
            // 不可达：默认构建非 host-reference 已在构建门控退出（2）。
            unreachable!("默认构建非 --host-reference 已在构建门控退出")
        }
    };
    // FFmpeg 工具链（路径可配；缺失在执行期报「工具缺失」）。
    let tool = match (&options.ffmpeg, &options.ffprobe) {
        (Some(ffmpeg), Some(ffprobe)) => FfmpegTool::with_paths(ffmpeg.clone(), ffprobe.clone()),
        (Some(ffmpeg), None) => FfmpegTool::with_paths(ffmpeg.clone(), "ffprobe"),
        (None, Some(ffprobe)) => FfmpegTool::with_paths("ffmpeg", ffprobe.clone()),
        (None, None) => FfmpegTool::default_paths(),
    };
    // 编码 + 写文件（编码阶段失败退出 2）。
    match prompt_store::encode_to_file(
        &request,
        &prompt_host,
        &tool,
        &request.models.text,
        &config_digest,
        &output_abs,
        options.overwrite,
    ) {
        Ok(report) => {
            println!(
                "编码完成：tokens={}，hidden={}，视觉素材={}，input_fingerprint={:x}",
                report.token_count, report.hidden, report.materials, report.input_fingerprint
            );
            println!("输出：{}", report.output.display());
            println!("耗时：{:.3} s", report.elapsed.as_secs_f64());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("encode-prompt: 编码失败：{error}");
            eprintln!("  耗时：{:.3} s", started.elapsed().as_secs_f64());
            ExitCode::from(2)
        }
    }
}

// ===========================================================================
// encode-prompts / generate-batch：提示词目录批处理
// ===========================================================================

struct PreparedEncodeJob {
    id: String,
    request: GenerateRequest,
}

struct PreparedGenerateJob {
    id: String,
    request: GenerateRequest,
    store: prompt_store::PromptStore,
    options: GenerateOptions,
}

fn validate_batch_job_id(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id == "."
        || id == ".."
        || id.contains('/')
        || id.contains('\\')
        || id.contains('\0')
    {
        return Err(format!("批量任务 id 非法：{id:?}"));
    }
    Ok(())
}

fn collect_request_files(dir: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|error| format!("读取请求目录 {} 失败：{error}", dir.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| format!("遍历请求目录失败：{error}"))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_json = path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("json"))
            .unwrap_or(false);
        if is_json {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(format!("请求目录中没有 *.json 文件：{}", dir.display()));
    }
    let mut ids = HashSet::new();
    let mut jobs = Vec::with_capacity(paths.len());
    for path in paths {
        let id = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| format!("请求文件名不是有效 UTF-8：{}", path.display()))?
            .to_owned();
        validate_batch_job_id(&id)?;
        if !ids.insert(id.clone()) {
            return Err(format!("批量任务 id 重复：{id}"));
        }
        jobs.push((id, path));
    }
    Ok(jobs)
}

fn absolute_request_path(
    request: &GenerateRequest,
    path: &Path,
    cwd: &Path,
) -> Result<String, String> {
    let resolved = request.resolve(path);
    let text = resolved
        .to_str()
        .ok_or_else(|| format!("素材路径不是有效 UTF-8：{}", resolved.display()))?;
    let absolute = absolute_lexical(text, cwd)?;
    absolute
        .to_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("素材绝对路径不是有效 UTF-8：{}", absolute.display()))
}

fn normalized_batch_request_json(
    request: &GenerateRequest,
    id: &str,
    cwd: &Path,
) -> Result<String, String> {
    let family = match request.family {
        Family::Ref2va => "ref2va",
    };
    let mut references = Vec::new();
    for reference in &request.references {
        match reference {
            Reference::Picture(path) => references.push(format!(
                "{{\"picture\":{}}}",
                json_quote(&absolute_request_path(request, path, cwd)?)
            )),
            Reference::Clip { video, soundtrack } => {
                let mut fields = vec![format!(
                    "\"video\":{}",
                    json_quote(&absolute_request_path(request, video, cwd)?)
                )];
                if let Some(soundtrack) = soundtrack {
                    fields.push(format!(
                        "\"soundtrack\":{}",
                        json_quote(&absolute_request_path(request, soundtrack, cwd)?)
                    ));
                }
                references.push(format!("{{{}}}", fields.join(",")));
            }
            Reference::Audio(path) => references.push(format!(
                "{{\"audio\":{}}}",
                json_quote(&absolute_request_path(request, path, cwd)?)
            )),
        }
    }
    let mut fields = vec![
        format!("\"family\":{}", json_quote(family)),
        format!("\"prompt\":{}", json_quote(&request.prompt)),
        format!("\"width\":{}", request.width),
        format!("\"height\":{}", request.height),
        format!("\"frames\":{}", request.frames_req),
        format!("\"seed\":{}", request.seed),
        format!("\"steps\":{}", request.steps),
        format!(
            "\"models\":{{\"dit\":{},\"text\":{},\"video_vae\":{},\"audio_vae\":{}}}",
            json_quote(&request.models.dit),
            json_quote(&request.models.text),
            json_quote(&request.models.video_vae),
            json_quote(&request.models.audio_vae)
        ),
    ];
    if let Some(turbo) = &request.turbo {
        fields.push(format!(
            "\"turbo\":{{\"path\":{},\"strength\":{}}}",
            json_quote(&turbo.path),
            turbo.strength
        ));
    }
    if !references.is_empty() {
        fields.push(format!("\"references\":[{}]", references.join(",")));
    }
    fields.push(format!(
        "\"output\":{}",
        json_quote(&format!("../outputs/{id}.mp4"))
    ));
    Ok(format!("{{{}}}", fields.join(",")))
}

fn write_batch_manifest(dir: &Path, jobs: &[BatchManifestJob]) -> Result<(), String> {
    let mut lines = vec![
        "{".to_owned(),
        format!("  \"format\": {},", json_quote(BATCH_FORMAT)),
        "  \"jobs\": [".to_owned(),
    ];
    for (index, job) in jobs.iter().enumerate() {
        let comma = if index + 1 == jobs.len() { "" } else { "," };
        lines.push(format!(
            "    {{\"id\":{},\"prompt\":{},\"request\":{}}}{comma}",
            json_quote(&job.id),
            json_quote(&job.prompt),
            json_quote(&job.request)
        ));
    }
    lines.push("  ]".to_owned());
    lines.push("}".to_owned());
    let text = lines.join("\n") + "\n";
    std::fs::write(dir.join(BATCH_MANIFEST_NAME), text)
        .map_err(|error| format!("写入批量清单失败：{error}"))
}

fn validate_batch_relative_path(value: &str, label: &str) -> Result<(), String> {
    if value.is_empty() {
        return Err(format!("{label} 不能为空"));
    }
    let path = Path::new(value);
    if path.is_absolute() {
        return Err(format!("{label} 必须是相对提示词目录的路径：{value}"));
    }
    let mut normal = 0usize;
    for component in path.components() {
        match component {
            Component::Normal(_) => normal += 1,
            _ => return Err(format!("{label} 不能包含 . / ..：{value}")),
        }
    }
    if normal == 0 || value.contains('\\') {
        return Err(format!("{label} 路径非法：{value}"));
    }
    Ok(())
}

fn read_batch_manifest(prompt_dir: &Path) -> Result<Vec<BatchManifestJob>, String> {
    let path = prompt_dir.join(BATCH_MANIFEST_NAME);
    let text = std::fs::read_to_string(&path)
        .map_err(|error| format!("读取批量清单 {} 失败：{error}", path.display()))?;
    let root = v100h3rt::json::parse(&text).map_err(|error| {
        format!(
            "批量清单 JSON 解析失败：{}（offset {}）",
            error.message, error.offset
        )
    })?;
    let entries = root
        .as_object()
        .ok_or_else(|| "批量清单顶层必须是对象".to_owned())?;
    let mut format = None;
    let mut items = None;
    for (key, value) in entries {
        match key.as_str() {
            "format" => {
                format = Some(
                    value
                        .as_str()
                        .ok_or_else(|| "批量清单 format 必须是字符串".to_owned())?,
                )
            }
            "jobs" => {
                items = Some(
                    value
                        .as_array()
                        .ok_or_else(|| "批量清单 jobs 必须是数组".to_owned())?,
                )
            }
            other => return Err(format!("批量清单未知字段 {other:?}")),
        }
    }
    let format = format.ok_or_else(|| "批量清单缺少 format".to_owned())?;
    if format != BATCH_FORMAT {
        return Err(format!(
            "批量清单 format 不符：实际 {format:?}，期望 {BATCH_FORMAT:?}"
        ));
    }
    let items = items.ok_or_else(|| "批量清单缺少 jobs".to_owned())?;
    if items.is_empty() {
        return Err("批量清单 jobs 不能为空".to_owned());
    }
    let mut jobs = Vec::with_capacity(items.len());
    let mut ids = HashSet::new();
    let mut prompts = HashSet::new();
    let mut requests = HashSet::new();
    for (index, item) in items.iter().enumerate() {
        let fields = item
            .as_object()
            .ok_or_else(|| format!("批量清单 jobs[{index}] 必须是对象"))?;
        let mut id = None;
        let mut prompt = None;
        let mut request = None;
        for (key, value) in fields {
            let slot = match key.as_str() {
                "id" => &mut id,
                "prompt" => &mut prompt,
                "request" => &mut request,
                other => return Err(format!("批量清单 jobs[{index}] 未知字段 {other:?}")),
            };
            let text = value
                .as_str()
                .ok_or_else(|| format!("批量清单 jobs[{index}].{key} 必须是字符串"))?;
            if slot.replace(text.to_owned()).is_some() {
                return Err(format!("批量清单 jobs[{index}].{key} 重复"));
            }
        }
        let id = id.ok_or_else(|| format!("批量清单 jobs[{index}] 缺少 id"))?;
        let prompt = prompt.ok_or_else(|| format!("批量清单 jobs[{index}] 缺少 prompt"))?;
        let request = request.ok_or_else(|| format!("批量清单 jobs[{index}] 缺少 request"))?;
        validate_batch_job_id(&id)?;
        validate_batch_relative_path(&prompt, &format!("jobs[{index}].prompt"))?;
        validate_batch_relative_path(&request, &format!("jobs[{index}].request"))?;
        if !ids.insert(id.clone()) {
            return Err(format!("批量清单 id 重复：{id}"));
        }
        if !prompts.insert(prompt.clone()) {
            return Err(format!("批量清单 prompt 路径重复：{prompt}"));
        }
        if !requests.insert(request.clone()) {
            return Err(format!("批量清单 request 路径重复：{request}"));
        }
        jobs.push(BatchManifestJob {
            id,
            prompt,
            request,
        });
    }
    Ok(jobs)
}

fn stamp_now() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0)
}

fn batch_sibling_temp(target: &Path, tag: &str) -> PathBuf {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let name = target
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("batch");
    parent.join(format!(
        ".{name}.{tag}.{}.{}",
        std::process::id(),
        stamp_now()
    ))
}

fn validate_batch_prompt_output(
    output_abs: &Path,
    requests_dir: &Path,
    overwrite: bool,
) -> Result<(), String> {
    if output_abs == requests_dir || requests_dir.starts_with(output_abs) {
        return Err(format!(
            "批量输出目录不能等于或包含输入请求目录：输出 {}，请求 {}",
            output_abs.display(),
            requests_dir.display()
        ));
    }
    if !output_abs.exists() {
        return Ok(());
    }
    if !output_abs.is_dir() {
        return Err(format!("批量输出路径不是目录：{}", output_abs.display()));
    }
    let nonempty = std::fs::read_dir(output_abs)
        .map_err(|error| format!("读取批量输出目录失败：{error}"))?
        .next()
        .is_some();
    if !nonempty {
        return Ok(());
    }
    if !overwrite {
        return Err(format!(
            "批量输出目录非空：{}；使用 --overwrite 允许替换整个批量目录",
            output_abs.display()
        ));
    }
    let manifest = output_abs.join(BATCH_MANIFEST_NAME);
    if !manifest.is_file() {
        return Err(format!(
            "拒绝覆盖非批量目录：{}（缺少 {BATCH_MANIFEST_NAME}）",
            output_abs.display()
        ));
    }
    read_batch_manifest(output_abs)
        .map_err(|error| format!("拒绝覆盖：已有输出目录的批量清单无效（{error}）"))?;
    Ok(())
}

fn publish_batch_dir(stage: &Path, target: &Path) -> Result<(), String> {
    if !target.exists() {
        return std::fs::rename(stage, target)
            .map_err(|error| format!("发布批量目录失败：{error}"));
    }
    let backup = batch_sibling_temp(target, "backup");
    std::fs::rename(target, &backup)
        .map_err(|error| format!("备份旧批量目录 {} 失败：{error}", target.display()))?;
    if let Err(error) = std::fs::rename(stage, target) {
        let _ = std::fs::rename(&backup, target);
        return Err(format!("发布批量目录失败（已恢复旧目录）：{error}"));
    }
    if let Err(error) = std::fs::remove_dir_all(&backup) {
        eprintln!("警告：旧批量目录备份清理失败 {}：{error}", backup.display());
    }
    Ok(())
}

fn batch_ffmpeg_tool(ffmpeg: &Option<String>, ffprobe: &Option<String>) -> FfmpegTool {
    match (ffmpeg, ffprobe) {
        (Some(ffmpeg), Some(ffprobe)) => FfmpegTool::with_paths(ffmpeg.clone(), ffprobe.clone()),
        (Some(ffmpeg), None) => FfmpegTool::with_paths(ffmpeg.clone(), "ffprobe"),
        (None, Some(ffprobe)) => FfmpegTool::with_paths("ffmpeg", ffprobe.clone()),
        (None, None) => FfmpegTool::default_paths(),
    }
}

fn run_encode_prompts(args: &[String]) -> ExitCode {
    let options = match parse_encode_prompts_options(args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("encode-prompts: {message}");
            return ExitCode::from(1);
        }
    };
    if !options.host_reference {
        #[cfg(not(feature = "sm70"))]
        {
            println!("GPU 执行需要 --features sm70 构建（项目内 native 运行时与 CUDA 工具链）");
            println!(
                "主机参考前向仅允许 --host-reference 调试开关（且须 --backend-config 声明结构）"
            );
            println!("CUDA_VISIBLE_DEVICES 由调用方传；本 CLI 不调度显卡、不动其他用户进程");
            return ExitCode::from(2);
        }
    }
    let cwd = match std::env::current_dir() {
        Ok(cwd) => cwd,
        Err(error) => {
            eprintln!("encode-prompts: 读取当前目录失败：{error}");
            return ExitCode::from(1);
        }
    };
    let requests_dir = match absolute_lexical(&options.requests_dir, &cwd) {
        Ok(path) => path,
        Err(message) => {
            eprintln!("encode-prompts: {message}");
            return ExitCode::from(1);
        }
    };
    if !requests_dir.is_dir() {
        eprintln!(
            "encode-prompts: 请求目录不存在或不是目录：{}",
            requests_dir.display()
        );
        return ExitCode::from(1);
    }
    let output_abs = match absolute_lexical(&options.output_dir, &cwd) {
        Ok(path) => path,
        Err(message) => {
            eprintln!("encode-prompts: {message}");
            return ExitCode::from(1);
        }
    };
    if let Err(message) =
        validate_batch_prompt_output(&output_abs, &requests_dir, options.overwrite)
    {
        eprintln!("encode-prompts: {message}");
        return ExitCode::from(1);
    }
    let files = match collect_request_files(&requests_dir) {
        Ok(files) => files,
        Err(message) => {
            eprintln!("encode-prompts: {message}");
            return ExitCode::from(1);
        }
    };

    let mut jobs = Vec::with_capacity(files.len());
    for (id, path) in files {
        let request = match GenerateRequest::read(&path) {
            Ok(request) => request,
            Err(error) => {
                eprintln!("encode-prompts: 任务 {id} 读取失败：{error}");
                return ExitCode::from(1);
            }
        };
        if let Err(message) =
            validate_generate_preflight(&request, &options.catalog_root, None, false)
        {
            eprintln!("encode-prompts: 任务 {id} 预检查失败：{message}");
            return ExitCode::from(1);
        }
        jobs.push(PreparedEncodeJob { id, request });
    }
    let first = &jobs[0];
    for job in &jobs[1..] {
        if job.request.models != first.request.models
            || job.request.turbo != first.request.turbo
            || job.request.steps != first.request.steps
        {
            eprintln!(
                "encode-prompts: 任务 {} 与 {} 的模型/turbo/steps 不一致；同一批量必须共享，便于后续一次装载模型批量采样",
                first.id, job.id
            );
            return ExitCode::from(1);
        }
    }
    let config_path = Path::new(&options.backend_config);
    let catalog_root = Path::new(&options.catalog_root);
    let (prompt_host, config_digest) = if options.host_reference {
        match build_host_prompt_host(config_path, catalog_root, &first.request) {
            Ok(backend) => backend,
            Err(message) => {
                eprintln!("encode-prompts: {message}");
                return ExitCode::from(1);
            }
        }
    } else {
        #[cfg(feature = "sm70")]
        {
            match build_gpu_prompt_host(config_path, catalog_root, &first.request) {
                Ok(backend) => backend,
                Err(message) => {
                    eprintln!("encode-prompts: {message}");
                    return ExitCode::from(1);
                }
            }
        }
        #[cfg(not(feature = "sm70"))]
        {
            unreachable!("默认构建非 --host-reference 已在构建门控退出（2）")
        }
    };
    // 仅批量编码跨提示词保留 Qwen/视觉塔 GPU 会话；单条 generate 的
    // PromptHost 默认在 forward 返回时释放，避免与随后 DiT 叠加显存。
    prompt_host.retain_gpu_cache_across_prompts();
    let tool = batch_ffmpeg_tool(&options.ffmpeg, &options.ffprobe);
    let parent = output_abs.parent().unwrap_or_else(|| Path::new("."));
    if let Err(error) = std::fs::create_dir_all(parent) {
        eprintln!("encode-prompts: 创建输出父目录失败：{error}");
        return ExitCode::from(2);
    }
    let stage = batch_sibling_temp(&output_abs, "stage");
    let result = (|| -> Result<Vec<(String, prompt_store::EncodeReport)>, String> {
        std::fs::create_dir_all(stage.join("prompts"))
            .map_err(|error| format!("创建批量暂存目录失败：{error}"))?;
        std::fs::create_dir_all(stage.join("requests"))
            .map_err(|error| format!("创建请求快照目录失败：{error}"))?;
        let mut manifest_jobs = Vec::with_capacity(jobs.len());
        let mut reports = Vec::with_capacity(jobs.len());
        for (index, job) in jobs.iter().enumerate() {
            let normalized = normalized_batch_request_json(&job.request, &job.id, &cwd)?;
            let request_rel = format!("requests/{}.json", job.id);
            std::fs::write(stage.join(&request_rel), normalized)
                .map_err(|error| format!("写入任务 {} 请求快照失败：{error}", job.id))?;
            let prompt_rel = format!("prompts/{}.safetensors", job.id);
            let prompt_out = stage.join(&prompt_rel);
            let report = prompt_store::encode_to_file(
                &job.request,
                &prompt_host,
                &tool,
                &job.request.models.text,
                &config_digest,
                &prompt_out,
                false,
            )
            .map_err(|error| format!("任务 {} 编码失败：{error}", job.id))?;
            println!(
                "[{}/{}] {}：tokens={} hidden={} 视觉素材={}",
                index + 1,
                jobs.len(),
                job.id,
                report.token_count,
                report.hidden,
                report.materials
            );
            manifest_jobs.push(BatchManifestJob {
                id: job.id.clone(),
                prompt: prompt_rel,
                request: request_rel,
            });
            reports.push((job.id.clone(), report));
        }
        // 整批提示词已编码并落盘：立即归还 Qwen/视觉塔 GPU 显存，再发布目录。
        prompt_host.release_gpu_cache();
        write_batch_manifest(&stage, &manifest_jobs)?;
        publish_batch_dir(&stage, &output_abs)?;
        Ok(reports)
    })();
    // 任一编码任务提前失败也在这里幂等释放缓存后再清理/返回。
    prompt_host.release_gpu_cache();
    match result {
        Ok(reports) => {
            println!("批量编码完成：{} 条", reports.len());
            println!("提示词目录：{}", output_abs.display());
            for (id, report) in reports {
                println!(
                    "  {id}：{}（tokens={}，hidden={}，耗时 {:.3} s）",
                    output_abs
                        .join(format!("prompts/{id}.safetensors"))
                        .display(),
                    report.token_count,
                    report.hidden,
                    report.elapsed.as_secs_f64()
                );
            }
            ExitCode::SUCCESS
        }
        Err(message) => {
            let _ = std::fs::remove_dir_all(&stage);
            eprintln!("encode-prompts: {message}");
            ExitCode::from(2)
        }
    }
}

fn batch_generate_options(base: &GenerateBatchOptions, prompt_path: &Path) -> GenerateOptions {
    GenerateOptions {
        source: GenerateSource::Request(String::new()),
        catalog_root: base.catalog_root.clone(),
        lora_catalog: base.lora_catalog.clone(),
        ffmpeg: base.ffmpeg.clone(),
        ffprobe: base.ffprobe.clone(),
        budget: base.budget,
        host_reference: base.host_reference,
        backend_config: base.backend_config.clone(),
        saved_prompt: Some(prompt_path.to_string_lossy().into_owned()),
        save_latent: None,
        save_wav: base.save_wav,
        video_only: base.video_only,
        window: base.window,
        overwrite: base.overwrite,
    }
}

fn run_generate_batch(args: &[String]) -> ExitCode {
    let options = match parse_generate_batch_options(args) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("generate-batch: {message}");
            return ExitCode::from(1);
        }
    };
    let cwd = match std::env::current_dir() {
        Ok(cwd) => cwd,
        Err(error) => {
            eprintln!("generate-batch: 读取当前目录失败：{error}");
            return ExitCode::from(1);
        }
    };
    let prompt_dir = match absolute_lexical(&options.prompt_dir, &cwd) {
        Ok(path) => path,
        Err(message) => {
            eprintln!("generate-batch: {message}");
            return ExitCode::from(1);
        }
    };
    if !prompt_dir.is_dir() {
        eprintln!(
            "generate-batch: 提示词目录不存在或不是目录：{}",
            prompt_dir.display()
        );
        return ExitCode::from(1);
    }
    let output_dir = match &options.output_dir {
        Some(dir) => match absolute_lexical(dir, &cwd) {
            Ok(path) => path,
            Err(message) => {
                eprintln!("generate-batch: {message}");
                return ExitCode::from(1);
            }
        },
        None => prompt_dir.join("outputs"),
    };
    if output_dir.exists() && !output_dir.is_dir() {
        eprintln!("generate-batch: 输出路径不是目录：{}", output_dir.display());
        return ExitCode::from(1);
    }
    let manifest = match read_batch_manifest(&prompt_dir) {
        Ok(jobs) => jobs,
        Err(message) => {
            eprintln!("generate-batch: {message}");
            return ExitCode::from(1);
        }
    };
    let mut pending: Vec<(String, GenerateRequest, PathBuf, GenerateOptions)> =
        Vec::with_capacity(manifest.len());
    for item in manifest {
        let prompt_path = prompt_dir.join(&item.prompt);
        let request_path = prompt_dir.join(&item.request);
        if !prompt_path.is_file() {
            eprintln!(
                "generate-batch: 任务 {} 的提示词文件不存在：{}",
                item.id,
                prompt_path.display()
            );
            return ExitCode::from(1);
        }
        if !request_path.is_file() {
            eprintln!(
                "generate-batch: 任务 {} 的请求快照不存在：{}",
                item.id,
                request_path.display()
            );
            return ExitCode::from(1);
        }
        let mut request = match GenerateRequest::read(&request_path) {
            Ok(request) => request,
            Err(error) => {
                eprintln!("generate-batch: 任务 {} 读取请求失败：{error}", item.id);
                return ExitCode::from(1);
            }
        };
        if let Err(message) = validate_generate_preflight(
            &request,
            &options.catalog_root,
            options.lora_catalog.as_deref(),
            options.video_only,
        ) {
            eprintln!("generate-batch: 任务 {} 预检查失败：{message}", item.id);
            return ExitCode::from(1);
        }
        if let Some((first_id, first, _, _)) = pending.first() {
            if request.models != first.models
                || request.turbo != first.turbo
                || request.steps != first.steps
            {
                eprintln!(
                    "generate-batch: 任务 {} 与 {} 的模型/turbo/steps 不一致；本批无法复用同一份已装载模型",
                    first_id, item.id
                );
                return ExitCode::from(1);
            }
        }
        request.output = output_dir.join(format!("{}.mp4", item.id));
        let job_options = batch_generate_options(&options, &prompt_path);
        if let Err(message) = ensure_output_available(&request, &job_options) {
            eprintln!("generate-batch: 任务 {} {message}", item.id);
            return ExitCode::from(1);
        }
        pending.push((item.id, request, prompt_path, job_options));
    }
    // 同一批共享同一 DiT/backend-config：只读一次 DiT 头并解析一次文本配置摘要。
    let first_request = &pending[0].1;
    let dit_path = Path::new(&options.catalog_root).join(&first_request.models.dit);
    let dit_index = match Index::open(&dit_path) {
        Ok(index) => index,
        Err(error) => {
            eprintln!("generate-batch: 打开 DiT 权重失败：{error}");
            return ExitCode::from(1);
        }
    };
    let text_dim = match ModelSpec::from_header(&dit_index) {
        Ok(spec) => spec.text_dim,
        Err(error) => {
            eprintln!("generate-batch: DiT 规格推导失败：{error}");
            return ExitCode::from(1);
        }
    };
    drop(dit_index);
    let config_digest = match options.backend_config.as_deref() {
        Some(path) => match text_config_digest(Path::new(path)) {
            Ok(digest) => Some(digest),
            Err(message) => {
                eprintln!("generate-batch: {message}");
                return ExitCode::from(1);
            }
        },
        None => None,
    };
    let tool = batch_ffmpeg_tool(&options.ffmpeg, &options.ffprobe);
    let mut jobs = Vec::with_capacity(pending.len());
    for (id, request, prompt_path, job_options) in pending {
        let store = match prompt_store::load_for_request(
            &prompt_path,
            &request,
            text_dim,
            &tool,
            config_digest.as_deref(),
        ) {
            Ok(store) => store,
            Err(error) => {
                eprintln!("generate-batch: 任务 {id} 复用提示词失败：{error}");
                return ExitCode::from(1);
            }
        };
        eprintln!(
            "任务 {id}：复用保存的提示词 {}（L={}，hidden={}）",
            prompt_path.display(),
            store.token_count,
            store.hidden
        );
        jobs.push(PreparedGenerateJob {
            id,
            request,
            store,
            options: job_options,
        });
    }
    if options.host_reference && options.backend_config.is_none() {
        eprintln!(
            "generate-batch: --host-reference 需要 --backend-config：Qwen/视觉塔/VAE 结构显式声明（不猜）"
        );
        return ExitCode::from(1);
    }
    if !options.host_reference {
        #[cfg(not(feature = "sm70"))]
        {
            println!("GPU 执行需要 --features sm70 构建（项目内 native 运行时与 CUDA 工具链）");
            println!(
                "主机参考前向仅允许 --host-reference 调试开关（且须 --backend-config 声明结构）"
            );
            println!("CUDA_VISIBLE_DEVICES 由调用方传；本 CLI 不调度显卡、不动其他用户进程");
            return ExitCode::from(2);
        }
    }
    if let Err(error) = std::fs::create_dir_all(&output_dir) {
        eprintln!("generate-batch: 创建输出目录失败：{error}");
        return ExitCode::from(2);
    }

    let total = jobs.len();
    let mut executor: Option<Executor> = None;
    for (index, job) in jobs.into_iter().enumerate() {
        println!("批量生成 [{}/{}]：{}", index + 1, total, job.id);
        let started = Instant::now();
        let mut current = if index == 0 {
            print_stage_plan(&job.request);
            let mut built = if options.host_reference {
                match build_host_executor(&job.request, &job.options) {
                    Ok(executor) => executor,
                    Err(message) => {
                        eprintln!("generate-batch: 任务 {} {message}", job.id);
                        return ExitCode::from(1);
                    }
                }
            } else {
                #[cfg(feature = "sm70")]
                {
                    match build_gpu_generate_executor(&job.request, &job.options) {
                        Ok(executor) => executor,
                        Err(message) => {
                            eprintln!("generate-batch: 任务 {} {message}", job.id);
                            return ExitCode::from(1);
                        }
                    }
                }
                #[cfg(not(feature = "sm70"))]
                {
                    unreachable!("默认构建非 --host-reference 已在构建门控退出（2）")
                }
            };
            built.reuse_sampler_across_requests();
            if options.host_reference && options.video_only {
                built.video_only(options.overwrite);
            }
            built
        } else {
            let mut reused = executor.take().expect("首条已构造执行器");
            print_stage_plan(&job.request);
            if let Err(error) = reused.reset_for_request(job.request.clone(), options.window) {
                eprintln!("generate-batch: 任务 {} 切换请求失败：{error}", job.id);
                return ExitCode::from(2);
            }
            if options.host_reference {
                if options.video_only {
                    reused.video_only(options.overwrite);
                }
            } else if !options.video_only {
                match reused.with_async_mux(64, 16, options.overwrite) {
                    Ok(executor) => reused = executor,
                    Err(error) => {
                        eprintln!("generate-batch: 任务 {} 挂接异步封装失败：{error}", job.id);
                        return ExitCode::from(2);
                    }
                }
            }
            reused
        };
        if let Err(error) =
            current.inject_saved_prompt(job.store.context.clone(), job.store.tags.clone())
        {
            eprintln!(
                "generate-batch: 任务 {} 注入保存的提示词失败：{error}",
                job.id
            );
            return ExitCode::from(1);
        }
        eprintln!("阶段计时 初始化 {:.3} s", started.elapsed().as_secs_f64());
        match current.run() {
            Ok(report) => {
                println!("任务 {} 完成：", job.id);
                print_generate_report(&report);
                println!("  耗时：{:.3} s", started.elapsed().as_secs_f64());
                executor = Some(current);
            }
            Err(stage_error) => {
                eprintln!(
                    "generate-batch: 任务 {} 阶段 {:?} 执行失败：{}",
                    job.id, stage_error.stage, stage_error.source
                );
                if stage_error.requested_bytes > 0 {
                    eprintln!("  本次申请：{} 字节", stage_error.requested_bytes);
                }
                eprintln!("  耗时：{:.3} s", started.elapsed().as_secs_f64());
                return ExitCode::from(2);
            }
        }
    }
    println!(
        "批量生成完成：{} 条，输出目录：{}",
        total,
        output_dir.display()
    );
    ExitCode::SUCCESS
}

// ---------------- --host-reference 后端构造（结构显式声明，不猜） ----------------

type JsonValue = v100h3rt::json::Value;

fn json_object<'a>(value: &'a JsonValue, key: &str) -> Result<&'a JsonValue, String> {
    let item = value
        .get(key)
        .ok_or_else(|| format!("backend-config 缺字段 {key:?}"))?;
    if item.as_object().is_none() {
        return Err(format!("backend-config 字段 {key:?} 必须是对象"));
    }
    Ok(item)
}

fn json_str(value: &JsonValue, key: &str) -> Result<String, String> {
    value
        .get(key)
        .and_then(|value| value.as_str())
        .map(|text| text.to_owned())
        .ok_or_else(|| format!("backend-config 缺字符串字段 {key:?}"))
}

fn json_usize(value: &JsonValue, key: &str, scope: &str) -> Result<usize, String> {
    value
        .get(key)
        .and_then(|value| value.as_u64())
        .map(|number| number as usize)
        .ok_or_else(|| format!("backend-config {scope}.{key} 必须是非负整数"))
}

fn json_f32(value: &JsonValue, key: &str, scope: &str) -> Result<f32, String> {
    value
        .get(key)
        .and_then(|value| value.as_f64())
        .map(|number| number as f32)
        .ok_or_else(|| format!("backend-config {scope}.{key} 必须是数"))
}

fn json_f64(value: &JsonValue, key: &str, scope: &str) -> Result<f64, String> {
    value
        .get(key)
        .and_then(|value| value.as_f64())
        .ok_or_else(|| format!("backend-config {scope}.{key} 必须是数"))
}

fn json_bool(value: &JsonValue, key: &str, scope: &str) -> Result<bool, String> {
    value
        .get(key)
        .and_then(|value| value.as_bool())
        .ok_or_else(|| format!("backend-config {scope}.{key} 必须是布尔"))
}

fn json_usize_array(value: &JsonValue, key: &str, scope: &str) -> Result<Vec<usize>, String> {
    let items = value
        .get(key)
        .and_then(|value| value.as_array())
        .ok_or_else(|| format!("backend-config {scope}.{key} 必须是数组"))?;
    let mut out = Vec::with_capacity(items.len());
    for (position, item) in items.iter().enumerate() {
        out.push(
            item.as_u64()
                .ok_or_else(|| format!("backend-config {scope}.{key}[{position}] 必须是整数"))?
                as usize,
        );
    }
    Ok(out)
}

/// [[a, b], ...] 对数组。
fn json_usize_pairs(
    value: &JsonValue,
    key: &str,
    scope: &str,
) -> Result<Vec<(usize, usize)>, String> {
    let items = value
        .get(key)
        .and_then(|value| value.as_array())
        .ok_or_else(|| format!("backend-config {scope}.{key} 必须是数组"))?;
    let mut out = Vec::with_capacity(items.len());
    for (position, item) in items.iter().enumerate() {
        let pair = item
            .as_array()
            .ok_or_else(|| format!("backend-config {scope}.{key}[{position}] 必须是 [a, b]"))?;
        if pair.len() != 2 {
            return Err(format!("backend-config {scope}.{key}[{position}] 须恰两项"));
        }
        let a = pair[0]
            .as_u64()
            .ok_or_else(|| format!("backend-config {scope}.{key}[{position}][0] 必须是整数"))?
            as usize;
        let b = pair[1]
            .as_u64()
            .ok_or_else(|| format!("backend-config {scope}.{key}[{position}][1] 必须是整数"))?
            as usize;
        out.push((a, b));
    }
    Ok(out)
}

fn json_latent_stats(value: &JsonValue, scope: &str) -> Result<LatentStats, String> {
    let latent = json_object(value, "latent")?;
    let mean = json_usize_array_f32(latent, "mean", scope)?;
    let std = json_usize_array_f32(latent, "std", scope)?;
    LatentStats::new(mean, std).map_err(|error| format!("{scope} latent 统计非法：{error}"))
}

fn json_usize_array_f32(value: &JsonValue, key: &str, scope: &str) -> Result<Vec<f32>, String> {
    let items = value
        .get(key)
        .and_then(|value| value.as_array())
        .ok_or_else(|| format!("backend-config {scope}.{key} 必须是数组"))?;
    let mut out = Vec::with_capacity(items.len());
    for (position, item) in items.iter().enumerate() {
        out.push(
            item.as_f64()
                .ok_or_else(|| format!("backend-config {scope}.{key}[{position}] 必须是数"))?
                as f32,
        );
    }
    Ok(out)
}

/// DiT 权重装载：结构从文件头推导（不猜）；`weight.*` 张量解码为 f32
/// 并剥前缀（多余键忽略）。
fn load_dit_weights(
    path: &Path,
) -> Result<(ModelSpec, std::collections::HashMap<String, Vec<f32>>), String> {
    let index = Index::open(path).map_err(|error| format!("打开 DiT 权重失败：{error}"))?;
    let spec =
        ModelSpec::from_header(&index).map_err(|error| format!("DiT 规格推导失败：{error}"))?;
    let mut tensors = std::collections::HashMap::new();
    for info in index.tensors() {
        if !info.name.starts_with("weight.") {
            continue;
        }
        let name = info.name.strip_prefix("weight.").unwrap().to_owned();
        let values = decode_tensor(&index, &info, path)?;
        tensors.insert(name, values);
    }
    Ok((spec, tensors))
}

/// encode-prompt 解析出的文本后端结构（主机参考与 GPU 后端共用）。
///
/// 只解析 backend-config 的 `text` 段并读 DiT 权重头部（核对 `text_dim`），
/// 不装载任何权重。`vision` 仅主机参考为 Some（GPU 文本后端不挂视觉塔）；
/// `text_weights` 为相对 catalog 根解析后的权重路径；`config_digest` 是
/// `text` 段规范化摘要，供 input_fingerprint 用。
struct EncodeTextBackend {
    qwen: QwenConfig,
    source: WeightSource,
    vision: Option<VisionConfig>,
    text_weights: PathBuf,
    config_digest: Vec<u8>,
}

/// 解析 backend-config `text` 段并核对 DiT 头（encode-prompt 共用）。
///
/// 错误条件：config 不可读 / JSON 损坏 / 缺字段 / dtype 不符（文案与
/// generate 现有两处一致：`for_gpu` 为 false 时 int4_convrot 报「INT4
/// ConvRot 未接通」）；Qwen hidden 与 DiT text_dim 不符（backend-config
/// 与模型不一致）；DiT 头不可读（带路径）。
fn load_encode_text_backend(
    config_path: &Path,
    catalog_root: &Path,
    request: &GenerateRequest,
    for_gpu: bool,
) -> Result<EncodeTextBackend, String> {
    let config_text = std::fs::read_to_string(config_path)
        .map_err(|error| format!("backend-config 不可读：{error}"))?;
    let root = v100h3rt::json::parse(&config_text)
        .map_err(|error| format!("backend-config JSON 解析失败：{error}"))?;
    let text_cfg = json_object(&root, "text")?;
    let config_digest = prompt_store::config_digest(text_cfg);
    let text_weights = catalog_root.join(json_str(text_cfg, "weights")?);
    let source = match json_str(text_cfg, "dtype")?.as_str() {
        "bf16" => WeightSource::Bf16(text_weights.clone()),
        "fp16" => WeightSource::Fp16(text_weights.clone()),
        "int4_convrot" if for_gpu => WeightSource::Int4ConvRot(text_weights.clone()),
        other if for_gpu => {
            return Err(format!(
                "text.dtype 须为 bf16/fp16/int4_convrot（实际 {other:?}；其他源格式须先经登记加载路径）"
            ));
        }
        other => {
            return Err(format!(
                "text.dtype 须为 bf16/fp16（实际 {other:?}；INT4 ConvRot 未接通）"
            ));
        }
    };
    let qwen_cfg = json_object(text_cfg, "qwen")?;
    let qwen = QwenConfig {
        vocab: json_usize(qwen_cfg, "vocab", "qwen")?,
        layers: json_usize(qwen_cfg, "layers", "qwen")?,
        hidden: json_usize(qwen_cfg, "hidden", "qwen")?,
        q_heads: json_usize(qwen_cfg, "q_heads", "qwen")?,
        kv_heads: json_usize(qwen_cfg, "kv_heads", "qwen")?,
        head_dim: json_usize(qwen_cfg, "head_dim", "qwen")?,
        ffn: json_usize(qwen_cfg, "ffn", "qwen")?,
        rope_freqs: json_usize(qwen_cfg, "rope_freqs", "qwen")?,
        rope_base: json_f64(qwen_cfg, "rope_base", "qwen")?,
        rms_eps: json_f32(qwen_cfg, "rms_eps", "qwen")?,
    };
    // 主机参考需要视觉塔结构（GPU 文本后端不挂，保持 None）。
    let vision = if for_gpu {
        None
    } else {
        let vision_cfg = json_object(text_cfg, "vision")?;
        let deepstack_layers = match vision_cfg.get("deepstack_layers") {
            None | Some(JsonValue::Null) => None,
            Some(_) => {
                let layers = json_usize_array(vision_cfg, "deepstack_layers", "vision")?;
                if layers.len() != 3 {
                    return Err("vision.deepstack_layers 须恰 3 项（或 null）".to_owned());
                }
                Some([layers[0], layers[1], layers[2]])
            }
        };
        Some(VisionConfig {
            hidden: json_usize(vision_cfg, "hidden", "vision")?,
            out_dim: json_usize(vision_cfg, "out_dim", "vision")?,
            layers: json_usize(vision_cfg, "layers", "vision")?,
            heads: json_usize(vision_cfg, "heads", "vision")?,
            head_dim: json_usize(vision_cfg, "head_dim", "vision")?,
            ffn: json_usize(vision_cfg, "ffn", "vision")?,
            pos_grid: json_usize(vision_cfg, "pos_grid", "vision")?,
            ln_eps: json_f32(vision_cfg, "ln_eps", "vision")?,
            gelu_tanh: json_bool(vision_cfg, "gelu_tanh", "vision")?,
            rotary_theta: json_f32(vision_cfg, "rotary_theta", "vision")?,
            deepstack_layers,
        })
    };
    // DiT 头：只读头部核对 text_dim，不解码任何张量数据。
    let dit_path = catalog_root.join(&request.models.dit);
    let index = Index::open(&dit_path).map_err(|error| format!("打开 DiT 权重失败：{error}"))?;
    let spec =
        ModelSpec::from_header(&index).map_err(|error| format!("DiT 规格推导失败：{error}"))?;
    if qwen.hidden != spec.text_dim {
        return Err(format!(
            "Qwen hidden {} 与 DiT text_dim {} 不符（backend-config 与模型不一致）",
            qwen.hidden, spec.text_dim
        ));
    }
    Ok(EncodeTextBackend {
        qwen,
        source,
        vision,
        text_weights,
        config_digest,
    })
}

/// 主机参考提示词后端（两种构建都可用；`--host-reference` 时选用）。
///
/// 返回 `(PromptHost, text 段摘要)`：DiT 从文件头核对结构；Qwen/视觉塔/
/// 词嵌入的结构与装载方式与 `build_host_executor` 相同（错误文案带
/// 「装载失败：」前缀）。
///
/// 错误条件：config 缺失/字段不符（见 `load_encode_text_backend`）；
/// 权重文件不可读/形状不符（带路径诊断）；组件构造失败。
fn build_host_prompt_host(
    config_path: &Path,
    catalog_root: &Path,
    request: &GenerateRequest,
) -> Result<(PromptHost, Vec<u8>), String> {
    let backend = load_encode_text_backend(config_path, catalog_root, request, false)?;
    let vision = backend
        .vision
        .ok_or_else(|| "内部错误：主机参考后端缺少 vision 段".to_owned())?;
    let qwen_weights = load_qwen(&backend.text_weights, backend.source.clone(), &backend.qwen)
        .map_err(|error| format!("Qwen 权重装载失败：{error}"))?;
    let vision_weights = load_vision(&backend.text_weights, backend.source.clone(), &vision)
        .map_err(|error| format!("视觉塔权重装载失败：{error}"))?;
    let embeds = load_embeddings(
        &backend.text_weights,
        backend.source,
        backend.qwen.vocab,
        backend.qwen.hidden,
    )
    .map_err(|error| format!("词嵌入装载失败：{error}"))?;
    let prompt_host = PromptHost::new(
        LabelSpec::default(),
        Tokenizer::h3().map_err(|error| format!("tokenizer 构造失败：{error}"))?,
        Vision::new(vision, vision_weights).map_err(|error| format!("视觉塔构造失败：{error}"))?,
        Qwen::new(backend.qwen, qwen_weights).map_err(|error| format!("Qwen 构造失败：{error}"))?,
        embeds,
    );
    Ok((prompt_host, backend.config_digest))
}

fn decode_tensor(
    index: &Index,
    info: &v100h3rt::weights::header::TensorInfo,
    path: &Path,
) -> Result<Vec<f32>, String> {
    use std::io::{Read, Seek, SeekFrom};
    use v100h3rt::weights::header::DType;
    let mut file = std::fs::File::open(index.path())
        .map_err(|error| format!("打开 {} 失败：{error}", path.display()))?;
    file.seek(SeekFrom::Start(index.file_offset(info) as u64))
        .map_err(|error| format!("定位 {} 失败：{error}", info.name))?;
    let mut bytes = vec![0u8; info.byte_count()];
    file.read_exact(&mut bytes)
        .map_err(|error| format!("读取 {} 失败：{error}", info.name))?;
    let mut values = Vec::with_capacity(info.element_count());
    match info.dtype {
        DType::F32 => {
            for chunk in bytes.chunks_exact(4) {
                values.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        DType::BF16 => {
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                values.push(f32::from_bits((bits as u32) << 16));
            }
        }
        DType::F16 => {
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                values.push(v100h3rt::text::weights::f16_to_f32(bits));
            }
        }
        other => {
            return Err(format!(
                "{} 精度 {:?} 不支持（主机参考仅 F32/FP16/BF16）",
                info.name, other
            ));
        }
    }
    Ok(values)
}

/// `sm70` 生产 generate 后端构造：DiT/VAE 由 `build_gpu_executor` 按
/// 权重头与 h3 登记结构装载；文本提示词后端沿用 `--backend-config` 的
/// 显式结构（纯文本 Qwen/词嵌入，键名按 catalog 7 号 schema，不猜）。
///
/// 错误条件：缺 `--backend-config`（`--saved-prompt` 除外：不构造文本
/// 后端）；配置/权重不可读；Qwen hidden 与 DiT text_dim 不符；GPU
/// 执行器构造失败（带底层原因）。
#[cfg(feature = "sm70")]
fn build_gpu_generate_executor(
    request: &GenerateRequest,
    options: &GenerateOptions,
) -> Result<Executor, String> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES")
        .map_err(|_| "TP4 需要调用方显式设置 CUDA_VISIBLE_DEVICES 为四张互联的卡".to_owned())?;
    let cards: Vec<_> = visible.split(',').map(str::trim).collect();
    if cards.len() != 4 || cards.iter().any(|v| v.is_empty() || *v == "-1") {
        return Err("TP4 需要 CUDA_VISIBLE_DEVICES 恰好列出四张可见卡".to_owned());
    }
    eprintln!("TP4 逻辑 rank 0..3 按 CUDA_VISIBLE_DEVICES={visible} 排列，实际设备以 PCI 地址为准");
    let catalog_root = PathBuf::from(&options.catalog_root);
    // --saved-prompt：不构造文本后端（Qwen/词嵌入不装载，backend-config 非必填）。
    let prompt_host = if options.saved_prompt.is_some() {
        None
    } else {
        let config_path = options.backend_config.as_ref().ok_or_else(|| {
            "sm70 GPU 生成需要 --backend-config：文本提示词链路的 Qwen/词嵌入结构须显式声明（不猜）"
                .to_owned()
        })?;
        Some(load_gpu_prompt_host(
            &catalog_root,
            Path::new(config_path),
            request,
        )?)
    };
    let tool = match (&options.ffmpeg, &options.ffprobe) {
        (Some(ffmpeg), Some(ffprobe)) => FfmpegTool::with_paths(ffmpeg.clone(), ffprobe.clone()),
        (Some(ffmpeg), None) => FfmpegTool::with_paths(ffmpeg.clone(), "ffprobe"),
        (None, Some(ffprobe)) => FfmpegTool::with_paths("ffmpeg", ffprobe.clone()),
        (None, None) => FfmpegTool::default_paths(),
    };
    let gpu_options = GpuGenerateOptions {
        catalog_root,
        lora_catalog: PathBuf::from(
            options
                .lora_catalog
                .as_deref()
                .unwrap_or("catalog/v100.json"),
        ),
        tool,
        prompt_host,
        vae_device_id: 0,
        // 720p 网格下 288 px tile 只需 15 块（256 需 24 块），重复 token
        // 投影减少约 21%；与 256 对照 PSNR 39.75 dB，384 仅 29.15 dB。
        video_tile_size: 288,
        video_tile_overlap_min: 32,
        audio_segment_frames: 32,
        user_budget_bytes: options.budget,
        save_latent: options.save_latent.as_ref().map(PathBuf::from),
        save_wav: options.save_wav,
        video_only: options.video_only.then_some(options.overwrite),
        async_mux: (!options.video_only).then_some(AsyncMuxOptions {
            video_capacity: 64,
            pcm_capacity: 16,
            overwrite: options.overwrite,
        }),
    };
    let executor = build_gpu_executor(request.clone(), gpu_options)
        .map_err(|error| format!("GPU 生成执行器构造失败：{error}"))?;
    attach_windows(executor, request, options)
}

/// 读取 `--backend-config` 的 `text` 段并构造 TP4 纯文本提示词链路。
#[cfg(feature = "sm70")]
fn load_gpu_prompt_host(
    catalog_root: &Path,
    config_path: &Path,
    request: &GenerateRequest,
) -> Result<PromptHost, String> {
    let config_text = std::fs::read_to_string(config_path)
        .map_err(|error| format!("backend-config 不可读：{error}"))?;
    let root = v100h3rt::json::parse(&config_text)
        .map_err(|error| format!("backend-config JSON 解析失败：{error}"))?;
    let dit_path = catalog_root.join(&request.models.dit);
    let index = Index::open(&dit_path).map_err(|error| format!("打开 DiT 权重失败：{error}"))?;
    let spec =
        ModelSpec::from_header(&index).map_err(|error| format!("DiT 规格推导失败：{error}"))?;
    drop(index);

    let text_cfg = json_object(&root, "text")?;
    let text_weights = catalog_root.join(json_str(text_cfg, "weights")?);
    let source = match json_str(text_cfg, "dtype")?.as_str() {
        "bf16" => WeightSource::Bf16(text_weights.clone()),
        "fp16" => WeightSource::Fp16(text_weights.clone()),
        "int4_convrot" => WeightSource::Int4ConvRot(text_weights.clone()),
        other => {
            return Err(format!(
                "text.dtype 须为 bf16/fp16/int4_convrot（实际 {other:?}；其他源格式须先经登记加载路径）"
            ));
        }
    };
    let qwen_cfg = json_object(text_cfg, "qwen")?;
    let qwen_config = QwenConfig {
        vocab: json_usize(qwen_cfg, "vocab", "qwen")?,
        layers: json_usize(qwen_cfg, "layers", "qwen")?,
        hidden: json_usize(qwen_cfg, "hidden", "qwen")?,
        q_heads: json_usize(qwen_cfg, "q_heads", "qwen")?,
        kv_heads: json_usize(qwen_cfg, "kv_heads", "qwen")?,
        head_dim: json_usize(qwen_cfg, "head_dim", "qwen")?,
        ffn: json_usize(qwen_cfg, "ffn", "qwen")?,
        rope_freqs: json_usize(qwen_cfg, "rope_freqs", "qwen")?,
        rope_base: json_f64(qwen_cfg, "rope_base", "qwen")?,
        rms_eps: json_f32(qwen_cfg, "rms_eps", "qwen")?,
    };
    if qwen_config.hidden != spec.text_dim {
        return Err(format!(
            "Qwen hidden {} 与 DiT text_dim {} 不符（backend-config 与模型不一致）",
            qwen_config.hidden, spec.text_dim
        ));
    }
    PromptHost::text_gpu(qwen_config, source)
        .map_err(|error| format!("GPU 文本后端构造失败：{error}"))
}

/// sm70 GPU 提示词后端（未带 `--host-reference` 时选用）。
///
/// 先做 `CUDA_VISIBLE_DEVICES` 四卡检查（逐字复用
/// `build_gpu_generate_executor` 的三段检查与提示），再构造 TP4 纯文本
/// 提示词链路；返回 `(PromptHost, text 段摘要)`。
///
/// 错误条件：`CUDA_VISIBLE_DEVICES` 未设置/非恰好四张卡；config/权重
/// 不可读；Qwen hidden 与 DiT text_dim 不符；GPU 文本后端构造失败
/// （带底层原因）。
#[cfg(feature = "sm70")]
fn build_gpu_prompt_host(
    config_path: &Path,
    catalog_root: &Path,
    request: &GenerateRequest,
) -> Result<(PromptHost, Vec<u8>), String> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES")
        .map_err(|_| "TP4 需要调用方显式设置 CUDA_VISIBLE_DEVICES 为四张互联的卡".to_owned())?;
    let cards: Vec<_> = visible.split(',').map(str::trim).collect();
    if cards.len() != 4 || cards.iter().any(|v| v.is_empty() || *v == "-1") {
        return Err("TP4 需要 CUDA_VISIBLE_DEVICES 恰好列出四张可见卡".to_owned());
    }
    eprintln!("TP4 逻辑 rank 0..3 按 CUDA_VISIBLE_DEVICES={visible} 排列，实际设备以 PCI 地址为准");
    let backend = load_encode_text_backend(config_path, catalog_root, request, true)?;
    let prompt_host = PromptHost::text_gpu(backend.qwen, backend.source)
        .map_err(|error| format!("GPU 文本后端构造失败：{error}"))?;
    Ok((prompt_host, backend.config_digest))
}

/// `--host-reference` 后端构造：DiT 从文件头推导结构；Qwen/视觉塔/词嵌入/
/// VAE 的结构全部来自 `--backend-config`（拒绝猜测 checkpoint 键与数值）。
///
/// 错误条件：DiT 头不可读；config 缺失/字段不符；权重文件不可读/形状
/// 不符（带路径诊断）；Qwen hidden 与 DiT text_dim 不符。
/// `--saved-prompt` 时跳过文本链路（`prompt_host = None`）：不加载
/// Qwen/视觉塔/词嵌入、不实例化提示词编码器、不要求 `--backend-config`。
/// 注意：主机参考的 VAE 结构仍来自 `--backend-config`，故 `--host-reference`
/// 与 `--saved-prompt` 同用时该参数仍必填（sm70 路径则不需要）。

/// 主机参考文本链路（Qwen / 视觉塔 / 词嵌入；键名按 catalog 7 号 schema）。
///
/// 结构全部来自 `--backend-config` 的 `text` 段（拒绝猜测 checkpoint 键
/// 与数值）；`text_dim` 由 DiT 头推导，与 Qwen hidden 对账。
///
/// 错误条件：config 不可读/JSON 损坏/缺字段/dtype 不符（文案同
/// `load_encode_text_backend` 主机分支）；权重文件不可读/形状不符
/// （带路径诊断）；Qwen hidden 与 DiT text_dim 不符。
fn build_host_prompt_backend(
    config_path: &Path,
    catalog_root: &Path,
    text_dim: usize,
) -> Result<PromptHost, String> {
    let config_text = std::fs::read_to_string(config_path)
        .map_err(|error| format!("backend-config 不可读：{error}"))?;
    let root = v100h3rt::json::parse(&config_text)
        .map_err(|error| format!("backend-config JSON 解析失败：{error}"))?;

    let text_cfg = json_object(&root, "text")?;
    let text_weights = catalog_root.join(json_str(text_cfg, "weights")?);
    let source = match json_str(text_cfg, "dtype")?.as_str() {
        "bf16" => WeightSource::Bf16(text_weights.clone()),
        "fp16" => WeightSource::Fp16(text_weights.clone()),
        other => {
            return Err(format!(
                "text.dtype 须为 bf16/fp16（实际 {other:?}；INT4 ConvRot 未接通）"
            ));
        }
    };
    let qwen_cfg = json_object(text_cfg, "qwen")?;
    let qwen_config = QwenConfig {
        vocab: json_usize(qwen_cfg, "vocab", "qwen")?,
        layers: json_usize(qwen_cfg, "layers", "qwen")?,
        hidden: json_usize(qwen_cfg, "hidden", "qwen")?,
        q_heads: json_usize(qwen_cfg, "q_heads", "qwen")?,
        kv_heads: json_usize(qwen_cfg, "kv_heads", "qwen")?,
        head_dim: json_usize(qwen_cfg, "head_dim", "qwen")?,
        ffn: json_usize(qwen_cfg, "ffn", "qwen")?,
        rope_freqs: json_usize(qwen_cfg, "rope_freqs", "qwen")?,
        rope_base: json_f64(qwen_cfg, "rope_base", "qwen")?,
        rms_eps: json_f32(qwen_cfg, "rms_eps", "qwen")?,
    };
    let qwen_weights = load_qwen(&text_weights, source.clone(), &qwen_config)
        .map_err(|error| format!("Qwen 权重装载失败：{error}"))?;
    let vision_cfg = json_object(text_cfg, "vision")?;
    let deepstack_layers = match vision_cfg.get("deepstack_layers") {
        None | Some(JsonValue::Null) => None,
        Some(_) => {
            let layers = json_usize_array(vision_cfg, "deepstack_layers", "vision")?;
            if layers.len() != 3 {
                return Err("vision.deepstack_layers 须恰 3 项（或 null）".to_owned());
            }
            Some([layers[0], layers[1], layers[2]])
        }
    };
    let vision_config = VisionConfig {
        hidden: json_usize(vision_cfg, "hidden", "vision")?,
        out_dim: json_usize(vision_cfg, "out_dim", "vision")?,
        layers: json_usize(vision_cfg, "layers", "vision")?,
        heads: json_usize(vision_cfg, "heads", "vision")?,
        head_dim: json_usize(vision_cfg, "head_dim", "vision")?,
        ffn: json_usize(vision_cfg, "ffn", "vision")?,
        pos_grid: json_usize(vision_cfg, "pos_grid", "vision")?,
        ln_eps: json_f32(vision_cfg, "ln_eps", "vision")?,
        gelu_tanh: json_bool(vision_cfg, "gelu_tanh", "vision")?,
        rotary_theta: json_f32(vision_cfg, "rotary_theta", "vision")?,
        deepstack_layers,
    };
    let vision_weights = load_vision(&text_weights, source.clone(), &vision_config)
        .map_err(|error| format!("视觉塔权重装载失败：{error}"))?;
    let embeds = load_embeddings(&text_weights, source, qwen_config.vocab, qwen_config.hidden)
        .map_err(|error| format!("词嵌入装载失败：{error}"))?;
    if qwen_config.hidden != text_dim {
        return Err(format!(
            "Qwen hidden {} 与 DiT text_dim {} 不符（backend-config 与模型不一致）",
            qwen_config.hidden, text_dim
        ));
    }
    Ok(PromptHost::new(
        LabelSpec::default(),
        Tokenizer::h3().map_err(|error| format!("tokenizer 构造失败：{error}"))?,
        Vision::new(vision_config, vision_weights)
            .map_err(|error| format!("视觉塔构造失败：{error}"))?,
        Qwen::new(qwen_config, qwen_weights).map_err(|error| format!("Qwen 构造失败：{error}"))?,
        embeds,
    ))
}

fn build_host_executor(
    request: &GenerateRequest,
    options: &GenerateOptions,
) -> Result<Executor, String> {
    let Some(config_path) = &options.backend_config else {
        return Err(
            "--host-reference 需要 --backend-config：Qwen/视觉塔/VAE 结构显式声明（不猜）"
                .to_owned(),
        );
    };
    let config_text = std::fs::read_to_string(config_path)
        .map_err(|error| format!("backend-config 不可读：{error}"))?;
    let root = v100h3rt::json::parse(&config_text)
        .map_err(|error| format!("backend-config JSON 解析失败：{error}"))?;
    let catalog_root = Path::new(&options.catalog_root);

    // DiT（结构从文件头推导）。
    let dit_path = catalog_root.join(&request.models.dit);
    let (spec, tensors) = load_dit_weights(&dit_path)?;

    // 文本链路（Qwen / 视觉塔 / 词嵌入；键名按 catalog 7 号 schema）。
    // --saved-prompt：整体跳过（见函数文档）。
    let prompt_host = if options.saved_prompt.is_some() {
        None
    } else {
        Some(build_host_prompt_backend(
            Path::new(config_path),
            catalog_root,
            spec.text_dim,
        )?)
    };

    // 视频 VAE（编/解码器共用一个权重文件与 latent 统计）。
    let video_cfg = json_object(&root, "video_vae")?;
    let video_weights = catalog_root.join(json_str(video_cfg, "weights")?);
    let video_index =
        Index::open(&video_weights).map_err(|error| format!("视频 VAE 权重打开失败：{error}"))?;
    let encoder_cfg = json_object(video_cfg, "encoder")?;
    let levels = {
        let items = encoder_cfg
            .get("levels")
            .and_then(|value| value.as_array())
            .ok_or_else(|| "video_vae.encoder.levels 必须是数组".to_owned())?;
        items
            .iter()
            .map(|level| {
                let blocks = level
                    .get("blocks")
                    .and_then(|value| value.as_array())
                    .ok_or_else(|| "video_vae.encoder.levels[].blocks 必须是数组".to_owned())?;
                let blocks = blocks
                    .iter()
                    .map(|block| {
                        let pair = block
                            .as_array()
                            .ok_or_else(|| "blocks 项须为 [in, out]".to_owned())?;
                        if pair.len() != 2 {
                            return Err("blocks 项须恰两项".to_owned());
                        }
                        let in_channels = pair[0]
                            .as_u64()
                            .ok_or_else(|| "blocks 项须为整数".to_owned())?
                            as usize;
                        let out_channels = pair[1]
                            .as_u64()
                            .ok_or_else(|| "blocks 项须为整数".to_owned())?
                            as usize;
                        Ok((in_channels, out_channels))
                    })
                    .collect::<Result<Vec<(usize, usize)>, String>>()?;
                let downsample = level
                    .get("downsample")
                    .and_then(|value| value.as_bool())
                    .ok_or_else(|| "video_vae.encoder.levels[].downsample 必须是布尔".to_owned())?;
                Ok(EncoderLevel { blocks, downsample })
            })
            .collect::<Result<Vec<EncoderLevel>, String>>()?
    };
    let video_encoder_config = VideoEncoderConfig {
        in_channels: json_usize(encoder_cfg, "in_channels", "video_vae.encoder")?,
        levels,
        out_features: json_usize(encoder_cfg, "out_features", "video_vae.encoder")?,
        dist_channels: json_usize(encoder_cfg, "dist_channels", "video_vae.encoder")?,
        latent_channels: json_usize(encoder_cfg, "latent_channels", "video_vae.encoder")?,
        temporal_strides: json_usize_array(encoder_cfg, "temporal_strides", "video_vae.encoder")?,
        group_norm_groups: json_usize(encoder_cfg, "group_norm_groups", "video_vae.encoder")?,
        norm_epsilon: json_f32(encoder_cfg, "norm_epsilon", "video_vae.encoder")?,
    };
    let video_encoder_weights =
        VideoEncoderWeights::from_index(&video_index, &video_encoder_config)
            .map_err(|error| format!("视频 VAE 编码器权重装载失败：{error}"))?;
    let video_stats = json_latent_stats(video_cfg, "video_vae")?;
    let video_encoder = VideoEncoder::new(video_encoder_config, video_encoder_weights, video_stats)
        .map_err(|error| format!("视频 VAE 编码器构造失败：{error}"))?;
    let decoder_cfg = json_object(video_cfg, "decoder")?;
    let video_decoder_config = VideoDecoderConfig {
        latent_channels: json_usize(decoder_cfg, "latent_channels", "video_vae.decoder")?,
        dim: json_usize(decoder_cfg, "dim", "video_vae.decoder")?,
        layers: json_usize(decoder_cfg, "layers", "video_vae.decoder")?,
        heads: json_usize(decoder_cfg, "heads", "video_vae.decoder")?,
        head_dim: json_usize(decoder_cfg, "head_dim", "video_vae.decoder")?,
        registers: json_usize(decoder_cfg, "registers", "video_vae.decoder")?,
        rope_frequencies: json_usize(decoder_cfg, "rope_frequencies", "video_vae.decoder")?,
        rope_base: json_f32(decoder_cfg, "rope_base", "video_vae.decoder")?,
        patch: json_usize(decoder_cfg, "patch", "video_vae.decoder")?,
        patch_frames: json_usize(decoder_cfg, "patch_frames", "video_vae.decoder")?,
        norm_epsilon: json_f32(decoder_cfg, "norm_epsilon", "video_vae.decoder")?,
    };
    let video_decoder_weights =
        VideoDecoderWeights::from_index(&video_index, &video_decoder_config)
            .map_err(|error| format!("视频 VAE 解码器权重装载失败：{error}"))?;
    let video_decoder_stats = json_latent_stats(video_cfg, "video_vae")?;
    let video_decoder = VideoDecoder::new(
        video_decoder_config,
        video_decoder_weights,
        video_decoder_stats,
        json_usize(video_cfg, "tile", "video_vae")?,
        json_usize(video_cfg, "overlap", "video_vae")?,
    )
    .map_err(|error| format!("视频 VAE 解码器构造失败：{error}"))?;

    // 音频 VAE。
    let audio_cfg = json_object(&root, "audio_vae")?;
    let audio_weights = catalog_root.join(json_str(audio_cfg, "weights")?);
    let audio_index =
        Index::open(&audio_weights).map_err(|error| format!("音频 VAE 权重打开失败：{error}"))?;
    let audio_encoder_cfg = json_object(audio_cfg, "encoder")?;
    let audio_encoder_config = AudioEncoderConfig {
        in_features: json_usize(audio_encoder_cfg, "in_features", "audio_vae.encoder")?,
        strides: json_usize_array(audio_encoder_cfg, "strides", "audio_vae.encoder")?,
        head_features: json_usize(audio_encoder_cfg, "head_features", "audio_vae.encoder")?,
        heads: json_usize(audio_encoder_cfg, "heads", "audio_vae.encoder")?,
        latent_channels: json_usize(audio_encoder_cfg, "latent_channels", "audio_vae.encoder")?,
        mlp_ratio: json_usize(audio_encoder_cfg, "mlp_ratio", "audio_vae.encoder")?,
        residual_kernel: json_usize(audio_encoder_cfg, "residual_kernel", "audio_vae.encoder")?,
        input_kernel: json_usize(audio_encoder_cfg, "input_kernel", "audio_vae.encoder")?,
        post_kernel: json_usize(audio_encoder_cfg, "post_kernel", "audio_vae.encoder")?,
        norm_epsilon: json_f32(audio_encoder_cfg, "norm_epsilon", "audio_vae.encoder")?,
    };
    let audio_encoder_weights =
        AudioEncoderWeights::from_index(&audio_index, &audio_encoder_config)
            .map_err(|error| format!("音频 VAE 编码器权重装载失败：{error}"))?;
    let audio_encoder_stats = json_latent_stats(audio_cfg, "audio_vae")?;
    let audio_encoder = AudioEncoder::new(
        audio_encoder_config,
        audio_encoder_weights,
        audio_encoder_stats,
    )
    .map_err(|error| format!("音频 VAE 编码器构造失败：{error}"))?;
    let audio_decoder_cfg = json_object(audio_cfg, "decoder")?;
    let audio_decoder_config = AudioDecoderConfig {
        latent_channels: json_usize(audio_decoder_cfg, "latent_channels", "audio_vae.decoder")?,
        latent_features: json_usize(audio_decoder_cfg, "latent_features", "audio_vae.decoder")?,
        initial_channels: json_usize(audio_decoder_cfg, "initial_channels", "audio_vae.decoder")?,
        upsamples: json_usize_pairs(audio_decoder_cfg, "upsamples", "audio_vae.decoder")?,
        resblock_kernels: {
            let kernels =
                json_usize_array(audio_decoder_cfg, "resblock_kernels", "audio_vae.decoder")?;
            if kernels.len() != 3 {
                return Err("audio_vae.decoder.resblock_kernels 须恰 3 项".to_owned());
            }
            [kernels[0], kernels[1], kernels[2]]
        },
        resblock_dilations: {
            let dilations =
                json_usize_array(audio_decoder_cfg, "resblock_dilations", "audio_vae.decoder")?;
            if dilations.len() != 3 {
                return Err("audio_vae.decoder.resblock_dilations 须恰 3 项".to_owned());
            }
            [dilations[0], dilations[1], dilations[2]]
        },
        pre_kernel: json_usize(audio_decoder_cfg, "pre_kernel", "audio_vae.decoder")?,
        post_kernel: json_usize(audio_decoder_cfg, "post_kernel", "audio_vae.decoder")?,
    };
    let audio_decoder_weights =
        AudioDecoderWeights::from_index(&audio_index, &audio_decoder_config)
            .map_err(|error| format!("音频 VAE 解码器权重装载失败：{error}"))?;
    let audio_decoder_stats = json_latent_stats(audio_cfg, "audio_vae")?;
    let audio_decoder = AudioDecoder::new(
        audio_decoder_config,
        audio_decoder_weights,
        audio_decoder_stats,
    )
    .map_err(|error| format!("音频 VAE 解码器构造失败：{error}"))?;
    let audio_samples_per_latent = json_usize(&root, "audio_samples_per_latent", "根")?;

    // FFmpeg 工具链（路径可配；缺失在执行期报「工具缺失」）。
    let tool = match (&options.ffmpeg, &options.ffprobe) {
        (Some(ffmpeg), Some(ffprobe)) => FfmpegTool::with_paths(ffmpeg.clone(), ffprobe.clone()),
        (Some(ffmpeg), None) => FfmpegTool::with_paths(ffmpeg.clone(), "ffprobe"),
        (None, Some(ffprobe)) => FfmpegTool::with_paths("ffmpeg", ffprobe.clone()),
        (None, None) => FfmpegTool::default_paths(),
    };

    let config = ExecutorConfig {
        catalog_root: catalog_root.to_path_buf(),
        lora_catalog: std::path::PathBuf::from(
            options
                .lora_catalog
                .as_deref()
                .unwrap_or("catalog/v100.json"),
        ),
        tool,
        prompt_host,
        video_encoder: Some(video_encoder),
        audio_encoder: Some(audio_encoder),
        video_decoder,
        audio_decoder: Some(audio_decoder),
        audio_samples_per_latent,
        sampler: Box::new(
            HostReferenceSampler::new(spec, tensors)
                .map_err(|error| format!("主机参考采样器构造失败：{error}"))?,
        ),
        hooks: Box::new(v100h3rt::pipeline::execute::MissHooks::default()),
        user_budget_bytes: options.budget,
        // 主机侧不分片估算； 换分片方案实值。
        resident: Budget {
            resident: 0,
            resident_main: 0,
            resident_replicated: 0,
            resident_unclassified: 0,
            phases: Vec::new(),
            comm: 0,
            library: 0,
            reserve: 0,
            peak: 0,
            unknown: Vec::new(),
        },
        check_model_files: true,
        save_latent: options.save_latent.as_ref().map(std::path::PathBuf::from),
        save_wav: options.save_wav,
        mux_video_capacity: 64,
        mux_pcm_capacity: 16,
    };
    let executor = Executor::new(request.clone(), config)
        .map_err(|error| format!("执行器构造失败：{error}"))?;
    attach_windows(executor, request, options)
}

fn attach_windows(
    executor: Executor,
    request: &GenerateRequest,
    options: &GenerateOptions,
) -> Result<Executor, String> {
    // 分窗：仅 --window 显式开启；规划校验失败带诊断（k 规则/对齐/三窗交叠）。
    let executor = match options.window {
        Some((max_t, overlap)) => {
            let plan = WindowPlan::build(
                request.grid,
                request.height / 16,
                request.width / 16,
                max_t,
                overlap,
            )
            .map_err(|error| format!("分窗规划失败：{error}"))?;
            println!(
                "分窗：{} 窗，每窗 ≤{max_t} latent 帧，重叠 {} latent 帧",
                plan.window_count(),
                plan.overlap()
            );
            executor
                .with_windowing(plan)
                .map_err(|error| format!("分窗接入失败：{error}"))?
        }
        None => executor,
    };
    Ok(executor)
}
