//! 单步 DiT 算子 profile（仅 `sm70`）。
//!
//! 功能：用显式请求几何构建四卡 TP4 引擎，执行 build 阶段的 refiner，再调用
//! `Engine::sample(1)` 采集一个完整采样步的逐阶段 CUDA event / 主机计时。
//!
//! 约束：
//! - 只用于性能检查，不写视频/latent，不替代生产 `generate`；
//! - 只用调用方 `CUDA_VISIBLE_DEVICES` 指定的四张卡；
//! - 权重只读，支持 `H3RT_PACK_DIR` 的 FP16 分卡包；
//! - 输入 context/latent 用确定性小值，形状与请求一致；算子是稠密路径，
//!   数值不参与分支选择，但这不是生成质量测试。
//!
//! 用法：
//! `profile_step --request <request.json> --catalog-root <models> [--tokens 32] [--load-only]`
//!
//! 输出：stdout 最后一行 `PROFILE_JSON: {...}`，单位毫秒；stderr/stdout 同时
//! 保留引擎装载日志和 `RunReport::render()`。

#[cfg(feature = "sm70")]
fn main() {
    if let Err(error) = run() {
        eprintln!("profile_step: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(feature = "sm70"))]
fn main() {
    eprintln!("profile_step 需要 --features sm70（四卡 V100 单步 profile）");
    std::process::exit(2);
}

#[cfg(feature = "sm70")]
fn run() -> Result<(), String> {
    use std::path::{Path, PathBuf};
    use std::time::Instant;
    use v100h3rt::config::ModelSpec;
    use v100h3rt::engine::{Engine, EngineOptions};
    use v100h3rt::pipeline::execute::GenerateRequest;
    use v100h3rt::sampler::turbo::{DEFAULT_SHIFT_AUDIO, DEFAULT_SHIFT_VIDEO};
    use v100h3rt::weights::header::Index;
    use v100h3rt::weights::shard::ShardPlan;

    let mut request_path: Option<PathBuf> = None;
    let mut catalog_root: Option<PathBuf> = None;
    let mut text_tokens = 32usize;
    let mut load_only = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--request" => {
                request_path = Some(args.next().ok_or("--request 缺少路径")?.into());
            }
            "--catalog-root" | "--model-dir" => {
                catalog_root = Some(args.next().ok_or("--catalog-root 缺少路径")?.into());
            }
            "--tokens" => {
                let raw = args.next().ok_or("--tokens 缺少数值")?;
                text_tokens = raw
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--tokens 必须为正整数")?;
            }
            "--load-only" => {
                load_only = true;
            }
            "-h" | "--help" => {
                println!(
                    "用法: profile_step --request <request.json> --catalog-root <models> [--tokens 32] [--load-only]"
                );
                return Ok(());
            }
            other => return Err(format!("未知参数 {other}")),
        }
    }
    let request_path = request_path.ok_or("缺少 --request")?;
    let catalog_root = catalog_root.ok_or("缺少 --catalog-root")?;
    let request = GenerateRequest::read(&request_path).map_err(|e| e.to_string())?;

    let dit_path = catalog_root.join(&request.models.dit);
    let index = Index::open(&dit_path).map_err(|e| e.to_string())?;
    let spec = ModelSpec::from_header(&index).map_err(|e| e.to_string())?;
    spec.check_sample().map_err(|e| e.to_string())?;
    let plan = ShardPlan::build(&index, &spec).map_err(|e| e.to_string())?;

    if request.width % 16 != 0 || request.height % 16 != 0 {
        return Err("画布宽高须为 16 的倍数（请求校验已保证 32 倍数）".to_owned());
    }
    let video_shape = [
        spec.video_channels,
        request.grid.video_t,
        request.height / 16,
        request.width / 16,
    ];
    let audio_shape = [spec.audio_channels, 2, request.grid.audio_t];
    let token_total = request
        .grid
        .video_tokens
        .checked_add(2 * request.grid.audio_t)
        .and_then(|n| n.checked_add(text_tokens))
        .ok_or("token 总数溢出")?;

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut small_values = |len: usize, amplitude: f32| -> Vec<f32> {
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                (unit - 0.5) * amplitude
            })
            .collect()
    };
    let context_len = text_tokens
        .checked_mul(spec.text_dim)
        .ok_or("context 长度溢出")?;
    let context = small_values(context_len, 0.2);
    let video_len = video_shape.iter().product::<usize>();
    let audio_len = audio_shape.iter().product::<usize>();
    let video = small_values(video_len, 0.2);
    let audio = small_values(audio_len, 0.2);

    eprintln!(
        "profile_step: family={:?} canvas={}x{} grid F={} T_v={} T_a={} tokens={} text_tokens={} video_pack_bytes={}",
        request.family,
        request.width,
        request.height,
        request.grid.frames,
        request.grid.video_t,
        request.grid.audio_t,
        token_total,
        text_tokens,
        plan.per_rank_weight_bytes
    );
    if load_only {
        let build_wall_ms = v100h3rt::pipeline::gpu::profile_dit_load(
            &request,
            &catalog_root,
            Path::new("catalog/v100.json"),
        )
        .map_err(|e| format!("DiT 仅装载失败：{e}"))?;
        println!(
            "DIT_LOAD_JSON: {{\"family\":\"{:?}\",\"width\":{},\"height\":{},\"frames\":{},\"tokens\":{},\"layers\":{},\"build_wall_ms\":{:.3}}}",
            request.family,
            request.width,
            request.height,
            request.grid.frames,
            token_total,
            spec.layers,
            build_wall_ms
        );
        return Ok(());
    }
    let build_start = Instant::now();
    let mut engine = Engine::with_options(
        &index,
        &plan,
        &context,
        &video,
        video_shape,
        &audio,
        audio_shape,
        DEFAULT_SHIFT_VIDEO,
        DEFAULT_SHIFT_AUDIO,
        &EngineOptions::default(),
    )
    .map_err(|e| format!("Engine 构建失败：{e}"))?;
    let build_wall_ms = build_start.elapsed().as_secs_f64() * 1e3;
    let step_start = Instant::now();
    let (_sample, report) = engine
        .sample(1)
        .map_err(|e| format!("单步 profile 失败：{e}"))?;
    let outer_wall_ms = step_start.elapsed().as_secs_f64() * 1e3;
    let step = report.per_step.first().ok_or("RunReport 未包含单步指标")?;
    let p = &step.phases;
    let qkv_ms = p.qkv / 1e3;
    let sdpa_ms = p.sdpa / 1e3;
    let out_proj_ms = p.out_proj / 1e3;
    let comm_attn_ms = p.comm_attn / 1e3;
    let ffn_ms = p.ffn / 1e3;
    let comm_ffn_ms = p.comm_ffn / 1e3;
    let sampling_ms = p.sampling / 1e3;
    let measured_ms =
        qkv_ms + sdpa_ms + out_proj_ms + comm_attn_ms + ffn_ms + comm_ffn_ms + sampling_ms;
    let wall_ms = step.wall_ms;
    let other_ms = wall_ms - measured_ms;
    let pct = |v: f64| v * 100.0 / wall_ms;
    println!(
        "PROFILE_JSON: {{\"family\":\"{:?}\",\"width\":{},\"height\":{},\"frames\":{},\"video_t\":{},\"audio_t\":{},\"tokens\":{},\"text_tokens\":{},\"layers\":{},\"profile_steps\":1,\"build_wall_ms\":{:.3},\"outer_wall_ms\":{:.3},\"wall_ms\":{:.3},\"phases_ms\":{{\"refiner_build\":{:.3},\"qkv\":{:.3},\"sdpa\":{:.3},\"out_proj\":{:.3},\"comm_attn\":{:.3},\"ffn\":{:.3},\"comm_ffn\":{:.3},\"sampling\":{:.3}}},\"measured_ms\":{:.3},\"other_ms\":{:.3},\"share_pct\":{{\"qkv\":{:.3},\"sdpa\":{:.3},\"out_proj\":{:.3},\"comm_attn\":{:.3},\"ffn\":{:.3},\"comm_ffn\":{:.3},\"sampling\":{:.3},\"other\":{:.3}}}}}",
        request.family,
        request.width,
        request.height,
        request.grid.frames,
        request.grid.video_t,
        request.grid.audio_t,
        token_total,
        text_tokens,
        spec.layers,
        build_wall_ms,
        outer_wall_ms,
        wall_ms,
        p.refiner / 1e3,
        qkv_ms,
        sdpa_ms,
        out_proj_ms,
        comm_attn_ms,
        ffn_ms,
        comm_ffn_ms,
        sampling_ms,
        measured_ms,
        other_ms,
        pct(qkv_ms),
        pct(sdpa_ms),
        pct(out_proj_ms),
        pct(comm_attn_ms),
        pct(ffn_ms),
        pct(comm_ffn_ms),
        pct(sampling_ms),
        pct(other_ms),
    );
    print!("{}", report.render());
    Ok(())
}
