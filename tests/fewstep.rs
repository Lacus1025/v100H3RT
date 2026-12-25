//! 采样与缓存策略少步采样、跨步缓存与分辨率策略集成测试。
//!
//! 全部为主机真实计算：catalog/v100.json 实读四款 Turbo；σ 网格对照
//! f64 公式固定值；仿射闭式速度场（可解析积分）对照求解器轨迹固定相对误差
//! 量级；门控/缓存/决策/外推的序列行为逐值固定住。

mod common;

use std::collections::HashMap;
use std::path::Path;

use v100h3rt::config::ModelSpec;
use v100h3rt::dit::model::Weights;
use v100h3rt::error::Kind;
use v100h3rt::lora::Turbo;
use v100h3rt::lora::parse::{Catalog, ScaleMode};
use v100h3rt::pipeline::Family;
use v100h3rt::pipeline::execute::{SampleState, Sampler};
use v100h3rt::sampler::Schedule;
use v100h3rt::sampler::block_group::{
    BlockGroupCache, BlockGroupConfig, GroupDecision, GroupReason,
};
use v100h3rt::sampler::cfg::{BranchKey, CfgBatchPlan, CfgBranch, CfgCache, CfgMode};
use v100h3rt::sampler::cfg_runtime::{
    BranchVelocity, CfgForwardExecutor, CfgRuntime, SamplerCfgExecutor,
};
use v100h3rt::sampler::euler_step;
use v100h3rt::sampler::first_block::{
    BlockPlan, DecisionHook, FirstBlockDigest, FirstBlockPolicy, reduction_ids,
};
use v100h3rt::sampler::hooks::{
    AdaptiveConfig, AdaptiveSampler, LayerCacheConfig, LayerCacheExecutor, SeerSetup,
    run_model_layers_cached,
};
use v100h3rt::sampler::modulation::{ModulationGate, ResidualCache};
use v100h3rt::sampler::multistep::{AffineField, Branch, MultistepDriver, MultistepSolver};
use v100h3rt::sampler::seer::{SeerDecision, SeerPredictor, SeerRefreshReason};
use v100h3rt::sampler::sigma_grid::SigmaGrid;
use v100h3rt::sampler::turbo::{PresetGeneration, Solver, TurboPreset};

const CATALOG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/catalog/v100.json");

const FL4V10: &str =
    "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_resized_avg_rank_21_bf16.safetensors";
const FL4V11: &str =
    "loras/minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_resized_avg_rank_64_bf16.safetensors";
const FL8V10: &str = "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors";
const REF4V01: &str =
    "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors";
const REF8V11: &str = "loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors";
const FL_BASE: &str = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
const REF_BASE: &str = "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors";

fn catalog() -> Catalog {
    Catalog::load(Path::new(CATALOG)).expect("读取 catalog/v100.json")
}

fn load_preset(turbo: Turbo, path: &str, base: &str) -> TurboPreset {
    TurboPreset::load(&catalog(), turbo, path)
        .unwrap_or_else(|error| panic!("预设装载失败（{path}）: {error}"))
        .with_base_model(base)
        .expect("底模声明")
}

// ---------------------------------------------------------------------------
// 四款目标机 Turbo 预设
// ---------------------------------------------------------------------------

#[test]
fn f01_presets_bind_family_steps_and_scale_mode() {
    let cases = [
        (
            Turbo::Fl4V10,
            FL4V10,
            Family::Fl2va,
            4,
            ScaleMode::Baked,
            FL_BASE,
        ),
        (
            Turbo::Fl4V11,
            FL4V11,
            Family::Fl2va,
            4,
            ScaleMode::Baked,
            FL_BASE,
        ),
        (
            Turbo::Fl8V10,
            FL8V10,
            Family::Fl2va,
            8,
            ScaleMode::AlphaOverRank,
            FL_BASE,
        ),
        (
            Turbo::Ref4V01,
            REF4V01,
            Family::Ref2va,
            4,
            ScaleMode::Baked,
            REF_BASE,
        ),
        (
            Turbo::Ref8V11,
            REF8V11,
            Family::Ref2va,
            8,
            ScaleMode::AlphaOverRank,
            REF_BASE,
        ),
    ];
    for (turbo, path, family, steps, scale_mode, base) in cases {
        let loaded = load_preset(turbo, path, base);
        loaded.validate().expect("预设应通过整体验证");
        assert_eq!(loaded.family, family, "{path}");
        assert_eq!(loaded.steps, steps, "{path}");
        assert_eq!(loaded.scale_mode, scale_mode, "{path}");
        assert_eq!(loaded.turbo, turbo, "{path}");
    }
    // 跨家族/跨步数组合必须报错（对照 lora::Turbo::validate，4/4/8/4 绑定）。
    assert!(
        TurboPreset::load(&catalog(), Turbo::Ref4V01, FL4V10).is_err(),
        "Ref turbo 与 FL 4 步适配器不得匹配"
    );
    assert!(
        TurboPreset::load(&catalog(), Turbo::Fl8V10, REF4V01).is_err(),
        "FL 8 步 turbo 与 Ref 4 步适配器不得匹配"
    );
    // 适配器未登记 → 报错（禁止静默忽略）。
    assert!(TurboPreset::load(&catalog(), Turbo::Fl4V10, "loras/unknown.safetensors").is_err());
    // 底模未声明 → validate 报错（不能从适配器推导）。
    let unbased = TurboPreset::load(&catalog(), Turbo::Fl4V10, FL4V10).expect("load 不要求底模");
    assert!(unbased.validate().is_err());
}

#[test]
fn f01_forwards_count_and_sigma_grid_pins() {
    // 实际前向次数 = 步数（终点 σ = 0 不再调用模型）。
    assert_eq!(load_preset(Turbo::Fl4V10, FL4V10, FL_BASE).forwards(), 4);
    assert_eq!(load_preset(Turbo::Fl4V11, FL4V11, FL_BASE).forwards(), 4);
    assert_eq!(load_preset(Turbo::Fl8V10, FL8V10, FL_BASE).forwards(), 8);
    assert_eq!(load_preset(Turbo::Ref4V01, REF4V01, REF_BASE).forwards(), 4);
    assert_eq!(load_preset(Turbo::Ref8V11, REF8V11, REF_BASE).forwards(), 8);

    // 每步 σ 表双分支（video/audio）：对照 f64 time_shift_sigma 公式固定值。
    // sigma_i = s·b_i / (1 + (s−1)·b_i)，b_i = 1 − i/steps（from_shift = 1）。
    fn formula(index: usize, steps: usize, shift: f64) -> f64 {
        let base = 1.0 - index as f64 / steps as f64;
        shift * base / (1.0 + (shift - 1.0) * base)
    }
    let p4 = load_preset(Turbo::Fl4V10, FL4V10, FL_BASE);
    let (video, audio) = p4.grid.sigmas();
    assert_eq!(video.len(), 5);
    assert_eq!(audio.len(), 5);
    assert_eq!(video[4], 0.0);
    assert_eq!(audio[4], 0.0);
    for index in 0..=4 {
        assert!(
            (video[index] as f64 - formula(index, 4, 12.0)).abs() < 1e-6,
            "video[{index}] = {}",
            video[index]
        );
        assert!(
            (audio[index] as f64 - formula(index, 4, 3.0)).abs() < 1e-6,
            "audio[{index}] = {}",
            audio[index]
        );
    }
    // 4 步固定值（shift 12/3 基线）：video 1, 9/9.25, 6/6.5, 0.8, 0；
    // audio 1, 0.9, 0.75, 0.5, 0。
    let pinned_video = [1.0, 0.972_972_973, 0.923_076_923, 0.8, 0.0];
    let pinned_audio = [1.0, 0.9, 0.75, 0.5, 0.0];
    for (index, want) in pinned_video.iter().enumerate() {
        assert!(
            (video[index] as f64 - *want as f64).abs() < 1e-6,
            "video[{index}]"
        );
    }
    for (index, want) in pinned_audio.iter().enumerate() {
        assert!(
            (audio[index] as f64 - *want as f64).abs() < 1e-6,
            "audio[{index}]"
        );
    }
    // 8 步（Fl8V10）固定一组 σ 值。
    let p8 = load_preset(Turbo::Fl8V10, FL8V10, FL_BASE);
    let (video8, audio8) = p8.grid.sigmas();
    assert_eq!(video8.len(), 9);
    for index in 0..=8 {
        assert!((video8[index] as f64 - formula(index, 8, 12.0)).abs() < 1e-6);
        assert!((audio8[index] as f64 - formula(index, 8, 3.0)).abs() < 1e-6);
    }
    assert!((video8[1] as f64 - 10.5 / 10.625).abs() < 1e-6, "video8[1]");
    // i = 7：b = 0.125 → 12·0.125 / (1 + 11·0.125) = 1.5 / 2.375。
    assert!((video8[7] as f64 - 1.5 / 2.375).abs() < 1e-6, "video8[7]");
    assert!((audio8[7] as f64 - 0.3).abs() < 1e-6, "audio8[7]");
}

#[test]
fn f01_preset_switch_refiner_invalidation_rules() {
    let adapter = load_preset(Turbo::Fl4V10, FL4V10, FL_BASE);
    let mut generation = PresetGeneration::new();
    assert_eq!(generation.refiner_generation(), 0);

    // 首次切换：失效（与 lora::cache 首代提交语义一致）。
    assert!(generation.switch(&adapter));
    assert_eq!(generation.refiner_generation(), 1);

    // 纯网格/shift/求解器/引导变化（同适配器、同强度）：不失效 refiner。
    let alt_grid = adapter
        .clone()
        .with_grid(SigmaGrid::uniform(4, 6.0, 2.0).expect("替代网格"))
        .expect("网格校验");
    assert!(!generation.switch(&alt_grid), "纯网格变化不得失效 refiner");
    let alt_solver = adapter.clone().with_solver(Solver::ResMultistep);
    assert!(
        !generation.switch(&alt_solver),
        "纯求解器变化不得失效 refiner"
    );
    assert_eq!(generation.refiner_generation(), 1);

    // 强度变化（服务器组合 0.75 示例）：失效。
    let weaker = adapter.clone().with_strength(0.75);
    assert!(generation.switch(&weaker), "强度变化必须失效 refiner");
    assert_eq!(generation.refiner_generation(), 2);

    // 适配器变化：失效。
    let other = load_preset(Turbo::Fl4V11, FL4V11, FL_BASE);
    assert!(generation.switch(&other), "适配器变化必须失效 refiner");
    assert_eq!(generation.refiner_generation(), 3);

    // 底模变化：失效。
    let other_base = load_preset(Turbo::Fl4V11, FL4V11, REF_BASE);
    assert!(generation.switch(&other_base), "底模变化必须失效 refiner");
    assert_eq!(generation.refiner_generation(), 4);

    // 切回原适配器：与当前底模不同，仍失效。
    assert!(generation.switch(&adapter));
    assert_eq!(generation.refiner_generation(), 5);
}

#[test]
fn f01_strength_defaults_one_and_example_configurable() {
    // 默认 1.0。
    assert_eq!(load_preset(Turbo::Fl8V10, FL8V10, FL_BASE).strength, 1.0);
    // 8 步 FL 适配器服务器组合曾用 0.75：仅作可配示例值
    // （服务器组合线索，非默认，LoRA 规则）。
    let example = load_preset(Turbo::Fl8V10, FL8V10, FL_BASE).with_strength(0.75);
    assert_eq!(example.strength, 0.75);
    example.validate().expect("0.75 强度应通过验证");
}

// ---------------------------------------------------------------------------
// 多步求解器对照
// ---------------------------------------------------------------------------

fn uniform_sigmas(steps: usize) -> Vec<f32> {
    (0..=steps)
        .map(|index| 1.0 - index as f32 / steps as f32)
        .collect()
}

fn euler_trajectory(x0: &[f32], sigmas: &[f32], field: &AffineField) -> (Vec<Vec<f32>>, usize) {
    let mut trajectory = vec![x0.to_vec()];
    for step in 0..sigmas.len() - 1 {
        let velocity = field.velocity(&trajectory[step], sigmas[step]);
        let mut next = trajectory[step].clone();
        euler_step(&mut next, &velocity, sigmas[step], sigmas[step + 1]);
        trajectory.push(next);
    }
    (trajectory, sigmas.len() - 1)
}

fn relative_l2(actual: &[f32], reference: &[f64]) -> f64 {
    let num: f64 = actual
        .iter()
        .zip(reference)
        .map(|(&value, &ref_value)| (value as f64 - ref_value).powi(2))
        .sum();
    let den: f64 = reference
        .iter()
        .map(|&ref_value| ref_value * ref_value)
        .sum();
    (num / den).sqrt()
}

#[test]
fn f02_multistep_beats_euler_on_affine_field() {
    let field = AffineField { a: 0.6, k: 1.0 };
    let x0_f64: Vec<f64> = (0..8).map(|index| 1.0 + 0.25 * index as f64).collect();
    let x0: Vec<f32> = x0_f64.iter().map(|&value| value as f32).collect();

    let mut calls = 0usize;
    let mut euler_errors = Vec::new();
    let mut multistep_errors = Vec::new();
    for steps in [4usize, 8, 16] {
        let sigmas = uniform_sigmas(steps);
        let exact = field.analytic(&x0_f64, sigmas[0] as f64, sigmas[steps] as f64);

        let (euler_traj, euler_calls) = euler_trajectory(&x0, &sigmas, &field);
        assert_eq!(euler_calls, steps, "Euler 前向次数 = 步数");

        let solver = MultistepSolver::new(2, true).expect("multistep 求解器");
        let (ms_traj, ms_calls) = solver.run(&x0, &sigmas, |_, x, sigma| {
            calls += 1;
            field.velocity(x, sigma)
        });
        assert_eq!(ms_calls, steps, "multistep 前向次数 = 步数");
        assert_eq!(ms_traj.len(), steps + 1);

        let euler_err = relative_l2(euler_traj.last().unwrap(), &exact);
        let ms_err = relative_l2(ms_traj.last().unwrap(), &exact);
        // 量级固定值（f64 解析参考；f32 更新噪声 ~1e-7 不改量级）
        // Euler 全局误差 O(1/steps)；multistep 中段二阶，整体优于 Euler。
        assert!(
            ms_err < euler_err,
            "steps={steps}: multistep {ms_err} !< Euler {euler_err}"
        );
        if steps >= 8 {
            assert!(
                ms_err < euler_err / 2.0,
                "steps={steps}: multistep {ms_err} 应至少优于 Euler {euler_err} 两倍"
            );
        }
        euler_errors.push(euler_err);
        multistep_errors.push(ms_err);
    }
    assert_eq!(calls, 4 + 8 + 16, "模型每步恰好调用一次");
    // Euler 收敛性：步数加倍误差下降。
    assert!(euler_errors[0] > euler_errors[1] && euler_errors[1] > euler_errors[2]);
    assert!(multistep_errors[0] > multistep_errors[1] && multistep_errors[1] > multistep_errors[2]);

    // “以同质量减少前向次数”测量入口：8 步 multistep 优于 16 步 Euler
    //（前向次数减半），主机闭式场对照，不宣称真实模型等价。
    let sigmas8 = uniform_sigmas(8);
    let sigmas16 = uniform_sigmas(16);
    let exact = field.analytic(&x0_f64, 1.0, 0.0);
    let (euler16, _) = euler_trajectory(&x0, &sigmas16, &field);
    let solver = MultistepSolver::new(2, true).expect("multistep 求解器");
    let (ms8, _) = solver.run(&x0, &sigmas8, |_, x, sigma| field.velocity(x, sigma));
    let ms8_err = relative_l2(ms8.last().unwrap(), &exact);
    let euler16_err = relative_l2(euler16.last().unwrap(), &exact);
    assert!(
        ms8_err < euler16_err,
        "8 次前向 multistep {ms8_err} 应优于 16 次前向 Euler {euler16_err}"
    );
}

#[test]
fn f02_first_step_euler_and_final_step_configurable() {
    let field = AffineField { a: 0.4, k: 1.0 };
    let x0 = vec![0.5f32, -1.0, 2.0];
    let sigmas = Schedule::uniform(4, 12.0, 3.0).video; // 非均匀间隔

    let solver = MultistepSolver::new(2, true).expect("multistep 求解器");
    let (traj, _) = solver.run(&x0, &sigmas, |_, x, sigma| field.velocity(x, sigma));

    // 首步必须单步 Euler 起步（与库 euler_step 逐位一致）。
    let v0 = field.velocity(&x0, sigmas[0]);
    let mut expected_first = x0.clone();
    euler_step(&mut expected_first, &v0, sigmas[0], sigmas[1]);
    assert_eq!(traj[1], expected_first, "首步 = 单步 Euler");

    // 最后一步（final_single = true）回退单步 Euler。
    let v_last = field.velocity(&traj[3], sigmas[3]);
    let mut expected_last = traj[3].clone();
    euler_step(&mut expected_last, &v_last, sigmas[3], sigmas[4]);
    assert_eq!(traj[4], expected_last, "最后一步 = 单步 Euler（可配）");

    // final_single = false：最后一步走二阶收尾，与单步 Euler 不同。
    let solver2 = MultistepSolver::new(2, false).expect("multistep 求解器");
    let (traj2, _) = solver2.run(&x0, &sigmas, |_, x, sigma| field.velocity(x, sigma));
    assert_eq!(traj2[1], expected_first, "首步不变");
    let v_last2 = field.velocity(&traj2[3], sigmas[3]);
    let mut euler_last2 = traj2[3].clone();
    euler_step(&mut euler_last2, &v_last2, sigmas[3], sigmas[4]);
    assert_ne!(traj2[4], euler_last2, "二阶收尾应不同于单步 Euler");

    // 中段二阶修正生效（不同于纯 Euler 轨迹）。
    let (euler_traj, _) = euler_trajectory(&x0, &sigmas, &field);
    assert_ne!(traj2[2], euler_traj[2], "中段应走二阶更新");
    assert!(MultistepSolver::new(0, true).is_err());
    assert!(MultistepSolver::new(3, true).is_err());
}

#[test]
fn f02_dual_modal_history_slots_are_isolated() {
    let field = AffineField { a: 0.4, k: 1.0 };
    let x0 = vec![0.25f32, -0.75, 1.5];
    let schedule = Schedule::uniform(4, 12.0, 3.0);
    let video_sigmas = &schedule.video;
    let audio_sigmas = &schedule.audio;
    let solver = MultistepSolver::new(2, true).expect("multistep 求解器");

    // 双模态锁步驱动：历史槽按分支索引，σ 表各用各的。
    let mut driver = MultistepDriver::new(&solver);
    let mut xv = x0.clone();
    let mut xa = x0.clone();
    for step in 0..4 {
        let vv = field.velocity(&xv, video_sigmas[step]);
        let va = field.velocity(&xa, audio_sigmas[step]);
        xv = driver.step(Branch::Video, step, 4, &xv, vv, video_sigmas);
        xa = driver.step(Branch::Audio, step, 4, &xa, va, audio_sigmas);
    }

    // 视频轨迹必须与单分支 run（视频 σ 表）逐位一致（历史不跨分支）。
    let (ref_video, _) = solver.run(&x0, video_sigmas, |_, x, sigma| field.velocity(x, sigma));
    assert_eq!(xv, ref_video[4], "视频分支历史槽隔离");
    let (ref_audio, _) = solver.run(&x0, audio_sigmas, |_, x, sigma| field.velocity(x, sigma));
    assert_eq!(xa, ref_audio[4], "音频分支历史槽隔离");

    // 交换音频 σ 表（误用视频表）：视频分支轨迹不变，音频分支改变。
    let mut driver2 = MultistepDriver::new(&solver);
    let mut xv2 = x0.clone();
    let mut xa2 = x0.clone();
    for step in 0..4 {
        let vv = field.velocity(&xv2, video_sigmas[step]);
        let va = field.velocity(&xa2, video_sigmas[step]); // 音频误用视频表
        xv2 = driver2.step(Branch::Video, step, 4, &xv2, vv, video_sigmas);
        xa2 = driver2.step(Branch::Audio, step, 4, &xa2, va, video_sigmas);
    }
    assert_eq!(xv2, xv, "音频分支 σ 表不得影响视频轨迹");
    assert_ne!(xa2, xa, "音频分支应响应自己的 σ 表");
}

// ---------------------------------------------------------------------------
// 非均匀保留时间点
// ---------------------------------------------------------------------------

#[test]
fn f03_explicit_grid_validates_monotone_and_endpoints() {
    let ok =
        SigmaGrid::explicit(&[1.0, 0.6, 0.3, 0.0], &[1.0, 0.5, 0.2, 0.0]).expect("合法显式网格");
    assert_eq!(ok.steps(), 3);
    // 重复点（非严格单调）拒绝。
    assert!(SigmaGrid::explicit(&[1.0, 0.5, 0.5, 0.0], &[1.0, 0.5, 0.25, 0.0]).is_err());
    // 起点非 1 拒绝。
    assert!(SigmaGrid::explicit(&[0.9, 0.5, 0.0], &[1.0, 0.5, 0.0]).is_err());
    // 终点非 0 拒绝。
    assert!(SigmaGrid::explicit(&[1.0, 0.5, 0.1], &[1.0, 0.5, 0.0]).is_err());
    // 长度 < 2 拒绝。
    assert!(SigmaGrid::explicit(&[1.0], &[1.0, 0.0]).is_err());
    // 两分支长度不等拒绝。
    assert!(SigmaGrid::explicit(&[1.0, 0.0], &[1.0, 0.5, 0.0]).is_err());
    // 非有限值拒绝。
    assert!(SigmaGrid::explicit(&[1.0, f32::NAN, 0.0], &[1.0, 0.5, 0.0]).is_err());
}

#[test]
fn f03_shifted_grid_matches_time_shift_sigma_formula() {
    // 未 shift 网格 + 双路 shift 映射，逐点对照 f64 公式。
    let base = [1.0, 0.7, 0.35, 0.0];
    let grid = SigmaGrid::shifted(&base, 12.0, 3.0).expect("shift 映射网格");
    let formula = |sigma: f64, shift: f64| shift * sigma / (1.0 + (shift - 1.0) * sigma);
    let (video, audio) = grid.sigmas();
    for (index, &base_sigma) in base.iter().enumerate() {
        assert!(
            (video[index] as f64 - formula(base_sigma as f64, 12.0)).abs() < 1e-6,
            "video[{index}]"
        );
        assert!(
            (audio[index] as f64 - formula(base_sigma as f64, 3.0)).abs() < 1e-6,
            "audio[{index}]"
        );
    }
    // 均匀网格来源与 Schedule::uniform逐点一致。
    let schedule = Schedule::uniform(3, 12.0, 3.0);
    let uniform = SigmaGrid::uniform(3, 12.0, 3.0).expect("均匀网格");
    let (video_u, audio_u) = uniform.sigmas();
    for index in 0..=3 {
        assert!((video_u[index] as f64 - schedule.video[index] as f64).abs() < 1e-6);
        assert!((audio_u[index] as f64 - schedule.audio[index] as f64).abs() < 1e-6);
    }
    // 非法参数拒绝。
    assert!(SigmaGrid::shifted(&[1.0, 0.0], 0.0, 3.0).is_err());
    assert!(SigmaGrid::uniform(0, 12.0, 3.0).is_err());
}

#[test]
fn f03_missing_forced_points_are_rejected() {
    let grid = SigmaGrid::uniform(4, 12.0, 3.0).expect("网格");
    let (video, _) = grid.sigmas();

    // 强制点在网格中 → 通过。
    let preset = load_preset(Turbo::Fl4V10, FL4V10, FL_BASE).with_forced_points(vec![video[1]]);
    grid.validate_against(&preset).expect("存在点应通过");

    // 缺一点 → 报错，且错误带缺失点（4 步 video 分支为
    // 1, 0.9730, 0.9231, 0.8, 0，0.85 不在其中）。
    let preset2 =
        load_preset(Turbo::Fl4V10, FL4V10, FL_BASE).with_forced_points(vec![video[2], 0.85]);
    let error = grid
        .validate_against(&preset2)
        .expect_err("缺失强制点必须报错");
    assert!(
        error.to_string().contains("0.85"),
        "错误应包含缺失点: {error}"
    );
    // with_grid 方向同样执行校验（预设 → 网格）。
    let preset3 = load_preset(Turbo::Fl4V10, FL4V10, FL_BASE).with_forced_points(vec![0.85]);
    assert!(preset3.with_grid(grid.clone()).is_err());

    // 容差内（1e-4）→ 通过。
    let near = (video[1] as f64 + 5e-5) as f32;
    let preset4 = load_preset(Turbo::Fl4V10, FL4V10, FL_BASE).with_forced_points(vec![near]);
    grid.validate_against(&preset4).expect("容差内点应通过");

    // 强制点越界 → 报错。
    let preset5 = load_preset(Turbo::Fl4V10, FL4V10, FL_BASE).with_forced_points(vec![1.5]);
    assert!(grid.validate_against(&preset5).is_err());
}

// ---------------------------------------------------------------------------
// 调制输入变化累计门控
// ---------------------------------------------------------------------------

#[test]
fn f04_disabled_gate_never_skips() {
    let mut gate = ModulationGate::disabled();
    let mut modulation = vec![1.0f64];
    for step in 0..12 {
        let decision = gate.observe(&modulation);
        assert!(
            !decision.skip,
            "step {step}: 默认关闭门控永不跳过（阈值未标定）"
        );
        gate.note_forward();
        modulation[0] += 0.01;
    }
    assert!(!gate.is_enabled());
    assert!(gate.take_record().is_empty(), "默认非采集模式");
}

#[test]
fn f04_gated_cumulative_sequence_and_reset() {
    // threshold = 0.05；modulation [1.0] 每步 +0.01：
    // delta_t = 0.01/(1+0.01(t−1))（t ≥ 1，相对 L2 的精确值），
    // 第 6 步累计 0.05855… ≥ 阈值触发执行并清零。
    let mut gate = ModulationGate::with_threshold(0.05).expect("门控");
    gate.collecting();
    let mut modulation = vec![1.0f64];
    let mut decisions = Vec::new();
    for _step in 0..12 {
        let decision = gate.observe(&modulation);
        decisions.push(decision.skip);
        if !decision.skip {
            gate.note_forward();
        }
        modulation[0] += 0.01;
    }
    // 首步必须执行（无上一步）；累计 < 阈值跳过，否则执行并清零。
    assert_eq!(
        decisions,
        [
            false, true, true, true, true, true, false, true, true, true, true, true
        ],
        "12 步内恰在第 0、6 步执行前向"
    );
    // 采集序列：各步观察后的累计量（f64 手算参考）。
    let record = gate.take_record();
    let expected = [
        0.0,
        0.01,
        0.0199009901,
        0.0297049117,
        0.0394136495,
        0.0490290341,
        0.0585528437,
        0.0094339623,
        0.0187797567,
        0.0280390159,
        0.0372133278,
        0.0463042369,
    ];
    assert_eq!(record.len(), 12);
    for (index, (actual, want)) in record.iter().zip(expected).enumerate() {
        assert!(
            (actual - want as f64).abs() < 1e-9,
            "record[{index}]: {actual} vs {want}"
        );
    }
    // 第二次取走为空。
    assert!(gate.take_record().is_empty());
}

#[test]
fn f04_collect_mode_records_disabled_run() {
    // 采集模式叠加在默认关闭门控上：累计不重置（无执行清零），序列单调。
    let mut gate = ModulationGate::disabled();
    gate.collecting();
    let mut modulation = vec![1.0f64];
    for _step in 0..12 {
        gate.observe(&modulation);
        modulation[0] += 0.01;
    }
    let record = gate.take_record();
    let expected = [
        0.0,
        0.01,
        0.0199009901,
        0.0297049117,
        0.0394136495,
        0.0490290341,
        0.0585528437,
        0.0679868059,
        0.0773326003,
        0.0865918596,
        0.0957661715,
        0.1048570806,
    ];
    assert_eq!(record.len(), 12);
    for (index, (actual, want)) in record.iter().zip(expected).enumerate() {
        assert!(
            (actual - want as f64).abs() < 1e-9,
            "record[{index}]: {actual}"
        );
    }
}

#[test]
fn f04_residual_cache_keyed_by_step_and_generation() {
    let blocks = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let mut cache = ResidualCache::new();
    assert!(cache.get(1, 0).is_none(), "无存储应未命中");

    cache.store(0, 0, &blocks);
    assert_eq!(
        cache.get(1, 0),
        Some(blocks.as_slice()),
        "步号连续且代次相同应命中"
    );
    assert!(cache.get(2, 0).is_none(), "步号不连续应未命中");
    assert!(cache.get(1, 1).is_none(), "条件代次变化应失效");

    cache.store(1, 1, &blocks);
    assert_eq!(cache.get(2, 1), Some(blocks.as_slice()));
    assert!(cache.get(2, 0).is_none(), "旧代次查询未命中");

    cache.invalidate();
    assert!(cache.get(2, 1).is_none(), "显式失效后未命中");
}

// ---------------------------------------------------------------------------
// First Block Cache 四卡统一决策
// ---------------------------------------------------------------------------

#[test]
fn f05_decision_is_uniform_across_ranks() {
    let policy = FirstBlockPolicy::new(0.02, 1, 1).expect("策略");
    let small = FirstBlockDigest {
        step: 3,
        delta: 0.005,
    };
    let large = FirstBlockDigest {
        step: 3,
        delta: 0.09,
    };

    // 四卡用同一摘要独立决策，结果必须一致。
    let mut plans = Vec::new();
    for _rank in 0..4 {
        plans.push(policy.decide(&small, 8));
    }
    assert!(
        plans.windows(2).all(|window| window[0] == window[1]),
        "同一摘要四卡决策必须一致"
    );
    // 跳过计划：首块 + 末端层重算，中间块跳过。
    assert_eq!(
        plans[0].recompute,
        vec![true, false, false, false, false, false, false, true]
    );
    // 摘要不同 → 允许不同（此处大变化 → 全重算）。
    let recompute = policy.decide(&large, 8);
    assert_eq!(recompute.recompute, vec![true; 8]);
    assert_ne!(plans[0], recompute, "摘要不同允许决策不同");
    // 禁用策略：恒全重算。
    let disabled = FirstBlockPolicy::disabled();
    assert_eq!(disabled.decide(&small, 8).recompute, vec![true; 8]);
    // 首块摘要计算（相对 L2，f64）：0.125 在 f32/f64 均精确，
    // 期望 0.125/√(1²+2²) = 0.125/√5。
    let delta = FirstBlockDigest::relative_delta(&[1.0, 2.0], &[1.0 + 0.125, 2.0]);
    assert!((delta - 0.125_f64 / 5.0_f64.sqrt()).abs() < 1e-15);
}

#[test]
fn f05_reduction_ids_monotonic_when_skipping() {
    // 6 层跳过 1、3、4：重算 {0, 2, 5} → 6 个归约，id 严格单调。
    let plan = BlockPlan {
        recompute: vec![true, false, true, false, false, true],
    };
    let ids = reduction_ids(&plan, 10);
    assert_eq!(ids, vec![10, 11, 12, 13, 14, 15]);
    assert!(ids.windows(2).all(|window| window[0] < window[1]));
    // 数量 = 2 × 重算层数（跳过的层不发归约）。
    assert_eq!(ids.len(), 2 * plan.active_layers());
    // 从本步结束处续接（id 连续性）。
    let full = BlockPlan::all(3);
    let next_ids = reduction_ids(&full, 16);
    assert_eq!(next_ids, vec![16, 17, 18, 19, 20, 21]);
}

// ---------------------------------------------------------------------------
// 块组中段残差缓存
// ---------------------------------------------------------------------------

#[test]
fn f06_hit_refresh_and_eviction_sequence() {
    // 6 层，前 1 后 1 → 中段 [1, 5) 共 4 层；每 2 步刷新；
    // 连续命中上限 8（不触发）；字节上限 10。
    let config = BlockGroupConfig {
        keep_front: 1,
        keep_tail: 1,
        refresh_interval: 2,
        max_consecutive_hits: 8,
        byte_limit: 10,
    };
    let mut cache = BlockGroupCache::new(config).expect("块组缓存");
    let mid = vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0]];
    assert_eq!(cache.middle_range(6), Some(1..5), "中段层号区间");

    // step0：首步无缓存 → 执行并存储（4 字节）。
    assert_eq!(
        cache.plan(0, 6),
        GroupDecision {
            reuse: false,
            reason: GroupReason::First
        }
    );
    assert_eq!(cache.store(0, &mid, 4), 0);

    // step1：距上次刷新 1 < 2 → 命中（连续命中 1）。
    assert_eq!(
        cache.plan(1, 6),
        GroupDecision {
            reuse: true,
            reason: GroupReason::Hit
        }
    );
    assert_eq!(cache.get(), Some(mid.as_slice()), "命中时复用缓存残差");
    assert_eq!(cache.consecutive_hits(), 1);

    // step2：距上次刷新 2 ≥ 2 → 间隔刷新。
    assert_eq!(
        cache.plan(2, 6),
        GroupDecision {
            reuse: false,
            reason: GroupReason::Interval
        }
    );
    assert_eq!(cache.store(2, &mid, 4), 0, "总 8 字节未超限");

    // step3：命中。
    assert_eq!(cache.plan(3, 6).reason, GroupReason::Hit);

    // step4：间隔刷新 → 存储后总 12 > 10，淘汰最旧组（step0）。
    assert_eq!(cache.plan(4, 6).reason, GroupReason::Interval);
    assert_eq!(cache.store(4, &mid, 4), 1, "超上限淘汰最旧组");
    assert_eq!(cache.group_count(), 2);
    assert_eq!(cache.total_bytes(), 8);

    // 无中段层（layers = keep_front + keep_tail）→ NoMiddle。
    assert_eq!(
        cache.plan(5, 2),
        GroupDecision {
            reuse: false,
            reason: GroupReason::NoMiddle
        }
    );
}

#[test]
fn f06_consecutive_hits_force_refresh() {
    // 至多允许 N = 2 次连续命中，第 3 次决策强制刷新。
    let config = BlockGroupConfig {
        keep_front: 1,
        keep_tail: 1,
        refresh_interval: 100,
        max_consecutive_hits: 2,
        byte_limit: 0,
    };
    let mut cache = BlockGroupCache::new(config).expect("块组缓存");
    let mid = vec![vec![9.0f32]];
    assert_eq!(
        cache.plan(0, 4),
        GroupDecision {
            reuse: false,
            reason: GroupReason::First
        }
    );
    cache.store(0, &mid, 2);
    assert_eq!(cache.plan(1, 4).reason, GroupReason::Hit);
    assert_eq!(
        cache.plan(2, 4).reason,
        GroupReason::Hit,
        "第 2 次连续命中允许"
    );
    assert_eq!(
        cache.plan(3, 4).reason,
        GroupReason::HitLimit,
        "连续命中达上限后强制刷新"
    );
    assert_eq!(cache.consecutive_hits(), 2, "非复用决策不清零");
    cache.store(3, &mid, 2);
    assert_eq!(cache.consecutive_hits(), 0, "刷新后清零");
}

// ---------------------------------------------------------------------------
// 特征外推
// ---------------------------------------------------------------------------

fn expect_use(decision: SeerDecision) -> (Vec<f32>, f64) {
    match decision {
        SeerDecision::Use {
            predicted,
            residual_rel,
        } => (predicted, residual_rel),
        SeerDecision::Refresh(reason) => panic!("期望 Use，实际 Refresh({reason:?})"),
    }
}

#[test]
fn f07_refresh_triggers_cover_each_condition() {
    // 1) 未启用：恒刷新。
    let mut disabled = SeerPredictor::disabled(2).expect("外推器");
    disabled.record(vec![1.0]);
    disabled.record(vec![1.0]);
    assert_eq!(
        disabled.predict(0.5, 0.75, 1.0),
        SeerDecision::Refresh(SeerRefreshReason::Disabled)
    );

    // 2) 历史不足（order = 2 只存了 1 步）。
    let mut insufficient = SeerPredictor::new(2, 100.0, 100.0).expect("外推器");
    assert_eq!(
        insufficient.predict(0.5, 0.75, 1.0),
        SeerDecision::Refresh(SeerRefreshReason::InsufficientHistory)
    );
    insufficient.record(vec![1.0, 0.0]);
    assert_eq!(
        insufficient.predict(0.5, 0.75, 1.0),
        SeerDecision::Refresh(SeerRefreshReason::InsufficientHistory),
        "order = 2 需要 2 步历史"
    );

    // 3) 步长突变：前间隔 0.25，当前间隔 0.05 → 比 0.2 < 1/2。
    let mut jump = SeerPredictor::new(2, 2.0, 100.0).expect("外推器");
    jump.record(vec![1.0, 0.0]);
    jump.record(vec![1.0, 0.0]);
    match jump.predict(0.70, 0.75, 1.0) {
        SeerDecision::Refresh(SeerRefreshReason::StepJump { ratio }) => {
            assert!((ratio - 0.2).abs() < 1e-12, "ratio = {ratio}");
        }
        other => panic!("期望 StepJump，实际 {other:?}"),
    }

    // 4) 不稳定：均匀间隔但 v1 与 v2 差异大 → v_pred = [−8, 0]，
    //    残差相对范数 ‖[−9, 0]‖/‖[1, 0]‖ = 9 > 0.5。
    let mut unstable = SeerPredictor::new(2, 100.0, 0.5).expect("外推器");
    unstable.record(vec![10.0, 0.0]);
    unstable.record(vec![1.0, 0.0]);
    assert_eq!(
        unstable.predict(0.5, 0.75, 1.0),
        SeerDecision::Refresh(SeerRefreshReason::Unstable { residual_rel: 9.0 })
    );

    // 5) 正常：均匀间隔、变化温和 → Use。
    let mut stable = SeerPredictor::new(2, 100.0, 0.5).expect("外推器");
    stable.record(vec![1.0, 1.0]);
    stable.record(vec![2.0, 1.0]);
    let (predicted, residual) = expect_use(stable.predict(0.5, 0.75, 1.0));
    assert_eq!(predicted, vec![3.0, 1.0]);
    assert!((residual - 1.0_f64 / 5.0_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn f07_second_order_extrapolation_pins_f64_reference() {
    // 二阶：v_pred = v1 + (Δσ_cur/Δσ_prev)·(v1 − v2)。
    let mut predictor = SeerPredictor::new(2, 100.0, 100.0).expect("外推器");
    predictor.record(vec![1.0, -2.0]); // v2 @ σ = 1.0
    predictor.record(vec![2.0, 1.0]); // v1 @ σ = 0.6
    // 均匀间隔（Δ = −0.4）：scale = 1 → v_pred = v1 + (v1 − v2) = [3, 4]。
    let (predicted, residual) = expect_use(predictor.predict(0.2, 0.6, 1.0));
    assert_eq!(predicted, vec![3.0, 4.0]);
    assert!(
        (residual - 2.0_f64.sqrt()).abs() < 1e-12,
        "‖[1,3]‖/‖[2,1]‖ = √2"
    );
    // 非均匀间隔（Δ_cur = −0.2，Δ_prev = −0.4）：scale = 0.5 → [2.5, 2.5]。
    let (predicted, residual) = expect_use(predictor.predict(0.4, 0.6, 1.0));
    assert_eq!(predicted, vec![2.5, 2.5]);
    assert!(
        (residual - 0.5_f64.sqrt()).abs() < 1e-12,
        "‖[0.5,1.5]‖/‖[2,1]‖ = √0.5"
    );

    // 一阶：v_pred = v1（无 σ 间隔依赖，residual = 0）。
    let mut first = SeerPredictor::new(1, 100.0, 100.0).expect("外推器");
    first.record(vec![2.0, 1.0]);
    let (predicted, residual) = expect_use(first.predict(0.2, 0.6, 1.0));
    assert_eq!(predicted, vec![2.0, 1.0]);
    assert_eq!(residual, 0.0);

    // 历史窗口：只保留最近 order 个。
    predictor.record(vec![7.0, 7.0]);
    assert_eq!(predictor.history_len(), 2);
}

// ---------------------------------------------------------------------------
// 正负 CFG 两路计划与隔离
// ---------------------------------------------------------------------------

#[test]
fn f08_dual_branch_segments_and_cu_seqlens() {
    // 两路批量：12 + 8 tokens。
    let plan = CfgBatchPlan::from_request(CfgMode::Batch, 3.0, true, 12, 8).expect("两路计划");
    assert!(plan.is_dual());
    assert_eq!(plan.mode(), Some(CfgMode::Batch));
    assert_eq!(plan.pos_range(), 0..12);
    assert_eq!(plan.neg_range(), Some(12..20));
    assert_eq!(plan.total_tokens(), 20);
    assert_eq!(plan.cu_seqlens(), vec![0, 12, 20]);
    assert_eq!(plan.forward_count(), 1, "批量合并一次前向");

    // 分段执行：两次前向，各分支 cu_seqlens 独立。
    let segmented =
        CfgBatchPlan::from_request(CfgMode::Segmented, 2.5, true, 12, 8).expect("分段计划");
    assert_eq!(segmented.forward_count(), 2, "分段执行两次前向");
    assert_eq!(segmented.segment_cu_seqlens(CfgBranch::Pos), vec![0, 12]);
    assert_eq!(segmented.segment_cu_seqlens(CfgBranch::Neg), vec![0, 8]);

    // 强度 > 1 但无负条件 → 单路。
    let single = CfgBatchPlan::from_request(CfgMode::Batch, 3.0, false, 12, 0).expect("单路计划");
    assert!(!single.is_dual());
    assert_eq!(single.neg_range(), None, "单路无负段");
    assert_eq!(single.cu_seqlens(), vec![0, 12]);

    // 非法参数拒绝。
    assert!(
        CfgBatchPlan::from_request(CfgMode::Batch, 2.0, true, 12, 0).is_err(),
        "两路必须有负 token"
    );
    assert!(CfgBatchPlan::from_request(CfgMode::Batch, f32::NAN, true, 12, 8).is_err());
    assert!(
        CfgBatchPlan::from_request(CfgMode::Batch, 1.0, true, 0, 8).is_err(),
        "正条件 token 必须为正"
    );
}

#[test]
fn f08_single_path_creates_no_negative_branch() {
    // 强度 == 1（BasicGuider）→ 即使存在负条件也不创建负分支。
    let plan = CfgBatchPlan::from_request(CfgMode::Batch, 1.0, true, 12, 8).expect("单路计划");
    assert!(!plan.is_dual());
    assert_eq!(plan.neg_tokens(), 0, "不分配负缓冲");
    assert_eq!(plan.forward_count(), 1);
    assert_eq!(plan.cu_seqlens(), vec![0, 12]);
    assert_eq!(plan.scale(), 1.0);

    // none 单路。
    let none = CfgBatchPlan::none();
    assert!(!none.is_dual());
    assert_eq!(none.cu_seqlens(), vec![0, 0]);
    assert_eq!(none.total_tokens(), 0);
}

#[test]
fn f08_cache_keeps_branches_isolated() {
    let key_pos = BranchKey {
        context_generation: 7,
        tags_fingerprint: 11,
        latent_fingerprint: 22,
    };
    let key_neg = BranchKey {
        context_generation: 7,
        tags_fingerprint: 33,
        latent_fingerprint: 44,
    };
    let mut cache = CfgCache::new();
    cache.put(CfgBranch::Pos, key_pos, 1024);
    cache.put(CfgBranch::Neg, key_neg, 512);

    // 同分支同键 → 命中。
    assert!(cache.get(CfgBranch::Pos, &key_pos).is_some());
    assert!(cache.get(CfgBranch::Neg, &key_neg).is_some());
    // 交叉复用：用正键查负分支 → 恒未命中（条件与缓存隔离）。
    assert!(cache.get(CfgBranch::Neg, &key_pos).is_none());
    assert!(cache.get(CfgBranch::Pos, &key_neg).is_none());
    // 同分支异键 → 未命中。
    let other = BranchKey {
        context_generation: 8,
        tags_fingerprint: 11,
        latent_fingerprint: 22,
    };
    assert!(cache.get(CfgBranch::Pos, &other).is_none());

    // 单路断言：清除负分支后不持有负缓冲。
    cache.clear(CfgBranch::Neg);
    cache.assert_single_path().expect("单路断言");
    // 负分支有缓冲 → 断言失败。
    cache.put(CfgBranch::Neg, key_neg, 512);
    assert!(cache.assert_single_path().is_err());
}

// ---------------------------------------------------------------------------
// 实际执行器/缓存钩子接线
// ---------------------------------------------------------------------------

fn hook_spec() -> ModelSpec {
    ModelSpec {
        prefix: String::from("weight."),
        hidden: 64,
        heads: 2,
        head_dim: 32,
        inner: 64,
        ffn: 128,
        layers: 2,
        refiner_layers: 1,
        text_dim: 16,
        video_channels: 4,
        audio_channels: 8,
        adaln_grid: 16,
        adaln_rank: 4,
        rope_frequencies: 4,
        video_out_heads: 1,
        vsa_gated: false,
        dtypes_known: true,
        diagnostics: Vec::new(),
        unclassified: Vec::new(),
    }
}

/// 计数用的真实 Sampler 实现：每一步返回依赖 sigma 的速度，便于验证
/// 包装是否真正跳过底层前向。
struct CountingSampler {
    spec: ModelSpec,
    video_len: usize,
    audio_len: usize,
    forwards: usize,
}

impl CountingSampler {
    fn new(video_len: usize, audio_len: usize) -> Self {
        Self {
            spec: hook_spec(),
            video_len,
            audio_len,
            forwards: 0,
        }
    }
}

impl Sampler for CountingSampler {
    fn step(
        &mut self,
        sigma: f32,
        _state: &SampleState<'_>,
    ) -> v100h3rt::error::Result<(Vec<f32>, Vec<f32>)> {
        self.forwards += 1;
        Ok((
            vec![sigma; self.video_len],
            vec![sigma + 0.25; self.audio_len],
        ))
    }

    fn refiner_artifact(&mut self, context: &[f32]) -> v100h3rt::error::Result<Vec<f32>> {
        Ok(context.to_vec())
    }

    fn spec(&self) -> ModelSpec {
        self.spec.clone()
    }

    fn shifts(&self) -> (f32, f32) {
        (12.0, 3.0)
    }
}

fn hook_state<'a>(context: &'a [f32], video: &'a [f32], audio: &'a [f32]) -> SampleState<'a> {
    SampleState {
        context,
        video,
        video_shape: [1, 1, 1, 1],
        audio,
        audio_shape: [1, 2, 1],
        conditions: &[],
        refiner: None,
    }
}

#[test]
fn f04_adaptive_sampler_skips_actual_forward_and_invalidates() {
    let context = [1.0f32, 2.0];
    let video = [0.5f32];
    let audio = [0.25f32];
    let state = hook_state(&context, &video, &audio);
    let config = AdaptiveConfig {
        modulation_threshold: Some(10.0),
        seer: None,
    };
    let mut sampler = AdaptiveSampler::new(Box::new(CountingSampler::new(2, 1)), config)
        .unwrap()
        .with_modulation_provider(Box::new(|_state, sigma| vec![sigma as f64]));

    let (first_video, first_audio) = sampler.step(1.0, &state).unwrap();
    assert_eq!(sampler.inner_forwards(), 1);
    assert_eq!(sampler.f04_skips(), 0);
    assert_eq!(first_video, vec![1.0, 1.0]);
    assert_eq!(first_audio, vec![1.25]);

    // 第二步与第三步调制变化累计均 < 阈值：真正跳过底层 Sampler::step，
    // 返回 `ResidualCache` 中缓存速度。
    let (second_video, second_audio) = sampler.step(0.999, &state).unwrap();
    assert_eq!(sampler.inner_forwards(), 1);
    assert_eq!(sampler.f04_skips(), 1);
    assert_eq!(second_video, first_video);
    assert_eq!(second_audio, first_audio);
    let (third_video, _) = sampler.step(0.998, &state).unwrap();
    assert_eq!(sampler.inner_forwards(), 1);
    assert_eq!(sampler.f04_skips(), 2);
    assert_eq!(third_video, first_video);

    // 显式失效后残差缓存不可用：即使门控累计满足也必须真实前向刷新。
    sampler.invalidate();
    let (refreshed, _) = sampler.step(0.997, &state).unwrap();
    assert_eq!(sampler.inner_forwards(), 2);
    assert_eq!(refreshed, vec![0.997, 0.997]);
}

#[test]
fn f04_enabled_without_real_modulation_provider_is_explicit_error() {
    let context = [1.0f32];
    let video = [0.5f32];
    let audio = [0.25f32];
    let state = hook_state(&context, &video, &audio);
    let mut sampler = AdaptiveSampler::new(
        Box::new(CountingSampler::new(1, 1)),
        AdaptiveConfig {
            modulation_threshold: Some(1.0),
            seer: None,
        },
    )
    .unwrap();
    let err = sampler.step(1.0, &state).unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert!(err.detail().contains("实际调制输入"));
    assert_eq!(sampler.inner_forwards(), 0);
}

#[test]
fn f07_seer_uses_real_sigma_history_and_default_is_off() {
    let context = [1.0f32];
    let video = [0.5f32];
    let audio = [0.25f32];
    let state = hook_state(&context, &video, &audio);

    let mut sampler = AdaptiveSampler::new(
        Box::new(CountingSampler::new(2, 1)),
        AdaptiveConfig {
            modulation_threshold: None,
            seer: Some(SeerSetup {
                order: 1,
                ratio_limit: 10.0,
                residual_limit: 10.0,
            }),
        },
    )
    .unwrap();
    // 首步历史不足 → Refresh（真实前向）。
    let (first, _) = sampler.step(1.0, &state).unwrap();
    assert_eq!(sampler.inner_forwards(), 1);
    assert_eq!(sampler.f07_uses(), 0);
    // 后续步一阶外推沿用上一步真实速度，底层不再调用。
    for sigma in [0.8f32, 0.6f32] {
        let (video, _) = sampler.step(sigma, &state).unwrap();
        assert_eq!(video, first);
    }
    assert_eq!(sampler.inner_forwards(), 1);
    assert_eq!(sampler.f07_uses(), 2);

    // 默认配置必须关闭：三步均调用真实前向且输出随 sigma 改变。
    let mut plain = AdaptiveSampler::new(
        Box::new(CountingSampler::new(1, 1)),
        AdaptiveConfig::default(),
    )
    .unwrap();
    assert!(!plain.is_enabled());
    for (index, sigma) in [1.0f32, 0.8, 0.6].into_iter().enumerate() {
        let (video, _) = plain.step(sigma, &state).unwrap();
        assert_eq!(video, vec![sigma]);
        assert_eq!(plain.inner_forwards(), index + 1);
    }
    assert_eq!(plain.f04_skips(), 0);
    assert_eq!(plain.f07_uses(), 0);
}

#[test]
fn f05_layer_hook_skips_middle_layers_with_real_residual_cache() {
    let policy = FirstBlockPolicy::new(1.0, 1, 1).expect("F05 策略");
    let mut hooks = LayerCacheExecutor::first_block(policy);
    let initial = [1.0f32, 2.0];
    let calls = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let calls_log = calls.clone();
    let mut layer = |index: usize, input: &[f32]| {
        calls_log.borrow_mut().push(index);
        Ok(input
            .iter()
            .map(|value| value + 0.001 * (index as f32 + 1.0))
            .collect())
    };
    // 首步强制全重算并填充逐层残差缓存（绝不在无缓存时跳层）。
    let first = hooks.run(0, 5, &initial, &mut layer).unwrap();
    assert_eq!(first.recomputed, vec![0, 1, 2, 3, 4]);
    assert!(first.reused.is_empty());
    assert_eq!(*calls.borrow(), vec![0, 1, 2, 3, 4]);

    calls.borrow_mut().clear();
    let second = hooks.run(1, 5, &initial, &mut layer).unwrap();
    assert_eq!(first.first_block_delta, Some(0.0));
    assert_eq!(second.recomputed, vec![0, 4], "首块与末端层保持重算");
    assert_eq!(second.reused, vec![1, 2, 3]);
    assert_eq!(*calls.borrow(), vec![0, 4], "中间层真实未执行");
    for (actual, expected) in second.hidden.iter().zip(&first.hidden) {
        assert!((actual - expected).abs() < 1e-6);
    }
    assert!(second.first_block_delta.unwrap() < 1.0);

    // 阈值 0（启用但永不跳）保持全重算。
    let mut never = LayerCacheExecutor::first_block(FirstBlockPolicy::new(0.0, 1, 1).unwrap());
    never.run(0, 5, &initial, &mut layer).unwrap();
    calls.borrow_mut().clear();
    let report = never.run(1, 5, &initial, &mut layer).unwrap();
    assert_eq!(report.recomputed, vec![0, 1, 2, 3, 4]);
    assert_eq!(*calls.borrow(), vec![0, 1, 2, 3, 4]);
}

#[test]
fn f06_layer_hook_reuses_middle_and_refreshes_on_hit_limit() {
    let config = BlockGroupConfig {
        keep_front: 1,
        keep_tail: 1,
        refresh_interval: 100,
        max_consecutive_hits: 2,
        byte_limit: 0,
    };
    let mut hooks = LayerCacheExecutor::block_group(config).unwrap();
    let initial = [3.0f32, -1.0];
    let calls = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let calls_log = calls.clone();
    let mut layer = |index: usize, input: &[f32]| {
        calls_log.borrow_mut().push(index);
        Ok(input
            .iter()
            .map(|value| value * 0.99 + 0.01 * (index as f32 + 1.0))
            .collect())
    };
    let first = hooks.run(0, 5, &initial, &mut layer).unwrap();
    assert_eq!(first.recomputed, vec![0, 1, 2, 3, 4]);
    assert_eq!(first.group_reason, Some(GroupReason::First));
    calls.borrow_mut().clear();

    let hit1 = hooks.run(1, 5, &initial, &mut layer).unwrap();
    assert_eq!(hit1.recomputed, vec![0, 4]);
    assert_eq!(hit1.reused, vec![1, 2, 3]);
    assert_eq!(hit1.group_reason, Some(GroupReason::Hit));
    assert_eq!(*calls.borrow(), vec![0, 4]);
    calls.borrow_mut().clear();

    let hit2 = hooks.run(2, 5, &initial, &mut layer).unwrap();
    assert_eq!(hit2.reused, vec![1, 2, 3]);
    assert_eq!(*calls.borrow(), vec![0, 4]);
    calls.borrow_mut().clear();

    let refresh = hooks.run(3, 5, &initial, &mut layer).unwrap();
    assert_eq!(refresh.group_reason, Some(GroupReason::HitLimit));
    assert_eq!(refresh.recomputed, vec![0, 1, 2, 3, 4]);
    assert!(refresh.reused.is_empty());
    assert_eq!(*calls.borrow(), vec![0, 1, 2, 3, 4]);
}

#[test]
fn f06_layer_hook_runs_real_dit_block_forward_and_default_disabled_matches() {
    let spec = hook_spec();
    let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
    for (name, _dtype, shape) in common::spec_tensors() {
        let key = name.strip_prefix("weight.").unwrap_or(&name).to_owned();
        let count = shape.iter().product::<usize>();
        let mut values = vec![0.0f32; count];
        if key.ends_with("norm.weight") {
            values.fill(1.0);
        } else if !key.ends_with(".bias") {
            for (index, value) in values.iter_mut().enumerate() {
                *value = (((index * 13 + 5) % 19) as f32 - 9.0) * 0.0005;
            }
        }
        tensors.insert(key, values);
    }
    let weights = Weights::new(spec.clone(), tensors).unwrap();
    let tokens = 4usize;
    let hidden: Vec<f32> = (0..tokens * spec.hidden)
        .map(|index| ((index % 23) as f32 - 11.0) * 0.02)
        .collect();
    let rows = vec![0usize; tokens];
    let angles = vec![0.01f32; tokens * 3 * spec.rope_frequencies];
    let time_embedding = vec![0.1f32; spec.adaln_rank];

    let mut disabled = LayerCacheExecutor::disabled();
    let dense = run_model_layers_cached(
        &weights,
        &spec,
        &mut disabled,
        0,
        &hidden,
        &rows,
        &angles,
        &time_embedding,
    )
    .unwrap();
    assert_eq!(dense.recomputed, vec![0, 1]);

    let config = BlockGroupConfig {
        keep_front: 0,
        keep_tail: 0,
        refresh_interval: 4,
        max_consecutive_hits: 4,
        byte_limit: 0,
    };
    let mut cached = LayerCacheExecutor::from_config(LayerCacheConfig::BlockGroup(config)).unwrap();
    let first = run_model_layers_cached(
        &weights,
        &spec,
        &mut cached,
        0,
        &hidden,
        &rows,
        &angles,
        &time_embedding,
    )
    .unwrap();
    assert!(first.hidden.iter().all(|x| x.is_finite()));
    assert_eq!(first.recomputed, vec![0, 1]);
    let second = run_model_layers_cached(
        &weights,
        &spec,
        &mut cached,
        1,
        &hidden,
        &rows,
        &angles,
        &time_embedding,
    )
    .unwrap();
    assert!(
        second.recomputed.is_empty(),
        "两个真实主干层均由 F06 缓存复用"
    );
    assert_eq!(second.reused, vec![0, 1]);
    assert_eq!(second.group_reason, Some(GroupReason::Hit));
    assert!(second.hidden.iter().all(|x| x.is_finite()));
    assert_eq!(
        first.hidden, dense.hidden,
        "Disabled 路径与直接层循环逐位一致"
    );
}

/// 测试用真实批量/分段后端：每个分支按条件和分支符号做确定性线性计算。
#[derive(Default)]
struct MockCfgExecutor {
    single_calls: usize,
    batch_calls: usize,
}

impl MockCfgExecutor {
    fn compute(branch: CfgBranch, sigma: f32, state: &SampleState<'_>) -> BranchVelocity {
        let context_sum: f32 = state.context.iter().sum();
        let base = context_sum * 0.1 + sigma;
        let signed = match branch {
            CfgBranch::Pos => base,
            CfgBranch::Neg => -base,
        };
        BranchVelocity {
            video: vec![signed, signed * 0.5],
            audio: vec![signed + 0.125],
        }
    }
}

impl CfgForwardExecutor for MockCfgExecutor {
    fn forward_single(
        &mut self,
        branch: CfgBranch,
        sigma: f32,
        state: &SampleState<'_>,
    ) -> v100h3rt::error::Result<BranchVelocity> {
        self.single_calls += 1;
        Ok(Self::compute(branch, sigma, state))
    }

    fn forward_batch(
        &mut self,
        sigma: f32,
        plan: &CfgBatchPlan,
        positive: &SampleState<'_>,
        negative: &SampleState<'_>,
    ) -> v100h3rt::error::Result<(BranchVelocity, BranchVelocity)> {
        assert_eq!(plan.mode(), Some(CfgMode::Batch));
        assert_eq!(
            plan.cu_seqlens(),
            vec![0, plan.pos_tokens(), plan.total_tokens()]
        );
        self.batch_calls += 1;
        Ok((
            Self::compute(CfgBranch::Pos, sigma, positive),
            Self::compute(CfgBranch::Neg, sigma, negative),
        ))
    }
}

#[test]
fn f08_cfg_runtime_batch_segmented_single_and_isolation() {
    let pos_context = [1.0f32, 2.0];
    let neg_context = [-1.0f32, -2.0];
    let latent = [0.5f32];
    let pos_state = hook_state(&pos_context, &latent, &latent);
    let neg_state = hook_state(&neg_context, &latent, &latent);
    let pos_key = BranchKey {
        context_generation: 1,
        tags_fingerprint: 10,
        latent_fingerprint: 20,
    };
    let neg_key = BranchKey {
        context_generation: 1,
        tags_fingerprint: 11,
        latent_fingerprint: 21,
    };

    // 两路批量：后端只被调用一次，结果服从 guidance 公式。
    let batch_plan = CfgBatchPlan::from_request(CfgMode::Batch, 3.0, true, 2, 2).unwrap();
    let mut batch_executor = MockCfgExecutor::default();
    let mut runtime = CfgRuntime::new();
    let result = runtime
        .execute(
            &mut batch_executor,
            &batch_plan,
            0.5,
            &pos_state,
            Some(&neg_state),
            pos_key,
            Some(neg_key),
        )
        .unwrap();
    assert_eq!(result.forward_count, 1);
    assert_eq!(batch_executor.batch_calls, 1);
    assert_eq!(batch_executor.single_calls, 0);
    // pos = 0.8, neg = -0.2 → guided = neg + 3*(pos-neg) = 2.8。
    assert!((result.velocity.video[0] - 2.8).abs() < 1e-6);
    assert!((result.velocity.audio[0] - 2.925).abs() < 1e-6);
    // 两路缓存各自写入隔离槽；跨分支查询恒不命中。
    assert!(runtime.cache().get(CfgBranch::Pos, &pos_key).is_some());
    assert!(runtime.cache().get(CfgBranch::Neg, &neg_key).is_some());
    assert!(runtime.cache().get(CfgBranch::Pos, &neg_key).is_none());
    assert!(runtime.cache().get(CfgBranch::Neg, &pos_key).is_none());

    let again = runtime
        .execute(
            &mut batch_executor,
            &batch_plan,
            0.5,
            &pos_state,
            Some(&neg_state),
            pos_key,
            Some(neg_key),
        )
        .unwrap();
    assert!(again.pos_cache_hit && again.neg_cache_hit);

    // 分段：正负各一次真实调用，结果与批量一致。
    let seg_plan = CfgBatchPlan::from_request(CfgMode::Segmented, 3.0, true, 2, 2).unwrap();
    let mut seg_executor = MockCfgExecutor::default();
    let mut seg_runtime = CfgRuntime::new();
    let seg = seg_runtime
        .execute(
            &mut seg_executor,
            &seg_plan,
            0.5,
            &pos_state,
            Some(&neg_state),
            pos_key,
            Some(neg_key),
        )
        .unwrap();
    assert_eq!(seg.forward_count, 2);
    assert_eq!(seg_executor.single_calls, 2);
    assert_eq!(seg_executor.batch_calls, 0);
    assert!((seg.velocity.video[0] - result.velocity.video[0]).abs() < 1e-6);

    // BasicGuider 单路：不创建负分支/负缓存，只调用一次正分支。
    let single_plan = CfgBatchPlan::from_request(CfgMode::Batch, 1.0, true, 2, 2).unwrap();
    let mut single_executor = MockCfgExecutor::default();
    let mut single_runtime = CfgRuntime::new();
    let single = single_runtime
        .execute(
            &mut single_executor,
            &single_plan,
            0.5,
            &pos_state,
            None,
            pos_key,
            None,
        )
        .unwrap();
    assert_eq!(single.forward_count, 1);
    assert_eq!(single_executor.single_calls, 1);
    assert_eq!(single.neg_cache_bytes, 0);
    single_runtime.cache().assert_single_path().unwrap();
    assert!((single.velocity.video[0] - 0.8).abs() < 1e-6);
    assert!(
        single_runtime
            .cache()
            .get(CfgBranch::Neg, &neg_key)
            .is_none()
    );

    // 没有真实批量能力的 Sampler 适配器必须显式报错，不能把分段伪装成批量。
    let mut adapter = SamplerCfgExecutor::new(CountingSampler::new(1, 1));
    let err = adapter
        .forward_batch(0.5, &batch_plan, &pos_state, &neg_state)
        .unwrap_err();
    assert!(err.detail().contains("无批量前向能力"));
}
