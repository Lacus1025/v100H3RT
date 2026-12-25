//! 采样测试。
//!
//! 覆盖 shift 换算、时间表构造与去重、时间嵌入插值
//! 与越界夹回、均匀调度固定值与步数，以及 Euler 多步落在 clean latent
//! 零速度与符号方向；另覆盖采样与缓存策略 σ 网格与调度的一致性、多步求解器
//! 一阶退化与 Euler 逐位一致。

use v100h3rt::dit::timestep::{Modality, StepTimesteps, time_shift_sigma};
use v100h3rt::sampler::multistep::MultistepSolver;
use v100h3rt::sampler::sigma_grid::SigmaGrid;
use v100h3rt::sampler::{Schedule, euler_step};

#[test]
fn shift_is_identity_at_sigma_one() {
    assert_eq!(time_shift_sigma(1.0, 12.0, 3.0), 1.0);
    assert_eq!(time_shift_sigma(1.0, 3.0, 12.0), 1.0);
    assert_eq!(time_shift_sigma(1.0, 1.0, 12.0), 1.0);
}

#[test]
fn shift_round_trips_between_schedules() {
    let shifted = time_shift_sigma(0.3, 1.0, 12.0);
    let back = time_shift_sigma(shifted, 12.0, 1.0);
    assert!((back - 0.3).abs() < 1e-6, "{back}");
}

#[test]
fn shift_maps_half_to_twelve_thirteenths() {
    assert!((time_shift_sigma(0.5, 1.0, 12.0) - 12.0 / 13.0).abs() < 1e-6);
}

#[test]
fn build_orders_and_dedups_timesteps() {
    let timesteps = StepTimesteps::build(0.7, 12.0, 3.0);
    assert_eq!(timesteps.values.len(), 2);
    assert!(timesteps.values[0] < timesteps.values[1]);
    assert_eq!(timesteps.video, 0);
    assert_eq!(timesteps.audio, 1);
    assert_eq!(timesteps.modulation_row(1, Modality::Audio), 5);

    // sigma = 1 时两路时间都为 0，去重为一行。
    let equal = StepTimesteps::build(1.0, 3.0, 3.0);
    assert_eq!((equal.values.len(), equal.video, equal.audio), (1, 0, 0));
    assert_eq!(equal.values[0], 0.0);

    // sigma 低于 1e-6 时截断，不产生负时间。
    let clamped = StepTimesteps::build(0.0, 12.0, 3.0);
    assert!(clamped.values.iter().all(|&value| value >= 0.0));
}

#[test]
fn time_embedding_interpolates_the_table() {
    // grid = 3、rank = 2，行主序：[0, 0]、[10, 10]、[20, 20]。
    let table = [0.0, 0.0, 10.0, 10.0, 20.0, 20.0];
    let timesteps = StepTimesteps {
        values: vec![0.0, 0.5, 1.0],
        video: 0,
        audio: 2,
    };
    assert_eq!(
        timesteps.time_embedding(&table, 3, 2),
        [0.0, 0.0, 10.0, 10.0, 20.0, 20.0]
    );
}

#[test]
fn time_embedding_clamps_out_of_range_times() {
    // grid = 3、rank = 2：[0, 1]、[2, 3]、[4, 5]。
    let table = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let timesteps = StepTimesteps {
        values: vec![-0.5, 1.5, 0.25],
        video: 0,
        audio: 1,
    };
    // −0.5 夹回首行；1.5 夹回末行；0.25 → pos 0.5，首两行中点。
    assert_eq!(
        timesteps.time_embedding(&table, 3, 2),
        [0.0, 1.0, 4.0, 5.0, 1.0, 2.0]
    );
}

#[test]
fn uniform_schedule_pins_sigma_values() {
    let schedule = Schedule::uniform(4, 12.0, 3.0);
    assert_eq!(schedule.steps(), 4);
    assert_eq!(schedule.video.len(), 5);
    assert_eq!(schedule.audio.len(), 5);
    let video = [1.0, 0.9730, 0.9231, 0.8000, 0.0];
    let audio = [1.0, 0.9000, 0.7500, 0.5000, 0.0];
    for (actual, expected) in schedule.video.iter().zip(video) {
        assert!((actual - expected).abs() < 1e-4, "{:?}", schedule.video);
    }
    for (actual, expected) in schedule.audio.iter().zip(audio) {
        assert!((actual - expected).abs() < 1e-4, "{:?}", schedule.audio);
    }
    // 终点恒为 0，不再调用模型。
    assert_eq!(schedule.video.last().unwrap(), &0.0);
    assert_eq!(schedule.audio.last().unwrap(), &0.0);

    // 一步调度：[1, 0]。
    let single = Schedule::uniform(1, 12.0, 3.0);
    assert_eq!(single.steps(), 1);
    assert_eq!(single.video, [1.0, 0.0]);
    assert_eq!(single.audio, [1.0, 0.0]);
}

#[test]
fn euler_lands_on_the_clean_latent() {
    let (clean, noise) = (2.0f32, -1.0f32);
    let velocity = noise - clean;
    let mut latent = vec![noise; 3];
    let schedule = Schedule::uniform(3, 12.0, 3.0);
    for step in 0..schedule.steps() {
        euler_step(
            &mut latent,
            &[velocity; 3],
            schedule.video[step],
            schedule.video[step + 1],
        );
    }
    for &value in &latent {
        assert!((value - clean).abs() < 1e-6, "{value}");
    }
}

#[test]
fn euler_step_sign_and_zero_velocity() {
    // sigma 递减（delta < 0）、速度指向 clean：单步后向 clean 靠拢但不越过。
    let mut latent = [-1.0f32];
    let schedule = Schedule::uniform(3, 12.0, 3.0);
    euler_step(&mut latent, &[-3.0], schedule.video[0], schedule.video[1]);
    assert!(latent[0] > -1.0, "{:?}", latent);
    assert!(latent[0] < 2.0, "{:?}", latent);

    // 零速度：latent 不动。
    let mut still = [0.75f32, -2.0];
    euler_step(&mut still, &[0.0; 2], 0.5, 0.25);
    assert_eq!(still, [0.75, -2.0]);
}

#[test]
fn sigma_grid_uniform_equals_schedule_uniform() {
    // 均匀网格来源与 Schedule::uniform 逐点一致（双分支、多步数）。
    for steps in [1usize, 3, 7] {
        let schedule = Schedule::uniform(steps, 12.0, 3.0);
        let grid = SigmaGrid::uniform(steps, 12.0, 3.0).expect("均匀网格");
        let (video, audio) = grid.sigmas();
        assert_eq!(video.len(), steps + 1);
        assert_eq!(audio.len(), steps + 1);
        for index in 0..=steps {
            assert!((video[index] as f64 - schedule.video[index] as f64).abs() < 1e-6);
            assert!((audio[index] as f64 - schedule.audio[index] as f64).abs() < 1e-6);
        }
    }
}

#[test]
fn multistep_depth_one_degenerates_to_euler() {
    // history_depth = 1（无差分修正）应与单步 Euler 基线逐位一致。
    let x0 = vec![0.3f32, -1.2, 2.5];
    let sigmas = Schedule::uniform(4, 12.0, 3.0).video;
    let field = |x: &[f32], sigma: f32| {
        // 确定性闭式速度场。
        x.iter()
            .map(|&value| value * 0.5 + sigma * 2.0 - 1.0)
            .collect::<Vec<f32>>()
    };
    let solver = MultistepSolver::new(1, true).expect("求解器");
    let (trajectory, _) = solver.run(&x0, &sigmas, |_, x, sigma| field(x, sigma));
    let mut expected = x0.clone();
    for step in 0..4 {
        let velocity = field(&expected, sigmas[step]);
        euler_step(&mut expected, &velocity, sigmas[step], sigmas[step + 1]);
        assert_eq!(trajectory[step + 1], expected, "step {step}");
    }
}
