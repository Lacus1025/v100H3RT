//! engine 主机侧测试（默认构建，无 GPU，助手自含不依赖 tests/common）。
//!
//! 覆盖：StepPlan 的 σ 序列与规格校验、阶段顺序、CommRendezvous 锁步
//!（真实线程 + 哑缓冲）、TP4 缓冲分配/释放纪律、双分支 Euler 记账。
//! GPU 实跑（Engine 全链路、每步 2×主干层数 次原地 SUM、四线程锁步）
//! 尚未验证。

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use v100h3rt::dit::tp4::{LatentMode, ReductionMode};
use v100h3rt::engine::{
    BufferEvent, BufferStep, CommRendezvous, EngineOptions, EventPoolPlan, ExecPlan,
    GpuResidentPlan, HeartbeatPlan, PaddingPlan, Phase, PlanCache, RequestLifecycle, RequestState,
    ShapeBucket, StepPlan, check_buffer_schedule, euler_step_dual, layer_buffer_schedule,
    step_event_order,
};
use v100h3rt::error::{Error, Kind};
use v100h3rt::runtime::comm::CommBackend;
use v100h3rt::runtime::memory::DeviceSlice;
use v100h3rt::sampler::Schedule;

/// 哑缓冲（不在真实设备上，仅主机锁步测试用；不同 rank 指针不同，便于
/// 断言 bufs 的 rank 序）。
fn dummy_buf(rank: usize, count: usize) -> DeviceSlice {
    DeviceSlice::from_raw(
        (0x1000usize + rank * 0x1000) as *const std::ffi::c_void,
        count * 2,
        std::ptr::null_mut(),
    )
}

// ---------------------------------------------------------------------------
// StepPlan
// ---------------------------------------------------------------------------

/// steps=4 时 σ 序列与 sampler::Schedule::uniform 数值一致（1e-5）。
#[test]
fn step_plan_sigmas_match_uniform_schedule() {
    let plan = StepPlan::new(4, 12.0, 3.0).expect("steps=4 合法");
    let schedule = Schedule::uniform(4, 12.0, 3.0);
    assert_eq!(plan.steps(), 4);
    let (video, audio) = plan.sigmas();
    // σ 各长 steps+1，终点 0（终点不再调模型，模型调用步数 = steps）。
    assert_eq!(video.len(), 5);
    assert_eq!(audio.len(), 5);
    assert_eq!(video[4], 0.0);
    assert_eq!(audio[4], 0.0);
    for i in 0..=4 {
        assert!(
            (video[i] - schedule.video[i]).abs() < 1e-5,
            "video σ[{i}] = {} 与 uniform {} 不一致",
            video[i],
            schedule.video[i]
        );
        assert!(
            (audio[i] - schedule.audio[i]).abs() < 1e-5,
            "audio σ[{i}] = {} 与 uniform {} 不一致",
            audio[i],
            schedule.audio[i]
        );
    }
    // σ 单调递减至 0。
    for i in 0..4 {
        assert!(video[i] > video[i + 1], "video σ 未单调递减: i={i}");
        assert!(audio[i] > audio[i + 1], "audio σ 未单调递减: i={i}");
    }
}

/// steps=0 或 shift 非有限/0/负 → Err(Spec)。
#[test]
fn step_plan_rejects_zero_steps_and_bad_shifts() {
    let cases: [(usize, f32, f32); 8] = [
        (0, 12.0, 3.0),
        (4, 0.0, 3.0),
        (4, -1.0, 3.0),
        (4, f32::NAN, 3.0),
        (4, f32::INFINITY, 3.0),
        (4, 12.0, 0.0),
        (4, 12.0, f32::NAN),
        (4, 12.0, f32::NEG_INFINITY),
    ];
    for (steps, sv, sa) in cases {
        let err = match StepPlan::new(steps, sv, sa) {
            Ok(_) => panic!("steps={steps} sv={sv} sa={sa} 应被拒绝"),
            Err(err) => err,
        };
        assert_eq!(
            err.kind(),
            Kind::Spec,
            "steps={steps} sv={sv} sa={sa} 期望 Spec"
        );
    }
}

/// 阶段顺序固定。
#[test]
fn phase_order_is_fixed() {
    let plan = StepPlan::new(2, 12.0, 3.0).expect("合法");
    assert_eq!(
        plan.phase_order(),
        &[
            Phase::Qkv,
            Phase::Sdpa,
            Phase::OutProj,
            Phase::CommAttn,
            Phase::Ffn,
            Phase::CommFfn,
            Phase::Sampling,
        ]
    );
}

// ---------------------------------------------------------------------------
// CommRendezvous 锁步（真实线程，无 GPU）
// ---------------------------------------------------------------------------

/// driver（即 rank 0，wait_driver）+ 3 waiter，完成 5 个 reduction：
/// completed()==5、submit 恰好 5 次、bufs 按 rank 序、count 传递正确。
#[test]
fn rendezvous_driver_and_three_waiters_complete_five_reductions() {
    let rendezvous = Arc::new(CommRendezvous::new());
    let submit_count = Arc::new(AtomicUsize::new(0));

    let mut waiters = Vec::new();
    for rank in 1..4usize {
        let rendezvous = Arc::clone(&rendezvous);
        waiters.push(thread::spawn(move || {
            for reduction in 0..5u64 {
                rendezvous
                    .wait(rank, reduction, dummy_buf(rank, 100), 100)
                    .unwrap_or_else(|err| panic!("rank {rank} reduction {reduction}: {err}"));
            }
        }));
    }

    let submit_count_drv = Arc::clone(&submit_count);
    let driver_rdv = Arc::clone(&rendezvous);
    let driver = thread::spawn(move || {
        for reduction in 0..5u64 {
            driver_rdv
                .wait_driver(reduction, dummy_buf(0, 100), 100)
                .unwrap_or_else(|err| panic!("driver reduction {reduction}: {err}"));
            driver_rdv
                .drive(reduction, |bufs, count| {
                    assert_eq!(count, 100, "reduction {reduction} count 传递错误");
                    assert_eq!(bufs.len(), 4);
                    for rank in 0..4 {
                        assert_eq!(
                            bufs[rank].as_ptr(),
                            dummy_buf(rank, 100).as_ptr(),
                            "reduction {reduction} bufs[{rank}] 指针不符（rank 序错误）"
                        );
                    }
                    submit_count_drv.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap_or_else(|err| panic!("driver drive {reduction}: {err}"));
        }
    });

    for handle in waiters {
        handle.join().expect("waiter 线程正常退出");
    }
    driver.join().expect("driver 线程正常退出");

    assert_eq!(rendezvous.completed(), 5);
    assert_eq!(submit_count.load(Ordering::SeqCst), 5);
}

/// 引擎模式：4 个等待线程（rank 0..3 均用 wait）+ 独立 driver（只 drive）。
#[test]
fn rendezvous_engine_pattern_four_waiters_and_driver() {
    let rendezvous = Arc::new(CommRendezvous::new());
    let submit_count = Arc::new(AtomicUsize::new(0));

    let mut waiters = Vec::new();
    for rank in 0..4usize {
        let rendezvous = Arc::clone(&rendezvous);
        waiters.push(thread::spawn(move || {
            for reduction in 0..3u64 {
                rendezvous
                    .wait(rank, reduction, dummy_buf(rank, 64), 64)
                    .unwrap_or_else(|err| panic!("rank {rank} reduction {reduction}: {err}"));
            }
        }));
    }
    let submit_count_drv = Arc::clone(&submit_count);
    let driver_rdv = Arc::clone(&rendezvous);
    let driver = thread::spawn(move || {
        for reduction in 0..3u64 {
            driver_rdv
                .drive(reduction, |bufs, count| {
                    assert_eq!(count, 64);
                    assert_eq!(bufs.len(), 4);
                    submit_count_drv.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap_or_else(|err| panic!("drive {reduction}: {err}"));
        }
    });

    for handle in waiters {
        handle.join().expect("waiter 线程正常退出");
    }
    driver.join().expect("driver 线程正常退出");

    assert_eq!(rendezvous.completed(), 3);
    assert_eq!(submit_count.load(Ordering::SeqCst), 3);
}

/// 乱序 reduction id → Err(Spec，带 rank 上下文)。
#[test]
fn rendezvous_rejects_out_of_order_reduction_id() {
    let rendezvous = CommRendezvous::new();
    let err = rendezvous
        .wait(1, 1, dummy_buf(1, 10), 10)
        .expect_err("reduction 1 先于 0 应被拒绝");
    assert_eq!(err.kind(), Kind::Spec);
    assert_eq!(err.rank(), Some(1));
    rendezvous.abort(1);
    let err = rendezvous
        .wait(0, 0, dummy_buf(0, 10), 10)
        .expect_err("abort 后 wait 应被拒绝");
    assert_eq!(err.rank(), Some(0));
    assert_eq!(rendezvous.completed(), 0);
}

/// 重复到达 → Err(Spec，带 rank 上下文)；abort 后其余等待者也 Err。
#[test]
fn rendezvous_rejects_duplicate_arrival() {
    let rendezvous = Arc::new(CommRendezvous::new());
    let rank1 = Arc::clone(&rendezvous);
    let waiter = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        rank1.wait(1, 0, dummy_buf(1, 10), 10)
    });
    thread::sleep(Duration::from_millis(80));
    let err = rendezvous
        .wait(1, 0, dummy_buf(1, 10), 10)
        .expect_err("重复到达应被拒绝");
    assert_eq!(err.kind(), Kind::Spec);
    assert_eq!(err.rank(), Some(1));
    rendezvous.abort(1);
    let result = waiter.join().expect("waiter 线程退出");
    assert!(result.is_err(), "abort 后先到者应得 Err");
}

/// count 不一致 → abort，所有等待者 Err（带 rank 上下文）。
#[test]
fn rendezvous_count_mismatch_aborts_all_waiters() {
    let rendezvous = Arc::new(CommRendezvous::new());
    let mut waiters = Vec::new();
    for rank in [2usize, 3] {
        let rendezvous = Arc::clone(&rendezvous);
        waiters.push(thread::spawn(move || {
            rendezvous.wait(rank, 0, dummy_buf(rank, 100), 100)
        }));
    }
    let rank1 = Arc::clone(&rendezvous);
    let mismatch = thread::spawn(move || {
        thread::sleep(Duration::from_millis(80));
        rank1.wait(1, 0, dummy_buf(1, 200), 200)
    });
    let driver_rdv = Arc::clone(&rendezvous);
    let driver = thread::spawn(move || driver_rdv.wait_driver(0, dummy_buf(0, 100), 100));

    for handle in waiters {
        let result = handle.join().expect("waiter 线程退出");
        assert!(result.is_err(), "count 不一致应中止整组");
    }
    let mismatch_err = mismatch
        .join()
        .expect("rank 1 线程退出")
        .err()
        .expect("count 不一致者应得 Err");
    assert_eq!(mismatch_err.rank(), Some(1));
    let driver_result = driver.join().expect("driver 线程退出");
    assert!(driver_result.is_err(), "count 不一致时 driver 应得 Err");
    assert_eq!(rendezvous.completed(), 0);
}

/// submit 失败 → 所有等待者 Err，driver 得到 submit 的错。
#[test]
fn rendezvous_submit_failure_errors_all_waiters() {
    let rendezvous = Arc::new(CommRendezvous::new());
    let mut waiters = Vec::new();
    for rank in 1..4usize {
        let rendezvous = Arc::clone(&rendezvous);
        waiters.push(thread::spawn(move || {
            rendezvous.wait(rank, 0, dummy_buf(rank, 10), 10)
        }));
    }
    let driver_rdv = Arc::clone(&rendezvous);
    let driver = thread::spawn(move || {
        driver_rdv
            .wait_driver(0, dummy_buf(0, 10), 10)
            .expect("driver wait_driver");
        driver_rdv.drive(0, |_bufs, _count| Err(Error::other("模拟 submit 失败")))
    });

    for handle in waiters {
        let result = handle.join().expect("waiter 线程退出");
        assert!(result.is_err(), "submit 失败后等待者应得 Err");
    }
    let driver_err = driver
        .join()
        .expect("driver 线程退出")
        .err()
        .expect("drive 应返回 submit 的错");
    assert!(driver_err.detail().contains("模拟 submit 失败"));
    assert_eq!(rendezvous.completed(), 0);
}

/// abort 后 wait/drive 均拒绝，submit 不被调用。
#[test]
fn rendezvous_rejects_wait_and_drive_after_abort() {
    let rendezvous = CommRendezvous::new();
    rendezvous.abort(2);
    let wait_err = rendezvous
        .wait(0, 0, dummy_buf(0, 10), 10)
        .expect_err("abort 后 wait 应被拒绝");
    assert_eq!(wait_err.rank(), Some(0));
    let mut submitted = false;
    let drive_err = rendezvous
        .drive(0, |_bufs, _count| {
            submitted = true;
            Ok(())
        })
        .expect_err("abort 后 drive 应被拒绝");
    assert_eq!(drive_err.rank(), Some(0));
    assert!(!submitted, "abort 后 submit 不得被调用");
}

// ---------------------------------------------------------------------------
// TP4 缓冲分配/释放纪律
// ---------------------------------------------------------------------------

/// 参考序列满足 TP4 规则 纪律（释放 = 分配逆序、阶段间先释放再复用）。
#[test]
fn layer_buffer_schedule_satisfies_tp4_discipline() {
    check_buffer_schedule(layer_buffer_schedule()).expect("参考序列应通过校验");
}

/// 校验器抓住六类违规，且最小合法序列通过。
#[test]
fn buffer_schedule_checker_catches_violations() {
    let alloc = |phase: Phase, name: &'static str| BufferStep {
        phase,
        name,
        event: BufferEvent::Allocate,
    };
    let release = |phase: Phase, name: &'static str| BufferStep {
        phase,
        name,
        event: BufferEvent::Release,
    };

    // 1. 阶段乱序。
    let bad = vec![alloc(Phase::Sdpa, "a"), release(Phase::Qkv, "a")];
    assert!(check_buffer_schedule(&bad).is_err(), "阶段乱序应被拒绝");

    // 2. 先释放后分配。
    let bad = vec![release(Phase::Qkv, "a"), alloc(Phase::Qkv, "a")];
    assert!(check_buffer_schedule(&bad).is_err(), "先释放后分配应被拒绝");

    // 3. 重复释放。
    let bad = vec![
        alloc(Phase::Qkv, "a"),
        release(Phase::Qkv, "a"),
        release(Phase::Sdpa, "a"),
    ];
    assert!(check_buffer_schedule(&bad).is_err(), "重复释放应被拒绝");

    // 4. 同阶段释放不是分配逆序。
    let bad = vec![
        alloc(Phase::Ffn, "fc1"),
        alloc(Phase::Ffn, "swiglu"),
        release(Phase::Ffn, "fc1"),
        release(Phase::Ffn, "swiglu"),
    ];
    assert!(
        check_buffer_schedule(&bad).is_err(),
        "同阶段非 LIFO 释放应被拒绝"
    );

    // 5. 先分配新缓冲、后释放上一阶段缓冲（违反先释放再复用）。
    let bad = vec![
        alloc(Phase::Qkv, "hidden"),
        alloc(Phase::Qkv, "qkv"),
        alloc(Phase::Sdpa, "attn"),
        release(Phase::Sdpa, "qkv"),
        release(Phase::Sampling, "hidden"),
    ];
    assert!(check_buffer_schedule(&bad).is_err(), "先分配后释放应被拒绝");

    // 6. 分配未释放。
    let bad = vec![alloc(Phase::Qkv, "hidden")];
    assert!(check_buffer_schedule(&bad).is_err(), "未释放应被拒绝");

    // 最小合法序列通过。
    let good = vec![
        alloc(Phase::Qkv, "hidden"),
        alloc(Phase::Qkv, "qkv"),
        release(Phase::Sdpa, "qkv"),
        alloc(Phase::Sdpa, "attn"),
        release(Phase::OutProj, "attn"),
        release(Phase::Sampling, "hidden"),
    ];
    check_buffer_schedule(&good).expect("最小合法序列应通过");
}

// ---------------------------------------------------------------------------
// 双分支 Euler 记账
// ---------------------------------------------------------------------------

/// 闭式解核对：v = 0.25·x 时 x' = x·(1 + 0.25·(σ_next − σ))，两分支各自 σ。
#[test]
fn euler_dual_branch_matches_closed_form() {
    let x: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.375).collect();
    let vel: Vec<f32> = x.iter().map(|v| v * 0.25).collect();
    let mut video = x.clone();
    let mut audio = x.clone();
    euler_step_dual(&mut video, &mut audio, &vel, &vel, 1.0, 0.8, 1.0, 0.75).expect("长度相符");
    let video_factor = 1.0 + 0.25 * (0.8 - 1.0);
    let audio_factor = 1.0 + 0.25 * (0.75 - 1.0);
    for i in 0..16 {
        assert!(
            (video[i] - x[i] * video_factor).abs() < 1e-6,
            "video[{i}] = {}，期望 {}（系数 {}）",
            video[i],
            x[i] * video_factor,
            video_factor
        );
        assert!(
            (audio[i] - x[i] * audio_factor).abs() < 1e-6,
            "audio[{i}] = {}，期望 {}（系数 {}）",
            audio[i],
            x[i] * audio_factor,
            audio_factor
        );
    }
}

/// 多步：每步速度由两分支旧值同一次前向算出，更新顺序（先算后写）用 f64
/// 参考固定住，两分支互不覆盖。
#[test]
fn euler_dual_branch_uses_same_forward_velocities_per_step() {
    let mut video = vec![1.0f32, 2.0, -3.0, 4.0];
    let mut audio = vec![0.5f32, -1.5, 2.5, -0.5];
    let mut ref_video: Vec<f64> = video.iter().map(|v| *v as f64).collect();
    let mut ref_audio: Vec<f64> = audio.iter().map(|v| *v as f64).collect();
    let sigmas_v = [0.9f32, 0.5, 0.2, 0.0];
    let sigmas_a = [0.9f32, 0.7, 0.4, 0.0];
    for i in 0..3 {
        // 同一前向：速度来自本步两分支的旧值（未更新）。
        let vel_video: Vec<f32> = (0..4).map(|k| 0.1 * (video[k] + audio[k])).collect();
        let vel_audio: Vec<f32> = (0..4).map(|k| 0.2 * (video[k] + audio[k])).collect();
        euler_step_dual(
            &mut video,
            &mut audio,
            &vel_video,
            &vel_audio,
            sigmas_v[i],
            sigmas_v[i + 1],
            sigmas_a[i],
            sigmas_a[i + 1],
        )
        .expect("长度相符");
        // f64 参考：先用旧 latent 算新值，再写回。
        let rvel_v: Vec<f64> = (0..4)
            .map(|k| 0.1f64 * (ref_video[k] + ref_audio[k]))
            .collect();
        let rvel_a: Vec<f64> = (0..4)
            .map(|k| 0.2f64 * (ref_video[k] + ref_audio[k]))
            .collect();
        for k in 0..4 {
            ref_video[k] += (sigmas_v[i + 1] as f64 - sigmas_v[i] as f64) * rvel_v[k];
            ref_audio[k] += (sigmas_a[i + 1] as f64 - sigmas_a[i] as f64) * rvel_a[k];
        }
    }
    for k in 0..4 {
        assert!(
            (video[k] - ref_video[k] as f32).abs() < 1e-5,
            "video[{k}] = {}，参考 {}",
            video[k],
            ref_video[k]
        );
        assert!(
            (audio[k] - ref_audio[k] as f32).abs() < 1e-5,
            "audio[{k}] = {}，参考 {}",
            audio[k],
            ref_audio[k]
        );
    }
}

/// latent 与速度长度不符 → Err(Shape)。
#[test]
fn euler_dual_branch_rejects_length_mismatch() {
    let mut video = vec![1.0f32, 2.0, 3.0];
    let mut audio = vec![1.0f32, 2.0, 3.0];
    let short = vec![1.0f32, 2.0];
    let err = euler_step_dual(
        &mut video,
        &mut audio,
        &short,
        &[1.0, 2.0, 3.0],
        1.0,
        0.5,
        1.0,
        0.5,
    )
    .expect_err("视频速度长度不符应被拒绝");
    assert_eq!(err.kind(), Kind::Shape);
    let err = euler_step_dual(
        &mut video,
        &mut audio,
        &[1.0, 2.0, 3.0],
        &short,
        1.0,
        0.5,
        1.0,
        0.5,
    )
    .expect_err("音频速度长度不符应被拒绝");
    assert_eq!(err.kind(), Kind::Shape);
}

// ---------------------------------------------------------------------------
// 通信与运行时运行时计划
// ---------------------------------------------------------------------------

/// 事件池复用顺序：free 队首分配、队尾回收、循环复用（跨层/跨步/跨
/// 请求同纪律）。
#[test]
fn event_pool_plan_alloc_free_reuse_order() {
    let mut pool = EventPoolPlan::new(2).expect("size=2 合法");
    // 槽位 0..size 逆序入队 → 先 1 后 0。
    let a1 = pool.alloc().unwrap();
    let a2 = pool.alloc().unwrap();
    assert_eq!([a1, a2], [1, 0]);
    assert_eq!(pool.alloc_order, vec![1, 0]);
    assert_eq!(pool.free_len(), 0);
    // 回收后循环复用：下次分配到刚回收的槽。
    pool.free(a1).unwrap();
    assert_eq!(pool.free_len(), 1);
    let a3 = pool.alloc().unwrap();
    assert_eq!(a3, a1, "应复用最先回收的槽");
    assert_eq!(pool.alloc_order, vec![1, 0, 1]);
    pool.free(a2).unwrap();
    pool.free(a3).unwrap();
    assert_eq!(pool.free_len(), 2);
}

/// 事件池耗尽/双释放：耗尽报“已分配 N/池 N”；重复回收/越界 → Other。
#[test]
fn event_pool_plan_exhaustion_and_double_free() {
    let mut pool = EventPoolPlan::new(2).expect("合法");
    pool.alloc().unwrap();
    pool.alloc().unwrap();
    let err = pool.alloc().unwrap_err();
    assert_eq!(err.kind(), Kind::Other);
    assert!(
        err.detail().contains("已分配 2/池 2"),
        "实际: {}",
        err.detail()
    );
    pool.free(1).unwrap();
    let err = pool.free(1).unwrap_err();
    assert_eq!(err.kind(), Kind::Other);
    assert!(err.detail().contains("未分配"), "实际: {}", err.detail());
    assert_eq!(
        pool.free(7).unwrap_err().kind(),
        Kind::Other,
        "越界回收应拒绝"
    );
    let err = match EventPoolPlan::new(0) {
        Err(e) => e,
        Ok(_) => panic!("size=0 应被拒绝"),
    };
    assert_eq!(err.kind(), Kind::Spec);
}

/// 心跳超时计划：边界相等不算超时；None 不报告；时钟回拨不误报；
/// 长度 ≠ 4 / 构造非法 → Spec。
#[test]
fn heartbeat_plan_timeout_detection() {
    let plan = HeartbeatPlan::new(100, 200, 300).expect("合法（timeout > worker_interval）");
    // rank0: 差值恰为 timeout → 不超时；rank1: 无心跳 → 不报告；
    // rank2/3: 严格超过 → 报告（rank 升序）。
    let timed = plan
        .check_timeouts(1000, &[Some(700), None, Some(699), Some(650)])
        .unwrap();
    assert_eq!(timed, vec![2, 3]);
    // 时钟回拨（now < beat）：饱和减，不误报。
    assert_eq!(
        plan.check_timeouts(0, &[Some(1000); 4]).unwrap(),
        Vec::<usize>::new()
    );
    assert_eq!(
        plan.check_timeouts(1000, &[Some(0); 3]).unwrap_err().kind(),
        Kind::Spec
    );
    assert!(
        HeartbeatPlan::new(100, 200, 100).is_err(),
        "timeout 必须大于 worker_interval"
    );
    assert!(HeartbeatPlan::new(0, 200, 300).is_err(), "间隔必须为正");
}

/// 请求生命周期：非法转换报 Spec；fail/cancel 后 recover 才能重建；
/// 计数固定值。
#[test]
fn request_lifecycle_transitions_and_counts() {
    let mut lc = RequestLifecycle::new();
    assert_eq!(lc.state(), RequestState::Idle);
    assert_eq!(lc.fail().unwrap_err().kind(), Kind::Spec);
    assert_eq!(lc.cancel().unwrap_err().kind(), Kind::Spec);
    assert_eq!(lc.complete().unwrap_err().kind(), Kind::Spec);

    // Idle → Building → Active → Idle。
    lc.start_build().unwrap();
    assert_eq!(lc.state(), RequestState::Building);
    assert_eq!(
        lc.start_build().unwrap_err().kind(),
        Kind::Spec,
        "Building 上不能再次 start_build"
    );
    lc.finish_build().unwrap();
    assert_eq!(lc.state(), RequestState::Active);
    lc.complete().unwrap();
    assert_eq!(lc.state(), RequestState::Idle);
    assert_eq!(lc.completed(), 1);

    // Active → fail → Failed → recover → Idle。
    lc.start_build().unwrap();
    lc.finish_build().unwrap();
    lc.fail().unwrap();
    assert_eq!(lc.state(), RequestState::Failed);
    assert_eq!(lc.failed(), 1);
    assert_eq!(
        lc.start_build().unwrap_err().kind(),
        Kind::Spec,
        "Failed 须先 recover"
    );
    lc.recover().unwrap();
    assert_eq!(lc.state(), RequestState::Idle);

    // Active → cancel → Cancelled → recover → Idle。
    lc.start_build().unwrap();
    lc.finish_build().unwrap();
    lc.cancel().unwrap();
    assert_eq!(lc.state(), RequestState::Cancelled);
    assert_eq!(lc.cancelled(), 1);
    lc.recover().unwrap();
    assert_eq!(lc.state(), RequestState::Idle);
    // Idle 上 recover 为 no-op。
    lc.recover().unwrap();
}

/// 执行计划缓存：同桶命中不重算（builder 调用计数固定 1）；异桶分建；
/// 同形状两次 build 计划逐字段相等。
#[test]
fn plan_cache_hit_and_distinguish() {
    let b1 = ShapeBucket {
        tokens: 100,
        heads: 16,
        ffn: 448,
        grid: [4, 44, 80],
    };
    let b2 = ShapeBucket {
        tokens: 200,
        heads: 16,
        ffn: 448,
        grid: [4, 44, 80],
    };
    let mut cache = PlanCache::new();
    let builds = std::sync::atomic::AtomicUsize::new(0);
    let builder = |b: &ShapeBucket| {
        builds.fetch_add(1, Ordering::SeqCst);
        ExecPlan::build(b, 32)
    };
    // 命中应返回同一缓存条目（指针相同）；取出副本后再动 cache。
    let p1_addr = {
        let p1 = cache.get_or_build(&b1, builder).unwrap();
        std::ptr::addr_of!(*p1)
    };
    let p1_copy = {
        let p1 = cache.get_or_build(&b1, builder).unwrap();
        let again_addr = std::ptr::addr_of!(*p1);
        assert_eq!(p1_addr, again_addr, "同桶命中应返回缓存计划");
        p1.clone()
    };
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 1);
    assert_eq!(builds.load(Ordering::SeqCst), 1, "命中不得重算计划");

    let _p2_addr = {
        let p2 = cache.get_or_build(&b2, builder).unwrap();
        assert_ne!(p1_addr, std::ptr::addr_of!(*p2), "异桶应分建");
        std::ptr::addr_of!(*p2)
    };
    assert_eq!(cache.misses(), 2);
    assert_eq!(cache.len(), 2);
    assert!(!cache.is_empty());

    // 同形状两次 build 计划逐字段相等（确定性构造）。
    let fresh = ExecPlan::build(&b1, 32).unwrap();
    assert_eq!(fresh.chunk_rows, p1_copy.chunk_rows);
    assert_eq!(fresh.padded_tokens, p1_copy.padded_tokens);
    assert_eq!(fresh.cu_seqlens, p1_copy.cu_seqlens);
    assert_eq!(fresh.event_order, p1_copy.event_order);
    assert_eq!(fresh.scratch_slots, p1_copy.scratch_slots);
}

/// 执行计划固定值：chunk_rows = min(rpc, tokens)、pad 到块边界
/// cu_seqlens = [0, padded]、事件顺序 = 固定阶段序、26 槽序数表。
#[test]
fn exec_plan_build_pins() {
    let b = ShapeBucket {
        tokens: 100,
        heads: 16,
        ffn: 448,
        grid: [4, 44, 80],
    };
    let plan = ExecPlan::build(&b, 32).unwrap();
    assert_eq!(plan.chunk_rows, 32, "min(rows_per_chunk, tokens)");
    assert_eq!(plan.padded_tokens, 128, "100 行 pad 到 32 的倍数");
    assert_eq!(plan.cu_seqlens, vec![0, 128]);
    assert_eq!(plan.event_order, step_event_order().to_vec());
    assert_eq!(
        plan.scratch_slots,
        (0..26).collect::<Vec<usize>>(),
        "26 槽序数表（形状无关）"
    );
    // rows_per_chunk 大于 tokens：chunk_rows = tokens，无填充。
    let plan2 = ExecPlan::build(&b, 512).unwrap();
    assert_eq!(plan2.chunk_rows, 100);
    assert_eq!(plan2.padded_tokens, 100);
    assert_eq!(plan2.cu_seqlens, vec![0, 100]);

    assert_eq!(ExecPlan::build(&b, 0).unwrap_err().kind(), Kind::Spec);
    assert_eq!(
        ExecPlan::build(&ShapeBucket { tokens: 0, ..b }, 32)
            .unwrap_err()
            .kind(),
        Kind::Spec
    );
}

/// 填充行策略：填充行 softmax 权重 = 0（排除出 softmax）、时间坐标
/// 冻结到最后有效行；有效行权重 1、时间行自身。
#[test]
fn padding_plan_excludes_pad_rows() {
    let p = PaddingPlan::new(10, 4).unwrap();
    assert_eq!(p.valid_rows(), 10);
    assert_eq!(p.padded_tokens(), 12);
    assert_eq!(p.pad_rows(), 2);
    assert!(!p.is_pad_row(9));
    assert!(p.is_pad_row(10));
    assert!(p.is_pad_row(11));
    assert!(!p.is_pad_row(12), "越界行不属于填充段");

    assert_eq!(p.softmax_weight(0), 1.0);
    assert_eq!(p.softmax_weight(9), 1.0);
    assert_eq!(p.softmax_weight(10), 0.0, "填充行不得进入 softmax");
    assert_eq!(p.softmax_weight(11), 0.0);
    assert_eq!(p.softmax_weight(12), 0.0, "越界按填充处理（不外推）");

    assert_eq!(p.time_row(5), 5);
    assert_eq!(p.time_row(9), 9);
    assert_eq!(p.time_row(10), 9, "填充行时间坐标冻结");
    assert_eq!(p.time_row(11), 9);
    assert_eq!(p.time_row(100), 9);

    assert_eq!(PaddingPlan::new(0, 4).unwrap_err().kind(), Kind::Spec);
    assert_eq!(PaddingPlan::new(10, 0).unwrap_err().kind(), Kind::Spec);
}

/// 每步传输字节固定值：HostPack D2H/H2D = 2E
/// pack H2D + 更新后 latent H2D）；GpuResident = 0（latent 常驻设备
/// patch-packed 序直接作 patch GEMM 输入，vel 不读回，Euler 由设备内核
/// `h3rt_euler_update_fp16` 完成）。
#[test]
fn gpu_resident_plan_transfer_bytes() {
    // E = (1000 + 500) × 2 B = 3000 B。
    let host = GpuResidentPlan::new(LatentMode::HostPack, 1000, 500).unwrap();
    assert_eq!(
        host.step_d2h_bytes(),
        6000,
        "HostPack 每步 D2H = 2E（latent+vel）"
    );
    assert_eq!(
        host.step_h2d_bytes(),
        6000,
        "HostPack 每步 H2D = 2E（pack+latent）"
    );
    assert_eq!(host.total_d2h_bytes(5), 30000);

    let gpu = GpuResidentPlan::new(LatentMode::GpuResident, 1000, 500).unwrap();
    assert_eq!(gpu.step_d2h_bytes(), 0, "GpuResident latent/vel 均不读回");
    assert_eq!(
        gpu.step_h2d_bytes(),
        0,
        "GpuResident 无主机 pack/latent 写回（Euler 在设备）"
    );
    assert_eq!(gpu.total_h2d_bytes(5), 0);
    assert_eq!(gpu.total_d2h_bytes(5), 0);
    assert_eq!(gpu.mode(), LatentMode::GpuResident);
}

/// 引擎选项校验：默认 = 基线；事件池 < 2 → Spec；Nccl 属显式
/// 请求（options 即显式）通过选择校验。
#[test]
fn engine_options_validate() {
    let opts = EngineOptions::default();
    assert!(opts.validate().is_ok());
    assert_eq!(opts.reduction, ReductionMode::WholeSegment, "默认整段");
    assert_eq!(opts.latent, LatentMode::HostPack);
    assert_eq!(opts.comm_backend, CommBackend::LocalP2p);
    assert_eq!(opts.event_pool_size, 2);

    let mut small = EngineOptions::default();
    small.event_pool_size = 1;
    let err = small.validate().unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert!(err.detail().contains("最小 2"), "实际: {}", err.detail());

    let mut nccl = EngineOptions::default();
    nccl.comm_backend = CommBackend::Nccl;
    assert!(nccl.validate().is_ok(), "options 中的 Nccl 即显式请求");
}

/// 候选开关校验：仅 WholeSegment 基线可组合，且两者互斥
///默认双关。
#[test]
fn engine_options_graphs_and_ring_kv_exclusive() {
    let opts = EngineOptions::default();
    assert!(!opts.graphs && !opts.ring_kv, "默认双关");
    assert!(opts.validate().is_ok());

    // WholeSegment 基线：单开各自合法。
    let mut graphs = EngineOptions::default();
    graphs.graphs = true;
    assert!(graphs.validate().is_ok());
    let mut ring = EngineOptions::default();
    ring.ring_kv = true;
    assert!(ring.validate().is_ok());

    // 双开互斥。
    let mut both = EngineOptions::default();
    both.graphs = true;
    both.ring_kv = true;
    let err = both.validate().unwrap_err();
    assert_eq!(err.kind(), Kind::Spec, "graphs+ring_kv 双开必须拒绝");

    // 与实验归约互斥（Chunked/RsAg/SeqParallel 均不得组合）。
    for reduction in [
        ReductionMode::Chunked(
            v100h3rt::dit::tp4::PipelinePlan::new(64).expect("PipelinePlan 合法"),
        ),
        ReductionMode::RsAg,
        ReductionMode::SeqParallel,
    ] {
        let mut g = EngineOptions::default();
        g.graphs = true;
        g.reduction = reduction;
        assert_eq!(
            g.validate().unwrap_err().kind(),
            Kind::Spec,
            "graphs 与 {reduction:?} 必须互斥"
        );
        let mut r = EngineOptions::default();
        r.ring_kv = true;
        r.reduction = reduction;
        assert_eq!(
            r.validate().unwrap_err().kind(),
            Kind::Spec,
            "ring_kv 与 {reduction:?} 必须互斥"
        );
    }

    // 候选开关与 GpuResident 可组合（互斥只针对归约模式）。
    let mut gpu = EngineOptions::default();
    gpu.ring_kv = true;
    gpu.latent = LatentMode::GpuResident;
    assert!(gpu.validate().is_ok());
}
