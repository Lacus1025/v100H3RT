//! 四卡通信计划主机侧测试（默认构建，无 GPU，不依赖 tests/common）。
//!
//! 覆盖：
//! - 锁步协议回归（`CommRendezvous` 真实线程：100 次 SUM id 单调、唯一
//!   提交者、重复 drive 报 Spec、abort 后所有等待者被唤醒不卡死、
//!   arrive/wait_completed 分段握手）；
//! - 原地 SUM 分段计划固定值；
//! - 后端选择入口、能力报告与 Nccl 不可用文案；
//! - 行分片流水 chunk 计划（覆盖不重叠）+ chunked_id 单调性；
//! - RsAgPlan 每层 ops / 通信量固定值 + ring ReduceScatter 主机模拟；
//! - SeqParallelPlan 集合通信点与峰值字节公式固定值；
//! - 环形 K/V 重排双射、通信量固定值、在线归并 vs 稠密 f64 参考；
//! - 形状键稳定性、重建触发原因与代次。
//!
//! GPU 实跑（`Group::sum_sessions` 四线程锁步、NCCL dlopen、graph 捕获/重放）
//! 待在目标机验证。

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use v100h3rt::dit::tp4::{ChunkEvent, PipelinePlan, ReductionPlan, chunk_event_order};
use v100h3rt::engine::CommRendezvous;
use v100h3rt::error::Kind;
use v100h3rt::runtime::comm::{CollectiveKind, LayerInputNeed};
use v100h3rt::runtime::comm::{
    CommBackend, P2P_DESIGN_MESSAGE_BYTES, P2P_INTERNAL_CHUNK_BYTES, RingKvPlan, RingPartial,
    RsAgPlan, SeqParallelPlan, check_message_capacity, ring_online_merge, ring_rs_schedule,
};
use v100h3rt::runtime::graph::{Generation, GraphPlan, GraphShape, RebuildReason};
use v100h3rt::runtime::memory::DeviceSlice;

/// 哑缓冲（不在真实设备上，仅主机锁步测试用；不同 rank 指针不同，便于
/// 断言 bufs 的 rank 序）。
fn dummy_buf(rank: usize, count: usize) -> DeviceSlice {
    DeviceSlice::from_raw(
        (0x1000usize + rank * 0x1000) as *const std::ffi::c_void,
        count * 2,
        std::ptr::null_mut(),
    )
}

/// 确定性伪随机数 (-1, 0]（测试专用，无外部 crate）。
fn unit_f64(a: usize, b: usize, c: usize) -> f64 {
    let x = (a
        .wrapping_mul(7919)
        .wrapping_add(b.wrapping_mul(104729))
        .wrapping_add(c.wrapping_mul(1299709)))
        % 2000
        + 1;
    x as f64 / 2000.0 - 1.0
}

/// 带超时的 join（超时返回 None，死锁断言用；不依赖 unstable API）。
fn join_with_timeout<T: Send + 'static>(
    h: thread::JoinHandle<T>,
    timeout: Duration,
) -> Option<Result<T, Box<dyn std::any::Any + Send>>> {
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(h.join());
    });
    rx.recv_timeout(timeout).ok()
}

// ---------------------------------------------------------------------------
// 锁步协议回归（CommRendezvous，真实线程）
// ---------------------------------------------------------------------------

/// 锁步回归：100 次原地 SUM（4 rank 工作线程 + driver 线程）。reduction
/// id 严格单调（wait 侧逐个核对期望值）、唯一提交者（submit 恰好 100
/// 次、bufs 按 rank 序）、completed()==100、所有等待者 Ok。
#[test]
fn lockstep_100_sum_monotonic_single_submitter() {
    const N: u64 = 100;
    const COUNT: usize = 1024;
    let rendezvous = Arc::new(CommRendezvous::new());
    let submits = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::new();
    for rank in 0..4 {
        let rv = Arc::clone(&rendezvous);
        handles.push(thread::spawn(move || {
            for id in 0..N {
                rv.wait(rank, id, dummy_buf(rank, COUNT), COUNT)
                    .map_err(|e| format!("rank {rank} id {id}: {}", e.detail()))?;
            }
            Ok::<_, String>(())
        }));
    }
    let rv = Arc::clone(&rendezvous);
    let driver_submits = Arc::clone(&submits);
    let driver = thread::spawn(move || {
        for id in 0..N {
            rv.drive(id, |bufs, count| {
                assert_eq!(count, COUNT);
                assert_eq!(bufs.len(), 4);
                for w in bufs.windows(2) {
                    assert!(
                        w[0].as_ptr() < w[1].as_ptr(),
                        "bufs 未按 rank 序（id {id}）"
                    );
                }
                driver_submits.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
            .map_err(|e| format!("drive id {id}: {}", e.detail()))?;
        }
        Ok::<_, String>(())
    });

    let driver_res = driver.join().expect("driver 线程 panic");
    assert!(driver_res.is_ok(), "driver 出错: {driver_res:?}");
    for (rank, h) in handles.into_iter().enumerate() {
        let res = h.join().expect("worker panic");
        assert!(res.is_ok(), "rank {rank} 出错: {res:?}");
    }
    assert_eq!(rendezvous.completed(), N);
    assert_eq!(
        submits.load(Ordering::SeqCst),
        N as usize,
        "每个 id 恰好提交一次（唯一提交者）"
    );
}

/// 唯一提交者：同一 reduction 上第二个 drive 必须被拒（Spec“重复
/// drive”）；首个提交者成功后四等待者全部放行。
#[test]
fn lockstep_second_driver_rejected() {
    const COUNT: usize = 64;
    let rv = Arc::new(CommRendezvous::new());
    let mut handles = Vec::new();
    for rank in 0..4 {
        let rv = Arc::clone(&rv);
        handles.push(thread::spawn(move || {
            rv.wait(rank, 0, dummy_buf(rank, COUNT), COUNT)
        }));
    }
    // driver A：submit 阻塞至释放（保证“重复 drive”窗口确定存在）。
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
    let rv_a = Arc::clone(&rv);
    let driver_a = thread::spawn(move || {
        rv_a.drive(0, |_bufs, _count| {
            entered_tx.send(()).ok();
            release_rx.recv().expect("主线程应释放");
            Ok(())
        })
    });
    // A 进入 submit 后，B 对同一 id 的 drive 必须被拒。
    entered_rx.recv().expect("A 应进入 submit");
    let rv_b = Arc::clone(&rv);
    let driver_b = thread::spawn(move || rv_b.drive(0, |_bufs, _count| Ok(())));
    let err_b = driver_b
        .join()
        .expect("B panic")
        .expect_err("非 driver 的重复 drive 应被拒");
    assert_eq!(err_b.kind(), Kind::Spec);
    assert!(
        err_b.detail().contains("重复 drive"),
        "实际: {}",
        err_b.detail()
    );
    // 释放 A → 唯一提交者完成，四等待者全部 Ok。
    release_tx.send(()).ok();
    assert!(driver_a.join().unwrap().is_ok());
    for h in handles {
        assert!(h.join().unwrap().is_ok(), "A 提交成功后等待者应放行");
    }
    assert_eq!(rv.completed(), 1);
}

/// abort 后所有等待者被唤醒（带自身 rank 上下文）、不卡死；其后
/// wait/drive 均拒绝；completed()==0。
#[test]
fn lockstep_abort_wakes_all_waiters_no_deadlock() {
    const COUNT: usize = 64;
    let rv = Arc::new(CommRendezvous::new());
    let mut handles = Vec::new();
    for rank in 0..4 {
        let rv = Arc::clone(&rv);
        handles.push(thread::spawn(move || {
            rv.wait(rank, 0, dummy_buf(rank, COUNT), COUNT)
        }));
    }
    // 给等待者登记到齐的时间（覆盖“已登记后被 notify 唤醒”路径），再
    // abort（失败 rank 2）。
    thread::sleep(Duration::from_millis(200));
    rv.abort(2);
    for (rank, h) in handles.into_iter().enumerate() {
        let joined = join_with_timeout(h, Duration::from_secs(2));
        assert!(joined.is_some(), "rank {rank} 等待者卡死（abort 未唤醒）");
        let inner = joined
            .unwrap()
            .unwrap_or_else(|_| panic!("rank {rank} wait 线程 panic"));
        let err = inner.expect_err("abort 后 wait 应报错");
        assert!(err.detail().contains("已中止"), "实际: {}", err.detail());
        assert_eq!(err.rank(), Some(rank), "rank 上下文应为等待者自身 rank");
    }
    // 其后一切 wait/drive 均拒绝。
    assert!(rv.wait(0, 0, dummy_buf(0, COUNT), COUNT).is_err());
    assert!(rv.drive(0, |_b, _c| Ok(())).is_err());
    assert_eq!(rv.completed(), 0);
}

/// 分段握手（主机镜像）：每 chunk arrive + wait_completed，driver
/// 按 id 顺序 drive，100 chunk 全部完成。
#[test]
fn lockstep_arrive_wait_completed_100_chunks() {
    const N: u64 = 100;
    const COUNT: usize = 256;
    let rv = Arc::new(CommRendezvous::new());
    let mut handles = Vec::new();
    for rank in 0..4 {
        let rv = Arc::clone(&rv);
        handles.push(thread::spawn(move || {
            for id in 0..N {
                rv.arrive(rank, id, dummy_buf(rank, COUNT), COUNT)
                    .map_err(|e| format!("arrive rank {rank} id {id}: {}", e.detail()))?;
                rv.wait_completed(rank, id)
                    .map_err(|e| format!("wait_completed rank {rank} id {id}: {}", e.detail()))?;
            }
            Ok::<_, String>(())
        }));
    }
    for id in 0..N {
        rv.drive(id, |_bufs, count| {
            assert_eq!(count, COUNT);
            Ok(())
        })
        .expect("driver drive");
    }
    for (rank, h) in handles.into_iter().enumerate() {
        assert!(h.join().unwrap().is_ok(), "rank {rank} 应完成");
    }
    assert_eq!(rv.completed(), N);
}

// ---------------------------------------------------------------------------
// 原地 SUM 容量与分段计划（单次直传，调用侧无分段需求）
// ---------------------------------------------------------------------------

/// 固定值：T=32768、H=5376 的 FP16 消息 = 352321536 字节；内部 16 MiB
/// 分段恰好 21 段（报告字段）；16 MiB → 1 段、17 MiB → 2 段；在设计
/// 包络（400 MiB）内。
#[test]
fn c01_message_capacity_pins() {
    let elems = 32768 * 5376;
    let bytes = elems * 2;
    let plan = check_message_capacity(elems, 2).expect("FP16 容量断言应通过");
    assert!(
        plan.single_call,
        "P2P all_reduce 为单次直传（无调用侧分段）"
    );
    assert_eq!(plan.total_bytes, bytes);
    let internal = bytes.div_ceil(P2P_INTERNAL_CHUNK_BYTES);
    assert_eq!(plan.internal_chunks, internal);
    assert_eq!(internal, 21, "352321536 字节 = 21 × 16 MiB");
    assert!(plan.within_design_envelope());
    assert!(bytes <= P2P_DESIGN_MESSAGE_BYTES);

    let one = P2P_INTERNAL_CHUNK_BYTES;
    let p1 = check_message_capacity(one / 2, 2).unwrap();
    assert_eq!(p1.internal_chunks, 1);
    let p2 = check_message_capacity((one + 2) / 2, 2).unwrap();
    assert_eq!(p2.internal_chunks, 2);
}

/// 错误条件：元素数为 0 / 每元素字节非 2/4 → Shape。
#[test]
fn c01_message_capacity_rejects() {
    let e1 = check_message_capacity(0, 2).unwrap_err();
    assert_eq!(e1.kind(), Kind::Shape);
    let e2 = check_message_capacity(10, 3).unwrap_err();
    assert_eq!(e2.kind(), Kind::Shape);
    assert!(e2.detail().contains("FP16/FP32"), "实际: {}", e2.detail());
}

// ---------------------------------------------------------------------------
// SUM 后端选择入口与能力报告
// ---------------------------------------------------------------------------

/// 默认 LocalP2p；Nccl 必须显式；LocalP2p
/// 显式/默认均可选。
#[test]
fn c02_backend_selection_entry() {
    assert_eq!(CommBackend::default(), CommBackend::LocalP2p);
    assert!(CommBackend::LocalP2p.select(false).is_ok());
    assert!(CommBackend::LocalP2p.select(true).is_ok());
    assert!(CommBackend::Nccl.select(true).is_ok());
    let err = CommBackend::Nccl.select(false).unwrap_err();
    assert_eq!(err.kind(), Kind::Spec);
    assert!(err.detail().contains("显式"), "实际: {}", err.detail());
    assert!(
        err.detail().contains("待在目标机验证"),
        "实际: {}",
        err.detail()
    );
}

/// 能力报告字段固定值：LocalP2p = 默认（无禁用原因）；Nccl = 非默认
#[test]
fn c02_backend_capability_report() {
    let local = CommBackend::LocalP2p.capability();
    assert!(local.compiled);
    assert!(local.default);
    assert_eq!(local.disabled_reason, None);
    assert!(
        local.dependency.contains("native/onecat_comm"),
        "自包含 comm 实现应在项目内 native/onecat_comm，实际: {}",
        local.dependency
    );

    let nccl = CommBackend::Nccl.capability();
    assert!(nccl.compiled, "sm70 下两后端同时编译");
    assert!(!nccl.default, "默认只开 LocalP2p");
    assert!(
        nccl.dependency.contains("libnccl.so.2"),
        "实际: {}",
        nccl.dependency
    );
    assert!(
        nccl.dependency.contains("dlopen"),
        "实际: {}",
        nccl.dependency
    );
    assert!(
        nccl.disabled_reason.unwrap().contains("待在目标机验证"),
        "实际: {:?}",
        nccl.disabled_reason
    );
}

/// 不可用文案固定值（主机侧提示；运行时失败仍报库状态码）。
#[test]
fn c02_backend_unavailable_hint() {
    let h = CommBackend::Nccl.unavailable_hint();
    assert!(h.contains("libnccl.so.2"), "实际: {h}");
    assert!(h.contains("dlopen"), "实际: {h}");
    let h = CommBackend::LocalP2p.unavailable_hint();
    assert!(h.contains("NVLink"), "实际: {h}");
}

// ---------------------------------------------------------------------------
// 行分片流水 chunk 计划与分段 reduction id
// ---------------------------------------------------------------------------

/// chunk 划分固定值：不重叠、不遗漏、尾块可短；事件顺序固定值
///（GEMM → 计算/通信 fence → SUM → 通信/计算 fence）。
#[test]
fn c03_pipeline_chunks_cover_no_overlap() {
    let plan = PipelinePlan::new(4).expect("rows_per_chunk=4 合法");
    assert_eq!(plan.chunks(10), vec![0..4, 4..8, 8..10]);
    assert_eq!(plan.chunks(8), vec![0..4, 4..8]);
    assert_eq!(plan.chunks(3), vec![0..3]);
    assert!(plan.chunks(0).is_empty());
    assert_eq!(plan.chunk_count(10), 3);
    assert_eq!(plan.chunk_count(8), 2);
    assert_eq!(plan.chunk_count(0), 0);
    assert_eq!(plan.per_layer(10), 6, "每层 2 支路 × 3 块");

    // 覆盖/不重叠的一般性检查。
    for tokens in [1usize, 4, 5, 9, 10, 32, 32768] {
        let chunks = plan.chunks(tokens);
        assert_eq!(chunks.first().map(|c| c.start), Some(0), "tokens={tokens}");
        assert_eq!(
            chunks.last().map(|c| c.end),
            Some(tokens),
            "tokens={tokens}"
        );
        for w in chunks.windows(2) {
            assert_eq!(w[0].end, w[1].start, "段重叠或遗漏（tokens={tokens}）");
        }
    }

    assert_eq!(
        chunk_event_order(),
        &[
            ChunkEvent::LocalGemm,
            ChunkEvent::FenceComputeToComm,
            ChunkEvent::Sum,
            ChunkEvent::FenceCommToCompute
        ]
    );
    assert_eq!(plan.overlap(), PipelinePlan::OVERLAP);
    assert!(PipelinePlan::new(0).is_err(), "rows_per_chunk=0 应拒绝");
}

/// chunked_id 单调性：refiner 段占 0..2；step 0 自 2 起；三步全 id 严格
/// 递增；层/支路/块越界 → Spec。
#[test]
fn c03_chunked_id_monotonic_across_steps() {
    let plan = ReductionPlan::new(2, 1);
    assert_eq!(plan.refiner(), 2);
    const C: usize = 3;
    assert_eq!(plan.chunked_per_step(C), 12, "2 层 × 2 支路 × 3 块");

    let mut prev: Option<u64> = None;
    for step in 0..3 {
        for layer in 0..2 {
            for branch in 0..2u64 {
                for chunk in 0..C {
                    let id = plan.chunked_id(step, layer, branch, chunk, C).unwrap();
                    if step == 0 && layer == 0 && branch == 0 && chunk == 0 {
                        assert_eq!(id, 2, "step 0 应自 refiner()=2 起");
                    }
                    if let Some(p) = prev {
                        assert!(id > p, "id 乱序: {p} → {id}");
                    }
                    prev = Some(id);
                }
            }
        }
    }
    assert_eq!(prev, Some(2 + 3 * 12 - 1), "末 id = refiner + 3×12 - 1");

    assert_eq!(
        plan.chunked_id(0, 2, 0, 0, C).unwrap_err().kind(),
        Kind::Spec
    );
    assert_eq!(
        plan.chunked_id(0, 0, 2, 0, C).unwrap_err().kind(),
        Kind::Spec
    );
    assert_eq!(
        plan.chunked_id(0, 0, 0, C, C).unwrap_err().kind(),
        Kind::Spec
    );
}

// ---------------------------------------------------------------------------
// ReduceScatter + AllGather 试验计划
// ---------------------------------------------------------------------------

/// 固定值：单消息 = 整段 all-reduce 的一半（T·H/4 元素 FP16）；每层
/// RS→AG→RS→AG 各 1 次；QKV 投影前需完整行、投影后可行段。
#[test]
fn c04_rsag_plan_pins() {
    let plan = RsAgPlan::new(32768, 5376).expect("T=32768 可被 4 整除");
    let total_fp16 = 32768 * 5376 * 2;
    assert_eq!(plan.full_work_bytes(), total_fp16);
    assert_eq!(plan.message_elements(), 32768 * 5376 / 4);
    assert_eq!(plan.message_bytes(), total_fp16 / 4, "单消息比整段小一半");
    assert_eq!(
        plan.local_work_bytes(),
        total_fp16 / 4,
        "本地残差只需行段缓冲"
    );

    let ops = plan.per_layer_ops();
    let kinds: Vec<CollectiveKind> = ops.iter().map(|o| o.kind).collect();
    assert_eq!(
        kinds,
        vec![
            CollectiveKind::ReduceScatter,
            CollectiveKind::AllGather,
            CollectiveKind::ReduceScatter,
            CollectiveKind::AllGather
        ]
    );
    for op in &ops {
        assert_eq!(op.message_bytes, total_fp16 / 4);
    }

    assert_eq!(plan.need_before_qkv(), LayerInputNeed::Full);
    assert_eq!(plan.need_after_projection(), LayerInputNeed::RowShard);

    assert_eq!(plan.row_segment(0).unwrap(), 0..8192);
    assert_eq!(plan.row_segment(3).unwrap(), 24576..32768);
    assert_eq!(plan.row_segment(4).unwrap_err().kind(), Kind::Spec);
    assert!(RsAgPlan::new(32767, 5376).is_err(), "T%4≠0 应拒绝");
}

/// ring ReduceScatter 调度固定值 + 主机模拟：每 rank 持完整 [T,H] 列段
/// 部分和，3 轮后 rank r 的本地段 r = Σ_s P_s[seg r]（f64 精确）。
/// 发送段/接收对端随轮次轮换（恒发 (r+1) 段会重复计数——本模拟固定值）。
#[test]
fn c04_ring_rs_schedule_and_host_simulation() {
    for rank in 0..4 {
        let steps = ring_rs_schedule(rank, 4).unwrap();
        assert_eq!(steps.len(), 3);
        for (round, st) in steps.iter().enumerate() {
            assert_eq!(st.round, round);
            assert_eq!(st.send_seg, (rank + round + 1) % 4);
            assert_eq!(st.send_peer, (rank + round + 1) % 4);
            assert_eq!(st.recv_from, (rank + 3 - round) % 4);
            assert_eq!(st.add_seg, rank);
        }
    }
    assert!(ring_rs_schedule(0, 3).is_err(), "world≠4 应拒绝");
    assert!(ring_rs_schedule(4, 4).is_err(), "rank 越界应拒绝");

    const T: usize = 16;
    const H: usize = 8;
    const SEG: usize = T / 4;
    let p: Vec<Vec<Vec<f64>>> = (0..4)
        .map(|r| {
            (0..T)
                .map(|i| (0..H).map(|j| unit_f64(r, i, j)).collect())
                .collect()
        })
        .collect();
    // 本地段初值 = 自己的行段。
    let mut local: Vec<Vec<Vec<Vec<f64>>>> = (0..4)
        .map(|r| {
            (0..4)
                .map(|seg| p[r][seg * SEG..(seg + 1) * SEG].to_vec())
                .collect()
        })
        .collect();
    let schedules: Vec<Vec<_>> = (0..4).map(|r| ring_rs_schedule(r, 4).unwrap()).collect();
    for round in 0..3 {
        let start = local.clone();
        for r in 0..4 {
            let st = &schedules[r][round];
            // recv_from 发送的段 = 它的 send_seg = (recv_from+1)%4 = r。
            let src = &start[st.recv_from][st.add_seg];
            for i in 0..SEG {
                for j in 0..H {
                    local[r][st.add_seg][i][j] += src[i][j];
                }
            }
        }
    }
    for r in 0..4 {
        for i in 0..SEG {
            for j in 0..H {
                let sum: f64 = (0..4).map(|s| p[s][r * SEG + i][j]).sum();
                let got = local[r][r][i][j];
                assert!(
                    (got - sum).abs() <= 1e-12 * sum.abs().max(1.0),
                    "r={r} row={} col={j}: {got} vs {sum}",
                    r * SEG + i
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 序列并行试验计划
// ---------------------------------------------------------------------------

/// 固定值：峰值公式（分片 = 全序列 1/4）；每层 4 个集合通信点
///（AG@before_qkv、RS@after_attn_out_proj、AG@before_ffn、
/// RS@after_ffn_out_proj，各 T·H/4 FP16 字节）。修正后的协议：attn RS 后
/// 仅本卡行段有效，FFN 输入须先 AG 重建全序列（与 tp4 执行一致）。
#[test]
fn c05_seq_parallel_plan_pins() {
    let plan = SeqParallelPlan::new(32768, 5376).expect("T=32768 可被 4 整除");
    let total = 32768 * 5376 * 2;
    assert_eq!(plan.peak_full_bytes(), total);
    assert_eq!(plan.peak_shard_bytes(), total / 4);
    assert_eq!(plan.peak_shard_bytes() * 4, plan.peak_full_bytes());

    let points = plan.per_layer_points();
    assert_eq!(points.len(), 4);
    assert_eq!(
        points
            .iter()
            .map(|p| (p.kind, p.position))
            .collect::<Vec<_>>(),
        vec![
            (CollectiveKind::AllGather, "before_qkv"),
            (CollectiveKind::ReduceScatter, "after_attn_out_proj"),
            (CollectiveKind::AllGather, "before_ffn"),
            (CollectiveKind::ReduceScatter, "after_ffn_out_proj"),
        ]
    );
    for p in &points {
        assert_eq!(p.message_bytes, total / 4);
    }
    assert_eq!(plan.per_layer_comm_bytes(), total / 4 * 4);

    assert_eq!(plan.row_shard(0).unwrap(), 0..8192);
    assert_eq!(plan.row_shard(3).unwrap(), 24576..32768);
    assert_eq!(plan.row_shard(4).unwrap_err().kind(), Kind::Spec);
    assert!(SeqParallelPlan::new(32770, 5376).is_err(), "T%4≠0 应拒绝");
}

// ---------------------------------------------------------------------------
// 环形 K/V 交换与精确在线归并
// ---------------------------------------------------------------------------

/// 重排映射双射：全局头 h ↔ (rank, local) 往返一致、无碰撞。
#[test]
fn c06_ring_kv_permutation_bijection() {
    let plan = RingKvPlan::new(1024, 56, 128).expect("56 头可被 4 整除");
    assert_eq!(plan.heads_per_rank(), 14);
    let mut seen = std::collections::HashSet::new();
    for h in 0..56 {
        let owner = plan.head_owner(h).unwrap();
        let local = plan.local_head(h).unwrap();
        assert_eq!(owner, h / 14, "头 {h} 属主固定值");
        assert_eq!(local, h % 14, "头 {h} 局部号固定值");
        assert_eq!(
            plan.global_head_of(owner, local).unwrap(),
            h,
            "往返映射头 {h} 不一致"
        );
        assert!(seen.insert((owner, local)), "(rank,local) 碰撞于头 {h}");
    }
    assert_eq!(seen.len(), 56);
    assert_eq!(plan.head_owner(56).unwrap_err().kind(), Kind::Spec);
    assert_eq!(plan.global_head_of(4, 0).unwrap_err().kind(), Kind::Spec);
    assert_eq!(plan.global_head_of(0, 14).unwrap_err().kind(), Kind::Spec);
    assert!(RingKvPlan::new(1024, 50, 128).is_err(), "H%4≠0 应拒绝");
}

/// 通信量固定值：单跳 = T·H/4 的 (m f32 + l f32 + o f16)；每卡 3 跳
///（收发 3 次 × 1/4 头部分）。
#[test]
fn c06_ring_kv_comm_bytes() {
    let plan = RingKvPlan::new(1024, 56, 128).unwrap();
    let thr = 1024 * 14;
    let hop = thr * 4 + thr * 4 + thr * 128 * 2;
    assert_eq!(plan.hop_message_bytes(), hop);
    assert_eq!(plan.comm_bytes_per_rank(), 3 * hop);
}

/// 归并公式验证：4 卡各持同一组头 1/4 序列段（flash 式分段 softmax），
/// 在线归并 vs 稠密 f64 全序列注意力，rel-L2 应为 1e-6 量级。
#[test]
fn c06_ring_online_merge_matches_dense_f64() {
    const T: usize = 48; // 查询 token 数
    const H: usize = 4; // 头数（每卡 1 头）
    const D: usize = 16; // 头维
    const SEGS: usize = 4;
    const SEG: usize = T / SEGS;
    const HPR: usize = H / SEGS;

    // 数据按**局部头**（h % HPR）索引：归并的局部行 (t, local) 只承载一个
    // 头计算，同局部行的各全局头共享该计算（归并输出对它们相同）。
    let q: Vec<f64> = (0..T * HPR * D).map(|i| unit_f64(i, 11, 23)).collect();
    let k: Vec<Vec<f64>> = (0..SEGS)
        .map(|s| (0..SEG * HPR * D).map(|i| unit_f64(i, s, 37)).collect())
        .collect();
    let v: Vec<Vec<f64>> = (0..SEGS)
        .map(|s| {
            (0..SEG * HPR * D)
                .map(|i| unit_f64(i, s + 10, 41))
                .collect()
        })
        .collect();
    let scale = 1.0f64 / (D as f64).sqrt();

    let dot = |a: &Vec<f64>, ai: usize, b: &Vec<f64>, bi: usize| -> f64 {
        (0..D).map(|d| a[ai + d] * b[bi + d]).sum()
    };

    // 每卡 j：对段 j 的 K/V 计算本组头的局部 (m, l, o)（f64 → f32）。
    let n = T * HPR;
    let no = n * D;
    let mut partials: Vec<RingPartial> = (0..SEGS)
        .map(|_| RingPartial {
            m: vec![0.0; n],
            l: vec![0.0; n],
            o: vec![0.0; no],
        })
        .collect();
    for j in 0..SEGS {
        for local in 0..HPR {
            for t in 0..T {
                let s: Vec<f64> = (0..SEG)
                    .map(|i| dot(&q, (t * HPR + local) * D, &k[j], (i * HPR + local) * D) * scale)
                    .collect();
                let mj = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let lj: f64 = s.iter().map(|&x| (x - mj).exp()).sum();
                let row = t * HPR + local;
                partials[j].m[row] = mj as f32;
                partials[j].l[row] = lj as f32;
                for d in 0..D {
                    let od: f64 = s
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| (x - mj).exp() * v[j][(i * HPR + local) * D + d])
                        .sum();
                    partials[j].o[row * D + d] = od as f32;
                }
            }
        }
    }

    // 稠密 f64 参考：全序列（段按序拼接）softmax 注意力。
    let mut ref_out: Vec<f64> = vec![0.0; T * H * D];
    for local in 0..HPR {
        for t in 0..T {
            let all_s: Vec<f64> = (0..T)
                .map(|i| {
                    let (j, ii) = (i / SEG, i % SEG);
                    dot(&q, (t * HPR + local) * D, &k[j], (ii * HPR + local) * D) * scale
                })
                .collect();
            let m = all_s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = all_s.iter().map(|&x| (x - m).exp()).collect();
            let den: f64 = w.iter().sum();
            for d in 0..D {
                let num: f64 = (0..T)
                    .map(|i| {
                        let (j, ii) = (i / SEG, i % SEG);
                        w[i] * v[j][(ii * HPR + local) * D + d]
                    })
                    .sum();
                ref_out[(t * H + local) * D + d] = num / den;
            }
        }
    }

    let merged =
        ring_online_merge(partials.try_into().expect("固定 4 卡"), T, H, D).expect("形状合法");
    // HPR=1：四头输出相同（同一局部行），取头 0 对比（行主序：
    // 输出行 = t*H + h，每行 D 元素；ref 只填了头 0）。
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for t in 0..T {
        for d in 0..D {
            let a = merged[(t * H) * D + d] as f64;
            let b = ref_out[(t * H) * D + d];
            num += (a - b) * (a - b);
            den += b * b;
        }
    }
    let rel = (num / den).sqrt();
    assert!(
        rel < 1e-6,
        "在线归并与稠密 f64 的 rel-L2 = {rel}（应 1e-6 量级）"
    );
}

/// 布局约定验证：每卡持自己 1/4 头的完整 KV，头 h 仅属主卡部分非零
///（其余 l=0，不贡献）。单段情形下重缩放因子约去，归并结果 = 属主组
/// `o/l`（归一化全序列注意力）。对照 f64 稠密参考。
#[test]
fn c06_ring_online_merge_owner_only_layout() {
    const T: usize = 48;
    const H: usize = 4;
    const D: usize = 16;
    const HPR: usize = H / 4;

    let q: Vec<f64> = (0..T * H * D).map(|i| unit_f64(i, 5, 7)).collect();
    let k: Vec<f64> = (0..T * H * D).map(|i| unit_f64(i, 13, 17)).collect();
    let v: Vec<f64> = (0..T * H * D).map(|i| unit_f64(i, 19, 29)).collect();
    let scale = 1.0f64 / (D as f64).sqrt();

    // 每卡（= 每头属主）对全序列算局部 (m, l, o)（f64 → f32）。
    let n = T * HPR;
    let no = n * D;
    let zeros = RingPartial {
        m: vec![0.0; n],
        l: vec![0.0; n],
        o: vec![0.0; no],
    };
    let mut owner_partial: Vec<RingPartial> = (0..H)
        .map(|_| RingPartial {
            m: vec![0.0; n],
            l: vec![0.0; n],
            o: vec![0.0; no],
        })
        .collect();
    let mut ref_out: Vec<f64> = vec![0.0; T * H * D];
    for h in 0..H {
        for t in 0..T {
            let s: Vec<f64> = (0..T)
                .map(|i| {
                    (0..D)
                        .map(|d| q[(t * H + h) * D + d] * k[(i * H + h) * D + d])
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let mj = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lj: f64 = s.iter().map(|&x| (x - mj).exp()).sum();
            let row = t * HPR + h % HPR;
            owner_partial[h].m[row] = mj as f32;
            owner_partial[h].l[row] = lj as f32;
            for d in 0..D {
                let od: f64 = s
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| (x - mj).exp() * v[(i * H + h) * D + d])
                    .sum();
                owner_partial[h].o[row * D + d] = od as f32;
            }
            // 稠密 f64 参考：归一化注意力。
            let w: Vec<f64> = s.iter().map(|&x| (x - mj).exp()).collect();
            let den: f64 = w.iter().sum();
            for d in 0..D {
                let num: f64 = w
                    .iter()
                    .enumerate()
                    .map(|(i, &wi)| wi * v[(i * H + h) * D + d])
                    .sum();
                ref_out[(t * H + h) * D + d] = num / den;
            }
        }
    }

    for h in 0..H {
        let partials: [RingPartial; 4] = std::array::from_fn(|j| {
            if j == h {
                owner_partial[h].clone()
            } else {
                zeros.clone()
            }
        });
        let merged = ring_online_merge(partials, T, H, D).expect("形状合法");
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for t in 0..T {
            for d in 0..D {
                let a = merged[(t * H + h) * D + d] as f64;
                let b = ref_out[(t * H + h) * D + d];
                num += (a - b) * (a - b);
                den += b * b;
            }
        }
        let rel = (num / den).sqrt();
        assert!(rel < 1e-6, "头 {h}：仅属主组非零布局的归并 rel-L2 = {rel}");
    }
}

/// 错误条件：头数不被 4 整除 / 部分长度不符 → Shape。
#[test]
fn c06_ring_online_merge_rejects_bad_shapes() {
    const T: usize = 2;
    const D: usize = 3;
    let n = T * 1;
    let no = n * D;
    let good = RingPartial {
        m: vec![0.5; n],
        l: vec![1.0; n],
        o: vec![0.25; no],
    };
    let bad_heads = [good.clone(), good.clone(), good.clone(), good.clone()];
    assert_eq!(
        ring_online_merge(bad_heads, T, 6, D).unwrap_err().kind(),
        Kind::Shape
    );
    let mut short = [good.clone(), good.clone(), good.clone(), good.clone()];
    short[2].m.pop();
    let err = ring_online_merge(short, T, 4, D).unwrap_err();
    assert_eq!(err.kind(), Kind::Shape);
    assert!(err.detail().contains("rank 2"), "实际: {}", err.detail());
}

// ---------------------------------------------------------------------------
// 固定形状 CUDA Graph 计划（形状键 / 代次 / 重建触发）
// ---------------------------------------------------------------------------

/// 形状键：同一形状稳定；任一字段（tokens/heads/ffn/grid）变化即变。
#[test]
fn c07_shape_key_stable_and_field_sensitive() {
    let s = GraphShape {
        tokens: 32768,
        heads: 28,
        ffn: 448,
        grid: [4, 44, 80],
    };
    assert_eq!(s.shape_key(), s.shape_key());
    assert_ne!(s.shape_key(), 0xcbf2_9ce4_8422_2325, "不应恒为初始值");
    assert_ne!(s.shape_key(), GraphShape { tokens: 32769, ..s }.shape_key());
    assert_ne!(s.shape_key(), GraphShape { heads: 29, ..s }.shape_key());
    assert_ne!(s.shape_key(), GraphShape { ffn: 449, ..s }.shape_key());
    assert_ne!(
        s.shape_key(),
        GraphShape {
            grid: [4, 44, 81],
            ..s
        }
        .shape_key()
    );
    assert_ne!(
        s.shape_key(),
        GraphShape {
            grid: [5, 44, 80],
            ..s
        }
        .shape_key()
    );
}

/// 重建触发：三原因 + 优先级（形状 > 参数地址 > 代次）。
#[test]
fn c07_needs_rebuild_reasons_and_priority() {
    let s = GraphShape {
        tokens: 1024,
        heads: 28,
        ffn: 448,
        grid: [4, 44, 80],
    };
    let adapter_gen = Generation::new();
    let cached = GraphPlan::new(&s, "refiner").with_param("bias", 0x1000);
    assert_eq!(
        cached.needs_rebuild(&cached, &adapter_gen, adapter_gen.value()),
        None,
        "完全一致不应重建"
    );

    let s2 = GraphShape {
        tokens: s.tokens + 1,
        ..s
    };
    let shape_changed = GraphPlan::new(&s2, "refiner").with_param("bias", 0x2000);
    assert_eq!(
        shape_changed.needs_rebuild(&cached, &adapter_gen, adapter_gen.value()),
        Some(RebuildReason::ShapeChanged)
    );
    // 形状优先于代次。
    assert_eq!(
        shape_changed.needs_rebuild(&cached, &adapter_gen, 99),
        Some(RebuildReason::ShapeChanged)
    );

    let param_changed = GraphPlan::new(&s, "refiner").with_param("bias", 0x2000);
    assert_eq!(
        param_changed.needs_rebuild(&cached, &adapter_gen, adapter_gen.value()),
        Some(RebuildReason::ParamAddressChanged)
    );

    let gen_changed = GraphPlan::new(&s, "refiner").with_param("bias", 0x1000);
    assert_eq!(
        gen_changed.needs_rebuild(&cached, &adapter_gen, 3),
        Some(RebuildReason::GenerationChanged),
        "同形状同参数、代次不等应触发重建"
    );
}

/// 代次计数：bump 后与缓存代次不等即触发重建。
#[test]
fn c07_generation_bump_triggers_rebuild() {
    let s = GraphShape {
        tokens: 512,
        heads: 28,
        ffn: 448,
        grid: [2, 22, 40],
    };
    let plan = GraphPlan::new(&s, "layer_0");
    let mut adapter_gen = Generation::new();
    assert_eq!(adapter_gen.value(), 0);
    assert_eq!(
        plan.needs_rebuild(&plan, &adapter_gen, adapter_gen.value()),
        None
    );
    adapter_gen.bump();
    adapter_gen.bump();
    assert_eq!(adapter_gen.value(), 2);
    assert_eq!(
        plan.needs_rebuild(&plan, &adapter_gen, 0),
        Some(RebuildReason::GenerationChanged)
    );
}

// ---------------------------------------------------------------------------
// sm70 编译门控：Group 建组前置校验（无 GPU、无库调用；四线程锁步
// SUM 实跑留）
// ---------------------------------------------------------------------------

#[cfg(feature = "sm70")]
mod sm70_group {
    use v100h3rt::error::Kind;
    use v100h3rt::runtime::comm::Group;
    use v100h3rt::runtime::ffi::bindings::OnecatSession;

    /// rank 数 ≠ 4 → Spec（库调用前的参数校验）。
    #[test]
    fn group_create_rejects_non_four_ranks() {
        let err = Group::create(&[]).unwrap_err();
        assert_eq!(err.kind(), Kind::Spec);
        assert!(err.detail().contains("4"), "实际: {}", err.detail());
    }

    /// 会话句柄数 ≠ 4 → Spec（库调用前的参数校验）。
    #[test]
    fn group_create_sessions_rejects_wrong_count() {
        let sessions: [OnecatSession; 3] = [std::ptr::null_mut(); 3];
        let err = Group::create_sessions(&sessions).unwrap_err();
        assert_eq!(err.kind(), Kind::Spec);
    }
}
