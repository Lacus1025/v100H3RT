//! 按阶段卸载、 按层组交换、 有界 CPU 队列的集成测试。
//!
//! 全部主机侧计划与顺序固定值：阶段事件序
//! rank_release < next_load，7 阶段全表 48 事件）、取消语义（唤醒所有
//! 等待者、等已提交工作完成再回收）、层组四卡同序与关闭零交换、队列
//! 满/丢弃计数/默认禁用。

use std::path::PathBuf;

use v100h3rt::error::Kind;
use v100h3rt::offload::Stage;
use v100h3rt::offload::layer_swap::LayerGroupSwapPlan;
use v100h3rt::offload::stage::{CancelPlan, StageOffloadPlan};
use v100h3rt::trace::{BoundedQueue, ChunkStore, QueuePolicy, chunk_file_name};

/// 全 7 阶段序列（与 offload::schedule(true, true) 的完整路径一致）。
fn all_stages() -> Vec<Stage> {
    vec![
        Stage::Prompt,
        Stage::EncodeVideo,
        Stage::EncodeAudio,
        Stage::Sample,
        Stage::DecodeVideo,
        Stage::DecodeAudio,
        Stage::Mux,
    ]
}

/// 7 阶段全表的事件总数与逐转换固定值。
#[test]
fn stage_plan_seven_stages_event_pins() {
    let plan = StageOffloadPlan::build(&all_stages()).unwrap();
    assert_eq!(plan.stages.len(), 7);
    // 事件总数 = 7 阶段开始 + Σ(1 last_consumer + n_k d2h + 4 release)
    // = 7 + 6 + (3+2+2+2+1+1) + 24 = 48。
    assert_eq!(plan.event_count, 48, "7 阶段全表事件总数固定值");
    assert_eq!(plan.transitions.len(), 6);
    assert!(plan.drop_gpu_weights, "只读权重一律丢弃 GPU 副本");
    plan.verify().unwrap();

    // 逐阶段驻留清单与保留项固定值。
    let retain_kinds = |i: usize| {
        plan.stages[i]
            .retain
            .iter()
            .map(|item| item.kind)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        plan.stages[0].gpu_resident.len(),
        2,
        "Prompt 驻留：视觉塔 + 语言层"
    );
    assert_eq!(
        retain_kinds(0),
        vec![
            v100h3rt::offload::stage::RetainKind::Context,
            v100h3rt::offload::stage::RetainKind::Tags,
            v100h3rt::offload::stage::RetainKind::MediaIndex
        ]
    );
    assert_eq!(
        retain_kinds(1),
        vec![
            v100h3rt::offload::stage::RetainKind::NormLatent,
            v100h3rt::offload::stage::RetainKind::Coordinates
        ],
        "EncodeVideo 保留条件 latent + 坐标"
    );
    assert_eq!(retain_kinds(2).len(), 2, "EncodeAudio 保留 2 项");
    assert_eq!(
        retain_kinds(3),
        vec![
            v100h3rt::offload::stage::RetainKind::TargetLatent,
            v100h3rt::offload::stage::RetainKind::Metadata
        ],
        "Sample 保留目标 latent + 元数据"
    );
    assert_eq!(
        retain_kinds(4),
        vec![v100h3rt::offload::stage::RetainKind::Output]
    );
    assert_eq!(
        retain_kinds(5),
        vec![v100h3rt::offload::stage::RetainKind::Pcm]
    );
    assert_eq!(
        plan.stages[6].gpu_resident.is_empty(),
        true,
        "Mux 无 GPU 驻留"
    );
    assert_eq!(retain_kinds(6).len(), 2);

    // 转换 0（Prompt → EncodeVideo）事件固定值。
    let t = &plan.transitions[0];
    assert_eq!(t.from, Stage::Prompt);
    assert_eq!(t.to, Stage::EncodeVideo);
    assert_eq!(t.last_consumer, 1);
    assert_eq!(t.d2h, vec![2usize, 3, 4]);
    assert_eq!(t.rank_release, [5usize, 6, 7, 8]);
    assert_eq!(t.next_load, 9);
    // 转换 5（DecodeAudio → Mux）：d2h 单项、末段事件。
    let last = &plan.transitions[5];
    assert_eq!(last.from, Stage::DecodeAudio);
    assert_eq!(last.to, Stage::Mux);
    assert_eq!(last.last_consumer, 41);
    assert_eq!(last.d2h, vec![42usize]);
    assert_eq!(last.rank_release, [43usize, 44, 45, 46]);
    assert_eq!(last.next_load, 47);

    // 逐转换顺序固定值：last_consumer < d2h_i < rank_release_j < next_load。
    for transition in &plan.transitions {
        for &d in &transition.d2h {
            assert!(transition.last_consumer < d);
        }
        for &r in transition.rank_release.iter() {
            for &d in &transition.d2h {
                assert!(d < r);
            }
            assert!(transition.last_consumer < r);
        }
        assert!(*transition.rank_release.last().unwrap() < transition.next_load);
    }
}

/// 子序列阶段计划（Sample → DecodeVideo → Mux）事件排布固定值。
#[test]
fn stage_plan_subset_pins() {
    let stages = vec![Stage::Sample, Stage::DecodeVideo, Stage::Mux];
    let plan = StageOffloadPlan::build(&stages).unwrap();
    // s0=0；s1 = 0+2+2+4 = 8；s2 = 8+2+1+4 = 15；total = 16。
    assert_eq!(plan.event_count, 16);
    let t0 = &plan.transitions[0];
    assert_eq!(t0.last_consumer, 1);
    assert_eq!(t0.d2h, vec![2usize, 3]);
    assert_eq!(t0.rank_release, [4usize, 5, 6, 7]);
    assert_eq!(t0.next_load, 8);
    let t1 = &plan.transitions[1];
    assert_eq!(t1.last_consumer, 9);
    assert_eq!(t1.d2h, vec![10usize]);
    assert_eq!(t1.rank_release, [11usize, 12, 13, 14]);
    assert_eq!(t1.next_load, 15);
    plan.verify().unwrap();
}

/// 负例：空阶段序列报 Spec；篡改转换事件后 verify 失败。
#[test]
fn stage_plan_validation_and_tamper() {
    assert_eq!(StageOffloadPlan::build(&[]).unwrap_err().kind(), Kind::Spec);

    let mut plan = StageOffloadPlan::build(&all_stages()).unwrap();
    // 篡改：next_load 提前到释放确认之前。
    plan.transitions[0].next_load = 6;
    assert_eq!(plan.verify().unwrap_err().kind(), Kind::Spec);

    // 篡改：d2h 早于 last_consumer。
    let mut plan2 = StageOffloadPlan::build(&all_stages()).unwrap();
    plan2.transitions[1].d2h = vec![9usize];
    assert_eq!(plan2.verify().unwrap_err().kind(), Kind::Spec);

    // 篡改：rank_release 未晚于 d2h。
    let mut plan3 = StageOffloadPlan::build(&all_stages()).unwrap();
    plan3.transitions[2].rank_release = [19usize, 20, 21, 22];
    assert_eq!(plan3.verify().unwrap_err().kind(), Kind::Spec);
}

/// 取消语义——唤醒所有等待者、等已提交工作完成再回收。
#[test]
fn cancel_plan_wake_and_reclaim_order() {
    let plan = CancelPlan::build(3, 2, 10);
    assert_eq!(plan.cancel, 10);
    assert_eq!(plan.wakes, vec![11usize, 12, 13], "每个等待者一个唤醒事件");
    assert_eq!(
        plan.confirms,
        vec![14usize, 15],
        "每个已提交工作一个确认事件"
    );
    assert_eq!(plan.reclaims, vec![16usize, 17], "确认完成后回收");
    plan.verify().unwrap();

    // 零等待者、零提交工作：只有取消事件。
    let empty = CancelPlan::build(0, 0, 0);
    assert_eq!(empty.wakes.len(), 0);
    assert_eq!(empty.reclaims.len(), 0);
    empty.verify().unwrap();

    // 负例：唤醒与确认事件交叠。
    let mut bad = CancelPlan::build(3, 2, 10);
    bad.wakes = vec![14usize, 15, 16];
    assert_eq!(bad.verify().unwrap_err().kind(), Kind::Spec);

    // 负例：回收早于确认。
    let mut bad2 = CancelPlan::build(1, 1, 0);
    bad2.reclaims[0] = bad2.confirms[0];
    assert_eq!(bad2.verify().unwrap_err().kind(), Kind::Spec);

    // 负例：回收早于取消事件。
    let mut bad3 = CancelPlan::build(0, 1, 5);
    bad3.reclaims[0] = 4;
    assert_eq!(bad3.verify().unwrap_err().kind(), Kind::Spec);

    // 负例：唤醒不晚于取消。
    let mut bad4 = CancelPlan::build(1, 0, 5);
    bad4.wakes[0] = 5;
    assert_eq!(bad4.verify().unwrap_err().kind(), Kind::Spec);
}

/// 50 层、常驻 38、组 4、预取间隔 1 的交换序列固定值。
#[test]
fn layer_swap_plan_pins_sequence() {
    let plan = LayerGroupSwapPlan::build(50, 38, 4, 1).unwrap();
    assert!(plan.enabled);
    assert_eq!(plan.groups.len(), 3, "12 交换层 / 组 4 = 3 组");
    assert_eq!(plan.groups[0].layer_range, 38..42, "首组从常驻区之后开始");
    assert_eq!(plan.groups[1].layer_range, 42..46);
    assert_eq!(plan.groups[2].layer_range, 46..50);
    for (g, group) in plan.groups.iter().enumerate() {
        assert_eq!(group.group, g);
        assert_eq!(group.load_event, 2 * g);
        assert_eq!(group.last_consumer_event, 2 * g + 1);
        assert_eq!(group.free_event, 2 * g + 2);
        assert_eq!(
            group.next_prefetch_event,
            if g + 1 < 3 { Some(2 * g) } else { None }
        );
    }
    // 四卡同序：层组号 → 交换序列在四个 rank 上完全相同。
    assert_eq!(plan.swap_order(), vec![0usize, 1, 2]);
    let per_rank = plan.swap_order_per_rank(4);
    assert_eq!(per_rank.len(), 4);
    for rank in &per_rank {
        assert_eq!(*rank, plan.swap_order(), "四卡同序");
    }
    assert_eq!(
        plan.pcie_wait_us, None,
        "计划层不填 PCIe 等待（待在目标机实测）"
    );
    plan.verify().unwrap();
}

/// 尾组不满 + 常驻足够关闭（零交换）。
#[test]
fn layer_swap_tail_and_disabled() {
    // 13 交换层 / 组 4 = 4 组，末组 1 层。
    let plan = LayerGroupSwapPlan::build(50, 37, 4, 1).unwrap();
    assert_eq!(plan.groups.len(), 4);
    assert_eq!(plan.groups[3].layer_range, 49..50, "尾组取余");
    assert_eq!(plan.groups[3].next_prefetch_event, None);
    plan.verify().unwrap();

    // 常驻足够：关闭，零交换零事件。
    let off = LayerGroupSwapPlan::disabled(50, 50);
    assert!(!off.enabled);
    assert!(off.groups.is_empty(), "关闭时零交换");
    assert!(off.swap_order().is_empty());
    off.verify().unwrap();
}

/// 负例：参数越界与篡改。
#[test]
fn layer_swap_validation_and_tamper() {
    assert_eq!(
        LayerGroupSwapPlan::build(0, 0, 4, 1).unwrap_err().kind(),
        Kind::Spec
    );
    // 常驻覆盖全部层 → 应走 disabled。
    assert_eq!(
        LayerGroupSwapPlan::build(50, 50, 4, 1).unwrap_err().kind(),
        Kind::Spec
    );
    assert_eq!(
        LayerGroupSwapPlan::build(50, 38, 0, 1).unwrap_err().kind(),
        Kind::Spec
    );
    assert_eq!(
        LayerGroupSwapPlan::build(50, 38, 4, 2).unwrap_err().kind(),
        Kind::Spec,
        "prefetch_gap > 1 预取点早于本组 load"
    );

    // 篡改：组层区间侵入常驻区。
    let mut plan = LayerGroupSwapPlan::build(50, 38, 4, 1).unwrap();
    plan.groups[0].layer_range = 36..40;
    assert_eq!(plan.verify().unwrap_err().kind(), Kind::Spec);

    // 篡改：下一组 load 未等上一组 free（四卡锁步违例）。
    let mut plan2 = LayerGroupSwapPlan::build(50, 38, 4, 1).unwrap();
    plan2.groups[1].load_event = 1; // 上一组 free = 2，load 必须晚于它
    assert_eq!(plan2.verify().unwrap_err().kind(), Kind::Spec);
}

/// 生产默认禁用（capacity 0），push 全部拒绝并计数。
#[test]
fn bounded_queue_disabled_by_default() {
    let mut queue: BoundedQueue<u32> = BoundedQueue::disabled();
    assert_eq!(queue.capacity(), 0);
    for i in 0..3 {
        let error = queue.push(i).unwrap_err();
        assert_eq!(error.kind(), Kind::Other, "禁用队列 push 必须报错");
        assert!(queue.is_empty());
    }
    assert_eq!(queue.rejected(), 3, "拒绝计数累计");
    assert_eq!(queue.dropped(), 0);
}

/// Reject 策略满即报错，不丢数据。
#[test]
fn bounded_queue_reject_policy_counts() {
    let mut queue = BoundedQueue::new(2, QueuePolicy::Reject);
    assert_eq!(queue.capacity(), 2);
    assert_eq!(queue.policy(), QueuePolicy::Reject);
    queue.push(1).unwrap();
    queue.push(2).unwrap();
    assert_eq!(queue.front(), Some(&1));
    assert_eq!(
        queue.push(3).unwrap_err().kind(),
        Kind::Other,
        "满队列 Reject 必须报错"
    );
    assert_eq!(queue.rejected(), 1);
    assert_eq!(queue.len(), 2, "被拒元素不入队");
    assert_eq!(queue.pop(), Some(1));
    assert_eq!(queue.pop(), Some(2));
    assert_eq!(queue.pop(), None);
}

/// DropOldest 策略丢弃最旧并计数。
#[test]
fn bounded_queue_drop_oldest_counts() {
    let mut queue = BoundedQueue::new(2, QueuePolicy::DropOldest);
    queue.push(1).unwrap();
    queue.push(2).unwrap();
    queue.push(3).unwrap();
    assert_eq!(queue.dropped(), 1, "丢弃计数");
    assert_eq!(queue.len(), 2);
    queue.push(4).unwrap();
    assert_eq!(queue.dropped(), 2);
    assert_eq!(queue.pop(), Some(3), "最旧已被丢弃，队首是 3");
    assert_eq!(queue.pop(), Some(4));
    assert_eq!(queue.rejected(), 0, "DropOldest 不产生拒绝");
}

/// 分块文件按全局 token 区间命名（10 位零填充）。
#[test]
fn chunk_file_name_pins() {
    assert_eq!(
        chunk_file_name(0..16_384),
        "chunk_0000000000-0000016384.bin"
    );
    assert_eq!(
        chunk_file_name(32_768..65_536),
        "chunk_0000032768-0000065536.bin"
    );
    assert_eq!(chunk_file_name(5..5), "chunk_0000000005-0000000005.bin");
}

/// 分块目录原子写、列表、读取、删除。
#[test]
fn chunk_store_atomic_write_list_remove() {
    let dir: PathBuf = std::env::temp_dir().join(format!("v100h3rt-trace-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = ChunkStore::create(&dir).unwrap();

    let a = chunk_file_name(0..3);
    let b = chunk_file_name(3..5);
    store.write_chunk(&a, &[1, 2, 3]).unwrap();
    store.write_chunk(&b, &[4, 5]).unwrap();

    // 列表按字典序、不含 .tmp-*。
    let names = store.list().unwrap();
    assert_eq!(names, vec![a.clone(), b.clone()], "字典序即区间序");
    assert!(
        names.iter().all(|name| !name.starts_with(".tmp-")),
        "无临时文件残留"
    );
    assert_eq!(store.read_chunk(&a).unwrap(), vec![1u8, 2, 3]);
    assert_eq!(store.read_chunk(&b).unwrap(), vec![4u8, 5]);

    // 同名重复写原子替换。
    store.write_chunk(&a, &[9, 9]).unwrap();
    assert_eq!(store.read_chunk(&a).unwrap(), vec![9u8, 9]);
    assert_eq!(
        store.list().unwrap(),
        vec![a.clone(), b.clone()],
        "替换后仍只有一个"
    );

    // 删除幂等；删除后读取报 Io。
    store.remove_chunk(&b).unwrap();
    store.remove_chunk(&b).unwrap();
    assert_eq!(store.list().unwrap(), vec![a.clone()]);
    assert_eq!(store.read_chunk(&b).unwrap_err().kind(), Kind::Io);
    store.remove_chunk(&a).unwrap();

    let _ = std::fs::remove_dir_all(&dir);
}
