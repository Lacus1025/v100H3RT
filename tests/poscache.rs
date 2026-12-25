//! 位置缓存测试。
//!
//! 覆盖：命中/失效/更新语义、键区分度、构建校验、sin/cos 表与网格
//! 坐标固定值。缓存条目本身与设备无关（设备端预置由调用方完成）。

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use v100h3rt::dit::layout::{ConditionSegment, ConditionSegmentKind};
use v100h3rt::ops::poscache::{PositionCache, PositionKey};

/// 构造一个简单键：text [0, t_text) + video [t_text, t_total)，
/// grid [F, H, W]、rope_half = 3×freqs、模态行全 0。
fn make_key(
    device: i32,
    t_text: usize,
    t_video: usize,
    grid: [usize; 3],
    rope_half: usize,
) -> PositionKey {
    let t_total = t_text + t_video;
    PositionKey {
        device_id: device,
        segments: vec![
            ConditionSegment {
                kind: ConditionSegmentKind::Text,
                start: 0,
                end: t_text,
            },
            ConditionSegment {
                kind: ConditionSegmentKind::Video,
                start: t_text,
                end: t_total,
            },
        ],
        grid,
        rope_half,
        modality_rows: vec![0; t_total],
    }
}

/// 命中：二次 get_or_build 复用既有条目（静态层不重算：换 inv_freqs
/// 也不改变表内容），generation 不变。
#[test]
fn hit_reuses_static_layer() {
    let key = make_key(0, 2, 6, [2, 2, 2], 9);
    let inv = [0.5f32, 0.25, 0.125];
    let mut cache = PositionCache::new();
    let sin_first = cache.get_or_build(&key, &inv).unwrap().sin_cos.clone();
    assert_eq!(
        cache.entry(&key).unwrap().generation,
        0,
        "新建条目 generation 应为 0"
    );

    // 二次命中：故意换 inv_freqs，条目不得重算。
    let sin_second = cache
        .get_or_build(&key, &[9.0, 9.0, 9.0])
        .unwrap()
        .sin_cos
        .clone();
    assert!(sin_second == sin_first, "命中时静态层不得重算");
    assert_eq!(
        cache.entry(&key).unwrap().generation,
        0,
        "命中不改变 generation"
    );
    assert_eq!(cache.len(), 1, "同一键只应有一个条目");

    // 共享借用读条目做值固定（与 len/entry 等共享借用可共存）。
    let second = cache.entry(&key).unwrap();
    // 固定 sin/cos 表：token 0 坐标 (0,0,0)，角度全 0 → sin=0、cos=1。
    let rope_half = 9; // 3 轴 × 3 频率，每频率一对 [sin, cos]
    for j in 0..rope_half {
        assert_eq!(
            second.sin_cos[0 * rope_half * 2 + j * 2],
            0.0,
            "sin(0) 应为 0"
        );
        assert_eq!(
            second.sin_cos[0 * rope_half * 2 + j * 2 + 1],
            1.0,
            "cos(0) 应为 1"
        );
    }
    // token 5：grid [2,2,2] → (f,h,w) = (1, 0, 1)；时间轴角度 = 1·inv。
    let t = 5usize;
    assert_eq!(second.grid_coords[t * 3], 1.0, "token 5 的 F 坐标应为 1");
    assert_eq!(
        second.grid_coords[t * 3 + 1],
        0.0,
        "token 5 的 H 坐标应为 0"
    );
    assert_eq!(
        second.grid_coords[t * 3 + 2],
        1.0,
        "token 5 的 W 坐标应为 1"
    );
    let angle_f = 1.0f32 * inv[1]; // 时间轴频率 1
    let (s, c) = angle_f.sin_cos();
    let freqs = 3;
    let base = t * rope_half * 2 + (0 * freqs + 1) * 2; // 轴 0（时间）频率 1
    assert_eq!(second.sin_cos[base], s, "sin 表值应与坐标×逆频率一致");
    assert_eq!(second.sin_cos[base + 1], c, "cos 表值应与坐标×逆频率一致");
    // 轴主序：H 轴（轴 1）频率 0 角度 = h·inv[0]，token 5 的 h=0 → sin=0
    let h_axis_base = t * rope_half * 2 + (1 * freqs + 0) * 2;
    assert_eq!(second.sin_cos[h_axis_base], 0.0, "H=0 时该频率 sin 应为 0");
    assert_eq!(
        second.sin_cos[h_axis_base + 1],
        1.0,
        "H=0 时该频率 cos 应为 1"
    );
    // W 轴（轴 2）频率 2 角度 = w·inv[2] = 0.125。
    let angle_w = 1.0f32 * inv[2];
    let (sw, cw) = angle_w.sin_cos();
    let w_axis_base = t * rope_half * 2 + (2 * freqs + 2) * 2;
    assert_eq!(
        second.sin_cos[w_axis_base], sw,
        "W 轴 sin 应与坐标×逆频率一致"
    );
    assert_eq!(
        second.sin_cos[w_axis_base + 1],
        cw,
        "W 轴 cos 应与坐标×逆频率一致"
    );

    // cu_seqlens = [0, T]
    assert_eq!(second.cu_seqlens, vec![0, 8], "cu_seqlens 应为 [0, T]");
}

/// 失效：键变化（设备/段/网格/rope_half/模态行）即整体失效——新键新
/// 条目，旧条目不并入、不受影响。
#[test]
fn key_change_invalidates_whole() {
    let base = make_key(0, 2, 6, [2, 2, 2], 9);
    let mut cache = PositionCache::new();
    cache.get_or_build(&base, &[0.5, 0.25, 0.125]).unwrap();
    cache.update_time(&base, &[7; 8], &[0.1; 8]).unwrap();

    // 设备不同 → 新条目。
    let dev1 = make_key(1, 2, 6, [2, 2, 2], 9);
    cache.get_or_build(&dev1, &[0.5, 0.25, 0.125]).unwrap();
    assert!(
        cache.contains(&dev1) && cache.contains(&base),
        "键不同必须分开存在"
    );
    assert_eq!(cache.len(), 2, "应新增条目而不是并入");
    assert_eq!(
        cache.entry(&dev1).unwrap().generation,
        0,
        "新条目 generation 应从 0 开始"
    );
    assert_eq!(
        cache.entry(&base).unwrap().generation,
        1,
        "旧条目不受新键影响"
    );

    // 段不同（text 长度 1 vs 2）→ 新条目。
    let seg = make_key(0, 1, 7, [2, 2, 2], 9);
    cache.get_or_build(&seg, &[0.5, 0.25, 0.125]).unwrap();
    assert_ne!(seg, base, "条件段不同必须键不等");
    assert!(cache.contains(&seg), "新键应独立存在");

    // 网格不同 → 键不等（T 相同但坐标不同）。
    let grid = make_key(0, 2, 6, [4, 2, 1], 9);
    assert_ne!(grid, base, "网格不同必须键不等");

    // rope_half 不同 → 键不等。
    let rope = make_key(0, 2, 6, [2, 2, 2], 3);
    assert_ne!(rope, base, "rope_half 不同必须键不等");

    // 模态行不同 → 键不等。
    let mut rows = base.clone();
    rows.modality_rows[0] = 3;
    assert_ne!(rows, base, "模态行不同必须键不等");
}

/// 键区分度：带索引参数的段（关键帧 1 vs 关键帧 2、参考 0 vs 参考 1）
/// 必须键不等，且相等键哈希一致（HashMap 行为）。
#[test]
fn key_discriminates_segment_variants() {
    fn variant_key(kind: ConditionSegmentKind) -> PositionKey {
        PositionKey {
            device_id: 0,
            segments: vec![ConditionSegment {
                kind,
                start: 0,
                end: 4,
            }],
            grid: [2, 2, 1],
            rope_half: 3,
            modality_rows: vec![0; 4],
        }
    }
    let keys = [
        variant_key(ConditionSegmentKind::KeyframeVideo(1)),
        variant_key(ConditionSegmentKind::KeyframeVideo(2)),
        variant_key(ConditionSegmentKind::ReferenceVideo(0)),
        variant_key(ConditionSegmentKind::ReferenceVideo(1)),
        variant_key(ConditionSegmentKind::Audio),
        variant_key(ConditionSegmentKind::Video),
    ];
    for i in 0..keys.len() {
        for j in i + 1..keys.len() {
            assert_ne!(keys[i], keys[j], "不同段种类/索引必须键不等");
        }
    }

    // 相等键哈希一致。
    let a = variant_key(ConditionSegmentKind::KeyframeVideo(1));
    let b = variant_key(ConditionSegmentKind::KeyframeVideo(1));
    let mut h1 = DefaultHasher::new();
    let mut h2 = DefaultHasher::new();
    a.hash(&mut h1);
    b.hash(&mut h2);
    assert_eq!(h1.finish(), h2.finish(), "相等键哈希必须一致");

    // HashMap 中相等键指向同一槽。
    let mut map: std::collections::HashMap<PositionKey, u32> = std::collections::HashMap::new();
    map.insert(a, 1);
    map.insert(b, 2);
    assert_eq!(map.len(), 1, "相等键应落在同一槽");
    assert_eq!(
        map.get(&variant_key(ConditionSegmentKind::KeyframeVideo(1)))
            .copied(),
        Some(2)
    );
}

/// 更新语义：update_time 命中 → generation += 1 且时间层原地更新；
/// 未命中 → Err；长度不符 → Err。
#[test]
fn update_time_semantics() {
    let key = make_key(0, 2, 6, [2, 2, 2], 9);
    let mut cache = PositionCache::new();

    // 未命中 → Err（须先 get_or_build）。
    assert!(
        cache.update_time(&key, &[1; 8], &[0.0; 8]).is_err(),
        "未命中应报 Err"
    );

    cache.get_or_build(&key, &[0.5, 0.25, 0.125]).unwrap();
    // 长度不符 → Err。
    assert!(
        cache.update_time(&key, &[1; 4], &[0.0; 8]).is_err(),
        "time_rows 长度 ≠ T 应报 Err"
    );
    assert!(
        cache.update_time(&key, &[1; 8], &[0.0; 7]).is_err(),
        "time_coords 长度 ≠ T 应报 Err"
    );

    // 命中：原地更新 + generation 递增；静态层不变。
    let coords_before = cache.entry(&key).unwrap().grid_coords.clone();
    let rows_step0: Vec<u32> = (0..8).map(|i| i as u32 * 2).collect();
    let tcoords_step0: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect();
    cache
        .update_time(&key, &rows_step0, &tcoords_step0)
        .unwrap();
    assert_eq!(
        cache.entry(&key).unwrap().generation,
        1,
        "首次更新 generation 应为 1"
    );
    assert_eq!(
        cache.entry(&key).unwrap().time_rows,
        rows_step0,
        "time_rows 应原地更新"
    );
    assert_eq!(
        cache.entry(&key).unwrap().time_coords,
        tcoords_step0,
        "time_coords 应原地更新"
    );

    let rows_step1 = vec![9u32; 8];
    cache.update_time(&key, &rows_step1, &[0.5; 8]).unwrap();
    assert_eq!(
        cache.entry(&key).unwrap().generation,
        2,
        "第二次更新 generation 应为 2"
    );
    assert_eq!(
        cache.entry(&key).unwrap().time_rows,
        rows_step1,
        "time_rows 应被第二次更新覆盖"
    );
    assert_eq!(
        cache.entry(&key).unwrap().grid_coords,
        coords_before,
        "update_time 不得改动静态层"
    );
}

/// 构建校验：段不连续覆盖 [0, T) / 空段列表 / grid 含 0 / rope_half
/// 非 3 倍数 / inv_freqs 长度不符 / modality_rows 长度不符 → Err。
#[test]
fn build_validation_errors() {
    let mut cache = PositionCache::new();

    // 段不连续：首段 start ≠ 0。
    let gap = PositionKey {
        device_id: 0,
        segments: vec![ConditionSegment {
            kind: ConditionSegmentKind::Video,
            start: 2,
            end: 8,
        }],
        grid: [2, 2, 2],
        rope_half: 6,
        modality_rows: vec![0; 8],
    };
    assert!(
        cache.get_or_build(&gap, &[0.5, 0.25, 0.125]).is_err(),
        "首段 start ≠ 0 应报 Err"
    );

    // 段错位：相邻段重叠。
    let overlap = PositionKey {
        device_id: 0,
        segments: vec![
            ConditionSegment {
                kind: ConditionSegmentKind::Text,
                start: 0,
                end: 4,
            },
            ConditionSegment {
                kind: ConditionSegmentKind::Video,
                start: 2,
                end: 8,
            },
        ],
        grid: [2, 2, 2],
        rope_half: 6,
        modality_rows: vec![0; 8],
    };
    assert!(
        cache.get_or_build(&overlap, &[0.5, 0.25, 0.125]).is_err(),
        "段错位应报 Err"
    );

    // 空段列表（T 无法确定）。
    let empty = PositionKey {
        device_id: 0,
        segments: vec![],
        grid: [2, 2, 2],
        rope_half: 6,
        modality_rows: vec![0; 0],
    };
    assert!(
        cache.get_or_build(&empty, &[0.5, 0.25, 0.125]).is_err(),
        "空段列表应报 Err"
    );

    // grid 含 0 维。
    let bad_grid = make_key(0, 2, 6, [0, 2, 3], 6);
    assert!(
        cache.get_or_build(&bad_grid, &[0.5, 0.25]).is_err(),
        "grid 含 0 维应报 Err"
    );

    // rope_half 不是 3 的倍数。
    let bad_rope = make_key(0, 2, 6, [2, 2, 2], 5);
    assert!(
        cache.get_or_build(&bad_rope, &[0.5, 0.25]).is_err(),
        "rope_half 非 3 倍数应报 Err"
    );

    // inv_freqs 长度不符（rope_half=6 → 频率数 2）：长度 3 应报 Err，
    // 长度 2 通过。
    let key = make_key(0, 2, 6, [2, 2, 2], 6);
    assert!(
        cache.get_or_build(&key, &[0.5, 0.25, 0.125]).is_err(),
        "inv_freqs 长度 3 ≠ 频率数 2 应报 Err"
    );
    assert!(
        cache.get_or_build(&key, &[0.5, 0.25]).is_ok(),
        "inv_freqs 长度 2 = 频率数 2 应通过"
    );

    // modality_rows 长度 ≠ T。
    let bad_rows = PositionKey {
        device_id: 0,
        segments: vec![ConditionSegment {
            kind: ConditionSegmentKind::Video,
            start: 0,
            end: 8,
        }],
        grid: [2, 2, 2],
        rope_half: 6,
        modality_rows: vec![0; 7],
    };
    assert!(
        cache.get_or_build(&bad_rows, &[0.5, 0.25]).is_err(),
        "modality_rows 长度 ≠ T 应报 Err"
    );
}
