//! 布局测试。
//!
//! 覆盖 67 行 fixture 的段范围与逐 token 位置、patch 轴数值、奇偶校验、
//! 空文本布局、rope 角展平、调制行选择，以及 pack/unpack 往返与精确行序。

use v100h3rt::dit::layout::{
    ConditionSegment, ConditionSegmentKind, ConditionalLayout, KeyframeShape, PackedLayout,
    ReferenceShape, Segment, SegmentKind,
};
use v100h3rt::dit::patch::{pack_audio, pack_video, unpack_audio, unpack_video};
use v100h3rt::dit::timestep::{ConditionalStepTimesteps, Modality, StepTimesteps};
use v100h3rt::error::Kind;

/// fixture：文本 7、音频 latent [32, 2, 9]、视频 latent [24, 7, 4, 6]。
fn fixture() -> PackedLayout {
    PackedLayout::build(7, 7, 4, 6, 9).unwrap()
}

/// 测试侧独立计算的 patch 轴坐标：
/// coord_i = (i·ratio/count + (1 − ratio)/2) × 32，ratio = d/sqrt(H·W)，count = d/2。
fn axis_values(dimension: usize, latent_height: usize, latent_width: usize) -> Vec<f64> {
    let sqrt_area = (latent_height * latent_width) as f64;
    let sqrt_area = sqrt_area.sqrt();
    let ratio = dimension as f64 / sqrt_area;
    let count = dimension / 2;
    (0..count)
        .map(|index| (index as f64 * (ratio / count as f64) + (1.0 - ratio) / 2.0) * 32.0)
        .collect()
}

#[test]
fn fixture_has_67_rows_and_fixed_segments() {
    let layout = fixture();
    assert_eq!(layout.len(), 67);
    assert_eq!(
        layout.segments,
        vec![
            Segment {
                kind: SegmentKind::Text,
                start: 0,
                end: 7
            },
            Segment {
                kind: SegmentKind::Audio,
                start: 7,
                end: 25
            },
            Segment {
                kind: SegmentKind::Video,
                start: 25,
                end: 67
            }
        ]
    );
    assert_eq!(layout.segment(SegmentKind::Audio).len(), 18);
    assert!(!layout.segment(SegmentKind::Text).is_empty());
    assert_eq!(layout.positions.len(), 67);
}

#[test]
fn pins_per_token_positions() {
    let layout = fixture();
    // 文本行 [i, 0, 0]。
    for index in 0..7 {
        assert_eq!(layout.positions[index], [index as f64, 0.0, 0.0]);
    }
    // 音频：前 9 行宽轴第一个极值、后 9 行第二个极值，时间 7..15。
    let widths = axis_values(6, 4, 6);
    let (width_first, width_last) = (widths[0], widths[widths.len() - 1]);
    for frame in 0..9 {
        assert_eq!(
            layout.positions[7 + frame],
            [7.0 + frame as f64, 0.0, width_first]
        );
        assert_eq!(
            layout.positions[16 + frame],
            [7.0 + frame as f64, 0.0, width_last]
        );
    }
    // 视频帧时间序列：7 帧，每帧后推进 5/3 × [1,4,4,4,4][frame % 5]。
    let expected = [
        7.0,
        7.0 + 5.0 / 3.0,
        7.0 + 25.0 / 3.0,
        7.0 + 15.0,
        7.0 + 65.0 / 3.0,
        7.0 + 85.0 / 3.0,
        7.0 + 30.0,
    ];
    for (frame, &time) in expected.iter().enumerate() {
        let actual = layout.positions[25 + frame * 6][0];
        assert!(
            (actual - time).abs() < 1e-12,
            "帧 {frame} 时间 {actual} ≠ {time}"
        );
    }
    // 帧内顺序：高轴 → 宽轴，逐坐标与独立计算一致。
    let heights = axis_values(4, 4, 6);
    for (offset, position) in layout.positions[25..31].iter().enumerate() {
        let (row, column) = (offset / 3, offset % 3);
        assert!((position[1] - heights[row]).abs() < 1e-12);
        assert!((position[2] - widths[column]).abs() < 1e-12);
    }
}

#[test]
fn patch_axis_values_for_h4_w6() {
    let layout = fixture();
    let video = layout.segment(SegmentKind::Video);
    let frame = &layout.positions[video.start..video.start + 6];
    let heights = axis_values(4, 4, 6);
    let widths = axis_values(6, 4, 6);
    for (row, &height) in heights.iter().enumerate() {
        for (column, &width) in widths.iter().enumerate() {
            let position = &frame[row * widths.len() + column];
            assert!((position[1] - height).abs() < 1e-12, "高轴 {height}");
            assert!((position[2] - width).abs() < 1e-12, "宽轴 {width}");
        }
    }
    // 不变量：高轴（2 值）第二个恰为中心 16；宽轴（3 值）关于其中点对称。
    assert!((heights[1] - 16.0).abs() < 1e-12);
    assert!((widths[0] + widths[2] - 2.0 * widths[1]).abs() < 1e-9);
}

#[test]
fn odd_or_zero_dimensions_reject() {
    let error = PackedLayout::build(7, 7, 3, 6, 9).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert_eq!(error.shape_of(), Some(&[7, 3, 6][..]));
    let error = PackedLayout::build(7, 7, 4, 5, 9).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert_eq!(error.shape_of(), Some(&[7, 4, 5][..]));
    let error = PackedLayout::build(7, 7, 0, 6, 9).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
}

#[test]
fn layout_without_text_starts_at_time_zero() {
    let layout = PackedLayout::build(0, 7, 4, 6, 9).unwrap();
    assert_eq!(layout.len(), 60);
    assert_eq!(
        layout.segments,
        vec![
            Segment {
                kind: SegmentKind::Text,
                start: 0,
                end: 0
            },
            Segment {
                kind: SegmentKind::Audio,
                start: 0,
                end: 18
            },
            Segment {
                kind: SegmentKind::Video,
                start: 18,
                end: 60
            }
        ]
    );
    assert!(layout.segment(SegmentKind::Text).is_empty());
    // 音频与视频都从 t = 0 起。
    assert_eq!(layout.positions[0][0], 0.0);
    assert_eq!(layout.positions[18][0], 0.0);
    let widths = axis_values(6, 4, 6);
    let (width_first, width_last) = (widths[0], widths[widths.len() - 1]);
    assert_eq!(layout.positions[0][2], width_first);
    assert_eq!(layout.positions[9][2], width_last);
    let expected = [
        0.0,
        5.0 / 3.0,
        25.0 / 3.0,
        15.0,
        65.0 / 3.0,
        85.0 / 3.0,
        30.0,
    ];
    for (frame, &time) in expected.iter().enumerate() {
        let actual = layout.positions[18 + frame * 6][0];
        assert!(
            (actual - time).abs() < 1e-12,
            "帧 {frame} 时间 {actual} ≠ {time}"
        );
    }
}

#[test]
fn rope_angles_shape_and_pins() {
    let layout = fixture();
    let frequencies: Vec<f32> = (1..=16).map(|index| index as f32).collect();
    let angles = layout.rope_angles(&frequencies);
    assert_eq!(angles.len(), 67 * 3 * 16);
    // 首行文本 [0, 0, 0]：全部为零。
    assert!(angles[..48].iter().all(|&angle| angle == 0.0));
    // 末行：第 7 帧最后一个 patch，时间 37、高轴顶 16、宽轴末极值。
    let last = &angles[66 * 48..];
    let [time, height, width] = layout.positions[66];
    assert!((time - 37.0).abs() < 1e-12);
    assert!((height - 16.0).abs() < 1e-12);
    assert!((width - axis_values(6, 4, 6)[2]).abs() < 1e-12);
    let expected: Vec<f32> = [time, height, width]
        .iter()
        .flat_map(|&coordinate| {
            frequencies
                .iter()
                .map(move |&frequency| coordinate as f32 * frequency)
        })
        .collect();
    assert_eq!(last.len(), 48);
    for (actual, &want) in last.iter().zip(&expected) {
        assert_eq!(*actual, want, "rope 末行逐频率展开");
    }
}

#[test]
fn modulation_rows_follow_segments() {
    let layout = fixture();
    let timesteps = StepTimesteps::build(0.7, 12.0, 3.0);
    // values = [0.3, 0.63158…]，video 指 0、audio 指 1。
    assert_eq!(timesteps.values.len(), 2);
    assert_eq!(timesteps.video, 0);
    assert_eq!(timesteps.audio, 1);
    assert_eq!(timesteps.index_of(SegmentKind::Text), 0);
    assert_eq!(timesteps.index_of(SegmentKind::Video), 0);
    assert_eq!(timesteps.index_of(SegmentKind::Audio), 1);
    assert_eq!(
        timesteps.modulation_row(timesteps.video, Modality::Video),
        0
    );
    assert_eq!(timesteps.modulation_row(timesteps.video, Modality::Text), 1);
    assert_eq!(
        timesteps.modulation_row(timesteps.audio, Modality::Audio),
        5
    );

    let rows = layout.modulation_rows(&timesteps);
    assert_eq!(rows.len(), 67);
    for &row in &rows[0..7] {
        assert_eq!(row, 1, "文本行 = video_idx×3 + Text");
    }
    for &row in &rows[7..25] {
        assert_eq!(row, 5, "音频行 = audio_idx×3 + Audio");
    }
    for &row in &rows[25..67] {
        assert_eq!(row, 0, "视频行 = video_idx×3 + Video");
    }
}

fn ramp(count: usize) -> Vec<f32> {
    (0..count).map(|index| index as f32).collect()
}

#[test]
fn pack_video_row_order_and_round_trip() {
    let latent = ramp(3 * 2 * 4 * 6);
    let rows = pack_video(&latent, 3, 2, 4, 6);
    assert_eq!(rows.len(), 144);
    // 帧 0、patch (0,0)、通道 0：块内 (oy, ox) 顺序 → 元素 0, 1, 6, 7。
    assert_eq!(&rows[..4], &[0.0, 1.0, 6.0, 7.0]);
    // 同一 patch 的通道 1：((1·2 + 0)·4 + y)·6 + x → 48, 49, 54, 55。
    assert_eq!(&rows[4..8], &[48.0, 49.0, 54.0, 55.0]);
    // patch (0,1)、通道 0：x ∈ {2, 3} → 2, 3, 8, 9。
    assert_eq!(&rows[12..16], &[2.0, 3.0, 8.0, 9.0]);
    assert_eq!(unpack_video(&rows, 3, 2, 4, 6), latent);
}

#[test]
fn pack_unpack_round_trips_other_shapes() {
    // 奇数帧、非方形、单通道单帧、窄高。
    for (channels, frames, height, width) in
        [(3, 5, 4, 6), (1, 1, 2, 2), (2, 3, 6, 4), (4, 1, 8, 2)]
    {
        let latent = ramp(channels * frames * height * width);
        let rows = pack_video(&latent, channels, frames, height, width);
        assert_eq!(rows.len(), latent.len());
        assert_eq!(unpack_video(&rows, channels, frames, height, width), latent);
    }
    for (channels, stereo, frames) in [(4, 2, 3), (3, 2, 5), (1, 2, 1), (2, 2, 7)] {
        let latent = ramp(channels * stereo * frames);
        let rows = pack_audio(&latent, channels, stereo, frames);
        assert_eq!(rows.len(), latent.len());
        assert_eq!(unpack_audio(&rows, channels, stereo, frames), latent);
    }
}

#[test]
fn pack_audio_row_order_and_round_trip() {
    let latent = ramp(4 * 2 * 3);
    let rows = pack_audio(&latent, 4, 2, 3);
    assert_eq!(rows.len(), 24);
    // 侧 0、帧 0：通道 c → (c·2 + 0)·3 + 0 = 0, 6, 12, 18。
    assert_eq!(&rows[..4], &[0.0, 6.0, 12.0, 18.0]);
    // 侧 0、帧 1：1, 7, 13, 19。
    assert_eq!(&rows[4..8], &[1.0, 7.0, 13.0, 19.0]);
    // 侧 1 从帧 0 开始：(c·2 + 1)·3 + 0 = 3, 9, 15, 21。
    assert_eq!(&rows[12..16], &[3.0, 9.0, 15.0, 21.0]);
    assert_eq!(unpack_audio(&rows, 4, 2, 3), latent);
}

// ---------------------------------------------------------------------------
// 条件段布局：text → keyframe → reference → target audio → target video
// ---------------------------------------------------------------------------

/// 五段合成小例：text 5；目标视频 latent [4, 2, 2]（4 token）、目标音频 3
/// 帧；关键帧 {帧 0} 与 {帧 15}（FL2VA 首/尾帧）；参考：静图 4×4（span 1）、
/// 配对剪辑 {3 帧 2×2、音轨 207 帧}（span = max(207, 15) = 207）、纯音频
/// 4 帧（span 4）。
fn conditional_fixture() -> ConditionalLayout {
    let keyframes = [
        KeyframeShape {
            frame_index: 0,
            latent_frames: 1,
            audio_frames: 0,
        },
        KeyframeShape {
            frame_index: 15,
            latent_frames: 1,
            audio_frames: 0,
        },
    ];
    let references = [
        ReferenceShape::Picture {
            latent_height: 4,
            latent_width: 4,
        },
        ReferenceShape::Video {
            latent_frames: 3,
            latent_height: 2,
            latent_width: 2,
            audio_frames: 207,
        },
        ReferenceShape::Audio { audio_frames: 4 },
    ];
    ConditionalLayout::build(5, 4, 2, 2, 3, &keyframes, &references).unwrap()
}

#[test]
fn conditional_layout_five_segment_pin() {
    let layout = conditional_fixture();
    assert!(layout.has_conditions());
    assert_eq!(
        layout.segments,
        vec![
            ConditionSegment {
                kind: ConditionSegmentKind::Text,
                start: 0,
                end: 5
            },
            ConditionSegment {
                kind: ConditionSegmentKind::KeyframeVideo(0),
                start: 5,
                end: 6
            },
            ConditionSegment {
                kind: ConditionSegmentKind::KeyframeVideo(1),
                start: 6,
                end: 7
            },
            ConditionSegment {
                kind: ConditionSegmentKind::ReferenceVideo(0),
                start: 7,
                end: 11
            },
            ConditionSegment {
                kind: ConditionSegmentKind::ReferenceAudio(1),
                start: 11,
                end: 425
            },
            ConditionSegment {
                kind: ConditionSegmentKind::ReferenceVideo(1),
                start: 425,
                end: 428
            },
            ConditionSegment {
                kind: ConditionSegmentKind::ReferenceAudio(2),
                start: 428,
                end: 436
            },
            ConditionSegment {
                kind: ConditionSegmentKind::Audio,
                start: 436,
                end: 442
            },
            ConditionSegment {
                kind: ConditionSegmentKind::Video,
                start: 442,
                end: 446
            },
        ]
    );
    assert_eq!(layout.len(), 446);
    // 空音频的关键帧段被省略（仅视频行保留）。
    assert!(
        !layout
            .segments
            .iter()
            .any(|segment| matches!(segment.kind, ConditionSegmentKind::KeyframeAudio(_)))
    );
}

#[test]
fn conditional_layout_time_axis_pins() {
    let layout = conditional_fixture();
    // 游标：5 →（静图 span 1）→ 6 →（剪辑 span 207）→ 213 →（纯音频 4）→ 217。
    assert!((layout.positions[7][0] - 5.0).abs() < 1e-12, "静图起点");
    assert!(
        (layout.positions[11][0] - 6.0).abs() < 1e-12,
        "剪辑音轨起点"
    );
    assert!(
        (layout.positions[425][0] - 6.0).abs() < 1e-12,
        "剪辑视频与音轨共用起点"
    );
    assert!(
        (layout.positions[428][0] - 213.0).abs() < 1e-12,
        "纯音频起点"
    );
    assert!(
        (layout.positions[436][0] - 217.0).abs() < 1e-12,
        "目标音频起点"
    );
    assert!(
        (layout.positions[442][0] - 217.0).abs() < 1e-12,
        "目标视频起点"
    );
    // 关键帧锚在目标时间轴：cursor + (5/3)·frame_index。
    assert!((layout.positions[5][0] - 217.0).abs() < 1e-12, "关键帧 0");
    assert!(
        (layout.positions[6][0] - 242.0).abs() < 1e-12,
        "关键帧 15 = 217 + 25"
    );
    // 剪辑视频帧时间序列：6、6 + 5/3、6 + 25/3（(5/3)·[1, 4, 4][i]）。
    let clip = layout.segment(ConditionSegmentKind::ReferenceVideo(1));
    for (frame, &delta) in [0.0_f64, 5.0 / 3.0, 25.0 / 3.0].iter().enumerate() {
        assert!((layout.positions[clip.start + frame][0] - (6.0 + delta)).abs() < 1e-12);
    }
    // 剪辑音轨逐帧 +1（0..207）。
    let soundtrack = layout.segment(ConditionSegmentKind::ReferenceAudio(1));
    for frame in [0usize, 100, 206] {
        assert!(
            (layout.positions[soundtrack.start + frame][0] - (6.0 + frame as f64)).abs() < 1e-12
        );
    }
    // 目标视频帧时间序列（(5/3)·[1, 4, 4, 4][i] 累计）。
    let video = layout.segment(ConditionSegmentKind::Video);
    let expected = [217.0, 217.0 + 5.0 / 3.0, 217.0 + 25.0 / 3.0, 217.0 + 15.0];
    for (frame, &time) in expected.iter().enumerate() {
        assert!((layout.positions[video.start + frame][0] - time).abs() < 1e-12);
    }
    // 静图独立网格：4×4 → 2×2 patch，高/宽轴均 [0, 16]。
    let picture = layout.segment(ConditionSegmentKind::ReferenceVideo(0));
    let heights: Vec<f64> = layout.positions[picture.start..picture.end]
        .iter()
        .map(|p| p[1])
        .collect();
    let widths: Vec<f64> = layout.positions[picture.start..picture.end]
        .iter()
        .map(|p| p[2])
        .collect();
    assert_eq!(heights, vec![0.0, 0.0, 16.0, 16.0]);
    assert_eq!(widths, vec![0.0, 16.0, 0.0, 16.0]);
    // 关键帧行用目标网格轴（2×2 → 全 0）。
    for index in 5..7 {
        assert_eq!(layout.positions[index][1], 0.0);
        assert_eq!(layout.positions[index][2], 0.0);
    }
}

#[test]
fn conditional_modulation_rows_pin() {
    let layout = conditional_fixture();
    let ts = ConditionalStepTimesteps::build(0.7, 12.0, 3.0);
    // values = [0.3, audio_t, 0.999, 1.0] → 索引 (0, 1, 2, 3)：
    // 文本/目标视频 0、目标音频 1、条件视频 2、条件音频 3。
    assert_eq!(
        (ts.video, ts.audio, ts.condition_video, ts.condition_audio),
        (0, 1, 2, 3)
    );
    let rows = layout.modulation_rows(&ts);
    assert_eq!(rows.len(), 446);
    let mut expected = Vec::new();
    // Modality 序：Video=0、Text=1、Audio=2。
    for (count, row) in [
        (5, 1usize), // Text → 0×3 + 1
        (1, 6),      // KeyframeVideo(0) → 2×3 + 0
        (1, 6),      // KeyframeVideo(1)
        (4, 6),      // 静图 ReferenceVideo(0)
        (414, 11),   // 剪辑音轨 ReferenceAudio(1) → 3×3 + 2
        (3, 6),      // 剪辑视频 ReferenceVideo(1)
        (8, 11),     // 纯音频 ReferenceAudio(2)
        (6, 5),      // 目标 Audio → 1×3 + 2
        (4, 0),      // 目标 Video → 0×3 + 0
    ] {
        expected.extend(std::iter::repeat(row).take(count));
    }
    assert_eq!(rows, expected);
}

#[test]
fn conditional_reference_grid_rejects_odd() {
    let references = [
        ReferenceShape::Picture {
            latent_height: 4,
            latent_width: 3,
        },
        ReferenceShape::Video {
            latent_frames: 2,
            latent_height: 5,
            latent_width: 4,
            audio_frames: 1,
        },
    ];
    for reference in references {
        let error = ConditionalLayout::build(3, 2, 4, 4, 1, &[], std::slice::from_ref(&reference))
            .unwrap_err();
        assert_eq!(error.kind(), Kind::Shape);
        assert!(error.shape_of().is_some());
    }
}
