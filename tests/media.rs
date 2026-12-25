//! 素材模块：probe/解复用/封装参数数组逐字固定值、24 fps 时间戳映射
//! 边界、有界队列语义、probe 验证纯函数、工具缺失错误文案。
//!
//! 约定：examples 引用的 `media/*` 为占位路径，纯函数测试使用合成输入；
//! 若本机有 FFmpeg/FFprobe，则用 lavfi 生成小文件执行 probe 与封装端到端测试。

use std::path::{Path, PathBuf};

use v100h3rt::error::Kind;
use v100h3rt::media::demux::{
    AudioDemux, VideoDemux, duration_to_frames, probe_args, probe_media, reference_frames,
    ts_to_frame,
};
use v100h3rt::media::mux::{
    MuxPlan, Muxer, PcmChunk, ProbeExpectation, VideoChunk, validate_probe,
};
use v100h3rt::media::tool::FfmpegTool;
use v100h3rt::pipeline::Grid;

fn dir(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("v100h3rt-media-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn ffmpeg_available() -> bool {
    for bin in ["ffmpeg", "ffprobe"] {
        if std::process::Command::new(bin)
            .arg("-version")
            .output()
            .is_err()
        {
            return false;
        }
    }
    true
}

// ============================================================
// 参数数组固定值（纯构造）
// ============================================================

#[test]
fn probe_args_pin() {
    let input = Path::new("/tmp/a/b.mp4");
    assert_eq!(
        probe_args(input),
        vec![
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "/tmp/a/b.mp4",
        ]
    );
}

#[test]
fn video_demux_args_pin_video() {
    // 视频：24 fps 重采样 + 拉伸到目标画布 + rgb24 raw。
    let plan = VideoDemux {
        input: PathBuf::from("media/motion.mp4"),
        out: PathBuf::from("/tmp/out.raw"),
        width: 1344,
        height: 768,
        max_frames: 124,
        still: false,
        cover: false,
    };
    assert_eq!(
        plan.args(),
        vec![
            "-v",
            "error",
            "-y",
            "-i",
            "media/motion.mp4",
            "-frames:v",
            "124",
            "-vf",
            "fps=24,scale=1344x768:flags=bicubic",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "/tmp/out.raw",
        ]
    );
    assert_eq!(plan.frame_bytes(), 1344 * 768 * 3);
    assert_eq!(plan.raw_bytes(124), 124 * 1344 * 768 * 3);
}

#[test]
fn video_demux_args_pin_video_unlimited() {
    // max_frames = 0：不限制帧数（不出 -frames:v）。
    let plan = VideoDemux {
        input: PathBuf::from("media/motion.mp4"),
        out: PathBuf::from("/tmp/out.raw"),
        width: 64,
        height: 64,
        max_frames: 0,
        still: false,
        cover: false,
    };
    assert_eq!(
        plan.args(),
        vec![
            "-v",
            "error",
            "-y",
            "-i",
            "media/motion.mp4",
            "-vf",
            "fps=24,scale=64x64:flags=bicubic",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "/tmp/out.raw",
        ]
    );
}

#[test]
fn video_demux_args_pin_still_stretch() {
    // 静图（首帧/参考）：单帧、直接拉伸、无 fps 重采样。
    let plan = VideoDemux {
        input: PathBuf::from("media/start.png"),
        out: PathBuf::from("/tmp/out.raw"),
        width: 1344,
        height: 768,
        max_frames: 1,
        still: true,
        cover: false,
    };
    assert_eq!(
        plan.args(),
        vec![
            "-v",
            "error",
            "-y",
            "-i",
            "media/start.png",
            "-frames:v",
            "1",
            "-vf",
            "scale=1344x768:flags=bicubic",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "/tmp/out.raw",
        ]
    );
}

#[test]
fn video_demux_args_pin_still_cover() {
    // 静图（尾帧）：等比覆盖 + 居中裁切。
    let plan = VideoDemux {
        input: PathBuf::from("media/end.png"),
        out: PathBuf::from("/tmp/out.raw"),
        width: 1344,
        height: 768,
        max_frames: 1,
        still: true,
        cover: true,
    };
    assert_eq!(
        plan.args(),
        vec![
            "-v",
            "error",
            "-y",
            "-i",
            "media/end.png",
            "-frames:v",
            "1",
            "-vf",
            "scale=1344x768:force_original_aspect_ratio=increase:flags=bicubic,crop=1344:768",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "/tmp/out.raw",
        ]
    );
}

#[test]
fn audio_demux_args_pin() {
    // 音频：32 kHz 双声道 s16le；±样本上限。
    let unlimited = AudioDemux {
        input: PathBuf::from("media/voice.wav"),
        out: PathBuf::from("/tmp/out.pcm"),
        max_samples: 0,
    };
    assert_eq!(
        unlimited.args(),
        vec![
            "-v",
            "error",
            "-y",
            "-i",
            "media/voice.wav",
            "-vn",
            "-ac",
            "2",
            "-ar",
            "32000",
            "-f",
            "s16le",
            "/tmp/out.pcm",
        ]
    );
    let capped = AudioDemux {
        input: PathBuf::from("media/voice.wav"),
        out: PathBuf::from("/tmp/out.pcm"),
        max_samples: 16_000,
    };
    assert_eq!(
        capped.args(),
        vec![
            "-v",
            "error",
            "-y",
            "-i",
            "media/voice.wav",
            "-vn",
            "-ac",
            "2",
            "-ar",
            "32000",
            "-af",
            "atrim=end_sample=16000",
            "-f",
            "s16le",
            "/tmp/out.pcm",
        ]
    );
    assert_eq!(unlimited.raw_bytes(32_000), 32_000 * 2 * 2);
}

// ============================================================
// 时间戳 → 24 fps 帧索引映射
// ============================================================

#[test]
fn ts_to_frame_pins() {
    // $\lfloor ts \cdot 24 \rfloor$；负/非有限夹回 0。
    assert_eq!(ts_to_frame(0.0), 0);
    assert_eq!(ts_to_frame(-1.0), 0);
    assert_eq!(ts_to_frame(f64::NAN), 0);
    assert_eq!(ts_to_frame(f64::INFINITY), 0);
    assert_eq!(ts_to_frame(0.25), 6);
    assert_eq!(ts_to_frame(1.0), 24);
    assert_eq!(ts_to_frame(1.999), 47); // 47.976 → 47
    assert_eq!(ts_to_frame(2.0), 48);
    // 浮点误差：0.25 秒在 f64 下略偏，须仍映射到 6。
    assert_eq!(ts_to_frame(0.25_f64 * 1.0000000001), 6);
}

#[test]
fn duration_to_frames_pins() {
    // 非整除时长向上对齐 $\lceil d \cdot 24 \rceil$。
    assert_eq!(duration_to_frames(0.0), 0);
    assert_eq!(duration_to_frames(-0.5), 0);
    assert_eq!(duration_to_frames(f64::NAN), 0);
    assert_eq!(duration_to_frames(1.0), 24);
    assert_eq!(duration_to_frames(0.5), 12);
    assert_eq!(duration_to_frames(1.04), 25); // 24.96 → 25
    assert_eq!(duration_to_frames(25.0 / 24.0), 25); // 浮点误差容差内仍取整帧
    assert_eq!(duration_to_frames(2.0), 48);
}

#[test]
fn reference_frames_clamps_to_target_then_down_aligns() {
    // $F=124$（1344×768/120）：先限制目标长度，再向下对齐 $17k+5$。
    let grid = Grid::target(1344, 768, 120).unwrap();
    // 10 秒 = 240 帧 → 限制 124 → 124（已是 17×7+5）。
    assert_eq!(reference_frames(&grid, 10.0).unwrap(), 124);
    // 5 秒 = 120 帧 → 向下对齐 107 = 17×6+5。
    assert_eq!(reference_frames(&grid, 5.0).unwrap(), 107);
    // 0.2 秒 = 4.8 → 25? 不：$\lceil 4.8 \rceil = 5$ → 5。
    assert_eq!(reference_frames(&grid, 0.2).unwrap(), 5);
    // 0.1 秒 = 2.4 → $\lceil 2.4 \rceil = 3$ < 5 → 报错。
    let error = reference_frames(&grid, 0.1).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert!(error.to_string().contains("5 帧"));
    // 0 时长 → 0 帧 → 报错。
    assert!(reference_frames(&grid, 0.0).is_err());
}

// ============================================================
// 封装参数数组与队列
// ============================================================

#[test]
fn mux_plan_args_pin() {
    let plan = MuxPlan {
        video_raw: PathBuf::from("/tmp/v.raw"),
        pcm_raw: PathBuf::from("/tmp/a.pcm"),
        width: 1344,
        height: 768,
        frames: 124,
        samples: 6_624_000,
        out_mp4: PathBuf::from("/tmp/out.mp4"),
        out_wav: Some(PathBuf::from("/tmp/out.wav")),
    };
    assert_eq!(
        plan.mp4_args(),
        vec![
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1344x768",
            "-r",
            "24",
            "-i",
            "/tmp/v.raw",
            "-f",
            "s16le",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-i",
            "/tmp/a.pcm",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-f",
            "mp4",
            "/tmp/out.mp4",
        ]
    );
    assert_eq!(
        plan.wav_args(Path::new("/tmp/out.wav")),
        vec![
            "-v",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-i",
            "/tmp/a.pcm",
            "-c",
            "copy",
            "-f",
            "wav",
            "/tmp/out.wav",
        ]
    );
}

#[test]
fn media_queues_are_bounded_and_reject() {
    let mut muxer = Muxer::new(
        FfmpegTool::default_paths(),
        2, // 视频容量
        1, // PCM 容量
        32,
        32,
    )
    .unwrap();
    muxer
        .push_video(VideoChunk {
            index: 0,
            bytes: vec![0u8; 32 * 32 * 3],
        })
        .unwrap();
    muxer
        .push_video(VideoChunk {
            index: 1,
            bytes: vec![0u8; 32 * 32 * 3],
        })
        .unwrap();
    // 视频队列满 → 报错（不丢帧）。
    let error = muxer
        .push_video(VideoChunk {
            index: 2,
            bytes: vec![0u8; 32 * 32 * 3],
        })
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Other);
    assert_eq!(muxer.video_len(), 2);
    // PCM 队列容量 1。
    muxer
        .push_pcm(PcmChunk {
            start_sample: 0,
            bytes: vec![0u8; 8],
        })
        .unwrap();
    assert!(
        muxer
            .push_pcm(PcmChunk {
                start_sample: 2,
                bytes: vec![0u8; 8]
            })
            .is_err()
    );
    assert_eq!(muxer.pcm_len(), 1);
    // 容量必须为正。
    assert!(Muxer::new(FfmpegTool::default_paths(), 0, 1, 32, 32).is_err());
    assert!(Muxer::new(FfmpegTool::default_paths(), 1, 0, 32, 32).is_err());
}

fn probe_json(
    frames: usize,
    width: usize,
    height: usize,
    rate: &str,
    audio_rate: u64,
    channels: u64,
    audio_duration: f64,
) -> String {
    let video = format!(
        r#"{{"codec_type":"video","width":{width},"height":{height},"nb_frames":"{frames}","r_frame_rate":"{rate}"}}"#
    );
    let audio = format!(
        r#"{{"codec_type":"audio","sample_rate":"{audio_rate}","channels":{channels},"duration":{audio_duration}}}"#
    );
    format!(r#"{{"streams":[{video},{audio}],"format":{{"duration":{audio_duration}}}}}"#)
}

#[test]
fn validate_probe_happy_path() {
    // 12 帧 32×32 @24fps + 32 kHz 双声道 0.5 秒（16000 样本）。
    let json = probe_json(12, 32, 32, "24/1", 32_000, 2, 0.5);
    let report = validate_probe(
        &json,
        &ProbeExpectation {
            frames: 12,
            width: 32,
            height: 32,
            samples: 16_000,
            audio_tolerance_secs: 0.25,
        },
    )
    .unwrap();
    assert_eq!(report.video_frames, 12);
    assert_eq!(report.video_rate, (24, 1));
    assert_eq!(report.audio_rate, 32_000);
    assert_eq!(report.audio_channels, 2);
    assert!((report.audio_duration - 0.5).abs() < 1e-9);
}

#[test]
fn validate_probe_negative_cases() {
    let expectation = ProbeExpectation {
        frames: 12,
        width: 32,
        height: 32,
        samples: 16_000,
        audio_tolerance_secs: 0.25,
    };
    // 帧数不符。
    let error = validate_probe(
        &probe_json(11, 32, 32, "24/1", 32_000, 2, 0.5),
        &expectation,
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.to_string().contains("帧数 11"));
    // 画布不符。
    assert!(
        validate_probe(
            &probe_json(12, 64, 32, "24/1", 32_000, 2, 0.5),
            &expectation
        )
        .is_err()
    );
    // 帧率不是 24/1。
    assert!(
        validate_probe(
            &probe_json(12, 32, 32, "25/1", 32_000, 2, 0.5),
            &expectation
        )
        .is_err()
    );
    // 采样率不符。
    assert!(
        validate_probe(
            &probe_json(12, 32, 32, "24/1", 44_100, 2, 0.5),
            &expectation
        )
        .is_err()
    );
    // 声道不符。
    assert!(
        validate_probe(
            &probe_json(12, 32, 32, "24/1", 32_000, 1, 0.5),
            &expectation
        )
        .is_err()
    );
    // 音轨时长超容差（期望 0.5 秒，实际 2 秒）。
    let error = validate_probe(
        &probe_json(12, 32, 32, "24/1", 32_000, 2, 2.0),
        &expectation,
    )
    .unwrap_err();
    assert!(error.to_string().contains("音轨时长"));
    // 容差内通过（AAC priming 等）。
    assert!(
        validate_probe(
            &probe_json(12, 32, 32, "24/1", 32_000, 2, 0.54),
            &expectation
        )
        .is_ok()
    );
    // 缺音频流。
    let no_audio = r#"{"streams":[{"codec_type":"video","width":32,"height":32,"nb_frames":"12","r_frame_rate":"24/1"}]}"#;
    assert!(validate_probe(no_audio, &expectation).is_err());
    // JSON 损坏。
    assert!(validate_probe("not json", &expectation).is_err());
}

#[test]
fn missing_ffmpeg_reports_tool_missing() {
    let tool = FfmpegTool::with_paths(
        "/nonexistent-dir/ffmpeg-absent",
        "/nonexistent-dir/ffprobe-absent",
    );
    let error = tool.check().unwrap_err();
    assert_eq!(error.kind(), Kind::Io);
    assert!(
        error.to_string().contains("工具缺失"),
        "错误文案须含「工具缺失」：{error}"
    );
    // run 同样报「工具缺失」（不 panic）。
    let error = tool.run_ffmpeg(&["-version".to_owned()]).unwrap_err();
    assert!(error.to_string().contains("工具缺失"));
    let error = tool
        .run_ffprobe(&probe_args(Path::new("x.mp4")))
        .unwrap_err();
    assert!(error.to_string().contains("工具缺失"));
}

// ============================================================
// 真实 FFmpeg 端到端（可用性门控；缺失时上面的错误路径已覆盖）
// ============================================================

/// lavfi 自生成 12 帧 32×32 @24fps + 0.5 秒 32 kHz 双声道正弦的小 MP4。
fn make_fixture(dir: &Path) -> PathBuf {
    let tool = FfmpegTool::default_paths();
    let out = dir.join("fixture.mp4");
    let args = vec![
        "-v".to_owned(),
        "error".to_owned(),
        "-y".to_owned(),
        "-f".to_owned(),
        "lavfi".to_owned(),
        "-i".to_owned(),
        "color=c=gray:s=32x32:r=24:d=0.5".to_owned(),
        "-f".to_owned(),
        "lavfi".to_owned(),
        "-i".to_owned(),
        "sine=frequency=440:sample_rate=32000:duration=0.5".to_owned(),
        "-ac".to_owned(),
        "2".to_owned(),
        "-c:v".to_owned(),
        "libx264".to_owned(),
        "-preset".to_owned(),
        "veryfast".to_owned(),
        "-pix_fmt".to_owned(),
        "yuv420p".to_owned(),
        "-c:a".to_owned(),
        "aac".to_owned(),
        "-shortest".to_owned(),
        out.display().to_string(),
    ];
    tool.run_ffmpeg(&args).unwrap();
    out
}

#[test]
fn e2e_probe_media_with_real_ffmpeg() {
    if !ffmpeg_available() {
        eprintln!("skip：本机无 ffmpeg/ffprobe（错误路径已在 missing_ffmpeg 测试固定值）");
        return;
    }
    let dir = dir("probe");
    let file = make_fixture(&dir);
    let probe = probe_media(&FfmpegTool::default_paths(), &file).unwrap();
    assert!(probe.is_video && probe.is_audio);
    assert_eq!((probe.width, probe.height), (32, 32));
    assert_eq!(probe.sample_rate, 32_000);
    assert_eq!(probe.channels, 2);
    // 时长 0.5 秒（容器容差内）。
    assert!((probe.duration_secs - 0.5).abs() < 0.1, "时长 {probe:?}");
}

#[test]
fn e2e_demux_video_and_audio() {
    if !ffmpeg_available() {
        eprintln!("skip：本机无 ffmpeg/ffprobe");
        return;
    }
    let dir = dir("demux");
    let fixture = make_fixture(&dir);
    let tool = FfmpegTool::default_paths();
    // 视频解复用：12 帧 32×32 rgb24。
    let video_out = dir.join("video.raw");
    let video = VideoDemux {
        input: fixture.clone(),
        out: video_out.clone(),
        width: 32,
        height: 32,
        max_frames: 12,
        still: false,
        cover: false,
    };
    tool.run_ffmpeg(&video.args()).unwrap();
    let bytes = std::fs::read(&video_out).unwrap();
    assert_eq!(bytes.len(), 12 * 32 * 32 * 3);
    // 静图解复用：单帧（cover 居中裁切）。
    let still_out = dir.join("still.raw");
    let still = VideoDemux {
        input: fixture.clone(),
        out: still_out.clone(),
        width: 16,
        height: 16,
        max_frames: 1,
        still: true,
        cover: true,
    };
    tool.run_ffmpeg(&still.args()).unwrap();
    assert_eq!(std::fs::read(&still_out).unwrap().len(), 16 * 16 * 3);
    // 音频解复用：≤ 16000 样本/声道 s16le。
    let pcm_out = dir.join("pcm.raw");
    let audio = AudioDemux {
        input: fixture,
        out: pcm_out.clone(),
        max_samples: 16_000,
    };
    tool.run_ffmpeg(&audio.args()).unwrap();
    let pcm = std::fs::read(&pcm_out).unwrap();
    assert_eq!(pcm.len() % 4, 0);
    let samples = pcm.len() / 4;
    assert!(samples <= 16_000 && samples > 0, "样本 {samples}");
}

#[test]
fn e2e_mux_roundtrip_and_failure_cleans_temp() {
    if !ffmpeg_available() {
        eprintln!("skip：本机无 ffmpeg/ffprobe");
        return;
    }
    let tool = FfmpegTool::default_paths();
    let base = dir("mux");

    // 帧字节：12 帧 32×32 灰度（每帧 3072 字节，全 0x80）。
    let frame = vec![0x80u8; 32 * 32 * 3];
    let plan = MuxPlan {
        video_raw: base.join("v.raw"),
        pcm_raw: base.join("a.pcm"),
        width: 32,
        height: 32,
        frames: 12,
        samples: 16_000,
        out_mp4: base.join("out.mp4"),
        out_wav: Some(base.join("out.wav")),
    };
    let mut muxer = Muxer::new(tool.clone(), 16, 4, 32, 32).unwrap();
    for index in 0..12 {
        muxer
            .push_video(VideoChunk {
                index,
                bytes: frame.clone(),
            })
            .unwrap();
    }
    // 16000 样本分 4 段（每段 4000 样本 = 16000 字节）。
    for start in [0usize, 4000, 8000, 12000] {
        let mut bytes = Vec::with_capacity(4000 * 4);
        for _ in 0..4000 {
            bytes.extend_from_slice(&[0u8, 0, 0, 0]);
        }
        muxer
            .push_pcm(PcmChunk {
                start_sample: start,
                bytes,
            })
            .unwrap();
    }
    let report = muxer.run(&plan).unwrap();
    assert_eq!(report.frames, 12);
    assert_eq!(report.samples, 16_000);
    assert_eq!(report.probe.video_frames, 12);
    assert_eq!(report.probe.video_rate, (24, 1));
    assert!(plan.out_mp4.is_file(), "MP4 成品不存在");
    assert!(plan.out_wav.as_ref().unwrap().is_file(), "WAV 成品不存在");
    // 成品 probe 与计划一致。
    let probe = probe_media(&tool, &plan.out_mp4).unwrap();
    assert_eq!((probe.width, probe.height), (32, 32));
    assert!(probe.is_video && probe.is_audio);
    // 临时流已清理。
    assert!(!plan.video_raw.exists());
    assert!(!plan.pcm_raw.exists());
    assert!(
        !base
            .join(format!("out.mp4.tmp.{}", std::process::id()))
            .exists()
    );

    // 失败路径：已有成品不动、临时文件清理。
    let dir2 = dir("mux-fail");
    let out2 = dir2.join("out.mp4");
    std::fs::write(&out2, b"sentinel-existing").unwrap();
    let plan2 = MuxPlan {
        video_raw: dir2.join("v.raw"),
        pcm_raw: dir2.join("a.pcm"),
        width: 32,
        height: 32,
        frames: 12,
        samples: 16_000,
        out_mp4: out2.clone(),
        out_wav: None,
    };
    let mut muxer2 = Muxer::new(tool, 16, 4, 32, 32).unwrap();
    // 只 push 11 帧 → drain 校验失败（封装前）。
    for index in 0..11 {
        muxer2
            .push_video(VideoChunk {
                index,
                bytes: frame.clone(),
            })
            .unwrap();
    }
    for (start, count) in [(0usize, 8000), (8000, 8000)] {
        let mut bytes = Vec::with_capacity(count * 4);
        for _ in 0..count {
            bytes.extend_from_slice(&[0u8, 0, 0, 0]);
        }
        muxer2
            .push_pcm(PcmChunk {
                start_sample: start,
                bytes,
            })
            .unwrap();
    }
    let error = muxer2.run(&plan2).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert!(error.to_string().contains("11 帧"));
    // 已有成品不被覆盖。
    assert_eq!(std::fs::read(&out2).unwrap(), b"sentinel-existing");
    // 本次临时流已清理。
    assert!(!plan2.video_raw.exists());
    assert!(!plan2.pcm_raw.exists());
}

#[test]
fn e2e_mux_short_audio_does_not_truncate_video() {
    if !ffmpeg_available() {
        eprintln!("skip：本机无 ffmpeg/ffprobe");
        return;
    }
    let tool = FfmpegTool::default_paths();
    let base = dir("mux-short-audio");
    let frame = vec![0x80u8; 32 * 32 * 3];
    // 回归固定值：视频 12 帧（0.5 秒）但音频只有 200 样本（6.25 毫秒）—
    // 对应 pipeline stub 场景（tiny 音频解码率 8 远小于生产 800）。
    // MP4 必须保留全部 12 帧视频，短音频不得截断视频。
    let plan = MuxPlan {
        video_raw: base.join("v.raw"),
        pcm_raw: base.join("a.pcm"),
        width: 32,
        height: 32,
        frames: 12,
        samples: 200,
        out_mp4: base.join("out.mp4"),
        out_wav: None,
    };
    let mut muxer = Muxer::new(tool, 16, 4, 32, 32).unwrap();
    for index in 0..12 {
        muxer
            .push_video(VideoChunk {
                index,
                bytes: frame.clone(),
            })
            .unwrap();
    }
    let mut bytes = Vec::with_capacity(200 * 4);
    for _ in 0..200 {
        bytes.extend_from_slice(&[0u8, 0, 0, 0]);
    }
    muxer
        .push_pcm(PcmChunk {
            start_sample: 0,
            bytes,
        })
        .unwrap();
    let report = muxer.run(&plan).unwrap();
    assert_eq!(report.probe.video_frames, 12, "短音频不得截断视频");
    assert_eq!(report.probe.video_rate, (24, 1));
    assert_eq!(report.probe.audio_rate, 32_000);
    assert_eq!(report.probe.audio_channels, 2);
    // 音轨长度 ≈ 200/32000 秒（容差内，AAC 编码 priming 向上取帧）。
    assert!((report.probe.audio_duration - 200.0 / 32_000.0).abs() < 0.25);
    assert!(plan.out_mp4.is_file());
    // 临时流已清理。
    assert!(!plan.video_raw.exists());
    assert!(!plan.pcm_raw.exists());
}
