//! io 与 CLI 接线（主机侧，默认构建）。
//!
//! 助手自含（不依赖 tests/common）：手工拼标准 4 字节头长 safetensors；
//! 取值全部落在 −4.5..4.5 的 0.25 网格，F32/BF16/FP16 均可精确表示，
//! 避免舍入争议。CLI 用例直接跑 `CARGO_BIN_EXE_v100h3rt`。
//!
//! GPU 实跑采样链路待在目标机验证。

use std::fs::File;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use v100h3rt::error::Kind;
use v100h3rt::io::{Request, write_output};
use v100h3rt::weights::header::{DType, Index};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/dit_tiny.safetensors"
);

/// 每个测试独立子目录，避免并行测试互相看见文件。
fn dir(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("v100h3rt-io-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    path
}

/// 值：−4.5..4.5、0.25 网格，F32/BF16/FP16 都可精确表示。
fn value(row: usize, col: usize) -> f32 {
    (((row * 7 + col) % 37) as f32 - 18.0) * 0.25
}

fn grid(n: usize) -> Vec<f32> {
    (0..n).map(|i| value(i, (i * 3) % 7)).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// 精确 FP16 位模式（纯位运算，只用于可精确表示的值，不经被测模块的舍入路径）。
fn f16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &x in values {
        let bits = x.to_bits();
        assert_eq!(bits & 0x1FFF, 0, "{x} 不可被 FP16 精确表示");
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = (bits >> 23) & 0xFF;
        let bits16 = if exp == 0 {
            sign
        } else {
            let e16 = exp as i32 - 112;
            assert!((1..=30).contains(&e16), "{x} 超出 FP16 正规范围");
            sign | ((e16 as u16) << 10) | (((bits & 0x7F_FFFF) >> 13) as u16)
        };
        out.extend_from_slice(&bits16.to_le_bytes());
    }
    out
}

/// 精确 BF16 位模式（取高位 16 位，只用于可精确表示的值）。
fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &x in values {
        let bits = x.to_bits();
        assert_eq!(bits & 0xFFFF, 0, "{x} 不可被 BF16 精确表示");
        out.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
    }
    out
}

/// 请求张量规格：键、dtype 名、形状、数据字节（data_offsets 按顺序排布）。
struct TensorSpec {
    key: &'static str,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn ts(key: &'static str, dtype: &'static str, shape: &[usize], data: Vec<u8>) -> TensorSpec {
    TensorSpec {
        key,
        dtype,
        shape: shape.to_vec(),
        data,
    }
}

/// 写标准 4 字节头长 safetensors（JSON 手工拼，metadata 可为空）。
fn write_safetensors(
    dir: &Path,
    name: &str,
    tensors: &[TensorSpec],
    metadata: &[(&str, &str)],
) -> PathBuf {
    let mut entries = Vec::new();
    let mut offset = 0usize;
    for tensor in tensors {
        let dims = tensor
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{dims}],\"data_offsets\":[{offset},{}]}}",
            tensor.key,
            tensor.dtype,
            offset + tensor.data.len()
        ));
        offset += tensor.data.len();
    }
    let mut header = entries.join(",");
    if !metadata.is_empty() {
        let meta = metadata
            .iter()
            .map(|(key, value)| format!("\"{key}\":\"{value}\""))
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(",\"__metadata__\":{{{meta}}}"));
    }
    let header = format!("{{{header}}}");
    let mut bytes = (header.len() as u32).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    for tensor in tensors {
        bytes.extend_from_slice(&tensor.data);
    }
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// 合法 request：context [1,3,4] F32、video [1,2,2,2,2] F16、audio [1,4,2,3] BF16。
fn default_tensors() -> Vec<TensorSpec> {
    vec![
        ts("input.context", "F32", &[1, 3, 4], f32_bytes(&grid(12))),
        ts("input.video", "F16", &[1, 2, 2, 2, 2], f16_bytes(&grid(16))),
        ts("input.audio", "BF16", &[1, 4, 2, 3], bf16_bytes(&grid(24))),
    ]
}

const META: &[(&str, &str)] = &[("shift_video", "12"), ("shift_audio", "3")];

fn expect_read_error(path: &Path, kind: Kind, key: &str, needle: &str) {
    let error = read_error(path);
    assert_eq!(error.kind(), kind, "应报 {kind:?}，且消息含 {needle:?}");
    assert_eq!(error.key(), Some(key), "错误应带键名 {key}");
    assert!(error.path().is_some(), "错误应带路径");
    assert!(
        error.to_string().contains(needle),
        "消息应含 {needle:?}，实际：{error}"
    );
}

/// 预期读取失败时取出错误（Request 为冻结结构，不依赖 Debug）。
fn read_error(path: &Path) -> v100h3rt::error::Error {
    match Request::read(path) {
        Ok(_) => panic!("预期读取失败：{path:?}"),
        Err(error) => error,
    }
}

#[test]
fn request_read_roundtrip() {
    let dir = dir("roundtrip");
    let path = write_safetensors(&dir, "request.safetensors", &default_tensors(), META);
    let request = Request::read(&path).unwrap();
    assert_eq!(request.context, grid(12), "F32 应逐位还原");
    assert_eq!(request.video, grid(16), "F16 解码还原");
    assert_eq!(request.audio, grid(24), "BF16 解码还原");
    assert_eq!(request.video_shape, [2, 2, 2, 2]);
    assert_eq!(request.audio_shape, [4, 2, 3]);
    assert_eq!(request.shift_video, 12.0);
    assert_eq!(request.shift_audio, 3.0);
}

#[test]
fn request_read_missing_audio() {
    let dir = dir("missing-audio");
    let tensors = default_tensors();
    let path = write_safetensors(&dir, "request.safetensors", &tensors[..2], META);
    expect_read_error(&path, Kind::MissingKey, "input.audio", "缺少");
}

#[test]
fn request_read_bad_batch_dim() {
    let dir = dir("bad-batch");
    let mut tensors = default_tensors();
    tensors[0] = ts("input.context", "F32", &[2, 3, 4], f32_bytes(&grid(24)));
    let path = write_safetensors(&dir, "request.safetensors", &tensors, META);
    expect_read_error(&path, Kind::Shape, "input.context", "batch 维");
}

#[test]
fn request_read_zero_dim() {
    let dir = dir("zero-dim");
    let mut tensors = default_tensors();
    tensors[1] = ts("input.video", "F16", &[1, 2, 0, 2, 2], f16_bytes(&[]));
    let path = write_safetensors(&dir, "request.safetensors", &tensors, META);
    expect_read_error(&path, Kind::Shape, "input.video", "为正");
}

#[test]
fn request_read_bad_audio_side() {
    let dir = dir("bad-side");
    let mut tensors = default_tensors();
    tensors[2] = ts("input.audio", "BF16", &[1, 4, 3, 3], bf16_bytes(&grid(36)));
    let path = write_safetensors(&dir, "request.safetensors", &tensors, META);
    expect_read_error(&path, Kind::Shape, "input.audio", "声道侧");
}

#[test]
fn request_read_missing_metadata() {
    let dir = dir("no-metadata");
    let path = write_safetensors(&dir, "request.safetensors", &default_tensors(), &[]);
    expect_read_error(&path, Kind::Header, "shift_video", "缺少");
}

#[test]
fn request_read_missing_shift() {
    let dir = dir("missing-shift");
    let path = write_safetensors(
        &dir,
        "request.safetensors",
        &default_tensors(),
        &[("shift_audio", "3")],
    );
    expect_read_error(&path, Kind::Header, "shift_video", "缺少");
}

#[test]
fn request_read_unparsable_shift() {
    let dir = dir("bad-shift");
    let path = write_safetensors(
        &dir,
        "request.safetensors",
        &default_tensors(),
        &[("shift_video", "abc"), ("shift_audio", "3")],
    );
    expect_read_error(&path, Kind::Header, "shift_video", "不可解析");
}

#[test]
fn request_read_non_finite_shift() {
    let dir = dir("inf-shift");
    let path = write_safetensors(
        &dir,
        "request.safetensors",
        &default_tensors(),
        &[("shift_video", "inf"), ("shift_audio", "3")],
    );
    expect_read_error(&path, Kind::Header, "shift_video", "有限");
}

#[test]
fn request_read_non_positive_shift() {
    for (name, shift) in [("zero-shift", "0"), ("neg-shift", "-2")] {
        let dir = dir(name);
        let path = write_safetensors(
            &dir,
            "request.safetensors",
            &default_tensors(),
            &[("shift_video", shift), ("shift_audio", "3")],
        );
        expect_read_error(&path, Kind::Header, "shift_video", "正数");
    }
}

#[test]
fn request_read_truncated_data() {
    let dir = dir("truncated");
    let path = write_safetensors(&dir, "request.safetensors", &default_tensors(), META);
    let bytes = std::fs::read(&path).unwrap();
    let header_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    // context 48 字节完整；video 登记 32 字节只留 8 字节 → 区间越出数据区。
    let keep = 4 + header_len + 48 + 8;
    // macOS 上只读 fd 不能 set_len，须以写模式打开。
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(keep as u64)
        .unwrap();
    expect_read_error(&path, Kind::Tensor, "input.video", "超出数据区");
}

#[test]
fn request_read_non_finite_values() {
    let dir = dir("nan-values");
    let mut values = grid(12);
    values[3] = f32::NAN;
    let mut tensors = default_tensors();
    tensors[0] = ts("input.context", "F32", &[1, 3, 4], f32_bytes(&values));
    let path = write_safetensors(&dir, "request.safetensors", &tensors, META);
    expect_read_error(&path, Kind::Tensor, "input.context", "非有限");
}

#[test]
fn write_output_roundtrip() {
    let dir = dir("write-roundtrip");
    let out = dir.join("result.safetensors");
    let video = grid(8);
    let audio = grid(24);
    write_output(&out, &video, [1, 2, 2, 2], &audio, [4, 2, 3], 3, 12.0, 3.0).unwrap();

    let index = Index::open(&out).unwrap();
    let video_info = index.get("latent.video").expect("latent.video 键");
    assert_eq!(video_info.dtype, DType::F32);
    assert_eq!(video_info.shape, vec![1, 1, 2, 2, 2], "头部应含 batch 维");
    let audio_info = index.get("latent.audio").expect("latent.audio 键");
    assert_eq!(audio_info.dtype, DType::F32);
    assert_eq!(audio_info.shape, vec![1, 4, 2, 3]);

    let meta: std::collections::HashMap<&str, &str> = index
        .metadata()
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    assert_eq!(meta.get("steps"), Some(&"3"));
    assert_eq!(
        meta.get("shift_video").and_then(|v| v.parse::<f32>().ok()),
        Some(12.0)
    );
    assert_eq!(
        meta.get("shift_audio").and_then(|v| v.parse::<f32>().ok()),
        Some(3.0)
    );

    // 数据区：小端 F32，video 在前、audio 在后，逐值还原。
    let bytes = std::fs::read(&out).unwrap();
    let data = &bytes[index.data_offset()..];
    let read_f32 = |slice: &[u8]| -> Vec<f32> {
        slice
            .chunks_exact(4)
            .map(|chunk| f32::from_bits(u32::from_le_bytes(chunk.try_into().unwrap())))
            .collect()
    };
    let video_len = video.len() * 4;
    assert_eq!(read_f32(&data[..video_len]), video);
    assert_eq!(read_f32(&data[video_len..]), audio);
}

#[test]
fn write_output_missing_directory() {
    let dir = dir("write-nodir");
    let out = dir.join("nested/no/such/result.safetensors");
    let error = write_output(
        &out,
        &grid(8),
        [1, 2, 2, 2],
        &grid(24),
        [4, 2, 3],
        1,
        1.0,
        1.0,
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Io);
    assert!(error.path().is_some(), "错误应带路径");
    assert!(!out.exists());
}

#[test]
fn write_output_failure_keeps_existing() {
    let dir = dir("write-keep");
    let out = dir.join("result.safetensors");
    let video = grid(8);
    let audio = grid(24);
    write_output(&out, &video, [1, 2, 2, 2], &audio, [4, 2, 3], 3, 12.0, 3.0).unwrap();
    let before = std::fs::read(&out).unwrap();

    // 长度与形状不符触发失败：原文件字节不变，且不残留临时文件。
    let error = write_output(
        &out,
        &video[..7],
        [1, 2, 2, 2],
        &audio,
        [4, 2, 3],
        3,
        12.0,
        3.0,
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert_eq!(std::fs::read(&out).unwrap(), before, "原文件必须逐字节不变");
    let entries: Vec<String> = dir
        .read_dir()
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["result.safetensors".to_owned()]);
}

/// TP4 兼容最小权重头：hidden 128、8 头 × 128（inner 1024）、FFN 128、
/// 主干 1 层、refiner 1 层（无 adaln）、文本 16、视频 4 通道、音频 8 通道、
/// 表 16×4、频率 2；全 F32，数据区零填充（默认构建 sample 在装载前就报
/// “引擎不可用”，数据内容无关，零区不占真实字节）。
fn tp4_weights(dir: &Path) -> PathBuf {
    let hidden = 128;
    let inner = 1024;
    let ffn = 128;
    let top: [(&str, &[usize]); 16] = [
        ("video_patch_proj.weight", &[hidden, 16]),
        ("video_patch_proj.bias", &[hidden]),
        ("audio_patch_proj.weight", &[hidden, 8]),
        ("audio_patch_proj.bias", &[hidden]),
        ("condition_proj.weight", &[hidden, 16]),
        ("condition_proj.bias", &[hidden]),
        ("adaln_t_table", &[16, 4]),
        ("rope.inv_freq", &[2]),
        ("token_refiner.final_norm.weight", &[hidden]),
        ("final_layer.norm.weight", &[hidden]),
        ("final_layer.adaln_proj.linear.weight", &[2 * hidden, 4]),
        ("final_layer.adaln_proj.linear.bias", &[2 * hidden]),
        ("final_layer.video_out.weight", &[16, hidden]),
        ("final_layer.video_out.bias", &[16]),
        ("final_layer.audio_out.weight", &[8, hidden]),
        ("final_layer.audio_out.bias", &[8]),
    ];
    let block: [(&str, &[usize]); 10] = [
        ("attn.qkv_proj.weight", &[3 * inner, hidden]),
        ("attn.q_norm.weight", &[128]),
        ("attn.k_norm.weight", &[128]),
        ("attn.out_proj.weight", &[hidden, inner]),
        ("mlp.fc1.weight", &[2 * ffn, hidden]),
        ("mlp.fc2.weight", &[hidden, ffn]),
        ("norm1.weight", &[hidden]),
        ("norm2.weight", &[hidden]),
        ("adaln_proj.linear.weight", &[3 * 6 * hidden, 4]),
        ("adaln_proj.linear.bias", &[3 * 6 * hidden]),
    ];
    let mut entries = Vec::new();
    let mut data_length = 0usize;
    let mut push = |name: String, shape: Vec<usize>| {
        let dims = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let bytes: usize = shape.iter().product::<usize>() * 4;
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{dims}],\"data_offsets\":[{data_length},{}]}}",
            data_length + bytes
        ));
        data_length += bytes;
    };
    for (name, shape) in top {
        push(format!("weight.{name}"), shape.to_vec());
    }
    for (prefix, count) in [("blocks.0.", 10usize), ("token_refiner.blocks.0.", 8)] {
        for (name, shape) in block.iter().take(count) {
            push(format!("weight.{prefix}{name}"), shape.to_vec());
        }
    }
    let header = format!("{{{}}}", entries.join(","));
    let path = dir.join("tp4_weights.safetensors");
    let mut file = File::create(&path).unwrap();
    file.write_all(&(header.len() as u32).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len((4 + header.len() + data_length) as u64)
        .unwrap();
    path
}

fn run_cli(args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_v100h3rt"))
        .args(args)
        .output()
        .unwrap();
    let code = output.status.code().unwrap();
    (
        code,
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn cli_sample_missing_args() {
    let (code, _stdout, stderr) = run_cli(&["sample"]);
    assert_eq!(code, 1, "sample 缺参数应退出 1：{stderr}");
    assert!(stderr.contains("sample"), "stderr 应说明 sample：{stderr}");
}

#[test]
fn cli_sample_zero_steps() {
    let dir = dir("cli-steps");
    let request = write_safetensors(&dir, "request.safetensors", &default_tensors(), META);
    let (code, _stdout, stderr) = run_cli(&[
        "sample",
        "--weights",
        FIXTURE,
        "--input",
        request.to_str().unwrap(),
        "--steps",
        "0",
        "--output",
        dir.join("out.safetensors").to_str().unwrap(),
    ]);
    assert_eq!(code, 1, "steps 非正应退出 1：{stderr}");
    assert!(stderr.contains("steps"), "stderr 应指出 steps：{stderr}");
}

#[test]
fn cli_sample_default_build_needs_sm70() {
    let dir = dir("cli-sm70");
    let weights = tp4_weights(&dir);
    let request = write_safetensors(
        &dir,
        "request.safetensors",
        &[
            ts("input.context", "F32", &[1, 3, 16], f32_bytes(&grid(48))),
            ts("input.video", "F16", &[1, 4, 2, 2, 2], f16_bytes(&grid(32))),
            ts("input.audio", "BF16", &[1, 8, 2, 3], bf16_bytes(&grid(48))),
        ],
        META,
    );
    let out = dir.join("out.safetensors");
    let (code, _stdout, stderr) = run_cli(&[
        "sample",
        "--weights",
        weights.to_str().unwrap(),
        "--input",
        request.to_str().unwrap(),
        "--steps",
        "3",
        "--output",
        out.to_str().unwrap(),
    ]);
    assert_eq!(code, 1, "默认构建引擎不可用应退出 1：{stderr}");
    assert!(
        stderr.contains("sm70"),
        "stderr 应说明需要 --features sm70：{stderr}"
    );
    assert!(!out.exists(), "不应写出结果文件");
}

#[test]
fn cli_sample_tp4_incompatible() {
    let dir = dir("cli-tp4");
    let request = write_safetensors(&dir, "request.safetensors", &default_tensors(), META);
    let (code, _stdout, stderr) = run_cli(&[
        "sample",
        "--weights",
        FIXTURE,
        "--input",
        request.to_str().unwrap(),
        "--steps",
        "3",
        "--output",
        dir.join("out.safetensors").to_str().unwrap(),
    ]);
    assert_eq!(code, 1, "TP4 不兼容应退出 1：{stderr}");
    assert!(stderr.contains("✗"), "stderr 应有 ✗ 诊断：{stderr}");
    assert!(stderr.contains("头数"), "应指出头数不可整除：{stderr}");
}

#[test]
fn cli_inspect_regression() {
    let (code, stdout, stderr) = run_cli(&["inspect", "--weights", FIXTURE]);
    assert_eq!(code, 0, "inspect 应仍退出 0（stderr：{stderr}）");
    assert!(stdout.contains("模型识别"));
    assert!(stdout.contains("TP4 兼容性"));
}
