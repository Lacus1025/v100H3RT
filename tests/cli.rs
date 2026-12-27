//! CLI 接口契约（不访问 GPU、不依赖真实权重）：可直接运行 `--help`、`--version`，
//! 便捷参数缺项/冲突在读取权重前给出明确错误；JSON 请求接口保持兼容。

use std::process::Command;

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "v100h3rt-cli-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn touch_model_tree(root: &std::path::Path) {
    for relative in [
        "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
    ] {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, []).unwrap();
    }
}

fn run_cli(args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_v100h3rt"))
        .args(args)
        .output()
        .expect("启动 v100h3rt CLI");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn help_and_version_are_successful_and_document_direct_generate() {
    let (code, _stdout, help) = run_cli(&["--help"]);
    assert_eq!(code, 0);
    for expected in [
        "--model-dir",
        "--prompt",
        "--image",
        "--reference-image",
        "--lora",
        "--overwrite",
        "--request",
        "capability",
    ] {
        assert!(help.contains(expected), "help 缺 {expected}: {help}");
    }
    assert!(
        !help.contains("--first-frame"),
        "help 不应再有 --first-frame: {help}"
    );
    assert!(
        !help.contains("--last-frame"),
        "help 不应再有 --last-frame: {help}"
    );
    let (code, version, _stderr) = run_cli(&["--version"]);
    assert_eq!(code, 0);
    assert!(version.starts_with("v100h3rt "));
    let (code, _stdout, sub_help) = run_cli(&["generate", "--help"]);
    assert_eq!(code, 0);
    assert!(sub_help.contains("--model-dir"));
}

#[test]
fn direct_generate_requires_prompt_and_output_before_touching_models() {
    let (code, _stdout, stderr) = run_cli(&["generate", "--model-dir", "/does/not/exist"]);
    assert_eq!(code, 1);
    assert!(stderr.contains("缺少 --prompt"), "实际 stderr: {stderr}");

    let (code, _stdout, stderr) = run_cli(&[
        "generate",
        "--model-dir",
        "/does/not/exist",
        "--prompt",
        "测试",
    ]);
    assert_eq!(code, 1);
    assert!(stderr.contains("缺少 --output"), "实际 stderr: {stderr}");
}

#[test]
fn json_and_direct_arguments_are_mutually_exclusive() {
    let (code, _stdout, stderr) = run_cli(&[
        "generate",
        "--request",
        "examples/reference.json",
        "--catalog-root",
        ".",
        "--prompt",
        "测试",
    ]);
    assert_eq!(code, 1);
    assert!(
        stderr.contains("--request 不能与命令行生成参数混用"),
        "实际 stderr: {stderr}"
    );
}

#[test]
fn invalid_direct_shapes_and_lora_strength_are_rejected_during_parse() {
    let (code, _stdout, stderr) = run_cli(&[
        "generate",
        "--model-dir",
        ".",
        "--prompt",
        "测试",
        "--output",
        "out.mp4",
        "--width",
        "0",
    ]);
    assert_eq!(code, 1);
    assert!(
        stderr.contains("width 必须为正整数"),
        "实际 stderr: {stderr}"
    );

    let (code, _stdout, stderr) = run_cli(&[
        "generate",
        "--model-dir",
        ".",
        "--prompt",
        "测试",
        "--output",
        "out.mp4",
        "--lora-strength",
        "0.5",
    ]);
    assert_eq!(code, 1);
    assert!(
        stderr.contains("--lora-strength 需要同时指定 --lora"),
        "实际 stderr: {stderr}"
    );
}

#[test]
fn direct_generate_discovers_models_and_refuses_overwrite() {
    let dir = TempDir::new("direct");
    touch_model_tree(&dir.0);
    let output = dir.0.join("out.mp4");
    let model_dir = dir.0.to_string_lossy().into_owned();
    let output_text = output.to_string_lossy().into_owned();
    let (code, stdout, stderr) = run_cli(&[
        "generate",
        "--model-dir",
        &model_dir,
        "--prompt",
        "测试",
        "--width",
        "64",
        "--height",
        "32",
        "--frames",
        "5",
        "--steps",
        "2",
        "--output",
        &output_text,
    ]);
    // 默认构建没有 GPU，但请求、模型识别和阶段规划必须先全部通过。
    assert_eq!(code, 2, "stdout={stdout}\nstderr={stderr}");
    assert!(stdout.contains("family Ref2va"), "stdout={stdout}");
    assert!(stdout.contains("mode T2va"), "stdout={stdout}");
    assert!(stdout.contains("64×32"), "stdout={stdout}");

    std::fs::write(&output, "keep").unwrap();
    let (code, _stdout, stderr) = run_cli(&[
        "generate",
        "--model-dir",
        &model_dir,
        "--prompt",
        "测试",
        "--output",
        &output_text,
    ]);
    assert_eq!(code, 1);
    assert!(stderr.contains("输出文件已存在"), "stderr={stderr}");
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "keep");
}

#[test]
fn single_and_multiple_images_are_ref2va_references() {
    let dir = TempDir::new("modes");
    touch_model_tree(&dir.0);
    let image = dir.0.join("frame.png");
    let second = dir.0.join("second.png");
    std::fs::write(&image, []).unwrap();
    std::fs::write(&second, []).unwrap();
    let model_dir = dir.0.to_string_lossy().into_owned();
    let image_text = image.to_string_lossy().into_owned();
    let second_text = second.to_string_lossy().into_owned();
    let out1 = dir.0.join("one.mp4");
    // 单张 --image 作为参考图片，不再是首/尾帧。
    let (code, stdout, stderr) = run_cli(&[
        "generate",
        "--model-dir",
        &model_dir,
        "--prompt",
        "单图",
        "--image",
        &image_text,
        "--output",
        out1.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "stderr={stderr}");
    assert!(
        stdout.contains("family Ref2va") && stdout.contains("mode Reference"),
        "{stdout}"
    );

    // --reference-image 同样。
    let (code, stdout, stderr) = run_cli(&[
        "generate",
        "--model-dir",
        &model_dir,
        "--prompt",
        "单图参考",
        "--reference-image",
        &image_text,
        "--output",
        out1.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "stderr={stderr}");
    assert!(
        stdout.contains("family Ref2va") && stdout.contains("mode Reference"),
        "{stdout}"
    );

    let out2 = dir.0.join("two.mp4");
    // 多张 --image 也全部作为参考图片。
    let (code, stdout, stderr) = run_cli(&[
        "generate",
        "--model-dir",
        &model_dir,
        "--prompt",
        "多图",
        "--image",
        &image_text,
        "--image",
        &second_text,
        "--output",
        out2.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "stderr={stderr}");
    assert!(stdout.contains("family Ref2va"), "stdout={stdout}");
    assert!(stdout.contains("mode Reference"), "stdout={stdout}");
}

#[test]
fn inspect_reports_storage_format_and_tp4_diagnostic() {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/dit_tiny.safetensors"
    );
    let (code, stdout, stderr) = run_cli(&["inspect", "--weights", fixture, "--tokens", "128"]);
    assert_eq!(code, 0, "stderr={stderr}");
    for expected in ["权重格式", "原始存储精度", "模型识别", "TP4 兼容性"] {
        assert!(
            stdout.contains(expected),
            "inspect 输出缺 {expected}: {stdout}"
        );
    }
}

#[cfg(not(feature = "sm70"))]
#[test]
fn video_only_does_not_require_audio_vae() {
    let dir = TempDir::new("silent");
    touch_model_tree(&dir.0);
    std::fs::remove_file(dir.0.join("vae/minimax_h3_audio_vae_fp32.safetensors")).unwrap();
    let output = dir.0.join("video.mp4");
    let mut args = vec![
        "generate",
        "--model-dir",
        dir.0.to_str().unwrap(),
        "--prompt",
        "落日",
        "--output",
        output.to_str().unwrap(),
    ];
    let (code, _, err) = run_cli(&args);
    assert_eq!(code, 1);
    assert!(err.contains("音频 VAE"));
    args.push("--video-only");
    let (code, plan, err) = run_cli(&args);
    assert_eq!(code, 2, "{plan} {err}");
    assert!(plan.contains(&format!("输出：{}", output.display())));
    args.push("--save-wav");
    assert!(run_cli(&args).2.contains("不能与 --save-wav 同用"));
}
