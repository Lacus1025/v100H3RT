//! CLI 接口契约（不访问 GPU、不依赖真实权重）：可直接运行 `--help`、`--version`，
//! 便捷参数缺项/冲突在读取权重前给出明确错误；JSON 请求接口保持兼容。

mod common;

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

fn write_minimal_request(
    dir: &std::path::Path,
    name: &str,
    prompt: &str,
    seed: u64,
) -> std::path::PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(name);
    let quoted_prompt = format!("\"{}\"", prompt.replace('\\', "\\\\").replace('"', "\\\""));
    let body = format!(
        r#"{{
          "family": "ref2va",
          "prompt": {quoted_prompt},
          "width": 32,
          "height": 32,
          "frames": 24,
          "seed": {seed},
          "steps": 2,
          "models": {{
            "dit": "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
            "text": "text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
            "video_vae": "vae/minimax_h3_video_vae_fp16.safetensors",
            "audio_vae": "vae/minimax_h3_audio_vae_fp32.safetensors"
          }},
          "output": "{name}.mp4"
        }}"#
    );
    std::fs::write(&path, body).unwrap();
    path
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

// ---------------- encode-prompt ----------------

#[test]
fn encode_prompt_is_documented_in_help() {
    let (code, _stdout, help) = run_cli(&["--help"]);
    assert_eq!(code, 0);
    assert!(
        help.contains("encode-prompt"),
        "help 缺 encode-prompt: {help}"
    );
    let (code, _stdout, _stderr) = run_cli(&["encode-prompt", "--help"]);
    assert_eq!(code, 0);
}

#[test]
fn encode_prompt_requires_backend_config_and_output() {
    let dir = TempDir::new("encode-missing");
    touch_model_tree(&dir.0);
    let output = dir.0.join("prompt.safetensors");
    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        "/does/not/exist",
        "--prompt",
        "测试",
    ]);
    assert_eq!(code, 1);
    assert!(stderr.contains("缺少 --output"), "实际 stderr: {stderr}");

    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        "/does/not/exist",
        "--prompt",
        "测试",
        "--output",
        output.to_str().unwrap(),
    ]);
    assert_eq!(code, 1);
    assert!(
        stderr.contains("缺少 --backend-config"),
        "实际 stderr: {stderr}"
    );

    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--prompt",
        "测试",
        "--output",
        output.to_str().unwrap(),
        "--backend-config",
        "/does/not/exist.json",
    ]);
    assert_eq!(code, 1);
    assert!(
        stderr.contains("缺少 --catalog-root"),
        "实际 stderr: {stderr}"
    );
}

#[test]
fn encode_prompt_request_and_direct_mutually_exclusive() {
    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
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
fn encode_prompt_unknown_flag_rejected() {
    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        ".",
        "--prompt",
        "测试",
        "--output",
        "out.safetensors",
        "--seed",
        "1",
    ]);
    assert_eq!(code, 1);
    assert!(stderr.contains("未知参数"), "实际 stderr: {stderr}");

    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        ".",
        "--prompt",
        "测试",
        "--output",
        "out.safetensors",
        "--lora",
        "x",
    ]);
    assert_eq!(code, 1);
    assert!(stderr.contains("未知参数"), "实际 stderr: {stderr}");
}

#[cfg(not(feature = "sm70"))]
#[test]
fn encode_prompt_default_build_requires_host_reference() {
    let dir = TempDir::new("encode-gate");
    touch_model_tree(&dir.0);
    let cfg = dir.0.join("backend.json");
    std::fs::write(&cfg, []).unwrap();
    let output = dir.0.join("prompt.safetensors");
    let (code, stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        dir.0.to_str().unwrap(),
        "--prompt",
        "测试",
        "--output",
        output.to_str().unwrap(),
        "--backend-config",
        cfg.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "stdout={stdout}\nstderr={stderr}");
    assert!(stdout.contains("sm70"), "stdout={stdout}");
    assert!(!output.exists(), "门控退出前不应产生输出");
}

#[test]
fn encode_prompt_host_reference_fails_fast_on_bad_backend_config() {
    let dir = TempDir::new("encode-cfg");
    touch_model_tree(&dir.0);
    let output = dir.0.join("prompt.safetensors");
    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        dir.0.to_str().unwrap(),
        "--prompt",
        "测试",
        "--output",
        output.to_str().unwrap(),
        "--backend-config",
        "/does/not/exist.json",
        "--host-reference",
    ]);
    assert_eq!(code, 1, "stderr={stderr}");
    assert!(stderr.contains("backend-config 不可读"), "stderr={stderr}");
}

#[test]
fn encode_prompt_host_reference_rejects_unreadable_dit_header() {
    let dir = TempDir::new("encode-dit");
    touch_model_tree(&dir.0);
    let cfg = dir.0.join("backend.json");
    std::fs::write(
        &cfg,
        r#"{
          "text": {
            "weights": "text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
            "dtype": "bf16",
            "qwen": {
              "vocab": 16, "layers": 1, "hidden": 8,
              "q_heads": 1, "kv_heads": 1, "head_dim": 8, "ffn": 16,
              "rope_freqs": 1, "rope_base": 10000, "rms_eps": 1e-06
            },
            "vision": {
              "hidden": 8, "out_dim": 8, "layers": 1,
              "heads": 1, "head_dim": 8, "ffn": 16,
              "pos_grid": 2, "ln_eps": 1e-06,
              "gelu_tanh": true, "rotary_theta": 10000
            }
          }
        }"#,
    )
    .unwrap();
    let output = dir.0.join("prompt.safetensors");
    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        dir.0.to_str().unwrap(),
        "--prompt",
        "测试",
        "--output",
        output.to_str().unwrap(),
        "--backend-config",
        cfg.to_str().unwrap(),
        "--host-reference",
    ]);
    // DiT 头部是空文件 → 打开头部失败，错误须带 DiT 路径。
    assert_eq!(code, 1, "stderr={stderr}");
    assert!(
        stderr.contains("minimax_h3_ref2va_pruned_bf16.safetensors"),
        "stderr={stderr}"
    );
}

// ---------------- encode-prompt 端到端（host-reference） ----------------

/// 确定性非零值（RMSNorm 除零会产生 NaN）。
fn e2e_values(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| 0.05 + (((i as u64).wrapping_mul(63_641_362_23) ^ seed) % 97) as f32 * 0.002)
        .collect()
}

fn write_e2e_bf16(dir: &std::path::Path, name: &str, tensors: &[(String, Vec<usize>)]) {
    use common::Tensor;
    use v100h3rt::text::weights::f32_to_bf16;
    use v100h3rt::weights::header::DType;
    let typed: Vec<Tensor> = tensors
        .iter()
        .map(|(key, shape)| (key.clone(), DType::BF16, shape.clone()))
        .collect();
    let (header, _) = common::emit_header(&typed);
    let mut data = Vec::new();
    for (index, (_key, shape)) in tensors.iter().enumerate() {
        let n: usize = shape.iter().product();
        for &value in e2e_values(n, index as u64 + 1).iter() {
            data.extend_from_slice(&f32_to_bf16(value).to_le_bytes());
        }
    }
    common::write_short(dir, name, &header, &data);
}

fn write_host_reference_e2e_models(root: &std::path::Path) -> std::path::PathBuf {
    use v100h3rt::text::bpe::Tokenizer;

    for sub in ["diffusion_models", "text_encoders", "vae"] {
        std::fs::create_dir_all(root.join(sub)).unwrap();
    }
    // DiT：规格完整头 + 零数据区（text_dim = 16，见 spec_tensors）。
    let dit_tensors = common::spec_tensors();
    let (dit_header, dit_length) = common::emit_header(&dit_tensors);
    common::write_sparse(
        root,
        "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
        &dit_header,
        dit_length,
    );
    // 文本编码器：tiny Qwen（hidden 16，两层）+ 视觉塔（out_dim 16）。
    let vocab = Tokenizer::h3().unwrap().vocab_size();
    let hidden = 16usize;
    let ffn = 32usize;
    let group = 4 * hidden;
    let mut tensors: Vec<(String, Vec<usize>)> =
        vec![("model.embed_tokens.weight".to_owned(), vec![vocab, hidden])];
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        tensors.extend([
            (format!("{p}.input_layernorm.weight"), vec![hidden]),
            (format!("{p}.self_attn.q_proj.weight"), vec![hidden, hidden]),
            (format!("{p}.self_attn.k_proj.weight"), vec![hidden, hidden]),
            (format!("{p}.self_attn.v_proj.weight"), vec![hidden, hidden]),
            (format!("{p}.self_attn.q_norm.weight"), vec![hidden]),
            (format!("{p}.self_attn.k_norm.weight"), vec![hidden]),
            (format!("{p}.self_attn.o_proj.weight"), vec![hidden, hidden]),
            (format!("{p}.post_attention_layernorm.weight"), vec![hidden]),
            (format!("{p}.mlp.gate_proj.weight"), vec![ffn, hidden]),
            (format!("{p}.mlp.up_proj.weight"), vec![ffn, hidden]),
            (format!("{p}.mlp.down_proj.weight"), vec![hidden, ffn]),
        ]);
    }
    let patch_values = v100h3rt::text::display::PATCH_VALUES;
    tensors.extend([
        (
            "visual.patch_embed.proj.weight".to_owned(),
            vec![hidden, patch_values],
        ),
        ("visual.patch_embed.proj.bias".to_owned(), vec![hidden]),
        ("visual.pos_embed.weight".to_owned(), vec![4, hidden]),
        ("visual.blocks.0.norm1.weight".to_owned(), vec![hidden]),
        ("visual.blocks.0.norm1.bias".to_owned(), vec![hidden]),
        (
            "visual.blocks.0.attn.qkv.weight".to_owned(),
            vec![3 * hidden, hidden],
        ),
        ("visual.blocks.0.attn.qkv.bias".to_owned(), vec![3 * hidden]),
        (
            "visual.blocks.0.attn.proj.weight".to_owned(),
            vec![hidden, hidden],
        ),
        ("visual.blocks.0.attn.proj.bias".to_owned(), vec![hidden]),
        ("visual.blocks.0.norm2.weight".to_owned(), vec![hidden]),
        ("visual.blocks.0.norm2.bias".to_owned(), vec![hidden]),
        (
            "visual.blocks.0.mlp.linear_fc1.weight".to_owned(),
            vec![ffn, hidden],
        ),
        ("visual.blocks.0.mlp.linear_fc1.bias".to_owned(), vec![ffn]),
        (
            "visual.blocks.0.mlp.linear_fc2.weight".to_owned(),
            vec![hidden, ffn],
        ),
        (
            "visual.blocks.0.mlp.linear_fc2.bias".to_owned(),
            vec![hidden],
        ),
        ("visual.merger.norm.weight".to_owned(), vec![hidden]),
        ("visual.merger.norm.bias".to_owned(), vec![hidden]),
        (
            "visual.merger.linear_fc1.weight".to_owned(),
            vec![group, group],
        ),
        ("visual.merger.linear_fc1.bias".to_owned(), vec![group]),
        (
            "visual.merger.linear_fc2.weight".to_owned(),
            vec![hidden, group],
        ),
        ("visual.merger.linear_fc2.bias".to_owned(), vec![hidden]),
    ]);
    for level in 0..3 {
        let p = format!("visual.deepstack_merger_list.{level}");
        tensors.extend([
            (format!("{p}.norm.weight"), vec![group]),
            (format!("{p}.norm.bias"), vec![group]),
            (format!("{p}.linear_fc1.weight"), vec![group, group]),
            (format!("{p}.linear_fc1.bias"), vec![group]),
            (format!("{p}.linear_fc2.weight"), vec![hidden, group]),
            (format!("{p}.linear_fc2.bias"), vec![hidden]),
        ]);
    }
    write_e2e_bf16(
        root,
        "text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
        &tensors,
    );
    // VAE：空文件。若被打开头部即失败——通过即证明未被加载。
    for vae in [
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
    ] {
        std::fs::write(root.join(vae), []).unwrap();
    }
    let cfg = root.join("backend.json");
    std::fs::write(
        &cfg,
        format!(
            r#"{{
          "text": {{
            "weights": "text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
            "dtype": "bf16",
            "qwen": {{
              "vocab": {vocab}, "layers": 2, "hidden": 16,
              "q_heads": 1, "kv_heads": 1, "head_dim": 16, "ffn": 32,
              "rope_freqs": 1, "rope_base": 100, "rms_eps": 1e-6
            }},
            "vision": {{
              "hidden": 16, "out_dim": 16, "layers": 1,
              "heads": 1, "head_dim": 16, "ffn": 32,
              "pos_grid": 2, "ln_eps": 1e-6,
              "gelu_tanh": true, "rotary_theta": 10000
            }}
          }}
        }}"#
        ),
    )
    .unwrap();
    cfg
}

/// 完整 host-reference 编码：DiT 仅头部（数据区全零，任何张量数据读取都
/// 是零）+ 空 VAE 文件（打开头部即失败）。测试通过即证明 encode-prompt
/// 不加载 DiT/VAE 权重、不进入采样，只保存提示词文件且不生成视频。
#[test]
fn encode_prompt_host_reference_end_to_end() {
    use v100h3rt::pipeline::prompt_store::PromptStore;
    use v100h3rt::text::Tag;

    let dir = TempDir::new("encode-e2e");
    let root = &dir.0;
    let cfg = write_host_reference_e2e_models(root);
    let output = root.join("prompt.safetensors");
    let (code, stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        root.to_str().unwrap(),
        "--prompt",
        "a cat sits on the windowsill",
        "--output",
        output.to_str().unwrap(),
        "--backend-config",
        cfg.to_str().unwrap(),
        "--host-reference",
    ]);
    assert_eq!(code, 0, "stdout={stdout}\nstderr={stderr}");
    assert!(stdout.contains("tokens="), "stdout={stdout}");
    assert!(stdout.contains("hidden=16"), "stdout={stdout}");
    assert!(
        stdout.contains("输出：") && stdout.contains(&output.display().to_string()),
        "stdout={stdout}"
    );
    assert!(stdout.contains("耗时："), "stdout={stdout}");

    let store = PromptStore::load(&output, Some(16)).unwrap();
    assert!(store.token_count > 0);
    assert_eq!(store.hidden, 16);
    assert!(store.tags.iter().all(|tag| *tag == Tag::Text));
    // VAE 空文件未被触碰，也未生成视频。
    for vae in [
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
    ] {
        assert_eq!(
            std::fs::metadata(root.join(vae)).unwrap().len(),
            0,
            "{vae} 应保持为空（未被加载）"
        );
    }
    for entry in std::fs::read_dir(root).unwrap().flatten() {
        let name = entry.file_name();
        assert!(
            !name.to_string_lossy().ends_with(".mp4"),
            "不应生成视频：{name:?}"
        );
    }
    // 重跑默认拒绝覆盖；--overwrite 允许。
    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        root.to_str().unwrap(),
        "--prompt",
        "a cat sits on the windowsill",
        "--output",
        output.to_str().unwrap(),
        "--backend-config",
        cfg.to_str().unwrap(),
        "--host-reference",
    ]);
    assert_eq!(code, 1, "stderr={stderr}");
    assert!(stderr.contains("--overwrite"), "stderr={stderr}");
    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompt",
        "--model-dir",
        root.to_str().unwrap(),
        "--prompt",
        "a cat sits on the windowsill",
        "--output",
        output.to_str().unwrap(),
        "--backend-config",
        cfg.to_str().unwrap(),
        "--host-reference",
        "--overwrite",
    ]);
    assert_eq!(code, 0, "stderr={stderr}");
}

// ---------------- generate --saved-prompt ----------------

#[test]
fn saved_prompt_is_documented_in_help() {
    let (code, _stdout, help) = run_cli(&["--help"]);
    assert_eq!(code, 0);
    assert!(
        help.contains("--saved-prompt"),
        "help 缺 --saved-prompt: {help}"
    );
    assert!(
        help.contains("encode-prompt"),
        "help 缺 encode-prompt: {help}"
    );
}

/// 两种模式都接受 --saved-prompt；提示词文件在任何执行器/GPU 资源之前
/// 校验（DiT 头不可读 → 退出 1，而非"未知参数"或 sm70 门禁退出 2）。
#[test]
fn saved_prompt_accepted_in_both_modes_and_rejected_before_execution() {
    // 直接参数模式。
    let dir = TempDir::new("saved-direct");
    touch_model_tree(&dir.0);
    let prompt_file = dir.0.join("prompt.safetensors");
    std::fs::write(&prompt_file, b"stub").unwrap();
    let (code, _stdout, stderr) = run_cli(&[
        "generate",
        "--model-dir",
        dir.0.to_str().unwrap(),
        "--prompt",
        "a cat",
        "--output",
        dir.0.join("out.mp4").to_str().unwrap(),
        "--saved-prompt",
        prompt_file.to_str().unwrap(),
    ]);
    assert_eq!(code, 1, "stderr={stderr}");
    assert!(!stderr.contains("未知参数"), "stderr={stderr}");
    assert!(
        stderr.contains("打开 DiT 权重失败"),
        "DiT 头须在执行器构造前校验失败: {stderr}"
    );

    // 请求模式。
    let dir = TempDir::new("saved-request");
    touch_model_tree(&dir.0);
    let prompt_file = dir.0.join("prompt.safetensors");
    std::fs::write(&prompt_file, b"stub").unwrap();
    let request = dir.0.join("req.json");
    std::fs::write(
        &request,
        r#"{
      "family": "ref2va",
      "prompt": "a cat",
      "width": 32,
      "height": 32,
      "frames": 24,
      "seed": 1,
      "steps": 2,
      "models": {
        "dit": "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
        "text": "text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
        "video_vae": "vae/minimax_h3_video_vae_fp16.safetensors",
        "audio_vae": "vae/minimax_h3_audio_vae_fp32.safetensors"
      },
      "output": "out.mp4"
    }"#,
    )
    .unwrap();
    let (code, _stdout, stderr) = run_cli(&[
        "generate",
        "--request",
        request.to_str().unwrap(),
        "--catalog-root",
        dir.0.to_str().unwrap(),
        "--saved-prompt",
        prompt_file.to_str().unwrap(),
    ]);
    assert_eq!(code, 1, "stderr={stderr}");
    assert!(!stderr.contains("未知参数"), "stderr={stderr}");
    assert!(
        stderr.contains("打开 DiT 权重失败"),
        "DiT 头须在执行器构造前校验失败: {stderr}"
    );
}

// ---------------- encode-prompts / generate-batch ----------------

#[test]
fn batch_commands_are_documented_and_validate_required_flags() {
    let (code, _stdout, help) = run_cli(&["--help"]);
    assert_eq!(code, 0);
    for expected in [
        "encode-prompts",
        "generate-batch",
        "--requests-dir",
        "--prompt-dir",
    ] {
        assert!(help.contains(expected), "help 缺 {expected}: {help}");
    }
    for command in ["encode-prompts", "generate-batch"] {
        let (code, _stdout, _stderr) = run_cli(&[command, "--help"]);
        assert_eq!(code, 0);
    }

    let (code, _stdout, stderr) = run_cli(&["encode-prompts"]);
    assert_eq!(code, 1);
    assert!(stderr.contains("缺少 --requests-dir"), "{stderr}");

    let (code, _stdout, stderr) = run_cli(&["generate-batch"]);
    assert_eq!(code, 1);
    assert!(stderr.contains("缺少 --prompt-dir"), "{stderr}");
}

#[test]
fn encode_prompts_host_reference_end_to_end_and_generate_batch_preflights() {
    use v100h3rt::pipeline::prompt_store::PromptStore;

    let dir = TempDir::new("batch-e2e");
    let root = &dir.0;
    let cfg = write_host_reference_e2e_models(root);
    let requests_dir = root.join("requests");
    write_minimal_request(
        &requests_dir,
        "01-cat.json",
        "a cat sits on the windowsill",
        11,
    );
    write_minimal_request(&requests_dir, "02-dog.json", "a dog runs in grass", 22);
    let prompt_bank = root.join("prompt-bank");

    let args = [
        "encode-prompts",
        "--requests-dir",
        requests_dir.to_str().unwrap(),
        "--output-dir",
        prompt_bank.to_str().unwrap(),
        "--catalog-root",
        root.to_str().unwrap(),
        "--backend-config",
        cfg.to_str().unwrap(),
        "--host-reference",
    ];
    let (code, stdout, stderr) = run_cli(&args);
    assert_eq!(code, 0, "stdout={stdout}\nstderr={stderr}");
    assert!(stdout.contains("批量编码完成：2 条"), "{stdout}");
    assert!(prompt_bank.join("batch.json").is_file());
    for id in ["01-cat", "02-dog"] {
        let prompt_path = prompt_bank
            .join("prompts")
            .join(format!("{id}.safetensors"));
        let request_path = prompt_bank.join("requests").join(format!("{id}.json"));
        assert!(prompt_path.is_file(), "缺 {}", prompt_path.display());
        assert!(request_path.is_file(), "缺 {}", request_path.display());
        let store = PromptStore::load(&prompt_path, Some(16)).unwrap();
        assert!(store.token_count > 0);
        let request = v100h3rt::pipeline::execute::GenerateRequest::read(&request_path).unwrap();
        assert_eq!(store.prompt_text, request.prompt);
        assert_eq!(
            request.output,
            std::path::PathBuf::from(format!("../outputs/{id}.mp4"))
        );
    }
    let manifest = std::fs::read_to_string(prompt_bank.join("batch.json")).unwrap();
    assert!(manifest.contains("v100h3rt-batch-v1"), "{manifest}");

    // 默认拒绝覆盖已有批量目录；--overwrite 可完整重建。
    let (code, _stdout, stderr) = run_cli(&args);
    assert_eq!(code, 1, "stderr={stderr}");
    assert!(stderr.contains("--overwrite"), "{stderr}");
    let mut overwrite_args = args.to_vec();
    overwrite_args.push("--overwrite");
    let (code, stdout, stderr) = run_cli(&overwrite_args);
    assert_eq!(code, 0, "stdout={stdout}\nstderr={stderr}");

    // 输出成品冲突在模型执行前拒绝（也证明 generate-batch 已读出 id 对应的请求）。
    let videos = root.join("videos");
    std::fs::create_dir_all(&videos).unwrap();
    std::fs::write(videos.join("01-cat.mp4"), b"keep").unwrap();
    let (code, _stdout, stderr) = run_cli(&[
        "generate-batch",
        "--prompt-dir",
        prompt_bank.to_str().unwrap(),
        "--catalog-root",
        root.to_str().unwrap(),
        "--output-dir",
        videos.to_str().unwrap(),
    ]);
    assert_eq!(code, 1, "stderr={stderr}");
    assert!(stderr.contains("输出文件已存在"), "{stderr}");
    assert_eq!(
        std::fs::read_to_string(videos.join("01-cat.mp4")).unwrap(),
        "keep"
    );

    // 默认构建没有 GPU：整批提示词与请求预检通过后，才在模型执行前门控。
    #[cfg(not(feature = "sm70"))]
    {
        let (code, stdout, stderr) = run_cli(&[
            "generate-batch",
            "--prompt-dir",
            prompt_bank.to_str().unwrap(),
            "--catalog-root",
            root.to_str().unwrap(),
            "--output-dir",
            root.join("fresh-output").to_str().unwrap(),
        ]);
        assert_eq!(code, 2, "stdout={stdout}\nstderr={stderr}");
        assert!(stdout.contains("sm70"), "{stdout}");
        assert!(!root.join("fresh-output").exists());
    }
}

#[test]
fn batch_encode_rejects_mixed_model_sets_before_writing_output() {
    let dir = TempDir::new("batch-mixed");
    let root = &dir.0;
    let cfg = write_host_reference_e2e_models(root);
    let requests_dir = root.join("requests");
    write_minimal_request(&requests_dir, "a.json", "first", 1);
    let second = write_minimal_request(&requests_dir, "b.json", "second", 2);
    let mut body = std::fs::read_to_string(&second).unwrap();
    body = body.replace("pruned_bf16.safetensors", "pruned_int8_convrot.safetensors");
    std::fs::write(&second, body).unwrap();
    let alt = root.join("diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors");
    std::fs::copy(
        root.join("diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors"),
        &alt,
    )
    .unwrap();
    let prompt_bank = root.join("bank");
    let (code, _stdout, stderr) = run_cli(&[
        "encode-prompts",
        "--requests-dir",
        requests_dir.to_str().unwrap(),
        "--output-dir",
        prompt_bank.to_str().unwrap(),
        "--catalog-root",
        root.to_str().unwrap(),
        "--backend-config",
        cfg.to_str().unwrap(),
        "--host-reference",
    ]);
    assert_eq!(code, 1, "stderr={stderr}");
    assert!(stderr.contains("模型/turbo/steps 不一致"), "{stderr}");
    assert!(!prompt_bank.exists(), "预检失败不应留下半成品目录");
}
