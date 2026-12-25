//! 头部解析与模型规格推导。
//!
//! 真实样例读取 tests/fixtures/dit_tiny.safetensors（8 字节头长布局）；
//! 合成头部验证坏偏移、截断、重复键、缺键与结构错误。全部只读头部。

mod common;
use common::*;

use std::path::Path;

use v100h3rt::config::ModelSpec;
use v100h3rt::error::Kind;
use v100h3rt::weights::header::{DType, Index};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/dit_tiny.safetensors"
);

#[test]
fn opens_fixture_and_derives_spec() {
    let index = Index::open(Path::new(FIXTURE)).unwrap();
    assert_eq!(index.data_offset(), 6168);
    assert_eq!(index.data_length(), 2630628);
    assert_eq!(index.tensors().len(), 59);

    let video = index.get("input.video").unwrap();
    assert_eq!(video.dtype, DType::F32);
    assert_eq!(video.shape, vec![1, 24, 7, 4, 6]);
    assert_eq!(video.data_range, 12548..28676);
    let audio = index.get("input.audio").unwrap();
    assert_eq!(audio.shape, vec![1, 32, 2, 9]);
    let context = index.get("input.context").unwrap();
    assert_eq!(context.shape, vec![1, 7, 64]);

    let video_patch = index.get("weight.video_patch_proj.weight").unwrap();
    assert_eq!(video_patch.dtype, DType::F32);
    assert_eq!(video_patch.shape, vec![192, 96]);
    let qkv = index.get("weight.blocks.0.attn.qkv_proj.weight").unwrap();
    assert_eq!(qkv.dtype, DType::BF16);
    assert_eq!(qkv.shape, vec![768, 192]);
    let adaln = index
        .get("weight.blocks.0.adaln_proj.linear.weight")
        .unwrap();
    assert_eq!(adaln.dtype, DType::F16);
    assert_eq!(adaln.shape, vec![3456, 8]);
    let table = index.get("weight.adaln_t_table").unwrap();
    assert_eq!(table.shape, vec![1025, 8]);

    let metadata = index.metadata();
    assert!(
        metadata
            .iter()
            .any(|(key, value)| key == "shift_video" && value == "12.0")
    );
    assert!(
        metadata
            .iter()
            .any(|(key, value)| key == "shift_audio" && value == "3.0")
    );
    assert!(
        metadata
            .iter()
            .any(|(key, value)| key == "sigma" && value == "0.7")
    );
    assert!(metadata.iter().any(|(key, _)| key == "config"));

    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(spec.prefix, "weight.");
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (192, 256, 2, 128, 256)
    );
    assert_eq!(
        (spec.layers, spec.refiner_layers, spec.text_dim),
        (2, 1, 64)
    );
    assert_eq!((spec.video_channels, spec.audio_channels), (24, 32));
    assert_eq!(
        (spec.adaln_grid, spec.adaln_rank, spec.rope_frequencies),
        (1025, 8, 16)
    );
    assert_eq!(spec.rope_prefix(), 96);
    assert_eq!(spec.inner, spec.heads * spec.head_dim);
    assert_eq!(spec.video_out_heads, 1);
    assert!(!spec.vsa_gated);
    assert!(spec.dtypes_known);
    assert!(spec.diagnostics.is_empty());
    assert!(spec.unclassified.is_empty());
    spec.check_sample().unwrap();
}

#[test]
fn reads_standard_layout_and_bare_keys() {
    // 标准 4 字节头长布局。
    let tensors = spec_tensors();
    let (header, data_length) = emit_header(&tensors);
    let base = dir("standard_layout");
    let path = write_short(&base, "spec.safetensors", &header, &vec![0u8; data_length]);
    let index = Index::open(&path).unwrap();
    assert_eq!(index.data_offset(), 4 + header.len());
    assert_eq!(index.data_length(), data_length);
    expect_spec(&ModelSpec::from_header(&index).unwrap());

    // 无统一前缀。
    let bare: Vec<Tensor> = tensors
        .into_iter()
        .map(|(name, dtype, shape)| {
            (
                name.strip_prefix("weight.").unwrap().to_owned(),
                dtype,
                shape,
            )
        })
        .collect();
    let (_, index) = open_index(&base, "bare.safetensors", &bare);
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(spec.prefix, "");
    expect_spec(&spec);
}

#[test]
fn rejects_truncated_and_malformed_headers() {
    let base = dir("malformed_headers");

    // 不足 8 字节。
    let path = base.join("short.bin");
    std::fs::write(&path, [0u8; 5]).unwrap();
    assert_eq!(Index::open(&path).unwrap_err().kind(), Kind::Header);

    // 两种布局的头长都越界。
    let path = base.join("huge_length.safetensors");
    let mut bytes = 100u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    bytes.extend_from_slice(&[0u8; 8]);
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(Index::open(&path).unwrap_err().kind(), Kind::Header);

    // JSON 截断。
    let header = r#"{"a":1"#;
    let path = write_long(&base, "truncated.safetensors", header, &vec![0u8; 4]);
    assert_eq!(Index::open(&path).unwrap_err().kind(), Kind::Header);

    // 头部不是对象。
    let header = r#"[1,2]"#;
    let path = write_long(&base, "array.safetensors", header, &vec![0u8; 4]);
    assert_eq!(Index::open(&path).unwrap_err().kind(), Kind::Header);

    // 头部不是 UTF-8，标准布局也解析不出 JSON。
    let path = base.join("binary.safetensors");
    let mut bytes = 4u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(&[0xFFu8; 4]);
    bytes.extend_from_slice(&[0xFFu8; 4]);
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(Index::open(&path).unwrap_err().kind(), Kind::Header);

    // 元数据值不是字符串。
    let header = r#"{"__metadata__":{"k":1}}"#;
    let path = write_long(&base, "metadata.safetensors", header, &[]);
    assert_eq!(Index::open(&path).unwrap_err().kind(), Kind::Header);
}

#[test]
fn rejects_bad_tensor_entries() {
    let base = dir("bad_tensors");
    let ok = r#""a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    // 把完整键值项插值进对象；条目内部的括号是值，不被 format! 解析。
    let wrap = |b: &str| format!("{{{ok},{b}}}");

    let case = |file: &str, header: String, data: &[u8]| {
        let path = write_long(&base, file, &header, data);
        let error = Index::open(&path).unwrap_err();
        assert!(
            matches!(error.kind(), Kind::Header | Kind::Tensor),
            "{error}"
        );
        error
    };

    // 终点超出数据区。
    let error = case(
        "past_end.safetensors",
        wrap(r#""b":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}"#),
        &[0u8; 4],
    );
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some("b"));

    // 起点大于终点。
    case(
        "reversed.safetensors",
        wrap(r#""b":{"dtype":"F32","shape":[1],"data_offsets":[4,2]}"#),
        &[0u8; 8],
    );

    // 形状字节数与区间不符。
    case(
        "mismatch.safetensors",
        wrap(r#""b":{"dtype":"F32","shape":[2],"data_offsets":[4,8]}"#),
        &[0u8; 8],
    );

    // 未知 dtype。
    case(
        "dtype.safetensors",
        wrap(r#""b":{"dtype":"F9","shape":[1],"data_offsets":[0,4]}"#),
        &[0u8; 8],
    );

    // 缺 data_offsets。
    case(
        "no_offsets.safetensors",
        wrap(r#""b":{"dtype":"F32","shape":[1]}"#),
        &[0u8; 4],
    );

    // data_offsets 不是两项。
    case(
        "one_offset.safetensors",
        wrap(r#""b":{"dtype":"F32","shape":[1],"data_offsets":[0]}"#),
        &[0u8; 4],
    );

    // 负维度。
    case(
        "negative.safetensors",
        wrap(r#""b":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}"#),
        &[0u8; 8],
    );

    // 非整数维度。
    case(
        "fractional.safetensors",
        wrap(r#""b":{"dtype":"F32","shape":[1.5],"data_offsets":[0,4]}"#),
        &[0u8; 8],
    );

    // 维度之积溢出。
    let header = r#"{"a":{"dtype":"U8","shape":[4294967296,4294967296],"data_offsets":[0,4]}}"#;
    let error = case("overflow.safetensors", header.to_owned(), &[0u8; 4]);
    assert_eq!(error.kind(), Kind::Tensor);

    // 重复键（JSON 层拒绝）。
    let error = case("duplicate.safetensors", wrap(ok), &[0u8; 4]);
    assert_eq!(error.kind(), Kind::Header);

    // 数据区间重叠。
    let error = case(
        "overlap.safetensors",
        wrap(r#""b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#),
        &[0u8; 4],
    );
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some("b"));

    // 相邻区间允许。
    let header = wrap(r#""b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}"#);
    let path = write_long(&base, "adjacent.safetensors", &header, &[0u8; 8]);
    assert!(Index::open(&path).is_ok());
}

#[test]
fn rejects_missing_and_inconsistent_keys() {
    let base = dir("missing_keys");
    let tensors = spec_tensors();
    for name in [
        "weight.video_patch_proj.weight",
        "weight.rope.inv_freq",
        "weight.blocks.1.norm2.weight",
        "weight.token_refiner.blocks.0.attn.k_norm.weight",
        "weight.token_refiner.final_norm.weight",
        "weight.final_layer.video_out.weight",
        "weight.condition_proj.bias",
    ] {
        expect_missing_key(&base, without(tensors.clone(), name), name);
    }

    // 层内形状不一致。
    let changed = set_shape_many(
        tensors,
        &[("weight.blocks.1.attn.qkv_proj.weight", vec![500, 64])],
    );
    let (_, index) = open_index(&base, "layer_shape.safetensors", &changed);
    let error = ModelSpec::from_header(&index).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
    assert_eq!(error.layer(), Some(1));
    assert_eq!(error.key(), Some("weight.blocks.1.attn.qkv_proj.weight"));
}

#[test]
fn rejects_bad_dimension_inference() {
    let base = dir("bad_dims");
    let tensors = spec_tensors();

    // qkv 行数不能被 3×头维整除。
    let changed = set_shape_many(
        tensors.clone(),
        &[("weight.blocks.0.attn.qkv_proj.weight", vec![700, 64])],
    );
    let (_, index) = open_index(&base, "qkv.safetensors", &changed);
    assert_eq!(
        ModelSpec::from_header(&index).unwrap_err().kind(),
        Kind::Spec
    );

    // 旋转前缀超出头维。
    let changed = set_shape_many(tensors.clone(), &[("weight.rope.inv_freq", vec![6])]);
    let (_, index) = open_index(&base, "rope.safetensors", &changed);
    assert_eq!(
        ModelSpec::from_header(&index).unwrap_err().kind(),
        Kind::Spec
    );

    // 视频特征不是 4 的倍数。
    let changed = set_shape_many(
        tensors.clone(),
        &[("weight.video_patch_proj.weight", vec![64, 18])],
    );
    let (_, index) = open_index(&base, "video.safetensors", &changed);
    assert_eq!(
        ModelSpec::from_header(&index).unwrap_err().kind(),
        Kind::Spec
    );
}

#[test]
fn reports_diagnostics_and_rejects_sample() {
    let base = dir("diagnostics");
    let tensors = spec_tensors();

    // 缺音频分支：inspect 可推导，sample 拒绝。
    let changed = without(
        without(
            without(
                without(tensors.clone(), "weight.audio_patch_proj.weight"),
                "weight.audio_patch_proj.bias",
            ),
            "weight.final_layer.audio_out.weight",
        ),
        "weight.final_layer.audio_out.bias",
    );
    let (_, index) = open_index(&base, "no_audio.safetensors", &changed);
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(spec.audio_channels, 0);
    assert!(
        spec.diagnostics
            .iter()
            .any(|item| item.contains("音频分支"))
    );
    assert!(matches!(spec.check_sample(), Err(error) if error.kind() == Kind::Spec));

    // 多步输出头。
    let changed = set_shape_many(
        tensors.clone(),
        &[
            ("weight.final_layer.video_out.weight", vec![32, 64]),
            ("weight.final_layer.video_out.bias", vec![32]),
        ],
    );
    let (_, index) = open_index(&base, "multi_head.safetensors", &changed);
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(spec.video_out_heads, 2);
    assert!(matches!(spec.check_sample(), Err(error) if error.kind() == Kind::Spec));

    // VSA 门控。
    let changed = push(
        tensors.clone(),
        "weight.blocks.0.attn.to_gate_compress.weight",
        DType::BF16,
        vec![64, 64],
    );
    let (_, index) = open_index(&base, "vsa.safetensors", &changed);
    let spec = ModelSpec::from_header(&index).unwrap();
    assert!(spec.vsa_gated);
    assert!(
        spec.unclassified
            .contains(&"weight.blocks.0.attn.to_gate_compress.weight".to_owned())
    );
    assert!(matches!(spec.check_sample(), Err(error) if error.kind() == Kind::Spec));

    // 未识别精度。
    let changed = set_dtype(
        tensors.clone(),
        "weight.blocks.0.attn.qkv_proj.weight",
        DType::F8E4M3,
    );
    let (_, index) = open_index(&base, "exotic.safetensors", &changed);
    let spec = ModelSpec::from_header(&index).unwrap();
    assert!(!spec.dtypes_known);
    assert!(matches!(spec.check_sample(), Err(error) if error.kind() == Kind::Spec));

    // 未分类键单列。
    let changed = push(tensors, "weight.extra.keep", DType::F32, vec![4]);
    let (_, index) = open_index(&base, "extra.safetensors", &changed);
    let spec = ModelSpec::from_header(&index).unwrap();
    assert_eq!(spec.unclassified, vec!["weight.extra.keep".to_owned()]);
    expect_spec_except_unclassified(&spec);
}

fn expect_spec_except_unclassified(spec: &ModelSpec) {
    assert_eq!(spec.unclassified.len(), 1);
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (64, 64, 2, 32, 128)
    );
    assert_eq!((spec.layers, spec.refiner_layers), (2, 1));
    spec.check_sample().unwrap();
}
