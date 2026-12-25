//! 集成测试共享助手：合成 safetensors 文件构造与规格断言。
//!
//! 各测试 crate 只引用其中一部分助手，统一放宽死代码警告。

#![allow(dead_code)]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use v100h3rt::config::ModelSpec;
use v100h3rt::error::Kind;
use v100h3rt::weights::header::{DType, Index};

pub type Tensor = (String, DType, Vec<usize>);

pub fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "BOOL",
        DType::U8 => "U8",
        DType::I8 => "I8",
        DType::U16 => "U16",
        DType::I16 => "I16",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::U32 => "U32",
        DType::I32 => "I32",
        DType::F32 => "F32",
        DType::U64 => "U64",
        DType::I64 => "I64",
        DType::F64 => "F64",
        DType::F8E4M3 => "F8_E4M3",
        DType::F8E5M2 => "F8_E5M2",
    }
}

/// 生成 JSON 头与数据区字节数；data_offsets 按给定顺序依次排布。
pub fn emit_header(tensors: &[Tensor]) -> (String, usize) {
    let mut entries = Vec::new();
    let mut offset = 0usize;
    for (name, dtype, shape) in tensors {
        let bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
        let dimensions = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{dimensions}],\"data_offsets\":[{offset},{}]}}",
            name,
            dtype_name(*dtype),
            offset + bytes
        ));
        offset += bytes;
    }
    (format!("{{{}}}", entries.join(",")), offset)
}

/// 写入 mmh3 布局：8 字节小端头长 + JSON + 数据区。
pub fn write_long(dir: &Path, file: &str, header: &str, data: &[u8]) -> PathBuf {
    let path = dir.join(file);
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// 写入标准 safetensors 布局：4 字节小端头长 + JSON + 数据区。
pub fn write_short(dir: &Path, file: &str, header: &str, data: &[u8]) -> PathBuf {
    let path = dir.join(file);
    let mut bytes = (header.len() as u32).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// 写入稀疏文件：真实头长 + JSON + 未分配零数据区。
/// 只测头部的大规格用它，避免真的落盘几十 GB。
pub fn write_sparse(dir: &Path, file: &str, header: &str, data_length: usize) -> PathBuf {
    let path = dir.join(file);
    let mut head = (header.len() as u64).to_le_bytes().to_vec();
    head.extend_from_slice(header.as_bytes());
    let mut out = File::create(&path).unwrap();
    out.write_all(&head).unwrap();
    out.set_len(head.len() as u64 + data_length as u64).unwrap();
    path
}

pub fn dir(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("v100h3rt-header-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    path
}

/// 完整合法规格：hidden 64、2 头 × 32、FFN 128、文本 16、视频 4 通道、
/// 音频 8 通道、表 16×4、频率 4、2 主干层、1 refiner 层、单输出头。
/// 头数 2 不能被 4 整除，与样例一致：可做规格识别，不可做 TP4 分片。
pub fn spec_tensors() -> Vec<Tensor> {
    let hidden = 64;
    let head_dim = 32;
    let ffn = 128;
    let mut tensors: Vec<Tensor> = Vec::new();
    let top = [
        ("video_patch_proj.weight", vec![hidden, 16]),
        ("video_patch_proj.bias", vec![hidden]),
        ("audio_patch_proj.weight", vec![hidden, 8]),
        ("audio_patch_proj.bias", vec![hidden]),
        ("condition_proj.weight", vec![hidden, 16]),
        ("condition_proj.bias", vec![hidden]),
        ("adaln_t_table", vec![16, 4]),
        ("rope.inv_freq", vec![4]),
        ("token_refiner.final_norm.weight", vec![hidden]),
        ("final_layer.norm.weight", vec![hidden]),
        ("final_layer.adaln_proj.linear.weight", vec![2 * hidden, 4]),
        ("final_layer.adaln_proj.linear.bias", vec![2 * hidden]),
        ("final_layer.video_out.weight", vec![16, hidden]),
        ("final_layer.video_out.bias", vec![16]),
        ("final_layer.audio_out.weight", vec![8, hidden]),
        ("final_layer.audio_out.bias", vec![8]),
    ];
    for (name, shape) in top {
        tensors.push((format!("weight.{name}"), DType::F32, shape));
    }
    let block = [
        ("attn.qkv_proj.weight", vec![3 * hidden, hidden]),
        ("attn.q_norm.weight", vec![head_dim]),
        ("attn.k_norm.weight", vec![head_dim]),
        ("attn.out_proj.weight", vec![hidden, hidden]),
        ("mlp.fc1.weight", vec![2 * ffn, hidden]),
        ("mlp.fc2.weight", vec![hidden, ffn]),
        ("norm1.weight", vec![hidden]),
        ("norm2.weight", vec![hidden]),
    ];
    for layer in 0..2 {
        for (name, shape) in &block {
            tensors.push((
                format!("weight.blocks.{layer}.{name}"),
                DType::BF16,
                shape.clone(),
            ));
        }
        tensors.push((
            format!("weight.blocks.{layer}.adaln_proj.linear.weight"),
            DType::F16,
            vec![3 * 6 * hidden, 4],
        ));
        tensors.push((
            format!("weight.blocks.{layer}.adaln_proj.linear.bias"),
            DType::F16,
            vec![3 * 6 * hidden],
        ));
    }
    for layer in 0..1 {
        for (name, shape) in &block {
            tensors.push((
                format!("weight.token_refiner.blocks.{layer}.{name}"),
                DType::BF16,
                shape.clone(),
            ));
        }
    }
    tensors
}

/// 真实规格主干维度（TP4 规则）：hidden 5376、56 头 × 128（inner 7168）、
/// FFN 14336、50 层、1 refiner 层。音视频通道等无公开依据的维度取合成值，
/// 只影响复制张量，不影响主干分片与 9633792000 字节复核。
pub fn real_spec_tensors() -> Vec<Tensor> {
    let hidden = 5376;
    let head_dim = 128;
    let heads = 56;
    let inner = heads * head_dim;
    let ffn = 14336;
    let rank = 8;
    let mut tensors: Vec<Tensor> = Vec::new();
    let top = [
        ("video_patch_proj.weight", vec![hidden, 64]),
        ("video_patch_proj.bias", vec![hidden]),
        ("audio_patch_proj.weight", vec![hidden, 32]),
        ("audio_patch_proj.bias", vec![hidden]),
        ("condition_proj.weight", vec![hidden, 4096]),
        ("condition_proj.bias", vec![hidden]),
        ("adaln_t_table", vec![1025, rank]),
        ("rope.inv_freq", vec![16]),
        ("token_refiner.final_norm.weight", vec![hidden]),
        ("final_layer.norm.weight", vec![hidden]),
        (
            "final_layer.adaln_proj.linear.weight",
            vec![2 * hidden, rank],
        ),
        ("final_layer.adaln_proj.linear.bias", vec![2 * hidden]),
        ("final_layer.video_out.weight", vec![64, hidden]),
        ("final_layer.video_out.bias", vec![64]),
        ("final_layer.audio_out.weight", vec![32, hidden]),
        ("final_layer.audio_out.bias", vec![32]),
    ];
    for (name, shape) in top {
        tensors.push((format!("weight.{name}"), DType::F32, shape));
    }
    let block = [
        ("attn.qkv_proj.weight", vec![3 * inner, hidden]),
        ("attn.q_norm.weight", vec![head_dim]),
        ("attn.k_norm.weight", vec![head_dim]),
        ("attn.out_proj.weight", vec![hidden, inner]),
        ("mlp.fc1.weight", vec![2 * ffn, hidden]),
        ("mlp.fc2.weight", vec![hidden, ffn]),
        ("norm1.weight", vec![hidden]),
        ("norm2.weight", vec![hidden]),
    ];
    for layer in 0..50 {
        for (name, shape) in &block {
            tensors.push((
                format!("weight.blocks.{layer}.{name}"),
                DType::BF16,
                shape.clone(),
            ));
        }
        tensors.push((
            format!("weight.blocks.{layer}.adaln_proj.linear.weight"),
            DType::F16,
            vec![3 * 6 * hidden, rank],
        ));
        tensors.push((
            format!("weight.blocks.{layer}.adaln_proj.linear.bias"),
            DType::F16,
            vec![3 * 6 * hidden],
        ));
    }
    for layer in 0..1 {
        for (name, shape) in &block {
            tensors.push((
                format!("weight.token_refiner.blocks.{layer}.{name}"),
                DType::BF16,
                shape.clone(),
            ));
        }
    }
    tensors
}

pub fn without(mut tensors: Vec<Tensor>, name: &str) -> Vec<Tensor> {
    tensors.retain(|(key, _, _)| key != name);
    tensors
}

pub fn set_shape_many(tensors: Vec<Tensor>, changes: &[(&str, Vec<usize>)]) -> Vec<Tensor> {
    tensors
        .into_iter()
        .map(|(name, dtype, shape)| {
            let shape = changes
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, shape)| shape.clone())
                .unwrap_or(shape);
            (name, dtype, shape)
        })
        .collect()
}

pub fn set_dtype(mut tensors: Vec<Tensor>, name: &str, dtype: DType) -> Vec<Tensor> {
    for (key, item, _) in &mut tensors {
        if key == name {
            *item = dtype;
        }
    }
    tensors
}

pub fn push(mut tensors: Vec<Tensor>, name: &str, dtype: DType, shape: Vec<usize>) -> Vec<Tensor> {
    tensors.push((name.to_owned(), dtype, shape));
    tensors
}

pub fn open_index(dir: &Path, file: &str, tensors: &[Tensor]) -> (PathBuf, Index) {
    let (header, data_length) = emit_header(tensors);
    let path = write_long(dir, file, &header, &vec![0u8; data_length]);
    let index = Index::open(&path).unwrap();
    (path, index)
}

pub fn expect_spec(spec: &ModelSpec) {
    assert_eq!(
        (spec.hidden, spec.inner, spec.heads, spec.head_dim, spec.ffn),
        (64, 64, 2, 32, 128)
    );
    assert_eq!(
        (spec.layers, spec.refiner_layers, spec.text_dim),
        (2, 1, 16)
    );
    assert_eq!((spec.video_channels, spec.audio_channels), (4, 8));
    assert_eq!(
        (spec.adaln_grid, spec.adaln_rank, spec.rope_frequencies),
        (16, 4, 4)
    );
    assert_eq!(spec.video_out_heads, 1);
    assert!(!spec.vsa_gated);
    assert!(spec.dtypes_known);
    assert!(spec.diagnostics.is_empty());
    assert!(spec.unclassified.is_empty());
    spec.check_sample().unwrap();
}

pub fn expect_missing_key(dir: &Path, tensors: Vec<Tensor>, name: &str) {
    let (_, index) = open_index(dir, "missing.safetensors", &tensors);
    let error = ModelSpec::from_header(&index).unwrap_err();
    assert_eq!(error.kind(), Kind::MissingKey);
    assert_eq!(error.key(), Some(name));
    assert!(error.path().is_some());
}
