//! Turbo LoRA 挂载与卸载。
//!
//! 合成 208 对 LoRA 文件（rank 取自仓库 catalog/v100.json 的真实
//! `rank_by_target`，底模维度取 TP4 可整除的小值），验证：
//! - 配对与核对：覆盖通过、缺对/孤儿、rank 不符、重复键、未知层名、
//!   未登记键、非有限值、未知缩放约定、跨家族；
//! - 分片融合：四卡 `fuse_rank` 重组与未分片 f32 参考
//!   $W' = W + gBA$ 的 f16 位模式逐位一致（分段行/列分片、非整齐 rank
//!   r=15/r=98、零强度、baked 与 alpha 两种缩放）；
//! - 生命周期：A→B→无适配器→A 可重复切换、失败代次释放后重载成功、
//!   refiner 失效而提示词代次不变、缓存键与驱逐；
//! - 确定性：固定基模 + 固定 LoRA，两次 fuse 逐位相同。

mod common;
use common::*;

use std::path::PathBuf;

use v100h3rt::config::ModelSpec;
use v100h3rt::error::Kind;
use v100h3rt::lora::cache::{GenerationCache, plan_fingerprint};
use v100h3rt::lora::fingerprint::{fingerprint_bytes, fingerprint_file};
use v100h3rt::lora::fuse::{ShardSpec, fuse_all_ranks, fuse_rank};
use v100h3rt::lora::parse::{
    AdapterMeta, Catalog, CatalogEntry, Proj, Reader, ScaleMode, TARGET_COUNT, Target, all_targets,
};
use v100h3rt::lora::{Scaling, Turbo};
use v100h3rt::pipeline::Family;
use v100h3rt::weights::header::{DType, Index};
use v100h3rt::weights::load::{f16_to_f32_bits, f32_to_f16_bits};
use v100h3rt::weights::shard::ShardPlan;

const CATALOG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/catalog/v100.json");
const BAKED_REL: &str =
    "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_resized_avg_rank_21_bf16.safetensors";
const BAKED2_REL: &str =
    "loras/minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_resized_avg_rank_64_bf16.safetensors";
const ALPHA_REL: &str = "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors";
const REF_REL: &str =
    "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors";
const REF8_REL: &str = "loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors";

/// TP4 可整除的小底模维度（hidden 16、inner 8、ffn 8）。
fn tiny_spec() -> ShardSpec {
    ShardSpec::new(16, 8, 8).unwrap()
}

/// A 值：−2..2、0.25 网格（BF16/FP16 可精确表示）。
fn value_a(i: usize) -> f32 {
    (((i * 11) % 17) as i32 - 8) as f32 * 0.25
}

/// B 值：−2.5..2.5、0.5 网格（BF16/FP16 可精确表示）。
fn value_b(j: usize) -> f32 {
    (((j * 17) % 11) as i32 - 5) as f32 * 0.5
}

fn bf16_bits(x: f32) -> u16 {
    // 值都在 8 位有效数内，高位即 BF16 位模式。
    let bits = x.to_bits();
    assert_eq!(bits & 0xFF, 0, "{x} 不可被 BF16 精确表示");
    ((bits >> 16) & 0xFFFF) as u16
}

/// 按 catalog 条目的 208 对 rank 构造合成 LoRA 文件（BF16、带
/// `diffusion_model.` 前缀；alpha 模式追加每目标 F32 标量）。
fn build_lora(tag: &str, entry: &CatalogEntry, spec: &ShardSpec, alpha: f32) -> PathBuf {
    let dir = dir(tag);
    let mut tensors: Vec<Tensor> = Vec::new();
    let mut data = Vec::new();
    for (target, rank) in entry.rank_by_target() {
        let (n, k) = spec.global(&target);
        let name = target.name();
        // A [r, K]
        tensors.push((
            format!("diffusion_model.{name}.lora_A.weight"),
            DType::BF16,
            vec![rank, k],
        ));
        for i in 0..rank * k {
            let bits = bf16_bits(value_a(i));
            data.extend_from_slice(&bits.to_le_bytes());
        }
        // B [N, r]
        tensors.push((
            format!("diffusion_model.{name}.lora_B.weight"),
            DType::BF16,
            vec![n, rank],
        ));
        for j in 0..n * rank {
            let bits = bf16_bits(value_b(j));
            data.extend_from_slice(&bits.to_le_bytes());
        }
        if entry.scale_mode == ScaleMode::AlphaOverRank {
            let shape = if target.index() % 2 == 0 {
                vec![]
            } else {
                vec![1]
            };
            tensors.push((format!("diffusion_model.{name}.alpha"), DType::F32, shape));
            data.extend_from_slice(&alpha.to_le_bytes());
        }
    }
    let (header, data_length) = emit_header(&tensors);
    assert_eq!(data_length, data.len());
    write_long(&dir, "lora.safetensors", &header, &data)
}

/// 全局基模 FP16 位模式（n×k 行主序）：−2.25..2.25、0.25 网格。
fn base_global(spec: &ShardSpec, target: &Target) -> Vec<u16> {
    let (n, k) = spec.global(target);
    (0..n * k)
        .map(|i| {
            let row = i / k;
            let col = i % k;
            let v = (((row * 13 + col * 7) % 19) as i32 - 9) as f32 * 0.25;
            f32_to_f16_bits(v)
        })
        .collect()
}

/// 全局 → 四卡分片（与 weights::shard::ShardKind 几何一致）。
fn shard_base(spec: &ShardSpec, target: &Target, global: &[u16]) -> [Vec<u16>; 4] {
    let (n, k) = spec.global(target);
    let mut out: [Vec<u16>; 4] = std::array::from_fn(|_| Vec::new());
    match target.proj {
        Proj::QkvProj | Proj::Fc1 => {
            let segments = if target.proj == Proj::QkvProj { 3 } else { 2 };
            let segment_rows = n / segments;
            let rows_per_rank = segment_rows / 4;
            for rank in 0..4 {
                let mut slice = vec![0u16; segments * rows_per_rank * k];
                for i in 0..segments * rows_per_rank {
                    let segment = i / rows_per_rank;
                    let local = i % rows_per_rank;
                    let global_row = segment * segment_rows + rank * rows_per_rank + local;
                    slice[i * k..(i + 1) * k]
                        .copy_from_slice(&global[global_row * k..(global_row + 1) * k]);
                }
                out[rank] = slice;
            }
        }
        Proj::OutProj | Proj::Fc2 => {
            let cols_per_rank = k / 4;
            for rank in 0..4 {
                let mut slice = vec![0u16; n * cols_per_rank];
                for row in 0..n {
                    let col0 = rank * cols_per_rank;
                    slice[row * cols_per_rank..(row + 1) * cols_per_rank]
                        .copy_from_slice(&global[row * k + col0..row * k + col0 + cols_per_rank]);
                }
                out[rank] = slice;
            }
        }
    }
    out
}

/// 四卡分片 → 全局（`shard_base` 的逆）。
fn reassemble(spec: &ShardSpec, target: &Target, rank_slices: &[Vec<u16>; 4]) -> Vec<u16> {
    let (n, k) = spec.global(target);
    let mut out = vec![0u16; n * k];
    match target.proj {
        Proj::QkvProj | Proj::Fc1 => {
            let segments = if target.proj == Proj::QkvProj { 3 } else { 2 };
            let segment_rows = n / segments;
            let rows_per_rank = segment_rows / 4;
            for rank in 0..4 {
                let slice = &rank_slices[rank];
                for i in 0..segments * rows_per_rank {
                    let segment = i / rows_per_rank;
                    let local = i % rows_per_rank;
                    let global_row = segment * segment_rows + rank * rows_per_rank + local;
                    out[global_row * k..(global_row + 1) * k]
                        .copy_from_slice(&slice[i * k..(i + 1) * k]);
                }
            }
        }
        Proj::OutProj | Proj::Fc2 => {
            let cols_per_rank = k / 4;
            for rank in 0..4 {
                let slice = &rank_slices[rank];
                for row in 0..n {
                    let col0 = rank * cols_per_rank;
                    out[row * k + col0..row * k + col0 + cols_per_rank]
                        .copy_from_slice(&slice[row * cols_per_rank..(row + 1) * cols_per_rank]);
                }
            }
        }
    }
    out
}

/// 四卡切片 → 借用数组（fuse_all_ranks 入参形态）。
fn refs4(v: &[Vec<u16>; 4]) -> [&[u16]; 4] {
    [&v[0][..], &v[1][..], &v[2][..], &v[3][..]]
}

/// 独立参考：f32 计算 $W' = W + gBA$ 后转 f16 位模式（全局 n×k）。
/// 累加顺序与 fuse 相同：j 升序，先 g×Σ，再与 W 相加。
fn reference_f16(
    spec: &ShardSpec,
    target: &Target,
    base_global: &[u16],
    a: &[f32],
    b: &[f32],
    g: f32,
) -> Vec<u16> {
    let (n, k) = spec.global(target);
    let r = a.len() / k;
    assert_eq!(b.len(), n * r);
    let mut out = vec![0u16; n * k];
    for row in 0..n {
        for col in 0..k {
            let mut acc = 0.0f32;
            for j in 0..r {
                acc += b[row * r + j] * a[j * k + col];
            }
            let total = f32::from_bits(f16_to_f32_bits(base_global[row * k + col])) + g * acc;
            out[row * k + col] = f32_to_f16_bits(total);
        }
    }
    out
}

fn catalog() -> Catalog {
    Catalog::load(std::path::Path::new(CATALOG)).unwrap()
}

fn meta_for(tag: &str, rel: &str) -> (Index, AdapterMeta, PathBuf, ShardSpec) {
    let catalog = catalog();
    let entry = catalog.entry(rel).unwrap().clone();
    let spec = tiny_spec();
    let alpha = if entry.scale_mode == ScaleMode::AlphaOverRank {
        8.0
    } else {
        0.0
    };
    let path = build_lora(tag, &entry, &spec, alpha);
    let index = Index::open(&path).unwrap();
    let meta = AdapterMeta::open(&index, &catalog, rel, &spec).unwrap();
    (index, meta, path, spec)
}

/// 追加一个张量并重建文件（数据区默认零值，extra 用给定字节）。
fn open_with(
    mut tensors: Vec<Tensor>,
    extra: (String, DType, Vec<usize>, Vec<u8>),
) -> (Index, PathBuf) {
    let (name, dtype, shape, bytes) = extra;
    tensors.push((name, dtype, shape));
    let base = dir("lora-mut");
    let (header, data_length) = emit_header(&tensors);
    let mut data = vec![0u8; data_length];
    let pos = tensors.len() - 1;
    let mut offset = 0usize;
    for (_, dtype, shape) in tensors.iter().take(pos) {
        offset += shape.iter().product::<usize>() * dtype.size_in_bytes();
    }
    data[offset..offset + bytes.len()].copy_from_slice(&bytes);
    let path = write_long(&base, "mut.safetensors", &header, &data);
    (Index::open(&path).unwrap(), path)
}

fn base_tensors_of(entry: &CatalogEntry, spec: &ShardSpec) -> Vec<Tensor> {
    let mut tensors: Vec<Tensor> = Vec::new();
    for (target, rank) in entry.rank_by_target() {
        let (n, k) = spec.global(&target);
        let name = target.name();
        tensors.push((
            format!("diffusion_model.{name}.lora_A.weight"),
            DType::BF16,
            vec![rank, k],
        ));
        tensors.push((
            format!("diffusion_model.{name}.lora_B.weight"),
            DType::BF16,
            vec![n, rank],
        ));
        if entry.scale_mode == ScaleMode::AlphaOverRank {
            tensors.push((format!("diffusion_model.{name}.alpha"), DType::F32, vec![1]));
        }
    }
    tensors
}

/// 去掉某个目标的 A/B（或 alpha）后重建文件。
fn without_target(
    entry: &CatalogEntry,
    spec: &ShardSpec,
    target: &Target,
    drop_a: bool,
    drop_b: bool,
) -> Index {
    let tensors: Vec<Tensor> = base_tensors_of(entry, spec)
        .into_iter()
        .filter(|(name, _, _)| {
            let stem = name.strip_prefix("diffusion_model.").unwrap();
            if stem != format!("{}.lora_A.weight", target.name())
                && stem != format!("{}.lora_B.weight", target.name())
            {
                return true;
            }
            if stem.ends_with(".lora_A.weight") && drop_a {
                return false;
            }
            if stem.ends_with(".lora_B.weight") && drop_b {
                return false;
            }
            true
        })
        .collect();
    let base = dir("lora-mut");
    let (header, data_length) = emit_header(&tensors);
    let path = write_long(&base, "drop.safetensors", &header, &vec![0u8; data_length]);
    Index::open(&path).unwrap()
}

// ---------------------------------------------------------------------------
// catalog 与解析核对
// ---------------------------------------------------------------------------

#[test]
fn catalog_pins_registered_adapters() {
    let catalog = catalog();
    assert_eq!(catalog.entries().len(), 5);

    let cases = [
        (BAKED_REL, ScaleMode::Baked, Family::Fl2va, 4, Turbo::Fl4V10),
        (
            BAKED2_REL,
            ScaleMode::Baked,
            Family::Fl2va,
            4,
            Turbo::Fl4V11,
        ),
        (
            ALPHA_REL,
            ScaleMode::AlphaOverRank,
            Family::Fl2va,
            8,
            Turbo::Fl8V10,
        ),
        (REF_REL, ScaleMode::Baked, Family::Ref2va, 4, Turbo::Ref4V01),
        (
            REF8_REL,
            ScaleMode::AlphaOverRank,
            Family::Ref2va,
            8,
            Turbo::Ref8V11,
        ),
    ];
    for (rel, scale_mode, family, steps, turbo) in cases {
        let entry = catalog.entry(rel).unwrap();
        assert_eq!(entry.scale_mode, scale_mode, "{rel}");
        assert_eq!(entry.family, family, "{rel}");
        assert_eq!(entry.steps, steps, "{rel}");
        assert_eq!(entry.rank_by_target().count(), TARGET_COUNT);
        turbo.validate(family, steps).unwrap();
    }

    let baked = catalog.entry(BAKED_REL).unwrap();
    // 非整齐 rank：2..94，含 15。
    let ranks: Vec<usize> = baked.rank_by_target().map(|(_, r)| r).collect();
    assert_eq!(ranks.iter().min().copied().unwrap(), 2);
    assert!(ranks.contains(&15));
    assert_eq!(ranks.iter().max().copied().unwrap(), 94);
    assert_eq!(baked.rank(&Target::main(0, Proj::QkvProj).unwrap()), 15);
    // 含 refiner 两层（rank 取自 catalog，不臆断具体值）。
    let ref_rank = baked.rank(&Target::refiner(1, Proj::Fc2).unwrap());
    assert!(ref_rank >= 1 && ranks.contains(&ref_rank));
    let ref_qkv = baked.rank(&Target::refiner(0, Proj::QkvProj).unwrap());
    assert!(ref_qkv >= 1 && ranks.contains(&ref_qkv));

    let alpha_entry = catalog.entry(ALPHA_REL).unwrap();
    let alpha_ranks: Vec<usize> = alpha_entry.rank_by_target().map(|(_, r)| r).collect();
    assert!(alpha_ranks.iter().all(|r| *r == 128 || *r == 384));
    assert_eq!(
        alpha_entry.rank(&Target::main(0, Proj::QkvProj).unwrap()),
        384
    );
}

#[test]
fn parse_baked_full_coverage() {
    let catalog = catalog();
    let entry = catalog.entry(BAKED_REL).unwrap();
    let (index, meta, path, spec) = meta_for("t-baked", BAKED_REL);

    assert_eq!(meta.scale_mode(), ScaleMode::Baked);
    assert_eq!(meta.fingerprint, fingerprint_file(&path).unwrap());
    // 再次打开指纹稳定。
    let again = AdapterMeta::open(&index, &catalog, BAKED_REL, &spec).unwrap();
    assert_eq!(meta.fingerprint, again.fingerprint);

    for target in all_targets().into_iter() {
        assert_eq!(
            meta.rank_for(&target),
            entry.rank(&target),
            "rank 核对失败：{}",
            target.name()
        );
        assert_eq!(meta.alpha_for(&target), None);
    }
    meta.validate(Family::Fl2va, Turbo::Fl4V10).unwrap();
}

#[test]
fn parse_alpha_scalars_read_per_target() {
    let catalog = catalog();
    let entry = catalog.entry(ALPHA_REL).unwrap();
    let (_index, meta, _path, _spec) = meta_for("t-alpha", ALPHA_REL);

    assert_eq!(meta.scale_mode(), ScaleMode::AlphaOverRank);
    for target in all_targets().into_iter() {
        assert_eq!(meta.alpha_for(&target), Some(8.0), "{}", target.name());
        assert_eq!(meta.rank_for(&target), entry.rank(&target));
    }
    // scaling_for：alpha 模式每目标 g = s·α/r。
    let qkv = Target::main(0, Proj::QkvProj).unwrap();
    assert_eq!(
        meta.scaling_for(&qkv).factor(384, 1.0).unwrap(),
        8.0 / 384.0
    );
}

#[test]
fn parse_orphan_and_missing_pair() {
    let catalog = catalog();
    let entry = catalog.entry(BAKED_REL).unwrap();
    let spec = tiny_spec();

    // 孤儿：只有 A（丢 B）。
    let orphan = Target::main(3, Proj::OutProj).unwrap();
    let index = without_target(entry, &spec, &orphan, false, true);
    let error = AdapterMeta::open(&index, &catalog, BAKED_REL, &spec).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert_eq!(error.key(), Some(orphan.name().as_str()));
    assert!(
        error.detail().contains(&orphan.name())
            && error.detail().contains("lora_B.weight")
            && error
                .detail()
                .contains(&format!("期望 rank {}", entry.rank(&orphan))),
        "诊断须带目标名与期望 rank：{}",
        error
    );

    // 缺对：A、B 都丢。
    let missing = Target::refiner(1, Proj::Fc1).unwrap();
    let index = without_target(entry, &spec, &missing, true, true);
    let error = AdapterMeta::open(&index, &catalog, BAKED_REL, &spec).unwrap_err();
    assert_eq!(error.key(), Some(missing.name().as_str()));
    assert!(error.detail().contains(&missing.name()));
}

#[test]
fn parse_rank_mismatch_diagnostic() {
    let catalog = catalog();
    let entry = catalog.entry(BAKED_REL).unwrap();
    let spec = tiny_spec();
    let target = Target::main(0, Proj::QkvProj).unwrap();
    let expected = entry.rank(&target);
    assert_eq!(expected, 15);

    // A 行数 16（catalog 期望 15）。
    let (n, _k) = spec.global(&target);
    let mut tensors = base_tensors_of(entry, &spec);
    let name_a = format!("diffusion_model.{}.lora_A.weight", target.name());
    let name_b = format!("diffusion_model.{}.lora_B.weight", target.name());
    for (key, _, shape) in &mut tensors {
        if *key == name_a {
            *shape = vec![16, 16];
        }
        if *key == name_b {
            *shape = vec![n, 16];
        }
    }
    let base = dir("lora-mut");
    let (header, data_length) = emit_header(&tensors);
    let path = write_long(&base, "rank.safetensors", &header, &vec![0u8; data_length]);
    let index = Index::open(&path).unwrap();
    let error = AdapterMeta::open(&index, &catalog, BAKED_REL, &spec).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert_eq!(error.key(), Some(target.name().as_str()));
    assert!(
        error.detail().contains("期望 rank 15") && error.detail().contains("实际 A 行数 16"),
        "诊断须带期望/实际 rank：{}",
        error
    );
}

#[test]
fn parse_duplicate_key_rejected() {
    let catalog = catalog();
    let entry = catalog.entry(BAKED_REL).unwrap();
    let spec = tiny_spec();
    let mut tensors = base_tensors_of(entry, &spec);
    tensors.push(tensors[0].clone()); // 同一键出现两次
    let base = dir("lora-mut");
    let (header, data_length) = emit_header(&tensors);
    let path = write_long(&base, "dup.safetensors", &header, &vec![0u8; data_length]);
    let error = Index::open(&path).unwrap_err();
    assert!(
        error.kind() == Kind::Header || error.kind() == Kind::Tensor,
        "重复键应被拒绝：{error}"
    );
}

#[test]
fn parse_unknown_layer_rejected() {
    let catalog = catalog();
    let entry = catalog.entry(BAKED_REL).unwrap();
    let spec = tiny_spec();

    // 块号越界（blocks.50）。
    for name in [
        "blocks.50.attn.qkv_proj",
        "blocks.0.attn.proj_x",
        "token_refiner.blocks.2.mlp.fc1",
    ] {
        let mut tensors = base_tensors_of(entry, &spec);
        // 去掉一个合法目标腾出位置，再塞入未知层名的 A/B。
        let drop = Target::main(9, Proj::Fc2).unwrap();
        tensors.retain(|(key, _, _)| {
            !key.ends_with(&format!("{}.lora_A.weight", drop.name()))
                && !key.ends_with(&format!("{}.lora_B.weight", drop.name()))
        });
        tensors.push((
            format!("diffusion_model.{name}.lora_A.weight"),
            DType::BF16,
            vec![2, 16],
        ));
        tensors.push((
            format!("diffusion_model.{name}.lora_B.weight"),
            DType::BF16,
            vec![16, 2],
        ));
        let base = dir("lora-mut");
        let (header, data_length) = emit_header(&tensors);
        let path = write_long(
            &base,
            "unknown.safetensors",
            &header,
            &vec![0u8; data_length],
        );
        let index = Index::open(&path).unwrap();
        let error = AdapterMeta::open(&index, &catalog, BAKED_REL, &spec).unwrap_err();
        assert_eq!(error.kind(), Kind::Tensor, "{name}: {error}");
        assert!(error.detail().contains("未知层名"), "{name}: {error}");
    }
}

#[test]
fn parse_unknown_key_rejected() {
    let catalog = catalog();
    let entry = catalog.entry(BAKED_REL).unwrap();
    let spec = tiny_spec();
    let tensors = base_tensors_of(entry, &spec);
    let index = open_with(
        tensors,
        (
            "diffusion_model.embed.weight".to_owned(),
            DType::F32,
            vec![4],
            vec![0u8; 16],
        ),
    )
    .0;
    let error = AdapterMeta::open(&index, &catalog, BAKED_REL, &spec).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert!(error.detail().contains("未登记键"), "{error}");
}

#[test]
fn parse_unknown_scaling_rejected() {
    let catalog = catalog();
    let entry = catalog.entry(BAKED_REL).unwrap();
    // 合成 catalog：scale_mode 未登记。
    let rank_json: Vec<String> = entry
        .rank_by_target()
        .map(|(t, r)| format!("\"{}\":{r}", t.name()))
        .collect();
    let text = format!(
        "{{\"root\":\"synthetic\",\"files\":[{{\"path\":\"{BAKED_REL}\",\"rank_by_target\":{{{}}},\"scale_mode\":\"mystery\",\"family\":\"fl2va\",\"steps\":4}}]}}",
        rank_json.join(",")
    );
    let base = dir("lora-mut");
    let path = base.join("catalog.json");
    std::fs::write(&path, text).unwrap();
    let error = Catalog::load(&path).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.detail().contains("未知缩放约定"), "{error}");
}

#[test]
fn parse_cross_family_rejected() {
    let (_, fl_meta, _, _) = meta_for("t-family-fl", BAKED_REL);
    let error = fl_meta
        .validate(Family::Ref2va, Turbo::Ref4V01)
        .unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert!(error.detail().contains("家族不符"), "{error}");

    // 家族对但步数不对。
    let error = fl_meta.validate(Family::Fl2va, Turbo::Fl8V10).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);

    let (_, ref_meta, _, _) = meta_for("t-family-ref", REF_REL);
    ref_meta.validate(Family::Ref2va, Turbo::Ref4V01).unwrap();
    let error = ref_meta.validate(Family::Fl2va, Turbo::Fl4V10).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
}

#[test]
fn load_nonfinite_rejected() {
    let catalog = catalog();
    let entry = catalog.entry(BAKED_REL).unwrap();
    let spec = tiny_spec();
    let target = Target::main(0, Proj::QkvProj).unwrap();

    // A 的第一个元素填 NaN（BF16 0x7FC0）。
    let tensors = base_tensors_of(entry, &spec);
    let name = format!("diffusion_model.{}.lora_A.weight", target.name());
    let mut data = Vec::new();
    let mut first_a = true;
    for (key, dtype, shape) in &tensors {
        let count = shape.iter().product::<usize>();
        for i in 0..count {
            match (dtype, i) {
                (DType::BF16, 0) if key == &name && first_a => {
                    data.extend_from_slice(&0x7FC0u16.to_le_bytes());
                    first_a = false;
                }
                (DType::BF16, _) => data.extend_from_slice(&bf16_bits(value_a(i)).to_le_bytes()),
                (DType::F32, _) => data.extend_from_slice(&8.0f32.to_le_bytes()),
                _ => panic!("意外的 dtype"),
            }
        }
    }
    let base = dir("lora-mut");
    let (header, data_length) = emit_header(&tensors);
    assert_eq!(data_length, data.len());
    let path = write_long(&base, "nan.safetensors", &header, &data);
    let index = Index::open(&path).unwrap();
    let meta = AdapterMeta::open(&index, &catalog, BAKED_REL, &spec).unwrap();
    let mut reader = Reader::new(&index).unwrap();
    let error = reader.load_matrices(&meta, &target).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert_eq!(error.key(), Some(name.as_str()));
    assert!(error.detail().contains("非有限值"), "{error}");
}

// ---------------------------------------------------------------------------
// 分片融合
// ---------------------------------------------------------------------------

fn fuse_equivalence(tag: &str, rel: &str, target: &Target, strength: f32, scaling: Scaling) {
    let catalog = catalog();
    let entry = catalog.entry(rel).unwrap();
    let spec = tiny_spec();
    let alpha = if entry.scale_mode == ScaleMode::AlphaOverRank {
        8.0
    } else {
        0.0
    };
    let path = build_lora(tag, entry, &spec, alpha);
    let index = Index::open(&path).unwrap();
    let meta = AdapterMeta::open(&index, &catalog, rel, &spec).unwrap();
    let mut reader = Reader::new(&index).unwrap();
    let (a, b) = reader.load_matrices(&meta, target).unwrap();

    let rank = entry.rank(target);
    assert_eq!(meta.rank_for(target), rank);
    assert_eq!(a.len(), rank * spec.global(target).1);
    assert_eq!(b.len(), spec.global(target).0 * rank);

    let base = base_global(&spec, target);
    let base_slices = shard_base(&spec, target, &base);
    let slices = fuse_all_ranks(
        &spec,
        refs4(&base_slices),
        &a,
        &b,
        target,
        strength,
        scaling,
    )
    .unwrap();

    let expected_elements = spec.per_rank_elements(target);
    for rank in 0..4 {
        assert_eq!(
            slices[rank].len(),
            expected_elements,
            "rank {rank} 切片长度"
        );
    }
    let reassembled = reassemble(&spec, target, &slices);
    let g = scaling.factor(rank, strength).unwrap();
    let expected = reference_f16(&spec, target, &base, &a, &b, g);
    assert_eq!(
        reassembled,
        expected,
        "{} 四卡重组与未分片参考逐位不符",
        target.name()
    );
}

#[test]
fn fuse_equivalence_all_projectors_baked() {
    // 覆盖分段行（qkv r=15 非整齐、fc1）与列分片（out_proj、fc2）。
    let t = |proj: Proj, layer: usize| Target::main(layer, proj).unwrap();
    fuse_equivalence(
        "t-fuse-0",
        BAKED_REL,
        &t(Proj::QkvProj, 0),
        1.0,
        Scaling::Baked,
    );
    fuse_equivalence(
        "t-fuse-1",
        BAKED_REL,
        &t(Proj::OutProj, 1),
        1.0,
        Scaling::Baked,
    );
    fuse_equivalence("t-fuse-2", BAKED_REL, &t(Proj::Fc1, 2), 1.0, Scaling::Baked);
    fuse_equivalence("t-fuse-3", BAKED_REL, &t(Proj::Fc2, 3), 1.0, Scaling::Baked);
    fuse_equivalence(
        "t-fuse-4",
        BAKED_REL,
        &Target::refiner(1, Proj::QkvProj).unwrap(),
        0.5,
        Scaling::Baked,
    );
}

#[test]
fn fuse_equivalence_uneven_rank_98() {
    // v1.1：qkv blocks.0 rank 98（非整齐）。
    let catalog = catalog();
    let entry = catalog.entry(BAKED2_REL).unwrap();
    let target = Target::main(0, Proj::QkvProj).unwrap();
    assert_eq!(entry.rank(&target), 98);
    fuse_equivalence("t-fuse-98", BAKED2_REL, &target, 1.0, Scaling::Baked);
}

#[test]
fn fuse_alpha_scaling_differs_from_baked() {
    // 8 步组：每目标 alpha=8、rank=128/384，g = s·α/r ≠ s。
    let catalog = catalog();
    let entry = catalog.entry(ALPHA_REL).unwrap();
    let target = Target::main(0, Proj::OutProj).unwrap();
    let rank = entry.rank(&target);
    assert_eq!(rank, 128);
    fuse_equivalence(
        "t-alpha-scale",
        ALPHA_REL,
        &target,
        1.0,
        Scaling::Alpha(8.0),
    );

    // 同一基模与 A/B，baked（g=1）与 alpha（g=8/128）结果必须不同。
    let spec = tiny_spec();
    let path = build_lora("t-alpha-scale", entry, &spec, 8.0);
    let index = Index::open(&path).unwrap();
    let meta = AdapterMeta::open(&index, &catalog, ALPHA_REL, &spec).unwrap();
    let mut reader = Reader::new(&index).unwrap();
    let (a, b) = reader.load_matrices(&meta, &target).unwrap();
    let base = base_global(&spec, &target);
    let base_slices = shard_base(&spec, &target, &base);
    let alpha_slices = fuse_all_ranks(
        &spec,
        refs4(&base_slices),
        &a,
        &b,
        &target,
        1.0,
        Scaling::Alpha(8.0),
    )
    .unwrap();
    let baked_slices = fuse_all_ranks(
        &spec,
        refs4(&base_slices),
        &a,
        &b,
        &target,
        1.0,
        Scaling::Baked,
    )
    .unwrap();
    assert_ne!(alpha_slices[0], baked_slices[0], "alpha 缩放必须改变结果");
}

#[test]
fn fuse_zero_strength_identity() {
    let targets = [
        Target::main(0, Proj::QkvProj).unwrap(),
        Target::main(1, Proj::OutProj).unwrap(),
        Target::main(2, Proj::Fc1).unwrap(),
        Target::main(3, Proj::Fc2).unwrap(),
    ];
    let tag = "t-zero";
    for (i, target) in targets.into_iter().enumerate() {
        let sub = format!("{tag}-{i}");
        fuse_equivalence(&sub, BAKED_REL, &target, 0.0, Scaling::Baked);
        // 零强度：每卡切片必须与基模切片逐位相同。
        let catalog = catalog();
        let entry = catalog.entry(BAKED_REL).unwrap();
        let spec = tiny_spec();
        let path = build_lora(&sub, entry, &spec, 0.0);
        let index = Index::open(&path).unwrap();
        let meta = AdapterMeta::open(&index, &catalog, BAKED_REL, &spec).unwrap();
        let mut reader = Reader::new(&index).unwrap();
        let (a, b) = reader.load_matrices(&meta, &target).unwrap();
        let base = base_global(&spec, &target);
        let base_slices = shard_base(&spec, &target, &base);
        let slices = fuse_all_ranks(
            &spec,
            refs4(&base_slices),
            &a,
            &b,
            &target,
            0.0,
            Scaling::Baked,
        )
        .unwrap();
        for rank in 0..4 {
            assert_eq!(slices[rank], base_slices[rank], "零强度必须逐位回到基模");
        }
    }
}

#[test]
fn fuse_deterministic() {
    let catalog = catalog();
    let entry = catalog.entry(BAKED_REL).unwrap();
    let spec = tiny_spec();
    let path = build_lora("t-deterministic", entry, &spec, 0.0);
    let index = Index::open(&path).unwrap();
    let meta = AdapterMeta::open(&index, &catalog, BAKED_REL, &spec).unwrap();
    let target = Target::main(0, Proj::QkvProj).unwrap();
    let mut reader = Reader::new(&index).unwrap();
    let (a, b) = reader.load_matrices(&meta, &target).unwrap();
    let base = base_global(&spec, &target);
    let base_slices = shard_base(&spec, &target, &base);
    let first = fuse_all_ranks(
        &spec,
        refs4(&base_slices),
        &a,
        &b,
        &target,
        1.0,
        Scaling::Baked,
    )
    .unwrap();
    let second = fuse_all_ranks(
        &spec,
        refs4(&base_slices),
        &a,
        &b,
        &target,
        1.0,
        Scaling::Baked,
    )
    .unwrap();
    for rank in 0..4 {
        assert_eq!(
            first[rank], second[rank],
            "固定基模+固定 LoRA 两次 fuse 必须逐位相同"
        );
    }
}

#[test]
fn fuse_overflow_rejected() {
    let spec = tiny_spec();
    let target = Target::main(0, Proj::Fc2).unwrap();
    let (n, k) = spec.global(&target);
    let rank = 2;
    let base_value = 65488.0f32; // FP16 可精确表示且接近 65504
    let base = vec![f32_to_f16_bits(base_value); spec.per_rank_elements(&target)];
    let a = vec![2.0f32; rank * k];
    let b = vec![2.5f32; n * rank];
    // g = 1e4 → delta = 1e4 × (2×2.5×2) = 1e5，必然越出 FP16 范围。
    let error = fuse_rank(&spec, &base, &a, &b, &target, 1, 1e4, Scaling::Baked).unwrap_err();
    assert_eq!(error.kind(), Kind::Tensor);
    assert!(error.detail().contains("FP16 范围"), "{error}");
}

#[test]
fn fuse_shape_mismatch_rejected() {
    let spec = tiny_spec();
    let target = Target::main(0, Proj::OutProj).unwrap();
    let (n, k) = spec.global(&target);
    let base = base_global(&spec, &target);
    let a = vec![1.0f32; 2 * (k - 1)]; // A 行数推导不出整数 rank
    let b = vec![1.0f32; n * 2];
    let error = fuse_rank(&spec, &base, &a, &b, &target, 0, 1.0, Scaling::Baked).unwrap_err();
    assert_eq!(error.kind(), Kind::Shape);
}

// ---------------------------------------------------------------------------
// 代次缓存与生命周期
// ---------------------------------------------------------------------------

/// TP4 兼容小底模（hidden 64、4 头 × 16、FFN 128、1 主干 + 1 refiner 层），
/// 全 F32 零值；只用于分片方案与代次键。
fn base_model(tag: &str) -> (PathBuf, Index, ModelSpec, ShardPlan) {
    let dir = dir(tag);
    let hidden = 64;
    let head_dim = 16;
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
        ("rope.inv_freq", vec![2]),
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
    for (name, shape) in &block {
        tensors.push((format!("weight.blocks.0.{name}"), DType::F32, shape.clone()));
        tensors.push((
            format!("weight.token_refiner.blocks.0.{name}"),
            DType::F32,
            shape.clone(),
        ));
    }
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.weight".to_owned(),
        DType::F32,
        vec![3 * 6 * hidden, 4],
    ));
    tensors.push((
        "weight.blocks.0.adaln_proj.linear.bias".to_owned(),
        DType::F32,
        vec![3 * 6 * hidden],
    ));

    let (header, data_length) = emit_header(&tensors);
    let path = write_long(&dir, "base.safetensors", &header, &vec![0u8; data_length]);
    let index = Index::open(&path).unwrap();
    let spec = ModelSpec::from_header(&index).unwrap();
    let plan = ShardPlan::build(&index, &spec).unwrap();
    (path, index, spec, plan)
}

/// 某适配器的“融合片”：每目标 4 元素，值可区分 rank 与适配器。
fn fake_slices(seed: u16) -> Vec<(String, Vec<u16>)> {
    all_targets()
        .into_iter()
        .map(|target| (target.name(), vec![seed, seed + 1, seed + 2, seed + 3]))
        .collect()
}

fn adapter_cache(tag: &str) -> (GenerationCache, [f32; 2]) {
    let (path, _index, _spec, plan) = base_model(tag);
    let base_fp = fingerprint_file(&path).unwrap();
    let cache = GenerationCache::new(base_fp, &plan);
    (cache, [1.0, 1.5])
}

#[test]
fn cache_switch_a_b_none_repeatable() {
    let (mut cache, _) = adapter_cache("t-cache-main");
    let fp_a = fingerprint_bytes(b"adapter-A");
    let fp_b = fingerprint_bytes(b"adapter-B");
    let prompt_at_start = cache.prompt_generation();

    // A（未命中）
    let key_a = cache.key_for(Some(fp_a), 1.0);
    let begin = cache.begin(key_a).unwrap();
    assert!(!begin.hit && !begin.base_path);
    for rank in 0..4 {
        cache
            .supply_rank(rank, fake_slices(rank as u16 + 1))
            .unwrap();
    }
    let commit = cache.commit().unwrap();
    assert!(commit.refiner_invalidated);
    assert_eq!(cache.current_slices(0).unwrap(), fake_slices(1));

    // B（未命中）
    let key_b = cache.key_for(Some(fp_b), 1.0);
    cache.begin(key_b).unwrap();
    for rank in 0..4 {
        cache
            .supply_rank(rank, fake_slices(rank as u16 + 101))
            .unwrap();
    }
    let commit = cache.commit().unwrap();
    assert!(commit.refiner_invalidated);
    assert_eq!(cache.current_slices(0).unwrap(), fake_slices(101));

    // 无适配器（基模路径）
    let key_none = cache.base_key();
    let begin = cache.begin(key_none).unwrap();
    assert!(begin.base_path);
    let commit = cache.commit().unwrap();
    assert!(commit.refiner_invalidated);
    assert_eq!(
        cache.current_slices(0),
        None,
        "基模路径无融合片（从源分片恢复）"
    );

    // 回到 A（缓存命中）
    let begin = cache.begin(key_a).unwrap();
    assert!(begin.hit);
    for rank in 0..4 {
        cache.load_rank_cached(rank).unwrap();
    }
    let commit = cache.commit().unwrap();
    assert!(commit.refiner_invalidated);
    assert_eq!(
        cache.current_slices(0).unwrap(),
        fake_slices(1),
        "命中必须逐位还原"
    );

    // 再切 A（无变化）：refiner 不失效
    cache.begin(key_a).unwrap();
    for rank in 0..4 {
        cache.load_rank_cached(rank).unwrap();
    }
    let commit = cache.commit().unwrap();
    assert!(!commit.refiner_invalidated, "无变化切换不得失效 refiner");

    // 强度位模式不同即为不同代次
    let key_a2 = cache.key_for(Some(fp_a), 1.5);
    assert_ne!(key_a, key_a2);

    assert_eq!(
        cache.prompt_generation(),
        prompt_at_start,
        "Qwen 未修改，提示词代次不变"
    );
    assert_eq!(
        cache.refiner_generation(),
        4,
        "A、B、无、A 四次真实切换各失效一次"
    );
    assert_eq!(cache.entries(), 3);
}

#[test]
fn cache_fail_release_and_reload() {
    let (mut cache, _) = adapter_cache("t-cache-fail");
    let fp_a = fingerprint_bytes(b"adapter-A");
    let fp_c = fingerprint_bytes(b"adapter-C");

    let key_a = cache.key_for(Some(fp_a), 1.0);
    cache.begin(key_a).unwrap();
    for rank in 0..4 {
        cache.supply_rank(rank, fake_slices(1)).unwrap();
    }
    cache.commit().unwrap();

    // C：rank 2 失败 → 放弃该代次，A 仍可用。
    let key_c = cache.key_for(Some(fp_c), 1.0);
    cache.begin(key_c).unwrap();
    cache.supply_rank(0, fake_slices(3)).unwrap();
    cache.supply_rank(1, fake_slices(3)).unwrap();
    // 缺 rank 2/3：直接提交被拒。
    let error = cache.commit().unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
    assert_eq!(error.rank(), Some(2));
    cache.abort(2).unwrap();
    assert_eq!(cache.current().unwrap(), &key_a, "失败代次不得提交");
    assert_eq!(cache.current_slices(0).unwrap(), fake_slices(1));

    // 重新装载可用版本：C 再来一次，四卡到齐。
    cache.begin(key_c).unwrap();
    for rank in 0..4 {
        cache
            .supply_rank(rank, fake_slices(rank as u16 + 201))
            .unwrap();
    }
    let commit = cache.commit().unwrap();
    assert!(commit.refiner_invalidated);
    assert_eq!(cache.current_slices(0).unwrap(), fake_slices(201));

    // 无代次时 abort 报错。
    let error = cache.abort(0).unwrap_err();
    assert_eq!(error.kind(), Kind::Spec);
}

#[test]
fn cache_refiner_invalidated_prompt_not() {
    let (mut cache, _) = adapter_cache("t-cache-scope");
    let fp_a = fingerprint_bytes(b"adapter-A");
    let fp_b = fingerprint_bytes(b"adapter-B");
    assert_eq!(cache.refiner_generation(), 0);
    assert_eq!(cache.prompt_generation(), 1);

    cache.begin(cache.key_for(Some(fp_a), 1.0)).unwrap();
    for rank in 0..4 {
        cache.supply_rank(rank, fake_slices(1)).unwrap();
    }
    cache.commit().unwrap();
    assert_eq!(
        (cache.refiner_generation(), cache.prompt_generation()),
        (1, 1)
    );

    cache.begin(cache.key_for(Some(fp_b), 1.0)).unwrap();
    for rank in 0..4 {
        cache.supply_rank(rank, fake_slices(101)).unwrap();
    }
    cache.commit().unwrap();
    assert_eq!(
        (cache.refiner_generation(), cache.prompt_generation()),
        (2, 1),
        "refiner 失效、提示词编码仍可复用"
    );

    cache.begin(cache.base_key()).unwrap();
    cache.commit().unwrap();
    assert_eq!(
        (cache.refiner_generation(), cache.prompt_generation()),
        (3, 1)
    );
}

#[test]
fn cache_key_distinct_and_eviction() {
    let (cache, strengths) = adapter_cache("t-cache-key");
    let fp_a = fingerprint_bytes(b"adapter-A");
    let fp_b = fingerprint_bytes(b"adapter-B");
    let none = cache.base_key();
    let a = cache.key_for(Some(fp_a), strengths[0]);
    let a_strength = cache.key_for(Some(fp_a), strengths[1]);
    let b = cache.key_for(Some(fp_b), strengths[0]);
    assert_ne!(a, b);
    assert_ne!(a, a_strength, "强度位模式必须进缓存键");
    assert_ne!(a, none);
    assert_eq!(a, cache.key_for(Some(fp_a), strengths[0]));
    assert_eq!(a.converter, 1);

    // 驱逐：容量 2，A、B、无适配器三次提交后最老的 A 被逐出。
    let mut small = {
        let (path, _index, _spec, plan) = base_model("t-cache-small");
        GenerationCache::with_capacity(fingerprint_file(&path).unwrap(), &plan, 2)
    };
    let run = |cache: &mut GenerationCache, key| {
        cache.begin(key).unwrap();
        if cache.current().is_none() || cache.current().unwrap() != &key {
            if key.adapter.is_some() {
                for rank in 0..4 {
                    cache
                        .supply_rank(rank, fake_slices(rank as u16 + 1))
                        .unwrap();
                }
            }
        } else {
            for rank in 0..4 {
                cache.load_rank_cached(rank).unwrap();
            }
        }
        cache.commit().unwrap();
    };
    let key_a = small.key_for(Some(fp_a), 1.0);
    let key_b = small.key_for(Some(fp_b), 1.0);
    run(&mut small, key_a);
    run(&mut small, key_b);
    let key_none = small.base_key();
    run(&mut small, key_none);
    assert_eq!(small.entries(), 2);
    assert!(!small.is_entry_resident(&key_a), "FIFO 应逐出最老的 A");
    assert_eq!(small.current_slices(0), None);

    // 逐出后再请求 A：重新计算并再次驻留。
    let begin = small.begin(key_a).unwrap();
    assert!(!begin.hit);
    for rank in 0..4 {
        small
            .supply_rank(rank, fake_slices(rank as u16 + 5))
            .unwrap();
    }
    small.commit().unwrap();
    assert!(small.is_entry_resident(&key_a));
    assert_eq!(small.entries(), 2);
}

#[test]
fn plan_fingerprint_and_file_fingerprint() {
    let (path, _index, _spec, plan) = base_model("t-plan");
    let fp1 = plan_fingerprint(&plan);
    let fp2 = plan_fingerprint(&plan);
    assert_eq!(fp1, fp2, "同一方案指纹必须确定");
    assert_ne!(fp1, fingerprint_bytes(b"other-plan"));

    // 同规格零值底模内容相同 → 指纹相同属预期；不同字节必须区分。
    let marker = path.parent().unwrap().join("marker-one.bin");
    std::fs::write(&marker, b"one").unwrap();
    let marker2 = path.parent().unwrap().join("marker-two.bin");
    std::fs::write(&marker2, b"two").unwrap();
    let fp_one = fingerprint_file(&marker).unwrap();
    let fp_two = fingerprint_file(&marker2).unwrap();
    assert_ne!(fp_one, fp_two);
    assert_eq!(fp_one, fingerprint_bytes(b"one"));
    assert_eq!(fp_two, fingerprint_bytes(b"two"));
    assert_eq!(
        fingerprint_file(&path).unwrap(),
        fingerprint_file(&path).unwrap()
    );
    let _ = plan;
}

// ---------------------------------------------------------------------------
// 低秩双 GEMM 挂载、分片融合与四卡代次切换（真实执行函数路径）。
// ---------------------------------------------------------------------------

/// 四 rank 基模切片 → 借用数组（`switch_generation` 入参形态）。
fn rank_refs<'a>(b: &'a [Vec<(String, Vec<u16>)>; 4]) -> [&'a [(String, Vec<u16>)]; 4] {
    [&b[0][..], &b[1][..], &b[2][..], &b[3][..]]
}

#[test]
fn execute_dual_gemm_slice_shapes_and_values() {
    use v100h3rt::lora::execute::dual_gemm_slice;
    let spec = tiny_spec();
    let r = 4;
    let cases = [
        Target::main(0, Proj::QkvProj).unwrap(),
        Target::main(0, Proj::OutProj).unwrap(),
        Target::main(0, Proj::Fc1).unwrap(),
        Target::main(0, Proj::Fc2).unwrap(),
    ];
    for target in cases {
        let (n, k) = spec.global(&target);
        // 0.25/0.5 网格：BF16/FP16 可精确表示（位模式可逐位对照）。
        let a: Vec<f32> = (0..r * k)
            .map(|i| (((i * 11) % 17) as i32 - 8) as f32 * 0.25)
            .collect();
        let b: Vec<f32> = (0..n * r)
            .map(|j| (((j * 17) % 11) as i32 - 5) as f32 * 0.5)
            .collect();
        let f16 = |v: &[f32]| v.iter().map(|&x| f32_to_f16_bits(x)).collect::<Vec<_>>();
        let a16 = f16(&a);
        let b16 = f16(&b);
        for rank in 0..4 {
            let slice = dual_gemm_slice(&spec, &a, &b, &target, rank).unwrap();
            assert_eq!(slice.rank, r, "{}", target.name());
            match target.proj {
                // 分段行分片：B 段内 1/4 行（段序与融合布局一致），A 整卡。
                Proj::QkvProj | Proj::Fc1 => {
                    let segments = if target.proj == Proj::QkvProj { 3 } else { 2 };
                    let segment_rows = n / segments;
                    let rows_per_rank = segment_rows / 4;
                    assert_eq!(slice.a, a16, "{} rank {rank}", target.name());
                    let mut want_b = Vec::with_capacity(segments * rows_per_rank * r);
                    for segment in 0..segments {
                        let first = segment * segment_rows + rank * rows_per_rank;
                        for row in first..first + rows_per_rank {
                            want_b.extend_from_slice(&b16[row * r..(row + 1) * r]);
                        }
                    }
                    assert_eq!(slice.b, want_b, "{} rank {rank}", target.name());
                }
                // 列分片：A 1/4 列段，B 整卡。
                Proj::OutProj | Proj::Fc2 => {
                    let cols_per_rank = k / 4;
                    let col0 = rank * cols_per_rank;
                    let mut want_a = Vec::with_capacity(r * cols_per_rank);
                    for row in 0..r {
                        want_a.extend_from_slice(
                            &a16[row * k + col0..row * k + col0 + cols_per_rank],
                        );
                    }
                    assert_eq!(slice.a, want_a, "{} rank {rank}", target.name());
                    assert_eq!(slice.b, b16, "{} rank {rank}", target.name());
                }
            }
        }
    }
    // 负例：rank 越界 / A 长度非 K 倍数 / B 长度不符 / 非有限 / 超 FP16 范围。
    let target = Target::main(0, Proj::QkvProj).unwrap();
    let (n, k) = spec.global(&target);
    let a = vec![0.25f32; 4 * k];
    let b = vec![0.5f32; n * 4];
    let err = dual_gemm_slice(&spec, &a, &b, &target, 4).unwrap_err();
    assert_eq!(err.rank(), Some(4));
    assert_eq!(
        dual_gemm_slice(&spec, &vec![0.25f32; k + 1], &b, &target, 0)
            .unwrap_err()
            .kind(),
        Kind::Shape
    );
    assert_eq!(
        dual_gemm_slice(&spec, &a, &vec![0.5f32; n * 4 - 1], &target, 1)
            .unwrap_err()
            .kind(),
        Kind::Shape
    );
    assert_eq!(
        dual_gemm_slice(&spec, &vec![f32::NAN; 4 * k], &b, &target, 2)
            .unwrap_err()
            .kind(),
        Kind::Tensor
    );
    let err = dual_gemm_slice(&spec, &a, &vec![70_000.0f32; n * 4], &target, 3).unwrap_err();
    assert_eq!(err.kind(), Kind::Tensor, "{}", err.detail());
}

#[test]
fn execute_dual_gemm_reference_and_fused_equivalence() {
    use v100h3rt::lora::execute::dual_gemm_reference;
    let (m, n, r, k) = (5, 7, 3, 6);
    let g = 0.375f32;
    // 确定性伪随机 [-1, 1)（无外部 crate）。
    let frac = |i: usize, salt: u64| -> f64 {
        let x = (i as u64)
            .wrapping_mul(7919)
            .wrapping_add(salt.wrapping_mul(104729));
        (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let x: Vec<f32> = (0..m * k).map(|i| frac(i, 1) as f32).collect();
    let a: Vec<f32> = (0..r * k).map(|i| frac(i, 2) as f32).collect();
    let b: Vec<f32> = (0..n * r).map(|i| frac(i, 3) as f32).collect();
    let y: Vec<f32> = (0..m * n).map(|i| frac(i, 4) as f32).collect();
    let got = dual_gemm_reference(&x, &a, &b, &y, m, n, r, k, g);
    // 独立对照：同一公式、不同分组顺序（先按 t 外积内积再累加，全 f64）。
    // 参考实现含一次 f32 存储舍入（(g·Δ) as f32 与 f32 相加），容差给
    // ~1e-6（f32 舍入量级），远高于任何语义错误（~O(1)）。
    let gf = g as f64;
    let mut max_rel = 0.0f64;
    for row in 0..m {
        for col in 0..n {
            let mut acc = y[row * n + col] as f64;
            for t in (0..k).rev() {
                let inner = (0..r)
                    .map(|j| b[col * r + j] as f64 * a[j * k + t] as f64)
                    .sum::<f64>();
                acc += gf * x[row * k + t] as f64 * inner;
            }
            let d = got[row * n + col] as f64;
            assert!(d.is_finite());
            max_rel = max_rel.max((d - acc).abs() / acc.abs().max(1e-9));
        }
    }
    assert!(
        max_rel < 1e-6,
        "f64 对照差异 {max_rel}（超舍入量级，疑似语义错误）"
    );
    // 等价性：$Y + g(XA^\top)B^\top = X(W + gBA)^\top$（低秩增量同式），
    // 与融合路径（fuse 的 $W' = W + gBA$）数值语义一致。
    let w: Vec<f32> = (0..n * k).map(|i| frac(i, 5) as f32).collect();
    let via_fused: Vec<f64> = (0..m * n)
        .map(|idx| {
            let (row, col) = (idx / n, idx % n);
            let mut acc = 0.0f64;
            for t in 0..k {
                let w_prime = (0..r)
                    .map(|j| w[col * r + j] as f64 * a[j * k + t] as f64)
                    .sum::<f64>();
                acc += x[row * k + t] as f64 * (w[col * k + t] as f64 + gf * w_prime);
            }
            acc
        })
        .collect();
    let direct: Vec<f64> = (0..m * n)
        .map(|idx| {
            let (row, col) = (idx / n, idx % n);
            let mut base = 0.0f64;
            for t in 0..k {
                base += x[row * k + t] as f64 * w[col * k + t] as f64;
            }
            base + (got[idx] as f64 - y[idx] as f64)
        })
        .collect();
    for idx in 0..m * n {
        let d = (via_fused[idx] - direct[idx]).abs();
        assert!(d < 1e-9, "双 GEMM 增量与融合增量不等（{d}）");
    }
    // g = 0：纯恒等（y 原样保留）。
    assert_eq!(dual_gemm_reference(&x, &a, &b, &y, m, n, r, k, 0.0), y);
}

#[test]
fn execute_apply_dual_gemm_validation_and_backend_missing() {
    use v100h3rt::lora::execute::apply_dual_gemm;
    use v100h3rt::runtime::ffi::bindings::{OnecatSession, OnecatStream};
    use v100h3rt::runtime::memory::DeviceSlice;
    let a: OnecatSession = 0x1000 as OnecatSession;
    let b: OnecatSession = 0x2000 as OnecatSession;
    let ds = |ptr: usize, bytes: usize, s: OnecatSession| {
        DeviceSlice::from_raw(ptr as *const std::ffi::c_void, bytes, s)
    };
    let (m, n, rank, k) = (2, 4, 3, 5);
    let g = 0.5f32;
    let x = ds(0x1000, m * k * 2, a);
    let la = ds(0x2000, rank * k * 2, a);
    let lb = ds(0x3000, n * rank * 2, a);
    let y = ds(0x4000, m * n * 2, a);
    let w = ds(0x5000, m * rank * 2, a);
    let stream = OnecatStream::null();
    // 零维度 / 非有限缩放 / 字节不符 / 跨设备：均拒绝（校验先于后端检查）。
    assert!(apply_dual_gemm(&x, &la, &lb, &y, &w, 0, n, rank, k, g, stream).is_err());
    assert!(apply_dual_gemm(&x, &la, &lb, &y, &w, m, n, rank, k, f32::NAN, stream).is_err());
    assert!(
        apply_dual_gemm(
            &ds(0x6000, m * k * 2 - 2, a),
            &la,
            &lb,
            &y,
            &w,
            m,
            n,
            rank,
            k,
            g,
            stream
        )
        .is_err()
    );
    assert!(
        apply_dual_gemm(
            &x,
            &la,
            &lb,
            &ds(0x7000, m * n * 2, b),
            &w,
            m,
            n,
            rank,
            k,
            g,
            stream
        )
        .is_err()
    );
    // 合法参数 → 默认构建「无 GPU 后端」（禁止 CPU 回退）。
    let error = apply_dual_gemm(&x, &la, &lb, &y, &w, m, n, rank, k, g, stream).unwrap_err();
    assert_eq!(error.kind(), Kind::Other, "{}", error.detail());
    assert!(
        error.detail().contains("apply_dual_gemm"),
        "{}",
        error.detail()
    );
    assert!(
        error.detail().contains("默认构建无 GPU 后端"),
        "{}",
        error.detail()
    );
}

#[test]
fn execute_check_strength() {
    use v100h3rt::lora::execute::check_strength;
    assert_eq!(check_strength(1.0, Scaling::Baked, 4).unwrap(), 1.0);
    assert_eq!(check_strength(1.5, Scaling::Alpha(8.0), 4).unwrap(), 3.0);
    assert!(check_strength(f32::NAN, Scaling::Baked, 4).is_err());
    assert!(check_strength(1.0, Scaling::Baked, 0).is_err());
}

#[test]
fn execute_switch_generation_flow_and_rollback() {
    use v100h3rt::lora::execute::{load_turbo, switch_generation};
    use v100h3rt::lora::fingerprint::fingerprint_file;
    use v100h3rt::lora::fuse::fuse_rank;

    let (base_path, _index, _spec, plan) = base_model("t-exec");
    let base_fp = fingerprint_file(&base_path).unwrap();
    let mut cache = GenerationCache::new(base_fp, &plan);

    let (_ia, meta_a, _pa, spec) = meta_for("t-exec-a", BAKED_REL);
    let (_ib, meta_b, _pb, _spec2) = meta_for("t-exec-b", BAKED2_REL);
    let tensors_a = load_turbo(&_ia, &meta_a).unwrap();
    let tensors_b = load_turbo(&_ib, &meta_b).unwrap();
    assert_eq!(tensors_a.len(), all_targets().len());

    // 每 rank 基模切片（顺序 = all_targets，形状 = per_rank_shape）。
    let base: [Vec<(String, Vec<u16>)>; 4] = std::array::from_fn(|rank| {
        all_targets()
            .iter()
            .map(|t| {
                (
                    t.name(),
                    shard_base(&spec, t, &base_global(&spec, t))[rank].clone(),
                )
            })
            .collect()
    });
    let refiner_at_start = cache.refiner_generation();

    // A（未命中 → 四卡到齐 → 提交）。
    let commit = switch_generation(
        &mut cache,
        Some(&meta_a),
        Some(&tensors_a[..]),
        &spec,
        rank_refs(&base),
        1.0,
    )
    .unwrap();
    assert!(commit.refiner_invalidated);
    assert_eq!(cache.refiner_generation(), refiner_at_start + 1);
    // 逐 rank 逐目标与独立 fuse_rank 对照（位模式逐位一致）。
    for rank in 0..4 {
        let slices = cache.current_slices(rank).unwrap();
        assert_eq!(slices.len(), all_targets().len());
        for (position, target) in all_targets().iter().enumerate() {
            assert_eq!(slices[position].0, target.name());
            let want = fuse_rank(
                &spec,
                &base[rank][position].1,
                &tensors_a[position].0,
                &tensors_a[position].1,
                target,
                rank,
                1.0,
                meta_a.scaling_for(target),
            )
            .unwrap();
            assert_eq!(slices[position].1, want, "{} rank {rank}", target.name());
        }
    }
    let slices_a_rank0 = cache.current_slices(0).unwrap().to_vec();

    // B（未命中）。
    switch_generation(
        &mut cache,
        Some(&meta_b),
        Some(&tensors_b[..]),
        &spec,
        rank_refs(&base),
        1.0,
    )
    .unwrap();

    // 回滚：rank 2 的 base 切片长度错 → 错误带 rank 2，current 代次不变。
    let mut broken = base.clone();
    for item in &mut broken[2] {
        item.1.push(0u16);
    }
    let current_before = cache.current().map(|key| key.clone());
    // A@1.5 是新代次（未驻留），走融合路径才能暴露 rank 2 失败。
    let error = switch_generation(
        &mut cache,
        Some(&meta_a),
        Some(&tensors_a[..]),
        &spec,
        rank_refs(&broken),
        1.5,
    )
    .unwrap_err();
    assert_eq!(
        error.rank(),
        Some(2),
        "失败 rank 必须带出：{}",
        error.detail()
    );
    assert_eq!(
        cache.current().map(|key| key.clone()),
        current_before,
        "回滚不得改变当前代次"
    );

    // 重试同代次（好 base）→ 成功。
    switch_generation(
        &mut cache,
        Some(&meta_a),
        Some(&tensors_a[..]),
        &spec,
        rank_refs(&base),
        1.5,
    )
    .unwrap();

    // 切回 A@1.0（缓存命中，不重算融合）→ 位模式逐位还原。
    let commit = switch_generation(
        &mut cache,
        Some(&meta_a),
        Some(&tensors_a[..]),
        &spec,
        rank_refs(&base),
        1.0,
    )
    .unwrap();
    assert!(commit.refiner_invalidated);
    assert_eq!(
        cache.current_slices(0).unwrap(),
        slices_a_rank0,
        "缓存命中必须逐位还原"
    );

    // 命中路径不受坏 base 影响（未驻留前的基模切片不再参与）。
    switch_generation(
        &mut cache,
        Some(&meta_a),
        Some(&tensors_a[..]),
        &spec,
        rank_refs(&broken),
        1.0,
    )
    .unwrap();

    // 同 key 再切 → refiner 不失效。
    let before = cache.refiner_generation();
    switch_generation(
        &mut cache,
        Some(&meta_a),
        Some(&tensors_a[..]),
        &spec,
        rank_refs(&base),
        1.0,
    )
    .unwrap();
    assert_eq!(
        cache.refiner_generation(),
        before,
        "无变化切换不得失效 refiner"
    );

    // 基模路径（meta = None）：直接提交，无融合片。
    let commit = switch_generation(&mut cache, None, None, &spec, rank_refs(&base), 1.0).unwrap();
    assert!(commit.refiner_invalidated);
    assert_eq!(cache.current_slices(0), None, "基模路径无融合片");

    // 负例：基模切片顺序错 / 矩阵个数错 → Spec（不改变 current）。
    let mut swapped = base.clone();
    swapped[0].swap(0, 1);
    let current_before = cache.current().map(|key| key.clone());
    let error = switch_generation(
        &mut cache,
        Some(&meta_a),
        Some(&tensors_a[..]),
        &spec,
        rank_refs(&swapped),
        2.0,
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Spec, "{}", error.detail());
    assert_eq!(cache.current().map(|key| key.clone()), current_before);
    let short_tensors: Vec<(Vec<f32>, Vec<f32>)> = tensors_a.iter().take(10).cloned().collect();
    let error = switch_generation(
        &mut cache,
        Some(&meta_a),
        Some(&short_tensors[..]),
        &spec,
        rank_refs(&base),
        2.0,
    )
    .unwrap_err();
    assert_eq!(error.kind(), Kind::Spec, "{}", error.detail());
}
