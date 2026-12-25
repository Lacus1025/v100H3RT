//! 离线打包 MiniMax H3 原始 scaled E4M3FN；不量化、不合并 LoRA、不进入推理路径。
//! 输入为不可变 safetensors，输出为新目录下四份行主序 safetensors。
//! 逐张量读写，按源 dtype 计算字节偏移；写完逐段回读比对，失败不发布。
use std::{
    env,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    time::Instant,
};
use v100h3rt::{
    config::ModelSpec,
    json,
    weights::{
        header::{DType, Index, TensorInfo},
        shard::{RANKS, ShardKind, ShardPlan},
    },
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn read(f: &mut File, idx: &Index, t: &TensorInfo, b: &mut Vec<u8>) -> Result<()> {
    f.seek(SeekFrom::Start(idx.file_offset(t) as u64))?;
    b.resize(t.byte_count(), 0);
    f.read_exact(b)?;
    Ok(())
}
fn check_fp8(idx: &Index, src: &mut File, t: &TensorInfo) -> Result<()> {
    let stem = t.name.strip_suffix(".weight").ok_or("FP8 不是投影权重")?;
    let mut buf = vec![];
    let desc = idx
        .get(&format!("{stem}.comfy_quant"))
        .ok_or("缺少量化描述")?;
    if desc.dtype != DType::U8 || desc.byte_count() > 4096 {
        return Err("量化描述格式错误".into());
    }
    read(src, idx, desc, &mut buf)?;
    let q = json::parse(std::str::from_utf8(&buf)?)?;
    if q.get("format").and_then(|x| x.as_str()) != Some("float8_e4m3fn") {
        return Err("不是 E4M3FN".into());
    }
    for key in ["weight_scale", "input_scale"] {
        let Some(scale) = idx.get(&format!("{stem}.{key}")) else {
            if key == "input_scale"
                && q.get("full_precision_matrix_mult")
                    .and_then(|x| x.as_bool())
                    == Some(true)
            {
                continue;
            }
            return Err(format!("缺少 {stem}.{key}").into());
        };
        if scale.dtype != DType::F32 || !scale.shape.is_empty() {
            return Err("应为 F32 标量".into());
        }
        read(src, idx, scale, &mut buf)?;
        let x = f32::from_le_bytes(buf[..].try_into()?);
        if !x.is_finite() || x <= 0. {
            return Err(format!("无效缩放 {}: {x}", scale.name).into());
        }
    }
    Ok(())
}
fn header(idx: &Index, plan: &ShardPlan, src: &mut File) -> Result<String> {
    if !idx.metadata().is_empty() || idx.tensors().len() != plan.shards.len() {
        return Err("只接受无附加元数据、投影已融合的源文件".into());
    }
    let mut offset = 0usize;
    let mut entries = vec![];
    let mut count = 0;
    for s in &plan.shards {
        let t = idx.get(&s.key).ok_or("缺少融合投影")?;
        if !s
            .key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._".contains(&b))
        {
            return Err("不支持的键名".into());
        }
        let dtype = match t.dtype {
            DType::F8E4M3 => {
                check_fp8(idx, src, t)?;
                count += 1;
                "F8_E4M3"
            }
            DType::F32 => "F32",
            DType::BF16 => "BF16",
            DType::F16 => "F16",
            DType::U8 => "U8",
            _ => return Err("不支持的源类型".into()),
        };
        if s.key.starts_with(&format!("{}blocks.", plan.spec.prefix))
            && s.kind != ShardKind::Replicate
            && t.dtype != DType::F8E4M3
        {
            return Err("主干投影必须为原始 FP8".into());
        }
        let end = offset
            .checked_add(s.per_rank_elements * t.dtype.size_in_bytes())
            .ok_or("偏移溢出")?;
        entries.push(format!(
            r#""{}":{{"dtype":"{dtype}","shape":{:?},"data_offsets":[{offset},{end}]}}"#,
            s.key, s.per_rank_shape
        ));
        offset = end;
    }
    if count == 0 || count != 4 * plan.spec.layers {
        return Err("FP8 投影数量错误".into());
    }
    eprintln!(
        "{count} FP8 projections, {} tensors, {offset} bytes/rank",
        entries.len()
    );
    let mut h = format!("{{{}}}", entries.join(","));
    while h.len() % 8 != 0 {
        h.push(' ');
    }
    Ok(h)
}
fn pack(path: &Path, out: &Path) -> Result<()> {
    let start = Instant::now();
    let idx = Index::open(path)?;
    if idx.tensors().iter().any(|t| idx.get(&t.name) != Some(t)) {
        return Err("源张量索引与名称不一致".into());
    }
    let mut src = File::open(path)?;
    let plan = ShardPlan::build(&idx, &ModelSpec::from_header(&idx)?)?;
    let h = header(&idx, &plan, &mut src)?;
    if out.try_exists()? {
        return Err("目标目录已存在".into());
    }
    let tmp = out.with_extension(format!("tmp-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let mut run = || -> Result<()> {
        let paths: Vec<_> = (0..RANKS)
            .map(|r| tmp.join(format!("rank{r}.safetensors")))
            .collect();
        let mut global = vec![];
        let mut local = vec![];
        for verify in [false, true] {
            let mut files = vec![];
            for p in &paths {
                if verify {
                    let shard = Index::open(p)?;
                    let mut f = File::open(p)?;
                    let mut got = vec![0; shard.data_offset()];
                    f.read_exact(&mut got)?;
                    if got.get(8..) != Some(h.as_bytes()) {
                        return Err("分片头不一致".into());
                    }
                    files.push(f);
                } else {
                    let mut f = File::create_new(p)?;
                    f.write_all(&(h.len() as u64).to_le_bytes())?;
                    f.write_all(h.as_bytes())?;
                    files.push(f);
                }
            }
            for s in &plan.shards {
                let t = idx.get(&s.key).unwrap();
                read(&mut src, &idx, t, &mut global)?;
                let w = t.dtype.size_in_bytes();
                local.resize(s.per_rank_elements * w, 0);
                for (r, f) in files.iter_mut().enumerate() {
                    if verify {
                        f.read_exact(&mut local)?;
                    }
                    for op in &s.ops[r] {
                        let a = &global[op.src.start * w..op.src.end * w];
                        let b = &mut local[op.dst.start * w..op.dst.end * w];
                        if !verify {
                            b.copy_from_slice(a);
                        } else if a != b {
                            return Err(format!("rank {r} {} 回读不一致", s.key).into());
                        }
                    }
                    if !verify {
                        f.write_all(&local)?;
                    }
                }
            }
            if !verify {
                for f in files {
                    f.sync_all()?;
                }
            }
            eprintln!("verify={verify} elapsed={:?}", start.elapsed());
        }
        fs::rename(&tmp, out)?;
        Ok(())
    };
    let result = run();
    if result.is_err() {
        let _ = fs::remove_dir_all(tmp);
    }
    result
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().collect();
    if args.len() != 3 {
        return Err("pack_fp8 源.safetensors 新目录".into());
    }
    pack(Path::new(&args[1]), Path::new(&args[2]))
}

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod common;
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(dir: &Path, scale: f32) -> std::path::PathBuf {
        let mut tensors = common::spec_tensors();
        let mut extra = vec![];
        let desc = br#"{"format":"float8_e4m3fn","full_precision_matrix_mult":true}"#;
        for (key, dtype, shape) in &mut tensors {
            if key.ends_with("q_norm.weight") || key.ends_with("k_norm.weight") {
                *shape = vec![16];
            }
            if key.ends_with("inv_freq") {
                *shape = vec![2];
            }
            if key.starts_with("weight.blocks.") && shape.len() == 2 && !key.contains("adaln") {
                *dtype = DType::F8E4M3;
                let stem = key.strip_suffix(".weight").unwrap();
                extra.push((format!("{stem}.comfy_quant"), DType::U8, vec![desc.len()]));
                extra.push((format!("{stem}.weight_scale"), DType::F32, vec![]));
            }
        }
        tensors.extend(extra);
        let (head, n) = common::emit_header(&tensors);
        let mut data = Vec::with_capacity(n);
        for (k, d, s) in tensors {
            let n = s.iter().product::<usize>() * d.size_in_bytes();
            if k.ends_with(".comfy_quant") {
                data.extend_from_slice(desc);
            } else if k.ends_with(".weight_scale") {
                data.extend_from_slice(&scale.to_le_bytes());
            } else {
                data.extend((0..n).map(|i| (i % 127) as u8));
            }
        }
        common::write_long(dir, "source.safetensors", &head, &data)
    }
    #[test]
    fn preserves_qkv_segments_and_scales() -> Result<()> {
        let dir = common::dir("fp8-layout");
        let out = dir.join("tp4");
        let source = fixture(&dir, 0.25);
        pack(&source, &out)?;
        assert!(pack(&source, &out).is_err());
        for rank in 0..4 {
            let idx = Index::open(&out.join(format!("rank{rank}.safetensors")))?;
            let mut file = File::open(idx.path())?;
            let mut b = vec![];
            let q = idx.get("weight.blocks.0.attn.qkv_proj.weight").unwrap();
            assert_eq!(q.dtype, DType::F8E4M3);
            assert_eq!(q.shape, [48, 64]);
            read(&mut file, &idx, q, &mut b)?;
            for (i, v) in b.iter().enumerate() {
                assert_eq!(*v, (((i / 1024 * 4 + rank) * 1024 + i % 1024) % 127) as u8);
            }
            read(
                &mut file,
                &idx,
                idx.get("weight.blocks.0.attn.qkv_proj.weight_scale")
                    .unwrap(),
                &mut b,
            )?;
            assert_eq!(b, 0.25f32.to_le_bytes());
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }
    #[test]
    fn rejects_bad_scale_before_publish() -> Result<()> {
        let dir = common::dir("fp8-scale");
        let out = dir.join("tp4");
        let err = pack(&fixture(&dir, f32::NAN), &out).unwrap_err();
        assert!(err.to_string().contains("无效缩放"));
        assert!(!out.exists());
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
