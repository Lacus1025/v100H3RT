//! 文本/视觉权重装载。
//!
//! FP16/BF16 safetensors 走 [crate::weights::header::Index]：先只读头部
//! 校验，再按张量区间读数据区并解码为 f32（行主序）。词嵌入经
//! [EmbedStore] 按行段取用，不整份复制进设备。
//!
//! INT4 ConvRot（11 号真实文件）是登记缺口：I8 容器两份四位值、组宽 256、
//! scale 与旋转基底的还原依赖量化解包与服务器源码对照
//! 符号、旋转方向均「待对照」）。[WeightSource::Int4ConvRot] 装载一律
//! 返回「未接通」错误，禁止伪造数值。
//!
//! 错误条件：文件不可读/头部损坏；期望键缺失（MissingKey）；
//! 形状与逻辑规格不符（Shape）；INT4 源未接通（Other）。

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::text::display::PATCH_VALUES;
use crate::text::qwen::{EmbedStore, QwenConfig, QwenLayerWeights, QwenWeights};
use crate::text::vision::{BlockWeights, MergerWeights, VisionConfig, VisionWeights};
use crate::weights::header::{DType, Index, TensorInfo};

/// 权重源。
#[derive(Clone, Debug)]
pub enum WeightSource {
    /// BF16 safetensors（合成测试资产或 BF16 文本编码器）。
    Bf16(PathBuf),
    /// FP16 safetensors。
    Fp16(PathBuf),
    /// INT4 ConvRot（11 号真实文件）。未接通：依赖量化解包与
    /// 源实现对照；装载返回「未接通」错误。
    Int4ConvRot(PathBuf),
}

impl WeightSource {
    fn dtype(&self) -> DType {
        match self {
            Self::Bf16(_) => DType::BF16,
            Self::Fp16(_) => DType::F16,
            Self::Int4ConvRot(_) => DType::I8,
        }
    }

    /// INT4 ConvRot 统一报「未接通」。
    fn unwired(&self) -> Option<Error> {
        match self {
            Self::Int4ConvRot(path) => Some(
                Error::other(format!(
                    "INT4 ConvRot 权重装载未接通（依赖量化格式解包与源实现对照；\
                     数值排列、符号、旋转方向均待验证，拒绝伪造）"
                ))
                .with_path(path.display().to_string()),
            ),
            _ => None,
        }
    }
}

/// f32 → FP16（round-to-nearest-even，溢出为 ±inf，下溢为 0）。
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = (bits >> 23) & 0xFF;
    let mantissa = bits & 0x7F_FFFF;
    if exponent == 0xFF {
        // inf / NaN。
        return sign
            | if mantissa != 0 {
                0x7E00 | ((mantissa >> 13) & 0x01FF) as u16
            } else {
                0x7C00
            };
    }
    let biased = exponent as i16 - 127 + 15;
    if biased >= 0x1F {
        return sign | 0x7C00;
    }
    if biased <= 0 {
        // f16 次正规 = m × 2^-14。半值 m = (2^23 + M) / 2^(24-biased)：
        // 仅 biased == 0（f32 指数 2^-15）时 m ≥ 0.5，且 m 恰 0.5
        // （尾数全 0）时偶舍为 0；其余 biased < 0 一律 m < 0.5 舍 0。
        if biased != 0 || mantissa == 0 {
            return sign;
        }
        return sign | 1;
    }
    let mut mant10 = mantissa >> 13;
    let remainder = mantissa & 0x1FFF;
    if remainder > 0x1000 || (remainder == 0x1000 && mant10 & 1 == 1) {
        mant10 += 1;
        if mant10 == 0x400 {
            mant10 = 0;
            // 指数进位后若溢出则为 inf。
            if biased + 1 >= 0x1F {
                return sign | 0x7C00;
            }
            return sign | (((biased + 1) as u16) << 10) | mant10 as u16;
        }
    }
    sign | ((biased as u16) << 10) | mant10 as u16
}

/// FP16 → f32。
pub fn f16_to_f32(half: u16) -> f32 {
    let sign = ((half & 0x8000) as u32) << 16;
    let exponent = (half >> 10) & 0x1F;
    let mantissa = half & 0x3FF;
    let bits = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            let mut m = mantissa as u32;
            // 次正规 m × 2^-14；左移 k 位归一后指数为 -4-k。
            let mut e: i32 = -4;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (((e + 127) as u32) << 23) | ((m & 0x3FF) as u32) << 13 | sign
        }
    } else if exponent == 0x1F {
        0x7F80_0000 | (mantissa as u32) << 13 | sign
    } else {
        (((exponent as u32) + 112) << 23) | (mantissa as u32) << 13 | sign
    };
    f32::from_bits(bits)
}

/// f32 → BF16（round-to-nearest-even）。
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let low = bits & 0xFFFF;
    let mut high = bits >> 16;
    if low > 0x8000 || (low == 0x8000 && high & 1 == 1) {
        high += 1;
    }
    high as u16
}

/// BF16 → f32。
pub fn bf16_to_f32(bf: u16) -> f32 {
    f32::from_bits((bf as u32) << 16)
}

/// 按张量条目读取数据区并解码为 f32 行主序。
/// 错误条件：dtype 不是 F16/BF16；解码失败（不应发生）。
pub(crate) fn decode_tensor(
    index: &Index,
    tensor: &TensorInfo,
    source: &WeightSource,
) -> Result<Vec<f32>> {
    let dtype = source.dtype();
    if tensor.dtype != dtype {
        return Err(Error::tensor(
            &tensor.name,
            format!("dtype {:?} 不是源精度 {dtype:?}", tensor.dtype),
        )
        .with_path(index.path().display().to_string()));
    }
    let count = tensor.element_count();
    let bytes = read_range(index, tensor)?;
    if bytes.len() != count * 2 {
        return Err(Error::tensor(
            &tensor.name,
            format!("数据区 {} 字节不是 {count} × 2", bytes.len()),
        )
        .with_path(index.path().display().to_string()));
    }
    let mut out = Vec::with_capacity(count);
    for pair in bytes.chunks_exact(2) {
        let raw = u16::from_le_bytes([pair[0], pair[1]]);
        out.push(match dtype {
            DType::F16 => f16_to_f32(raw),
            DType::BF16 => bf16_to_f32(raw),
            _ => unreachable!("dtype 已校验"),
        });
    }
    Ok(out)
}

/// 读数据区字节（相对数据区起点的 [start, end)）。
pub(crate) fn read_range(index: &Index, tensor: &TensorInfo) -> Result<Vec<u8>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    let mut file = File::open(index.path()).map_err(|error| {
        Error::io(error.to_string()).with_path(index.path().display().to_string())
    })?;
    let start = index.file_offset(tensor);
    file.seek(SeekFrom::Start(start as u64)).map_err(|error| {
        Error::io(error.to_string()).with_path(index.path().display().to_string())
    })?;
    let mut bytes = vec![0u8; tensor.byte_count()];
    file.read_exact(&mut bytes).map_err(|error| {
        Error::io(error.to_string()).with_path(index.path().display().to_string())
    })?;
    Ok(bytes)
}

/// 取一个期望形状的张量（解码 f32）。
/// 错误条件：键缺失（MissingKey）；形状不符（Shape）；源未接通。
pub(crate) fn take(
    index: &Index,
    source: &WeightSource,
    key: &str,
    shape: &[usize],
) -> Result<Vec<f32>> {
    if let Some(error) = source.unwired() {
        return Err(error);
    }
    let want: usize = shape.iter().product();
    let tensor = index
        .get(key)
        .ok_or_else(|| Error::missing_key(key).with_path(index.path().display().to_string()))?;
    if tensor.element_count() != want {
        return Err(Error::shape(format!(
            "权重 {key} 元素数 {} 不是 {:?}",
            tensor.element_count(),
            shape
        ))
        .with_key(key.to_owned())
        .with_shape(shape.to_vec())
        .with_path(index.path().display().to_string()));
    }
    decode_tensor(index, tensor, source)
}

/// 装载 Qwen 语言层权重（不含词嵌入）。
/// 键名按 catalog 11 号 schema；FP16/BF16 源用逻辑形状
/// （INT4 源的物理形状是逻辑的一半，走 Int4ConvRot 缺口）。
pub fn load_qwen(path: &Path, source: WeightSource, config: &QwenConfig) -> Result<QwenWeights> {
    if let Some(error) = source.unwired() {
        return Err(error);
    }
    let index = Index::open(path)?;
    let hidden = config.hidden;
    let q_inner = config.q_inner();
    let kv_inner = config.kv_inner();
    let ffn = config.ffn;
    let mut layers = Vec::with_capacity(config.layers);
    for layer in 0..config.layers {
        let p = format!("model.layers.{layer}");
        layers.push(QwenLayerWeights {
            input_ln: take(
                &index,
                &source,
                &format!("{p}.input_layernorm.weight"),
                &[hidden],
            )?,
            q_proj: take(
                &index,
                &source,
                &format!("{p}.self_attn.q_proj.weight"),
                &[q_inner, hidden],
            )?,
            k_proj: take(
                &index,
                &source,
                &format!("{p}.self_attn.k_proj.weight"),
                &[kv_inner, hidden],
            )?,
            v_proj: take(
                &index,
                &source,
                &format!("{p}.self_attn.v_proj.weight"),
                &[kv_inner, hidden],
            )?,
            q_norm: take(
                &index,
                &source,
                &format!("{p}.self_attn.q_norm.weight"),
                &[config.head_dim],
            )?,
            k_norm: take(
                &index,
                &source,
                &format!("{p}.self_attn.k_norm.weight"),
                &[config.head_dim],
            )?,
            o_proj: take(
                &index,
                &source,
                &format!("{p}.self_attn.o_proj.weight"),
                &[hidden, q_inner],
            )?,
            post_ln: take(
                &index,
                &source,
                &format!("{p}.post_attention_layernorm.weight"),
                &[hidden],
            )?,
            gate: take(
                &index,
                &source,
                &format!("{p}.mlp.gate_proj.weight"),
                &[ffn, hidden],
            )?,
            up: take(
                &index,
                &source,
                &format!("{p}.mlp.up_proj.weight"),
                &[ffn, hidden],
            )?,
            down: take(
                &index,
                &source,
                &format!("{p}.mlp.down_proj.weight"),
                &[hidden, ffn],
            )?,
        });
    }
    Ok(QwenWeights { layers })
}

/// 装载词嵌入为 [EmbedStore]（`[vocab, hidden]`，行段取用）。
pub fn load_embeddings(
    path: &Path,
    source: WeightSource,
    vocab: usize,
    hidden: usize,
) -> Result<EmbedStore> {
    let index = Index::open(path)?;
    let data = take(
        &index,
        &source,
        "model.embed_tokens.weight",
        &[vocab, hidden],
    )?;
    EmbedStore::new(data, vocab, hidden)
}

/// 装载视觉塔权重（键名按 catalog 11 号 schema）。
pub fn load_vision(
    path: &Path,
    source: WeightSource,
    config: &VisionConfig,
) -> Result<VisionWeights> {
    if let Some(error) = source.unwired() {
        return Err(error);
    }
    let index = Index::open(path)?;
    let hidden = config.hidden;
    let group = 4 * hidden;
    let merger = |prefix: &str, norm_dim: usize| -> Result<MergerWeights> {
        Ok(MergerWeights {
            norm_dim,
            norm: take(
                &index,
                &source,
                &format!("{prefix}.norm.weight"),
                &[norm_dim],
            )?,
            norm_bias: take(&index, &source, &format!("{prefix}.norm.bias"), &[norm_dim])?,
            fc1: take(
                &index,
                &source,
                &format!("{prefix}.linear_fc1.weight"),
                &[group, group],
            )?,
            fc1_bias: take(
                &index,
                &source,
                &format!("{prefix}.linear_fc1.bias"),
                &[group],
            )?,
            fc2: take(
                &index,
                &source,
                &format!("{prefix}.linear_fc2.weight"),
                &[config.out_dim, group],
            )?,
            fc2_bias: take(
                &index,
                &source,
                &format!("{prefix}.linear_fc2.bias"),
                &[config.out_dim],
            )?,
        })
    };
    let mut blocks = Vec::with_capacity(config.layers);
    for layer in 0..config.layers {
        let p = format!("visual.blocks.{layer}");
        blocks.push(BlockWeights {
            norm1: take(&index, &source, &format!("{p}.norm1.weight"), &[hidden])?,
            norm1_bias: take(&index, &source, &format!("{p}.norm1.bias"), &[hidden])?,
            qkv: take(
                &index,
                &source,
                &format!("{p}.attn.qkv.weight"),
                &[3 * hidden, hidden],
            )?,
            qkv_bias: take(
                &index,
                &source,
                &format!("{p}.attn.qkv.bias"),
                &[3 * hidden],
            )?,
            proj: take(
                &index,
                &source,
                &format!("{p}.attn.proj.weight"),
                &[hidden, hidden],
            )?,
            proj_bias: take(&index, &source, &format!("{p}.attn.proj.bias"), &[hidden])?,
            norm2: take(&index, &source, &format!("{p}.norm2.weight"), &[hidden])?,
            norm2_bias: take(&index, &source, &format!("{p}.norm2.bias"), &[hidden])?,
            fc1: take(
                &index,
                &source,
                &format!("{p}.mlp.linear_fc1.weight"),
                &[config.ffn, hidden],
            )?,
            fc1_bias: take(
                &index,
                &source,
                &format!("{p}.mlp.linear_fc1.bias"),
                &[config.ffn],
            )?,
            fc2: take(
                &index,
                &source,
                &format!("{p}.mlp.linear_fc2.weight"),
                &[hidden, config.ffn],
            )?,
            fc2_bias: take(
                &index,
                &source,
                &format!("{p}.mlp.linear_fc2.bias"),
                &[hidden],
            )?,
        });
    }
    Ok(VisionWeights {
        patch_proj: take(
            &index,
            &source,
            "visual.patch_embed.proj.weight",
            &[hidden, PATCH_VALUES],
        )?,
        patch_bias: take(&index, &source, "visual.patch_embed.proj.bias", &[hidden])?,
        pos_embed: take(
            &index,
            &source,
            "visual.pos_embed.weight",
            &[config.pos_grid * config.pos_grid, hidden],
        )?,
        blocks,
        merger: merger("visual.merger", hidden)?,
        deepstack: (0..3)
            .map(|level| merger(&format!("visual.deepstack_merger_list.{level}"), group))
            .collect::<Result<_>>()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_roundtrip_and_edges() {
        for value in [
            0.0f32, -0.0, 1.0, -1.0, 0.5, 0.25, 65504.0, -65504.0, 6e-5, 1e-4, 0.1, 3.14159,
        ] {
            let back = f16_to_f32(f32_to_f16(value));
            assert!(
                (back - value).abs() <= value.abs() * 1e-3 + 1e-6,
                "{value} → {back}"
            );
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(1e9)).is_infinite()); // 溢出为 inf
        assert_eq!(f16_to_f32(f32_to_f16(1e-10)), 0.0); // 下溢为 0
    }

    #[test]
    fn bf16_roundtrip_and_edges() {
        for value in [0.0f32, 1.0, -2.5, 0.1, 123456.78, -0.001] {
            let back = bf16_to_f32(f32_to_bf16(value));
            assert!(
                (back - value).abs() <= value.abs() * 1e-2 + 1e-6,
                "{value} → {back}"
            );
        }
    }
}
