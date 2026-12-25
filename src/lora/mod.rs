//! Turbo LoRA 挂载与卸载。
//!
//! - `parse`：从磁盘到张量（LoRA 规则 第 1–3 条）——配对、覆盖核对、缩放
//!   约定、完整内容指纹；
//! - `fuse`：分片融合 $W' = W + g\,BA$（LoRA 规则 第 4–5 条），每 rank 只
//!   形成自己的一片，FP32 累加后转 FP16；
//! - `cache`：代次缓存与生命周期（LoRA 规则 生命周期一节），四卡同代次
//!   预检/装载/提交，失败代次释放，refiner 与提示词两类失效区分；
//! - `fingerprint`：128 位内容指纹（FNV-1a，无外部 crate）。
//! - `execute`：低秩双 GEMM 挂载真实执行函数（`onecat_gemm_fp16` 上行
//!   $\alpha=1,\beta=0$ + 下行 $\alpha=g,\beta=1$ 累加）、每卡双 GEMM
//!   权重切片、四卡代次切换编排（命中走缓存、失败 `abort` 回滚、
//!   refiner 代次失效）。
//!
//! 约束：只做 FP16 主路径（FP32 累加属内部数值处理）；默认构建无 CUDA、
//! 无服务器绝对路径；缩放约定只认 catalog `scale_mode`；不猜测 checkpoint
//! 键与数值，未知约定报错。

pub mod cache;
pub mod execute;
pub mod fingerprint;
pub mod fuse;
#[cfg(feature = "sm70")]
pub(crate) mod gpu;
pub mod parse;

use crate::error::{Error, Result};
use crate::pipeline::Family;

/// 由适配器元数据确认；禁止仅凭缺少 alpha 判定预合入。
#[derive(Clone, Copy, Debug)]
pub enum Scaling {
    Baked,
    Alpha(f32),
}

impl Scaling {
    /// rank 取当前矩阵的 A 行数，不能取文件名中的平均 rank。
    pub fn factor(self, rank: usize, strength: f32) -> Result<f32> {
        if rank == 0 || !strength.is_finite() {
            return Err(Error::spec("非法 LoRA rank 或强度"));
        }
        let factor = match self {
            Self::Baked => strength,
            Self::Alpha(alpha) => strength * (alpha / rank as f32),
        };
        if !factor.is_finite() {
            return Err(Error::spec("LoRA 缩放不是有限数"));
        }
        Ok(factor)
    }
}

/// 与底模及 schedule 匹配的已登记 Turbo；同一家族/步数只能绑定对应预设。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turbo {
    Fl4V10,
    Fl4V11,
    Fl8V10,
    Ref4V01,
    /// LightX2V Ref2VA Turbo 8-step v1.1 768p（ComfyUI BF16，alpha/rank）。
    Ref8V11,
}

impl Turbo {
    pub fn validate(self, family: Family, steps: usize) -> Result<()> {
        let expected = match self {
            Self::Fl4V10 | Self::Fl4V11 => (Family::Fl2va, 4),
            Self::Fl8V10 => (Family::Fl2va, 8),
            Self::Ref4V01 => (Family::Ref2va, 4),
            Self::Ref8V11 => (Family::Ref2va, 8),
        };
        if (family, steps) != expected {
            return Err(Error::spec("Turbo 与底模家族或采样步数不匹配"));
        }
        Ok(())
    }
}
