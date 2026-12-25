//! 四款目标机 Turbo 的 4/8 步完整预设。
//!
//! 每套预设绑定家族、底模、适配器、步数、强度、σ 网格、视频/音频 shift、
//! 求解器与引导方式（LoRA 规则“兼容与调度”：加速配置还要绑定 sigma 网格、
//! 视频与音频 shift、求解器、引导方式及强度；步数校验只是一道门槛）。
//! 四款 Turbo 分别绑定家族与步数（4/4/8/4），对照 `lora::Turbo::validate`。
//!
//! - `TurboPreset::load`：从 catalog/v100.json 读该适配器的
//!   family/steps/scale_mode 构造预设；强度默认 1.0（可配——8 步 FL 适配器
//!   服务器组合曾用 0.75，仅作可配示例值，标注“服务器组合线索，非默认”）；
//! - σ 网格沿用均匀网格
//!   与 Euler 作为对照”），结构上可替换为“明确给出的蒸馏网格”
//! - `forwards()` 报告实际前向次数 = 步数（终点 σ = 0 不再调用模型）；
//! - `PresetGeneration`：预设切换（不同适配器/底模/强度）时 refiner 代次 +1
//!   （接 `lora::cache` 的 refiner_generation 思想）；纯步数/网格/shift/
//!   求解器/引导变化不失效 refiner。
//!
//! 未标定项：各适配器蒸馏 σ 网格、强制保留时间点、默认引导
//! 强度——为均匀网格 + 空强制点 + 单路引导，不得宣称与目标机等价。

use crate::error::{Error, Result};
use crate::lora::Turbo;
use crate::lora::parse::{Catalog, ScaleMode};
use crate::pipeline::Family;
use crate::sampler::sigma_grid::{ForcedPoints, SigmaGrid};

/// 默认均匀网格基线 shift 值
/// 数据一致；可用 `with_grid` 覆盖，非蒸馏宣称）。
pub const DEFAULT_SHIFT_VIDEO: f32 = 12.0;
/// 音频分支默认 shift（见 `DEFAULT_SHIFT_VIDEO`）。
pub const DEFAULT_SHIFT_AUDIO: f32 = 3.0;

/// 求解器。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// 单步 Euler 基线（对照）。
    Euler,
    /// 多步求解器（res_multistep 语义，见 `sampler::multistep`）。
    ResMultistep,
}

/// 引导方式。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Guidance {
    /// 单路（BasicGuider）：不创建负分支。
    Single,
    /// 正负 CFG 两路（强度 > 1，见 `sampler::cfg`）。
    Cfg { scale: f32 },
}

impl Guidance {
    fn check(&self) -> Result<()> {
        match self {
            Self::Single => Ok(()),
            Self::Cfg { scale } => {
                if !scale.is_finite() || *scale <= 0.0 {
                    return Err(Error::spec(format!("CFG 强度 {scale} 必须为有限正数")));
                }
                Ok(())
            }
        }
    }
}

/// 一套完整的 Turbo 加速预设。
#[derive(Clone, Debug)]
pub struct TurboPreset {
    /// Turbo 变体（决定期望家族与步数）。
    pub turbo: Turbo,
    /// 底模家族（来自 catalog 条目）。
    pub family: Family,
    /// 底模 catalog 相对路径（用户显式声明；不能从适配器推导，禁止猜测）。
    pub base_rel_path: String,
    /// 适配器 catalog 相对路径（来自 catalog 条目）。
    pub adapter_rel_path: String,
    /// 步数（来自 catalog，与 turbo 核对）。
    pub steps: usize,
    /// LoRA 强度，默认 1.0。
    pub strength: f32,
    /// 缩放约定（来自 catalog）。
    pub scale_mode: ScaleMode,
    /// σ 网格。
    pub grid: SigmaGrid,
    /// 求解器（Euler 基线 / ResMultistep 对照路径）。
    pub solver: Solver,
    /// 引导方式（单路 / 正负 CFG 两路）。
    pub guidance: Guidance,
    /// 强制保留时间点（视频分支 σ）；默认空。
    forced_points: Vec<f32>,
}

impl TurboPreset {
    /// 从 catalog 读适配器 `rel_path` 的 family/steps/scale_mode 构造预设。
    ///
    /// 绑定核对：catalog 条目的 (family, steps) 必须匹配 `turbo` 的期望
    /// （即 `lora::Turbo::validate`），否则报 Spec 错误。catalog 无法区分
    /// 两款 4 步 FL 适配器（v1.0/v1.1），故 `turbo` 由调用方显式传入。
    /// 网格为均匀网格
    /// `with_grid` 覆盖）；强度默认 1.0；求解器默认 Euler；引导默认单路。
    ///
    /// 错误条件：适配器未登记在 catalog（禁止静默忽略）；
    /// (family, steps) 与 turbo 不匹配。
    pub fn load(catalog: &Catalog, turbo: Turbo, rel_path: &str) -> Result<Self> {
        let entry = catalog.entry(rel_path).ok_or_else(|| {
            Error::spec(format!(
                "适配器 {rel_path} 未登记在 catalog（仅匹配已知四款 Turbo，禁止静默忽略）"
            ))
        })?;
        turbo.validate(entry.family, entry.steps)?;
        let grid = SigmaGrid::uniform(entry.steps, DEFAULT_SHIFT_VIDEO, DEFAULT_SHIFT_AUDIO)?;
        Ok(Self {
            turbo,
            family: entry.family,
            base_rel_path: String::new(),
            adapter_rel_path: entry.path.clone(),
            steps: entry.steps,
            strength: 1.0,
            scale_mode: entry.scale_mode,
            grid,
            solver: Solver::Euler,
            guidance: Guidance::Single,
            forced_points: Vec::new(),
        })
    }

    /// 声明底模（catalog 相对路径，用户显式声明）。
    ///
    /// 错误条件：空路径。
    pub fn with_base_model(mut self, base_rel_path: &str) -> Result<Self> {
        if base_rel_path.trim().is_empty() {
            return Err(Error::spec(
                "底模路径必须显式声明（用户声明，不能从适配器推导）",
            ));
        }
        self.base_rel_path = base_rel_path.to_owned();
        Ok(self)
    }

    /// LoRA 强度（默认 1.0；8 步 FL 示例可使用 0.75）。
    pub fn with_strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }

    /// σ 网格（蒸馏网格）：长度必须与步数匹配，强制时间点不得缺失。
    ///
    /// 错误条件：网格步数 ≠ 预设步数；网格缺失强制时间点。
    pub fn with_grid(mut self, grid: SigmaGrid) -> Result<Self> {
        if grid.steps() != self.steps {
            return Err(Error::spec(format!(
                "网格步数 {} 与预设步数 {} 不符",
                grid.steps(),
                self.steps
            )));
        }
        grid.validate_against(&self)?;
        self.grid = grid;
        Ok(self)
    }

    /// 声明强制保留时间点。
    pub fn with_forced_points(mut self, points: Vec<f32>) -> Self {
        self.forced_points = points;
        self
    }

    /// 求解器。
    pub fn with_solver(mut self, solver: Solver) -> Self {
        self.solver = solver;
        self
    }

    /// 引导方式。
    pub fn with_guidance(mut self, guidance: Guidance) -> Self {
        self.guidance = guidance;
        self
    }

    /// 整体验证（执行前调用）。
    ///
    /// 错误条件：(family, steps) 与 turbo 不匹配；底模未声明；强度非有限；
    /// 引导参数非法；网格缺失强制时间点。
    pub fn validate(&self) -> Result<()> {
        self.turbo.validate(self.family, self.steps)?;
        if self.base_rel_path.trim().is_empty() {
            return Err(Error::spec("底模未声明"));
        }
        if !self.strength.is_finite() {
            return Err(Error::spec(format!("LoRA 强度 {} 非有限", self.strength)));
        }
        self.guidance.check()?;
        self.grid.validate_against(self)?;
        Ok(())
    }

    /// 报告实际前向次数 = 步数（终点 σ = 0 不再调用模型）。
    pub fn forwards(&self) -> usize {
        self.steps
    }
}

impl ForcedPoints for TurboPreset {
    fn forced_points(&self) -> &[f32] {
        &self.forced_points
    }
}

/// 预设切换的 refiner 代次跟踪（接 `lora::cache` 的 refiner_generation 思想）。
///
/// 失效（refiner 代次 +1）：底模、适配器或强度（位模式）任一不同；首次
/// 切换也计失效（与首代提交语义一致）。纯步数/网格/shift/求解器/引导变化
/// 不失效 refiner（未修改底模权重）。
#[derive(Clone, Debug)]
pub struct PresetGeneration {
    current: Option<SwitchKey>,
    refiner_generation: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SwitchKey {
    base: String,
    adapter: String,
    strength_bits: u32,
}

impl PresetGeneration {
    /// 初始状态（refiner 代次 0，尚未切换）。
    pub fn new() -> Self {
        Self {
            current: None,
            refiner_generation: 0,
        }
    }

    /// 切换到新预设，返回本次是否失效 refiner 缓存。
    pub fn switch(&mut self, preset: &TurboPreset) -> bool {
        let key = SwitchKey {
            base: preset.base_rel_path.clone(),
            adapter: preset.adapter_rel_path.clone(),
            strength_bits: preset.strength.to_bits(),
        };
        let invalidated = self.current.as_ref().map_or(true, |current| {
            current.base != key.base
                || current.adapter != key.adapter
                || current.strength_bits != key.strength_bits
        });
        if invalidated {
            self.refiner_generation += 1;
        }
        self.current = Some(key);
        invalidated
    }

    /// 当前 refiner 代次（0 = 尚未切换）。
    pub fn refiner_generation(&self) -> u64 {
        self.refiner_generation
    }
}
