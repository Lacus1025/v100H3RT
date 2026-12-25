//! 运行指标与整跑报告。
//!
//! 纯主机模块：不读 nvidia-smi、不碰 GPU。硬件组/驱动与库版本、权重摘要、
//! 形状、峰值显存由调用方以字符串或数值传入；GPU 阶段耗时由引擎按
//! `runtime::events::Timer`（CUDA event，µs）
//! 采集后传入本模块，本模块只做聚合与渲染。
//!
//! 约定
//! - 每步阶段耗时已是四个 rank 逐元素取大后的“最慢 rank”值；
//! - 并行区域（两次通信与计算重叠）独立记录，不可直接相加；
//! - 聚合统计（中位数/P90）基于预热 3 步后测 10 步的最慢 rank 每步时间。
//!
//! 单位：阶段耗时 µs，端到端墙钟 ms，峰值显存字节。

/// 每步每阶段耗时（µs，均已取最慢 rank；并行区域独立记录，不可直接相加）。
///
/// 布局：纯值类型，`Copy`；无形状。单位：微秒（库 event 计时为 f32 µs，
/// 此处加宽为 f64 供聚合）。所有权：调用方自由构造与传递。错误条件：无。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseUs {
    /// 权重装载/转换阶段（µs）。
    pub load: f64,
    /// 文本 refiner（µs）。
    pub refiner: f64,
    /// QKV 投影（µs）。
    pub qkv: f64,
    /// 双向稠密注意力（µs）。
    pub sdpa: f64,
    /// 注意力输出投影（µs）。
    pub out_proj: f64,
    /// 注意力后通信（µs，与 FFN 并行，不可与 ffn 相加）。
    pub comm_attn: f64,
    /// FFN（µs，与 comm_attn 并行）。
    pub ffn: f64,
    /// FFN 后通信（µs，独立记录，不可直接相加）。
    pub comm_ffn: f64,
    /// 采样/积分（µs）。
    pub sampling: f64,
}

impl PhaseUs {
    /// 逐元素取大（合并四个 rank 的计时）。
    ///
    /// 单位：µs。返回合并后的最慢 rank 阶段耗时。
    pub fn max(&self, other: &Self) -> Self {
        Self {
            load: self.load.max(other.load),
            refiner: self.refiner.max(other.refiner),
            qkv: self.qkv.max(other.qkv),
            sdpa: self.sdpa.max(other.sdpa),
            out_proj: self.out_proj.max(other.out_proj),
            comm_attn: self.comm_attn.max(other.comm_attn),
            ffn: self.ffn.max(other.ffn),
            comm_ffn: self.comm_ffn.max(other.comm_ffn),
            sampling: self.sampling.max(other.sampling),
        }
    }
}

/// 单步指标。
///
/// 单位：`wall_ms` 毫秒，`phases` 微秒。所有权：纯值，`Copy`。错误条件：无。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepMetrics {
    /// 步号（0 起）
    pub step: usize,
    /// 端到端墙钟（ms，主机时钟，已等待所有流）
    pub wall_ms: f64,
    /// 每阶段耗时（µs，均已取最慢 rank）
    pub phases: PhaseUs,
}

/// 排序后线性插值分位数：`rank ∈ [0,1]`，位置 = rank×(n−1)，
/// 位置落在相邻两元素之间时按线性插值取 f64。
fn quantile_sorted(sorted: &[f64], rank: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let position = rank * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = lower + 1;
    if upper >= sorted.len() {
        // rank 恰为 1（或浮点进位越界）：取末元素。
        return sorted[lower];
    }
    let frac = position - lower as f64;
    sorted[lower] * (1.0 - frac) + sorted[upper] * frac
}

/// 中位数（排序后线性插值；空切片返回 0.0，文档注明）。
///
/// 单位：与输入一致。输入不被修改（内部排序副本）。
/// 空切片返回 0.0（无样本可统计，调用方应按待在目标机测量处理）；单元素返回该元素。
pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    quantile_sorted(&sorted, 0.5)
}

/// P90（排序后线性插值，rank = 0.9×(n−1)；空切片返回 0.0，文档注明）。
///
/// 单位：与输入一致。空切片返回 0.0（无样本可统计，调用方应按待在目标机测量处理）；
/// 单元素返回该元素。
pub fn p90(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    quantile_sorted(&sorted, 0.9)
}

/// 每步时间聚合（输入为最慢 rank 的每步时间，ms）。
///
/// 单位：毫秒。空输入三项均为 0.0（无步可统计）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepStats {
    /// 每步时间中位数（ms）。
    pub median_ms: f64,
    /// 每步时间 P90（ms）。
    pub p90_ms: f64,
    /// 每步时间最大值（ms）。
    pub max_ms: f64,
}

pub fn step_stats(wall_ms: &[f64]) -> StepStats {
    let max_ms = if wall_ms.is_empty() {
        0.0
    } else {
        wall_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    StepStats {
        median_ms: median(wall_ms),
        p90_ms: p90(wall_ms),
        max_ms,
    }
}

/// 一次运行的完整报告。
///
/// 所有权：纯值，持有 `per_step` 与 `unverified` 的 `Vec` 所有权。
/// 错误条件：无（构造不做 I/O）。
#[derive(Clone, Debug)]
pub struct RunReport {
    /// 硬件组/驱动与库版本
    pub hardware: String,
    /// 权重摘要（每卡键数/字节/主干字节）
    pub weights_summary: String,
    /// 形状（T、video/audio latent 形状）
    pub shapes: String,
    /// 模型调用步数。
    pub steps: usize,
    /// 峰值显存
    pub peak_bytes: Option<u64>,
    /// 每步指标（步号 0 起，按时间顺序）。
    pub per_step: Vec<StepMetrics>,
    /// 最慢 rank 的每步时间聚合
    pub slowest: StepStats,
    /// 待在目标机验证的项目清单。
    pub unverified: Vec<String>,
}

impl RunReport {
    /// 构造报告；`slowest` 由 `per_step` 的 `wall_ms` 经 `step_stats` 计算。
    /// 单位：`wall_ms` 毫秒、`phases` 微秒、`peak_bytes` 字节。
    pub fn new(
        hardware: impl Into<String>,
        weights_summary: impl Into<String>,
        shapes: impl Into<String>,
        steps: usize,
        per_step: Vec<StepMetrics>,
        peak_bytes: Option<u64>,
        unverified: Vec<String>,
    ) -> Self {
        let wall: Vec<f64> = per_step.iter().map(|m| m.wall_ms).collect();
        Self {
            hardware: hardware.into(),
            weights_summary: weights_summary.into(),
            shapes: shapes.into(),
            steps,
            per_step,
            peak_bytes,
            slowest: step_stats(&wall),
            unverified,
        }
    }

    /// 分阶段跨步中位数（µs），顺序与 `PhaseUs` 字段一致。
    /// 输入已是最慢 rank 的每步值；并行区域各自独立，不可相加。
    fn phase_medians(&self) -> [(&'static str, f64); 9] {
        let pick = |f: fn(&PhaseUs) -> f64| {
            let values: Vec<f64> = self.per_step.iter().map(|m| f(&m.phases)).collect();
            median(&values)
        };
        [
            ("load", pick(|p| p.load)),
            ("refiner", pick(|p| p.refiner)),
            ("QKV", pick(|p| p.qkv)),
            ("SDPA", pick(|p| p.sdpa)),
            ("输出投影", pick(|p| p.out_proj)),
            ("注意力通信 (comm_attn)", pick(|p| p.comm_attn)),
            ("FFN", pick(|p| p.ffn)),
            ("FFN通信 (comm_ffn)", pick(|p| p.comm_ffn)),
            ("采样", pick(|p| p.sampling)),
        ]
    }

    /// 中文纯文本报告：硬件/权重/形状/步数；最慢 rank 每步时间（中位数/P90/最大）；
    /// 分阶段（load/refiner/QKV/SDPA/输出投影/两次通信/FFN/采样，注明并行区域不可直接
    /// 相加）；峰值；待在目标机测量项清单。
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str("H3 DiT 整跑报告（性能口径）\n");
        out.push_str(&format!("硬件: {}\n", self.hardware));
        out.push_str(&format!("权重摘要: {}\n", self.weights_summary));
        out.push_str(&format!("形状: {}\n", self.shapes));
        out.push_str(&format!("步数: {}\n", self.steps));
        let slowest = &self.slowest;
        out.push_str(&format!(
            "最慢 rank 每步时间 (ms): 中位数 {:.3}, P90 {:.3}, 最大 {:.3}\n",
            slowest.median_ms, slowest.p90_ms, slowest.max_ms
        ));
        out.push_str("分阶段 (µs, 跨步中位数；并行区域独立记录，不可直接相加):\n");
        for (label, value) in self.phase_medians() {
            out.push_str(&format!("  {label}: {:.3}\n", value));
        }
        match self.peak_bytes {
            Some(bytes) => out.push_str(&format!("峰值显存: {bytes} 字节\n")),
            None => out.push_str("峰值显存: 未验证（设备峰值查询 API 未核对）\n"),
        }
        out.push_str("待在目标机测量项:\n");
        if self.unverified.is_empty() {
            out.push_str("  （无）\n");
        } else {
            for item in &self.unverified {
                out.push_str(&format!("  - {item}\n"));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f64 近似相等（1e-9 容差，覆盖线性插值的浮点尾差）。
    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() <= 1e-9
    }

    #[test]
    fn median_and_p90_known_values() {
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        assert!(
            close(median(&values), 5.5),
            "median 应 5.5，实际 {}",
            median(&values)
        );
        assert!(
            close(p90(&values), 9.1),
            "p90 应 9.1，实际 {}",
            p90(&values)
        );
    }

    #[test]
    fn median_and_p90_order_independent() {
        let values = vec![9.0, 2.0, 7.0, 4.0, 10.0, 1.0, 6.0, 3.0, 8.0, 5.0];
        assert!(close(median(&values), 5.5));
        assert!(close(p90(&values), 9.1));
    }

    #[test]
    fn median_and_p90_single_and_empty() {
        assert_eq!(median(&[42.0]), 42.0);
        assert_eq!(p90(&[42.0]), 42.0);
        assert_eq!(median(&[]), 0.0);
        assert_eq!(p90(&[]), 0.0);
    }

    #[test]
    fn median_interpolates_counts() {
        // 偶数个：位置 0.5×1=0.5 → (1+2)/2
        assert!(close(median(&[2.0, 1.0]), 1.5));
        // 奇数个：位置 0.5×4=2 → 排序后第 3 个
        assert!(close(median(&[5.0, 1.0, 3.0, 4.0, 2.0]), 3.0));
    }

    #[test]
    fn p90_two_elements() {
        // 位置 0.9×1=0.9 → 1 + 0.9×(10−1) = 9.1
        assert!(close(p90(&[1.0, 10.0]), 9.1));
    }

    #[test]
    fn phase_us_max_is_elementwise() {
        let a = PhaseUs {
            load: 1.0,
            refiner: 9.0,
            qkv: 0.5,
            sdpa: 2.0,
            out_proj: 4.0,
            comm_attn: 8.0,
            ffn: 3.0,
            comm_ffn: 6.0,
            sampling: 7.0,
        };
        let b = PhaseUs {
            load: 5.0,
            refiner: 2.0,
            qkv: 0.9,
            sdpa: 1.5,
            out_proj: 4.0,
            comm_attn: 8.0,
            ffn: 10.0,
            comm_ffn: 6.0,
            sampling: 1.0,
        };
        let m = a.max(&b);
        assert_eq!(m.load, 5.0);
        assert_eq!(m.refiner, 9.0);
        assert_eq!(m.qkv, 0.9);
        assert_eq!(m.sdpa, 2.0);
        assert_eq!(m.out_proj, 4.0);
        assert_eq!(m.comm_attn, 8.0);
        assert_eq!(m.ffn, 10.0);
        assert_eq!(m.comm_ffn, 6.0);
        assert_eq!(m.sampling, 7.0);
        assert_eq!(a.max(&a), a);
    }

    #[test]
    fn step_stats_aggregates_slowest_rank_wall() {
        let wall: Vec<f64> = (1..=10).map(f64::from).collect();
        let stats = step_stats(&wall);
        assert!(close(stats.median_ms, 5.5));
        assert!(close(stats.p90_ms, 9.1));
        assert_eq!(stats.max_ms, 10.0);
    }

    #[test]
    fn step_stats_noninteger_and_empty() {
        // 排序后 [1.5, 2.5, 3.5]：中位数 2.5；p90 位置 0.9×2=1.8 → 2.5+0.8×1.0=3.3
        let stats = step_stats(&[3.5, 1.5, 2.5]);
        assert!(close(stats.median_ms, 2.5));
        assert!(close(stats.p90_ms, 3.3));
        assert!(close(stats.max_ms, 3.5));
        let empty = step_stats(&[]);
        assert_eq!(empty.median_ms, 0.0);
        assert_eq!(empty.p90_ms, 0.0);
        assert_eq!(empty.max_ms, 0.0);
    }

    fn phase_set(load: f64, ffn: f64) -> PhaseUs {
        PhaseUs {
            load,
            refiner: 200.0,
            qkv: 300.0,
            sdpa: 400.0,
            out_proj: 50.0,
            comm_attn: 60.0,
            ffn,
            comm_ffn: 80.0,
            sampling: 10.0,
        }
    }

    #[test]
    fn run_report_slowest_and_render_sections() {
        let per_step = vec![
            StepMetrics {
                step: 0,
                wall_ms: 10.0,
                phases: phase_set(100.0, 700.0),
            },
            StepMetrics {
                step: 1,
                wall_ms: 20.0,
                phases: phase_set(300.0, 900.0),
            },
            StepMetrics {
                step: 2,
                wall_ms: 30.0,
                phases: phase_set(500.0, 1100.0),
            },
        ];
        let report = RunReport::new(
            "4×V100 SXM2（待在目标机测量/待在目标机验证）",
            "44 张量，共 2,341,040 字节",
            "T=67, video [24, 7, 4, 6], audio [32, 2, 9]",
            3,
            per_step.clone(),
            None,
            vec![
                "GPU 计时（CUDA event）本次未执行".to_owned(),
                "峰值显存：设备峰值查询 API 未核对".to_owned(),
            ],
        );
        // slowest 由 wall_ms 计算：中位数 20；p90 位置 0.9×2=1.8 → 20+0.8×10=28
        assert!(close(report.slowest.median_ms, 20.0));
        assert!(close(report.slowest.p90_ms, 28.0));
        assert!(close(report.slowest.max_ms, 30.0));

        let text = report.render();
        assert!(text.contains("硬件: 4×V100 SXM2（待在目标机测量/待在目标机验证）"));
        assert!(text.contains("权重摘要: 44 张量，共 2,341,040 字节"));
        assert!(text.contains("形状: T=67, video [24, 7, 4, 6], audio [32, 2, 9]"));
        assert!(text.contains("步数: 3"));
        assert!(text.contains("最慢 rank 每步时间 (ms): 中位数 20.000, P90 28.000, 最大 30.000"));
        for label in [
            "load",
            "refiner",
            "QKV",
            "SDPA",
            "输出投影",
            "注意力通信",
            "FFN",
            "FFN通信",
            "采样",
        ] {
            assert!(text.contains(label), "渲染缺阶段: {label}");
        }
        assert!(text.contains("不可直接相加"));
        // 分阶段中位数来自输入计算：load [100,300,500] → 300，FFN [700,900,1100] → 900
        assert!(text.contains(&format!("  load: {:.3}\n", 300.0)));
        assert!(text.contains(&format!("  FFN: {:.3}\n", 900.0)));
        // 峰值 None → 尚未验证
        assert!(text.contains("峰值显存: 未验证（设备峰值查询 API 未核对）"));
        // 待在目标机测量项逐条列出
        assert!(text.contains("待在目标机测量项:"));
        assert!(text.contains("  - GPU 计时（CUDA event）本次未执行"));
        assert!(text.contains("  - 峰值显存：设备峰值查询 API 未核对"));
        assert_eq!(report.per_step.len(), report.steps);
    }

    #[test]
    fn run_report_render_peak_some_and_empty_unverified() {
        let per_step = vec![StepMetrics {
            step: 0,
            wall_ms: 12.5,
            phases: PhaseUs::default(),
        }];
        let report = RunReport::new(
            "待在目标机测量（待在目标机验证）",
            "待在目标机测量（待在目标机验证）",
            "待在目标机测量（待在目标机验证）",
            1,
            per_step,
            Some(12_345_678),
            Vec::new(),
        );
        let text = report.render();
        assert!(text.contains("峰值显存: 12345678 字节"));
        assert!(text.contains("待在目标机测量项:\n  （无）\n"));
        assert!(close(report.slowest.median_ms, 12.5));
        assert!(close(report.slowest.max_ms, 12.5));
    }
}
