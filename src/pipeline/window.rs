//! 长视频分窗生成——主机侧规划与融合层（默认关闭）。
//!
//! 功能：
//! - [`WindowPlan`]：把目标 [`Grid`] 切成对齐的滑动时间窗（latent 帧空间
//!   滑动，每窗子 Grid 帧数满足 k 规则 $F=17k+5$），给出每窗全局像素帧
//!   区间与音频样本区间（音频区间由 [`Grid::audio_boundary`] 导出，不另造
//!   映射）；
//! - [`noise_window`]：按全局 latent 位置取初值噪声（与
//!   `execute::init_latents` 的全局流逐位一致，重叠区无论被哪个窗覆盖都
//!   逐位相同）；
//! - [`window_weights`]：逐全局帧/逐音频样本的融合权重（重叠区线性斜坡，
//!   覆盖不变式 $\sum_w w^{(w)}(g) = 1$ 逐位成立）；
//! - [`Boundary`]：语义变化标记；跨越标记边界时边界帧只采用后窗输出
//!   （后窗权重 = 1、前窗 = 0，含该帧对应的音频样本区间）；
//! - [`assemble`]：各窗 latent 加权合成完整 latent（确定性，除两个输出
//!   向量外无分配）；
//! - [`continuity_report`]：相邻窗重叠区 rel-L2/余弦（身份连续性诊断，
//!   数据 f32、统计 f64）+ 声画同步检查（每窗音频样本区间须等于其帧区间
//!   经 [`Grid::audio_boundary`] 导出的区间，违例可报告）。
//!
//! 约束（对齐规则）：
//! - 目标时间结构以 5 个 latent 帧为周期：$[1,4,4,4,4]$ 像素帧/latent 帧
//!   （$17$ 像素帧/周期），与 `dit::layout` 的视频时间坐标
//!   （$\tfrac53 \times [1,4,4,4,4][f \bmod 5]$ 累加、$F=17k+5 \leftrightarrow
//!   T_v=5k+2$）同源。只有起点落在周期边界（latent 帧 $\equiv 0 \bmod 5$）
//!   的窗，其像素帧区间长度才是 $17k+5$（可表示）且对 $[0,F)$ 无缺口
//!   覆盖；非对齐滑动的窗帧数为 $17k+8$ 并留下像素缺口，故规划拒绝。
//! - 每窗最大 latent 帧预算 $T_{\max}\ge 2$，取整公式：
//!   $k_w=\lfloor(T_{\max}-2)/5\rfloor$、$T_w=5k_w+2\le T_{\max}$、
//!   $F_w=17k_w+5$（按预算向下取整到 $17k+5$）。
//! - 滑动步长 $S=T_w-O$（$O$ = 重叠 latent 帧）须满足 $S\equiv 0\pmod 5$
//!   （等价 $O\equiv 2\pmod 5$，保持起点周期对齐）且 $2O\le T_w$（防止三窗
//!   交叠，保证每个位置至多两窗覆盖、线性斜坡良定义）。
//! - 目标可单窗容纳（$T_v\le T_w$）时规划退化为单窗（窗 = 整个 Grid），
//!   重叠参数不使用；此时分窗路径与不分窗路径逐位一致（测试验证）。
//!
//! 形状/单位约定：
//! - 视频 latent 行主序 `[C, T, H/16, W/16]`、音频 `[Ca, 2, S]`，f32；
//!   时间单位：latent 帧（视频）、样本（音频，40 样本/秒）、像素帧（24 fps）；
//! - 全局噪声流定义：`init_latents(seed, 视频全形, 音频全形)` 的生成顺序
//!   （视频全部元素在前、音频在后），窗口噪声 = 该流在全局位置上的取值。
//!
//! 约束：
//! - 仅主机：无 CUDA 符号、无 GPU、无新增 crate；
//! - 本模块是规划/融合层，不做采样；执行器接线见 `execute::Executor`
//!   （`windowing = None` 时行为与未启用分窗逐位一致）；
//! - 每窗子前向的条件切片（关键帧全局绑定的重新锚定、参考剪辑按窗时间
//!   子段裁剪）暂不支持：执行器把完整条件集注入每窗（与不分窗语义相同）
//!   属缺口（execute 模块已记录）。

use crate::error::{Error, Result};
use crate::pipeline::Grid;

// ===========================================================================
// 规划
// ===========================================================================

/// 一个时间窗（全局坐标）。
///
/// 形状/单位：latent 帧（视频）、像素帧（24 fps）、音频 latent 样本
/// （40 样本/秒）；全部为全局坐标，左闭右开区间。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// 窗序号（0 起，按时间序）。
    pub index: usize,
    /// 窗覆盖的全局视频 latent 帧区间起点（$\equiv 0 \bmod 5$）。
    pub latent_start: usize,
    /// 窗的 latent 帧数（$5k+2$；单窗 = 目标 $T_v$）。
    pub latent_frames: usize,
    /// 窗的像素帧数（$17k+5$，k 规则可表示）。
    pub frames: usize,
    /// 窗覆盖的全局像素帧区间起点（$= S(\texttt{latent\_start})$）。
    pub frame_start: usize,
    /// 窗覆盖的全局像素帧区间终点（$=\texttt{frame\_start}+\texttt{frames}$）。
    pub frame_end: usize,
    /// 窗的音频样本区间起点（$=\texttt{Grid::audio\_boundary}(\texttt{frame\_start})$）。
    pub audio_start: usize,
    /// 窗的音频样本区间终点（$=\texttt{Grid::audio\_boundary}(\texttt{frame\_end})$）。
    pub audio_end: usize,
    /// 窗的视频 token 数（$\texttt{latent\_frames}\times(H/32)\times(W/32)$）。
    pub video_tokens: usize,
}

/// 分窗规划。
///
/// 由 [`WindowPlan::build`] 构造；`windows` 按时间序、latent 帧区间连续
/// 无缺口覆盖 $[0, T_v)$，像素帧区间连续无缺口覆盖 $[0, F)$，音频样本
/// 区间连续无缺口覆盖 $[0, T_a)$。
///
/// 形状/单位：见 [`Window`]。所有权：独立持有（规划为纯数据，可克隆）。
/// 错误条件：见 `build`。
#[derive(Clone, Debug, PartialEq)]
pub struct WindowPlan {
    grid: Grid,
    latent_h: usize,
    latent_w: usize,
    max_t: usize,
    overlap: usize,
    windows: Vec<Window>,
}

impl WindowPlan {
    /// 构造分窗规划。
    ///
    /// 参数：
    /// - `grid`：目标网格（`Grid::target` 对齐后的 $F=17k+5$、
    ///   $T_v=5k+2$、$T_a=\lfloor(5F+1)/3\rfloor$、$T_v\ge 2$）；
    /// - `latent_h` / `latent_w`：目标 latent 高宽（$H/16$、$W/16$，
    ///   正偶数；须与 `grid.video_tokens` 对账）；
    /// - `max_t`：每窗最大 latent 帧（$\ge 2$，video_t 单位）；
    /// - `overlap`：重叠长度（latent 帧，$\ge 0$；单窗时不使用，
    ///   多窗时须满足 $\texttt{overlap}\equiv 2\pmod 5$ 且 $2\cdot
    ///   \texttt{overlap}\le T_w$）。
    ///
    /// 取整与滑动（文档公式）：
    /// - 窗 k：$k_w=\min\!\big(\lfloor(T_{\max}-2)/5\rfloor,\ (T_v-2)/5\big)$，
    ///   $T_w=5k_w+2$，$F_w=17k_w+5$；
    /// - $k_w=(T_v-2)/5$（目标可单窗容纳）：单窗 $[0,T_v)$ = 整个 Grid；
    /// - 否则窗起点 $L_0^{(i)}=i\cdot S$（$S=T_w-\texttt{overlap}$，
    ///   $S\equiv 0\pmod 5$），凡 $L_0+T_w\le T_v$ 均取整窗；若最后一整窗
    ///   未触及 $T_v$，追加尾窗 $[T_v-T_w, T_v)$，其实际步长
    ///   $\Delta=T_v-T_w-L_0^{(\text{last})}$ 须满足 $\Delta\ge
    ///   \texttt{overlap}$（否则三窗交叠，报错）。
    ///
    /// 错误条件（均带诊断值）：
    /// - 网格非法（$T_v<2$、$T_v\not\equiv 2\bmod 5$、$F\not\equiv
    ///   5\bmod 17$、$F\ne 17k+5$ 与 $T_v$ 不一致、$T_a\ne
    ///   \texttt{audio\_boundary}(F)$、video_tokens 对账不符、latent 高宽
    ///   非正偶数）；
    /// - $T_{\max}<2$；$\texttt{overlap}\ge T_v$；
    /// - 多窗且 $S\equiv 0\pmod 5$ 不成立（等价 $\texttt{overlap}\not\equiv
    ///   2\pmod 5$；含 $\texttt{overlap}=0$ 的多窗——零重叠仅单窗可用）；
    /// - 多窗且 $2\cdot\texttt{overlap}>T_w$（三窗交叠）；
    /// - 尾窗实际步长 $\Delta<\texttt{overlap}$（三窗交叠）；
    /// - 中间溢出。
    pub fn build(
        grid: Grid,
        latent_h: usize,
        latent_w: usize,
        max_t: usize,
        overlap: usize,
    ) -> Result<Self> {
        if latent_h < 2 || latent_w < 2 || latent_h % 2 != 0 || latent_w % 2 != 0 {
            return Err(Error::shape(format!(
                "分窗：latent 高宽须为正偶数（2×2 patch），实为 {latent_h}×{latent_w}"
            )));
        }
        if max_t < 2 {
            return Err(Error::shape(format!(
                "分窗：每窗最大 latent 帧 {max_t} < 2（最小窗 2 latent 帧 / 5 像素帧）"
            )));
        }
        if overlap >= grid.video_t {
            return Err(Error::shape(format!(
                "分窗：重叠 {overlap} ≥ 目标 latent 帧数 {}（重叠须小于目标时长）",
                grid.video_t
            )));
        }
        // 网格自洽（Grid::target 产物恒满足；手工构造的网格在此拦截）。
        let k_grid = grid.video_t.saturating_sub(2) / 5;
        if grid.video_t < 2 || grid.video_t % 5 != 2 || grid.frames % 17 != 5 {
            return Err(Error::shape(format!(
                "分窗：网格不满足 k 规则（T_v={}/F={}，须 T_v=5k+2、F=17k+5）",
                grid.video_t, grid.frames
            )));
        }
        if 17 * k_grid + 5 != grid.frames {
            return Err(Error::shape(format!(
                "分窗：网格 T_v={} 与 F={} 不一致（须 F=17k+5、k=(T_v-2)/5={k_grid}）",
                grid.video_t, grid.frames
            )));
        }
        if grid.audio_t != Grid::audio_boundary(grid.frames) {
            return Err(Error::shape(format!(
                "分窗：网格 T_a={} ≠ audio_boundary(F)={}（须由 frames→audio 映射导出）",
                grid.audio_t,
                Grid::audio_boundary(grid.frames)
            )));
        }
        let spatial = (latent_h / 2)
            .checked_mul(latent_w / 2)
            .ok_or_else(|| Error::shape("分窗：latent 高宽 token 推导溢出"))?;
        let expected_tokens = spatial
            .checked_mul(grid.video_t)
            .ok_or_else(|| Error::shape("分窗：video_tokens 推导溢出"))?;
        if grid.video_tokens != expected_tokens {
            return Err(Error::shape(format!(
                "分窗：video_tokens={} ≠ latent 高宽×T_v 推导 {expected_tokens}（{latent_h}×{latent_w}）",
                grid.video_tokens
            )));
        }

        let k_budget = (max_t - 2) / 5;
        let k_w = k_budget.min(k_grid);

        let windows = if k_w == k_grid {
            // 单窗：窗 = 整个 Grid（与不分窗路径逐位一致的前提）。
            vec![Window {
                index: 0,
                latent_start: 0,
                latent_frames: grid.video_t,
                frames: grid.frames,
                frame_start: 0,
                frame_end: grid.frames,
                audio_start: 0,
                audio_end: grid.audio_t,
                video_tokens: grid.video_tokens,
            }]
        } else {
            let t_w = 5 * k_w + 2;
            let frames_w = 17 * k_w + 5;
            if overlap >= t_w {
                return Err(Error::shape("分窗：重叠须小于单窗长度"));
            }
            let step = t_w - overlap;
            if step % 5 != 0 {
                return Err(Error::shape(format!(
                    "分窗：步长 S=T_w-overlap={step} 不是 5 的倍数（须 overlap≡2 mod 5，overlap={overlap}、T_w={t_w}）；零重叠仅单窗可用，非对齐滑动会使窗帧数变为 17k+8 且覆盖出现缺口"
                )));
            }
            if 2 * overlap > t_w {
                return Err(Error::shape(format!(
                    "分窗：重叠 {overlap} 使 2×overlap > T_w={t_w}（三窗交叠，线性斜坡良定义要求 2×overlap ≤ T_w）"
                )));
            }
            let mut starts: Vec<usize> = Vec::new();
            let mut start = 0usize;
            while start + t_w <= grid.video_t {
                starts.push(start);
                if start == grid.video_t - t_w {
                    break;
                }
                start += step;
            }
            if *starts.last().unwrap() + t_w < grid.video_t {
                // 尾窗：起点 = T_v - T_w（≡ 0 mod 5，因 T_v、T_w 均 ≡ 2 mod 5）。
                let tail = grid.video_t - t_w;
                let delta = tail - *starts.last().unwrap();
                if delta < overlap {
                    return Err(Error::shape(format!(
                        "分窗：尾窗实际步长 Δ={delta} < 重叠 {overlap}（三窗交叠）；请调大每窗 latent 预算或减小重叠"
                    )));
                }
                starts.push(tail);
            }
            starts
                .into_iter()
                .enumerate()
                .map(|(index, latent_start)| {
                    let frame_start = latent_frame_pixel_start(latent_start);
                    let frame_end = frame_start + frames_w;
                    Ok(Window {
                        index,
                        latent_start,
                        latent_frames: t_w,
                        frames: frames_w,
                        frame_start,
                        frame_end,
                        audio_start: Grid::audio_boundary(frame_start),
                        audio_end: Grid::audio_boundary(frame_end),
                        video_tokens: t_w
                            .checked_mul(spatial)
                            .ok_or_else(|| Error::shape("分窗：窗 video_tokens 溢出"))?,
                    })
                })
                .collect::<Result<Vec<Window>>>()?
        };

        // 覆盖不变式（latent / 像素帧 / 音频三条时间轴均连续无缺口）。
        let last = windows.len() - 1;
        for (i, window) in windows.iter().enumerate() {
            if i == 0 {
                if window.latent_start != 0 || window.frame_start != 0 || window.audio_start != 0 {
                    return Err(Error::other("分窗：首窗未从 0 开始（内部错误）"));
                }
            } else {
                let prev = &windows[i - 1];
                if window.latent_start >= prev.latent_start + prev.latent_frames {
                    return Err(Error::other(format!(
                        "分窗：latent 覆盖在帧 {} 出现缺口（内部错误）",
                        prev.latent_start + prev.latent_frames
                    )));
                }
                if window.frame_start >= prev.frame_end {
                    return Err(Error::other(format!(
                        "分窗：像素帧覆盖在 {} 出现缺口（内部错误）",
                        prev.frame_end
                    )));
                }
                if window.audio_start >= prev.audio_end {
                    return Err(Error::other(format!(
                        "分窗：音频覆盖在样本 {} 出现缺口（内部错误）",
                        prev.audio_end
                    )));
                }
            }
        }
        let end = &windows[last];
        if end.latent_start + end.latent_frames != grid.video_t
            || end.frame_end != grid.frames
            || end.audio_end != grid.audio_t
        {
            return Err(Error::other("分窗：末窗未覆盖到目标终点（内部错误）"));
        }

        Ok(Self {
            grid,
            latent_h,
            latent_w,
            max_t,
            overlap,
            windows,
        })
    }

    /// 目标网格。
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// 每窗最大 latent 帧预算（video_t 单位）。
    pub fn max_t(&self) -> usize {
        self.max_t
    }

    /// 重叠长度（latent 帧；单窗规划下未使用，构造值原样返回）。
    pub fn overlap(&self) -> usize {
        self.overlap
    }

    /// latent 高宽（$H/16$、$W/16$）。
    pub fn latent_spatial(&self) -> (usize, usize) {
        (self.latent_h, self.latent_w)
    }

    /// 窗数。
    pub fn window_count(&self) -> usize {
        self.windows.len()
    }

    /// 全部窗（按时间序）。
    pub fn windows(&self) -> &[Window] {
        &self.windows
    }

    /// 取窗（越界报 Spec）。
    pub fn window(&self, index: usize) -> Result<&Window> {
        self.windows.get(index).ok_or_else(|| {
            Error::spec(format!(
                "分窗：窗序号 {index} 越界（共 {} 窗）",
                self.windows.len()
            ))
        })
    }

    /// 窗的子 Grid。
    ///
    /// `frames` = 窗像素帧数（$17k+5$）、`video_t` = 窗 latent 帧数
    /// （$5k+2$）、`video_tokens` 同窗；`audio_t` = 窗音频样本区间长度
    /// $\texttt{audio\_end}-\texttt{audio\_start}$——由帧区间经
    /// [`Grid::audio_boundary`] 两端导出（5:3 有理速率下与
    /// $\texttt{audio\_boundary}(\texttt{frames})$ 相差至多 1 样本的边界进位，
    /// 窗音频 latent 定义在其全局样本区间上，故以区间长度为准）。
    pub fn sub_grid(&self, index: usize) -> Result<Grid> {
        let window = self.window(index)?;
        Ok(Grid {
            frames: window.frames,
            video_t: window.latent_frames,
            audio_t: window.audio_end - window.audio_start,
            video_tokens: window.video_tokens,
        })
    }

    /// 窗的视频/音频 latent 形状（通道维留空由调用方填）：
    /// 视频 `[_, T, H/16, W/16]`、音频 `[_, 2, 样本区间长度]`。
    pub fn window_shapes(&self, index: usize) -> Result<([usize; 2], usize)> {
        let window = self.window(index)?;
        Ok((
            [window.latent_frames, self.latent_h * self.latent_w],
            window.audio_end - window.audio_start,
        ))
    }
}

/// latent 帧 → 像素帧边界：latent 帧 $L=5m+r$ 始于像素帧
/// $S(L)=17m+[0,1,5,9,13][r]$（$[1,4,4,4,4]$ 像素帧/latent 帧的累加，
/// 与 `dit::layout` 的视频时间结构同源；对齐点 $L\equiv 0\bmod 5$ 处
/// $S(L)=17m$）。
fn latent_frame_pixel_start(latent: usize) -> usize {
    const CUM: [usize; 5] = [0, 1, 5, 9, 13];
    let m = latent / 5;
    17 * m + CUM[latent % 5]
}

// ===========================================================================
// 噪声全局索引
// ===========================================================================

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;

fn splitmix_finalizer(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// `SplitMix64::new(seed)` 第 `index` 次（0 起）`next_u64()` 输出。
///
/// O(1) 直达式（SplitMix64 状态等差推进）：
/// $\texttt{state}_i = \texttt{seed} + (i+1)\cdot\gamma$，
/// 输出 $\texttt{finalizer}(\texttt{state}_i)$——与逐步调用逐位一致
/// （测试验证）。
fn splitmix_at(seed: u64, index: u64) -> u64 {
    let state = seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index + 1));
    splitmix_finalizer(state)
}

/// `SplitMix64::new(seed)` 第 `index` 次（0 起）`next_normal()` 输出
/// （Box-Muller 余弦支，f64 中间量、f32 结果）——与逐步调用逐位一致
/// （测试验证）。
fn normal_at(seed: u64, index: u64) -> f32 {
    let u1 = 1.0 - (splitmix_at(seed, index * 2) >> 11) as f64 / (1u64 << 53) as f64;
    let u2 = (splitmix_at(seed, index * 2 + 1) >> 11) as f64 / (1u64 << 53) as f64;
    let radius = (-2.0 * u1.ln()).sqrt();
    (radius * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

/// 窗初值噪声（全局索引）。
///
/// 全局噪声流定义：`execute::init_latents(seed, 视频全形, 音频全形)` 的
/// 生成顺序——先视频全部元素（行主序 `[C, T_v, H, W]` 线性化，线性位置
/// $p_v = c\,T_vHW + t\,HW + yW + x$），后音频（`[Ca, 2, S]` 线性化，
/// 组合位置 $p_a = V + c\cdot 2S + \texttt{side}\cdot S + s$，
/// $V = C\,T_v\,H\,W$）。本函数返回第 `window_index` 窗的初值，按**全局**
/// latent 位置（非窗内局部位置）从该流取数：
/// - 视频局部帧 $t$（全局帧 $L_0+t$）取全局视频位置；
/// - 音频局部样本 $s$（全局样本 $\texttt{audio\_start}+s$）取全局音频位置。
///
/// 因此同一全局 latent 位置无论被哪个窗覆盖，初值噪声逐位一致（测试验证）。
///
/// 参数/形状：`shape = (video [C, T, H/16, W/16], audio [Ca, 2, S])` 为该窗
/// 的 latent 形状（须与规划一致：$T=\texttt{latent\_frames}$、
/// $S=\texttt{audio\_end}-\texttt{audio\_start}$、空间维与规划一致）；
/// `seed` 与请求 seed 相同。
/// 返回：`[视频部分（$C\,T\,H\,W$ 元素，行主序）; 音频部分（$Ca\cdot 2\,S$
/// 元素，行主序）]` 的拼接（f32，N(0,1)）。
/// 所有权：新向量（唯一分配）。
/// 错误条件：窗序号越界（Spec）；形状与规划不符（Shape，带双方值）；
/// 元素数溢出（Shape）。
/// 复杂度：$O(\texttt{窗元素数})$（每元素 O(1) 直达，无全局流前缀）。
pub fn noise_window(
    plan: &WindowPlan,
    window_index: usize,
    seed: u64,
    shape: ([usize; 4], [usize; 3]),
) -> Result<Vec<f32>> {
    let window = plan.window(window_index)?;
    let (video_shape, audio_shape) = shape;
    let (channels, latent_frames) = check_window_video_shape(plan, window, video_shape)?;
    let (latent_h, latent_w) = plan.latent_spatial();
    let audio_channels = check_window_audio_shape(window, audio_shape)?;

    let grid = plan.grid();
    let spatial = latent_h * latent_w;
    let audio_len = window.audio_end - window.audio_start;
    let video_count = channels
        .checked_mul(latent_frames)
        .and_then(|n| n.checked_mul(spatial))
        .ok_or_else(|| Error::shape("分窗：噪声视频元素数溢出"))?;
    let audio_count = audio_channels
        .checked_mul(2)
        .and_then(|n| n.checked_mul(audio_len))
        .ok_or_else(|| Error::shape("分窗：噪声音频元素数溢出"))?;

    let mut out = Vec::with_capacity(video_count + audio_count);
    // 视频：行主序 [C, T, H, W]，按全局帧位置取数。
    let video_grid_frame = (grid.video_t as u64) * (spatial as u64);
    for c in 0..channels {
        for t in 0..latent_frames {
            let global =
                c as u64 * video_grid_frame + (window.latent_start + t) as u64 * (spatial as u64);
            for offset in 0..spatial {
                out.push(normal_at(seed, global + offset as u64));
            }
        }
    }
    // 音频：行主序 [Ca, 2, S]，按全局样本位置取数。
    // 通道步长 = 2×S（[Ca, 2, S] 布局；全部通道总长才是 Ca·2·S）。
    let audio_channel_stride = (2 * grid.audio_t) as u64;
    let audio_side_stride = grid.audio_t as u64;
    for c in 0..audio_channels {
        for side in 0..2usize {
            let base = (video_count as u64)
                + c as u64 * audio_channel_stride
                + side as u64 * audio_side_stride
                + window.audio_start as u64;
            for s in 0..audio_len {
                out.push(normal_at(seed, base + s as u64));
            }
        }
    }
    Ok(out)
}

fn check_window_video_shape(
    plan: &WindowPlan,
    window: &Window,
    shape: [usize; 4],
) -> Result<(usize, usize)> {
    let channels = shape[0];
    let (latent_h, latent_w) = plan.latent_spatial();
    if channels == 0
        || shape[1] != window.latent_frames
        || shape[2] != latent_h
        || shape[3] != latent_w
    {
        return Err(Error::shape(format!(
            "分窗：噪声视频形状与规划不符（实际 {shape:?}，须 [_, {}, {latent_h}, {latent_w}]）",
            window.latent_frames
        )));
    }
    Ok((channels, window.latent_frames))
}

fn check_window_audio_shape(window: &Window, shape: [usize; 3]) -> Result<usize> {
    let channels = shape[0];
    let expected = window.audio_end - window.audio_start;
    if channels == 0 || shape[1] != 2 || shape[2] != expected {
        return Err(Error::shape(format!(
            "分窗：噪声音频形状与规划不符（实际 {shape:?}，须 [_, 2, {expected}]）"
        )));
    }
    Ok(channels)
}

// ===========================================================================
// 语义边界与融合权重
// ===========================================================================

/// 语义变化标记类别。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryKind {
    /// 硬语义变化（主体/场景切换）：边界帧只采用后窗输出（后窗权重 1、
    /// 前窗 0，含该帧对应的音频样本区间）。
    Semantic,
    /// 软变化：仅记录（诊断/报告用），不改变线性斜坡权重。
    Soft,
}

/// 语义变化标记（全局视频 latent 帧位置）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boundary {
    /// 全局视频 latent 帧（$< T_v$）。
    pub global_frame: usize,
    pub kind: BoundaryKind,
}

/// 融合权重（逐全局位置）。
///
/// 返回 `(视频权重, 音频权重)`：
/// - 视频 `[窗数][T_v]`：`video[w][L]` = 窗 $w$ 对全局 latent 帧 $L$ 的权重；
/// - 音频 `[窗数][T_a]`：`audio[w][s]` = 窗 $w$ 对全局音频样本 $s$ 的权重。
///
/// 重叠区线性斜坡（$L$ 落在前窗 $[L_0^{(p)}, L_0^{(p)}+T_w)$ 与后窗
/// $[L_0^{(n)}, \cdot)$ 的交叠 $[L_0^{(n)}, L_0^{(p)}+T_w)$ 内，
/// $O = L_0^{(p)}+T_w-L_0^{(n)}$ 为该对窗的实际重叠帧数）：
/// $$w^{(n)}(L) = \frac{L - L_0^{(n)}}{O},\qquad
/// w^{(p)}(L) = 1 - w^{(n)}(L)$$
/// （前窗权重按浮点补数 $1-w^{(n)}$ 计算，故覆盖不变式
/// $\sum_w w^{(w)}(g)=1$ 对所有 $g$ **逐位**成立，测试逐位验证。）
/// 非重叠处（仅一窗覆盖）权重恒 1；单窗规划全部权重恒 1。
///
/// 语义边界：`boundaries` 中 `kind == Semantic` 且其 `global_frame` 位于某
/// 重叠区时，该帧只取后窗（后窗 = 1、前窗 = 0），并同样作用于该帧对应的
/// 音频样本区间 $[\texttt{audio\_boundary}(S(L_b)),
/// \texttt{audio\_boundary}(S(L_b)+1))$（$S(L_b)$ = 边界帧起始像素帧）。
/// `kind == Soft` 的边界不改变权重。
///
/// 所有权：新向量（视频 $窗数\times T_v$、音频 $窗数\times T_a$ 个 f32）。
/// 错误条件：边界帧越界（$\ge T_v$，Spec）。
pub fn window_weights(
    plan: &WindowPlan,
    boundaries: &[Boundary],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    let grid = plan.grid();
    let windows = plan.windows();
    let count = windows.len();
    for boundary in boundaries {
        if boundary.global_frame >= grid.video_t {
            return Err(Error::spec(format!(
                "分窗：边界帧 {} ≥ 目标 latent 帧数 {}",
                boundary.global_frame, grid.video_t
            )));
        }
    }

    // 每帧/每样本至多两窗覆盖（2·overlap ≤ T_w 保证），用双游标定位。
    // 语义边界帧集合（视频）与音频样本标记（预计算，避免逐位置线性扫边界）。
    let mut boundary_video = vec![false; grid.video_t];
    let mut boundary_audio = vec![false; grid.audio_t];
    for boundary in boundaries {
        if boundary.kind != BoundaryKind::Semantic {
            continue;
        }
        boundary_video[boundary.global_frame] = true;
        let pixel = latent_frame_pixel_start(boundary.global_frame);
        let lo = Grid::audio_boundary(pixel);
        let hi = Grid::audio_boundary(pixel + 1).min(grid.audio_t);
        for s in lo..hi {
            boundary_audio[s] = true;
        }
    }

    let mut video: Vec<Vec<f32>> = vec![vec![0.0f32; grid.video_t]; count];
    let mut audio: Vec<Vec<f32>> = vec![vec![0.0f32; grid.audio_t]; count];

    // 视频：latest_start(g) = 起点 ≤ g 的最后一窗（游标单调推进）。
    // 覆盖 g 的窗 = latest_start(g)（必覆盖），以及当 g 落在其与前窗的
    // 交叠 [start_n, start_p + T_p) 内时的前窗。
    let mut latest = 0usize;
    for g in 0..grid.video_t {
        while latest + 1 < count && windows[latest + 1].latent_start <= g {
            latest += 1;
        }
        if latest > 0 {
            let prev = &windows[latest - 1];
            let overlap_end = prev.latent_start + prev.latent_frames;
            if g < overlap_end {
                // 交叠区 [next.latent_start, overlap_end)：前窗 prev、后窗 next。
                let o = overlap_end - windows[latest].latent_start;
                let (wp, wn) = if boundary_video[g] {
                    (0.0f32, 1.0f32)
                } else {
                    let wn = (g - windows[latest].latent_start) as f32 / o as f32;
                    (1.0 - wn, wn)
                };
                video[latest - 1][g] = wp;
                video[latest][g] = wn;
                continue;
            }
        }
        video[latest][g] = 1.0;
    }

    // 音频：同构（游标按音频样本起点）。
    let mut latest_a = 0usize;
    for s in 0..grid.audio_t {
        while latest_a + 1 < count && windows[latest_a + 1].audio_start <= s {
            latest_a += 1;
        }
        if latest_a > 0 {
            let prev = &windows[latest_a - 1];
            let overlap_end = prev.audio_end;
            if s < overlap_end {
                let o = overlap_end - windows[latest_a].audio_start;
                let (wp, wn) = if boundary_audio[s] {
                    (0.0f32, 1.0f32)
                } else {
                    let wn = (s - windows[latest_a].audio_start) as f32 / o as f32;
                    (1.0 - wn, wn)
                };
                audio[latest_a - 1][s] = wp;
                audio[latest_a][s] = wn;
                continue;
            }
        }
        audio[latest_a][s] = 1.0;
    }

    Ok((video, audio))
}

// ===========================================================================
// 连续性与声画同步报告
// ===========================================================================

/// 相邻窗对的身份连续性诊断（主机 f32 数据、f64 统计）。
///
/// 在前窗尾段与后窗头段的**重叠上下文区**计算：
/// - `rel_l2` = $\lVert a-b\rVert/\lVert a\rVert$（$a$=前窗尾段、$b$=后窗头段，
///   逐元素对齐到同一全局位置）；
/// - `cosine` = $\langle a,b\rangle/(\lVert a\rVert\lVert b\rVert)$（双范数为 0
///   时记 1.0，视为无差异）。
/// 视频与音频各一组。纯诊断：无阈值、不拦截。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuityReport {
    pub rel_l2_video: f64,
    pub cosine_video: f64,
    pub rel_l2_audio: f64,
    pub cosine_audio: f64,
    /// 重叠区视频 latent 帧数（$O$）。
    pub overlap_frames: usize,
    /// 重叠区音频样本数。
    pub overlap_samples: usize,
}

/// 单窗声画同步核对结果。
///
/// 违例条件：窗的音频样本区间 $\neq$ 其像素帧区间经 [`Grid::audio_boundary`]
/// 两端导出的区间（即规划被篡改或 latent 与规划失配）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AvSyncCheck {
    /// 规划导出的音频区间 $[\texttt{audio\_boundary}(\texttt{frame\_start}),
    /// \texttt{audio\_boundary}(\texttt{frame\_end}))$。
    pub expected_audio: (usize, usize),
    /// 实际窗 latent 的音频样本区间（起点/长度由窗切片与规划帧区间推出）。
    pub actual_audio_samples: usize,
    pub ok: bool,
}

/// 连续性与声画同步报告。
///
/// 由 [`continuity_report`] 计算：
/// - `pairs`：每对相邻窗（`prev`→`next`）的重叠区身份连续性（[`ContinuityReport`]）；
/// - `av_sync`：每窗的声画同步核对（[`AvSyncCheck`]）。
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuityAndSyncReport {
    pub pairs: Vec<PairContinuity>,
    pub av_sync: Vec<AvSyncCheck>,
}

/// 一对相邻窗的连续性记录。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairContinuity {
    pub prev: usize,
    pub next: usize,
    pub continuity: ContinuityReport,
}

/// 计算连续性与声画同步报告（纯主机，f32 数据 / f64 统计）。
///
/// 参数：`plan`、每窗 `(视频 latent 切片 [C,T_w,H/16,W/16], 音频切片
/// [Ca,2,S_w])`（顺序与窗序一致）。
/// 错误条件：窗数不符（Spec）；窗切片长度与规划/通道不符（Shape，带窗序号）。
/// 所有权：输入借用；输出新 `Vec`。
pub fn continuity_report(
    plan: &WindowPlan,
    windows: &[(&[f32], &[f32])],
) -> Result<ContinuityAndSyncReport> {
    let count = plan.window_count();
    if windows.len() != count {
        return Err(Error::spec(format!(
            "连续性报告：窗数不符（输入 {}，规划 {count}）",
            windows.len()
        )));
    }
    let (latent_h, latent_w) = plan.latent_spatial();
    let spatial = latent_h * latent_w;
    // 通道数由首窗推导。
    let t0 = plan.window(0)?.latent_frames;
    if windows[0].0.is_empty() || windows[0].0.len() % (t0 * spatial) != 0 {
        return Err(Error::shape(format!(
            "连续性报告：窗 0 视频长度 {} 无法推导通道",
            windows[0].0.len()
        )));
    }
    let channels = windows[0].0.len() / (t0 * spatial);
    // 视频切片逐窗严格对账（统计的结构前提；不符报 Shape）。
    for (w, (video_slice, _)) in windows.iter().enumerate() {
        let frames = plan.window(w)?.latent_frames;
        let expected = channels * frames * spatial;
        if video_slice.len() != expected {
            return Err(Error::shape(format!(
                "连续性报告：窗 {w} 视频长度 {} ≠ 通道{channels}×帧{frames}×空间{spatial}（{expected}）",
                video_slice.len()
            )));
        }
    }
    let sa0 = plan.window(0)?.audio_end - plan.window(0)?.audio_start;
    if windows[0].1.is_empty() || windows[0].1.len() % (2 * sa0) != 0 {
        return Err(Error::shape(format!(
            "连续性报告：窗 0 音频长度 {} 无法推导通道",
            windows[0].1.len()
        )));
    }
    let audio_channels = windows[0].1.len() / (2 * sa0);
    // 音频切片长度不做硬校验：与规划区间的偏差正是声画同步检查的对象
    // （av_sync 报告）；重叠统计只在两切片实际可用的交集上进行。
    let actual_audio: Vec<usize> = windows
        .iter()
        .map(|(_, audio_slice)| {
            if audio_channels == 0 {
                0
            } else {
                audio_slice.len() / (2 * audio_channels)
            }
        })
        .collect();

    let mut pairs: Vec<PairContinuity> = Vec::new();
    for w in 0..count - 1 {
        let prev = plan.window(w)?;
        let next = plan.window(w + 1)?;
        // 重叠区视频帧：[next.latent_start, prev.latent_start + prev.latent_frames)。
        let ov_start = next.latent_start;
        let ov_end = prev.latent_start + prev.latent_frames;
        let overlap_frames = ov_end.saturating_sub(ov_start);
        // 重叠区音频样本：[next.audio_start, prev.audio_end)。
        let oa_start = next.audio_start;
        let oa_end = prev.audio_end;
        let overlap_samples = oa_end.saturating_sub(oa_start);

        let (rv, cv) = video_pair_stats(
            &windows[w].0,
            &windows[w + 1].0,
            channels,
            spatial,
            prev.latent_frames,
            next.latent_frames,
            ov_start - prev.latent_start, // 前窗局部起点
            overlap_frames,
        );
        // 音频统计范围 = 期望重叠区 ∩ 两切片实际可用区间（局部坐标）。
        let prev_local_start = oa_start - prev.audio_start;
        let prev_avail_end = actual_audio[w].min(prev.audio_end - prev.audio_start);
        let next_avail_end = actual_audio[w + 1];
        let n_samples = prev_avail_end
            .saturating_sub(prev_local_start)
            .min(next_avail_end)
            .min(overlap_samples);
        let (ra, ca) = audio_pair_stats(
            &windows[w].1,
            &windows[w + 1].1,
            audio_channels,
            prev.audio_end - prev.audio_start,
            next.audio_end - next.audio_start,
            prev_local_start,
            n_samples,
        );
        pairs.push(PairContinuity {
            prev: w,
            next: w + 1,
            continuity: ContinuityReport {
                rel_l2_video: rv,
                cosine_video: cv,
                rel_l2_audio: ra,
                cosine_audio: ca,
                overlap_frames,
                overlap_samples,
            },
        });
    }

    // 声画同步：每窗音频样本区间须等于其帧区间导出区间。
    let mut av_sync: Vec<AvSyncCheck> = Vec::new();
    for w in 0..count {
        let window = plan.window(w)?;
        let expected = (window.audio_start, window.audio_end);
        let actual = actual_audio[w];
        // 实际窗 latent 音频样本数应等于规划区间长度。
        let ok = actual == window.audio_end - window.audio_start;
        av_sync.push(AvSyncCheck {
            expected_audio: expected,
            actual_audio_samples: actual,
            ok,
        });
    }

    Ok(ContinuityAndSyncReport { pairs, av_sync })
}

/// 前窗尾段 vs 后窗头段（重叠视频帧区）的 rel-L2 / 余弦（f64 统计）。
fn video_pair_stats(
    prev: &[f32],
    next: &[f32],
    channels: usize,
    spatial: usize,
    prev_frames: usize,
    next_frames: usize,
    prev_local_start: usize,
    overlap_frames: usize,
) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for c in 0..channels {
        for t in 0..overlap_frames {
            let pa = prev_local_start + t; // 前窗局部帧
            let pb = t; // 后窗局部帧
            if pa >= prev_frames || pb >= next_frames {
                continue;
            }
            let base_a = (c * prev_frames + pa) * spatial;
            let base_b = (c * next_frames + pb) * spatial;
            for k in 0..spatial {
                let a = prev[base_a + k] as f64;
                let b = next[base_b + k] as f64;
                dot += a * b;
                norm_a += a * a;
                norm_b += b * b;
            }
        }
    }
    (rel_l2(dot, norm_a, norm_b), cosine(dot, norm_a, norm_b))
}

/// 前窗尾段 vs 后窗头段（重叠音频样本区）的 rel-L2 / 余弦（f64 统计）。
fn audio_pair_stats(
    prev: &[f32],
    next: &[f32],
    audio_channels: usize,
    prev_samples: usize,
    next_samples: usize,
    prev_local_start: usize,
    overlap_samples: usize,
) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for c in 0..audio_channels {
        for side in 0..2usize {
            let base_a = (c * 2 + side) * prev_samples + prev_local_start;
            let base_b = (c * 2 + side) * next_samples;
            for s in 0..overlap_samples {
                if prev_local_start + s >= prev_samples || s >= next_samples {
                    continue;
                }
                let a = prev[base_a + s] as f64;
                let b = next[base_b + s] as f64;
                dot += a * b;
                norm_a += a * a;
                norm_b += b * b;
            }
        }
    }
    (rel_l2(dot, norm_a, norm_b), cosine(dot, norm_a, norm_b))
}

/// rel-L2 = sqrt(‖a‖²+‖b‖²−2⟨a,b⟩)/‖a‖（由点积/范数重组，避免二次遍历）。
fn rel_l2(dot: f64, norm_a: f64, norm_b: f64) -> f64 {
    if norm_a <= 0.0 {
        return 0.0;
    }
    let diff2 = (norm_a + norm_b - 2.0 * dot).max(0.0);
    (diff2.sqrt()) / norm_a.sqrt()
}

/// 余弦 = ⟨a,b⟩/(‖a‖‖b‖)；双范数为 0 记 1.0（无差异）。
fn cosine(dot: f64, norm_a: f64, norm_b: f64) -> f64 {
    if norm_a <= 0.0 || norm_b <= 0.0 {
        return 1.0;
    }
    (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0)
}

// ===========================================================================
// 融合（各窗 latent → 完整 latent）
// ===========================================================================

/// 把各窗 latent 按权重融合成完整 latent（确定性，除两个输出向量外无分配）。
///
/// 参数：
/// - `weights`：[`window_weights`] 的输出 `(视频权重, 音频权重)`；
/// - `windows`：每窗 `(视频 latent 切片, 音频 latent 切片)`，行主序
///   `[C, T_w, H/16, W/16]` / `[Ca, 2, S_w]`（f32），顺序与规划窗序一致。
///
/// 输出：完整视频 `[C, T_v, H/16, W/16]` 与完整音频 `[Ca, 2, T_a]`（f32，
/// 新向量）。合成式（逐全局位置 $g$）：
/// $$\texttt{out}(g) = \sum_{w:\, g \in \text{窗}_w} w^{(w)}(g) \cdot
/// \texttt{latent}_w(g)$$
/// 累加顺序固定（窗序 → 通道 → 时间 → 空间），f32 逐元素累加，
/// 确定性可复现。
///
/// 形状对账：各窗切片长度须与 `(C, 窗 latent 帧, 规划空间维)` 一致；
/// 通道数 C/Ca 由首个窗切片推导并逐窗对账。
/// 所有权：输出为新向量（唯一分配；输入全部借用）。
/// 错误条件：窗数不符（Spec）；权重形状不符（Shape）；窗切片长度/通道
/// 对账失败（Shape，带窗序号与双方值）。
pub fn assemble(
    plan: &WindowPlan,
    weights: (&[Vec<f32>], &[Vec<f32>]),
    windows: &[(&[f32], &[f32])],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (video_weights, audio_weights) = weights;
    let grid = plan.grid();
    let count = plan.window_count();
    if video_weights.len() != count || audio_weights.len() != count || windows.len() != count {
        return Err(Error::spec(format!(
            "分窗融合：窗数不符（权重视频 {} / 权重音频 {} / 输入 {}，规划 {count}）",
            video_weights.len(),
            audio_weights.len(),
            windows.len()
        )));
    }
    for (w, row) in video_weights.iter().enumerate() {
        if row.len() != grid.video_t {
            return Err(Error::shape(format!(
                "分窗融合：视频权重行 {w} 长度 {} ≠ T_v {}",
                row.len(),
                grid.video_t
            )));
        }
    }
    for (w, row) in audio_weights.iter().enumerate() {
        if row.len() != grid.audio_t {
            return Err(Error::shape(format!(
                "分窗融合：音频权重行 {w} 长度 {} ≠ T_a {}",
                row.len(),
                grid.audio_t
            )));
        }
    }

    let (latent_h, latent_w) = plan.latent_spatial();
    let spatial = latent_h * latent_w;
    // 通道数由首个窗推导。
    let first = &windows[0].0;
    let t0 = plan.window(0)?.latent_frames;
    if first.is_empty() || first.len() % (t0 * spatial) != 0 {
        return Err(Error::shape(format!(
            "分窗融合：窗 0 视频长度 {} 不是 帧{}×空间{} 的整数倍（通道推导失败）",
            first.len(),
            t0,
            spatial
        )));
    }
    let channels = first.len() / (t0 * spatial);
    let first_a = &windows[0].1;
    let sa0 = plan.window(0)?.audio_end - plan.window(0)?.audio_start;
    if first_a.is_empty() || first_a.len() % (2 * sa0) != 0 {
        return Err(Error::shape(format!(
            "分窗融合：窗 0 音频长度 {} 不是 2×样本{sa0} 的整数倍（通道推导失败）",
            first_a.len()
        )));
    }
    let audio_channels = first_a.len() / (2 * sa0);

    let mut video = vec![0.0f32; channels * grid.video_t * spatial];
    let mut audio = vec![0.0f32; audio_channels * 2 * grid.audio_t];

    for (w, (video_slice, audio_slice)) in windows.iter().enumerate() {
        let window = plan.window(w)?;
        let t = window.latent_frames;
        let sa = window.audio_end - window.audio_start;
        if video_slice.len() != channels * t * spatial {
            return Err(Error::shape(format!(
                "分窗融合：窗 {w} 视频长度 {} ≠ 通道{channels}×帧{t}×空间{spatial}",
                video_slice.len()
            )));
        }
        if audio_slice.len() != audio_channels * 2 * sa {
            return Err(Error::shape(format!(
                "分窗融合：窗 {w} 音频长度 {} ≠ 通道{audio_channels}×2×样本{sa}",
                audio_slice.len()
            )));
        }
        // 视频：全局帧 L = window.latent_start + t_local。
        for c in 0..channels {
            for t_local in 0..t {
                let g = window.latent_start + t_local;
                let weight = video_weights[w][g];
                if weight == 0.0 {
                    continue;
                }
                let src_base = (c * t + t_local) * spatial;
                let dst_base = (c * grid.video_t + g) * spatial;
                for offset in 0..spatial {
                    video[dst_base + offset] += weight * video_slice[src_base + offset];
                }
            }
        }
        // 音频：全局样本 s = window.audio_start + s_local。
        for c in 0..audio_channels {
            for side in 0..2usize {
                let src_base = (c * 2 + side) * sa;
                let dst_base = (c * 2 + side) * grid.audio_t;
                for s_local in 0..sa {
                    let weight = audio_weights[w][window.audio_start + s_local];
                    if weight == 0.0 {
                        continue;
                    }
                    audio[dst_base + s_local + window.audio_start] +=
                        weight * audio_slice[src_base + s_local];
                }
            }
        }
    }

    Ok((video, audio))
}

/// 每次 Euler 更新后将相邻窗的重叠片同步为同一值，看到一致的时序上下文。
/// 仅供已由 WindowPlan 构造并校验的执行器使用。三窗不交叠，按时间序原地融合。
pub(crate) fn sync_overlaps(
    plan: &WindowPlan,
    weights: &(Vec<Vec<f32>>, Vec<Vec<f32>>),
    latents: &mut [(Vec<f32>, Vec<f32>)],
) {
    fn blend(a: &mut [f32], b: &mut [f32], na: usize, nb: usize, plane: usize, ratio: &[f32]) {
        let len = ratio.len() * plane;
        for (left, right) in a
            .chunks_exact_mut(na * plane)
            .zip(b.chunks_exact_mut(nb * plane))
        {
            let start = left.len() - len;
            for (i, (x, y)) in left[start..].iter_mut().zip(&mut right[..len]).enumerate() {
                let w = ratio[i / plane];
                let z = *x * (1. - w) + *y * w;
                *x = z;
                *y = z;
            }
        }
    }
    let (h, w) = plan.latent_spatial();
    for i in 1..latents.len() {
        let a = &plan.windows()[i - 1];
        let b = &plan.windows()[i];
        let (l, r) = latents.split_at_mut(i);
        let (lv, la) = &mut l[i - 1];
        let (rv, ra) = &mut r[0];
        blend(
            lv,
            rv,
            a.latent_frames,
            b.latent_frames,
            h * w,
            &weights.0[i][b.latent_start..a.latent_start + a.latent_frames],
        );
        blend(
            la,
            ra,
            a.audio_end - a.audio_start,
            b.audio_end - b.audio_start,
            1,
            &weights.1[i][b.audio_start..a.audio_end],
        );
    }
}

#[cfg(test)]
#[test]
fn sync_uneven_windows_by_channel() {
    let grid = Grid::target(32, 32, 192).unwrap();
    let plan = WindowPlan::build(grid, 2, 2, 17, 7).unwrap();
    let weights = window_weights(&plan, &[]).unwrap();
    let mut pairs: Vec<_> = plan
        .windows()
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let channels = |n: usize| {
                (0..2 * n)
                    .map(|j| (i + 10 * (j / n)) as f32)
                    .collect::<Vec<_>>()
            };
            (
                channels(w.latent_frames * 4),
                channels(w.audio_end - w.audio_start),
            )
        })
        .collect();
    sync_overlaps(&plan, &weights, &mut pairs);
    let mut uneven = false;
    for (i, win) in plan.windows().windows(2).enumerate() {
        let (a, b) = (&win[0], &win[1]);
        uneven |= a.audio_end - a.audio_start != b.audio_end - b.audio_start;
        for (left, right, start, end, plane, ratio) in [
            (
                &pairs[i].0,
                &pairs[i + 1].0,
                b.latent_start,
                a.latent_start + a.latent_frames,
                4,
                &weights.0[i + 1],
            ),
            (
                &pairs[i].1,
                &pairs[i + 1].1,
                b.audio_start,
                a.audio_end,
                1,
                &weights.1[i + 1],
            ),
        ] {
            let len = (end - start) * plane;
            for c in 0..2 {
                let x = (c + 1) * (left.len() / 2) - len;
                let y = c * (right.len() / 2);
                assert_eq!(&left[x..x + len], &right[y..y + len]);
                for j in 0..len {
                    let expected = (i + 10 * c) as f32 + ratio[start + j / plane];
                    assert!((right[y + j] - expected).abs() < 2e-6);
                }
            }
        }
    }
    assert!(uneven);
}
