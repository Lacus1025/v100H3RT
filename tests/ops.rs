//! 算子对照测试（A 组重构，决策 D8）。
//!
//! - `mod host`（无门控，默认构建在 Mac 可跑）：dense 主机参考 vs
//!   f64 朴素参考 + 双向性固定值、后端分发一致性
//!   Flash/SplitKv rel-L2 < 1e-4、SplitKv{1} 与 Flash 逐位）、
//!   尾部 32 维与 V 原样固定值、 融合参考 == 两步参考（f64 逐位）
//!   swiglu 尾块与 gate/up 边界。
//! - `mod gpu`：既有 GPU 对照测试
//!   原样保留，并新增 patchify/unpatchify/Euler/融合速度符号用例。
//!
//! 运行前置（v100，仅 gpu 段）：
//!
//! ```sh
//! # 原生库由 build.rs 调 native/CMakeLists.txt 从项目内源码构建
//! # （native/onecat 自包含最小运行时 + native/sm70 H3 内核；仅需系统 CUDA
//! # Toolkit；不再需要 ONECAT_SM70_LIB_DIR 或服务器库路径）。
//! export CUDA_VISIBLE_DEVICES="0"   # 单卡即可（调用方选卡）
//! cargo test --features sm70 --test ops
//! ```
//!
//! 说明：顶层共享 f64 参考实现全部是测试内的 f64 主机代码，不依赖外部
//! crate；`prepare_qkv` 的 f64 参考单一实现在 ops 层
//! （`rope::prepare_qkv_reference`），gpu 段经包装函数引用。
//! 小矩阵测试用可精确表示的小数值；FP16 舍入误差按算子给定容差
//! （不放宽到掩盖错误）。引用 H3 补充内核的测试在 `libh3rt_sm70.so`
//! 构建前无法链接（未定义符号），属预期。

// ---------------------------------------------------------------------------
// 顶层共享 f64 参考实现（host 段与 gpu 段共用）
// ---------------------------------------------------------------------------

/// 确定性伪随机（LCG），输出 [0,1)。
fn lcg(state: &mut u64, scale: f64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * scale
}

/// 双向稠密 SDPA（完整分数矩阵参考）。
fn ref_sdpa(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f64,
) -> Vec<f64> {
    let inner = heads * head_dim;
    let range = |t: usize, h: usize| t * inner + h * head_dim..t * inner + (h + 1) * head_dim;
    let mut out = vec![0.0; tokens * inner];
    for h in 0..heads {
        for tq in 0..tokens {
            let scores: Vec<f64> = (0..tokens)
                .map(|tk| {
                    let (qa, kb) = (range(tq, h), range(tk, h));
                    q[qa]
                        .iter()
                        .zip(k[kb].iter())
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let max_s = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
            let total: f64 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for tk in 0..tokens {
                    acc += exps[tk] * v[tk * inner + h * head_dim + d];
                }
                out[tq * inner + h * head_dim + d] = acc / total;
            }
        }
    }
    out
}

/// 调制 RMSNorm。
fn ref_modulated_rms(
    x: &[f64],
    weight: &[f64],
    mod_table: &[f64],
    rows: &[usize],
    tokens: usize,
    hidden: usize,
    mod_rows: usize,
    scale_chunk: usize,
    shift_chunk: usize,
    eps: f64,
) -> Vec<f64> {
    let mut y = vec![0.0; tokens * hidden];
    for t in 0..tokens {
        let row = rows[t];
        let mut sum_sq = 0.0f64;
        for d in 0..hidden {
            sum_sq += x[t * hidden + d] * x[t * hidden + d];
        }
        let inv_rms = 1.0 / (sum_sq / hidden as f64 + eps).sqrt();
        for d in 0..hidden {
            let base = (row * 6 + scale_chunk) * hidden + d;
            let shift_base = (row * 6 + shift_chunk) * hidden + d;
            let normed = x[t * hidden + d] * inv_rms * weight[d];
            y[t * hidden + d] = normed * (1.0 + mod_table[base]) + mod_table[shift_base];
        }
        let _ = mod_rows;
    }
    y
}

/// SiLU(gate)·up，行内前 ffn 维 gate、后 ffn 维 up。
fn ref_silu_mul(gate_up: &[f64], tokens: usize, ffn: usize) -> Vec<f64> {
    let mut out = vec![0.0; tokens * ffn];
    for t in 0..tokens {
        for i in 0..ffn {
            let g = gate_up[t * 2 * ffn + i];
            let u = gate_up[t * 2 * ffn + ffn + i];
            out[t * ffn + i] = (g / (1.0 + (-g).exp())) * u;
        }
    }
    out
}

/// hidden += delta * gate（gate 行按 token 查）。
fn ref_add_gated(
    hidden: &[f64],
    delta: &[f64],
    mod_table: &[f64],
    rows: &[usize],
    tokens: usize,
    hidden_size: usize,
    gate_chunk: usize,
) -> Vec<f64> {
    let mut out = hidden.to_vec();
    for t in 0..tokens {
        let row = rows[t];
        for d in 0..hidden_size {
            let gate = mod_table[(row * 6 + gate_chunk) * hidden_size + d];
            out[t * hidden_size + d] += delta[t * hidden_size + d] * gate;
        }
    }
    out
}

/// Y = X·Wᵀ + bias（可省略 bias）。
#[cfg(feature = "sm70")]
fn ref_linear(
    x: &[f64],
    w: &[f64],
    bias: Option<&[f64]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    let mut y = vec![0.0; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += x[row * k + i] * w[col * k + i];
            }
            y[row * n + col] = acc + bias.map_or(0.0, |b| b[col]);
        }
    }
    y
}

/// QKV 拆分 + Q/K 按头 RMSNorm + 旋转（委托 ops 层单一实现）。
#[cfg(feature = "sm70")]
fn ref_prepare_qkv(
    qkv: &[f64],
    q_norm: &[f64],
    k_norm: &[f64],
    angles: &[f64],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rope_half: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    v100h3rt::ops::rope::prepare_qkv_reference(
        qkv, q_norm, k_norm, angles, tokens, heads, head_dim, rope_half, eps,
    )
}

// ---------------------------------------------------------------------------
// GPU 对照测试
// ---------------------------------------------------------------------------

#[cfg(feature = "sm70")]
mod gpu {
    use super::*;
    use v100h3rt::ops::{attention, ffn, latent, linear, norm, residual, rope};
    use v100h3rt::runtime::device::RankContext;
    use v100h3rt::runtime::memory::{DeviceBuf, DeviceSlice, copy_d2h, copy_h2d};

    const TOL: f64 = 1e-2;

    /// 单卡上下文（device_id 由调用方 CUDA_VISIBLE_DEVICES 决定）。
    fn ctx() -> RankContext {
        RankContext::new(0, 0).unwrap()
    }

    /// 在 rank 0 上分配 `bytes` 字节，h2d 填入 `host`，返回缓冲。
    fn alloc_copy(ctx: &RankContext, host: &[u8]) -> DeviceBuf {
        let buf = DeviceBuf::alloc(ctx.session(), host.len()).unwrap();
        copy_h2d(&buf.view(), host, ctx.copy_stream()).unwrap();
        ctx.sync().unwrap();
        buf
    }

    /// d2h 回读。
    fn read_back(ctx: &RankContext, view: &DeviceSlice) -> Vec<u8> {
        ctx.sync().unwrap();
        let mut back = vec![0u8; view.len()];
        copy_d2h(&mut back, view, ctx.copy_stream()).unwrap();
        ctx.sync().unwrap();
        back
    }

    /// f32 -> FP16 字节（测试参考用）。
    fn f32s_to_f16_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 2);
        for v in values {
            let bits = f32_to_f16(*v);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    /// 半精度 -> f32（测试参考用）。
    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x3ff) as u32;
        let value = if exp == 0 {
            if mant == 0 {
                0.0f32
            } else {
                (mant as f32) * (2f32).powi(-24)
            }
        } else if exp == 31 {
            f32::NAN
        } else {
            (mant as f32 + 1024.0) * (2f32).powi(exp as i32 - 25)
        };
        f32::from_bits((sign << 31) | (value.to_bits() & 0x7fff_ffff))
    }

    /// 读取 FP16 设备字节为 f32。
    fn f16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        (0..bytes.len() / 2)
            .map(|i| f16_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])))
            .collect()
    }

    /// f32 -> FP16（round-to-nearest-even，测试参考用）。
    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7fffff;
        if exp == 0xff {
            return if mant != 0 {
                sign | 0x7c00 | 0x200
            } else {
                sign | 0x7c00
            };
        }
        let biased = exp - 127 + 15;
        if biased >= 31 {
            return sign | 0x7c00;
        }
        if biased > 0 {
            let mut m = mant >> 13;
            let rem = mant & 0x1fff;
            if rem > 0x1000 || (rem == 0x1000 && m & 1 == 1) {
                m += 1;
                if m == 0x400 {
                    let next = biased + 1;
                    return if next >= 31 {
                        sign | 0x7c00
                    } else {
                        sign | ((next as u16) << 10)
                    };
                }
            }
            return sign | ((biased as u16) << 10) | m as u16;
        }
        let mant_full = mant | 0x800000;
        let shift = (14 - biased) as u32;
        if shift > 24 {
            return sign;
        }
        let m = mant_full >> shift;
        let rem = mant_full & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let mut r = m;
        if rem > half || (rem == half && m & 1 == 1) {
            r += 1;
        }
        sign | (r as u16)
    }

    /// 断言两个 f32 向量逐元素接近（绝对容差）。
    fn assert_close(got: &[f32], ref_: &[f64], what: &str) {
        assert_eq!(got.len(), ref_.len(), "{what}: 长度不符");
        for (i, (g, r)) in got.iter().zip(ref_.iter()).enumerate() {
            assert!(
                ((*g as f64) - r).abs() <= TOL,
                "{what}: 元素 {i} got {g} 参考 {r}（容差 {TOL}）"
            );
        }
    }

    /// 单 token 单头双向 SDPA 参考（大尺寸时避免全矩阵 O(T²) 参考）。
    /// 输入为 f32（f32→f64 精确，省一份主机内存）。
    fn ref_sdpa_row(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        tokens: usize,
        heads: usize,
        head_dim: usize,
        tq: usize,
        h: usize,
        scale: f64,
    ) -> Vec<f64> {
        let inner = heads * head_dim;
        let scores: Vec<f64> = (0..tokens)
            .map(|tk| {
                let qa = tq * inner + h * head_dim..tq * inner + (h + 1) * head_dim;
                let kb = tk * inner + h * head_dim..tk * inner + (h + 1) * head_dim;
                q[qa]
                    .iter()
                    .zip(k[kb].iter())
                    .map(|(a, b)| *a as f64 * *b as f64)
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let max_s = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
        let total: f64 = exps.iter().sum();
        (0..head_dim)
            .map(|d| {
                let acc: f64 = (0..tokens)
                    .map(|tk| exps[tk] * v[tk * inner + h * head_dim + d] as f64)
                    .sum();
                acc / total
            })
            .collect()
    }

    #[test]
    fn linear_small_matrix() {
        let c = ctx();
        let (m, n, k) = (4usize, 6usize, 8usize);
        let mut state = 0x9e3779b97f4a7c15u64;
        // 小整数：FP16 精确，GEMM 结果仍可能有半舍入，用 TOL 兜底。
        let x: Vec<f64> = (0..m * k).map(|_| lcg(&mut state, 4.0) - 2.0).collect();
        let w: Vec<f64> = (0..n * k).map(|_| lcg(&mut state, 4.0) - 2.0).collect();
        let ref_ = ref_linear(&x, &w, None, m, n, k);

        let x_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&x.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let w_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&w.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let out_buf = DeviceBuf::alloc(c.session(), m * n * 2).unwrap();
        linear::linear(
            &x_buf.view(),
            &w_buf.view(),
            &out_buf.view(),
            m,
            n,
            k,
            c.compute_stream(),
        )
        .unwrap();
        let got = f16_bytes_to_f32(&read_back(&c, &out_buf.view()));
        assert_close(&got, &ref_, "linear");
    }

    #[test]
    fn modulated_rms_looks_up_token_rows() {
        let c = ctx();
        let (tokens, hidden, mod_rows) = (3usize, 8usize, 2usize);
        let mut state = 0x1234567890abcdefu64;
        let x: Vec<f64> = (0..tokens * hidden)
            .map(|_| lcg(&mut state, 4.0) - 2.0)
            .collect();
        let weight: Vec<f64> = (0..hidden).map(|_| lcg(&mut state, 2.0) - 0.5).collect();
        let mod_table: Vec<f64> = (0..mod_rows * 6 * hidden)
            .map(|_| lcg(&mut state, 2.0) - 1.0)
            .collect();
        let rows = vec![1usize, 0, 1]; // 不同 token 查不同行
        let ref_ = ref_modulated_rms(
            &x, &weight, &mod_table, &rows, tokens, hidden, mod_rows, 1, 0, 1e-5,
        );

        let x_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&x.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let w_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&weight.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let mod_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&mod_table.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let rows_buf = alloc_copy(
            &c,
            &rows
                .iter()
                .flat_map(|&r| (r as i32).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let out_buf = DeviceBuf::alloc(c.session(), tokens * hidden * 2).unwrap();
        norm::modulated_rms(
            &x_buf.view(),
            &w_buf.view(),
            &mod_buf.view(),
            &rows_buf.view(),
            &out_buf.view(),
            tokens,
            hidden,
            mod_rows,
            1,
            0,
            1e-5,
            c.compute_stream(),
        )
        .unwrap();
        let got = f16_bytes_to_f32(&read_back(&c, &out_buf.view()));
        assert_close(&got, &ref_, "modulated_rms");
    }

    #[test]
    fn fused_ffn_gate_norm_real_width_bitexact() {
        use v100h3rt::ops::residual;
        let c = ctx();
        let (t, h) = (5, 5376);
        let mut state = 123456u64;
        let mut data = |n| {
            f32s_to_f16_bytes(
                &(0..n)
                    .map(|_| (lcg(&mut state, 2.) - 1.) as f32)
                    .collect::<Vec<_>>(),
            )
        };
        let x = data(t * h);
        let a = alloc_copy(&c, &x);
        let b = alloc_copy(&c, &x);
        let d = alloc_copy(&c, &data(t * h));
        let m = alloc_copy(&c, &data(6 * 3 * h));
        let w = alloc_copy(&c, &data(h));
        let rows = alloc_copy(
            &c,
            &[0i32, 1, 2, 1, 2]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let y = DeviceBuf::alloc(c.session(), t * h * 2).unwrap();
        let z = DeviceBuf::alloc(c.session(), t * h * 2).unwrap();
        c.sync().unwrap();
        let stream = c.compute_stream();
        residual::add_gated(
            &a.view(),
            &d.view(),
            &m.view(),
            &rows.view(),
            t,
            h,
            3,
            2,
            stream,
        )
        .unwrap();
        norm::modulated_rms(
            &a.view(),
            &w.view(),
            &m.view(),
            &rows.view(),
            &y.view(),
            t,
            h,
            3,
            4,
            3,
            1e-10,
            stream,
        )
        .unwrap();
        residual::fused_gated_add_rms(
            &b.view(),
            &d.view(),
            &m.view(),
            &rows.view(),
            &w.view(),
            &z.view(),
            t,
            h,
            3,
            2,
            4,
            3,
            1e-10,
            stream,
        )
        .unwrap();
        assert!(read_back(&c, &a.view()) == read_back(&c, &b.view()));
        assert!(read_back(&c, &y.view()) == read_back(&c, &z.view()));
    }

    #[test]
    fn fused_ffn_gate_norm_split_tables_real_width_bitexact() {
        use v100h3rt::ops::residual;
        let c = ctx();
        let (t, h) = (5, 5376);
        let mut state = 654321u64;
        let mut data = |n| {
            f32s_to_f16_bytes(
                &(0..n)
                    .map(|_| (lcg(&mut state, 2.) - 1.) as f32)
                    .collect::<Vec<_>>(),
            )
        };
        let x = data(t * h);
        let a = alloc_copy(&c, &x);
        let b = alloc_copy(&c, &x);
        let d = alloc_copy(&c, &data(t * h));
        let old_table = alloc_copy(&c, &data(6 * 3 * h));
        let next_table = alloc_copy(&c, &data(6 * 3 * h));
        let w = alloc_copy(&c, &data(h));
        let rows = alloc_copy(
            &c,
            &[0i32, 1, 2, 1, 2]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let y = DeviceBuf::alloc(c.session(), t * h * 2).unwrap();
        let z = DeviceBuf::alloc(c.session(), t * h * 2).unwrap();
        c.sync().unwrap();
        let stream = c.compute_stream();
        residual::add_gated(
            &a.view(),
            &d.view(),
            &old_table.view(),
            &rows.view(),
            t,
            h,
            3,
            5,
            stream,
        )
        .unwrap();
        norm::modulated_rms(
            &a.view(),
            &w.view(),
            &next_table.view(),
            &rows.view(),
            &y.view(),
            t,
            h,
            3,
            1,
            0,
            1e-10,
            stream,
        )
        .unwrap();
        residual::fused_gated_add_rms_split(
            &b.view(),
            &d.view(),
            &next_table.view(),
            &old_table.view(),
            &rows.view(),
            &w.view(),
            &z.view(),
            t,
            h,
            3,
            5,
            1,
            0,
            1e-10,
            stream,
        )
        .unwrap();
        assert!(read_back(&c, &a.view()) == read_back(&c, &b.view()));
        assert!(read_back(&c, &y.view()) == read_back(&c, &z.view()));
    }

    #[test]
    fn sol_flash_matches_pooled_host() {
        use v100h3rt::dit::layout::PackedLayout;
        use v100h3rt::ops::sparse::{
            HostReferenceExecutor, RouteContext, SparseExecutor, SparseMethod, TileMap, route,
        };
        let c = ctx();
        // 13 个前缀 token，6 个完整块和一个短尾块，两个头独立路由。
        let layout = PackedLayout::build(5, 6, 16, 16, 4).unwrap();
        let (t, h, dim) = (layout.len(), 2, 128);
        let n = t * h * dim;
        let tiles = TileMap::linear(t, 64, 13).unwrap();
        let mut seed = 123;
        let mut tensor = |bias: f32| {
            let data: Vec<f32> = (0..n)
                .map(|_| lcg(&mut seed, 2.) as f32 - 1. + bias)
                .collect();
            let bytes = f32s_to_f16_bytes(&data);
            (alloc_copy(&c, &bytes), f16_bytes_to_f32(&bytes))
        };
        let (q, qh) = tensor(0.1);
        let (k, kh) = tensor(0.5);
        let (v, vh) = tensor(0.);
        let out = DeviceBuf::alloc(c.session(), 2 * n).unwrap();
        let scratch = DeviceBuf::alloc(c.session(), 4 * n).unwrap();
        // 整段 TP4 的 Qkv 起始地址与 AttnOut 相同，禁止误用整个 Qkv。
        assert!(
            v100h3rt::ops::flash::sol_attention(
                &q.view(),
                &k.view(),
                &v.view(),
                &out.view(),
                t,
                h,
                c.compute_stream(),
                13,
                1.,
                &out.view(),
            )
            .is_err()
        );
        let scale = 1. / (dim as f32).sqrt();
        let context = RouteContext::new(&qh, &kh, &tiles, &layout, h, dim, scale);
        for tau in [0., 1., 1e6] {
            let selected = route(&SparseMethod::Sol { tau }, &context).unwrap();
            if tau > 0. {
                assert!(selected.ratio() < 1.);
            }
            let mut reference = vec![0.; n];
            HostReferenceExecutor
                .execute_host(
                    &qh,
                    &kh,
                    &vh,
                    &mut reference,
                    &tiles,
                    &selected,
                    h,
                    dim,
                    scale,
                )
                .unwrap();
            v100h3rt::ops::flash::sol_attention(
                &q.view(),
                &k.view(),
                &v.view(),
                &out.view(),
                t,
                h,
                c.compute_stream(),
                13,
                tau,
                &scratch.view(),
            )
            .unwrap();
            let got = f16_bytes_to_f32(&read_back(&c, &out.view()));
            let err = got
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>();
            let norm = reference.iter().map(|a| a * a).sum::<f32>();
            let rel = (err / norm).sqrt();
            eprintln!("tau={tau}, selected={}, rel-L2={rel}", selected.ratio());
            assert!(rel < 1e-3);
        }
    }

    #[test]
    fn temporal_flash_prefix_and_partial_tiles() {
        let c = ctx();
        let (p, f, n) = (13usize, 29usize, 11usize);
        let t = p + f * n;
        let q = alloc_copy(&c, &vec![0; t * 256]);
        let data: Vec<_> = (0..t)
            .flat_map(|i| std::iter::repeat_n((i % 37) as f32 / 32., 128))
            .collect();
        let v = alloc_copy(&c, &f32s_to_f16_bytes(&data));
        let out = DeviceBuf::alloc(c.session(), t * 256).unwrap();
        c.sync().unwrap();
        for r in [0, 2, n] {
            v100h3rt::ops::flash::temporal_attention(
                &q.view(),
                &q.view(),
                &v.view(),
                &out.view(),
                t,
                1,
                c.compute_stream(),
                Some((p, f, r)),
            )
            .unwrap();
            let got = f16_bytes_to_f32(&read_back(&c, &out.view()));
            for i in 0..t {
                let keys: Vec<_> = (0..t)
                    .filter(|&j| i < p || j < p || ((i - p) / f).abs_diff((j - p) / f) <= r)
                    .collect();
                let mean = keys.iter().map(|j| data[j * 128]).sum::<f32>() / keys.len() as f32;
                assert!(
                    got[i * 128..i * 128 + 128]
                        .iter()
                        .all(|x| (x - mean).abs() < 0.0005),
                    "row {i}, radius {r}"
                );
            }
        }
    }

    #[test]
    fn dense_sdpa_tail_block_and_bidirectional() {
        let c = ctx();
        for tokens in [5usize, 32, 63, 64, 65, 67, 95, 96, 97, 127, 128, 129, 193] {
            let heads = 2;
            let head_dim = attention::HEAD_DIM;
            let inner = heads * head_dim;
            let mut state = 0xfedcba9876543210u64;
            let q: Vec<f64> = (0..tokens * inner)
                .map(|_| lcg(&mut state, 2.0) - 1.0)
                .collect();
            let k: Vec<f64> = (0..tokens * inner)
                .map(|_| lcg(&mut state, 2.0) - 1.0)
                .collect();
            let v: Vec<f64> = (0..tokens * inner)
                .map(|_| lcg(&mut state, 2.0) - 1.0)
                .collect();
            let ref_ = ref_sdpa(
                &q,
                &k,
                &v,
                tokens,
                heads,
                head_dim,
                1.0 / (head_dim as f64).sqrt(),
            );

            let q_buf = alloc_copy(
                &c,
                &f32s_to_f16_bytes(&q.iter().map(|v| *v as f32).collect::<Vec<_>>()),
            );
            let k_buf = alloc_copy(
                &c,
                &f32s_to_f16_bytes(&k.iter().map(|v| *v as f32).collect::<Vec<_>>()),
            );
            let v_buf = alloc_copy(
                &c,
                &f32s_to_f16_bytes(&v.iter().map(|v| *v as f32).collect::<Vec<_>>()),
            );
            let cu = DeviceBuf::alloc(c.session(), 2 * 4).unwrap();
            let cu_bytes: Vec<u8> = [0i32, tokens as i32]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            copy_h2d(&cu.view(), &cu_bytes, c.copy_stream()).unwrap();
            c.sync().unwrap();
            let out_buf = DeviceBuf::alloc(c.session(), tokens * inner * 2).unwrap();
            attention::dense_sdpa(
                &q_buf.view(),
                &k_buf.view(),
                &v_buf.view(),
                &cu.view(),
                &out_buf.view(),
                tokens,
                heads,
                c.compute_stream(),
            )
            .unwrap();
            let got = f16_bytes_to_f32(&read_back(&c, &out_buf.view()));
            assert_close(&got, &ref_, "dense_sdpa");
            let flash = DeviceBuf::alloc(c.session(), tokens * inner * 2).unwrap();
            v100h3rt::ops::flash::flash_attention(
                &q_buf.view(),
                &k_buf.view(),
                &v_buf.view(),
                &flash.view(),
                tokens,
                heads,
                c.compute_stream(),
            )
            .unwrap();
            let got = f16_bytes_to_f32(&read_back(&c, &flash.view()));
            assert_close(&got, &ref_, "flash_attention");
        }
    }

    #[test]
    fn dense_sdpa_qk_zero_reads_global_mean() {
        // Q=0、K=0：所有分数为 0，softmax 均匀；V 仅最后一个 token 非零时，
        // 每一行（含第一行）应读到全局均值 V_last/T。
        let c = ctx();
        let (tokens, heads) = (4usize, 2usize);
        let head_dim = attention::HEAD_DIM;
        let inner = heads * head_dim;
        let zero = vec![0f64; tokens * inner];
        let mut state = 0x0badf00d5eedbeefu64;
        let mut v = vec![0.0f64; tokens * inner];
        for slot in (tokens - 1) * inner..tokens * inner {
            v[slot] = lcg(&mut state, 3.0) - 1.5;
        }
        let ref_row0: Vec<f64> = (0..inner)
            .map(|d| v[(tokens - 1) * inner + d] / tokens as f64)
            .collect();

        let zero_bytes = f32s_to_f16_bytes(&zero.iter().map(|v| *v as f32).collect::<Vec<_>>());
        let q_buf = alloc_copy(&c, &zero_bytes);
        let k_buf = alloc_copy(&c, &zero_bytes);
        let v_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&v.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let cu = DeviceBuf::alloc(c.session(), 8).unwrap();
        let cu_bytes: Vec<u8> = [0i32, tokens as i32]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        copy_h2d(&cu.view(), &cu_bytes, c.copy_stream()).unwrap();
        c.sync().unwrap();
        let out_buf = DeviceBuf::alloc(c.session(), tokens * inner * 2).unwrap();
        attention::dense_sdpa(
            &q_buf.view(),
            &k_buf.view(),
            &v_buf.view(),
            &cu.view(),
            &out_buf.view(),
            tokens,
            heads,
            c.compute_stream(),
        )
        .unwrap();
        let got = f16_bytes_to_f32(&read_back(&c, &out_buf.view()));
        assert_close(&got[..inner], &ref_row0, "dense_sdpa 第一行全局均值");
        // 双向：第一行能看到最后一个 token（均匀注意力已覆盖该性质）。
        assert!(got[0] != 0.0, "第一行应为非零均值，实际 {got:?}");
    }

    #[test]
    fn swiglu_tail_block() {
        let c = ctx();
        let (tokens, ffn_width) = (3usize, 6usize); // ffn 6 不是 8 的倍数：非向量化尾路径
        let mut state = 0xdeadbeefcafe1234u64;
        let gate_up: Vec<f64> = (0..tokens * 2 * ffn_width)
            .map(|_| lcg(&mut state, 6.0) - 3.0)
            .collect();
        let ref_ = ref_silu_mul(&gate_up, tokens, ffn_width);

        let in_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&gate_up.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let out_buf = DeviceBuf::alloc(c.session(), tokens * ffn_width * 2).unwrap();
        ffn::swiglu(
            &in_buf.view(),
            &out_buf.view(),
            tokens,
            ffn_width,
            c.compute_stream(),
        )
        .unwrap();
        let got = f16_bytes_to_f32(&read_back(&c, &out_buf.view()));
        assert_close(&got, &ref_, "swiglu");
    }

    #[test]
    fn swiglu_vector_width_real_ffn() {
        let c = ctx();
        let (tokens, ffn_width) = (3usize, 3584usize); // 实际每卡 FFN 宽度，8 对齐向量路径
        let mut state = 0x1234_5678_9abc_def0u64;
        let gate_up: Vec<f64> = (0..tokens * 2 * ffn_width)
            .map(|_| lcg(&mut state, 10.0) - 5.0)
            .collect();
        let input_bytes = f32s_to_f16_bytes(&gate_up.iter().map(|v| *v as f32).collect::<Vec<_>>());
        // 参考使用与设备相同的 FP16 输入，避免把输入量化误差计入算子误差。
        let quantized: Vec<f64> = f16_bytes_to_f32(&input_bytes)
            .into_iter()
            .map(|v| v as f64)
            .collect();
        let ref_ = ref_silu_mul(&quantized, tokens, ffn_width);
        let in_buf = alloc_copy(&c, &input_bytes);
        let out_buf = DeviceBuf::alloc(c.session(), tokens * ffn_width * 2).unwrap();
        ffn::swiglu(
            &in_buf.view(),
            &out_buf.view(),
            tokens,
            ffn_width,
            c.compute_stream(),
        )
        .unwrap();
        let got = f16_bytes_to_f32(&read_back(&c, &out_buf.view()));
        assert_close(&got, &ref_, "swiglu vector");
    }

    #[test]
    fn add_gated_per_token_gate() {
        let c = ctx();
        let (tokens, hidden, mod_rows) = (2usize, 8usize, 2usize);
        let mut state = 0x7777555533331111u64;
        let hidden_vals: Vec<f64> = (0..tokens * hidden)
            .map(|_| lcg(&mut state, 4.0) - 2.0)
            .collect();
        let delta: Vec<f64> = (0..tokens * hidden)
            .map(|_| lcg(&mut state, 4.0) - 2.0)
            .collect();
        let mod_table: Vec<f64> = (0..mod_rows * 6 * hidden)
            .map(|_| lcg(&mut state, 2.0) - 0.5)
            .collect();
        let rows = vec![0usize, 1];
        let ref_ = ref_add_gated(&hidden_vals, &delta, &mod_table, &rows, tokens, hidden, 2);

        let hidden_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&hidden_vals.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let delta_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&delta.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let mod_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&mod_table.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let rows_buf = alloc_copy(
            &c,
            &rows
                .iter()
                .flat_map(|&r| (r as i32).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        residual::add_gated(
            &hidden_buf.view(),
            &delta_buf.view(),
            &mod_buf.view(),
            &rows_buf.view(),
            tokens,
            hidden,
            mod_rows,
            2,
            c.compute_stream(),
        )
        .unwrap();
        let got = f16_bytes_to_f32(&read_back(&c, &hidden_buf.view()));
        assert_close(&got, &ref_, "add_gated");
    }

    #[test]
    fn prepare_qkv_split_norm_rope() {
        let c = ctx();
        let (tokens, heads, head_dim) = (2usize, 2usize, 16usize);
        let freqs = 2;
        let rope_half = 3 * freqs; // 前缀 12 <= 16
        let inner = heads * head_dim;
        let mut state = 0x1122334455667788u64;
        let qkv: Vec<f64> = (0..tokens * 3 * inner)
            .map(|_| lcg(&mut state, 3.0) - 1.5)
            .collect();
        let q_norm: Vec<f64> = (0..head_dim).map(|_| lcg(&mut state, 2.0) - 0.5).collect();
        let k_norm: Vec<f64> = (0..head_dim).map(|_| lcg(&mut state, 2.0) - 0.5).collect();
        // 角度：3 坐标 × 频率，轴主序。
        let angles: Vec<f64> = (0..tokens * rope_half)
            .map(|_| lcg(&mut state, 6.28))
            .collect();
        let (rq, rk, rv) = ref_prepare_qkv(
            &qkv, &q_norm, &k_norm, &angles, tokens, heads, head_dim, rope_half, 1e-5,
        );

        let qkv_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&qkv.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let qn_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&q_norm.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let kn_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&k_norm.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let angles_buf = DeviceBuf::alloc(c.session(), tokens * rope_half * 4).unwrap();
        let angle_bytes: Vec<u8> = angles
            .iter()
            .flat_map(|a| (*a as f32).to_bits().to_le_bytes())
            .collect();
        copy_h2d(&angles_buf.view(), &angle_bytes, c.copy_stream()).unwrap();
        let q_buf = DeviceBuf::alloc(c.session(), tokens * inner * 2).unwrap();
        let k_buf = DeviceBuf::alloc(c.session(), tokens * inner * 2).unwrap();
        let v_buf = DeviceBuf::alloc(c.session(), tokens * inner * 2).unwrap();
        rope::prepare_qkv(
            &qkv_buf.view(),
            &qn_buf.view(),
            &kn_buf.view(),
            &angles_buf.view(),
            &q_buf.view(),
            &k_buf.view(),
            &v_buf.view(),
            tokens,
            heads,
            head_dim,
            rope_half,
            1e-5,
            c.compute_stream(),
        )
        .unwrap();
        let got_q = f16_bytes_to_f32(&read_back(&c, &q_buf.view()));
        let got_k = f16_bytes_to_f32(&read_back(&c, &k_buf.view()));
        let got_v = f16_bytes_to_f32(&read_back(&c, &v_buf.view()));
        assert_close(&got_q, &rq, "prepare_qkv q");
        assert_close(&got_k, &rk, "prepare_qkv k");
        assert_close(&got_v, &rv, "prepare_qkv v");
    }

    /// 整段 192 帧的每卡形状；两种稠密实现共用输入，3 次预热后测 10 次。
    #[test]
    #[ignore = "需要调用方选择 V100"]
    fn full_sequence_attention_4092() {
        bench_full_attention(4092, &[false, true]);
    }

    /// Ref2VA 720p 和 1080p 五秒单卡形状。只测 Flash，仍核对尾行尾头。
    #[test]
    #[ignore = "需要调用方选择 V100，最大约 1.02 GiB 显存"]
    fn full_sequence_flash_long() {
        for t in [34486, 75926] {
            bench_full_attention(t, &[true]);
        }
    }

    fn bench_full_attention(t: usize, backends: &[bool]) {
        use v100h3rt::runtime::events::Timer;
        let c = ctx();
        let h = 14usize;
        let n = t * h * attention::HEAD_DIM;
        let mut seed = 42u64;
        let mut data = || {
            (0..n)
                .map(|_| (lcg(&mut seed, 2.) - 1.) as f32)
                .collect::<Vec<_>>()
        };
        let (q, k, v) = (data(), data(), data());
        let [qb, kb, vb] = [&q, &k, &v].map(|x| alloc_copy(&c, &f32s_to_f16_bytes(x)));
        let cu = alloc_copy(
            &c,
            &[0i32, t as i32]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let timer = Timer::new(c.session()).unwrap();
        let stream = c.compute_stream();
        let reference = ref_sdpa_row(&q, &k, &v, t, h, 128, t - 1, h - 1, 1. / 128f64.sqrt());
        for &flash in backends {
            let out = DeviceBuf::alloc(c.session(), n * 2).unwrap();
            let mut samples = Vec::new();
            for iter in 0..13 {
                timer.start(stream).unwrap();
                if flash {
                    v100h3rt::ops::flash::flash_attention(
                        &qb.view(),
                        &kb.view(),
                        &vb.view(),
                        &out.view(),
                        t,
                        h,
                        stream,
                    )
                    .unwrap();
                } else {
                    attention::dense_sdpa(
                        &qb.view(),
                        &kb.view(),
                        &vb.view(),
                        &cu.view(),
                        &out.view(),
                        t,
                        h,
                        stream,
                    )
                    .unwrap();
                }
                timer.stop(stream).unwrap();
                let us = timer.elapsed_us().unwrap();
                if iter >= 3 {
                    samples.push(us as f64);
                }
            }
            let got = f16_bytes_to_f32(&read_back(&c, &out.view()));
            assert!(got.iter().all(|x| x.is_finite()));
            assert_close(&got[n - 128..], &reference, "整段尾行尾头");
            eprintln!(
                "{t}×14×128 flash={flash} 中位数 {:.3} ms",
                v100h3rt::metrics::median(&samples) / 1000.
            );
        }
    }

    /// 真实尺寸占位。
    /// 单卡约需 0.5 GiB 显存（4 个 [T, 14, 128] FP16 数组），运行前自行判断。
    #[test]
    #[ignore]
    fn real_size_dense_sdpa_smoke() {
        let c = ctx();
        let (tokens, heads) = (32768usize, 14usize);
        let head_dim = attention::HEAD_DIM;
        let inner = heads * head_dim;
        let mut state = 0xabc123def4567890u64;
        let q: Vec<f32> = (0..tokens * inner)
            .map(|_| (lcg(&mut state, 2.0) - 1.0) as f32)
            .collect();
        let k: Vec<f32> = (0..tokens * inner)
            .map(|_| (lcg(&mut state, 2.0) - 1.0) as f32)
            .collect();
        let v: Vec<f32> = (0..tokens * inner)
            .map(|_| (lcg(&mut state, 2.0) - 1.0) as f32)
            .collect();

        let q_buf = alloc_copy(&c, &f32s_to_f16_bytes(&q));
        let k_buf = alloc_copy(&c, &f32s_to_f16_bytes(&k));
        let v_buf = alloc_copy(&c, &f32s_to_f16_bytes(&v));
        let cu = DeviceBuf::alloc(c.session(), 8).unwrap();
        let cu_bytes: Vec<u8> = [0i32, tokens as i32]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        copy_h2d(&cu.view(), &cu_bytes, c.copy_stream()).unwrap();
        c.sync().unwrap();
        let out_buf = DeviceBuf::alloc(c.session(), tokens * inner * 2).unwrap();
        attention::dense_sdpa(
            &q_buf.view(),
            &k_buf.view(),
            &v_buf.view(),
            &cu.view(),
            &out_buf.view(),
            tokens,
            heads,
            c.compute_stream(),
        )
        .unwrap();

        // 只对照 1 个 token 的 1 个头：f64 参考按单行计算（O(T·d)），
        // 全矩阵参考在真实尺寸下是 O(T²)，CPU 上不可行。
        let tq = 7;
        let h = 3;
        let ref_row_slice = ref_sdpa_row(
            &q,
            &k,
            &v,
            tokens,
            heads,
            head_dim,
            tq,
            h,
            1.0 / (head_dim as f64).sqrt(),
        );
        let got = f16_bytes_to_f32(&read_back(&c, &out_buf.view()));
        let got_row = got[tq * inner + h * head_dim..tq * inner + (h + 1) * head_dim].to_vec();
        assert_close(
            &got_row,
            &ref_row_slice,
            "real_size_dense_sdpa 单 token 单头",
        );
    }

    /// patchify/unpatchify 设备封装
    /// Euler 更新、融合「unpatchify+取负+Euler」）。未在 v100 上运行，
    /// 验证。
    #[test]
    fn c08_patchify_euler_kernels() {
        let c = ctx();
        let (ch, f, h, w) = (2usize, 2usize, 4usize, 4usize);
        let elems = ch * f * h * w;
        let mut state = 0x0c08_5eed_1234_5678u64;
        let latent_vals: Vec<f64> = (0..elems)
            .map(|_| (lcg(&mut state, 4.0) - 2.0) * 0.25)
            .collect();
        let rows_vals: Vec<f64> = (0..elems)
            .map(|_| (lcg(&mut state, 4.0) - 2.0) * 0.25)
            .collect();
        let latent_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&latent_vals.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let rows_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&rows_vals.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        let out_rows = DeviceBuf::alloc(c.session(), elems * 2).unwrap();
        let out_latent = DeviceBuf::alloc(c.session(), elems * 2).unwrap();

        latent::patchify_video(
            &latent_buf.view(),
            &out_rows.view(),
            ch,
            f,
            h,
            w,
            c.compute_stream(),
        )
        .unwrap();
        let got_rows = f16_bytes_to_f32(&read_back(&c, &out_rows.view()));
        let ref_rows = latent::patchify_video_reference(&latent_vals, ch, f, h, w);
        assert_close(&got_rows, &ref_rows, "c08 patchify");

        latent::unpatchify_video(
            &out_rows.view(),
            &out_latent.view(),
            ch,
            f,
            h,
            w,
            c.compute_stream(),
        )
        .unwrap();
        let got_latent = f16_bytes_to_f32(&read_back(&c, &out_latent.view()));
        assert_close(&got_latent, &latent_vals, "c08 unpatchify 往返");

        let (sigma, sigma_next) = (0.8f64, 0.3f64);
        let euler_ref = latent::euler_update_reference(&latent_vals, &rows_vals, sigma, sigma_next);
        let euler_buf = alloc_copy(
            &c,
            &f32s_to_f16_bytes(&latent_vals.iter().map(|v| *v as f32).collect::<Vec<_>>()),
        );
        latent::euler_update(
            &euler_buf.view(),
            &rows_buf.view(),
            sigma as f32,
            sigma_next as f32,
            c.compute_stream(),
        )
        .unwrap();
        let got_euler = f16_bytes_to_f32(&read_back(&c, &euler_buf.view()));
        assert_close(&got_euler, &euler_ref, "c08 euler");

        let fused_ref = latent::vel_sign_euler_reference(
            &latent_vals,
            &rows_vals,
            ch,
            f,
            h,
            w,
            sigma,
            sigma_next,
        );
        latent::vel_sign_euler_video(
            &out_latent.view(),
            &rows_buf.view(),
            ch,
            f,
            h,
            w,
            sigma as f32,
            sigma_next as f32,
            c.compute_stream(),
        )
        .unwrap();
        let got_fused = f16_bytes_to_f32(&read_back(&c, &out_latent.view()));
        assert_close(&got_fused, &fused_ref, "c08 vel_sign_euler");
    }
}

// ---------------------------------------------------------------------------
// 主机测试
// ---------------------------------------------------------------------------

mod host {
    use super::*;
    use v100h3rt::ops::attention::{AttentionBackend, attention_reference, dense_reference};
    use v100h3rt::ops::ffn::swiglu_reference;
    use v100h3rt::ops::latent::{
        euler_update, euler_update_reference, patchify_video, patchify_video_reference,
        unpatchify_video, unpatchify_video_reference, vel_sign_euler_reference,
        vel_sign_euler_video,
    };
    use v100h3rt::ops::residual::fused_gated_add_rms_reference;
    use v100h3rt::ops::rope::prepare_qkv_reference;
    use v100h3rt::runtime::ffi::bindings::OnecatStream;
    use v100h3rt::runtime::memory::DeviceSlice;

    /// 相对 L2 距离：sqrt(Σ(g−r)²)/sqrt(Σr²)。
    fn rel_l2(got: &[f32], ref_: &[f64]) -> f64 {
        assert_eq!(got.len(), ref_.len(), "rel_l2: 长度不符");
        let num: f64 = got
            .iter()
            .zip(ref_.iter())
            .map(|(g, r)| ((*g as f64) - *r) * ((*g as f64) - *r))
            .sum();
        let den: f64 = ref_.iter().map(|r| r * r).sum();
        (num / den).sqrt()
    }

    /// dense_reference（f32 入、f64 内部、f32 出）对照 f64 朴素参考。
    #[test]
    fn a01_dense_reference_matches_f64_naive() {
        let (tokens, heads) = (5usize, 2usize); // 5 非 8 倍数：尾块
        let head_dim = v100h3rt::ops::attention::HEAD_DIM;
        let inner = heads * head_dim;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut state = 0x5eedbad111223344u64;
        let q: Vec<f64> = (0..tokens * inner)
            .map(|_| lcg(&mut state, 2.0) - 1.0)
            .collect();
        let k: Vec<f64> = (0..tokens * inner)
            .map(|_| lcg(&mut state, 2.0) - 1.0)
            .collect();
        let v: Vec<f64> = (0..tokens * inner)
            .map(|_| lcg(&mut state, 2.0) - 1.0)
            .collect();
        let ref_ = ref_sdpa(&q, &k, &v, tokens, heads, head_dim, scale);
        let got = dense_reference(
            &q.iter().map(|x| *x as f32).collect::<Vec<_>>(),
            &k.iter().map(|x| *x as f32).collect::<Vec<_>>(),
            &v.iter().map(|x| *x as f32).collect::<Vec<_>>(),
            tokens,
            heads,
            scale,
        );
        // f64 内部 + f32 舍入输出：逐元素 1e-5 足够（不放宽到掩盖错误）。
        for (i, (g, r)) in got.iter().zip(ref_.iter()).enumerate() {
            assert!(
                ((*g as f64) - *r).abs() <= 1e-5,
                "dense_reference: 元素 {i} got {g} 参考 {r}"
            );
        }
    }

    /// 双向性固定值：Q=K=0（分数全 0、softmax 均匀）、V 仅末行非零时
    /// 第一行必须读到全局均值 V_last/T（f32 逐位）。
    #[test]
    fn a01_dense_bidirectional_pin() {
        let (tokens, heads) = (4usize, 2usize);
        let head_dim = v100h3rt::ops::attention::HEAD_DIM;
        let inner = heads * head_dim;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let zero = vec![0.0f32; tokens * inner];
        let mut state = 0x0badf00d5eedbeefu64;
        let mut v = vec![0.0f32; tokens * inner];
        for slot in (tokens - 1) * inner..tokens * inner {
            v[slot] = (lcg(&mut state, 3.0) - 1.5) as f32;
        }
        let got = dense_reference(&zero, &zero, &v, tokens, heads, scale);
        for d in 0..inner {
            let expected = (v[(tokens - 1) * inner + d] as f64 / tokens as f64) as f32;
            assert_eq!(
                got[d], expected,
                "第一行应逐位读到全局均值 V_last/T（d={d}）"
            );
        }
        assert!(got[0] != 0.0, "第一行应为非零均值，实际 {got:?}");
    }

    /// 后端分发一致性：默认 Dense；Dense 与 dense_reference 逐位；
    /// Flash/SplitKv 与 f64 参考 rel-L2 < 1e-4；SplitKv{1} 与 Flash 逐位。
    #[test]
    fn a01_backend_dispatch_consistency() {
        assert_eq!(
            AttentionBackend::default(),
            AttentionBackend::Dense,
            "默认后端必须是 Dense（默认只启用一个候选）"
        );
        let (tokens, heads) = (33usize, 2usize); // 尾块 + 非整段分段
        let head_dim = v100h3rt::ops::attention::HEAD_DIM;
        let inner = heads * head_dim;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut state = 0x1a2b3c4d5e6f7788u64;
        let q: Vec<f64> = (0..tokens * inner)
            .map(|_| lcg(&mut state, 2.0) - 1.0)
            .collect();
        let k: Vec<f64> = (0..tokens * inner)
            .map(|_| lcg(&mut state, 2.0) - 1.0)
            .collect();
        let v: Vec<f64> = (0..tokens * inner)
            .map(|_| lcg(&mut state, 2.0) - 1.0)
            .collect();
        let q32: Vec<f32> = q.iter().map(|x| *x as f32).collect();
        let k32: Vec<f32> = k.iter().map(|x| *x as f32).collect();
        let v32: Vec<f32> = v.iter().map(|x| *x as f32).collect();

        let ref_ = ref_sdpa(&q, &k, &v, tokens, heads, head_dim, scale);
        let dense = attention_reference(
            &q32,
            &k32,
            &v32,
            tokens,
            heads,
            &AttentionBackend::Dense,
            scale,
        );
        let dense_direct = dense_reference(&q32, &k32, &v32, tokens, heads, scale);
        assert_eq!(
            dense, dense_direct,
            "Dense 分发应与 dense_reference 逐位一致"
        );

        let flash_r = attention_reference(
            &q32,
            &k32,
            &v32,
            tokens,
            heads,
            &AttentionBackend::Flash,
            scale,
        );
        assert!(
            rel_l2(&flash_r, &ref_) < 1e-4,
            "Flash 主机参考 rel-L2 超差：{}",
            rel_l2(&flash_r, &ref_)
        );

        let split4 = attention_reference(
            &q32,
            &k32,
            &v32,
            tokens,
            heads,
            &AttentionBackend::SplitKv { segments: 4 },
            scale,
        );
        assert!(
            rel_l2(&split4, &ref_) < 1e-4,
            "SplitKv(4) 主机参考 rel-L2 超差：{}",
            rel_l2(&split4, &ref_)
        );

        let split1 = attention_reference(
            &q32,
            &k32,
            &v32,
            tokens,
            heads,
            &AttentionBackend::SplitKv { segments: 1 },
            scale,
        );
        assert_eq!(
            flash_r, split1,
            "SplitKv{{1}} 必须与 Flash 主机参考逐位相等（同一代码路径）"
        );
    }

    /// 负例：SplitKv{{segments: 0}} 是非法后端配置。
    #[test]
    #[should_panic]
    fn a01_backend_splitkv_zero_panics() {
        let head_dim = v100h3rt::ops::attention::HEAD_DIM;
        let (tokens, heads) = (2usize, 1usize);
        let n = tokens * heads * head_dim;
        let q = vec![0.1f32; n];
        let k = vec![0.2f32; n];
        let v = vec![0.3f32; n];
        attention_reference(
            &q,
            &k,
            &v,
            tokens,
            heads,
            &AttentionBackend::SplitKv { segments: 0 },
            1.0,
        );
    }

    /// angle=0 时前缀=归一化值（f64 逐位）、尾部=归一化且随角度
    /// 不变、V 逐位透传。
    #[test]
    fn a04_prepare_qkv_tail_and_v_passthrough() {
        let (tokens, heads, head_dim) = (2usize, 2usize, 16usize);
        let freqs = 2;
        let rope_half = 3 * freqs; // 前缀 12，尾部 4 维
        let inner = heads * head_dim;
        let eps = 1e-5f64;
        let mut state = 0x51a1a1a1b2b2c3c3u64;
        let qkv: Vec<f64> = (0..tokens * 3 * inner)
            .map(|_| lcg(&mut state, 3.0) - 1.5)
            .collect();
        let q_norm: Vec<f64> = (0..head_dim).map(|_| lcg(&mut state, 2.0) - 0.5).collect();
        let k_norm: Vec<f64> = (0..head_dim).map(|_| lcg(&mut state, 2.0) - 0.5).collect();

        // 独立的归一化计算（不走被测函数）。
        let expected_normed = |weight: &[f64], src_off: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; tokens * inner];
            for t in 0..tokens {
                for h in 0..heads {
                    let row: Vec<f64> = (0..head_dim)
                        .map(|d| qkv[t * 3 * inner + src_off + h * head_dim + d])
                        .collect();
                    let sum_sq: f64 = row.iter().map(|x| x * x).sum();
                    let inv = 1.0 / (sum_sq / head_dim as f64 + eps).sqrt();
                    for d in 0..head_dim {
                        out[t * inner + h * head_dim + d] = row[d] * inv * weight[d];
                    }
                }
            }
            out
        };

        // angle=0：旋转为恒等 → Q/K 前缀与尾部都等于归一化值（逐位）。
        let angles_zero = vec![0.0f64; tokens * rope_half];
        let (q0, k0, v0) = prepare_qkv_reference(
            &qkv,
            &q_norm,
            &k_norm,
            &angles_zero,
            tokens,
            heads,
            head_dim,
            rope_half,
            eps,
        );
        assert_eq!(
            q0,
            expected_normed(&q_norm, 0),
            "angle=0 时 Q 应逐位等于归一化值"
        );
        assert_eq!(
            k0,
            expected_normed(&k_norm, inner),
            "angle=0 时 K 应逐位等于归一化值"
        );

        // V 逐位透传。
        let mut v_expected = vec![0.0f64; tokens * inner];
        for t in 0..tokens {
            for h in 0..heads {
                for d in 0..head_dim {
                    v_expected[t * inner + h * head_dim + d] =
                        qkv[t * 3 * inner + 2 * inner + h * head_dim + d];
                }
            }
        }
        assert_eq!(v0, v_expected, "V 应逐位透传");

        // 非零角度：尾部 [2·rope_half, head_dim) 仍等于归一化值（不旋转），
        // 前缀必须变化（旋转确实生效），V 仍逐位透传。
        let angles_nonzero: Vec<f64> = (0..tokens * rope_half)
            .map(|i| 0.7 * (i as f64) + 0.3)
            .collect();
        let (q1, k1, v1) = prepare_qkv_reference(
            &qkv,
            &q_norm,
            &k_norm,
            &angles_nonzero,
            tokens,
            heads,
            head_dim,
            rope_half,
            eps,
        );
        for (i, (a, b)) in q0.iter().zip(q1.iter()).enumerate() {
            if i % head_dim >= 2 * rope_half {
                assert_eq!(a, b, "Q 尾部维不应随角度变化（i={i}）");
            }
        }
        for (i, (a, b)) in k0.iter().zip(k1.iter()).enumerate() {
            if i % head_dim >= 2 * rope_half {
                assert_eq!(a, b, "K 尾部维不应随角度变化（i={i}）");
            }
        }
        let prefix_changed = (0..q0.len()).any(|i| i % head_dim < 2 * rope_half && q0[i] != q1[i]);
        assert!(prefix_changed, "非零角度时前缀必须旋转");
        assert_eq!(v1, v_expected, "V 应与角度无关、逐位透传");
    }

    /// 融合参考 == 两步参考（f64 逐位）：x' 逐位等于 add_gated 参考
    /// y 逐位等于“add_gated → modulated_rms”两步流水。
    #[test]
    fn a07_fused_equals_two_step() {
        let (tokens, hidden, mod_rows) = (3usize, 8usize, 2usize);
        let (gate, scale, shift, eps) = (2usize, 1usize, 0usize, 1e-5f64);
        let mut state = 0x7f7f5f5f3f3f1f1fu64;
        let hidden_vals: Vec<f64> = (0..tokens * hidden)
            .map(|_| lcg(&mut state, 4.0) - 2.0)
            .collect();
        let delta: Vec<f64> = (0..tokens * hidden)
            .map(|_| lcg(&mut state, 4.0) - 2.0)
            .collect();
        let mod_table: Vec<f64> = (0..mod_rows * 6 * hidden)
            .map(|_| lcg(&mut state, 2.0) - 1.0)
            .collect();
        let weight: Vec<f64> = (0..hidden).map(|_| lcg(&mut state, 2.0) - 0.5).collect();
        let rows = vec![1usize, 0, 1];

        let (x_prime, y) = fused_gated_add_rms_reference(
            &hidden_vals,
            &delta,
            &mod_table,
            &rows,
            &weight,
            tokens,
            hidden,
            mod_rows,
            gate,
            scale,
            shift,
            eps,
        );
        let step1 = ref_add_gated(
            &hidden_vals,
            &delta,
            &mod_table,
            &rows,
            tokens,
            hidden,
            gate,
        );
        assert_eq!(x_prime, step1, "x' 应与 add_gated 参考逐位一致（f64）");
        let step2 = ref_modulated_rms(
            &step1, &weight, &mod_table, &rows, tokens, hidden, mod_rows, scale, shift, eps,
        );
        assert_eq!(y, step2, "融合结果应与两步参考逐位一致（f64）");
    }

    /// swiglu 尾块（ffn=6 非 8 倍数）对照 f64 参考 + gate/up 边界
    /// （前一半 gate、后一半 up）。
    #[test]
    fn a08_swiglu_reference_tail_and_layout() {
        let (tokens, ffn_width) = (3usize, 6usize);
        let mut state = 0xdeadbeefcafe1234u64;
        let gate_up64: Vec<f64> = (0..tokens * 2 * ffn_width)
            .map(|_| lcg(&mut state, 6.0) - 3.0)
            .collect();
        let gate_up: Vec<f32> = gate_up64.iter().map(|x| *x as f32).collect();
        let got = swiglu_reference(&gate_up, tokens, ffn_width);
        let ref_ = ref_silu_mul(&gate_up64, tokens, ffn_width);
        for (i, (g, r)) in got.iter().zip(ref_.iter()).enumerate() {
            assert!(
                ((*g as f64) - *r).abs() <= 1e-6,
                "swiglu_reference: 元素 {i} got {g} 参考 {r}"
            );
        }

        // gate 半全 0 → silu(0)=0 → 输出必须全 0（固定住 gate 在前半）。
        let mut zero_gate = vec![0.0f32; tokens * 2 * ffn_width];
        for t in 0..tokens {
            for i in 0..ffn_width {
                zero_gate[t * 2 * ffn_width + ffn_width + i] = 0.25;
            }
        }
        let out_zero_gate = swiglu_reference(&zero_gate, tokens, ffn_width);
        assert!(
            out_zero_gate.iter().all(|&x| x == 0.0),
            "gate 半为 0 时输出必须全 0"
        );

        // 交换 gate/up 顺序 → 结果必须不同（顺序敏感）；并固定 silu 值。
        let (g, u) = (0.5f64, -0.75f64);
        let gu1 = vec![g as f32, u as f32];
        let gu2 = vec![u as f32, g as f32];
        let o1 = swiglu_reference(&gu1, 1, 1);
        let o2 = swiglu_reference(&gu2, 1, 1);
        assert_ne!(o1[0], o2[0], "交换 gate/up 应改变结果");
        let expected = (g / (1.0 + (-g).exp()) * u) as f32;
        assert!(
            ((o1[0] as f64) - (expected as f64)).abs() < 1e-6,
            "silu 值不符：got {} 期望 {expected}",
            o1[0]
        );
    }

    /// 16 字节对齐的合成设备缓冲（默认构建只做参数校验，不解引用）。
    #[repr(align(16))]
    struct AlignedBuf<const N: usize>([u8; N]);

    impl<const N: usize> AlignedBuf<N> {
        fn new() -> Self {
            Self([0u8; N])
        }

        fn slice(&self, len: usize) -> DeviceSlice {
            DeviceSlice::from_raw(
                self.0.as_ptr() as *const std::ffi::c_void,
                len,
                std::ptr::null_mut(),
            )
        }
    }

    fn dummy_stream() -> OnecatStream {
        OnecatStream::null()
    }

    /// patchify 布局固定值（行序帧→patch_y→patch_x→通道→(oy,ox)）
    /// 与 `dit::patch::pack_video` 一致、unpatchify 逆变换。
    #[test]
    fn c08_patchify_reference_layout_and_roundtrip() {
        let (c, f, h, w) = (2usize, 2usize, 4usize, 4usize);
        let latent: Vec<f64> = (0..c * f * h * w).map(|i| i as f64).collect();
        let rows = patchify_video_reference(&latent, c, f, h, w);
        assert_eq!(rows.len(), latent.len());
        // latent 下标 = ((c·F+f)·H+y)·W+x；首 patch (f=0,py=0,px=0)：
        // c=0 取 (y,x)=(0,0),(0,1),(1,0),(1,1) → 0,1,4,5；
        // c=1 同块 → ((1·2+0)·4+y)·4+x → 32,33,36,37。
        assert_eq!(&rows[0..8], &[0.0, 1.0, 4.0, 5.0, 32.0, 33.0, 36.0, 37.0]);
        // 第二 patch px=1（x=2,3）。
        assert_eq!(&rows[8..16], &[2.0, 3.0, 6.0, 7.0, 34.0, 35.0, 38.0, 39.0]);

        // 与 dit/patch.rs 的 pack_video 逐值一致（小整数在 f32 中精确）。
        let latent32: Vec<f32> = latent.iter().map(|v| *v as f32).collect();
        let packed = v100h3rt::dit::patch::pack_video(&latent32, c, f, h, w);
        assert_eq!(
            rows.iter().map(|v| *v as f32).collect::<Vec<_>>(),
            packed,
            "patchify 参考必须与 pack_video 布局一致"
        );

        let back = unpatchify_video_reference(&rows, c, f, h, w);
        assert_eq!(back, latent, "unpatchify(patchify(x)) 必须逐位还原");
        let unpacked = v100h3rt::dit::patch::unpack_video(&packed, c, f, h, w);
        assert_eq!(back.iter().map(|v| *v as f32).collect::<Vec<_>>(), unpacked);
    }

    /// Euler 高精度参考 + 融合「unpatchify + 取负 + Euler」与三步
    /// 参考逐位等价，并固定住速度符号（velocity 行为未取负的原始投影）。
    #[test]
    fn c08_euler_fused_equiv_and_sign_pin() {
        let (c, f, h, w) = (2usize, 2usize, 2usize, 2usize);
        let elems = c * f * h * w;
        let mut state = 0x0c08_e01e_2f0e_1234u64;
        let latent: Vec<f64> = (0..elems).map(|_| lcg(&mut state, 2.0) - 1.0).collect();
        let velocity_rows: Vec<f64> = (0..elems).map(|_| lcg(&mut state, 2.0) - 1.0).collect();
        let (sigma, sigma_next) = (0.75f64, 0.25f64);

        let unpacked = unpatchify_video_reference(&velocity_rows, c, f, h, w);
        let neg: Vec<f64> = unpacked.iter().map(|v| -v).collect();
        let three_step = euler_update_reference(&latent, &neg, sigma, sigma_next);
        let fused =
            vel_sign_euler_reference(&latent, &velocity_rows, c, f, h, w, sigma, sigma_next);
        assert_eq!(fused, three_step, "融合参考与三步参考必须逐位相等（f64）");

        // 逐元素固定住公式：latent + (sigma_next−sigma)·(−unpatchify(rows))。
        for i in 0..elems {
            let expected = latent[i] + (sigma_next - sigma) * (-unpacked[i]);
            assert_eq!(fused[i], expected, "元素 {i} 融合公式不符");
        }
        // 元素 0 对应 velocity_rows[0]（首 patch 的 c=0,oy=0,ox=0）；
        // sigma_next<sigma 且行未取负：正的 raw row 使 latent 增大。
        let raw = velocity_rows[0];
        assert_eq!(fused[0], latent[0] + (sigma - sigma_next) * raw);
        assert_ne!(fused[0], latent[0] - (sigma - sigma_next) * raw);

        // 平铺 Euler 参考本身：等长固定值与长度不符 panic。
        let v = [0.5f64, -1.0, 2.0];
        let x = [1.0f64, 2.0, 3.0];
        assert_eq!(
            euler_update_reference(&x, &v, 1.0, 0.0),
            vec![0.5, 3.0, 1.0]
        );
    }

    /// 默认构建门控：合法参数走 `backend_missing`（不是 CPU 回退）
    /// 非法形状/对齐/重叠在调用原生符号前即报错。
    #[test]
    fn c08_wrappers_validate_and_default_gate() {
        let a = AlignedBuf::<256>::new();
        let b = AlignedBuf::<256>::new();
        let stream = dummy_stream();
        let (ch, f, h, w) = (1usize, 1usize, 2usize, 2usize);
        let bytes = ch * f * h * w * 2; // 8 字节

        // 奇数高/宽：形状错误。
        assert!(patchify_video(&a.slice(bytes), &b.slice(bytes), 1, 1, 3, 2, stream).is_err());
        // 长度不符：形状错误。
        assert!(patchify_video(&a.slice(bytes), &b.slice(bytes + 2), ch, f, h, w, stream).is_err());
        // 未 16 字节对齐：形状错误。
        let misaligned = unsafe {
            DeviceSlice::from_raw(
                a.0.as_ptr().add(1) as *const std::ffi::c_void,
                bytes,
                std::ptr::null_mut(),
            )
        };
        assert!(
            patchify_video(&misaligned, &b.slice(bytes), ch, f, h, w, stream).is_err(),
            "未对齐指针必须报错"
        );
        // latent 与 rows 重叠：拒绝。
        assert!(patchify_video(&a.slice(bytes), &a.slice(bytes), ch, f, h, w, stream).is_err());
        // Euler：长度不等/奇数/重叠拒绝。
        assert!(euler_update(&a.slice(bytes), &b.slice(bytes + 2), 0.75, 0.25, stream).is_err());
        assert!(euler_update(&a.slice(3), &b.slice(3), 0.75, 0.25, stream).is_err());
        assert!(euler_update(&a.slice(bytes), &a.slice(bytes), 0.75, 0.25, stream).is_err());
        // 融合内核：重叠拒绝。
        assert!(
            vel_sign_euler_video(
                &a.slice(bytes),
                &a.slice(bytes),
                ch,
                f,
                h,
                w,
                0.75,
                0.25,
                stream
            )
            .is_err()
        );
        assert!(unpatchify_video(&a.slice(bytes), &b.slice(bytes), 1, 1, 2, 3, stream).is_err());

        #[cfg(not(feature = "sm70"))]
        {
            let err = euler_update(&a.slice(bytes), &b.slice(bytes), 0.75, 0.25, stream)
                .expect_err("默认构建必须报后端缺失");
            assert!(
                err.to_string().contains("默认构建无 GPU 后端"),
                "默认构建错误应明确说明无 GPU 后端：{err}"
            );
            let err = patchify_video(&a.slice(bytes), &b.slice(bytes), ch, f, h, w, stream)
                .expect_err("默认构建必须报后端缺失");
            assert!(err.to_string().contains("默认构建无 GPU 后端"));
            let err = vel_sign_euler_video(
                &a.slice(bytes),
                &b.slice(bytes),
                ch,
                f,
                h,
                w,
                0.75,
                0.25,
                stream,
            )
            .expect_err("默认构建必须报后端缺失");
            assert!(err.to_string().contains("默认构建无 GPU 后端"));
        }
    }
}
