//! 单卡 Qwen 内核数值对照。显式选择可见卡后用 --features sm70 --ignored 运行。
#![cfg(feature = "sm70")]
use v100h3rt::runtime::device::RankContext;
use v100h3rt::runtime::memory::{DeviceBuf, copy_d2h, copy_h2d};
use v100h3rt::text::gpu::{causal_gqa_sdpa, mrope_rotate};
use v100h3rt::weights::load::{f16_to_f32_bits, f32_to_f16_bits};

#[test]
#[ignore = "需要调用方显式指定 CUDA_VISIBLE_DEVICES 和 sm70 设备"]
fn text_prefill_rotation_and_grouped_causality() {
    assert!(!std::env::var("CUDA_VISIBLE_DEVICES").unwrap().is_empty());
    let ctx = RankContext::new(0, 0).unwrap();
    let stream = ctx.compute_stream();
    let upload = |bytes: Vec<u8>| {
        let buf = DeviceBuf::alloc(ctx.session(), bytes.len()).unwrap();
        copy_h2d(&buf.view(), &bytes, stream).unwrap();
        ctx.sync().unwrap();
        buf
    };
    let read = |buf: &DeviceBuf| {
        let mut data = vec![0; buf.view().len()];
        copy_d2h(&mut data, &buf.view(), stream).unwrap();
        ctx.sync().unwrap();
        data.chunks_exact(2)
            .map(|b| f32::from_bits(f16_to_f32_bits(u16::from_ne_bytes([b[0], b[1]]))))
            .collect::<Vec<_>>()
    };
    let encode = |values: &[f32]| {
        values
            .iter()
            .flat_map(|&x| f32_to_f16_bits(x).to_ne_bytes())
            .collect::<Vec<_>>()
    };
    let mut x = vec![1., 2., 3., 4., 5., 6., 7., 8.];
    let buf = upload(encode(&x));
    let angles = [0.0f32, std::f32::consts::FRAC_PI_2, -0.5];
    let a = upload(angles.iter().flat_map(|x| x.to_ne_bytes()).collect());
    mrope_rotate(&buf.view(), &a.view(), 1, 1, 8, 3, stream).unwrap();
    v100h3rt::text::mrope::apply(&mut x, 1, 8, &angles).unwrap();
    assert_eq!(encode(&read(&buf)), encode(&x));

    // 两个 KV 头各服务三个 Q 头；总行数不是每 block 的 warp 数的倍数。
    let (t, h, g, d) = (3, 6, 2, 128);
    let mut q = vec![0.; t * h * d];
    let mut k = vec![0.; t * g * d];
    let mut v = vec![0.; t * g * d];
    for r in 0..t * h {
        q[r * d + 97] = (r % h + 1) as f32;
    }
    for r in 0..t * g {
        k[r * d + 97] = (r / g) as f32;
        for i in 0..d {
            v[r * d + i] = (r * 2 + i % 3) as f32;
        }
    }
    let (qb, kb, vb) = (upload(encode(&q)), upload(encode(&k)), upload(encode(&v)));
    let out = DeviceBuf::alloc(ctx.session(), q.len() * 2).unwrap();
    causal_gqa_sdpa(
        &qb.view(),
        &kb.view(),
        &vb.view(),
        &out.view(),
        t,
        h,
        g,
        d,
        0.5,
        stream,
    )
    .unwrap();
    let actual = read(&out);
    for row in 0..t * h {
        for i in 0..d {
            let (mut sum, mut mass) = (0., 0.);
            for j in 0..=row / h {
                let kv = j * g + (row % h) / (h / g);
                let p = (q[row * d + 97] as f64 * k[kv * d + 97] as f64 * 0.5).exp();
                sum += p * v[kv * d + i] as f64;
                mass += p;
            }
            assert_eq!(
                f32_to_f16_bits(actual[row * d + i]),
                f32_to_f16_bits((sum / mass) as f32),
                "row={row}, i={i}"
            );
        }
    }
}

#[test]
#[ignore = "需调用方显式给出四张 NVLink 卡"]
fn text_tp4_greedy_sharded_vocabulary() {
    use v100h3rt::runtime::comm::Group;
    use v100h3rt::text::{
        gpu::{QwenRankLayer, QwenRankWeights, decode_greedy_tp4, upload_rank_weights},
        qwen::{EmbedStore, QwenConfig},
    };
    assert_eq!(
        std::env::var("CUDA_VISIBLE_DEVICES")
            .unwrap()
            .split(',')
            .count(),
        4
    );
    let cfg = QwenConfig {
        vocab: 11,
        layers: 1,
        hidden: 16,
        q_heads: 4,
        kv_heads: 4,
        head_dim: 8,
        ffn: 32,
        rope_freqs: 1,
        rope_base: 10000.,
        rms_eps: 1e-6,
    };
    let devices: Vec<_> = (0..4)
        .map(|r| RankContext::new(r, r as i32).unwrap())
        .collect();
    let ctxs = std::array::from_fn(|r| &devices[r]);
    let group = Group::create(&ctxs).unwrap();
    let one = f32_to_f16_bits(1.);
    let small = f32_to_f16_bits(1. / 128.);
    let ranks = std::array::from_fn(|rank| {
        let layer = QwenRankLayer {
            rank,
            layer: 0,
            input_ln: vec![one; 16],
            post_ln: vec![one; 16],
            q_norm: vec![one; 8],
            k_norm: vec![one; 8],
            q_proj: vec![small; 128],
            k_proj: vec![small; 128],
            v_proj: vec![small; 128],
            o_proj: vec![small; 128],
            gate: vec![small; 128],
            up: vec![small; 128],
            down: vec![small; 128],
        };
        upload_rank_weights(
            &QwenRankWeights {
                rank,
                layers: vec![layer],
            },
            ctxs[rank],
        )
        .unwrap()
    });
    // one-hot 嵌入；词表行 i 的投影在 (i-3) mod 11 最大，贪心轨迹跨越四个不等长词表分片。
    let mut table = vec![0.; 11 * 16];
    let mut head = vec![0; 11 * 16];
    for i in 0..11 {
        table[i * 16 + i] = 1.;
        head[((i + 3) % 11) * 16 + i] = one;
    }
    let table = EmbedStore::new(table, 11, 16).unwrap();
    let run = |prompt: &[u32], head: &[u16], stop: &[u32]| {
        decode_greedy_tp4(
            &cfg, &ranks, &ctxs, &group, &table, &[one; 16], head, prompt, 5, stop,
        )
    };
    assert_eq!(run(&[0], &head, &[]).unwrap(), [3, 6, 9, 1, 4]);
    assert_eq!(run(&[4, 1], &head, &[10]).unwrap(), [4, 7]);
    assert!(run(&[0], &[], &[]).is_err());
}

#[test]
#[ignore = "需要显式指定可见 V100"]
fn vision_normalization_gelu_and_isolated_blocks() {
    use v100h3rt::{
        text::gpu::{gelu, layernorm_bias, vit_sdpa},
        vae::gpu::VaeDevice,
    };
    let d = VaeDevice::new(0).unwrap();
    let upload = |x: &[f32]| d.upload_f16("input", x).unwrap();
    let x = upload(&[1., 3., 4., 4.]);
    let y = d.alloc("norm", 8).unwrap();
    layernorm_bias(
        &x.view(),
        &upload(&[2., 3.]).view(),
        &upload(&[1., -1.]).view(),
        &y.view(),
        2,
        2,
        1e-6,
        d.compute(),
    )
    .unwrap();
    assert_eq!(d.download_f16("norm", &y).unwrap(), [-1., 2., 1., -1.]);
    for tanh in [false, true] {
        gelu(&y.view(), &x.view(), 4, tanh, d.compute()).unwrap();
        for (actual, expected) in d
            .download_f16("gelu", &x)
            .unwrap()
            .iter()
            .zip([-0.158655, 1.9545, 0.841345, -0.158655])
        {
            assert!((actual - expected).abs() < 0.001);
        }
    }
    let q = upload(&[0.; 3 * 72]);
    let k = upload(&[1.; 3 * 72]);
    let v = upload(&[vec![1.; 72], vec![3.; 72], vec![-5.; 72]].concat());
    let out = d.alloc("attn", 3 * 72 * 2).unwrap();
    let cu = d.upload_i32("cu", &[0, 2, 3]).unwrap();
    vit_sdpa(
        &q.view(),
        &k.view(),
        &v.view(),
        &cu.view(),
        &out.view(),
        3,
        2,
        1,
        72,
        1. / 72f32.sqrt(),
        d.compute(),
    )
    .unwrap();
    assert_eq!(
        d.download_f16("out", &out).unwrap(),
        [vec![2.; 144], vec![-5.; 72]].concat()
    );
}
