//! Flash Attention 主机参考与分段切分测试。
//!
//! 设备内核（native/sm70/flash.cu）未编译、未与实物核对；
//! 本文件只测主机参考（f32 块逻辑）与分段/工作区计算，不占卡。

use v100h3rt::ops::attention::dense_reference;
use v100h3rt::ops::flash::{
    FLASH_KV_BLOCK, SPLIT_KV_PARTIAL_BYTES, flash_reference, kv_segments, split_kv_reference,
    split_kv_workspace_bytes,
};

/// 相对 L2 距离：sqrt(Σ(g−r)²)/sqrt(Σr²)（双方 f32：dense_reference
/// 输出 f32，flash/split_kv 主机参考输出 f32）。
fn rel_l2(got: &[f32], ref_: &[f32]) -> f64 {
    assert_eq!(got.len(), ref_.len(), "rel_l2: 长度不符");
    let num: f64 = got
        .iter()
        .zip(ref_.iter())
        .map(|(g, r)| {
            let d = (*g as f64) - (*r as f64);
            d * d
        })
        .sum();
    let den: f64 = ref_.iter().map(|r| (*r as f64) * (*r as f64)).sum();
    (num / den).sqrt()
}

/// 确定性伪随机（LCG），输出 [0,1)。
fn lcg(state: &mut u64, scale: f64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * scale
}

/// 生成 tokens×heads×128 的确定性 f32 输入（[-1, 1) 量级）。
fn make_inputs(tokens: usize, heads: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let inner = heads * v100h3rt::ops::attention::HEAD_DIM;
    let mut state = seed;
    let q: Vec<f32> = (0..tokens * inner)
        .map(|_| (lcg(&mut state, 2.0) - 1.0) as f32)
        .collect();
    let k: Vec<f32> = (0..tokens * inner)
        .map(|_| (lcg(&mut state, 2.0) - 1.0) as f32)
        .collect();
    let v: Vec<f32> = (0..tokens * inner)
        .map(|_| (lcg(&mut state, 2.0) - 1.0) as f32)
        .collect();
    (q, k, v)
}

/// flash 主机参考对照 f64 稠密参考（整块，T=8 是 Q_BLOCK/KV_BLOCK 的倍数）。
#[test]
fn flash_reference_matches_dense_full_block() {
    let (tokens, heads) = (8usize, 2usize);
    let head_dim = v100h3rt::ops::attention::HEAD_DIM;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let (q, k, v) = make_inputs(tokens, heads, 0xa020a020a020a021u64);
    let ref_ = dense_reference(&q, &k, &v, tokens, heads, scale);
    let got = flash_reference(&q, &k, &v, tokens, heads, scale);
    assert!(
        rel_l2(&got, &ref_) < 1e-4,
        "flash 主机参考 rel-L2 超差：{}",
        rel_l2(&got, &ref_)
    );
}

/// 尾块（T=33：Q 尾行 + KV 尾瓦片，非 32 倍数）。
#[test]
fn flash_reference_tail_block() {
    let (tokens, heads) = (33usize, 2usize);
    let head_dim = v100h3rt::ops::attention::HEAD_DIM;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let (q, k, v) = make_inputs(tokens, heads, 0xa020a020a020a033u64);
    let ref_ = dense_reference(&q, &k, &v, tokens, heads, scale);
    let got = flash_reference(&q, &k, &v, tokens, heads, scale);
    assert!(
        rel_l2(&got, &ref_) < 1e-4,
        "flash 尾块 rel-L2 超差：{}",
        rel_l2(&got, &ref_)
    );
}

/// 零 K/V（分数全 0、softmax 均匀）：每行应读到 V_last/T（容差含 f32 统计）。
#[test]
fn flash_reference_zero_kv_reads_global_mean() {
    let (tokens, heads) = (8usize, 2usize);
    let head_dim = v100h3rt::ops::attention::HEAD_DIM;
    let inner = heads * head_dim;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let zero = vec![0.0f32; tokens * inner];
    let mut state = 0x0badf00d5eedbeefu64;
    let mut v = vec![0.0f32; tokens * inner];
    for slot in (tokens - 1) * inner..tokens * inner {
        v[slot] = (lcg(&mut state, 3.0) - 1.5) as f32;
    }
    let got = flash_reference(&zero, &zero, &v, tokens, heads, scale);
    for d in 0..inner {
        let expected = v[(tokens - 1) * inner + d] as f64 / tokens as f64;
        assert!(
            ((got[d] as f64) - expected).abs() <= 1e-5,
            "零 K/V 时第一行应读全局均值 V_last/T（d={d}）：got {} 期望 {expected}",
            got[d]
        );
    }
    assert!(got[0] != 0.0, "第一行应为非零均值");
}

/// 分段=1 时与 flash 主机参考逐位相等（同一代码路径）。
#[test]
fn split_kv_single_segment_bitwise_equals_flash() {
    let (tokens, heads) = (33usize, 2usize);
    let head_dim = v100h3rt::ops::attention::HEAD_DIM;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let (q, k, v) = make_inputs(tokens, heads, 0xa030a030a030a001u64);
    let single = split_kv_reference(&q, &k, &v, tokens, heads, 1, scale);
    let flash = flash_reference(&q, &k, &v, tokens, heads, scale);
    assert_eq!(
        single, flash,
        "分段=1 必须与 flash 主机参考逐位相等（同一代码路径）"
    );
}

/// 4 分段 partial + merge 对照 f64 稠密参考（尾块 + 非均匀分段 9/8/8/8）。
#[test]
fn split_kv_four_segments_matches_dense() {
    let (tokens, heads) = (33usize, 2usize);
    let head_dim = v100h3rt::ops::attention::HEAD_DIM;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let (q, k, v) = make_inputs(tokens, heads, 0xa030a030a030a034u64);
    let ref_ = dense_reference(&q, &k, &v, tokens, heads, scale);
    let got = split_kv_reference(&q, &k, &v, tokens, heads, 4, scale);
    assert!(
        rel_l2(&got, &ref_) < 1e-4,
        "split_kv(4) 主机参考 rel-L2 超差：{}",
        rel_l2(&got, &ref_)
    );
}

/// 边界：segments > tokens 产生空段，merge 按 l=0 忽略，结果仍等于稠密。
#[test]
fn split_kv_segments_exceed_tokens() {
    let (tokens, heads) = (5usize, 2usize);
    let head_dim = v100h3rt::ops::attention::HEAD_DIM;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let (q, k, v) = make_inputs(tokens, heads, 0xa030a030a030a058u64);
    let segs = kv_segments(tokens, 8).unwrap();
    assert_eq!(segs.len(), 8, "段数应为 8");
    let covered: usize = segs.iter().map(|&(s, e)| e - s).sum();
    assert_eq!(covered, tokens, "段总长应等于 tokens");
    let ref_ = dense_reference(&q, &k, &v, tokens, heads, scale);
    let got = split_kv_reference(&q, &k, &v, tokens, heads, 8, scale);
    assert!(
        rel_l2(&got, &ref_) < 1e-4,
        "空段场景 rel-L2 超差：{}",
        rel_l2(&got, &ref_)
    );
}

/// 分段切分确定性：base = T/S、rem = T%S，前 rem 段各 base+1。
#[test]
fn kv_segments_deterministic() {
    assert_eq!(
        kv_segments(10, 4).unwrap(),
        vec![(0, 3), (3, 6), (6, 8), (8, 10)],
        "T=10/S=4：base=2、rem=2，前 2 段各 3 行"
    );
    assert_eq!(
        kv_segments(33, 4).unwrap(),
        vec![(0, 9), (9, 17), (17, 25), (25, 33)],
        "T=33/S=4：首段 9 行"
    );
    assert_eq!(kv_segments(1, 1).unwrap(), vec![(0, 1)], "单 token 单段");
    assert!(kv_segments(0, 1).is_err(), "tokens=0 应报错");
    assert!(kv_segments(5, 0).is_err(), "segments=0 应报错");
}

/// 工作区字节数：tokens·heads·segments·520；零维报错。
#[test]
fn split_kv_workspace_bytes_validation() {
    assert_eq!(SPLIT_KV_PARTIAL_BYTES, 520, "每段 130 f32 = 520 字节");
    assert_eq!(
        split_kv_workspace_bytes(33, 2, 4).unwrap(),
        33 * 2 * 4 * 520,
        "工作区字节数应为 tokens·heads·segments·520"
    );
    assert_eq!(
        split_kv_workspace_bytes(1, 1, 1).unwrap(),
        520,
        "最小工作区为 520 字节"
    );
    assert!(
        split_kv_workspace_bytes(0, 2, 4).is_err(),
        "tokens=0 应报错"
    );
    assert!(split_kv_workspace_bytes(2, 0, 4).is_err(), "heads=0 应报错");
    assert!(
        split_kv_workspace_bytes(2, 2, 0).is_err(),
        "segments=0 应报错"
    );
    assert_eq!(
        FLASH_KV_BLOCK, 32,
        "KV 块大小常量应为 32（与 flash.cu 同步）"
    );
}
