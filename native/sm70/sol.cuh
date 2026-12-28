// SM70 Sol-Attn，算法、来源和许可见 src/ops/sparse/sol.rs。
// 复用 prepare_qkv 已消费的投影缓冲。按 [head, block, 128] 存放，
// 每个路由行先写选中块数，后跟升序块号。
struct Sol {
  float *q, *k, *v, *mean, *var, *num, *mass, *peak;
  int *list;
  int blocks;
};

__global__ void sol_pool(Sol s, const half* q, const half* k, const half* v, int t) {
  int d = threadIdx.x, b = blockIdx.x, h = blockIdx.y;
  int i = (h * s.blocks + b) * 128 + d;
  int n = min(64, t - b * 64);
  float a = 0, x = 0, y = 0;
#pragma unroll 8
  for (int j = 0; j < n; ++j) {
    size_t z = (size_t(b * 64 + j) * gridDim.y + h) * 128 + d;
    a += __half2float(q[z]);
    x += __half2float(k[z]);
    y += __half2float(v[z]);
  }
  s.q[i] = a / n;
  s.k[i] = x / n;
  s.v[i] = y;
}

// 每个 warp 负责一维，各块等权（包括尾块）。
__global__ void sol_stats(Sol s) {
  int lane = threadIdx.x, d = blockIdx.x, h = blockIdx.y;
  float* k = s.k + h * s.blocks * 128 + d;
  float m = 0, v = 0;
  for (int b = lane; b < s.blocks; b += 32) m += k[b * 128];
  m = butterfly_reduce(m) / s.blocks;
  for (int b = lane; b < s.blocks; b += 32) {
    float x = k[b * 128] - m;
    k[b * 128] = x;
    v += x * x;
  }
  v = butterfly_reduce(v) / s.blocks;
  if (!lane) {
    s.mean[h * 128 + d] = m;
    s.var[h * 128 + d] = v;
  }
}

__global__ void sol_route(Sol s, int t, int sinks, float scale, float tau) {
  extern __shared__ float score[];
  int tid = threadIdx.x, lane = tid % 32, h = blockIdx.y, qb = blockIdx.x;
  int n = s.blocks, row = h * n + qb;
  int* list = s.list + size_t(row) * (n + 1);
  float c[4], spread = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int d = lane + 32 * i;
    c[i] = s.q[row * 128 + d];
    spread += c[i] * c[i] * s.var[h * 128 + d];
  }
  float threshold = tau * sqrtf(butterfly_reduce(spread) * scale * scale + 1e-6f);
  for (int b = tid / 32; b < n; b += 8) {
    float dot = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      dot += c[i] * s.k[(h * n + b) * 128 + lane + 32 * i];
    dot = butterfly_reduce(dot) * scale;
    bool keep = qb < sinks || b < sinks || abs(b - qb) <= 1 || dot > threshold;
    if (!lane) score[b] = keep ? -INFINITY : dot * 1.4426950408889634f;
  }
  __syncthreads();
  // 一个 warp 压紧块号，剩余块折叠为一组在线 softmax 初值。
  if (tid < 32) {
    int count = 0;
    float m = -INFINITY;
    for (int j = 0; j < n; j += 32) {
      int b = j + lane;
      float x = b < n ? score[b] : -INFINITY;
      bool keep = b < n && x == -INFINITY;
      unsigned mask = __ballot_sync(0xffffffff, keep);
      if (keep) list[1 + count + __popc(mask & ((1u << lane) - 1))] = b;
      count += __popc(mask);
      m = fmaxf(m, x);
    }
    for (int i = 16; i; i >>= 1)
      m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i));
    float total = 0;
    for (int b = lane; b < n; b += 32) {
      float w = score[b] == -INFINITY ? 0.f : dense_exp2(score[b] - m);
      score[b] = w;
      total += w * min(64, t - b * 64);
    }
    total = butterfly_reduce(total);
    if (!lane) {
      list[0] = count;
      s.peak[row] = m;
      s.mass[row] = total;
    }
  }
  __syncthreads();
  if (tid < 128) {
    float a = 0;
    for (int b = 0; b < n; ++b)
      if (score[b] != 0) a += score[b] * s.v[(h * n + b) * 128 + tid];
    s.num[row * 128 + tid] = a;
  }
}
