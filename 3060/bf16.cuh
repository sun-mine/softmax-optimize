namespace bf16 {
using Pair = __nv_bfloat162;

struct alignas(16) Pack {
  Pair pairs[4];
};

template <int Cols, int Threads>
__global__ void vectorized_bf16_kernel(
    const Pack* __restrict__ input, Pack* __restrict__ output, int64_t rows) {
  constexpr int packs_per_row = Cols / 8;
  constexpr int packs_per_thread = packs_per_row / Threads;
  constexpr int warps = Threads > kWarp ? Threads / kWarp : 1;
  __shared__ float max_scratch[warps];
  __shared__ float sum_scratch[warps];

  const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x / Threads) +
      threadIdx.x / Threads;
  if (row >= rows) return;
  const int lane = threadIdx.x % Threads;
  input += row * packs_per_row + lane;
  output += row * packs_per_row + lane;

  Pack values[packs_per_thread];
  Pair pair_max = __float2bfloat162_rn(-CUDART_INF_F);
#pragma unroll
  for (int i = 0; i < packs_per_thread; ++i) {
    values[i] = input[i * Threads];
#pragma unroll
    for (const auto pair : values[i].pairs) pair_max = __hmax2_nan(pair_max, pair);
  }
  const float2 maxima = __bfloat1622float2(pair_max);
  const float maximum = fp32::reduce<true, Threads>(
      fp32::nan_max(maxima.x, maxima.y), max_scratch);

  float2 exps[packs_per_thread][4];
  float sum_low = 0.0f, sum_high = 0.0f;
#pragma unroll
  for (int i = 0; i < packs_per_thread; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = __bfloat1622float2(values[i].pairs[j]);
      const auto e = make_float2(expf(v.x - maximum), expf(v.y - maximum));
      exps[i][j] = e;
      sum_low += e.x;
      sum_high += e.y;
    }
  }
  const float inverse_sum = __frcp_rn(fp32::reduce<false, Threads>(sum_low + sum_high, sum_scratch));
#pragma unroll
  for (int i = 0; i < packs_per_thread; ++i) {
    Pack result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto e = exps[i][j];
      result.pairs[j] = __floats2bfloat162_rn(e.x * inverse_sum, e.y * inverse_sum);
    }
    output[i * Threads] = result;
  }
}

template <int Cols, int Threads>
void launch(const __nv_bfloat16* input, __nv_bfloat16* output, int64_t rows,
            int block_size, cudaStream_t stream) {
  const int rows_per_block = block_size / Threads;
  vectorized_bf16_kernel<Cols, Threads><<<(rows + rows_per_block - 1) / rows_per_block,
      block_size, 0, stream>>>(reinterpret_cast<const Pack*>(input),
      reinterpret_cast<Pack*>(output), rows);
}
}  // namespace bf16
