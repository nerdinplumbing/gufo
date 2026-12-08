#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "src/models/qwen3_tts/hip/talker_ops.hpp"

namespace gufo::models::qwen3_tts::hip {
namespace {

// Preserve the descending shared-memory sum tree. Once only the first wave
// remains, register shuffles replace five workgroup barriers and LDS rounds.
__device__ __forceinline__ void FinishNormSum(float* sums) {
  const auto thread = threadIdx.x;
  for (unsigned int stride = blockDim.x / 2; stride >= 32; stride /= 2) {
    if (thread < stride)
      sums[thread] += sums[thread + stride];
    __syncthreads();
  }
  if (thread < 32) {
    float sum = sums[thread];
    for (int offset = 16; offset != 0; offset /= 2)
      sum += __shfl_down(sum, offset, 32);
    if (thread == 0)
      sums[0] = sum;
  }
  __syncthreads();
}

__device__ __forceinline__ float2 RotateBfloat16(float first, float second,
                                                 float angle) {
  const float cosine = static_cast<float>(hip_bfloat16(cosf(angle)));
  const float sine = static_cast<float>(hip_bfloat16(sinf(angle)));
  const float first_cos = static_cast<float>(hip_bfloat16(first * cosine));
  const float second_sin = static_cast<float>(hip_bfloat16(second * sine));
  const float second_cos = static_cast<float>(hip_bfloat16(second * cosine));
  const float first_sin = static_cast<float>(hip_bfloat16(first * sine));
  return make_float2(static_cast<float>(hip_bfloat16(first_cos - second_sin)),
                     static_cast<float>(hip_bfloat16(second_cos + first_sin)));
}

__global__ void Bfloat16CacheWriteKernel(
    const float* key, const float* value, float* key_cache, float* value_cache,
    std::size_t layer, std::size_t position, std::size_t capacity,
    std::size_t kv_heads, std::size_t head_dim) {
  const std::size_t row = blockIdx.x;
  const std::size_t head = blockIdx.y;
  for (std::size_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const auto source = (row * kv_heads + head) * head_dim + d;
    const auto destination =
        ((layer * kv_heads + head) * capacity + position + row) * head_dim + d;
    key_cache[destination] = key[source];
    value_cache[destination] = value[source];
  }
}

__global__ void Bfloat16CacheWriteIndirectPosKernel(
    const float* key, const float* value, float* key_cache, float* value_cache,
    std::size_t layer, const std::uint32_t* device_position,
    std::size_t capacity, std::size_t kv_heads, std::size_t head_dim) {
  const std::size_t head = blockIdx.y;
  const std::size_t position = *device_position;
  for (std::size_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const auto source = head * head_dim + d;
    const auto destination =
        ((layer * kv_heads + head) * capacity + position) * head_dim + d;
    key_cache[destination] = key[source];
    value_cache[destination] = value[source];
  }
}

template<unsigned int Threads>
__device__ __forceinline__ void Bfloat16AttentionBody(
    const float* query, const float* key_cache, const float* value_cache,
    hip_bfloat16* output, std::size_t layer, std::size_t position,
    std::size_t capacity, std::size_t heads, std::size_t kv_heads,
    std::size_t head_dim, float* scores) {
  const std::size_t head = blockIdx.x;
  const std::size_t row = blockIdx.y;
  const std::size_t tid = threadIdx.x;
  const std::size_t visible = position + row + 1;
  const std::size_t kv_head = head / (heads / kv_heads);
  const std::size_t cache_base =
      (layer * kv_heads + kv_head) * capacity * head_dim;
  const auto* q =
      reinterpret_cast<const float4*>(query + (row * heads + head) * head_dim);
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  constexpr unsigned int kWaves = Threads / 32U;
  const unsigned int lane = static_cast<unsigned int>(tid & 31U);
  const unsigned int wave = static_cast<unsigned int>(tid >> 5U);
  __shared__ float wave_reduce[kWaves];
  __shared__ float s_max;
  __shared__ float s_inv;
  __shared__ float4 wave_pv[kWaves][32];
  const auto dot_at = [&](std::size_t token, std::size_t begin,
                          std::size_t step) {
    const auto* key = reinterpret_cast<const float4*>(key_cache + cache_base +
                                                      token * head_dim);
    float dot = 0;
    for (std::size_t d = begin; d < head_dim / 4; d += step) {
      const float4 a = q[d], b = key[d];
      dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return dot;
  };
  if (visible >= 64) {
    for (std::size_t p = wave; p < visible; p += kWaves) {
      float dot = dot_at(p, lane, 32);
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        dot += __shfl_xor(dot, offset, 32);
      if (lane == 0U)
        scores[p] = static_cast<float>(
            hip_bfloat16(static_cast<float>(hip_bfloat16(dot)) * scale));
    }
  } else {
    for (std::size_t p = tid; p < visible; p += blockDim.x)
      scores[p] = static_cast<float>(hip_bfloat16(
          static_cast<float>(hip_bfloat16(dot_at(p, 0, 1))) * scale));
  }
  __syncthreads();
  float maximum = -std::numeric_limits<float>::infinity();
  for (std::size_t p = tid; p < visible; p += blockDim.x)
    maximum = fmaxf(maximum, scores[p]);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
  if (lane == 0U)
    wave_reduce[wave] = maximum;
  __syncthreads();
  if (wave == 0U) {
    float m = lane < kWaves ? wave_reduce[lane]
                            : -std::numeric_limits<float>::infinity();
#pragma unroll
    for (unsigned int offset = kWaves / 2; offset > 0; offset >>= 1)
      m = fmaxf(m, __shfl_xor(m, static_cast<int>(offset), 32));
    if (lane == 0U)
      s_max = m;
  }
  __syncthreads();
  maximum = s_max;
  float total = 0;
  for (std::size_t p = tid; p < visible; p += blockDim.x) {
    const float w = expf(scores[p] - maximum);
    scores[p] = w;
    total += w;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    total += __shfl_xor(total, offset, 32);
  if (lane == 0U)
    wave_reduce[wave] = total;
  __syncthreads();
  if (wave == 0U) {
    float s = lane < kWaves ? wave_reduce[lane] : 0.0F;
#pragma unroll
    for (unsigned int offset = kWaves / 2; offset > 0; offset >>= 1)
      s += __shfl_xor(s, static_cast<int>(offset), 32);
    if (lane == 0U)
      s_inv = 1.0F / s;
  }
  __syncthreads();
  const float inverse = s_inv;
  // PyTorch eager attention casts the FP32 softmax back to BF16 before P @ V.
  for (std::size_t p = tid; p < visible; p += blockDim.x)
    scores[p] = static_cast<float>(hip_bfloat16(scores[p] * inverse));
  __syncthreads();
  const std::size_t vec_dim = head_dim / 4;
  if (vec_dim <= 32) {
    if (lane < vec_dim) {
      const auto* v_base =
          reinterpret_cast<const float4*>(value_cache + cache_base);
      float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      for (std::size_t p = wave; p < visible; p += kWaves) {
        const float w = scores[p];
        const float4 v = v_base[p * vec_dim + lane];
        acc.x = fmaf(w, v.x, acc.x);
        acc.y = fmaf(w, v.y, acc.y);
        acc.z = fmaf(w, v.z, acc.z);
        acc.w = fmaf(w, v.w, acc.w);
      }
      wave_pv[wave][lane] = acc;
    }
    __syncthreads();
    if (wave == 0U && lane < vec_dim) {
      float4 sum = wave_pv[0][lane];
#pragma unroll
      for (unsigned int w = 1; w < kWaves; ++w) {
        const float4 part = wave_pv[w][lane];
        sum.x += part.x;
        sum.y += part.y;
        sum.z += part.z;
        sum.w += part.w;
      }
      hip_bfloat16* out =
          output + (row * heads + head) * head_dim + (lane * 4U);
      out[0] = hip_bfloat16(sum.x);
      out[1] = hip_bfloat16(sum.y);
      out[2] = hip_bfloat16(sum.z);
      out[3] = hip_bfloat16(sum.w);
    }
  } else {
    for (std::size_t d = tid; d < head_dim; d += blockDim.x) {
      float result = 0;
      for (std::size_t p = 0; p < visible; ++p)
        result += scores[p] * value_cache[cache_base + p * head_dim + d];
      output[(row * heads + head) * head_dim + d] = hip_bfloat16(result);
    }
  }
}

template<unsigned int Threads>
__launch_bounds__(Threads) __global__
    void Bfloat16AttentionKernel(const float* query, const float* key_cache,
                                 const float* value_cache, hip_bfloat16* output,
                                 std::size_t layer, std::size_t position,
                                 std::size_t capacity, std::size_t heads,
                                 std::size_t kv_heads, std::size_t head_dim) {
  extern __shared__ float scores[];
  Bfloat16AttentionBody<Threads>(query, key_cache, value_cache, output, layer,
                                 position, capacity, heads, kv_heads, head_dim,
                                 scores);
}

template<unsigned int Threads>
__launch_bounds__(Threads) __global__ void Bfloat16AttentionIndirectPosKernel(
    const float* query, const float* key_cache, const float* value_cache,
    hip_bfloat16* output, std::size_t layer,
    const std::uint32_t* device_position, std::size_t capacity,
    std::size_t heads, std::size_t kv_heads, std::size_t head_dim) {
  extern __shared__ float scores[];
  Bfloat16AttentionBody<Threads>(query, key_cache, value_cache, output, layer,
                                 static_cast<std::size_t>(*device_position),
                                 capacity, heads, kv_heads, head_dim, scores);
}

template<std::uint32_t ThreadsPerBlock>
__launch_bounds__(ThreadsPerBlock, 4) __global__
    void Bfloat16PerHeadRMSNormKernel(float* values, const float* weight,
                                      std::size_t batch_size,
                                      std::uint32_t num_heads,
                                      std::uint32_t head_dim, float epsilon) {
  const std::size_t batch = blockIdx.y;
  const std::uint32_t head = blockIdx.x;
  if (batch >= batch_size || head >= num_heads) {
    return;
  }

  const std::size_t thread = threadIdx.x;
  const std::size_t head_stride =
      static_cast<std::size_t>(num_heads) * head_dim;
  float* head_values = values + (batch * head_stride) +
                       (static_cast<std::size_t>(head) * head_dim);

  float sum_squared = 0.0F;
  for (std::size_t index = thread; index < head_dim; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(head_values[index]));
    sum_squared += value * value;
  }

  __shared__ float shared_sum[ThreadsPerBlock];
  shared_sum[thread] = sum_squared;
  __syncthreads();

  FinishNormSum(shared_sum);

  const float mean_squared = shared_sum[0] / static_cast<float>(head_dim);
  const float inverse_rms = rsqrtf(mean_squared + epsilon);
  for (std::size_t index = thread; index < head_dim; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(head_values[index]));
    const float scale = weight != nullptr ? weight[index] : 1.0F;
    const float normalized =
        static_cast<float>(hip_bfloat16(value * inverse_rms));
    head_values[index] = static_cast<float>(hip_bfloat16(normalized * scale));
  }
}

__launch_bounds__(256, 4) __global__ void Bfloat16RoPEAndRoundVKernel(
    float* query, float* key, float* value, std::size_t batch_size,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, std::uint32_t start_position, float rope_theta) {
  const std::size_t batch = blockIdx.y;
  if (batch >= batch_size) {
    return;
  }

  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  const std::size_t half_rotary = head_dim / 2;
  const std::uint32_t position =
      start_position + static_cast<std::uint32_t>(batch);
  if (index < static_cast<std::size_t>(num_heads) * half_rotary) {
    const std::size_t head = index / half_rotary;
    const std::size_t dimension = index % half_rotary;
    const float frequency =
        1.0F / powf(rope_theta, static_cast<float>(2 * dimension) /
                                    static_cast<float>(head_dim));
    const float angle = static_cast<float>(position) * frequency;
    const std::size_t stride = static_cast<std::size_t>(num_heads) * head_dim;
    float* head_values = query + (batch * stride) + (head * head_dim);
    const float first = head_values[dimension];
    const float second = head_values[dimension + half_rotary];
    const float2 rotated = RotateBfloat16(first, second, angle);
    head_values[dimension] = rotated.x;
    head_values[dimension + half_rotary] = rotated.y;
  }

  if (index < static_cast<std::size_t>(num_key_value_heads) * half_rotary) {
    const std::size_t head = index / half_rotary;
    const std::size_t dimension = index % half_rotary;
    const float frequency =
        1.0F / powf(rope_theta, static_cast<float>(2 * dimension) /
                                    static_cast<float>(head_dim));
    const float angle = static_cast<float>(position) * frequency;
    const std::size_t stride =
        static_cast<std::size_t>(num_key_value_heads) * head_dim;
    float* head_values = key + (batch * stride) + (head * head_dim);
    const float first = head_values[dimension];
    const float second = head_values[dimension + half_rotary];
    const float2 rotated = RotateBfloat16(first, second, angle);
    head_values[dimension] = rotated.x;
    head_values[dimension + half_rotary] = rotated.y;
  }

  const std::size_t value_elements =
      static_cast<std::size_t>(num_key_value_heads) * head_dim;
  if (index < value_elements) {
    float* batch_values = value + (batch * value_elements);
    batch_values[index] = static_cast<float>(hip_bfloat16(batch_values[index]));
  }
}

/// Normalizes one attention head and rotates it without a round trip through
/// memory between the two steps. Reproduces the standalone per-head RMSNorm and
/// RoPE kernels exactly, including every intermediate BF16 rounding.
__device__ void NormalizeAndRotateHead(float* head_values, const float* weight,
                                       std::uint32_t head_dim, float epsilon,
                                       std::uint32_t position, float rope_theta,
                                       float* shared_sum, float* normalized) {
  const std::uint32_t thread = threadIdx.x;
  float sum_squared = 0.0F;
  for (std::uint32_t index = thread; index < head_dim; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(head_values[index]));
    sum_squared += value * value;
  }
  shared_sum[thread] = sum_squared;
  __syncthreads();
  FinishNormSum(shared_sum);
  const float mean_squared = shared_sum[0] / static_cast<float>(head_dim);
  const float inverse_rms = rsqrtf(mean_squared + epsilon);
  for (std::uint32_t index = thread; index < head_dim; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(head_values[index]));
    const float scale = weight != nullptr ? weight[index] : 1.0F;
    const float unit = static_cast<float>(hip_bfloat16(value * inverse_rms));
    normalized[index] = static_cast<float>(hip_bfloat16(unit * scale));
  }
  __syncthreads();

  const std::uint32_t half_rotary = head_dim / 2;
  for (std::uint32_t dimension = thread; dimension < half_rotary;
       dimension += blockDim.x) {
    const float frequency =
        1.0F / powf(rope_theta, static_cast<float>(2 * dimension) /
                                    static_cast<float>(head_dim));
    const float angle = static_cast<float>(position) * frequency;
    const float first = normalized[dimension];
    const float second = normalized[dimension + half_rotary];
    const float2 rotated = RotateBfloat16(first, second, angle);
    head_values[dimension] = rotated.x;
    head_values[dimension + half_rotary] = rotated.y;
  }
  __syncthreads();
}

template<std::uint32_t ThreadsPerBlock>
__device__ __forceinline__ void Bfloat16QkNormRoPEBody(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::size_t batch, std::uint32_t head,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, std::uint32_t position, float rope_theta,
    float epsilon, float* key_cache, float* value_cache,
    std::uint32_t layer_index, std::uint32_t max_context, float* shared_sum,
    float* normalized) {
  // Both branches are uniform across the workgroup, so the barriers inside the
  // helper stay collective.
  if (head < num_heads) {
    const std::size_t stride = static_cast<std::size_t>(num_heads) * head_dim;
    NormalizeAndRotateHead(
        query + (batch * stride) + (static_cast<std::size_t>(head) * head_dim),
        query_weight, head_dim, epsilon, position, rope_theta, shared_sum,
        normalized);
  }
  if (head < num_key_value_heads) {
    const std::size_t stride =
        static_cast<std::size_t>(num_key_value_heads) * head_dim;
    const std::size_t offset =
        (batch * stride) + (static_cast<std::size_t>(head) * head_dim);
    NormalizeAndRotateHead(key + offset, key_weight, head_dim, epsilon,
                           position, rope_theta, shared_sum, normalized);
    const std::size_t cache_offset =
        ((((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
           head) *
              max_context +
          position) *
         head_dim);
    for (std::uint32_t index = threadIdx.x; index < head_dim;
         index += blockDim.x) {
      const float rounded =
          static_cast<float>(hip_bfloat16(value[offset + index]));
      value[offset + index] = rounded;
      if (key_cache != nullptr) {
        key_cache[cache_offset + index] = key[offset + index];
        value_cache[cache_offset + index] = rounded;
      }
    }
  }
}

template<std::uint32_t ThreadsPerBlock>
__launch_bounds__(ThreadsPerBlock) __global__ void Bfloat16QkNormRoPEKernel(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::size_t batch_size, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    std::uint32_t start_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context) {
  const std::size_t batch = blockIdx.y;
  const std::uint32_t head = blockIdx.x;
  if (batch >= batch_size) {
    return;
  }
  __shared__ float shared_sum[ThreadsPerBlock];
  __shared__ float normalized[ThreadsPerBlock];
  const std::uint32_t position =
      start_position + static_cast<std::uint32_t>(batch);
  Bfloat16QkNormRoPEBody<ThreadsPerBlock>(
      query, key, value, query_weight, key_weight, batch, head, num_heads,
      num_key_value_heads, head_dim, position, rope_theta, epsilon, key_cache,
      value_cache, layer_index, max_context, shared_sum, normalized);
}

template<std::uint32_t ThreadsPerBlock>
__launch_bounds__(ThreadsPerBlock) __global__
    void Bfloat16QkNormRoPEIndirectPosKernel(
        float* query, float* key, float* value, const float* query_weight,
        const float* key_weight, std::uint32_t num_heads,
        std::uint32_t num_key_value_heads, std::uint32_t head_dim,
        const std::uint32_t* device_position, float rope_theta, float epsilon,
        float* key_cache, float* value_cache, std::uint32_t layer_index,
        std::uint32_t max_context) {
  const std::uint32_t head = blockIdx.x;
  __shared__ float shared_sum[ThreadsPerBlock];
  __shared__ float normalized[ThreadsPerBlock];
  const std::uint32_t position = *device_position;
  Bfloat16QkNormRoPEBody<ThreadsPerBlock>(
      query, key, value, query_weight, key_weight, 0, head, num_heads,
      num_key_value_heads, head_dim, position, rope_theta, epsilon, key_cache,
      value_cache, layer_index, max_context, shared_sum, normalized);
}

/// Fuses residual addition and RMSNorm while retaining the upstream BF16
/// boundaries at the addition, normalized value and weighted output.
__launch_bounds__(256) __global__ void Bfloat16ResidualAddRMSNormKernel(
    float* __restrict__ hidden, const float* __restrict__ update,
    const float* __restrict__ weight, hip_bfloat16* __restrict__ output,
    std::size_t batch_size, std::size_t dimension, float epsilon) {
  const std::size_t batch = blockIdx.x;
  if (batch >= batch_size) {
    return;
  }
  const std::size_t thread = threadIdx.x;
  float* row = hidden + (batch * dimension);
  const float* update_row =
      update == nullptr ? nullptr : update + (batch * dimension);
  hip_bfloat16* output_row = output + (batch * dimension);

  const bool can_vec4 =
      dimension <= 2048U && (dimension & 3U) == 0U &&
      (reinterpret_cast<std::uintptr_t>(row) & 15U) == 0U &&
      (update_row == nullptr ||
       (reinterpret_cast<std::uintptr_t>(update_row) & 15U) == 0U) &&
      (weight == nullptr ||
       (reinterpret_cast<std::uintptr_t>(weight) & 15U) == 0U) &&
      (reinterpret_cast<std::uintptr_t>(output_row) & 7U) == 0U;

  if (can_vec4) {
    const std::size_t vec_dim = dimension >> 2U;
    auto* row4 = reinterpret_cast<float4*>(row);
    const auto* upd4 = reinterpret_cast<const float4*>(update_row);
    const auto* w4 = reinterpret_cast<const float4*>(weight);
    auto* out2 = reinterpret_cast<uint2*>(output_row);

    float4 cached[2];
    std::uint32_t cached_count = 0U;
    float sum_squared = 0.0F;
    auto round_bf = [](float v) { return static_cast<float>(hip_bfloat16(v)); };
    auto add_bf = [&](float a, float b) {
      return round_bf(round_bf(a) + round_bf(b));
    };
    for (std::size_t vi = thread; vi < vec_dim; vi += 256U) {
      const float4 lv = row4[vi];
      float4 sv;
      if (upd4 == nullptr) {
        sv = make_float4(round_bf(lv.x), round_bf(lv.y), round_bf(lv.z),
                         round_bf(lv.w));
      } else {
        const float4 uv = upd4[vi];
        sv = make_float4(add_bf(lv.x, uv.x), add_bf(lv.y, uv.y),
                         add_bf(lv.z, uv.z), add_bf(lv.w, uv.w));
      }
      row4[vi] = sv;
      cached[cached_count++] = sv;
      sum_squared = fmaf(sv.x, sv.x, sum_squared);
      sum_squared = fmaf(sv.y, sv.y, sum_squared);
      sum_squared = fmaf(sv.z, sv.z, sum_squared);
      sum_squared = fmaf(sv.w, sv.w, sum_squared);
    }

    const unsigned int lane = static_cast<unsigned int>(thread & 31U);
    const unsigned int wave = static_cast<unsigned int>(thread >> 5U);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum_squared += __shfl_down(sum_squared, offset, 32);
    }
    __shared__ float wave_sums[8];
    if (lane == 0U) {
      wave_sums[wave] = sum_squared;
    }
    __syncthreads();
    if (wave == 0U) {
      float total = lane < 8U ? wave_sums[lane] : 0.0F;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        total += __shfl_down(total, offset, 32);
      }
      if (lane == 0U) {
        wave_sums[0] = rsqrtf((total / static_cast<float>(dimension)) + epsilon);
      }
    }
    __syncthreads();
    const float inverse_rms = wave_sums[0];

    auto pack_bf16x2 = [](hip_bfloat16 lo, hip_bfloat16 hi) -> std::uint32_t {
      return static_cast<std::uint32_t>(lo.data) |
             (static_cast<std::uint32_t>(hi.data) << 16U);
    };
    for (std::uint32_t j = 0; j < cached_count; ++j) {
      const std::size_t vi = thread + (static_cast<std::size_t>(j) * 256U);
      const float4 sv = cached[j];
      const float4 sc = w4 != nullptr ? w4[vi] : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
      const hip_bfloat16 o0(round_bf(sv.x * inverse_rms) * sc.x);
      const hip_bfloat16 o1(round_bf(sv.y * inverse_rms) * sc.y);
      const hip_bfloat16 o2(round_bf(sv.z * inverse_rms) * sc.z);
      const hip_bfloat16 o3(round_bf(sv.w * inverse_rms) * sc.w);
      out2[vi] = make_uint2(pack_bf16x2(o0, o1), pack_bf16x2(o2, o3));
    }
    return;
  }

  float sum_squared = 0.0F;
  for (std::size_t index = thread; index < dimension; index += blockDim.x) {
    const float left = static_cast<float>(hip_bfloat16(row[index]));
    const float sum =
        update_row == nullptr
            ? left
            : static_cast<float>(hip_bfloat16(
                  left + static_cast<float>(hip_bfloat16(update_row[index]))));
    row[index] = sum;
    sum_squared += sum * sum;
  }

  __shared__ float shared_sum[256];
  shared_sum[thread] = sum_squared;
  __syncthreads();
  FinishNormSum(shared_sum);
  const float mean_squared = shared_sum[0] / static_cast<float>(dimension);
  const float inverse_rms = rsqrtf(mean_squared + epsilon);
  for (std::size_t index = thread; index < dimension; index += blockDim.x) {
    const float scale = weight != nullptr ? weight[index] : 1.0F;
    const float unit =
        static_cast<float>(hip_bfloat16(row[index] * inverse_rms));
    output_row[index] = hip_bfloat16(unit * scale);
  }
}

__global__ void RoundBfloat16InPlaceKernel(float* values, std::size_t count) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    values[index] = static_cast<float>(hip_bfloat16(values[index]));
  }
}

__global__ void Bfloat16ToFloatKernel(const hip_bfloat16* input, float* output,
                                      std::size_t count) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    output[index] = static_cast<float>(input[index]);
  }
}

__global__ void Bfloat16SwiGluKernel(const float* gate, const float* up,
                                     float* output,
                                     hip_bfloat16* output_bfloat16,
                                     std::size_t count) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    const float gate_bfloat16 = static_cast<float>(hip_bfloat16(gate[index]));
    const float up_bfloat16 = static_cast<float>(hip_bfloat16(up[index]));
    const float activated = static_cast<float>(
        hip_bfloat16(gate_bfloat16 / (1.0F + expf(-gate_bfloat16))));
    const hip_bfloat16 result(activated * up_bfloat16);
    if (output != nullptr) {
      output[index] = static_cast<float>(result);
    }
    if (output_bfloat16 != nullptr) {
      output_bfloat16[index] = result;
    }
  }
}

__global__ void Bfloat16BiasSiluKernel(const float* input,
                                       const hip_bfloat16* bias, float* output,
                                       hip_bfloat16* output_bfloat16,
                                       std::size_t count, std::size_t columns) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    const float biased = static_cast<float>(
        hip_bfloat16(input[index] + static_cast<float>(bias[index % columns])));
    const hip_bfloat16 result(biased / (1.0F + expf(-biased)));
    if (output != nullptr) {
      output[index] = static_cast<float>(result);
    }
    if (output_bfloat16 != nullptr) {
      output_bfloat16[index] = result;
    }
  }
}

__global__ void Bfloat16BiasKernel(const float* input, const hip_bfloat16* bias,
                                   float* output, std::size_t count,
                                   std::size_t columns) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    output[index] = static_cast<float>(
        hip_bfloat16(input[index] + static_cast<float>(bias[index % columns])));
  }
}

__global__ void BatchedCodecEmbeddingSumKernel(
    const hip_bfloat16* const* embedding_tables, const std::uint32_t* codes,
    const float* text_embedding, float* output, std::size_t elements,
    std::size_t groups, std::size_t hidden_size) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const std::size_t frame = index / hidden_size;
  const std::size_t dimension = index % hidden_size;
  float sum = 0.0F;
  for (std::size_t group = 0; group < groups; ++group) {
    const std::uint32_t code = codes[(frame * groups) + group];
    sum += static_cast<float>(
        embedding_tables[group][(static_cast<std::size_t>(code) * hidden_size) +
                                dimension]);
  }
  if (text_embedding != nullptr) {
    // Upstream sums BF16 codec embeddings before a separate BF16 text add.
    sum = static_cast<float>(hip_bfloat16(sum));
    sum += text_embedding[dimension];
  }
  output[index] = static_cast<float>(hip_bfloat16(sum));
}

__device__ __forceinline__ float LowBfloat16(std::uint32_t word) {
  return __uint_as_float(word << 16U);
}

__device__ __forceinline__ float HighBfloat16(std::uint32_t word) {
  return __uint_as_float(word & 0xFFFF0000U);
}

/// Dot product of the BF16 lanes packed into one vectorized load.
__device__ __forceinline__ float PackedDot(uint4 left, uint4 right) {
  return (LowBfloat16(left.x) * LowBfloat16(right.x)) +
         (HighBfloat16(left.x) * HighBfloat16(right.x)) +
         (LowBfloat16(left.y) * LowBfloat16(right.y)) +
         (HighBfloat16(left.y) * HighBfloat16(right.y)) +
         (LowBfloat16(left.z) * LowBfloat16(right.z)) +
         (HighBfloat16(left.z) * HighBfloat16(right.z)) +
         (LowBfloat16(left.w) * LowBfloat16(right.w)) +
         (HighBfloat16(left.w) * HighBfloat16(right.w));
}

__device__ __forceinline__ float PackedDot(uint2 left, uint2 right) {
  return (LowBfloat16(left.x) * LowBfloat16(right.x)) +
         (HighBfloat16(left.x) * HighBfloat16(right.x)) +
         (LowBfloat16(left.y) * LowBfloat16(right.y)) +
         (HighBfloat16(left.y) * HighBfloat16(right.y));
}

constexpr unsigned int kGemvWavefront = 32;
constexpr unsigned int kGemvWaves = 8;
constexpr std::size_t kGemvMaxBatch = 4;

/// Reduces one output row per workgroup. Eight wavefronts each walk the row
/// with their own coalesced stream, which is what lets a single-token
/// projection saturate DRAM. The reduction order is fixed by wavefront index,
/// so the result is reproducible.
///
/// `kVectors` input columns share one pass over the weight row, so the few
/// two-token predictor steps cost the same memory traffic as a single token.
template<typename Packed, unsigned int kVectors>
__launch_bounds__(kGemvWaves* kGemvWavefront) __global__
    void Bfloat16GemvKernel(const Packed* __restrict__ weights,
                            const Packed* __restrict__ inputs,
                            float* __restrict__ output,
                            std::uint32_t packed_columns, std::uint32_t rows) {
  __shared__ float wave_sums[kVectors][kGemvWaves];
  const unsigned int lane = threadIdx.x & (kGemvWavefront - 1U);
  const unsigned int wave = threadIdx.x >> 5U;
  const Packed* row =
      weights + (static_cast<std::size_t>(blockIdx.x) * packed_columns);

  float sums[kVectors];
#pragma unroll
  for (unsigned int vector = 0; vector < kVectors; ++vector) {
    sums[vector] = 0.0F;
  }
  for (std::uint32_t index = (wave * kGemvWavefront) + lane;
       index < packed_columns; index += kGemvWaves * kGemvWavefront) {
    const Packed weight = row[index];
#pragma unroll
    for (unsigned int vector = 0; vector < kVectors; ++vector) {
      sums[vector] +=
          PackedDot(weight, inputs[(vector * packed_columns) + index]);
    }
  }
#pragma unroll
  for (unsigned int vector = 0; vector < kVectors; ++vector) {
    float sum = sums[vector];
#pragma unroll
    for (int offset = kGemvWavefront / 2; offset > 0; offset >>= 1) {
      sum += __shfl_down(sum, offset, kGemvWavefront);
    }
    if (lane == 0) {
      wave_sums[vector][wave] = sum;
    }
  }
  __syncthreads();
  if (threadIdx.x < kVectors) {
    float total = 0.0F;
#pragma unroll
    for (unsigned int index = 0; index < kGemvWaves; ++index) {
      total += wave_sums[threadIdx.x][index];
    }
    output[(threadIdx.x * rows) + blockIdx.x] = total;
  }
}

/// Weight matrices and destinations of a grouped GEMV, passed by value so the
/// kernel resolves its group from registers instead of a second memory load.
template<typename Packed, unsigned int kGroups>
struct GemvGroupedArgs {
  const Packed* weights[kGroups];
  float* outputs[kGroups];
  // Exclusive prefix sums of the per-group row counts, so `row_end[kGroups -
  // 1]` is the grid width.
  std::uint32_t row_end[kGroups];
  std::uint32_t rows[kGroups];
};

/// Grouped form of `Bfloat16GemvKernel`. The per-row reduction is character for
/// character the same, which is what keeps the fused launch bit-identical to
/// the separate ones; only the row-to-matrix mapping is new.
template<typename Packed, unsigned int kGroups, unsigned int kVectors>
__launch_bounds__(kGemvWaves* kGemvWavefront) __global__
    void Bfloat16GemvGroupedKernel(GemvGroupedArgs<Packed, kGroups> args,
                                   const Packed* __restrict__ inputs,
                                   std::uint32_t packed_columns) {
  unsigned int group = 0;
#pragma unroll
  for (unsigned int boundary = 1; boundary < kGroups; ++boundary) {
    group += blockIdx.x >= args.row_end[boundary - 1] ? 1U : 0U;
  }
  const std::uint32_t row =
      blockIdx.x - (group == 0U ? 0U : args.row_end[group - 1]);

  __shared__ float wave_sums[kVectors][kGemvWaves];
  const unsigned int lane = threadIdx.x & (kGemvWavefront - 1U);
  const unsigned int wave = threadIdx.x >> 5U;
  const Packed* weight_row =
      args.weights[group] + (static_cast<std::size_t>(row) * packed_columns);

  float sums[kVectors];
#pragma unroll
  for (unsigned int vector = 0; vector < kVectors; ++vector) {
    sums[vector] = 0.0F;
  }
  for (std::uint32_t index = (wave * kGemvWavefront) + lane;
       index < packed_columns; index += kGemvWaves * kGemvWavefront) {
    const Packed weight = weight_row[index];
#pragma unroll
    for (unsigned int vector = 0; vector < kVectors; ++vector) {
      sums[vector] +=
          PackedDot(weight, inputs[(vector * packed_columns) + index]);
    }
  }
#pragma unroll
  for (unsigned int vector = 0; vector < kVectors; ++vector) {
    float sum = sums[vector];
#pragma unroll
    for (int offset = kGemvWavefront / 2; offset > 0; offset >>= 1) {
      sum += __shfl_down(sum, offset, kGemvWavefront);
    }
    if (lane == 0) {
      wave_sums[vector][wave] = sum;
    }
  }
  __syncthreads();
  if (threadIdx.x < kVectors) {
    float total = 0.0F;
#pragma unroll
    for (unsigned int index = 0; index < kGemvWaves; ++index) {
      total += wave_sums[threadIdx.x][index];
    }
    args.outputs[group][(threadIdx.x * args.rows[group]) + row] = total;
  }
}

__global__ void Bfloat16BiasToBfloat16Kernel(const float* input,
                                             const hip_bfloat16* bias,
                                             hip_bfloat16* output,
                                             std::size_t count,
                                             std::size_t columns) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    output[index] =
        hip_bfloat16(input[index] + static_cast<float>(bias[index % columns]));
  }
}

template<typename Packed>
__launch_bounds__(kGemvWaves* kGemvWavefront) __global__
    void PrecomputeProjectedEmbeddingsKernel(
        const Packed* __restrict__ weights,
        const hip_bfloat16* __restrict__ bias, const Packed* __restrict__ table,
        hip_bfloat16* __restrict__ output, std::uint32_t vocab_size,
        std::uint32_t rows, std::uint32_t packed_columns) {
  constexpr std::uint32_t kVocabTile = 32;
  constexpr std::uint32_t kBatch = 4;
  __shared__ float wave_sums[kBatch][kGemvWaves];
  const unsigned int lane = threadIdx.x & (kGemvWavefront - 1U);
  const unsigned int wave = threadIdx.x >> 5U;
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t vocab_base = blockIdx.y * kVocabTile;
  const std::uint32_t vocab_end = min(vocab_base + kVocabTile, vocab_size);
  const Packed* weight_row =
      weights + (static_cast<std::size_t>(row) * packed_columns);
  const float bias_val = static_cast<float>(bias[row]);
  const std::uint32_t tid = (wave * kGemvWavefront) + lane;

  // When the entire weight row fits in one packed element per thread
  // (e.g. 2048 BF16 columns = 256 uint4s), keep it resident in registers
  // across all 32 vocabulary rows.
  const bool single_pass = packed_columns <= (kGemvWaves * kGemvWavefront);
  Packed cached_weight{};
  if (single_pass && tid < packed_columns) {
    cached_weight = weight_row[tid];
  }

  for (std::uint32_t v0 = vocab_base; v0 < vocab_end; v0 += kBatch) {
    const std::uint32_t count = min(kBatch, vocab_end - v0);
    float sums[kBatch] = {0.0F, 0.0F, 0.0F, 0.0F};
    if (single_pass) {
      if (tid < packed_columns) {
#pragma unroll
        for (std::uint32_t b = 0; b < kBatch; ++b) {
          if (b < count) {
            sums[b] = PackedDot(
                cached_weight,
                table[(static_cast<std::size_t>(v0 + b) * packed_columns) +
                      tid]);
          }
        }
      }
    } else {
      for (std::uint32_t index = tid; index < packed_columns;
           index += kGemvWaves * kGemvWavefront) {
        const Packed weight = weight_row[index];
#pragma unroll
        for (std::uint32_t b = 0; b < kBatch; ++b) {
          if (b < count) {
            sums[b] += PackedDot(
                weight,
                table[(static_cast<std::size_t>(v0 + b) * packed_columns) +
                      index]);
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      float sum = sums[b];
#pragma unroll
      for (int offset = kGemvWavefront / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down(sum, offset, kGemvWavefront);
      }
      if (lane == 0) {
        wave_sums[b][wave] = sum;
      }
    }
    __syncthreads();
    if (threadIdx.x < count) {
      float total = 0.0F;
#pragma unroll
      for (unsigned int w = 0; w < kGemvWaves; ++w) {
        total += wave_sums[threadIdx.x][w];
      }
      output[(static_cast<std::size_t>(v0 + threadIdx.x) * rows) + row] =
          hip_bfloat16(total + bias_val);
    }
    __syncthreads();
  }
}

__launch_bounds__(256) __global__ void ProjectedPredictorLookupIndirectKernel(
    const hip_bfloat16* __restrict__ table,
    const std::uint32_t* __restrict__ device_code, std::uint32_t vocab_size,
    float* __restrict__ output, std::size_t hidden_size) {
  const std::uint32_t raw_code = *device_code;
  const std::uint32_t code = raw_code < vocab_size ? raw_code : 0U;
  const hip_bfloat16* row =
      table + (static_cast<std::size_t>(code) * hidden_size);
  for (std::size_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    output[d] = static_cast<float>(row[d]);
  }
}

constexpr std::uint32_t kSampleThreads = 256;
constexpr std::uint32_t kMaxSampleVocab = 2048;

__device__ __forceinline__ float LoadLogit(const float* logits,
                                           std::uint32_t index,
                                           bool round_bfloat16) {
  const float raw = logits[index];
  return round_bfloat16 ? static_cast<float>(hip_bfloat16(raw)) : raw;
}

__device__ __forceinline__ std::uint32_t FloatToOrderedUint(float value) {
  if (value == 0.0F) {
    value = 0.0F;
  }
  const std::uint32_t bits = __float_as_uint(value);
  return (bits & 0x80000000U) != 0U ? ~bits : (bits ^ 0x80000000U);
}

__device__ __forceinline__ float OrderedUintToFloat(std::uint32_t key) {
  const std::uint32_t bits =
      (key & 0x80000000U) != 0U ? (key ^ 0x80000000U) : ~key;
  return __uint_as_float(bits);
}

__device__ __forceinline__ bool CandidateHigher(std::uint32_t ka,
                                                std::uint32_t ta,
                                                std::uint32_t kb,
                                                std::uint32_t tb) {
  if (ta == 0xFFFFFFFFU) {
    return false;
  }
  if (tb == 0xFFFFFFFFU) {
    return true;
  }
  return ka == kb ? ta < tb : ka > kb;
}

__launch_bounds__(kSampleThreads) __global__ void SamplePredictorTokenKernel(
    const float* __restrict__ logits, std::uint32_t vocab_size,
    bool round_bfloat16, const PredictorSampleParams* __restrict__ params,
    const double* __restrict__ uniform, std::uint32_t* __restrict__ out_code,
    std::uint32_t* __restrict__ nonfinite_flag) {
  constexpr std::uint32_t kItemsPerThread = kMaxSampleVocab / kSampleThreads;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  __shared__ std::uint32_t s_nonfinite;
  __shared__ float s_wave_score[8];
  __shared__ std::uint32_t s_wave_idx[8];
  __shared__ std::uint32_t s_wave_totals[8];
  __shared__ std::uint32_t s_cand_key[kMaxSampleVocab];
  __shared__ std::uint32_t s_cand_tok[kMaxSampleVocab];
  __shared__ union {
    std::uint32_t hist[256];
    double weights[kMaxSampleVocab];
  } s_shared;
  __shared__ std::uint32_t s_remaining;
  __shared__ std::uint32_t s_chosen_bucket;
  __shared__ std::uint32_t s_count;

  if (tid == 0) {
    s_nonfinite = 0U;
  }
  __syncthreads();

  const bool do_sample = params->sample != 0U;
  std::uint32_t reg_key[kItemsPerThread];
  std::uint32_t reg_count = 0U;
  float best_score = -std::numeric_limits<float>::infinity();
  std::uint32_t best_idx = 0xFFFFFFFFU;
  bool any_nonfinite = false;
  for (std::uint32_t i = tid; i < vocab_size; i += kSampleThreads) {
    const float val = LoadLogit(logits, i, round_bfloat16);
    if (!isfinite(val)) {
      any_nonfinite = true;
    } else {
      if (do_sample) {
        reg_key[reg_count++] = FloatToOrderedUint(val);
      } else if (val > best_score || (val == best_score && i < best_idx)) {
        best_score = val;
        best_idx = i;
      }
    }
  }
  if (any_nonfinite) {
    atomicOr(&s_nonfinite, 1U);
  }
  __syncthreads();

  if (s_nonfinite != 0U) {
    if (tid == 0) {
      *nonfinite_flag = 1U;
      *out_code = 0U;
    }
    return;
  }

  if (!do_sample) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other_score = __shfl_down(best_score, offset, 32);
      const std::uint32_t other_idx = __shfl_down(best_idx, offset, 32);
      if (other_score > best_score ||
          (other_score == best_score && other_idx < best_idx)) {
        best_score = other_score;
        best_idx = other_idx;
      }
    }
    if (lane == 0U) {
      s_wave_score[wave] = best_score;
      s_wave_idx[wave] = best_idx;
    }
    __syncthreads();
    if (tid == 0U) {
      float winner_score = s_wave_score[0];
      std::uint32_t winner_idx = s_wave_idx[0];
#pragma unroll
      for (std::uint32_t w = 1; w < 8U; ++w) {
        if (s_wave_score[w] > winner_score ||
            (s_wave_score[w] == winner_score && s_wave_idx[w] < winner_idx)) {
          winner_score = s_wave_score[w];
          winner_idx = s_wave_idx[w];
        }
      }
      *out_code = winner_idx;
    }
    return;
  }

  // Exact radix selection on ordered IEEE-754 float keys to find the exact
  // top-k threshold (retaining all ties at the boundary). BF16 logits have
  // deterministic low 16 bits determined by sign, so 2 passes suffice.
  const std::uint32_t k = params->top_k;
  std::uint32_t cutoff_key = 0U;
  if (k != 0U && k < vocab_size) {
    std::uint32_t prefix = 0U;
    std::uint32_t rem = k;
    const int min_shift = round_bfloat16 ? 16 : 0;
    for (int shift = 24; shift >= min_shift; shift -= 8) {
      s_shared.hist[tid] = 0U;
      __syncthreads();
      const std::uint32_t mask = (shift == 24) ? 0U : (~0U << (shift + 8));
      for (std::uint32_t j = 0; j < reg_count; ++j) {
        const std::uint32_t key = reg_key[j];
        if ((key & mask) == prefix) {
          atomicAdd(&s_shared.hist[(key >> shift) & 0xFFU], 1U);
        }
      }
      __syncthreads();
      // Parallel descending prefix sum over the 256 histogram buckets.
      const std::uint32_t bucket = 255U - tid;
      const std::uint32_t val = s_shared.hist[bucket];
      std::uint32_t scan = val;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t prev = __shfl_up(scan, offset, 32);
        if (lane >= static_cast<std::uint32_t>(offset)) {
          scan += prev;
        }
      }
      if (lane == 31U) {
        s_wave_totals[wave] = scan;
      }
      __syncthreads();
      if (wave == 0U && lane < 8U) {
        std::uint32_t wval = s_wave_totals[lane];
#pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
          const std::uint32_t prev = __shfl_up(wval, offset, 32);
          if (lane >= static_cast<std::uint32_t>(offset)) {
            wval += prev;
          }
        }
        s_wave_totals[lane] = wval;
      }
      __syncthreads();
      const std::uint32_t wave_offset =
          wave == 0U ? 0U : s_wave_totals[wave - 1U];
      const std::uint32_t inclusive = scan + wave_offset;
      const std::uint32_t exclusive = inclusive - val;
      if (inclusive >= rem && exclusive < rem) {
        s_chosen_bucket = bucket;
        s_remaining = rem - exclusive;
      }
      __syncthreads();
      prefix |= (s_chosen_bucket << shift);
      rem = s_remaining;
    }
    if (round_bfloat16 && (prefix & 0x80000000U) == 0U) {
      prefix |= 0xFFFFU;
    }
    cutoff_key = prefix;
  }

  if (tid == 0) {
    s_count = 0U;
  }
  __syncthreads();

  for (std::uint32_t j = 0; j < reg_count; ++j) {
    const std::uint32_t key = reg_key[j];
    if (key >= cutoff_key) {
      const std::uint32_t pos = atomicAdd(&s_count, 1U);
      s_cand_key[pos] = key;
      s_cand_tok[pos] = tid + (j * kSampleThreads);
    }
  }
  __syncthreads();

  const std::uint32_t count = s_count;
  std::uint32_t n_pow2 = 1U;
  while (n_pow2 < count) {
    n_pow2 <<= 1U;
  }
  for (std::uint32_t i = count + tid; i < n_pow2; i += kSampleThreads) {
    s_cand_key[i] = 0U;
    s_cand_tok[i] = 0xFFFFFFFFU;
  }
  __syncthreads();

  // Sort survivors descending by score, ascending by token index.
  for (std::uint32_t size = 2; size <= n_pow2; size <<= 1) {
    for (std::uint32_t stride = size >> 1; stride > 0; stride >>= 1) {
      for (std::uint32_t pair = tid; pair < (n_pow2 >> 1);
           pair += kSampleThreads) {
        const std::uint32_t block = pair / stride;
        const std::uint32_t offset = pair % stride;
        const std::uint32_t i = block * (stride << 1) + offset;
        const std::uint32_t j = i + stride;
        const bool ascending = ((i & size) == 0U);
        const bool i_higher = CandidateHigher(s_cand_key[i], s_cand_tok[i],
                                              s_cand_key[j], s_cand_tok[j]);
        if (ascending ? !i_higher : i_higher) {
          const std::uint32_t tk = s_cand_key[i];
          const std::uint32_t tt = s_cand_tok[i];
          s_cand_key[i] = s_cand_key[j];
          s_cand_tok[i] = s_cand_tok[j];
          s_cand_key[j] = tk;
          s_cand_tok[j] = tt;
        }
      }
      __syncthreads();
    }
  }

  const double max_score =
      static_cast<double>(OrderedUintToFloat(s_cand_key[0]));
  const double temperature = static_cast<double>(params->temperature);
  for (std::uint32_t i = tid; i < count; i += kSampleThreads) {
    const double score = static_cast<double>(OrderedUintToFloat(s_cand_key[i]));
    s_shared.weights[i] = exp((score - max_score) / temperature);
  }
  __syncthreads();

  if (tid == 0) {
    double sum = 0.0;
    for (std::uint32_t i = 0; i < count; ++i) {
      sum += s_shared.weights[i];
    }
    std::uint32_t kept = count;
    if (params->top_p < 1.0F) {
      const double threshold = sum * static_cast<double>(params->top_p);
      double cumulative = 0.0;
      kept = 0;
      do {
        cumulative += s_shared.weights[kept++];
      } while (kept < count && cumulative < threshold);
      sum = cumulative;
    }
    if (kept <= 1) {
      *out_code = s_cand_tok[0];
    } else {
      const double target = *uniform;
      double cp = 0.0;
      std::uint32_t chosen = kept - 1;
      for (std::uint32_t i = 0; i + 1 < kept; ++i) {
        cp += s_shared.weights[i] / sum;
        if (cp >= target) {
          chosen = i;
          break;
        }
      }
      *out_code = s_cand_tok[chosen];
    }
  }
}

constexpr unsigned int kQuantWaves = 4;

__launch_bounds__(kQuantWaves* kGemvWavefront) __global__
    void QuantizeBf16ToSplitQ8_0Kernel(const hip_bfloat16* __restrict__ src,
                                       std::int8_t* __restrict__ dst_qs,
                                       __half* __restrict__ dst_scales,
                                       std::size_t total_groups) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::size_t group =
      (static_cast<std::size_t>(blockIdx.x) * kQuantWaves) + wave;
  if (group >= total_groups) {
    return;
  }
  const std::size_t base = group * kQuantGroupSize;
  const float w = static_cast<float>(src[base + lane]);
  float amax = fabsf(w);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
  }
  const __half h_scale = __float2half(amax / 127.0F);
  const float scale = __half2float(h_scale);
  const float inv_scale = scale > 0.0F ? (1.0F / scale) : 0.0F;
  const int q = min(127, max(-127, static_cast<int>(rintf(w * inv_scale))));
  dst_qs[base + lane] = static_cast<std::int8_t>(q);
  if (lane == 0U) {
    dst_scales[group] = h_scale;
  }
}

__launch_bounds__(kQuantWaves* kGemvWavefront) __global__
    void QuantizeBf16ToSplitQ4_1Kernel(const hip_bfloat16* __restrict__ src,
                                       std::uint32_t* __restrict__ dst_qs_u32,
                                       __half2* __restrict__ dst_scales_mins,
                                       std::size_t total_groups) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::size_t group =
      (static_cast<std::size_t>(blockIdx.x) * kQuantWaves) + wave;
  if (group >= total_groups) {
    return;
  }
  const std::size_t base = group * kQuantGroupSize;
  const float w = static_cast<float>(src[base + lane]);
  float w_min = w;
  float w_max = w;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    w_min = fminf(w_min, __shfl_xor(w_min, offset, 32));
    w_max = fmaxf(w_max, __shfl_xor(w_max, offset, 32));
  }
  const __half h_scale = __float2half((w_max - w_min) / 15.0F);
  const __half h_min = __float2half(w_min);
  const float scale = __half2float(h_scale);
  const float min_val = __half2float(h_min);
  const float inv_scale = scale > 0.0F ? (1.0F / scale) : 0.0F;
  const std::uint32_t q = static_cast<std::uint32_t>(
      min(15, max(0, static_cast<int>(rintf((w - min_val) * inv_scale)))));
  std::uint32_t word = q << ((lane & 7U) * 4U);
  word |= __shfl_xor(word, 1, 32);
  word |= __shfl_xor(word, 2, 32);
  word |= __shfl_xor(word, 4, 32);
  if ((lane & 7U) == 0U) {
    dst_qs_u32[(group * 4U) + (lane >> 3U)] = word;
  }
  if (lane == 0U) {
    dst_scales_mins[group] = __halves2half2(h_scale, h_min);
  }
}

__device__ __forceinline__ float Q8HalfDot(uint4 qw, uint4 xv0, uint4 xv1) {
  auto s8 = [](std::uint32_t word, unsigned int shift) {
    return static_cast<float>(
        static_cast<std::int8_t>((word >> shift) & 0xFFU));
  };
  float d = 0.0F;
  d = fmaf(s8(qw.x, 0U), LowBfloat16(xv0.x), d);
  d = fmaf(s8(qw.x, 8U), HighBfloat16(xv0.x), d);
  d = fmaf(s8(qw.x, 16U), LowBfloat16(xv0.y), d);
  d = fmaf(s8(qw.x, 24U), HighBfloat16(xv0.y), d);
  d = fmaf(s8(qw.y, 0U), LowBfloat16(xv0.z), d);
  d = fmaf(s8(qw.y, 8U), HighBfloat16(xv0.z), d);
  d = fmaf(s8(qw.y, 16U), LowBfloat16(xv0.w), d);
  d = fmaf(s8(qw.y, 24U), HighBfloat16(xv0.w), d);
  d = fmaf(s8(qw.z, 0U), LowBfloat16(xv1.x), d);
  d = fmaf(s8(qw.z, 8U), HighBfloat16(xv1.x), d);
  d = fmaf(s8(qw.z, 16U), LowBfloat16(xv1.y), d);
  d = fmaf(s8(qw.z, 24U), HighBfloat16(xv1.y), d);
  d = fmaf(s8(qw.w, 0U), LowBfloat16(xv1.z), d);
  d = fmaf(s8(qw.w, 8U), HighBfloat16(xv1.z), d);
  d = fmaf(s8(qw.w, 16U), LowBfloat16(xv1.w), d);
  d = fmaf(s8(qw.w, 24U), HighBfloat16(xv1.w), d);
  return d;
}

__device__ __forceinline__ void Q4WordDot(std::uint32_t qword, uint4 xv,
                                          float& dot, float& xsum) {
  const float x0 = LowBfloat16(xv.x);
  const float x1 = HighBfloat16(xv.x);
  const float x2 = LowBfloat16(xv.y);
  const float x3 = HighBfloat16(xv.y);
  const float x4 = LowBfloat16(xv.z);
  const float x5 = HighBfloat16(xv.z);
  const float x6 = LowBfloat16(xv.w);
  const float x7 = HighBfloat16(xv.w);
  xsum += (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
  dot = fmaf(static_cast<float>(qword & 0xFU), x0, dot);
  dot = fmaf(static_cast<float>((qword >> 4U) & 0xFU), x1, dot);
  dot = fmaf(static_cast<float>((qword >> 8U) & 0xFU), x2, dot);
  dot = fmaf(static_cast<float>((qword >> 12U) & 0xFU), x3, dot);
  dot = fmaf(static_cast<float>((qword >> 16U) & 0xFU), x4, dot);
  dot = fmaf(static_cast<float>((qword >> 20U) & 0xFU), x5, dot);
  dot = fmaf(static_cast<float>((qword >> 24U) & 0xFU), x6, dot);
  dot = fmaf(static_cast<float>((qword >> 28U) & 0xFU), x7, dot);
}

template<unsigned int kVectors>
__device__ __forceinline__ void SplitQ8_0RowBody(
    const uint4* __restrict__ qs_row, const __half* __restrict__ scale_row,
    const uint4* __restrict__ inputs, float* __restrict__ output,
    std::uint32_t row, std::uint32_t rows, std::uint32_t packed_halves,
    unsigned int lane) {
  const std::uint32_t packed_bf16 = packed_halves * 2U;
  float sums[kVectors];
#pragma unroll
  for (unsigned int v = 0; v < kVectors; ++v) {
    sums[v] = 0.0F;
  }
  for (std::uint32_t p = lane; p < packed_halves; p += kGemvWavefront) {
    const uint4 qw = qs_row[p];
    const float scale = __half2float(scale_row[p >> 1U]);
#pragma unroll
    for (unsigned int v = 0; v < kVectors; ++v) {
      const uint4* xv = inputs + (static_cast<std::size_t>(v) * packed_bf16) +
                        (static_cast<std::size_t>(p) * 2U);
      sums[v] = fmaf(scale, Q8HalfDot(qw, xv[0], xv[1]), sums[v]);
    }
  }
#pragma unroll
  for (unsigned int v = 0; v < kVectors; ++v) {
    float sum = sums[v];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down(sum, offset, kGemvWavefront);
    }
    if (lane == 0U) {
      output[(static_cast<std::size_t>(v) * rows) + row] = sum;
    }
  }
}

template<unsigned int kVectors>
__launch_bounds__(kQuantWaves* kGemvWavefront) __global__
    void SplitQ8_0GemvKernel(const uint4* __restrict__ qs,
                             const __half* __restrict__ scales,
                             const uint4* __restrict__ inputs,
                             float* __restrict__ output, std::uint32_t rows,
                             std::uint32_t packed_halves) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::uint32_t row = (blockIdx.x * kQuantWaves) + wave;
  if (row >= rows) {
    return;
  }
  const std::uint32_t groups_per_row = packed_halves >> 1U;
  SplitQ8_0RowBody<kVectors>(
      qs + (static_cast<std::size_t>(row) * packed_halves),
      scales + (static_cast<std::size_t>(row) * groups_per_row), inputs, output,
      row, rows, packed_halves, lane);
}

template<unsigned int kGroups>
struct SplitQ8_0GroupedArgs {
  const uint4* qs[kGroups];
  const __half* scales[kGroups];
  float* outputs[kGroups];
  std::uint32_t row_end[kGroups];
  std::uint32_t rows[kGroups];
};

template<unsigned int kGroups, unsigned int kVectors>
__launch_bounds__(kQuantWaves* kGemvWavefront) __global__
    void SplitQ8_0GemvGroupedKernel(SplitQ8_0GroupedArgs<kGroups> args,
                                    const uint4* __restrict__ inputs,
                                    std::uint32_t packed_halves) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::uint32_t global_row = (blockIdx.x * kQuantWaves) + wave;
  if (global_row >= args.row_end[kGroups - 1]) {
    return;
  }
  unsigned int group = 0;
#pragma unroll
  for (unsigned int b = 1; b < kGroups; ++b) {
    group += global_row >= args.row_end[b - 1] ? 1U : 0U;
  }
  const std::uint32_t row =
      global_row - (group == 0U ? 0U : args.row_end[group - 1]);
  const std::uint32_t groups_per_row = packed_halves >> 1U;
  SplitQ8_0RowBody<kVectors>(
      args.qs[group] + (static_cast<std::size_t>(row) * packed_halves),
      args.scales[group] + (static_cast<std::size_t>(row) * groups_per_row),
      inputs, args.outputs[group], row, args.rows[group], packed_halves, lane);
}

template<unsigned int kVectors>
__device__ __forceinline__ void SplitQ4_1RowBody(
    const uint4* __restrict__ qs_row, const __half2* __restrict__ sm_row,
    const uint4* __restrict__ inputs, float* __restrict__ output,
    std::uint32_t row, std::uint32_t rows, std::uint32_t groups_per_row,
    unsigned int lane) {
  const std::uint32_t packed_bf16 = groups_per_row * 4U;
  float sums[kVectors];
#pragma unroll
  for (unsigned int v = 0; v < kVectors; ++v) {
    sums[v] = 0.0F;
  }
  for (std::uint32_t g = lane; g < groups_per_row; g += kGemvWavefront) {
    const uint4 qw = qs_row[g];
    const __half2 sm = sm_row[g];
    const float scale = __low2float(sm);
    const float min_val = __high2float(sm);
#pragma unroll
    for (unsigned int v = 0; v < kVectors; ++v) {
      const uint4* xv = inputs + (static_cast<std::size_t>(v) * packed_bf16) +
                        (static_cast<std::size_t>(g) * 4U);
      float dot = 0.0F;
      float xsum = 0.0F;
      Q4WordDot(qw.x, xv[0], dot, xsum);
      Q4WordDot(qw.y, xv[1], dot, xsum);
      Q4WordDot(qw.z, xv[2], dot, xsum);
      Q4WordDot(qw.w, xv[3], dot, xsum);
      sums[v] = fmaf(scale, dot, fmaf(min_val, xsum, sums[v]));
    }
  }
#pragma unroll
  for (unsigned int v = 0; v < kVectors; ++v) {
    float sum = sums[v];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down(sum, offset, kGemvWavefront);
    }
    if (lane == 0U) {
      output[(static_cast<std::size_t>(v) * rows) + row] = sum;
    }
  }
}

template<unsigned int kVectors>
__launch_bounds__(kQuantWaves* kGemvWavefront) __global__
    void SplitQ4_1GemvKernel(const uint4* __restrict__ qs,
                             const __half2* __restrict__ scales_mins,
                             const uint4* __restrict__ inputs,
                             float* __restrict__ output, std::uint32_t rows,
                             std::uint32_t groups_per_row) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::uint32_t row = (blockIdx.x * kQuantWaves) + wave;
  if (row >= rows) {
    return;
  }
  SplitQ4_1RowBody<kVectors>(
      qs + (static_cast<std::size_t>(row) * groups_per_row),
      scales_mins + (static_cast<std::size_t>(row) * groups_per_row), inputs,
      output, row, rows, groups_per_row, lane);
}

template<unsigned int kGroups>
struct SplitQ4_1GroupedArgs {
  const uint4* qs[kGroups];
  const __half2* scales_mins[kGroups];
  float* outputs[kGroups];
  std::uint32_t row_end[kGroups];
  std::uint32_t rows[kGroups];
};

template<unsigned int kGroups, unsigned int kVectors>
__launch_bounds__(kQuantWaves* kGemvWavefront) __global__
    void SplitQ4_1GemvGroupedKernel(SplitQ4_1GroupedArgs<kGroups> args,
                                    const uint4* __restrict__ inputs,
                                    std::uint32_t groups_per_row) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::uint32_t global_row = (blockIdx.x * kQuantWaves) + wave;
  if (global_row >= args.row_end[kGroups - 1]) {
    return;
  }
  unsigned int group = 0;
#pragma unroll
  for (unsigned int b = 1; b < kGroups; ++b) {
    group += global_row >= args.row_end[b - 1] ? 1U : 0U;
  }
  const std::uint32_t row =
      global_row - (group == 0U ? 0U : args.row_end[group - 1]);
  SplitQ4_1RowBody<kVectors>(
      args.qs[group] + (static_cast<std::size_t>(row) * groups_per_row),
      args.scales_mins[group] +
          (static_cast<std::size_t>(row) * groups_per_row),
      inputs, args.outputs[group], row, args.rows[group], groups_per_row, lane);
}

__device__ __forceinline__ hip_bfloat16 ApplyBfloat16SwiGlu(float gate_val,
                                                            float up_val) {
  const float gate_bf16 = static_cast<float>(hip_bfloat16(gate_val));
  const float up_bf16 = static_cast<float>(hip_bfloat16(up_val));
  const float activated =
      static_cast<float>(hip_bfloat16(gate_bf16 / (1.0F + expf(-gate_bf16))));
  return hip_bfloat16(activated * up_bf16);
}

template<unsigned int kVectors>
__launch_bounds__(kQuantWaves* kGemvWavefront) __global__
    void SplitQ8_0GemvSwiGluKernel(const uint4* __restrict__ gate_qs,
                                   const __half* __restrict__ gate_scales,
                                   const uint4* __restrict__ up_qs,
                                   const __half* __restrict__ up_scales,
                                   const uint4* __restrict__ inputs,
                                   hip_bfloat16* __restrict__ output_bfloat16,
                                   std::uint32_t rows,
                                   std::uint32_t packed_halves) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::uint32_t row = (blockIdx.x * kQuantWaves) + wave;
  if (row >= rows) {
    return;
  }
  const std::uint32_t groups_per_row = packed_halves >> 1U;
  const std::uint32_t packed_bf16 = packed_halves * 2U;
  const uint4* gq_row = gate_qs + (static_cast<std::size_t>(row) * packed_halves);
  const __half* gs_row =
      gate_scales + (static_cast<std::size_t>(row) * groups_per_row);
  const uint4* uq_row = up_qs + (static_cast<std::size_t>(row) * packed_halves);
  const __half* us_row =
      up_scales + (static_cast<std::size_t>(row) * groups_per_row);

  float g_sums[kVectors];
  float u_sums[kVectors];
#pragma unroll
  for (unsigned int v = 0; v < kVectors; ++v) {
    g_sums[v] = 0.0F;
    u_sums[v] = 0.0F;
  }
  for (std::uint32_t p = lane; p < packed_halves; p += kGemvWavefront) {
    const uint4 gqw = gq_row[p];
    const uint4 uqw = uq_row[p];
    const float g_scale = __half2float(gs_row[p >> 1U]);
    const float u_scale = __half2float(us_row[p >> 1U]);
#pragma unroll
    for (unsigned int v = 0; v < kVectors; ++v) {
      const uint4* xv = inputs + (static_cast<std::size_t>(v) * packed_bf16) +
                        (static_cast<std::size_t>(p) * 2U);
      const uint4 x0 = xv[0];
      const uint4 x1 = xv[1];
      g_sums[v] = fmaf(g_scale, Q8HalfDot(gqw, x0, x1), g_sums[v]);
      u_sums[v] = fmaf(u_scale, Q8HalfDot(uqw, x0, x1), u_sums[v]);
    }
  }
#pragma unroll
  for (unsigned int v = 0; v < kVectors; ++v) {
    float gs = g_sums[v];
    float us = u_sums[v];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      gs += __shfl_down(gs, offset, kGemvWavefront);
      us += __shfl_down(us, offset, kGemvWavefront);
    }
    if (lane == 0U) {
      output_bfloat16[(static_cast<std::size_t>(v) * rows) + row] =
          ApplyBfloat16SwiGlu(gs, us);
    }
  }
}

__device__ __forceinline__ void Q4WordDotPair(std::uint32_t gword,
                                              std::uint32_t uword, uint4 xv,
                                              float& gdot, float& udot,
                                              float& xsum) {
  const float x0 = LowBfloat16(xv.x);
  const float x1 = HighBfloat16(xv.x);
  const float x2 = LowBfloat16(xv.y);
  const float x3 = HighBfloat16(xv.y);
  const float x4 = LowBfloat16(xv.z);
  const float x5 = HighBfloat16(xv.z);
  const float x6 = LowBfloat16(xv.w);
  const float x7 = HighBfloat16(xv.w);
  xsum += (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
  gdot = fmaf(static_cast<float>(gword & 0xFU), x0, gdot);
  udot = fmaf(static_cast<float>(uword & 0xFU), x0, udot);
  gdot = fmaf(static_cast<float>((gword >> 4U) & 0xFU), x1, gdot);
  udot = fmaf(static_cast<float>((uword >> 4U) & 0xFU), x1, udot);
  gdot = fmaf(static_cast<float>((gword >> 8U) & 0xFU), x2, gdot);
  udot = fmaf(static_cast<float>((uword >> 8U) & 0xFU), x2, udot);
  gdot = fmaf(static_cast<float>((gword >> 12U) & 0xFU), x3, gdot);
  udot = fmaf(static_cast<float>((uword >> 12U) & 0xFU), x3, udot);
  gdot = fmaf(static_cast<float>((gword >> 16U) & 0xFU), x4, gdot);
  udot = fmaf(static_cast<float>((uword >> 16U) & 0xFU), x4, udot);
  gdot = fmaf(static_cast<float>((gword >> 20U) & 0xFU), x5, gdot);
  udot = fmaf(static_cast<float>((uword >> 20U) & 0xFU), x5, udot);
  gdot = fmaf(static_cast<float>((gword >> 24U) & 0xFU), x6, gdot);
  udot = fmaf(static_cast<float>((uword >> 24U) & 0xFU), x6, udot);
  gdot = fmaf(static_cast<float>((gword >> 28U) & 0xFU), x7, gdot);
  udot = fmaf(static_cast<float>((uword >> 28U) & 0xFU), x7, udot);
}

template<unsigned int kVectors>
__launch_bounds__(kQuantWaves* kGemvWavefront) __global__
    void SplitQ4_1GemvSwiGluKernel(const uint4* __restrict__ gate_qs,
                                   const __half2* __restrict__ gate_sm,
                                   const uint4* __restrict__ up_qs,
                                   const __half2* __restrict__ up_sm,
                                   const uint4* __restrict__ inputs,
                                   hip_bfloat16* __restrict__ output_bfloat16,
                                   std::uint32_t rows,
                                   std::uint32_t groups_per_row) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::uint32_t row = (blockIdx.x * kQuantWaves) + wave;
  if (row >= rows) {
    return;
  }
  const std::uint32_t packed_bf16 = groups_per_row * 4U;
  const std::size_t row_off = static_cast<std::size_t>(row) * groups_per_row;
  const uint4* gq_row = gate_qs + row_off;
  const __half2* gsm_row = gate_sm + row_off;
  const uint4* uq_row = up_qs + row_off;
  const __half2* usm_row = up_sm + row_off;

  float g_sums[kVectors];
  float u_sums[kVectors];
#pragma unroll
  for (unsigned int v = 0; v < kVectors; ++v) {
    g_sums[v] = 0.0F;
    u_sums[v] = 0.0F;
  }
  for (std::uint32_t g = lane; g < groups_per_row; g += kGemvWavefront) {
    const uint4 gqw = gq_row[g];
    const uint4 uqw = uq_row[g];
    const __half2 gsm = gsm_row[g];
    const __half2 usm = usm_row[g];
    const float g_scale = __low2float(gsm);
    const float g_min = __high2float(gsm);
    const float u_scale = __low2float(usm);
    const float u_min = __high2float(usm);
#pragma unroll
    for (unsigned int v = 0; v < kVectors; ++v) {
      const uint4* xv = inputs + (static_cast<std::size_t>(v) * packed_bf16) +
                        (static_cast<std::size_t>(g) * 4U);
      float gdot = 0.0F;
      float udot = 0.0F;
      float xsum = 0.0F;
      Q4WordDotPair(gqw.x, uqw.x, xv[0], gdot, udot, xsum);
      Q4WordDotPair(gqw.y, uqw.y, xv[1], gdot, udot, xsum);
      Q4WordDotPair(gqw.z, uqw.z, xv[2], gdot, udot, xsum);
      Q4WordDotPair(gqw.w, uqw.w, xv[3], gdot, udot, xsum);
      g_sums[v] = fmaf(g_scale, gdot, fmaf(g_min, xsum, g_sums[v]));
      u_sums[v] = fmaf(u_scale, udot, fmaf(u_min, xsum, u_sums[v]));
    }
  }
#pragma unroll
  for (unsigned int v = 0; v < kVectors; ++v) {
    float gs = g_sums[v];
    float us = u_sums[v];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      gs += __shfl_down(gs, offset, kGemvWavefront);
      us += __shfl_down(us, offset, kGemvWavefront);
    }
    if (lane == 0U) {
      output_bfloat16[(static_cast<std::size_t>(v) * rows) + row] =
          ApplyBfloat16SwiGlu(gs, us);
    }
  }
}

template<typename Packed, unsigned int kVectors>
__launch_bounds__(kGemvWaves* kGemvWavefront) __global__
    void Bfloat16GemvSwiGluKernel(const Packed* __restrict__ gate_weights,
                                  const Packed* __restrict__ up_weights,
                                  const Packed* __restrict__ inputs,
                                  hip_bfloat16* __restrict__ output_bfloat16,
                                  std::uint32_t packed_columns,
                                  std::uint32_t rows) {
  __shared__ float gate_wave_sums[kVectors][kGemvWaves];
  __shared__ float up_wave_sums[kVectors][kGemvWaves];
  const unsigned int lane = threadIdx.x & (kGemvWavefront - 1U);
  const unsigned int wave = threadIdx.x >> 5U;
  const std::size_t row_offset =
      static_cast<std::size_t>(blockIdx.x) * packed_columns;
  const Packed* gate_row = gate_weights + row_offset;
  const Packed* up_row = up_weights + row_offset;

  float gate_sums[kVectors];
  float up_sums[kVectors];
#pragma unroll
  for (unsigned int vector = 0; vector < kVectors; ++vector) {
    gate_sums[vector] = 0.0F;
    up_sums[vector] = 0.0F;
  }
  for (std::uint32_t index = (wave * kGemvWavefront) + lane;
       index < packed_columns; index += kGemvWaves * kGemvWavefront) {
    const Packed gw = gate_row[index];
    const Packed uw = up_row[index];
#pragma unroll
    for (unsigned int vector = 0; vector < kVectors; ++vector) {
      const Packed xv = inputs[(vector * packed_columns) + index];
      gate_sums[vector] += PackedDot(gw, xv);
      up_sums[vector] += PackedDot(uw, xv);
    }
  }
#pragma unroll
  for (unsigned int vector = 0; vector < kVectors; ++vector) {
    float gs = gate_sums[vector];
    float us = up_sums[vector];
#pragma unroll
    for (int offset = kGemvWavefront / 2; offset > 0; offset >>= 1) {
      gs += __shfl_down(gs, offset, kGemvWavefront);
      us += __shfl_down(us, offset, kGemvWavefront);
    }
    if (lane == 0U) {
      gate_wave_sums[vector][wave] = gs;
      up_wave_sums[vector][wave] = us;
    }
  }
  __syncthreads();
  if (threadIdx.x < kVectors) {
    float g_total = 0.0F;
    float u_total = 0.0F;
#pragma unroll
    for (unsigned int index = 0; index < kGemvWaves; ++index) {
      g_total += gate_wave_sums[threadIdx.x][index];
      u_total += up_wave_sums[threadIdx.x][index];
    }
    output_bfloat16[(threadIdx.x * rows) + blockIdx.x] =
        ApplyBfloat16SwiGlu(g_total, u_total);
  }
}

dim3 Grid(std::size_t count) {
  constexpr unsigned int block_size = 256;
  return dim3(static_cast<unsigned int>((count + block_size - 1) / block_size));
}

using WmmaBf16Frag = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using WmmaF32Acc = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ WmmaBf16Frag LoadWmmaFragFromReg(uint4 own, int hi) {
  uint4 peer;
  peer.x = __builtin_amdgcn_permlanex16(own.x, own.x, 0x76543210u, 0xfedcba98u,
                                        false, false);
  peer.y = __builtin_amdgcn_permlanex16(own.y, own.y, 0x76543210u, 0xfedcba98u,
                                        false, false);
  peer.z = __builtin_amdgcn_permlanex16(own.z, own.z, 0x76543210u, 0xfedcba98u,
                                        false, false);
  peer.w = __builtin_amdgcn_permlanex16(own.w, own.w, 0x76543210u, 0xfedcba98u,
                                        false, false);
  union {
    WmmaBf16Frag f;
    uint4 u[2];
  } c;
  c.u[0] = hi ? peer : own;
  c.u[1] = hi ? own : peer;
  return c.f;
}

__device__ __forceinline__ WmmaBf16Frag LoadWmmaFragLds(const short* p,
                                                        int hi) {
  return LoadWmmaFragFromReg(*reinterpret_cast<const uint4*>(p + hi * 8), hi);
}

/// Batch-invariant BF16 WMMA GEMM: accumulates each `(token, row)` output over
/// `k = 0, 16, 32, ..., K-16` in FP32 with no split-K, so every row produces
/// the exact same FP32 sum independent of `M` (`batch`).
template<int kWf, int kWt, int kTf, int kTt, int kKb, int kDepth>
__launch_bounds__(kWf * kWt * 32) __global__
    void Bfloat16PrefillWmmaKernel(const short* __restrict__ w,
                                   const short* __restrict__ x,
                                   float* __restrict__ y, int M, int N, int K,
                                   int grp) {
  constexpr int kNt = kWf * kWt * 32;
  constexpr int kBm = kWf * kTf * 16;
  constexpr int kBn = kWt * kTt * 16;
  constexpr int kRf = kWf * kTf;
  constexpr int kCpr = kKb * 2;
  constexpr int kKst = 16 * kKb;
  constexpr int kPw = kBm * kCpr / kNt;
  static_assert((kBm * kCpr) % kNt == 0, "staging must divide evenly");
  static_assert(kDepth >= 1 && kDepth < kKb, "prefetch depth out of range");

  __shared__ __align__(16) short s_w[2][kKb][kRf][16][16];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sl = lane & 15;
  const int hi = lane >> 4;
  const int wf = wave / kWt;
  const int wt = wave % kWt;
  const int n_tok = (M + kBn - 1) / kBn;
  const int n_feat = N / kBm;
  const int pid = blockIdx.x;
  const int gsz0 = grp * n_tok;
  const int g = pid / gsz0;
  const int ff = g * grp;
  const int gsz = min(grp, n_feat - ff);
  const int loc = pid - g * gsz0;
  const int f_base = (ff + loc % gsz) * kBm;
  const int t_base = (loc / gsz) * kBn;
  const int nst = K / kKst;
  const int tok_w = t_base + wt * kTt * 16;
  const bool active = tok_w < M;

  const short* xr[kTt];
#pragma unroll
  for (int i = 0; i < kTt; ++i) {
    const int t = tok_w + i * 16 + sl;
    xr[i] = x + static_cast<std::size_t>(t < M ? t : M - 1) * K + hi * 8;
  }
  const short* wp[kPw];
#pragma unroll
  for (int p = 0; p < kPw; ++p) {
    const int c = p * kNt + tid;
    wp[p] =
        w + static_cast<std::size_t>(f_base + c / kCpr) * K + (c % kCpr) * 8;
  }

  uint4 ra[kKb][kTt];
  uint4 rw[kPw];
  const auto issue_a = [&](int st, int ksv, int slot) {
    const std::size_t ko = static_cast<std::size_t>(st) * kKst +
                           static_cast<std::size_t>(ksv) * 16;
#pragma unroll
    for (int i = 0; i < kTt; ++i) {
      ra[slot][i] = *reinterpret_cast<const uint4*>(xr[i] + ko);
    }
  };
  const auto load_w = [&](int s) {
    const std::size_t ko = static_cast<std::size_t>(s) * kKst;
#pragma unroll
    for (int p = 0; p < kPw; ++p) {
      rw[p] = *reinterpret_cast<const uint4*>(wp[p] + ko);
    }
  };
  const auto store_w = [&](int buf) {
#pragma unroll
    for (int p = 0; p < kPw; ++p) {
      const int c = p * kNt + tid;
      const int r = c / kCpr;
      const int kk = c % kCpr;
      *reinterpret_cast<uint4*>(
          &s_w[buf][kk >> 1][r >> 4][r & 15][(kk & 1) * 8]) = rw[p];
    }
  };

  WmmaF32Acc acc[kTt][kTf] = {};
  load_w(0);
  store_w(0);
  __syncthreads();
  if (active) {
#pragma unroll
    for (int d = 0; d < kDepth; ++d) {
      issue_a(0, d, d);
    }
  }
  for (int s = 0; s < nst; ++s) {
    load_w(min(s + 1, nst - 1));
    const short* sb = &s_w[s & 1][0][0][0][0];
    if (active) {
#pragma unroll
      for (int ks = 0; ks < kKb; ++ks) {
        issue_a(min(s + ((ks + kDepth) >= kKb ? 1 : 0), nst - 1),
                (ks + kDepth) % kKb, (ks + kDepth) % kKb);
        WmmaBf16Frag a[kTt];
#pragma unroll
        for (int i = 0; i < kTt; ++i) {
          a[i] = LoadWmmaFragFromReg(ra[ks][i], hi);
        }
#pragma unroll
        for (int j = 0; j < kTf; ++j) {
          const WmmaBf16Frag bj = LoadWmmaFragLds(
              sb + ((ks * kRf + wf * kTf + j) * 16 + sl) * 16, hi);
#pragma unroll
          for (int i = 0; i < kTt; ++i) {
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], bj,
                                                                    acc[i][j]);
          }
        }
      }
    }
    store_w((s & 1) ? 0 : 1);
    __syncthreads();
  }

  if (active) {
    const int feat0 = f_base + wf * kTf * 16;
#pragma unroll
    for (int i = 0; i < kTt; ++i) {
#pragma unroll
      for (int j = 0; j < kTf; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int t = tok_w + i * 16 + 2 * l + hi;
          if (t < M) {
            y[static_cast<std::size_t>(t) * N + feat0 + j * 16 + sl] =
                acc[i][j][l];
          }
        }
      }
    }
  }
}

__global__ void SaveKvPrefixBf16Kernel(
    const float* __restrict__ key_cache, const float* __restrict__ value_cache,
    std::uint16_t* __restrict__ snapshot_key,
    std::uint16_t* __restrict__ snapshot_value, std::size_t capacity,
    std::size_t tokens, std::size_t head_dim) {
  const std::size_t pos = blockIdx.x;
  const std::size_t lh = blockIdx.y;
  const std::size_t src_base = (lh * capacity + pos) * head_dim;
  const std::size_t dst_base = (lh * tokens + pos) * head_dim;
  for (std::size_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    snapshot_key[dst_base + d] = static_cast<std::uint16_t>(
        __float_as_uint(key_cache[src_base + d]) >> 16U);
    snapshot_value[dst_base + d] = static_cast<std::uint16_t>(
        __float_as_uint(value_cache[src_base + d]) >> 16U);
  }
}

__global__ void RestoreKvPrefixBf16Kernel(
    const std::uint16_t* __restrict__ snapshot_key,
    const std::uint16_t* __restrict__ snapshot_value,
    float* __restrict__ key_cache, float* __restrict__ value_cache,
    std::size_t capacity, std::size_t snapshot_tokens, std::size_t head_dim) {
  const std::size_t pos = blockIdx.x;
  const std::size_t lh = blockIdx.y;
  const std::size_t src_base = (lh * snapshot_tokens + pos) * head_dim;
  const std::size_t dst_base = (lh * capacity + pos) * head_dim;
  for (std::size_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    key_cache[dst_base + d] = __uint_as_float(
        static_cast<std::uint32_t>(snapshot_key[src_base + d]) << 16U);
    value_cache[dst_base + d] = __uint_as_float(
        static_cast<std::uint32_t>(snapshot_value[src_base + d]) << 16U);
  }
}

}  // namespace

void LaunchBfloat16Attention(const float* query, const float* key,
                             const float* value, float* key_cache,
                             float* value_cache, void* output_bfloat16,
                             std::size_t layer, std::size_t position,
                             std::size_t tokens, std::size_t capacity,
                             std::size_t heads, std::size_t kv_heads,
                             std::size_t head_dim, hipStream_t stream,
                             bool cache_written) {
  if (tokens == 0 || position > capacity || tokens > capacity - position ||
      kv_heads == 0 || heads == 0 || heads % kv_heads != 0 || head_dim == 0 ||
      head_dim > 256 || head_dim % 4 != 0)
    throw std::invalid_argument("unsupported Qwen3-TTS attention shape");
  if (!cache_written)
    Bfloat16CacheWriteKernel<<<dim3(tokens, kv_heads), 256, 0, stream>>>(
        key, value, key_cache, value_cache, layer, position, capacity, kv_heads,
        head_dim);
  const auto launch = [&]<unsigned int Threads>() {
    Bfloat16AttentionKernel<Threads>
        <<<dim3(heads, tokens), Threads, (position + tokens) * sizeof(float),
           stream>>>(query, key_cache, value_cache,
                     static_cast<hip_bfloat16*>(output_bfloat16), layer,
                     position, capacity, heads, kv_heads, head_dim);
  };
  // Predictor contexts contain at most 16 keys. The omitted reduction
  // partners are all zero/-infinity, so active additions retain their order.
  if (position + tokens <= 32)
    launch.template operator()<128>();
  else
    launch.template operator()<256>();
}

void LaunchBfloat16PerHeadRMSNorm(float* values, const float* weight,
                                  std::size_t batch_size,
                                  std::uint32_t num_heads,
                                  std::uint32_t head_dim, float epsilon,
                                  hipStream_t stream) {
  if (batch_size == 0 || num_heads == 0 || head_dim == 0) {
    return;
  }
  const dim3 grid(num_heads, static_cast<unsigned int>(batch_size));
  Bfloat16PerHeadRMSNormKernel<128><<<grid, 128, 0, stream>>>(
      values, weight, batch_size, num_heads, head_dim, epsilon);
}

void LaunchBfloat16RoPEAndRoundV(float* query, float* key, float* value,
                                 std::size_t batch_size,
                                 std::uint32_t num_heads,
                                 std::uint32_t num_key_value_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t start_position, float rope_theta,
                                 hipStream_t stream) {
  if (batch_size == 0 || num_heads == 0 || num_key_value_heads == 0 ||
      head_dim == 0) {
    return;
  }
  const std::size_t half_rotary = head_dim / 2;
  const std::size_t query_pairs =
      static_cast<std::size_t>(num_heads) * half_rotary;
  const std::size_t value_elements =
      static_cast<std::size_t>(num_key_value_heads) * head_dim;
  constexpr std::size_t kBlockSize = 256;
  const std::size_t blocks =
      (std::max(query_pairs, value_elements) + kBlockSize - 1) / kBlockSize;
  const dim3 grid(static_cast<unsigned int>(blocks),
                  static_cast<unsigned int>(batch_size));
  Bfloat16RoPEAndRoundVKernel<<<grid, kBlockSize, 0, stream>>>(
      query, key, value, batch_size, num_heads, num_key_value_heads, head_dim,
      start_position, rope_theta);
}

bool LaunchBfloat16QkNormRoPE(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::size_t batch_size, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    std::uint32_t start_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context, hipStream_t stream) {
  constexpr std::uint32_t kThreads = 128;
  if (batch_size == 0 || num_heads == 0 || num_key_value_heads == 0 ||
      head_dim == 0 || head_dim > kThreads || head_dim % 2 != 0) {
    return false;
  }
  if (key_cache != nullptr &&
      (value_cache == nullptr || start_position + batch_size > max_context)) {
    return false;
  }
  const dim3 grid(std::max(num_heads, num_key_value_heads),
                  static_cast<unsigned int>(batch_size));
  Bfloat16QkNormRoPEKernel<kThreads><<<grid, kThreads, 0, stream>>>(
      query, key, value, query_weight, key_weight, batch_size, num_heads,
      num_key_value_heads, head_dim, start_position, rope_theta, epsilon,
      key_cache, value_cache, layer_index, max_context);
  return true;
}

void LaunchBfloat16ResidualAddRMSNorm(float* hidden, const float* update,
                                      const float* weight,
                                      void* output_bfloat16,
                                      std::size_t batch_size,
                                      std::size_t dimension, float epsilon,
                                      hipStream_t stream) {
  if (batch_size == 0 || dimension == 0) {
    return;
  }
  Bfloat16ResidualAddRMSNormKernel<<<static_cast<unsigned int>(batch_size), 256,
                                     0, stream>>>(
      hidden, update, weight, static_cast<hip_bfloat16*>(output_bfloat16),
      batch_size, dimension, epsilon);
}

void LaunchRoundBfloat16InPlace(float* values, std::size_t count,
                                hipStream_t stream) {
  if (count == 0) {
    return;
  }
  RoundBfloat16InPlaceKernel<<<Grid(count), 256, 0, stream>>>(values, count);
}

void LaunchBfloat16ToFloat(const void* input_bfloat16, float* output,
                           std::size_t count, hipStream_t stream) {
  if (count == 0) {
    return;
  }
  Bfloat16ToFloatKernel<<<Grid(count), 256, 0, stream>>>(
      static_cast<const hip_bfloat16*>(input_bfloat16), output, count);
}

void LaunchBfloat16SwiGlu(const float* gate, const float* up, float* output,
                          void* output_bfloat16, std::size_t count,
                          hipStream_t stream) {
  if (count == 0) {
    return;
  }
  Bfloat16SwiGluKernel<<<Grid(count), 256, 0, stream>>>(
      gate, up, output, static_cast<hip_bfloat16*>(output_bfloat16), count);
}

void LaunchBfloat16BiasSilu(const float* input, const void* bias_bfloat16,
                            float* output, void* output_bfloat16,
                            std::size_t rows, std::size_t columns,
                            hipStream_t stream) {
  const std::size_t count = rows * columns;
  if (count == 0) {
    return;
  }
  Bfloat16BiasSiluKernel<<<Grid(count), 256, 0, stream>>>(
      input, static_cast<const hip_bfloat16*>(bias_bfloat16), output,
      static_cast<hip_bfloat16*>(output_bfloat16), count, columns);
}

void LaunchBfloat16Bias(const float* input, const void* bias_bfloat16,
                        float* output, std::size_t rows, std::size_t columns,
                        hipStream_t stream) {
  const std::size_t count = rows * columns;
  if (count == 0) {
    return;
  }
  Bfloat16BiasKernel<<<Grid(count), 256, 0, stream>>>(
      input, static_cast<const hip_bfloat16*>(bias_bfloat16), output, count,
      columns);
}

void LaunchBatchedCodecEmbeddingSum(
    const void* const* embedding_tables_bfloat16, const std::uint32_t* codes,
    const float* text_embedding, float* output, std::size_t frames,
    std::size_t groups, std::size_t hidden_size, hipStream_t stream) {
  const std::size_t elements = frames * hidden_size;
  if (elements == 0 || groups == 0) {
    return;
  }
  BatchedCodecEmbeddingSumKernel<<<Grid(elements), 256, 0, stream>>>(
      reinterpret_cast<const hip_bfloat16* const*>(embedding_tables_bfloat16),
      codes, text_embedding, output, elements, groups, hidden_size);
}

bool LaunchBfloat16Gemv(const void* weights_bfloat16,
                        const void* inputs_bfloat16, float* output,
                        std::size_t batch, std::size_t rows,
                        std::size_t columns, hipStream_t stream) {
  if (batch == 0 || batch > kGemvMaxBatch || rows == 0 || columns == 0 ||
      rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  const auto aligned = [&](std::size_t bytes) {
    return reinterpret_cast<std::uintptr_t>(weights_bfloat16) % bytes == 0 &&
           reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % bytes == 0 &&
           (columns * sizeof(std::uint16_t)) % bytes == 0;
  };
  const unsigned int block = kGemvWaves * kGemvWavefront;
  const auto grid = static_cast<unsigned int>(rows);
  const auto row_count = static_cast<std::uint32_t>(rows);

  // Prefer 16-byte loads. Safetensors place every tensor on an 8-byte boundary,
  // so the narrower path is what runs against memory-mapped weights.
  const std::size_t lanes = aligned(sizeof(uint4))   ? 8
                            : aligned(sizeof(uint2)) ? 4
                                                     : 0;
  if (lanes == 0) {
    return false;
  }
  const auto packed = static_cast<std::uint32_t>(columns / lanes);

  const auto launch = [&]<unsigned int kVectors>() {
    if (lanes == 8) {
      Bfloat16GemvKernel<uint4, kVectors><<<grid, block, 0, stream>>>(
          static_cast<const uint4*>(weights_bfloat16),
          static_cast<const uint4*>(inputs_bfloat16), output, packed,
          row_count);
    } else {
      Bfloat16GemvKernel<uint2, kVectors><<<grid, block, 0, stream>>>(
          static_cast<const uint2*>(weights_bfloat16),
          static_cast<const uint2*>(inputs_bfloat16), output, packed,
          row_count);
    }
  };
  switch (batch) {
    case 1:
      launch.operator()<1>();
      return true;
    case 2:
      launch.operator()<2>();
      return true;
    case 3:
      launch.operator()<3>();
      return true;
    case 4:
      launch.operator()<4>();
      return true;
    default:
      return false;
  }
}

bool LaunchBfloat16GemvGrouped(const Bfloat16GemvGroup* groups,
                               std::size_t group_count,
                               const void* inputs_bfloat16, std::size_t batch,
                               std::size_t columns, hipStream_t stream) {
  if (groups == nullptr || group_count < 2 ||
      group_count > kBfloat16GemvMaxGroups || batch == 0 ||
      batch > kGemvMaxBatch || columns == 0) {
    return false;
  }
  std::size_t total_rows = 0;
  for (std::size_t group = 0; group < group_count; ++group) {
    if (groups[group].weights_bfloat16 == nullptr ||
        groups[group].output == nullptr || groups[group].rows == 0) {
      return false;
    }
    total_rows += groups[group].rows;
  }
  if (total_rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }

  // Every group has to use the same load width, so the narrowest alignment in
  // the set decides for all of them.
  const auto aligned = [&](std::size_t bytes) {
    if (reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % bytes != 0 ||
        (columns * sizeof(std::uint16_t)) % bytes != 0) {
      return false;
    }
    for (std::size_t group = 0; group < group_count; ++group) {
      if (reinterpret_cast<std::uintptr_t>(groups[group].weights_bfloat16) %
              bytes !=
          0) {
        return false;
      }
    }
    return true;
  };
  const std::size_t lanes = aligned(sizeof(uint4))   ? 8
                            : aligned(sizeof(uint2)) ? 4
                                                     : 0;
  if (lanes == 0) {
    return false;
  }

  const unsigned int block = kGemvWaves * kGemvWavefront;
  const auto grid = static_cast<unsigned int>(total_rows);
  const auto packed = static_cast<std::uint32_t>(columns / lanes);

  const auto launch =
      [&]<typename Packed, unsigned int kGroups, unsigned int kVectors>() {
        GemvGroupedArgs<Packed, kGroups> args{};
        std::uint32_t offset = 0;
        for (unsigned int group = 0; group < kGroups; ++group) {
          args.weights[group] =
              static_cast<const Packed*>(groups[group].weights_bfloat16);
          args.outputs[group] = groups[group].output;
          args.rows[group] = static_cast<std::uint32_t>(groups[group].rows);
          offset += args.rows[group];
          args.row_end[group] = offset;
        }
        Bfloat16GemvGroupedKernel<Packed, kGroups, kVectors>
            <<<grid, block, 0, stream>>>(
                args, static_cast<const Packed*>(inputs_bfloat16), packed);
      };
  const auto dispatch_vectors = [&]<typename Packed, unsigned int kGroups>() {
    switch (batch) {
      case 1:
        launch.template operator()<Packed, kGroups, 1>();
        return true;
      case 2:
        launch.template operator()<Packed, kGroups, 2>();
        return true;
      case 3:
        launch.template operator()<Packed, kGroups, 3>();
        return true;
      case 4:
        launch.template operator()<Packed, kGroups, 4>();
        return true;
      default:
        return false;
    }
  };
  const auto dispatch_groups = [&]<typename Packed>() {
    return group_count == 2 ? dispatch_vectors.template operator()<Packed, 2>()
                            : dispatch_vectors.template operator()<Packed, 3>();
  };
  return lanes == 8 ? dispatch_groups.template operator()<uint4>()
                    : dispatch_groups.template operator()<uint2>();
}

bool LaunchBfloat16PrefillGemm(const void* weights_bfloat16,
                               const void* inputs_bfloat16, float* output,
                               std::size_t batch, std::size_t rows,
                               std::size_t columns, hipStream_t stream) {
  if (weights_bfloat16 == nullptr || inputs_bfloat16 == nullptr ||
      output == nullptr || batch == 0 || rows == 0 || columns == 0 ||
      rows % 64 != 0 || columns % 64 != 0 ||
      reinterpret_cast<std::uintptr_t>(weights_bfloat16) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % 16 != 0) {
    return false;
  }
  const int m = static_cast<int>(batch);
  const int n = static_cast<int>(rows);
  const int k = static_cast<int>(columns);
  int grp = (8 << 20) / (128 * k);
  if (grp < 8) {
    grp = 8;
  } else if (grp > 48) {
    grp = 48;
  }
  const auto launch = [&]<int kWf, int kWt, int kTf, int kTt>() {
    constexpr int kBm = kWf * kTf * 16;
    constexpr int kBn = kWt * kTt * 16;
    const int blocks = ((m + kBn - 1) / kBn) * (n / kBm);
    Bfloat16PrefillWmmaKernel<kWf, kWt, kTf, kTt, 4, 2>
        <<<blocks, kWf * kWt * 32, 0, stream>>>(
            static_cast<const short*>(weights_bfloat16),
            static_cast<const short*>(inputs_bfloat16), output, m, n, k, grp);
  };
  if (m <= 16) {
    launch.template operator()<2, 1, 2, 1>();
  } else if (m <= 48) {
    launch.template operator()<2, 1, 2, 2>();
  } else if (m <= 128 && n % 128 == 0) {
    launch.template operator()<2, 2, 4, 4>();
  } else if (n % 128 == 0) {
    launch.template operator()<2, 4, 4, 4>();
  } else {
    launch.template operator()<2, 2, 2, 2>();
  }
  return true;
}

void LaunchSaveKvPrefixBf16(const float* key_cache, const float* value_cache,
                            std::uint16_t* snapshot_key,
                            std::uint16_t* snapshot_value,
                            std::size_t total_heads, std::size_t capacity,
                            std::size_t tokens, std::size_t head_dim,
                            hipStream_t stream) {
  if (total_heads == 0 || tokens == 0 || head_dim == 0 || tokens > capacity) {
    return;
  }
  const unsigned int threads = head_dim <= 128 ? 128U : 256U;
  SaveKvPrefixBf16Kernel<<<dim3(static_cast<unsigned int>(tokens),
                                static_cast<unsigned int>(total_heads)),
                           threads, 0, stream>>>(key_cache, value_cache,
                                                 snapshot_key, snapshot_value,
                                                 capacity, tokens, head_dim);
}

void LaunchRestoreKvPrefixBf16(const std::uint16_t* snapshot_key,
                               const std::uint16_t* snapshot_value,
                               float* key_cache, float* value_cache,
                               std::size_t total_heads, std::size_t capacity,
                               std::size_t snapshot_tokens,
                               std::size_t copy_tokens, std::size_t head_dim,
                               hipStream_t stream) {
  if (total_heads == 0 || copy_tokens == 0 || head_dim == 0 ||
      copy_tokens > snapshot_tokens || copy_tokens > capacity) {
    return;
  }
  const unsigned int threads = head_dim <= 128 ? 128U : 256U;
  RestoreKvPrefixBf16Kernel<<<dim3(static_cast<unsigned int>(copy_tokens),
                                   static_cast<unsigned int>(total_heads)),
                              threads, 0, stream>>>(
      snapshot_key, snapshot_value, key_cache, value_cache, capacity,
      snapshot_tokens, head_dim);
}

void LaunchBfloat16BiasToBfloat16(const float* input, const void* bias_bfloat16,
                                  void* output_bfloat16, std::size_t rows,
                                  std::size_t columns, hipStream_t stream) {
  const std::size_t count = rows * columns;
  if (count == 0) {
    return;
  }
  Bfloat16BiasToBfloat16Kernel<<<Grid(count), 256, 0, stream>>>(
      input, static_cast<const hip_bfloat16*>(bias_bfloat16),
      static_cast<hip_bfloat16*>(output_bfloat16), count, columns);
}

bool LaunchPrecomputeProjectedEmbeddings(
    const void* weights_bfloat16, const void* bias_bfloat16,
    const void* table_bfloat16, void* output_bfloat16, std::size_t vocab_size,
    std::size_t rows, std::size_t columns, hipStream_t stream) {
  if (weights_bfloat16 == nullptr || bias_bfloat16 == nullptr ||
      table_bfloat16 == nullptr || output_bfloat16 == nullptr ||
      vocab_size == 0 || rows == 0 || columns == 0 ||
      vocab_size > std::numeric_limits<std::uint32_t>::max() ||
      rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  const auto aligned = [&](std::size_t bytes) {
    return reinterpret_cast<std::uintptr_t>(weights_bfloat16) % bytes == 0 &&
           reinterpret_cast<std::uintptr_t>(table_bfloat16) % bytes == 0 &&
           (columns * sizeof(std::uint16_t)) % bytes == 0;
  };
  const std::size_t lanes = aligned(sizeof(uint4))   ? 8
                            : aligned(sizeof(uint2)) ? 4
                                                     : 0;
  if (lanes == 0) {
    return false;
  }
  constexpr std::size_t kVocabTile = 32;
  const dim3 grid(
      static_cast<unsigned int>(rows),
      static_cast<unsigned int>((vocab_size + kVocabTile - 1) / kVocabTile));
  const unsigned int block = kGemvWaves * kGemvWavefront;
  const auto packed = static_cast<std::uint32_t>(columns / lanes);
  if (lanes == 8) {
    PrecomputeProjectedEmbeddingsKernel<uint4><<<grid, block, 0, stream>>>(
        static_cast<const uint4*>(weights_bfloat16),
        static_cast<const hip_bfloat16*>(bias_bfloat16),
        static_cast<const uint4*>(table_bfloat16),
        static_cast<hip_bfloat16*>(output_bfloat16),
        static_cast<std::uint32_t>(vocab_size),
        static_cast<std::uint32_t>(rows), packed);
  } else {
    PrecomputeProjectedEmbeddingsKernel<uint2><<<grid, block, 0, stream>>>(
        static_cast<const uint2*>(weights_bfloat16),
        static_cast<const hip_bfloat16*>(bias_bfloat16),
        static_cast<const uint2*>(table_bfloat16),
        static_cast<hip_bfloat16*>(output_bfloat16),
        static_cast<std::uint32_t>(vocab_size),
        static_cast<std::uint32_t>(rows), packed);
  }
  return true;
}

void LaunchProjectedPredictorLookupIndirect(const void* table_bfloat16,
                                            const std::uint32_t* device_code,
                                            std::uint32_t vocab_size,
                                            float* output,
                                            std::size_t hidden_size,
                                            hipStream_t stream) {
  if (vocab_size == 0 || hidden_size == 0) {
    return;
  }
  ProjectedPredictorLookupIndirectKernel<<<1, 256, 0, stream>>>(
      static_cast<const hip_bfloat16*>(table_bfloat16), device_code, vocab_size,
      output, hidden_size);
}

bool LaunchSamplePredictorToken(const float* logits, std::uint32_t vocab_size,
                                bool round_bfloat16,
                                const PredictorSampleParams* params,
                                const double* uniform, std::uint32_t* out_code,
                                std::uint32_t* nonfinite_flag,
                                hipStream_t stream) {
  if (logits == nullptr || params == nullptr || uniform == nullptr ||
      out_code == nullptr || nonfinite_flag == nullptr || vocab_size == 0 ||
      vocab_size > kMaxSampleVocab) {
    return false;
  }
  SamplePredictorTokenKernel<<<1, kSampleThreads, 0, stream>>>(
      logits, vocab_size, round_bfloat16, params, uniform, out_code,
      nonfinite_flag);
  return true;
}

bool LaunchBfloat16QkNormRoPEIndirectPos(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    const std::uint32_t* device_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context, hipStream_t stream) {
  constexpr std::uint32_t kThreads = 128;
  if (num_heads == 0 || num_key_value_heads == 0 || head_dim == 0 ||
      head_dim > kThreads || head_dim % 2 != 0 || device_position == nullptr) {
    return false;
  }
  if (key_cache != nullptr && value_cache == nullptr) {
    return false;
  }
  const dim3 grid(std::max(num_heads, num_key_value_heads), 1U);
  Bfloat16QkNormRoPEIndirectPosKernel<kThreads><<<grid, kThreads, 0, stream>>>(
      query, key, value, query_weight, key_weight, num_heads,
      num_key_value_heads, head_dim, device_position, rope_theta, epsilon,
      key_cache, value_cache, layer_index, max_context);
  return true;
}

void LaunchBfloat16AttentionIndirectPos(
    const float* query, const float* key, const float* value, float* key_cache,
    float* value_cache, void* output_bfloat16, std::size_t layer,
    const std::uint32_t* device_position, std::size_t shared_capacity,
    std::size_t capacity, std::size_t heads, std::size_t kv_heads,
    std::size_t head_dim, hipStream_t stream, bool cache_written) {
  if (device_position == nullptr || shared_capacity == 0 ||
      shared_capacity > capacity || kv_heads == 0 || heads == 0 ||
      heads % kv_heads != 0 || head_dim == 0 || head_dim > 256 ||
      head_dim % 4 != 0) {
    throw std::invalid_argument(
        "unsupported Qwen3-TTS indirect attention shape");
  }
  if (!cache_written) {
    Bfloat16CacheWriteIndirectPosKernel<<<dim3(1U, kv_heads), 256, 0, stream>>>(
        key, value, key_cache, value_cache, layer, device_position, capacity,
        kv_heads, head_dim);
  }
  const auto launch = [&]<unsigned int Threads>() {
    Bfloat16AttentionIndirectPosKernel<Threads>
        <<<dim3(heads, 1U), Threads, shared_capacity * sizeof(float), stream>>>(
            query, key_cache, value_cache,
            static_cast<hip_bfloat16*>(output_bfloat16), layer, device_position,
            capacity, heads, kv_heads, head_dim);
  };
  if (shared_capacity <= 32) {
    launch.template operator()<128>();
  } else {
    launch.template operator()<256>();
  }
}

bool LaunchQuantizeBf16ToSplitQ8_0(const void* src_bfloat16,
                                   std::int8_t* dst_qs,
                                   std::uint16_t* dst_scales, std::size_t rows,
                                   std::size_t columns, hipStream_t stream) {
  if (src_bfloat16 == nullptr || dst_qs == nullptr || dst_scales == nullptr ||
      rows == 0 || columns == 0 || columns % kQuantGroupSize != 0) {
    return false;
  }
  const std::size_t total_groups = rows * (columns / kQuantGroupSize);
  const unsigned int block = kQuantWaves * kGemvWavefront;
  const unsigned int grid =
      static_cast<unsigned int>((total_groups + kQuantWaves - 1) / kQuantWaves);
  QuantizeBf16ToSplitQ8_0Kernel<<<grid, block, 0, stream>>>(
      static_cast<const hip_bfloat16*>(src_bfloat16), dst_qs,
      reinterpret_cast<__half*>(dst_scales), total_groups);
  return true;
}

bool LaunchQuantizeBf16ToSplitQ4_1(const void* src_bfloat16,
                                   std::uint8_t* dst_qs,
                                   std::uint32_t* dst_scales_mins,
                                   std::size_t rows, std::size_t columns,
                                   hipStream_t stream) {
  if (src_bfloat16 == nullptr || dst_qs == nullptr ||
      dst_scales_mins == nullptr || rows == 0 || columns == 0 ||
      columns % kQuantGroupSize != 0 ||
      reinterpret_cast<std::uintptr_t>(dst_qs) % sizeof(std::uint32_t) != 0) {
    return false;
  }
  const std::size_t total_groups = rows * (columns / kQuantGroupSize);
  const unsigned int block = kQuantWaves * kGemvWavefront;
  const unsigned int grid =
      static_cast<unsigned int>((total_groups + kQuantWaves - 1) / kQuantWaves);
  QuantizeBf16ToSplitQ4_1Kernel<<<grid, block, 0, stream>>>(
      static_cast<const hip_bfloat16*>(src_bfloat16),
      reinterpret_cast<std::uint32_t*>(dst_qs),
      reinterpret_cast<__half2*>(dst_scales_mins), total_groups);
  return true;
}

bool LaunchSplitQ8_0Gemv(const std::int8_t* qs, const std::uint16_t* scales,
                         const void* inputs_bfloat16, float* output,
                         std::size_t batch, std::size_t rows,
                         std::size_t columns, hipStream_t stream) {
  if (qs == nullptr || scales == nullptr || inputs_bfloat16 == nullptr ||
      output == nullptr || batch == 0 || batch > kGemvMaxBatch || rows == 0 ||
      columns == 0 || columns % kQuantGroupSize != 0 ||
      rows > std::numeric_limits<std::uint32_t>::max() ||
      reinterpret_cast<std::uintptr_t>(qs) % sizeof(uint4) != 0 ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % sizeof(uint4) != 0) {
    return false;
  }
  const unsigned int block = kQuantWaves * kGemvWavefront;
  const unsigned int grid =
      static_cast<unsigned int>((rows + kQuantWaves - 1) / kQuantWaves);
  const auto row_count = static_cast<std::uint32_t>(rows);
  const auto packed_halves = static_cast<std::uint32_t>(columns / 16);
  const auto launch = [&]<unsigned int kVectors>() {
    SplitQ8_0GemvKernel<kVectors>
        <<<grid, block, 0, stream>>>(reinterpret_cast<const uint4*>(qs),
                                     reinterpret_cast<const __half*>(scales),
                                     static_cast<const uint4*>(inputs_bfloat16),
                                     output, row_count, packed_halves);
  };
  switch (batch) {
    case 1:
      launch.template operator()<1>();
      return true;
    case 2:
      launch.template operator()<2>();
      return true;
    case 3:
      launch.template operator()<3>();
      return true;
    case 4:
      launch.template operator()<4>();
      return true;
    default:
      return false;
  }
}

bool LaunchSplitQ8_0GemvGrouped(const SplitQ8_0GemvGroup* groups,
                                std::size_t group_count,
                                const void* inputs_bfloat16, std::size_t batch,
                                std::size_t columns, hipStream_t stream) {
  if (groups == nullptr || group_count < 2 ||
      group_count > kBfloat16GemvMaxGroups || inputs_bfloat16 == nullptr ||
      batch == 0 || batch > kGemvMaxBatch || columns == 0 ||
      columns % kQuantGroupSize != 0 ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % sizeof(uint4) != 0) {
    return false;
  }
  std::size_t total_rows = 0;
  for (std::size_t g = 0; g < group_count; ++g) {
    if (groups[g].qs == nullptr || groups[g].scales == nullptr ||
        groups[g].output == nullptr || groups[g].rows == 0 ||
        reinterpret_cast<std::uintptr_t>(groups[g].qs) % sizeof(uint4) != 0) {
      return false;
    }
    total_rows += groups[g].rows;
  }
  if (total_rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  const unsigned int block = kQuantWaves * kGemvWavefront;
  const unsigned int grid =
      static_cast<unsigned int>((total_rows + kQuantWaves - 1) / kQuantWaves);
  const auto packed_halves = static_cast<std::uint32_t>(columns / 16);
  const auto launch = [&]<unsigned int kGroups, unsigned int kVectors>() {
    SplitQ8_0GroupedArgs<kGroups> args{};
    std::uint32_t offset = 0;
    for (unsigned int g = 0; g < kGroups; ++g) {
      args.qs[g] = reinterpret_cast<const uint4*>(groups[g].qs);
      args.scales[g] = reinterpret_cast<const __half*>(groups[g].scales);
      args.outputs[g] = groups[g].output;
      args.rows[g] = static_cast<std::uint32_t>(groups[g].rows);
      offset += args.rows[g];
      args.row_end[g] = offset;
    }
    SplitQ8_0GemvGroupedKernel<kGroups, kVectors><<<grid, block, 0, stream>>>(
        args, static_cast<const uint4*>(inputs_bfloat16), packed_halves);
  };
  const auto dispatch_vectors = [&]<unsigned int kGroups>() {
    switch (batch) {
      case 1:
        launch.template operator()<kGroups, 1>();
        return true;
      case 2:
        launch.template operator()<kGroups, 2>();
        return true;
      case 3:
        launch.template operator()<kGroups, 3>();
        return true;
      case 4:
        launch.template operator()<kGroups, 4>();
        return true;
      default:
        return false;
    }
  };
  return group_count == 2 ? dispatch_vectors.template operator()<2>()
                          : dispatch_vectors.template operator()<3>();
}

bool LaunchSplitQ4_1Gemv(const std::uint8_t* qs,
                         const std::uint32_t* scales_mins,
                         const void* inputs_bfloat16, float* output,
                         std::size_t batch, std::size_t rows,
                         std::size_t columns, hipStream_t stream) {
  if (qs == nullptr || scales_mins == nullptr || inputs_bfloat16 == nullptr ||
      output == nullptr || batch == 0 || batch > kGemvMaxBatch || rows == 0 ||
      columns == 0 || columns % kQuantGroupSize != 0 ||
      rows > std::numeric_limits<std::uint32_t>::max() ||
      reinterpret_cast<std::uintptr_t>(qs) % sizeof(uint4) != 0 ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % sizeof(uint4) != 0) {
    return false;
  }
  const unsigned int block = kQuantWaves * kGemvWavefront;
  const unsigned int grid =
      static_cast<unsigned int>((rows + kQuantWaves - 1) / kQuantWaves);
  const auto row_count = static_cast<std::uint32_t>(rows);
  const auto groups_per_row =
      static_cast<std::uint32_t>(columns / kQuantGroupSize);
  const auto launch = [&]<unsigned int kVectors>() {
    SplitQ4_1GemvKernel<kVectors><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint4*>(qs),
        reinterpret_cast<const __half2*>(scales_mins),
        static_cast<const uint4*>(inputs_bfloat16), output, row_count,
        groups_per_row);
  };
  switch (batch) {
    case 1:
      launch.template operator()<1>();
      return true;
    case 2:
      launch.template operator()<2>();
      return true;
    case 3:
      launch.template operator()<3>();
      return true;
    case 4:
      launch.template operator()<4>();
      return true;
    default:
      return false;
  }
}

bool LaunchSplitQ4_1GemvGrouped(const SplitQ4_1GemvGroup* groups,
                                std::size_t group_count,
                                const void* inputs_bfloat16, std::size_t batch,
                                std::size_t columns, hipStream_t stream) {
  if (groups == nullptr || group_count < 2 ||
      group_count > kBfloat16GemvMaxGroups || inputs_bfloat16 == nullptr ||
      batch == 0 || batch > kGemvMaxBatch || columns == 0 ||
      columns % kQuantGroupSize != 0 ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % sizeof(uint4) != 0) {
    return false;
  }
  std::size_t total_rows = 0;
  for (std::size_t g = 0; g < group_count; ++g) {
    if (groups[g].qs == nullptr || groups[g].scales_mins == nullptr ||
        groups[g].output == nullptr || groups[g].rows == 0 ||
        reinterpret_cast<std::uintptr_t>(groups[g].qs) % sizeof(uint4) != 0) {
      return false;
    }
    total_rows += groups[g].rows;
  }
  if (total_rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  const unsigned int block = kQuantWaves * kGemvWavefront;
  const unsigned int grid =
      static_cast<unsigned int>((total_rows + kQuantWaves - 1) / kQuantWaves);
  const auto groups_per_row =
      static_cast<std::uint32_t>(columns / kQuantGroupSize);
  const auto launch = [&]<unsigned int kGroups, unsigned int kVectors>() {
    SplitQ4_1GroupedArgs<kGroups> args{};
    std::uint32_t offset = 0;
    for (unsigned int g = 0; g < kGroups; ++g) {
      args.qs[g] = reinterpret_cast<const uint4*>(groups[g].qs);
      args.scales_mins[g] =
          reinterpret_cast<const __half2*>(groups[g].scales_mins);
      args.outputs[g] = groups[g].output;
      args.rows[g] = static_cast<std::uint32_t>(groups[g].rows);
      offset += args.rows[g];
      args.row_end[g] = offset;
    }
    SplitQ4_1GemvGroupedKernel<kGroups, kVectors><<<grid, block, 0, stream>>>(
        args, static_cast<const uint4*>(inputs_bfloat16), groups_per_row);
  };
  const auto dispatch_vectors = [&]<unsigned int kGroups>() {
    switch (batch) {
      case 1:
        launch.template operator()<kGroups, 1>();
        return true;
      case 2:
        launch.template operator()<kGroups, 2>();
        return true;
      case 3:
        launch.template operator()<kGroups, 3>();
        return true;
      case 4:
        launch.template operator()<kGroups, 4>();
        return true;
      default:
        return false;
    }
  };
  return group_count == 2 ? dispatch_vectors.template operator()<2>()
                          : dispatch_vectors.template operator()<3>();
}

bool LaunchSplitQ8_0GemvSwiGlu(const std::int8_t* gate_qs,
                               const std::uint16_t* gate_scales,
                               const std::int8_t* up_qs,
                               const std::uint16_t* up_scales,
                               const void* inputs_bfloat16,
                               void* output_bfloat16, std::size_t batch,
                               std::size_t rows, std::size_t columns,
                               hipStream_t stream) {
  if (gate_qs == nullptr || gate_scales == nullptr || up_qs == nullptr ||
      up_scales == nullptr || inputs_bfloat16 == nullptr ||
      output_bfloat16 == nullptr || inputs_bfloat16 == output_bfloat16 ||
      batch == 0 || batch > kGemvMaxBatch || rows == 0 || columns == 0 ||
      columns % kQuantGroupSize != 0 ||
      rows > std::numeric_limits<std::uint32_t>::max() ||
      reinterpret_cast<std::uintptr_t>(gate_qs) % sizeof(uint4) != 0 ||
      reinterpret_cast<std::uintptr_t>(up_qs) % sizeof(uint4) != 0 ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % sizeof(uint4) != 0) {
    return false;
  }
  const unsigned int block = kQuantWaves * kGemvWavefront;
  const unsigned int grid =
      static_cast<unsigned int>((rows + kQuantWaves - 1) / kQuantWaves);
  const auto row_count = static_cast<std::uint32_t>(rows);
  const auto packed_halves = static_cast<std::uint32_t>(columns / 16);
  const auto launch = [&]<unsigned int kVectors>() {
    SplitQ8_0GemvSwiGluKernel<kVectors><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint4*>(gate_qs),
        reinterpret_cast<const __half*>(gate_scales),
        reinterpret_cast<const uint4*>(up_qs),
        reinterpret_cast<const __half*>(up_scales),
        static_cast<const uint4*>(inputs_bfloat16),
        static_cast<hip_bfloat16*>(output_bfloat16), row_count, packed_halves);
  };
  switch (batch) {
    case 1:
      launch.template operator()<1>();
      return true;
    case 2:
      launch.template operator()<2>();
      return true;
    case 3:
      launch.template operator()<3>();
      return true;
    case 4:
      launch.template operator()<4>();
      return true;
    default:
      return false;
  }
}

bool LaunchSplitQ4_1GemvSwiGlu(const std::uint8_t* gate_qs,
                               const std::uint32_t* gate_scales_mins,
                               const std::uint8_t* up_qs,
                               const std::uint32_t* up_scales_mins,
                               const void* inputs_bfloat16,
                               void* output_bfloat16, std::size_t batch,
                               std::size_t rows, std::size_t columns,
                               hipStream_t stream) {
  if (gate_qs == nullptr || gate_scales_mins == nullptr || up_qs == nullptr ||
      up_scales_mins == nullptr || inputs_bfloat16 == nullptr ||
      output_bfloat16 == nullptr || inputs_bfloat16 == output_bfloat16 ||
      batch == 0 || batch > kGemvMaxBatch || rows == 0 || columns == 0 ||
      columns % kQuantGroupSize != 0 ||
      rows > std::numeric_limits<std::uint32_t>::max() ||
      reinterpret_cast<std::uintptr_t>(gate_qs) % sizeof(uint4) != 0 ||
      reinterpret_cast<std::uintptr_t>(up_qs) % sizeof(uint4) != 0 ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % sizeof(uint4) != 0) {
    return false;
  }
  const unsigned int block = kQuantWaves * kGemvWavefront;
  const unsigned int grid =
      static_cast<unsigned int>((rows + kQuantWaves - 1) / kQuantWaves);
  const auto row_count = static_cast<std::uint32_t>(rows);
  const auto groups_per_row =
      static_cast<std::uint32_t>(columns / kQuantGroupSize);
  const auto launch = [&]<unsigned int kVectors>() {
    SplitQ4_1GemvSwiGluKernel<kVectors><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint4*>(gate_qs),
        reinterpret_cast<const __half2*>(gate_scales_mins),
        reinterpret_cast<const uint4*>(up_qs),
        reinterpret_cast<const __half2*>(up_scales_mins),
        static_cast<const uint4*>(inputs_bfloat16),
        static_cast<hip_bfloat16*>(output_bfloat16), row_count, groups_per_row);
  };
  switch (batch) {
    case 1:
      launch.template operator()<1>();
      return true;
    case 2:
      launch.template operator()<2>();
      return true;
    case 3:
      launch.template operator()<3>();
      return true;
    case 4:
      launch.template operator()<4>();
      return true;
    default:
      return false;
  }
}

bool LaunchBfloat16GemvSwiGlu(const void* gate_weights_bfloat16,
                              const void* up_weights_bfloat16,
                              const void* inputs_bfloat16,
                              void* output_bfloat16, std::size_t batch,
                              std::size_t rows, std::size_t columns,
                              hipStream_t stream) {
  if (gate_weights_bfloat16 == nullptr || up_weights_bfloat16 == nullptr ||
      inputs_bfloat16 == nullptr || output_bfloat16 == nullptr ||
      inputs_bfloat16 == output_bfloat16 || batch == 0 ||
      batch > kGemvMaxBatch || rows == 0 || columns == 0 ||
      rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  const auto aligned = [&](std::size_t bytes) {
    return reinterpret_cast<std::uintptr_t>(gate_weights_bfloat16) % bytes ==
               0 &&
           reinterpret_cast<std::uintptr_t>(up_weights_bfloat16) % bytes ==
               0 &&
           reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % bytes == 0 &&
           (columns * sizeof(std::uint16_t)) % bytes == 0;
  };
  const std::size_t lanes = aligned(sizeof(uint4))   ? 8
                            : aligned(sizeof(uint2)) ? 4
                                                     : 0;
  if (lanes == 0) {
    return false;
  }
  const unsigned int block = kGemvWaves * kGemvWavefront;
  const auto grid = static_cast<unsigned int>(rows);
  const auto row_count = static_cast<std::uint32_t>(rows);
  const auto packed = static_cast<std::uint32_t>(columns / lanes);

  const auto launch = [&]<unsigned int kVectors>() {
    if (lanes == 8) {
      Bfloat16GemvSwiGluKernel<uint4, kVectors><<<grid, block, 0, stream>>>(
          static_cast<const uint4*>(gate_weights_bfloat16),
          static_cast<const uint4*>(up_weights_bfloat16),
          static_cast<const uint4*>(inputs_bfloat16),
          static_cast<hip_bfloat16*>(output_bfloat16), packed, row_count);
    } else {
      Bfloat16GemvSwiGluKernel<uint2, kVectors><<<grid, block, 0, stream>>>(
          static_cast<const uint2*>(gate_weights_bfloat16),
          static_cast<const uint2*>(up_weights_bfloat16),
          static_cast<const uint2*>(inputs_bfloat16),
          static_cast<hip_bfloat16*>(output_bfloat16), packed, row_count);
    }
  };
  switch (batch) {
    case 1:
      launch.operator()<1>();
      return true;
    case 2:
      launch.operator()<2>();
      return true;
    case 3:
      launch.operator()<3>();
      return true;
    case 4:
      launch.operator()<4>();
      return true;
    default:
      return false;
  }
}

}  // namespace gufo::models::qwen3_tts::hip

#endif  // defined(ENGINE_ENABLE_HIP)
