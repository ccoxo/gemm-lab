#include "quant.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mini_llm {

static bool g_q8_use_simd = true;

void set_q8_use_simd(bool use_simd) {
    g_q8_use_simd = use_simd;
}

const char* q8_backend_name() {
    if (!g_q8_use_simd) return "q8_scalar";
#if defined(__ARM_FEATURE_DOTPROD)
    return "q8_sdot";
#elif defined(__AVX2__)
    return "q8_avx2";
#else
    return "q8_scalar_fallback";
#endif
}

// 量化激活值
void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int64_t n) {
    assert(src != nullptr && dst != nullptr);
    assert(n > 0 && n % kQ8GroupSize == 0);

    const int64_t n_blocks = n / kQ8GroupSize;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const float* s = src + b * kQ8GroupSize;   // 第 b 块的源数据
        BlockQ8_0& d = dst[b];                     // 第 b 个输出块

        // 1. 求该块绝对值最大值
        float max_w = 0.0f;
        for (int j = 0; j < kQ8GroupSize; ++j) {
            max_w = std::max(max_w, std::abs(s[j]));
        }

        // 2. 全零块：scale = 0，qs 全 0（避免除零产生 NaN）
        if (max_w == 0.0f) {
            d.scale = 0.0f;
            for (int j = 0; j < kQ8GroupSize; ++j) {
                d.qs[j] = 0;
            }
            continue;
        }

        // 3. 对称量化：映射到 [-127, 127]
        const float scale = max_w / 127.0f;
        const float inv_scale = 1.0f / scale;      // 循环外算倒数，循环内只乘
        d.scale = scale;
        for (int j = 0; j < kQ8GroupSize; ++j) {
            int v = static_cast<int>(std::lround(s[j] * inv_scale));
            v = std::max(-127, std::min(127, v));  // clamp 防舍入越界
            d.qs[j] = static_cast<int8_t>(v);
        }
    }
}

void dequantize_row_q8_0(const BlockQ8_0* src, float* dst, int64_t n) {
    assert(src != nullptr && dst != nullptr);
    assert(n > 0 && n % kQ8GroupSize == 0);

    const int64_t n_blocks = n / kQ8GroupSize;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const float s = src[b].scale;
        const int8_t* qs = src[b].qs;
        float* out = dst + b * kQ8GroupSize;
        for (int64_t j = 0; j < kQ8GroupSize; ++j) {
            out[j] = static_cast<float>(qs[j]) * s;
        }
    }
}

float dot_q8_0_scalar(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n_blocks) {
    float sum = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
        int32_t isum = 0;
        const int8_t* wq = w[b].qs;
        const int8_t* xq = x[b].qs;
        for (int64_t j = 0; j < kQ8GroupSize; ++j) {
            isum += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(xq[j]);
        }
        sum += static_cast<float>(isum) * w[b].scale * x[b].scale;
    }
    return sum;
}

#if defined(__ARM_FEATURE_DOTPROD)
static inline float dot_q8_0_neon_sdot(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n_blocks) {
    // TODO(任务 2 - ARMv8.2 asimddp 杀手锏！):
    // 用 vdotq_s32 一条指令完成 16 组 int8 × int8 乘加（32 元素只需 2 条 sdot！）
    // 对每个 block b = 0 .. n_blocks - 1：
    //   1. int32x4_t acc = vdupq_n_s32(0);
    //   2. acc = vdotq_s32(acc, vld1q_s8(w[b].qs),      vld1q_s8(x[b].qs));
    //   3. acc = vdotq_s32(acc, vld1q_s8(w[b].qs + 16), vld1q_s8(x[b].qs + 16));
    //   4. int32_t isum = vaddvq_s32(acc);
    //   5. sum += static_cast<float>(isum) * w[b].scale * x[b].scale;
    float sum = 0.0f;
    for (int64_t i = 0; i < n_blocks; ++i) {
        int32x4_t acc = vdupq_n_s32(0);
        const int8x16_t w0 = vld1q_s8(w[i].qs);
        const int8x16_t w1 = vld1q_s8(w[i].qs + 16);
        const int8x16_t x0 = vld1q_s8(x[i].qs);
        const int8x16_t x1 = vld1q_s8(x[i].qs + 16);
        acc = vdotq_s32(acc, w0, x0);
        acc = vdotq_s32(acc, w1, x1);
        const int32_t isum = vaddvq_s32(acc);
        sum += static_cast<float>(isum) * w[i].scale * x[i].scale;
    }
    return sum;
}
#elif defined(__AVX2__)
static inline float dot_q8_0_avx2(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n_blocks) {
    // AVX2 无原生 signed int8 dot (VNNI)，用 cvtepi8_epi16 + madd_epi16 无溢出精确算 32 元素点积
    float sum = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const __m128i w0_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[b].qs));
        const __m128i w1_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[b].qs + 16));
        const __m128i x0_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b].qs));
        const __m128i x1_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b].qs + 16));

        const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w0_8), _mm256_cvtepi8_epi16(x0_8));
        const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w1_8), _mm256_cvtepi8_epi16(x1_8));
        const __m256i acc = _mm256_add_epi32(p0, p1);

        // 水平求和 8 个 int32
        const __m128i hi = _mm256_extracti128_si256(acc, 1);
        const __m128i lo = _mm256_castsi256_si128(acc);
        __m128i s4 = _mm_add_epi32(lo, hi);
        __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
        __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
        const int32_t isum = _mm_cvtsi128_si32(s1);

        sum += static_cast<float>(isum) * w[b].scale * x[b].scale;
    }
    return sum;
}
#endif

float dot_q8_0_simd(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n_blocks) {
    if (!g_q8_use_simd) {
        return dot_q8_0_scalar(w, x, n_blocks);
    }
#if defined(__ARM_FEATURE_DOTPROD)
    return dot_q8_0_neon_sdot(w, x, n_blocks);
#elif defined(__AVX2__)
    return dot_q8_0_avx2(w, x, n_blocks);
#else
    return dot_q8_0_scalar(w, x, n_blocks);
#endif
}

void gemv_q8_0(const Tensor& w_q8, const Tensor& x, Tensor& out, int num_threads) {
    assert(w_q8.ndim == 2 && x.ndim == 1 && out.ndim == 1);
    assert(w_q8.dtype == DType::INT8 && x.dtype == DType::FP32 && out.dtype == DType::FP32);
    assert(w_q8.data != nullptr && x.data != nullptr && out.data != nullptr);

    const int64_t out_dim = w_q8.shape[0];
    const int64_t in_dim = w_q8.shape[1];
    assert(out_dim > 0 && in_dim > 0 && in_dim % kQ8GroupSize == 0);
    assert(x.shape[0] == in_dim && out.shape[0] == out_dim);
    assert(out.data != x.data && out.data != w_q8.data);

    const int64_t n_blocks = in_dim / kQ8GroupSize;

    // 复用 thread_local 缓冲，避免每次 gemv_q8_0 触发 malloc
    thread_local std::vector<BlockQ8_0> x_q8;
    x_q8.resize(static_cast<size_t>(n_blocks));
    quantize_row_q8_0(x.ptr<float>(), x_q8.data(), in_dim);

    const BlockQ8_0* wp = static_cast<const BlockQ8_0*>(w_q8.data);
    const BlockQ8_0* xqp = x_q8.data();
    float* op = out.ptr<float>();

    #pragma omp parallel for schedule(static) num_threads(num_threads) if(num_threads > 1 && out_dim >= 64)
    for (int64_t r = 0; r < out_dim; ++r) {
        op[r] = dot_q8_0_simd(wp + r * n_blocks, xqp, n_blocks);
    }
}

} // namespace mini_llm
