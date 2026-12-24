#include "ops.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mini_llm {

static bool g_gemv_use_simd = true;
static int g_gemv_num_threads = 1;

void set_gemv_config(bool use_simd, int num_threads) {
    g_gemv_use_simd = use_simd;
    g_gemv_num_threads = (num_threads >= 1) ? num_threads : 1;
}

const char* gemv_backend_name() {
    if (!g_gemv_use_simd) return "scalar";
#if defined(__ARM_NEON)
    return "neon_f32";
#elif defined(__AVX2__) && defined(__FMA__)
    return "avx2_fma";
#else
    return "scalar_fallback";
#endif
}

int gemv_num_threads() {
    return g_gemv_num_threads;
}

static inline float dot_f32_scalar(const float* w, const float* x, int64_t n) {
    float acc = 0.0f;
    for (int64_t c = 0; c < n; ++c) {
        acc += w[c] * x[c];
    }
    return acc;
}

#if defined(__ARM_NEON)
static inline float dot_f32_neon(const float* w, const float* x, int64_t n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i),      vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4),  vld1q_f32(x + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(w + i + 8),  vld1q_f32(x + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));

    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(w + i), vld1q_f32(x + i));
    }

    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) {
        sum += w[i] * x[i];
    }
    return sum;
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline float dot_f32_avx2(const float* w, const float* x, int64_t n) {
    // 4 组独立累加器打破 FMA 延迟链（每轮 32 个 float）
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),      _mm256_loadu_ps(x + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8),  _mm256_loadu_ps(x + i + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16), _mm256_loadu_ps(x + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24), _mm256_loadu_ps(x + i + 24), acc3);
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc);
    }

    // 256-bit 水平求和
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sum4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum4);
    __m128 sum2 = _mm_add_ps(sum4, shuf);
    shuf = _mm_movehl_ps(shuf, sum2);
    float sum = _mm_cvtss_f32(_mm_add_ss(sum2, shuf));

    for (; i < n; ++i) {
        sum += w[i] * x[i];
    }
    return sum;
}
#endif

static inline float dot_f32_dispatch(const float* w, const float* x, int64_t n) {
    if (!g_gemv_use_simd) {
        return dot_f32_scalar(w, x, n);
    }
#if defined(__ARM_NEON)
    return dot_f32_neon(w, x, n);
#elif defined(__AVX2__) && defined(__FMA__)
    return dot_f32_avx2(w, x, n);
#else
    return dot_f32_scalar(w, x, n);
#endif
}

void rmsnorm_f32(const Tensor& x, const Tensor& weight, Tensor& out, float eps) {
    // 步骤：
    //   1. assert 校验：三者都是 1D、FP32、指针非空、长度 n > 0 且一致
    //   2. 第一遍遍历 x，累加平方和 sum_sq
    //   3. 计算 inv_rms = 1.0f / std::sqrt(sum_sq / n + eps)
    //   4. 第二遍遍历，写 out[i] = x[i] * inv_rms * weight[i]
    assert((x.ndim == 1) && (weight.ndim == 1) && (out.ndim == 1));
    assert(x.numel() > 0 && out.numel() == weight.numel() && x.numel() == weight.numel());
    assert(x.dtype == DType::FP32 && weight.dtype == DType::FP32 && out.dtype == DType::FP32);
    assert(x.data != nullptr && weight.data != nullptr && out.data != nullptr);
    int64_t n = x.numel();
    
    const float* xp = x.ptr<float>();
    const float* wp = weight.ptr<float>();
    float* op = out.ptr<float>();

    float sum_sq = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        sum_sq += xp[i] * xp[i];
    }
    float inv_rms_x = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    for (int64_t i = 0; i < n; ++i) {
        op[i] = xp[i] * inv_rms_x * wp[i];
    }
}

void gemv_f32(const Tensor& w, const Tensor& x, Tensor& out) {
    // 步骤：
    //   1. assert 校验：
    //      - w 是 2D，x 和 out 是 1D  (outdim, indim) * (indim, 1)
    //      - 三者 dtype 都是 DType::FP32，data 都非空
    //      - out_dim = w.shape[0] > 0，in_dim = w.shape[1] > 0
    //      - x.shape[0] == in_dim，out.shape[0] == out_dim
    //      - out.data != x.data && out.data != w.data（防原地覆盖）
    //   2. 外层循环 r = 0..out_dim-1：
    //      - 拿第 r 行指针（可以用 w.row(r).ptr<float>()，也可以直接 wp + r * in_dim）
    //      - 内层循环 c = 0..in_dim-1 累加 acc += w_row[c] * xp[c]
    //      - 写入 op[r] = acc
    assert(w.ndim == 2 && x.ndim == 1 && out.ndim == 1);
    assert(w.dtype == DType::FP32 && w.dtype == x.dtype && x.dtype == out.dtype);
    assert(w.data != nullptr && x.data != nullptr && out.data != nullptr);
    assert(w.shape[0] > 0 && w.shape[1] > 0);
    assert(x.shape[0] == w.shape[1] && out.shape[0] == w.shape[0]);
    assert(out.data != x.data && out.data != w.data);
    int64_t out_dim = w.shape[0];
    int64_t in_dim = w.shape[1];
    const float* wp = w.ptr<float>();
    const float* xp = x.ptr<float>();
    float* op = out.ptr<float>();

    #pragma omp parallel for schedule(static) num_threads(g_gemv_num_threads) if(g_gemv_num_threads > 1 && out_dim >= 64)
    for (int64_t r = 0; r < out_dim; ++r) {
        op[r] = dot_f32_dispatch(wp + r * in_dim, xp, in_dim);
    }
}

void gemm_f32(const Tensor& w, const Tensor& x, Tensor& out) {
    // w @ x = out  (m, k) @ (k, n) = (m, n)
    int m = out.shape[0], n = out.shape[1], k = w.shape[1];
    assert(w.shape[0] == out.shape[0] && w.shape[1] == x.shape[0] && x.shape[1] == out.shape[1]);
    assert(w.data != nullptr && x.data != nullptr && out.data != nullptr);
    assert(w.data != x.data && w.data != out.data && x.data != out.data);
    assert(w.ndim == 2 && x.ndim == 2 && out.ndim == 2);
    assert(m > 0 && n > 0 && k > 0);
    assert(w.dtype == DType::FP32 && x.dtype == DType::FP32 && out.dtype == DType::FP32);
    const float* wp = w.ptr<float>();
    const float* xp = x.ptr<float>();
    float* op = out.ptr<float>();
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float acc = 0;
            // 计算 out[i, j] 为 w 的第 i 行和 x 的第 j 列
            for (int kk = 0; kk < k; ++kk) {
                acc += wp[i*k +kk] * xp[kk*n+j];
            }
            op[i*n+j] = acc;
        }
    }
}

void softmax_f32(const Tensor& x, Tensor& out) {
    assert(x.ndim == 1 && out.ndim == 1);
    assert(x.dtype == DType::FP32 && out.dtype == DType::FP32);
    assert(x.data != nullptr && out.data != nullptr);
    const int64_t n = x.numel();
    assert(n > 0 && out.numel() == n);

    const float* xp = x.ptr<float>();
    float* op = out.ptr<float>();

    // 第一遍：找最大值，防止 exp 溢出
    float max_x = xp[0];
    for (int64_t i = 1; i < n; ++i) {
        if (xp[i] > max_x) {
            max_x = xp[i];
        }
    }

    // 第二遍：exp(x[i] - max_x) 写入 out 并累加
    // 原地安全：每一轮先读 xp[i] 再写 op[i]，且第一遍已结束
    float sum_exp = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float e = std::exp(xp[i] - max_x);
        op[i] = e;
        sum_exp += e;
    }

    // 第三遍：归一化
    const float inv_sum = 1.0f / sum_exp;
    for (int64_t i = 0; i < n; ++i) {
        op[i] *= inv_sum;
    }
}

void swiglu_f32(const Tensor& gate, const Tensor& up, Tensor& out) {
    assert(gate.ndim == 1 && up.ndim == 1 && out.ndim == 1);
    assert(gate.dtype == DType::FP32 && up.dtype == DType::FP32 && out.dtype == DType::FP32);
    assert(gate.data != nullptr && up.data != nullptr && out.data != nullptr);
    const int64_t n = gate.numel();
    assert(n > 0 && up.numel() == n && out.numel() == n);
    assert(gate.data != up.data);

    const float* gp = gate.ptr<float>();
    const float* up_ptr = up.ptr<float>();
    float* op = out.ptr<float>();

    for (int64_t i = 0; i < n; ++i) {
        const float g = gp[i];
        const float u = up_ptr[i];
        const float silu = g / (1.0f + std::exp(-g));
        op[i] = silu * u;
    }
}

void rope_f32(Tensor& x, int64_t pos, float theta) {
    assert(x.ndim == 2 && x.dtype == DType::FP32 && x.data != nullptr);
    const int64_t n_heads = x.shape[0];
    const int64_t head_dim = x.shape[1];
    assert(n_heads > 0 && head_dim > 0 && head_dim % 2 == 0);
    assert(pos >= 0 && theta > 0.0f);

    const int64_t half = head_dim / 2;

    // 预计算每个频率对的 cos/sin（与 head 无关，所有 head 共用）
    std::vector<float> cos_t(static_cast<size_t>(half));
    std::vector<float> sin_t(static_cast<size_t>(half));
    for (int64_t i = 0; i < half; ++i) {
        const double inv_freq = 1.0 / std::pow(static_cast<double>(theta),
                                               static_cast<double>(2 * i) / static_cast<double>(head_dim));
        const double angle = static_cast<double>(pos) * inv_freq;
        cos_t[i] = static_cast<float>(std::cos(angle));
        sin_t[i] = static_cast<float>(std::sin(angle));
    }

    // 对每个 head 的 (i, i + half) 做 2D 旋转（原地，先用局部变量保存 x0/x1）
    float* xp = x.ptr<float>();
    for (int64_t h = 0; h < n_heads; ++h) {
        float* xh = xp + h * head_dim;
        for (int64_t i = 0; i < half; ++i) {
            const float x0 = xh[i];
            const float x1 = xh[i + half];
            const float c = cos_t[i];
            const float s = sin_t[i];
            xh[i]        = x0 * c - x1 * s;
            xh[i + half] = x0 * s + x1 * c;
        }
    }
}

void add_f32(const Tensor& a, const Tensor& b, Tensor& out) {
    // 校验：三者 1D、FP32、data 非空、n > 0 且长度一致（允许 out == a 或 out == b）
    assert(a.ndim == 1 && b.ndim == 1 && out.ndim == 1);
    assert(a.dtype == DType::FP32 && b.dtype == DType::FP32 && out.dtype == DType::FP32);
    assert(a.data != nullptr && b.data != nullptr && out.data != nullptr);
    assert(a.numel() == b.numel() && b.numel() == out.numel() && a.numel() > 0);
    int n = a.numel();
    const float* ap = a.ptr<float>();
    const float* bp = b.ptr<float>();
    float* op = out.ptr<float>();
    for (int i = 0; i < n; ++i) {
        op[i] = ap[i] + bp[i];
    }
}

static inline void axpy_f32_scalar(float* out, const float* v, float w, int64_t n) {
    for (int64_t d = 0; d < n; ++d) {
        out[d] += w * v[d];
    }
}

#if defined(__ARM_NEON)
static inline void axpy_f32_neon(float* out, const float* v, float w, int64_t n) {
    int64_t d = 0;
    const float32x4_t wv = vdupq_n_f32(w);
    for (; d + 16 <= n; d += 16) {
        float32x4_t acc0 = vld1q_f32(out + d);
        float32x4_t acc1 = vld1q_f32(out + d + 4);
        float32x4_t acc2 = vld1q_f32(out + d + 8);
        float32x4_t acc3 = vld1q_f32(out + d + 12);
        acc0 = vfmaq_f32(acc0, vld1q_f32(v + d),      wv);
        acc1 = vfmaq_f32(acc1, vld1q_f32(v + d + 4),  wv);
        acc2 = vfmaq_f32(acc2, vld1q_f32(v + d + 8),  wv);
        acc3 = vfmaq_f32(acc3, vld1q_f32(v + d + 12), wv);
        vst1q_f32(out + d,      acc0);
        vst1q_f32(out + d + 4,  acc1);
        vst1q_f32(out + d + 8,  acc2);
        vst1q_f32(out + d + 12, acc3);
    }
    for (; d + 4 <= n; d += 4) {
        const float32x4_t acc = vld1q_f32(out + d);
        vst1q_f32(out + d, vfmaq_f32(acc, vld1q_f32(v + d), wv));
    }
    for (; d < n; ++d) {
        out[d] += w * v[d];
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline void axpy_f32_avx2(float* out, const float* v, float w, int64_t n) {
    const __m256 wv = _mm256_set1_ps(w);
    int64_t d = 0;
    for (; d + 16 <= n; d += 16) {
        __m256 o0 = _mm256_loadu_ps(out + d);
        __m256 o1 = _mm256_loadu_ps(out + d + 8);
        o0 = _mm256_fmadd_ps(_mm256_loadu_ps(v + d),     wv, o0);
        o1 = _mm256_fmadd_ps(_mm256_loadu_ps(v + d + 8), wv, o1);
        _mm256_storeu_ps(out + d,     o0);
        _mm256_storeu_ps(out + d + 8, o1);
    }
    for (; d + 8 <= n; d += 8) {
        __m256 o = _mm256_loadu_ps(out + d);
        o = _mm256_fmadd_ps(_mm256_loadu_ps(v + d), wv, o);
        _mm256_storeu_ps(out + d, o);
    }
    for (; d < n; ++d) {
        out[d] += w * v[d];
    }
}
#endif

static inline void axpy_f32_dispatch(float* out, const float* v, float w, int64_t n) {
    if (!g_gemv_use_simd) {
        axpy_f32_scalar(out, v, w, n);
        return;
    }
#if defined(__ARM_NEON)
    axpy_f32_neon(out, v, w, n);
#elif defined(__AVX2__) && defined(__FMA__)
    axpy_f32_avx2(out, v, w, n);
#else
    axpy_f32_scalar(out, v, w, n);
#endif
}

void attention_decode_f32(const Tensor& q,
                          const Tensor& k_cache,
                          const Tensor& v_cache,
                          int64_t pos,
                          Tensor& out,
                          Tensor& scores_buf) {
    assert(q.ndim == 2 && out.ndim == 2 && k_cache.ndim == 2 && v_cache.ndim == 2);
    assert(scores_buf.ndim == 1);
    assert(q.dtype == DType::FP32 && out.dtype == DType::FP32 &&
           k_cache.dtype == DType::FP32 && v_cache.dtype == DType::FP32 &&
           scores_buf.dtype == DType::FP32);
    assert(q.data != nullptr && out.data != nullptr && k_cache.data != nullptr &&
           v_cache.data != nullptr && scores_buf.data != nullptr);

    const int64_t n_heads = q.shape[0];
    const int64_t head_dim = q.shape[1];
    assert(n_heads > 0 && head_dim > 0);
    assert(out.shape[0] == n_heads && out.shape[1] == head_dim);
    assert(out.data != q.data);

    const int64_t max_seq_len = k_cache.shape[0];
    const int64_t kv_dim = k_cache.shape[1];
    assert(v_cache.shape[0] == max_seq_len && v_cache.shape[1] == kv_dim);
    assert(pos >= 0 && pos < max_seq_len);
    const int64_t seq_len = pos + 1;
    assert(scores_buf.numel() >= seq_len);

    assert(kv_dim > 0 && kv_dim % head_dim == 0);
    const int64_t n_kv_heads = kv_dim / head_dim;
    assert(n_kv_heads > 0 && n_heads % n_kv_heads == 0);
    const int64_t group_size = n_heads / n_kv_heads;

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float* qp = q.ptr<float>();
    const float* kp = k_cache.ptr<float>();
    const float* vp = v_cache.ptr<float>();
    float* op = out.ptr<float>();
    const bool use_parallel = (g_gemv_num_threads > 1 && seq_len >= 64);

    // 关键并发安全点：多线程并行不同 head 时，不能共享同一个 scores_buf！
    // 每个线程复用各自的 thread_local 工作区，既无数据竞争又零热路径 malloc。
    #pragma omp parallel for schedule(static) num_threads(g_gemv_num_threads) if(use_parallel)
    for (int64_t h = 0; h < n_heads; ++h) {
        float* scores = nullptr;
        if (use_parallel) {
            thread_local std::vector<float> tls_scores;
            if (static_cast<int64_t>(tls_scores.size()) < seq_len) {
                tls_scores.resize(static_cast<size_t>(seq_len));
            }
            scores = tls_scores.data();
        } else {
            scores = scores_buf.ptr<float>();
        }

        const int64_t kv_h = h / group_size;
        const float* qh = qp + h * head_dim;

        // a) scores[t] = dot(q[h], k_cache[t, kv_h]) / sqrt(head_dim)
        for (int64_t t = 0; t < seq_len; ++t) {
            const float* kh = kp + t * kv_dim + kv_h * head_dim;
            scores[t] = dot_f32_dispatch(qh, kh, head_dim) * scale;
        }

        // b) 原地 Softmax
        Tensor score_view = Tensor::from_1d(scores, seq_len, DType::FP32);
        softmax_f32(score_view, score_view);

        // c) out[h] = sum_t scores[t] * v_cache[t, kv_h]（向量化 axpy）
        float* oh = op + h * head_dim;
        std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));
        for (int64_t t = 0; t < seq_len; ++t) {
            const float* vh = vp + t * kv_dim + kv_h * head_dim;
            axpy_f32_dispatch(oh, vh, scores[t], head_dim);
        }
    }
}

} // namespace mini_llm
