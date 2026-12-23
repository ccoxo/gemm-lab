#include "ops.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>

namespace mini_llm {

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
    for (int64_t r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        for (int64_t c = 0; c < in_dim; ++c) {
            acc += wp[r * in_dim + c] * xp[c];
        }
        op[r] = acc;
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
    float* scores = scores_buf.ptr<float>();

    Tensor score_view = Tensor::from_1d(scores, seq_len, DType::FP32);

    for (int64_t h = 0; h < n_heads; ++h) {
        const int64_t kv_h = h / group_size;
        const float* qh = qp + h * head_dim;

        // a) scores[t] = dot(q[h], k_cache[t, kv_h]) / sqrt(head_dim), t = 0..pos
        for (int64_t t = 0; t < seq_len; ++t) {
            const float* kh = kp + t * kv_dim + kv_h * head_dim;
            float dot = 0.0f;
            for (int64_t d = 0; d < head_dim; ++d) {
                dot += qh[d] * kh[d];
            }
            scores[t] = dot * scale;
        }

        // b) 复用 softmax_f32（原地）得到注意力权重
        softmax_f32(score_view, score_view);

        // c) out[h] = sum_t scores[t] * v_cache[t, kv_h]
        float* oh = op + h * head_dim;
        std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));
        for (int64_t t = 0; t < seq_len; ++t) {
            const float* vh = vp + t * kv_dim + kv_h * head_dim;
            const float w = scores[t];
            for (int64_t d = 0; d < head_dim; ++d) {
                oh[d] += w * vh[d];
            }
        }
    }
}

} // namespace mini_llm
