#include "ops.h"

#include <cassert>
#include <cmath>

namespace mini_llm {

void rmsnorm_f32(const Tensor& x, const Tensor& weight, Tensor& out, float eps) {
    // TODO: 实现 FP32 RMSNorm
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

void gemv_f32(const Tensor& W, const Tensor& x, Tensor& out) {
    // TODO: 实现 FP32 GEMV (out = W * x)
    // 步骤：
    //   1. assert 校验：
    //      - W 是 2D，x 和 out 是 1D
    //      - 三者 dtype 都是 DType::FP32，data 都非空
    //      - out_dim = W.shape[0] > 0，in_dim = W.shape[1] > 0
    //      - x.shape[0] == in_dim，out.shape[0] == out_dim
    //      - out.data != x.data && out.data != W.data（防原地覆盖）
    //   2. 外层循环 r = 0..out_dim-1：
    //      - 拿第 r 行指针（可以用 W.row(r).ptr<float>()，也可以直接 wp + r * in_dim）
    //      - 内层循环 c = 0..in_dim-1 累加 acc += w_row[c] * xp[c]
    //      - 写入 op[r] = acc
    assert(W.ndim == 2 && x.ndim == 1 && out.ndim == 1);
    assert(W.dtype == DType::FP32 && W.dtype == x.dtype && x.dtype == out.dtype);
    assert(W.data != nullptr && x.data != nullptr && out.data != nullptr);
}

} // namespace mini_llm
