#pragma once

#include "tensor.h"

namespace mini_llm {

// RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]
// 要求：
//   - x, weight, out 均为 1D FP32 Tensor，且元素数量 n > 0 且相等
//   - 允许 out 与 x 指向同一块内存（原地计算）
void rmsnorm_f32(const Tensor& x, const Tensor& weight, Tensor& out, float eps = 1e-5f);

// GEMV（矩阵-向量乘法）: out[r] = sum_{c=0}^{in_dim-1} W[r, c] * x[c]
// 要求：
//   - W 为 2D FP32 Tensor，形状 [out_dim, in_dim]（行优先，与 PyTorch nn.Linear 一致）
//   - x 为 1D FP32 Tensor，形状 [in_dim]
//   - out 为 1D FP32 Tensor，形状 [out_dim]
//   - 不支持原地计算（out.data 不能等于 x.data 或 W.data）
void gemv_f32(const Tensor& W, const Tensor& x, Tensor& out);

// 后续逐步解锁的 FP32 算子：
//   3. softmax_f32 — 数值稳定 Softmax（先减最大值再 exp）
//   4. swiglu_f32  — FFN 门控激活（silu(gate) * up）
//   5. rope_f32    — 旋转位置编码（RoPE）

} // namespace mini_llm
