#pragma once

#include "tensor.h"

namespace mini_llm {

// RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]
// 要求：
//   - x, weight, out 均为 1D FP32 Tensor，且元素数量 n > 0 且相等
//   - 允许 out 与 x 指向同一块内存（原地计算）
void rmsnorm_f32(const Tensor& x, const Tensor& weight, Tensor& out, float eps = 1e-5f);

// 控制 gemv_f32 的计算后端与线程数（用于消融实验：scalar vs SIMD，单线程 vs 多线程）
void set_gemv_config(bool use_simd, int num_threads);
const char* gemv_backend_name();
int gemv_num_threads();

// GEMV（矩阵-向量乘法）: out[r] = sum_{c=0}^{in_dim-1} w[r, c] * x[c]
// 要求：
//   - w 为 2D FP32 Tensor，形状 [out_dim, in_dim]（行优先，与 PyTorch nn.Linear 一致）
//   - x 为 1D FP32 Tensor，形状 [in_dim]
//   - out 为 1D FP32 Tensor，形状 [out_dim]
//   - 不支持原地计算（out.data 不能等于 x.data 或 w.data）
void gemv_f32(const Tensor& w, const Tensor& x, Tensor& out);

// GEMM（矩阵-矩阵乘法）: out = w @ x
// 要求：
//   - w 为 2D FP32 Tensor，形状 [m, k]（行优先）
//   - x 为 2D FP32 Tensor，形状 [k, n]（行优先，每一列是一个 token 的输入向量）
//   - out 为 2D FP32 Tensor，形状 [m, n]
//   - 不支持原地计算（out.data 不能等于 w.data 或 x.data）
void gemm_f32(const Tensor& w, const Tensor& x, Tensor& out);

// Softmax: out[i] = exp(x[i] - max(x)) / sum_j exp(x[j] - max(x))
// 要求：
//   - x, out 均为 1D FP32 Tensor，元素数量 n > 0 且相等
//   - 允许 out 与 x 指向同一块内存（原地计算）
//   - 必须数值稳定：先减最大值再 exp，否则大输入会 exp 溢出成 inf/NaN
void softmax_f32(const Tensor& x, Tensor& out);

// SwiGLU（LLaMA/Qwen2 FFN 门控激活）: out[i] = silu(gate[i]) * up[i]
//   其中 silu(v) = v / (1 + exp(-v))
// 要求：
//   - gate, up, out 均为 1D FP32 Tensor，元素数量 n > 0 且相等
//   - 允许 out 与 gate 或 up 指向同一块内存（逐元素独立，先读后写即可）
//   - gate.data != up.data（两个输入必须是不同张量）
void swiglu_f32(const Tensor& gate, const Tensor& up, Tensor& out);

// RoPE（旋转位置编码，HuggingFace / Qwen2 split-half 布局，原地计算）
// 对每一行（一个 head，长度 head_dim）的每一对 (i, i + head_dim/2) 做 2D 旋转：
//   inv_freq = 1 / theta^(2*i / head_dim)
//   angle    = pos * inv_freq
//   out[i]        = x0 * cos(angle) - x1 * sin(angle)
//   out[i + half] = x0 * sin(angle) + x1 * cos(angle)
// 说明：
//   - Qwen2.5 / HF LLaMA 使用 split-half (i, i + head_dim/2)；原版 llama2.c 使用相邻 (2i, 2i+1)
//   - 常见 theta：Qwen2.5 为 1000000.0f，LLaMA2 为 10000.0f
// 要求：
//   - x 为 2D FP32 Tensor，形状 [n_heads, head_dim]，data 非空
//   - n_heads > 0，head_dim > 0 且 head_dim 为偶数（head_dim % 2 == 0）
//   - pos >= 0，theta > 0.0f
void rope_f32(Tensor& x, int64_t pos, float theta = 1000000.0f);

// 逐元素加法（残差连接 / bias 加法）: out[i] = a[i] + b[i]
// 要求：
//   - a, b, out 均为 1D FP32 Tensor，data 非空，长度 n > 0 且相等
//   - 允许 out 与 a 或 b 指向同一块内存（原地计算）
void add_f32(const Tensor& a, const Tensor& b, Tensor& out);

// GQA Decode Attention（单 token 解码，直接读取历史 KV Cache）
// 对每个 query head h ∈ [0, n_heads)：
//   - kv_head = h / (n_heads / n_kv_heads)   // 与 HuggingFace repeat_interleave 一致
//   - score[t] = dot(q[h], k_cache[t, kv_head]) / sqrt(head_dim),  t = 0..pos
//   - prob[0..pos] = softmax(score[0..pos])
//   - out[h] = sum_{t=0}^{pos} prob[t] * v_cache[t, kv_head]
// 要求：
//   - q, out:    2D FP32, [n_heads, head_dim]（q 已完成 RoPE，out 不能与 q 混叠）
//   - k_cache:   2D FP32, [max_seq_len, kv_dim]（第 pos 行已写入当前 K 且已 RoPE）
//   - v_cache:   2D FP32, [max_seq_len, kv_dim]（第 pos 行已写入当前 V）
//   - kv_dim = n_kv_heads * head_dim，且 n_heads % n_kv_heads == 0
//   - 0 <= pos < max_seq_len
//   - scores_buf: 1D FP32 工作区，长度 >= pos + 1（避免热路径反复 malloc）
void attention_decode_f32(const Tensor& q,
                          const Tensor& k_cache,
                          const Tensor& v_cache,
                          int64_t pos,
                          Tensor& out,
                          Tensor& scores_buf);

} // namespace mini_llm
