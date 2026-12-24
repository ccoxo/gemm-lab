#pragma once

#include "tensor.h"

#include <cstdint>

namespace mini_llm {

constexpr int64_t kQ8GroupSize = 32;

// ARM NEON 的寄存器宽为 16B
// 注：llama.cpp 官方 Q8_0 使用 FP16 scale（34 字节/块），此处用 FP32 scale 避免跨平台半精度转换干扰，
//     后续若换成 _Float16 / fp16 可再省 5.6% 空间。
struct BlockQ8_0 {
    float scale;                 // 反量化系数: real_val ≈ qs[i] * scale
    int8_t qs[kQ8GroupSize];     // 量化整数 [-127, 127]
};
static_assert(sizeof(BlockQ8_0) == 36, "BlockQ8_0 must be 36 bytes");

// 消融实验开关：控制 gemv_q8_0 使用 scalar 还是 SIMD (AVX2 / ARMv8.2 vdotq_s32)
void set_q8_use_simd(bool use_simd);
const char* q8_backend_name();

// 将 n 个 FP32 元素按 32 个一组对称量化为 Q8_0 块（n 必须是 32 的倍数）
void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int64_t n);

// 将 n 个元素从 Q8_0 块反量化回 FP32（用于 embed_tokens 查表与测试，n 必须是 32 的倍数）
void dequantize_row_q8_0(const BlockQ8_0* src, float* dst, int64_t n);

// W8A8 分组点积（供单测对照）
float dot_q8_0_scalar(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n_blocks);
float dot_q8_0_simd(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n_blocks);

// W8A8 GEMV：内部将 x_f32 动态量化为 Q8_0（每步一次，极小开销），再与权重矩阵 w_q8 做并行点积
// 要求：
//   - w_q8.dtype == DType::INT8, ndim == 2, shape = [out_dim, in_dim]（in_dim % 32 == 0）
//   - x.dtype == DType::FP32, ndim == 1, shape = [in_dim]
//   - out.dtype == DType::FP32, ndim == 1, shape = [out_dim]
void gemv_q8_0(const Tensor& w_q8, const Tensor& x, Tensor& out, int num_threads = 1);

} // namespace mini_llm
