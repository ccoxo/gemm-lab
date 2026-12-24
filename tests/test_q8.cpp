#include "quant.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace mini_llm;

static bool approx_eq(float a, float b, float tol) {
    return std::fabs(a - b) <= tol;
}

static void test_quant_dequant() {
    // 1. 全零块不能产生 NaN
    {
        float zeros[kQ8GroupSize] = {};
        BlockQ8_0 blk{};
        quantize_row_q8_0(zeros, &blk, kQ8GroupSize);
        assert(blk.scale == 0.0f);
        for (int i = 0; i < kQ8GroupSize; ++i) assert(blk.qs[i] == 0);

        float back[kQ8GroupSize] = {};
        dequantize_row_q8_0(&blk, back, kQ8GroupSize);
        for (int i = 0; i < kQ8GroupSize; ++i) assert(back[i] == 0.0f);
    }

    // 2. 正常数据 + 异常大值隔离（块 0 最大 1.0，块 1 最大 100.0，互不干扰）
    {
        constexpr int64_t n = 64;
        float src[n], dst[n];
        for (int64_t i = 0; i < 32; ++i) {
            src[i] = std::sin(static_cast<float>(i) * 0.25f); // [-1, 1]
        }
        src[10] = 1.0f;
        for (int64_t i = 32; i < 64; ++i) {
            src[i] = std::cos(static_cast<float>(i) * 0.25f) * 100.0f;
        }
        src[40] = -100.0f;

        BlockQ8_0 blks[2];
        quantize_row_q8_0(src, blks, n);
        assert(blks[0].qs[10] == 127);
        assert(blks[1].qs[8] == -127);

        dequantize_row_q8_0(blks, dst, n);
        for (int64_t i = 0; i < 32; ++i) {
            assert(approx_eq(src[i], dst[i], 1.0f / 127.0f + 1e-5f));
        }
        for (int64_t i = 32; i < 64; ++i) {
            assert(approx_eq(src[i], dst[i], 100.0f / 127.0f + 1e-4f));
        }
    }

    std::cout << "[PASS] quantize/dequantize Q8_0 passed!\n";
}

static void test_gemv_q8() {
    constexpr int64_t out_dim = 129; // 非整齐行数测试 OpenMP
    constexpr int64_t in_dim = 896;  // Qwen2.5-0.5B dim (28 * 32)
    constexpr int64_t n_blocks = in_dim / kQ8GroupSize;

    std::vector<float> w_f32(static_cast<size_t>(out_dim * in_dim));
    std::vector<float> x_f32(static_cast<size_t>(in_dim));
    std::vector<BlockQ8_0> w_q8(static_cast<size_t>(out_dim * n_blocks));
    std::vector<BlockQ8_0> x_q8(static_cast<size_t>(n_blocks));

    for (int64_t i = 0; i < out_dim * in_dim; ++i) {
        w_f32[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.017f) * 0.5f;
    }
    for (int64_t c = 0; c < in_dim; ++c) {
        x_f32[static_cast<size_t>(c)] = std::cos(static_cast<float>(c) * 0.053f) * 1.5f;
    }
    for (int64_t r = 0; r < out_dim; ++r) {
        quantize_row_q8_0(w_f32.data() + r * in_dim, w_q8.data() + r * n_blocks, in_dim);
    }
    quantize_row_q8_0(x_f32.data(), x_q8.data(), in_dim);

    // 1. 多种 block 数（覆盖 4 块展开主循环 + 余数 1/2/3 尾巴）：scalar 与 SIMD 必须几乎逐 bit 相同
    for (int64_t nb : {int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(5), int64_t(7), n_blocks}) {
        for (int64_t r = 0; r < out_dim; ++r) {
            const float s = dot_q8_0_scalar(w_q8.data() + r * n_blocks, x_q8.data(), nb);
            set_q8_use_simd(true);
            const float v = dot_q8_0_simd(w_q8.data() + r * n_blocks, x_q8.data(), nb);
            assert(approx_eq(s, v, 1e-3f));
        }
    }

    // 2. gemv_q8_0 (1T / 4T, scalar / SIMD) 与 FP32 参考余弦相似度 > 0.9999
    std::vector<double> ref(static_cast<size_t>(out_dim), 0.0);
    for (int64_t r = 0; r < out_dim; ++r) {
        for (int64_t c = 0; c < in_dim; ++c) {
            ref[static_cast<size_t>(r)] += static_cast<double>(w_f32[static_cast<size_t>(r * in_dim + c)]) *
                                           static_cast<double>(x_f32[static_cast<size_t>(c)]);
        }
    }

    Tensor tw = Tensor::from_2d(w_q8.data(), out_dim, in_dim, DType::INT8);
    Tensor tx = Tensor::from_1d(x_f32.data(), in_dim, DType::FP32);
    std::vector<float> out(static_cast<size_t>(out_dim));
    Tensor to = Tensor::from_1d(out.data(), out_dim, DType::FP32);

    for (bool simd : {false, true}) {
        for (int threads : {1, 4}) {
            set_q8_use_simd(simd);
            gemv_q8_0(tw, tx, to, threads);
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (int64_t r = 0; r < out_dim; ++r) {
                const double g = out[static_cast<size_t>(r)];
                const double rv = ref[static_cast<size_t>(r)];
                dot += g * rv;
                ng += g * g;
                nr += rv * rv;
            }
            const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
            assert(cos_sim > 0.9999);
        }
    }
    set_q8_use_simd(true);
    std::cout << "[PASS] gemv_q8_0 (scalar/SIMD x 1T/4T) passed!\n";
}

int main() {
    test_quant_dequant();
    test_gemv_q8();
    std::cout << "[PASS] All Q8_0 tests passed!\n";
    return 0;
}
