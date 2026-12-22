#include "ops.h"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace mini_llm;

static bool approx_eq(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

static void test_rmsnorm() {
    // 1. 手工可心算的小向量：x = [3, 4], w = [1, 2], eps = 0
    //    mean(x^2) = (9 + 16) / 2 = 12.5
    {
        float x_data[2] = {3.0f, 4.0f};
        float w_data[2] = {1.0f, 2.0f};
        float o_data[2] = {0.0f, 0.0f};

        Tensor x = Tensor::from_1d(x_data, 2, DType::FP32);
        Tensor w = Tensor::from_1d(w_data, 2, DType::FP32);
        Tensor o = Tensor::from_1d(o_data, 2, DType::FP32);

        rmsnorm_f32(x, w, o, 0.0f);

        float rms = std::sqrt(12.5f);
        assert(approx_eq(o_data[0], 3.0f / rms * 1.0f));
        assert(approx_eq(o_data[1], 4.0f / rms * 2.0f));
    }

    // 2. 全零输入：加 eps 后不能产生 NaN / Inf
    {
        float x_data[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float w_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float o_data[4] = {-1.0f, -1.0f, -1.0f, -1.0f};

        Tensor x = Tensor::from_1d(x_data, 4, DType::FP32);
        Tensor w = Tensor::from_1d(w_data, 4, DType::FP32);
        Tensor o = Tensor::from_1d(o_data, 4, DType::FP32);

        rmsnorm_f32(x, w, o, 1e-5f);

        for (int i = 0; i < 4; ++i) {
            assert(std::isfinite(o_data[i]));
            assert(approx_eq(o_data[i], 0.0f));
        }
    }

    // 3. 原地计算（out 与 x 同一块内存）+ 真实维度 n = 288 (stories15M)
    {
        constexpr int64_t n = 288;
        AlignedBuffer bx(n * sizeof(float));
        AlignedBuffer bw(n * sizeof(float));
        AlignedBuffer bo(n * sizeof(float));

        Tensor x = Tensor::from_1d(bx.data(), n, DType::FP32);
        Tensor w = Tensor::from_1d(bw.data(), n, DType::FP32);
        Tensor o = Tensor::from_1d(bo.data(), n, DType::FP32);

        for (int64_t i = 0; i < n; ++i) {
            x.ptr<float>()[i] = std::sin(static_cast<float>(i) * 0.1f) * 3.0f;
            w.ptr<float>()[i] = 1.0f;
        }

        // 先非原地算一份参考，再原地覆盖 x
        rmsnorm_f32(x, w, o, 1e-5f);
        rmsnorm_f32(x, w, x, 1e-5f);

        double out_sq = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            assert(approx_eq(x.ptr<float>()[i], o.ptr<float>()[i]));
            out_sq += static_cast<double>(o.ptr<float>()[i]) * o.ptr<float>()[i];
        }
        // weight 全为 1 时，输出向量的均方值应接近 1
        double out_rms = std::sqrt(out_sq / n);
        assert(approx_eq(static_cast<float>(out_rms), 1.0f, 1e-3f));
    }

    std::cout << "[PASS] rmsnorm_f32 passed!\n";
}

static void test_gemv() {
    // 1. 非方阵 2x3 手工可心算用例（专门抓 rows/cols 写反）
    //    W = [[1, 2, 3],
    //         [4, 5, 6]]
    //    x = [10, 20, 30]
    //    out = [1*10 + 2*20 + 3*30, 4*10 + 5*20 + 6*30] = [140, 320]
    {
        float w_data[6] = {1.0f, 2.0f, 3.0f,
                           4.0f, 5.0f, 6.0f};
        float x_data[3] = {10.0f, 20.0f, 30.0f};
        float o_data[2] = {-1.0f, -1.0f};

        Tensor W = Tensor::from_2d(w_data, 2, 3, DType::FP32);
        Tensor x = Tensor::from_1d(x_data, 3, DType::FP32);
        Tensor o = Tensor::from_1d(o_data, 2, DType::FP32);

        gemv_f32(W, x, o);

        assert(approx_eq(o_data[0], 140.0f));
        assert(approx_eq(o_data[1], 320.0f));
    }

    // 2. 真实比例非方阵 (stories15M FFN 形状：768 x 288)
    {
        constexpr int64_t out_dim = 768;
        constexpr int64_t in_dim = 288;
        AlignedBuffer bw(out_dim * in_dim * sizeof(float));
        AlignedBuffer bx(in_dim * sizeof(float));
        AlignedBuffer bo(out_dim * sizeof(float));

        Tensor W = Tensor::from_2d(bw.data(), out_dim, in_dim, DType::FP32);
        Tensor x = Tensor::from_1d(bx.data(), in_dim, DType::FP32);
        Tensor o = Tensor::from_1d(bo.data(), out_dim, DType::FP32);

        float* wp = W.ptr<float>();
        float* xp = x.ptr<float>();
        for (int64_t i = 0; i < out_dim * in_dim; ++i) {
            wp[i] = std::sin(static_cast<float>(i) * 0.01f);
        }
        for (int64_t c = 0; c < in_dim; ++c) {
            xp[c] = std::cos(static_cast<float>(c) * 0.05f);
        }

        gemv_f32(W, x, o);

        const float* op = o.ptr<float>();
        for (int64_t r = 0; r < out_dim; ++r) {
            double ref = 0.0;
            for (int64_t c = 0; c < in_dim; ++c) {
                ref += static_cast<double>(wp[r * in_dim + c]) * xp[c];
            }
            assert(approx_eq(op[r], static_cast<float>(ref), 1e-3f));
        }
    }

    std::cout << "[PASS] gemv_f32 passed!\n";
}

int main() {
    test_rmsnorm();
    test_gemv();
    std::cout << "[PASS] All ops tests passed!\n";
    return 0;
}
