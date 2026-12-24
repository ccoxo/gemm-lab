#include "ops.h"

#include <algorithm>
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
    //    w = [[1, 2, 3],
    //         [4, 5, 6]]
    //    x = [10, 20, 30]
    //    out = [1*10 + 2*20 + 3*30, 4*10 + 5*20 + 6*30] = [140, 320]
    {
        float w_data[6] = {1.0f, 2.0f, 3.0f,
                           4.0f, 5.0f, 6.0f};
        float x_data[3] = {10.0f, 20.0f, 30.0f};
        float o_data[2] = {-1.0f, -1.0f};

        Tensor w = Tensor::from_2d(w_data, 2, 3, DType::FP32);
        Tensor x = Tensor::from_1d(x_data, 3, DType::FP32);
        Tensor o = Tensor::from_1d(o_data, 2, DType::FP32);

        gemv_f32(w, x, o);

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

        Tensor w = Tensor::from_2d(bw.data(), out_dim, in_dim, DType::FP32);
        Tensor x = Tensor::from_1d(bx.data(), in_dim, DType::FP32);
        Tensor o = Tensor::from_1d(bo.data(), out_dim, DType::FP32);

        float* wp = w.ptr<float>();
        float* xp = x.ptr<float>();
        for (int64_t i = 0; i < out_dim * in_dim; ++i) {
            wp[i] = std::sin(static_cast<float>(i) * 0.01f);
        }
        for (int64_t c = 0; c < in_dim; ++c) {
            xp[c] = std::cos(static_cast<float>(c) * 0.05f);
        }

        gemv_f32(w, x, o);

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

static void test_gemv_backends() {
    const int64_t in_dims[] = {1, 3, 7, 15, 16, 17, 31, 32, 33, 288};
    constexpr int64_t out_dim = 129; // 非整齐行数，检验 OpenMP 静态切分边界

    for (bool use_simd : {false, true}) {
        for (int threads : {1, 4}) {
            set_gemv_config(use_simd, threads);
            for (int64_t in_dim : in_dims) {
                AlignedBuffer bw(static_cast<size_t>(out_dim * in_dim) * sizeof(float));
                AlignedBuffer bx(static_cast<size_t>(in_dim) * sizeof(float));
                AlignedBuffer bo(static_cast<size_t>(out_dim) * sizeof(float));

                float* wp = static_cast<float*>(bw.data());
                float* xp = static_cast<float*>(bx.data());
                for (int64_t i = 0; i < out_dim * in_dim; ++i) {
                    wp[i] = std::sin(static_cast<float>(i) * 0.03f);
                }
                for (int64_t c = 0; c < in_dim; ++c) {
                    xp[c] = std::cos(static_cast<float>(c) * 0.07f);
                }

                Tensor w = Tensor::from_2d(bw.data(), out_dim, in_dim, DType::FP32);
                Tensor x = Tensor::from_1d(bx.data(), in_dim, DType::FP32);
                Tensor o = Tensor::from_1d(bo.data(), out_dim, DType::FP32);
                gemv_f32(w, x, o);

                const float* op = o.ptr<float>();
                for (int64_t r = 0; r < out_dim; ++r) {
                    double ref = 0.0;
                    for (int64_t c = 0; c < in_dim; ++c) {
                        ref += static_cast<double>(wp[r * in_dim + c]) * xp[c];
                    }
                    assert(approx_eq(op[r], static_cast<float>(ref), 1e-3f));
                }
            }
        }
    }
    set_gemv_config(true, 1);
    std::cout << "[PASS] gemv_f32 backends (scalar/SIMD x 1T/4T + tail sizes) passed!\n";
}

static void test_gemm() {
    // 1. 手工可心算用例：(2,3) @ (3,2) = (2,2)
    //    w = [[1,2,3], [4,5,6]]
    //    x = [[10, 1], [20, 2], [30, 3]]
    //    out = [[140, 14], [320, 32]]
    {
        float w_data[6] = {1.0f, 2.0f, 3.0f,
                           4.0f, 5.0f, 6.0f};
        float x_data[6] = {10.0f, 1.0f,
                           20.0f, 2.0f,
                           30.0f, 3.0f};
        float o_data[4] = {-1.0f, -1.0f, -1.0f, -1.0f};

        Tensor w = Tensor::from_2d(w_data, 2, 3, DType::FP32);
        Tensor x = Tensor::from_2d(x_data, 3, 2, DType::FP32);
        Tensor o = Tensor::from_2d(o_data, 2, 2, DType::FP32);

        gemm_f32(w, x, o);

        assert(approx_eq(o_data[0], 140.0f));
        assert(approx_eq(o_data[1], 14.0f));
        assert(approx_eq(o_data[2], 320.0f));
        assert(approx_eq(o_data[3], 32.0f));
    }

    // 2. n = 1 时 GEMM 应与 GEMV 结果一致（decode 就是 n=1 的 GEMM）
    {
        float w_data[6] = {1.0f, 2.0f, 3.0f,
                           4.0f, 5.0f, 6.0f};
        float x_data[3] = {10.0f, 20.0f, 30.0f};
        float o_gemv[2] = {0.0f, 0.0f};
        float o_gemm[2] = {0.0f, 0.0f};

        Tensor w = Tensor::from_2d(w_data, 2, 3, DType::FP32);
        Tensor x = Tensor::from_1d(x_data, 3, DType::FP32);
        Tensor o1 = Tensor::from_1d(o_gemv, 2, DType::FP32);
        Tensor o2 = Tensor::from_2d(o_gemm, 2, 1, DType::FP32);

        gemv_f32(w, x, o1);
        gemm_f32(w, Tensor::from_2d(x_data, 3, 1, DType::FP32), o2);

        assert(approx_eq(o_gemv[0], o_gemm[0]));
        assert(approx_eq(o_gemv[1], o_gemm[1]));
    }

    // 3. 真实形状（Qwen2.5-1.5B 的 FFN 形状：8960 x 1536，prompt 长度 n = 8）
    {
        constexpr int64_t m = 8960, k = 1536, n = 8;
        AlignedBuffer bw(m * k * sizeof(float));
        AlignedBuffer bx(k * n * sizeof(float));
        AlignedBuffer bo(m * n * sizeof(float));

        Tensor w = Tensor::from_2d(bw.data(), m, k, DType::FP32);
        Tensor x = Tensor::from_2d(bx.data(), k, n, DType::FP32);
        Tensor o = Tensor::from_2d(bo.data(), m, n, DType::FP32);

        float* wp = w.ptr<float>();
        float* xp = x.ptr<float>();
        for (int64_t i = 0; i < m * k; ++i) {
            wp[i] = std::sin(static_cast<float>(i % 1024) * 0.01f) * 0.1f;
        }
        for (int64_t i = 0; i < k * n; ++i) {
            xp[i] = std::cos(static_cast<float>(i % 1024) * 0.05f);
        }

        gemm_f32(w, x, o);

        const float* op = o.ptr<float>();
        // 抽检若干元素（全量 8960*8*1536 次 double 参考计算太慢，抽 64 个足够）
        for (int64_t t = 0; t < 64; ++t) {
            int64_t r = (t * 137) % m;
            int64_t c = t % n;
            double ref = 0.0;
            for (int64_t kk = 0; kk < k; ++kk) {
                ref += static_cast<double>(wp[r * k + kk]) * xp[kk * n + c];
            }
            assert(approx_eq(op[r * n + c], static_cast<float>(ref), 1e-3f));
        }
    }

    std::cout << "[PASS] gemm_f32 passed!\n";
}

static void test_softmax() {
    // 1. 手工可心算用例：x = [1, 2, 3]
    //    exp = [e, e^2, e^3] = [2.71828, 7.38906, 20.08554], sum = 30.19287
    //    out ≈ [0.09003057, 0.24472847, 0.66524096]
    {
        float x_data[3] = {1.0f, 2.0f, 3.0f};
        float o_data[3] = {0.0f, 0.0f, 0.0f};

        Tensor x = Tensor::from_1d(x_data, 3, DType::FP32);
        Tensor o = Tensor::from_1d(o_data, 3, DType::FP32);

        softmax_f32(x, o);

        const double ref[3] = {0.09003057317038046, 0.24472847105479764, 0.6652409557748218};
        for (int i = 0; i < 3; ++i) {
            assert(approx_eq(o_data[i], static_cast<float>(ref[i]), 1e-5f));
        }
        // 概率和必须为 1
        assert(approx_eq(o_data[0] + o_data[1] + o_data[2], 1.0f, 1e-5f));
    }

    // 2. 数值稳定性：大输入 x = [1000, 1001, 1002]
    //    正确实现等价于 softmax([0, 1, 2])，不能出现 inf / NaN
    {
        float x_data[3] = {1000.0f, 1001.0f, 1002.0f};
        float o_data[3] = {0.0f, 0.0f, 0.0f};

        Tensor x = Tensor::from_1d(x_data, 3, DType::FP32);
        Tensor o = Tensor::from_1d(o_data, 3, DType::FP32);

        softmax_f32(x, o);

        const double ref[3] = {0.09003057317038046, 0.24472847105479764, 0.6652409557748218};
        for (int i = 0; i < 3; ++i) {
            assert(std::isfinite(o_data[i]));
            assert(approx_eq(o_data[i], static_cast<float>(ref[i]), 1e-5f));
        }
    }

    // 3. 全相等输入：x = [5, 5, 5, 5] -> 每个元素 0.25
    {
        float x_data[4] = {5.0f, 5.0f, 5.0f, 5.0f};
        float o_data[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        Tensor x = Tensor::from_1d(x_data, 4, DType::FP32);
        Tensor o = Tensor::from_1d(o_data, 4, DType::FP32);

        softmax_f32(x, o);

        for (int i = 0; i < 4; ++i) {
            assert(approx_eq(o_data[i], 0.25f));
        }
    }

    // 4. 原地计算：out == x，结果应与非原地一致
    {
        constexpr int64_t n = 64;
        float x_data[n];
        float ref_data[n];
        float ip_data[n];
        for (int64_t i = 0; i < n; ++i) {
            const float v = std::sin(static_cast<float>(i) * 0.37f) * 4.0f;
            x_data[i] = v;
            ip_data[i] = v;
        }

        Tensor x = Tensor::from_1d(x_data, n, DType::FP32);
        Tensor ref = Tensor::from_1d(ref_data, n, DType::FP32);
        Tensor ip = Tensor::from_1d(ip_data, n, DType::FP32);
        softmax_f32(x, ref);   // 非原地
        softmax_f32(ip, ip);   // 原地覆盖

        for (int64_t i = 0; i < n; ++i) {
            assert(std::isfinite(ip_data[i]));
            assert(approx_eq(ref_data[i], ip_data[i], 1e-6f));
        }
    }

    // 5. 真实规模 + double 参考对拍（vocab = 151936 太长，用 n = 4096）
    {
        constexpr int64_t n = 4096;
        AlignedBuffer bx(n * sizeof(float));
        AlignedBuffer bo(n * sizeof(float));

        Tensor x = Tensor::from_1d(bx.data(), n, DType::FP32);
        Tensor o = Tensor::from_1d(bo.data(), n, DType::FP32);

        float* xp = x.ptr<float>();
        for (int64_t i = 0; i < n; ++i) {
            xp[i] = std::sin(static_cast<float>(i) * 0.01f) * 10.0f;
        }

        softmax_f32(x, o);

        const float* op = o.ptr<float>();
        float max_x = xp[0];
        for (int64_t i = 1; i < n; ++i) max_x = std::max(max_x, xp[i]);
        double sum = 0.0;
        for (int64_t i = 0; i < n; ++i) sum += std::exp(static_cast<double>(xp[i] - max_x));

        double out_sum = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            assert(std::isfinite(op[i]));
            double ref = std::exp(static_cast<double>(xp[i] - max_x)) / sum;
            assert(approx_eq(op[i], static_cast<float>(ref), 1e-5f));
            out_sum += op[i];
        }
        assert(approx_eq(static_cast<float>(out_sum), 1.0f, 1e-3f));
    }

    std::cout << "[PASS] softmax_f32 passed!\n";
}

static void test_swiglu() {
    // 1. 手工可心算用例：gate = [0, 1, 2, -1], up = [1, 2, 3, 4]
    //    silu(0) = 0
    //    silu(1) = 1/(1+e^-1) = 0.73105858
    //    silu(2) = 2/(1+e^-2) = 1.76159416
    //    silu(-1) = -1/(1+e)  = -0.26894142
    //    out = [0, 1.46211716, 5.28478247, -1.07576569]
    {
        float g_data[4] = {0.0f, 1.0f, 2.0f, -1.0f};
        float u_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float o_data[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        Tensor gate = Tensor::from_1d(g_data, 4, DType::FP32);
        Tensor up = Tensor::from_1d(u_data, 4, DType::FP32);
        Tensor o = Tensor::from_1d(o_data, 4, DType::FP32);

        swiglu_f32(gate, up, o);

        const double ref[4] = {0.0, 1.4621171572600097, 5.284782468015947, -1.0757656854742298};
        for (int i = 0; i < 4; ++i) {
            assert(approx_eq(o_data[i], static_cast<float>(ref[i]), 1e-5f));
        }
    }

    // 2. 极端输入：gate = [-100, 100]，不能产生 NaN / Inf
    //    silu(-100) ≈ 0，silu(100) ≈ 100
    {
        float g_data[2] = {-100.0f, 100.0f};
        float u_data[2] = {1.0f, 1.0f};
        float o_data[2] = {0.0f, 0.0f};

        Tensor gate = Tensor::from_1d(g_data, 2, DType::FP32);
        Tensor up = Tensor::from_1d(u_data, 2, DType::FP32);
        Tensor o = Tensor::from_1d(o_data, 2, DType::FP32);

        swiglu_f32(gate, up, o);

        assert(std::isfinite(o_data[0]) && approx_eq(o_data[0], 0.0f, 1e-5f));
        assert(std::isfinite(o_data[1]) && approx_eq(o_data[1], 100.0f, 1e-4f));
    }

    // 3. 原地计算：out 与 gate 相同、out 与 up 相同，结果应与非原地一致
    {
        constexpr int64_t n = 64;
        float g_data[n], u_data[n];
        float ref_data[n], ip_g[n], ip_u[n];
        for (int64_t i = 0; i < n; ++i) {
            g_data[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.0f;
            u_data[i] = std::cos(static_cast<float>(i) * 0.23f) * 2.0f;
            ip_g[i] = g_data[i];
            ip_u[i] = u_data[i];
        }

        Tensor g = Tensor::from_1d(g_data, n, DType::FP32);
        Tensor u = Tensor::from_1d(u_data, n, DType::FP32);
        Tensor ref = Tensor::from_1d(ref_data, n, DType::FP32);
        Tensor og = Tensor::from_1d(ip_g, n, DType::FP32);
        Tensor ou = Tensor::from_1d(ip_u, n, DType::FP32);

        swiglu_f32(g, u, ref);
        swiglu_f32(og, u, og);   // out == gate
        swiglu_f32(g, ou, ou);   // out == up

        for (int64_t i = 0; i < n; ++i) {
            assert(approx_eq(ip_g[i], ref_data[i], 1e-6f));
            assert(approx_eq(ip_u[i], ref_data[i], 1e-6f));
        }
    }

    // 4. 真实形状（Qwen2.5-1.5B FFN intermediate = 8960）+ double 参考对拍
    {
        constexpr int64_t n = 8960;
        AlignedBuffer bg(n * sizeof(float));
        AlignedBuffer bu(n * sizeof(float));
        AlignedBuffer bo(n * sizeof(float));

        Tensor g = Tensor::from_1d(bg.data(), n, DType::FP32);
        Tensor u = Tensor::from_1d(bu.data(), n, DType::FP32);
        Tensor o = Tensor::from_1d(bo.data(), n, DType::FP32);

        float* gp = g.ptr<float>();
        float* up = u.ptr<float>();
        for (int64_t i = 0; i < n; ++i) {
            gp[i] = std::sin(static_cast<float>(i) * 0.01f) * 10.0f;
            up[i] = std::cos(static_cast<float>(i) * 0.02f);
        }

        swiglu_f32(g, u, o);

        const float* op = o.ptr<float>();
        for (int64_t i = 0; i < n; ++i) {
            double gd = gp[i];
            double ref = (gd / (1.0 + std::exp(-gd))) * static_cast<double>(up[i]);
            assert(std::isfinite(op[i]));
            assert(approx_eq(op[i], static_cast<float>(ref), 1e-4f));
        }
    }

    std::cout << "[PASS] swiglu_f32 passed!\n";
}

static void test_rope() {
    // 1. pos == 0 时旋转角为 0，应为恒等变换
    {
        float data[8] = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 1.5f, -0.5f, 2.5f};
        float orig[8];
        for (int i = 0; i < 8; ++i) orig[i] = data[i];

        Tensor x = Tensor::from_2d(data, 2, 4, DType::FP32);
        rope_f32(x, 0, 1000000.0f);

        for (int i = 0; i < 8; ++i) {
            assert(approx_eq(data[i], orig[i], 1e-6f));
        }
    }

    // 2. 手工可心算：1 个 head，head_dim = 2，pos = 1，x = [1, 0]
    //    i = 0 时 inv_freq = 1 / theta^0 = 1，angle = 1 rad
    //    结果 = [cos(1), sin(1)]
    {
        float data[2] = {1.0f, 0.0f};
        Tensor x = Tensor::from_2d(data, 1, 2, DType::FP32);
        rope_f32(x, 1, 10000.0f);

        assert(approx_eq(data[0], std::cos(1.0f), 1e-5f));
        assert(approx_eq(data[1], std::sin(1.0f), 1e-5f));
    }

    // 3. 旋转不改变向量模长（||rope(x)|| == ||x||）
    //    且 RoPE 的核心性质：dot(rope(q, a), rope(k, b)) 只取决于相对位置 (a - b)
    {
        constexpr int64_t head_dim = 16;
        constexpr float theta = 10000.0f;
        float q1[head_dim], k1[head_dim], q2[head_dim], k2[head_dim];
        double q1_norm_before = 0.0;
        for (int64_t i = 0; i < head_dim; ++i) {
            q1[i] = q2[i] = std::sin(static_cast<float>(i) * 0.4f);
            k1[i] = k2[i] = std::cos(static_cast<float>(i) * 0.7f);
            q1_norm_before += static_cast<double>(q1[i]) * q1[i];
        }

        Tensor tq1 = Tensor::from_2d(q1, 1, head_dim, DType::FP32);
        Tensor tk1 = Tensor::from_2d(k1, 1, head_dim, DType::FP32);
        Tensor tq2 = Tensor::from_2d(q2, 1, head_dim, DType::FP32);
        Tensor tk2 = Tensor::from_2d(k2, 1, head_dim, DType::FP32);

        // 两组绝对位置不同，但相对距离都是 +3
        rope_f32(tq1, 5, theta);
        rope_f32(tk1, 2, theta);
        rope_f32(tq2, 100, theta);
        rope_f32(tk2, 97, theta);

        double q1_norm_after = 0.0, dot1 = 0.0, dot2 = 0.0;
        for (int64_t i = 0; i < head_dim; ++i) {
            q1_norm_after += static_cast<double>(q1[i]) * q1[i];
            dot1 += static_cast<double>(q1[i]) * k1[i];
            dot2 += static_cast<double>(q2[i]) * k2[i];
        }
        assert(approx_eq(static_cast<float>(q1_norm_before), static_cast<float>(q1_norm_after), 1e-4f));
        assert(approx_eq(static_cast<float>(dot1), static_cast<float>(dot2), 1e-4f));
    }

    // 4. 真实形状（Qwen2.5-1.5B: n_heads = 12, head_dim = 128, theta = 1e6）+ double 参考对拍
    {
        constexpr int64_t n_heads = 12;
        constexpr int64_t head_dim = 128;
        constexpr int64_t half = head_dim / 2;
        constexpr int64_t pos = 37;
        constexpr float theta = 1000000.0f;

        AlignedBuffer bx(n_heads * head_dim * sizeof(float));
        AlignedBuffer bref(n_heads * head_dim * sizeof(float));
        float* xp = static_cast<float*>(bx.data());
        float* rp = static_cast<float*>(bref.data());

        for (int64_t i = 0; i < n_heads * head_dim; ++i) {
            xp[i] = rp[i] = std::sin(static_cast<float>(i) * 0.03f) * 2.0f;
        }

        Tensor x = Tensor::from_2d(bx.data(), n_heads, head_dim, DType::FP32);
        rope_f32(x, pos, theta);

        for (int64_t h = 0; h < n_heads; ++h) {
            const float* rh = rp + h * head_dim;
            const float* xh = xp + h * head_dim;
            for (int64_t i = 0; i < half; ++i) {
                double inv_freq = 1.0 / std::pow(static_cast<double>(theta),
                                                 static_cast<double>(2 * i) / static_cast<double>(head_dim));
                double angle = static_cast<double>(pos) * inv_freq;
                double c = std::cos(angle);
                double s = std::sin(angle);
                double ref0 = rh[i] * c - rh[i + half] * s;
                double ref1 = rh[i] * s + rh[i + half] * c;
                assert(approx_eq(xh[i], static_cast<float>(ref0), 1e-5f));
                assert(approx_eq(xh[i + half], static_cast<float>(ref1), 1e-5f));
            }
        }
    }

    std::cout << "[PASS] rope_f32 passed!\n";
}

static void test_add() {
    float a[4] = {1.0f, -2.0f, 3.5f, 4.0f};
    float b[4] = {0.5f,  2.0f, 1.5f, -1.0f};
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    Tensor ta = Tensor::from_1d(a, 4, DType::FP32);
    Tensor tb = Tensor::from_1d(b, 4, DType::FP32);
    Tensor to = Tensor::from_1d(o, 4, DType::FP32);

    add_f32(ta, tb, to);
    assert(approx_eq(o[0], 1.5f));
    assert(approx_eq(o[1], 0.0f));
    assert(approx_eq(o[2], 5.0f));
    assert(approx_eq(o[3], 3.0f));

    // 原地残差连接：out == a
    add_f32(ta, tb, ta);
    assert(approx_eq(a[0], 1.5f));
    assert(approx_eq(a[1], 0.0f));
    assert(approx_eq(a[2], 5.0f));
    assert(approx_eq(a[3], 3.0f));

    std::cout << "[PASS] add_f32 passed!\n";
}

static void test_attention_decode() {
    // 1. pos == 0：只有一个历史 token，softmax 恒为 [1.0]，输出必须等于对应 kv_head 的 V[0]
    //    同时测试 GQA：n_heads = 4, n_kv_heads = 2 -> head 0,1 用 kv_0，head 2,3 用 kv_1
    {
        constexpr int64_t n_heads = 4, n_kv_heads = 2, head_dim = 2;
        constexpr int64_t max_seq = 8, kv_dim = n_kv_heads * head_dim;

        float q_data[n_heads * head_dim] = {10, -5,  3, 7,  -1, 2,  0, 9};
        float k_data[max_seq * kv_dim] = {};
        float v_data[max_seq * kv_dim] = {};
        float o_data[n_heads * head_dim] = {};
        float s_data[max_seq] = {};

        // 第 0 个 token 的 K/V（kv_0 = [10, 20], kv_1 = [30, 40]）
        k_data[0] = 1; k_data[1] = 2; k_data[2] = -3; k_data[3] = 4;
        v_data[0] = 10; v_data[1] = 20; v_data[2] = 30; v_data[3] = 40;

        Tensor q = Tensor::from_2d(q_data, n_heads, head_dim, DType::FP32);
        Tensor kc = Tensor::from_2d(k_data, max_seq, kv_dim, DType::FP32);
        Tensor vc = Tensor::from_2d(v_data, max_seq, kv_dim, DType::FP32);
        Tensor o = Tensor::from_2d(o_data, n_heads, head_dim, DType::FP32);
        Tensor scores = Tensor::from_1d(s_data, max_seq, DType::FP32);

        attention_decode_f32(q, kc, vc, 0, o, scores);

        // head 0, 1 -> kv_0 ([10, 20])；head 2, 3 -> kv_1 ([30, 40])
        assert(approx_eq(o_data[0], 10.0f) && approx_eq(o_data[1], 20.0f));
        assert(approx_eq(o_data[2], 10.0f) && approx_eq(o_data[3], 20.0f));
        assert(approx_eq(o_data[4], 30.0f) && approx_eq(o_data[5], 40.0f));
        assert(approx_eq(o_data[6], 30.0f) && approx_eq(o_data[7], 40.0f));
    }

    // 2. 真实 Qwen2.5-1.5B 头配置：n_heads = 12, n_kv_heads = 2, head_dim = 128, pos = 15
    //    与 double 参考实现逐元素对齐（同时验证 causal 只用到 t=0..pos，不读未来脏数据）
    {
        constexpr int64_t n_heads = 12, n_kv_heads = 2, head_dim = 128;
        constexpr int64_t max_seq = 32, pos = 15;
        constexpr int64_t kv_dim = n_kv_heads * head_dim;
        constexpr int64_t group_size = n_heads / n_kv_heads;

        AlignedBuffer bq(n_heads * head_dim * sizeof(float));
        AlignedBuffer bk(max_seq * kv_dim * sizeof(float));
        AlignedBuffer bv(max_seq * kv_dim * sizeof(float));
        AlignedBuffer bo(n_heads * head_dim * sizeof(float));
        AlignedBuffer bs(max_seq * sizeof(float));

        float* qp = static_cast<float*>(bq.data());
        float* kp = static_cast<float*>(bk.data());
        float* vp = static_cast<float*>(bv.data());

        for (int64_t i = 0; i < n_heads * head_dim; ++i) {
            qp[i] = std::sin(static_cast<float>(i) * 0.13f);
        }
        for (int64_t t = 0; t < max_seq; ++t) {
            for (int64_t j = 0; j < kv_dim; ++j) {
                if (t <= pos) {
                    kp[t * kv_dim + j] = std::cos(static_cast<float>(t * 17 + j) * 0.07f);
                    vp[t * kv_dim + j] = std::sin(static_cast<float>(t * 23 + j) * 0.05f);
                } else {
                    // 故意在未来位置塞 NaN，验证实现严格只读 t = 0..pos
                    kp[t * kv_dim + j] = NAN;
                    vp[t * kv_dim + j] = NAN;
                }
            }
        }

        Tensor q = Tensor::from_2d(bq.data(), n_heads, head_dim, DType::FP32);
        Tensor kc = Tensor::from_2d(bk.data(), max_seq, kv_dim, DType::FP32);
        Tensor vc = Tensor::from_2d(bv.data(), max_seq, kv_dim, DType::FP32);
        Tensor o = Tensor::from_2d(bo.data(), n_heads, head_dim, DType::FP32);
        Tensor scores = Tensor::from_1d(bs.data(), max_seq, DType::FP32);

        attention_decode_f32(q, kc, vc, pos, o, scores);

        const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
        const float* op = o.ptr<float>();
        for (int64_t h = 0; h < n_heads; ++h) {
            const int64_t kv_h = h / group_size;
            double ref_scores[pos + 1];
            double max_s = -1e300;
            for (int64_t t = 0; t <= pos; ++t) {
                double dot = 0.0;
                for (int64_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qp[h * head_dim + d]) *
                           static_cast<double>(kp[t * kv_dim + kv_h * head_dim + d]);
                }
                ref_scores[t] = dot * scale;
                max_s = std::max(max_s, ref_scores[t]);
            }
            double sum = 0.0;
            for (int64_t t = 0; t <= pos; ++t) {
                ref_scores[t] = std::exp(ref_scores[t] - max_s);
                sum += ref_scores[t];
            }
            for (int64_t d = 0; d < head_dim; ++d) {
                double ref_out = 0.0;
                for (int64_t t = 0; t <= pos; ++t) {
                    ref_out += (ref_scores[t] / sum) *
                               static_cast<double>(vp[t * kv_dim + kv_h * head_dim + d]);
                }
                assert(std::isfinite(op[h * head_dim + d]));
                assert(approx_eq(op[h * head_dim + d], static_cast<float>(ref_out), 1e-4f));
            }
        }
    }

    std::cout << "[PASS] attention_decode_f32 passed!\n";
}

static void test_attention_decode_parallel() {
    // 校验 Qwen2.5-0.5B 长上下文（seq_len = 256 >= 64）多线程无 scores 数据竞争，且 scalar/SIMD 一致
    constexpr int64_t n_heads = 14, n_kv_heads = 2, head_dim = 64;
    constexpr int64_t max_seq = 256, pos = 255;
    constexpr int64_t kv_dim = n_kv_heads * head_dim;

    AlignedBuffer bq(n_heads * head_dim * sizeof(float));
    AlignedBuffer bk(max_seq * kv_dim * sizeof(float));
    AlignedBuffer bv(max_seq * kv_dim * sizeof(float));
    AlignedBuffer bref(n_heads * head_dim * sizeof(float));
    AlignedBuffer bo(n_heads * head_dim * sizeof(float));
    AlignedBuffer bs(max_seq * sizeof(float));

    float* qp = static_cast<float*>(bq.data());
    float* kp = static_cast<float*>(bk.data());
    float* vp = static_cast<float*>(bv.data());
    for (int64_t i = 0; i < n_heads * head_dim; ++i) qp[i] = std::sin(static_cast<float>(i) * 0.11f);
    for (int64_t i = 0; i < max_seq * kv_dim; ++i) {
        kp[i] = std::cos(static_cast<float>(i) * 0.03f);
        vp[i] = std::sin(static_cast<float>(i) * 0.05f);
    }

    Tensor q = Tensor::from_2d(bq.data(), n_heads, head_dim, DType::FP32);
    Tensor kc = Tensor::from_2d(bk.data(), max_seq, kv_dim, DType::FP32);
    Tensor vc = Tensor::from_2d(bv.data(), max_seq, kv_dim, DType::FP32);
    Tensor ref = Tensor::from_2d(bref.data(), n_heads, head_dim, DType::FP32);
    Tensor o = Tensor::from_2d(bo.data(), n_heads, head_dim, DType::FP32);
    Tensor scores = Tensor::from_1d(bs.data(), max_seq, DType::FP32);

    set_gemv_config(false, 1);
    attention_decode_f32(q, kc, vc, pos, ref, scores);

    for (bool simd : {false, true}) {
        set_gemv_config(simd, 4);
        attention_decode_f32(q, kc, vc, pos, o, scores);
        for (int64_t i = 0; i < n_heads * head_dim; ++i) {
            assert(approx_eq(o.ptr<float>()[i], ref.ptr<float>()[i], 1e-4f));
        }
    }
    set_gemv_config(true, 1);
    std::cout << "[PASS] attention_decode_f32 parallel (4T + SIMD) passed!\n";
}

int main() {
    test_rmsnorm();
    test_gemv();
    test_gemv_backends();
    test_gemm();
    test_softmax();
    test_swiglu();
    test_rope();
    test_add();
    test_attention_decode();
    test_attention_decode_parallel();
    std::cout << "[PASS] All ops tests passed!\n";
    return 0;
}
