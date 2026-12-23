#include "model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace mini_llm;

static bool approx_eq(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

static Tensor alloc_fill_2d(std::vector<AlignedBuffer>& pool,
                            int64_t rows, int64_t cols,
                            uint32_t seed, float scale) {
    pool.emplace_back(static_cast<size_t>(rows * cols) * sizeof(float));
    float* p = static_cast<float*>(pool.back().data());
    for (int64_t i = 0; i < rows * cols; ++i) {
        p[i] = std::sin(static_cast<float>(i + seed) * 0.37f) * scale;
    }
    return Tensor::from_2d(p, rows, cols, DType::FP32);
}

static Tensor alloc_fill_1d(std::vector<AlignedBuffer>& pool,
                            int64_t n, uint32_t seed, float scale, float base = 0.0f) {
    pool.emplace_back(static_cast<size_t>(n) * sizeof(float));
    float* p = static_cast<float*>(pool.back().data());
    for (int64_t i = 0; i < n; ++i) {
        p[i] = base + std::cos(static_cast<float>(i + seed) * 0.29f) * scale;
    }
    return Tensor::from_1d(p, n, DType::FP32);
}

// 独立的双精度参考实现：不复用任何 ops_f32 / model.cpp 代码，避免“自己验自己”
static std::vector<double> ref_forward_token(
    const ModelConfig& cfg,
    const ModelWeights& w,
    std::vector<std::vector<std::vector<double>>>& k_hist,
    std::vector<std::vector<std::vector<double>>>& v_hist,
    int64_t token_id,
    int64_t pos) {
    const int64_t dim = cfg.dim;
    const int64_t hidden = cfg.hidden_dim;
    const int64_t n_heads = cfg.n_heads;
    const int64_t n_kv = cfg.n_kv_heads;
    const int64_t head_dim = cfg.head_dim();
    const int64_t kv_dim = cfg.kv_dim();
    const int64_t group = n_heads / n_kv;
    const int64_t half = head_dim / 2;

    auto ref_rmsnorm = [&](const std::vector<double>& x, const Tensor& wt) {
        const float* wp = wt.ptr<float>();
        double sq = 0.0;
        for (int64_t i = 0; i < dim; ++i) sq += x[i] * x[i];
        double inv = 1.0 / std::sqrt(sq / static_cast<double>(dim) + cfg.rms_norm_eps);
        std::vector<double> out(dim);
        for (int64_t i = 0; i < dim; ++i) out[i] = x[i] * inv * wp[i];
        return out;
    };

    auto ref_linear = [](const Tensor& mat, const std::vector<double>& x, const Tensor* bias = nullptr) {
        const int64_t r_dim = mat.shape[0];
        const int64_t c_dim = mat.shape[1];
        const float* mp = mat.ptr<float>();
        const float* bp = (bias && bias->data) ? bias->ptr<float>() : nullptr;
        std::vector<double> out(r_dim, 0.0);
        for (int64_t r = 0; r < r_dim; ++r) {
            double acc = bp ? static_cast<double>(bp[r]) : 0.0;
            for (int64_t c = 0; c < c_dim; ++c) {
                acc += static_cast<double>(mp[r * c_dim + c]) * x[c];
            }
            out[r] = acc;
        }
        return out;
    };

    auto ref_rope = [&](std::vector<double>& vec, int64_t nh) {
        for (int64_t h = 0; h < nh; ++h) {
            for (int64_t i = 0; i < half; ++i) {
                double inv_freq = 1.0 / std::pow(static_cast<double>(cfg.rope_theta),
                                                 static_cast<double>(2 * i) / static_cast<double>(head_dim));
                double ang = static_cast<double>(pos) * inv_freq;
                double c = std::cos(ang), s = std::sin(ang);
                double x0 = vec[h * head_dim + i];
                double x1 = vec[h * head_dim + i + half];
                vec[h * head_dim + i] = x0 * c - x1 * s;
                vec[h * head_dim + i + half] = x0 * s + x1 * c;
            }
        }
    };

    // Embedding
    std::vector<double> x(dim);
    const float* emb = w.embed_tokens.ptr<float>();
    for (int64_t i = 0; i < dim; ++i) x[i] = emb[token_id * dim + i];

    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        const LayerWeights& lw = w.layers[l];
        auto xb = ref_rmsnorm(x, lw.rms_att);
        auto q = ref_linear(lw.wq, xb, &lw.bq);
        auto k = ref_linear(lw.wk, xb, &lw.bk);
        auto v = ref_linear(lw.wv, xb, &lw.bv);
        ref_rope(q, n_heads);
        ref_rope(k, n_kv);

        k_hist[l][pos] = k;
        v_hist[l][pos] = v;

        std::vector<double> attn(dim, 0.0);
        const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
        for (int64_t h = 0; h < n_heads; ++h) {
            int64_t kv_h = h / group;
            std::vector<double> sc(pos + 1);
            double max_s = -1e300;
            for (int64_t t = 0; t <= pos; ++t) {
                double dot = 0.0;
                for (int64_t d = 0; d < head_dim; ++d) {
                    dot += q[h * head_dim + d] * k_hist[l][t][kv_h * head_dim + d];
                }
                sc[t] = dot * scale;
                max_s = std::max(max_s, sc[t]);
            }
            double sum = 0.0;
            for (int64_t t = 0; t <= pos; ++t) {
                sc[t] = std::exp(sc[t] - max_s);
                sum += sc[t];
            }
            for (int64_t d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int64_t t = 0; t <= pos; ++t) {
                    acc += (sc[t] / sum) * v_hist[l][t][kv_h * head_dim + d];
                }
                attn[h * head_dim + d] = acc;
            }
        }

        auto wo_out = ref_linear(lw.wo, attn);
        for (int64_t i = 0; i < dim; ++i) x[i] += wo_out[i];

        auto fxb = ref_rmsnorm(x, lw.rms_ffn);
        auto gate = ref_linear(lw.w_gate, fxb);
        auto up = ref_linear(lw.w_up, fxb);
        std::vector<double> act(hidden);
        for (int64_t i = 0; i < hidden; ++i) {
            act[i] = (gate[i] / (1.0 + std::exp(-gate[i]))) * up[i];
        }
        auto down = ref_linear(lw.w_down, act);
        for (int64_t i = 0; i < dim; ++i) x[i] += down[i];
    }

    x = ref_rmsnorm(x, w.rms_final);
    const Tensor& head = (w.lm_head.data != nullptr) ? w.lm_head : w.embed_tokens;
    (void)kv_dim;
    return ref_linear(head, x);
}

static void run_case(bool use_qkv_bias, bool tie_embeddings, const char* name) {
    ModelConfig cfg;
    cfg.dim = 8;
    cfg.hidden_dim = 16;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;     // GQA group_size = 2
    cfg.vocab_size = 12;
    cfg.max_seq_len = 8;
    cfg.rms_norm_eps = use_qkv_bias ? 1e-6f : 1e-5f;
    cfg.rope_theta = use_qkv_bias ? 1000000.0f : 10000.0f;

    std::vector<AlignedBuffer> pool;
    pool.reserve(64);
    ModelWeights w;
    w.embed_tokens = alloc_fill_2d(pool, cfg.vocab_size, cfg.dim, 1, 0.5f);
    w.rms_final = alloc_fill_1d(pool, cfg.dim, 7, 0.2f, 1.0f);
    if (!tie_embeddings) {
        w.lm_head = alloc_fill_2d(pool, cfg.vocab_size, cfg.dim, 19, 0.4f);
    }

    w.layers.resize(cfg.n_layers);
    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        uint32_t s = static_cast<uint32_t>((l + 1) * 100);
        LayerWeights& lw = w.layers[l];
        lw.rms_att = alloc_fill_1d(pool, cfg.dim, s + 1, 0.2f, 1.0f);
        lw.wq = alloc_fill_2d(pool, cfg.dim, cfg.dim, s + 2, 0.3f);
        lw.wk = alloc_fill_2d(pool, cfg.kv_dim(), cfg.dim, s + 3, 0.3f);
        lw.wv = alloc_fill_2d(pool, cfg.kv_dim(), cfg.dim, s + 4, 0.3f);
        if (use_qkv_bias) {
            lw.bq = alloc_fill_1d(pool, cfg.dim, s + 5, 0.1f);
            lw.bk = alloc_fill_1d(pool, cfg.kv_dim(), s + 6, 0.1f);
            lw.bv = alloc_fill_1d(pool, cfg.kv_dim(), s + 7, 0.1f);
        }
        lw.wo = alloc_fill_2d(pool, cfg.dim, cfg.dim, s + 8, 0.3f);
        lw.rms_ffn = alloc_fill_1d(pool, cfg.dim, s + 9, 0.2f, 1.0f);
        lw.w_gate = alloc_fill_2d(pool, cfg.hidden_dim, cfg.dim, s + 10, 0.3f);
        lw.w_up = alloc_fill_2d(pool, cfg.hidden_dim, cfg.dim, s + 11, 0.3f);
        lw.w_down = alloc_fill_2d(pool, cfg.dim, cfg.hidden_dim, s + 12, 0.3f);
    }

    KVCache kv;
    kv.allocate(cfg);
    RunState state;
    state.allocate(cfg);

    std::vector<std::vector<std::vector<double>>> k_hist(
        cfg.n_layers, std::vector<std::vector<double>>(cfg.max_seq_len));
    std::vector<std::vector<std::vector<double>>> v_hist(
        cfg.n_layers, std::vector<std::vector<double>>(cfg.max_seq_len));

    // 连续解码 4 个 token：检验多步 KV Cache 累加 + 贪心 argmax
    int64_t token = 3;
    for (int64_t pos = 0; pos < 4; ++pos) {
        forward_token_f32(cfg, w, kv, state, token, pos);
        auto ref_logits = ref_forward_token(cfg, w, k_hist, v_hist, token, pos);

        const float* lp = state.logits.ptr<float>();
        int64_t ref_best = 0;
        for (int64_t i = 0; i < cfg.vocab_size; ++i) {
            assert(std::isfinite(lp[i]));
            assert(approx_eq(lp[i], static_cast<float>(ref_logits[i]), 1e-4f));
            if (ref_logits[i] > ref_logits[ref_best]) ref_best = i;
        }
        int64_t got_best = argmax_f32(state.logits);
        assert(got_best == ref_best);
        token = got_best;
    }

    std::cout << "[PASS] " << name << " passed!\n";
}

static void test_argmax_basic() {
    float data[5] = {-10.0f, -3.5f, -7.0f, -1.2f, -4.0f};
    Tensor logits = Tensor::from_1d(data, 5, DType::FP32);
    // 全负数也能找到真正的最大值下标 3
    assert(argmax_f32(logits) == 3);
    std::cout << "[PASS] argmax_f32 passed!\n";
}

int main() {
    test_argmax_basic();
    run_case(/*use_qkv_bias=*/true,  /*tie_embeddings=*/true,  "model_qwen2_style (bias + tied lm_head)");
    run_case(/*use_qkv_bias=*/false, /*tie_embeddings=*/false, "model_llama_style (no bias + separate lm_head)");
    std::cout << "[PASS] All model tests passed!\n";
    return 0;
}
