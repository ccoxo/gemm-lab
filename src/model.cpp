#include "model.h"
#include "ops.h"
#include "quant.h"

#include <cassert>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>

namespace mini_llm {

void StepProfile::print(size_t model_bytes, DType weight_dtype) const {
    if (steps <= 0) return;
    const double inv = 1.0 / static_cast<double>(steps);
    const double total = total_ms();
    const double avg_step_ms = total * inv;
    const double avg_step_s = avg_step_ms / 1000.0;

    auto row = [&](const char* name, double ms) {
        const double pct = (total > 0.0) ? (ms * 100.0 / total) : 0.0;
        std::cout << "  " << std::left << std::setw(12) << name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(9) << (ms * inv) << " ms"
                  << std::setw(8) << pct << " %\n";
    };

    std::cout << "\n=== Decode Operator Profile (avg over " << steps << " steps) ===\n";
    row("embed",       embed_ms);
    row("rmsnorm",     rmsnorm_ms);
    row("qkv_gemv",    qkv_gemv_ms);
    row("qkv_bias",    qkv_bias_ms);
    row("rope",        rope_ms);
    row("attn_decode", attn_ms);
    row("wo_gemv",     wo_gemv_ms);
    row("ffn_gemv",    ffn_gemv_ms);
    row("swiglu",      swiglu_ms);
    row("residual",    residual_ms);
    row("lm_head",     lm_head_ms);
    std::cout << "  ----------------------------------\n";
    row("TOTAL",       total);

    const double linear_ms = qkv_gemv_ms + wo_gemv_ms + ffn_gemv_ms + lm_head_ms;
    const double linear_pct = (total > 0.0) ? (linear_ms * 100.0 / total) : 0.0;
    std::cout << "  GEMV share : " << std::fixed << std::setprecision(2) << linear_pct << " %\n";

    if (avg_step_s > 0.0 && model_bytes > 0) {
        // 近似：tie_embeddings 下每步 decode 需完整读取一次所有权重
        const double bytes_per_param = (weight_dtype == DType::INT8)
                                     ? (static_cast<double>(sizeof(BlockQ8_0)) / static_cast<double>(kQ8GroupSize))
                                     : 4.0;
        const double bytes_gb = static_cast<double>(model_bytes) / 1e9;
        const double bw_gbs = bytes_gb / avg_step_s;
        const double flops_g = (2.0 * static_cast<double>(model_bytes) / bytes_per_param) / 1e9;
        const double gflops = flops_g / avg_step_s;
        std::cout << "  Eff. BW    : " << bw_gbs << " GB/s (assuming ~"
                  << bytes_gb << " GB/token)\n"
                  << "  Eff. Ops   : " << gflops << " GOPS (GEMV roofline)\n";
    }
}

// 启动时为每一层分配好 K,V 的缓存
void KVCache::allocate(const ModelConfig& cfg) {
    assert(cfg.n_layers > 0 && cfg.max_seq_len > 0);
    const int64_t kv_dim = cfg.kv_dim();
    const size_t layer_bytes = static_cast<size_t>(cfg.max_seq_len)
                             * static_cast<size_t>(kv_dim)
                             * sizeof(float);

    k_bufs.clear();
    v_bufs.clear();
    k_cache.clear();
    v_cache.clear();

    k_bufs.reserve(static_cast<size_t>(cfg.n_layers));
    v_bufs.reserve(static_cast<size_t>(cfg.n_layers));
    k_cache.reserve(static_cast<size_t>(cfg.n_layers));
    v_cache.reserve(static_cast<size_t>(cfg.n_layers));

    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        k_bufs.emplace_back(layer_bytes);
        v_bufs.emplace_back(layer_bytes);
        k_cache.push_back(Tensor::from_2d(k_bufs.back().data(), cfg.max_seq_len, kv_dim, DType::FP32));
        v_cache.push_back(Tensor::from_2d(v_bufs.back().data(), cfg.max_seq_len, kv_dim, DType::FP32));
    }
}

// 启动时一次性预分配工作内存
void RunState::allocate(const ModelConfig& cfg) {
    assert(cfg.dim > 0 && cfg.hidden_dim > 0 && cfg.max_seq_len > 0 && cfg.vocab_size > 0);

    auto make_1d = [](AlignedBuffer& buf, int64_t n) -> Tensor {
        buf = AlignedBuffer(static_cast<size_t>(n) * sizeof(float));
        return Tensor::from_1d(buf.data(), n, DType::FP32);
    };

    x        = make_1d(x_buf,      cfg.dim);
    xb       = make_1d(xb_buf,     cfg.dim);
    q        = make_1d(q_buf,      cfg.dim);
    attn_out = make_1d(attn_buf,   cfg.dim);
    hb       = make_1d(hb_buf,     cfg.hidden_dim);
    hb2      = make_1d(hb2_buf,    cfg.hidden_dim);
    scores   = make_1d(scores_buf, cfg.max_seq_len);
    logits   = make_1d(logits_buf, cfg.vocab_size);
}

void forward_token_f32(const ModelConfig& cfg,
                       const ModelWeights& weights,
                       KVCache& kv,
                       RunState& state,
                       int64_t token_id,
                       int64_t pos,
                       StepProfile* prof) {
    assert(token_id >= 0 && token_id < cfg.vocab_size);
    assert(pos >= 0 && pos < cfg.max_seq_len);
    assert(static_cast<int64_t>(weights.layers.size()) == cfg.n_layers);
    assert(static_cast<int64_t>(kv.k_cache.size()) == cfg.n_layers);
    assert(static_cast<int64_t>(kv.v_cache.size()) == cfg.n_layers);

    using Clock = std::chrono::steady_clock;
    auto now = []() { return Clock::now(); };
    auto add_ms = [&](double* bucket, Clock::time_point t0) {
        if (prof && bucket) {
            *bucket += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
    };

    auto linear = [](const Tensor& w, const Tensor& x, Tensor& out) {
        if (w.dtype == DType::INT8) {
            gemv_q8_0(w, x, out, gemv_num_threads());
        } else {
            gemv_f32(w, x, out);
        }
    };

    const int64_t head_dim = cfg.head_dim();
    const int64_t kv_dim = cfg.kv_dim();

    // 1. Embedding 查表：FP32 直接 memcpy；Q8_0 只反量化当前 token 这一行
    Clock::time_point t = prof ? now() : Clock::time_point{};
    if (weights.embed_tokens.dtype == DType::INT8) {
        const int64_t n_blocks = cfg.dim / kQ8GroupSize;
        const BlockQ8_0* row_blk = static_cast<const BlockQ8_0*>(weights.embed_tokens.data)
                                 + token_id * n_blocks;
        dequantize_row_q8_0(row_blk, state.x.ptr<float>(), cfg.dim);
    } else {
        Tensor embed_row = weights.embed_tokens.row(token_id);
        std::memcpy(state.x.data, embed_row.data, static_cast<size_t>(cfg.dim) * sizeof(float));
    }
    add_ms(prof ? &prof->embed_ms : nullptr, t);

    // 2. 逐层前向
    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        const LayerWeights& lw = weights.layers[static_cast<size_t>(l)];

        // a) Attention 前 RMSNorm
        if (prof) t = now();
        rmsnorm_f32(state.x, lw.rms_att, state.xb, cfg.rms_norm_eps);
        add_ms(prof ? &prof->rmsnorm_ms : nullptr, t);

        // b) 当前 token 在 KV Cache 中的行视图（零拷贝，直接写入）
        Tensor k_pos = kv.k_cache[static_cast<size_t>(l)].row(pos);   // [kv_dim]
        Tensor v_pos = kv.v_cache[static_cast<size_t>(l)].row(pos);   // [kv_dim]
        assert(k_pos.numel() == kv_dim && v_pos.numel() == kv_dim);

        // c) Q/K/V 线性投影
        if (prof) t = now();
        linear(lw.wq, state.xb, state.q);
        linear(lw.wk, state.xb, k_pos);
        linear(lw.wv, state.xb, v_pos);
        add_ms(prof ? &prof->qkv_gemv_ms : nullptr, t);

        // d) 可选 QKV bias（Qwen2.5 有，LLaMA2 无）
        if (lw.bq.data != nullptr || lw.bk.data != nullptr || lw.bv.data != nullptr) {
            if (prof) t = now();
            if (lw.bq.data != nullptr) add_f32(state.q, lw.bq, state.q);
            if (lw.bk.data != nullptr) add_f32(k_pos, lw.bk, k_pos);
            if (lw.bv.data != nullptr) add_f32(v_pos, lw.bv, v_pos);
            add_ms(prof ? &prof->qkv_bias_ms : nullptr, t);
        }

        // e) RoPE（把 1D 缓冲零拷贝重解释为 2D [heads, head_dim]）
        if (prof) t = now();
        Tensor q_2d = Tensor::from_2d(state.q.data, cfg.n_heads, head_dim, DType::FP32);
        Tensor k_2d = Tensor::from_2d(k_pos.data, cfg.n_kv_heads, head_dim, DType::FP32);
        rope_f32(q_2d, pos, cfg.rope_theta);
        rope_f32(k_2d, pos, cfg.rope_theta);
        add_ms(prof ? &prof->rope_ms : nullptr, t);

        // f) GQA Decode Attention（因果：只读 t = 0..pos）
        if (prof) t = now();
        Tensor attn_2d = Tensor::from_2d(state.attn_out.data, cfg.n_heads, head_dim, DType::FP32);
        attention_decode_f32(q_2d,
                             kv.k_cache[static_cast<size_t>(l)],
                             kv.v_cache[static_cast<size_t>(l)],
                             pos, attn_2d, state.scores);
        add_ms(prof ? &prof->attn_ms : nullptr, t);

        // g) Output 投影 + 残差连接
        if (prof) t = now();
        linear(lw.wo, state.attn_out, state.xb);
        add_ms(prof ? &prof->wo_gemv_ms : nullptr, t);

        if (prof) t = now();
        add_f32(state.x, state.xb, state.x);
        add_ms(prof ? &prof->residual_ms : nullptr, t);

        // h) FFN: RMSNorm -> gate/up -> SwiGLU -> down -> 残差连接
        if (prof) t = now();
        rmsnorm_f32(state.x, lw.rms_ffn, state.xb, cfg.rms_norm_eps);
        add_ms(prof ? &prof->rmsnorm_ms : nullptr, t);

        if (prof) t = now();
        linear(lw.w_gate, state.xb, state.hb);
        linear(lw.w_up, state.xb, state.hb2);
        add_ms(prof ? &prof->ffn_gemv_ms : nullptr, t);

        if (prof) t = now();
        swiglu_f32(state.hb, state.hb2, state.hb);
        add_ms(prof ? &prof->swiglu_ms : nullptr, t);

        if (prof) t = now();
        linear(lw.w_down, state.hb, state.xb);
        add_ms(prof ? &prof->ffn_gemv_ms : nullptr, t);

        if (prof) t = now();
        add_f32(state.x, state.xb, state.x);
        add_ms(prof ? &prof->residual_ms : nullptr, t);
    }

    // 3. 最终 RMSNorm（原地）
    if (prof) t = now();
    rmsnorm_f32(state.x, weights.rms_final, state.x, cfg.rms_norm_eps);
    add_ms(prof ? &prof->rmsnorm_ms : nullptr, t);

    // 4. LM Head -> logits（无独立 lm_head 时复用 embed_tokens，即 tied embeddings）
    if (prof) t = now();
    const Tensor& head = (weights.lm_head.data != nullptr) ? weights.lm_head : weights.embed_tokens;
    linear(head, state.x, state.logits);
    add_ms(prof ? &prof->lm_head_ms : nullptr, t);

    if (prof) {
        ++prof->steps;
    }
}

int64_t argmax_f32(const Tensor& logits) {
    assert(logits.ndim == 1 && logits.dtype == DType::FP32 && logits.data != nullptr);
    const int64_t n = logits.numel();
    assert(n > 0);
    const float* lp = logits.ptr<float>();

    int64_t best = 0;
    float best_val = lp[0];
    for (int64_t i = 1; i < n; ++i) {
        if (lp[i] > best_val) {
            best_val = lp[i];
            best = i;
        }
    }
    return best;
}

} // namespace mini_llm
