#include "model.h"
#include "ops.h"

#include <cassert>
#include <cstring>

namespace mini_llm {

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
                       int64_t pos) {
    assert(token_id >= 0 && token_id < cfg.vocab_size);
    assert(pos >= 0 && pos < cfg.max_seq_len);
    assert(static_cast<int64_t>(weights.layers.size()) == cfg.n_layers);
    assert(static_cast<int64_t>(kv.k_cache.size()) == cfg.n_layers);
    assert(static_cast<int64_t>(kv.v_cache.size()) == cfg.n_layers);

    const int64_t head_dim = cfg.head_dim();
    const int64_t kv_dim = cfg.kv_dim();

    // 1. Embedding 查表：权重只读，必须拷进可写的残差流工作区 state.x
    Tensor embed_row = weights.embed_tokens.row(token_id);
    std::memcpy(state.x.data, embed_row.data, static_cast<size_t>(cfg.dim) * sizeof(float));

    // 2. 逐层前向
    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        const LayerWeights& lw = weights.layers[static_cast<size_t>(l)];

        // a) Attention 前 RMSNorm
        rmsnorm_f32(state.x, lw.rms_att, state.xb, cfg.rms_norm_eps);

        // b) 当前 token 在 KV Cache 中的行视图（零拷贝，直接写入）
        Tensor k_pos = kv.k_cache[static_cast<size_t>(l)].row(pos);   // [kv_dim]
        Tensor v_pos = kv.v_cache[static_cast<size_t>(l)].row(pos);   // [kv_dim]
        assert(k_pos.numel() == kv_dim && v_pos.numel() == kv_dim);

        // c) Q/K/V 线性投影
        gemv_f32(lw.wq, state.xb, state.q);
        gemv_f32(lw.wk, state.xb, k_pos);
        gemv_f32(lw.wv, state.xb, v_pos);

        // d) 可选 QKV bias（Qwen2.5 有，LLaMA2 无）
        if (lw.bq.data != nullptr) add_f32(state.q, lw.bq, state.q);
        if (lw.bk.data != nullptr) add_f32(k_pos, lw.bk, k_pos);
        if (lw.bv.data != nullptr) add_f32(v_pos, lw.bv, v_pos);

        // e) RoPE（把 1D 缓冲零拷贝重解释为 2D [heads, head_dim]）
        Tensor q_2d = Tensor::from_2d(state.q.data, cfg.n_heads, head_dim, DType::FP32);
        Tensor k_2d = Tensor::from_2d(k_pos.data, cfg.n_kv_heads, head_dim, DType::FP32);
        rope_f32(q_2d, pos, cfg.rope_theta);
        rope_f32(k_2d, pos, cfg.rope_theta);

        // f) GQA Decode Attention（因果：只读 t = 0..pos）
        Tensor attn_2d = Tensor::from_2d(state.attn_out.data, cfg.n_heads, head_dim, DType::FP32);
        attention_decode_f32(q_2d,
                             kv.k_cache[static_cast<size_t>(l)],
                             kv.v_cache[static_cast<size_t>(l)],
                             pos, attn_2d, state.scores);

        // g) Output 投影 + 残差连接
        gemv_f32(lw.wo, state.attn_out, state.xb);
        add_f32(state.x, state.xb, state.x);

        // h) FFN: RMSNorm -> gate/up -> SwiGLU -> down -> 残差连接
        rmsnorm_f32(state.x, lw.rms_ffn, state.xb, cfg.rms_norm_eps);
        gemv_f32(lw.w_gate, state.xb, state.hb);
        gemv_f32(lw.w_up, state.xb, state.hb2);
        swiglu_f32(state.hb, state.hb2, state.hb);
        gemv_f32(lw.w_down, state.hb, state.xb);
        add_f32(state.x, state.xb, state.x);
    }

    // 3. 最终 RMSNorm（原地）
    rmsnorm_f32(state.x, weights.rms_final, state.x, cfg.rms_norm_eps);

    // 4. LM Head -> logits（无独立 lm_head 时复用 embed_tokens，即 tied embeddings）
    const Tensor& head = (weights.lm_head.data != nullptr) ? weights.lm_head : weights.embed_tokens;
    gemv_f32(head, state.x, state.logits);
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
