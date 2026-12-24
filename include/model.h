#pragma once

#include "tensor.h"

#include <cassert>
#include <cstdint>
#include <vector>

namespace mini_llm {

// 兼容 LLaMA2 与 Qwen2.5 的最小配置结构
struct ModelConfig {
    int64_t dim = 0;               // hidden_size（如 Qwen2.5-1.5B 为 1536）
    int64_t hidden_dim = 0;        // intermediate_size（如 Qwen2.5-1.5B 为 8960）
    int64_t n_layers = 0;          // Transformer 层数（如 Qwen2.5-1.5B 为 28）
    int64_t n_heads = 0;           // Query head 数（如 Qwen2.5-1.5B 为 12）
    int64_t n_kv_heads = 0;        // KV head 数（如 Qwen2.5-1.5B 为 2，MHA 时等于 n_heads）
    int64_t vocab_size = 0;        // 词表大小（如 Qwen2.5-1.5B 为 151936）
    int64_t max_seq_len = 0;       // KV Cache 最大上下文长度
    float rms_norm_eps = 1e-6f;    // Qwen2.5 为 1e-6f，LLaMA2 为 1e-5f
    float rope_theta = 1000000.0f; // Qwen2.5 为 1e6f，LLaMA2 为 1e4f
    DType weight_dtype = DType::FP32; // FP32 或 INT8(Q8_0)

    int64_t head_dim() const {
        assert(n_heads > 0 && dim % n_heads == 0);
        return dim / n_heads;
    }

    int64_t kv_dim() const {
        assert(n_kv_heads > 0 && n_heads % n_kv_heads == 0);
        return n_kv_heads * head_dim();
    }
};

// 单层 Transformer Block 的权重视图（零拷贝，不拥有底层内存）
struct LayerWeights {
    Tensor rms_att;  // [dim]
    Tensor wq;       // [dim, dim]
    Tensor wk;       // [kv_dim, dim]
    Tensor wv;       // [kv_dim, dim]
    Tensor bq;       // 可选 [dim]（data == nullptr 表示无 bias，如 LLaMA2）
    Tensor bk;       // 可选 [kv_dim]
    Tensor bv;       // 可选 [kv_dim]
    Tensor wo;       // [dim, dim]

    Tensor rms_ffn;  // [dim]
    Tensor w_gate;   // [hidden_dim, dim]
    Tensor w_up;     // [hidden_dim, dim]
    Tensor w_down;   // [dim, hidden_dim]
};

// 整模型权重视图
struct ModelWeights {
    Tensor embed_tokens;             // [vocab_size, dim]
    std::vector<LayerWeights> layers;
    Tensor rms_final;                // [dim]
    Tensor lm_head;                  // 可选 [vocab_size, dim]（data == nullptr 表示与 embed_tokens 共享权重）
};

// 每层独立的 KV Cache（推理开始前一次性分配，解码期零 malloc）
struct KVCache {
    std::vector<AlignedBuffer> k_bufs;
    std::vector<AlignedBuffer> v_bufs;
    std::vector<Tensor> k_cache;     // k_cache[l]: [max_seq_len, kv_dim]
    std::vector<Tensor> v_cache;     // v_cache[l]: [max_seq_len, kv_dim]

    void allocate(const ModelConfig& cfg);
};

// 单步前向的临时激活工作区（所有层复用，零 malloc）
struct RunState {
    AlignedBuffer x_buf, xb_buf, q_buf, attn_buf;
    AlignedBuffer hb_buf, hb2_buf, scores_buf, logits_buf;

    Tensor x;         // [dim] 当前残差流
    Tensor xb;        // [dim] 分支缓冲（RMSNorm / wo 输出）
    Tensor q;         // [dim]（可重解释为 2D [n_heads, head_dim]）
    Tensor attn_out;  // [dim]（可重解释为 2D [n_heads, head_dim]）
    Tensor hb;        // [hidden_dim]（gate 投影 & SwiGLU 原地输出）
    Tensor hb2;       // [hidden_dim]（up 投影）
    Tensor scores;    // [max_seq_len]（Attention 分数工作区）
    Tensor logits;    // [vocab_size]（最终输出 logits）

    void allocate(const ModelConfig& cfg);
};

// 单步/多步累计的算子耗时画像（传给 forward_token_f32 即可统计，nullptr 表示零开销关闭）
struct StepProfile {
    double embed_ms = 0.0;
    double rmsnorm_ms = 0.0;
    double qkv_gemv_ms = 0.0;
    double qkv_bias_ms = 0.0;
    double rope_ms = 0.0;
    double attn_ms = 0.0;
    double wo_gemv_ms = 0.0;
    double ffn_gemv_ms = 0.0;
    double swiglu_ms = 0.0;
    double residual_ms = 0.0;
    double lm_head_ms = 0.0;
    int64_t steps = 0;

    double total_ms() const {
        return embed_ms + rmsnorm_ms + qkv_gemv_ms + qkv_bias_ms + rope_ms +
               attn_ms + wo_gemv_ms + ffn_gemv_ms + swiglu_ms + residual_ms + lm_head_ms;
    }

    void print(size_t model_bytes, DType weight_dtype = DType::FP32) const;
};

// 执行单 token 前向推理：更新 kv 第 pos 行，并把输出 logits 写入 state.logits
void forward_token_f32(const ModelConfig& cfg,
                       const ModelWeights& weights,
                       KVCache& kv,
                       RunState& state,
                       int64_t token_id,
                       int64_t pos,
                       StepProfile* prof = nullptr);

// 贪心采样：返回 logits 中最大值所在的下标
int64_t argmax_f32(const Tensor& logits);

} // namespace mini_llm
