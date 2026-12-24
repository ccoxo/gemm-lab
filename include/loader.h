#pragma once

#include "model.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace mini_llm {

constexpr uint32_t kModelMagic = 0x4D4C4C4Du; // "MLLM" (little-endian)
constexpr uint32_t kModelVersion = 1u;

// 128 字节固定文件头（64 字节对齐，保证后续 FP32 权重起点满足 SIMD 对齐要求）
struct ModelFileHeader {
    uint32_t magic;          // 必须等于 kModelMagic
    uint32_t version;        // 必须等于 kModelVersion
    int32_t dim;             // hidden_size
    int32_t hidden_dim;      // intermediate_size
    int32_t n_layers;        // num_hidden_layers
    int32_t n_heads;         // num_attention_heads
    int32_t n_kv_heads;      // num_key_value_heads
    int32_t vocab_size;      // vocab_size
    int32_t max_seq_len;     // 建议默认上下文长度
    int32_t has_qkv_bias;    // 1 = 有 bq/bk/bv（Qwen2.5），0 = 无（LLaMA2）
    int32_t tie_embeddings;  // 1 = lm_head 共享 embed_tokens，0 = 文件末尾含独立 lm_head
    int32_t dtype;           // 0 = FP32，2 = Q8_0 (INT8, group_size=32, 36B/块)
    float rms_norm_eps;      // Qwen2.5: 1e-6f，LLaMA2: 1e-5f
    float rope_theta;        // Qwen2.5: 1e6f，LLaMA2: 1e4f
    uint8_t reserved[72];    // 预留字节，补齐到 128 字节
};
static_assert(sizeof(ModelFileHeader) == 128, "ModelFileHeader must be 128 bytes");

// 通过 POSIX mmap 零拷贝加载模型权重文件（RAII 管理 fd 与映射区间，禁拷贝支持移动）
class MappedModel {
public:
    MappedModel() = default;
    ~MappedModel();

    MappedModel(const MappedModel&) = delete;
    MappedModel& operator=(const MappedModel&) = delete;

    MappedModel(MappedModel&& other) noexcept;
    MappedModel& operator=(MappedModel&& other) noexcept;

    // 成功返回 true，失败打印原因并返回 false（不会崩掉）
    bool load(const std::string& path);
    void close_mapping();

    const ModelConfig& config() const { return cfg_; }
    const ModelWeights& weights() const { return weights_; }
    const void* mapped_data() const { return mapped_data_; }
    size_t mapped_bytes() const { return mapped_bytes_; }
    bool is_loaded() const { return mapped_data_ != nullptr; }

private:
    int fd_ = -1;
    void* mapped_data_ = nullptr;
    size_t mapped_bytes_ = 0;
    ModelConfig cfg_;
    ModelWeights weights_;
};

} // namespace mini_llm
