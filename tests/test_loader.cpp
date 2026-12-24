#include "loader.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace mini_llm;

static bool approx_eq(float a, float b, float tol = 1e-6f) {
    return std::fabs(a - b) <= tol;
}

static void write_f32(std::ofstream& f, std::vector<float>& record, int64_t n, float start) {
    for (int64_t i = 0; i < n; ++i) {
        float v = start + static_cast<float>(i) * 0.01f;
        f.write(reinterpret_cast<const char*>(&v), sizeof(float));
        record.push_back(v);
    }
}

static void check_tensor_in_mmap(const Tensor& t, const MappedModel& m) {
    const auto base = reinterpret_cast<uintptr_t>(m.mapped_data());
    const auto ptr = reinterpret_cast<uintptr_t>(t.data);
    assert(ptr >= base + sizeof(ModelFileHeader));
    assert(ptr + static_cast<size_t>(t.nbytes()) <= base + m.mapped_bytes());
    assert(ptr % sizeof(float) == 0);
}

static void test_roundtrip(bool has_bias, bool tie_emb, const char* path, const char* name) {
    ModelFileHeader hdr{};
    hdr.magic = kModelMagic;
    hdr.version = kModelVersion;
    hdr.dim = 8;
    hdr.hidden_dim = 16;
    hdr.n_layers = 2;
    hdr.n_heads = 4;
    hdr.n_kv_heads = 2;
    hdr.vocab_size = 10;
    hdr.max_seq_len = 8;
    hdr.has_qkv_bias = has_bias ? 1 : 0;
    hdr.tie_embeddings = tie_emb ? 1 : 0;
    hdr.dtype = 0;
    hdr.rms_norm_eps = has_bias ? 1e-6f : 1e-5f;
    hdr.rope_theta = has_bias ? 1000000.0f : 10000.0f;

    const int64_t kv_dim = (hdr.dim / hdr.n_heads) * hdr.n_kv_heads;
    std::vector<float> flat;
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        assert(f.is_open());
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        float seed = 0.1f;
        auto emit = [&](int64_t n) { write_f32(f, flat, n, seed); seed += 1.0f; };

        emit(hdr.vocab_size * hdr.dim); // embed_tokens
        for (int l = 0; l < hdr.n_layers; ++l) {
            emit(hdr.dim);                     // rms_att
            emit(hdr.dim * hdr.dim);           // wq
            emit(kv_dim * hdr.dim);            // wk
            emit(kv_dim * hdr.dim);            // wv
            if (has_bias) {
                emit(hdr.dim);                 // bq
                emit(kv_dim);                  // bk
                emit(kv_dim);                  // bv
            }
            emit(hdr.dim * hdr.dim);           // wo
            emit(hdr.dim);                     // rms_ffn
            emit(hdr.hidden_dim * hdr.dim);    // w_gate
            emit(hdr.hidden_dim * hdr.dim);    // w_up
            emit(hdr.dim * hdr.hidden_dim);    // w_down
        }
        emit(hdr.dim);                         // rms_final
        if (!tie_emb) {
            emit(hdr.vocab_size * hdr.dim);    // lm_head
        }
    }

    MappedModel model;
    assert(model.load(path));
    assert(model.is_loaded());

    // 验证配置
    const auto& cfg = model.config();
    assert(cfg.dim == hdr.dim && cfg.hidden_dim == hdr.hidden_dim);
    assert(cfg.n_layers == hdr.n_layers && cfg.n_heads == hdr.n_heads);
    assert(cfg.n_kv_heads == hdr.n_kv_heads && cfg.vocab_size == hdr.vocab_size);
    assert(cfg.max_seq_len == hdr.max_seq_len);
    assert(approx_eq(cfg.rms_norm_eps, hdr.rms_norm_eps, 1e-8f));
    assert(approx_eq(cfg.rope_theta, hdr.rope_theta, 1.0f));

    // 逐张量验证零拷贝范围 + 数值完全一致
    size_t cursor = 0;
    auto check_t = [&](const Tensor& t) {
        check_tensor_in_mmap(t, model);
        const float* p = t.ptr<float>();
        for (int64_t i = 0; i < t.numel(); ++i) {
            assert(approx_eq(p[i], flat[cursor + static_cast<size_t>(i)], 0.0f));
        }
        cursor += static_cast<size_t>(t.numel());
    };

    const auto& w = model.weights();
    check_t(w.embed_tokens);
    assert(static_cast<int64_t>(w.layers.size()) == cfg.n_layers);
    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        const auto& lw = w.layers[static_cast<size_t>(l)];
        check_t(lw.rms_att);
        check_t(lw.wq);
        check_t(lw.wk);
        check_t(lw.wv);
        if (has_bias) {
            check_t(lw.bq);
            check_t(lw.bk);
            check_t(lw.bv);
        } else {
            assert(lw.bq.data == nullptr && lw.bk.data == nullptr && lw.bv.data == nullptr);
        }
        check_t(lw.wo);
        check_t(lw.rms_ffn);
        check_t(lw.w_gate);
        check_t(lw.w_up);
        check_t(lw.w_down);
    }
    check_t(w.rms_final);
    if (tie_emb) {
        assert(w.lm_head.data == nullptr);
    } else {
        check_t(w.lm_head);
    }
    assert(cursor == flat.size());

    // 直接在 mmap 权重上跑一次 forward_token_f32，确保端到端可用且无 NaN
    KVCache kv;
    kv.allocate(cfg);
    RunState state;
    state.allocate(cfg);
    forward_token_f32(cfg, w, kv, state, 2, 0);
    for (int64_t i = 0; i < cfg.vocab_size; ++i) {
        assert(std::isfinite(state.logits.ptr<float>()[i]));
    }

    // 验证移动语义
    const void* old_ptr = model.mapped_data();
    MappedModel moved(std::move(model));
    assert(!model.is_loaded());
    assert(moved.is_loaded() && moved.mapped_data() == old_ptr);

    std::remove(path);
    std::cout << "[PASS] " << name << " passed!\n";
}

static void test_bad_files() {
    MappedModel m;
    // 1. 不存在的文件
    assert(!m.load("/tmp/non_existent_mini_llm_model.bin"));
    assert(!m.is_loaded());

    // 2. 错误 magic
    const char* bad_path = "/tmp/test_mini_llm_bad.bin";
    {
        ModelFileHeader hdr{};
        hdr.magic = 0x12345678u;
        hdr.version = kModelVersion;
        std::ofstream f(bad_path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }
    assert(!m.load(bad_path));
    assert(!m.is_loaded());

    // 3. 截断文件（头部合法，但缺少权重数据）
    {
        ModelFileHeader hdr{};
        hdr.magic = kModelMagic;
        hdr.version = kModelVersion;
        hdr.dim = 8; hdr.hidden_dim = 16; hdr.n_layers = 1;
        hdr.n_heads = 4; hdr.n_kv_heads = 2; hdr.vocab_size = 10;
        hdr.max_seq_len = 8; hdr.has_qkv_bias = 1; hdr.tie_embeddings = 1;
        hdr.dtype = 0; hdr.rms_norm_eps = 1e-6f; hdr.rope_theta = 1e6f;
        std::ofstream f(bad_path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        float dummy = 0.0f;
        f.write(reinterpret_cast<const char*>(&dummy), sizeof(dummy));
    }
    assert(!m.load(bad_path));
    assert(!m.is_loaded());

    std::remove(bad_path);
    std::cout << "[PASS] loader bad-file guards passed!\n";
}

int main() {
    test_roundtrip(true,  true,  "/tmp/test_mini_llm_qwen.bin",  "loader_qwen2 (bias + tied)");
    test_roundtrip(false, false, "/tmp/test_mini_llm_llama.bin", "loader_llama (no bias + untied)");
    test_bad_files();
    std::cout << "[PASS] All loader tests passed!\n";
    return 0;
}
