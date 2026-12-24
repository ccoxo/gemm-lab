#include "loader.h"
#include "ops.h"
#include "quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace mini_llm;

static std::vector<int64_t> parse_ids(const std::string& csv) {
    std::vector<int64_t> ids;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) {
            ids.push_back(std::stoll(tok));
        }
    }
    return ids;
}

static bool verify_logits(const Tensor& logits, const std::string& ref_path) {
    std::ifstream f(ref_path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "[WARN] cannot open ref logits: " << ref_path << "\n";
        return false;
    }

    const int64_t n = logits.numel();
    std::vector<float> ref(static_cast<size_t>(n));
    f.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!f) {
        std::cerr << "[WARN] ref logits size mismatch: " << ref_path << "\n";
        return false;
    }

    const float* got = logits.ptr<float>();
    double max_abs = 0.0;
    int64_t max_idx = 0;
    double sum_abs = 0.0;
    double dot = 0.0, norm_got = 0.0, norm_ref = 0.0;
    int64_t ref_best = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double g = got[i];
        const double r = ref[static_cast<size_t>(i)];
        const double diff = std::fabs(g - r);
        if (diff > max_abs) {
            max_abs = diff;
            max_idx = i;
        }
        sum_abs += diff;
        dot += g * r;
        norm_got += g * g;
        norm_ref += r * r;
        if (ref[static_cast<size_t>(i)] > ref[static_cast<size_t>(ref_best)]) {
            ref_best = i;
        }
    }
    const double cos_sim = dot / (std::sqrt(norm_got) * std::sqrt(norm_ref) + 1e-30);
    const int64_t got_best = argmax_f32(logits);

    std::cout << "\n=== Logits Parity Check (vs PyTorch FP32) ===\n"
              << "  vocab_size  : " << n << "\n"
              << "  max_abs_err : " << std::scientific << max_abs << " (at id=" << max_idx << ")\n"
              << "  mean_abs_err: " << (sum_abs / static_cast<double>(n)) << "\n"
              << std::fixed << std::setprecision(8)
              << "  cosine_sim  : " << cos_sim << "\n"
              << "  ref_argmax  : " << ref_best << " (logit=" << ref[static_cast<size_t>(ref_best)] << ")\n"
              << "  cpp_argmax  : " << got_best << " (logit=" << got[got_best] << ") "
              << (got_best == ref_best ? "[MATCH]" : "[MISMATCH]") << "\n";
    return got_best == ref_best;
}

static int run_repl(const ModelConfig& cfg,
                    const ModelWeights& weights,
                    KVCache& kv,
                    RunState& state) {
    using Clock = std::chrono::steady_clock;
    int64_t pos = 0;

    // 告知上层 ready 与最大上下文长度
    std::cout << "READY " << cfg.max_seq_len << " " << cfg.vocab_size << "\n" << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        std::stringstream ss(line);
        std::string cmd;
        ss >> cmd;

        if (cmd == "QUIT") {
            break;
        }
        if (cmd == "RESET") {
            pos = 0;
            std::cout << "OK\n" << std::flush;
            continue;
        }
        if (cmd != "GEN") {
            std::cout << "ERR unknown_cmd\n" << std::flush;
            continue;
        }

        int64_t max_new = 0;
        std::string stop_csv, ids_csv;
        if (!(ss >> max_new >> stop_csv >> ids_csv) || max_new < 0) {
            std::cout << "ERR bad_args\n" << std::flush;
            continue;
        }
        const std::vector<int64_t> stop_ids = parse_ids(stop_csv);
        const std::vector<int64_t> prompt_ids = parse_ids(ids_csv);
        if (prompt_ids.empty()) {
            std::cout << "ERR empty_prompt\n" << std::flush;
            continue;
        }
        if (pos + static_cast<int64_t>(prompt_ids.size()) >= cfg.max_seq_len) {
            std::cout << "ERR context_full\n" << std::flush;
            continue;
        }
        bool bad_id = false;
        for (int64_t tid : prompt_ids) {
            if (tid < 0 || tid >= cfg.vocab_size) {
                bad_id = true;
                break;
            }
        }
        if (bad_id) {
            std::cout << "ERR token_out_of_range\n" << std::flush;
            continue;
        }

        auto is_stop = [&](int64_t tid) {
            return std::find(stop_ids.begin(), stop_ids.end(), tid) != stop_ids.end();
        };

        // Prefill 新增的 token（复用历史 KV Cache）
        for (int64_t tid : prompt_ids) {
            forward_token_f32(cfg, weights, kv, state, tid, pos);
            ++pos;
        }

        // 流式 Greedy Decode（顺手统计 attn / gemv 平均耗时，定位长对话变慢原因）
        const auto td0 = Clock::now();
        StepProfile prof;
        int64_t n_gen = 0;
        int64_t next_tok = argmax_f32(state.logits);
        while (n_gen < max_new) {
            if (is_stop(next_tok)) {
                break;
            }
            std::cout << "TOK " << next_tok << "\n" << std::flush;
            ++n_gen;
            if (pos >= cfg.max_seq_len || n_gen >= max_new) {
                break;
            }
            forward_token_f32(cfg, weights, kv, state, next_tok, pos, &prof);
            ++pos;
            next_tok = argmax_f32(state.logits);
        }
        const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
        const double avg_attn = (prof.steps > 0) ? (prof.attn_ms / static_cast<double>(prof.steps)) : 0.0;
        const double gemv_total = prof.qkv_gemv_ms + prof.wo_gemv_ms + prof.ffn_gemv_ms + prof.lm_head_ms;
        const double avg_gemv = (prof.steps > 0) ? (gemv_total / static_cast<double>(prof.steps)) : 0.0;
        std::cout << "END " << n_gen << " " << std::fixed << std::setprecision(2)
                  << decode_ms << " " << pos << " " << avg_attn << " " << avg_gemv << "\n" << std::flush;
    }
    return 0;
}

int main(int argc, char** argv) {
    bool use_simd = true;
    bool repl_mode = false;
    int num_threads = 1;
    std::vector<std::string> pos_args;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--scalar") {
            use_simd = false;
        } else if (arg == "--repl") {
            repl_mode = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            num_threads = std::stoi(argv[++i]);
        } else {
            pos_args.push_back(std::move(arg));
        }
    }

    if (repl_mode ? pos_args.empty() : pos_args.size() < 2) {
        std::cerr << "Usage:\n"
                  << "  " << argv[0]
                  << " [--scalar] [--threads N] <model.bin> <prompt_ids_csv> [gen_tokens=16] [ref_logits.f32]\n"
                  << "  " << argv[0]
                  << " --repl [--scalar] [--threads N] <model.bin>\n";
        return 1;
    }

    set_gemv_config(use_simd, num_threads);
    set_q8_use_simd(use_simd);

    const std::string model_path = pos_args[0];

    using Clock = std::chrono::steady_clock;

    // 1. mmap 零拷贝加载
    const auto t0 = Clock::now();
    MappedModel model;
    if (!model.load(model_path)) {
        return 1;
    }
    const auto t1 = Clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const ModelConfig& cfg = model.config();

    // 2. 预分配 KV Cache 与激活工作区（推理期零 malloc）
    KVCache kv;
    kv.allocate(cfg);
    RunState state;
    state.allocate(cfg);

    if (repl_mode) {
        return run_repl(cfg, model.weights(), kv, state);
    }

    const std::vector<int64_t> prompt_ids = parse_ids(pos_args[1]);
    const int64_t gen_tokens = (pos_args.size() >= 3) ? std::stoll(pos_args[2]) : 16;
    const std::string ref_logits_path = (pos_args.size() >= 4) ? pos_args[3] : "";

    if (prompt_ids.empty() || gen_tokens < 0) {
        std::cerr << "[ERROR] invalid prompt_ids or gen_tokens\n";
        return 1;
    }
    if (static_cast<int64_t>(prompt_ids.size()) + gen_tokens > cfg.max_seq_len) {
        std::cerr << "[ERROR] prompt_len + gen_tokens exceeds max_seq_len ("
                  << cfg.max_seq_len << ")\n";
        return 1;
    }
    for (int64_t tid : prompt_ids) {
        if (tid < 0 || tid >= cfg.vocab_size) {
            std::cerr << "[ERROR] token_id out of range: " << tid << "\n";
            return 1;
        }
    }

    const bool is_q8 = (cfg.weight_dtype == DType::INT8);
    std::cout << "=== MiniEdgeLLM (" << (is_q8 ? "Q8_0" : "FP32")
              << " | gemv=" << (is_q8 ? q8_backend_name() : gemv_backend_name())
              << " | threads=" << num_threads << ") ===\n"
              << "  dim=" << cfg.dim << " hidden=" << cfg.hidden_dim
              << " layers=" << cfg.n_layers
              << " heads=" << cfg.n_heads << "/" << cfg.n_kv_heads
              << " vocab=" << cfg.vocab_size
              << " max_seq=" << cfg.max_seq_len << "\n"
              << "  mmap size=" << std::fixed << std::setprecision(2)
              << (static_cast<double>(model.mapped_bytes()) / (1024.0 * 1024.0))
              << " MiB | load=" << load_ms << " ms\n";

    // 3. Prefill（当前用单步 forward 依次推进，后续接 GEMM 分块加速）
    const auto tp0 = Clock::now();
    int64_t pos = 0;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        forward_token_f32(cfg, model.weights(), kv, state, prompt_ids[i], pos);
        ++pos;
    }
    const auto tp1 = Clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    std::cout << "  prefill: " << prompt_ids.size() << " tokens in "
              << prefill_ms << " ms ("
              << (static_cast<double>(prompt_ids.size()) / (prefill_ms / 1000.0))
              << " tok/s)\n";

    // 4. 可选：与 PyTorch FP32 首步 logits 全词表对拍
    if (!ref_logits_path.empty()) {
        verify_logits(state.logits, ref_logits_path);
    }

    // 5. Greedy Decode 循环（默认开启分算子耗时画像）
    std::vector<int64_t> gen_ids;
    gen_ids.reserve(static_cast<size_t>(gen_tokens));
    StepProfile decode_prof;
    double decode_ms = 0.0;
    if (gen_tokens > 0) {
        int64_t next_tok = argmax_f32(state.logits);
        gen_ids.push_back(next_tok);

        const auto td0 = Clock::now();
        for (int64_t step = 1; step < gen_tokens; ++step) {
            forward_token_f32(cfg, model.weights(), kv, state, next_tok, pos, &decode_prof);
            ++pos;
            next_tok = argmax_f32(state.logits);
            gen_ids.push_back(next_tok);
        }
        const auto td1 = Clock::now();
        decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    }

    std::cout << "\n=== Generated Token IDs (" << gen_ids.size() << ") ===\n  ";
    for (size_t i = 0; i < gen_ids.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << gen_ids[i];
    }
    std::cout << "\n";
    if (gen_tokens > 1) {
        const double tok_per_s = static_cast<double>(gen_tokens - 1) / (decode_ms / 1000.0);
        std::cout << "  decode: " << (gen_tokens - 1) << " steps in "
                  << std::fixed << std::setprecision(2) << decode_ms
                  << " ms (" << tok_per_s << " tok/s)\n";
        decode_prof.print(model.mapped_bytes(), cfg.weight_dtype);
    }

    struct rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) == 0) {
        const double rss_mib = static_cast<double>(ru.ru_maxrss) / 1024.0;
        const double cpu_s = (ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) +
                             (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1e-6;
        std::cout << "\n=== Process Resource Usage ===\n"
                  << "  Peak RSS    : " << std::fixed << std::setprecision(2) << rss_mib << " MiB\n"
                  << "  CPU time    : " << cpu_s << " s (user="
                  << (ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6) << " s, sys="
                  << (ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6) << " s)\n";
    }
    return 0;
}
