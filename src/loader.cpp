#include "loader.h"
#include "quant.h"

#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mini_llm {

MappedModel::~MappedModel() {
    close_mapping();
}

MappedModel::MappedModel(MappedModel&& other) noexcept
    : fd_(other.fd_),
      mapped_data_(other.mapped_data_),
      mapped_bytes_(other.mapped_bytes_),
      cfg_(other.cfg_),
      weights_(std::move(other.weights_)) {
    other.fd_ = -1;
    other.mapped_data_ = nullptr;
    other.mapped_bytes_ = 0;
    other.cfg_ = ModelConfig{};
}

MappedModel& MappedModel::operator=(MappedModel&& other) noexcept {
    if (this != &other) {
        close_mapping();
        fd_ = other.fd_;
        mapped_data_ = other.mapped_data_;
        mapped_bytes_ = other.mapped_bytes_;
        cfg_ = other.cfg_;
        weights_ = std::move(other.weights_);

        other.fd_ = -1;
        other.mapped_data_ = nullptr;
        other.mapped_bytes_ = 0;
        other.cfg_ = ModelConfig{};
    }
    return *this;
}

void MappedModel::close_mapping() {
    if (mapped_data_ != nullptr && mapped_data_ != MAP_FAILED) {
        munmap(mapped_data_, mapped_bytes_);
    }
    mapped_data_ = nullptr;
    mapped_bytes_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    cfg_ = ModelConfig{};
    weights_ = ModelWeights{};
}

bool MappedModel::load(const std::string& path) {
    close_mapping();

    // 1. 打开文件
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::cerr << "[MappedModel] open failed: " << path << "\n";
        return false;
    }

    // 2. 获取文件大小
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        std::cerr << "[MappedModel] fstat failed: " << path << "\n";
        ::close(fd);
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < sizeof(ModelFileHeader)) {
        std::cerr << "[MappedModel] file too small: " << path << "\n";
        ::close(fd);
        return false;
    }

    // 3. mmap 映射（失败返回 MAP_FAILED，不是 nullptr）
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        std::cerr << "[MappedModel] mmap failed: " << path << "\n";
        ::close(fd);
        return false;
    }

    // 失败统一清理：解除映射 + 关闭 fd
    auto fail = [&](const char* why) -> bool {
        std::cerr << "[MappedModel] " << why << ": " << path << "\n";
        ::munmap(mapped, file_size);
        ::close(fd);
        return false;
    };

    const uint8_t* base = static_cast<const uint8_t*>(mapped);

    // 4. 读取并校验文件头
    ModelFileHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));

    if (hdr.magic != kModelMagic || hdr.version != kModelVersion) return fail("bad magic/version");
    if (hdr.dtype != 0 && hdr.dtype != 2) return fail("unsupported dtype");
    if (hdr.dim <= 0 || hdr.hidden_dim <= 0 || hdr.n_layers <= 0) return fail("bad dims");
    if (hdr.n_heads <= 0 || hdr.dim % hdr.n_heads != 0) return fail("bad n_heads");
    if (hdr.n_kv_heads <= 0 || hdr.n_heads % hdr.n_kv_heads != 0) return fail("bad n_kv_heads");
    if (hdr.vocab_size <= 0 || hdr.max_seq_len <= 0) return fail("bad vocab/seq");
    if (hdr.has_qkv_bias != 0 && hdr.has_qkv_bias != 1) return fail("bad has_qkv_bias");
    if (hdr.tie_embeddings != 0 && hdr.tie_embeddings != 1) return fail("bad tie_embeddings");
    if (!(hdr.rms_norm_eps > 0.0f) || !(hdr.rope_theta > 0.0f)) return fail("bad eps/theta");

    // 5. 先构造局部 cfg / weights，全部成功后再提交给成员
    ModelConfig cfg;
    cfg.dim = hdr.dim;
    cfg.hidden_dim = hdr.hidden_dim;
    cfg.n_layers = hdr.n_layers;
    cfg.n_heads = hdr.n_heads;
    cfg.n_kv_heads = hdr.n_kv_heads;
    cfg.vocab_size = hdr.vocab_size;
    cfg.max_seq_len = hdr.max_seq_len;
    cfg.rms_norm_eps = hdr.rms_norm_eps;
    cfg.rope_theta = hdr.rope_theta;

    const DType mat_dtype = (hdr.dtype == 2) ? DType::INT8 : DType::FP32;
    cfg.weight_dtype = mat_dtype;
    if (mat_dtype == DType::INT8) {
        if (cfg.dim % kQ8GroupSize != 0 || cfg.hidden_dim % kQ8GroupSize != 0) {
            return fail("Q8_0 requires dim and hidden_dim divisible by 32");
        }
    }

    ModelWeights weights;
    const int64_t kv_dim = cfg.kv_dim();
    size_t offset = sizeof(ModelFileHeader);
    bool ok = true;

    // 6. 零拷贝切分权重：每次先检查剩余字节，再推进 offset
    //    （1D norm/bias 始终保持 FP32；2D 线性矩阵按 hdr.dtype 切 FP32 或 Q8_0 块）
    auto take_bytes = [&](size_t need) -> void* {
        if (!ok || need > file_size - offset) {
            ok = false;
            return nullptr;
        }
        void* p = const_cast<uint8_t*>(base + offset);
        offset += need;
        return p;
    };
    auto take_1d = [&](int64_t n) -> Tensor {
        void* p = take_bytes(static_cast<size_t>(n) * sizeof(float));
        return p ? Tensor::from_1d(p, n, DType::FP32) : Tensor{};
    };
    auto take_2d = [&](int64_t rows, int64_t cols) -> Tensor {
        size_t need = 0;
        if (mat_dtype == DType::INT8) {
            if (cols % kQ8GroupSize != 0) {
                ok = false;
                return Tensor{};
            }
            const size_t n_blocks = static_cast<size_t>(rows) * static_cast<size_t>(cols / kQ8GroupSize);
            need = n_blocks * sizeof(BlockQ8_0);
        } else {
            need = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(float);
        }
        void* p = take_bytes(need);
        return p ? Tensor::from_2d(p, rows, cols, mat_dtype) : Tensor{};
    };

    // 严格按导出顺序切分
    weights.embed_tokens = take_2d(cfg.vocab_size, cfg.dim);
    weights.layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        LayerWeights& lw = weights.layers[static_cast<size_t>(l)];
        lw.rms_att = take_1d(cfg.dim);
        lw.wq      = take_2d(cfg.dim, cfg.dim);
        lw.wk      = take_2d(kv_dim, cfg.dim);
        lw.wv      = take_2d(kv_dim, cfg.dim);
        if (hdr.has_qkv_bias) {
            lw.bq = take_1d(cfg.dim);
            lw.bk = take_1d(kv_dim);
            lw.bv = take_1d(kv_dim);
        }
        lw.wo      = take_2d(cfg.dim, cfg.dim);
        lw.rms_ffn = take_1d(cfg.dim);
        lw.w_gate  = take_2d(cfg.hidden_dim, cfg.dim);
        lw.w_up    = take_2d(cfg.hidden_dim, cfg.dim);
        lw.w_down  = take_2d(cfg.dim, cfg.hidden_dim);
    }
    weights.rms_final = take_1d(cfg.dim);
    if (!hdr.tie_embeddings) {
        weights.lm_head = take_2d(cfg.vocab_size, cfg.dim);
    }

    if (!ok) return fail("truncated weight data");
    if (offset != file_size) return fail("trailing bytes / size mismatch");

    // 7. 提交状态并返回成功
    fd_ = fd;
    mapped_data_ = mapped;
    mapped_bytes_ = file_size;
    cfg_ = cfg;
    weights_ = std::move(weights);
    return true;
}


} // namespace mini_llm
