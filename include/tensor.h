#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace mini_llm {

// TODO 1: 定义 DType 枚举 (FP32, FP16, INT8) 以及 dtype_bytes(DType)
enum class DType {
    FP32,
    FP16,
    INT8
};

inline size_t dtype_bytes(DType t) {
    switch(t) {
        case DType::FP32 : return 4;
        case DType::FP16 : return 2;
        case DType::INT8 : return 1;
    }
    return 0;
}

// TODO 2: 实现 64 字节对齐的 RAII 内存块 AlignedBuffer
// 要求：
//   - 构造时用 posix_memalign(&data_, 64, bytes) 分配（处理 bytes == 0）
//   - 析构时 std::free(data_)
//   - 禁止拷贝，支持移动构造与移动赋值
//   - 提供 data() 和 bytes()
class AlignedBuffer {
public:
    AlignedBuffer() = default;

    // 1. 构造函数：申请 64 字节对齐的内存
    explicit AlignedBuffer(size_t bytes) : bytes_(bytes) {
        if (bytes == 0) {
            return;
        }
        // posix_memalign 成功返回 0，对齐值必须是 2 的幂且为 sizeof(void*) 的倍数
        int ret = posix_memalign(&data_, 64, bytes);
        assert(ret == 0 && data_ != nullptr);
        (void)ret; // Release 模式下消除 unused variable 警告
        std::memset(data_, 0, bytes);
    }

    // 2. 析构函数：自动归还内存（free(nullptr) 在 C/C++ 中是安全无害的）
    ~AlignedBuffer() {
        std::free(data_);
    }

    // 3. 禁止拷贝（杜绝 Double Free 和意外拷贝大内存）
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    // 4. 移动构造：直接接管对方的指针，把对方掏空
    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), bytes_(other.bytes_) {
        other.data_ = nullptr;
        other.bytes_ = 0;
    }

    // 5. 移动赋值：面试手写智能指针必考三步走！
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {         // ① 防自赋值 (a = std::move(a))
            std::free(data_);         // ② 先释放自己原有的旧内存，防泄漏
            data_ = other.data_;      // ③ 接管对方资源，并把对方置空
            bytes_ = other.bytes_;
            other.data_ = nullptr;
            other.bytes_ = 0;
        }
        return *this;
    }

    // 6. 访问接口
    void* data() { return data_; }
    const void* data() const { return data_; }
    size_t bytes() const { return bytes_; }

private:
    void* data_ = nullptr;
    size_t bytes_ = 0;
};

// TODO 3: 实现零拷贝轻量张量视图 Tensor
// 要求：
//   - 成员：void* data, DType dtype, int ndim, int64_t shape[4]
//   - 静态构造辅助：from_1d(...) 和 from_2d(...)
//   - 方法：numel(), nbytes(), ptr<T>(), row(int64_t r)（仅对 2D 生效，零拷贝切第 r 行）
struct Tensor {
    void* data = nullptr;
    DType dtype = DType::FP32;
    int ndim = 0; // ndim 张量
    int64_t shape[4] = {0, 0, 0, 0}; // 张量的各个维度长度
    //1.静态工厂:快速构造 1D 向量 / 2D 矩阵视图
    static Tensor from_1d(void* ptr, int64_t d0, DType dt = DType::FP32) {
        Tensor t;
        t.data = ptr;
        t.dtype = dt;
        t.ndim = 1;
        t.shape[0] = d0;
        return t;
    }

    static Tensor from_2d(void* ptr, int64_t rows, int64_t cols, DType dt = DType::FP32) {
        Tensor t;
        t.data = ptr;
        t.dtype = dt;
        t.ndim = 2;
        t.shape[0] = rows;
        t.shape[1] = cols;
        return t;
    }

    //2. 元素总数 (ndim == 0 返回 0)
    int64_t numel() const {
        if (ndim == 0) return 0;
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) {
            n *= shape[i];
        }
        return n;
    }

    //3. 总字节数
    int64_t nbytes() const {
        return static_cast<size_t>(numel()) * dtype_bytes(dtype);
    }

    //4. 类型安全的指针获取 (同时提供非 const 和 const 版本, 算力只读入参必须用 const 版本)
    template <typename T>
    T* ptr() {
        return static_cast<T*>(data);
    }

    template <typename T>
    const T* ptr() const {
        return static_cast<const T*>(data);
    }

    //5. 从 2D 矩阵零拷贝切出第 r 行（返回 1D 视图，与原矩阵共享内存）
    Tensor row(int64_t r) const {
        assert(ndim == 2 && r >= 0 && r < shape[0]);
        assert(data != nullptr && shape[1] >= 0);

        size_t byte_offset = static_cast<size_t>(r) * static_cast<size_t>(shape[1])
                            * dtype_bytes(dtype);
        uint8_t* base = static_cast<uint8_t*>(data);
        return from_1d(base + byte_offset, shape[1], dtype);
    }
};

} // namespace mini_llm
