#include "tensor.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <utility>

using namespace mini_llm;

static void test_dtype_bytes() {
    assert(dtype_bytes(DType::FP32) == 4);
    assert(dtype_bytes(DType::FP16) == 2);
    assert(dtype_bytes(DType::INT8) == 1);
}

static void test_aligned_buffer() {
    AlignedBuffer empty(0);
    assert(empty.data() == nullptr);
    assert(empty.bytes() == 0);

    AlignedBuffer buf(256);
    assert(buf.data() != nullptr);
    assert(buf.bytes() == 256);
    assert(reinterpret_cast<uintptr_t>(buf.data()) % 64 == 0);

    // 验证初始清零
    auto* bytes = static_cast<uint8_t*>(buf.data());
    for (size_t i = 0; i < buf.bytes(); ++i) {
        assert(bytes[i] == 0);
    }
    bytes[0] = 42;

    // 移动构造
    void* orig_ptr = buf.data();
    AlignedBuffer moved(std::move(buf));
    assert(moved.data() == orig_ptr);
    assert(moved.bytes() == 256);
    assert(static_cast<uint8_t*>(moved.data())[0] == 42);
    assert(buf.data() == nullptr);
    assert(buf.bytes() == 0);

    // 移动赋值（覆盖已有内存）
    AlignedBuffer dst(128);
    dst = std::move(moved);
    assert(dst.data() == orig_ptr);
    assert(dst.bytes() == 256);
    assert(moved.data() == nullptr);
    assert(moved.bytes() == 0);

    // 防自赋值检查（通过指针绕过 GCC 的 -Wself-move 警告）
    AlignedBuffer* alias = &dst;
    dst = std::move(*alias);
    assert(dst.data() == orig_ptr);
    assert(dst.bytes() == 256);
}

static void test_tensor_views() {
    // 1D
    AlignedBuffer b1(16 * sizeof(float));
    Tensor v = Tensor::from_1d(b1.data(), 16, DType::FP32);
    assert(v.ndim == 1);
    assert(v.numel() == 16);
    assert(v.nbytes() == 64);

    // 2D FP32 零拷贝切行
    constexpr int64_t rows = 3, cols = 4;
    AlignedBuffer b2(rows * cols * sizeof(float));
    Tensor mat = Tensor::from_2d(b2.data(), rows, cols, DType::FP32);
    assert(mat.ndim == 2);
    assert(mat.numel() == rows * cols);
    assert(mat.nbytes() == rows * cols * 4);

    float* p = mat.ptr<float>();
    for (int64_t i = 0; i < rows * cols; ++i) {
        p[i] = static_cast<float>(i);
    }

    Tensor r0 = mat.row(0);
    assert(r0.ptr<float>() == p);
    assert(r0.shape[0] == cols);

    Tensor r2 = mat.row(2);
    assert(r2.ndim == 1);
    assert(r2.shape[0] == cols);
    assert(r2.dtype == DType::FP32);
    assert(r2.ptr<float>() == p + 2 * cols);
    assert(r2.ptr<float>()[3] == 11.0f);

    // 通过切片修改，原矩阵同步变化（证明零拷贝）
    r2.ptr<float>()[1] = -99.0f;
    assert(mat.ptr<float>()[2 * cols + 1] == -99.0f);

    // const 指针读取
    const Tensor& cmat = mat;
    assert(cmat.ptr<float>()[0] == 0.0f);

    // 2D INT8 切行（确保不是硬编码 sizeof(float)）
    AlignedBuffer b3(rows * cols * sizeof(int8_t));
    Tensor qmat = Tensor::from_2d(b3.data(), rows, cols, DType::INT8);
    int8_t* qp = qmat.ptr<int8_t>();
    for (int64_t i = 0; i < rows * cols; ++i) {
        qp[i] = static_cast<int8_t>(i - 5);
    }
    Tensor qr1 = qmat.row(1);
    assert(qr1.dtype == DType::INT8);
    assert(qr1.nbytes() == cols);
    assert(qr1.ptr<int8_t>() == qp + cols);
    assert(qr1.ptr<int8_t>()[2] == 1);
}

int main() {
    test_dtype_bytes();
    test_aligned_buffer();
    test_tensor_views();
    std::cout << "[PASS] All tensor tests passed!\n";
    return 0;
}
