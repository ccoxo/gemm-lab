#!/usr/bin/env python3
"""零 PyTorch 依赖：将 mini_edge_llm FP32 .bin 离线量化为 Q8_0 (group_size=32, 36B/块) .bin。

规则：
  - 所有 2D 权重矩阵（embed_tokens / wq / wk / wv / wo / w_gate / w_up / w_down / lm_head）
    按每 32 个元素一组对称量化为 BlockQ8_0 { float32 scale; int8 qs[32]; }
  - 所有 1D 参数（RMSNorm weight、QKV bias）保持 FP32，几乎不占空间且保护精度

用法：
  python3 scripts/quantize_q8.py models/qwen2.5-0.5b.bin models/qwen2.5-0.5b-q8.bin
"""

import argparse
import os
import struct
import sys

import numpy as np

MAGIC = 0x4D4C4C4D
VERSION = 1
HEADER_FMT = "<IIiiiiiiiiiiff72s"
GROUP_SIZE = 32
BLOCK_DTYPE = np.dtype([("scale", "<f4"), ("qs", "i1", (GROUP_SIZE,))])
assert BLOCK_DTYPE.itemsize == 36


def quantize_write_matrix(fin, fout, rows, cols):
    assert cols % GROUP_SIZE == 0, f"cols={cols} must be divisible by {GROUP_SIZE}"
    numel = rows * cols
    raw = np.fromfile(fin, dtype="<f4", count=numel)
    assert raw.size == numel, f"unexpected EOF reading matrix ({rows}x{cols})"

    blocks_f32 = raw.reshape(-1, GROUP_SIZE)
    max_abs = np.max(np.abs(blocks_f32), axis=1, keepdims=True)
    scales = (max_abs / 127.0).astype(np.float32)

    # 避免全零块除零
    safe_scales = np.where(scales > 0.0, scales, 1.0)
    qs = np.rint(blocks_f32 / safe_scales)
    qs = np.clip(qs, -127, 127).astype(np.int8)
    qs = np.where(scales > 0.0, qs, np.int8(0))

    packed = np.empty(blocks_f32.shape[0], dtype=BLOCK_DTYPE)
    packed["scale"] = scales[:, 0]
    packed["qs"] = qs
    packed.tofile(fout)
    return packed.nbytes


def copy_f32_vector(fin, fout, n):
    arr = np.fromfile(fin, dtype="<f4", count=n)
    assert arr.size == n, f"unexpected EOF reading vector ({n})"
    arr.tofile(fout)
    return arr.nbytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src", help="输入 FP32 .bin 路径")
    parser.add_argument("dst", help="输出 Q8_0 .bin 路径")
    args = parser.parse_args()

    with open(args.src, "rb") as fin:
        hdr_bytes = fin.read(128)
        assert len(hdr_bytes) == 128
        (
            magic, version, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
            vocab_size, max_seq_len, has_qkv_bias, tie_embeddings, dtype,
            rms_norm_eps, rope_theta, reserved,
        ) = struct.unpack(HEADER_FMT, hdr_bytes)

        if magic != MAGIC or version != VERSION or dtype != 0:
            print(f"[ERROR] unsupported input header: magic={hex(magic)} ver={version} dtype={dtype}")
            sys.exit(1)

        head_dim = dim // n_heads
        kv_dim = n_kv_heads * head_dim
        print(
            f"Quantizing FP32 -> Q8_0 (group={GROUP_SIZE}, 36B/blk): "
            f"dim={dim}, hidden={hidden_dim}, layers={n_layers}, vocab={vocab_size}"
        )

        os.makedirs(os.path.dirname(args.dst) or ".", exist_ok=True)
        out_bytes = 0
        with open(args.dst, "wb") as fout:
            out_hdr = struct.pack(
                HEADER_FMT,
                magic, version, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
                vocab_size, max_seq_len, has_qkv_bias, tie_embeddings,
                2,  # DType::INT8 (Q8_0)
                rms_norm_eps, rope_theta, reserved,
            )
            fout.write(out_hdr)
            out_bytes += len(out_hdr)

            out_bytes += quantize_write_matrix(fin, fout, vocab_size, dim)
            for l in range(n_layers):
                out_bytes += copy_f32_vector(fin, fout, dim)                # rms_att
                out_bytes += quantize_write_matrix(fin, fout, dim, dim)     # wq
                out_bytes += quantize_write_matrix(fin, fout, kv_dim, dim)  # wk
                out_bytes += quantize_write_matrix(fin, fout, kv_dim, dim)  # wv
                if has_qkv_bias:
                    out_bytes += copy_f32_vector(fin, fout, dim)            # bq
                    out_bytes += copy_f32_vector(fin, fout, kv_dim)         # bk
                    out_bytes += copy_f32_vector(fin, fout, kv_dim)         # bv
                out_bytes += quantize_write_matrix(fin, fout, dim, dim)     # wo
                out_bytes += copy_f32_vector(fin, fout, dim)                # rms_ffn
                out_bytes += quantize_write_matrix(fin, fout, hidden_dim, dim)  # w_gate
                out_bytes += quantize_write_matrix(fin, fout, hidden_dim, dim)  # w_up
                out_bytes += quantize_write_matrix(fin, fout, dim, hidden_dim)  # w_down
                if (l + 1) % 6 == 0 or l == n_layers - 1:
                    print(f"  quantized layer {l + 1}/{n_layers}")
            out_bytes += copy_f32_vector(fin, fout, dim)                    # rms_final
            if not tie_embeddings:
                out_bytes += quantize_write_matrix(fin, fout, vocab_size, dim)

        assert fin.read(1) == b"", "trailing bytes in source FP32 file!"

    src_size = os.path.getsize(args.src)
    dst_size = os.path.getsize(args.dst)
    assert dst_size == out_bytes
    print(
        f"Done! {args.src} ({src_size / (1024**2):.2f} MiB) -> "
        f"{args.dst} ({dst_size / (1024**2):.2f} MiB), ratio={src_size / dst_size:.2f}x"
    )


if __name__ == "__main__":
    main()
