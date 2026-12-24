#!/usr/bin/env python3
"""将 HuggingFace Qwen2 / LLaMA 模型导出为 mini_edge_llm 的极简 FP32 .bin 格式，
同时用 PyTorch FP32 生成一份参考 logits 供 C++ 引擎逐元素对齐。

用法示例：
  python3 scripts/export_qwen.py \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --out models/qwen2.5-0.5b.bin \
      --ref-dir models/ref_0.5b \
      --prompt "The capital of France is"
"""

import argparse
import json
import os
import struct
import sys

MAGIC = 0x4D4C4C4D  # "MLLM" (little-endian)
VERSION = 1
HEADER_FMT = "<IIiiiiiiiiiiff72s"
assert struct.calcsize(HEADER_FMT) == 128


def write_tensor_f32(f, tensor):
    import numpy as np
    arr = tensor.detach().to("cpu", dtype=tensor.dtype).float().contiguous().numpy()
    arr = np.ascontiguousarray(arr, dtype="<f4")
    f.write(arr.tobytes())
    return arr.size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", default="models/qwen2.5-0.5b.bin")
    parser.add_argument("--ref-dir", default="models/ref_0.5b")
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--gen-tokens", type=int, default=16)
    parser.add_argument("--skip-weights", action="store_true", help="仅重新生成参考 logits")
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        print(f"[ERROR] 缺少依赖: {e}")
        print("请先安装: pip install torch transformers safetensors accelerate")
        sys.exit(1)

    print(f"Loading {args.model} in FP32 on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()
    cfg = model.config

    dim = cfg.hidden_size
    hidden_dim = cfg.intermediate_size
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    n_kv_heads = getattr(cfg, "num_key_value_heads", n_heads)
    vocab_size = cfg.vocab_size
    rms_norm_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
    tie_embeddings = bool(getattr(cfg, "tie_word_embeddings", False))

    layer0_attn = model.model.layers[0].self_attn
    has_qkv_bias = layer0_attn.q_proj.bias is not None

    print(
        f"Config: dim={dim}, hidden_dim={hidden_dim}, n_layers={n_layers}, "
        f"n_heads={n_heads}, n_kv_heads={n_kv_heads}, vocab={vocab_size}, "
        f"qkv_bias={has_qkv_bias}, tie_emb={tie_embeddings}, "
        f"eps={rms_norm_eps}, theta={rope_theta}"
    )

    # 1. 导出 .bin 权重
    if not args.skip_weights:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        total_floats = 0
        with open(args.out, "wb") as f:
            hdr = struct.pack(
                HEADER_FMT,
                MAGIC,
                VERSION,
                dim,
                hidden_dim,
                n_layers,
                n_heads,
                n_kv_heads,
                vocab_size,
                args.max_seq_len,
                1 if has_qkv_bias else 0,
                1 if tie_embeddings else 0,
                0,  # FP32
                rms_norm_eps,
                rope_theta,
                b"\x00" * 72,
            )
            f.write(hdr)

            total_floats += write_tensor_f32(f, model.model.embed_tokens.weight)
            for l_idx, layer in enumerate(model.model.layers):
                total_floats += write_tensor_f32(f, layer.input_layernorm.weight)
                total_floats += write_tensor_f32(f, layer.self_attn.q_proj.weight)
                total_floats += write_tensor_f32(f, layer.self_attn.k_proj.weight)
                total_floats += write_tensor_f32(f, layer.self_attn.v_proj.weight)
                if has_qkv_bias:
                    total_floats += write_tensor_f32(f, layer.self_attn.q_proj.bias)
                    total_floats += write_tensor_f32(f, layer.self_attn.k_proj.bias)
                    total_floats += write_tensor_f32(f, layer.self_attn.v_proj.bias)
                total_floats += write_tensor_f32(f, layer.self_attn.o_proj.weight)
                total_floats += write_tensor_f32(f, layer.post_attention_layernorm.weight)
                total_floats += write_tensor_f32(f, layer.mlp.gate_proj.weight)
                total_floats += write_tensor_f32(f, layer.mlp.up_proj.weight)
                total_floats += write_tensor_f32(f, layer.mlp.down_proj.weight)
                if (l_idx + 1) % 6 == 0 or l_idx == n_layers - 1:
                    print(f"  exported layer {l_idx + 1}/{n_layers}")
            total_floats += write_tensor_f32(f, model.model.norm.weight)
            if not tie_embeddings:
                total_floats += write_tensor_f32(f, model.lm_head.weight)

        file_bytes = os.path.getsize(args.out)
        expected_bytes = 128 + total_floats * 4
        assert file_bytes == expected_bytes, f"size mismatch: {file_bytes} != {expected_bytes}"
        print(f"Saved {args.out} ({file_bytes / (1024**3):.3f} GiB, {total_floats} floats)")

    # 2. 生成 PyTorch FP32 参考 logits + greedy 续写 token
    os.makedirs(args.ref_dir, exist_ok=True)
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    print(f"Prompt: {args.prompt!r}")
    print(f"Prompt token IDs ({len(prompt_ids)}): {prompt_ids}")

    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
        last_logits = out.logits[0, -1].float().cpu()
        logits_path = os.path.join(args.ref_dir, "step0_logits.f32")
        last_logits.numpy().astype("<f4").tofile(logits_path)

        topk_vals, topk_ids = torch.topk(last_logits, k=10)

        # 继续贪心生成 args.gen_tokens 个 token，供 C++ 端到端对拍
        gen_ids = []
        past = out.past_key_values
        next_tok = int(topk_ids[0].item())
        gen_ids.append(next_tok)
        for _ in range(args.gen_tokens - 1):
            step_out = model(
                input_ids=torch.tensor([[next_tok]], dtype=torch.long),
                past_key_values=past,
                use_cache=True,
            )
            past = step_out.past_key_values
            next_tok = int(torch.argmax(step_out.logits[0, -1]).item())
            gen_ids.append(next_tok)

    gen_text = tokenizer.decode(gen_ids)
    print(f"PyTorch greedy tokens ({len(gen_ids)}): {gen_ids}")
    print(f"PyTorch greedy text: {gen_text!r}")

    ref = {
        "model": args.model,
        "prompt": args.prompt,
        "prompt_ids": prompt_ids,
        "gen_ids": gen_ids,
        "gen_text": gen_text,
        "step0_top10": [
            {"id": int(tid), "logit": float(val), "piece": tokenizer.decode([int(tid)])}
            for tid, val in zip(topk_ids.tolist(), topk_vals.tolist())
        ],
        "step0_logits_f32": logits_path,
    }
    ref_path = os.path.join(args.ref_dir, "ref.json")
    with open(ref_path, "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=2, ensure_ascii=False)
    print(f"Saved reference to {ref_path} and {logits_path}")


if __name__ == "__main__":
    main()
