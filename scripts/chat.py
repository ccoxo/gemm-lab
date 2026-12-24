#!/usr/bin/env python3
"""与你手写的 MiniEdgeLLM C++ 引擎进行多轮流式对话（支持 Host 和 Android 真机！）。

说明：
  - Python 仅负责 ChatML 模板拼接和 Tokenizer 编解码；
  - 100% 的推理与 KV Cache 复用都在 C++ mini_llm --repl 进程中完成！

用法：
  # 本机 Host 对话（默认 Q8_0, 8 线程）
  python3 scripts/chat.py

  # 直接跟手机 23013RK75C 上运行的 C++ 引擎流式对话（4 大核）
  python3 scripts/chat.py --android

命令：
  /reset   清空多轮上下文（重置 KV Cache）
  /exit    退出对话
"""

import argparse
import os
import subprocess
import sys


def load_tokenizer(model_name):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        return AutoTokenizer.from_pretrained(model_name)


def build_engine_cmd(args):
    if args.android:
        adb_bin = args.adb
        if not adb_bin:
            for cand in ["/mnt/c/platform-tools/adb.exe", "adb"]:
                if os.path.exists(cand) or cand == "adb":
                    adb_bin = cand
                    break
        remote_cmd = f"taskset {args.taskset} {args.remote_bin} --repl --threads {args.threads} {args.remote_model}"
        return [adb_bin, "shell", remote_cmd]
    return [args.bin, "--repl", "--threads", str(args.threads), args.model]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--bin", default="./build-host/mini_llm")
    parser.add_argument("--model", default="models/qwen2.5-0.5b-q8.bin")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-new", type=int, default=200)
    parser.add_argument("--system", default="You are a helpful assistant.")
    parser.add_argument("--android", action="store_true", help="连接到安卓真机上的 mini_llm 对话")
    parser.add_argument("--adb", default="")
    parser.add_argument("--taskset", default="f0", help="Android CPU 掩码（默认 f0 = cpu4-7 性能核）")
    parser.add_argument("--remote-bin", default="/data/local/tmp/mini_llm")
    parser.add_argument("--remote-model", default="/data/local/tmp/qwen2.5-0.5b-q8.bin")
    args = parser.parse_args()

    if args.threads is None:
        args.threads = 4 if args.android else 8

    tokenizer = load_tokenizer(args.tokenizer)
    stop_ids = []
    for tok in ["<|im_end|>", "<|endoftext|>"]:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in stop_ids:
        stop_ids.append(int(tokenizer.eos_token_id))
    stop_csv = ",".join(map(str, stop_ids))

    cmd = build_engine_cmd(args)
    target = f"Android (taskset {args.taskset}, {args.threads}T)" if args.android else f"Host ({args.threads}T)"
    print(f"Starting MiniEdgeLLM on {target}...")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    ready = proc.stdout.readline().strip()
    if not ready.startswith("READY"):
        err = proc.stderr.read()
        print(f"[ERROR] Engine failed to start: {ready!r}\n{err}")
        sys.exit(1)

    _, max_seq_str, _ = ready.split()
    max_seq = int(max_seq_str)
    print(f"Ready! max_seq_len={max_seq} | stop_ids={stop_ids}")
    print("输入问题直接回车；输入 /reset 清空上下文，/exit 退出。\n")

    messages = [{"role": "system", "content": args.system}]
    cached_ids = []

    try:
        while True:
            try:
                user_text = input("You> ").strip()
            except UnicodeDecodeError:
                print("[输入含损坏的 UTF-8 字节（如删除中文字符），请重新输入]\n")
                continue
            except EOFError:
                break
            if not user_text:
                continue
            if user_text in ("/exit", "/quit"):
                break
            if user_text == "/reset":
                messages = [{"role": "system", "content": args.system}]
                cached_ids = []
                proc.stdin.write("RESET\n")
                proc.stdin.flush()
                proc.stdout.readline()
                print("[Context cleared]\n")
                continue

            messages.append({"role": "user", "content": user_text})
            full_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            full_ids = tokenizer.encode(full_prompt, add_special_tokens=False)

            # 复用已有 KV Cache：前缀一致就只发新增的 delta tokens
            if cached_ids and full_ids[: len(cached_ids)] == cached_ids:
                delta_ids = full_ids[len(cached_ids) :]
            else:
                if cached_ids:
                    proc.stdin.write("RESET\n")
                    proc.stdin.flush()
                    proc.stdout.readline()
                delta_ids = full_ids

            if not delta_ids:
                messages.pop()
                continue

            ids_csv = ",".join(map(str, delta_ids))
            proc.stdin.write(f"GEN {args.max_new} {stop_csv} {ids_csv}\n")
            proc.stdin.flush()

            print("Assistant> ", end="", flush=True)
            reply_ids = []
            printed_len = 0
            decode_ms = 0.0
            ctx_pos = 0
            avg_attn_ms = None
            avg_gemv_ms = None
            failed = False

            while True:
                line = proc.stdout.readline()
                if not line:
                    print("\n[ERROR] engine exited unexpectedly")
                    failed = True
                    break
                line = line.strip()
                if line.startswith("TOK "):
                    tid = int(line[4:])
                    reply_ids.append(tid)
                    # 按累积序列解码，避免中文多字节 BPE token 截断出 
                    decoded = tokenizer.decode(reply_ids, skip_special_tokens=False)
                    if not decoded.endswith("\ufffd"):
                        print(decoded[printed_len:], end="", flush=True)
                        printed_len = len(decoded)
                elif line.startswith("END "):
                    parts = line.split()
                    decode_ms = float(parts[2])
                    ctx_pos = int(parts[3])
                    if len(parts) >= 6:
                        avg_attn_ms = float(parts[4])
                        avg_gemv_ms = float(parts[5])
                    break
                elif line.startswith("ERR "):
                    print(f"\n[Engine {line}]（如果 context_full，请输入 /reset 清空上下文）")
                    failed = True
                    break

            if failed:
                messages.pop()
                continue

            # 补吐最后可能残留的字符
            full_reply = tokenizer.decode(reply_ids, skip_special_tokens=False)
            if len(full_reply) > printed_len:
                print(full_reply[printed_len:], end="", flush=True)

            tok_s = (len(reply_ids) / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
            stats = f"{len(reply_ids)} tokens | {tok_s:.1f} tok/s | ctx={ctx_pos}/{max_seq}"
            if avg_attn_ms is not None and avg_gemv_ms is not None:
                stats += f" | attn={avg_attn_ms:.1f}ms gemv={avg_gemv_ms:.1f}ms"
            print(f"\n  [{stats}]\n")

            messages.append({"role": "assistant", "content": full_reply})
            cached_ids = full_ids + reply_ids
    except KeyboardInterrupt:
        print()
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        except Exception:
            pass
        proc.terminate()
        proc.wait(timeout=3)


if __name__ == "__main__":
    main()
