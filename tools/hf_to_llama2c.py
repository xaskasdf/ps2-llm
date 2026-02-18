#!/usr/bin/env python3
import argparse
import json
import os
import struct
import sys

import numpy as np
import torch


def write_i32(f, x: int) -> None:
    f.write(int(x).to_bytes(4, byteorder="little", signed=True))


def write_f32(f, x: float) -> None:
    f.write(struct.pack('<f', float(x)))


def write_f32s(f, arr: np.ndarray) -> None:
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if arr.dtype.byteorder not in ("<", "="):
        arr = arr.byteswap().newbyteorder("<")
    arr.tofile(f)


def get_config(model_dir: str) -> dict:
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_state(model_dir: str) -> dict:
    """Load model weights from safetensors or pytorch_model.bin."""
    # Try safetensors first
    st_path = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(st_path):
        from safetensors.torch import load_file
        print(f"loading {st_path} (safetensors)")
        return load_file(st_path)

    # Try pytorch_model.bin
    pt_path = os.path.join(model_dir, "pytorch_model.bin")
    if os.path.isfile(pt_path):
        print(f"loading {pt_path}")
        return torch.load(pt_path, map_location="cpu")

    raise FileNotFoundError(f"no model.safetensors or pytorch_model.bin in {model_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", help="HF model directory (with config.json)")
    ap.add_argument("output_bin", help="output llama2.c float .bin")
    args = ap.parse_args()

    cfg = get_config(args.model_dir)
    state = load_state(args.model_dir)

    dim = int(cfg["hidden_size"])
    hidden_dim = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    vocab_size = int(cfg["vocab_size"])
    seq_len = int(cfg.get("max_position_embeddings", cfg.get("max_seq_len", 0)))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    if seq_len <= 0:
        raise ValueError("could not determine seq_len from config")

    tie = bool(cfg.get("tie_word_embeddings", False))
    if tie:
        vocab_signed = -vocab_size
    else:
        vocab_signed = vocab_size

    print("config:")
    print(f"  dim={dim} hidden_dim={hidden_dim} n_layers={n_layers} n_heads={n_heads} n_kv_heads={n_kv_heads}")
    print(f"  vocab_size={vocab_size} seq_len={seq_len} tie_word_embeddings={tie}")
    print(f"  rope_theta={rope_theta}")

    with open(args.output_bin, "wb") as f:
        # header (7 ints + 1 float for rope_theta)
        write_i32(f, dim)
        write_i32(f, hidden_dim)
        write_i32(f, n_layers)
        write_i32(f, n_heads)
        write_i32(f, n_kv_heads)
        write_i32(f, vocab_signed)
        write_i32(f, seq_len)
        write_f32(f, rope_theta)  # extra field at offset 28

        # weights in llama2.c order
        def get(name: str) -> np.ndarray:
            if name not in state:
                raise KeyError(f"missing {name}")
            t = state[name].float().cpu()
            if isinstance(t, torch.Tensor):
                return t.detach().numpy()
            return np.array(t, dtype=np.float32)

        # token embedding
        write_f32s(f, get("model.embed_tokens.weight"))

        # per-layer
        for l in range(n_layers):
            prefix = f"model.layers.{l}."
            write_f32s(f, get(prefix + "input_layernorm.weight"))
        for l in range(n_layers):
            prefix = f"model.layers.{l}.self_attn."
            write_f32s(f, get(prefix + "q_proj.weight"))
        for l in range(n_layers):
            prefix = f"model.layers.{l}.self_attn."
            write_f32s(f, get(prefix + "k_proj.weight"))
        for l in range(n_layers):
            prefix = f"model.layers.{l}.self_attn."
            write_f32s(f, get(prefix + "v_proj.weight"))
        for l in range(n_layers):
            prefix = f"model.layers.{l}.self_attn."
            write_f32s(f, get(prefix + "o_proj.weight"))
        for l in range(n_layers):
            prefix = f"model.layers.{l}."
            write_f32s(f, get(prefix + "post_attention_layernorm.weight"))
        for l in range(n_layers):
            prefix = f"model.layers.{l}.mlp."
            write_f32s(f, get(prefix + "gate_proj.weight"))
        for l in range(n_layers):
            prefix = f"model.layers.{l}.mlp."
            write_f32s(f, get(prefix + "down_proj.weight"))
        for l in range(n_layers):
            prefix = f"model.layers.{l}.mlp."
            write_f32s(f, get(prefix + "up_proj.weight"))

        # final rms
        write_f32s(f, get("model.norm.weight"))

        # no freq_cis in this format

        # output projection if not tied
        if not tie:
            write_f32s(f, get("lm_head.weight"))

    out_size = os.path.getsize(args.output_bin)
    print(f"wrote {args.output_bin} ({out_size} bytes, {out_size / 1024 / 1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
