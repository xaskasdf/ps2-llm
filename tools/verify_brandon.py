#!/usr/bin/env python3
"""Verify brandon-tiny PSNT v3 Q4/Q8 against FP32 reference.

Loads the FP32 model from safetensors, loads the quantized PSNT file,
runs a forward pass for a ChatML prompt, and compares outputs.

Features tested: block sharing, DenseFormer DWA, value residual, register tokens.
"""
import argparse
import json
import math
import os
import struct
import sys
import numpy as np


# ---- BF16 loading ----

def bf16_to_f32(raw_bytes, shape):
    bf16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
    f32 = np.zeros(shape, dtype=np.float32)
    f32.view(np.uint32)[:] = bf16.astype(np.uint32) << 16
    return f32


def load_safetensors(path):
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_size))
        data_start = 8 + header_size
        tensors = {}
        for name, info in header.items():
            if name == '__metadata__':
                continue
            offsets = info['data_offsets']
            f.seek(data_start + offsets[0])
            raw = f.read(offsets[1] - offsets[0])
            if info['dtype'] == 'BF16':
                tensors[name] = bf16_to_f32(raw, info['shape'])
            elif info['dtype'] == 'F32':
                tensors[name] = np.frombuffer(raw, dtype=np.float32).reshape(info['shape']).copy()
            else:
                raise ValueError(f"Unsupported dtype {info['dtype']}")
    return tensors


# ---- PSNT v3 Q4 loading ----

def read_u32(f):
    return struct.unpack('<I', f.read(4))[0]

def read_i32(f):
    return struct.unpack('<i', f.read(4))[0]

def read_f32(f):
    return struct.unpack('<f', f.read(4))[0]

def read_floats(f, n):
    return np.frombuffer(f.read(n * 4), dtype=np.float32).copy()

def q4bytes_for(rows, cols):
    return (rows * cols + 1) // 2

def dequant_matrix_q4_perrow(f, rows, cols):
    """Read per-row Q4 and dequantize to float32."""
    scales = read_floats(f, rows)
    packed_size = q4bytes_for(rows, cols)
    packed = np.frombuffer(f.read(packed_size), dtype=np.uint8)

    mat = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            byte_idx = idx >> 1
            if idx & 1:
                nibble = int((packed[byte_idx] >> 4) & 0xF)
            else:
                nibble = int(packed[byte_idx] & 0xF)
            mat[r, c] = (nibble - 8) * scales[r]
    return mat


def dequant_matrix_q8_perrow(f, rows, cols):
    """Read per-row Q8 and dequantize to float32."""
    scales = read_floats(f, rows)
    raw = np.frombuffer(f.read(rows * cols), dtype=np.int8).reshape(rows, cols)
    mat = raw.astype(np.float32) * scales[:, np.newaxis]
    return mat


def load_psnt_v3(path):
    """Load PSNT v3 file, return dict with dequantized weights."""
    with open(path, 'rb') as f:
        magic = read_u32(f)
        assert magic == 0x544e5350, f"Bad magic: 0x{magic:X}"
        version = read_u32(f)
        assert version == 3, f"Expected v3, got v{version}"
        quant_type = read_u32(f)
        assert quant_type in (4, 8), f"Expected quant_type 4 or 8, got {quant_type}"
        dequant_matrix = dequant_matrix_q4_perrow if quant_type == 4 else dequant_matrix_q8_perrow
        qt_label = "Q4" if quant_type == 4 else "Q8"
        flags = read_u32(f)
        freq_blocks = read_u32(f)
        dim = read_i32(f)
        hidden_dim = read_i32(f)
        n_layers = read_i32(f)
        n_heads = read_i32(f)
        n_kv_heads = read_i32(f)
        vocab_size = read_i32(f)
        seq_len = read_i32(f)
        rope_theta = read_f32(f)
        n_unique = read_i32(f)
        n_registers = read_i32(f)

        kv_dim = dim * n_kv_heads // n_heads

        print(f"PSNT v3: dim={dim} hidden={hidden_dim} layers={n_layers} "
              f"unique={n_unique} vocab={vocab_size} registers={n_registers} "
              f"flags=0x{flags:X}")

        w = {}
        w['_meta'] = dict(dim=dim, hidden_dim=hidden_dim, n_layers=n_layers,
                          n_heads=n_heads, n_kv_heads=n_kv_heads,
                          vocab_size=vocab_size, seq_len=seq_len,
                          rope_theta=rope_theta, n_unique=n_unique,
                          n_registers=n_registers, flags=flags,
                          quant_type=quant_type)

        # 1. tok_emb
        print("  Loading tok_emb...")
        w['tok_emb'] = dequant_matrix(f, vocab_size, dim)

        # 2. rms_att
        w['rms_att'] = read_floats(f, n_unique * dim).reshape(n_unique, dim)

        # 3-6. attention weights
        print("  Loading attention weights...")
        w['wq'] = dequant_matrix(f, n_unique * dim, dim)
        w['wk'] = dequant_matrix(f, n_unique * kv_dim, dim)
        w['wv'] = dequant_matrix(f, n_unique * kv_dim, dim)
        w['wo'] = dequant_matrix(f, n_unique * dim, dim)

        # 7. rms_ffn
        w['rms_ffn'] = read_floats(f, n_unique * dim).reshape(n_unique, dim)

        # 8-10. FFN weights
        print("  Loading FFN weights...")
        w['w1'] = dequant_matrix(f, n_unique * hidden_dim, dim)
        w['w2'] = dequant_matrix(f, n_unique * dim, hidden_dim)
        w['w3'] = dequant_matrix(f, n_unique * hidden_dim, dim)

        # 11. rms_final
        w['rms_final'] = read_floats(f, dim)

        # 12. dwa_weights
        w['dwa'] = read_floats(f, n_layers * (n_layers + 1)).reshape(n_layers, n_layers + 1)

        # 13. register_tokens
        w['registers'] = read_floats(f, n_registers * dim).reshape(n_registers, dim)

    return w


# ---- Forward pass ----

def rmsnorm(x, weight, eps=1e-5):
    ss = np.mean(x * x) + eps
    return weight * (x / math.sqrt(ss))


def silu(x):
    return x * (1.0 / (1.0 + np.exp(-x)))


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def rope(q, k, pos, head_size, rope_theta):
    for i in range(0, head_size, 2):
        freq = 1.0 / (rope_theta ** (float(i) / head_size))
        cos_v = math.cos(pos * freq)
        sin_v = math.sin(pos * freq)
        v0, v1 = q[i], q[i + 1]
        q[i] = v0 * cos_v - v1 * sin_v
        q[i + 1] = v0 * sin_v + v1 * cos_v
    for i in range(0, head_size, 2):
        freq = 1.0 / (rope_theta ** (float(i) / head_size))
        cos_v = math.cos(pos * freq)
        sin_v = math.sin(pos * freq)
        v0, v1 = k[i], k[i + 1]
        k[i] = v0 * cos_v - v1 * sin_v
        k[i + 1] = v0 * sin_v + v1 * cos_v


def forward_brandon(weights, token, pos, kv_cache, is_register=False):
    """Run one forward step of the brandon model."""
    m = weights['_meta']
    dim = m['dim']
    hidden_dim = m['hidden_dim']
    n_layers = m['n_layers']
    n_heads = m['n_heads']
    n_kv_heads = m['n_kv_heads']
    n_unique = m['n_unique']
    n_registers = m['n_registers']
    head_size = dim // n_heads
    kv_dim = dim * n_kv_heads // n_heads
    kv_mul = n_heads // n_kv_heads
    rope_theta = m['rope_theta']

    # Embedding
    if is_register:
        x = weights['registers'][token].copy()
    else:
        x = weights['tok_emb'][token].copy()

    # DWA: all_h stores outputs from initial + each layer
    all_h = np.zeros((n_layers + 1, dim), dtype=np.float32)
    all_h[0] = x.copy()

    v_first = None  # value residual

    for l in range(n_layers):
        ul = l // 2  # unique layer index

        # Attention
        xb = rmsnorm(x, weights['rms_att'][ul])

        q = weights['wq'][ul * dim:(ul + 1) * dim] @ xb
        k = weights['wk'][ul * kv_dim:(ul + 1) * kv_dim] @ xb
        v = weights['wv'][ul * kv_dim:(ul + 1) * kv_dim] @ xb

        # Value residual
        if l == 0:
            v_first = v.copy()
        else:
            v = v + v_first

        # RoPE
        for h in range(n_heads):
            qh = q[h * head_size:(h + 1) * head_size]
            for i in range(0, head_size, 2):
                freq = 1.0 / (rope_theta ** (float(i) / head_size))
                cos_v = math.cos(pos * freq)
                sin_v = math.sin(pos * freq)
                v0, v1 = qh[i], qh[i + 1]
                qh[i] = v0 * cos_v - v1 * sin_v
                qh[i + 1] = v0 * sin_v + v1 * cos_v

        for h in range(n_kv_heads):
            kh = k[h * head_size:(h + 1) * head_size]
            for i in range(0, head_size, 2):
                freq = 1.0 / (rope_theta ** (float(i) / head_size))
                cos_v = math.cos(pos * freq)
                sin_v = math.sin(pos * freq)
                v0, v1 = kh[i], kh[i + 1]
                kh[i] = v0 * cos_v - v1 * sin_v
                kh[i + 1] = v0 * sin_v + v1 * cos_v

        # KV cache
        kv_cache['k'][l][pos] = k.copy()
        kv_cache['v'][l][pos] = v.copy()

        # Multi-head attention
        xb_out = np.zeros(dim, dtype=np.float32)
        for h in range(n_heads):
            qh = q[h * head_size:(h + 1) * head_size]
            att = np.zeros(pos + 1, dtype=np.float32)
            kv_h = h // kv_mul
            for t in range(pos + 1):
                kt = kv_cache['k'][l][t][kv_h * head_size:(kv_h + 1) * head_size]
                att[t] = np.dot(qh, kt) / math.sqrt(head_size)
            att = softmax(att)
            vh = np.zeros(head_size, dtype=np.float32)
            for t in range(pos + 1):
                vt = kv_cache['v'][l][t][kv_h * head_size:(kv_h + 1) * head_size]
                vh += att[t] * vt
            xb_out[h * head_size:(h + 1) * head_size] = vh

        # wo
        x2 = weights['wo'][ul * dim:(ul + 1) * dim] @ xb_out
        x = x + x2

        # FFN
        xb = rmsnorm(x, weights['rms_ffn'][ul])
        h1 = weights['w1'][ul * hidden_dim:(ul + 1) * hidden_dim] @ xb
        h3 = weights['w3'][ul * hidden_dim:(ul + 1) * hidden_dim] @ xb
        h1 = silu(h1) * h3
        x2 = weights['w2'][ul * dim:(ul + 1) * dim] @ h1
        x = x + x2

        # DWA
        all_h[l + 1] = x.copy()
        dwa_w = weights['dwa'][l]  # [l+2] weights for all_h[0..l+1]
        x_new = np.zeros(dim, dtype=np.float32)
        for j in range(l + 2):
            x_new += dwa_w[j] * all_h[j]
        x = x_new

    # Final norm + classifier
    x = rmsnorm(x, weights['rms_final'])
    logits = weights['tok_emb'] @ x  # shared weights
    return logits


def forward_fp32(tensors, token, pos, kv_cache, n_registers, is_register=False):
    """FP32 reference forward pass using the full layer weights."""
    cfg_dim = 256
    cfg_hidden = 720
    cfg_n_layers = 24
    cfg_n_heads = 8
    cfg_n_kv_heads = 2
    cfg_vocab = 8192
    cfg_rope_theta = 10000.0
    head_size = cfg_dim // cfg_n_heads
    kv_dim = cfg_dim * cfg_n_kv_heads // cfg_n_heads
    kv_mul = cfg_n_heads // cfg_n_kv_heads

    if is_register:
        reg = tensors['register_tokens'].reshape(n_registers, cfg_dim)
        x = reg[token].copy()
    else:
        x = tensors['tok_embeddings.weight'][token].copy()

    all_h = np.zeros((cfg_n_layers + 1, cfg_dim), dtype=np.float32)
    all_h[0] = x.copy()
    v_first = None

    dwa = tensors['dwa_weights']  # [24, 25]

    for l in range(cfg_n_layers):
        # Use _unique_layers for weight lookup to match C code
        ul = l // 2
        att_norm = tensors[f'_unique_layers.{ul}.attention_norm.weight']
        wq = tensors[f'_unique_layers.{ul}.attention.wq.weight']
        wk = tensors[f'_unique_layers.{ul}.attention.wk.weight']
        wv = tensors[f'_unique_layers.{ul}.attention.wv.weight']
        wo = tensors[f'_unique_layers.{ul}.attention.wo.weight']
        ffn_norm = tensors[f'_unique_layers.{ul}.ffn_norm.weight']
        w1 = tensors[f'_unique_layers.{ul}.feed_forward.w1.weight']
        w2 = tensors[f'_unique_layers.{ul}.feed_forward.w2.weight']
        w3 = tensors[f'_unique_layers.{ul}.feed_forward.w3.weight']

        xb = rmsnorm(x, att_norm)
        q_out = wq @ xb
        k_out = wk @ xb
        v_out = wv @ xb

        if l == 0:
            v_first = v_out.copy()
        else:
            v_out = v_out + v_first

        # RoPE
        for h in range(cfg_n_heads):
            qh = q_out[h * head_size:(h + 1) * head_size]
            for i in range(0, head_size, 2):
                freq = 1.0 / (cfg_rope_theta ** (float(i) / head_size))
                cos_v = math.cos(pos * freq)
                sin_v = math.sin(pos * freq)
                v0, v1 = qh[i], qh[i + 1]
                qh[i] = v0 * cos_v - v1 * sin_v
                qh[i + 1] = v0 * sin_v + v1 * cos_v

        for h in range(cfg_n_kv_heads):
            kh = k_out[h * head_size:(h + 1) * head_size]
            for i in range(0, head_size, 2):
                freq = 1.0 / (cfg_rope_theta ** (float(i) / head_size))
                cos_v = math.cos(pos * freq)
                sin_v = math.sin(pos * freq)
                v0, v1 = kh[i], kh[i + 1]
                kh[i] = v0 * cos_v - v1 * sin_v
                kh[i + 1] = v0 * sin_v + v1 * cos_v

        kv_cache['k'][l][pos] = k_out.copy()
        kv_cache['v'][l][pos] = v_out.copy()

        xb_out = np.zeros(cfg_dim, dtype=np.float32)
        for h in range(cfg_n_heads):
            qh = q_out[h * head_size:(h + 1) * head_size]
            att = np.zeros(pos + 1, dtype=np.float32)
            kv_h = h // kv_mul
            for t in range(pos + 1):
                kt = kv_cache['k'][l][t][kv_h * head_size:(kv_h + 1) * head_size]
                att[t] = np.dot(qh, kt) / math.sqrt(head_size)
            att = softmax(att)
            vh = np.zeros(head_size, dtype=np.float32)
            for t in range(pos + 1):
                vt = kv_cache['v'][l][t][kv_h * head_size:(kv_h + 1) * head_size]
                vh += att[t] * vt
            xb_out[h * head_size:(h + 1) * head_size] = vh

        x2 = wo @ xb_out
        x = x + x2

        xb = rmsnorm(x, ffn_norm)
        h1 = w1 @ xb
        h3 = w3 @ xb
        h1 = silu(h1) * h3
        x2 = w2 @ h1
        x = x + x2

        all_h[l + 1] = x.copy()
        dwa_w = dwa[l]
        x_new = np.zeros(cfg_dim, dtype=np.float32)
        for j in range(l + 2):
            x_new += dwa_w[j] * all_h[j]
        x = x_new

    x = rmsnorm(x, tensors['norm.weight'])
    logits = tensors['tok_embeddings.weight'] @ x
    return logits


def cos_sim(a, b):
    dot = np.dot(a, b)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(dot / (na * nb))


def load_tokenizer(tok_model_path):
    """Load SentencePiece tokenizer for text generation."""
    try:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor()
        sp.Load(tok_model_path)
        return sp
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Verify brandon PSNT v3 Q4/Q8")
    ap.add_argument('safetensors', help='FP32 model.safetensors')
    ap.add_argument('psnt', help='PSNT v3 Q4 file')
    ap.add_argument('--tokenizer', default=None, help='tokenizer.model for text gen')
    ap.add_argument('--gen-tokens', type=int, default=32, help='tokens to generate')
    args = ap.parse_args()

    print("=== Loading FP32 model ===")
    tensors = load_safetensors(args.safetensors)

    print("\n=== Loading PSNT v3 ===")
    psnt = load_psnt_v3(args.psnt)
    meta = psnt['_meta']

    n_layers = meta['n_layers']
    n_registers = meta['n_registers']
    dim = meta['dim']
    kv_dim = dim * meta['n_kv_heads'] // meta['n_heads']
    seq_len = meta['seq_len']

    # --- Test 1: Embedding cosine similarity ---
    print("\n=== Test 1: Embedding quality ===")
    fp32_emb = tensors['tok_embeddings.weight']
    qt_emb = psnt['tok_emb']
    qt_label = f"Q{meta.get('quant_type', 4)}"
    sims = []
    for i in range(0, meta['vocab_size'], max(1, meta['vocab_size'] // 100)):
        sims.append(cos_sim(fp32_emb[i], qt_emb[i]))
    avg_sim = np.mean(sims)
    min_sim = np.min(sims)
    print(f"  Embedding cos_sim: avg={avg_sim:.6f} min={min_sim:.6f}")

    # --- Test 2: Single token forward pass comparison ---
    print("\n=== Test 2: Forward pass comparison (token=4, pos=4) ===")

    # FP32 forward
    kv_fp32 = {
        'k': np.zeros((n_layers, seq_len + n_registers, kv_dim), dtype=np.float32),
        'v': np.zeros((n_layers, seq_len + n_registers, kv_dim), dtype=np.float32)
    }
    # Process register tokens
    for r in range(n_registers):
        forward_fp32(tensors, r, r, kv_fp32, n_registers, is_register=True)
    logits_fp32 = forward_fp32(tensors, 4, n_registers, kv_fp32, n_registers, is_register=False)

    # Q4 forward
    kv_q4 = {
        'k': np.zeros((n_layers, seq_len + n_registers, kv_dim), dtype=np.float32),
        'v': np.zeros((n_layers, seq_len + n_registers, kv_dim), dtype=np.float32)
    }
    for r in range(n_registers):
        forward_brandon(psnt, r, r, kv_q4, is_register=True)
    logits_q4 = forward_brandon(psnt, 4, n_registers, kv_q4, is_register=False)

    logit_sim = cos_sim(logits_fp32, logits_q4)
    top_fp32 = np.argsort(logits_fp32)[-10:][::-1]
    top_q4 = np.argsort(logits_q4)[-10:][::-1]
    print(f"  Logit cos_sim: {logit_sim:.6f}")
    print(f"  FP32 top-5: {top_fp32[:5].tolist()}")
    print(f"  {qt_label:4s} top-5: {top_q4[:5].tolist()}")
    top5_overlap = len(set(top_fp32[:5].tolist()) & set(top_q4[:5].tolist()))
    print(f"  Top-5 overlap: {top5_overlap}/5")

    # --- Test 3: Greedy generation ---
    tok_path = args.tokenizer
    if tok_path is None:
        tok_dir = os.path.dirname(args.safetensors)
        candidate = os.path.join(tok_dir, 'tokenizer.model')
        if os.path.exists(candidate):
            tok_path = candidate

    sp = load_tokenizer(tok_path) if tok_path else None

    if sp is not None:
        print(f"\n=== Test 3: Greedy generation ({args.gen_tokens} tokens) ===")

        # ChatML: <|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n
        im_start = 4
        im_end = 5
        prompt_text = "user\nhello"
        prompt_ids = sp.Encode(prompt_text)
        asst_text = "\nassistant\n"
        asst_ids = sp.Encode(asst_text)
        tokens = [im_start] + prompt_ids + [im_end] + asst_ids[1:] + [im_start] + sp.Encode("assistant\n")

        # Hmm, let me simplify. The chat template is:
        # <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
        # Token IDs: im_start=4, encode("user\n"), encode(prompt), im_end=5, encode("\n"), im_start=4, encode("assistant\n")
        tokens = [im_start]
        tokens += sp.Encode("user\nhello")
        tokens += [im_end]
        tokens += sp.Encode("\n")
        tokens += [im_start]
        tokens += sp.Encode("assistant\n")

        print(f"  Prompt tokens ({len(tokens)}): {tokens[:20]}...")

        for label, fwd_fn, make_kv in [
            ("FP32", lambda tok, pos, kv, is_reg: forward_fp32(tensors, tok, pos, kv, n_registers, is_reg),
             lambda: {'k': np.zeros((n_layers, 300, kv_dim), np.float32),
                       'v': np.zeros((n_layers, 300, kv_dim), np.float32)}),
            (f"{qt_label:4s}", lambda tok, pos, kv, is_reg: forward_brandon(psnt, tok, pos, kv, is_reg),
             lambda: {'k': np.zeros((n_layers, 300, kv_dim), np.float32),
                       'v': np.zeros((n_layers, 300, kv_dim), np.float32)}),
        ]:
            kv = make_kv()
            pos = 0

            # Register tokens
            for r in range(n_registers):
                fwd_fn(r, pos, kv, True)
                pos += 1

            # Prefill prompt
            for tok in tokens:
                logits = fwd_fn(tok, pos, kv, False)
                pos += 1

            # Generate
            generated = []
            next_tok = int(np.argmax(logits))
            generated.append(next_tok)

            for _ in range(args.gen_tokens - 1):
                if next_tok == im_end or next_tok == 3:
                    break
                logits = fwd_fn(next_tok, pos, kv, False)
                pos += 1
                next_tok = int(np.argmax(logits))
                generated.append(next_tok)

            text = sp.Decode(generated)
            print(f"  {label}: {generated[:15]}...")
            print(f"  {label}: \"{text[:80]}\"")
    else:
        print("\n  (Skipping generation test - no tokenizer)")

    # --- Summary ---
    print("\n=== Summary ===")
    emb_ok = avg_sim > 0.95
    logit_ok = logit_sim > 0.85
    print(f"  Embedding cos_sim: {avg_sim:.4f} {'PASS' if emb_ok else 'FAIL'} (threshold: 0.95)")
    print(f"  Logit cos_sim:     {logit_sim:.4f} {'PASS' if logit_ok else 'FAIL'} (threshold: 0.85)")

    if emb_ok and logit_ok:
        print("  Overall: PASS")
        return 0
    else:
        print("  Overall: FAIL")
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
