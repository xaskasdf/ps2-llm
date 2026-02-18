#!/usr/bin/env python3
"""Convert brandon-tiny-10m safetensors (BF16) to BNET v3 per-row Q4 or Q8.

BNET v3 header (15 x uint32 = 60 bytes):
  magic=BNET, version=3, quant_type={4|8},
  flags (bit0:shared, bit1:denseformer, bit2:value_residual),
  freq_blocks=0, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
  vocab_size, seq_len, rope_theta(float), n_unique_layers, n_registers

Payload (per-row quantized for all matrices):
  Q4: scale = max(|row|)/7,  q = clamp(round(v/s),-8,7),  pack (q+8) 4-bit
  Q8: scale = max(|row|)/127, q = clamp(round(v/s),-127,127), store int8

  1. tok_emb: float[vocab] scales + packed(vocab, dim)
  2. rms_att_weight: float[n_unique * dim]
  3-6. wq/wk/wv/wo: float[rows] scales + packed(rows, cols)
  7. rms_ffn_weight: float[n_unique * dim]
  8-10. w1/w2/w3: float[rows] scales + packed(rows, cols)
  11. rms_final_weight: float[dim]
  12. dwa_weights: float[n_layers * (n_layers + 1)]
  13. register_tokens: float[n_registers * dim]
"""
import argparse
import json
import os
import struct
import sys
import numpy as np


def bf16_to_f32(raw_bytes, shape):
    """Convert raw BF16 bytes to float32 numpy array."""
    bf16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
    f32 = np.zeros(shape, dtype=np.float32)
    f32_view = f32.view(np.uint32)
    f32_view[:] = bf16.astype(np.uint32) << 16
    return f32


def load_safetensors(path):
    """Load safetensors file, return dict of name -> float32 numpy array."""
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_size))
        data_start = 8 + header_size
        tensors = {}
        for name, info in header.items():
            if name == '__metadata__':
                continue
            shape = info['shape']
            dtype = info['dtype']
            offsets = info['data_offsets']
            raw_size = offsets[1] - offsets[0]
            f.seek(data_start + offsets[0])
            raw = f.read(raw_size)
            if dtype == 'BF16':
                tensors[name] = bf16_to_f32(raw, shape)
            elif dtype == 'F32':
                tensors[name] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported dtype {dtype} for {name}")
    return tensors


def quantize_row_q4(row):
    """Per-row Q4: scale = max(|row|) / 7, q = clamp(round(v/scale), -8, 7).
    Pack as 2 values per byte, low nibble first, stored as (q + 8).
    """
    max_abs = np.max(np.abs(row))
    scale = max_abs / 7.0 if max_abs > 0 else 1.0

    q = np.round(row / scale).astype(np.int32)
    q = np.clip(q, -8, 7)
    u = (q + 8).astype(np.uint8)

    n = len(row)
    packed = bytearray((n + 1) // 2)
    for i in range(0, n - 1, 2):
        packed[i >> 1] = u[i] | (u[i + 1] << 4)
    if n & 1:
        packed[n >> 1] = u[n - 1]

    return float(scale), bytes(packed)


def write_matrix_q4_perrow(out, mat):
    """Per-row Q4: write all scales, then all packed bytes."""
    rows, cols = mat.shape
    scales = []
    packed_rows = []
    for r in range(rows):
        s, p = quantize_row_q4(mat[r])
        scales.append(s)
        packed_rows.append(p)
    for s in scales:
        out.write(struct.pack('<f', s))
    for p in packed_rows:
        out.write(p)


def quantize_row_q8(row):
    """Per-row Q8: scale = max(|row|) / 127, q = clamp(round(v/scale), -127, 127).
    Store as signed int8 (1 byte per value).
    """
    max_abs = np.max(np.abs(row))
    scale = max_abs / 127.0 if max_abs > 0 else 1.0

    q = np.round(row / scale).astype(np.int32)
    q = np.clip(q, -127, 127)
    return float(scale), q.astype(np.int8).tobytes()


def write_matrix_q8_perrow(out, mat):
    """Per-row Q8: write all scales, then all int8 bytes."""
    rows, cols = mat.shape
    scales = []
    packed_rows = []
    for r in range(rows):
        s, p = quantize_row_q8(mat[r])
        scales.append(s)
        packed_rows.append(p)
    for s in scales:
        out.write(struct.pack('<f', s))
    for p in packed_rows:
        out.write(p)


def write_floats(out, arr):
    """Write flat float32 array."""
    data = arr.astype(np.float32).tobytes()
    if sys.byteorder != 'little':
        data = np.frombuffer(data, dtype=np.float32).byteswap().tobytes()
    out.write(data)


def main():
    ap = argparse.ArgumentParser(
        description="Convert brandon-tiny safetensors to BNET v3 Q4/Q8")
    ap.add_argument('safetensors', help='input model.safetensors')
    ap.add_argument('output', help='output .bnet file')
    ap.add_argument('--config', default=None,
                    help='config.json path (default: same dir as safetensors)')
    ap.add_argument('--quant', choices=['q4', 'q8'], default='q4',
                    help='quantization: q4 (4-bit) or q8 (8-bit, default: q4)')
    args = ap.parse_args()

    quant_type = 4 if args.quant == 'q4' else 8
    write_matrix = write_matrix_q4_perrow if quant_type == 4 else write_matrix_q8_perrow
    quant_label = "per-row Q4" if quant_type == 4 else "per-row Q8"

    # Load config
    config_path = args.config
    if config_path is None:
        config_path = os.path.join(os.path.dirname(args.safetensors), 'config.json')
    with open(config_path) as f:
        cfg = json.load(f)

    dim = cfg['dim']
    hidden_dim = cfg['hidden_dim']
    n_layers = cfg['n_layers']
    n_heads = cfg['n_heads']
    n_kv_heads = cfg['n_kv_heads']
    vocab_size = cfg['vocab_size']
    seq_len = cfg['max_seq_len']
    rope_theta = cfg.get('rope_theta', 10000.0)
    n_registers = cfg.get('n_registers', 4)
    block_sharing = cfg.get('block_sharing', True)
    dense_former = cfg.get('dense_former', True)
    value_residual = cfg.get('value_residual', True)
    weight_tying = cfg.get('weight_tying', True)

    n_unique = n_layers // 2 if block_sharing else n_layers
    kv_dim = dim * n_kv_heads // n_heads

    print(f"Model: dim={dim} hidden={hidden_dim} layers={n_layers} "
          f"unique={n_unique} heads={n_heads} kv={n_kv_heads} "
          f"vocab={vocab_size} seq={seq_len}")
    print(f"Features: block_sharing={block_sharing} dense_former={dense_former} "
          f"value_residual={value_residual} n_registers={n_registers} "
          f"weight_tying={weight_tying}")

    # Load weights
    print("Loading safetensors...")
    tensors = load_safetensors(args.safetensors)

    # Build flags
    flags = 0
    if weight_tying:
        flags |= 1  # bit 0: shared weights
    if dense_former:
        flags |= 2  # bit 1: denseformer
    if value_residual:
        flags |= 4  # bit 2: value residual

    with open(args.output, 'wb') as out:
        # BNET v3 header (15 x uint32 = 60 bytes)
        out.write(struct.pack('<I', 0x54454e42))  # magic 'BNET'
        out.write(struct.pack('<I', 3))            # version 3
        out.write(struct.pack('<I', quant_type))     # quant_type
        out.write(struct.pack('<I', flags))
        out.write(struct.pack('<I', 0))            # freq_blocks = 0
        out.write(struct.pack('<i', dim))
        out.write(struct.pack('<i', hidden_dim))
        out.write(struct.pack('<i', n_layers))
        out.write(struct.pack('<i', n_heads))
        out.write(struct.pack('<i', n_kv_heads))
        out.write(struct.pack('<i', vocab_size))
        out.write(struct.pack('<i', seq_len))
        out.write(struct.pack('<f', rope_theta))
        out.write(struct.pack('<i', n_unique))
        out.write(struct.pack('<i', n_registers))

        print(f"Header: 60 bytes, flags=0x{flags:X}")

        # 1. Token embedding (per-row Q4)
        tok_emb = tensors['tok_embeddings.weight']  # [vocab, dim]
        assert tok_emb.shape == (vocab_size, dim), f"tok_emb shape {tok_emb.shape}"
        print(f"Quantizing tok_emb {tok_emb.shape}...")
        write_matrix(out, tok_emb)

        # 2. rms_att_weight (float, n_unique layers)
        print("Writing rms_att_weight...")
        for ul in range(n_unique):
            w = tensors[f'_unique_layers.{ul}.attention_norm.weight']
            write_floats(out, w.flatten())

        # 3. wq (per-row Q4, n_unique layers)
        print("Quantizing wq...")
        wq_all = np.concatenate([
            tensors[f'_unique_layers.{ul}.attention.wq.weight']
            for ul in range(n_unique)
        ], axis=0)  # [n_unique*dim, dim]
        write_matrix(out, wq_all)

        # 4. wk (per-row Q4)
        print("Quantizing wk...")
        wk_all = np.concatenate([
            tensors[f'_unique_layers.{ul}.attention.wk.weight']
            for ul in range(n_unique)
        ], axis=0)  # [n_unique*kv_dim, dim]
        write_matrix(out, wk_all)

        # 5. wv (per-row Q4)
        print("Quantizing wv...")
        wv_all = np.concatenate([
            tensors[f'_unique_layers.{ul}.attention.wv.weight']
            for ul in range(n_unique)
        ], axis=0)
        write_matrix(out, wv_all)

        # 6. wo (per-row Q4)
        print("Quantizing wo...")
        wo_all = np.concatenate([
            tensors[f'_unique_layers.{ul}.attention.wo.weight']
            for ul in range(n_unique)
        ], axis=0)
        write_matrix(out, wo_all)

        # 7. rms_ffn_weight (float, n_unique layers)
        print("Writing rms_ffn_weight...")
        for ul in range(n_unique):
            w = tensors[f'_unique_layers.{ul}.ffn_norm.weight']
            write_floats(out, w.flatten())

        # 8. w1 (per-row Q4)
        print("Quantizing w1...")
        w1_all = np.concatenate([
            tensors[f'_unique_layers.{ul}.feed_forward.w1.weight']
            for ul in range(n_unique)
        ], axis=0)  # [n_unique*hidden, dim]
        write_matrix(out, w1_all)

        # 9. w2 (per-row Q4)
        print("Quantizing w2...")
        w2_all = np.concatenate([
            tensors[f'_unique_layers.{ul}.feed_forward.w2.weight']
            for ul in range(n_unique)
        ], axis=0)  # [n_unique*dim, hidden]
        write_matrix(out, w2_all)

        # 10. w3 (per-row Q4)
        print("Quantizing w3...")
        w3_all = np.concatenate([
            tensors[f'_unique_layers.{ul}.feed_forward.w3.weight']
            for ul in range(n_unique)
        ], axis=0)
        write_matrix(out, w3_all)

        # 11. rms_final_weight (float)
        print("Writing rms_final_weight...")
        write_floats(out, tensors['norm.weight'].flatten())

        # 12. dwa_weights (float)
        dwa = tensors['dwa_weights']  # [n_layers, n_layers+1] = [24, 25]
        assert dwa.shape == (n_layers, n_layers + 1), f"dwa shape {dwa.shape}"
        print(f"Writing dwa_weights {dwa.shape}...")
        write_floats(out, dwa.flatten())

        # 13. register_tokens (float)
        reg = tensors['register_tokens']  # [1, n_registers, dim]
        reg = reg.reshape(n_registers, dim)
        print(f"Writing register_tokens {reg.shape}...")
        write_floats(out, reg.flatten())

    out_size = os.path.getsize(args.output)
    print(f"\nWrote {args.output} ({out_size} bytes, {out_size / 1024 / 1024:.2f} MB)")
    print(f"  version=3, quant_type={quant_type} ({quant_label}), flags=0x{flags:X}")
    print(f"  n_unique={n_unique}, n_registers={n_registers}")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
