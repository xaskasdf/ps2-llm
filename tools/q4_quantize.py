#!/usr/bin/env python3
"""Quantize llama2.c float32 .bin to Q4 format (4-bit with per-group scales).

Token embedding: per-row Q4 (scale = max(|row|) / 7, 2 values per byte)
Layer weights:   per-group Q4 with group_size=32 (scale per group of 32 along input dim)

Supports both 7-field (legacy) and 8-field (with rope_theta) .bin headers.
Writes PSNT v2 header with rope_theta.
"""
import argparse
import os
import struct
import sys
from array import array

GROUP_SIZE = 32

def read_i32_le(f):
    b = f.read(4)
    if len(b) != 4:
        raise EOFError("unexpected EOF")
    return struct.unpack('<i', b)[0]

def read_f32_le(f):
    b = f.read(4)
    if len(b) != 4:
        raise EOFError("unexpected EOF")
    return struct.unpack('<f', b)[0]

def read_f32_row(f, count):
    b = f.read(count * 4)
    if len(b) != count * 4:
        raise EOFError("unexpected EOF")
    arr = array('f')
    arr.frombytes(b)
    if sys.byteorder != 'little':
        arr.byteswap()
    return arr

def write_f32(out, value):
    out.write(struct.pack('<f', float(value)))

def q4bytes_for(rows, cols):
    """Number of packed bytes for rows*cols 4-bit values (2 per byte)."""
    total = rows * cols
    return (total + 1) // 2

def quantize_row_q4(row):
    """Per-row Q4: scale = max(|row|) / 7, q = clamp(round(v/scale), -8, 7).
    Returns (scale, packed_bytes).
    Packing: 2 values per byte, low nibble first, stored as (q + 8) in [0,15].
    """
    max_abs = 0.0
    for v in row:
        a = abs(v)
        if a > max_abs:
            max_abs = a
    scale = max_abs / 7.0 if max_abs > 0 else 1.0

    n = len(row)
    packed = bytearray((n + 1) // 2)
    for i, v in enumerate(row):
        q = int(round(v / scale))
        if q > 7:
            q = 7
        elif q < -8:
            q = -8
        u = (q + 8) & 0xF
        byte_idx = i >> 1
        if i & 1:
            packed[byte_idx] |= (u << 4)
        else:
            packed[byte_idx] = u
    return scale, packed

def quantize_matrix_q4_perrow(f, out, rows, cols):
    """Per-row Q4 quantization. Write all scales, then all packed bytes."""
    start = f.tell()
    scales = []
    for _ in range(rows):
        row = read_f32_row(f, cols)
        s, _ = quantize_row_q4(row)
        scales.append(s)
    for s in scales:
        write_f32(out, s)

    f.seek(start, os.SEEK_SET)
    for _ in range(rows):
        row = read_f32_row(f, cols)
        _, packed = quantize_row_q4(row)
        out.write(packed)

def quantize_matrix_q4_group(f, out, rows, cols, group_size=GROUP_SIZE):
    """Per-group Q4 quantization along the column (input) dimension.
    For each row, columns are split into groups of group_size.
    Each group has its own scale.

    File layout:
      1) All group scales: float[rows * groups_per_row]
      2) All packed bytes:  rows * q4bytes_for(1, cols) bytes
    """
    assert cols % group_size == 0, f"cols={cols} not divisible by group_size={group_size}"
    groups_per_row = cols // group_size

    start = f.tell()

    # Pass 1: compute and write all group scales
    all_scales = []
    for _ in range(rows):
        row = read_f32_row(f, cols)
        row_scales = []
        for g in range(groups_per_row):
            base = g * group_size
            max_abs = 0.0
            for j in range(group_size):
                a = abs(row[base + j])
                if a > max_abs:
                    max_abs = a
            s = max_abs / 7.0 if max_abs > 0 else 1.0
            row_scales.append(s)
        all_scales.append(row_scales)

    for row_scales in all_scales:
        for s in row_scales:
            write_f32(out, s)

    # Pass 2: quantize and write packed bytes
    f.seek(start, os.SEEK_SET)
    for r in range(rows):
        row = read_f32_row(f, cols)
        packed = bytearray((cols + 1) // 2)
        for g in range(groups_per_row):
            base = g * group_size
            s = all_scales[r][g]
            for j in range(group_size):
                idx = base + j
                q = int(round(row[idx] / s))
                if q > 7:
                    q = 7
                elif q < -8:
                    q = -8
                u = (q + 8) & 0xF
                byte_idx = idx >> 1
                if idx & 1:
                    packed[byte_idx] |= (u << 4)
                else:
                    packed[byte_idx] = u
        out.write(packed)

def copy_floats(f, out, count):
    chunk = 1024 * 1024
    bytes_left = count * 4
    while bytes_left > 0:
        take = min(bytes_left, chunk)
        b = f.read(take)
        if len(b) != take:
            raise EOFError("unexpected EOF")
        out.write(b)
        bytes_left -= take

def detect_layout(model_size, header_size, dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len):
    head_size = dim // n_heads
    kv_dim = dim * n_kv_heads // n_heads
    base_floats = 0
    base_floats += vocab * dim
    base_floats += n_layers * dim
    base_floats += n_layers * dim * dim
    base_floats += n_layers * dim * kv_dim
    base_floats += n_layers * dim * kv_dim
    base_floats += n_layers * dim * dim
    base_floats += n_layers * dim
    base_floats += n_layers * dim * hidden
    base_floats += n_layers * dim * hidden
    base_floats += n_layers * dim * hidden
    base_floats += dim

    remaining = (model_size - header_size) // 4
    if remaining < base_floats:
        return None
    remaining -= base_floats

    for shared in (0, 1):
        wcls_floats = 0 if shared else vocab * dim
        if remaining < wcls_floats:
            continue
        freq_floats = remaining - wcls_floats
        block = seq_len * head_size
        if block == 0:
            continue
        if freq_floats % block != 0:
            continue
        freq_blocks = freq_floats // block
        if freq_blocks < 0 or freq_blocks > 2:
            continue
        return shared, int(freq_blocks)

    return None

def main():
    ap = argparse.ArgumentParser(description="Quantize llama2.c .bin to Q4 format")
    ap.add_argument("input", help="input float32 .bin")
    ap.add_argument("output", help="output .psnt (Q4)")
    ap.add_argument("--group-size", type=int, default=GROUP_SIZE, help="group size for layer weight quantization")
    ap.add_argument("--rope-theta", type=float, default=None, help="override rope_theta (auto-detected from header)")
    args = ap.parse_args()

    model_size = os.path.getsize(args.input)
    gs = args.group_size

    with open(args.input, "rb") as f:
        dim = read_i32_le(f)
        hidden = read_i32_le(f)
        n_layers = read_i32_le(f)
        n_heads = read_i32_le(f)
        n_kv_heads = read_i32_le(f)
        vocab_signed = read_i32_le(f)
        seq_len = read_i32_le(f)

        shared = 1 if vocab_signed < 0 else 0
        vocab = abs(vocab_signed)

        # Try 8-field header (with rope_theta float at offset 28)
        rope_theta = 10000.0
        header_size = 7 * 4  # default: 7-field
        result_8 = detect_layout(model_size, 8 * 4, dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len)
        result_7 = detect_layout(model_size, 7 * 4, dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len)

        if result_8 is not None:
            # 8-field header works — read rope_theta
            rope_theta = read_f32_le(f)
            header_size = 8 * 4
            shared_detected, freq_blocks = result_8
            print(f"Detected 8-field header with rope_theta={rope_theta}")
        elif result_7 is not None:
            shared_detected, freq_blocks = result_7
            print(f"Detected 7-field header (legacy), using rope_theta={rope_theta}")
        else:
            raise ValueError("unable to infer model layout")

        if shared_detected != shared:
            shared = shared_detected

        # Command-line override
        if args.rope_theta is not None:
            rope_theta = args.rope_theta
            print(f"Overriding rope_theta={rope_theta}")

        kv_dim = dim * n_kv_heads // n_heads

        print(f"Model: dim={dim} hidden={hidden} layers={n_layers} heads={n_heads} "
              f"kv_heads={n_kv_heads} vocab={vocab} seq={seq_len}")
        print(f"Layout: shared={shared} freq_blocks={freq_blocks} group_size={gs} rope_theta={rope_theta}")

        # Verify dimensions are compatible with group size
        assert dim % gs == 0, f"dim={dim} not divisible by group_size={gs}"
        assert hidden % gs == 0, f"hidden_dim={hidden} not divisible by group_size={gs}"

        # Seek to payload start
        f.seek(header_size, os.SEEK_SET)

        with open(args.output, "wb") as out:
            # PSNT v2 Header (13 x 4 bytes = 52 bytes)
            out.write(struct.pack('<I', 0x544e5350))  # 'PSNT' magic
            out.write(struct.pack('<I', 2))           # version 2
            out.write(struct.pack('<I', 4))           # quant_type = 4 (Q4)
            out.write(struct.pack('<I', 1 if shared else 0))  # flags
            out.write(struct.pack('<I', freq_blocks))
            out.write(struct.pack('<i', dim))
            out.write(struct.pack('<i', hidden))
            out.write(struct.pack('<i', n_layers))
            out.write(struct.pack('<i', n_heads))
            out.write(struct.pack('<i', n_kv_heads))
            out.write(struct.pack('<i', vocab))
            out.write(struct.pack('<i', seq_len))
            out.write(struct.pack('<f', rope_theta))  # v2: rope_theta

            # Token embedding (per-row Q4)
            print("Quantizing token embedding (per-row Q4)...")
            quantize_matrix_q4_perrow(f, out, vocab, dim)

            # rms_att_weight (float)
            print("Copying rms_att_weight...")
            copy_floats(f, out, n_layers * dim)

            # wq (per-group Q4)
            print("Quantizing wq (per-group Q4)...")
            quantize_matrix_q4_group(f, out, n_layers * dim, dim, gs)

            # wk (per-group Q4)
            print("Quantizing wk (per-group Q4)...")
            quantize_matrix_q4_group(f, out, n_layers * kv_dim, dim, gs)

            # wv (per-group Q4)
            print("Quantizing wv (per-group Q4)...")
            quantize_matrix_q4_group(f, out, n_layers * kv_dim, dim, gs)

            # wo (per-group Q4)
            print("Quantizing wo (per-group Q4)...")
            quantize_matrix_q4_group(f, out, n_layers * dim, dim, gs)

            # rms_ffn_weight (float)
            print("Copying rms_ffn_weight...")
            copy_floats(f, out, n_layers * dim)

            # w1 (per-group Q4)
            print("Quantizing w1 (per-group Q4)...")
            quantize_matrix_q4_group(f, out, n_layers * hidden, dim, gs)

            # w2 (per-group Q4) - note: w2 has shape (dim, hidden_dim)
            print("Quantizing w2 (per-group Q4)...")
            quantize_matrix_q4_group(f, out, n_layers * dim, hidden, gs)

            # w3 (per-group Q4)
            print("Quantizing w3 (per-group Q4)...")
            quantize_matrix_q4_group(f, out, n_layers * hidden, dim, gs)

            # rms_final_weight (float)
            print("Copying rms_final_weight...")
            copy_floats(f, out, dim)

            # freq_cis blocks
            if freq_blocks > 0:
                head_size = dim // n_heads
                print(f"Copying freq_cis ({freq_blocks} blocks)...")
                copy_floats(f, out, freq_blocks * seq_len * head_size)

            # wcls (if not shared)
            if not shared:
                print("Quantizing wcls (per-row Q4)...")
                quantize_matrix_q4_perrow(f, out, vocab, dim)

    out_size = os.path.getsize(args.output)
    print(f"Wrote {args.output} ({out_size} bytes, {out_size / 1024 / 1024:.1f} MB)")
    print(f"  shared={shared}, freq_blocks={freq_blocks}, quant_type=4, group_size={gs}, rope_theta={rope_theta}")

if __name__ == "__main__":
    main()
