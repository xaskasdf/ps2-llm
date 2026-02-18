#!/usr/bin/env python3
import argparse
import os
import struct
import sys
from array import array

def read_i32_le(f):
    b = f.read(4)
    if len(b) != 4:
        raise EOFError("unexpected EOF")
    return struct.unpack('<i', b)[0]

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

def qbytes_for(rows, cols):
    total = rows * cols
    return (total + 3) // 4

def quantize_row(row):
    # BitNet b1.58-style ternary with per-row scale.
    s = 0.0
    for v in row:
        s += abs(v)
    s = s / float(len(row)) if row else 0.0
    if s <= 0.0:
        s = 1.0
    out_bytes = bytearray((len(row) + 3) // 4)
    bi = 0
    shift = 0
    for v in row:
        q = int(round(v / s))
        if q > 1:
            q = 1
        elif q < -1:
            q = -1
        if q == 1:
            bits = 0x1
        elif q == -1:
            bits = 0x2
        else:
            bits = 0x0
        out_bytes[bi] |= (bits & 0x3) << shift
        shift += 2
        if shift == 8:
            shift = 0
            bi += 1
    return s, out_bytes

def detect_layout(model_size, dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len):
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

    remaining = (model_size - 7 * 4) // 4
    if remaining < base_floats:
        raise ValueError("model too small for base weights")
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

    raise ValueError("unable to infer freq blocks/shared")


def quantize_matrix(f, out, rows, cols):
    # Pass 1: scales
    start = f.tell()
    scales = []
    for _ in range(rows):
        row = read_f32_row(f, cols)
        s, _ = quantize_row(row)
        scales.append(s)
    for s in scales:
        write_f32(out, s)

    # Pass 2: packed bytes
    f.seek(start, os.SEEK_SET)
    for _ in range(rows):
        row = read_f32_row(f, cols)
        _, packed = quantize_row(row)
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


def main():
    ap = argparse.ArgumentParser(description="Quantize llama2.c .bin to BitNet ternary format")
    ap.add_argument("input", help="input float32 .bin")
    ap.add_argument("output", help="output .bnet")
    args = ap.parse_args()

    model_size = os.path.getsize(args.input)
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

        shared_detected, freq_blocks = detect_layout(model_size, dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len)
        if shared_detected != shared:
            shared = shared_detected

        with open(args.output, "wb") as out:
            out.write(struct.pack('<I', 0x54454e42))  # 'BNET'
            out.write(struct.pack('<I', 1))          # version
            out.write(struct.pack('<I', 1))          # quant_type: 1 = ternary
            out.write(struct.pack('<I', 1 if shared else 0))
            out.write(struct.pack('<I', freq_blocks))
            out.write(struct.pack('<i', dim))
            out.write(struct.pack('<i', hidden))
            out.write(struct.pack('<i', n_layers))
            out.write(struct.pack('<i', n_heads))
            out.write(struct.pack('<i', n_kv_heads))
            out.write(struct.pack('<i', vocab))
            out.write(struct.pack('<i', seq_len))

            # token embedding
            quantize_matrix(f, out, vocab, dim)

            # rms_att
            copy_floats(f, out, n_layers * dim)

            # wq
            quantize_matrix(f, out, n_layers * dim, dim)

            # wk
            kv_dim = dim * n_kv_heads // n_heads
            quantize_matrix(f, out, n_layers * kv_dim, dim)

            # wv
            quantize_matrix(f, out, n_layers * kv_dim, dim)

            # wo
            quantize_matrix(f, out, n_layers * dim, dim)

            # rms_ffn
            copy_floats(f, out, n_layers * dim)

            # w1
            quantize_matrix(f, out, n_layers * hidden, dim)

            # w2
            quantize_matrix(f, out, n_layers * dim, hidden)

            # w3
            quantize_matrix(f, out, n_layers * hidden, dim)

            # rms_final
            copy_floats(f, out, dim)

            # freq_cis blocks
            if freq_blocks > 0:
                head_size = dim // n_heads
                copy_floats(f, out, freq_blocks * seq_len * head_size)

            # wcls
            if not shared:
                quantize_matrix(f, out, vocab, dim)

    print(f"wrote {args.output} (shared={shared}, freq_blocks={freq_blocks})")

if __name__ == "__main__":
    main()
