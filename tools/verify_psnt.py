#!/usr/bin/env python3
"""Quick verification: compare PSNT ternary/Q4 inference with float32 reference."""
import struct
import sys
import numpy as np

Q4_GROUP_SIZE = 32

def read_i32(f):
    return struct.unpack('<i', f.read(4))[0]

def read_u32(f):
    return struct.unpack('<I', f.read(4))[0]

def read_f32_array(f, n):
    return np.frombuffer(f.read(n * 4), dtype='<f4').copy()

def unpack_ternary(data, rows, cols):
    """Unpack 2-bit ternary codes to int array (vectorized)."""
    total = rows * cols
    n_bytes = (total + 3) // 4
    raw = np.frombuffer(data[:n_bytes], dtype=np.uint8)
    lut = np.array([0, 1, -1, 0], dtype=np.float32)
    # Extract 4 values per byte
    v0 = lut[raw & 3]
    v1 = lut[(raw >> 2) & 3]
    v2 = lut[(raw >> 4) & 3]
    v3 = lut[(raw >> 6) & 3]
    result = np.empty(n_bytes * 4, dtype=np.float32)
    result[0::4] = v0
    result[1::4] = v1
    result[2::4] = v2
    result[3::4] = v3
    return result[:total].reshape(rows, cols)

def unpack_q4(data, rows, cols):
    """Unpack 4-bit values (2 per byte, low nibble first) to signed array (vectorized)."""
    total = rows * cols
    n_bytes = (total + 1) // 2
    raw = np.frombuffer(data[:n_bytes], dtype=np.uint8)
    low = (raw & 0xF).astype(np.float32) - 8.0
    high = ((raw >> 4) & 0xF).astype(np.float32) - 8.0
    result = np.empty(n_bytes * 2, dtype=np.float32)
    result[0::2] = low
    result[1::2] = high
    return result[:total].reshape(rows, cols)

def qbytes_for(rows, cols):
    return (rows * cols + 3) // 4

def q4bytes_for(rows, cols):
    return (rows * cols + 1) // 2

def load_psnt(path):
    """Load PSNT file, return config + weights."""
    with open(path, 'rb') as f:
        magic = read_u32(f)
        assert magic == 0x544e5350, f"bad magic: {hex(magic)}"
        version = read_u32(f)
        quant_type = read_u32(f)
        flags = read_u32(f)
        freq_blocks = read_u32(f)
        dim = read_i32(f)
        hidden_dim = read_i32(f)
        n_layers = read_i32(f)
        n_heads = read_i32(f)
        n_kv_heads = read_i32(f)
        vocab_size = read_i32(f)
        seq_len = read_i32(f)
        shared = (flags & 1) != 0

        # v2: rope_theta at offset 48
        rope_theta = 10000.0
        if version >= 2:
            rope_theta = struct.unpack('<f', f.read(4))[0]

        print(f"PSNT: dim={dim} hidden={hidden_dim} layers={n_layers} heads={n_heads} "
              f"kv_heads={n_kv_heads} vocab={vocab_size} seq={seq_len} shared={shared} "
              f"freq_blocks={freq_blocks} quant_type={quant_type} rope_theta={rope_theta}")

        kv_dim = dim * n_kv_heads // n_heads

        if quant_type == 4:
            return _load_psnt_q4(f, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
                                 vocab_size, seq_len, shared, kv_dim, freq_blocks, rope_theta)
        elif quant_type == 1:
            return _load_psnt_ternary(f, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
                                      vocab_size, seq_len, shared, kv_dim, freq_blocks, rope_theta)
        else:
            raise ValueError(f"unsupported quant_type={quant_type}")

def _load_psnt_q4(f, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
                   vocab_size, seq_len, shared, kv_dim, freq_blocks, rope_theta=10000.0):
    """Load Q4 PSNT file."""
    groups_per_dim = dim // Q4_GROUP_SIZE
    groups_per_hidden = hidden_dim // Q4_GROUP_SIZE

    # Token embedding (per-row Q4)
    tok_scales = read_f32_array(f, vocab_size)
    tok_packed = np.frombuffer(f.read(q4bytes_for(vocab_size, dim)), dtype=np.uint8)
    tok_mat = unpack_q4(tok_packed, vocab_size, dim)
    tok_emb = tok_mat * tok_scales[:, None]

    # rms_att
    rms_att = read_f32_array(f, n_layers * dim).reshape(n_layers, dim)

    # wq: group scales then packed
    wq_group_scales = read_f32_array(f, n_layers * dim * groups_per_dim).reshape(n_layers, dim, groups_per_dim)
    wq_packed_bytes = f.read(n_layers * q4bytes_for(dim, dim))

    # wk
    wk_group_scales = read_f32_array(f, n_layers * kv_dim * groups_per_dim).reshape(n_layers, kv_dim, groups_per_dim)
    wk_packed_bytes = f.read(n_layers * q4bytes_for(kv_dim, dim))

    # wv
    wv_group_scales = read_f32_array(f, n_layers * kv_dim * groups_per_dim).reshape(n_layers, kv_dim, groups_per_dim)
    wv_packed_bytes = f.read(n_layers * q4bytes_for(kv_dim, dim))

    # wo
    wo_group_scales = read_f32_array(f, n_layers * dim * groups_per_dim).reshape(n_layers, dim, groups_per_dim)
    wo_packed_bytes = f.read(n_layers * q4bytes_for(dim, dim))

    # rms_ffn
    rms_ffn = read_f32_array(f, n_layers * dim).reshape(n_layers, dim)

    # w1
    w1_group_scales = read_f32_array(f, n_layers * hidden_dim * groups_per_dim).reshape(n_layers, hidden_dim, groups_per_dim)
    w1_packed_bytes = f.read(n_layers * q4bytes_for(hidden_dim, dim))

    # w2 (shape: dim x hidden_dim)
    w2_group_scales = read_f32_array(f, n_layers * dim * groups_per_hidden).reshape(n_layers, dim, groups_per_hidden)
    w2_packed_bytes = f.read(n_layers * q4bytes_for(dim, hidden_dim))

    # w3
    w3_group_scales = read_f32_array(f, n_layers * hidden_dim * groups_per_dim).reshape(n_layers, hidden_dim, groups_per_dim)
    w3_packed_bytes = f.read(n_layers * q4bytes_for(hidden_dim, dim))

    # rms_final
    rms_final = read_f32_array(f, dim)

    return {
        'quant_type': 4, 'rope_theta': rope_theta,
        'dim': dim, 'hidden_dim': hidden_dim, 'n_layers': n_layers,
        'n_heads': n_heads, 'n_kv_heads': n_kv_heads,
        'vocab_size': vocab_size, 'seq_len': seq_len, 'shared': shared,
        'kv_dim': kv_dim,
        'tok_emb': tok_emb, 'tok_scales': tok_scales, 'tok_packed': tok_packed,
        'rms_att': rms_att, 'rms_ffn': rms_ffn, 'rms_final': rms_final,
        'wq_group_scales': wq_group_scales, 'wq_packed_bytes': wq_packed_bytes,
        'wk_group_scales': wk_group_scales, 'wk_packed_bytes': wk_packed_bytes,
        'wv_group_scales': wv_group_scales, 'wv_packed_bytes': wv_packed_bytes,
        'wo_group_scales': wo_group_scales, 'wo_packed_bytes': wo_packed_bytes,
        'w1_group_scales': w1_group_scales, 'w1_packed_bytes': w1_packed_bytes,
        'w2_group_scales': w2_group_scales, 'w2_packed_bytes': w2_packed_bytes,
        'w3_group_scales': w3_group_scales, 'w3_packed_bytes': w3_packed_bytes,
    }

def _load_psnt_ternary(f, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
                        vocab_size, seq_len, shared, kv_dim, freq_blocks, rope_theta=10000.0):
    """Load ternary PSNT file."""
    # Token embedding
    tok_scales = read_f32_array(f, vocab_size)
    tok_packed = np.frombuffer(f.read(qbytes_for(vocab_size, dim)), dtype=np.uint8)
    tok_mat = unpack_ternary(tok_packed, vocab_size, dim)
    tok_emb = tok_mat * tok_scales[:, None]

    # rms_att
    rms_att = read_f32_array(f, n_layers * dim).reshape(n_layers, dim)

    # wq: scales then packed
    wq_scales = read_f32_array(f, n_layers * dim).reshape(n_layers, dim)
    wq_packed_bytes = f.read(n_layers * qbytes_for(dim, dim))
    wq_packed = np.frombuffer(wq_packed_bytes, dtype=np.uint8)

    # wk
    wk_scales = read_f32_array(f, n_layers * kv_dim).reshape(n_layers, kv_dim)
    wk_packed_bytes = f.read(n_layers * qbytes_for(kv_dim, dim))

    # wv
    wv_scales = read_f32_array(f, n_layers * kv_dim).reshape(n_layers, kv_dim)
    wv_packed_bytes = f.read(n_layers * qbytes_for(kv_dim, dim))

    # wo
    wo_scales = read_f32_array(f, n_layers * dim).reshape(n_layers, dim)
    wo_packed_bytes = f.read(n_layers * qbytes_for(dim, dim))

    # rms_ffn
    rms_ffn = read_f32_array(f, n_layers * dim).reshape(n_layers, dim)

    # w1
    w1_scales = read_f32_array(f, n_layers * hidden_dim).reshape(n_layers, hidden_dim)
    w1_packed_bytes = f.read(n_layers * qbytes_for(hidden_dim, dim))

    # w2
    w2_scales = read_f32_array(f, n_layers * dim).reshape(n_layers, dim)
    w2_packed_bytes = f.read(n_layers * qbytes_for(dim, hidden_dim))

    # w3
    w3_scales = read_f32_array(f, n_layers * hidden_dim).reshape(n_layers, hidden_dim)
    w3_packed_bytes = f.read(n_layers * qbytes_for(hidden_dim, dim))

    # rms_final
    rms_final = read_f32_array(f, dim)

    return {
        'quant_type': 1, 'rope_theta': rope_theta,
        'dim': dim, 'hidden_dim': hidden_dim, 'n_layers': n_layers,
        'n_heads': n_heads, 'n_kv_heads': n_kv_heads,
        'vocab_size': vocab_size, 'seq_len': seq_len, 'shared': shared,
        'kv_dim': kv_dim,
        'tok_emb': tok_emb, 'tok_scales': tok_scales, 'tok_packed': tok_packed,
        'rms_att': rms_att, 'rms_ffn': rms_ffn, 'rms_final': rms_final,
        'wq_scales': wq_scales, 'wq_packed': wq_packed,
        'wk_scales': wk_scales, 'wk_packed_bytes': wk_packed_bytes,
        'wv_scales': wv_scales, 'wv_packed_bytes': wv_packed_bytes,
        'wo_scales': wo_scales, 'wo_packed_bytes': wo_packed_bytes,
        'w1_scales': w1_scales, 'w1_packed_bytes': w1_packed_bytes,
        'w2_scales': w2_scales, 'w2_packed_bytes': w2_packed_bytes,
        'w3_scales': w3_scales, 'w3_packed_bytes': w3_packed_bytes,
    }

def load_fp32(path):
    """Load llama2.c float32 .bin, return config + weights.
    Supports both 7-field (legacy) and 8-field (with rope_theta) headers."""
    import os
    model_size = os.path.getsize(path)
    with open(path, 'rb') as f:
        dim = read_i32(f)
        hidden_dim = read_i32(f)
        n_layers = read_i32(f)
        n_heads = read_i32(f)
        n_kv_heads = read_i32(f)
        vocab_signed = read_i32(f)
        seq_len = read_i32(f)
        shared = vocab_signed < 0
        vocab_size = abs(vocab_signed)

        # Detect 8-field header (with rope_theta)
        kv_dim = dim * n_kv_heads // n_heads
        head_size = dim // n_heads
        base_floats = (vocab_size * dim + n_layers * dim +
                       n_layers * dim * dim + n_layers * kv_dim * dim * 2 +
                       n_layers * dim * dim + n_layers * dim +
                       n_layers * hidden_dim * dim * 2 +
                       n_layers * dim * hidden_dim + dim)
        remaining_8 = (model_size - 8 * 4) // 4 - base_floats
        remaining_7 = (model_size - 7 * 4) // 4 - base_floats
        rope_theta = 10000.0
        if remaining_8 >= 0 and (remaining_8 == 0 or (seq_len * head_size > 0 and remaining_8 % (seq_len * head_size) == 0)):
            rope_theta_raw = f.read(4)
            rope_theta = struct.unpack('<f', rope_theta_raw)[0]
            print(f"FP32: detected 8-field header, rope_theta={rope_theta}")
        else:
            print(f"FP32: detected 7-field header")

        print(f"FP32: dim={dim} hidden={hidden_dim} layers={n_layers} heads={n_heads} "
              f"kv_heads={n_kv_heads} vocab={vocab_size} seq={seq_len} shared={shared}")

        tok_emb = read_f32_array(f, vocab_size * dim).reshape(vocab_size, dim)
        rms_att = read_f32_array(f, n_layers * dim).reshape(n_layers, dim)
        wq = read_f32_array(f, n_layers * dim * dim).reshape(n_layers, dim, dim)
        wk = read_f32_array(f, n_layers * kv_dim * dim).reshape(n_layers, kv_dim, dim)
        wv = read_f32_array(f, n_layers * kv_dim * dim).reshape(n_layers, kv_dim, dim)
        wo = read_f32_array(f, n_layers * dim * dim).reshape(n_layers, dim, dim)
        rms_ffn = read_f32_array(f, n_layers * dim).reshape(n_layers, dim)
        w1 = read_f32_array(f, n_layers * hidden_dim * dim).reshape(n_layers, hidden_dim, dim)
        w2 = read_f32_array(f, n_layers * dim * hidden_dim).reshape(n_layers, dim, hidden_dim)
        w3 = read_f32_array(f, n_layers * hidden_dim * dim).reshape(n_layers, hidden_dim, dim)
        rms_final = read_f32_array(f, dim)

    return {
        'rope_theta': rope_theta,
        'dim': dim, 'hidden_dim': hidden_dim, 'n_layers': n_layers,
        'n_heads': n_heads, 'n_kv_heads': n_kv_heads,
        'vocab_size': vocab_size, 'seq_len': seq_len, 'shared': shared,
        'kv_dim': kv_dim,
        'tok_emb': tok_emb, 'rms_att': rms_att, 'rms_ffn': rms_ffn, 'rms_final': rms_final,
        'wq': wq, 'wk': wk, 'wv': wv, 'wo': wo,
        'w1': w1, 'w2': w2, 'w3': w3,
    }

def rmsnorm(x, weight):
    ss = np.mean(x ** 2) + 1e-5
    return x / np.sqrt(ss) * weight

def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)

def matmul_q_layer(packed_bytes, scales, layer, rows, cols, x, total_layers):
    """Do matmul for one layer from packed ternary bytes."""
    layer_bytes = qbytes_for(rows, cols)
    start = layer * layer_bytes
    layer_data = packed_bytes[start:start + layer_bytes]
    mat = unpack_ternary(np.frombuffer(layer_data, dtype=np.uint8), rows, cols)
    return (mat @ x) * scales[layer]

def matmul_q4g_layer(packed_bytes, group_scales, layer, rows, cols, x):
    """Do matmul for one layer from Q4 packed bytes with per-group scales."""
    layer_bytes = q4bytes_for(rows, cols)
    start = layer * layer_bytes
    layer_data = packed_bytes[start:start + layer_bytes]
    mat_int = unpack_q4(np.frombuffer(layer_data, dtype=np.uint8), rows, cols)
    # group_scales[layer] shape: (rows, groups_per_row)
    gs = group_scales[layer]  # (rows, n_groups)
    groups_per_row = cols // Q4_GROUP_SIZE
    result = np.zeros(rows, dtype=np.float32)
    for g in range(groups_per_row):
        base = g * Q4_GROUP_SIZE
        group_mat = mat_int[:, base:base + Q4_GROUP_SIZE]
        group_x = x[base:base + Q4_GROUP_SIZE]
        result += (group_mat @ group_x) * gs[:, g]
    return result

def forward_fp32(model, token, pos, kv_cache_k, kv_cache_v):
    """Single-token forward pass with float32 model."""
    dim = model['dim']
    n_heads = model['n_heads']
    n_kv_heads = model['n_kv_heads']
    kv_dim = model['kv_dim']
    kv_mul = n_heads // n_kv_heads
    head_size = dim // n_heads
    hidden_dim = model['hidden_dim']
    rope_theta = model.get('rope_theta', 10000.0)

    x = model['tok_emb'][token].copy()

    for l in range(model['n_layers']):
        xb = rmsnorm(x, model['rms_att'][l])

        q = model['wq'][l] @ xb
        k = model['wk'][l] @ xb
        v = model['wv'][l] @ xb

        # RoPE
        for h in range(n_heads):
            for i in range(0, head_size, 2):
                freq = 1.0 / (rope_theta ** (float(i) / head_size))
                fcr = np.cos(pos * freq)
                fci = np.sin(pos * freq)
                v0, v1 = q[h * head_size + i], q[h * head_size + i + 1]
                q[h * head_size + i] = v0 * fcr - v1 * fci
                q[h * head_size + i + 1] = v0 * fci + v1 * fcr
        for h in range(n_kv_heads):
            for i in range(0, head_size, 2):
                freq = 1.0 / (rope_theta ** (float(i) / head_size))
                fcr = np.cos(pos * freq)
                fci = np.sin(pos * freq)
                v0, v1 = k[h * head_size + i], k[h * head_size + i + 1]
                k[h * head_size + i] = v0 * fcr - v1 * fci
                k[h * head_size + i + 1] = v0 * fci + v1 * fcr

        kv_cache_k[l][pos] = k
        kv_cache_v[l][pos] = v

        # Attention
        xb_out = np.zeros(dim, dtype=np.float32)
        for h in range(n_heads):
            qh = q[h * head_size:(h + 1) * head_size]
            att = np.zeros(pos + 1, dtype=np.float32)
            for t in range(pos + 1):
                kh = kv_cache_k[l][t][(h // kv_mul) * head_size:(h // kv_mul + 1) * head_size]
                att[t] = np.dot(qh, kh) / np.sqrt(head_size)
            att = softmax(att)
            for t in range(pos + 1):
                vh = kv_cache_v[l][t][(h // kv_mul) * head_size:(h // kv_mul + 1) * head_size]
                xb_out[h * head_size:(h + 1) * head_size] += att[t] * vh

        # wo
        xb2 = model['wo'][l] @ xb_out
        x = x + xb2

        # FFN
        xb = rmsnorm(x, model['rms_ffn'][l])
        hb = model['w1'][l] @ xb
        hb2 = model['w3'][l] @ xb
        # SiLU
        hb = hb * (1.0 / (1.0 + np.exp(-hb))) * hb2
        xb_out = model['w2'][l] @ hb
        x = x + xb_out

    x = rmsnorm(x, model['rms_final'])
    if model['shared']:
        logits = model['tok_emb'] @ x
    else:
        raise NotImplementedError("non-shared classifier")
    return logits

def forward_psnt(model, token, pos, kv_cache_k, kv_cache_v):
    """Single-token forward pass with PSNT model (ternary or Q4)."""
    dim = model['dim']
    n_heads = model['n_heads']
    n_kv_heads = model['n_kv_heads']
    kv_dim = model['kv_dim']
    kv_mul = n_heads // n_kv_heads
    head_size = dim // n_heads
    hidden_dim = model['hidden_dim']
    rope_theta = model.get('rope_theta', 10000.0)
    is_q4 = model.get('quant_type', 1) == 4

    x = model['tok_emb'][token].copy()

    for l in range(model['n_layers']):
        xb = rmsnorm(x, model['rms_att'][l])

        if is_q4:
            q = matmul_q4g_layer(model['wq_packed_bytes'], model['wq_group_scales'], l, dim, dim, xb)
            k = matmul_q4g_layer(model['wk_packed_bytes'], model['wk_group_scales'], l, kv_dim, dim, xb)
            v = matmul_q4g_layer(model['wv_packed_bytes'], model['wv_group_scales'], l, kv_dim, dim, xb)
        else:
            q = matmul_q_layer(model['wq_packed'], model['wq_scales'], l, dim, dim, xb, model['n_layers'])
            k = matmul_q_layer(np.frombuffer(model['wk_packed_bytes'], dtype=np.uint8),
                               model['wk_scales'], l, kv_dim, dim, xb, model['n_layers'])
            v = matmul_q_layer(np.frombuffer(model['wv_packed_bytes'], dtype=np.uint8),
                               model['wv_scales'], l, kv_dim, dim, xb, model['n_layers'])

        # RoPE
        for h in range(n_heads):
            for i in range(0, head_size, 2):
                freq = 1.0 / (rope_theta ** (float(i) / head_size))
                fcr = np.cos(pos * freq)
                fci = np.sin(pos * freq)
                v0, v1 = q[h * head_size + i], q[h * head_size + i + 1]
                q[h * head_size + i] = v0 * fcr - v1 * fci
                q[h * head_size + i + 1] = v0 * fci + v1 * fcr
        for h in range(n_kv_heads):
            for i in range(0, head_size, 2):
                freq = 1.0 / (rope_theta ** (float(i) / head_size))
                fcr = np.cos(pos * freq)
                fci = np.sin(pos * freq)
                v0, v1 = k[h * head_size + i], k[h * head_size + i + 1]
                k[h * head_size + i] = v0 * fcr - v1 * fci
                k[h * head_size + i + 1] = v0 * fci + v1 * fcr

        kv_cache_k[l][pos] = k
        kv_cache_v[l][pos] = v

        # Attention
        xb_out = np.zeros(dim, dtype=np.float32)
        for h in range(n_heads):
            qh = q[h * head_size:(h + 1) * head_size]
            att = np.zeros(pos + 1, dtype=np.float32)
            for t in range(pos + 1):
                kh = kv_cache_k[l][t][(h // kv_mul) * head_size:(h // kv_mul + 1) * head_size]
                att[t] = np.dot(qh, kh) / np.sqrt(head_size)
            att = softmax(att)
            for t in range(pos + 1):
                vh = kv_cache_v[l][t][(h // kv_mul) * head_size:(h // kv_mul + 1) * head_size]
                xb_out[h * head_size:(h + 1) * head_size] += att[t] * vh

        # wo
        if is_q4:
            xb2 = matmul_q4g_layer(model['wo_packed_bytes'], model['wo_group_scales'], l, dim, dim, xb_out)
        else:
            xb2 = matmul_q_layer(np.frombuffer(model['wo_packed_bytes'], dtype=np.uint8),
                                  model['wo_scales'], l, dim, dim, xb_out, model['n_layers'])
        x = x + xb2

        # FFN
        xb = rmsnorm(x, model['rms_ffn'][l])
        if is_q4:
            hb = matmul_q4g_layer(model['w1_packed_bytes'], model['w1_group_scales'], l, hidden_dim, dim, xb)
            hb2 = matmul_q4g_layer(model['w3_packed_bytes'], model['w3_group_scales'], l, hidden_dim, dim, xb)
        else:
            hb = matmul_q_layer(np.frombuffer(model['w1_packed_bytes'], dtype=np.uint8),
                                model['w1_scales'], l, hidden_dim, dim, xb, model['n_layers'])
            hb2 = matmul_q_layer(np.frombuffer(model['w3_packed_bytes'], dtype=np.uint8),
                                 model['w3_scales'], l, hidden_dim, dim, xb, model['n_layers'])
        hb = hb * (1.0 / (1.0 + np.exp(-hb))) * hb2
        if is_q4:
            xb_out = matmul_q4g_layer(model['w2_packed_bytes'], model['w2_group_scales'], l, dim, hidden_dim, hb)
        else:
            xb_out = matmul_q_layer(np.frombuffer(model['w2_packed_bytes'], dtype=np.uint8),
                                    model['w2_scales'], l, dim, hidden_dim, hb, model['n_layers'])
        x = x + xb_out

    x = rmsnorm(x, model['rms_final'])
    # Shared classifier = token embedding
    logits = model['tok_emb'] @ x
    return logits

def load_tokenizer(path):
    """Load llama2.c tokenizer binary."""
    with open(path, 'rb') as f:
        max_token_length = struct.unpack('<i', f.read(4))[0]
        vocab = []
        scores = []
        try:
            while True:
                score = struct.unpack('<f', f.read(4))[0]
                length = struct.unpack('<i', f.read(4))[0]
                if length < 0 or length > 1000:
                    break
                token_bytes = f.read(length)
                vocab.append(token_bytes.decode('utf-8', errors='replace'))
                scores.append(score)
        except:
            pass
    return vocab, scores

def main():
    psnt_path = "cd_rom/DATA/LLM/tinyllama-110M.psnt"
    fp32_path = "cd_rom/DATA/LLM/tinyllama-110M.bin"
    tok_path = "cd_rom/DATA/LLM/tok32k.bin"

    # Allow overriding paths via command line
    if len(sys.argv) > 1:
        psnt_path = sys.argv[1]
    if len(sys.argv) > 2:
        fp32_path = sys.argv[2]
    if len(sys.argv) > 3:
        tok_path = sys.argv[3]

    print("Loading PSNT model...")
    psnt = load_psnt(psnt_path)
    print("Loading FP32 model...")
    fp32 = load_fp32(fp32_path)
    print("Loading tokenizer...")
    vocab, scores = load_tokenizer(tok_path)
    print(f"Tokenizer: {len(vocab)} tokens, first few: {vocab[:5]}")

    qt = psnt.get('quant_type', 1)
    qt_name = "Q4" if qt == 4 else "ternary"

    # Compare embeddings for a few tokens
    print(f"\n=== Embedding comparison ({qt_name}) ===")
    for tok_id in [1, 100, 1000, 5000]:
        if tok_id < psnt['vocab_size']:
            fp32_emb = fp32['tok_emb'][tok_id]
            psnt_emb = psnt['tok_emb'][tok_id]
            cos_sim = np.dot(fp32_emb, psnt_emb) / (np.linalg.norm(fp32_emb) * np.linalg.norm(psnt_emb) + 1e-8)
            rel_err = np.mean(np.abs(fp32_emb - psnt_emb)) / (np.mean(np.abs(fp32_emb)) + 1e-8)
            print(f"Token {tok_id}: cos_sim={cos_sim:.4f}, rel_err={rel_err:.4f}, "
                  f"fp32 norm={np.linalg.norm(fp32_emb):.4f}, psnt norm={np.linalg.norm(psnt_emb):.4f}")

    # Run a single forward pass with token=1 (BOS) at pos=0
    n_layers = psnt['n_layers']
    kv_dim = psnt['kv_dim']
    seq_len = 256

    print(f"\n=== Forward pass comparison ({qt_name}, BOS token, pos=0) ===")
    print("Running FP32 forward...")
    kv_k_fp32 = np.zeros((n_layers, seq_len, kv_dim), dtype=np.float32)
    kv_v_fp32 = np.zeros((n_layers, seq_len, kv_dim), dtype=np.float32)
    logits_fp32 = forward_fp32(fp32, 1, 0, kv_k_fp32, kv_v_fp32)

    print(f"Running {qt_name} forward...")
    kv_k_psnt = np.zeros((n_layers, seq_len, kv_dim), dtype=np.float32)
    kv_v_psnt = np.zeros((n_layers, seq_len, kv_dim), dtype=np.float32)
    logits_psnt = forward_psnt(psnt, 1, 0, kv_k_psnt, kv_v_psnt)

    # Compare logits
    top_k = 10
    fp32_top = np.argsort(logits_fp32)[-top_k:][::-1]
    psnt_top = np.argsort(logits_psnt)[-top_k:][::-1]

    print(f"\nFP32 top-{top_k} tokens:")
    for i, idx in enumerate(fp32_top):
        tok_str = vocab[idx] if idx < len(vocab) else f"<{idx}>"
        print(f"  {i+1}. token={idx} logit={logits_fp32[idx]:.4f} '{tok_str}'")

    print(f"\n{qt_name} top-{top_k} tokens:")
    for i, idx in enumerate(psnt_top):
        tok_str = vocab[idx] if idx < len(vocab) else f"<{idx}>"
        print(f"  {i+1}. token={idx} logit={logits_psnt[idx]:.4f} '{tok_str}'")

    # Logit statistics
    print(f"\nFP32 logits: min={logits_fp32.min():.4f} max={logits_fp32.max():.4f} "
          f"mean={logits_fp32.mean():.4f} std={logits_fp32.std():.4f}")
    print(f"{qt_name} logits: min={logits_psnt.min():.4f} max={logits_psnt.max():.4f} "
          f"mean={logits_psnt.mean():.4f} std={logits_psnt.std():.4f}")

    # Cosine similarity of full logit vectors
    cos_sim = np.dot(logits_fp32, logits_psnt) / (np.linalg.norm(logits_fp32) * np.linalg.norm(logits_psnt) + 1e-8)
    print(f"Logit cosine similarity: {cos_sim:.4f}")

    # Generate a few tokens with greedy decoding (PSNT)
    print(f"\n=== Greedy generation ({qt_name}, 20 tokens) ===")
    kv_k = np.zeros((n_layers, seq_len, kv_dim), dtype=np.float32)
    kv_v = np.zeros((n_layers, seq_len, kv_dim), dtype=np.float32)
    generated = []
    token = 1  # BOS
    for pos in range(20):
        logits = forward_psnt(psnt, token, pos, kv_k, kv_v)
        next_tok = int(np.argmax(logits))
        if next_tok < len(vocab):
            generated.append(vocab[next_tok])
        else:
            generated.append(f"<{next_tok}>")
        print(f"  pos={pos} token={token} -> next={next_tok} '{generated[-1]}'")
        token = next_tok
        if token == 1 or token == 2:
            break

    print(f"\nGenerated ({qt_name}): {''.join(generated)}")

    # Also do greedy with FP32 for comparison
    print("\n=== Greedy generation (FP32, 20 tokens) ===")
    kv_k = np.zeros((n_layers, seq_len, kv_dim), dtype=np.float32)
    kv_v = np.zeros((n_layers, seq_len, kv_dim), dtype=np.float32)
    generated = []
    token = 1  # BOS
    for pos in range(20):
        logits = forward_fp32(fp32, token, pos, kv_k, kv_v)
        next_tok = int(np.argmax(logits))
        if next_tok < len(vocab):
            generated.append(vocab[next_tok])
        else:
            generated.append(f"<{next_tok}>")
        print(f"  pos={pos} token={token} -> next={next_tok} '{generated[-1]}'")
        token = next_tok
        if token == 1 or token == 2:
            break

    print(f"\nGenerated (FP32): {''.join(generated)}")

if __name__ == "__main__":
    main()
