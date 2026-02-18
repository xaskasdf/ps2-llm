# PSNT Model Format

PSNT (PS Net) is a compact quantized model format for LLaMA-like transformers, designed for the PlayStation 2's 32 MB RAM. All values are little-endian.

## Versions

| Version | Header size | Fields added | Quantization types |
|---------|-------------|--------------|-------------------|
| v1 | 48 bytes (12 x u32) | Base fields | Ternary (1) |
| v2 | 52 bytes (13 x u32) | `rope_theta` | Ternary (1), Q4 (4) |
| v3 | 60 bytes (15 x u32) | `n_unique_layers`, `n_registers` | Q4 (4), Q8 (8) |

## Header

All versions share the first 12 fields:

| Offset | Type | Field | Description |
|--------|------|-------|-------------|
| 0 | u32 | magic | `0x544e5350` (ASCII `PSNT`) |
| 4 | u32 | version | 1, 2, or 3 |
| 8 | u32 | quant_type | 1=ternary, 4=Q4, 8=Q8 |
| 12 | u32 | flags | bit 0: shared_weights, bit 1: denseformer (v3), bit 2: value_residual (v3) |
| 16 | u32 | freq_blocks | RoPE frequency blocks (0, 1, or 2) |
| 20 | i32 | dim | Model dimension |
| 24 | i32 | hidden_dim | FFN hidden dimension |
| 28 | i32 | n_layers | Total (logical) layer count |
| 32 | i32 | n_heads | Attention heads |
| 36 | i32 | n_kv_heads | Key/value heads (GQA) |
| 40 | i32 | vocab_size | Vocabulary size |
| 44 | i32 | seq_len | Maximum sequence length |
| 48 | f32 | rope_theta | RoPE base frequency (v2+, default 10000.0) |
| 52 | i32 | n_unique_layers | Physical unique layers (v3+, default = n_layers) |
| 56 | i32 | n_registers | Register token count (v3+, default 0) |

## Quantization Types

### Ternary (quant_type = 1)

Per-row quantization. Each row has one float scale.

- `scale = mean(abs(row))` (fallback 1.0 if zero)
- `q = clamp(round(value / scale), -1, +1)`

Packing: 4 values per byte (2 bits each), lowest bits first:
- `0b00` = 0, `0b01` = +1, `0b10` = -1

Bytes per matrix: `ceil(rows * cols / 4)`

### Q4 (quant_type = 4)

**Per-row Q4** (token embedding, wcls): one float scale per row.
- `scale = max(|row|) / 7`
- `q = clamp(round(value / scale), -8, +7)`
- Stored as `(q + 8)` in [0, 15], 2 values per byte (low nibble first)

**Per-group Q4** (layer weights, v1/v2 only): one float scale per group of 32 values along the input dimension.
- Same quantization rule, but scale is computed per group

Layout for per-row: `float[rows]` scales, then `ceil(rows * cols / 2)` packed bytes.
Layout for per-group: `float[rows * (cols / 32)]` scales, then `ceil(rows * cols / 2)` packed bytes.

### Q8 (quant_type = 8)

Per-row quantization. Each row has one float scale.

- `scale = max(|row|) / 127`
- `q = clamp(round(value / scale), -127, +127)`
- Stored as signed int8, 1 byte per value

Layout: `float[rows]` scales, then `rows * cols` int8 bytes.

## Payload Order

### v1/v2 (ternary and Q4)

For ternary, all layer weights use per-row scales. For Q4, token embedding uses per-row, layer weights use per-group (group_size=32).

| # | Weight | Scales | Packed data |
|---|--------|--------|-------------|
| 1 | tok_emb | float[vocab] | packed(vocab, dim) |
| 2 | rms_att_weight | float[n_layers * dim] | (no packing, float) |
| 3 | wq | float[n_layers * dim] (or group scales) | packed(n_layers * dim, dim) |
| 4 | wk | float[n_layers * kv_dim] (or group scales) | packed(n_layers * kv_dim, dim) |
| 5 | wv | (same as wk) | (same as wk) |
| 6 | wo | float[n_layers * dim] (or group scales) | packed(n_layers * dim, dim) |
| 7 | rms_ffn_weight | float[n_layers * dim] | (no packing, float) |
| 8 | w1 | float[n_layers * hidden] (or group scales) | packed(n_layers * hidden, dim) |
| 9 | w2 | float[n_layers * dim] (or group scales) | packed(n_layers * dim, hidden) |
| 10 | w3 | float[n_layers * hidden] (or group scales) | packed(n_layers * hidden, dim) |
| 11 | rms_final_weight | float[dim] | (no packing, float) |
| 12 | freq_cis | float[freq_blocks * seq_len * head_size] | (if freq_blocks > 0) |
| 13 | wcls | float[vocab] | packed(vocab, dim) | (if not shared) |

Where `kv_dim = dim * n_kv_heads / n_heads` and `head_size = dim / n_heads`.

### v3 (brandon models with Q4/Q8)

v3 uses `n_unique_layers` (physical weight count) instead of `n_layers` for weight dimensions. All layer weights use per-row quantization (no per-group).

| # | Weight | Scales | Packed data |
|---|--------|--------|-------------|
| 1 | tok_emb | float[vocab] | packed(vocab, dim) |
| 2 | rms_att_weight | float[n_unique * dim] | (float) |
| 3 | wq | float[n_unique * dim] | packed(n_unique * dim, dim) |
| 4 | wk | float[n_unique * kv_dim] | packed(n_unique * kv_dim, dim) |
| 5 | wv | (same as wk) | (same as wk) |
| 6 | wo | float[n_unique * dim] | packed(n_unique * dim, dim) |
| 7 | rms_ffn_weight | float[n_unique * dim] | (float) |
| 8 | w1 | float[n_unique * hidden] | packed(n_unique * hidden, dim) |
| 9 | w2 | float[n_unique * dim] | packed(n_unique * dim, hidden) |
| 10 | w3 | float[n_unique * hidden] | packed(n_unique * hidden, dim) |
| 11 | rms_final_weight | float[dim] | (float) |
| 12 | dwa_weights | float[n_layers * (n_layers + 1)] | (float, DenseFormer attention) |
| 13 | register_tokens | float[n_registers * dim] | (float) |

## v3 Features

- **Block sharing**: `n_unique_layers < n_layers` means layers are reused cyclically. Layer `i` uses physical weights `i % n_unique_layers`.
- **DenseFormer (DWA)**: When flags bit 1 is set, DWA weights provide per-layer weighted averages of all previous hidden states.
- **Value residual**: When flags bit 2 is set, value computation uses a residual connection from the first layer's values.
- **Register tokens**: `n_registers` learnable tokens prepended to the KV cache.

## Tooling

| Script | Input | Output | Description |
|--------|-------|--------|-------------|
| `tools/psnt_quantize.py` | llama2.c `.bin` (fp32) | `.psnt` (ternary) | Ternary quantization |
| `tools/q4_quantize.py` | llama2.c `.bin` (fp32) | `.psnt` (Q4) | Q4 per-group quantization |
| `tools/brandon_to_psnt.py` | safetensors (bf16) | `.psnt` (Q4/Q8 v3) | Brandon model conversion |
| `tools/verify_psnt.py` | `.psnt` + `.bin` | (stdout) | Verify ternary/Q4 against fp32 |
| `tools/verify_brandon.py` | `.psnt` + safetensors | (stdout) | Verify brandon Q8 against bf16 |

```bash
# Ternary (v1)
python3 tools/psnt_quantize.py model.bin model.psnt

# Q4 per-group (v2)
python3 tools/q4_quantize.py model.bin model.psnt

# Brandon Q8 (v3)
python3 tools/brandon_to_psnt.py --quant q8 model.safetensors model.psnt
```
