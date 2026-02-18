# BitNet (Ternary) Model Format

This project supports a compact BitNet-style ternary format for LLaMA-like models. The format is designed to minimize RAM usage on PS2 by storing weights as 2-bit ternary values with per-row scales.

## File Layout (Little-Endian)

Header (12 * 4 bytes):
- `u32 magic`: `0x54454e42` (ASCII `BNET`)
- `u32 version`: `1`
- `u32 quant_type`: `1` (ternary, values in {-1, 0, +1})
- `u32 flags`: bit 0 = `shared_weights`
- `u32 freq_blocks`: number of RoPE frequency blocks (0, 1, or 2)
- `i32 dim`
- `i32 hidden_dim`
- `i32 n_layers`
- `i32 n_heads`
- `i32 n_kv_heads`
- `i32 vocab_size`
- `i32 seq_len`

Payload order:
1. Token embedding
   - `float[vocab]` row scales
   - Packed ternary bytes for `vocab x dim`
2. `rms_att_weight`: `float[n_layers * dim]`
3. `wq`
   - `float[n_layers * dim]` row scales
   - Packed ternary bytes for `n_layers * dim x dim`
4. `wk`
   - `float[n_layers * kv_dim]` row scales
   - Packed ternary bytes for `n_layers * kv_dim x dim`
5. `wv`
   - same shape as `wk`
6. `wo`
   - `float[n_layers * dim]` row scales
   - Packed ternary bytes for `n_layers * dim x dim`
7. `rms_ffn_weight`: `float[n_layers * dim]`
8. `w1`
   - `float[n_layers * hidden_dim]` row scales
   - Packed ternary bytes for `n_layers * hidden_dim x dim`
9. `w2`
   - `float[n_layers * dim]` row scales
   - Packed ternary bytes for `n_layers * dim x hidden_dim`
10. `w3`
   - `float[n_layers * hidden_dim]` row scales
   - Packed ternary bytes for `n_layers * hidden_dim x dim`
11. `rms_final_weight`: `float[dim]`
12. RoPE frequency blocks (if `freq_blocks > 0`):
    - `float[freq_blocks * seq_len * head_size]`
13. `wcls` (if weights are not shared)
    - `float[vocab]` row scales
    - Packed ternary bytes for `vocab x dim`

### Packing
Ternary values are stored as 2-bit codes in row-major order:
- `0b00` -> 0
- `0b01` -> +1
- `0b10` -> -1

Each byte packs 4 values (lowest 2 bits are the earliest element).

## Quantization Rule
Each row is quantized with a per-row scale `s`:
- `s = mean(abs(row))` (fallback to `1.0` if zero)
- `q = clamp(round(row / s), -1, +1)`

## Tooling
Use `tools/bitnet_quantize.py` to convert a float32 `llama2.c`-style `.bin`:

```bash
python3 tools/bitnet_quantize.py stories110M.bin stories110M.bnet
```

The script auto-detects whether the classifier weights are shared and how many RoPE frequency blocks exist in the input file.
