# Model Support

## How Streaming Inference Works

The PS2 has 32 MB of RAM total, shared between the application, engine, KV cache, and activations. Model weights don't need to fit in memory — the inference engine streams them from CD-ROM one matrix at a time during the forward pass.

Each transformer layer's weight matrices (wq, wk, wv, wo, w1, w2, w3) are read from CD into a reusable streaming buffer, used for the matrix-vector multiply, then overwritten by the next matrix. Only the following need to stay in RAM:

- **Activations**: hidden state, attention scores, FFN intermediates (~dim + hidden_dim floats)
- **KV cache**: key/value vectors for all layers up to seq_len
- **Token embeddings**: looked up at the start of each forward pass
- **RMS norm weights**: small per-layer vectors
- **Streaming buffer(s)**: one or two reusable buffers sized to the largest single matrix

This means a 77 MB model can run on a 32 MB console — it just reads more from CD.

## Models Tested

### stories-260K (float32, ~1 MB)

Tiny test model used during early development. 512-vocab, trivial dimensions. Useful for verifying the inference pipeline works before testing real models.

- **Tokenizer**: `tok512.bin`
- **Format**: llama2.c `.bin` (float32), not PSNT

### TinyLlama-110M — Ternary (~27 MB)

| Field | Value |
|-------|-------|
| Parameters | ~110M |
| Quantization | Ternary (2-bit, per-row scales) |
| PSNT version | v1 |
| PSNT file size | ~27 MB |
| seq_len | 256 |
| RAM usage | Token embeddings (~6.3 MB) + scales (~0.4 MB) + RMS norms (~0.1 MB) + KV cache + activations |
| Streaming | Packed ternary data streamed from CD, per-row scales kept in RAM |

Ternary quantization is extremely aggressive — each weight is {-1, 0, +1} with a single float scale per row. The entire model barely fits on a CD-ROM. Quality is poor but it was the first model to run end-to-end on PS2 hardware.

**Conversion**:
```bash
python3 tools/hf_to_llama2c.py third_party/TinyLlama-1.1B-Chat-v1.0/ model.bin
python3 tools/psnt_quantize.py model.bin tinyllama-ternary.psnt
```

### TinyLlama-110M — Q4 (~30 MB)

| Field | Value |
|-------|-------|
| Parameters | ~110M |
| Quantization | Q4 (4-bit, per-group scales, group_size=32) |
| PSNT version | v2 |
| PSNT file size | ~30 MB |
| seq_len | 128 (clamped from original to save KV cache RAM) |
| Streaming | Both packed Q4 data and group scale floats streamed from CD |

Q4 uses two streaming buffers: one for packed weight nibbles, one for per-group scales. This doubles CD reads per matrix but gives noticeably better output than ternary. seq_len is clamped to 128 to keep KV cache memory affordable.

**Conversion**:
```bash
python3 tools/hf_to_llama2c.py third_party/TinyLlama-1.1B-Chat-v1.0/ model.bin
python3 tools/q4_quantize.py model.bin tinyllama-q4.psnt
```

### SmolLM2-135M-Instruct — Q4 (~77 MB)

| Field | Value |
|-------|-------|
| dim | 576 |
| hidden_dim | 1536 |
| n_layers | 30 |
| n_heads / n_kv_heads | 9 / 3 |
| vocab_size | 49152 |
| rope_theta | 100000 |
| Quantization | Q4 (4-bit, per-group scales) |
| PSNT version | v2 |
| PSNT file size | ~77 MB |
| seq_len | 128 (clamped) |
| RAM usage | ~22 MB (token embeddings + KV cache + RMS + activations) |

The largest model tested. 30 layers means 30x the CD reads per token, making it roughly 2.5x slower than the 12-layer models. Output quality is reasonable for its size but the speed penalty on real PS2 hardware was too high.

**Conversion**:
```bash
python3 tools/hf_to_llama2c.py third_party/SmolLM2-135M-Instruct/ model.bin
python3 tools/q4_quantize.py model.bin smollm2-q4.psnt
```

### brandon-tiny-10m — Q8 (~10.4 MB) [Current Default]

| Field | Value |
|-------|-------|
| Parameters | ~10M |
| dim | 192 |
| hidden_dim | 512 |
| n_layers | 22 (logical), 11 unique (block sharing) |
| n_heads / n_kv_heads | 8 / 4 |
| vocab_size | 8000 |
| n_registers | 8 |
| Quantization | Q8 (int8, per-row scales) |
| PSNT version | v3 |
| PSNT file size | ~10.4 MB |
| seq_len | 256 |
| Tokenizer | `tok8k.bin` (8k vocab, SentencePiece) |

Custom architecture with several features that improve coherence per parameter:

- **Block sharing**: 22 logical layers but only 11 unique weight sets, reused cyclically. Halves model size with modest quality loss.
- **DenseFormer (DWA)**: Deep Weighted Averaging — each layer's output is a learned weighted sum of all previous hidden states, not just the residual stream.
- **Value residual**: Value computation includes a residual connection from the first layer's values, stabilizing deep attention.
- **Register tokens**: 8 learnable tokens prepended to the KV cache, giving the model "scratch space" for attention patterns.

At ~10 MB the entire model could fit in RAM, but the streaming path is used regardless. With only 11 unique layers to read from CD, generation is fast.

**Conversion**:
```bash
python3 tools/brandon_to_psnt.py --quant q8 \
    third_party/brandon-tiny/model.safetensors \
    cd_rom/DATA/LLM/brandon-q8.psnt
```

**Verification**:
```bash
python3 tools/verify_brandon.py \
    third_party/brandon-tiny/model.safetensors \
    cd_rom/DATA/LLM/brandon-q8.psnt
```

## Why brandon-tiny-10m

The project went through several iterations trying to balance three constraints:

1. **Speed** — More layers = more CD reads per token. TinyLlama (12 layers) was acceptable; SmolLM2 (30 layers) was too slow.
2. **Quality** — Ternary quantization destroys too much information. Q4 is workable. Q8 is best for small models.
3. **Size** — Larger models need more RAM for token embeddings and KV cache, leaving less room for the streaming buffer and activations.

brandon-tiny-10m hits a sweet spot: the custom architecture (DWA, block sharing, value residual, registers) gives better output quality per parameter than a vanilla LLaMA at the same scale. Q8 quantization preserves weight precision well at this size. 11 unique layers keeps CD streaming fast. And the 8K vocab with SentencePiece tokenizer is efficient for the PS2's limited text rendering.

## Adding New Models

### Standard HuggingFace Models (LLaMA-like)

1. Export to llama2.c float32 format:
   ```bash
   python3 tools/hf_to_llama2c.py third_party/your-model/ model.bin
   ```

2. Quantize to PSNT (choose one):
   ```bash
   python3 tools/psnt_quantize.py model.bin model.psnt    # ternary (v1)
   python3 tools/q4_quantize.py model.bin model.psnt      # Q4 (v2)
   ```

3. Place in `cd_rom/DATA/LLM/` and add an entry to the `model_table` in `game_main.c` with the filename, tokenizer name, and chat mode flag.

4. Rebuild (`./build.sh`) — the LSN table auto-generates from cd_rom/ contents.

### Custom Architecture Models

For models with non-standard features (block sharing, DWA, etc.), use `brandon_to_psnt.py` which outputs PSNT v3:

```bash
python3 tools/brandon_to_psnt.py --quant q8 model.safetensors output.psnt
python3 tools/brandon_to_psnt.py --quant q4 model.safetensors output.psnt
```

v3 models use the `llm_generate_brandon()` code path, auto-detected from the PSNT version in the header.

### Memory Budget

When choosing a model, keep these constraints in mind:

- **27 MB streaming heap** — must fit: tokenizer, token embeddings (per-row quantized), RMS norms, KV cache, activations, and streaming buffer(s)
- **KV cache** scales with `n_layers * seq_len * kv_dim` — more layers or longer sequences eat RAM fast
- **seq_len is auto-clamped** to 128 for Q4 models, 256 for ternary/Q8
- **Token embeddings** are kept in RAM (per-row quantized) — large vocabularies use proportionally more memory
- **CD-ROM speed** — each layer requires multiple seeks/reads per token; prefer fewer unique layers
