# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PS2 LLM Demo: runs small LLaMA-like language models on PlayStation 2 hardware. Website: https://naranjositos.tech/

The primary model is [brandon-tiny-10m-instruct](https://huggingface.co/xaskasdf/brandon-tiny-10m-instruct) (Q8, ~10.4 MB), a custom architecture with DenseFormer attention, block sharing, value residual, and register tokens. Model weights stream from CD-ROM through a 27 MB static heap using the PSNT binary format.

Other models tested (see `MODELS.md` for full details):
- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) — Q4, ~77 MB streamed
- [TinyLlama 110M](https://huggingface.co/karpathy/tinyllamas) — ternary (~27 MB) and Q4 (~30 MB)
- [stories260K](https://huggingface.co/karpathy/tinyllamas) — tiny float32 test model

## Build

```bash
./build.sh
```

This delegates to the **ps2_biw_engine** (expected at `../ps2_biw_engine`), which cross-compiles for the PS2 Emotion Engine (MIPS-III) using `ps2-gcc`. Output: `build/ps2_llm_demo.elf` and `build/ps2_llm_demo.iso`.

Build configuration is in `game.cfg` (project name, disc code, memory pool size of 12 MB).

## Model Conversion Pipeline

Requires Python with `numpy` and `torch` (venv in `venv/`):

```bash
# Brandon model: safetensors → PSNT v3 Q8
python3 tools/brandon_to_psnt.py --quant q8 third_party/brandon-tiny/model.safetensors cd_rom/DATA/LLM/brandon-q8.psnt

# SentencePiece tokenizer → binary
python3 tools/sp_tokenizer_to_llama2c.py third_party/brandon-tiny/tokenizer.model cd_rom/DATA/LLM/tok8k.bin

# Standard HF models: HF → llama2.c float32 → PSNT ternary or Q4
python3 tools/hf_to_llama2c.py third_party/model-dir/ model.bin
python3 tools/psnt_quantize.py model.bin model.psnt       # ternary
python3 tools/q4_quantize.py model.bin model.psnt          # Q4

# Verification
python3 tools/verify_brandon.py third_party/brandon-tiny/model.safetensors cd_rom/DATA/LLM/brandon-q8.psnt
```

## Architecture

### Source Files

- **`game_main.c`** — PS2 application entry point, UI, and hardware initialization. Overrides `malloc`/`free` to use the engine's block allocator (`biw_mem`). Manages IOP module loading (SIO2MAN, PADMAN), CD-ROM filesystem init, controller input, and a text console (79x27 chars). Contains a UI state machine: IDLE -> KEYBOARD (D-pad prompt editing) -> GENERATING (streaming LLM output). Defines `LLM_STREAMING` before including `llama_ps2.c`.

- **`llama_ps2.c`** — Self-contained LLM inference engine. Included inline by `game_main.c` (not compiled separately). Implements streaming transformer forward pass (weights read from CD one matrix at a time), BPE tokenizer, ternary/Q4/Q8 weight dequantization, KV cache, RoPE, RMSNorm, and top-k sampling with temperature/repeat penalty. Supports PSNT v1/v2/v3 formats including brandon-specific features (DWA, block sharing, value residual, register tokens).

- **`game_scene.c`** — Minimal stubs for engine scene callbacks.

### PSNT Model Format

Documented in `PSNT.md`. Supports three quantization types:
- **Ternary** (v1): 2-bit packed {-1, 0, +1}, per-row scales
- **Q4** (v2): 4-bit packed, per-group scales (group_size=32)
- **Q8** (v3): int8, per-row scales

v3 adds support for block sharing (`n_unique_layers`), DenseFormer (DWA weights), value residual, and register tokens.

### External Dependencies

- **ps2_biw_engine** (`../ps2_biw_engine`) — Graphics, text rendering, memory management, and build system. Headers referenced directly via relative paths (e.g., `../ps2_biw_engine/src/overlay/biw_text.h`).
- **PS2 SDK libraries** — libkernel, libcd, libpad, libdev (PS2 system libraries for EE/IOP).

### Key Constraints

- **C89-compatible code** — the PS2 cross-compiler requires C89. Declare variables at block scope, no `//` comments in headers, no mixed declarations and code.
- **32 MB total RAM** — 12 MB engine pool + 27 MB static streaming heap. Model weights stream from CD-ROM rather than loading entirely into RAM.
- **Non-standard controller button masks** — documented in `PAD_TROUBLESHOOTING.md`. Button bits are inverted (`0xffff ^ raw_data`).
- **CD-ROM file paths** — PS2 cdvd uses paths like `cdrom0:\\DATA\\LLM\\FILE.BIN;1`.

### Runtime Data (cd_rom/)

- `cd_rom/DATA/LLM/brandon-q8.psnt` — brandon-tiny-10m Q8 model (~10.4 MB)
- `cd_rom/DATA/LLM/tok8k.bin` — 8k-vocab BPE tokenizer
- `cd_rom/DATA/LLM/stories260K.bin` — stories-260K model (tiny test model)
- `cd_rom/DATA/LLM/tok512.bin` — 512-vocab tokenizer (for stories model)
- `cd_rom/SLUS_999.99` — PS2 executable (rebuilt ELF)
- `cd_rom/SYSTEM.CNF` — PS2 boot configuration
- IOP modules: `SIO2MAN.IRX`, `PADMAN.IRX`
