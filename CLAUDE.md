# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PS2 LLM Demo: runs a 110M-parameter LLaMA-2 language model on PlayStation 2 hardware using BitNet ternary quantization to fit the model in PS2's 32 MB RAM.

## Build

```bash
./build.sh
```

This delegates to the **ps2_biw_engine** (expected at `../ps2_biw_engine`), which cross-compiles for the PS2 Emotion Engine (MIPS-III) using `ps2-gcc`. Output: `build/ps2_llm_demo.elf` and `build/ps2_llm_demo.iso`.

Build configuration is in `game.cfg` (project name, disc code, memory pool size of 12 MB).

## Model Conversion Pipeline

Requires Python with `numpy` and `torch` (venv in `venv/`):

```bash
# 1. Hugging Face → llama2.c float32 format
python tools/hf_to_llama2c.py third_party/tinyllama-110M-fp32/ cd_rom/DATA/LLM/tinyllama-110M.bin

# 2. Convert HF tokenizer to binary
python tools/hf_tokenizer_to_llama2c.py third_party/tinyllama-110M-fp32/tokenizer.json cd_rom/DATA/LLM/tok32k.bin

# 3. Float32 → BitNet ternary quantization
python tools/bitnet_quantize.py cd_rom/DATA/LLM/tinyllama-110M.bin cd_rom/DATA/LLM/tinyllama-110M.bnet
```

The quantized `.bnet` file (~27 MB) and tokenizer `tok32k.bin` are what get loaded at runtime from the CD-ROM.

## Architecture

### Source Files

- **`game_main.c`** — PS2 application entry point, UI, and hardware initialization. Overrides `malloc`/`free` to use the engine's block allocator (`biw_mem`). Manages IOP module loading (SIO2MAN, PADMAN), CD-ROM filesystem init, controller input, and a text console (79x27 chars). Contains a UI state machine: IDLE → KEYBOARD (D-pad prompt editing) → GENERATING (streaming LLM output).

- **`llama_ps2.c`** — Self-contained LLM inference engine. Included inline by `game_main.c` (not compiled separately). Implements the full transformer forward pass, BPE tokenizer, BitNet weight dequantization, KV cache, RoPE, RMSNorm, and top-k sampling with temperature/repeat penalty. Has its own memory tracking layer (`llm_malloc`/`llm_calloc`/`llm_free`) on top of the overridden malloc.

- **`game_scene.c`** — Minimal stubs for engine scene callbacks.

### BitNet Quantization Format

Documented in `BITNET.md`. Key points:
- Magic: `0x54454e42` ("BNET"), version 1
- Weights are ternary {-1, 0, +1} packed 4 values per byte (2 bits each)
- Per-row float scale factors for dequantization
- Reduces model from ~418 MB (fp32) to ~27 MB

### External Dependencies

- **ps2_biw_engine** (`../ps2_biw_engine`) — Graphics, text rendering, memory management, and build system. Headers referenced directly via relative paths (e.g., `../ps2_biw_engine/src/overlay/biw_text.h`).
- **PS2 SDK libraries** — libkernel, libcd, libpad, libdev (PS2 system libraries for EE/IOP).

### Key Constraints

- **C89-compatible code** — the PS2 cross-compiler requires C89. Declare variables at block scope, no `//` comments in headers, no mixed declarations and code.
- **32 MB total RAM** — 12 MB engine pool + ~27 MB quantized model + tokenizer + runtime buffers must all fit.
- **Non-standard controller button masks** — documented in `PAD_TROUBLESHOOTING.md`. Button bits are inverted (`0xffff ^ raw_data`).
- **CD-ROM file paths** — PS2 cdvd uses paths like `cdrom0:\\DATA\\LLM\\FILE.BIN;1`.

### Runtime Data (cd_rom/)

- `cd_rom/DATA/LLM/tinyllama-110M.bnet` — quantized model loaded at runtime
- `cd_rom/DATA/LLM/tok32k.bin` — 32k-vocab BPE tokenizer loaded at runtime
- `cd_rom/SLUS_999.99` — PS2 executable (rebuilt ELF)
- `cd_rom/SYSTEM.CNF` — PS2 boot configuration
- IOP modules: `SIO2MAN.IRX`, `PADMAN.IRX`
