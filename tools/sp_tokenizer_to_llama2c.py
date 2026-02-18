#!/usr/bin/env python3
"""Convert a SentencePiece tokenizer.model to llama2c binary format.

Output format (matching build_tokenizer_from_memory in llama_ps2.c):
  int32: max_token_length
  For each token (0..vocab_size-1):
    float32: score
    int32: len(piece_bytes)
    bytes: piece_bytes

Special token IDs (from tokenizer_config.json):
  0: <|pad|>
  1: <|unk|>
  2: <|bos|>
  3: <|eos|>
  4: <|im_start|>
  5: <|im_end|>
"""
import argparse
import struct
import sys


def write_i32(f, x):
    f.write(struct.pack('<i', int(x)))


def write_f32(f, x):
    f.write(struct.pack('<f', float(x)))


def main():
    ap = argparse.ArgumentParser(
        description="Convert SentencePiece .model to llama2c tokenizer.bin")
    ap.add_argument('tokenizer_model', help='input tokenizer.model (SentencePiece)')
    ap.add_argument('output_bin', help='output tokenizer.bin')
    ap.add_argument('--vocab-size', type=int, default=None,
                    help='override vocab size (default: from model)')
    args = ap.parse_args()

    try:
        import sentencepiece as spm
    except ImportError:
        print("Error: sentencepiece not installed. Run: pip install sentencepiece",
              file=sys.stderr)
        return 1

    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer_model)

    sp_vocab_size = sp.GetPieceSize()
    vocab_size = args.vocab_size if args.vocab_size else sp_vocab_size
    print(f"SentencePiece vocab: {sp_vocab_size}, output vocab: {vocab_size}")

    # Build token list
    tokens = []
    max_len = 0
    for i in range(vocab_size):
        if i < sp_vocab_size:
            piece = sp.IdToPiece(i)
            score = sp.GetScore(i)
        else:
            piece = f"<extra_{i}>"
            score = -1e9
        piece_bytes = piece.encode('utf-8')
        if len(piece_bytes) > max_len:
            max_len = len(piece_bytes)
        tokens.append((piece_bytes, score))

    with open(args.output_bin, 'wb') as f:
        write_i32(f, max_len)
        for piece_bytes, score in tokens:
            write_f32(f, score)
            write_i32(f, len(piece_bytes))
            f.write(piece_bytes)

    import os
    out_size = os.path.getsize(args.output_bin)
    print(f"Wrote {args.output_bin} (vocab={vocab_size}, max_len={max_len}, "
          f"{out_size} bytes)")

    # Print first few tokens for verification
    print("\nFirst 10 tokens:")
    for i in range(min(10, vocab_size)):
        piece_bytes, score = tokens[i]
        print(f"  [{i}] score={score:.4f} '{piece_bytes.decode('utf-8', errors='replace')}'")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
