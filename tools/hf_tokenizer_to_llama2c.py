#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys
import struct


def write_i32(f, x: int) -> None:
    f.write(struct.pack('<i', int(x)))


def write_f32(f, x: float) -> None:
    f.write(struct.pack('<f', float(x)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('tokenizer_json', help='HF tokenizer.json (BPE)')
    ap.add_argument('output_bin', help='output tokenizer.bin')
    args = ap.parse_args()

    with open(args.tokenizer_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    model = data.get('model', {})
    if model.get('type') != 'BPE':
        raise ValueError(f"unsupported tokenizer type {model.get('type')}")

    vocab = model.get('vocab', {})
    merges = model.get('merges', [])
    vocab_size = len(vocab)

    # build token list by id
    tokens = [None] * vocab_size
    for tok, idx in vocab.items():
        if idx < 0 or idx >= vocab_size:
            raise ValueError(f"bad token id {idx} for {tok}")
        tokens[idx] = tok
    if any(t is None for t in tokens):
        raise ValueError("vocab ids are not contiguous")

    # default very low score
    scores = [-1.0e9] * vocab_size

    # special tokens
    for special in ("<unk>", "<s>", "</s>"):
        if special in vocab:
            scores[vocab[special]] = 0.0

    # assign scores based on merge rank (higher score for earlier merges)
    # merge format: "a b"
    for rank, merge in enumerate(merges):
        try:
            a, b = merge.split(' ')
        except ValueError:
            continue
        merged = a + b
        idx = vocab.get(merged)
        if idx is not None:
            # higher score for smaller rank
            scores[idx] = -float(rank)

    max_len = 0
    encoded_tokens = []
    for tok in tokens:
        b = tok.encode('utf-8')
        encoded_tokens.append(b)
        if len(b) > max_len:
            max_len = len(b)

    with open(args.output_bin, 'wb') as f:
        write_i32(f, max_len)
        for i in range(vocab_size):
            write_f32(f, scores[i])
            write_i32(f, len(encoded_tokens[i]))
            f.write(encoded_tokens[i])

    print(f"wrote {args.output_bin} (vocab={vocab_size}, max_len={max_len})")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
