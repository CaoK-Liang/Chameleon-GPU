#!/usr/bin/env python3
"""Export Hugging Face BERT front/back plaintext tensors for Chameleon-GPU.

This script intentionally avoids depending on transformers. It downloads or
reads a PyTorch BERT checkpoint, tokenizes English text with a small WordPiece
implementation, and writes simple little-endian binary tensors consumed by the
C++ plaintext BERT bridge.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch


HF_BASE = "https://huggingface.co/{repo}/resolve/main/{name}"


def download_file(repo: str, name: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = HF_BASE.format(repo=repo, name=name)
    print(f"download {url} -> {dst}")
    urllib.request.urlretrieve(url, dst)


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def basic_tokenize(text: str, do_lower_case: bool) -> List[str]:
    text = " ".join(text.strip().split())
    pieces: List[str] = []
    for token in text.split():
        if do_lower_case:
            token = strip_accents(token.lower())
        pieces.extend([p for p in re.split(r"([^\w\s])", token) if p and not p.isspace()])
    return pieces


def wordpiece_tokenize(token: str, vocab: Dict[str, int], unk: str = "[UNK]") -> List[str]:
    if len(token) > 100:
        return [unk]
    output: List[str] = []
    start = 0
    while start < len(token):
        end = len(token)
        current = None
        while start < end:
            sub = token[start:end]
            if start > 0:
                sub = "##" + sub
            if sub in vocab:
                current = sub
                break
            end -= 1
        if current is None:
            return [unk]
        output.append(current)
        start = end
    return output


def tokenize(text: str, vocab: Dict[str, int], seq: int, do_lower_case: bool) -> Dict[str, np.ndarray]:
    tokens: List[str] = ["[CLS]"]
    for token in basic_tokenize(text, do_lower_case):
        tokens.extend(wordpiece_tokenize(token, vocab))
    tokens.append("[SEP]")
    if len(tokens) > seq:
        tokens = tokens[: seq - 1] + ["[SEP]"]
    input_ids = [vocab.get(t, vocab["[UNK]"]) for t in tokens]
    attention_mask = [1] * len(input_ids)
    token_type_ids = [0] * len(input_ids)
    pad = seq - len(input_ids)
    input_ids.extend([vocab["[PAD]"]] * pad)
    attention_mask.extend([0] * pad)
    token_type_ids.extend([0] * pad)
    return {
        "input_ids": np.asarray(input_ids, dtype="<i8"),
        "token_type_ids": np.asarray(token_type_ids, dtype="<i8"),
        "attention_mask": np.asarray(attention_mask, dtype="<i8"),
    }


def load_vocab(path: Path) -> Dict[str, int]:
    vocab: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            vocab[line.rstrip("\n")] = idx
    return vocab


def state_get(state: Dict[str, torch.Tensor], *names: str) -> torch.Tensor:
    prefixes = ("", "bert.")
    for prefix in prefixes:
        for name in names:
            key = prefix + name
            if key in state:
                return state[key]
    raise KeyError("missing checkpoint tensor, tried: " + ", ".join(names))


def state_has(state: Dict[str, torch.Tensor], *names: str) -> bool:
    prefixes = ("", "bert.")
    for prefix in prefixes:
        for name in names:
            if prefix + name in state:
                return True
    return False


def write_f32(path: Path, tensor: torch.Tensor | np.ndarray) -> None:
    arr = np.asarray(tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else tensor,
                     dtype="<f4")
    arr.tofile(path)


def write_i64(path: Path, values: np.ndarray) -> None:
    np.asarray(values, dtype="<i8").tofile(path)


def layer_norm_np(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def export(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    if args.download:
        repo = args.download
        for name in ("config.json", "pytorch_model.bin", "vocab.txt"):
            download_file(repo, name, model_dir / name)

    config = json.loads((model_dir / "config.json").read_text())
    hidden = int(config["hidden_size"])
    intermediate = int(config["intermediate_size"])
    num_layers = int(config["num_hidden_layers"])
    vocab_size = int(config["vocab_size"])
    max_pos = int(config["max_position_embeddings"])
    type_vocab_size = int(config.get("type_vocab_size", 2))
    eps = float(config.get("layer_norm_eps", 1e-12))
    seq = int(args.seq)

    vocab = load_vocab(model_dir / "vocab.txt")
    encoded = tokenize(args.text, vocab, seq, args.do_lower_case)

    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu")

    word = state_get(state, "embeddings.word_embeddings.weight")
    pos = state_get(state, "embeddings.position_embeddings.weight")
    tok_type = state_get(state, "embeddings.token_type_embeddings.weight")
    ln_w = state_get(state, "embeddings.LayerNorm.weight",
                     "embeddings.LayerNorm.gamma")
    ln_b = state_get(state, "embeddings.LayerNorm.bias",
                     "embeddings.LayerNorm.beta")
    pool_w = state_get(state, "pooler.dense.weight")
    pool_b = state_get(state, "pooler.dense.bias")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_i64(out_dir / "input_ids.i64.bin", encoded["input_ids"])
    write_i64(out_dir / "token_type_ids.i64.bin", encoded["token_type_ids"])
    write_i64(out_dir / "attention_mask.i64.bin", encoded["attention_mask"])
    write_f32(out_dir / "word_embeddings.f32.bin", word)
    write_f32(out_dir / "position_embeddings.f32.bin", pos)
    write_f32(out_dir / "token_type_embeddings.f32.bin", tok_type)
    write_f32(out_dir / "embeddings_layernorm_weight.f32.bin", ln_w)
    write_f32(out_dir / "embeddings_layernorm_bias.f32.bin", ln_b)
    write_f32(out_dir / "pooler_dense_weight.f32.bin", pool_w)
    write_f32(out_dir / "pooler_dense_bias.f32.bin", pool_b)

    classifier_weight = None
    classifier_bias = None
    if state_has(state, "classifier.weight") and state_has(state, "classifier.bias"):
        classifier_weight = state_get(state, "classifier.weight")
        classifier_bias = state_get(state, "classifier.bias")
        write_f32(out_dir / "classifier_weight.f32.bin", classifier_weight)
        write_f32(out_dir / "classifier_bias.f32.bin", classifier_bias)

    for layer in range(num_layers):
        src = f"encoder.layer.{layer}."
        dst = f"encoder_layer_{layer}_"
        write_f32(
            out_dir / f"{dst}query_weight.f32.bin",
            state_get(state, src + "attention.self.query.weight"),
        )
        write_f32(
            out_dir / f"{dst}query_bias.f32.bin",
            state_get(state, src + "attention.self.query.bias"),
        )
        write_f32(
            out_dir / f"{dst}key_weight.f32.bin",
            state_get(state, src + "attention.self.key.weight"),
        )
        write_f32(
            out_dir / f"{dst}key_bias.f32.bin",
            state_get(state, src + "attention.self.key.bias"),
        )
        write_f32(
            out_dir / f"{dst}value_weight.f32.bin",
            state_get(state, src + "attention.self.value.weight"),
        )
        write_f32(
            out_dir / f"{dst}value_bias.f32.bin",
            state_get(state, src + "attention.self.value.bias"),
        )
        write_f32(
            out_dir / f"{dst}attention_output_dense_weight.f32.bin",
            state_get(state, src + "attention.output.dense.weight"),
        )
        write_f32(
            out_dir / f"{dst}attention_output_dense_bias.f32.bin",
            state_get(state, src + "attention.output.dense.bias"),
        )
        write_f32(
            out_dir / f"{dst}attention_output_layernorm_weight.f32.bin",
            state_get(
                state,
                src + "attention.output.LayerNorm.weight",
                src + "attention.output.LayerNorm.gamma",
            ),
        )
        write_f32(
            out_dir / f"{dst}attention_output_layernorm_bias.f32.bin",
            state_get(
                state,
                src + "attention.output.LayerNorm.bias",
                src + "attention.output.LayerNorm.beta",
            ),
        )
        write_f32(
            out_dir / f"{dst}intermediate_dense_weight.f32.bin",
            state_get(state, src + "intermediate.dense.weight"),
        )
        write_f32(
            out_dir / f"{dst}intermediate_dense_bias.f32.bin",
            state_get(state, src + "intermediate.dense.bias"),
        )
        write_f32(
            out_dir / f"{dst}output_dense_weight.f32.bin",
            state_get(state, src + "output.dense.weight"),
        )
        write_f32(
            out_dir / f"{dst}output_dense_bias.f32.bin",
            state_get(state, src + "output.dense.bias"),
        )
        write_f32(
            out_dir / f"{dst}output_layernorm_weight.f32.bin",
            state_get(
                state,
                src + "output.LayerNorm.weight",
                src + "output.LayerNorm.gamma",
            ),
        )
        write_f32(
            out_dir / f"{dst}output_layernorm_bias.f32.bin",
            state_get(
                state,
                src + "output.LayerNorm.bias",
                src + "output.LayerNorm.beta",
            ),
        )

    input_ids = encoded["input_ids"].astype(np.int64)
    token_type_ids = encoded["token_type_ids"].astype(np.int64)
    embedding = (
        word.numpy()[input_ids]
        + pos.numpy()[np.arange(seq)]
        + tok_type.numpy()[token_type_ids]
    )
    embedding = layer_norm_np(embedding, ln_w.numpy(), ln_b.numpy(), eps)
    pooled = np.tanh(embedding[0] @ pool_w.numpy().T + pool_b.numpy())
    write_f32(out_dir / "reference_embedding_transposed.f32.bin", embedding.T)
    write_f32(out_dir / "reference_pooler_from_embedding.f32.bin", pooled)

    manifest = {
        "format": "chameleon_bert_plaintext_v1",
        "source_model_dir": str(model_dir),
        "sequence_length": seq,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab_size,
        "max_position_embeddings": max_pos,
        "type_vocab_size": type_vocab_size,
        "layer_norm_epsilon": eps,
        "has_pooler": 1,
        "has_encoder": 1,
        "has_classifier": 1 if classifier_weight is not None else 0,
        "num_labels": int(classifier_weight.shape[0]) if classifier_weight is not None else 0,
        "text": args.text,
    }
    with (out_dir / "manifest.txt").open("w", encoding="utf-8") as f:
        for key, value in manifest.items():
            f.write(f"{key}={value}\n")
    print(f"exported BERT plaintext bundle to {out_dir}")
    print(f"tokens={int(encoded['attention_mask'].sum())} seq={seq} hidden={hidden}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/huggingface/bert-base-uncased")
    parser.add_argument("--download", default="bert-base-uncased",
                        help="Hugging Face repo id to download first, or empty to disable")
    parser.add_argument("--output-dir", default="models/plaintext/bert-base-uncased-seq64")
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--text", default="a small private transformer inference test")
    parser.add_argument("--do-lower-case", action="store_true", default=True)
    export(parser.parse_args())


if __name__ == "__main__":
    main()
