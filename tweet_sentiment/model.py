"""Frozen Twitter GloVe embeddings and a batched Elman RNN."""

import gzip
import re
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from . import LABELS, POOLING_METHODS
from .data import PAD_ID, UNK_ID

EMBEDDING_DIM = 50
GLOVE_SEPARATOR = re.compile(r"[ \t]+")


def glove_weights(path: Path, vocab: dict[str, int]) -> tuple[Tensor, set[str]]:
    """Read only vectors needed by the training vocabulary into memory."""
    weights = torch.zeros(len(vocab), EMBEDDING_DIM)
    needed = {token for token, index in vocab.items() if index > UNK_ID}
    matched = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        first = source.readline().split()
        # The Zenodo copy has a word2vec-style count/dimension header.
        has_header = len(first) == 2 and all(field.isascii() and field.isdecimal() for field in first)
        if has_header and int(first[1]) != EMBEDDING_DIM:
            raise ValueError(f"Expected {EMBEDDING_DIM}-dimensional GloVe vectors in {path}")
        if not has_header:
            source.seek(0)
        for line_number, line in enumerate(source, start=2 if has_header else 1):
            line = line.strip(" \t\r\n")
            if not line:
                continue
            # Some GloVe tokens are Unicode whitespace, including U+0085.
            parts = GLOVE_SEPARATOR.split(line)
            if len(parts) != EMBEDDING_DIM + 1:
                raise ValueError(f"{path}, line {line_number}: invalid {EMBEDDING_DIM}D GloVe row")
            token = parts[0]
            if token in needed:
                matched[token] = [float(value) for value in parts[1:]]
                needed.remove(token)
                if not needed:
                    break

    if not matched:
        raise ValueError(f"No training vocabulary tokens matched the GloVe vectors in {path}")
    vectors = torch.tensor(list(matched.values()), dtype=torch.float32)
    if not torch.isfinite(vectors).all():
        raise ValueError(f"Non-finite GloVe vector found in {path}")
    weights[UNK_ID] = vectors.mean(dim=0)
    weights[UNK_ID + 1:] = weights[UNK_ID]
    weights[[vocab[token] for token in matched]] = vectors
    return weights, set(matched)


def pad_batch(sequences: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    return pad_sequence(sequences, batch_first=True, padding_value=PAD_ID), lengths


class TweetRNN(nn.Module):
    def __init__(
        self, vocab_size: int, hidden_size: int, weights: Tensor | None = None, *, pooling: str = "last"
    ):
        super().__init__()
        if pooling not in POOLING_METHODS:
            raise ValueError(f"Unknown RNN pooling method: {pooling}")
        self.pooling = pooling
        if weights is None:
            weights = torch.zeros(vocab_size, EMBEDDING_DIM)
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=True, padding_idx=PAD_ID)
        self.rnn = nn.RNN(EMBEDDING_DIM, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, len(LABELS))

    def forward(self, ids: Tensor, lengths: Tensor) -> Tensor:
        steps, _ = self.rnn(self.embedding(ids))
        if self.pooling == "mean":
            valid = torch.arange(ids.size(1), device=ids.device) < lengths[:, None]
            pooled = steps.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1) / lengths[:, None]
        else:
            pooled = steps[torch.arange(ids.size(0), device=ids.device), lengths - 1]
        return self.classifier(pooled)
