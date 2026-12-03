"""Versioned, self-contained inference checkpoints."""

from pathlib import Path

import torch

from . import LABELS, POOLING_METHODS
from .data import PAD, PAD_ID, UNK, UNK_ID
from .model import TweetRNN

FORMAT_VERSION = 2


def save_checkpoint(
    path: Path, state: dict, vocab: dict, hidden_size: int, max_tokens: int, *, pooling: str = "last"
) -> None:
    torch.save(
        {
            "version": FORMAT_VERSION,
            "labels": list(LABELS),
            "vocab": vocab,
            "hidden_size": hidden_size,
            "max_tokens": max_tokens,
            "pooling": pooling,
            "state_dict": state,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[TweetRNN, dict[str, int], int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("version") not in (1, FORMAT_VERSION):
        raise ValueError(f"{path} is not a supported tweet sentiment checkpoint (expected v1 or v2)")
    if checkpoint.get("labels") != list(LABELS):
        raise ValueError(f"{path} has an incompatible label order")
    vocab = checkpoint.get("vocab")
    if (
        not isinstance(vocab, dict)
        or not all(isinstance(token, str) and type(index) is int for token, index in vocab.items())
        or vocab.get(PAD) != PAD_ID
        or vocab.get(UNK) != UNK_ID
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError(f"{path} has an invalid vocabulary")
    hidden_size, max_tokens = checkpoint.get("hidden_size"), checkpoint.get("max_tokens")
    if type(hidden_size) is not int or hidden_size < 1 or type(max_tokens) is not int or max_tokens < 1:
        raise ValueError(f"{path} has invalid model settings")
    pooling = "last" if checkpoint["version"] == 1 else checkpoint.get("pooling")
    if pooling not in POOLING_METHODS:
        raise ValueError(f"{path} has an invalid pooling setting")
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError(f"{path} is missing model weights")
    model = TweetRNN(len(vocab), hidden_size, pooling=pooling)
    model.load_state_dict(state)
    return model.to(device).eval(), vocab, max_tokens
