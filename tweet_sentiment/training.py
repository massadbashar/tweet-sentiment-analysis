"""CUDA training, validation-only selection, and held-out reporting."""

import csv
import json
import math
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
from sklearn.metrics import f1_score
from torch import Tensor, nn
from torch.utils.data import DataLoader

from . import LABELS, POOLING_METHODS
from .checkpoint import save_checkpoint
from .data import (
    Example, benchmark_splits, encode, file_sha256, split_sha256, supplied_splits, vocabulary,
)
from .model import TweetRNN, glove_weights, pad_batch
from .reports import classification_metrics, save_plots
from .runtime import verify_cuda


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    max_tokens: int = 64
    hidden_size: int = 50
    batch_size: int = 64
    epochs: int = 25
    patience: int = 5
    learning_rate: float = 0.001
    pooling: str = "last"

    def __post_init__(self):
        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be between 0 and 4294967295")
        if min(self.max_tokens, self.hidden_size, self.batch_size, self.epochs, self.patience) < 1:
            raise ValueError("Token limit, hidden size, batch size, epochs and patience must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if self.pooling not in POOLING_METHODS:
            raise ValueError(f"Unknown RNN pooling method: {self.pooling}")


def collate(batch: list[tuple[Tensor, int]]) -> tuple[Tensor, Tensor, Tensor]:
    sequences, labels = zip(*batch)
    ids, lengths = pad_batch(sequences)
    return ids, lengths, torch.tensor(labels)


def loader(
    examples: list[Example], vocab: dict[str, int], config: TrainingConfig, *, shuffle: bool = False
) -> DataLoader:
    encoded = [(torch.tensor(encode(example.tokens, vocab)), example.label) for example in examples]
    return DataLoader(
        encoded,
        batch_size=config.batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(config.seed),
        pin_memory=True,
    )


def run_epoch(
    model: TweetRNN,
    batches: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    class_weights: Tensor | None = None,
) -> tuple[float, list[int], list[int]]:
    training = optimizer is not None
    model.train(training)
    loss_total = torch.zeros((), device=device)
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for ids, lengths, labels in batches:
            ids, lengths, labels = (tensor.to(device, non_blocking=True) for tensor in (ids, lengths, labels))
            logits = model(ids, lengths)
            loss = nn.functional.cross_entropy(logits, labels, reduction="none")
            loss_total += loss.detach().sum()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                weights = class_weights[labels]
                (loss * weights).sum().div(weights.sum()).backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            else:
                targets.append(labels)
                predictions.append(logits.argmax(dim=1))

    average_loss = loss_total.item() / len(batches.dataset)
    if not math.isfinite(average_loss):
        raise RuntimeError("Encountered non-finite cross-entropy")
    if training:
        return average_loss, [], []
    return average_loss, torch.cat(targets).tolist(), torch.cat(predictions).tolist()


def train(
    data_paths: tuple[Path, ...], glove: Path, output: Path, config: TrainingConfig
) -> dict:
    if len(data_paths) not in (1, 2):
        raise ValueError("Provide one benchmark CSV or a training and a test CSV")
    for path in (*data_paths, glove):
        if not path.is_file():
            raise FileNotFoundError(f"Required input is missing: {path}")
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")

    device, hardware = verify_cuda()
    print(f"CUDA preflight passed on {hardware['gpu']} ({hardware['architecture']})", flush=True)
    torch.manual_seed(config.seed)
    input_paths = (*data_paths, glove)
    input_hashes = [file_sha256(path) for path in input_paths]
    if len(data_paths) == 1:
        splits = benchmark_splits(data_paths[0], config.seed, config.max_tokens)
        dataset = "crowdflower_csv"
    else:
        splits = supplied_splits(*data_paths, config.seed, config.max_tokens)
        dataset = "supplied_splits"

    vocab = vocabulary(splits.train)
    weights, matched = glove_weights(glove, vocab)
    torch.cuda.reset_peak_memory_stats(device)
    model = TweetRNN(len(vocab), config.hidden_size, weights, pooling=config.pooling).to(device)
    train_batches = loader(splits.train, vocab, config, shuffle=True)
    val_batches = loader(splits.validation, vocab, config)
    counts = Counter(example.label for example in splits.train)
    class_weights = torch.tensor(
        [len(splits.train) / (len(LABELS) * counts[index]) for index in range(len(LABELS))],
        device=device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = []
    best_score, best_epoch = -1.0, 0
    best_state = {}
    start = perf_counter()
    for epoch in range(1, config.epochs + 1):
        train_loss, _, _ = run_epoch(model, train_batches, device, optimizer, class_weights)
        val_loss, targets, predictions = run_epoch(model, val_batches, device)
        score = f1_score(targets, predictions, labels=range(len(LABELS)), average="macro", zero_division=0)
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "validation_loss": val_loss, "validation_macro_f1": score,
        })
        print(
            f"Epoch {epoch:02d}  train loss {train_loss:.4f}  validation loss {val_loss:.4f}"
            f"  validation macro F1 {score:.4f}", flush=True,
        )
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}
        if epoch - best_epoch >= config.patience:
            break
    training_seconds = perf_counter() - start

    best_model_loss = history[best_epoch - 1]["validation_loss"]
    model.load_state_dict(best_state)
    test_loss, targets, predictions = run_epoch(model, loader(splits.test, vocab, config), device)
    test_metrics = classification_metrics(targets, predictions)
    test_metrics["cross_entropy"] = test_loss
    majority = max(range(len(LABELS)), key=counts.__getitem__)
    split_metadata = {}
    for name in ("train", "validation", "test"):
        examples = getattr(splits, name)
        split_metadata[name] = {
            "rows": len(examples),
            "labels": dict(Counter(LABELS[example.label] for example in examples)),
            "sha256": split_sha256(examples),
        }
    if [file_sha256(path) for path in input_paths] != input_hashes:
        raise RuntimeError("A training input changed during the run")
    metrics = {
        "labels": list(LABELS),
        "dataset": dataset,
        "inputs": [
            {"file": path.name, "sha256": digest}
            for path, digest in zip(input_paths, input_hashes, strict=True)
        ],
        "cleaning": splits.cleaning,
        "splits": split_metadata,
        "config": asdict(config),
        "embedding": {
            "training_vocabulary": len(vocab) - 2,
            "glove_matched": len(matched),
            "train_token_coverage": (
                sum(token in matched for example in splits.train for token in example.tokens)
                / sum(len(example.tokens) for example in splits.train)
            ),
        },
        "hardware": hardware | {"peak_torch_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20},
        "training_seconds": training_seconds,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "validation_macro_f1": best_score,
        "validation_cross_entropy": best_model_loss,
        "test": test_metrics,
        "majority_baseline": {
            "predicted_label": LABELS[majority],
            **classification_metrics(targets, [majority] * len(targets)),
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage beside the destination so the rename is atomic and the run inherits
    # the destination parent's access rules, including on Windows.
    staging = output.parent / f".run-{uuid4().hex}"
    staging.mkdir()
    try:
        save_checkpoint(
            staging / "model.pt", best_state, vocab, config.hidden_size, config.max_tokens,
            pooling=config.pooling,
        )
        (staging / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        with (staging / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        save_plots(staging, history, best_epoch, test_metrics)
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return metrics
