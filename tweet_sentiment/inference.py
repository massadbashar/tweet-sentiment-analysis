"""Text and CSV prediction using a self-contained checkpoint."""

import csv
from itertools import islice
from pathlib import Path

import torch

from . import LABELS
from .checkpoint import load_checkpoint
from .data import encode, read_csv, records, tokenize
from .model import pad_batch


class Predictor:
    def __init__(self, checkpoint: Path, device: torch.device):
        self.device = device
        self.model, self.vocab, self.max_tokens = load_checkpoint(checkpoint, device)

    @torch.inference_mode()
    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        if not texts:
            return []
        sequences = [torch.tensor(encode(tokenize(text, self.max_tokens), self.vocab)) for text in texts]
        ids, lengths = pad_batch(sequences)
        logits = self.model(ids.to(self.device), lengths.to(self.device))
        confidences, labels = logits.softmax(dim=1).max(dim=1)
        return list(zip((LABELS[index] for index in labels.tolist()), confidences.tolist()))

    def predict_csv(self, source: Path, output: Path, batch_size: int) -> int:
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        if not source.is_file():
            raise FileNotFoundError(f"Prediction input is missing: {source}")
        output.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with read_csv(source, {"content"}) as reader:
            with output.open("x", encoding="utf-8", newline="") as sink:
                try:
                    writer = csv.writer(sink)
                    writer.writerow(["emotion", "content", "confidence"])
                    source_rows = records(source, reader)
                    while batch := list(islice(source_rows, batch_size)):
                        texts = [row["content"] for row in batch]
                        writer.writerows(
                            (label, text, f"{confidence:.8f}")
                            for text, (label, confidence) in zip(texts, self.predict(texts), strict=True)
                        )
                        count += len(texts)
                    sink.flush()
                except BaseException:
                    sink.close()
                    output.unlink()
                    raise
        return count
