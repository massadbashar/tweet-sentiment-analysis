import csv
import json

import pytest
import torch

from tweet_sentiment import LABELS
from tweet_sentiment.__main__ import main
from tweet_sentiment.model import EMBEDDING_DIM


@pytest.mark.gpu
def test_reproducible_cuda_training_and_prediction_through_cli(tmp_path, capsys):
    if not torch.cuda.is_available():
        pytest.skip("A CUDA GPU is required for this integration test")
    dataset, glove = tmp_path / "tweets.csv", tmp_path / "glove.txt"
    with dataset.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sentiment", "content"])
        for label in LABELS:
            writer.writerows((label, f"{label} sample number {i}") for i in range(12))
    with glove.open("w", encoding="utf-8") as stream:
        for index, label in enumerate(LABELS):
            vector = ["1" if dimension == index else "0" for dimension in range(EMBEDDING_DIM)]
            stream.write(f"{label} {' '.join(vector)}\n")

    results = []
    for index in range(2):
        output = tmp_path / f"run-{index}"
        assert main([
            "train", "--dataset", str(dataset), "--glove", str(glove),
            "--output", str(output), "--epochs", "2", "--pooling", "mean",
        ]) == 0
        metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["hardware"]["device"].startswith("cuda:")
        assert metrics["config"]["pooling"] == "mean"
        assert sum(map(sum, metrics["test"]["confusion_matrix"])) == metrics["splits"]["test"]["rows"]
        for filename in ("model.pt", "history.csv", "learning_curves.png", "confusion_matrix.png"):
            assert (output / filename).stat().st_size > 0
        results.append((metrics["test"], (output / "history.csv").read_text(encoding="utf-8")))
    assert results[0] == results[1]

    capsys.readouterr()
    assert main(["predict", "--text", "happiness", "--checkpoint", str(output / "model.pt")]) == 0
    assert json.loads(capsys.readouterr().out)["emotion"] in LABELS
