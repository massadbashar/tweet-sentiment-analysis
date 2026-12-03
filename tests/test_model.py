import csv
import gzip

import pytest
import torch

from tweet_sentiment import LABELS
from tweet_sentiment.checkpoint import load_checkpoint, save_checkpoint
from tweet_sentiment.data import PAD, UNK
from tweet_sentiment.inference import Predictor
from tweet_sentiment.model import EMBEDDING_DIM, TweetRNN, glove_weights
from tweet_sentiment.reports import classification_metrics
from tweet_sentiment.runtime import verify_cuda


def test_glove_reads_gzip_without_treating_unicode_tokens_as_delimiters(tmp_path):
    path = tmp_path / "glove.txt.gz"
    ones = " ".join(["1"] * EMBEDDING_DIM)
    twos = " ".join(["2"] * EMBEDDING_DIM)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(f"3 {EMBEDDING_DIM}\nhello {ones}\n\x85 {ones}\nbye {twos}\n")
    weights, matched = glove_weights(path, {PAD: 0, UNK: 1, "hello": 2, "bye": 3, "unlisted": 4})
    assert matched == {"hello", "bye"}
    torch.testing.assert_close(weights[:, 0], torch.tensor([0.0, 1.5, 1.0, 2.0, 1.5]))


@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_pooling_uses_valid_states_and_is_invariant_to_padding(pooling):
    torch.manual_seed(7)
    model = TweetRNN(4, 5, torch.randn(4, EMBEDDING_DIM), pooling=pooling).eval()
    ids = torch.tensor([[2, 3]])
    with torch.inference_mode():
        steps, _ = model.rnn(model.embedding(ids))
        expected = model.classifier(steps.mean(dim=1) if pooling == "mean" else steps[:, -1])
        solo = model(ids, torch.tensor([2]))
        batch = model(torch.tensor([[2, 3, 0], [3, 2, 2]]), torch.tensor([2, 3]))
    torch.testing.assert_close(solo, expected)
    torch.testing.assert_close(solo[0], batch[0])


def test_version_one_checkpoint_preserves_final_state_pooling(tmp_path):
    model = TweetRNN(3, 4)
    checkpoint = tmp_path / "model.pt"
    torch.save({
        "version": 1, "labels": list(LABELS), "vocab": {PAD: 0, UNK: 1, "hello": 2},
        "hidden_size": 4, "max_tokens": 64, "state_dict": model.state_dict(),
    }, checkpoint)
    loaded, _, _ = load_checkpoint(checkpoint, torch.device("cpu"))
    assert loaded.pooling == "last"
    ids, lengths = torch.tensor([[2, 1]]), torch.tensor([2])
    torch.testing.assert_close(loaded(ids, lengths), model(ids, lengths))


def test_checkpoint_round_trip_and_unlabeled_csv(tmp_path):
    model = TweetRNN(3, 4, pooling="mean")
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, model.state_dict(), {PAD: 0, UNK: 1, "hello": 2}, 4, 64, pooling="mean")
    loaded, _, _ = load_checkpoint(checkpoint, torch.device("cpu"))
    assert loaded.pooling == "mean"
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[key])

    inputs, outputs = tmp_path / "input.csv", tmp_path / "output.csv"
    inputs.write_text('content\n"hello, hello"\n""\n', encoding="utf-8")
    predictor = Predictor(checkpoint, torch.device("cpu"))
    assert predictor.predict_csv(inputs, outputs, batch_size=1) == 2
    with outputs.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["content"] for row in rows] == ["hello, hello", ""]
    assert all(row["emotion"] in LABELS and 0 <= float(row["confidence"]) <= 1 for row in rows)
    with pytest.raises(FileExistsError):
        predictor.predict_csv(inputs, outputs, batch_size=1)

    inputs.write_text("content\nvalid\nmalformed,extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        predictor.predict_csv(inputs, tmp_path / "failed.csv", batch_size=2)
    assert not (tmp_path / "failed.csv").exists()


def test_metrics_keep_class_order_and_count_every_example():
    metrics = classification_metrics([0, 1, 2, 2], [0, 0, 0, 0])
    assert metrics["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [2, 0, 0]]
    assert metrics["accuracy"] == 0.25
    assert metrics["macro_f1"] == pytest.approx(2 / 15)
    assert metrics["balanced_accuracy"] == pytest.approx(1 / 3)


def test_cuda_probe_rejects_cpu_only_build(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", None)
    with pytest.raises(RuntimeError, match="no CUDA runtime"):
        verify_cuda()
