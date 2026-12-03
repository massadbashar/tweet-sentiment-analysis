import csv

import pytest

from tweet_sentiment import LABELS
from tweet_sentiment.data import (
    PAD, UNK, benchmark_splits, encode, load_corpus, supplied_splits, tokenize, vocabulary,
)


def write_corpus(path, label_column, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["content", label_column])
        writer.writerows(rows)


def test_tweet_tokenization_preserves_sentiment_signals():
    assert tokenize("  I CAN’T @Someone https://example.com/a! CafＥ 😢 :D &amp; #happy ", 20) == (
        "i", "can't", "<user>", "<url>", "!", "cafe", "😢", ":d", "&", "#", "happy",
    )
    assert tokenize("a b c", 2) == ("a", "b")
    assert encode(tokenize("  ", 10), {PAD: 0, UNK: 1}) == [1]


def test_corpus_counts_duplicates_conflicts_and_blanks(tmp_path):
    path = tmp_path / "corpus.csv"
    write_corpus(path, "sentiment", [
        ("Hey @person", "neutral"),
        ("HEY @other", "neutral"),
        ("Feel it", "happiness"),
        ("feel it", "sadness"),
        ("  ", "neutral"),
        ("Something else", "worry"),
    ])
    corpus = load_corpus(path, "sentiment", 64, filter_labels=True)
    assert corpus.counts == {
        "rows": 6, "other_labels": 1, "empty": 1, "duplicates": 1,
        "conflicting_rows": 2, "retained": 1,
    }
    assert corpus.examples[0].tokens == ("hey", "<user>")


def test_splits_are_stratified_deterministic_and_vocabulary_is_training_only(tmp_path):
    path = tmp_path / "corpus.csv"
    write_corpus(path, "sentiment", [(f"{label}{index}", label) for label in LABELS for index in range(30)])
    first = benchmark_splits(path, seed=42, max_tokens=64)
    assert first == benchmark_splits(path, seed=42, max_tokens=64)
    assert sum(map(len, [first.train, first.validation, first.test])) == 90
    vocab = vocabulary(first.train)
    for example in first.validation + first.test:
        assert encode(example.tokens, vocab) == [1]


def test_supplied_test_overlap_removed_even_when_test_labels_conflict(tmp_path):
    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    write_corpus(train, "emotion", [
        *((f"train {label}{i}", label) for label in LABELS for i in range(15)),
        ("@somebody conflict", "happiness"),
        ("@somebody overlap", "neutral"),
    ])
    write_corpus(test, "emotion", [
        *((f"test {label}{i}", label) for label in LABELS for i in range(3)),
        ("@anyone conflict", "happiness"),
        ("@anyone conflict", "neutral"),
        ("@anyone overlap", "sadness"),
    ])
    splits = supplied_splits(train, test, seed=42, max_tokens=64)
    assert splits.cleaning["train_overlap_removed"] == 2
    assert len(splits.test) == 10
    assert all(example.tokens[0] != "<user>" for example in splits.train + splits.validation)


@pytest.mark.parametrize("raw, message", [
    ("text,emotion\nFine,neutral\n", "missing CSV columns"),
    ("content,emotion\nFine,neutral,extra\n", "row does not match"),
    ("content,emotion\nFine,worry\n", "invalid emotion label"),
])
def test_invalid_schema_or_label_fails_explicitly(tmp_path, raw, message):
    path = tmp_path / "invalid.csv"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_corpus(path, "emotion", max_tokens=64)
