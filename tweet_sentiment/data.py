"""Tweet normalization, validated CSV input, and leakage-resistant splits."""

import csv
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import train_test_split

from . import LABELS

URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
MENTION = re.compile(r"(?<!\w)@[a-z0-9_]+", re.IGNORECASE)
TOKENS = re.compile(r"<url>|<user>|[:;=8][-^']?[)(dp/]|\w+(?:'\w+)*|[^\w\s]")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1


def tokenize(text: str, max_tokens: int) -> tuple[str, ...]:
    """Normalize case, Unicode, links and handles while keeping affective symbols."""
    text = unicodedata.normalize("NFKC", html.unescape(text)).lower().replace("’", "'")

    def replace_url(match: re.Match[str]) -> str:
        url = match[0]
        return " <url> " + url[len(url.rstrip(".,!?;:)")):]

    text = URL.sub(replace_url, text)
    text = MENTION.sub(" <user> ", text)
    return tuple(TOKENS.findall(text)[:max_tokens])


@dataclass(frozen=True)
class Example:
    tokens: tuple[str, ...]
    label: int


@dataclass(frozen=True)
class Corpus:
    examples: list[Example]
    keys: set[tuple[str, ...]]
    counts: dict[str, int]


@dataclass(frozen=True)
class Splits:
    train: list[Example]
    validation: list[Example]
    test: list[Example]
    cleaning: dict[str, dict[str, int] | int]


@contextmanager
def read_csv(path: Path, required: set[str]) -> Iterator[csv.DictReader]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        fields = reader.fieldnames or []
        if missing := required - set(fields):
            raise ValueError(f"{path} is missing CSV columns: {', '.join(sorted(missing))}")
        if len(set(fields)) != len(fields):
            raise ValueError(f"{path} has duplicate CSV column names")
        yield reader


def records(path: Path, reader: csv.DictReader) -> Iterator[dict[str, str]]:
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{path}, line {reader.line_num}: row does not match the CSV header")
        yield row


def load_corpus(
    path: Path, label_column: str, max_tokens: int, *, filter_labels: bool = False
) -> Corpus:
    groups: dict[tuple[str, ...], Counter[int]] = defaultdict(Counter)
    counts = dict.fromkeys(
        ("rows", "other_labels", "empty", "duplicates", "conflicting_rows", "retained"), 0
    )
    with read_csv(path, {"content", label_column}) as reader:
        for row in records(path, reader):
            counts["rows"] += 1
            label = row[label_column].strip().lower()
            if label not in LABEL_TO_ID:
                if not filter_labels or not label:
                    raise ValueError(f"{path}, line {reader.line_num}: invalid {label_column} label")
                counts["other_labels"] += 1
                continue
            tokens = tokenize(row["content"], max_tokens)
            if not tokens:
                counts["empty"] += 1
                continue
            groups[tokens][LABEL_TO_ID[label]] += 1

    examples = []
    for tokens, labels in sorted(groups.items()):
        if len(labels) > 1:
            counts["conflicting_rows"] += labels.total()
            continue
        label, occurrences = next(iter(labels.items()))
        counts["duplicates"] += occurrences - 1
        examples.append(Example(tokens, label))
    counts["retained"] = len(examples)
    return Corpus(examples, set(groups), counts)


def stratify(
    examples: list[Example], seed: int, fraction: float
) -> tuple[list[Example], list[Example]]:
    return train_test_split(
        examples, test_size=fraction, random_state=seed,
        stratify=[example.label for example in examples],
    )


def benchmark_splits(path: Path, seed: int, max_tokens: int) -> Splits:
    corpus = load_corpus(path, "sentiment", max_tokens, filter_labels=True)
    train, holdout = stratify(corpus.examples, seed, 0.30)
    validation, test = stratify(holdout, seed, 0.50)
    result = Splits(train, validation, test, {"corpus": corpus.counts})
    validate_splits(result)
    return result


def supplied_splits(train_path: Path, test_path: Path, seed: int, max_tokens: int) -> Splits:
    train_source = load_corpus(train_path, "emotion", max_tokens)
    test_source = load_corpus(test_path, "emotion", max_tokens)
    # Include test keys discarded for conflicting labels. Their presence in the
    # file still makes matching training inputs unsuitable for this split.
    eligible = [example for example in train_source.examples if example.tokens not in test_source.keys]
    train, validation = stratify(eligible, seed, 0.15)
    result = Splits(
        train, validation, test_source.examples,
        {
            "train_source": train_source.counts, "test_source": test_source.counts,
            "train_overlap_removed": len(train_source.examples) - len(eligible),
        },
    )
    validate_splits(result)
    return result


def validate_splits(splits: Splits) -> None:
    seen = set()
    for name in ("train", "validation", "test"):
        examples = getattr(splits, name)
        if {example.label for example in examples} != set(range(len(LABELS))):
            raise ValueError(f"The {name} split must contain all {len(LABELS)} labels after cleaning")
        keys = {example.tokens for example in examples}
        if seen & keys or len(keys) != len(examples):
            raise ValueError(f"Duplicate normalized input detected in the {name} split")
        seen.update(keys)


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def split_sha256(examples: list[Example]) -> str:
    digest = hashlib.sha256()
    for example in examples:
        digest.update(json.dumps([example.tokens, example.label]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def vocabulary(examples: list[Example]) -> dict[str, int]:
    tokens = sorted({token for example in examples for token in example.tokens})
    return {token: index for index, token in enumerate([PAD, UNK, *tokens])}


def encode(tokens: tuple[str, ...], vocab: dict[str, int]) -> list[int]:
    return [vocab.get(token, UNK_ID) for token in tokens] or [UNK_ID]
