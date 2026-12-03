# Tweet Sentiment Analysis

Classify English tweets as **happiness**, **sadness**, or **neutral** using 50-dimensional Twitter GloVe embeddings and a PyTorch recurrent neural network. The project preserves the original three-label task and word-level RNN approach, with minibatch CUDA training, reproducible splits, and a self-contained prediction checkpoint.

## Train on the supplied dataset

The checked-in environment lock targets **64-bit Windows, Python 3.14, and an NVIDIA GPU**. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use an NVIDIA driver that supports CUDA 12.8. PyTorch supplies its own CUDA runtime, so this workflow does not require a separate CUDA toolkit installation. The CUDA wheel is approximately 2.6 GiB. [PyTorch wheel installation reference](https://pytorch.org/get-started/previous-versions/)

You need a separate copy of the supplied `dataset.zip` to reproduce the reported scores. Place the archive in this directory and extract the two CSVs in PowerShell.

```powershell
Expand-Archive -LiteralPath dataset.zip -DestinationPath data/raw
```

From the project directory, run these commands in PowerShell.

```powershell
uv sync --locked
uv run --locked python -m tweet_sentiment check-gpu
uv run --locked python -m tweet_sentiment fetch-data
uv run --locked python -m tweet_sentiment train --train-csv data/raw/trainEmotions.csv --test-csv data/raw/testEmotions.csv --glove data/raw/glove.twitter.27B.50d.txt.gz --pooling mean --output runs/mean-pooling
```

`check-gpu` verifies matrix multiplication and an RNN forward, backward, and optimizer step on CUDA. Training repeats this check and exits if CUDA is unavailable or incompatible. Each training invocation needs a new output directory.

### Benchmark results

The two RNN runs used the same inputs, splits, training settings, and seed. Mean pooling averages the hidden states across all valid tokens. To reproduce the original model, use `--pooling last --output runs/original-splits` in the training command.

| Metric | Majority class | Final-state RNN | Mean-pooled RNN |
| --- | ---: | ---: | ---: |
| Validation macro F1 | — | 0.6274 | **0.6366** |
| Test macro F1 | 0.1823 | 0.4971 | **0.5116** |
| Test accuracy | 37.65% | 49.80% | **51.16%** |
| Test balanced accuracy | 33.33% | 51.34% | **52.66%** |

The mean-pooled model correctly classified 65 additional tweets out of 4,805. Happiness recall rose from 36.43% to 40.08%, while neutral recall fell from 52.00% to 50.76%. The best mean-pooled checkpoint came from epoch 23 of 25. Training and per-epoch validation took 11.1 seconds on an RTX 5070 using PyTorch 2.11.0+cu128.

The supplied test file was evaluated during development. These figures describe a comparison on that benchmark. Performance on unseen sources remains unmeasured.

### Data and embeddings

The supplied archive contains two UTF-8 CSVs with `emotion` and `content` columns. The training file has 14,504 rows and the test file has 4,837 rows. After cleaning and overlap removal with the default settings, the pipeline uses 12,077 training, 2,132 validation, and 4,805 held-out examples. Validation is drawn from the training file.

| CSV | SHA-256 |
| --- | --- |
| `trainEmotions.csv` | `c53b7fa8d9b0fa3da96ba380998ef284e2c1e30bbfec73c8b41cc906cf8fe9d9` |
| `testEmotions.csv` | `bf43a8178985add29afae12ad19d9e26f65b05023707aae47553f4cce9877c5e` |

`fetch-data` downloads or verifies the SHA-256 of the 50-dimensional Twitter GloVe archive. The supplied ZIP, extracted CSVs, and embedding archive are excluded from version control. [Stanford GloVe project](https://nlp.stanford.edu/projects/glove/) · [50D GloVe archive](https://zenodo.org/records/3237458)

### Run artifacts

| File | Contents |
| --- | --- |
| `model.pt` | Selected model weights, pooling method, vocabulary, label order, and token limit |
| `metrics.json` | Held-out metrics, majority-class baseline, input and split hashes, run settings, and GPU details |
| `history.csv` | Per-epoch training and validation losses and validation macro F1 |
| `learning_curves.png` | Loss and validation macro F1 across epochs |
| `confusion_matrix.png` | Held-out counts by true and predicted label |

## Predict

Prediction uses the saved checkpoint and supports CPU inference by default. Pass `--device cuda` to request GPU inference.

```powershell
uv run --locked python -m tweet_sentiment predict --text "I finally got some good news!" --checkpoint runs/mean-pooling/model.pt
uv run --locked python -m tweet_sentiment predict tweets.csv --checkpoint runs/mean-pooling/model.pt --output runs/predictions.csv
```

For CSV input, provide a UTF-8 file with a header and a `content` column. The output preserves row order and writes `emotion,content,confidence`. Confidence is the predicted class's softmax score. The original `model_training.py` and `predict.py` entry points delegate to these commands.

## Tests and design

```powershell
uv pip check
uv run --locked python -m pytest -m "not gpu"
uv run --locked python -m pytest -m gpu
```

The GPU integration test exercises training, artifact generation, and inference with a small fixture. It repeats training with the same seed and compares the metrics and history. See [Architecture and evaluation](docs/architecture.md) and the [original project audit](docs/audit.md).
