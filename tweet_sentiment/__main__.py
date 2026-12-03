"""Project command-line entry point."""

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

from . import POOLING_METHODS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Twitter GloVe RNN emotion classification")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-gpu", help="Run CUDA matmul and RNN forward/backward checks")

    fetch = commands.add_parser("fetch-data", help="Download or verify the Twitter GloVe embeddings")
    fetch.add_argument("--output", type=Path, default=Path("data/raw"))

    train = commands.add_parser("train", help="Train on CUDA and score a held-out test split")
    sources = train.add_mutually_exclusive_group(required=True)
    sources.add_argument("--dataset", type=Path, help="CrowdFlower CSV with content and sentiment columns")
    sources.add_argument("--train-csv", type=Path, help="Supplied training CSV with content and emotion columns")
    train.add_argument("--test-csv", type=Path, help="Required with --train-csv")
    train.add_argument("--glove", type=Path, required=True, help="50D Twitter GloVe text or gzip file")
    train.add_argument("--output", type=Path, required=True, help="New directory for this run")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-tokens", type=int, default=64)
    train.add_argument("--hidden-size", type=int, default=50)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--epochs", type=int, default=25)
    train.add_argument("--patience", type=int, default=5)
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument(
        "--pooling", choices=POOLING_METHODS, default="last",
        help="Summarize a tweet with the final state (default) or the mean of all valid states",
    )

    predict = commands.add_parser("predict", help="Predict emotion from one tweet or a CSV")
    inputs = predict.add_mutually_exclusive_group(required=True)
    inputs.add_argument("input", type=Path, nargs="?", help="CSV with a content column")
    inputs.add_argument("--text", help="A single tweet")
    predict.add_argument("--checkpoint", type=Path, default=Path("runs/original-splits/model.pt"))
    predict.add_argument("--output", type=Path, default=Path("prediction.csv"))
    predict.add_argument("--batch-size", type=int, default=128)
    predict.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch-data":
            from .assets import fetch_data

            fetch_data(args.output)
        elif args.command == "check-gpu":
            from .runtime import verify_cuda

            _, hardware = verify_cuda()
            print(json.dumps(hardware, indent=2))
        elif args.command == "train":
            from .training import TrainingConfig, train

            if (args.train_csv is None) != (args.test_csv is None):
                parser.error("--train-csv and --test-csv must be used together")
            paths = (args.dataset,) if args.dataset else (args.train_csv, args.test_csv)
            config = TrainingConfig(
                seed=args.seed,
                max_tokens=args.max_tokens,
                hidden_size=args.hidden_size,
                batch_size=args.batch_size,
                epochs=args.epochs,
                patience=args.patience,
                learning_rate=args.learning_rate,
                pooling=args.pooling,
            )
            metrics = train(paths, args.glove, args.output, config)
            print(
                f"Test macro F1 {metrics['test']['macro_f1']:.4f} | "
                f"accuracy {metrics['test']['accuracy']:.4f} | artifacts {args.output}"
            )
        else:
            import torch

            from .inference import Predictor

            if args.device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA inference was requested but CUDA is unavailable")
            predictor = Predictor(args.checkpoint, torch.device(args.device))
            if args.text is not None:
                [(label, confidence)] = predictor.predict([args.text])
                print(json.dumps({"emotion": label, "confidence": confidence}))
            else:
                count = predictor.predict_csv(args.input, args.output, args.batch_size)
                print(f"Wrote {count} predictions to {args.output}")
    except (OSError, ValueError, RuntimeError, csv.Error, pickle.UnpicklingError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
