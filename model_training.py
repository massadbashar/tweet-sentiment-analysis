"""Compatibility entry point for CUDA training."""

import sys

from tweet_sentiment.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
