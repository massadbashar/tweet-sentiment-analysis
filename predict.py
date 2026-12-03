"""Compatibility entry point for tweet prediction."""

import sys

from tweet_sentiment.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main(["predict", *sys.argv[1:]]))
