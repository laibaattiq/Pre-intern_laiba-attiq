"""Entry point to train and evaluate the Transformer news classifier."""
from __future__ import annotations

from train import run_training
from test import run_testing


def main() -> None:
    run_training()
    run_testing()


if __name__ == "__main__":
    main()
