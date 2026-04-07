#!/usr/bin/env python3

from __future__ import annotations

import argparse

from common import load_config, train_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ACT on the configured MuJoCo LeRobot dataset.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_policy(cfg)


if __name__ == "__main__":
    main()
