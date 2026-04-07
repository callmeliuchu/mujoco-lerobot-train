#!/usr/bin/env python3

from __future__ import annotations

import argparse

from common import load_config, viz_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Open lerobot dataset visualization for the configured dataset.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    viz_dataset(cfg)


if __name__ == "__main__":
    main()
