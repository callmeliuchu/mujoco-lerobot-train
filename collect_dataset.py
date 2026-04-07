#!/usr/bin/env python3

from __future__ import annotations

import argparse

from common import collect_dataset, load_config, maybe_reexec_with_mjpython


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect a minimal MuJoCo pick-place dataset in LeRobot format.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    maybe_reexec_with_mjpython(cfg.dataset.show_viewer, "MUJOCO_LEROBOT_COLLECT_REEXEC")
    collect_dataset(cfg)
    print(f"dataset_root={cfg.dataset.root}")
    print(f"repo_id={cfg.dataset.repo_id}")


if __name__ == "__main__":
    main()
