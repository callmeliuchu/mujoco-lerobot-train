#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_PATH="${1:-$SCRIPT_DIR/config.json}"

eval "$(
CONFIG_PATH="$CONFIG_PATH" python3 - <<'PY'
import json
import os
import shlex
from pathlib import Path

config_path = Path(os.environ["CONFIG_PATH"]).expanduser().resolve()
base_dir = config_path.parent
cfg = json.loads(config_path.read_text())

def resolve_path(value: str) -> str:
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())

dataset = cfg["dataset"]
train = cfg["train"]

values = {
    "DATASET_REPO_ID": dataset["repo_id"],
    "DATASET_ROOT": resolve_path(dataset["root"]),
    "OUTPUT_DIR": resolve_path(train["output_dir"]),
    "JOB_NAME": train["job_name"],
    "DEVICE": train["device"],
    "BATCH_SIZE": str(train["batch_size"]),
    "NUM_WORKERS": str(train["num_workers"]),
    "STEPS": str(train["steps"]),
    "SAVE_FREQ": str(train["save_freq"]),
    "LOG_FREQ": str(train["log_freq"]),
    "EVAL_FREQ": str(train["eval_freq"]),
    "SEED": str(train["seed"]),
    "WANDB_ENABLE": "true" if train["wandb_enable"] else "false",
    "RESUME": "true" if train["resume"] else "false",
}

for key, value in values.items():
    print(f"{key}={shlex.quote(value)}")
PY
)"

echo "command=lerobot-train --dataset.repo_id=$DATASET_REPO_ID --dataset.root=$DATASET_ROOT --policy.type=act --policy.push_to_hub=false --output_dir=$OUTPUT_DIR --job_name=$JOB_NAME --policy.device=$DEVICE --batch_size=$BATCH_SIZE --num_workers=$NUM_WORKERS --steps=$STEPS --save_freq=$SAVE_FREQ --log_freq=$LOG_FREQ --eval_freq=$EVAL_FREQ --seed=$SEED --wandb.enable=$WANDB_ENABLE --resume=$RESUME"

exec lerobot-train \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --policy.type=act \
  --policy.push_to_hub=false \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --policy.device="$DEVICE" \
  --batch_size="$BATCH_SIZE" \
  --num_workers="$NUM_WORKERS" \
  --steps="$STEPS" \
  --save_freq="$SAVE_FREQ" \
  --log_freq="$LOG_FREQ" \
  --eval_freq="$EVAL_FREQ" \
  --seed="$SEED" \
  --wandb.enable="$WANDB_ENABLE" \
  --resume="$RESUME"
