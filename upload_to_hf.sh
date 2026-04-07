#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ID="${1:-}"
REPO_TYPE="${HF_REPO_TYPE:-model}"
PRIVATE_FLAG="${HF_PRIVATE:-0}"
CLI_BIN="${HF_CLI_BIN:-huggingface-cli}"

if [[ -z "$REPO_ID" ]]; then
  echo "usage: bash $SCRIPT_DIR/upload_to_hf.sh <repo_id>"
  echo "example: bash $SCRIPT_DIR/upload_to_hf.sh lcccluck/mujoco-lerobot-train"
  exit 1
fi

if ! command -v "$CLI_BIN" >/dev/null 2>&1; then
  echo "huggingface-cli not found. Install huggingface_hub first."
  exit 1
fi

OWNER="${REPO_ID%%/*}"
NAME="${REPO_ID#*/}"
if [[ "$OWNER" == "$NAME" ]]; then
  echo "repo_id must look like <user_or_org>/<repo_name>"
  exit 1
fi

echo "checking Hugging Face login"
WHOAMI_OUTPUT="$("$CLI_BIN" whoami)"
CURRENT_USER="$(printf '%s\n' "$WHOAMI_OUTPUT" | head -n 1 | awk '{print $1}')"

CREATE_ARGS=()
if [[ "$REPO_TYPE" != "model" ]]; then
  CREATE_ARGS+=(--type "$REPO_TYPE")
fi
if [[ "$OWNER" != "$CURRENT_USER" ]]; then
  CREATE_ARGS+=(--organization "$OWNER")
fi

if [[ "$PRIVATE_FLAG" == "1" ]]; then
  UPLOAD_ARGS=(--private)
else
  UPLOAD_ARGS=()
fi

echo "creating repo if needed: $REPO_ID ($REPO_TYPE)"
if ((${#CREATE_ARGS[@]} > 0)); then
  "$CLI_BIN" repo create "$NAME" "${CREATE_ARGS[@]}" -y || true
else
  "$CLI_BIN" repo create "$NAME" -y || true
fi

echo "uploading code folder"
if ((${#UPLOAD_ARGS[@]} > 0)); then
  exec "$CLI_BIN" upload "$REPO_ID" "$SCRIPT_DIR" . \
    --repo-type "$REPO_TYPE" \
    "${UPLOAD_ARGS[@]}" \
    --exclude "__pycache__/**" "*.pyc" "outputs/**" ".DS_Store" \
    --commit-message "Upload mujoco_lerobot_train"
else
  exec "$CLI_BIN" upload "$REPO_ID" "$SCRIPT_DIR" . \
    --repo-type "$REPO_TYPE" \
    --exclude "__pycache__/**" "*.pyc" "outputs/**" ".DS_Store" \
    --commit-message "Upload mujoco_lerobot_train"
fi
