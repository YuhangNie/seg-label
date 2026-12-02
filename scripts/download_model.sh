#!/usr/bin/env bash
# 一键下载 BiRefNet 官方权重至 models/birefnet/
# 用法：
#   ./scripts/download_model.sh              # 从 HuggingFace 官方下载
#   ./scripts/download_model.sh --mirror     # 使用国内镜像 https://hf-mirror.com 下载
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${ROOT_DIR}/models/birefnet"
REPO_ID="ZhengPeng7/BiRefNet"

if [[ "${1:-}" == "--mirror" ]]; then
  export HF_ENDPOINT="https://hf-mirror.com"
  echo "[SegLabel] 使用 HuggingFace 国内镜像: ${HF_ENDPOINT}"
fi

mkdir -p "${TARGET_DIR}"

if command -v huggingface-cli >/dev/null 2>&1; then
  echo "[SegLabel] 使用 huggingface-cli 下载 ${REPO_ID} -> ${TARGET_DIR}"
  huggingface-cli download "${REPO_ID}" --local-dir "${TARGET_DIR}"
else
  echo "[SegLabel] 使用 Python huggingface_hub 下载 ${REPO_ID} -> ${TARGET_DIR}"
  python3 - "${REPO_ID}" "${TARGET_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, target_dir = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo_id, local_dir=target_dir)
print(f"[SegLabel] 下载完成: {target_dir}")
PY
fi

if [[ -f "${TARGET_DIR}/model.safetensors" ]]; then
  echo "[SegLabel] 权重校验通过: ${TARGET_DIR}/model.safetensors"
else
  echo "[SegLabel] 警告：未找到 ${TARGET_DIR}/model.safetensors，请检查下载日志。" >&2
  exit 1
fi
