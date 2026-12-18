#!/usr/bin/env bash
# 一键下载 BiRefNet_HR（默认 2048×2048）或 BiRefNet v1 官方权重
# 用法：
#   ./scripts/download_model.sh              # 从 HuggingFace 官方下载 BiRefNet_HR -> models/birefnet_hr
#   ./scripts/download_model.sh --mirror     # 使用国内镜像 https://hf-mirror.com 下载 BiRefNet_HR
#   ./scripts/download_model.sh --v1 --mirror # 下载旧版 BiRefNet (1024×1024) -> models/birefnet
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ID="ZhengPeng7/BiRefNet_HR"
TARGET_DIR="${ROOT_DIR}/models/birefnet_hr"
BASE_URL="https://huggingface.co"

for arg in "$@"; do
  case "$arg" in
    --mirror)
      export HF_ENDPOINT="https://hf-mirror.com"
      BASE_URL="https://hf-mirror.com"
      echo "[SegLabel] 使用 HuggingFace 国内镜像: ${HF_ENDPOINT}"
      ;;
    --v1)
      REPO_ID="ZhengPeng7/BiRefNet"
      TARGET_DIR="${ROOT_DIR}/models/birefnet"
      ;;
  esac
done

mkdir -p "${TARGET_DIR}"

if command -v huggingface-cli >/dev/null 2>&1; then
  echo "[SegLabel] 使用 huggingface-cli 下载 ${REPO_ID} -> ${TARGET_DIR}"
  huggingface-cli download "${REPO_ID}" --local-dir "${TARGET_DIR}"
elif python3 -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "[SegLabel] 使用 Python huggingface_hub 下载 ${REPO_ID} -> ${TARGET_DIR}"
  python3 - "${REPO_ID}" "${TARGET_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, target_dir = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo_id, local_dir=target_dir)
print(f"[SegLabel] 下载完成: {target_dir}")
PY
else
  echo "[SegLabel] 未检测到 huggingface_hub，使用 git + curl 离线拉取 ${REPO_ID} -> ${TARGET_DIR}"
  if [[ ! -d "${TARGET_DIR}/.git" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone "${BASE_URL}/${REPO_ID}" "${TARGET_DIR}" || true
  fi
  git -C "${TARGET_DIR}" -c filter.lfs.smudge= -c filter.lfs.clean= -c filter.lfs.process= -c filter.lfs.required=false checkout -f HEAD
  curl -fL --progress-bar "${BASE_URL}/${REPO_ID}/resolve/main/model.safetensors" -o "${TARGET_DIR}/model.safetensors"
fi

if [[ -f "${TARGET_DIR}/model.safetensors" ]] && [[ $(wc -c < "${TARGET_DIR}/model.safetensors") -gt 10000000 ]]; then
  echo "[SegLabel] 权重校验通过: ${TARGET_DIR}/model.safetensors"
else
  echo "[SegLabel] 警告：${TARGET_DIR}/model.safetensors 缺失或仅为 LFS 指针，请检查网络后重试。" >&2
  exit 1
fi
