#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash scripts/prepare_shared_modelscope_cache.sh <container_name> [target_dir]" >&2
  exit 2
fi

CONTAINER_NAME="$1"
TARGET_DIR="${2:-$HOME/.cache/modelscope}"

mkdir -p "$TARGET_DIR"

echo "Copying ModelScope cache from container: $CONTAINER_NAME"
echo "Target: $TARGET_DIR"
docker cp "$CONTAINER_NAME:/root/.cache/modelscope/." "$TARGET_DIR/"

echo "Done. Cache size:"
du -sh "$TARGET_DIR"
echo
echo "Use this cache mount in Docker runs:"
echo "  -v $TARGET_DIR:/root/.cache/modelscope"
