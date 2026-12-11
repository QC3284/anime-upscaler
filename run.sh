#!/usr/bin/env bash
# 用文件夹内 venv 运行脚本，例如：./run.sh upscale.py in.jpg out.jpg 2200
DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV_DIR:-.venv}"
if [ ! -x "$DIR/$VENV/bin/python" ]; then
  echo "❌ 还没初始化。请先在本文件夹运行: bash setup.sh（或用 VENV_DIR 指定环境）"
  exit 1
fi
exec "$DIR/$VENV/bin/python" "$@"
