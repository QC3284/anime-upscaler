#!/usr/bin/env bash
# ALLINONE 初始化：文件夹内建 venv + 装依赖 + 下模型（不污染系统）
# 可选加速后端（按需手动装，脚本会自动识别）：
#   Intel 核显/CPU : .venv/bin/pip install onnxruntime-openvino -i https://pypi.tuna.tsinghua.edu.cn/simple
#   NVIDIA GPU     : .venv/bin/pip install onnxruntime-gpu      -i https://pypi.tuna.tsinghua.edu.cn/simple
#   Windows 任意卡 : .venv/bin/pip install onnxruntime-directml -i https://pypi.tuna.tsinghua.edu.cn/simple
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "[0/3] 检查系统环境 ..."
command -v python3 >/dev/null 2>&1 || { echo "❌ 没找到 python3，请先安装 Python 3.9+"; exit 1; }

echo "[1/3] 创建本地虚拟环境 .venv ..."
if [ ! -d .venv ]; then
  python3 -m venv .venv || { echo "❌ 创建 venv 失败：Debian/Ubuntu 需先 apt install python3-venv"; exit 1; }
fi

echo "[2/3] 安装基础依赖到 .venv ..."
.venv/bin/pip install -q --upgrade pip
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"
if ! .venv/bin/pip install -q onnxruntime opencv-python-headless numpy pillow $MIRROR; then
  echo "   清华源失败，改用官方源重试 ..."
  .venv/bin/pip install -q onnxruntime opencv-python-headless numpy pillow
fi

echo "[3/3] 下载 anime_6B 模型 (约18MB) ..."
M="$DIR/models/realesrgan_anime6b.onnx"
mkdir -p "$DIR/models"
if [ ! -s "$M" ]; then
  URL="https://hf-mirror.com/RekluzLabs/realesrgan_anime6b.onnx/resolve/main/realesrgan_anime6b.onnx"
  rm -f "$M.tmp"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --connect-timeout 20 -o "$M.tmp" "$URL"
  else
    wget -O "$M.tmp" "$URL"
  fi
  SIZE=$(wc -c < "$M.tmp" | tr -d ' ')
  if [ "$SIZE" -lt 10000000 ]; then
    rm -f "$M.tmp"
    echo "❌ 模型下载不完整（$SIZE 字节），请检查网络后重跑 bash setup.sh"
    exit 1
  fi
  mv "$M.tmp" "$M"
fi

echo ""
echo "[硬件] 探测显卡与运行时 ..."
.venv/bin/python "$DIR/gpu_probe.py" 2>/dev/null | sed 's/^/   /'

# bash setup.sh accel -> 按探测结果自动装加速包
if [ "${1:-}" = "accel" ]; then
  PKG=$(.venv/bin/python "$DIR/gpu_probe.py" --recommend 2>/dev/null)
  echo ""
  if [ -z "$PKG" ] || [ "$PKG" = "none" ]; then
    echo "[accel] 没有更合适的加速包，保持 CPU（这台机器上 CPU 已经是最快的）。"
    exit 0
  fi
  echo "[accel] 安装 $PKG ..."
  .venv/bin/pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml onnxruntime-openvino >/dev/null 2>&1 || true
  if ! .venv/bin/pip install -q "$PKG" $MIRROR; then
    echo "   镜像失败，改用官方源 ..."
    if ! .venv/bin/pip install -q "$PKG"; then
      echo "❌ 安装失败，回滚到 CPU 版 ..."
      .venv/bin/pip install -q onnxruntime
      echo "   已恢复 CPU 版，工具可正常使用。"
      exit 1
    fi
  fi
  rm -f "$DIR/.backend_cache.json"   # 后端变了，让下次重新实测
  .venv/bin/python -c "import onnxruntime as o; print('   已装后端:', ', '.join(o.get_available_providers()))"
  echo "   下次跑 upscale.py 会自动实测后端并选最快的（结果缓存在 .backend_cache.json）。"
  exit 0
fi

echo ""
echo "✅ 完成！所有东西都在本文件夹内。"
echo "   自检: bash selftest.sh"
echo "   试跑: ./run.sh upscale.py 图片.jpg 输出.jpg 2200"
echo "   批量: ./run.sh upscale.py 图片目录 输出目录 2200"
echo "   想让工具自己装加速包: bash setup.sh accel"
