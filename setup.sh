#!/usr/bin/env bash
# ALLINONE 初始化：文件夹内建 venv + 装依赖 + 下模型（不污染系统）
# 可选加速后端（按需手动装，脚本会自动识别）：
#   Intel 核显/CPU : .venv/bin/pip install onnxruntime-openvino -i https://pypi.tuna.tsinghua.edu.cn/simple
#   NVIDIA GPU     : .venv/bin/pip install onnxruntime-gpu      -i https://pypi.tuna.tsinghua.edu.cn/simple
#   Windows 任意卡 : .venv/bin/pip install onnxruntime-directml -i https://pypi.tuna.tsinghua.edu.cn/simple
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"

# 颜色：只在终端里启用，重定向到文件时不输出转义符
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  CT=$'\033[36;1m'; CG=$'\033[32;1m'; CY=$'\033[33;1m'
  CR=$'\033[31;1m'; CD=$'\033[90m'; CN=$'\033[0m'
else
  CT=; CG=; CY=; CR=; CD=; CN=
fi
step() { echo "${CT}$1${CN} $2"; }
VENV="${VENV_DIR:-.venv}"          # 多个 Python 版本可并存：VENV_DIR=.venv313
cd "$DIR"

step "[0/3]" "检查系统环境 ..."
PYBIN="${PYTHON:-python3}"
command -v "$PYBIN" >/dev/null 2>&1 || { echo "${CR}❌ 没找到 $PYBIN，请先安装 Python 3.10+${CN}"; exit 1; }
echo "   解释器: $($PYBIN -V 2>&1)"

step "[1/3]" "创建本地虚拟环境 $VENV ..."
if [ -d "$VENV" ] && [ ! -x "$VENV/bin/python" ]; then
  echo "   $VENV 的 Python 已失效（滚动发行版升级 Python 后常见），自动重建 ..."
  rm -rf "$VENV"
fi
if [ ! -d "$VENV" ]; then
  "$PYBIN" -m venv "$VENV" || { echo "${CR}❌ 创建 venv 失败：Debian/Ubuntu 需先 apt install python3-venv${CN}"; exit 1; }
fi

step "[2/3]" "安装基础依赖到 $VENV ..."
"$VENV/bin/pip" install -q --upgrade pip
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"
if ! "$VENV/bin/pip" install -q onnxruntime opencv-python-headless numpy pillow $MIRROR 2>/dev/null; then
  echo "${CY}   清华源失败，改用官方源重试 ...${CN}"
  "$VENV/bin/pip" install -q onnxruntime opencv-python-headless numpy pillow
fi

step "[3/3]" "下载 anime_6B 模型 (约18MB) ..."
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
    echo "${CR}❌ 模型下载不完整（$SIZE 字节），请检查网络后重跑 bash setup.sh${CN}"
    exit 1
  fi
  mv "$M.tmp" "$M"
fi

echo ""
step "[硬件]" "探测显卡与运行时 ..."
"$VENV/bin/python" "$DIR/gpu_probe.py" 2>/dev/null | sed 's/^/   /'

# bash setup.sh accel -> 按探测结果自动装加速包
if [ "${1:-}" = "accel" ]; then
  PYV=$("$VENV/bin/python" -c "import sys; print('%d.%d' % sys.version_info[:2])")
  PLAT=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_platform())")
  PKG=$("$VENV/bin/python" "$DIR/gpu_probe.py" --recommend 2>/dev/null)
  echo ""
  echo "${CT}[accel]${CN} Python $PYV / $PLAT"
  if [ -z "$PKG" ] || [ "$PKG" = "none" ]; then
    echo "[accel] 没有更合适的加速包，保持 CPU（这台机器上 CPU 已经是最快的）。"
    exit 0
  fi

  # onnxruntime-openvino 的 wheel 只覆盖部分 Python 版本，且各版本覆盖范围不同：
  #   1.24+  : cp311/312/313（没有 cp310）
  #   1.23.0 : cp310/311/312/313
  if [ "$PKG" = "onnxruntime-openvino" ]; then
    case "$PYV" in
      3.10) PKG="onnxruntime-openvino==1.23.0" ;;
      3.11|3.12|3.13) PKG="onnxruntime-openvino" ;;
      *)
        echo "[accel] Python $PYV 没有 onnxruntime-openvino 的 wheel（官方目前只到 3.13）。"
        echo "        保持 CPU 版不变，工具可正常使用。"
        echo "        想用加速：装一个 3.13 的解释器后重建 venv，例如"
        echo "          VENV_DIR=.venv313 PYTHON=python3.13 bash setup.sh accel"
        exit 0 ;;
    esac
  fi

  # 预检：先确认能拿到 wheel，再动现有环境（否则卸载后装不上会很尴尬）
  TMPD=$(mktemp -d)
  PRE_OK=0
  if "$VENV/bin/pip" download -q --no-deps -d "$TMPD" "$PKG" $MIRROR 2>/dev/null; then
    PRE_OK=1
  elif "$VENV/bin/pip" download -q --no-deps -d "$TMPD" "$PKG" 2>/dev/null; then
    PRE_OK=1
  fi
  rm -rf "$TMPD"
  if [ "$PRE_OK" != "1" ]; then
    echo "${CR}❌ 预检失败：当前环境拿不到 $PKG 的 wheel（Python $PYV / $PLAT）。${CN}"
    echo "${CD}   现有 CPU 版未改动，工具可正常使用。${CN}"
    exit 0
  fi

  OLD_VER=$("$VENV/bin/pip" show onnxruntime 2>/dev/null | awk '/^Version:/{print $2}')
  echo "${CT}[accel]${CN} 安装 $PKG ..."
  "$VENV/bin/pip" uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml onnxruntime-openvino >/dev/null 2>&1 || true
  if ! "$VENV/bin/pip" install -q "$PKG" $MIRROR 2>/dev/null; then
    echo "${CY}   镜像失败，改用官方源 ...${CN}"
    if ! "$VENV/bin/pip" install -q "$PKG"; then
      echo "${CR}❌ 安装失败，回滚到 CPU 版 ...${CN}"
      if [ -n "$OLD_VER" ]; then
        "$VENV/bin/pip" install -q "onnxruntime==$OLD_VER" 2>/dev/null || "$VENV/bin/pip" install -q onnxruntime
      else
        "$VENV/bin/pip" install -q onnxruntime
      fi
      echo "${CG}   已恢复 CPU 版，工具可正常使用。${CN}"
      exit 1
    fi
  fi
  rm -f "$DIR/.backend_cache.json"   # 后端变了，让下次重新实测
  "$VENV/bin/python" -c "import onnxruntime as o; print('   已装后端:', ', '.join(o.get_available_providers()))"
  echo "${CD}   下次跑 upscale.py 会自动实测后端并选最快的（结果缓存在 .backend_cache.json）。${CN}"
  exit 0
fi

echo ""
echo "${CG}✅ 完成！所有东西都在本文件夹内。${CN}"
echo "   自检: bash selftest.sh"
echo "   试跑: ./run.sh upscale.py 图片.jpg 输出.jpg 2200"
echo "   批量: ./run.sh upscale.py 图片目录 输出目录 2200"
echo "   想让工具自己装加速包: bash setup.sh accel"
