#!/usr/bin/env bash
# 自检：用一张临时生成的图跑一遍去水印 + 超分，确认本机环境能正常工作。
# 用法: bash selftest.sh
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
TMP="$DIR/.selftest"
rm -rf "$TMP"; mkdir -p "$TMP"
VENV="${VENV_DIR:-.venv}"
PY="$DIR/$VENV/bin/python"
[ -x "$PY" ] || { echo "❌ 还没初始化，先跑 bash setup.sh"; exit 1; }

echo "[1/4] 生成测试图 ..."
TMP_DIR="$TMP" "$PY" - <<'PY'
import os
import numpy as np
from PIL import Image, ImageDraw
W, H = 360, 480
y = np.linspace(0, 1, H)[:, None]
a = np.zeros((H, W, 3), np.float32)
a[..., 0] = 70 + 140 * y; a[..., 1] = 120 + 80 * y; a[..., 2] = 190 - 50 * y
im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
d = ImageDraw.Draw(im)
d.ellipse((120, 100, 240, 240), fill=(245, 220, 200))
d.polygon([(120, 240), (240, 240), (280, 440), (80, 440)], fill=(40, 60, 120))
d.rectangle((260, 460, 360, 480), fill=(255, 255, 255))  # 假水印
p = os.path.join(os.environ["TMP_DIR"], "src.png")
im.save(p)
print("   " + p)
PY

echo "[2/4] 去水印 ..."
"$DIR/run.sh" "$DIR/dewm.py" "$TMP/src.png" "$TMP/1.png" | sed 's/^/   /'

echo "[3/4] 放大（目标宽 720）..."
"$DIR/run.sh" "$DIR/upscale.py" "$TMP/1.png" "$TMP/2.jpg" 720 | sed 's/^/   /'

echo "[4/4] 检查输出 ..."
MISS=0
for f in 1.png 2.jpg; do
  if [ -s "$TMP/$f" ]; then
    SZ=$(du -h "$TMP/$f" | cut -f1)
    echo "   ✅ $f  $SZ"
  else
    echo "   ❌ $f 缺失"
    MISS=1
  fi
done
rm -rf "$TMP"
if [ "$MISS" = "0" ]; then
  echo ""
  echo "✅ 自检通过，去水印和超分都能在本机运行。"
else
  echo ""
  echo "❌ 自检未通过，把上面的报错发我。"
  exit 1
fi
