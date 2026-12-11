#!/usr/bin/env python3
"""去水印（OpenCV inpaint）。默认修右下角水印区。

用法: python dewm.py 输入图 输出图 [x0,y0,x1,y1]
  不传区域 = 默认右下角（宽 70%~100%，高 95%~100%）
  区域按原图像素坐标；可先跑一次看打印的默认区域再微调

说明: 走 imdecode/imencode，Windows 中文路径也不会读失败。
"""
import os
import sys

import cv2
import numpy as np


def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"读不到图片（路径或格式有问题）: {path}")
    return img


def imwrite_unicode(path, img, quality=97):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    else:
        ext = ".png"
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        sys.exit(f"写图失败: {path}")
    buf.tofile(path)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    print("[合规提示] 若水印是 AI 生成标识（如「豆包 AI 生成」），按《人工智能生成合成"
          "内容标识办法》不得删除、篡改、隐匿；去除仅限个人自用，对外发布请保留"
          "或替换为清晰可辨的标识。", flush=True)
    src, dst = sys.argv[1], sys.argv[2]
    img = imread_unicode(src)
    H, W = img.shape[:2]
    if len(sys.argv) > 3:
        try:
            x0, y0, x1, y1 = [int(v) for v in sys.argv[3].split(",")]
        except ValueError:
            sys.exit("区域格式应为 x0,y0,x1,y1（整数，逗号分隔）")
    else:  # 默认右下角
        x0, y0, x1, y1 = int(W * 0.70), int(H * 0.95), W, H
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        sys.exit(f"区域无效: ({x0},{y0},{x1},{y1})，图片尺寸 {W}x{H}")

    mask = np.zeros((H, W), np.uint8)
    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    out = cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)
    imwrite_unicode(dst, out, 97)
    print(f"完成 区域=({x0},{y0},{x1},{y1}) 图片={W}x{H} -> {dst}")


if __name__ == "__main__":
    main()
