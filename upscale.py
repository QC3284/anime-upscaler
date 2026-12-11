#!/usr/bin/env python3
"""anime_6B 超分工具（主路径），内置传统重采样兜底。

用法: python upscale.py 输入图 输出图 [目标宽=0] [--mode auto|clean|model]
                                    [--denoise] [--no-denoise] [--compare]
      python upscale.py 输入目录 输出目录 [目标宽] [--overwrite]   # 批量

  目标宽 0  = 模型原生 4 倍
  --mode model  默认。anime_6B 4x 分块推理（本工具的主线：真正补细节）
  --mode clean  只用传统重采样 + 去噪 + 轻锐化（几秒，不会改形状，但也不补细节）
  --mode auto   让脚本自己判断：清晰且放大倍数低时走 clean，其余走 model
  --denoise     开启降噪（默认关闭；实测会明显改变模型对画面的解读）
  --compare     额外输出 <输出名>_对比.jpg（左：普通放大，右：实际结果）
  --overwrite   批量模式下重做已存在的文件（默认跳过，方便断点续跑）
  --recursive   批量时递归子目录，输出保持原有目录结构
  --min-side N  只处理短边 < N 的图，已经够大的跳过
  --report X.csv 批量结束后导出 CSV（含尺寸、耗时、改写分数）

自动优先: OpenVINO(Intel核显/CPU优化) > CUDA(NVIDIA) > DirectML(Win任意卡)
          > ROCM(AMD) > CoreML(Mac) > CPU
分块: 默认按可用内存自动选（384/256/192/128），块间羽化，看不出接缝。
环境变量: ANIME6B_MODEL 模型路径, ANIME6B_TILE 分块大小, ANIME6B_THREADS 线程数
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

try:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)   # 只报错，屏蔽 GPU 探测之类的告警
except ImportError:
    sys.exit("缺少 onnxruntime，请先运行 bash setup.sh")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from ui import (bar, c, dim, err, human_size, human_time, kv,  # noqa: E402
                ok as succ, rule, tag, warn)

MODEL = os.environ.get("ANIME6B_MODEL", os.path.join(HERE, "models", "realesrgan_anime6b.onnx"))

# 分块大小 -> 实测峰值内存(MB)。1080p 图、4 线程实测，向上取整。
TILE_MEM = [(384, 5000), (256, 3300), (192, 1700), (128, 1150)]


def pick_providers():
    avail = set(ort.get_available_providers())
    order = ["OpenVINOExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider",
             "ROCMExecutionProvider", "CoreMLExecutionProvider"]
    pref = [p for p in order if p in avail]
    pref.append("CPUExecutionProvider")
    return pref


def available_mem_mb():
    """返回可用物理内存(MB)，拿不到就返回 0。"""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return int(st.ullAvailPhys // (1024 * 1024))
        if sys.platform == "darwin":
            import subprocess
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                       capture_output=True, text=True).stdout.strip())
            return int(total * 0.5 // (1024 * 1024))
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 0


def auto_tile():
    avail = available_mem_mb()
    if avail <= 0:
        return 256, avail
    budget = max(900, avail - 2200)   # 给系统和其他程序留 2.2GB（8GB 机器会落到 256 档）
    for t, need in TILE_MEM:
        if need <= budget:
            return t, avail
    return 128, avail


def _ramp(n):
    """smoothstep 羽化权重，0->1。"""
    t = (np.arange(n, dtype=np.float32) + 0.5) / max(1, n)
    return t * t * (3 - 2 * t)


def save_image(img, path, quality=95):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg", ".webp"):
        img.save(path, quality=quality)
    else:
        img.save(path)


# ---------------- 模式判断 ----------------

def _save_with_alpha(res, out, alpha):
    """有透明通道就回填；GIF 输入存成 PNG（调色板会掉画质）。"""
    root, ext = os.path.splitext(out)
    if ext.lower() == ".gif":
        out = root + ".png"
    if alpha is not None:
        res = res.convert("RGBA")
        res.putalpha(alpha.resize(res.size, Image.LANCZOS))
        if os.path.splitext(out)[1].lower() not in (".png", ".webp"):
            out = root + ".png"
    save_image(res, out)
    return out


def _gray(arr):
    return arr.astype(np.float32).mean(2)


def noise_score(arr):
    """平坦区高频能量的中位数，近似颗粒/压缩噪点强度（灰度级）。"""
    g = _gray(arr)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
                 - g[1:-1, :-2] - g[1:-1, 2:])
    b = 32
    hs, ws = lap.shape[0] // b, lap.shape[1] // b
    if hs < 1 or ws < 1:
        return float(lap.mean())
    blk = lap[:hs * b, :ws * b].reshape(hs, b, ws, b).mean((1, 3))
    return float(np.median(blk))


def sharpness(arr):
    """边缘梯度的高分位值，越低说明画面越糊。"""
    g = _gray(arr)
    gx = np.abs(np.diff(g, axis=1))
    gy = np.abs(np.diff(g, axis=0))
    return float(max(np.percentile(gx, 99.5), np.percentile(gy, 99.5)))


def denoise_rgb(arr, strength=5):
    """fastNlMeans 去噪；没装 opencv 就原样返回。"""
    try:
        import cv2
    except ImportError:
        return arr
    bgr = np.ascontiguousarray(arr[:, :, ::-1])
    out = cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21)
    return out[:, :, ::-1]


def decide_mode(w, h, target_w, noise, sharp):
    """返回 (模式, 说明)。"""
    scale = (target_w / w) if target_w > 0 else 4.0
    if target_w <= 0:
        return "model", "未指定目标宽（原生 4 倍），用模型"
    if min(w, h) < 720:
        return "model", f"源图只有 {min(w, h)}px，细节不够，需要模型补"
    if noise >= 20:
        return "model", f"压缩噪点重（{noise:.0f}），模型能压住一部分；想去干净可加 --denoise"
    if sharp < 60:
        return "model", f"画面偏软（锐度 {sharp:.0f}），模型能补细节"
    if scale > 2.5:
        return "model", f"放大 {scale:.1f} 倍，超过 2.5 倍用模型更稳"
    return "clean", f"画面清晰（锐度 {sharp:.0f}）、只放大 {scale:.1f} 倍，传统重采样即可"


def clean_upscale(src, arr, target_w, do_denoise):
    """去噪 + LANCZOS + 轻锐化。不改变几何形状。"""
    if do_denoise:
        arr = denoise_rgb(arr, 5)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if target_w > 0 and target_w != im.width:
        im = im.resize((target_w, max(1, round(target_w * im.height / im.width))),
                       Image.LANCZOS)
    return im.filter(ImageFilter.UnsharpMask(radius=1.1, percent=80, threshold=2))


def write_compare(src, result, path):
    """左：同尺寸 LANCZOS；右：实际输出。取中心区域并排。"""
    try:
        base = src.resize(result.size, Image.LANCZOS)
        w, h = result.size
        cw, ch = int(w * 0.55), int(h * 0.35)
        box = ((w - cw) // 2, int(h * 0.28), (w + cw) // 2, int(h * 0.28) + ch)
        a, b = base.crop(box), result.crop(box)
        sc = min(1.0, 700 / cw)
        a = a.resize((int(cw * sc), int(ch * sc)), Image.LANCZOS)
        b = b.resize(a.size, Image.LANCZOS)
        canvas = Image.new("RGB", (a.width, a.height * 2 + 30), "white")
        canvas.paste(a, (0, 0))
        canvas.paste(b, (0, a.height + 30))
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
        except Exception:
            font = ImageFont.load_default()
        dr = ImageDraw.Draw(canvas)
        for text, y in (("LANCZOS", 10), ("RESULT", a.height + 40)):
            dr.rectangle((0, y - 4, 150, y + 30), fill=(0, 0, 0))
            dr.text((10, y), text, fill=(255, 80, 80), font=font)
        canvas.save(path, quality=92)
        print(f"对比图: {path}（上=Lanczos，下=本次结果）")
    except Exception as e:  # noqa: BLE001
        print(f"对比图生成失败: {e}")


CACHE_FILE = os.path.join(HERE, ".backend_cache.json")


def _bench_one(prov, threads, side=256):
    """用 256x256 假图实测某后端跑一块的耗时（秒）。失败抛异常。"""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(MODEL, so, providers=[prov])
    iname = sess.get_inputs()[0].name
    x = (np.random.rand(1, 3, side, side).astype(np.float32))
    sess.run(None, {iname: x})                    # 预热（含首次编译）
    best = float("inf")
    for _ in range(2):
        t = time.time()
        sess.run(None, {iname: x})
        best = min(best, time.time() - t)
    del sess
    return best


def _bench_isolated(prov, threads):
    """在子进程里跑基准：驱动有问题时崩溃/卡死也不会拖垮主流程。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + os.pathsep + env.get("PYTHONPATH", "")
    code = ("import sys; from upscale import _bench_one; "
            "print(_bench_one(sys.argv[1], int(sys.argv[2])))")
    r = subprocess.run([sys.executable, "-c", code, prov, str(threads)],
                       capture_output=True, text=True, timeout=180, env=env)
    if r.returncode != 0:
        msg = (r.stderr or "").strip().splitlines()
        raise RuntimeError(msg[-1] if msg else "子进程退出")
    return float(r.stdout.strip().splitlines()[-1])


def select_backend(provs, threads):
    """多个后端时实测选最快的，结果缓存到 .backend_cache.json。

    原则：GPU 必须比 CPU 快 15% 以上才切换，否则用 CPU——
    老核显/入门卡跑分块推理常常比 CPU 还慢，装了就选反而变慢。
    """
    override = os.environ.get("ANIME6B_PROVIDER")
    if override:
        if override not in provs:
            sys.exit(f"ANIME6B_PROVIDER={override} 不在可用后端里: {provs}")
        return [override] + [p for p in provs if p != override], f"手动指定 {override}"

    if len(provs) == 1:
        return provs, None

    key = f"{ort.__version__}|{'/'.join(provs)}|{os.path.getsize(MODEL)}|{threads}"
    try:
        with open(CACHE_FILE) as f:
            cache = json.load(f)
    except Exception:
        cache = {}
    if cache.get("key") == key and cache.get("best") in provs:
        best = cache["best"]
        return [best] + [p for p in provs if p != best], \
               f"上次实测：{cache.get('note') or cache.get('desc', '')}"

    print(f"{tag('后端')} 首次实测（结果会缓存）...", flush=True)
    times = {}
    for p in provs:
        try:
            times[p] = _bench_isolated(p, threads)
            print(f"       {p.replace('ExecutionProvider', ''):18s} "
                  f"{c(f'{times[p]:.3f}s/块', 'cyan')}", flush=True)
        except Exception:  # noqa: BLE001  失败原因通常很长，只在最终选择里体现
            times[p] = float("inf")
            print(f"       {p.replace('ExecutionProvider', ''):18s} {dim('不可用')}", flush=True)

    desc = " / ".join(f"{k.replace('ExecutionProvider','')} {v:.3f}s"
                      for k, v in times.items() if v != float("inf"))
    valid = {k: v for k, v in times.items() if v != float("inf")}
    if not valid:
        best = "CPUExecutionProvider"
        note = "所有后端都没跑通，退回 CPU"
    else:
        fastest = min(valid, key=valid.get)
        cpu_t = valid.get("CPUExecutionProvider")
        if fastest == "CPUExecutionProvider" or cpu_t is None:
            best = fastest
            note = f"{fastest.replace('ExecutionProvider', '')} 最快（{desc}）"
        else:
            gain = 1 - valid[fastest] / cpu_t
            if gain >= 0.15:
                best = fastest
                note = f"{fastest.replace('ExecutionProvider', '')} 快 {gain * 100:.0f}%，切换（{desc}）"
            else:
                best = "CPUExecutionProvider"
                note = (f"{fastest.replace('ExecutionProvider', '')} 只快 {gain * 100:.0f}%，"
                        f"未达 15% 阈值，保持 CPU（{desc}）")
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump({"key": key, "best": best, "desc": desc, "note": note}, f,
                      ensure_ascii=False)
    except Exception:
        pass
    return [best] + [p for p in provs if p != best], note


def _open_session(provs, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = None
    last_err = None
    for i in range(len(provs)):
        try:
            sess = ort.InferenceSession(MODEL, so, providers=provs[i:])
            if i:
                print(f"[ALLINONE] 后端切换为 {provs[i]}")
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"[ALLINONE] {provs[i]} 初始化失败，尝试下一个: {e}")
    if sess is None:
        sys.exit(f"推理后端全部失败: {last_err}")
    return sess, sess.get_inputs()[0].name


def _run_tiles(img, sess, iname, tile, pad=16, scale=4, progress=True):
    """分块推理 + 接缝羽化，返回 uint8 RGB 数组。img 为 float32 0~1。"""
    h, w = img.shape[:2]
    o = np.zeros((h * scale, w * scale, 3), np.uint8)
    nx, ny = (w + tile - 1) // tile, (h + tile - 1) // tile
    total = nx * ny
    t0 = time.time()
    n = 0
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0 = max(0, y - pad); x0 = max(0, x - pad)
            y1 = min(h, y + tile + pad); x1 = min(w, x + tile + pad)
            r = sess.run(None, {iname: img[y0:y1, x0:x1].transpose(2, 0, 1)[None]})[0][0].transpose(1, 2, 0)
            ry, rx = y0 * scale, x0 * scale
            y4, x4 = y * scale, x * scale
            y4e = y4 + min(tile, h - y) * scale
            x4e = x4 + min(tile, w - x) * scale

            core = np.clip(r[y4 - ry:y4e - ry, x4 - rx:x4e - rx], 0, 1)
            o[y4:y4e, x4:x4e] = (core * 255 + 0.5).astype(np.uint8)

            L = min(pad, x) * scale
            T = min(pad, y) * scale
            if L > 0:
                nb = np.clip(r[y4 - ry:y4e - ry, x4 - L - rx:x4 - rx], 0, 1)
                ob = o[y4:y4e, x4 - L:x4].astype(np.float32) / 255.0
                a = _ramp(L)[None, :, None]
                o[y4:y4e, x4 - L:x4] = (np.clip(ob * (1 - a) + nb * a, 0, 1) * 255 + 0.5).astype(np.uint8)
            if T > 0:
                nb = np.clip(r[y4 - T - ry:y4 - ry, x4 - L - rx:x4e - rx], 0, 1)
                ob = o[y4 - T:y4, x4 - L:x4e].astype(np.float32) / 255.0
                a = _ramp(T)[:, None, None]
                o[y4 - T:y4, x4 - L:x4e] = (np.clip(ob * (1 - a) + nb * a, 0, 1) * 255 + 0.5).astype(np.uint8)

            n += 1
            if progress and (n % max(1, total // 10) == 0 or n == total):
                el = time.time() - t0
                eta = el / n * (total - n)
                tail = "即将完成" if eta < 0.5 else f"剩余约 {human_time(eta)}"
                print("  " + bar(n, total, f"{human_time(el)} 已用  {tail}"), flush=True)
    return o


def upscale_model(inp, out, target_w=0, tile=0, pad=16, scale=4, pre_denoise=False,
                  print_done=True):
    if not os.path.isfile(MODEL):
        sys.exit(f"找不到模型: {MODEL}\n请先运行 bash setup.sh 下载（约18MB）。")

    auto = 0
    if tile <= 0:
        tile, auto = auto_tile()

    threads = int(os.environ.get("ANIME6B_THREADS", "0"))
    if threads <= 0:
        threads = max(1, min(4, os.cpu_count() or 1))
    provs, note = select_backend(pick_providers(), threads)
    short = provs[0].replace("ExecutionProvider", "")
    line = (f"{tag('后端')} {c(short, 'bold')}"
            + f" {dim('·')} 分块 {c(str(tile), 'cyan')}px"
            + f" {dim('·')} 线程 {c(str(threads), 'cyan')}")
    if auto:
        line += f" {dim(f'· 按可用内存 {auto}MB 自动选')}"
    print(line + (f"  {dim(note)}" if note else ""), flush=True)
    sess, iname = _open_session(provs, threads)

    src_arr = np.array(Image.open(inp).convert("RGB"))
    if pre_denoise:
        print("[模型] 前置降噪 ...", flush=True)
        src_arr = denoise_rgb(src_arr, 6)
    img = src_arr.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    print(f"{tag('输入')} {c(f'{w}x{h}', 'cyan')} {dim('->')} "
          f"{c(f'{w*scale}x{h*scale}', 'cyan')}", flush=True)

    t0 = time.time()
    o = _run_tiles(img, sess, iname, tile, pad, scale)
    n = ((w + tile - 1) // tile) * ((h + tile - 1) // tile)

    res = Image.fromarray(o)
    if target_w > 0 and target_w != res.width:
        res = res.resize((target_w, max(1, round(target_w * res.height / res.width))),
                         Image.LANCZOS)
    save_image(res, out)
    if print_done:
        el = time.time() - t0
        try:
            sz = human_size(os.path.getsize(out))
        except OSError:
            sz = ""
        print(f"{succ('完成')} {dim(f'{n} 块 / {human_time(el)}')} -> "
              f"{c(out, 'bold')} {c(f'{res.width}x{res.height}', 'cyan')}"
              + (f" {dim(sz)}" if sz else ""))


SCORE_COLORS = ((32, "green"), (28, "cyan"), (24, "yellow"), (0, "red"))


def print_score(score):
    """自检行：按改写程度着色，一眼看出该不该重做。"""
    ps, mad, level = score
    color = next(col for th, col in SCORE_COLORS if ps >= th)
    print(f"{tag('自检')} 改写程度 {c(f'{ps:.1f}dB', color, 'bold')} "
          f"{dim(f'{level}，平均差 {mad:.1f}')}", flush=True)


def rewrite_score(src_img, result):
    """和「纯缩放」比，量化这次放大了多少东西。返回 (PSNR, 平均差, 等级)。"""
    ref = src_img.resize(result.size, Image.LANCZOS)
    a = np.array(ref, np.float32)
    b = np.array(result, np.float32)
    mse = float(np.mean((a - b) ** 2))
    ps = 99.0 if mse < 1e-8 else 10 * np.log10(255.0 ** 2 / mse)
    mad = float(np.mean(np.abs(a - b)))
    if ps >= 32:
        level = "几乎只是缩放"
    elif ps >= 28:
        level = "轻度改写"
    elif ps >= 24:
        level = "明显改写"
    else:
        level = "重度改写"
    return ps, mad, level


IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")


def _scan_images(inp_dir, recursive=False):
    """返回 [(相对路径, 绝对路径)]，按路径排序。"""
    items = []
    if recursive:
        for root, dirs, fs in os.walk(inp_dir):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for f in sorted(fs):
                if f.lower().endswith(IMG_EXTS) and not f.startswith("."):
                    full = os.path.join(root, f)
                    items.append((os.path.relpath(full, inp_dir), full))
    else:
        for f in sorted(os.listdir(inp_dir)):
            if f.lower().endswith(IMG_EXTS) and not f.startswith("."):
                items.append((f, os.path.join(inp_dir, f)))
    return items


def _probe(path):
    """读尺寸与帧数，失败返回 None。"""
    try:
        with Image.open(path) as im:
            return im.size, getattr(im, "n_frames", 1)
    except Exception:
        return None


def batch(inp_dir, out_dir, target_w=0, tile=0, mode="model", denoise=None,
          compare=False, overwrite=False, no_check=False, recursive=False,
          min_side=0, report="", gif_mode=None):
    """整个目录放大一遍。已存在的输出默认跳过，单张失败不影响后面的。"""
    items = _scan_images(inp_dir, recursive)
    if not items:
        sys.exit(f"{inp_dir} 里没有找到图片（{'/'.join(IMG_EXTS)}）")

    # 预读尺寸：用于时间估算和 --min-side 过滤（只读文件头，很快）
    meta = {}
    for rel, full in items:
        info = _probe(full)
        if info:
            meta[rel] = info

    todo = items
    skipped_big = []
    if min_side > 0:
        todo = [it for it in items if meta.get(it[0]) and min(meta[it[0]][0]) < min_side]
        skipped_big = [it for it in items if it not in todo]
        print(f"[批量] {len(items)} 张中 {len(skipped_big)} 张短边 ≥{min_side}px，跳过", flush=True)
        if not todo:
            print("[批量] 没有需要处理的图片")
            return

    # 时间估算：模型固定 4 倍，算力按「4 倍后的像素」而不是原图算
    if mode in ("model", "auto") and target_w > 0:
        px_out = 0
        n_model = 0
        for rel, _ in todo:
            if rel not in meta:
                continue
            (w0, h0), nf = meta[rel]
            if mode == "auto":
                # 粗略按 auto 判据估计：短边 <720 才走模型
                if min(w0, h0) >= 720:
                    continue
            px_out += (w0 * 4) * (h0 * 4) * max(1, nf)
            n_model += 1
        est = px_out / 40000
        if est > 60:
            print(f"[批量] 约 {n_model} 张会走模型，中间结果合计 {px_out/1e6:.0f}MP，"
                  f"预计 {int(est//60)} 分 {est%60:.0f} 秒", flush=True)
            if est > 1200:
                print("       模型固定 4 倍：源图越大越慢。如果这批图本来就不小，"
                      "加 --mode clean 几分钟就能跑完", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    ok = skip = 0
    failed = []
    scores = []
    rows = []
    for rel, _ in skipped_big:
        w0, h0 = meta.get(rel, ((0, 0), 1))[0]
        rows.append([rel, f"{w0}x{h0}", "", "", "", "", "跳过", f"短边 ≥{min_side}px，未处理"])
    t_all = time.time()
    print(f"{tag('批量')} {c(str(len(todo)) + ' 张', 'bold')} {dim('->')} {out_dir}", flush=True)

    for i, (rel, src) in enumerate(todo, 1):
        stem, ext = os.path.splitext(rel)
        ext = ext.lower()
        dst = os.path.join(out_dir, stem + ext)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        outs = [dst]
        if ext == ".gif":
            fmt = os.environ.get("ANIME_GIF_FORMAT", "webp").lower()
            outs.append(os.path.join(out_dir, stem + (".gif" if fmt == "gif" else ".webp")))
        if not overwrite and any(os.path.exists(o) for o in outs):
            print(f"{dim(f'[{i}/{len(todo)}]')} {dim('跳过（已存在）')} {rel}", flush=True)
            skip += 1
            rows.append([rel, "", "", "", "", "", "跳过", "输出已存在"])
            continue
        print(f"{dim(f'[{i}/{len(todo)}]')} {c(rel, 'bold')}", flush=True)
        t = time.time()
        try:
            sc = upscale(src, dst, target_w, tile, mode=mode, denoise=denoise,
                         compare=compare, no_check=no_check, gif_mode=gif_mode)
            dt = time.time() - t
            if sc:
                scores.append((rel, sc[0], sc[2]))
            ok += 1
            print(f"          {dim('└ ' + human_time(dt))}", flush=True)
            w0, h0 = meta.get(rel, ((0, 0), 1))[0]
            # 目标宽不大于原图时走的是直接缩放，不是 clean/model
            used = "缩放" if (target_w > 0 and w0 and target_w <= w0 * 1.02) else mode
            row = [rel, f"{w0}x{h0}", "", used, f"{dt:.1f}",
                   f"{sc[0]:.1f}" if sc else "", "成功", sc[2] if sc else ""]
            # 记录实际输出尺寸
            real = outs[0] if os.path.exists(outs[0]) else (outs[1] if len(outs) > 1 else "")
            if real and os.path.exists(real):
                with Image.open(real) as im:
                    row[2] = f"{im.size[0]}x{im.size[1]}"
            rows.append(row)
        except SystemExit as e:
            failed.append((rel, str(e)))
            print(f"          {err('└ 失败：')}{e}", flush=True)
            rows.append([rel, "", "", mode, "", "", "失败", str(e)[:120]])
        except Exception as e:  # noqa: BLE001
            failed.append((rel, repr(e)))
            print(f"          {err('└ 失败：')}{e!r}", flush=True)
            rows.append([rel, "", "", mode, "", "", "失败", repr(e)[:120]])

    dur = time.time() - t_all
    print("")
    print(rule("完成"))
    stat = (f"{succ(str(ok) + ' 张')}"
            + (f"   {dim('跳过 ' + str(skip))}" if skip else "")
            + (f"   {err('失败 ' + str(len(failed)))}" if failed else ""))
    print(kv("结果", stat))
    print(kv("耗时", c(human_time(dur), "cyan")))
    print(kv("输出", out_dir))
    for n, e in failed:
        print(f"  {err('✗')} {n}: {e[:120]}")
    if scores:
        avg = sum(v for _, v, _ in scores) / len(scores)
        worst = min(scores, key=lambda x: x[1])
        print(kv("自检", f"平均 {c(f'{avg:.1f}dB', 'cyan')}   "
                         f"最差 {worst[0]} {c(f'{worst[1]:.1f}dB', 'yellow')}（{worst[2]}）"))
        heavy = [x for x in scores if x[1] < 24]
        if heavy:
            print("       " + warn("重度改写：")
                  + "，".join(f"{n} {p:.1f}dB" for n, p, _ in heavy))
            print(dim("       这些图建议用 --mode clean 或降低放大倍数重做"))

    if report:
        import csv
        os.makedirs(os.path.dirname(os.path.abspath(report)) or ".", exist_ok=True)
        with open(report, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.writer(f)
            wr.writerow(["文件", "原尺寸", "输出尺寸", "模式", "耗时(s)", "改写(dB)", "状态", "说明"])
            wr.writerows(rows)
        print(kv("报告", f"{report} {dim(f'{len(rows)} 行')}"))
    print(rule())


def upscale_gif(inp, out, target_w=0, tile=0, pad=16, scale=4, mode=None):
    """逐帧放大再拼回动画。默认输出 WebP（GIF 只有 256 色）。

    默认用 clean（LANCZOS）：动画逐帧跑模型极慢（每帧一次 4 倍推理），
    且每帧的噪声不同会让模型「猜」出不同细节，播起来闪烁。
    ANIME_GIF_MODE=model 可强制逐帧超分。
    """
    gif = Image.open(inp)
    n = gif.n_frames
    fmt = os.environ.get("ANIME_GIF_FORMAT", "webp").lower()
    if mode is None:
        mode = os.environ.get("ANIME_GIF_MODE", "clean").lower()
    use_model = (mode == "model")
    root, _ = os.path.splitext(out)
    out = root + (".gif" if fmt == "gif" else ".webp")


    if use_model:
        if tile <= 0:
            tile, _ = auto_tile()
        threads = int(os.environ.get("ANIME6B_THREADS", "0"))
        if threads <= 0:
            threads = max(1, min(4, os.cpu_count() or 1))
        provs, note = select_backend(pick_providers(), threads)
        print(f"[ALLINONE] 本次使用: {provs[0]}" + (f"  ← {note}" if note else ""), flush=True)
        sess, iname = _open_session(provs, threads)
        print(f"[动画] 逐帧超分模式：{n} 帧，约 {n*3}~{n*8} 秒", flush=True)
    else:
        sess = iname = None
        print(f"[动画] 逐帧重采样模式：{n} 帧（快，且帧间不闪烁；"
              f"逐帧超分设 ANIME_GIF_MODE=model）", flush=True)

    tmp = tempfile.mkdtemp(prefix="gif_")
    paths, durs = [], []
    t0 = time.time()
    for i in range(n):
        gif.seek(i)
        durs.append(max(20, int(gif.info.get("duration", 100))))
        fr = gif.convert("RGBA")
        a = fr.getchannel("A")
        has_a = a.getextrema()[0] < 250
        flat = Image.new("RGB", fr.size, (255, 255, 255))
        flat.paste(fr, (0, 0), a)
        if use_model:
            arr = np.array(flat).astype(np.float32) / 255.0
            o = _run_tiles(arr, sess, iname, tile, pad, scale, progress=False)
            res = Image.fromarray(o)
            if target_w > 0 and target_w != res.width:
                res = res.resize((target_w, max(1, round(target_w * res.height / res.width))),
                                 Image.LANCZOS)
        else:
            tw = target_w if target_w > 0 else flat.width * 2
            res = flat.resize((tw, max(1, round(tw * flat.height / flat.width))),
                              Image.LANCZOS)
            res = res.filter(ImageFilter.UnsharpMask(radius=1.0, percent=70, threshold=2))
        if has_a:
            res = res.convert("RGBA")
            res.putalpha(a.resize(res.size, Image.LANCZOS))
        fp = os.path.join(tmp, f"{i:04d}.png")
        res.save(fp)
        paths.append(fp)
        if (i + 1) % 5 == 0 or i == n - 1:
            el = time.time() - t0
            print(f"  {i+1}/{n} 帧  {el:.0f}s 已用  剩余约 {el/(i+1)*(n-i-1):.0f}s", flush=True)

    imgs = [Image.open(fp) for fp in paths]
    kw = dict(save_all=True, append_images=imgs[1:], loop=0)
    if fmt == "gif":
        imgs[0].save(out, **kw, duration=durs, disposal=2, optimize=False)
    else:
        imgs[0].save(out, **kw, duration=durs, quality=90, method=4)
    mb = os.path.getsize(out) / 1e6
    print(f"完成 {n} 帧 / {time.time()-t0:.0f}s -> {out} "
          f"{imgs[0].size[0]}x{imgs[0].size[1]} {mb:.1f}MB")
    for fp in paths:
        try:
            os.remove(fp)
        except OSError:
            pass


def upscale(inp, out, target_w=0, tile=0, mode="model", denoise=None, compare=False,
            no_check=False, gif_mode=None):
    """入口：先判断该不该用模型，再分派。"""
    raw = Image.open(inp)
    if getattr(raw, "n_frames", 1) > 1:
        nf = raw.n_frames
        tw = target_w
        if tw > 0 and tw > raw.width * 2:
            tw = raw.width * 2
            print(f"[动画] {nf} 帧，目标宽按 2 倍封顶 {raw.width} -> {tw}"
                  f"（{tw} 宽已经够用；要更大请单独指定）", flush=True)
        upscale_gif(inp, out, tw, tile, mode=gif_mode)
        return None
    alpha = None
    if raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
        raw = raw.convert("RGBA")
        a = raw.getchannel("A")
        if a.getextrema()[0] < 250:          # 真透明才处理
            alpha = a
            flat = Image.new("RGB", raw.size, (255, 255, 255))
            flat.paste(raw, (0, 0), a)
            src = flat
            print(warn("[提示] 带透明通道：按白底放大，结束后回填 alpha"), flush=True)
        else:
            src = raw.convert("RGB")
    else:
        src = raw.convert("RGB")
    arr = np.array(src)
    w = src.width
    noise, sharp = noise_score(arr), sharpness(arr)

    if target_w <= 0:
        px = (w * 4) * (src.height * 4)
        if px > 50_000_000:
            sys.exit(f"原图 {w}x{src.height}，4 倍要输出 {w*4}x{src.height*4}"
                     f"（{px/1e6:.0f}MP，约 {px*3/1e9:.1f}GB 缓冲），太大。"
                     f"请指定目标宽，例如 {w}")

    if target_w > 0 and target_w <= w * 1.02:
        res = src.resize((target_w, max(1, round(target_w * src.height / w))), Image.LANCZOS)
        out = _save_with_alpha(res, out, alpha)
        print(f"{tag('模式')} {c('缩放', 'bold')} 目标宽 {target_w} ≤ 原图 {w}，"
              f"不放大，直接重采样", flush=True)
        try:
            sz = human_size(os.path.getsize(out))
        except OSError:
            sz = ""
        print(f"{succ('完成')} -> {c(out, 'bold')} "
              f"{c(f'{res.width}x{res.height}', 'cyan')}" + (f" {dim(sz)}" if sz else ""))
        return None

    if mode == "auto":
        chosen, reason = decide_mode(w, src.height, target_w, noise, sharp)
    elif mode == "clean":
        chosen, reason = "clean", "传统重采样：不补细节，也不会改形状"
    else:
        chosen, reason = "model", "anime_6B 4x 超分"
    if denoise is None:
        denoise = False          # 默认不降噪：实测降噪会明显改变模型对画面的解读
    print(f"{tag('模式')} {c(chosen, 'bold')} "
          f"{dim(f'噪点 {noise:.1f} / 锐度 {sharp:.0f}')} — {reason}", flush=True)
    if chosen == "model" and target_w > 0 and mode == "model":
        ratio = target_w / w
        if ratio < 2.0 and min(w, src.height) > 800:
            mid = (w * 4) * (src.height * 4) / 1e6
            print(warn(f"[提示] 只放大 {ratio:.1f} 倍，却要按 4 倍算（中间 {mid:.0f}MP）。"
                       f"这张图本身不小，--mode clean 几秒就能到同样尺寸"), flush=True)
    if chosen == "model" and noise >= 20 and denoise is False:
        print(warn("[提示] 噪点偏高：加 --denoise 能压掉颗粒，但会改变模型的解读（细节可能被重画）"),
              flush=True)
    if chosen == "model" and target_w > 0:
        ratio = target_w / w
        if ratio >= 3 and min(w, src.height) < 600:
            print(warn(f"[提醒] 放大 {ratio:.1f} 倍且源图只有 {w}px：手指、文字、细线是模型猜的，"
                       f"可能变形；在意结构就用 --mode clean"), flush=True)

    t0 = time.time()
    if chosen == "clean":
        if target_w <= 0:
            target_w = w * 2
            print(f"[模式] 未给目标宽，clean 默认放大到 2 倍宽（{target_w}px）")
        res = clean_upscale(src, arr, target_w, denoise)
        out = _save_with_alpha(res, out, alpha)
        el = time.time() - t0
        try:
            sz = human_size(os.path.getsize(out))
        except OSError:
            sz = ""
        print(f"{succ('完成')} {dim(human_time(el))} -> {c(out, 'bold')} "
              f"{c(f'{res.width}x{res.height}', 'cyan')}" + (f" {dim(sz)}" if sz else ""))
        score = None if no_check else rewrite_score(src, res.convert("RGB"))
        if score:
            print_score(score)
    else:
        if alpha is not None:
            tin = tempfile.mktemp(suffix=".png")
            tout = tempfile.mktemp(suffix=".png")
            src.save(tin)
            upscale_model(tin, tout, target_w, tile, pre_denoise=denoise, print_done=False)
            res = Image.open(tout).convert("RGB")
            for f in (tin, tout):
                try:
                    os.remove(f)
                except OSError:
                    pass
            out = _save_with_alpha(res, out, alpha)
            try:
                sz = human_size(os.path.getsize(out))
            except OSError:
                sz = ""
            print(f"{succ('完成')} -> {c(out, 'bold')} "
                  f"{c(f'{res.width}x{res.height}', 'cyan')}" + (f" {dim(sz)}" if sz else ""))
        else:
            upscale_model(inp, out, target_w, tile, pre_denoise=denoise)
            res = Image.open(out).convert("RGB")
        score = None if no_check else rewrite_score(src, res)
        if score:
            print_score(score)

    if compare:
        root, _ = os.path.splitext(out)
        write_compare(src, res.convert("RGB"), f"{root}_对比.jpg")
    return score


if __name__ == "__main__":
    argv = sys.argv[1:]
    mode = "model"
    mode_explicit = False
    denoise = None
    compare = False
    overwrite = False
    no_check = False
    recursive = False
    min_side = 0
    report = ""
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--mode="):
            mode = a.split("=", 1)[1]
        elif a == "--mode" and i + 1 < len(argv):
            i += 1
            mode = argv[i]
            mode_explicit = True
        elif a == "--denoise":
            denoise = True
        elif a == "--no-denoise":
            denoise = False
        elif a == "--compare":
            compare = True
        elif a == "--overwrite":
            overwrite = True
        elif a == "--no-check":
            no_check = True
        elif a == "--recursive":
            recursive = True
        elif a.startswith("--min-side="):
            min_side = int(a.split("=", 1)[1])
        elif a == "--min-side" and i + 1 < len(argv):
            i += 1
            min_side = int(argv[i])
        elif a.startswith("--report="):
            report = a.split("=", 1)[1]
        elif a == "--report" and i + 1 < len(argv):
            i += 1
            report = argv[i]
        elif a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        else:
            pos.append(a)
        i += 1
    if len(pos) < 2:
        print(__doc__)
        sys.exit(1)
    if mode not in ("auto", "clean", "model"):
        sys.exit("--mode 只能是 auto / clean / model")
    # 动画默认 clean：逐帧模型极慢，且帧间细节不一致会闪烁
    gif_mode = os.environ.get("ANIME_GIF_MODE") or ("model" if mode_explicit and mode == "model" else "clean")
    target = int(pos[2]) if len(pos) > 2 else 0
    tile_sz = int(os.environ.get("ANIME6B_TILE", "0"))
    if os.path.isdir(pos[0]):
        batch(pos[0], pos[1], target, tile=tile_sz, mode=mode, denoise=denoise,
              compare=compare, overwrite=overwrite, no_check=no_check,
              recursive=recursive, min_side=min_side, report=report, gif_mode=gif_mode)
    else:
        upscale(pos[0], pos[1], target, tile=tile_sz, mode=mode,
                denoise=denoise, compare=compare, no_check=no_check, gif_mode=gif_mode)
