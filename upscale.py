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

    print("[ALLINONE] 检测到多个后端，首次实测选最快（结果会缓存）...", flush=True)
    times = {}
    for p in provs:
        try:
            times[p] = _bench_isolated(p, threads)
            print(f"           {p}: {times[p]:.3f}s/块", flush=True)
        except Exception as e:  # noqa: BLE001
            times[p] = float("inf")
            print(f"           {p}: 不可用（{e}）", flush=True)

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
                print(f"  {n}/{total} 块  {el:.0f}s 已用  剩余约 {el / n * (total - n):.0f}s", flush=True)
    return o


def upscale_model(inp, out, target_w=0, tile=0, pad=16, scale=4, pre_denoise=False,
                  print_done=True):
    if not os.path.isfile(MODEL):
        sys.exit(f"找不到模型: {MODEL}\n请先运行 bash setup.sh 下载（约18MB）。")

    auto = 0
    if tile <= 0:
        tile, auto = auto_tile()

    print("[ALLINONE] 可用后端:", sorted(ort.get_available_providers()))
    if auto:
        print(f"[ALLINONE] 可用内存 {auto}MB -> 分块 {tile}px（可用 ANIME6B_TILE 强制指定）",
              flush=True)
    else:
        print(f"[ALLINONE] 分块 {tile}px", flush=True)

    threads = int(os.environ.get("ANIME6B_THREADS", "0"))
    if threads <= 0:
        threads = max(1, min(4, os.cpu_count() or 1))
    provs, note = select_backend(pick_providers(), threads)
    print(f"[ALLINONE] 本次使用: {provs[0]}" + (f"  ← {note}" if note else ""))
    print(f"[ALLINONE] 线程 {threads}", flush=True)
    sess, iname = _open_session(provs, threads)

    src_arr = np.array(Image.open(inp).convert("RGB"))
    if pre_denoise:
        print("[模型] 前置降噪 ...", flush=True)
        src_arr = denoise_rgb(src_arr, 6)
    img = src_arr.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    print(f"输入 {w}x{h} -> {w*scale}x{h*scale}")

    t0 = time.time()
    o = _run_tiles(img, sess, iname, tile, pad, scale)
    n = ((w + tile - 1) // tile) * ((h + tile - 1) // tile)

    res = Image.fromarray(o)
    if target_w > 0 and target_w != res.width:
        res = res.resize((target_w, max(1, round(target_w * res.height / res.width))),
                         Image.LANCZOS)
    save_image(res, out)
    if print_done:
        print(f"完成 {n} 块 / {time.time() - t0:.1f}s -> {out} {res.width}x{res.height}")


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


def batch(inp_dir, out_dir, target_w=0, tile=0, mode="model", denoise=None,
          compare=False, overwrite=False, no_check=False):
    """整个目录放大一遍。已存在的输出默认跳过，单张失败不影响后面的。"""
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(inp_dir)
                   if f.lower().endswith(IMG_EXTS) and not f.startswith("."))
    if not files:
        sys.exit(f"{inp_dir} 里没有找到图片（{'/'.join(IMG_EXTS)}）")

    ok = skip = 0
    failed = []
    scores = []
    t_all = time.time()
    print(f"[批量] {len(files)} 张 -> {out_dir}", flush=True)
    for i, name in enumerate(files, 1):
        src = os.path.join(inp_dir, name)
        stem, ext = os.path.splitext(name)
        ext = ext.lower()
        dst = os.path.join(out_dir, stem + ext)
        outs = [dst]
        if ext == ".gif":
            fmt = os.environ.get("ANIME_GIF_FORMAT", "webp").lower()
            outs.append(os.path.join(out_dir, stem + (".gif" if fmt == "gif" else ".webp")))
        if not overwrite and any(os.path.exists(o) for o in outs):
            print(f"[{i}/{len(files)}] 跳过（已存在）{name}", flush=True)
            skip += 1
            continue
        print(f"[{i}/{len(files)}] {name}", flush=True)
        t = time.time()
        try:
            sc = upscale(src, dst, target_w, tile, mode=mode, denoise=denoise,
                         compare=compare, no_check=no_check)
            if sc:
                scores.append((name, sc[0], sc[2]))
            ok += 1
            print(f"          └ {time.time() - t:.1f}s", flush=True)
        except SystemExit as e:
            failed.append((name, str(e)))
            print(f"          └ 失败：{e}", flush=True)
        except Exception as e:  # noqa: BLE001
            failed.append((name, repr(e)))
            print(f"          └ 失败：{e!r}", flush=True)

    dur = time.time() - t_all
    print("")
    print(f"[批量] 完成 {ok} 张，跳过 {skip} 张，失败 {len(failed)} 张，"
          f"总用时 {int(dur // 60)} 分 {dur % 60:.0f} 秒")
    for n, e in failed:
        print(f"   ✗ {n}: {e[:120]}")
    if scores:
        avg = sum(v for _, v, _ in scores) / len(scores)
        worst = min(scores, key=lambda x: x[1])
        print(f"[自检] 平均改写 {avg:.1f}dB；改写最多：{worst[0]}（{worst[1]:.1f}dB，{worst[2]}）")
        heavy = [x for x in scores if x[1] < 24]
        if heavy:
            print("   重度改写：" + "，".join(f"{n} {p:.1f}dB" for n, p, _ in heavy))
            print("   这些图建议用 --mode clean 或降低放大倍数重做。")


def upscale_gif(inp, out, target_w=0, tile=0, pad=16, scale=4):
    """逐帧超分再拼回动画。默认输出 WebP（GIF 只有 256 色）。"""
    gif = Image.open(inp)
    n = gif.n_frames
    fmt = os.environ.get("ANIME_GIF_FORMAT", "webp").lower()
    root, _ = os.path.splitext(out)
    out = root + (".gif" if fmt == "gif" else ".webp")
    print(f"[动画] {n} 帧，逐帧推理 -> {fmt.upper()}（ANIME_GIF_FORMAT=gif 可改回 GIF）",
          flush=True)

    if tile <= 0:
        tile, _ = auto_tile()
    threads = int(os.environ.get("ANIME6B_THREADS", "0"))
    if threads <= 0:
        threads = max(1, min(4, os.cpu_count() or 1))
    provs, note = select_backend(pick_providers(), threads)
    print(f"[ALLINONE] 本次使用: {provs[0]}" + (f"  ← {note}" if note else ""), flush=True)
    sess, iname = _open_session(provs, threads)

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
        arr = np.array(flat).astype(np.float32) / 255.0
        o = _run_tiles(arr, sess, iname, tile, pad, scale, progress=False)
        res = Image.fromarray(o)
        if target_w > 0 and target_w != res.width:
            res = res.resize((target_w, max(1, round(target_w * res.height / res.width))),
                             Image.LANCZOS)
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
            no_check=False):
    """入口：先判断该不该用模型，再分派。"""
    raw = Image.open(inp)
    if getattr(raw, "n_frames", 1) > 1:
        upscale_gif(inp, out, target_w, tile)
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
            print("[提示] 带透明通道：按白底放大，结束后回填 alpha", flush=True)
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
        print(f"[模式] 目标宽 {target_w} ≤ 原图 {w}，直接缩放，不放大", flush=True)
        print(f"完成 -> {out} {res.width}x{res.height}")
        return None

    if mode == "auto":
        chosen, reason = decide_mode(w, src.height, target_w, noise, sharp)
    elif mode == "clean":
        chosen, reason = "clean", "传统重采样：不补细节，也不会改形状"
    else:
        chosen, reason = "model", "anime_6B 4x 超分"
    if denoise is None:
        denoise = False          # 默认不降噪：实测降噪会明显改变模型对画面的解读
    print(f"[模式] {chosen}（噪点 {noise:.1f} / 锐度 {sharp:.0f}）— {reason}", flush=True)
    if chosen == "model" and noise >= 20 and denoise is False:
        print("[提示] 噪点偏高：加 --denoise 能压掉颗粒，但会改变模型的解读（细节可能被重画）",
              flush=True)
    if chosen == "model" and target_w > 0:
        ratio = target_w / w
        if ratio >= 3 and min(w, src.height) < 600:
            print(f"[提醒] 放大 {ratio:.1f} 倍且源图只有 {w}px：手指、文字、细线是模型猜的，"
                  f"可能变形；在意结构就用 --mode clean", flush=True)

    t0 = time.time()
    if chosen == "clean":
        if target_w <= 0:
            target_w = w * 2
            print(f"[模式] 未给目标宽，clean 默认放大到 2 倍宽（{target_w}px）")
        res = clean_upscale(src, arr, target_w, denoise)
        out = _save_with_alpha(res, out, alpha)
        print(f"完成 / {time.time() - t0:.1f}s -> {out} {res.width}x{res.height}")
        score = None if no_check else rewrite_score(src, res.convert("RGB"))
        if score:
            print(f"[自检] 改写程度 {score[0]:.1f}dB（{score[2]}，平均差 {score[1]:.1f}）", flush=True)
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
            print(f"完成 -> {out} {res.width}x{res.height}")
        else:
            upscale_model(inp, out, target_w, tile, pre_denoise=denoise)
            res = Image.open(out).convert("RGB")
        score = None if no_check else rewrite_score(src, res)
        if score:
            print(f"[自检] 改写程度 {score[0]:.1f}dB（{score[2]}，平均差 {score[1]:.1f}）", flush=True)

    if compare:
        root, _ = os.path.splitext(out)
        write_compare(src, res.convert("RGB"), f"{root}_对比.jpg")
    return score


if __name__ == "__main__":
    argv = sys.argv[1:]
    mode = "model"
    denoise = None
    compare = False
    overwrite = False
    no_check = False
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--mode="):
            mode = a.split("=", 1)[1]
        elif a == "--mode" and i + 1 < len(argv):
            i += 1
            mode = argv[i]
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
    target = int(pos[2]) if len(pos) > 2 else 0
    tile_sz = int(os.environ.get("ANIME6B_TILE", "0"))
    if os.path.isdir(pos[0]):
        batch(pos[0], pos[1], target, tile=tile_sz, mode=mode, denoise=denoise,
              compare=compare, overwrite=overwrite, no_check=no_check)
    else:
        upscale(pos[0], pos[1], target, tile=tile_sz, mode=mode,
                denoise=denoise, compare=compare, no_check=no_check)
