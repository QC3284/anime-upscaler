#!/usr/bin/env python3
"""终端输出小工具：颜色、进度条、分隔线。

设计前提：
- 输出被重定向到文件、或设了 NO_COLOR 时，自动退回纯文本（不出现转义序列）
- Windows 上尝试开启 VT 模式；失败也不报错，只是没颜色
- 非 UTF-8 终端用 ASCII 进度条（# 和 -），避免方块字变问号
"""
import os
import sys

__all__ = ["COLOR", "UNICODE", "c", "tag", "ok", "warn", "err", "dim",
           "rule", "bar", "human_time", "human_size", "kv"]


def _enable_windows_vt():
    if os.name != "nt":
        return True
    try:
        import ctypes

        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        return bool(k.SetConsoleMode(h, mode.value | 0x0004))
    except Exception:
        return False


COLOR = (not os.environ.get("NO_COLOR")) and sys.stdout.isatty() and _enable_windows_vt()
_ENC = (getattr(sys.stdout, "encoding", "") or "").lower()
UNICODE = COLOR and ("utf" in _ENC)

_CODES = {
    "reset": "0", "bold": "1", "dim": "2",
    "red": "31", "green": "32", "yellow": "33", "blue": "34",
    "magenta": "35", "cyan": "36", "gray": "90",
}


def c(text, *styles):
    """上色。c("完成", "green", "bold")"""
    text = str(text)
    if not COLOR or not styles:
        return text
    codes = [_CODES[s] for s in styles if s in _CODES]
    if not codes:
        return text
    return "\033[" + ";".join(codes) + "m" + text + "\033[0m"


def tag(name, color="cyan"):
    return c(f"[{name}]", color, "bold")


def ok(text):
    return c(text, "green", "bold")


def warn(text):
    return c(text, "yellow", "bold")


def err(text):
    return c(text, "red", "bold")


def dim(text):
    return c(text, "gray")


def _disp_w(text):
    """粗略显示宽度：中日韩字符按 2 列算。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def rule(title="", width=54):
    ch = "─" if UNICODE else "-"
    if not title:
        return dim(ch * width)
    head = f"{ch * 2} {title} "
    tail = ch * max(2, width - _disp_w(head))
    return dim(head + tail)


def bar(done, total, extra="", width=18):
    if total <= 0:
        return ""
    ratio = min(1.0, done / float(total))
    filled = int(round(ratio * width))
    if UNICODE:
        body = c("█" * filled, "cyan") + c("░" * (width - filled), "gray")
    else:
        body = c("#" * filled, "cyan") + c("-" * (width - filled), "gray")
    out = f"[{body}] {done}/{total}"
    if extra:
        out += "  " + dim(extra)
    return out


def human_time(sec):
    if sec < 1:
        return f"{sec * 1000:.0f}ms"
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(int(round(sec)), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def human_size(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0


def kv(key, value, key_w=6):
    """对齐的键值行，用于结束摘要。"""
    pad = " " * max(0, key_w - _disp_w(key))
    return f"  {dim(key)}{pad}  {value}"
