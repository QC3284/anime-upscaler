#!/usr/bin/env python3
"""硬件 / 运行时探测：CPU、GPU、onnxruntime 可用后端，并给出该装哪个加速包。

用法:
  python gpu_probe.py              # 人类可读报告
  python gpu_probe.py --recommend  # 只输出建议的 pip 包名（none = 保持 CPU）
  python gpu_probe.py --json       # 机器可读

为什么要探测：
  onnxruntime 的「默认包」只带 CPUExecutionProvider。就算机器有显卡，
  没装 onnxruntime-gpu / -directml / -openvino 也用不上。
  而且装上了不代表更快——老的核显/入门卡跑分块推理经常比 CPU 慢，
  所以 upscale.py 会在多个后端间实测后再选。
"""
import json
import os
import re
import shutil
import subprocess
import sys


def _run(cmd, timeout=8):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def cpu_name():
    if os.name == "nt":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Processor).Name"])
    elif sys.platform == "darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    else:
        out = ""
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        out = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass
    return re.sub(r"\s+", " ", out).strip() or "未知 CPU"


def nvidia_gpus():
    """nvidia-smi 能跑通才认为驱动可用。老驱动不支持 compute_cap 字段，需降级重试。"""
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                "--format=csv,noheader"], timeout=10)
    has_cc = bool(out)
    if not out:      # 老驱动没有 compute_cap 字段
        out = _run(["nvidia-smi", "--query-gpu=name,driver_version",
                    "--format=csv,noheader"], timeout=10)
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0]:
            cc = None
            if has_cc and len(parts) >= 3:
                try:
                    cc = float(parts[2])
                except ValueError:
                    pass
            gpus.append({"name": parts[0], "vendor": "nvidia",
                         "driver": parts[1], "cc": cc})
    return gpus


def other_gpus():
    """非 NVIDIA 的显卡：Windows 走 WMI，Linux 走 /sys/class/drm，macOS 走 system_profiler。"""
    gpus = []
    if os.name == "nt":
        raw = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_VideoController | "
                    "Select-Object Name,DriverVersion,AdapterCompatibility | ConvertTo-Json -Compress"])
        try:
            data = json.loads(raw) if raw else []
            if isinstance(data, dict):
                data = [data]
            for d in data:
                name = (d.get("Name") or "").strip()
                if not name or "Microsoft Basic" in name:
                    continue
                vendor = "intel" if "Intel" in name else ("amd" if ("AMD" in name or "Radeon" in name) else "other")
                gpus.append({"name": name, "vendor": vendor,
                             "driver": str(d.get("DriverVersion") or ""), "cc": None})
        except Exception:
            pass
    elif sys.platform == "darwin":
        raw = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=15)
        try:
            data = json.loads(raw)
            for d in data.get("SPDisplaysDataType", []):
                name = d.get("sppci_model") or d.get("_name") or ""
                if name:
                    gpus.append({"name": name, "vendor": "apple" if "Apple" in name else "other",
                                 "driver": "", "cc": None})
        except Exception:
            pass
    else:
        base = "/sys/class/drm"
        try:
            for entry in sorted(os.listdir(base)):
                if not re.fullmatch(r"card\d+", entry):
                    continue
                dev = os.path.join(base, entry, "device")
                try:
                    with open(os.path.join(dev, "vendor")) as f:
                        vid = f.read().strip().lower()
                except Exception:
                    continue
                driver = ""
                try:
                    driver = os.path.basename(os.readlink(os.path.join(dev, "driver")))
                except Exception:
                    pass
                vendor = {"0x8086": "intel", "0x10de": "nvidia", "0x1002": "amd"}.get(vid, "other")
                if vendor == "nvidia" and nvidia_gpus():
                    continue          # 已由 nvidia-smi 报告
                gpus.append({"name": f"{entry} ({vendor}, driver={driver or '无'})",
                             "vendor": vendor, "driver": driver, "cc": None})
        except Exception:
            pass
    return gpus


def ort_info():
    try:
        import onnxruntime as ort
    except ImportError:
        return None, []
    return ort.__version__, sorted(ort.get_available_providers())


ACCEL_EPS = {"CUDAExecutionProvider", "DmlExecutionProvider", "OpenVINOExecutionProvider",
             "ROCMExecutionProvider", "CoreMLExecutionProvider", "TensorrtExecutionProvider",
             "MIGraphXExecutionProvider", "VitisAIExecutionProvider", "QNNExecutionProvider",
             "WebGpuExecutionProvider"}


def recommend(cpu, gpus, providers, os_name=None):
    """返回 (包名, 理由)。os_name 仅用于测试时模拟平台。"""
    os_name = os_name or os.name
    accel = [p for p in providers if p in ACCEL_EPS]
    if accel:
        return "none", f"已装加速后端：{', '.join(accel)}（直接用，不用再装）"

    nv = [g for g in gpus if g["vendor"] == "nvidia"]
    if nv:
        cc = max([g["cc"] for g in nv if g.get("cc")] or [0])
        if cc and cc >= 5.0:
            return "onnxruntime-gpu", f"{nv[0]['name']}（compute {cc}）可用 CUDA 版"
        if cc and cc < 5.0:
            if os_name == "nt":
                return "onnxruntime-directml", (f"{nv[0]['name']} 属 compute {cc}，CUDA 版已不支持；"
                                                "Windows 可试 DirectML（不一定更快，工具会实测）")
            return "none", (f"{nv[0]['name']} 属 compute {cc} < 5.0，CUDA 版 onnxruntime 已不支持这代核心")
        if os_name == "nt":
            return "onnxruntime-directml", (f"检测到 {nv[0]['name']}，但读不到 compute capability"
                                            "（驱动较老）；Windows 上先试 DirectML 更稳")
        return "onnxruntime-gpu", f"检测到 {nv[0]['name']}，可试 CUDA 版（需驱动 ≥ 520 / CUDA 11.8+）"

    if os_name == "nt" and gpus:
        return "onnxruntime-directml", f"Windows + {gpus[0]['name']}，可用 DirectML"
    if os_name == "darwin" and any(g["vendor"] == "apple" for g in gpus):
        return "none", "Apple Silicon 请用 CoreML（onnxruntime 已内置，无需另装）"
    if "Intel" in cpu:
        return "onnxruntime-openvino", "Intel 平台，OpenVINO 通常能提速"
    return "none", "没有可用的 GPU 加速方案，保持 CPU 最快（AMD 平台 OpenVINO 实测更慢）"


def main():
    cpu = cpu_name()
    gpus = nvidia_gpus() + other_gpus()
    ver, providers = ort_info()
    pkg, reason = recommend(cpu, gpus, providers)

    if "--recommend" in sys.argv:
        print(pkg)
        return
    if "--json" in sys.argv:
        print(json.dumps({"cpu": cpu, "gpus": gpus, "ort": ver,
                          "providers": providers, "package": pkg, "reason": reason},
                         ensure_ascii=False))
        return

    print(f"CPU      : {cpu}（{os.cpu_count()} 线程）")
    if gpus:
        for g in gpus:
            extra = f"，compute {g['cc']}" if g.get("cc") else ""
            drv = f"，驱动 {g['driver']}" if g.get("driver") else ""
            print(f"GPU      : {g['name']}（{g['vendor']}{drv}{extra}）")
    else:
        print("GPU      : 未检测到")
    print(f"运行时   : onnxruntime {ver or '未安装'}")
    print(f"可用后端 : {', '.join(providers) if providers else '无'}")
    print("")
    print(f"建议     : {pkg if pkg != 'none' else '保持 CPU'}")
    print(f"理由     : {reason}")
    if pkg != "none":
        print(f"安装     : bash setup.sh accel   （或 .venv/bin/pip install {pkg}）")


if __name__ == "__main__":
    main()
