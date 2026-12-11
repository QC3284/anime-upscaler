# 二次元插画超分工具包

[![selftest](https://github.com/QC3284/anime-upscaler/actions/workflows/selftest.yml/badge.svg)](https://github.com/QC3284/anime-upscaler/actions/workflows/selftest.yml)

一套**便携自包含**的本地超分工具：anime_6B 模型 + ONNX 推理，依赖装在文件夹内的 `.venv`，模型放在 `models/`，**不往系统全局装任何东西**。全部本地运行，无水印、不花积分、不受版权拦截。

附带一个去水印脚本（OpenCV inpaint），处理带水印的素材。

## 快速开始

```bash
bash setup.sh                    # 一次性：建 .venv + 装依赖 + 下模型（模型已附带的会跳过）
bash selftest.sh                 # 自检：30 秒内跑一遍去水印 + 超分
```

## 单张放大

```bash
./run.sh upscale.py 原图.jpg 输出.png 2200        # 放大到宽 2200
./run.sh upscale.py 原图.jpg 输出.png 0           # 原生 4 倍
./run.sh upscale.py 原图.png 输出.png 1600 --compare   # 附对比图
```

| 参数 | 说明 |
|---|---|
| 目标宽 | 0 = 模型原生 4 倍；>0 = 4 倍后缩到该宽度 |
| `--mode` | `model`（默认，真超分）/ `clean`（只重采样）/ `auto`（脚本判断） |
| `--denoise` | 开启前置降噪（默认关闭，见下） |
| `--compare` | 额外输出 `<名字>_对比.jpg`（上 Lanczos / 下结果） |
| `--overwrite` | 批量时重做已存在的文件 |
| `--no-check` | 关闭结果自检 |

**透明 PNG 不会丢 alpha**：先按白底推理，结束后回填 alpha，透明底不会变黑。

## 批量

```bash
./run.sh upscale.py 相册目录 输出目录 2200                        # 单层目录
./run.sh upscale.py 相册目录 输出目录 2200 --recursive            # 含所有子目录
./run.sh upscale.py 相册目录 输出目录 2200 --min-side 2000        # 只处理短边 < 2000 的
./run.sh upscale.py 相册目录 输出目录 2200 --report 报告.csv      # 导出明细
./run.sh upscale.py 相册目录 输出目录 2200 --overwrite            # 重做已存在的
```

| 参数 | 作用 |
|---|---|
| `--recursive` | 递归子目录，输出**保持原有目录结构**（按专辑/画师分文件夹不会乱） |
| `--min-side N` | 只处理短边 < N 的图；已经够大的跳过，避免把 7000px 的图再放大 |
| `--report X.csv` | 每张记录原尺寸、输出尺寸、模式、耗时、改写分数、状态；UTF-8 BOM，Excel 直接开 |
| `--overwrite` | 重做已存在的输出（默认跳过，支持断点续跑） |

- 支持 jpg / jpeg / png / webp / bmp / gif；输出保持原文件名和格式。
- **动画 GIF 逐帧放大**后拼回动画：
  - 默认 **clean 逐帧**（LANCZOS + 轻锐化）：95 帧约 20 秒，且帧间不会闪烁；
  - `ANIME_GIF_MODE=model` 改成逐帧超分：细节更多，但每帧一次 4 倍推理，95 帧约 10 分钟，**且帧间细节不一致会闪**；
  - 默认输出 **WebP**（同画质体积约为 GIF 的 1/4）；`ANIME_GIF_FORMAT=gif` 改回 GIF；
  - **目标宽自动按 2 倍封顶**：360px 的表情包设 2200，实际按 720 处理。
- **断点续跑**：输出目录里已存在的文件默认跳过，中断了重跑即可。
- 单张失败不影响后面，最后汇总「成功 / 跳过 / 失败」并列出原因。
- 开跑前按**模型 4 倍后的像素**估算耗时（约 40 kpx/s），超过 1 分钟才提示；预估超过 20 分钟会建议改用 `--mode clean`。
- 目标宽不大于原图时**不跑模型**，直接高质量缩放，避免为缩小做 4 倍推理。
- **超大图护栏**：目标宽为 0 且原图很大时（4 倍输出 >50MP），会直接拒绝并提示指定目标宽，避免 2GB+ 的缓冲把机器打爆。

## 放大模式

主线是 `--mode model`：anime_6B 4 倍分块推理，会补细节，也会在信息不足时“猜”。

另外两条是备选：

```bash
./run.sh upscale.py in.png out.png 2200 --mode clean   # 只重采样，几秒，不改形状也不补细节
./run.sh upscale.py in.png out.png 2200 --mode auto    # 让脚本判断
```

`--mode auto` 的规则（按顺序）：

| 情况 | 走哪条路 |
|---|---|
| 源图短边 < 720px（细节本来就不够） | model |
| 压缩噪点重（≥20） | model |
| 画面偏软（锐度 <60） | model |
| 放大 >2.5 倍，或目标宽 0 | model |
| 其余（清晰、低噪、≤2.5 倍） | clean |

为什么不是一律上模型：模型擅长**补信息**（糊图、压缩噪点、低分辨率），但面对已经很干净、放大倍数又低的平涂插画，它没有可补的东西，只会**重新解释边缘**——实测会把霓虹方块的直角拉成波浪。

**但这不代表要跳过超分**：默认仍是 model，`auto` 需要显式加。

模型会“猜”：源图短边 <600px 且放大 ≥3 倍时，脚本会提示——手指、文字、细线这类结构模型没有把握，可能画错（实测 480px 图放大 3 倍，手指直接糊成一坨）。在意结构就用 `--mode clean`。

**降噪默认关闭**：实测前置降噪会明显改变模型对画面的解读——同一张图，去噪与不去噪的结果平均差 5.5 个灰阶、26% 像素差超过 10，头发颜色和眼睛大小都会变。想要“更干净但更重画”才加 `--denoise`。

## 结果自检

每次放大后多打一行：

```
[自检] 改写程度 25.1dB（明显改写，平均差 9.5）
```

它把结果和「纯 LANCZOS 缩放」对比，PSNR 越高说明越接近单纯放大：

| PSNR | 等级 | 含义 |
|---|---|---|
| ≥32 | 几乎只是缩放 | 基本没动内容 |
| 28~32 | 轻度改写 | 细节有调整 |
| 24~28 | 明显改写 | 线条/五官被模型改过 |
| <24 | 重度改写 | 细节基本被重画 |

批量结束会汇总「平均改写」和「改写最多」的文件，低于 24dB 的会单独列出来，建议换 `--mode clean` 或降低倍数重做。

**它不是画质评分**：衡量的是“偏离纯缩放多少”，不是“好不好看”。模型把手画成一坨这种语义错误，只能反映成“改写较多”，定位不到具体部位——那还得靠眼睛或用 `--compare` 出对比图。

不想要这行检查加 `--no-check`，省 0.2 秒。

## 模型是固定 4 倍，这意味着什么

不管你要多大，模型内部都按**原图 4 倍**算完再缩。所以：

| 原图宽 | 目标 2200 | 中间结果 | 耗时 |
|---|---|---|---|
| 480 | 4.6 倍 | 1920 | 5 秒 |
| 1000 | 2.2 倍 | 4000 | 20 秒 |
| 1500 | 1.5 倍 | 6000（36MP） | 49 秒 |
| 2000 | 1.1 倍 | 8000（64MP） | 90 秒+ |

**放大倍数越低，模型的性价比越差**。源图本身超过 1200px、只需要 1~2 倍时，`--mode clean` 几秒就能到同样尺寸，肉眼几乎看不出差别（除非原图被压得很糊）。

脚本会在这种情况下主动提示：

```
[提示] 只放大 1.5 倍，却要按 4 倍算（中间 36MP）。这张图本身不小，--mode clean 几秒就能到同样尺寸
```

批量跑一整本相册时，这条尤其重要：51 张 2000px 的图全走模型要几小时，走 clean 两分钟。

## 去水印

```bash
./run.sh dewm.py 原图.jpg 1_去水印.jpg                 # 默认右下角
./run.sh dewm.py 原图.jpg 1.jpg 900,2650,1224,2700     # 自定义区域 x0,y0,x1,y1
```

默认修右下角（宽 70%~100%、高 95%~100%），会打印实际区域，方便再调。中文路径走 imdecode/imencode，Windows 不会读失败。

## ALLINONE 自动识别

- **推理后端**：自动探测 **OpenVINO > CUDA > DirectML > ROCM > CoreML > CPU**，某个后端初始化失败会自动切下一个，运行时打印实际使用的后端。
- **分块大小**：按可用内存自动选（384/256/192/128），块与块的重叠区做**羽化融合**，看不出接缝。
  - 参考：384 档峰值约 5.0GB 但快 ~12%；256 档约 3.3GB；192 档约 1.7GB。8GB 机器会落到 256 档。
  - 强制指定：`ANIME6B_TILE=192 ./run.sh upscale.py ...`
- **线程数**：默认 `min(4, CPU核数)`。单张图超过 4 线程，同步开销大于并行收益；实测 4 线程比 5 线程快约 10%。可用 `ANIME6B_THREADS=8` 覆盖。

## 显卡识别与加速

```bash
./run.sh gpu_probe.py          # 看这台机器有什么卡、什么后端、该装什么
bash setup.sh accel            # 按探测结果自动装对应的加速包
```

**“识别到显卡”不等于“能用 GPU”**：`onnxruntime` 默认包只带 `CPUExecutionProvider`，必须换装对应版本：

| 硬件 | 包 | 说明 |
|---|---|---|
| NVIDIA（compute ≥ 5.0） | `onnxruntime-gpu` | 需匹配的 CUDA/cuDNN；Kepler 及更老（如 GT 720M）不支持 |
| Windows 任意 DX12 显卡 | `onnxruntime-directml` | 核显也能用，但老核显常比 CPU 慢 |
| Intel CPU/核显 | `onnxruntime-openvino` | Intel 平台通常有效；AMD 平台实测更慢 |
| Apple Silicon | 无需另装 | CoreML 已内置 |

装好后 `upscale.py` 会**实测**每个可用后端（256×256 跑两块），只有 GPU 比 CPU 快 **15% 以上**才切过去，否则继续用 CPU。结果缓存在 `.backend_cache.json`，换卡/换版本自动重测。

强制指定：`ANIME6B_PROVIDER=CUDAExecutionProvider ./run.sh upscale.py ...`

### Python 版本的坑

`onnxruntime-openvino` 的 wheel 只覆盖部分 Python 版本：

| 包版本 | 支持的 Python |
|---|---|
| 1.24+ | 3.11 / 3.12 / 3.13 |
| 1.23.0 | **3.10** / 3.11 / 3.12 / 3.13 |
| 3.14 | **没有 wheel**（所有版本都不支持） |

`setup.sh accel` 会先打印 Python 版本，按版本选包，并且**先预检 wheel 再动环境**——拿不到就直接退出，不会把能用的 CPU 版卸掉。

Python 3.14（Arch 等滚动发行版）想用 OpenVINO，装一个 3.13 解释器后重建：

```bash
rm -rf .venv && PYTHON=python3.13 bash setup.sh accel
```

`PYTHON=...` 对普通初始化也生效：`PYTHON=python3.13 bash setup.sh`。

### 换 Python 版本 / 多版本并存

**venv 不能原地换版本**：`site-packages` 里的二进制是按 ABI 编译的（cp313 的 `.so` 在 3.14 下加载不了），`pyvenv.cfg` 也记着解释器路径。换版本必须新建 venv——但**工具本身不用重装**，代码、模型、配置都不动，只重装依赖（1~2 分钟）。

想保留旧环境随时切回，别直接删，改名备份：

```bash
mv .venv .venv_old            # 备份，出问题可以直接改回来
PYTHON=python3.13 bash setup.sh accel
```

更好的做法是**两个环境并存**，用 `VENV_DIR` 指定：

```bash
VENV_DIR=.venv313 PYTHON=python3.13 bash setup.sh accel   # 建一个 3.13 环境
VENV_DIR=.venv313 ./run.sh upscale.py in.jpg out.png 2200  # 用它跑
./run.sh upscale.py in.jpg out.png 2200                    # 默认环境不受影响
```

`VENV_DIR` 对 `setup.sh` / `run.sh` / `selftest.sh` 都生效。旧版本的 Python 在 Arch 上要装 AUR 的 `python313` 或 pyenv。

> Arch 升级 Python 大版本后，`.venv/bin/python` 会变成悬空链接。`setup.sh` 检测到会**自动重建**；也可以在报错时手动 `rm -rf .venv` 后重跑。

## 目录

```
anime-upscaler/
├── setup.sh        初始化(venv+依赖+模型)；setup.sh accel 装加速包
├── run.sh          用 venv 运行脚本
├── selftest.sh     本机自检（去水印 + 超分）
├── gpu_probe.py    显卡/后端探测与建议
├── upscale.py      放大主程序（单张 / 批量）
├── dewm.py         去水印
├── models/         超分模型(18MB，已附带则 setup 跳过下载)
└── .venv/          本地依赖(由 setup.sh 生成,不打包)
```

## 常见问题

- **`./run.sh` 报“还没初始化”**：先跑 `bash setup.sh`。
- **跑得太快，好像没超分**：只可能出现在 `--mode clean` 或 `--mode auto` 下；默认的 model 路径一定会推理。
- **跑得太慢**：CPU 分块推理，1080p 约 45~50 秒属正常，会打印进度和剩余时间。Intel 平台装 `onnxruntime-openvino` 可明显提速。
- **超分时内存不够**：脚本已按可用内存自动降档，仍不够就 `ANIME6B_TILE=128`；同时关掉浏览器等占内存的程序。
- **手/脸被画歪**：源图太小（<600px）时模型在猜，属固有行为；用 `--mode clean` 保结构，或接受“更好看但不完全一致”。
- **装了 OpenVINO 后启动时出现 `GPU device discovery failed`**：它在找不存在的核显，无害，可以忽略。
- **模型缺失/下载失败**：`ANIME6B_MODEL` 可指向别处的模型；或重跑 `bash setup.sh`。
- **中文路径**：`dewm.py` 已用 imdecode/imencode 处理，其余脚本走 Pillow，Windows 中文路径不会读失败。

## 注意

- 全部依赖和模型都在本文件夹内，删掉文件夹即可彻底清除，不留系统残留。
- 分块接缝已做羽化，极端高对比画面仍可能有极轻微痕迹。
- 需系统已有 `python3`(含 venv 模块)。

## 许可证

本项目代码与随附模型均采用 **BSD-3-Clause**。

模型 `models/realesrgan_anime6b.onnx` 是 [RealESRGAN_x4plus_anime_6B](https://github.com/xinntao/Real-ESRGAN) 的 ONNX 转换版
（来源：[RekluzLabs/realesrgan_anime6b.onnx](https://huggingface.co/RekluzLabs/realesrgan_anime6b.onnx)），
由原作者以 BSD-3-Clause 发布，**未重新训练**，原始许可条款适用。
再分发时请同时保留本项目的 LICENSE 与上述模型出处说明。
