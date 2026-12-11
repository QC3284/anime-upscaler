# 发布流程

## 版本号

`v<主>.<次>`，例如 `v3.5` → `v3.6`。

- **次版本 +1**：加功能、修 bug、改默认行为都算。这个工具更新快，不细分 patch。
- **主版本 +1**：目录结构、命令行接口大改，或默认行为完全推翻（比如当初把默认从 model 改成 auto 又改回来，属于次版本级；真正的主版本级是“不再用 anime_6B”）。

## 发布前

```bash
cd anime_lockscreen_toolkit
bash selftest.sh          # 必须通过
python3 -m py_compile *.py
bash -n setup.sh run.sh selftest.sh
```

CI（`.github/workflows/selftest.yml`）会在 push 后自动跑同样的检查，但**别依赖 CI 兜底**——CI 失败时仓库里已经是坏代码了。

## 发布步骤

```bash
# 1. 同步源码到仓库工作区
cd /tmp/repo_build
cp /workspace/anime_lockscreen_toolkit/{upscale.py,dewm.py,gpu_probe.py,setup.sh,run.sh,selftest.sh,README.md,LICENSE} .

# 2. 提交并推送
git add -A
git commit -m "一句话说明改了什么"
git push origin main

# 3. 打发布包（含模型，排除本地环境）
rm -rf /tmp/rel && mkdir -p /tmp/rel
cp -r /workspace/anime_lockscreen_toolkit /tmp/rel/anime-upscaler
rm -rf /tmp/rel/anime-upscaler/{.venv,__pycache__,.selftest,.backend_cache.json}
cd /tmp/rel && zip -qr /tmp/anime-upscaler-vX.Y.zip anime-upscaler

# 4. 建 Release
gh release create vX.Y /tmp/anime-upscaler-vX.Y.zip -R QC3284/anime-upscaler \
  --title "vX.Y — 标题" --notes "变更说明"
```

## 仓库里放什么、不放什么

| 内容 | 位置 | 原因 |
|---|---|---|
| 源码、脚本、文档、LICENSE | 仓库 | 80KB，克隆快 |
| 模型 `models/*.onnx` | **不进 git** | 18MB，由 `setup.sh` 下载或 Release 附件提供 |
| `.venv/` | 不进 git | 本机专属，路径写死 |
| `.backend_cache.json` | 不进 git | 与本机显卡绑定 |
| 完整压缩包（含模型） | Release 附件 | 开箱即用，仓库保持轻量 |

## Release 说明里必须带的

模型是 BSD-3-Clause，且为 RealESRGAN_x4plus_anime_6B 的 ONNX 转换版（未重新训练）。分发时保留：

```
许可：BSD-3-Clause。模型为 RealESRGAN_x4plus_anime_6B 的 ONNX 转换版（RekluzLabs），
BSD-3-Clause，未重新训练。代码与模型均允许商用，需保留版权与免责声明。
```

## 出问题怎么回滚

```bash
gh release delete vX.Y -R QC3284/anime-upscaler --yes
git revert <坏提交> && git push origin main
```

Release 删了不影响已下载的用户，但至少别再让新人踩。
