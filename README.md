# Subtitle ASR

简体中文 · [English](README.en.md)

## 简介

把语音活动检测、语音识别、字幕翻译和画面渲染串成字幕制作流程。

**主要功能**

- 检测语音区间并生成逐词时间戳
- 通过 `hotwords` 提示专名读音和用词
- 分别限制单条字幕的字数和显示时长

<details>
<summary>常用参数的可选值</summary>

- [字幕结果打包（API JSON）](docs-cn/ports-01.md#node-3) · `mode`  
  `subtitle` · `translate`

</details>

<a name="catalog"></a>

[查看全部 6 个节点及接线图](docs-cn/nodes.md)

## 示例

<details>
<summary>从对白生成双语字幕</summary>

从视频对白生成带时间码的字幕，再按目标语言翻译并导出双语文本。手头已有校对过的时间码时，可直接载入字幕条目，从翻译开始。

相关节点　[字幕识别（星鉴原版）](docs-cn/ports-01.md#node-5) · [字幕翻译（星鉴原版）](docs-cn/ports-01.md#node-4) · [字幕结果打包（API JSON）](docs-cn/ports-01.md#node-3)

![从对白生成双语字幕](docs-cn/art/workflow.svg)

![字幕识别（星鉴原版） 接线图](docs-cn/art/node-005.svg)

</details>

<details>
<summary>导入带时间码的字幕</summary>

从 `cues_json` 读取编号为 `c1` 的英文字幕，起止时间为 `0` 至 `1500` 毫秒。

示例节点　[加载字幕条目（API cues）](docs-cn/ports-01.md#node-1)

![导入带时间码的字幕](docs-cn/art/node-001.svg)

</details>

## ComfyUI 工作流

[导入带时间码的字幕 · API JSON](https://github.com/allenflux/comfyui-workflow-checks/blob/main/workflows/156-subtitle-cues.json)

预览文本应包含 `check-caption-156`。

<a name="install"></a>

## 安装

先安装 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 和 `comfy-cli`，将 CLI 指向提供此版本的 Registry。

```bash
comfy node install comfyui-subtitle-asr-offline@1.0.4 --mode local --no-deps --exit-on-fail
```

`--no-deps` 会跳过依赖安装，运行时使用镜像和包中已有的依赖。重启 ComfyUI 后，双击画布搜索 `字幕识别（星鉴原版）`。

参考环境为 Linux x86_64、Python 3.12 和 ComfyUI 0.48.1。

---

[打包说明](PACKAGING.md)

<a name="original"></a>

<details>
<summary>展开查看原有文档、来源与版本说明</summary>

# comfyui-subtitle-asr-offline

Offline-ready, memory-guarded ComfyUI custom node pack (`comfyui-subtitle-asr`) prepared for air-gapped deployments and memory-bounded containers.

## Offline & Stability Hardening

- **Preflight RAM/VRAM OOM protection (`_offline_memory.py`)**: Guards large (`>= 64 MiB`) tensor allocations, concatenations, upscales, and batch repeats (`0` call sites) via ComfyUI `comfy.memory_management.check_cpu_allocation` (with cgroup v2/v1 fallback) and GPU free VRAM checks.
- **Zero startup/runtime pip installs**: Removed `install.py` / `requirements.txt` (`dependencies = []` in `pyproject.toml`) and neutralized `0` runtime pip call(s).
- **Offline-first model loading**: Enforced `local_files_only=True` on `2` HuggingFace loader/download call(s) (overridable via `COMFYUI_OFFLINE_ALLOW_DOWNLOAD=1`).
- **CPU-only & headless safety**: Guarded `0` `torch.cuda.empty_cache()` call(s) and `0` top-level `PromptServer.instance` reference(s).
- **Public sanitization**: 清理model_stats/rewrite_model密钥与Harbor内网地址+fit_duration缺配明确报错.
- **Built-in offline fallbacks**: none required.

## 必填配置项与缺省报错说明（Required Configuration）

本仓库公开化时已彻底清除内网地址与密钥默认值；运行时若以下必填项未配置，节点将直接抛出明确报错并指出缺失的环境变量/参数名：

| 配置项（环境变量 / 节点参数） | 说明 | 示例 / 备注 |
| --- | --- | --- |
| `REWRITE_BASE_URL` + `REWRITE_API_KEY` | 开启 `fit_duration=True` 时必填的配音改写模型地址与密钥（原 `rewrite_model.env` 已移除） | 如 `http://<host>:8009`（不带 `/v1`） |
| `MODEL_STATS_URL` + `MODEL_STATS_TOKEN` | 可选模型调用统计上报地址与 Bearer Token（原 `model_stats.env` 已移除，留空则不上报） | 按需通过环境变量注入 |
| `SUBTITLE_MODEL_PACKAGE` / `SUBTITLE_SPEAKER_PACKAGE` | 可选模型包标识（默认从本地 `models/ASR|VAD|LLM|fonts` 加载） | 离线模型目录手动放置 |


</details>
