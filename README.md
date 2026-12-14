# subtitle asr

把语音活动检测、语音识别、字幕翻译和画面渲染串成字幕制作流程。已有带时间码的字幕时，可直接载入字幕条目，从翻译或渲染环节开始。

[节点索引](#catalog)　·　[示例工作流 ↗](https://github.com/allenflux/comfyui-workflow-checks/blob/main/workflows/156-subtitle-cues.json)　·　[打包说明](PACKAGING.md)　·　[原版说明](#original)

## 使用示例

```mermaid
flowchart LR
    A["载入带对白的视频"] --> B["识别带时间码的字幕"] --> C["选择目标语言翻译"] --> D["导出译文与原文"]
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style C fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style D fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

## 安装与定位

接口参考版本 **1.0.4**　·　**6** 个节点　·　部署基线 **Linux x86_64 / Python 3.12 / ComfyUI 0.48.1**

在已配置对应 Registry 的 ComfyUI 环境中，使用以下命令安装指定版本。`--no-deps` 会跳过依赖安装，运行时使用镜像和包内提供的依赖。

```bash
comfy node install comfyui-subtitle-asr-offline@1.0.4 --mode local --no-deps --exit-on-fail
```

重启 ComfyUI 后，在画布上双击并搜索 **加载字幕条目（API cues）**。导入 API 工作流时，用下表中的 `class_type` 核对节点标识。

<a name="catalog"></a>

## 节点索引

点击节点名查看接线图。蓝色表示必填项，橙色表示可选项，绿色表示输出。`COMBO` 表示下拉选择。端口较多时，图中每组展示前四项，完整顺序见图下方的表格。

| 节点接线图 | 工作流 class_type | 必填 / 可选 | 输出类型 |
|:---|:---|---:|:---|
| [加载字幕条目（API cues）](docs-cn/ports-01.md#node-1) | `SubtitleLoadCues` | 2 / 1 | `SUBTITLES` |
| [字幕压制（星鉴原版）](docs-cn/ports-01.md#node-2) | `SARender` | 6 / 3 | `STRING` |
| [字幕结果打包（API JSON）](docs-cn/ports-01.md#node-3) | `SubtitleResult` | 3 / 1 | `STRING` |
| [字幕翻译（星鉴原版）](docs-cn/ports-01.md#node-4) | `SATranslate` | 4 / 5 | `SUBTITLE_TRANSLATIONS` |
| [字幕识别（星鉴原版）](docs-cn/ports-01.md#node-5) | `SASubtitleRecognize` | 17 / 11 | `SUBTITLES` · `STRING` |
| [语音检测（星鉴原版）](docs-cn/ports-01.md#node-6) | `SAVad` | 3 / 2 | `STRING` |

<a name="original"></a>

## 原版说明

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
