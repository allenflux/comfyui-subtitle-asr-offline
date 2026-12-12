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
