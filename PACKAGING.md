# Packaging & Hardening Summary — `comfyui-subtitle-asr-offline`

| Field | Value |
| --- | --- |
| Package Name | `comfyui-subtitle-asr-offline` |
| Version | `1.0.2` |
| PublisherId | `thirdparty` |
| Python Files Modified | `2` / `26` |
| OOM Preflight Call Sites Guarded | `0` |
| HuggingFace Calls Hardened (`local_files_only=True`) | `2` |
| Runtime `pip` Calls Neutralized | `0` |
| `torch.cuda.empty_cache()` Guarded | `0` |
| Public Sanitization | 清理model_stats/rewrite_model密钥与Harbor内网地址+fit_duration缺配明确报错 |
| Non-Runtime Bloat / Venv Files Stripped | `4` |
| Syntax Check (`compile` all `.py`) | **PASS** (`0` compiled) |
| Strict Public Safety Scan (text + binary) | **PASS** (0 internal domains/IPs/secrets) |

## 本轮复核（2026-12-12）

- Hugging Face 本地模型缺失时提示配置路径、文件、缓存与修复步骤，保留原异常类型。
- 离线模型缺失时说明节点参数、模型包、目录与翻译依赖。
- ZIP 候选版本为 `1.0.2`。包内有目标镜像生成的节点清单。完整工作流、GPU 和 OOM 验收等待实测。
