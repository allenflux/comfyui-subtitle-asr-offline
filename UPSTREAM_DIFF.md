# 星鉴字幕节点同步及差异清单

## 2026-12-10 增量同步

- 上游固定到 `audit-upstream/sa-subtitle` main 的 `143ffea7209a4b9cfd1b7d4a950d766236fc9a1f`（2026-12-10）。逐字节更新 `cloud_subtitle_service.py`、`speaker_diarize.py`、`opus_sidecar_stt_to_srt.py`、`vad_server.py`，另 6 个 vendor 原文件也与该提交一致。
- 同步分支 `sync/audit-upstream-20261210`，从节点 `3d5b27b` 拉出。本次只交节点代码、测试和文档，不构建镜像、不部署。
- 翻译错位、代称、数字读法和改短规则随原文件生效。节点仍调用原版翻译任务，不改提示词、不改统计。
- `speakers.enabled=true` 时采用上游默认：`per_cue=true`、`diagnostics=false`、`merge_short=false`。不新增控件。`request_options` 里的 `speakers` 整对象覆盖控件值。打包结果与 sa-biz 对齐：`speakers_review`、`speakers_reason` 和是否做成放在 `effective`，`speaker_uncertain` 留在 `source.cues[].risk_flags`。
- 热词：同一不带声调的拼音且只差一个字才替换；差两个字的不替换。
- `Dockerfile` / `entrypoint.sh` 自 `0f98acc` 起无差异，`sa_runtime.py` 的 `_env` 不改。`ASR_VAD_URL` 已指向进程内 VAD，原版新的 `VAD_URL` 读取同一变量。`POST /v1/subtitle/vad` 由 `SAVad` 调用原函数 `detect_speech` 的本地任务分支。工作流四通过 `LoadAudioFromURLCached_ZHO` 下载，再把解码的 `AUDIO` 交给 `SAVad`。适配层为该音频暂存本地 WAV，结束时清理。临时任务标识只在适配层内部使用。上游文件保持原样。识别切段仍走原来的进程内 VAD。
- 保留 `3d5b27b` 的旧对象术语表 `zh` 与 `zh-CN` 双向回退。未执行 GPU 实际模型回归。

## 2026-11-30 增量同步

- 上游固定到 `audit-upstream/sa-subtitle` main 的 `0f98acc282fbe8301e645ce6da9f9e22e1d8d8e7`（2026-11-30）。逐字节更新 `asr_server.py`、`stt_job_server.py`、`cloud_subtitle_service.py`，另 7 个 vendor 原文件也与该提交一致。
- `ba54187` 让 ASR 返回分块检出语种，供 STT 对齐使用。`3e82a86` 避免 STT 启动时加载对齐器模块。`0f98acc` 新增 `POST /v1/stt/probe-language`，在正式识别前探测前段人声。上传文件 ID 在探测和正式识别之间复用，探测仍会先转换和扫描全轨。
- 使用 `source_language="auto"` 时，检出语种会回填为 `zh-CN`、`en`、`ja` 或 `ko`，粤语归 `zh-CN`。识别、强制对齐、后处理与 `SATranslate` 都使用回填后的源语种。目标与源语种相同时，翻译节点报 400 `unsupported target_languages`。
- 检出法语、德语、泰语、越南语、印地语等不支持语种，混语导致没有可用结果，或无人声、无法检出时，任务报 `failed_stage=language_probe`。无音轨时也会在这个阶段失败，哪怕有内嵌字幕或 `source_cues`。整单 ASR 有识别文本但没有有效对齐时间戳时，仍会触发 `timestamp_alignment_missing`。
- 节点的 `MODEL_VERSION` 和运行时 `BUILD_COMMIT` 随固定版本更新。仅调整源语种控件提示，控件名、类型、默认值、工作流 JSON 和 `sa_runtime.py` 保持原样。新增离线用例使用合成素材和替身模型，通过真实进程内 HTTP 代理覆盖语种探测、对齐及识别到翻译的契约。

## 2026-11-18 同步记录

节点基线 `60c0571`，上游固定为 `audit-upstream/sa-subtitle` main 的
`2405722b6d28b61afe0c52ed643c90e8c846a6f3`（2026-11-17）。

执行口径：保留 llama.cpp，仅保留 ComfyUI 运行与数据表示所需适配；额外限制、截断、清洗已去掉；上游自身问题不修。
同步分支 `sync/audit-upstream-20261118`。本次交付范围为节点代码、测试和文档，不包含镜像构建或部署。

## 已同步的上游更新

- 10 个 vendor 文件与固定 Git 对象逐字节一致，其中 4 个发生更新。
- 印地语 `hi` 翻译；语种与分块并行；缺行和问题行合并重翻；新版水印过滤。
- 识别缺块失败、热词拼音纠正、唱段检测、句间连接评分、可选合句、语种不匹配处理。
- 新控件 `hotword_correction=true`、`merge_sentences=false`、`language_mismatch=flag`，默认取上游。
- 透传 `continues_next`、`music_spans`、`detected_language`、`speakers_reason`、`warnings`、`build_commit`。
- 新依赖 `pypinyin==0.55.0`。模型包、GGUF 与 llama 适配保持不变。

## 已移除的旧封装差异

| 旧封装 | 本次处理 |
|---|---|
| context 超过 500 字静默截断；cue 每条最多 500 字 | 删除，文本原样传上游 |
| cues / context 各限 3000；热词最多 100 个、每个 20 字 | 删除。上游自己的翻译总计 6000 items、压制 3000 cues 等规则保留 |
| 控件额外限定切段参数 min/max | 删除封装范围；业务校验由上游执行 |
| 先按时间重排；去首尾空白、热词去重、reference 丢弃非法关系 | 删除；JSON 数组保留值与顺序，非法字段交上游校验 |
| glossary 强制 version、清洗原词/别名/译名 | version 不再必填，旧格式只映射字段名；原版数组直接传入 |
| 空源语种补 zh；JSON 目标语种强转字符串并过滤空值 | 删除；识别新控件默认 ja（上游默认），已有工作流显式 zh 保留 |
| 空目标语种跳过翻译、空字幕制造成功的空译文 | 删除，走上游 400；仅要源字幕时直接将识别接结果打包 |
| 自己调用 translate_items、汇总耗时与改写统计 | 改为原版 create_translation_job → process_translation_job；状态、events、requests/tokens/wall time 直接取原版 |
| 自算字数、补 over_limit、拼接/重复错误说明 | 删除；行错误原样保留，不再包装成 error.code；任务错误直接转 Python 异常 |
| 每次强制新 UUID，跑完删任务，压制移动走原成片 | 暴露三类 job_id，保留原任务；成片复制到 ComfyUI output；压制新增 cover_source_job_id |
| 识别内部轮询从 5 秒改 1 秒 | 删除覆盖，取上游默认 5 秒 |
| 本地 SRT 解析、压制前强制检查字体 | source_cues 改用上游 parse_srt；删除额外字体阻断，由原版 ffmpeg 决定 |
| 自动加载节点内 model_stats.env / rewrite_model.env 并覆盖上游对象 | 删除自动加载，环境变量由上游读取；旧文件保留但运行时不读取。未设置 MODEL_STATS_URL 不上报；未设置 REWRITE_BASE_URL 时 fit_duration 按上游 503 拒绝 |

## 仍然存在的运行适配与接口选择

以下并非全部是 ComfyUI 强制要求：分节点、旧格式兼容、结果包装和 SRT 导出是当前保留的封装选择。

| 项目 | 适配及边界 |
|---|---|
| 推理后端 | 按用户决定保留 llama.cpp，使用同一 GGUF、上游 mt.Modelfile 模板/停止词与请求采样参数；单实例锁保护推理。应用层仍按上游并行，不保证与 Ollama 数值逐字一致或相同吞吐 |
| 服务入口 | 5 个 FastAPI 服务加载到 ComfyUI，内部 HTTP 用 TestClient 转发；外部 HTTP 保留原 requests。服务鉴权由 ComfyUI / Gateway 承担，不暴露一套独立上游 HTTP 服务 |
| 节点同步返回 | 原版异步任务/线程池不替换；节点轮询任务状态并等待完成。翻译进度只映射到 ComfyUI，可能跳过中间帧；收到中断后等待工作线程退出再卸载模型 |
| 节点缓存 | 没有设置每次强制执行，仍受 ComfyUI 缓存机制控制；相同输入可能复用结果，不一定重新提交原版任务 |
| 分节点调用 | 识别默认 target_languages=[]，翻译节点调用原版独立翻译任务入口；没有使用字幕任务内置翻译分支。识别 request_options 可显式覆盖上游请求字段 |
| 设备、模型、内存 | 使用 ComfyUI 模型路径和设备；运行前释放其他模型占用，unload_after 默认卸载。本机模型目录查找仍是节点运行前置条件 |
| Python/系统库 | OCR 和说话人使用 ComfyUI Python；OCR 保留 pkg_resources 兼容层；对齐 soundfile 改从临时文件读取相同 WAV 数据，避开 libffi 冲突 |
| 字体 | 系统 fontconfig 加载模型目录 fonts/NotoCJK；不再预先拒绝缺字体 |
| 文件生命周期 | 原版任务存在 ComfyUI 临时目录，其自己的清理规则保留；ComfyUI 重启/清理临时目录后可能丢失。job_id 和 cover_source_job_id 只能复用当前机器仍存在的任务 |
| 数据表示 | JSON 文本控件、旧 cue_id/speaker_id 字段别名、秒↔毫秒、内部编号与 ComfyUI 输出文件。旧对象术语表优先取精确源语种键，简体中文 `zh` 与 `zh-CN` 可互为回退。`zh-TW` 使用自己的原词键。context_json 简写追加末尾；需要交错上下文时直接在 cues_json 中按原版 items 顺序写 context=true。无时间 items 正常翻译，只输出 JSON，不虚构 SRT 时间 |
| 结果协议 | 继续提供 source/results/translations 和 SRT，完整上游 cues/report/translation status 放在 upstream。ComfyUI 文件位置以 video/files 为准；原版状态里的相对 URL 不是额外部署的公开服务 |
| SRT 导出 | 节点使用自己的 SRT 输出器，失败译文写空文本，无时间轴不导出 SRT；上游字幕任务的 write_srt 对空译文回退原文。这是输出行为差异，未修改上游函数 |
| 幂等映射 | 每个新翻译任务另存 comfy-items.json，只保存 ComfyUI 字段与时间轴映射；同 job_id 重试使用首次映射，避免旧译文配到新时间轴。原版任务状态/事件不修改 |
| 版本身份 | BUILD_COMMIT 注入本包实际 vendor SHA；API schema 的 model_version 名称保留，另给 build_commit |

## 上游自身问题：保持原样

1. 原版共享线程池满载时，多个父分块拆分子块并等待同一线程池，存在嵌套等待死锁；已用隔离子进程复现。候选代码不启用任何规避补丁。
2. 固定上游 commit 的回归结果为 **582 passed、4 failed**：3 个水印/OCR 断言，1 个唱段风险断言。2 个涉及 OCR reason 文字，另外涉及水印集合、singing 标记。未改上游实现或测试。
3. 上游 SHA256SUMS 滞后；节点校验使用实际固定 Git 对象计算的 SHA-256。

## 验证状态

- 节点测试 **58 项通过**：保留 llama 映射、哈希校验、旧工作流默认值；增加长输入、原始顺序/文本、原版 6000 限制、非法类型、空请求、原版 503/失败错误、原版任务状态/事件统计、幂等时间轴、原生无时间 items 与节点结果打包回归。
- 原版业务代码由测试直接运行；模型调用边界使用假模型，未执行 GPU / 实际模型整条工作流回归。
- 未修改 Gateway 实现、OpenAPI JSON 或 YApi；本次节点协议变化列在 workflows/API对接说明.md，外部接入尚未同步。

节点回归可在安装测试依赖后运行 `python -m pytest tests -q`；`tests/test_sa_bridge.py` 固定了这 10 个上游文件的 SHA-256。
上游回归日志和工作流核验记录属于本次本地交付证据，未作为运行依赖放入节点包。
