# 星鉴字幕节点 API 对接说明（2026-11-18）

固定上游 `143ffea7209a4b9cfd1b7d4a950d766236fc9a1f`。业务文件与上游一致，保留 llama.cpp 与 ComfyUI 运行适配。
完整差异和验证状态见 [UPSTREAM_DIFF.md](../UPSTREAM_DIFF.md)。本文件描述节点合同；Gateway 实现、OpenAPI JSON 和 YApi 本次未修改。

## 本次影响调用方的变化

- 删除封装的 500 字、3000 条、热词 100 个/20 字限制，以及排序、截断、去空白、去重和非法关系过滤。上游自己的校验仍执行。
- 空目标语种、空翻译 items 不再直接成功，按上游拒绝。只要源字幕时不接翻译节点，直接接结果打包。
- 翻译调用完整上游任务，保留原始统计和错误。行 `error` 是上游字符串，不再套 `error.code`。
- `HTTPException` 保留原始状态码及 detail；Pydantic ValidationError 原样抛出；仅 JSON 表示解析错误仍有 `INVALID_REQUEST:` 前缀。网关不能再只靠这个前缀识别请求错误。
- `model_stats.env`、`rewrite_model.env` 不再自动加载。部署应按原版注入 MODEL_STATS_URL / MODEL_STATS_TOKEN、REWRITE_BASE_URL / REWRITE_API_KEY；未设置改写 URL 时 fit_duration 按上游 503 拒绝。
- 三类任务新增可选 job_id；任务文件保留，原版幂等性与压制 source_job_id 可用。它们依赖同一机器上的任务目录，不跨节点共享。
- 原版原始结果放入结果 JSON 的 `upstream`。原版相对 URL 仅作来源信息；真正可取的 ComfyUI 文件位置仍在 `files` / `video`。

## 工作流一：音视频 → 源字幕和翻译

`工作流1_星鉴原版_音视频转字幕与翻译_api.json`：节点 1 识别 → 3 翻译 → 4 打包。
JSON 字段传入 STRING 控件时先序列化为 JSON 字符串。

| 请求字段 | 节点字段 | 说明 |
|---|---|---|
| audio_url / video_url | 1.url + 1.media_type | 二选一，保留 URL 原值；HTTP(S)、HLS、下载限制由上游处理 |
| source_language | 1.source_language | 原值交上游；新节点默认 ja，示例工作流显式 zh；空值不由封装补 zh |
| hotwords | 1.hotwords | 推荐 JSON 数组；支持逗号/换行简写，不加本地数量/长度限制 |
| subtitle_source | 1.subtitle_source | auto / subtitle_track / ocr / asr，上游默认 auto |
| source_cues | 1.source_cues | JSON 数组 [{start_ms,end_ms,text}] 或 SRT 文本；SRT 用原版解析器 |
| speakers.enabled | 1.speakers | 默认 false。打开后原版默认 per_cue=true、diagnostics=false、merge_short=false |
| speakers.num_speakers | 1.num_speakers | 控件 0 对应原版 null，自动判断；原版启用时只接受 1–20 或 null |
| speakers.per_cue / diagnostics / merge_short | 1.request_options | 不单设控件。要改这三项须在 request_options 里给出完整 speakers 对象，同名键会覆盖上一行的 enabled 和 num_speakers |
| skip_silence / silence_threshold / min_silence_s | 1.同名字段 | 上游默认 true / -40dB / 0.8 |
| speech_pad_ms / min_speech_ms / merge_gap_ms | 1.同名字段 | 上游默认 250 / 350 / 3000 |
| max_cue_duration_ms / max_cue_gap_ms / max_chars | 1.同名字段 | 上游默认 7000 / 400 / 38 |
| gap_fill_min_ms | 1.gap_fill_min_ms | 默认 1500；0 关闭 |
| hotword_correction | 1.hotword_correction | 默认 true，11-17 上游热词拼音纠正 |
| merge_sentences | 1.merge_sentences | 默认 false，上游按 continues_next 判断合句 |
| language_mismatch | 1.language_mismatch | flag（默认）/ redo / fail；redo 后翻译使用原版重识别后的源语种 |
| job_id | 1.job_id | 留空生成；否则 32 位小写十六进制，同 ID 返回原任务 |
| 其他 SubtitleJobRequest 字段 | 1.request_options | JSON 对象，如 download_headers、speakers.return_embeddings、超时等；同名键覆盖控件值，原版负责校验 |
| target_languages | 3.target_languages | JSON 数组或逗号分隔；不能为空 |
| glossary / reference / fit_duration / speech_rates | 3.同名字段 | 见工作流二 |

`asr_model / vad_model / aligner_model / speaker_model / mt_model` 是 ComfyUI 本地模型目录选择；`unload_after` 默认 true。
识别节点固定 target_languages=[]，翻译由独立节点完成；request_options 可以显式传上游其余字段。

读取 `outputs["4"].text[0]`：JSON 含 source、translations、counts、stats、model_version、build_commit、upstream。开了区分说话人时另有 effective。
source 每条有 index、start_ms、end_ms、text、risk_flags，以及原版给出的 speaker_id、overlap_speaker_ids、box、continues_next。归属不稳的条目在 risk_flags 里带 speaker_uncertain。
source 可含 speakers、video_subtitles、music_spans、detected_language、warnings。
effective 与 sa-biz 相同：speakers 表示是否做成；没做成时有 speakers_reason；做成时有 speakers_review（needs_review、reason、confidence，请求 diagnostics 时另有 diagnostics）。没开区分说话人时不出现 effective.speakers*。
upstream.subtitle 保存完整 cues/report；upstream.translation 保存完整翻译任务状态。

`outputs["4"].files` 是 JSON 与有时间轴的 SRT，格式 `{filename, subfolder, type:"output"}`。
识别无语音可正常返回 0 条字幕；如果继续接翻译，则由原版翻译拒绝空 items。

## 工作流二：字幕 → 翻译

`工作流2_星鉴原版_字幕翻译_api.json`：节点 1 加载 → 2 翻译 → 3 打包。

| 请求字段 | 节点字段 | 说明 |
|---|---|---|
| cues / items | 1.cues_json | 原版 items 数组，或旧 cues 字段；仅将 cue_id 映射为 id、speaker_id 映射为 speaker。内容和顺序保留 |
| context | 1.context_json | 旧格式简写 [{start_ms?,end_ms?,text,speaker_id?}]；追加在 cues 后面，不再按时间穿插 |
| source_language | 1.source_language | 上游校验；zh 由上游作为 zh-CN |
| target_languages | 2.target_languages | en、ja、ko、fr、th、vi、hi、zh-CN、zh-TW；支持范围、重复/同源检查由上游决定 |
| glossary | 2.glossary | 推荐原版 [{source,aliases?,targets?,type?,retranslate?}]；兼容 {entries:[{zh/en等原词字段,目标语种字段,aliases?,type?,retranslate?}]}，version 不必填。type 等由上游校验 |
| reference | 2.reference | 原版 {relations:[{speaker_id,listener_id?,address?,register?}],scene?}；保留空白与无效项交上游校验 |
| fit_duration | 2.fit_duration | 默认 false；开启后由上游按时长/语速改短，要求全部 items 含时间 |
| speech_rates | 2.speech_rates | 原版 {"en":{"S1":{"ms_per_char":98,"fixed_ms":300},"*":{...}}}，范围由上游校验 |
| job_id | 2.job_id | 留空生成；同 ID 复用原任务与首次 ComfyUI 时间轴映射 |

原版最多 6000 items（待译与 context 合计），没有每条 500 字限制。id 必填且唯一，text 不可全空白；没有 fit_duration 时 start_ms/end_ms 可以省略，给出时仍由原版校验。
要精确控制交错语境，直接按原版 items 顺序传：

```json
[
  {"id":"before","text":"前文原样传入","context":true},
  {"id":"line1","text":"需要翻译的正文","speaker":"S1"},
  {"id":"after","text":"后文原样传入","context":true}
]
```

读取 `outputs["3"].text[0]`：results 按原版行顺序，保留 cue_id、source_cue_ids（旧格式）、可选时间、speaker_id、status、text、actual_chars、risk_flags、error，以及原版给出的 max_chars/over_limit/shortened/dub_line。
不由封装补风险标记或重算字数。配音结果另有 dub_lines，条目 id 映射成 cue_ids；完整原版结果在 upstream.translation。

stats 的 requests、prompt_tokens、completion_tokens、elapsed_s、rewrite_*、shortened、source_chars 直接来自原版任务；封装仅提供输出条数、目标字数合计及毫秒展示字段。
并行翻译耗时按整个原版任务 wall time，不再累加各语种时间。无时间轴时输出 JSON，不生成没有依据的 SRT。

## 工作流三：字幕压制

`工作流3_星鉴原版_字幕压制_api.json`：节点 1 压制。

| 请求字段 | 节点字段 | 说明 |
|---|---|---|
| video_url | 1.video_url | 原值交上游 |
| cues | 1.cues_json | JSON 数组 [{start_ms,end_ms,text,top_text?}]；1–3000 条是上游限制，保留 |
| style.font_size | 1.font_size | small / medium / large，默认 medium |
| style.font | 1.font | sans / serif，默认 sans |
| cover.mode | 1.cover_mode | none / crop_pad / crop_scale / band，默认 none |
| cover.region | 1.cover_region | JSON {top,bottom}，覆盖画面高度比例 |
| cover.source_job_id | 1.cover_source_job_id | 可选，复用当前机器保留的原字幕任务 OCR 位置 |
| job_id | 1.job_id | 可选，原版幂等任务 ID |
| 输出前缀 | 1.filename_prefix | ComfyUI 输出文件名前缀 |

`outputs["1"].text[0]` 保留完整原版状态，另有 video 文件定位；成片在 `outputs["1"].gifs`。
原版任务成片保留，复制一份到 ComfyUI output；不再提前检查字体并拒绝任务。

## 工作流四：语音检测

`工作流4_星鉴原版_语音检测_api.json` 里的节点 2 是 `LoadAudioFromURLCached_ZHO`（依赖 `comfyui-audio-cache`），节点 1 是输出节点 `SAVad`。结果在 `outputs["1"].text[0]`。

| 用途 | 工作流输入 | 说明 |
|---|---|---|
| 按链接检测 | `2.url` | P0 只需填入音频链接。模板已将节点 2 的音频输出连接到节点 1。下载、缓存和大小限制沿用 Audio Cached。 |
| 单段上限 | `1.max_segment_ms` | 默认 15000 毫秒，最小 1000 毫秒。 |
| 请求标识 | `1.request_id` | 可选，原样回带。 |
| 模型 | `1.vad_model` | 复用字幕识别的 `VAD/PanShi-VAD-1.0`。 |

`SAVad` 也可接其他节点的单条 ComfyUI `AUDIO` 输出。语音检测节点不接收 URL、自定义下载请求头或下载超时。由旧草案迁移时，将 `1.audio_url` 移至 `2.url`，删除 `1.download_headers`、`1.request_timeout_s`。Audio Cached 当前没有自定义请求头或超时输入。

输出与原版 `POST /v1/subtitle/vad` 一致。`segments` 为毫秒区间数组，`segment_objects` 包含 `start_ms`、`end_ms`，每段都有置信度时另有 `confidence`。无人声时 `segments` 为空。工作流不接收或返回字幕任务 `job_id`。

## 错误与风险标记

业务错误使用上游 HTTPException（如 400 参数错误、503 未配置改写服务）或 Pydantic ValidationError；运行失败转为 RuntimeError，文字等于原版 status.error。
适配层 JSON 字符串格式错误仍以 INVALID_REQUEST: 开头。模型路径不存在仍报本地 FileNotFoundError，依赖缺失报运行环境错误。

所有风险标记由原版生成，包括原有 source_leak、glossary_miss、over_limit，以及本次 number_miss、negation_miss、singing、joins_next 等。
上游内部截断、清洗、校验、重试、线程池及已知问题全部保留；详见差异清单。当前仅完成无 GPU 回归，尚未构建镜像或上线。
