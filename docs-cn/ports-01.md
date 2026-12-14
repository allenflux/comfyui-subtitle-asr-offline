# comfyui-subtitle-asr · 接线图册

[返回节点索引](../README.md#catalog)

| 节点接线图 | 工作流 class_type | 必填 / 可选 | 输出类型 |
|:---|:---|---:|:---|
| [加载字幕条目（API cues）](#node-1) | `SubtitleLoadCues` | 2 / 1 | `SUBTITLES` |
| [字幕压制（星鉴原版）](#node-2) | `SARender` | 6 / 3 | `STRING` |
| [字幕结果打包（API JSON）](#node-3) | `SubtitleResult` | 3 / 1 | `STRING` |
| [字幕翻译（星鉴原版）](#node-4) | `SATranslate` | 4 / 5 | `SUBTITLE_TRANSLATIONS` |
| [字幕识别（星鉴原版）](#node-5) | `SASubtitleRecognize` | 17 / 11 | `SUBTITLES` · `STRING` |
| [语音检测（星鉴原版）](#node-6) | `SAVad` | 3 / 2 | `STRING` |

<a name="node-1"></a>

### 加载字幕条目（API cues）

工作流标识 `SubtitleLoadCues`　·　菜单 `字幕识别`

```mermaid
flowchart LR
    N["加载字幕条目 API cues"]
    A["cues_json · STRING<br/>source_language · STRING"] -->|必填| N
    B["context_json · STRING"] -->|可选| N
    N -->|输出| Z["字幕 · SUBTITLES"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `cues_json` | `STRING` | 文本 |
| 必填 | `source_language` | `STRING` | 文本 |
| 可选 | `context_json` | `STRING` | 文本 |
| 输出 1 | `字幕` | `SUBTITLES` | — |

<a name="node-2"></a>

### 字幕压制（星鉴原版）

工作流标识 `SARender`　·　菜单 `字幕识别`

```mermaid
flowchart LR
    N["字幕压制 星鉴原版"]
    A["video_url · STRING<br/>cues_json · STRING<br/>font_size · COMBO<br/>font · COMBO<br/>另有 2 项"] -->|必填| N
    B["cover_region · STRING<br/>job_id · STRING<br/>cover_source_job_id · STRING"] -->|可选| N
    N -->|输出| Z["result_json · STRING"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `video_url` | `STRING` | 文本 |
| 必填 | `cues_json` | `STRING` | 文本 |
| 必填 | `font_size` | `COMBO` | 下拉选项 |
| 必填 | `font` | `COMBO` | 下拉选项 |
| 必填 | `cover_mode` | `COMBO` | 下拉选项 |
| 必填 | `filename_prefix` | `STRING` | 文本 |
| 可选 | `cover_region` | `STRING` | 文本 |
| 可选 | `job_id` | `STRING` | 文本 |
| 可选 | `cover_source_job_id` | `STRING` | 文本 |
| 输出 1 | `result_json` | `STRING` | 文本 |

可作为工作流执行终点。

<a name="node-3"></a>

### 字幕结果打包（API JSON）

工作流标识 `SubtitleResult`　·　菜单 `字幕识别`

```mermaid
flowchart LR
    N["字幕结果打包 API JSON"]
    A["subtitles · SUBTITLES<br/>mode · COMBO<br/>filename_prefix · STRING"] -->|必填| N
    B["translations · SUBTITLE_TRANSLATIONS"] -->|可选| N
    N -->|输出| Z["result_json · STRING"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `subtitles` | `SUBTITLES` | — |
| 必填 | `mode` | `COMBO` | `subtitle` / `translate` |
| 必填 | `filename_prefix` | `STRING` | 文本 |
| 可选 | `translations` | `SUBTITLE_TRANSLATIONS` | — |
| 输出 1 | `result_json` | `STRING` | 文本 |

可作为工作流执行终点。

<a name="node-4"></a>

### 字幕翻译（星鉴原版）

工作流标识 `SATranslate`　·　菜单 `字幕识别`

```mermaid
flowchart LR
    N["字幕翻译 星鉴原版"]
    A["subtitles · SUBTITLES<br/>target_languages · STRING<br/>mt_model · COMBO<br/>unload_after · BOOLEAN"] -->|必填| N
    B["glossary · STRING<br/>reference · STRING<br/>fit_duration · BOOLEAN<br/>speech_rates · STRING<br/>另有 1 项"] -->|可选| N
    N -->|输出| Z["译文 · SUBTITLE_TRANSLATIONS"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `subtitles` | `SUBTITLES` | — |
| 必填 | `target_languages` | `STRING` | 文本 |
| 必填 | `mt_model` | `COMBO` | 下拉选项 |
| 必填 | `unload_after` | `BOOLEAN` | 布尔值 |
| 可选 | `glossary` | `STRING` | 文本 |
| 可选 | `reference` | `STRING` | 文本 |
| 可选 | `fit_duration` | `BOOLEAN` | 布尔值 |
| 可选 | `speech_rates` | `STRING` | 文本 |
| 可选 | `job_id` | `STRING` | 文本 |
| 输出 1 | `译文` | `SUBTITLE_TRANSLATIONS` | — |

<a name="node-5"></a>

### 字幕识别（星鉴原版）

工作流标识 `SASubtitleRecognize`　·　菜单 `字幕识别`

```mermaid
flowchart LR
    N["字幕识别 星鉴原版"]
    A["url · STRING<br/>media_type · COMBO<br/>source_language · STRING<br/>hotwords · STRING<br/>另有 13 项"] -->|必填| N
    B["subtitle_source · COMBO<br/>source_cues · STRING<br/>speakers · BOOLEAN<br/>num_speakers · INT<br/>另有 7 项"] -->|可选| N
    N -->|输出| Z["字幕 · SUBTITLES<br/>report_json · STRING"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `url` | `STRING` | 文本 |
| 必填 | `media_type` | `COMBO` | 下拉选项 |
| 必填 | `source_language` | `STRING` | 文本 |
| 必填 | `hotwords` | `STRING` | 文本 |
| 必填 | `asr_model` | `COMBO` | 下拉选项 |
| 必填 | `vad_model` | `COMBO` | 下拉选项 |
| 必填 | `aligner_model` | `COMBO` | 下拉选项 |
| 必填 | `skip_silence` | `BOOLEAN` | 布尔值 |
| 必填 | `silence_threshold` | `STRING` | 文本 |
| 必填 | `min_silence_s` | `FLOAT` | 浮点数 |
| 必填 | `speech_pad_ms` | `INT` | 整数 |
| 必填 | `min_speech_ms` | `INT` | 整数 |
| 必填 | `merge_gap_ms` | `INT` | 整数 |
| 必填 | `max_cue_duration_ms` | `INT` | 整数 |
| 必填 | `max_cue_gap_ms` | `INT` | 整数 |
| 必填 | `max_chars` | `INT` | 整数 |
| 必填 | `unload_after` | `BOOLEAN` | 布尔值 |
| 可选 | `subtitle_source` | `COMBO` | 下拉选项 |
| 可选 | `source_cues` | `STRING` | 文本 |
| 可选 | `speakers` | `BOOLEAN` | 布尔值 |
| 可选 | `num_speakers` | `INT` | 整数 |
| 可选 | `speaker_model` | `COMBO` | 下拉选项 |
| 可选 | `gap_fill_min_ms` | `INT` | 整数 |
| 可选 | `hotword_correction` | `BOOLEAN` | 布尔值 |
| 可选 | `merge_sentences` | `BOOLEAN` | 布尔值 |
| 可选 | `language_mismatch` | `COMBO` | 下拉选项 |
| 可选 | `job_id` | `STRING` | 文本 |
| 可选 | `request_options` | `STRING` | 文本 |
| 输出 1 | `字幕` | `SUBTITLES` | — |
| 输出 2 | `report_json` | `STRING` | 文本 |

<a name="node-6"></a>

### 语音检测（星鉴原版）

工作流标识 `SAVad`　·　菜单 `字幕识别`

```mermaid
flowchart LR
    N["语音检测 星鉴原版"]
    A["audio · AUDIO<br/>vad_model · COMBO<br/>unload_after · BOOLEAN"] -->|必填| N
    B["max_segment_ms · INT<br/>request_id · STRING"] -->|可选| N
    N -->|输出| Z["result_json · STRING"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `audio` | `AUDIO` | 音频 |
| 必填 | `vad_model` | `COMBO` | 下拉选项 |
| 必填 | `unload_after` | `BOOLEAN` | 布尔值 |
| 可选 | `max_segment_ms` | `INT` | 整数 |
| 可选 | `request_id` | `STRING` | 文本 |
| 输出 1 | `result_json` | `STRING` | 文本 |

可作为工作流执行终点。

[返回节点索引](../README.md#catalog)
