# Subtitle ASR · Node reference

[Node index](nodes.md)

| Node | Workflow ID (class_type) | Required / optional | Outputs |
|:---|:---|---:|:---|
| [加载字幕条目（API cues）](#node-1) | `SubtitleLoadCues` | 2 / 1 | `SUBTITLES` |
| [字幕压制（星鉴原版）](#node-2) | `SARender` | 6 / 3 | `STRING` |
| [字幕结果打包（API JSON）](#node-3) | `SubtitleResult` | 3 / 1 | `STRING` |
| [字幕翻译（星鉴原版）](#node-4) | `SATranslate` | 4 / 5 | `SUBTITLE_TRANSLATIONS` |
| [字幕识别（星鉴原版）](#node-5) | `SASubtitleRecognize` | 17 / 11 | `SUBTITLES` · `STRING` |
| [语音检测（星鉴原版）](#node-6) | `SAVad` | 3 / 2 | `STRING` |

<a name="node-1"></a>

### 加载字幕条目（API cues）

Workflow ID `SubtitleLoadCues` · Menu `字幕识别`

![加载字幕条目（API cues） · wiring diagram](../docs-cn/art/node-001.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `cues_json` | `STRING` | Text |
| Required | `source_language` | `STRING` | Text |
| Optional | `context_json` | `STRING` | Text |
| Output 1 | `字幕` | `SUBTITLES` | — |

<a name="node-2"></a>

### 字幕压制（星鉴原版）

Workflow ID `SARender` · Menu `字幕识别`

![字幕压制（星鉴原版） · wiring diagram](../docs-cn/art/node-002.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `video_url` | `STRING` | Text |
| Required | `cues_json` | `STRING` | Text |
| Required | `font_size` | `COMBO` | Dropdown |
| Required | `font` | `COMBO` | Dropdown |
| Required | `cover_mode` | `COMBO` | Dropdown |
| Required | `filename_prefix` | `STRING` | Text |
| Optional | `cover_region` | `STRING` | Text |
| Optional | `job_id` | `STRING` | Text |
| Optional | `cover_source_job_id` | `STRING` | Text |
| Output 1 | `result_json` | `STRING` | Text |

This node can serve as a workflow output.

<a name="node-3"></a>

### 字幕结果打包（API JSON）

Workflow ID `SubtitleResult` · Menu `字幕识别`

![字幕结果打包（API JSON） · wiring diagram](../docs-cn/art/node-003.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `subtitles` | `SUBTITLES` | — |
| Required | `mode` | `COMBO` | `subtitle` / `translate` |
| Required | `filename_prefix` | `STRING` | Text |
| Optional | `translations` | `SUBTITLE_TRANSLATIONS` | — |
| Output 1 | `result_json` | `STRING` | Text |

This node can serve as a workflow output.

<a name="node-4"></a>

### 字幕翻译（星鉴原版）

Workflow ID `SATranslate` · Menu `字幕识别`

![字幕翻译（星鉴原版） · wiring diagram](../docs-cn/art/node-004.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `subtitles` | `SUBTITLES` | — |
| Required | `target_languages` | `STRING` | Text |
| Required | `mt_model` | `COMBO` | Dropdown |
| Required | `unload_after` | `BOOLEAN` | Boolean |
| Optional | `glossary` | `STRING` | Text |
| Optional | `reference` | `STRING` | Text |
| Optional | `fit_duration` | `BOOLEAN` | Boolean |
| Optional | `speech_rates` | `STRING` | Text |
| Optional | `job_id` | `STRING` | Text |
| Output 1 | `译文` | `SUBTITLE_TRANSLATIONS` | — |

<a name="node-5"></a>

### 字幕识别（星鉴原版）

Workflow ID `SASubtitleRecognize` · Menu `字幕识别`

![字幕识别（星鉴原版） · wiring diagram](../docs-cn/art/node-005.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `url` | `STRING` | Text |
| Required | `media_type` | `COMBO` | Dropdown |
| Required | `source_language` | `STRING` | Text |
| Required | `hotwords` | `STRING` | Text |
| Required | `asr_model` | `COMBO` | Dropdown |
| Required | `vad_model` | `COMBO` | Dropdown |
| Required | `aligner_model` | `COMBO` | Dropdown |
| Required | `skip_silence` | `BOOLEAN` | Boolean |
| Required | `silence_threshold` | `STRING` | Text |
| Required | `min_silence_s` | `FLOAT` | Float |
| Required | `speech_pad_ms` | `INT` | Integer |
| Required | `min_speech_ms` | `INT` | Integer |
| Required | `merge_gap_ms` | `INT` | Integer |
| Required | `max_cue_duration_ms` | `INT` | Integer |
| Required | `max_cue_gap_ms` | `INT` | Integer |
| Required | `max_chars` | `INT` | Integer |
| Required | `unload_after` | `BOOLEAN` | Boolean |
| Optional | `subtitle_source` | `COMBO` | Dropdown |
| Optional | `source_cues` | `STRING` | Text |
| Optional | `speakers` | `BOOLEAN` | Boolean |
| Optional | `num_speakers` | `INT` | Integer |
| Optional | `speaker_model` | `COMBO` | Dropdown |
| Optional | `gap_fill_min_ms` | `INT` | Integer |
| Optional | `hotword_correction` | `BOOLEAN` | Boolean |
| Optional | `merge_sentences` | `BOOLEAN` | Boolean |
| Optional | `language_mismatch` | `COMBO` | Dropdown |
| Optional | `job_id` | `STRING` | Text |
| Optional | `request_options` | `STRING` | Text |
| Output 1 | `字幕` | `SUBTITLES` | — |
| Output 2 | `report_json` | `STRING` | Text |

<a name="node-6"></a>

### 语音检测（星鉴原版）

Workflow ID `SAVad` · Menu `字幕识别`

![语音检测（星鉴原版） · wiring diagram](../docs-cn/art/node-006.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `audio` | `AUDIO` | Audio |
| Required | `vad_model` | `COMBO` | Dropdown |
| Required | `unload_after` | `BOOLEAN` | Boolean |
| Optional | `max_segment_ms` | `INT` | Integer |
| Optional | `request_id` | `STRING` | Text |
| Output 1 | `result_json` | `STRING` | Text |

This node can serve as a workflow output.

[Node index](nodes.md)
