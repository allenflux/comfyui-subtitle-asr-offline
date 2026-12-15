# Subtitle ASR · Node index

[Back to README](../README.en.md) · [简体中文](../docs-cn/nodes.md)

Nodes are grouped by ComfyUI menu. Select a node for its wiring diagram, parameters and outputs. Use the exact `class_type` in API workflows.

Solid lines indicate required inputs and outputs. Dashed lines indicate optional inputs. Diagrams show up to four ports per group. The tables list every port in order.

<a name="group-1"></a>

### 字幕识别

| Node | Workflow ID (class_type) | Required / optional | Outputs |
|:---|:---|---:|:---|
| [加载字幕条目（API cues）](ports-01.md#node-1) | `SubtitleLoadCues` | 2 / 1 | `SUBTITLES` |
| [字幕压制（星鉴原版）](ports-01.md#node-2) | `SARender` | 6 / 3 | `STRING` |
| [字幕结果打包（API JSON）](ports-01.md#node-3) | `SubtitleResult` | 3 / 1 | `STRING` |
| [字幕翻译（星鉴原版）](ports-01.md#node-4) | `SATranslate` | 4 / 5 | `SUBTITLE_TRANSLATIONS` |
| [字幕识别（星鉴原版）](ports-01.md#node-5) | `SASubtitleRecognize` | 17 / 11 | `SUBTITLES` · `STRING` |
| [语音检测（星鉴原版）](ports-01.md#node-6) | `SAVad` | 3 / 2 | `STRING` |
