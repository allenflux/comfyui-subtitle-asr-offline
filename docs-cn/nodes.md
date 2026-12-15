# Subtitle ASR · 节点索引

[返回项目首页](../README.md) · [English](../docs-en/nodes.md)

按 ComfyUI 菜单分组。点击节点名查看接线图、参数和输出。导入 API 工作流时请使用 `class_type` 列中的标识。

接线图用实线表示必填输入和输出，虚线表示可选输入。每组最多画出四个端口，完整顺序见图下方的表格。

<a name="group-1"></a>

### 字幕识别

| 节点接线图 | 工作流 class_type | 必填 / 可选 | 输出类型 |
|:---|:---|---:|:---|
| [加载字幕条目（API cues）](ports-01.md#node-1) | `SubtitleLoadCues` | 2 / 1 | `SUBTITLES` |
| [字幕压制（星鉴原版）](ports-01.md#node-2) | `SARender` | 6 / 3 | `STRING` |
| [字幕结果打包（API JSON）](ports-01.md#node-3) | `SubtitleResult` | 3 / 1 | `STRING` |
| [字幕翻译（星鉴原版）](ports-01.md#node-4) | `SATranslate` | 4 / 5 | `SUBTITLE_TRANSLATIONS` |
| [字幕识别（星鉴原版）](ports-01.md#node-5) | `SASubtitleRecognize` | 17 / 11 | `SUBTITLES` · `STRING` |
| [语音检测（星鉴原版）](ports-01.md#node-6) | `SAVad` | 3 / 2 | `STRING` |
