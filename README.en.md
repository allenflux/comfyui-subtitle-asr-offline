# Subtitle ASR

[简体中文](README.md) · English

## About

Transcribe dialogue into timed captions, translate it, and render subtitles onto video. Existing cues can enter the workflow at the translation stage.

**Features**

- Voice activity detection and word-level timestamps
- Recognition hints for names and terms with `hotwords`
- Independent limits on subtitle length and duration

<details>
<summary>Supported options for common parameters</summary>

- [字幕结果打包（API JSON）](docs-en/ports-01.md#node-3) · `mode`  
  `subtitle` · `translate`

</details>

<a name="catalog"></a>

[Browse all 6 nodes and wiring diagrams](docs-en/nodes.md)

## Examples

<details>
<summary>Create bilingual subtitles from dialogue</summary>

1. Load a video with dialogue.
2. Transcribe speech into timed captions.
3. Translate into the target language.
4. Export the original and translated captions.

Nodes · [字幕识别（星鉴原版）](docs-en/ports-01.md#node-5) · [字幕翻译（星鉴原版）](docs-en/ports-01.md#node-4) · [字幕结果打包（API JSON）](docs-en/ports-01.md#node-3)

![Create bilingual subtitles from dialogue (Chinese diagram)](docs-cn/art/workflow.svg)

![字幕识别（星鉴原版） wiring diagram](docs-cn/art/node-005.svg)

</details>

<details>
<summary>Import a timed caption</summary>

The `cues_json` field supplies the English cue `c1` with timestamps from `0` to `1500` milliseconds.

Example node · [加载字幕条目（API cues）](docs-en/ports-01.md#node-1)

![Import a timed caption](docs-cn/art/node-001.svg)

</details>

## ComfyUI workflow

[Import a timed caption · API JSON](https://github.com/allenflux/comfyui-workflow-checks/blob/main/workflows/156-subtitle-cues.json)

The preview should contain `check-caption-156`.

<a name="install"></a>

## Installation

Install [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and `comfy-cli`, then configure the CLI to use the registry that hosts this version.

```bash
comfy node install comfyui-subtitle-asr-offline@1.0.4 --mode local --no-deps --exit-on-fail
```

`--no-deps` skips dependency installation. The package uses the libraries in the image and the bundle. Restart ComfyUI, double-click the canvas and search for `字幕识别（星鉴原版）`.

Reference environment · Linux x86_64 · Python 3.12 · ComfyUI 0.48.1

---

[Packaging](PACKAGING.md) · [Original documentation](README.md#original)
