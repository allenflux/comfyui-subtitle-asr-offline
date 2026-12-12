"""对接 API 的公共节点：加载 cues、结果打包（字段与时间单位按 API 文档），星鉴原版工作流二、一用。"""
import json
import os

import folder_paths

from . import api_format
from .subtitle_core import make_subtitles, to_srt

CATEGORY = "字幕识别"
SUBTITLES = "SUBTITLES"
TRANSLATIONS = "SUBTITLE_TRANSLATIONS"


class SubtitleLoadCues:
    """API 的 cues 数组 → 字幕（校验不过报 INVALID_REQUEST）。context 只作翻译语境，随字幕带给翻译节点。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cues_json": ("STRING", {"multiline": True, "default": "",
                                         "placeholder": '[{"cue_id":"c1","start_ms":0,"end_ms":1500,"text":"你好"}]'}),
                "source_language": ("STRING", {"default": "zh", "tooltip": "源语种，不限制、原样交给原版（接口文档列的是 zh / en / ja / th / vi / ko）"}),
            },
            "optional": {
                "context_json": ("STRING", {"multiline": True, "default": "",
                                            "tooltip": "只作语境、不翻译的条目：[{start_ms,end_ms,text,speaker_id?}]"}),
            },
        }

    RETURN_TYPES = (SUBTITLES,)
    RETURN_NAMES = ("字幕",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, cues_json, source_language, context_json=""):
        lang = api_format.check_source(source_language)
        items = api_format.parse_cues(cues_json)
        ctx = api_format.parse_context(context_json)
        return (make_subtitles(items, lang, {"source": "cues", "ext_context": ctx}),)


class SubtitleResult:
    """打包成 API 结果 JSON，并保存结果 JSON + 各语种 SRT。
    mode=subtitle：{source, counts, translations, stats, model_version}（音视频转字幕）
    mode=translate：{counts, effective, results, stats, model_version}（字幕翻译）
    task_id / request_id / status 由网关补。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "subtitles": (SUBTITLES,),
                "mode": (["subtitle", "translate"], {"default": "subtitle"}),
                "filename_prefix": ("STRING", {"default": "subtitle/result"}),
            },
            "optional": {
                "translations": (TRANSLATIONS,),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result_json",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def run(self, subtitles, mode, filename_prefix, translations=None):
        by_lang = (translations or {}).get("by_lang", {})
        # 识别总耗时 + 原版整个并行翻译任务的 wall time，不再累加各语种耗时。
        elapsed = (subtitles.get("meta") or {}).get("timing_s", {}).get("total", 0)
        elapsed += (translations or {}).get("upstream", {}).get("stats", {}).get("elapsed_s", 0)
        if mode == "subtitle":
            result = api_format.subtitle_result(subtitles, by_lang, elapsed * 1000)
        else:
            eff = (translations or {}).get("effective", {"glossary": False, "reference": False, "fit_duration": False,
                                                         "speech_rates": False})
            result = api_format.translate_result(subtitles, by_lang, eff, elapsed * 1000)
        text = json.dumps(result, ensure_ascii=False)

        full_dir, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        base = f"{name}_{counter:05}_"
        files = []

        def save(fname: str, content: str):
            with open(os.path.join(full_dir, fname), "w", encoding="utf-8") as f:
                f.write(content)
            files.append({"filename": fname, "subfolder": subfolder, "type": "output"})

        save(base + ".json", json.dumps(result, ensure_ascii=False, indent=1))
        if all(it.get("start") is not None and it.get("end") is not None for it in subtitles["items"]):
            save(base + f"{subtitles.get('lang', 'zh')}.srt", to_srt(subtitles))
        for lang, s in by_lang.items():
            srt_subs = {**s, "items": [{**it, "text": it.get("text") or ""} for it in s["items"]]}
            if all(it.get("start") is not None and it.get("end") is not None for it in srt_subs["items"]):
                save(base + f"{lang}.srt", to_srt(srt_subs))
        return {"ui": {"text": [text], "files": files}, "result": (text,)}


NODE_CLASS_MAPPINGS = {
    "SubtitleLoadCues": SubtitleLoadCues,
    "SubtitleResult": SubtitleResult,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SubtitleLoadCues": "加载字幕条目（API cues）",
    "SubtitleResult": "字幕结果打包（API JSON）",
}
