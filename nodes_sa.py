"""星鉴 sa-subtitle 原版流程的节点（模型、参数、逻辑同原版；原文件在 sa_vendor/，进程内运行方式见 sa_runtime.py）。

- 字幕识别（星鉴原版）：原版 /v1/subtitle/jobs，只出源字幕（target_languages=[]，同星鉴的调用方式）。
  视频：字幕轨 → 画面硬字幕 OCR → 语音识别，字幕按语音对齐并用识别补空档；音频：语音识别。可选区分说话人。
- 字幕翻译（星鉴原版）：原版 /v1/subtitle/translations（20 条/1400 字分块、标签提示词、重试/对半拆、残留原文重翻、
  术语表、角色关系与场景）。
- 字幕压制（星鉴原版）：原版 /v1/subtitle/renders（ASS 字幕 + ffmpeg/libass 重编码，可先裁掉或盖住原字幕）。
- 语音检测（星鉴原版）：原版 /v1/subtitle/vad，只返回人声时间段。
识别、翻译的输出与本包其他节点同结构，接「字幕结果打包（API JSON）」出接口结果；压制节点自己出结果 JSON 和成片；语音检测只出原版 JSON。
"""
import json
import logging
import os
import tempfile
from pathlib import Path

import folder_paths

from . import api_format, model_paths, sa_bridge, sa_runtime
from .nodes_api import CATEGORY, SUBTITLES, TRANSLATIONS

logger = logging.getLogger("sa_subtitle")

_GB = 1024 ** 3


def _runtime_env(free_vram: bool = True):
    import comfy.model_management as mm
    device = mm.get_torch_device()
    if free_vram:
        mm.free_memory(8 * _GB, device)  # 给 ComfyUI 管理的其他模型腾显存
    return os.path.join(folder_paths.get_temp_directory(), "sa_subtitle"), str(device)


def _gguf_path(name: str) -> str:
    return sa_bridge.pick_gguf(model_paths.resolve("sa_mt", name))


def _speaker_path(name: str) -> str:
    """声纹模型目录。缺了照原版：任务不失败、字幕不带说话人（report 里 speakers.status=unavailable），这里只记日志。"""
    try:
        return model_paths.resolve("sa_speaker", name)
    except FileNotFoundError as exc:
        logger.warning("%s", exc)
        return os.path.join(folder_paths.get_folder_paths("ASR")[0], name)


def _source_cues(text: str, cloud):
    """JSON 原样传；SRT 文本由原版解析器读取。"""
    if not text or not text.strip():
        return []
    if text.lstrip().startswith("["):
        return api_format._load_json(text, "source_cues", [])
    with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        cues = cloud.parse_srt(Path(f.name))
    return [{"start_ms": cloud.srt_ms(c.start), "end_ms": cloud.srt_ms(c.end), "text": c.text}
            for c in cues]


class SASubtitleRecognize:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"default": "", "tooltip": "音视频 HTTP(S) 链接（原版只收 http/https）"}),
                "media_type": (["video_url", "audio_url"], {"default": "video_url",
                               "tooltip": "video_url：先找字幕轨/画面字幕，没有再语音识别；audio_url：直接语音识别"}),
                "source_language": ("STRING", {"default": "ja",
                    "tooltip": "auto 先探测前段人声，再按 zh-CN / en / ja / ko 识别、对齐和翻译，粤语归 zh-CN。"
                               "检出其他语种、无法确定语种或无音轨时失败。"}),
                "hotwords": ("STRING", {"multiline": True, "default": "",
                                        "tooltip": "JSON 数组或逗号/换行分隔；处理规则由原版决定"}),
                "asr_model": (model_paths.options("sa_asr", include="panshi-asr"),),
                "vad_model": (model_paths.options("sa_vad", include="panshi-vad"),),
                "aligner_model": (model_paths.options("sa_aligner", include="panshi-align"),),
                "skip_silence": ("BOOLEAN", {"default": True}),
                "silence_threshold": ("STRING", {"default": "-40dB", "tooltip": "静音检测阈值（只在 VAD 失败后用）"}),
                "min_silence_s": ("FLOAT", {"default": 0.8, "step": 0.1}),
                "speech_pad_ms": ("INT", {"default": 250}),
                "min_speech_ms": ("INT", {"default": 350}),
                "merge_gap_ms": ("INT", {"default": 3000}),
                "max_cue_duration_ms": ("INT", {"default": 7000}),
                "max_cue_gap_ms": ("INT", {"default": 400}),
                "max_chars": ("INT", {"default": 38}),
                "unload_after": ("BOOLEAN", {"default": True, "tooltip": "跑完卸载模型、释放显存"}),
            },
            # 新字段放 optional：旧版工作流 JSON 不带它们也能跑（取原版默认值）
            "optional": {
                "subtitle_source": (["auto", "subtitle_track", "ocr", "asr"], {
                    "default": "auto",
                    "tooltip": "视频字幕去哪找：auto 字幕轨→画面字幕→识别；subtitle_track 只找字幕轨；ocr 只读画面；"
                               "asr 直接识别。subtitle_track / ocr 只能配 video_url；给了 source_cues 只能 auto"}),
                "source_cues": ("STRING", {"multiline": True, "default": "",
                                           "tooltip": "调用方已有的源字幕：JSON 数组 [{start_ms, end_ms, text}] 或 SRT 文本。"
                                                      "文字和断句照用，时间按语音对齐，漏的台词用识别补"}),
                "speakers": ("BOOLEAN", {"default": False,
                    "tooltip": "区分说话人（PanShi-Speaker-1.0，CPU）：每条带 speaker_id。"
                               "开启后原版默认按条聚类（per_cue）；diagnostics、merge_short 用 request_options 的 speakers 对象覆盖"}),
                "num_speakers": ("INT", {"default": 0, "tooltip": "说话人数，0 = 自动判断"}),
                "speaker_model": (model_paths.options("sa_speaker", include="panshi-speaker"),),
                "gap_fill_min_ms": ("INT", {"default": 1500,
                                            "tooltip": "VAD 段之间不短于这么长的空档也送识别（音乐大时 VAD 漏掉的台词）；0 = 关"}),
                "hotword_correction": ("BOOLEAN", {"default": True,
                    "tooltip": "识别后按同音/近音热词纠正文字，时间不变（原版默认开）"}),
                "merge_sentences": ("BOOLEAN", {"default": False,
                    "tooltip": "按原版 continues_next 分数合并疑似断开的 ASR 句子，默认关"}),
                "language_mismatch": (["flag", "redo", "fail"], {"default": "flag",
                    "tooltip": "检测语种与请求不符：flag 标记；redo 按检测语种重识别；fail 报错"}),
                "job_id": ("STRING", {"default": "", "tooltip": "原版任务 ID：32 位小写十六进制；留空生成，同 ID 复用原任务"}),
                "request_options": ("STRING", {"default": "", "multiline": True,
                    "tooltip": "原版 SubtitleJobRequest 的其他字段（JSON 对象）；给出的字段覆盖同名控件值"}),
            },
        }

    RETURN_TYPES = (SUBTITLES, "STRING")
    RETURN_NAMES = ("字幕", "report_json")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, url, media_type, source_language, hotwords, asr_model, vad_model, aligner_model, skip_silence,
            silence_threshold, min_silence_s, speech_pad_ms, min_speech_ms, merge_gap_ms, max_cue_duration_ms,
            max_cue_gap_ms, max_chars, unload_after, subtitle_source="auto", source_cues="", speakers=False,
            num_speakers=0, speaker_model="PanShi-Speaker-1.0", gap_fill_min_ms=1500,
            hotword_correction=True, merge_sentences=False, language_mismatch="flag", job_id="", request_options=""):
        lang = api_format.check_source(source_language)
        # 原版所有任务固定用 PanShi-ASR-2.0 + VAD 切段 + 对齐（stt_model / vad / align 收了也不用），这里不再给开关
        fields = {
            media_type: url, "source_language": lang, "target_languages": [],
            "subtitle_source": subtitle_source, "job_id": job_id or None,
            "speakers": {"enabled": bool(speakers), "num_speakers": num_speakers or None},
            "hotwords": api_format.parse_hotwords(hotwords),
            "skip_silence": skip_silence, "silence_threshold": silence_threshold, "min_silence_s": min_silence_s,
            "speech_pad_ms": speech_pad_ms, "min_speech_ms": min_speech_ms, "merge_gap_ms": merge_gap_ms,
            "max_cue_duration_ms": max_cue_duration_ms, "max_cue_gap_ms": max_cue_gap_ms, "max_chars": max_chars,
            "gap_fill_min_ms": gap_fill_min_ms,
            "hotword_correction": hotword_correction, "merge_sentences": merge_sentences,
            "language_mismatch": language_mismatch,
        }
        root, device = _runtime_env()
        mods = sa_runtime.prepare(root, device, asr=model_paths.resolve("sa_asr", asr_model),
                                  vad=model_paths.resolve("sa_vad", vad_model),
                                  aligner=model_paths.resolve("sa_aligner", aligner_model),
                                  speaker=_speaker_path(speaker_model) if speakers else "")
        fields["source_cues"] = _source_cues(source_cues, mods.cloud)
        fields.update(api_format._load_json(request_options, "request_options", {}))
        try:
            cues, report = sa_runtime.run_subtitle_job(mods, fields)
        finally:
            if unload_after:
                sa_runtime.unload_all()
        return (sa_bridge.subtitles_from_job(cues, report, lang), json.dumps(report, ensure_ascii=False))


class SATranslate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "subtitles": (SUBTITLES,),
                "target_languages": ("STRING", {"default": "en,ja",
                                                "tooltip": "逗号分隔或 JSON 数组；不能为空。原版支持 en ja ko fr th vi hi zh-CN zh-TW"}),
                "mt_model": (model_paths.options("sa_mt", include="panshi-mt"),
                             {"tooltip": "models/LLM 下的翻译模型目录（模型包里的 PanShi-MT-1.0，内含同名 .gguf）"}),
                "unload_after": ("BOOLEAN", {"default": True, "tooltip": "跑完卸载模型、释放显存"}),
            },
            "optional": {
                "glossary": ("STRING", {"multiline": True, "default": "",
                                        "tooltip": "术语表：{version, entries:[{zh, en?, ja?, aliases?, type?}]}；"
                                                   "type 原版只认 person / place / sect / phrase"}),
                "reference": ("STRING", {"multiline": True, "default": "",
                                         "tooltip": "角色关系与场景：{relations:[{speaker_id, listener_id, address, register}], scene}"}),
                "fit_duration": ("BOOLEAN", {"default": False,
                                             "tooltip": "配音用：每条译文要能在「这条开始到下一条开始」的时间里说完，超长的交给对话模型"
                                                        "（星鉴的 PanShi-Audit1.0-27B）改短；连着说的短句并成一句配。"
                                                        "结果带 max_chars、shortened、dub_line 和 dub_lines"}),
                "speech_rates": ("STRING", {"multiline": True, "default": "",
                                            "tooltip": 'fit_duration 时可选，配音声音的语速：{"en": {"*": {"ms_per_char": 98, '
                                                       '"fixed_ms": 1000}}}，按语种、speaker_id（"*" 为其余）给每字毫秒、'
                                                       "每句另加毫秒；留空按语种估计值"}),
                "job_id": ("STRING", {"default": "", "tooltip": "原版翻译任务 ID，留空生成；同 ID 复用原任务"}),
            },
        }

    RETURN_TYPES = (TRANSLATIONS,)
    RETURN_NAMES = ("译文",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, subtitles, target_languages, mt_model, unload_after, glossary="", reference="", fit_duration=False,
            speech_rates="", job_id=""):
        if fit_duration and not os.environ.get("REWRITE_BASE_URL", "").strip():
            raise ValueError(
                "[comfyui-subtitle-asr] 开启 `fit_duration=True` 失败：缺少必填环境变量 `REWRITE_BASE_URL`"
                "（原内置 `rewrite_model.env` 中的内网 IP 与密钥已脱敏移除）。"
                "请在运行环境中配置 `REWRITE_BASE_URL=http://<host>:<port>`（不带 `/v1`）"
                "及 `REWRITE_API_KEY`（如服务需要鉴权）后重试；若不需要按配音时长改短译文，请关闭 `fit_duration`。"
            )
        targets = sa_bridge.parse_languages(target_languages)
        out = {"targets": targets, "by_lang": {},
               "effective": {"glossary": False, "reference": False, "fit_duration": bool(fit_duration),
                             "speech_rates": False}}
        terms = sa_bridge.glossary_terms(glossary, targets, subtitles.get("lang", "zh"))
        ref = sa_bridge.reference_payload(reference)
        rates = sa_bridge.speech_rates_payload(speech_rates)
        items, by_id = sa_bridge.translation_items(subtitles)
        root, device = _runtime_env()
        mods = sa_runtime.prepare(root, device, gguf=_gguf_path(mt_model))
        try:
            status = sa_runtime.run_translation(mods, subtitles.get("lang", "zh"), targets, items, terms, ref,
                                                       _progress(), fit_duration=bool(fit_duration),
                                                       speech_rates=rates, job_id=job_id or None, adapter_items=by_id)
        finally:
            if unload_after:
                sa_runtime.unload_all()
        out["effective"] = {"glossary": status["glossary_terms"] > 0,
                            "reference": status["reference_used"], "fit_duration": status["fit_duration"],
                            "speech_rates": status["speech_rates"]}
        out["upstream"] = status
        out["by_lang"] = sa_bridge.translations_from_job(status, sa_runtime.translation_item_map(mods, status))
        return (out,)


class SAVad:
    """检测上游 AUDIO。下载由工作流里的 Audio Cached 负责。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "vad_model": (model_paths.options("sa_vad", include="panshi-vad"),),
                "unload_after": ("BOOLEAN", {"default": True, "tooltip": "跑完卸载模型、释放显存"}),
            },
            "optional": {
                "max_segment_ms": ("INT", {"default": 15000, "min": 1000,
                    "tooltip": "单段上限（毫秒），默认 15000"}),
                "request_id": ("STRING", {"default": "", "tooltip": "调用方自己的标识，原样回带"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result_json",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def run(self, audio, vad_model, unload_after=True, max_segment_ms=15000, request_id=""):
        root, device = _runtime_env()
        mods = sa_runtime.prepare(root, device, vad=model_paths.resolve("sa_vad", vad_model))
        try:
            body = sa_runtime.run_vad(mods, audio=audio, max_segment_ms=max_segment_ms,
                                      request_id=request_id)
        finally:
            if unload_after:
                sa_runtime.unload_all()
        text = json.dumps(body, ensure_ascii=False)
        return {"ui": {"text": [text]}, "result": (text,)}


class SARender:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_url": ("STRING", {"default": "", "tooltip": "要压字幕的视频 HTTP(S) 链接（上限 2GB）"}),
                "cues_json": ("STRING", {"multiline": True, "default": "",
                                         "placeholder": '[{"start_ms":12300,"end_ms":14000,"text":"译文","top_text":"原文，可选"}]',
                                         "tooltip": "1–3000 条；top_text 可选，双语时在上面小一号显示"}),
                "font_size": (["small", "medium", "large"], {"default": "medium"}),
                "font": (["sans", "serif"], {"default": "sans",
                         "tooltip": "sans：Noto Sans CJK；serif：Noto Serif CJK（字体放 models/fonts/NotoCJK）"}),
                "cover_mode": (["none", "crop_pad", "crop_scale", "band"], {"default": "none",
                               "tooltip": "原字幕怎么处理：none 不盖；crop_pad 从原字幕行裁到较近的画面边、补黑边；"
                                          "crop_scale 同样裁掉后按原比例放大回原尺寸（要裁超过 40% 不裁）；band 模糊后再盖深色底带"}),
                "filename_prefix": ("STRING", {"default": "subtitle_render/render"}),
            },
            "optional": {
                "cover_region": ("STRING", {"default": "",
                                            "tooltip": '盖哪里：{"top":0.82,"bottom":0.95}（占画面高度比例）；留空自动按画面字幕位置认'}),
                "job_id": ("STRING", {"default": "", "tooltip": "原版压制任务 ID，留空生成；同 ID 复用原任务"}),
                "cover_source_job_id": ("STRING", {"default": "", "tooltip": "原版字幕任务 ID，用其 OCR 字幕区域定位遮盖位置"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result_json",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def run(self, video_url, cues_json, font_size, font, cover_mode, filename_prefix, cover_region="", job_id="", cover_source_job_id=""):
        cues = api_format._load_json(cues_json, "cues_json", None)
        region = api_format._load_json(cover_region, "cover_region", None)
        fields = {"job_id": job_id or None, "video_url": video_url, "cues": cues if cues is not None else [],
                  "style": {"font_size": font_size, "font": font},
                  "cover": {"mode": cover_mode, "region": region, "source_job_id": cover_source_job_id or None}}
        root, device = _runtime_env(free_vram=False)  # 压制只用 CPU（ffmpeg 与读画面字幕）
        mods = sa_runtime.prepare(root, device)
        try:
            fonts_dir = model_paths.resolve("sa_fonts", "NotoCJK")
        except FileNotFoundError:
            fonts_dir = os.path.join(folder_paths.get_folder_paths("fonts")[0], "NotoCJK")
        fontconfig_file = sa_runtime.font_config(root, fonts_dir)

        full_dir, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        fname = f"{name}_{counter:05}_.mp4"
        status = sa_runtime.run_render(mods, fields, os.path.join(full_dir, fname), fontconfig_file)
        video = {"filename": fname, "subfolder": subfolder, "type": "output"}
        # 原版状态完整保留；video 是 ComfyUI output 文件定位，原版 video_url 仅是服务相对路由。
        result = dict(status)
        result["video"] = video
        text = json.dumps(result, ensure_ascii=False)
        # 与 VHS / VideoCrypt 的视频输出字段一致；只返回一次，避免重复上传。
        preview = {**video, "format": "video/h264-mp4"}
        return {"ui": {"text": [text], "gifs": [preview]}, "result": (text,)}


def _progress():
    """读取原版任务进度更新 ComfyUI；轮询允许跳过中间帧。"""
    import comfy.model_management as mm
    import comfy.utils
    state = {}

    def on_block(done: int, total: int):
        mm.throw_exception_if_processing_interrupted()
        if "pbar" not in state:
            state["pbar"] = comfy.utils.ProgressBar(max(1, total))
        state["pbar"].update_absolute(done, total)

    return on_block


NODE_CLASS_MAPPINGS = {
    "SASubtitleRecognize": SASubtitleRecognize,
    "SATranslate": SATranslate,
    "SARender": SARender,
    "SAVad": SAVad,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SASubtitleRecognize": "字幕识别（星鉴原版）",
    "SATranslate": "字幕翻译（星鉴原版）",
    "SARender": "字幕压制（星鉴原版）",
    "SAVad": "语音检测（星鉴原版）",
}
