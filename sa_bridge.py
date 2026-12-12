"""星鉴原版流程 ↔ 本节点包数据结构的转换（纯逻辑，不依赖 GPU / fastapi，可单测）。

- Ollama 的提示词模板与停止词直接从原版 mt.Modelfile 读出，采样参数按 Ollama 的取值映射到 llama.cpp。
- 原版字幕任务的 cues.json / 翻译结果 → 本包的字幕（SUBTITLES）/ 译文（SUBTITLE_TRANSLATIONS）结构，
  结果打包节点不用改就能出 API JSON。
"""
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from .api_format import InvalidRequest, _load_json, parse_reference
    from .subtitle_core import make_subtitles
except ImportError:  # 单测时作为顶层模块导入
    from api_format import InvalidRequest, _load_json, parse_reference
    from subtitle_core import make_subtitles

VENDOR_DIR = Path(__file__).with_name("sa_vendor")
UPSTREAM_COMMIT = "143ffea7209a4b9cfd1b7d4a950d766236fc9a1f"
MODEL_VERSION = f"sa-subtitle-{UPSTREAM_COMMIT[:7]}"
# 原版模型权重单独交付（模型包镜像，只有文件），各模型目录名同包内：PanShi-ASR-2.0 / PanShi-VAD-1.0 / PanShi-Align-1.0 /
# PanShi-MT-1.0；区分说话人的 PanShi-Speaker-1.0 是同一仓库的另一个标签
MODEL_PACKAGE = os.environ.get("SUBTITLE_MODEL_PACKAGE", "panshi-subtitle-models:2.0")
SPEAKER_PACKAGE = os.environ.get("SUBTITLE_SPEAKER_PACKAGE", "panshi-subtitle-models:2.0-speaker-1.0")
# Ollama 未显式给出的采样参数取它自己的默认值（api.DefaultOptions），原版请求里显式给了的以请求为准
OLLAMA_DEFAULTS = {
    "num_ctx": 4096, "num_batch": 512, "num_gpu": -1, "num_predict": -1, "temperature": 0.8, "top_k": 40,
    "top_p": 0.9, "min_p": 0.0, "typical_p": 1.0, "repeat_last_n": 64, "repeat_penalty": 1.1,
    "presence_penalty": 0.0, "frequency_penalty": 0.0,
}


# --------------------------------------------------------------------------- #
# Modelfile → 提示词
# --------------------------------------------------------------------------- #
def parse_modelfile(text: str) -> Tuple[str, List[str]]:
    """取 TEMPLATE 与 PARAMETER stop（原版 mt.Modelfile 只有这两类）。"""
    m = re.search(r'TEMPLATE\s+"""(.*?)"""', text, flags=re.S)
    if not m:
        raise ValueError("Modelfile 里没有 TEMPLATE")
    stops = [json.loads(s) for s in re.findall(r'^PARAMETER\s+stop\s+(".*")\s*$', text, flags=re.M)]
    return m.group(1), stops


def load_modelfile() -> Tuple[str, List[str]]:
    return parse_modelfile((VENDOR_DIR / "mt.Modelfile").read_text(encoding="utf-8"))


def pick_gguf(folder: str) -> str:
    """翻译模型目录 → GGUF 文件：优先与目录同名的（模型包里是 PanShi-MT-1.0/PanShi-MT-1.0.gguf），否则目录里唯一的 .gguf。"""
    path = Path(folder)
    same = path / f"{path.name}.gguf"
    if same.is_file():
        return str(same)
    found = sorted(path.glob("*.gguf")) if path.is_dir() else []
    if len(found) == 1:
        return str(found[0])
    raise FileNotFoundError(
        f"{folder} 里{'有多个' if found else '没有'} .gguf，应只放模型包里的 {path.name}.gguf（模型包 {MODEL_PACKAGE}）")


def render_generate_prompt(template: str, prompt: str, system: str = "") -> str:
    """按 Ollama /api/generate 的方式渲染：{{ .Response }} 及其后的内容在生成时不拼进提示词。"""
    head = template.split("{{ .Response }}", 1)[0]

    def block(field: str, value: str, s: str) -> str:
        pat = r"\{\{ if \." + field + r" \}\}(.*?)\{\{ end \}\}"
        return re.sub(pat, lambda m: m.group(1).replace("{{ ." + field + " }}", value) if value else "", s, flags=re.S)

    return block("Prompt", prompt, block("System", system, head))


def llama_options(options: Dict) -> Tuple[Dict, Dict]:
    """Ollama options → (llama.cpp 加载参数, create_completion 采样参数)。"""
    o = {**OLLAMA_DEFAULTS, **{k: v for k, v in (options or {}).items() if v is not None}}
    load = {
        "n_ctx": int(o["num_ctx"]),
        "n_batch": int(o["num_batch"]),
        "n_gpu_layers": -1 if int(o["num_gpu"]) < 0 or int(o["num_gpu"]) >= 999 else int(o["num_gpu"]),
        "last_n_tokens_size": int(o["repeat_last_n"]),
    }
    sample = {
        "max_tokens": int(o["num_predict"]) if int(o["num_predict"]) > 0 else None,
        "temperature": float(o["temperature"]), "top_k": int(o["top_k"]), "top_p": float(o["top_p"]),
        "min_p": float(o["min_p"]), "typical_p": float(o["typical_p"]), "repeat_penalty": float(o["repeat_penalty"]),
        "presence_penalty": float(o["presence_penalty"]), "frequency_penalty": float(o["frequency_penalty"]),
    }
    return load, sample


def ollama_response(model: str, text: str, finish_reason: str, prompt_tokens: int, eval_tokens: int,
                    total_ns: int, prompt_ns: int) -> Dict:
    """/api/generate 非流式返回体（原版只读 response / *_count / *_duration / done_reason）。"""
    return {
        "model": model, "response": text, "done": True,
        "done_reason": "length" if finish_reason == "length" else "stop",
        "total_duration": total_ns, "load_duration": 0,
        "prompt_eval_count": prompt_tokens, "prompt_eval_duration": prompt_ns,
        "eval_count": eval_tokens, "eval_duration": max(0, total_ns - prompt_ns),
    }


# --------------------------------------------------------------------------- #
# 请求字段
# --------------------------------------------------------------------------- #
def parse_languages(text: str) -> List[str]:
    """target_languages：JSON 数组或逗号/换行分隔；留空 = 不翻译。校验交给原版 translation_request_error。"""
    raw = (text or "").strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            items = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InvalidRequest(f"target_languages 不是合法 JSON：{exc}") from exc
        if not isinstance(items, list):
            raise InvalidRequest("target_languages 必须是数组")
    else:
        items = re.split(r"[,，\s]+", raw)
    return items


def glossary_terms(text: str, targets: List[str], source: str = "zh") -> List[Dict]:
    """glossary → 原版术语表 [{source, aliases, targets{语种: 译法}, type}]。
    接口文档格式 {version, entries:[{zh, en?, ja?, aliases?, type?}]} 按目标语种转换。原词优先取源语种对应键；
    精确键缺失、为 null 或空串时，只在简体中文 zh 与 zh-CN 之间回退。JSON 数组按原版格式原样传。
    type 原版只认 person / place / sect / phrase（不填则按 retranslate 默认），其余由原版校验报错。"""
    raw = (text or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InvalidRequest(f"glossary 不是合法 JSON：{exc.msg}（第 {exc.pos} 字符）") from exc
    if isinstance(data, list):
        return data
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise InvalidRequest("glossary 应为 {version, entries:[...]}（或原版格式的数组）")
    terms = []
    for ent in data["entries"]:
        if not isinstance(ent, dict):
            terms.append(ent)  # 由上游模型校验
            continue
        term = {"targets": {lang: ent[lang] for lang in targets if lang in ent},
                **{k: ent[k] for k in ("aliases", "type", "retranslate") if k in ent}}
        source_value = ent.get(source)
        if source_value not in (None, ""):
            term["source"] = source_value
        elif source == "zh-CN" and "zh" in ent:
            term["source"] = ent["zh"]
        elif source == "zh" and "zh-CN" in ent:
            term["source"] = ent["zh-CN"]
        elif source in ent:
            term["source"] = source_value
        terms.append(term)
    return terms


def reference_payload(text: str) -> Dict:
    """reference（接口文档格式与原版相同：{relations:[{speaker_id, listener_id, address, register}], scene}）。"""
    return parse_reference(text)[0]


def speech_rates_payload(text: str) -> Dict:
    """speech_rates（原版 11-02，格式同原版）：{"<语种>": {"<speaker_id 或 *>": {"ms_per_char": 98, "fixed_ms": 1000}}}；
    留空 = 不给。只查是不是对象，取值范围、语种是否在 target_languages 里交给原版校验。"""
    rates = _load_json(text, "speech_rates", {})
    if not isinstance(rates, dict):
        raise InvalidRequest('speech_rates 必须是对象，如 {"en": {"*": {"ms_per_char": 98, "fixed_ms": 1000}}}')
    return rates


# --------------------------------------------------------------------------- #
# 原版输出 → 本包结构
# --------------------------------------------------------------------------- #
def _item(cue: Dict) -> Dict:
    item = {"start": cue["start_ms"] / 1000, "end": cue["end_ms"] / 1000, "text": cue["text"],
            "risk_flags": list(cue.get("risk_flags") or [])}
    if "speaker_id" in cue:  # 只在开了区分说话人时有
        item["speaker_id"] = cue["speaker_id"]
    if cue.get("overlap_speaker_ids"):
        item["overlap_speaker_ids"] = list(cue["overlap_speaker_ids"])
    if "box" in cue:  # 画面读出的字幕（text_source=ocr）才有：屏上位置 [x0, y0, x1, y1]，识别补进来的为 null
        item["box"] = cue["box"]
    if "continues_next" in cue:
        item["continues_next"] = cue["continues_next"]
    return item


def subtitles_from_job(cues_payload: Dict, report: Dict, source_language: str) -> Dict:
    """原版 cues.json（毫秒）→ 字幕（秒）。风险标记、说话人、画面字幕位置照原版；text_source、说话人汇总、
    视频自带字幕的语种和位置（video_subtitles，10-30）带进 meta。"""
    items = [_item(c) for c in cues_payload.get("cues", [])]
    duration_ms = cues_payload.get("media_duration_ms") or report.get("media_duration_ms") or 0
    meta = {
        "source": "sa-subtitle",
        "upstream": {"cues": cues_payload, "report": report},
        "job_id": report.get("job_id"),
        "model_version": MODEL_VERSION,
        "text_source": cues_payload.get("text_source") or report.get("text_source") or "asr",
        "audio_duration_s": duration_ms / 1000,
        "timing_s": {"total": float(report.get("total_wall_s") or 0)},
    }
    if "speakers" in cues_payload:
        meta["speakers"] = cues_payload["speakers"]
    if "source_chars" in cues_payload:  # 原版计的源字幕字数
        meta["source_chars"] = cues_payload["source_chars"]
    if "video_subtitles" in cues_payload:
        meta["video_subtitles"] = cues_payload["video_subtitles"]
    for key in ("build_commit", "music_spans", "detected_language", "speakers_reason", "speakers_review"):
        if key in cues_payload:
            meta[key] = cues_payload[key]
    if "warnings" in report:
        meta["warnings"] = report["warnings"]
    # redo 时原版修改 report.source_language；flag 模式只给 detected_language，保留请求语种。
    return make_subtitles(items, report.get("source_language") or source_language, meta)


def translation_items(subtitles: Dict) -> Tuple[List[Dict], Dict[str, Dict]]:
    """按提交顺序映射字段；上下文简写追加末尾，交错上下文可直接在 cues 中给 context=true。"""
    items, by_id = [], {}
    rows = [(it, False, n) for n, it in enumerate(subtitles["items"], 1)]
    rows += [(it, True, n) for n, it in enumerate(subtitles.get("meta", {}).get("ext_context") or [], 1)]
    for it, is_context, n in rows:
        if "_request" in it:
            item = dict(it["_request"])
        else:
            # 识别节点产生的字幕没有上游翻译 id，按原版 Cue → TranslationItem 的方式映射。
            item = {"id": f"x{n}" if is_context else f"c{it['id']}", "text": it["text"],
                    "context": is_context, "speaker": it.get("speaker_id") or "",
                    "max_chars": it.get("max_chars", {})}
            for key in ("start", "end"):
                if it.get(key) is not None:
                    item[key + "_ms"] = round(it[key] * 1000)
        items.append(item)
        if not item.get("context") and isinstance(item.get("id"), str):
            by_id[item["id"]] = it
    return items, by_id


def translations_from_job(status: Dict, by_id: Dict[str, Dict]) -> Dict:
    """原版任务结果转换成 ComfyUI socket，完整任务状态与统计保留在 meta.upstream。"""
    out = {}
    for lang, rows in status.get("results", {}).items():
        out[lang] = translations_for_lang(rows, by_id, status.get("stats", {}).get("elapsed_s", 0),
                                         dub_lines=status.get("dub_lines", {}).get(lang))
        out[lang]["meta"]["upstream"] = status
    return out


def translations_for_lang(results: List[Dict], by_id: Dict[str, Dict], elapsed_s: float,
                          dub_lines: Optional[List[Dict]] = None) -> Dict:
    """原版行结果映射到 ComfyUI 字幕；配音 ids 映射为内部索引，不重算判定或统计。"""
    items = []
    for n, r in enumerate(results, 1):
        # 任务若由原服务建成，没有 ComfyUI 映射，则只给可核实的上游 id，不猜时间轴。
        src = by_id.get(r["id"], {"id": n, "cue_id": r["id"]})
        e = {**src, "status": r["status"], "text": r.get("text"), "risk_flags": list(r.get("risk_flags") or [])}
        e.update({k: r[k] for k in ("actual_chars", "over_limit", "shortened", "dub_line") if k in r})
        if "max_chars" in r:
            e["result_max_chars"] = r["max_chars"]
        if r.get("error"):
            e["error"] = r["error"]
        else:
            e.pop("error", None)
        items.append(e)
    meta = {"source": "sa-subtitle", "build_commit": UPSTREAM_COMMIT,
            "timing_s": {"translate": round(elapsed_s, 2)}}
    if dub_lines is not None:
        meta["dub_lines"] = [{**{k: v for k, v in line.items() if k != "ids"},
                              "item_ids": [next(it["id"] for it, row in zip(items, results) if row["id"] == i) for i in line["ids"]]} for line in dub_lines]
    return {"items": items, "meta": meta}
