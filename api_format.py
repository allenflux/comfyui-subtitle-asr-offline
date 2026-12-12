"""对接 API 的数据格式（纯 Python，便于单测）：
- 请求解析与校验：cues / context / reference / hotwords
- 字数计法
- 结果 JSON：字幕任务（source + translations）与翻译任务（results）

时间字段从毫秒转换到内部秒；业务校验、字数和风险由原版执行。适配层仅检查 JSON 表示。
"""
import json
import re
from typing import Dict, List, Tuple

MODEL_VERSION_SUBTITLE = "subtitle-v1.0"
MODEL_VERSION_TRANSLATE = "translate-v1.0"


class InvalidRequest(ValueError):
    def __init__(self, msg: str):
        super().__init__(f"INVALID_REQUEST: {msg}")


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def _load_json(text: str, field: str, default):
    if text is None or not str(text).strip():
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidRequest(f"{field} 不是合法 JSON：{exc.msg}（第 {exc.pos} 字符）") from exc


def check_source(lang: str) -> str:
    """字段值原样传给上游；默认值由节点控件提供。"""
    return lang


def parse_hotwords(text: str) -> List[str]:
    """JSON 数组原样传；简写只做分隔，不限长、不去重、不清洗。"""
    if not text:
        return []
    if text.lstrip().startswith("["):
        return _load_json(text, "hotwords", [])
    return re.split(r"[,，、;；\n]", text)


def _input_items(text: str, field: str, context: bool = False) -> List[Dict]:
    raw = _load_json(text, field, [])
    if not isinstance(raw, list):
        raise InvalidRequest(f"{field} 必须是数组")
    items = []
    for n, cue in enumerate(raw):
        if not isinstance(cue, dict):
            raise InvalidRequest(f"{field}[{n}] 必须是对象")
        # 只映射旧接口字段名。所有值（含无效值）保留，由上游 Pydantic / request_error 校验。
        request = {k: v for k, v in cue.items() if k not in ("cue_id", "speaker_id", "source_cue_ids")}
        if "id" not in request and "cue_id" in cue:
            request["id"] = cue["cue_id"]
        if "speaker" not in request and "speaker_id" in cue:
            request["speaker"] = cue["speaker_id"]
        if context:
            request.setdefault("id", f"x{n + 1}")
            request["context"] = True
        item = {"text": cue.get("text"), "cue_id": request.get("id"),
                "speaker_id": request.get("speaker"), "source_cue_ids": cue.get("source_cue_ids"),
                "max_chars": cue.get("max_chars", {}), "_request": request, "_order": n}
        for key in ("start", "end"):
            value = cue.get(key + "_ms")
            if isinstance(value, (int, float)):
                item[key] = value / 1000
        items.append(item)
    return items


def parse_cues(text: str) -> List[Dict]:
    """旧 cues 或上游 items → ComfyUI 字幕；顺序、内容、原始请求字段保留。"""
    return _input_items(text, "cues")


def parse_context(text: str) -> List[Dict]:
    return _input_items(text, "context", context=True)


def parse_reference(text: str) -> Tuple[Dict, bool]:
    ref = _load_json(text, "reference", {})
    return ref, bool(ref)


def _ms(x: float) -> int:
    return int(round(x * 1000))


# --------------------------------------------------------------------------- #
# 结果
# --------------------------------------------------------------------------- #
def _trans_entry(it: Dict, lang: str) -> Dict:
    # 所有判定、字数、风险和错误均由上游产生；这里只换字段名与时间单位。
    e = {"status": it.get("status", "succeeded"), "text": it.get("text"),
         **{k: it[k] for k in ("actual_chars", "risk_flags", "error", "over_limit", "shortened", "dub_line") if k in it}}
    for key in ("start", "end"):
        if it.get(key) is not None:
            e[key + "_ms"] = _ms(it[key])
    if "result_max_chars" in it:
        e["max_chars"] = it["result_max_chars"]
    return e


def _dub_lines(translations: Dict[str, Dict], by_cue_id: bool) -> Dict:
    """fit_duration 时原版的配音句子（各语种）：连着说的几条并成一句配，整句按自己的时间改短，字幕仍用逐条译文。
    每句的条目按本结果的编号给：字幕任务 indexes，翻译任务 cue_ids；没开时为空。"""
    out = {}
    for lang, s in translations.items():
        lines = (s.get("meta") or {}).get("dub_lines")
        if lines is None:
            continue
        items = {it["id"]: it for it in s["items"]}
        # 说话人同句里各条一样（原版只并同一说话人的），取第一条的 speaker_id，类型同逐条结果
        out[lang] = [{"line": line["line"],
                      **({"cue_ids": [items[i].get("cue_id") for i in line["item_ids"]]} if by_cue_id
                         else {"indexes": list(line["item_ids"])}),
                      "start_ms": line["start_ms"], "end_ms": line["end_ms"],
                      "speaker_id": items[line["item_ids"][0]].get("speaker_id"),
                      **{k: line.get(k) for k in ("text", "actual_chars", "max_chars", "over_limit", "shortened")}}
                     for line in lines]
    return out


def _translation_status(translations: Dict[str, Dict]) -> Dict:
    return next((s["meta"]["upstream"] for s in translations.values()
                 if "upstream" in s.get("meta", {})), {})


def _counts(translations: Dict[str, Dict]) -> Dict:
    return {lang: {"succeeded": sum(1 for it in s["items"] if it.get("status", "succeeded") == "succeeded"),
                   "failed": sum(1 for it in s["items"] if it.get("status") == "failed")}
            for lang, s in translations.items()}


def _speaker_effective(meta: Dict) -> Dict:
    """与 sa-biz 对外报文一致。上游只在开了区分说话人时写出 speakers / speakers_reason / speakers_review。
    名单非空视为做成；复核对象和失败原因放在 effective，不放在 source。"""
    if not any(key in meta for key in ("speakers", "speakers_reason", "speakers_review")):
        return {}
    effective = {"speakers": bool(meta.get("speakers"))}
    if meta.get("speakers_reason"):
        effective["speakers_reason"] = meta["speakers_reason"]
    if meta.get("speakers_review"):
        effective["speakers_review"] = meta["speakers_review"]
    return effective


def subtitle_result(source: Dict, translations: Dict[str, Dict], elapsed_ms: int) -> Dict:
    """字幕任务结果（对应 /subtitle 查询响应，不含 task_id/request_id/status，由网关补）。"""
    cues = [{"index": it["id"], "start_ms": _ms(it["start"]), "end_ms": _ms(it["end"]), "text": it["text"],
             "risk_flags": list(it.get("risk_flags") or []),
             # 区分说话人（星鉴原版，开了才有）；画面读出的字幕在屏上的位置（原版 10-30，text_source=ocr 才有）
             **{k: it[k] for k in ("speaker_id", "overlap_speaker_ids", "box", "continues_next") if k in it}}
            for it in source["items"]]
    trans = {lang: [{"index": it["id"], **_trans_entry(it, lang)} for it in s["items"]]
             for lang, s in translations.items()}
    meta = source.get("meta", {})
    src = {"language": source.get("lang", "zh"), "text_source": meta.get("text_source", "asr"), "cues": cues}
    if "speakers" in meta:
        src["speakers"] = meta["speakers"]
    if "video_subtitles" in meta:  # 视频自带字幕的语种和位置（原版 10-30）
        src["video_subtitles"] = meta["video_subtitles"]
    for key in ("music_spans", "detected_language", "warnings"):
        if key in meta:
            src[key] = meta[key]
    effective = _speaker_effective(meta)
    dub = _dub_lines(translations, by_cue_id=False)
    return {
        "source": src,
        **({"build_commit": meta["build_commit"]} if "build_commit" in meta else {}),
        "counts": _counts(translations),
        **({"effective": effective} if effective else {}),
        "translations": trans,
        **({"dub_lines": dub} if dub else {}),
        "stats": {
            "audio_duration_ms": _ms(meta.get("audio_duration_s", 0)),
            "cue_count": len(cues),
            "source_chars": meta.get("source_chars"),
            "target_chars": {lang: sum(e.get("actual_chars", 0) for e in v) for lang, v in trans.items()},
            "elapsed_ms": int(elapsed_ms),
            **_translation_status(translations).get("stats", {}),
        },
        "model_version": MODEL_VERSION_SUBTITLE,
        "upstream": {"subtitle": meta.get("upstream", {}), "translation": _translation_status(translations)},
    }


def translate_result(source: Dict, translations: Dict[str, Dict], effective: Dict, elapsed_ms: int) -> Dict:
    """翻译任务结果（对应 /translate 查询响应）；results 按提交顺序。"""
    results = {}
    for lang, s in translations.items():
        rows = []
        for it in s["items"]:
            e = {"cue_id": it["cue_id"], "source_cue_ids": it.get("source_cue_ids"), **_trans_entry(it, lang),
                 "speaker_id": it.get("speaker_id")}
            rows.append(e)
        results[lang] = rows
    dub = _dub_lines(translations, by_cue_id=True)
    build_commit = next((s.get("meta", {}).get("build_commit") for s in translations.values()
                         if s.get("meta", {}).get("build_commit")), None)
    return {
        **({"build_commit": build_commit} if build_commit else {}),
        "counts": _counts(translations),
        "effective": effective,
        "results": results,
        **({"dub_lines": dub} if dub else {}),
        "stats": {
            "cue_count": len(next(iter(translations.values()), {"items": source["items"]})["items"]),
            "source_chars": _translation_status(translations).get("stats", {}).get("source_chars"),
            "target_chars": {lang: sum(r.get("actual_chars", 0) for r in rows) for lang, rows in results.items()},
            "elapsed_ms": int(elapsed_ms),
            **_translation_status(translations).get("stats", {}),
        },
        "model_version": MODEL_VERSION_TRANSLATE,
        "upstream": {"translation": _translation_status(translations)},
    }
