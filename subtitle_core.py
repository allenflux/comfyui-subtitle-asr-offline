"""字幕数据结构、SRT 读写。纯 Python，不依赖 GPU/模型，便于单测。

字幕数据（节点间传递的 SUBTITLES 类型）:
    {
        "lang": "zh",
        "items": [{"id": 1, "start": 0.12, "end": 1.53, "text": "...", "src": "...(可选,翻译前原文)"}],
        "meta": {...}          # 处理参数、耗时、异常条目等
    }
时间单位一律为秒(float)。所有函数返回新对象，不修改入参。
"""
import re
from typing import Dict, List, Optional


# --------------------------------------------------------------------------- #
# SUBTITLES 构造
# --------------------------------------------------------------------------- #
def make_subtitles(items: List[Dict], lang: str, meta: Optional[Dict] = None) -> Dict:
    renum = [{**it, "id": i} for i, it in enumerate(items, 1)]
    return {"lang": lang, "items": renum, "meta": dict(meta or {})}


# --------------------------------------------------------------------------- #
# SRT
# --------------------------------------------------------------------------- #
def _ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _parse_ts(t: str) -> float:
    t = t.strip().replace(".", ",")
    hms, ms = (t.split(",") + ["0"])[:2]
    parts = [int(x) for x in hms.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return h * 3600 + m * 60 + s + int(ms.ljust(3, "0")[:3]) / 1000


def to_srt(subs: Dict) -> str:
    blocks = [f"{it['id']}\n{_ts(it['start'])} --> {_ts(it['end'])}\n{it['text']}\n" for it in subs["items"]]
    return "\n".join(blocks)


def parse_srt(text: str, lang: str = "zh") -> Dict:
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    items = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [x for x in block.strip().split("\n")]
        idx = next((i for i, x in enumerate(lines) if "-->" in x), None)
        if idx is None:
            continue
        a, b = lines[idx].split("-->")[:2]
        body = "\n".join(lines[idx + 1:]).strip()
        if not body:
            continue
        items.append({"start": _parse_ts(a), "end": _parse_ts(b.split()[0] if b.split() else b), "text": body})
    if not items:
        raise ValueError("SRT 中没有解析到任何字幕条目，请检查文件内容/编码")
    return make_subtitles(items, lang, {"source": "srt"})
