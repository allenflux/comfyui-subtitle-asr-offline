"""Forced-alignment service for the subtitle pipeline (:50003).

Aligns recognized text to its audio with PanShi-Align-1.0 and returns per-unit times (a unit is one CJK
character or one latin/digit word). The SRT job server calls it for jobs submitted with align=true, then cuts cues
from these times instead of spreading them across the chunk by character count.

Runs in its own virtualenv (/opt/speech-venv, shared with the recognition server): its library pins
transformers==4.57.6, which must not replace the base image's copy.
"""

from __future__ import annotations

# [comfyui-offline] 运行前内存预检与离线安全辅助加载
def _load_offline_mem_helper():
    import importlib.util as _iu, os as _os, sys as _sys
    _k = '_comfy_offline_mem_3770e9913e'
    _m = _sys.modules.get(_k)
    if _m is None:
        _p = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '_offline_memory.py'))
        _sp = _iu.spec_from_file_location(_k, _p)
        _m = _iu.module_from_spec(_sp)
        _sys.modules[_k] = _m
        _sp.loader.exec_module(_m)
    return _m
_om = _load_offline_mem_helper()

import argparse
import io
import json
import logging
import os
import threading
import time
from typing import Any

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

logger = logging.getLogger("forced-aligner")

MODEL_NAME = "PanShi-Align-1.0"
MODEL = os.getenv("ALIGN_MODEL_DIR", f"/models/{MODEL_NAME}")  # the model package is mounted at /models
DEVICE = os.getenv("FORCED_ALIGNER_DEVICE") or os.getenv("ASR_DEVICE", "cuda:0")
DTYPE = os.getenv("FORCED_ALIGNER_DTYPE", "bfloat16")
BATCH_SIZE = max(1, int(os.getenv("FORCED_ALIGNER_BATCH_SIZE", "16")))
MAX_SECONDS = 180  # model limit per sample
MIN_SECONDS = 0.51  # shorter clips (e.g. 1 s retry pieces cut mid-silence) are zero-padded up to this

# PanShi-Align-1.0's 11 languages, keyed by the codes/names this pipeline's callers send.
LANGUAGES = {
    "zh": "Chinese", "zh-cn": "Chinese", "zh-hans": "Chinese", "zh-tw": "Chinese", "zh-hant": "Chinese",
    "cmn": "Chinese", "chinese": "Chinese", "中文": "Chinese", "普通话": "Chinese", "汉语": "Chinese",
    "yue": "Cantonese", "zh-hk": "Cantonese", "cantonese": "Cantonese", "粤语": "Cantonese",
    "en": "English", "english": "English", "英文": "English", "英语": "English",
    "ja": "Japanese", "japanese": "Japanese", "日本語": "Japanese", "日文": "Japanese", "日语": "Japanese",
    "ko": "Korean", "korean": "Korean", "한국어": "Korean", "韩语": "Korean",
    "fr": "French", "french": "French",
    "de": "German", "german": "German",
    "it": "Italian", "italian": "Italian",
    "pt": "Portuguese", "portuguese": "Portuguese",
    "ru": "Russian", "russian": "Russian",
    "es": "Spanish", "spanish": "Spanish",
}

app = FastAPI(title="Forced Aligner", version="1.0.0")
_model: Any = None
_load_error = ""
_load_lock = threading.Lock()
_infer_lock = threading.Lock()


def aligner_language(value: str) -> str | None:
    key = (value or "").strip().lower().replace("_", "-")
    if key in LANGUAGES:
        return LANGUAGES[key]
    return LANGUAGES.get(key.split("-", 1)[0])


def _ensure_model() -> Any:
    global _model, _load_error
    with _load_lock:
        if _model is None:
            import torch
            from qwen_asr import Qwen3ForcedAligner

            started = time.perf_counter()
            try:
                _model = _om.guarded_hf_call(Qwen3ForcedAligner.from_pretrained, MODEL, dtype=getattr(torch, DTYPE), device_map=DEVICE)
            except Exception as exc:
                _load_error = f"{type(exc).__name__}: {exc}"
                raise
            _load_error = ""
            logger.info("Loaded %s on %s in %.1fs", MODEL_NAME, DEVICE, time.perf_counter() - started)
    return _model


@app.get("/health")
def health() -> dict[str, Any]:
    status = "ok" if _model is not None else ("error" if _load_error else "loading")
    return {"status": status, "loaded": _model is not None, "model": MODEL_NAME, "device": DEVICE, "error": _load_error}


def _read_audio(upload: UploadFile) -> tuple[np.ndarray, int]:
    data, sample_rate = sf.read(io.BytesIO(upload.file.read()), dtype="float32", always_2d=True)
    audio = data.mean(axis=1)
    min_samples = int(MIN_SECONDS * sample_rate)
    if len(audio) < min_samples:
        audio = np.pad(audio, (0, min_samples - len(audio)))
    return audio, sample_rate


@app.post("/v1/align")
def align(
    audios: list[UploadFile] = File(),
    texts: str = Form(...),
    language: str = Form("zh-CN"),
) -> dict[str, Any]:
    """Multipart: audios (one WAV per text), texts (JSON string array), language.

    Returns {"language", "elapsed", "results": [{"ok": true, "items": [[unit, start_ms, end_ms], ...]} |
    {"ok": false, "error": ...}]} in input order; times are relative to each audio file.
    """
    try:
        text_list = json.loads(texts)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="texts must be a JSON string array") from exc
    if not isinstance(text_list, list) or len(text_list) != len(audios):
        raise HTTPException(status_code=400, detail="texts must be a JSON array with one entry per audio")
    lang = aligner_language(language)
    if lang is None:
        raise HTTPException(status_code=400, detail=f"language {language!r} is not supported by the aligner")

    started = time.perf_counter()
    results: list[dict[str, Any] | None] = [None] * len(audios)
    todo: list[tuple[int, tuple[np.ndarray, int], str]] = []
    for index, (upload, text) in enumerate(zip(audios, text_list)):
        text = str(text or "").strip()
        if not text:
            results[index] = {"ok": True, "items": []}
            continue
        try:
            audio, sample_rate = _read_audio(upload)
        except Exception as exc:
            results[index] = {"ok": False, "error": f"unreadable audio: {type(exc).__name__}: {exc}"}
            continue
        if len(audio) / sample_rate > MAX_SECONDS:
            results[index] = {"ok": False, "error": f"audio longer than {MAX_SECONDS}s"}
            continue
        todo.append((index, (audio, sample_rate), text))

    if todo:
        model = _ensure_model()
        for offset in range(0, len(todo), BATCH_SIZE):
            batch = todo[offset : offset + BATCH_SIZE]
            try:
                with _infer_lock:
                    aligned = model.align(
                        audio=[item[1] for item in batch],
                        text=[item[2] for item in batch],
                        language=[lang] * len(batch),
                    )
                for (index, _, _), result in zip(batch, aligned):
                    results[index] = {
                        "ok": True,
                        "items": [
                            [unit.text, int(round(unit.start_time * 1000)), int(round(unit.end_time * 1000))]
                            for unit in result
                        ],
                    }
            except Exception as exc:
                logger.exception("alignment failed")
                for index, _, _ in batch:
                    results[index] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}

    return {"language": lang, "elapsed": round(time.perf_counter() - started, 3), "results": results}


def _preload() -> None:
    try:
        _ensure_model()
    except Exception:
        logger.exception("aligner preload failed; will retry on first request")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.getenv("FORCED_ALIGNER_PORT", "50003")))
    parser.add_argument("--host", default=os.getenv("FORCED_ALIGNER_HOST", "127.0.0.1"))
    args = parser.parse_args()
    threading.Thread(target=_preload, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port)
