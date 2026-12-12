"""Speech recognition (PanShi-ASR-2.0) for the SRT job server, with the HTTP API it calls:

    GET  /health
    POST /v1/stt/transcribe        one audio file      -> {"ok", "text", "language", "duration", "segments", ...}
    POST /v1/stt/transcribe-batch  several audio files -> {"ok", "mode", "results": [...one per file...], ...}

Runs in the same venv as the forced aligner (both need the library that pins transformers==4.57.6). The job server
cuts the audio at the speech (vad_server.py) and sends the pieces here; timestamps come from the aligner.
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
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import wave
from contextlib import suppress
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

logger = logging.getLogger("asr-server")

ASR_MODEL_NAME = "PanShi-ASR-2.0"
MODEL = os.getenv("ASR_MODEL_DIR", f"/models/{ASR_MODEL_NAME}")  # the model package is mounted at /models
DEVICE = os.getenv("ASR_DEVICE", "cuda:0")
DTYPE = os.getenv("ASR_DTYPE", "bfloat16")
MAX_BATCH = max(1, int(os.getenv("ASR_MAX_BATCH", "16")))
MAX_NEW_TOKENS = int(os.getenv("ASR_MAX_NEW_TOKENS", "512"))

# The codes and names callers send, to the language names the model takes; anything else is left to the model.
LANGUAGES = {
    "zh": "Chinese", "zh-cn": "Chinese", "zh-hans": "Chinese", "zh-tw": "Chinese", "zh-hant": "Chinese",
    "cmn": "Chinese", "chinese": "Chinese", "中文": "Chinese", "普通话": "Chinese", "汉语": "Chinese",
    "yue": "Cantonese", "zh-hk": "Cantonese", "cantonese": "Cantonese", "粤语": "Cantonese",
    "en": "English", "english": "English", "英文": "English", "英语": "English",
    "ja": "Japanese", "japanese": "Japanese", "日本語": "Japanese", "日文": "Japanese", "日语": "Japanese",
    "ko": "Korean", "korean": "Korean", "한국어": "Korean", "韩语": "Korean",
}
CONTEXT_PUNCTUATION = re.compile(r"[\s、，,。.！!？?；;：:]")

app = FastAPI(title="Speech recognition", version="2.0.0")
_model: Any = None
_load_error = ""
_load_lock = threading.Lock()
_infer_lock = threading.Lock()


@app.get("/health")
def health() -> dict[str, Any]:
    loaded = _model is not None
    return {"status": "ok" if loaded else "loading", "loaded": loaded, "model": ASR_MODEL_NAME, "device": DEVICE,
            "load_error": _load_error or None}


@app.post("/v1/stt/transcribe")
def transcribe(
    audio: UploadFile = File(),
    sample_rate: int = Form(16000),
    language: str = Form("zh-CN"),
    itn: bool = Form(True),
    hotwords: str = Form("[]"),
):
    path = _persist_upload(audio)
    started = time.perf_counter()
    try:
        return _transcribe([path], language, _parse_hotwords(hotwords), sample_rate, started)[0]
    except Exception as exc:
        logger.exception("ASR failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        with suppress(OSError):
            os.remove(path)


@app.post("/v1/stt/transcribe-batch")
def transcribe_batch(
    audios: list[UploadFile] = File(),
    sample_rate: int = Form(16000),
    language: str = Form("zh-CN"),
    itn: bool = Form(True),
    hotwords: str = Form("[]"),
    batch_size: int = Form(8),
    batch_size_s: int = Form(300),
):
    if not audios:
        raise HTTPException(status_code=400, detail="audios is required")
    paths = [_persist_upload(audio) for audio in audios]
    words = _parse_hotwords(hotwords)
    started = time.perf_counter()
    try:
        try:
            results = _transcribe(paths, language, words, sample_rate, started)
            mode, error = "batch", None
        except Exception as exc:  # one bad piece must not lose the others: retry them one at a time
            logger.exception("ASR batch failed, retrying one by one: %s", exc)
            mode, error = "fallback_single", f"{type(exc).__name__}: {exc}"
            results = [_transcribe_one_safely(path, language, words, sample_rate, started) for path in paths]
        return {
            "ok": mode == "batch",
            "mode": mode,
            "batch_ok": mode == "batch",
            "fallback": None if mode == "batch" else "single",
            "fallback_count": 0 if mode == "batch" else len(paths),
            "count": len(results),
            "language": language,
            "elapsed": round(time.perf_counter() - started, 3),
            "error": error,
            "results": results,
        }
    finally:
        for path in paths:
            with suppress(OSError):
                os.remove(path)


def _transcribe(paths: list[str], language: str, hotwords: list[str], sample_rate: int, started: float) -> list[dict]:
    model = _ensure_model()
    kwargs: dict[str, Any] = {"language": model_language(language)}
    if hotwords:
        kwargs["context"] = "、".join(hotwords)
    texts: list[str] = []
    detected: list[str] = []
    with _infer_lock:
        for start in range(0, len(paths), MAX_BATCH):
            for result in model.transcribe(audio=paths[start:start + MAX_BATCH], **kwargs):
                texts.append(str(getattr(result, "text", result) or "").strip())
                found = getattr(result, "language", None)
                detected.append(str(found).strip() if found else "")
    if len(texts) != len(paths):
        raise RuntimeError(f"model returned {len(texts)} results for {len(paths)} audio files")
    return [
        _result(
            path,
            "" if reads_out_context(text, hotwords) else text,
            language,
            sample_rate,
            started,
            detected_language=found or None,
        )
        for path, text, found in zip(paths, texts, detected)
    ]


def _transcribe_one_safely(path: str, language: str, hotwords: list[str], sample_rate: int, started: float) -> dict:
    try:
        return _transcribe([path], language, hotwords, sample_rate, started)[0]
    except Exception as exc:
        failed = _result(path, "", language, sample_rate, started)
        failed.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        return failed


def model_language(value: str) -> str | None:
    """The model's name for a language code or name (zh-CN, en_US, 中文 …); None lets the model tell."""
    key = (value or "").strip().lower().replace("_", "-")
    return LANGUAGES[key] if key in LANGUAGES else LANGUAGES.get(key.split("-", 1)[0])


def reads_out_context(text: str, hotwords: list[str]) -> bool:
    """On a piece with no speech (music, a sigh) the model can read the hotwords back as text: 林清、青云门、…
    That reading follows the list: with the hotwords and punctuation taken out nothing (or one stray character) is
    left, and the hotwords heard are neighbours in the list, in its order — three or more, the whole list, or two
    joined by 「、」 the way the context joins them. A line that only happens to be made of hotwords from a longer
    list (好烫，好舒服) is kept."""
    position = {}
    for index, word in enumerate(hotwords):
        if word:
            position.setdefault(word, index)
    by_length = sorted(position, key=len, reverse=True)
    found: list[int] = []
    rest = []
    i = 0
    while i < len(text):
        word = next((w for w in by_length if text.startswith(w, i)), None)
        if word is None:
            rest.append(text[i])
            i += 1
            continue
        found.append(position[word])
        i += len(word)
    if len(CONTEXT_PUNCTUATION.sub("", "".join(rest))) > 1 or len(found) < 2:
        return False
    in_list_order = all(later == earlier + 1 for earlier, later in zip(found, found[1:]))
    whole_list = len(found) == len(position)
    return in_list_order and (len(found) >= 3 or whole_list or "、" in text)


def _result(path: str, text: str, language: str, sample_rate: int, started: float,
            detected_language: str | None = None) -> dict[str, Any]:
    payload = {
        "ok": True,
        "text": text,
        "language": language,
        "duration": _audio_duration(path, fallback_sample_rate=sample_rate),
        "segments": [],
        "raw": [{"text": text}],
        "elapsed": round(time.perf_counter() - started, 3),
    }
    if detected_language:
        payload["detected_language"] = detected_language
    return payload


def _ensure_model() -> Any:
    global _model, _load_error
    if _model is not None:
        return _model
    with _load_lock:
        if _model is None:
            try:
                import torch
                from qwen_asr import Qwen3ASRModel

                _model = _om.guarded_hf_call(Qwen3ASRModel.from_pretrained, MODEL, dtype=getattr(torch, DTYPE), device_map=DEVICE,
                                                       max_inference_batch_size=MAX_BATCH,
                                                       max_new_tokens=MAX_NEW_TOKENS)
                _load_error = ""
                logger.info("ASR model loaded: %s on %s", MODEL, DEVICE)
            except Exception as exc:
                _load_error = f"{type(exc).__name__}: {exc}"[:500]
                raise
    return _model


def _parse_hotwords(raw: str) -> list[str]:
    raw = (raw or "").strip()
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _persist_upload(audio: UploadFile) -> str:
    _, ext = os.path.splitext(audio.filename or "")
    fd, path = tempfile.mkstemp(prefix="asr_audio_", suffix=ext or ".wav")
    os.close(fd)
    audio.file.seek(0)
    with open(path, "wb") as out:
        shutil.copyfileobj(audio.file, out)
    return path


def _audio_duration(path: str, *, fallback_sample_rate: int) -> float | None:
    try:
        with wave.open(path, "rb") as wf:
            rate = wf.getframerate() or fallback_sample_rate
            return round(wf.getnframes() / float(rate), 6) if rate else None
    except Exception:
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.getenv("ASR_PORT", "50001")))
    parser.add_argument("--host", default=os.getenv("ASR_HOST", "127.0.0.1"))
    args = parser.parse_args()
    _ensure_model()  # the job server waits on /health; a model that cannot load stops here
    uvicorn.run(app, host=args.host, port=args.port)
