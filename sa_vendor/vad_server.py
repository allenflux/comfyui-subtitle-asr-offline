"""Speech detection (PanShi-VAD-1.0) for the SRT job server: which parts of the audio have someone speaking.

Recognition itself is asr_server.py; this server only finds the speech so the job server sends those parts to it.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import tempfile
import time
import wave
from contextlib import suppress
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

logger = logging.getLogger("vad-server")

VAD_MODEL_NAME = "PanShi-VAD-1.0"
DEFAULT_VAD_MODEL_DIR = f"/models/{VAD_MODEL_NAME}"  # the model package is mounted at /models
DEFAULT_DEVICE = "cuda:0"
DEFAULT_MAX_SEGMENT_MS = 15000

app = FastAPI(title="Speech detection", version="1.0.0")

# VAD instances keyed by max_single_segment_time (read when the model loads, not per generate call).
vad_models: dict[int, Any] = {}


@app.get("/health")
async def health():
    loaded = bool(vad_models)
    return {"status": "ok" if loaded else "loading", "loaded": loaded, "model": VAD_MODEL_NAME, "device": _device()}


@app.post("/v1/stt/vad")
async def vad(
    audio: UploadFile = File(),
    max_segment_ms: int = Form(DEFAULT_MAX_SEGMENT_MS),
):
    """Speech segments in ms: {"segments": [[start_ms, end_ms], ...]}. Used by the SRT job server for vad=true jobs."""
    # Round to whole seconds and cap at 60 s so callers cannot grow the per-value model cache without bound.
    model = _ensure_vad_model(max(1000, min(60000, round(max_segment_ms / 1000) * 1000)))
    audio_path = _persist_upload(audio)
    started = time.perf_counter()
    try:
        result = model.generate(input=audio_path)
        value = result[0].get("value", []) if result else []
        segments: list[list[int]] = []
        scores: list[float] = []
        all_scored = True
        for item in value:
            if not isinstance(item, (list, tuple)) or len(item) < 2 or item[1] <= item[0]:
                continue
            segments.append([int(item[0]), int(item[1])])
            # FunASR fsmn-vad normally returns [start_ms, end_ms] only; a third number is treated as confidence.
            if len(item) >= 3:
                try:
                    scores.append(float(item[2]))
                except (TypeError, ValueError):
                    all_scored = False
            else:
                all_scored = False
        body = {
            "segments": segments,
            "duration": _audio_duration(audio_path, fallback_sample_rate=16000),
            "elapsed": round(time.perf_counter() - started, 3),
        }
        if all_scored and scores and len(scores) == len(segments):
            body["scores"] = scores
        return body
    except Exception as exc:
        logger.exception("VAD failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        with suppress(OSError):
            os.remove(audio_path)


def _device() -> str:
    return os.getenv("VAD_DEVICE") or os.getenv("ASR_DEVICE") or DEFAULT_DEVICE


def _ensure_vad_model(max_segment_ms: int) -> Any:
    if max_segment_ms in vad_models:
        return vad_models[max_segment_ms]

    from funasr import AutoModel

    kwargs: dict[str, Any] = {
        "model": os.getenv("VAD_MODEL_DIR", DEFAULT_VAD_MODEL_DIR),
        "device": _device(),
        "disable_update": True,
        "max_single_segment_time": max_segment_ms,
    }
    logger.info("Loading VAD kwargs=%s", kwargs)
    vad_models[max_segment_ms] = AutoModel(**kwargs)
    return vad_models[max_segment_ms]


def _persist_upload(audio: UploadFile) -> str:
    _, ext = os.path.splitext(audio.filename or "")
    suffix = ext if ext else ".wav"
    fd, path = tempfile.mkstemp(prefix="vad_audio_", suffix=suffix)
    os.close(fd)
    audio.file.seek(0)
    with open(path, "wb") as out:
        shutil.copyfileobj(audio.file, out)
    return path


def _audio_duration(path: str, *, fallback_sample_rate: int) -> float | None:
    try:
        with wave.open(path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or fallback_sample_rate
            return round(frames / float(rate), 6) if rate else None
    except Exception:
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.getenv("VAD_PORT", "50002")))
    parser.add_argument("--device", type=str, default=_device())
    args = parser.parse_args()
    os.environ["VAD_DEVICE"] = args.device
    _ensure_vad_model(DEFAULT_MAX_SEGMENT_MS)  # the job server's default; other values load on first use
    uvicorn.run(app, host="127.0.0.1", port=args.port)
