#!/usr/bin/env python3
"""
Server-side audio-to-SRT job API backed by the PanShi-ASR-2.0 server (asr_server.py).

This is intended to run on the GPU sidecar/server. Clients upload one audio file;
the server handles decode, silence splitting, ASR, retry splitting, SRT merge,
and report generation locally.

Run:
  uvicorn stt_job_server:app --host 0.0.0.0 --port 50004
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Optional

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

import model_stats
from opus_sidecar_stt_to_srt import (
    ALIGN_MAX_CHUNK_MS,
    DEFAULT_GAP_FILL_MIN_MS,
    DEFAULT_VAD_MAX_SEGMENT_MS,
    AudioChunk,
    SubtitleSegment,
    build_audio_chunks_with_info,
    build_retry_chunks,
    call_aligner,
    clean_text,
    convert_to_wav,
    drop_gap_fill_noise,
    drop_lone_interjections,
    get_audio_duration_ms,
    merge_subtitle_segments,
    correct_hotwords,
    offset_segments,
    pad_cue_ends,
    refill_cues,
    remaining_failed_stats,
    segments_from_alignment,
    segments_from_response,
    write_report,
    write_srt,
)


JOB_ROOT = Path(os.environ.get("STT_JOB_DIR", "/tmp/stt-jobs"))
UPLOAD_ROOT = Path(os.environ.get("STT_UPLOAD_DIR", str(JOB_ROOT / "_uploads")))
# The name reports and callers use; stt_model also accepts it (see build_job_settings).
ASR_MODEL_NAME = "PanShi-ASR-2.0"
# stt_model values (any case) → how a job recognizes: chunked (cut into speech pieces, a backend call each), full
# (the whole audio to ASR_FULL_AUDIO_URL), auto (full first, chunked when that result looks wrong).
STT_MODEL_MODES = {
    ASR_MODEL_NAME.lower(): "chunked",
    f"{ASR_MODEL_NAME}-full".lower(): "full",
    "auto": "auto",
}
DEVICE = os.environ.get("ASR_DEVICE", "cuda:0")
MAX_WORKERS = int(os.environ.get("STT_MAX_WORKERS", "1"))
BACKEND_URL = os.environ.get("ASR_BACKEND_URL", "http://127.0.0.1:50001/v1/stt/transcribe")
BACKEND_BATCH_URL = os.environ.get(
    "ASR_BACKEND_BATCH_URL",
    BACKEND_URL.rsplit("/", 1)[0] + "/transcribe-batch" if BACKEND_URL else "",
)
FULL_AUDIO_URL = os.environ.get("ASR_FULL_AUDIO_URL", "")
# PanShi-VAD-1.0 on the ASR backend (vad=true) and the PanShi-Align-1.0 service (align=true); both are opt-in per job.
VAD_URL = os.environ.get("ASR_VAD_URL", BACKEND_URL.rsplit("/", 1)[0] + "/vad" if BACKEND_URL else "")
ALIGNER_URL = os.environ.get("FORCED_ALIGNER_URL", "http://127.0.0.1:50003/v1/align")
ALIGNER_TIMEOUT_S = float(os.environ.get("FORCED_ALIGNER_TIMEOUT_S", "600"))
# Aligned cues end where the last character's sound ends; people hear (and annotate) a line as lasting a little
# longer. 80 ms was the best fixed shift on 12 annotated short-drama episodes (each left out in turn).
CUE_END_PAD_MS = int(os.environ.get("STT_CUE_END_PAD_MS", "80"))
BACKEND_READY_TIMEOUT_S = float(os.environ.get("STT_BACKEND_READY_TIMEOUT_S", "300"))
BACKEND_READY_INTERVAL_S = float(os.environ.get("STT_BACKEND_READY_INTERVAL_S", "2"))
DEFAULT_ASR_WORKERS = int(os.environ.get("STT_ASR_WORKERS", "1"))
DEFAULT_BATCH_SIZE = int(os.environ.get("STT_DEFAULT_BATCH_SIZE", "8"))
DEFAULT_BATCH_SIZE_S = int(os.environ.get("STT_DEFAULT_BATCH_SIZE_S", "300"))
DEFAULT_MAX_CHUNK_MS = int(os.environ.get("STT_DEFAULT_MAX_CHUNK_MS", "90000"))
AUTO_SKIP_FULL_AUDIO_LANGUAGES = {
    item.strip().lower()
    for item in os.environ.get("STT_AUTO_SKIP_FULL_AUDIO_LANGUAGES", "ja,japanese,日本語,日文").split(",")
    if item.strip()
}

app = FastAPI(title="STT Job Server", version="1.0")

_job_executor = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS)
BACKEND_CALL_KEY = "_backend_call"


@dataclass
class JobSettings:
    language: str = "zh-CN"
    hotwords: list[str] | None = None
    hotword_correction: bool = True
    itn: bool = True
    sample_rate: int = 16000
    parallel: int = 4
    asr_workers: int = DEFAULT_ASR_WORKERS
    batch_size: int = DEFAULT_BATCH_SIZE
    batch_size_s: int = DEFAULT_BATCH_SIZE_S
    skip_silence: bool = True
    silence_threshold: str = "-40dB"
    min_silence_s: float = 0.8
    speech_pad_ms: int = 250
    merge_gap_ms: int = 3000
    min_speech_ms: int = 350
    max_chunk_ms: int = DEFAULT_MAX_CHUNK_MS
    retry_failed_chunks: bool = True
    retry_chunk_ms: int = 15000
    retry_final_chunk_ms: int = 1000
    line_width: int = 38
    max_chars: int = 38
    merge_subtitles: bool = True
    max_cue_duration_ms: int = 7000
    max_cue_gap_ms: int = 400
    cleanup_intermediate: bool = False
    full_audio_url: str = FULL_AUDIO_URL
    hardware_sample_interval_s: float = 0.0
    full_audio_retries: int = 2
    full_audio_timeout_s: int = int(os.environ.get("STT_FULL_AUDIO_TIMEOUT_S", "7200"))
    schedule_long_chunks_first: bool = False
    auto_fallback_to_chunked: bool = False
    auto_skip_full_audio_reason: str = ""
    auto_min_text_chars_per_min: float = float(os.environ.get("STT_AUTO_MIN_TEXT_CHARS_PER_MIN", "80"))
    auto_min_segments_per_hour: float = float(os.environ.get("STT_AUTO_MIN_SEGMENTS_PER_HOUR", "0"))
    segmenter: str = "silence"
    vad_max_segment_ms: int = DEFAULT_VAD_MAX_SEGMENT_MS
    gap_fill_min_ms: int = DEFAULT_GAP_FILL_MIN_MS
    vad_url: str = VAD_URL
    align: bool = False
    aligner_url: str = ALIGNER_URL


def parse_hotwords(value: str | None) -> list[str]:
    if not value:
        return []
    value = value.strip()
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [item.strip() for item in value.split(",") if item.strip()]
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise HTTPException(status_code=400, detail="hotwords must be a JSON string array")
    return parsed


def job_dir(job_id: str) -> Path:
    return JOB_ROOT / job_id


def status_path(job_id: str) -> Path:
    return job_dir(job_id) / "status.json"


def report_path(job_id: str) -> Path:
    return job_dir(job_id) / "report.json"


def srt_path(job_id: str) -> Path:
    return job_dir(job_id) / "result.srt"


def upload_dir(file_id: str) -> Path:
    return UPLOAD_ROOT / file_id


def upload_meta_path(file_id: str) -> Path:
    return upload_dir(file_id) / "meta.json"


def safe_input_suffix(filename: str | None) -> str:
    suffix = Path(filename or "audio.opus").suffix
    if not suffix or len(suffix) > 16 or not re.match(r"^\.[A-Za-z0-9]+$", suffix):
        return ".opus"
    return suffix.lower()


def read_upload_meta(file_id: str) -> dict[str, Any]:
    if not re.match(r"^[0-9a-f]{32}$", file_id):
        raise HTTPException(status_code=400, detail="invalid file_id")
    path = upload_meta_path(file_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="file_id not found")
    return json.loads(path.read_text(encoding="utf-8"))


def allowed_server_path_roots() -> list[Path]:
    roots = [JOB_ROOT, UPLOAD_ROOT]
    extra = os.environ.get("STT_ALLOWED_INPUT_ROOTS", "")
    for item in extra.split(":"):
        if item.strip():
            roots.append(Path(item.strip()))
    return [root.resolve() for root in roots]


def resolve_server_input_path(file_id: str | None, server_path: str | None) -> tuple[Path, dict[str, Any]]:
    if bool(file_id) == bool(server_path):
        raise HTTPException(status_code=400, detail="provide exactly one of file_id or server_path")

    if file_id:
        meta = read_upload_meta(file_id)
        path = Path(str(meta.get("path", ""))).resolve()
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="uploaded file no longer exists")
        return path, {"source": "file_id", "file_id": file_id, "upload": meta}

    path = Path(str(server_path)).resolve()
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="server_path not found")

    allowed = False
    for root in allowed_server_path_roots():
        try:
            path.relative_to(root)
            allowed = True
            break
        except ValueError:
            continue
    if not allowed:
        raise HTTPException(status_code=403, detail="server_path is outside allowed input roots")
    return path, {"source": "server_path", "server_path": str(path)}


status_lock = threading.Lock()


def write_status(job_id_value: str, **updates: Any) -> None:
    # The status file is polled while the job rewrites it: written whole and renamed into place, a poller never reads
    # half a file (GET /v1/stt/srt-jobs/{job_id} answered 500 on one and the subtitle job polling it failed).
    with status_lock:
        path = status_path(job_id_value)
        current: dict[str, Any] = {}
        if path.exists():
            current = json.loads(path.read_text(encoding="utf-8"))
        current.update(updates)
        current["updated_at"] = time.time()
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)


def add_time_event(events: list[dict[str, Any]], total_started: float, stage: str, **details: Any) -> None:
    if "elapsed_s" in details:
        details["stage_elapsed_s"] = details.pop("elapsed_s")
    event = {
        "stage": stage,
        "time": time.time(),
        "since_start_s": round(time.perf_counter() - total_started, 3),
    }
    event.update(details)
    events.append(event)


def capture_command_text(cmd: list[str], timeout: int = 5) -> str:
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return ((completed.stdout or "") + (completed.stderr or "")).strip()


def parse_meminfo() -> dict[str, int]:
    path = Path("/proc/meminfo")
    if not path.exists():
        return {}
    result: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            key = parts[0].rstrip(":")
            try:
                result[key + "_kb"] = int(parts[1])
            except ValueError:
                pass
    return result


def parse_nvidia_csv(output: str, fields: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in output.splitlines():
        if not line.strip() or "failed" in line.lower():
            continue
        values = [value.strip() for value in line.split(",")]
        row: dict[str, Any] = {}
        for key, value in zip(fields, values):
            try:
                row[key] = float(value) if "." in value else int(value)
            except ValueError:
                row[key] = value
        rows.append(row)
    return rows


def hardware_snapshot(label: str) -> dict[str, Any]:
    gpu_fields = [
        "index",
        "name",
        "uuid",
        "memory_total_mb",
        "memory_used_mb",
        "memory_free_mb",
        "utilization_gpu_pct",
        "utilization_memory_pct",
        "temperature_gpu_c",
        "power_draw_w",
        "power_limit_w",
    ]
    gpu_output = capture_command_text(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ]
    )
    app_fields = ["pid", "process_name", "used_memory_mb"]
    app_output = capture_command_text(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    disk = shutil.disk_usage(str(JOB_ROOT.parent if JOB_ROOT.parent.exists() else Path("/tmp")))
    return {
        "label": label,
        "time": time.time(),
        "hostname": os.uname().nodename if hasattr(os, "uname") else "",
        "cpu_count": os.cpu_count(),
        "loadavg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "memory": parse_meminfo(),
        "disk": {"path": str(JOB_ROOT.parent), "total": disk.total, "used": disk.used, "free": disk.free},
        "gpus": parse_nvidia_csv(gpu_output, gpu_fields),
        "gpu_processes": parse_nvidia_csv(app_output, app_fields),
        "backend_url": BACKEND_URL,
        "backend_batch_url": BACKEND_BATCH_URL,
        "backend_ready_timeout_s": BACKEND_READY_TIMEOUT_S,
        "full_audio_url": FULL_AUDIO_URL,
    }


def start_hardware_sampler(
    snapshots: list[dict[str, Any]], interval_s: float, prefix: str
) -> tuple[threading.Event, threading.Thread] | None:
    if interval_s <= 0:
        return None

    stop_event = threading.Event()

    def sample_loop() -> None:
        count = 0
        while not stop_event.wait(interval_s):
            count += 1
            try:
                snapshots.append(hardware_snapshot(f"{prefix}_{count:04d}"))
            except Exception as exc:
                snapshots.append({"label": f"{prefix}_{count:04d}", "time": time.time(), "error": str(exc)})

    thread = threading.Thread(target=sample_loop, name="hardware-sampler", daemon=True)
    thread.start()
    return stop_event, thread


def stop_hardware_sampler(handle: tuple[threading.Event, threading.Thread] | None) -> None:
    if handle is None:
        return
    stop_event, thread = handle
    stop_event.set()
    thread.join(timeout=5)


def summarize_hardware(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    gpu_rows = [
        gpu
        for snapshot in snapshots
        for gpu in snapshot.get("gpus", [])
        if isinstance(gpu, dict)
    ]
    process_rows = [
        process
        for snapshot in snapshots
        for process in snapshot.get("gpu_processes", [])
        if isinstance(process, dict)
    ]
    power_values = [float(row["power_draw_w"]) for row in gpu_rows if isinstance(row.get("power_draw_w"), (int, float))]
    memory_values = [
        float(row["memory_used_mb"]) for row in gpu_rows if isinstance(row.get("memory_used_mb"), (int, float))
    ]
    util_values = [
        float(row["utilization_gpu_pct"])
        for row in gpu_rows
        if isinstance(row.get("utilization_gpu_pct"), (int, float))
    ]
    process_memory_values = [
        float(row["used_memory_mb"])
        for row in process_rows
        if isinstance(row.get("used_memory_mb"), (int, float))
    ]
    return {
        "sample_count": len(snapshots),
        "gpu_memory_used_mb_max": round(max(memory_values), 1) if memory_values else None,
        "gpu_utilization_pct_max": round(max(util_values), 1) if util_values else None,
        "gpu_power_draw_w_max": round(max(power_values), 1) if power_values else None,
        "gpu_power_draw_w_avg": round(sum(power_values) / len(power_values), 1) if power_values else None,
        "gpu_process_memory_mb_max": round(max(process_memory_values), 1) if process_memory_values else None,
    }


def make_args(settings: JobSettings) -> argparse.Namespace:
    return argparse.Namespace(**asdict(settings))


def backend_health_url() -> str:
    if not BACKEND_URL:
        return ""
    if "/v1/" in BACKEND_URL:
        return BACKEND_URL.split("/v1/", 1)[0] + "/health"
    return BACKEND_URL.rsplit("/", 1)[0] + "/health"


def wait_for_backend_ready(timeout_s: float = BACKEND_READY_TIMEOUT_S) -> dict[str, Any]:
    url = backend_health_url()
    if not url:
        return {"checked": False, "reason": "backend_url_not_configured"}

    started = time.perf_counter()
    attempts = 0
    last_error = ""
    while True:
        attempts += 1
        try:
            response = requests.get(url, timeout=5)
            if 200 <= response.status_code < 300:
                info: dict[str, Any] = {
                    "checked": True,
                    "ready": True,
                    "url": url,
                    "attempts": attempts,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                    "status_code": response.status_code,
                }
                try:
                    payload = response.json()
                    if isinstance(payload, dict):
                        info["payload"] = payload
                except ValueError:
                    pass
                return info
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

        elapsed = time.perf_counter() - started
        if elapsed >= timeout_s:
            raise RuntimeError(
                f"backend not ready after {round(elapsed, 3)}s at {url}: {last_error}"
            )
        time.sleep(min(BACKEND_READY_INTERVAL_S, max(0.1, timeout_s - elapsed)))


def clean_backend_call(info: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in info.items() if value is not None}


def with_backend_call(result: Any, info: dict[str, Any]) -> Any:
    if not isinstance(result, dict):
        return result
    copied = dict(result)
    copied[BACKEND_CALL_KEY] = clean_backend_call(info)
    return copied


def backend_call_from_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {}
    info = result.get(BACKEND_CALL_KEY)
    return dict(info) if isinstance(info, dict) else {}


def result_elapsed_from_backend(result: Any) -> float | None:
    if not isinstance(result, dict):
        return None
    elapsed = result.get("elapsed")
    if isinstance(elapsed, (int, float)):
        return round(float(elapsed), 3)
    return None


def chunk_stat_template(index: int, chunk: AudioChunk, elapsed_s: float) -> dict[str, Any]:
    return {
        "index": index,
        "start_ms": chunk.start_ms,
        "end_ms": chunk.end_ms,
        "duration_ms": chunk.end_ms - chunk.start_ms,
        "elapsed_s": elapsed_s,
        "segment_count": 0,
        "label": chunk.label,
        "parent_index": chunk.parent_index,
        "part": chunk.part,
    }


def mark_empty_initial_chunk_failure(stat: dict[str, Any], chunk: AudioChunk) -> None:
    """Speech segments with no recognition look like missing minutes in the SRT; treat them as failed so retry runs."""
    if (
        stat.get("ok")
        and chunk.label == "initial"
        and int(stat.get("segment_count") or 0) == 0
        and int(stat.get("text_len") or 0) == 0
        and not stat.get("cues_cut_without_hotwords")
    ):
        stat["ok"] = False
        stat["error"] = "empty_recognition"


def ensure_chunk_stats(
    indexed_chunks: list[tuple[int, AudioChunk]],
    stats: list[dict[str, Any]],
    *,
    elapsed_s: float,
) -> list[dict[str, Any]]:
    """Every planned chunk must have exactly one stat row before assembly (concurrent batches must not drop one)."""
    by_index = {int(stat["index"]): stat for stat in stats if isinstance(stat.get("index"), int)}
    complete: list[dict[str, Any]] = []
    for index, chunk in indexed_chunks:
        if index in by_index:
            complete.append(by_index[index])
            continue
        complete.append(
            {
                **chunk_stat_template(index, chunk, elapsed_s),
                "ok": False,
                "error": "missing_chunk_result",
            }
        )
    complete.sort(key=lambda item: item["index"])
    return complete


def build_chunk_coverage(
    chunks: list[AudioChunk],
    initial_stats: list[dict[str, Any]],
    retry_stats: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    initial_by_index = {int(stat["index"]): stat for stat in initial_stats if isinstance(stat.get("index"), int)}
    recovered: set[int] = set()
    for stat in retry_stats:
        if not stat.get("ok"):
            continue
        parent = stat.get("parent_index")
        recovered.add(int(parent if parent is not None else stat["index"]))
    coverage: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        initial = initial_by_index.get(index)
        if initial and initial.get("ok"):
            status = "ok"
        elif index in recovered:
            status = "ok"
        elif initial is None:
            status = "missing"
        else:
            status = "failed"
        coverage.append(
            {
                "index": index,
                "start_ms": chunk.start_ms,
                "end_ms": chunk.end_ms,
                "duration_ms": chunk.end_ms - chunk.start_ms,
                "label": chunk.label,
                "status": status,
                "segment_count": int((initial or {}).get("segment_count") or 0),
                "error": (initial or {}).get("error"),
            }
        )
    return coverage


def item_elapsed_from_backend(
    backend_result_elapsed_s: float | None,
    previous_backend_result_elapsed_s: float | None,
    backend_call: dict[str, Any],
) -> float | None:
    if backend_result_elapsed_s is None:
        return None
    # In backend fallback_single mode, each result's elapsed is cumulative from
    # the batch request start. Diffing adjacent results approximates per-item
    # model time without modifying the shared backend.
    sequential_fallback = backend_call.get("fallback") == "single" or bool(backend_call.get("batch_skipped"))
    if not sequential_fallback:
        return None
    if previous_backend_result_elapsed_s is None:
        return round(backend_result_elapsed_s, 3)
    return round(max(0.0, backend_result_elapsed_s - previous_backend_result_elapsed_s), 3)


def generate_with_fallback(inputs: list[str], settings: JobSettings) -> list[Any]:
    batch_error: str | None = None
    if BACKEND_BATCH_URL and len(inputs) > 1:
        call_id = uuid.uuid4().hex[:12]
        data = {
            "sample_rate": str(settings.sample_rate),
            "language": settings.language,
            "itn": "true" if settings.itn else "false",
            "hotwords": json.dumps(settings.hotwords or [], ensure_ascii=False),
            "model": ASR_MODEL_NAME,
            "batch_size": str(max(1, min(settings.batch_size, len(inputs)))),
            "batch_size_s": str(settings.batch_size_s),
        }
        files: list[tuple[str, tuple[str, Any, str]]] = []
        open_files = []
        try:
            for input_path in inputs:
                audio_file = open(input_path, "rb")
                open_files.append(audio_file)
                files.append(("audios", (Path(input_path).name, audio_file, "audio/wav")))
            request_started = time.perf_counter()
            with model_stats.call(ASR_MODEL_NAME, items=len(inputs)):
                response = requests.post(
                    BACKEND_BATCH_URL,
                    data=data,
                    files=files,
                    timeout=(10, max(600, 300 * len(inputs))),
                )
                request_elapsed_s = round(time.perf_counter() - request_started, 3)
                response.raise_for_status()
            payload = response.json()
            results = payload.get("results") if isinstance(payload, dict) else None
            if isinstance(results, list) and len(results) == len(inputs):
                batch_ok = bool(payload.get("ok"))
                fallback = payload.get("fallback")
                call_info = {
                    "call_id": call_id,
                    "transport": "backend_batch",
                    "input_count": len(inputs),
                    "batch_size": max(1, min(settings.batch_size, len(inputs))),
                    "batch_attempted": True,
                    "batch_ok": batch_ok,
                    "fallback": fallback,
                    "batch_skipped": payload.get("batch_skipped"),
                    "batch_decode_mode": payload.get("batch_decode_mode"),
                    "fallback_count": payload.get("fallback_count") or (len(inputs) if fallback else 0),
                    "batch_error": payload.get("error"),
                    "endpoint_elapsed_s": payload.get("elapsed"),
                    "request_elapsed_s": request_elapsed_s,
                    "status_code": response.status_code,
                }
                return [with_backend_call(result, call_info) for result in results]
            raise RuntimeError(f"invalid batch response: expected {len(inputs)} results")
        except Exception as exc:
            batch_error = f"{type(exc).__name__}: {exc}"
            if not BACKEND_URL:
                raise
        finally:
            for audio_file in open_files:
                audio_file.close()

    if BACKEND_URL:
        results: list[Any] = []
        for input_path in inputs:
            call_id = uuid.uuid4().hex[:12]
            data = {
                "sample_rate": str(settings.sample_rate),
                "language": settings.language,
                "itn": "true" if settings.itn else "false",
                "hotwords": json.dumps(settings.hotwords or [], ensure_ascii=False),
                "model": ASR_MODEL_NAME,
            }
            request_started = time.perf_counter()
            with model_stats.call(ASR_MODEL_NAME), open(input_path, "rb") as audio_file:
                response = requests.post(
                    BACKEND_URL,
                    data=data,
                    files={"audio": (Path(input_path).name, audio_file, "audio/wav")},
                    timeout=(10, 300),
                )
                request_elapsed_s = round(time.perf_counter() - request_started, 3)
                response.raise_for_status()
            call_info = {
                "call_id": call_id,
                "transport": "backend_single",
                "input_count": 1,
                "batch_attempted": bool(batch_error),
                "batch_ok": False if batch_error else None,
                "fallback": "request_single" if batch_error else None,
                "fallback_count": 1 if batch_error else 0,
                "batch_error": batch_error,
                "request_elapsed_s": request_elapsed_s,
                "status_code": response.status_code,
            }
            results.append(with_backend_call(response.json(), call_info))
        return results

    # PanShi-ASR-2.0 runs as its own server (asr_server.py); there is no in-process model to fall back to.
    raise RuntimeError("ASR_BACKEND_URL and ASR_BACKEND_BATCH_URL are both empty")


def transcribe_full_audio(
    wav_path: Path,
    duration_ms: int,
    settings: JobSettings,
) -> tuple[list[SubtitleSegment], list[dict[str, Any]], dict[str, Any]]:
    if not settings.full_audio_url:
        raise RuntimeError("full_audio_url is not configured")

    attempts: list[dict[str, Any]] = []
    max_attempts = max(1, settings.full_audio_retries + 1)
    last_error = "unknown"

    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        try:
            data = {
                "language": settings.language,
                "hotwords": ",".join(settings.hotwords or []),
                "spk": "false",
            }
            with wav_path.open("rb") as audio_file:
                response = requests.post(
                    settings.full_audio_url,
                    data=data,
                    files={"file": (wav_path.name, audio_file, "audio/wav")},
                    timeout=(10, settings.full_audio_timeout_s),
                )
            elapsed_s = round(time.perf_counter() - started, 3)
            attempt_info = {"attempt": attempt, "elapsed_s": elapsed_s, "status_code": response.status_code}
            attempts.append(attempt_info)
            if response.status_code >= 400:
                last_error = f"HTTP {response.status_code}: {response.text[:500]}"
                attempt_info["error"] = last_error
                if attempt < max_attempts:
                    time.sleep(min(30, 2 * attempt))
                    continue
                break

            try:
                result = response.json()
            except ValueError:
                last_error = f"non-json response: {response.text[:500]}"
                attempt_info["error"] = last_error
                if attempt < max_attempts:
                    time.sleep(min(30, 2 * attempt))
                    continue
                break

            segments = segments_from_response(result, settings.max_chars)
            stats = [
                {
                    "index": 1,
                    "start_ms": 0,
                    "end_ms": duration_ms,
                    "duration_ms": duration_ms,
                    "elapsed_s": elapsed_s,
                    "segment_count": len(segments),
                    "ok": True,
                    "label": "full_audio",
                    "timestamp_source": timestamp_source(result),
                    "text_len": text_length(result),
                    "backend_processing_time_s": result.get("processing_time"),
                    "backend_rtf": result.get("rtf"),
                    "backend_duration_s": result.get("duration"),
                    "attempts": attempts,
                }
            ]
            return segments, stats, result
        except Exception as exc:
            elapsed_s = round(time.perf_counter() - started, 3)
            last_error = f"{type(exc).__name__}: {exc}"
            attempts.append({"attempt": attempt, "elapsed_s": elapsed_s, "error": last_error})
            if attempt < max_attempts:
                time.sleep(min(30, 2 * attempt))

    failed_stats = [
        {
            "index": 1,
            "start_ms": 0,
            "end_ms": duration_ms,
            "duration_ms": duration_ms,
            "elapsed_s": sum(float(item.get("elapsed_s") or 0) for item in attempts),
            "segment_count": 0,
            "ok": False,
            "label": "full_audio",
            "error": last_error,
            "attempts": attempts,
        }
    ]
    raise RuntimeError(json.dumps(failed_stats[0], ensure_ascii=False))


def timestamp_source(result: Any) -> str:
    if not isinstance(result, dict):
        return "none"
    for key in ("sentence_info", "segments", "sentences", "chunks"):
        if isinstance(result.get(key), list) and result[key]:
            return key
    if result.get("timestamp") or result.get("timestamps"):
        return "token_timestamp"
    if isinstance(result.get("raw"), list):
        for raw_item in result["raw"]:
            if isinstance(raw_item, dict) and (raw_item.get("timestamp") or raw_item.get("timestamps")):
                return "raw_token_timestamp"
    if result.get("text") or result.get("transcript"):
        return "text_fallback"
    return "none"


def text_length(result: Any) -> int:
    if not isinstance(result, dict):
        return 0
    text = result.get("raw_text") or result.get("text") or result.get("transcript") or ""
    if text:
        return len(str(text))
    total = 0
    for key in ("sentence_info", "segments", "sentences", "chunks"):
        items = result.get(key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    total += len(str(item.get("text") or item.get("sentence") or ""))
    return total


def effective_pipeline(settings: JobSettings) -> str:
    return "full" if settings.full_audio_url else "chunked"


def normalize_language(value: str) -> str:
    return (value or "").strip().lower()


def auto_full_audio_skip_reason(language: str) -> str:
    normalized = normalize_language(language)
    if normalized and normalized in AUTO_SKIP_FULL_AUDIO_LANGUAGES:
        return f"language={language!r} matched STT_AUTO_SKIP_FULL_AUDIO_LANGUAGES"
    return ""


def build_job_settings(
    *,
    model: str,
    language: str,
    sample_rate: int,
    hotwords: str,
    itn: bool,
    parallel: int,
    asr_workers: Optional[int],
    batch_size: int,
    batch_size_s: int,
    skip_silence: bool,
    silence_threshold: str,
    min_silence_s: float,
    speech_pad_ms: int,
    min_speech_ms: int,
    max_chunk_ms: int,
    merge_gap_ms: int,
    retry_failed_chunks: bool,
    retry_chunk_ms: int,
    retry_final_chunk_ms: int,
    line_width: int,
    max_chars: int,
    merge_subtitles: bool,
    max_cue_duration_ms: int,
    max_cue_gap_ms: int,
    cleanup_intermediate: bool,
    hardware_sample_interval_s: float,
    full_audio_retries: int,
    full_audio_timeout_s: int,
    schedule_long_chunks_first: bool,
    auto_min_text_chars_per_min: float,
    auto_min_segments_per_hour: float,
    vad: bool = False,
    vad_max_segment_ms: int = DEFAULT_VAD_MAX_SEGMENT_MS,
    gap_fill_min_ms: int = DEFAULT_GAP_FILL_MIN_MS,
    align: bool = False,
    hotword_correction: bool = True,
) -> tuple[JobSettings, str]:
    mode = STT_MODEL_MODES.get(model.strip().lower())
    if mode is None:
        raise HTTPException(
            status_code=400, detail=f"unsupported model={model!r}; use {ASR_MODEL_NAME}, {ASR_MODEL_NAME}-full or auto"
        )
    skip_reason = auto_full_audio_skip_reason(language) if mode == "auto" else ""
    full_audio_url = ""
    if mode != "chunked" and not skip_reason:
        full_audio_url = FULL_AUDIO_URL
    if mode != "chunked" and not full_audio_url and not skip_reason:
        raise HTTPException(status_code=400, detail="full-audio mode is not configured on this server (ASR_FULL_AUDIO_URL)")

    effective_asr_workers = asr_workers
    if effective_asr_workers is None:
        effective_asr_workers = DEFAULT_ASR_WORKERS
    if align and (max_chunk_ms <= 0 or max_chunk_ms > ALIGN_MAX_CHUNK_MS):
        # The aligner takes at most 180 s per chunk.
        max_chunk_ms = ALIGN_MAX_CHUNK_MS

    settings = JobSettings(
        language=language,
        sample_rate=sample_rate,
        hotwords=parse_hotwords(hotwords),
        hotword_correction=hotword_correction,
        itn=itn,
        parallel=max(1, parallel),
        asr_workers=max(1, effective_asr_workers),
        batch_size=max(1, batch_size),
        batch_size_s=max(1, batch_size_s),
        skip_silence=skip_silence,
        silence_threshold=silence_threshold,
        min_silence_s=min_silence_s,
        speech_pad_ms=speech_pad_ms,
        min_speech_ms=min_speech_ms,
        max_chunk_ms=max_chunk_ms,
        merge_gap_ms=merge_gap_ms,
        retry_failed_chunks=retry_failed_chunks,
        retry_chunk_ms=retry_chunk_ms,
        retry_final_chunk_ms=retry_final_chunk_ms,
        line_width=line_width,
        max_chars=max_chars,
        merge_subtitles=merge_subtitles,
        max_cue_duration_ms=max(300, max_cue_duration_ms),
        max_cue_gap_ms=max(0, max_cue_gap_ms),
        cleanup_intermediate=cleanup_intermediate,
        full_audio_url=full_audio_url,
        hardware_sample_interval_s=max(0.0, hardware_sample_interval_s),
        full_audio_retries=max(0, full_audio_retries),
        full_audio_timeout_s=max(60, full_audio_timeout_s),
        schedule_long_chunks_first=schedule_long_chunks_first,
        auto_fallback_to_chunked=mode == "auto",
        auto_skip_full_audio_reason=skip_reason,
        auto_min_text_chars_per_min=max(0.0, auto_min_text_chars_per_min),
        auto_min_segments_per_hour=max(0.0, auto_min_segments_per_hour),
        segmenter="vad" if vad else "silence",
        vad_max_segment_ms=max(1000, vad_max_segment_ms),
        gap_fill_min_ms=max(0, gap_fill_min_ms),
        align=align,
    )
    if mode == "auto":
        effective_model = "auto-chunked" if skip_reason else "auto"
    else:
        effective_model = f"{ASR_MODEL_NAME}-full" if full_audio_url else ASR_MODEL_NAME
    return settings, effective_model


def enqueue_srt_job(
    *,
    input_path: Path,
    requested_model: str,
    settings: JobSettings,
    effective_model: str,
    input_source: dict[str, Any],
) -> JSONResponse:
    job_id = uuid.uuid4().hex
    path = job_dir(job_id)
    path.mkdir(parents=True, exist_ok=False)
    write_status(
        job_id,
        status="queued",
        stage="queued",
        job_id=job_id,
        created_at=time.time(),
        model=effective_model,
        requested_model=requested_model,
        input_source=input_source,
        settings=asdict(settings),
    )
    _job_executor.submit(model_stats.bind_job("stt", job_id, process_job), job_id, input_path, settings)

    return JSONResponse(
        {
            "job_id": job_id,
            "status": "queued",
            "status_url": f"/v1/stt/srt-jobs/{job_id}",
            "srt_url": f"/v1/stt/srt-jobs/{job_id}/result.srt",
            "report_url": f"/v1/stt/srt-jobs/{job_id}/report.json",
        }
    )


# Same mapping as aligner_server.aligner_language. This process cannot import that
# module: it lives in /srv/aligner and needs numpy/soundfile from /opt/speech-venv;
# uvicorn stt_job_server runs with the base interpreter (PYTHONPATH is /srv/srt).
ALIGNER_LANGUAGES = {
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


def aligner_language(value: str) -> str | None:
    key = (value or "").strip().lower().replace("_", "-")
    if key in ALIGNER_LANGUAGES:
        return ALIGNER_LANGUAGES[key]
    return ALIGNER_LANGUAGES.get(key.split("-", 1)[0])


# auto 探测只放行：对齐器认 ∩ 开放接口原文 ∩ 识别模型能点名。粤语对外仍记 zh-CN。
PROBE_ALIGNABLE_CODES = {
    "Chinese": "zh-CN",
    "Cantonese": "zh-CN",
    "English": "en",
    "Japanese": "ja",
    "Korean": "ko",
}
PROBE_SHORT_MS = 1000
PROBE_MAX_CHUNKS = 3


def probe_alignable_language(value: str) -> str | None:
    """Map a model or caller language name to zh-CN/en/ja/ko, or None if auto must not continue."""
    name = aligner_language(value)
    if not name:
        return None
    return PROBE_ALIGNABLE_CODES.get(name)


def select_probe_chunks(chunks: list[AudioChunk], min_speech_ms: int) -> list[AudioChunk]:
    """First speech chunk(s) for language probe: skip gap fill; take the first usable stretch, and if it is
    shorter than a second, add the next ones (at most three)."""
    speech = [
        chunk for chunk in chunks
        if (chunk.label or "initial") != "gap" and (chunk.end_ms - chunk.start_ms) >= min_speech_ms
    ]
    if not speech:
        return []
    picked = [speech[0]]
    if speech[0].end_ms - speech[0].start_ms < PROBE_SHORT_MS:
        picked.extend(speech[1:PROBE_MAX_CHUNKS])
    return picked[:PROBE_MAX_CHUNKS]


def vote_probe_language(detected: list[str]) -> dict[str, Any]:
    """Majority of alignable codes among non-empty detections. One stretch uses that stretch."""
    votes: list[dict[str, Any]] = []
    nonempty: list[str] = []
    for raw in detected:
        text = str(raw or "").strip()
        code = probe_alignable_language(text) if text else None
        votes.append({"detected_language": text or None, "language": code})
        if text:
            nonempty.append(code or "")
    if not nonempty:
        return {"ok": False, "reason": "undetected", "votes": votes}
    alignable = [code for code in nonempty if code]
    if not alignable:
        return {
            "ok": False,
            "reason": "unsupported",
            "votes": votes,
            "detected_language": next((item["detected_language"] for item in votes if item["detected_language"]), None),
        }
    top, count = Counter(alignable).most_common(1)[0]
    if count * 2 <= len(nonempty):
        return {"ok": False, "reason": "mixed", "votes": votes}
    return {"ok": True, "language": top, "detected_language": top, "votes": votes}


def probe_language(
    input_path: Path,
    sample_rate: int = 16000,
    min_speech_ms: int = 350,
) -> dict[str, Any]:
    """Guess the source language from the first speech stretches (VAD + ASR with language=auto)."""
    work = Path(tempfile.mkdtemp(prefix="stt-probe-"))
    try:
        wav_path = work / "audio_16k_mono.wav"
        convert_to_wav(input_path, wav_path, sample_rate)
        chunks_dir = work / "chunks"
        chunks_dir.mkdir()
        settings = JobSettings(
            language="auto",
            sample_rate=sample_rate,
            min_speech_ms=min_speech_ms,
            skip_silence=True,
            segmenter="vad",
            vad_url=VAD_URL,
            gap_fill_min_ms=0,
        )
        chunks, info = build_audio_chunks_with_info(wav_path, chunks_dir, make_args(settings))
        picked = select_probe_chunks(chunks, min_speech_ms)
        if not picked:
            return {"ok": False, "reason": "no_speech", "votes": [], "audio": info}
        results = generate_with_fallback([str(chunk.path) for chunk in picked], settings)
        detected: list[str] = []
        for result in results:
            if not isinstance(result, dict) or result.get("ok") is False:
                detected.append("")
                continue
            detected.append(str(result.get("detected_language") or "").strip())
        out = vote_probe_language(detected)
        out["audio"] = info
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def align_language(settings: JobSettings, result: dict[str, Any]) -> str | None:
    """The language sent to the aligner: the request's when it knows it, else the recognizer's guess."""
    if aligner_language(settings.language):
        return settings.language
    detected = str(result.get("detected_language") or "").strip()
    if detected and aligner_language(detected):
        return detected
    return None


def align_batch_results(
    chunks: list[AudioChunk],
    results: list[Any],
    settings: JobSettings,
) -> dict[int, dict[str, Any]]:
    """Force-align each successfully recognized chunk. Returns {position: {"ok", "items"|"error", "text"}}; chunks
    with no text are left out, and a failed aligner call marks every chunk of that language as failed (callers then
    keep the backend timestamps)."""
    todo: list[tuple[int, Path, str, dict[str, Any]]] = []
    for position, chunk in enumerate(chunks):
        result = results[position] if position < len(results) else {}
        if not isinstance(result, dict) or result.get("ok") is False:
            continue
        text = clean_text(result.get("text") or "")
        if text:
            todo.append((position, Path(chunk.path), text, result))
    if not todo:
        return {}
    out: dict[int, dict[str, Any]] = {}
    groups: dict[str, list[tuple[int, Path, str]]] = defaultdict(list)
    for position, path, text, result in todo:
        language = align_language(settings, result)
        if not language:
            out[position] = {
                "ok": False,
                "error": f"language {settings.language!r} is not supported by the aligner",
                "text": text,
            }
            continue
        groups[language].append((position, path, text))
    for language, items in groups.items():
        try:
            aligned = call_aligner(
                [(path, text) for _, path, text in items],
                language,
                settings.aligner_url,
                timeout_s=ALIGNER_TIMEOUT_S,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:500]
            for position, _, text in items:
                out[position] = {"ok": False, "error": error, "text": text}
            continue
        for (position, _, text), item in zip(items, aligned):
            out[position] = {
                **(item if isinstance(item, dict) else {"ok": False, "error": "bad aligner item"}),
                "text": text,
            }
    return out


def align_without_hotwords(
    chunks: list[AudioChunk], settings: JobSettings
) -> tuple[list[Any] | None, dict[int, dict[str, Any]], str]:
    """Hotwords go to the model as context, which also changes its punctuation and whether it writes down a short
    sound (嗯, 啊) at all; cues cut from that text would start and end elsewhere once hotwords are added. So with
    hotwords and alignment, the chunks are recognized once more without hotwords and the cues are cut from that
    recognition, then filled with the words heard with hotwords (refill_cues): hotwords change the words, not the cues.
    Returns that recognition's results (None when not needed or it failed), its alignments as align_batch_results
    does, and the error. Tried twice: a failed call or alignment here would put the hotword recognition's cues back."""
    if not (settings.align and settings.hotwords):
        return None, {}, ""
    plain = replace(settings, hotwords=[])
    results: list[Any] | None = None
    alignments: dict[int, dict[str, Any]] = {}
    error = ""
    for _ in range(2):
        try:
            results = generate_with_fallback([str(chunk.path) for chunk in chunks], plain)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:500]
            continue
        alignments = align_batch_results(chunks, results, plain)
        failed = [item.get("error") for item in alignments.values() if not item.get("ok")]
        if not failed:
            return results, alignments, ""
        error = f"alignment failed: {failed[0]}"[:500]
    return results, alignments, error


def transcribe_batch(
    indexed_chunks: list[tuple[int, AudioChunk]],
    settings: JobSettings,
) -> tuple[list[SubtitleSegment], list[dict[str, Any]]]:
    started = time.perf_counter()
    indices = [item[0] for item in indexed_chunks]
    chunks = [item[1] for item in indexed_chunks]
    try:
        results = generate_with_fallback([str(chunk.path) for chunk in chunks], settings)
    except Exception as exc:
        elapsed = round(time.perf_counter() - started, 3)
        stats = [
            {
                "index": index,
                "start_ms": chunk.start_ms,
                "end_ms": chunk.end_ms,
                "duration_ms": chunk.end_ms - chunk.start_ms,
                "elapsed_s": elapsed,
                "segment_count": 0,
                "ok": False,
                "label": chunk.label,
                "parent_index": chunk.parent_index,
                "part": chunk.part,
                "error": f"{type(exc).__name__}: {exc}",
            }
            for index, chunk in indexed_chunks
        ]
        return [], stats

    alignments = align_batch_results(chunks, results, settings) if settings.align else {}
    cut_results, cut_alignments, cut_error = align_without_hotwords(chunks, settings)
    segments: list[SubtitleSegment] = []
    stats: list[dict[str, Any]] = []
    elapsed = round(time.perf_counter() - started, 3)
    previous_backend_result_elapsed_s: float | None = None
    for position, chunk in enumerate(chunks):
        index = indices[position]
        result = results[position] if position < len(results) else {}
        backend_call = backend_call_from_result(result)
        backend_result_elapsed_s = result_elapsed_from_backend(result)
        backend_item_elapsed_s = item_elapsed_from_backend(
            backend_result_elapsed_s,
            previous_backend_result_elapsed_s,
            backend_call,
        )
        if backend_result_elapsed_s is not None:
            previous_backend_result_elapsed_s = backend_result_elapsed_s
        try:
            if not isinstance(result, dict):
                raise RuntimeError("missing or invalid backend result")
            if result.get("ok") is False:
                raise RuntimeError(str(result.get("error") or "backend returned ok=false"))
            local_segments: list[SubtitleSegment] = []
            source = timestamp_source(result)
            align_error = ""
            alignment = alignments.get(position)
            cut = cut_alignments.get(position)
            cut_used = False
            if cut is not None and cut.get("ok"):
                local_segments = segments_from_alignment(
                    cut["text"],
                    cut.get("items") or [],
                    settings.max_chars,
                    settings.max_cue_duration_ms,
                    pause_ms=settings.max_cue_gap_ms,
                )
            cut_result = cut_results[position] if cut_results is not None and position < len(cut_results) else None
            heard_nothing = (isinstance(cut_result, dict) and cut_result.get("ok") is not False
                             and not clean_text(cut_result.get("text") or ""))
            if heard_nothing:
                # Nothing heard here without hotwords: no cue either, whatever the model wrote with them (often the
                # hotwords themselves), so that hotwords do not add subtitles.
                local_segments, source, cut_used = [], "forced_alignment", True
            elif local_segments:
                # Cut without hotwords; the words heard with them go in (a cue they left empty keeps its own). Their
                # aligned times only break ties, so they still go in when the aligner failed on them.
                aligned = alignment is not None and alignment.get("ok")
                hot_text = clean_text(result.get("text") or "") if isinstance(result, dict) else ""
                local_segments = refill_cues(local_segments, hot_text, (alignment.get("items") or []) if aligned else [])
                if alignment is not None and not aligned:
                    align_error = str(alignment.get("error") or "aligner returned ok=false")[:500]
                source, cut_used = "forced_alignment", True
            elif alignment is not None:
                if alignment.get("ok"):
                    # A pause as long as the gap that keeps two cues apart (max_cue_gap_ms) ends a cue here too.
                    local_segments = segments_from_alignment(
                        alignment["text"],
                        alignment.get("items") or [],
                        settings.max_chars,
                        settings.max_cue_duration_ms,
                        pause_ms=settings.max_cue_gap_ms,
                    )
                    if local_segments:
                        source = "forced_alignment"
                    else:
                        align_error = "alignment produced no cues"
                else:
                    align_error = str(alignment.get("error") or "aligner returned ok=false")[:500]
            if not local_segments and not heard_nothing:
                # align=false, or the aligner failed for this chunk: same timestamps as before this switch existed.
                local_segments = segments_from_response(result, settings.max_chars)
            chunk_segments = offset_segments(local_segments, chunk.start_ms)
            segments.extend(chunk_segments)
            stat = {
                "index": index,
                "start_ms": chunk.start_ms,
                "end_ms": chunk.end_ms,
                "duration_ms": chunk.end_ms - chunk.start_ms,
                "elapsed_s": elapsed,
                "segment_count": len(chunk_segments),
                "ok": True,
                "label": chunk.label,
                "parent_index": chunk.parent_index,
                "part": chunk.part,
                "timestamp_source": source,
                "text_len": text_length(result),
                "backend_call": backend_call,
                "backend_result_elapsed_s": backend_result_elapsed_s,
                "backend_item_elapsed_s": backend_item_elapsed_s,
            }
            if align_error:
                stat["align_error"] = align_error
            if cut_used:
                stat["cues_cut_without_hotwords"] = True
            if cut_error:
                stat["without_hotwords_error"] = cut_error
            mark_empty_initial_chunk_failure(stat, chunk)
            stats.append(stat)
        except Exception as exc:
            stats.append(
                {
                    **chunk_stat_template(index, chunk, elapsed),
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "backend_call": backend_call,
                    "backend_result_elapsed_s": backend_result_elapsed_s,
                    "backend_item_elapsed_s": backend_item_elapsed_s,
                }
            )
    return segments, stats


def finish_cues(
    segments: list[SubtitleSegment], settings: JobSettings, pipeline: str, duration_ms: int
) -> list[SubtitleSegment]:
    """After merging: cues cut without hotwords show the words heard with them (merging went by the former), and
    aligned cues end CUE_END_PAD_MS later (never into the next cue; whole-file recognition is not aligned)."""
    segments = [replace(item, text=item.hot_text or item.text, hot_text="") for item in segments]
    if settings.align and pipeline.endswith("chunked"):
        segments = pad_cue_ends(segments, CUE_END_PAD_MS, duration_ms)
    return segments


def transcribe_chunks_server(
    chunks: list[AudioChunk],
    settings: JobSettings,
    job_id: str | None = None,
    phase: str = "asr",
) -> tuple[list[SubtitleSegment], list[dict[str, Any]]]:
    indexed = list(enumerate(chunks, start=1))
    scheduled = indexed
    if settings.schedule_long_chunks_first:
        scheduled = sorted(
            indexed,
            key=lambda item: item[1].end_ms - item[1].start_ms,
            reverse=True,
        )
    batches = [scheduled[i : i + settings.batch_size] for i in range(0, len(scheduled), settings.batch_size)]
    segments: list[SubtitleSegment] = []
    stats: list[dict[str, Any]] = []
    started = time.perf_counter()
    completed_chunks = 0
    ok_chunks = 0
    failed_chunks = 0
    empty_chunks = 0

    # A single GPU model instance is usually fastest and safest when fed larger batches.
    # Increase asr_workers only after proving the model/server stack is thread-safe.
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, settings.asr_workers)) as executor:
        future_map = {executor.submit(model_stats.carry(transcribe_batch), batch, settings): batch for batch in batches}
        for future in concurrent.futures.as_completed(future_map):
            batch_segments, batch_stats = future.result()
            segments.extend(batch_segments)
            stats.extend(batch_stats)
            completed_chunks += len(batch_stats)
            ok_chunks += sum(1 for stat in batch_stats if stat.get("ok"))
            failed_chunks += sum(1 for stat in batch_stats if not stat.get("ok"))
            empty_chunks += sum(1 for stat in batch_stats if stat.get("ok") and stat.get("segment_count") == 0)
            if job_id and (completed_chunks == len(indexed) or completed_chunks % 10 == 0):
                write_status(
                    job_id,
                    stage=phase,
                    progress={
                        "phase": phase,
                        "completed_chunks": completed_chunks,
                        "total_chunks": len(indexed),
                        "ok_chunks": ok_chunks,
                        "failed_chunks": failed_chunks,
                        "empty_chunks": empty_chunks,
                        "elapsed_s": round(time.perf_counter() - started, 3),
                    },
                )

    stats = ensure_chunk_stats(indexed, stats, elapsed_s=round(time.perf_counter() - started, 3))
    segments.sort(key=lambda item: (item.start_ms, item.end_ms))
    return segments, stats


def retry_failed_server(
    wav_path: Path,
    job_path: Path,
    failed_stats: list[dict[str, Any]],
    settings: JobSettings,
    job_id: str | None = None,
) -> tuple[list[SubtitleSegment], list[dict[str, Any]], list[dict[str, Any]]]:
    if not failed_stats or not settings.retry_failed_chunks:
        return [], [], []

    args = make_args(settings)
    all_segments: list[SubtitleSegment] = []
    all_stats: list[dict[str, Any]] = []
    level_summaries: list[dict[str, Any]] = []
    current_failed = failed_stats
    retry_levels = [settings.retry_chunk_ms]
    if settings.retry_final_chunk_ms and settings.retry_final_chunk_ms != settings.retry_chunk_ms:
        retry_levels.append(settings.retry_final_chunk_ms)

    for level, retry_ms in enumerate(retry_levels, start=1):
        if not current_failed:
            break
        retry_chunks = build_retry_chunks(
            wav_path,
            job_path / f"retry{level}",
            current_failed,
            retry_ms,
            args,
            f"retry{level}",
        )
        retry_segments, retry_stats = transcribe_chunks_server(retry_chunks, settings, job_id=job_id, phase=f"retry{level}")
        all_segments.extend(retry_segments)
        all_stats.extend(retry_stats)
        current_failed = [stat for stat in retry_stats if not stat.get("ok")]
        level_summaries.append(
            {
                "level": level,
                "chunk_ms": retry_ms,
                "failed_input_count": len(failed_stats) if level == 1 else level_summaries[-1]["remaining_failed_count"],
                "part_count": len(retry_chunks),
                "remaining_failed_count": len(current_failed),
                "empty_result_count": sum(1 for stat in retry_stats if stat.get("ok") and stat.get("segment_count") == 0),
            }
        )

    all_segments.sort(key=lambda item: (item.start_ms, item.end_ms))
    return all_segments, all_stats, level_summaries


def summarize_timestamp_sources(stats: list[dict[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for stat in stats:
        source = str(stat.get("timestamp_source") or "none")
        summary[source] = summary.get(source, 0) + 1
    return dict(sorted(summary.items()))


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return round(ordered[index], 3)


def summarize_request_stats(stats: list[dict[str, Any]]) -> dict[str, Any]:
    elapsed = [float(stat["elapsed_s"]) for stat in stats if isinstance(stat.get("elapsed_s"), (int, float))]
    backend_item_elapsed = [
        float(stat["backend_item_elapsed_s"])
        for stat in stats
        if isinstance(stat.get("backend_item_elapsed_s"), (int, float))
    ]
    errors: dict[str, int] = {}
    for stat in stats:
        if stat.get("ok"):
            continue
        error = str(stat.get("error") or "unknown")
        if len(error) > 180:
            error = error[:180] + "..."
        errors[error] = errors.get(error, 0) + 1

    return {
        "count": len(stats),
        "ok_count": sum(1 for stat in stats if stat.get("ok")),
        "failed_count": sum(1 for stat in stats if not stat.get("ok")),
        "empty_result_count": sum(1 for stat in stats if stat.get("ok") and stat.get("segment_count") == 0),
        "elapsed_s_avg": round(sum(elapsed) / len(elapsed), 3) if elapsed else None,
        "elapsed_s_p50": percentile(elapsed, 0.50),
        "elapsed_s_p95": percentile(elapsed, 0.95),
        "elapsed_s_max": round(max(elapsed), 3) if elapsed else None,
        "backend_item_elapsed_s_count": len(backend_item_elapsed),
        "backend_item_elapsed_s_avg": round(sum(backend_item_elapsed) / len(backend_item_elapsed), 3)
        if backend_item_elapsed
        else None,
        "backend_item_elapsed_s_p50": percentile(backend_item_elapsed, 0.50),
        "backend_item_elapsed_s_p95": percentile(backend_item_elapsed, 0.95),
        "backend_item_elapsed_s_max": round(max(backend_item_elapsed), 3) if backend_item_elapsed else None,
        "errors": errors,
    }


def summarize_backend_calls(stats: list[dict[str, Any]]) -> dict[str, Any]:
    chunk_transport_counts: dict[str, int] = {}
    calls: dict[str, dict[str, Any]] = {}
    chunks_with_metadata = 0

    for index, stat in enumerate(stats):
        info = stat.get("backend_call")
        if not isinstance(info, dict) or not info:
            continue
        chunks_with_metadata += 1
        transport = str(info.get("transport") or "unknown")
        chunk_transport_counts[transport] = chunk_transport_counts.get(transport, 0) + 1
        call_id = str(info.get("call_id") or f"stat-{index}")
        calls.setdefault(call_id, info)

    call_items = list(calls.values())
    call_transport_counts: dict[str, int] = {}
    batch_errors: dict[str, int] = {}
    request_elapsed: list[float] = []
    endpoint_elapsed: list[float] = []

    for info in call_items:
        transport = str(info.get("transport") or "unknown")
        call_transport_counts[transport] = call_transport_counts.get(transport, 0) + 1
        error = info.get("batch_error")
        if error:
            error_text = str(error)
            if len(error_text) > 180:
                error_text = error_text[:180] + "..."
            batch_errors[error_text] = batch_errors.get(error_text, 0) + 1
        if isinstance(info.get("request_elapsed_s"), (int, float)):
            request_elapsed.append(float(info["request_elapsed_s"]))
        if isinstance(info.get("endpoint_elapsed_s"), (int, float)):
            endpoint_elapsed.append(float(info["endpoint_elapsed_s"]))

    return {
        "chunk_count": len(stats),
        "chunks_with_metadata": chunks_with_metadata,
        "chunk_transport_counts": dict(sorted(chunk_transport_counts.items())),
        "unique_call_count": len(call_items),
        "call_transport_counts": dict(sorted(call_transport_counts.items())),
        "batch_attempted_call_count": sum(1 for info in call_items if info.get("batch_attempted")),
        "batch_ok_call_count": sum(1 for info in call_items if info.get("batch_attempted") and info.get("batch_ok")),
        "batch_fallback_call_count": sum(
            1 for info in call_items if info.get("batch_attempted") and (info.get("fallback") or info.get("batch_ok") is False)
        ),
        "batch_skipped_call_count": sum(1 for info in call_items if info.get("batch_skipped")),
        "batch_fallback_chunk_count": sum(
            1
            for stat in stats
            if isinstance(stat.get("backend_call"), dict)
            and stat["backend_call"].get("batch_attempted")
            and (stat["backend_call"].get("fallback") or stat["backend_call"].get("batch_ok") is False)
        ),
        "batch_skipped_chunk_count": sum(
            1
            for stat in stats
            if isinstance(stat.get("backend_call"), dict) and stat["backend_call"].get("batch_skipped")
        ),
        "request_elapsed_s_avg": round(sum(request_elapsed) / len(request_elapsed), 3) if request_elapsed else None,
        "request_elapsed_s_p95": percentile(request_elapsed, 0.95),
        "request_elapsed_s_max": round(max(request_elapsed), 3) if request_elapsed else None,
        "endpoint_elapsed_s_avg": round(sum(endpoint_elapsed) / len(endpoint_elapsed), 3) if endpoint_elapsed else None,
        "endpoint_elapsed_s_p95": percentile(endpoint_elapsed, 0.95),
        "endpoint_elapsed_s_max": round(max(endpoint_elapsed), 3) if endpoint_elapsed else None,
        "batch_errors": batch_errors,
    }


def subtitle_text_chars(segments: list[SubtitleSegment]) -> int:
    return sum(len(segment.text or "") for segment in segments)


def evaluate_production_gate(
    *,
    status: str,
    duration_ms: int,
    segments: list[SubtitleSegment],
    raw_subtitle_segment_count: int,
    stats: list[dict[str, Any]],
    retry_stats: list[dict[str, Any]],
    remaining_failed: list[dict[str, Any]],
    timestamp_source_counts: dict[str, int],
    backend_summary: dict[str, Any],
    problem_summary: dict[str, Any],
    selected_pipeline: str,
    timings: dict[str, float],
    min_text_chars_per_min: float,
    min_segments_per_hour: float,
    align_requested: bool = False,
    no_speech: bool = False,
) -> dict[str, Any]:
    reasons: list[str] = []
    warnings: list[str] = []
    duration_min = max(duration_ms / 60000, 0.001)
    duration_hour = max(duration_ms / 3600000, 0.001)
    text_chars = subtitle_text_chars(segments)
    subtitle_count = len(segments)
    text_chars_per_min = text_chars / duration_min
    segments_per_hour = subtitle_count / duration_hour

    if status != "completed":
        reasons.append(f"status={status}")
    if remaining_failed:
        reasons.append(f"failed_chunk_count={len(remaining_failed)}")
    missing_chunk_count = int(problem_summary.get("missing_chunk_count") or 0)
    if missing_chunk_count:
        reasons.append(f"missing_chunk_count={missing_chunk_count}")
    incomplete_coverage = int(problem_summary.get("incomplete_chunk_coverage_count") or 0)
    if incomplete_coverage:
        reasons.append(f"incomplete_chunk_coverage_count={incomplete_coverage}")
    if no_speech:
        # Nothing was sent to the recognizer (VAD heard no speech, or silence throughout), or all it gave back were lone
        # interjections (drop_lone_interjections): no subtitles is the result.
        warnings.append("no_speech")
    else:
        if raw_subtitle_segment_count <= 0:
            reasons.append("raw_subtitle_segment_count=0")
        if subtitle_count <= 0:
            reasons.append("subtitle_segment_count=0")
    # Low density only warns: dramas with little dialogue fall under these thresholds too, and failing them threw
    # away subtitles that were right. Auto mode still uses the same thresholds to decide its fallback.
    if min_text_chars_per_min > 0 and text_chars_per_min < min_text_chars_per_min:
        warnings.append(f"subtitle_text_chars_per_min={text_chars_per_min:.2f}<{min_text_chars_per_min:.2f}")
    if min_segments_per_hour > 0 and segments_per_hour < min_segments_per_hour:
        warnings.append(f"subtitle_segments_per_hour={segments_per_hour:.2f}<{min_segments_per_hour:.2f}")

    aligned_sources = {
        "sentence_info",
        "segments",
        "sentences",
        "chunks",
        "token_timestamp",
        "raw_token_timestamp",
        "forced_alignment",
    }
    aligned_count = sum(int(timestamp_source_counts.get(source, 0)) for source in aligned_sources)
    text_fallback_count = int(timestamp_source_counts.get("text_fallback", 0))
    none_count = int(timestamp_source_counts.get("none", 0))
    if stats and aligned_count <= 0:
        reasons.append("timestamp_alignment_missing")
    if text_fallback_count:
        warnings.append(f"text_fallback_timestamp_chunks={text_fallback_count}")
    if none_count:
        warnings.append(f"missing_timestamp_chunks={none_count}")
    if align_requested:
        not_aligned = sum(int(count) for source, count in timestamp_source_counts.items() if source != "forced_alignment")
        if not_aligned:
            warnings.append(f"forced_alignment_fallback_chunks={not_aligned}")

    empty_count = int(problem_summary.get("empty_result_chunk_count") or 0) + int(
        problem_summary.get("retry_empty_result_chunk_count") or 0
    )
    if empty_count:
        warnings.append(f"empty_result_chunk_count={empty_count}")
    if retry_stats:
        warnings.append(f"retry_attempt_count={len(retry_stats)}")

    if backend_summary.get("batch_attempted_call_count") and backend_summary.get("batch_ok_call_count") == 0:
        warnings.append("true_batch_decode_not_active")
    if backend_summary.get("batch_fallback_call_count"):
        warnings.append(f"batch_fallback_call_count={backend_summary.get('batch_fallback_call_count')}")
    if backend_summary.get("batch_skipped_call_count"):
        warnings.append(f"batch_skipped_call_count={backend_summary.get('batch_skipped_call_count')}")

    total_s = float(timings.get("total") or 0)
    return {
        "passed": not reasons,
        "reasons": reasons,
        "warnings": warnings,
        "pipeline": selected_pipeline,
        "metrics": {
            "duration_ms": duration_ms,
            "total_s": round(total_s, 3),
            "realtime_factor": round(total_s / max(duration_ms / 1000, 0.001), 4) if total_s else None,
            "raw_subtitle_segment_count": raw_subtitle_segment_count,
            "subtitle_segment_count": subtitle_count,
            "subtitle_segments_per_hour": round(segments_per_hour, 3),
            "subtitle_text_chars": text_chars,
            "subtitle_text_chars_per_min": round(text_chars_per_min, 3),
            "min_text_chars_per_min": min_text_chars_per_min,
            "min_segments_per_hour": min_segments_per_hour,
            "aligned_timestamp_chunk_count": aligned_count,
            "timestamp_source_counts": timestamp_source_counts,
            "failed_chunk_count": len(remaining_failed),
            "initial_failed_chunk_count": int(problem_summary.get("initial_failed_chunk_count") or 0),
            "retry_attempt_failed_count": int(problem_summary.get("retry_attempt_failed_count") or 0),
            "empty_result_chunk_count": empty_count,
            "backend_unique_call_count": backend_summary.get("unique_call_count"),
            "backend_batch_ok_call_count": backend_summary.get("batch_ok_call_count"),
            "backend_batch_fallback_call_count": backend_summary.get("batch_fallback_call_count"),
            "backend_batch_skipped_call_count": backend_summary.get("batch_skipped_call_count"),
        },
    }


def evaluate_auto_quality(
    *,
    duration_ms: int,
    segments: list[SubtitleSegment],
    stats: list[dict[str, Any]],
    settings: JobSettings,
) -> dict[str, Any]:
    duration_min = max(duration_ms / 60000, 0.001)
    duration_hour = max(duration_ms / 3600000, 0.001)
    text_len = 0
    if stats:
        text_len = int(stats[0].get("text_len") or 0)
    if text_len <= 0:
        text_len = sum(len(segment.text or "") for segment in segments)
    segment_count = len(segments)
    failed_count = sum(1 for stat in stats if not stat.get("ok"))
    chars_per_min = text_len / duration_min
    segments_per_hour = segment_count / duration_hour

    reasons: list[str] = []
    if failed_count:
        reasons.append(f"full_audio_failed_count={failed_count}")
    if settings.auto_min_text_chars_per_min and chars_per_min < settings.auto_min_text_chars_per_min:
        reasons.append(
            f"text_chars_per_min {chars_per_min:.2f} < {settings.auto_min_text_chars_per_min:.2f}"
        )
    if settings.auto_min_segments_per_hour and segments_per_hour < settings.auto_min_segments_per_hour:
        reasons.append(
            f"segments_per_hour {segments_per_hour:.2f} < {settings.auto_min_segments_per_hour:.2f}"
        )

    return {
        "enabled": settings.auto_fallback_to_chunked,
        "accepted": not reasons,
        "fallback": bool(reasons),
        "reasons": reasons,
        "text_len": text_len,
        "text_chars_per_min": round(chars_per_min, 3),
        "segment_count": segment_count,
        "segments_per_hour": round(segments_per_hour, 3),
        "failed_count": failed_count,
        "thresholds": {
            "min_text_chars_per_min": settings.auto_min_text_chars_per_min,
            "min_segments_per_hour": settings.auto_min_segments_per_hour,
        },
    }


def process_job(job_id: str, input_path: Path, settings: JobSettings) -> None:
    job_path = job_dir(job_id)
    timings: dict[str, float] = {}
    chunk_summary: dict[str, Any] = {}
    initial_stats: list[dict[str, Any]] = []
    retry_stats: list[dict[str, Any]] = []
    retry_level_summaries: list[dict[str, Any]] = []
    segments: list[SubtitleSegment] = []
    time_events: list[dict[str, Any]] = []
    hardware_snapshots: list[dict[str, Any]] = []
    total_started = time.perf_counter()
    sampler_handle: tuple[threading.Event, threading.Thread] | None = None
    selected_pipeline = effective_pipeline(settings)
    planned_chunks: list[AudioChunk] = []
    auto_quality_gate: dict[str, Any] = {
        "enabled": settings.auto_fallback_to_chunked,
        "skipped_full_audio": bool(settings.auto_skip_full_audio_reason),
        "skip_reason": settings.auto_skip_full_audio_reason,
    }
    full_audio_preview_stats: list[dict[str, Any]] = []
    backend_ready: dict[str, Any] = {}

    try:
        add_time_event(time_events, total_started, "job_start")
        hardware_snapshots.append(hardware_snapshot("job_start"))
        sampler_handle = start_hardware_sampler(
            hardware_snapshots, settings.hardware_sample_interval_s, "job_sample"
        )
        write_status(job_id, status="running", stage="decode")
        wav_path = job_path / "audio_16k_mono.wav"
        add_time_event(time_events, total_started, "decode_start")
        started = time.perf_counter()
        convert_to_wav(input_path, wav_path, settings.sample_rate)
        timings["decode_to_wav"] = time.perf_counter() - started
        add_time_event(time_events, total_started, "decode_done", elapsed_s=round(timings["decode_to_wav"], 3))
        hardware_snapshots.append(hardware_snapshot("after_decode"))
        duration_ms = get_audio_duration_ms(wav_path)

        def run_chunked(mode: str) -> None:
            nonlocal chunk_summary
            nonlocal initial_stats
            nonlocal retry_stats
            nonlocal retry_level_summaries
            nonlocal segments
            nonlocal selected_pipeline
            nonlocal backend_ready
            nonlocal planned_chunks

            selected_pipeline = "auto-chunked" if mode.startswith("auto_") else "chunked"
            write_status(job_id, stage="chunk")
            chunks_dir = job_path / "chunks"
            chunks_dir.mkdir(exist_ok=True)
            add_time_event(time_events, total_started, "chunk_start")
            started = time.perf_counter()
            chunks, segmenter_info = build_audio_chunks_with_info(wav_path, chunks_dir, make_args(settings))
            planned_chunks = chunks
            timings["silence_detect_and_chunk"] = time.perf_counter() - started
            add_time_event(
                time_events,
                total_started,
                "chunk_done",
                elapsed_s=round(timings["silence_detect_and_chunk"], 3),
                chunk_count=len(chunks),
            )
            hardware_snapshots.append(hardware_snapshot("after_chunk"))

            sent_ms = sum(chunk.end_ms - chunk.start_ms for chunk in chunks)
            chunk_summary = {
                "mode": mode,
                "audio_duration_ms": duration_ms,
                "sent_audio_ms": sent_ms,
                "skipped_silence_ms": max(0, duration_ms - sent_ms),
                "chunk_count": len(chunks),
                **segmenter_info,
            }

            write_status(job_id, stage="backend_ready", chunk_count=len(chunks))
            add_time_event(time_events, total_started, "backend_ready_start", url=backend_health_url())
            started = time.perf_counter()
            backend_ready = wait_for_backend_ready()
            timings["backend_ready"] = time.perf_counter() - started
            add_time_event(
                time_events,
                total_started,
                "backend_ready_done",
                elapsed_s=round(timings["backend_ready"], 3),
                attempts=backend_ready.get("attempts"),
                status_code=backend_ready.get("status_code"),
            )

            write_status(job_id, stage="asr", chunk_count=len(chunks))
            add_time_event(time_events, total_started, "asr_start", chunk_count=len(chunks))
            hardware_snapshots.append(hardware_snapshot("before_asr"))
            started = time.perf_counter()
            segments, initial_stats = transcribe_chunks_server(chunks, settings, job_id=job_id, phase="asr")
            timings["stt_requests"] = time.perf_counter() - started
            add_time_event(
                time_events,
                total_started,
                "asr_done",
                elapsed_s=round(timings["stt_requests"], 3),
                failed_chunks=sum(1 for stat in initial_stats if not stat.get("ok")),
                empty_chunks=sum(1 for stat in initial_stats if stat.get("ok") and stat.get("segment_count") == 0),
            )
            hardware_snapshots.append(hardware_snapshot("after_asr"))

            failed = [stat for stat in initial_stats if not stat.get("ok")]
            if failed and settings.retry_failed_chunks:
                write_status(job_id, stage="retry", initial_failed_chunk_count=len(failed))
                add_time_event(time_events, total_started, "retry_start", failed_chunks=len(failed))
                hardware_snapshots.append(hardware_snapshot("before_retry"))
                started = time.perf_counter()
                retry_segments, retry_stats, retry_level_summaries = retry_failed_server(
                    wav_path, job_path, failed, settings, job_id=job_id
                )
                timings["retry_stt_requests"] = time.perf_counter() - started
                segments = sorted(segments + retry_segments, key=lambda item: (item.start_ms, item.end_ms))
                add_time_event(
                    time_events,
                    total_started,
                    "retry_done",
                    elapsed_s=round(timings["retry_stt_requests"], 3),
                    failed_chunks=sum(1 for stat in retry_stats if not stat.get("ok")),
                )
                hardware_snapshots.append(hardware_snapshot("after_retry"))

            gap_spans = [(chunk.start_ms, chunk.end_ms) for chunk in chunks if chunk.label == "gap"]
            if gap_spans:
                segments, chunk_summary["gap_fill_dropped_cue_count"] = drop_gap_fill_noise(segments, gap_spans)

        if settings.full_audio_url:
            selected_pipeline = "auto-full" if settings.auto_fallback_to_chunked else "full"
            chunk_summary = {
                "mode": "full_audio",
                "audio_duration_ms": duration_ms,
                "sent_audio_ms": duration_ms,
                "skipped_silence_ms": 0,
                "chunk_count": 1,
                "internal_vad": True,
                "ignored_options": [
                    name for name, on in (("vad", settings.segmenter == "vad"), ("align", settings.align)) if on
                ],
            }
            write_status(job_id, stage="asr", chunk_count=1, mode="full_audio")
            add_time_event(time_events, total_started, "full_audio_asr_start", chunk_count=1)
            hardware_snapshots.append(hardware_snapshot("before_asr"))
            started = time.perf_counter()
            segments, initial_stats, _ = transcribe_full_audio(wav_path, duration_ms, settings)
            timings["full_audio_request"] = time.perf_counter() - started
            add_time_event(
                time_events,
                total_started,
                "full_audio_asr_done",
                elapsed_s=round(timings["full_audio_request"], 3),
                segment_count=len(segments),
                failed_chunks=sum(1 for stat in initial_stats if not stat.get("ok")),
            )
            hardware_snapshots.append(hardware_snapshot("after_asr"))

            if settings.auto_fallback_to_chunked:
                auto_quality_gate = evaluate_auto_quality(
                    duration_ms=duration_ms,
                    segments=segments,
                    stats=initial_stats,
                    settings=settings,
                )
                add_time_event(
                    time_events,
                    total_started,
                    "auto_quality_gate",
                    accepted=auto_quality_gate["accepted"],
                    text_chars_per_min=auto_quality_gate["text_chars_per_min"],
                    segment_count=auto_quality_gate["segment_count"],
                    reasons=auto_quality_gate["reasons"],
                )
                if auto_quality_gate["fallback"]:
                    write_status(
                        job_id,
                        stage="fallback",
                        auto_quality_gate=auto_quality_gate,
                    )
                    full_audio_preview_stats = initial_stats
                    segments = []
                    initial_stats = []
                    retry_stats = []
                    retry_level_summaries = []
                    run_chunked("auto_fallback_chunked")
        else:
            if settings.auto_fallback_to_chunked and settings.auto_skip_full_audio_reason:
                add_time_event(
                    time_events,
                    total_started,
                    "auto_skip_full_audio",
                    reason=settings.auto_skip_full_audio_reason,
                )
                write_status(
                    job_id,
                    stage="auto_skip_full_audio",
                    auto_quality_gate=auto_quality_gate,
                )
                run_chunked("auto_skip_full_audio_chunked")
            else:
                run_chunked("chunked")

        raw_subtitle_segment_count = len(segments)
        if settings.merge_subtitles:
            started = time.perf_counter()
            segments = merge_subtitle_segments(
                segments,
                max_chars=settings.max_chars,
                max_duration_ms=settings.max_cue_duration_ms,
                max_gap_ms=settings.max_cue_gap_ms,
                keep_sentence_breaks=settings.align,
            )
            timings["merge_subtitles"] = time.perf_counter() - started
            add_time_event(
                time_events,
                total_started,
                "merge_subtitles_done",
                raw_subtitle_segment_count=raw_subtitle_segment_count,
                subtitle_segment_count=len(segments),
                elapsed_s=round(timings["merge_subtitles"], 3),
            )
        segments = finish_cues(segments, settings, selected_pipeline, duration_ms)
        if settings.hotword_correction and settings.hotwords:
            segments, corrections = correct_hotwords(segments, settings.hotwords)
            chunk_summary["hotword_corrections"] = corrections
        segments, chunk_summary["lone_interjection_dropped_cue_count"] = drop_lone_interjections(segments)

        write_status(job_id, stage="write")
        add_time_event(time_events, total_started, "write_start", subtitle_segment_count=len(segments))
        write_srt(srt_path(job_id), segments, settings.line_width)
        timings["total"] = time.perf_counter() - total_started
        add_time_event(time_events, total_started, "write_done", total_s=round(timings["total"], 3))
        stop_hardware_sampler(sampler_handle)
        sampler_handle = None
        hardware_snapshots.append(hardware_snapshot("job_end"))

        remaining_failed = remaining_failed_stats(initial_stats, retry_stats)
        chunk_coverage = build_chunk_coverage(planned_chunks, initial_stats, retry_stats) if planned_chunks else []
        missing_chunk_count = sum(1 for item in chunk_coverage if item.get("status") == "missing")
        incomplete_coverage = sum(1 for item in chunk_coverage if item.get("status") != "ok")
        assembly_ok = not remaining_failed and incomplete_coverage == 0
        status = "completed" if assembly_ok else "failed"
        timestamp_source_counts = summarize_timestamp_sources(initial_stats + retry_stats)
        request_summary = {
            "initial": summarize_request_stats(initial_stats),
            "retry": summarize_request_stats(retry_stats),
            "all": summarize_request_stats(initial_stats + retry_stats),
        }
        backend_call_summary = {
            "initial": summarize_backend_calls(initial_stats),
            "retry": summarize_backend_calls(retry_stats),
            "all": summarize_backend_calls(initial_stats + retry_stats),
        }
        problem_summary = {
            "failed_chunk_count": len(remaining_failed),
            "initial_failed_chunk_count": sum(1 for stat in initial_stats if not stat.get("ok")),
            "retry_attempt_failed_count": sum(1 for stat in retry_stats if not stat.get("ok")),
            "retry_failed_chunk_count": len(remaining_failed),
            "missing_chunk_count": missing_chunk_count,
            "incomplete_chunk_coverage_count": incomplete_coverage,
            "empty_result_chunk_count": sum(
                1 for stat in initial_stats if stat.get("ok") and stat.get("segment_count") == 0
            ),
            "retry_empty_result_chunk_count": sum(
                1 for stat in retry_stats if stat.get("ok") and stat.get("segment_count") == 0
            ),
            "batch_fallback_chunk_count": backend_call_summary["all"].get("batch_fallback_chunk_count", 0),
            "failed_chunks": remaining_failed,
            "chunk_coverage": chunk_coverage,
        }
        production_gate = evaluate_production_gate(
            status=status,
            duration_ms=duration_ms,
            segments=segments,
            raw_subtitle_segment_count=raw_subtitle_segment_count,
            stats=initial_stats + retry_stats,
            retry_stats=retry_stats,
            remaining_failed=remaining_failed,
            timestamp_source_counts=timestamp_source_counts,
            backend_summary=backend_call_summary["all"],
            problem_summary=problem_summary,
            selected_pipeline=selected_pipeline,
            timings=timings,
            min_text_chars_per_min=settings.auto_min_text_chars_per_min,
            min_segments_per_hour=settings.auto_min_segments_per_hour,
            align_requested=settings.align,
            no_speech=bool(chunk_summary.get("no_speech"))
            or (not segments and chunk_summary["lone_interjection_dropped_cue_count"] > 0),
        )
        report = {
            "status": status,
            "job_id": job_id,
            "pipeline": selected_pipeline,
            "model": ASR_MODEL_NAME,
            "device": DEVICE,
            "settings": asdict(settings),
            "timings_s": {key: round(value, 3) for key, value in timings.items()},
            "time_events": time_events,
            "hardware_snapshots": hardware_snapshots,
            "hardware_summary": summarize_hardware(hardware_snapshots),
            "backend_ready": backend_ready,
            "audio": chunk_summary,
            "auto_quality_gate": auto_quality_gate,
            "full_audio_preview_stats": full_audio_preview_stats,
            "raw_subtitle_segment_count": raw_subtitle_segment_count,
            "subtitle_segment_count": len(segments),
            "timestamp_source_counts": timestamp_source_counts,
            "request_summary": request_summary,
            "backend_call_summary": backend_call_summary,
            "production_gate": production_gate,
            "initial_stats": initial_stats,
            "retry_stats": retry_stats,
            "retry_levels": retry_level_summaries,
            "problem_summary": problem_summary,
            "chunk_coverage": chunk_coverage,
        }
        write_report(report_path(job_id), report)
        if settings.cleanup_intermediate:
            shutil.rmtree(job_path / "chunks", ignore_errors=True)
            for retry_dir in job_path.glob("retry*"):
                if retry_dir.is_dir():
                    shutil.rmtree(retry_dir, ignore_errors=True)
        write_status(
            job_id,
            status=status,
            stage="done",
            failed_chunk_count=len(remaining_failed),
            missing_chunk_count=missing_chunk_count,
            incomplete_chunk_coverage_count=incomplete_coverage,
            chunk_coverage=chunk_coverage,
            production_gate=production_gate,
            raw_subtitle_segment_count=raw_subtitle_segment_count,
            subtitle_segment_count=len(segments),
            elapsed_s=round(timings["total"], 3),
            srt_url=f"/v1/stt/srt-jobs/{job_id}/result.srt",
            report_url=f"/v1/stt/srt-jobs/{job_id}/report.json",
        )
    except Exception as exc:
        stop_hardware_sampler(sampler_handle)
        sampler_handle = None
        timings["total"] = time.perf_counter() - total_started
        add_time_event(time_events, total_started, "failed", error=f"{type(exc).__name__}: {exc}")
        hardware_snapshots.append(hardware_snapshot("failed"))
        report = {
            "status": "failed",
            "job_id": job_id,
            "pipeline": selected_pipeline,
            "model": ASR_MODEL_NAME,
            "device": DEVICE,
            "settings": asdict(settings),
            "timings_s": {key: round(value, 3) for key, value in timings.items()},
            "time_events": time_events,
            "hardware_snapshots": hardware_snapshots,
            "hardware_summary": summarize_hardware(hardware_snapshots),
            "audio": chunk_summary,
            "auto_quality_gate": auto_quality_gate,
            "full_audio_preview_stats": full_audio_preview_stats,
            "subtitle_segment_count": len(segments),
            "initial_stats": initial_stats,
            "retry_stats": retry_stats,
            "error": f"{type(exc).__name__}: {exc}",
        }
        write_report(report_path(job_id), report)
        write_status(job_id, status="failed", stage="failed", error=report["error"])


@app.post("/v1/stt/files")
async def upload_stt_file(audio: UploadFile = File(...)) -> JSONResponse:
    file_id = uuid.uuid4().hex
    path = upload_dir(file_id)
    path.mkdir(parents=True, exist_ok=False)
    input_path = path / f"input{safe_input_suffix(audio.filename)}"
    started = time.perf_counter()
    with input_path.open("wb") as output:
        shutil.copyfileobj(audio.file, output)
    size_bytes = input_path.stat().st_size
    meta = {
        "file_id": file_id,
        "filename": audio.filename,
        "content_type": audio.content_type,
        "path": str(input_path),
        "size_bytes": size_bytes,
        "created_at": time.time(),
        "upload_elapsed_s": round(time.perf_counter() - started, 3),
    }
    upload_meta_path(file_id).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return JSONResponse(meta)


@app.get("/v1/stt/files/{file_id}")
async def get_stt_file(file_id: str) -> JSONResponse:
    return JSONResponse(read_upload_meta(file_id))


@app.post("/v1/stt/probe-language")
async def probe_language_endpoint(
    file_id: Optional[str] = Form(None),
    server_path: Optional[str] = Form(None),
    sample_rate: int = Form(16000),
    min_speech_ms: int = Form(350),
) -> JSONResponse:
    input_path, _ = resolve_server_input_path(file_id, server_path)
    return JSONResponse(probe_language(input_path, sample_rate=sample_rate, min_speech_ms=min_speech_ms))


@app.post("/v1/stt/srt-jobs/from-file")
async def create_srt_job_from_file(
    file_id: Optional[str] = Form(None),
    server_path: Optional[str] = Form(None),
    model: str = Form(ASR_MODEL_NAME),
    language: str = Form("zh-CN"),
    sample_rate: int = Form(16000),
    hotwords: str = Form("[]"),
    itn: bool = Form(True),
    parallel: int = Form(4),
    asr_workers: Optional[int] = Form(None),
    batch_size: int = Form(DEFAULT_BATCH_SIZE),
    batch_size_s: int = Form(DEFAULT_BATCH_SIZE_S),
    skip_silence: bool = Form(True),
    silence_threshold: str = Form("-40dB"),
    min_silence_s: float = Form(0.8),
    speech_pad_ms: int = Form(250),
    min_speech_ms: int = Form(350),
    max_chunk_ms: int = Form(DEFAULT_MAX_CHUNK_MS),
    merge_gap_ms: int = Form(3000),
    retry_failed_chunks: bool = Form(True),
    retry_chunk_ms: int = Form(15000),
    retry_final_chunk_ms: int = Form(1000),
    line_width: int = Form(38),
    max_chars: int = Form(38),
    merge_subtitles: bool = Form(True),
    max_cue_duration_ms: int = Form(7000),
    max_cue_gap_ms: int = Form(400),
    cleanup_intermediate: bool = Form(False),
    hardware_sample_interval_s: float = Form(float(os.environ.get("STT_HARDWARE_SAMPLE_INTERVAL_S", "0"))),
    full_audio_retries: int = Form(2),
    full_audio_timeout_s: int = Form(int(os.environ.get("STT_FULL_AUDIO_TIMEOUT_S", "7200"))),
    schedule_long_chunks_first: bool = Form(False),
    auto_min_text_chars_per_min: float = Form(float(os.environ.get("STT_AUTO_MIN_TEXT_CHARS_PER_MIN", "80"))),
    auto_min_segments_per_hour: float = Form(float(os.environ.get("STT_AUTO_MIN_SEGMENTS_PER_HOUR", "0"))),
    vad: bool = Form(False),
    vad_max_segment_ms: int = Form(DEFAULT_VAD_MAX_SEGMENT_MS),
    gap_fill_min_ms: int = Form(DEFAULT_GAP_FILL_MIN_MS),
    align: bool = Form(False),
    hotword_correction: bool = Form(True),
) -> JSONResponse:
    input_path, input_source = resolve_server_input_path(file_id, server_path)
    settings, effective_model = build_job_settings(
        model=model,
        language=language,
        sample_rate=sample_rate,
        hotwords=hotwords,
        itn=itn,
        parallel=parallel,
        asr_workers=asr_workers,
        batch_size=batch_size,
        batch_size_s=batch_size_s,
        skip_silence=skip_silence,
        silence_threshold=silence_threshold,
        min_silence_s=min_silence_s,
        speech_pad_ms=speech_pad_ms,
        min_speech_ms=min_speech_ms,
        max_chunk_ms=max_chunk_ms,
        merge_gap_ms=merge_gap_ms,
        retry_failed_chunks=retry_failed_chunks,
        retry_chunk_ms=retry_chunk_ms,
        retry_final_chunk_ms=retry_final_chunk_ms,
        line_width=line_width,
        max_chars=max_chars,
        merge_subtitles=merge_subtitles,
        max_cue_duration_ms=max_cue_duration_ms,
        max_cue_gap_ms=max_cue_gap_ms,
        cleanup_intermediate=cleanup_intermediate,
        hardware_sample_interval_s=hardware_sample_interval_s,
        full_audio_retries=full_audio_retries,
        full_audio_timeout_s=full_audio_timeout_s,
        schedule_long_chunks_first=schedule_long_chunks_first,
        auto_min_text_chars_per_min=auto_min_text_chars_per_min,
        auto_min_segments_per_hour=auto_min_segments_per_hour,
        vad=vad,
        vad_max_segment_ms=vad_max_segment_ms,
        gap_fill_min_ms=gap_fill_min_ms,
        align=align,
        hotword_correction=hotword_correction,
    )
    return enqueue_srt_job(
        input_path=input_path,
        requested_model=model,
        settings=settings,
        effective_model=effective_model,
        input_source=input_source,
    )


@app.post("/v1/stt/srt-jobs")
async def create_srt_job(
    audio: UploadFile = File(...),
    model: str = Form(ASR_MODEL_NAME),
    language: str = Form("zh-CN"),
    sample_rate: int = Form(16000),
    hotwords: str = Form("[]"),
    itn: bool = Form(True),
    parallel: int = Form(4),
    asr_workers: Optional[int] = Form(None),
    batch_size: int = Form(DEFAULT_BATCH_SIZE),
    batch_size_s: int = Form(DEFAULT_BATCH_SIZE_S),
    skip_silence: bool = Form(True),
    silence_threshold: str = Form("-40dB"),
    min_silence_s: float = Form(0.8),
    speech_pad_ms: int = Form(250),
    min_speech_ms: int = Form(350),
    max_chunk_ms: int = Form(DEFAULT_MAX_CHUNK_MS),
    merge_gap_ms: int = Form(3000),
    retry_failed_chunks: bool = Form(True),
    retry_chunk_ms: int = Form(15000),
    retry_final_chunk_ms: int = Form(1000),
    line_width: int = Form(38),
    max_chars: int = Form(38),
    merge_subtitles: bool = Form(True),
    max_cue_duration_ms: int = Form(7000),
    max_cue_gap_ms: int = Form(400),
    cleanup_intermediate: bool = Form(False),
    hardware_sample_interval_s: float = Form(float(os.environ.get("STT_HARDWARE_SAMPLE_INTERVAL_S", "0"))),
    full_audio_retries: int = Form(2),
    full_audio_timeout_s: int = Form(int(os.environ.get("STT_FULL_AUDIO_TIMEOUT_S", "7200"))),
    schedule_long_chunks_first: bool = Form(False),
    auto_min_text_chars_per_min: float = Form(float(os.environ.get("STT_AUTO_MIN_TEXT_CHARS_PER_MIN", "80"))),
    auto_min_segments_per_hour: float = Form(float(os.environ.get("STT_AUTO_MIN_SEGMENTS_PER_HOUR", "0"))),
    vad: bool = Form(False),
    vad_max_segment_ms: int = Form(DEFAULT_VAD_MAX_SEGMENT_MS),
    gap_fill_min_ms: int = Form(DEFAULT_GAP_FILL_MIN_MS),
    align: bool = Form(False),
) -> JSONResponse:
    settings, effective_model = build_job_settings(
        model=model,
        language=language,
        sample_rate=sample_rate,
        hotwords=hotwords,
        itn=itn,
        parallel=parallel,
        asr_workers=asr_workers,
        batch_size=batch_size,
        batch_size_s=batch_size_s,
        skip_silence=skip_silence,
        silence_threshold=silence_threshold,
        min_silence_s=min_silence_s,
        speech_pad_ms=speech_pad_ms,
        min_speech_ms=min_speech_ms,
        max_chunk_ms=max_chunk_ms,
        merge_gap_ms=merge_gap_ms,
        retry_failed_chunks=retry_failed_chunks,
        retry_chunk_ms=retry_chunk_ms,
        retry_final_chunk_ms=retry_final_chunk_ms,
        line_width=line_width,
        max_chars=max_chars,
        merge_subtitles=merge_subtitles,
        max_cue_duration_ms=max_cue_duration_ms,
        max_cue_gap_ms=max_cue_gap_ms,
        cleanup_intermediate=cleanup_intermediate,
        hardware_sample_interval_s=hardware_sample_interval_s,
        full_audio_retries=full_audio_retries,
        full_audio_timeout_s=full_audio_timeout_s,
        schedule_long_chunks_first=schedule_long_chunks_first,
        auto_min_text_chars_per_min=auto_min_text_chars_per_min,
        auto_min_segments_per_hour=auto_min_segments_per_hour,
        vad=vad,
        vad_max_segment_ms=vad_max_segment_ms,
        gap_fill_min_ms=gap_fill_min_ms,
        align=align,
    )
    job_id = uuid.uuid4().hex
    path = job_dir(job_id)
    path.mkdir(parents=True, exist_ok=False)
    input_suffix = safe_input_suffix(audio.filename)
    input_path = path / f"input{input_suffix}"
    with input_path.open("wb") as output:
        shutil.copyfileobj(audio.file, output)

    write_status(
        job_id,
        status="queued",
        stage="queued",
        job_id=job_id,
        created_at=time.time(),
        model=effective_model,
        requested_model=model,
        input_source={"source": "multipart", "filename": audio.filename, "path": str(input_path)},
        settings=asdict(settings),
    )
    _job_executor.submit(model_stats.bind_job("stt", job_id, process_job), job_id, input_path, settings)
    return JSONResponse(
        {
            "job_id": job_id,
            "status": "queued",
            "status_url": f"/v1/stt/srt-jobs/{job_id}",
            "srt_url": f"/v1/stt/srt-jobs/{job_id}/result.srt",
            "report_url": f"/v1/stt/srt-jobs/{job_id}/report.json",
        }
    )


@app.post("/v1/stt/transcribe-srt", response_model=None)
async def transcribe_srt_sync(
    audio: UploadFile = File(...),
    model: str = Form(ASR_MODEL_NAME),
    language: str = Form("zh-CN"),
    sample_rate: int = Form(16000),
    hotwords: str = Form("[]"),
    itn: bool = Form(True),
    parallel: int = Form(4),
    asr_workers: Optional[int] = Form(None),
    batch_size: int = Form(DEFAULT_BATCH_SIZE),
    batch_size_s: int = Form(DEFAULT_BATCH_SIZE_S),
    skip_silence: bool = Form(True),
    max_chunk_ms: int = Form(DEFAULT_MAX_CHUNK_MS),
    merge_gap_ms: int = Form(3000),
    merge_subtitles: bool = Form(True),
    max_cue_duration_ms: int = Form(7000),
    max_cue_gap_ms: int = Form(900),
    auto_min_text_chars_per_min: float = Form(float(os.environ.get("STT_AUTO_MIN_TEXT_CHARS_PER_MIN", "80"))),
    auto_min_segments_per_hour: float = Form(float(os.environ.get("STT_AUTO_MIN_SEGMENTS_PER_HOUR", "0"))),
    response_format: str = Form("srt"),
):
    job_response = await create_srt_job(
        audio=audio,
        model=model,
        language=language,
        sample_rate=sample_rate,
        hotwords=hotwords,
        itn=itn,
        parallel=parallel,
        asr_workers=asr_workers,
        batch_size=batch_size,
        batch_size_s=batch_size_s,
        skip_silence=skip_silence,
        silence_threshold="-40dB",
        min_silence_s=0.8,
        speech_pad_ms=250,
        min_speech_ms=350,
        max_chunk_ms=max_chunk_ms,
        merge_gap_ms=merge_gap_ms,
        retry_failed_chunks=True,
        retry_chunk_ms=15000,
        retry_final_chunk_ms=1000,
        line_width=38,
        max_chars=38,
        merge_subtitles=merge_subtitles,
        max_cue_duration_ms=max_cue_duration_ms,
        max_cue_gap_ms=max_cue_gap_ms,
        cleanup_intermediate=False,
        hardware_sample_interval_s=0,
        full_audio_retries=2,
        full_audio_timeout_s=int(os.environ.get("STT_FULL_AUDIO_TIMEOUT_S", "7200")),
        schedule_long_chunks_first=False,
        auto_min_text_chars_per_min=auto_min_text_chars_per_min,
        auto_min_segments_per_hour=auto_min_segments_per_hour,
        # Called directly, not through FastAPI: Form() defaults would arrive as FieldInfo objects.
        vad=False,
        vad_max_segment_ms=DEFAULT_VAD_MAX_SEGMENT_MS,
        gap_fill_min_ms=DEFAULT_GAP_FILL_MIN_MS,
        align=False,
    )
    job_id = job_response.body.decode("utf-8")
    parsed = json.loads(job_id)
    actual_job_id = parsed["job_id"]

    # Synchronous endpoint is intended for smaller files or internal callers.
    # The async job API is better for hour-long audio.
    status_file = status_path(actual_job_id)
    deadline = time.time() + 3600
    while time.time() < deadline:
        if status_file.exists():
            status = json.loads(status_file.read_text(encoding="utf-8")).get("status")
            if status in {"completed", "partial", "failed"}:
                break
        time.sleep(1)

    terminal_status = ""
    if status_file.exists():
        terminal_status = str(json.loads(status_file.read_text(encoding="utf-8")).get("status") or "")
    if response_format == "json" and report_path(actual_job_id).exists():
        report = json.loads(report_path(actual_job_id).read_text(encoding="utf-8"))
        if terminal_status != "completed":
            return JSONResponse(report, status_code=500)
        return JSONResponse(report)
    if terminal_status and terminal_status != "completed":
        if report_path(actual_job_id).exists():
            return JSONResponse(json.loads(report_path(actual_job_id).read_text(encoding="utf-8")), status_code=500)
        return JSONResponse({"status": terminal_status, "job_id": actual_job_id}, status_code=500)
    if srt_path(actual_job_id).exists():
        return FileResponse(srt_path(actual_job_id), media_type="application/x-subrip", filename=f"{actual_job_id}.srt")
    if report_path(actual_job_id).exists():
        return JSONResponse(json.loads(report_path(actual_job_id).read_text(encoding="utf-8")), status_code=500)
    return JSONResponse({"status": "timeout", "job_id": actual_job_id}, status_code=504)


@app.post("/v1/stt/transcribe", response_model=None)
async def transcribe_compat(
    audio: UploadFile = File(...),
    model: str = Form(ASR_MODEL_NAME),
    language: str = Form("zh-CN"),
    sample_rate: int = Form(16000),
    hotwords: str = Form("[]"),
    itn: bool = Form(True),
    response_format: str = Form("json"),
    async_job: bool = Form(False),
    parallel: int = Form(4),
    asr_workers: Optional[int] = Form(None),
    batch_size: int = Form(DEFAULT_BATCH_SIZE),
    batch_size_s: int = Form(DEFAULT_BATCH_SIZE_S),
    max_chunk_ms: int = Form(DEFAULT_MAX_CHUNK_MS),
    merge_gap_ms: int = Form(3000),
    merge_subtitles: bool = Form(True),
    max_cue_duration_ms: int = Form(7000),
    max_cue_gap_ms: int = Form(900),
    auto_min_text_chars_per_min: float = Form(float(os.environ.get("STT_AUTO_MIN_TEXT_CHARS_PER_MIN", "80"))),
    auto_min_segments_per_hour: float = Form(float(os.environ.get("STT_AUTO_MIN_SEGMENTS_PER_HOUR", "0"))),
):
    """Compatibility entrypoint for the old multipart STT call.

    For hour-long audio, use async_job=true or /v1/stt/srt-jobs. For response_format=srt,
    this returns the final SRT file after the job completes.
    """
    if async_job:
        return await create_srt_job(
            audio=audio,
            model=model,
            language=language,
            sample_rate=sample_rate,
            hotwords=hotwords,
            itn=itn,
            parallel=parallel,
            asr_workers=asr_workers,
            batch_size=batch_size,
            batch_size_s=batch_size_s,
            skip_silence=True,
            silence_threshold="-40dB",
            min_silence_s=0.8,
            speech_pad_ms=250,
            min_speech_ms=350,
            max_chunk_ms=max_chunk_ms,
            merge_gap_ms=merge_gap_ms,
            retry_failed_chunks=True,
            retry_chunk_ms=15000,
            retry_final_chunk_ms=1000,
            line_width=38,
            max_chars=38,
            merge_subtitles=merge_subtitles,
            max_cue_duration_ms=max_cue_duration_ms,
            max_cue_gap_ms=max_cue_gap_ms,
            cleanup_intermediate=False,
            hardware_sample_interval_s=0,
            full_audio_retries=2,
            full_audio_timeout_s=int(os.environ.get("STT_FULL_AUDIO_TIMEOUT_S", "7200")),
            schedule_long_chunks_first=False,
            auto_min_text_chars_per_min=auto_min_text_chars_per_min,
            auto_min_segments_per_hour=auto_min_segments_per_hour,
            # Called directly, not through FastAPI: Form() defaults would arrive as FieldInfo objects.
            vad=False,
            vad_max_segment_ms=DEFAULT_VAD_MAX_SEGMENT_MS,
            gap_fill_min_ms=DEFAULT_GAP_FILL_MIN_MS,
            align=False,
        )

    result = await transcribe_srt_sync(
        audio=audio,
        model=model,
        language=language,
        sample_rate=sample_rate,
        hotwords=hotwords,
        itn=itn,
        parallel=parallel,
        asr_workers=asr_workers,
        batch_size=batch_size,
        batch_size_s=batch_size_s,
        max_chunk_ms=max_chunk_ms,
        merge_gap_ms=merge_gap_ms,
        merge_subtitles=merge_subtitles,
        max_cue_duration_ms=max_cue_duration_ms,
        max_cue_gap_ms=max_cue_gap_ms,
        auto_min_text_chars_per_min=auto_min_text_chars_per_min,
        auto_min_segments_per_hour=auto_min_segments_per_hour,
        response_format="srt" if response_format == "srt" else "json",
    )
    return result


@app.get("/v1/stt/srt-jobs/{job_id}")
def get_srt_job(job_id: str) -> JSONResponse:
    path = status_path(job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="job not found")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/v1/stt/srt-jobs/{job_id}/result.srt")
def get_srt_result(job_id: str):
    path = srt_path(job_id)
    status_file = status_path(job_id)
    if status_file.exists():
        terminal_status = str(json.loads(status_file.read_text(encoding="utf-8")).get("status") or "")
        if terminal_status == "failed":
            raise HTTPException(status_code=409, detail="chunk assembly incomplete; see report.json")
    if not path.exists():
        if status_file.exists():
            return PlainTextResponse("SRT is not ready", status_code=202)
        raise HTTPException(status_code=404, detail="job not found")
    return FileResponse(path, media_type="application/x-subrip", filename=f"{job_id}.srt")


@app.get("/v1/stt/srt-jobs/{job_id}/report.json")
def get_srt_report(job_id: str):
    path = report_path(job_id)
    if not path.exists():
        status_file = status_path(job_id)
        if status_file.exists():
            return JSONResponse({"status": "not_ready"}, status_code=202)
        raise HTTPException(status_code=404, detail="job not found")
    return FileResponse(path, media_type="application/json", filename=f"{job_id}.report.json")


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {
        "ok": True,
        "model": ASR_MODEL_NAME,
        "device": DEVICE,
        "backend_url": BACKEND_URL,
        "backend_batch_url": BACKEND_BATCH_URL,
        "backend_ready_timeout_s": BACKEND_READY_TIMEOUT_S,
        "full_audio_url": FULL_AUDIO_URL,
        "auto_skip_full_audio_languages": sorted(AUTO_SKIP_FULL_AUDIO_LANGUAGES),
        "max_workers": MAX_WORKERS,
        "defaults": {
            "asr_workers": DEFAULT_ASR_WORKERS,
            "batch_size": DEFAULT_BATCH_SIZE,
            "batch_size_s": DEFAULT_BATCH_SIZE_S,
            "max_chunk_ms": DEFAULT_MAX_CHUNK_MS,
        },
        "job_root": str(JOB_ROOT),
        "build_commit": os.environ.get("BUILD_COMMIT", ""),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "50001")))
