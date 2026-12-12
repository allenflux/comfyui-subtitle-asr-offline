#!/usr/bin/env python3
"""Read the text burned into a video's picture with PanShi-OCR-1.0, for the subtitle service's video input.

Runs in its own virtualenv (/opt/ocr-venv: the OCR library, onnxruntime, OpenCV), started by cloud_subtitle_service.py
as a subprocess per job, so OpenCV and ONNX Runtime never share a process or site-packages with the ASR stack. It only
reads text; deciding which text is subtitles and cutting cues is the service's job.

    python ocr_subtitles.py VIDEO OUT.json --times 21.1,63.2,...   one frame at each of these seconds (the probe)
    python ocr_subtitles.py VIDEO OUT.json --fps 4                 a frame every 0.25 s (the full pass)
    python ocr_subtitles.py --check                                load the engines once (image build)

Only a horizontal band of the picture is read (--band, fractions of the height). --script zh-hans (or zh-hant)
writes Chinese text in one script: the recognizer now and then returns a traditional or Japanese form (別 for 别).
--rec korean,th also reads every line with those recognizers and keeps a reading in their script when it is the more
confident one (see pick_reading): the main recognizer has no Hangul or Thai.
OUT.json is
{"width", "height", "duration_s", "band", "frames": [{"t_ms", "lines":
[[text, score, x0, y0, x1, y1, read_or_null, tilt_deg], ...]}], "stats"}
with boxes in full-frame pixels. A line --script rewrote has the text as read in the seventh item (otherwise null),
which tells the service whether a video's subtitles are in simplified or traditional characters. tilt_deg is the
angle of the box's top edge in degrees (a diagonal watermark is tens of degrees; a subtitle line is near 0).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

# The band is scaled to at most this width before OCR: subtitle text in 1080p video stays ~40 px high, which the
# recognizer reads fine, at a quarter of the pixels.
MAX_WIDTH = 960
# The detector only has to find the text lines, and does so on a copy scaled down to this width; the recognizer
# still reads them from the MAX_WIDTH band.
DET_SIDE = 640
# Full pass only: a frame whose band barely differs from the last frame that was read reuses its text. A pixel counts
# as changed when its grey level moves by more than REUSE_PIXEL_DELTA on a 1/4-scale copy; one new character of
# subtitle text changes well over REUSE_MAX_CHANGED pixels, compression noise far fewer.
REUSE_PIXEL_DELTA = 40
REUSE_MAX_CHANGED = 20
MAX_THREADS = 8  # small images: more threads than this buy little
# --rec: the extra recognizers (RapidOCR language names) and the script each reads. MIN_TEXT_SCORE is the engine's
# own text_score, which engine(image) applies and reading line by line has to apply itself.
EXTRA_SCRIPTS = {"korean": re.compile(r"[\uac00-\ud7af]"), "th": re.compile(r"[\u0e00-\u0e7f]")}
LETTER = re.compile(r"[^\W\d_]")
MIN_TEXT_SCORE = 0.5


def probe_video(path: Path) -> tuple[int, int, float]:
    """Displayed width, height and duration. Phone videos store portrait frames rotated, and ffmpeg rotates them
    back when decoding, so a 90/270 degree rotation swaps the stored width and height.

    The whole stream entry is read (-show_streams) instead of naming stream_side_data in -show_entries: ffprobe 4.4,
    the one Ubuntu 22.04 ships, has no such section and exits with an error. The rotation is the display matrix in
    side_data_list (4.4 and later) or, from older muxers and ffmpeg up to 4.x, the stream's rotate tag."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()[-300:]}")
    info = json.loads(result.stdout or "{}")
    streams = info.get("streams") or []
    if not streams:
        raise RuntimeError("no video stream")
    stream = streams[0]
    width, height = int(stream["width"]), int(stream["height"])
    rotation = 0.0
    for side_data in stream.get("side_data_list") or []:
        rotation = float(side_data.get("rotation") or rotation)
    if not rotation:
        rotation = float((stream.get("tags") or {}).get("rotate") or 0)
    if round(abs(rotation)) % 180 == 90:
        width, height = height, width
    return width, height, float((info.get("format") or {}).get("duration") or 0.0)


def band_geometry(width: int, height: int, band: tuple[float, float]) -> dict[str, Any]:
    """ffmpeg filter for the band, the size of the frames it outputs, and how to map their pixels back to the full
    frame (full = band_pixel / scale + offset)."""
    top = max(0, min(height - 2, int(height * band[0])))
    bottom = max(top + 2, min(height, int(round(height * band[1]))))
    crop_h = bottom - top
    out_w = max(2, min(width, MAX_WIDTH) // 2 * 2)
    out_h = max(2, int(round(crop_h * out_w / width)) // 2 * 2)
    return {
        "vf": f"crop={width}:{crop_h}:0:{top},scale={out_w}:{out_h}",
        "width": out_w, "height": out_h, "top": top, "scale_x": out_w / width, "scale_y": out_h / crop_h,
    }


def read_raw_frames(args: list[str], width: int, height: int) -> Iterator[np.ndarray]:
    frame_bytes = width * height * 3
    with tempfile.TemporaryFile() as stderr:  # a file, not a pipe: a chatty decoder cannot fill it and stall
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=stderr)
        try:
            while True:
                data = process.stdout.read(frame_bytes)
                if len(data) < frame_bytes:
                    break
                yield np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        finally:
            process.stdout.close()
            if process.wait() != 0:
                stderr.seek(0)
                message = stderr.read().decode("utf-8", "replace").strip()[-300:]
                raise RuntimeError(f"ffmpeg exited {process.returncode}: {message}")


def frames_at_times(path: Path, times_s: list[float], vf: str, width: int, height: int) -> Iterator[tuple[int, np.ndarray]]:
    for t in times_s:
        args = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1", "-an", "-sn",
                "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        for frame in read_raw_frames(args, width, height):
            yield int(round(t * 1000)), frame


def frames_at_fps(path: Path, fps: float, vf: str, width: int, height: int) -> Iterator[tuple[int, np.ndarray]]:
    # round=up: output frame k is the last source frame at or before k/fps. The default (near) lets it be a frame up to
    # half an interval later, so every time read would run early.
    args = ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-sn", "-vf", f"fps={fps}:round=up,{vf}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    for index, frame in enumerate(read_raw_frames(args, width, height)):
        yield int(round(index * 1000 / fps)), frame


def cpu_limit() -> int:
    """CPUs this process may really use. In a container with a CPU quota the affinity mask still lists every core of
    the host, and ONNX Runtime would start a thread per core and thrash; the cgroup quota caps it."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    for quota_file, period_file in (("/sys/fs/cgroup/cpu.max", None),
                                    ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            values = Path(quota_file).read_text().split()
            quota, period = values[0], (values[1] if period_file is None else Path(period_file).read_text().strip())
            if quota not in ("max", "-1"):
                count = min(count, max(1, int(quota) // int(period)))
            break
        except (OSError, ValueError, IndexError):
            continue
    return count


def load_engine() -> Any:
    from rapidocr import RapidOCR

    return RapidOCR(params={
        "EngineConfig.onnxruntime.intra_op_num_threads": min(MAX_THREADS, cpu_limit()),
        "Global.log_level": "error",  # not a warning per frame without text
        "Global.use_cls": False,  # subtitles are upright
        # The default scales the short side up to 736 px, which blows a wide band up several times over.
        "Det.limit_type": "max",
        "Det.limit_side_len": DET_SIDE,
    })


def load_recognizer(lang: str) -> Any:
    """The PP-OCRv5 mobile recognizer for one of EXTRA_SCRIPTS (models fetched on first use, in the image build);
    only its recognizer is used, on the main engine's line crops."""
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    return RapidOCR(params={
        "EngineConfig.onnxruntime.intra_op_num_threads": min(MAX_THREADS, cpu_limit()),
        "Global.log_level": "error",
        "Global.use_cls": False,
        "Rec.lang_type": LangRec(lang),
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
    })


def quad_tilt_deg(box: Any) -> float:
    """Degrees the top edge of an OCR quad is off the horizontal, from its first two points (top-left, top-right)."""
    try:
        p0, p1 = box[0], box[1]
        return round(math.degrees(math.atan2(float(p1[1]) - float(p0[1]), float(p1[0]) - float(p0[0]))), 2)
    except (IndexError, TypeError, ValueError):
        return 0.0


def crop_lines(image: np.ndarray, boxes: list[Any]) -> list[np.ndarray]:
    from rapidocr.utils.process_img import get_rotate_crop_image

    return [get_rotate_crop_image(image, copy.deepcopy(box)) for box in boxes]


def recognize(recognizer: Any, crops: list[np.ndarray]) -> list[tuple[str, float]]:
    from rapidocr.ch_ppocr_rec import TextRecInput

    output = recognizer.text_rec(TextRecInput(img=crops))
    return [(str(text), float(score)) for text, score in zip(output.txts, output.scores)]


def pick_reading(readings: list[tuple[str, float]], langs: list[str]) -> tuple[str, float]:
    """The main recognizer's reading (first), unless one by the recognizer for langs[i] (readings[i + 1]) is mostly
    in that recognizer's script and more confident. Measured on burned-in test subtitles: the main recognizer reads
    Hangul as nothing and Thai as Latin junk at 0.4-0.6, which these read at 0.84-1.0, while they read Latin text as
    Latin and Chinese as nothing or junk below 0.5."""
    best = readings[0]
    for lang, (text, score) in zip(langs, readings[1:]):
        letters = len(LETTER.findall(text))
        if letters and len(EXTRA_SCRIPTS[lang].findall(text)) >= 0.5 * letters and score > best[1]:
            best = (text, score)
    return best


def detect_and_read(engine: Any, image: np.ndarray, recognizers: dict[str, Any]) -> tuple[list[Any], list[tuple[str, float]]]:
    """Every line the engine's detector finds, read by its recognizer and each of recognizers (see pick_reading).
    engine(image) would drop a line its own recognizer reads as nothing, as it does most Hangul."""
    found = engine(image, use_rec=False)
    boxes = list(found.boxes) if getattr(found, "boxes", None) is not None else []
    if not boxes:
        return [], []
    crops = crop_lines(image, boxes)
    readings = [recognize(engine, crops)] + [recognize(recognizer, crops) for recognizer in recognizers.values()]
    picked = [pick_reading([reading[index] for reading in readings], list(recognizers)) for index in range(len(boxes))]
    kept = [index for index, (text, score) in enumerate(picked) if text.strip() and score >= MIN_TEXT_SCORE]
    return [boxes[index] for index in kept], [picked[index] for index in kept]


def script_converter(script: str) -> Callable[[str], str]:
    if not script:
        return lambda text: text
    import zhconv

    return lambda text: zhconv.convert(text, script)


def read_lines(engine: Any, image: np.ndarray, geometry: dict[str, Any], convert: Callable[[str], str] = str,
               recognizers: dict[str, Any] | None = None) -> list[list[Any]]:
    if recognizers:
        boxes, readings = detect_and_read(engine, image, recognizers)
    else:
        output = engine(image)
        if not output.txts:
            return []
        boxes, readings = output.boxes, list(zip(output.txts, output.scores))
    sx, sy, top = geometry["scale_x"], geometry["scale_y"], geometry["top"]
    lines = []
    for box, (text, score) in zip(boxes, readings):
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        read = str(text)
        written = convert(read)
        lines.append([
            written, round(float(score), 3),
            int(round(min(xs) / sx)), int(round(min(ys) / sy)) + top,
            int(round(max(xs) / sx)), int(round(max(ys) / sy)) + top,
            read if written != read else None, quad_tilt_deg(box),
        ])
    return lines


def grey_quarter(image: np.ndarray) -> np.ndarray:
    return image[::4, ::4].mean(axis=2).astype(np.int16)


def barely_changed(reference: np.ndarray | None, current: np.ndarray) -> bool:
    if reference is None or reference.shape != current.shape:
        return False
    return int(np.count_nonzero(np.abs(current - reference) > REUSE_PIXEL_DELTA)) <= REUSE_MAX_CHANGED


def ocr_frames(engine: Any, frames: Iterator[tuple[int, np.ndarray]], geometry: dict[str, Any], reuse: bool,
               convert: Callable[[str], str] = str,
               recognizers: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    results: list[dict[str, Any]] = []
    stats = {"frames": 0, "ocr_calls": 0, "reused": 0, "ocr_s": 0.0}
    reference = None
    lines: list[list[Any]] = []
    for t_ms, image in frames:
        stats["frames"] += 1
        small = grey_quarter(image) if reuse else None
        if reuse and barely_changed(reference, small):
            stats["reused"] += 1
        else:
            started = time.perf_counter()
            lines = read_lines(engine, image, geometry, convert, recognizers)
            stats["ocr_s"] += time.perf_counter() - started
            stats["ocr_calls"] += 1
            reference = small
        results.append({"t_ms": t_ms, "lines": lines})
    stats["ocr_s"] = round(stats["ocr_s"], 3)
    return results, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--times", default="", help="comma-separated seconds; one frame each")
    parser.add_argument("--fps", type=float, default=0.0, help="frames per second over the whole video")
    parser.add_argument("--band", default="0.5,1.0", help="top,bottom of the band read, as fractions of the height")
    parser.add_argument("--script", default="", choices=["", "zh-hans", "zh-hant"], help="write Chinese text in this script")
    parser.add_argument("--rec", default="", help=f"comma-separated extra recognizers, of {','.join(EXTRA_SCRIPTS)}")
    parser.add_argument("--check", action="store_true",
                        help="load every engine once and exit; fetches the models the OCR wheel does not ship")
    args = parser.parse_args(argv)

    if args.check:
        load_engine()
        for lang in EXTRA_SCRIPTS:
            load_recognizer(lang)
        return 0
    langs = [lang for lang in args.rec.split(",") if lang]
    if any(lang not in EXTRA_SCRIPTS for lang in langs):
        parser.error(f"--rec takes {','.join(EXTRA_SCRIPTS)}")
    if not args.video or not args.out or bool(args.times) == bool(args.fps > 0):
        parser.error("give VIDEO OUT and exactly one of --times and --fps")

    started = time.perf_counter()
    band = tuple(float(value) for value in args.band.split(","))
    width, height, duration_s = probe_video(args.video)
    geometry = band_geometry(width, height, band)
    vf, out_w, out_h = geometry["vf"], geometry["width"], geometry["height"]
    engine = load_engine()
    recognizers = {lang: load_recognizer(lang) for lang in langs}
    if args.times:
        frames = frames_at_times(args.video, [float(value) for value in args.times.split(",")], vf, out_w, out_h)
    else:
        frames = frames_at_fps(args.video, args.fps, vf, out_w, out_h)
    results, stats = ocr_frames(engine, frames, geometry, reuse=args.fps > 0, convert=script_converter(args.script),
                                recognizers=recognizers)
    stats["elapsed_s"] = round(time.perf_counter() - started, 3)
    payload = {"width": width, "height": height, "duration_s": duration_s, "band": list(band), "frames": results, "stats": stats}
    args.out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
