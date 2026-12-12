#!/usr/bin/env python3
"""
Convert an Opus audio file to SRT by calling a Tailscale-reachable STT sidecar API.

The script:
  1. Optionally runs a user-provided sidecar command, such as
     `docker exec tailscale-sidecar tailscale up --auth-key=$TAILSCALE_AUTH_KEY`
  2. Converts the input audio to 16 kHz mono WAV with ffmpeg
  3. POSTs the WAV to /v1/stt/transcribe as multipart/form-data
  4. Converts timestamped STT results to .srt

Usage:
  export TAILSCALE_AUTH_KEY='tskey-auth-...'
  python opus_sidecar_stt_to_srt.py input.opus -o output.srt \
    --tailscale-up-cmd 'docker exec tailscale-sidecar tailscale up --auth-key=$TAILSCALE_AUTH_KEY'
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import requests

import model_stats

DEFAULT_ENDPOINT = "http://100.115.108.44:50001/v1/stt/transcribe"
VAD_MODEL_NAME = "PanShi-VAD-1.0"
ALIGN_MODEL_NAME = "PanShi-Align-1.0"
ASR_TAG_RE = re.compile(r"<\|[^|]*\|>")
PUNCT_RE = re.compile(r"[。！？!?；;]\s*")
SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")

# The VAD caps one speech segment at this length; 15 s keeps the ASR model away from long music-mixed windows.
DEFAULT_VAD_MAX_SEGMENT_MS = 15000
# The VAD misses some lines said over loud music or between moans, and those lines then get no cue at all.
# Stretches between VAD segments at least this long are recognized too ("gap fill"); 0 turns it off. What they give
# back is filtered (drop_gap_fill_noise): in music and breathing the recognizer also hears interjections and stray
# words. On 12 annotated episodes (10-15): lines missed 20 -> 11, cues matching no line 22 -> 42.
DEFAULT_GAP_FILL_MIN_MS = 1500
GAP_FILL_ALONE_UNITS = 2  # a gap-fill cue this short (characters, or words) is dropped when it is alone:
GAP_FILL_ALONE_MS = 2000  # no other cue within this
# Interjections and laughter: a gap-fill cue made only of these is dropped, and so is a lone one-character cue of
# one (drop_lone_interjections).
INTERJECTIONS = frozenset("啊阿哈呵哼嗯唔哦噢喔呃额哎唉呀嘿哇咦诶欸嘻咳")
# The same for languages written in words: a gap-fill cue made only of these is dropped too. In silence the recognizer
# hears Korean 그렇죠 / 그렇게 / 네 where it hears Chinese 嗯: on 60 FLEURS ko_kr sentences joined with silence (10-31),
# 31 such cues sat next to a line (so not alone), and dropping them took the CER from 7.2% to 4.5%.
INTERJECTION_WORDS = frozenset("아 어 음 응 네 예 오 와 에 흠 으 그 저 그렇죠 그쵸 그죠 그렇게 그렇 죠".split())
WORD_RE = re.compile(r"[^\W\d_]+")
# A one-interjection cue with no other cue within this is dropped wherever it was recognized: in music the VAD can
# cut a segment that the recognizer hears as 啊 or 嗯. On 35 annotated episodes (10-24): 128 of 522 such cues are
# that alone, none of them a line (the nearest line of one interjection had a cue 1.1 s away); dropping all 522
# would have lost 11 lines and the first character of 13.
LONE_INTERJECTION_MS = 2000
CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")  # kana and CJK ideographs
# The aligner (PanShi-Align-1.0) accepts at most 180 s of audio per sample.
ALIGN_MAX_CHUNK_MS = 180_000
ALIGN_SENTENCE_END = set("。！？!?；;")
ALIGN_SOFT_BREAK = set("，,、：:")
# Full-width clause breaks: Chinese/Japanese cues cut there stay cut (see merge_subtitle_segments).
CJK_CLAUSE_BREAK = set("，、：")


@dataclass
class SubtitleSegment:
    start_ms: int
    end_ms: int
    text: str
    speaker: Any = None
    # The text from the recognition with hotwords, when the cue was cut from the one without (see refill_cues);
    # merging still goes by text, the subtitle shows hot_text.
    hot_text: str = ""


@dataclass
class AudioChunk:
    path: Path
    start_ms: int
    end_ms: int
    label: str = "initial"
    parent_index: int | None = None
    part: int | None = None


def run_command(cmd: list[str], *, allow_failure: bool = False) -> bool:
    try:
        subprocess.run(cmd, check=not allow_failure)
        return True
    except FileNotFoundError as exc:
        if allow_failure:
            return False
        raise SystemExit(f"Missing command: {cmd[0]}") from exc
    except subprocess.CalledProcessError as exc:
        if allow_failure:
            return False
        raise SystemExit(f"Command failed with exit code {exc.returncode}: {format_command(cmd)}") from exc


def format_command(cmd: list[str]) -> str:
    masked = []
    for part in cmd:
        if part.startswith("--auth-key="):
            masked.append("--auth-key=***")
        else:
            masked.append(part)
    return " ".join(masked)


def capture_command(cmd: list[str]) -> str:
    try:
        completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise SystemExit(f"Missing command: {cmd[0]}") from exc
    except subprocess.CalledProcessError as exc:
        output = (exc.stdout or "") + (exc.stderr or "")
        raise SystemExit(
            f"Command failed with exit code {exc.returncode}: {format_command(cmd)}\n{output[-2000:]}"
        ) from exc
    return (completed.stdout or "") + (completed.stderr or "")


def ensure_tailscale(args: argparse.Namespace) -> None:
    if args.tailscale_up_cmd:
        cmd = shlex.split(os.path.expandvars(args.tailscale_up_cmd))
        run_command(cmd)


def convert_to_wav(input_path: Path, output_path: Path, sample_rate: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required to decode Opus. Install ffmpeg first.")

    run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "wav",
            str(output_path),
        ]
    )


def get_audio_duration_ms(path: Path) -> int:
    if shutil.which("ffprobe") is None:
        raise SystemExit("ffprobe is required. It is normally installed with ffmpeg.")

    output = capture_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    ).strip()
    try:
        return int(round(float(output) * 1000))
    except ValueError as exc:
        raise SystemExit(f"Could not read audio duration from ffprobe output: {output!r}") from exc


def detect_silences(wav_path: Path, args: argparse.Namespace) -> list[tuple[int, int]]:
    output = capture_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(wav_path),
            "-af",
            f"silencedetect=noise={args.silence_threshold}:d={args.min_silence_s}",
            "-f",
            "null",
            "-",
        ]
    )

    silences: list[tuple[int, int]] = []
    current_start_ms: int | None = None
    duration_ms = get_audio_duration_ms(wav_path)

    for line in output.splitlines():
        start_match = SILENCE_START_RE.search(line)
        if start_match:
            current_start_ms = int(round(float(start_match.group(1)) * 1000))
            continue

        end_match = SILENCE_END_RE.search(line)
        if end_match and current_start_ms is not None:
            end_ms = int(round(float(end_match.group(1)) * 1000))
            silences.append((current_start_ms, min(end_ms, duration_ms)))
            current_start_ms = None

    if current_start_ms is not None:
        silences.append((current_start_ms, duration_ms))

    return silences


def merge_intervals(intervals: list[tuple[int, int]], max_gap_ms: int) -> list[tuple[int, int]]:
    if not intervals:
        return []

    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start - last_end <= max_gap_ms:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def speech_intervals_from_silences(
    duration_ms: int,
    silences: list[tuple[int, int]],
    args: argparse.Namespace,
) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    cursor = 0

    for silence_start, silence_end in sorted(silences):
        if silence_start > cursor:
            intervals.append(
                (
                    max(0, cursor - args.speech_pad_ms),
                    min(duration_ms, silence_start + args.speech_pad_ms),
                )
            )
        cursor = max(cursor, silence_end)

    if cursor < duration_ms:
        intervals.append((max(0, cursor - args.speech_pad_ms), duration_ms))

    intervals = [
        (start, end)
        for start, end in merge_intervals(intervals, args.merge_gap_ms)
        if end - start >= args.min_speech_ms
    ]
    # Silence throughout is no speech: sent whole, the recognizer makes up a line for it.
    return intervals


def split_intervals(intervals: list[tuple[int, int]], max_chunk_ms: int) -> list[tuple[int, int]]:
    if max_chunk_ms <= 0:
        return intervals

    split: list[tuple[int, int]] = []
    for start, end in intervals:
        cursor = start
        while end - cursor > max_chunk_ms:
            split.append((cursor, cursor + max_chunk_ms))
            cursor += max_chunk_ms
        if end > cursor:
            split.append((cursor, end))
    return split


def export_audio_chunk(wav_path: Path, output_path: Path, start_ms: int, end_ms: int, sample_rate: int) -> None:
    duration_ms = max(1, end_ms - start_ms)
    run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_ms / 1000:.3f}",
            "-t",
            f"{duration_ms / 1000:.3f}",
            "-i",
            str(wav_path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "wav",
            str(output_path),
        ]
    )


def detect_speech_vad(wav_path: Path, args: argparse.Namespace) -> list[tuple[int, int]]:
    """Ask the ASR backend's VAD endpoint (PanShi-VAD-1.0) for speech segments (ms)."""
    vad_url = getattr(args, "vad_url", "") or ""
    if not vad_url:
        raise RuntimeError("vad_url is not configured")
    data = {"max_segment_ms": str(getattr(args, "vad_max_segment_ms", DEFAULT_VAD_MAX_SEGMENT_MS))}
    with model_stats.call(VAD_MODEL_NAME), wav_path.open("rb") as audio_file:
        response = requests.post(
            vad_url,
            files={"audio": (wav_path.name, audio_file, "audio/wav")},
            data=data,
            timeout=(10, float(getattr(args, "vad_timeout_s", 600))),
        )
        response.raise_for_status()
    segments = response.json().get("segments")
    if not isinstance(segments, list):
        raise RuntimeError(f"VAD response has no segments list: {response.text[:500]}")
    return [(int(item[0]), int(item[1])) for item in segments]


def speech_intervals_from_vad(
    duration_ms: int,
    segments: list[tuple[int, int]],
    args: argparse.Namespace,
) -> list[tuple[int, int]]:
    # VAD segments are used as-is (no padding or gap merging): each one is a separate ASR request, which is
    # what keeps music between lines out of the recognizer. Only blips shorter than min_speech_ms are dropped.
    intervals = sorted(
        (max(0, start), min(duration_ms, end))
        for start, end in segments
    )
    return [(start, end) for start, end in intervals if end - start >= args.min_speech_ms]


def vad_gaps(duration_ms: int, segments: list[tuple[int, int]], min_ms: int, max_ms: int) -> list[tuple[int, int]]:
    """Stretches at least min_ms long that no VAD segment covers (before the first, between, after the last), cut
    into pieces of at most max_ms: the gap-fill chunks."""
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for start, end in sorted((max(0, s), min(duration_ms, e)) for s, e in segments) + [(duration_ms, duration_ms)]:
        if start - cursor >= min_ms:
            gaps.extend(split_intervals([(cursor, start)], max_ms))
        cursor = max(cursor, end)
    return gaps


def _text_units(text: str) -> int:
    """Kana / CJK characters count one each, other text one per word."""
    return len(CJK_CHAR_RE.findall(text)) + sum(
        1 for word in CJK_CHAR_RE.sub(" ", text).split() if not all(_is_align_punct(char) for char in word)
    )


def _alone(seg: SubtitleSegment, segments: list[SubtitleSegment], within_ms: int) -> bool:
    """No other cue starts or ends within within_ms of this one."""
    return not any(
        other is not seg and other.start_ms - seg.end_ms <= within_ms and seg.start_ms - other.end_ms <= within_ms
        for other in segments
    )


def drop_gap_fill_noise(
    segments: list[SubtitleSegment], gap_spans: list[tuple[int, int]]
) -> tuple[list[SubtitleSegment], int]:
    """Of the cues recognized in gap-fill chunks, drop those made only of interjections or laughter (INTERJECTIONS,
    INTERJECTION_WORDS), and those of one or two characters (or words) with no other cue within GAP_FILL_ALONE_MS: in
    music and breathing the recognizer hears these far more often than a line. Returns the kept segments and how many
    were dropped."""

    def in_gap(seg: SubtitleSegment) -> bool:
        # By where the cue starts: a cue never starts before its chunk, but without timestamps it can run past it.
        return any(start <= seg.start_ms < end for start, end in gap_spans)

    kept = []
    for seg in segments:
        if gap_spans and in_gap(seg):
            letters = {char for char in seg.text if not _is_align_punct(char)}
            words = WORD_RE.findall(seg.text)
            if letters <= INTERJECTIONS or (words and set(words) <= INTERJECTION_WORDS) or (
                _text_units(seg.text) <= GAP_FILL_ALONE_UNITS and _alone(seg, segments, GAP_FILL_ALONE_MS)
            ):
                continue
        kept.append(seg)
    return kept, len(segments) - len(kept)


def drop_lone_interjections(segments: list[SubtitleSegment]) -> tuple[list[SubtitleSegment], int]:
    """Drop cues of one interjection character (啊。, 嗯？) with no other cue within LONE_INTERJECTION_MS. Returns the
    kept segments and how many were dropped."""

    def lone_interjection(seg: SubtitleSegment) -> bool:
        letters = [char for char in seg.text if not _is_align_punct(char)]
        return len(letters) == 1 and letters[0] in INTERJECTIONS and _alone(seg, segments, LONE_INTERJECTION_MS)

    kept = [seg for seg in segments if not lone_interjection(seg)]
    return kept, len(segments) - len(kept)


def build_audio_chunks(wav_path: Path, chunks_dir: Path, args: argparse.Namespace) -> list[AudioChunk]:
    return build_audio_chunks_with_info(wav_path, chunks_dir, args)[0]


def build_audio_chunks_with_info(
    wav_path: Path,
    chunks_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[AudioChunk], dict[str, Any]]:
    """Split audio for ASR. Returns the chunks plus which segmenter actually ran.

    segmenter="vad" uses the VAD through the backend and falls back to ffmpeg silencedetect only if VAD fails;
    VAD finding no speech means there is none (no chunks). The default "silence" keeps the original
    silencedetect behaviour. With VAD and gap_fill_min_ms > 0, the stretches between VAD segments at least that
    long are chunks too, labelled "gap". No chunks at all sets info["no_speech"].
    """
    duration_ms = get_audio_duration_ms(wav_path)
    if not args.skip_silence:
        return [AudioChunk(path=wav_path, start_ms=0, end_ms=duration_ms)], {"segmenter": "none"}

    requested = getattr(args, "segmenter", "silence") or "silence"
    info: dict[str, Any] = {"segmenter": "silence", "requested_segmenter": requested}
    intervals: list[tuple[int, int]] | None = None
    gaps: list[tuple[int, int]] = []
    if requested == "vad":
        print("Detecting speech with VAD...")
        try:
            vad_segments = detect_speech_vad(wav_path, args)
            intervals = speech_intervals_from_vad(duration_ms, vad_segments, args)
            info.update(segmenter="vad", vad_segment_count=len(intervals))
            # No speech from VAD is its answer, not a failure: silencedetect would pass the music or noise on to the
            # recognizer, which makes up a line (嗯, 啊) for it. So gaps are only filled between lines VAD heard.
            gap_fill_min_ms = getattr(args, "gap_fill_min_ms", 0)
            if intervals and gap_fill_min_ms > 0:
                max_ms = getattr(args, "vad_max_segment_ms", DEFAULT_VAD_MAX_SEGMENT_MS)
                gaps = vad_gaps(duration_ms, vad_segments, gap_fill_min_ms, max_ms)
                info.update(gap_fill_chunk_count=len(gaps), gap_fill_ms=sum(end - start for start, end in gaps))
        except Exception as exc:
            intervals = None
            info.update(segmenter="silence", vad_fallback_reason=f"{type(exc).__name__}: {exc}"[:500])
            print(f"VAD unavailable ({info['vad_fallback_reason']}); falling back to silencedetect")

    if intervals is None:
        print("Detecting silence...")
        silences = detect_silences(wav_path, args)
        intervals = speech_intervals_from_silences(duration_ms, silences, args)
    pieces = sorted([(start, end, "initial") for start, end in split_intervals(intervals, args.max_chunk_ms)]
                    + [(start, end, "gap") for start, end in gaps])

    speech_ms = sum(end - start for start, end, _ in pieces)
    skipped_ms = max(0, duration_ms - speech_ms)
    if not pieces:
        info["no_speech"] = True
    print(
        f"Audio duration {duration_ms / 1000:.1f}s; sending {speech_ms / 1000:.1f}s "
        f"across {len(pieces)} chunk(s) ({len(gaps)} gap fill), skipped {skipped_ms / 1000:.1f}s silence"
    )

    chunks: list[AudioChunk] = []
    for index, (start_ms, end_ms, label) in enumerate(pieces, start=1):
        chunk_path = chunks_dir / f"chunk_{index:04d}_{start_ms}_{end_ms}.wav"
        export_audio_chunk(wav_path, chunk_path, start_ms, end_ms, args.sample_rate)
        chunks.append(AudioChunk(path=chunk_path, start_ms=start_ms, end_ms=end_ms, label=label))
    return chunks, info


def build_retry_chunks(
    wav_path: Path,
    retry_dir: Path,
    failed_stats: list[dict[str, Any]],
    retry_chunk_ms: int,
    args: argparse.Namespace,
    label: str,
) -> list[AudioChunk]:
    retry_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[AudioChunk] = []

    for failed in failed_stats:
        start_ms = int(failed["start_ms"])
        end_ms = int(failed["end_ms"])
        parent_index = int(failed.get("parent_index") or failed.get("index") or len(chunks) + 1)
        cursor = start_ms
        part = 1

        while cursor < end_ms:
            part_end = min(end_ms, cursor + retry_chunk_ms)
            chunk_path = retry_dir / f"{label}_{parent_index:04d}_{part:02d}_{cursor}_{part_end}.wav"
            export_audio_chunk(wav_path, chunk_path, cursor, part_end, args.sample_rate)
            chunks.append(
                AudioChunk(
                    path=chunk_path,
                    start_ms=cursor,
                    end_ms=part_end,
                    label=label,
                    parent_index=parent_index,
                    part=part,
                )
            )
            cursor = part_end
            part += 1

    return chunks


def summarize_chunks(duration_ms: int, chunks: list[AudioChunk]) -> dict[str, Any]:
    speech_ms = sum(chunk.end_ms - chunk.start_ms for chunk in chunks)
    return {
        "audio_duration_ms": duration_ms,
        "sent_audio_ms": speech_ms,
        "skipped_silence_ms": max(0, duration_ms - speech_ms),
        "chunk_count": len(chunks),
        "chunks": [
            {
                "index": index,
                "start_ms": chunk.start_ms,
                "end_ms": chunk.end_ms,
                "duration_ms": chunk.end_ms - chunk.start_ms,
            }
            for index, chunk in enumerate(chunks, start=1)
        ],
    }


def call_stt_api(wav_path: Path, args: argparse.Namespace) -> dict[str, Any] | list[Any]:
    hotwords = parse_hotwords(args.hotwords)
    data = {
        "sample_rate": str(args.sample_rate),
        "language": args.language,
        "itn": "true" if args.itn else "false",
        "hotwords": json.dumps(hotwords, ensure_ascii=False),
    }
    if args.model:
        data["model"] = args.model

    with wav_path.open("rb") as audio_file:
        files = {"audio": (wav_path.name, audio_file, "audio/wav")}
        proxies = {"http": args.proxy, "https": args.proxy} if args.proxy else None
        response = requests.post(
            args.endpoint,
            files=files,
            data=data,
            proxies=proxies,
            timeout=(args.connect_timeout, args.read_timeout),
        )

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        body = response.text[:2000]
        raise SystemExit(f"STT API failed: HTTP {response.status_code}\n{body}") from exc

    try:
        return response.json()
    except ValueError as exc:
        raise SystemExit(f"STT API did not return JSON:\n{response.text[:2000]}") from exc


def parse_hotwords(value: str) -> list[str]:
    value = value.strip()
    if not value:
        return []

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [item.strip() for item in value.split(",") if item.strip()]

    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise SystemExit("--hotwords must be a JSON string array or a comma-separated string")
    return parsed


def clean_text(text: Any) -> str:
    text = ASR_TAG_RE.sub("", str(text or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def to_ms(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default

    # Some APIs return seconds as floats, while our ASR backend's fields usually use ms.
    if 0 < number < 10_000 and not float(number).is_integer():
        number *= 1000
    return max(0, int(round(number)))


def format_srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    hours = ms // 3_600_000
    minutes = (ms % 3_600_000) // 60_000
    seconds = (ms % 60_000) // 1_000
    millis = ms % 1_000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def wrap_subtitle_text(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    if " " not in text:
        return "\n".join(text[i : i + width] for i in range(0, len(text), width))
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False))


def write_srt(path: Path, segments: Iterable[SubtitleSegment], line_width: int) -> None:
    previous_end = 0
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for index, segment in enumerate(segments, start=1):
            start = max(segment.start_ms, previous_end)
            end = max(segment.end_ms, start + 300)
            previous_end = end

            text = segment.text
            if segment.speaker is not None:
                text = f"[Speaker {segment.speaker}] {text}"
            text = wrap_subtitle_text(text, line_width)

            output.write(f"{index}\n")
            output.write(f"{format_srt_time(start)} --> {format_srt_time(end)}\n")
            output.write(f"{text}\n\n")


def offset_segments(segments: list[SubtitleSegment], offset_ms: int) -> list[SubtitleSegment]:
    return [
        SubtitleSegment(
            start_ms=segment.start_ms + offset_ms,
            end_ms=segment.end_ms + offset_ms,
            text=segment.text,
            speaker=segment.speaker,
            hot_text=segment.hot_text,
        )
        for segment in segments
    ]


SRT_TRAILING_PUNCT = set("。！？!?；;，,、.:：)]}）】」』")
SRT_OPENING_PUNCT = set("([{（【「『")


def join_subtitle_text(left: str, right: str) -> str:
    left = left.strip()
    right = right.strip()
    if not left:
        return right
    if not right:
        return left
    if right[0] in SRT_TRAILING_PUNCT or left[-1] in SRT_OPENING_PUNCT:
        return left + right
    if left[-1].isascii() and right[0].isascii():
        return left + " " + right
    return left + right


def merge_subtitle_segments(
    segments: list[SubtitleSegment],
    *,
    max_chars: int,
    max_duration_ms: int = 7000,
    max_gap_ms: int = 900,
    keep_sentence_breaks: bool = False,
) -> list[SubtitleSegment]:
    """Join adjacent short cues. keep_sentence_breaks=True never joins across sentence-final punctuation or a
    Chinese/Japanese comma, so cues cut per clause from forced alignment stay one clause each."""
    if not segments:
        return []

    max_chars = max(1, max_chars)
    max_duration_ms = max(300, max_duration_ms)
    max_gap_ms = max(0, max_gap_ms)
    ordered = sorted(segments, key=lambda item: (item.start_ms, item.end_ms))
    merged: list[SubtitleSegment] = []
    current: SubtitleSegment | None = None

    for segment in ordered:
        text = segment.text.strip()
        if not text:
            continue
        normalized = SubtitleSegment(
            start_ms=segment.start_ms,
            end_ms=max(segment.end_ms, segment.start_ms + 300),
            text=text,
            speaker=segment.speaker,
            hot_text=segment.hot_text.strip(),
        )
        if current is None:
            current = normalized
            continue

        gap_ms = normalized.start_ms - current.end_ms
        candidate_text = join_subtitle_text(current.text, normalized.text)
        candidate_end = max(current.end_ms, normalized.end_ms)
        candidate_duration = candidate_end - current.start_ms
        can_merge = (
            current.speaker == normalized.speaker
            and gap_ms <= max_gap_ms
            and len(candidate_text) <= max_chars
            and candidate_duration <= max_duration_ms
            and not (keep_sentence_breaks and current.text[-1] in ALIGN_SENTENCE_END | CJK_CLAUSE_BREAK)
        )
        if can_merge:
            hot_text = ""
            if current.hot_text or normalized.hot_text:
                hot_text = join_subtitle_text(current.hot_text or current.text, normalized.hot_text or normalized.text)
            current = SubtitleSegment(
                start_ms=current.start_ms,
                end_ms=candidate_end,
                text=candidate_text,
                speaker=current.speaker,
                hot_text=hot_text,
            )
            continue

        merged.append(current)
        current = normalized

    if current is not None:
        merged.append(current)
    return merged


# A cue ending with these is likely unfinished (boosts continues_next) when the cue is short.
_CONTINUE_ENDS = set("的了在把被给和跟要想")
_CONTINUE_STARTS = set("的了着就才都也")
_QUESTION_PARTICLES = set("吗呢吧啊")
_COMMA_END = tuple("，,")
_PERIOD_END = tuple("。．.！!；;")
_QUESTION_END = tuple("？?")
_VOCATIVES = {
    "喂", "哥", "哥哥", "爸", "老爸", "妈", "好", "好的", "好了", "对", "对了",
    "嗯", "别", "那个", "兄弟", "苏老师", "苏小姐", "苏婉婷", "邓家伟",
    "遵命", "咋了", "不行", "您好", "你好",
}
# Same or near pinyin finals used when correcting hotwords.
_NEAR_FINALS = (
    ("yue", "yuan"), ("yuan", "yue"),
    ("in", "ing"), ("ing", "in"),
    ("an", "ang"), ("ang", "an"),
    ("en", "eng"), ("eng", "en"),
    ("ian", "iang"), ("iang", "ian"),
    ("uan", "uang"), ("uang", "uan"),
)
_HOTWORD_BOUND = set("。！？!?；;，,、.:：)]}）】」』([{（【「『 ")
_PINYIN_FALLBACK = {
    "陈": "chen", "院": "yuan", "悦": "yue", "愿": "yuan",
    "沉": "chen", "冤": "yuan", "得": "de", "雪": "xue",
    # Tone-only / homophone fixes when pypinyin is not installed (是我吗→是我妈, 周燕→周砚).
    "是": "shi", "我": "wo", "吗": "ma", "妈": "ma", "嘛": "ma",
    "周": "zhou", "燕": "yan", "砚": "yan",
}


def continues_next_score(current: str, nxt: str, gap_ms: int) -> float:
    """How likely current and nxt are one sentence that was cut mid-clause. 0–1."""
    left = current.strip()
    right = nxt.strip()
    if not left or not right:
        return 0.0
    score = 0.0
    if gap_ms < 0:
        gap_ms = 0
    if gap_ms < 300:
        score += 0.25
    elif gap_ms <= 600:
        score += 0.18
    left_comma = left.endswith(_COMMA_END)
    left_question = left.endswith(_QUESTION_END)
    left_period = left.endswith(_PERIOD_END)
    body = left.rstrip("。！？!?；;，,、. ")
    right_body = right.rstrip("。！？!?；;，,、. ")
    if left_comma:
        score += 0.52
    if body == left:
        score += 0.45
    if len(right_body) == 1 and right.endswith(("。", ".", "，", ",")) and not left_period and gap_ms <= 600:
        score += 0.35
    if body in _VOCATIVES:
        score += 0.15
    if 1 <= len(body) <= 3:
        score += 0.20
    if body and body[-1] in _CONTINUE_ENDS and len(body) <= 6:
        score += 0.25
    if right[0] in _CONTINUE_STARTS:
        score += 0.20
    if body and body[-1] in _QUESTION_PARTICLES:
        score -= 0.45
    if left_question:
        score -= 0.45
    if right.endswith(_QUESTION_END) and not left_comma:
        score -= 0.20
    if left_period and len(body) >= 4:
        score -= 0.40
    if gap_ms > 600:
        score -= 0.25
    return max(0.0, min(1.0, score))


def merge_by_continues(
    segments: list[SubtitleSegment],
    *,
    max_chars: int,
    max_duration_ms: int,
    threshold: float = 0.7,
) -> list[SubtitleSegment]:
    """Join adjacent cues whose continues_next score is at least threshold; drop the period in between."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda item: (item.start_ms, item.end_ms))
    merged: list[SubtitleSegment] = []
    current = ordered[0]
    for nxt in ordered[1:]:
        gap = nxt.start_ms - current.end_ms
        score = continues_next_score(current.text, nxt.text, gap)
        joined = _join_dropping_period(current.text, nxt.text)
        duration = max(current.end_ms, nxt.end_ms) - current.start_ms
        if score >= threshold and len(joined) <= max_chars and duration <= max_duration_ms:
            current = SubtitleSegment(current.start_ms, max(current.end_ms, nxt.end_ms), joined, current.speaker)
            continue
        merged.append(current)
        current = nxt
    merged.append(current)
    return merged


def _join_dropping_period(left: str, right: str) -> str:
    left, right = left.strip(), right.strip()
    while left and left[-1] in "。．.":
        left = left[:-1]
    return left + right


def _pinyin_of(text: str) -> list[str]:
    try:
        from pypinyin import Style, lazy_pinyin

        return [item.lower() for item in lazy_pinyin(text, style=Style.NORMAL)]
    except Exception:
        return [_PINYIN_FALLBACK.get(char, "") for char in text]


def _pinyin_toned(text: str) -> list[str]:
    """Syllables with tone numbers (chen2). Empty when pypinyin is missing (do not treat as a match)."""
    try:
        from pypinyin import Style, lazy_pinyin

        return [item.lower() for item in lazy_pinyin(text, style=Style.TONE3)]
    except Exception:
        return []


def _pinyin_near(left: list[str], right: list[str]) -> bool:
    if len(left) != len(right) or not left or "" in left or "" in right:
        return False
    diffs = 0
    for a, b in zip(left, right):
        if a == b:
            continue
        diffs += 1
        if diffs > 1:
            return False
        # Compare finals when the initial matches; otherwise require a known near pair on the whole syllable.
        if a[:1] == b[:1] and (a[1:], b[1:]) in _NEAR_FINALS:
            continue
        if (a, b) in _NEAR_FINALS:
            continue
        return False
    return diffs == 1


def _same_base_one_char_diff(piece: str, word: str) -> bool:
    """Same untone pinyin, exactly one character different: 是我吗 → 是我妈.

    沉冤 vs 陈院 shares the base pinyin but differs in two characters, so it stays out
    (a real word must not become the hotword name).
    """
    if len(piece) != len(word) or len(piece) < 2:
        return False
    if sum(1 for a, b in zip(piece, word) if a != b) != 1:
        return False
    left, right = _pinyin_of(piece), _pinyin_of(word)
    return bool(left) and left == right and "" not in left


def _is_boundary(text: str, index: int) -> bool:
    return index <= 0 or index >= len(text) or text[index] in _HOTWORD_BOUND


def correct_hotwords(
    segments: list[SubtitleSegment],
    hotwords: list[str] | None,
    enabled: bool = True,
) -> tuple[list[SubtitleSegment], list[dict[str, Any]]]:
    """Replace a same/near-pinyin fragment with the hotword when both sides are a cue or punctuation boundary."""
    if not enabled or not hotwords:
        return list(segments), []
    words = [word.strip() for word in hotwords if word and len(word.strip()) >= 2]
    if not words:
        return list(segments), []
    word_set = set(words)
    pinyin = {word: _pinyin_of(word) for word in words}
    toned = {word: _pinyin_toned(word) for word in words}
    fixes: list[dict[str, Any]] = []
    out: list[SubtitleSegment] = []
    for segment in segments:
        text = segment.text
        for word in sorted(words, key=len, reverse=True):
            target = pinyin[word]
            target_toned = toned[word]
            width = len(word)
            if width < 2 or not target or "" in target:
                continue
            i = 0
            replaced = []
            while i <= len(text) - width:
                piece = text[i:i + width]
                if piece == word or piece in word_set:
                    i += width
                    continue
                if not _is_boundary(text, i - 1):
                    i += 1
                    continue
                same_toned = bool(target_toned) and _pinyin_toned(piece) == target_toned
                near = _pinyin_near(_pinyin_of(piece), target)
                # Left boundary is enough for same-tone or a one-syllable near pair (陈悦现在).
                # 沉冤 vs 陈院 is the same untone with different tones and two char diffs — left out.
                # 是我吗 vs 是我妈: same base, one char (tone-only) — corrected.
                tone_only = _same_base_one_char_diff(piece, word)
                if same_toned or near or tone_only:
                    replaced.append({"from": piece, "to": word, "start_ms": segment.start_ms})
                    text = text[:i] + word + text[i + width:]
                    i += width
                    continue
                i += 1
            fixes.extend(replaced)
        out.append(SubtitleSegment(segment.start_ms, segment.end_ms, text, segment.speaker, hot_text=segment.hot_text))
    return out, fixes


def extract_payload(response_json: dict[str, Any] | list[Any]) -> Any:
    payload: Any = response_json
    if isinstance(payload, dict):
        for key in ("data", "result", "results", "payload"):
            if key in payload:
                payload = payload[key]
                break
    if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], dict):
        return payload[0]
    return payload


def get_text_from_segment(seg: dict[str, Any]) -> str:
    return clean_text(
        seg.get("text")
        or seg.get("sentence")
        or seg.get("transcript")
        or seg.get("raw_text")
        or seg.get("onebest")
        or ""
    )


def segments_from_segment_list(items: list[Any]) -> list[SubtitleSegment]:
    segments: list[SubtitleSegment] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = get_text_from_segment(item)
        if not text:
            continue

        timestamps = item.get("timestamp") or item.get("timestamps") or []
        start_default = to_ms(timestamps[0][0]) if timestamps else 0
        end_default = to_ms(timestamps[-1][1], start_default + 300) if timestamps else start_default + 300
        start = segment_boundary_ms(item, "start", ("start_ms", "begin_time"), start_default)
        end = segment_boundary_ms(item, "end", ("end_ms", "end_time"), end_default)

        segments.append(
            SubtitleSegment(
                start_ms=start,
                end_ms=end,
                text=text,
                speaker=item.get("spk", item.get("speaker")),
            )
        )
    return segments


def segment_boundary_ms(item: dict[str, Any], seconds_key: str, ms_keys: tuple[str, ...], default: int) -> int:
    for key in ms_keys:
        if key in item:
            return to_ms(item.get(key), default)
    if seconds_key not in item:
        return default

    value = item.get(seconds_key)
    if isinstance(value, float):
        return seconds_to_ms(value, default)
    if isinstance(value, str) and "." in value:
        return seconds_to_ms(value, default)
    return to_ms(value, default)


def split_by_punctuation(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for match in PUNCT_RE.finditer(text):
        end = match.end()
        part = text[start:end].strip()
        if part:
            parts.append(part)
        start = end
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts or ([text] if text else [])


def split_long_text(text: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    for sentence in split_by_punctuation(text):
        if len(sentence) <= max_chars:
            parts.append(sentence)
        elif " " in sentence:
            parts.extend(textwrap.wrap(sentence, width=max_chars, break_long_words=False))
        else:
            parts.extend(sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars))
    return [part for part in parts if part.strip()]


def segments_from_token_timestamps(payload: dict[str, Any], max_chars: int) -> list[SubtitleSegment]:
    timestamps = payload.get("timestamp") or payload.get("timestamps") or []
    if not timestamps and isinstance(payload.get("raw"), list):
        for raw_item in payload["raw"]:
            if isinstance(raw_item, dict) and (raw_item.get("timestamp") or raw_item.get("timestamps")):
                timestamps = raw_item.get("timestamp") or raw_item.get("timestamps") or []
                break
    text = clean_text(payload.get("raw_text") or payload.get("text") or payload.get("transcript") or "")
    if not timestamps or not text:
        return []

    pieces = split_long_text(text, max_chars)
    total_chars = sum(len(piece) for piece in pieces)
    if not pieces or total_chars <= 0:
        return []

    segments: list[SubtitleSegment] = []
    ts_index = 0
    ts_count = len(timestamps)
    for piece in pieces:
        token_count = max(1, round(len(piece) / total_chars * ts_count))
        token_count = min(token_count, ts_count - ts_index)
        if token_count <= 0:
            break
        chunk = timestamps[ts_index : ts_index + token_count]
        ts_index += token_count
        start = timestamp_start_ms(chunk[0])
        end = timestamp_end_ms(chunk[-1], start + 300)
        segments.append(SubtitleSegment(start_ms=start, end_ms=end, text=piece))
    return segments


def timestamp_start_ms(item: Any) -> int:
    if isinstance(item, dict):
        if "start_time" in item:
            return seconds_to_ms(item.get("start_time"))
        return to_ms(item.get("start", item.get("start_ms")))
    if isinstance(item, (list, tuple)) and item:
        return to_ms(item[0])
    return 0


def timestamp_end_ms(item: Any, default: int) -> int:
    if isinstance(item, dict):
        if "end_time" in item:
            return seconds_to_ms(item.get("end_time"), default)
        return to_ms(item.get("end", item.get("end_ms")), default)
    if isinstance(item, (list, tuple)) and len(item) > 1:
        return to_ms(item[1], default)
    return default


def seconds_to_ms(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(round(float(value) * 1000)))
    except (TypeError, ValueError):
        return default


def segments_from_response(response_json: dict[str, Any] | list[Any], max_chars: int) -> list[SubtitleSegment]:
    payload = extract_payload(response_json)

    if isinstance(payload, dict):
        for key in ("sentence_info", "segments", "sentences", "chunks"):
            items = payload.get(key)
            if isinstance(items, list):
                segments = segments_from_segment_list(items)
                if segments:
                    return segments

        segments = segments_from_token_timestamps(payload, max_chars)
        if segments:
            return segments

        text = clean_text(payload.get("text") or payload.get("transcript") or "")
        if text:
            return [SubtitleSegment(start_ms=0, end_ms=3000, text=text)]

    if isinstance(payload, list):
        segments = segments_from_segment_list(payload)
        if segments:
            return segments

    return []


def call_aligner(
    items: list[tuple[Path, str]],
    language: str,
    aligner_url: str,
    timeout_s: float = 600,
) -> list[dict[str, Any]]:
    """Force-align recognized text to its audio with the aligner service (aligner_server.py).

    Returns one dict per input, in order: {"ok": True, "items": [[unit, start_ms, end_ms], ...]} with times relative
    to that audio file, or {"ok": False, "error": ...}.
    """
    if not aligner_url:
        raise RuntimeError("aligner_url is not configured")
    handles = [path.open("rb") for path, _ in items]
    try:
        files = [("audios", (path.name, handle, "audio/wav")) for (path, _), handle in zip(items, handles)]
        data = {"texts": json.dumps([text for _, text in items], ensure_ascii=False), "language": language}
        with model_stats.call(ALIGN_MODEL_NAME, items=len(items)):
            response = requests.post(aligner_url, files=files, data=data, timeout=(10, timeout_s))
            response.raise_for_status()
    finally:
        for handle in handles:
            handle.close()
    results = response.json().get("results")
    if not isinstance(results, list) or len(results) != len(items):
        raise RuntimeError(f"aligner returned {type(results).__name__} for {len(items)} inputs")
    return results


def _is_align_punct(char: str) -> bool:
    return char.isspace() or unicodedata.category(char)[0] in "PSZ"


def _align_len(text: str) -> int:
    return sum(1 for char in text if not _is_align_punct(char))


def _unit_owners(text: str, units: list[Any]) -> list[int | None]:
    """The aligned unit covering each character of text (None for punctuation, spaces, and text past the last unit)."""
    owner: list[int | None] = []
    k = needed = covered = 0
    for char in text:
        if _is_align_punct(char):
            owner.append(None)
            continue
        needed += 1
        while k < len(units) and covered < needed:
            covered += max(1, _align_len(str(units[k][0])))
            k += 1
        owner.append(k - 1 if covered >= needed and k else None)
    return owner


def _trailing_punct(text: str) -> str:
    stripped = text.rstrip()
    end = len(stripped)
    while end and _is_align_punct(stripped[end - 1]) and not stripped[end - 1].isspace():
        end -= 1
    return stripped[end:]


def refill_cues(cues: list[SubtitleSegment], text: str, units: list[Any]) -> list[SubtitleSegment]:
    """Put a second recognition of the same audio (text, aligned to units) into cues cut from the first one, as
    hot_text. The two texts are matched character by character in reading order, so each character goes to the cue
    its counterpart is in (a word heard differently, 楚夜 → 楚叶, takes the place of the one it replaces); a character
    only the second recognition has goes to the cue before or after it, whichever its aligned time is nearer.
    Punctuation goes with the character before it. Cues keep their own times and ending punctuation, so where a
    subtitle starts and ends does not depend on the second recognition; a cue no character went to, or whose new
    words have no character in common with its own, keeps its text.
    Cues and units are in the same time frame (both relative to the chunk)."""
    text = clean_text(text)
    if not cues or not text:
        return cues
    first = [(char, k) for k, cue in enumerate(cues) for char in cue.text if not _is_align_punct(char)]
    positions = [i for i, char in enumerate(text) if not _is_align_punct(char)]
    owner = _unit_owners(text, units) if units else [None] * len(text)

    def nearest(candidates: list[int], i: int, fallback: int) -> int:
        """The candidate cue nearest the aligned time of character i (fallback without a time)."""
        if len(candidates) == 1 or owner[i] is None:
            return fallback
        unit = units[owner[i]]
        middle = (int(unit[1]) + int(unit[2])) // 2
        return min(candidates, key=lambda k: 0 if cues[k].start_ms <= middle <= cues[k].end_ms
                   else min(abs(middle - cues[k].start_ms), abs(middle - cues[k].end_ms)))

    cue_of: list[int | None] = [None] * len(text)
    matcher = difflib.SequenceMatcher(None, [char for char, _ in first], [text[i] for i in positions], autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "delete":
            continue
        inside = sorted({first[k][1] for k in range(i1, i2)})
        # Characters only heard the second time (an insert, or a longer replacement) may belong to the cue before
        # or after: that is decided by their aligned time.
        around = sorted(set(inside) | {first[k][1] for k in (i1 - 1, i2) if 0 <= k < len(first)})
        for j in range(j1, j2):
            if op == "equal" or i2 - i1 == j2 - j1:
                cue_of[positions[j]] = first[i1 + (j - j1)][1]  # one for one (a word heard differently)
                continue
            candidates = inside or around
            proportional = candidates[min(len(candidates) - 1, (j - j1) * len(candidates) // (j2 - j1))]
            cue_of[positions[j]] = nearest(around, positions[j], proportional)

    pieces: list[list[str]] = [[] for _ in cues]
    current: int | None = None
    for i, char in enumerate(text):
        if cue_of[i] is not None:
            current = cue_of[i]
        if current is not None:
            pieces[current].append(char)

    filled = []
    for cue, piece in zip(cues, pieces):
        words = "".join(piece).strip()
        if not _align_len(words):
            filled.append(cue)
            continue
        body = words[: len(words) - len(_trailing_punct(words))].rstrip()
        if not {char for char in body if not _is_align_punct(char)} & {char for char in cue.text}:
            # Not one character in common: the hotwords led the model elsewhere (然后自己 → 小蓝，本座; a sigh first
            # heard as "Oh no." → 骚扰), not a word heard better. The cue keeps its own text.
            filled.append(cue)
            continue
        hot_text = body + _trailing_punct(cue.text)
        filled.append(SubtitleSegment(cue.start_ms, cue.end_ms, cue.text, cue.speaker, hot_text=hot_text))
    return filled


def pad_cue_ends(segments: list[SubtitleSegment], pad_ms: int, limit_ms: int | None = None) -> list[SubtitleSegment]:
    """Move each cue's end pad_ms later, never past the next cue's start (or limit_ms): the aligner ends a cue where
    the last character's sound ends, people hear (and annotate) it as lasting a little longer."""
    if pad_ms <= 0:
        return segments
    ordered = sorted(segments, key=lambda item: (item.start_ms, item.end_ms))
    padded = []
    for index, segment in enumerate(ordered):
        cap = ordered[index + 1].start_ms if index + 1 < len(ordered) else limit_ms
        end = segment.end_ms + pad_ms if cap is None else max(segment.end_ms, min(segment.end_ms + pad_ms, cap))
        padded.append(SubtitleSegment(segment.start_ms, end, segment.text, segment.speaker, hot_text=segment.hot_text))
    return padded


def segments_from_alignment(
    text: str,
    units: list[Any],
    max_chars: int,
    max_duration_ms: int = 7000,
    pause_ms: int = 0,
) -> list[SubtitleSegment]:
    """Cut aligned text into cues, the way short-drama subtitles are written: always at sentence-final punctuation;
    for Chinese/Japanese text at every comma too (one clause a cue), for space-delimited text at a comma once the cue
    is long; where the speaker paused at least pause_ms between two units (0: never); and, once a cue reaches
    max_chars / max_duration_ms, at its longest pause rather than mid-word. Cue times are the first and last aligned
    unit's times, so they follow the speech instead of being spread across the chunk by character count.

    units are aligner output, [unit_text, start_ms, end_ms], in text order; a unit is one CJK character or one
    latin/digit word (so "500" is one unit covering three characters).
    """
    text = clean_text(text)
    if not text or not units:
        return []
    max_chars = max(1, max_chars)
    max_duration_ms = max(300, max_duration_ms)
    spaced = " " in text
    owner = _unit_owners(text, units)

    def gap_before(i: int) -> int | None:
        """The pause before character i if it starts a unit, None if a cue may not start there (inside a unit or,
        for space-delimited text, inside a word)."""
        if owner[i] is None or (spaced and (i == 0 or not text[i - 1].isspace())):
            return None
        previous = next((owner[j] for j in range(i - 1, -1, -1) if owner[j] is not None), None)
        if previous is None or previous == owner[i]:
            return None
        return max(0, int(units[owner[i]][1]) - int(units[previous][2]))

    segments: list[SubtitleSegment] = []

    def emit(begin: int, stop: int) -> None:
        piece = text[begin:stop].strip()
        if not piece or not _align_len(piece):
            return
        owned = [owner[i] for i in range(begin, stop) if owner[i] is not None]
        if owned:
            first, last = units[owned[0]], units[owned[-1]]
            start = int(first[1])
            segments.append(SubtitleSegment(start_ms=start, end_ms=max(start, int(last[2])), text=piece))
        elif segments:
            # No unit left for this text (the aligner normalised it differently, or a multi-character unit was
            # already taken by the previous cue): keep the words on the previous cue rather than invent a time.
            last_cue = segments[-1]
            segments[-1] = SubtitleSegment(last_cue.start_ms, last_cue.end_ms, join_subtitle_text(last_cue.text, piece))

    def cue_size(begin: int, stop: int) -> tuple[int, int]:
        owned = [owner[i] for i in range(begin, stop) if owner[i] is not None]
        duration = int(units[owned[-1]][2]) - int(units[owned[0]][1]) if owned else 0
        return _align_len(text[begin:stop]), duration

    begin = 0
    for i, char in enumerate(text):
        if i > begin and pause_ms > 0 and _align_len(text[begin:i]):
            gap = gap_before(i)
            if gap is not None and gap >= pause_ms:
                emit(begin, i)
                begin = i
        length, duration = cue_size(begin, i + 1)
        soft = char in ALIGN_SOFT_BREAK and (
            not spaced or length >= max_chars * 0.6 or duration >= max_duration_ms * 0.6
        )
        if char in ALIGN_SENTENCE_END or soft:
            emit(begin, i + 1)
            begin = i + 1
        elif length >= max_chars or duration >= max_duration_ms:
            # Too long: cut at the longest pause inside the cue (the later one on a tie), here if there is none.
            best, best_gap = i + 1, -1
            for j in range(begin + 1, min(i + 2, len(text))):
                gap = gap_before(j)
                if gap is not None and gap >= best_gap:
                    best, best_gap = j, gap
            if spaced and best_gap < 0 and not char.isspace():
                continue  # space-delimited text is only cut between words
            emit(begin, best)
            begin = best
    emit(begin, len(text))
    return segments


def transcribe_chunk(index: int, chunk: AudioChunk, args: argparse.Namespace) -> tuple[int, AudioChunk, dict[str, Any] | list[Any] | None, list[SubtitleSegment], dict[str, Any]]:
    started = time.perf_counter()
    try:
        response_json = call_stt_api(chunk.path, args)
        local_segments: list[SubtitleSegment] = []
        align_error = ""
        if getattr(args, "align_url", ""):
            try:
                payload = extract_payload(response_json)
                text = clean_text(payload.get("text") or "") if isinstance(payload, dict) else ""
                if text:
                    aligned = call_aligner([(chunk.path, text)], args.language, args.align_url)[0]
                    if not aligned.get("ok"):
                        raise RuntimeError(str(aligned.get("error") or "aligner returned ok=false"))
                    local_segments = segments_from_alignment(
                        text, aligned.get("items") or [], args.max_chars, pause_ms=getattr(args, "max_cue_gap_ms", 0)
                    )
            except Exception as exc:
                align_error = f"{type(exc).__name__}: {exc}"[:500]
        if not local_segments:
            local_segments = segments_from_response(response_json, args.max_chars)
        segments = offset_segments(local_segments, chunk.start_ms)
        elapsed_s = time.perf_counter() - started
        return (
            index,
            chunk,
            response_json,
            segments,
            {
                "index": index,
                "start_ms": chunk.start_ms,
                "end_ms": chunk.end_ms,
                "duration_ms": chunk.end_ms - chunk.start_ms,
                "elapsed_s": round(elapsed_s, 3),
                "segment_count": len(segments),
                "ok": True,
                "label": chunk.label,
                "parent_index": chunk.parent_index,
                "part": chunk.part,
                **({"align_error": align_error} if align_error else {}),
            },
        )
    except SystemExit as exc:
        elapsed_s = time.perf_counter() - started
        return (
            index,
            chunk,
            None,
            [],
            {
                "index": index,
                "start_ms": chunk.start_ms,
                "end_ms": chunk.end_ms,
                "duration_ms": chunk.end_ms - chunk.start_ms,
                "elapsed_s": round(elapsed_s, 3),
                "segment_count": 0,
                "ok": False,
                "label": chunk.label,
                "parent_index": chunk.parent_index,
                "part": chunk.part,
                "error": str(exc),
            },
        )
    except Exception as exc:
        elapsed_s = time.perf_counter() - started
        return (
            index,
            chunk,
            None,
            [],
            {
                "index": index,
                "start_ms": chunk.start_ms,
                "end_ms": chunk.end_ms,
                "duration_ms": chunk.end_ms - chunk.start_ms,
                "elapsed_s": round(elapsed_s, 3),
                "segment_count": 0,
                "ok": False,
                "label": chunk.label,
                "parent_index": chunk.parent_index,
                "part": chunk.part,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )


def transcribe_chunks(
    chunks: list[AudioChunk],
    args: argparse.Namespace,
) -> tuple[list[SubtitleSegment], list[dict[str, Any]], list[dict[str, Any]]]:
    if len(chunks) == 1 or args.parallel <= 1:
        all_segments: list[SubtitleSegment] = []
        dumps: list[dict[str, Any]] = []
        chunk_stats: list[dict[str, Any]] = []
        for index, chunk in enumerate(chunks, start=1):
            print(f"Calling STT API for chunk {index}/{len(chunks)}: {chunk.start_ms / 1000:.1f}s-{chunk.end_ms / 1000:.1f}s")
            _, _, response_json, segments, stats = transcribe_chunk(index, chunk, args)
            chunk_stats.append(stats)
            if not stats["ok"] and not args.continue_on_error:
                raise SystemExit(stats["error"])
            all_segments.extend(segments)
            dumps.append({"index": index, "start_ms": chunk.start_ms, "end_ms": chunk.end_ms, "response": response_json})
        return sorted(all_segments, key=lambda item: (item.start_ms, item.end_ms)), dumps, chunk_stats

    all_segments = []
    dumps_by_index: dict[int, dict[str, Any]] = {}
    stats_by_index: dict[int, dict[str, Any]] = {}
    workers = min(args.parallel, len(chunks))
    print(f"Calling STT API with {workers} parallel worker(s)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(transcribe_chunk, index, chunk, args): (index, chunk)
            for index, chunk in enumerate(chunks, start=1)
        }
        for future in concurrent.futures.as_completed(future_map):
            index, chunk = future_map[future]
            _, _, response_json, segments, stats = future.result()
            status = "ok" if stats["ok"] else "failed"
            print(f"Finished chunk {index}/{len(chunks)} ({status}): {chunk.start_ms / 1000:.1f}s-{chunk.end_ms / 1000:.1f}s")
            if not stats["ok"] and not args.continue_on_error:
                raise SystemExit(stats["error"])
            all_segments.extend(segments)
            dumps_by_index[index] = {
                "index": index,
                "start_ms": chunk.start_ms,
                "end_ms": chunk.end_ms,
                "response": response_json,
            }
            stats_by_index[index] = stats

    dumps = [dumps_by_index[index] for index in sorted(dumps_by_index)]
    chunk_stats = [stats_by_index[index] for index in sorted(stats_by_index)]
    return sorted(all_segments, key=lambda item: (item.start_ms, item.end_ms)), dumps, chunk_stats


def retry_failed_chunks(
    wav_path: Path,
    temp_dir: Path,
    failed_stats: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[SubtitleSegment], list[dict[str, Any]], list[dict[str, Any]]]:
    if not failed_stats or not args.retry_failed_chunks:
        return [], [], []

    all_segments: list[SubtitleSegment] = []
    all_dumps: list[dict[str, Any]] = []
    all_stats: list[dict[str, Any]] = []
    current_failed = failed_stats

    retry_levels = [args.retry_chunk_ms]
    if args.retry_final_chunk_ms and args.retry_final_chunk_ms != args.retry_chunk_ms:
        retry_levels.append(args.retry_final_chunk_ms)

    for level, retry_chunk_ms in enumerate(retry_levels, start=1):
        if not current_failed:
            break

        label = f"retry{level}"
        retry_dir = temp_dir / label
        retry_chunks = build_retry_chunks(wav_path, retry_dir, current_failed, retry_chunk_ms, args, label)
        if not retry_chunks:
            break

        print(
            f"Retry level {level}: {len(current_failed)} failed chunk(s) split into "
            f"{len(retry_chunks)} part(s) of up to {retry_chunk_ms}ms"
        )
        segments, dumps, stats = transcribe_chunks(retry_chunks, args)
        all_segments.extend(segments)
        all_dumps.extend(dumps)
        all_stats.extend(stats)
        current_failed = [stat for stat in stats if not stat.get("ok")]

    return sorted(all_segments, key=lambda item: (item.start_ms, item.end_ms)), all_dumps, all_stats


def build_report(
    args: argparse.Namespace,
    input_path: Path,
    output_path: Path,
    timings: dict[str, float],
    chunk_summary: dict[str, Any],
    chunk_stats: list[dict[str, Any]],
    retry_stats: list[dict[str, Any]],
    segments: list[SubtitleSegment],
    status: str,
    error: str | None = None,
) -> dict[str, Any]:
    initial_failed_chunks = [stat for stat in chunk_stats if not stat.get("ok")]
    retry_attempt_failed_chunks = [stat for stat in retry_stats if not stat.get("ok")]
    remaining_failed_chunks = remaining_failed_stats(chunk_stats, retry_stats)
    report = {
        "status": status,
        "input": str(input_path),
        "output_srt": str(output_path),
        "endpoint": args.endpoint,
        "proxy": args.proxy,
        "model": args.model,
        "language": args.language,
        "sample_rate": args.sample_rate,
        "itn": args.itn,
        "hotwords": parse_hotwords(args.hotwords),
        "settings": {
            "skip_silence": args.skip_silence,
            "silence_threshold": args.silence_threshold,
            "min_silence_s": args.min_silence_s,
            "speech_pad_ms": args.speech_pad_ms,
            "merge_gap_ms": args.merge_gap_ms,
            "min_speech_ms": args.min_speech_ms,
            "max_chunk_ms": args.max_chunk_ms,
            "parallel": args.parallel,
            "continue_on_error": args.continue_on_error,
            "retry_failed_chunks": args.retry_failed_chunks,
            "retry_chunk_ms": args.retry_chunk_ms,
            "retry_final_chunk_ms": args.retry_final_chunk_ms,
            "fail_on_partial": args.fail_on_partial,
        },
        "timings_s": {key: round(value, 3) for key, value in timings.items()},
        "audio": chunk_summary,
        "subtitle_segment_count": len(segments),
        "chunk_stats": chunk_stats,
        "retry_stats": retry_stats,
        "problem_summary": {
            "failed_chunk_count": len(remaining_failed_chunks),
            "initial_failed_chunk_count": len(initial_failed_chunks),
            "retry_attempt_failed_count": len(retry_attempt_failed_chunks),
            "retry_failed_chunk_count": len(remaining_failed_chunks),
            "empty_result_chunk_count": sum(1 for stat in chunk_stats if stat.get("ok") and stat.get("segment_count") == 0),
            "retry_empty_result_chunk_count": sum(
                1 for stat in retry_stats if stat.get("ok") and stat.get("segment_count") == 0
            ),
            "failed_chunks": remaining_failed_chunks,
            "initial_failed_chunks": initial_failed_chunks,
            "retry_attempt_failed_chunks": retry_attempt_failed_chunks,
        },
    }
    if error:
        report["error"] = error
    return report


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def retry_level(stat: dict[str, Any]) -> int:
    label = str(stat.get("label") or "")
    match = re.fullmatch(r"retry(\d+)", label)
    return int(match.group(1)) if match else 0


def remaining_failed_stats(
    initial_stats: list[dict[str, Any]],
    retry_stats: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not retry_stats:
        return [stat for stat in initial_stats if not stat.get("ok")]

    max_level = max(retry_level(stat) for stat in retry_stats)
    return [stat for stat in retry_stats if retry_level(stat) == max_level and not stat.get("ok")]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe Opus audio through a Tailscale-reachable STT API and write SRT.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Input Opus/Ogg/WebM/audio file")
    parser.add_argument("-o", "--output", type=Path, help="Output .srt path")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="STT API endpoint")
    parser.add_argument("--proxy", help="HTTP proxy for the STT request, for example http://127.0.0.1:1055")
    parser.add_argument("--model", help="Form model value, for example PanShi-ASR-2.0")
    parser.add_argument("--sample-rate", type=int, default=16000, help="WAV sample rate and form sample_rate")
    parser.add_argument("--language", default="zh-CN", help="Form language value, for example en, zh-CN, zh-TW, ja, ko, fr")
    parser.add_argument("--itn", action=argparse.BooleanOptionalAction, default=True, help="Form itn value")
    parser.add_argument("--hotwords", default='["开放时间","预约"]', help="JSON array or comma-separated hotwords")
    parser.add_argument("--connect-timeout", type=float, default=10, help="HTTP connect timeout in seconds")
    parser.add_argument("--read-timeout", type=float, default=600, help="HTTP read timeout in seconds")
    parser.add_argument("--parallel", type=int, default=4, help="Number of parallel STT requests")
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True, help="Continue when one STT chunk fails and record it in the report")
    parser.add_argument("--retry-failed-chunks", action=argparse.BooleanOptionalAction, default=True, help="Automatically retry failed chunks after splitting them smaller")
    parser.add_argument("--retry-chunk-ms", type=int, default=15000, help="First retry chunk size for failed chunks")
    parser.add_argument("--retry-final-chunk-ms", type=int, default=1000, help="Final retry chunk size for chunks that still fail")
    parser.add_argument("--fail-on-partial", action="store_true", help="Exit non-zero if any chunk still fails after all retries")
    parser.add_argument("--skip-silence", action=argparse.BooleanOptionalAction, default=True, help="Detect and skip silence before STT")
    parser.add_argument("--silence-threshold", default="-40dB", help="ffmpeg silencedetect noise threshold")
    parser.add_argument("--min-silence-s", type=float, default=0.8, help="Minimum silence duration to cut")
    parser.add_argument("--speech-pad-ms", type=int, default=250, help="Padding kept around speech chunks")
    parser.add_argument("--merge-gap-ms", type=int, default=2000, help="Merge speech intervals separated by short gaps")
    parser.add_argument("--min-speech-ms", type=int, default=350, help="Drop detected speech chunks shorter than this")
    parser.add_argument("--max-chunk-ms", type=int, default=30000, help="Maximum request audio duration per STT chunk")
    parser.add_argument("--segmenter", choices=["silence", "vad"], default="silence", help="Speech segmentation: ffmpeg silencedetect, or VAD through --vad-url (falls back to silencedetect on error)")
    parser.add_argument("--vad-url", default="", help="VAD endpoint, for example http://127.0.0.1:50001/v1/stt/vad")
    parser.add_argument("--vad-max-segment-ms", type=int, default=DEFAULT_VAD_MAX_SEGMENT_MS, help="Longest single VAD speech segment")
    parser.add_argument("--gap-fill-min-ms", type=int, default=0, help=f"With --segmenter vad, also recognize stretches between VAD segments at least this long and drop interjection-only or lone one-two-character cues from them; 0 = off (the job server uses {DEFAULT_GAP_FILL_MIN_MS})")
    parser.add_argument("--align-url", default="", help="Forced-aligner endpoint (aligner_server.py /v1/align); empty keeps the STT response timestamps")
    parser.add_argument("--line-width", type=int, default=38, help="Line wrap width in SRT")
    parser.add_argument("--max-chars", type=int, default=38, help="Maximum subtitle text chars per cue")
    parser.add_argument("--dump-json", type=Path, help="Save raw STT JSON response here")
    parser.add_argument("--report-json", type=Path, help="Save run report here; defaults to <output>.report.json")
    parser.add_argument("--keep-wav", type=Path, help="Also save the converted WAV here")
    parser.add_argument(
        "--tailscale-up-cmd",
        help="Optional sidecar command, for example: docker exec ts tailscale up --auth-key=$TAILSCALE_AUTH_KEY",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    total_started = time.perf_counter()
    args = parse_args(argv or sys.argv[1:])
    if args.align_url and (args.max_chunk_ms <= 0 or args.max_chunk_ms > ALIGN_MAX_CHUNK_MS):
        args.max_chunk_ms = ALIGN_MAX_CHUNK_MS
    input_path = args.input.expanduser().resolve()
    if not input_path.exists():
        raise SystemExit(f"Input not found: {input_path}")

    output_path = (args.output or input_path.with_suffix(".srt")).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = (args.report_json.expanduser().resolve() if args.report_json else output_path.with_suffix(output_path.suffix + ".report.json"))

    timings: dict[str, float] = {}
    chunk_summary: dict[str, Any] = {
        "audio_duration_ms": 0,
        "sent_audio_ms": 0,
        "skipped_silence_ms": 0,
        "chunk_count": 0,
        "chunks": [],
    }
    chunk_stats: list[dict[str, Any]] = []
    retry_stats: list[dict[str, Any]] = []
    segments: list[SubtitleSegment] = []

    try:
        started = time.perf_counter()
        ensure_tailscale(args)
        timings["tailscale_sidecar_up"] = time.perf_counter() - started

        with tempfile.TemporaryDirectory(prefix="opus-sidecar-stt-") as temp_dir:
            wav_path = Path(temp_dir) / "audio_16k_mono.wav"
            print(f"Decoding audio: {input_path}")
            started = time.perf_counter()
            convert_to_wav(input_path, wav_path, args.sample_rate)
            timings["decode_to_wav"] = time.perf_counter() - started

            if args.keep_wav:
                keep_wav_path = args.keep_wav.expanduser().resolve()
                keep_wav_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(wav_path, keep_wav_path)

            chunks_dir = Path(temp_dir) / "chunks"
            chunks_dir.mkdir()
            started = time.perf_counter()
            chunks, segmenter_info = build_audio_chunks_with_info(wav_path, chunks_dir, args)
            timings["silence_detect_and_chunk"] = time.perf_counter() - started
            chunk_summary = {**summarize_chunks(get_audio_duration_ms(wav_path), chunks), **segmenter_info}

            print(f"STT endpoint: {args.endpoint}")
            started = time.perf_counter()
            segments, response_dumps, chunk_stats = transcribe_chunks(chunks, args)
            timings["stt_requests"] = time.perf_counter() - started

            failed_stats = [stat for stat in chunk_stats if not stat.get("ok")]
            if failed_stats and args.retry_failed_chunks:
                started = time.perf_counter()
                retry_segments, retry_dumps, retry_stats = retry_failed_chunks(wav_path, Path(temp_dir), failed_stats, args)
                timings["retry_stt_requests"] = time.perf_counter() - started
                segments = sorted(segments + retry_segments, key=lambda item: (item.start_ms, item.end_ms))
                response_dumps.extend(retry_dumps)
            gap_spans = [(chunk.start_ms, chunk.end_ms) for chunk in chunks if chunk.label == "gap"]
            if gap_spans:
                segments, chunk_summary["gap_fill_dropped_cue_count"] = drop_gap_fill_noise(segments, gap_spans)

        if args.dump_json:
            dump_path = args.dump_json.expanduser().resolve()
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            dump_path.write_text(json.dumps(response_dumps, ensure_ascii=False, indent=2), encoding="utf-8")

        if not segments:
            raise SystemExit("No timestamped speech found in STT response. Use --dump-json to inspect the API result.")

        started = time.perf_counter()
        write_srt(output_path, segments, args.line_width)
        timings["write_srt"] = time.perf_counter() - started
        timings["total"] = time.perf_counter() - total_started
        remaining_failed = remaining_failed_stats(chunk_stats, retry_stats)
        status = "ok" if not remaining_failed else "partial"
        report = build_report(args, input_path, output_path, timings, chunk_summary, chunk_stats, retry_stats, segments, status)
        write_report(report_path, report)
        print(f"Done: wrote {len(segments)} subtitle cues to {output_path}")
        print(f"Report: {report_path}")
        if status != "ok" and args.fail_on_partial:
            print(f"Unrecovered failed chunks remain: {len(remaining_failed)}", file=sys.stderr)
            return 2
        return 0
    except SystemExit as exc:
        timings["total"] = time.perf_counter() - total_started
        error = str(exc)
        report = build_report(args, input_path, output_path, timings, chunk_summary, chunk_stats, retry_stats, segments, "failed", error)
        write_report(report_path, report)
        print(f"Report: {report_path}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
