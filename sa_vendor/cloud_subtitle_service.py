#!/usr/bin/env python3
from __future__ import annotations

import bisect
import concurrent.futures
import difflib
import hmac
import hashlib
import html
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import unicodedata
import uuid
import wave
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urljoin, urlparse, urlunparse

import requests
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import model_stats


JOB_ROOT = Path(os.environ.get("SUBTITLE_JOB_ROOT", "/tmp/subtitle-pipeline-jobs"))
DEBUG_STATIC_DIR = Path(os.environ["SUBTITLE_DEBUG_STATIC_DIR"]) if os.environ.get("SUBTITLE_DEBUG_STATIC_DIR") else None
STT_BASE_URL = os.environ.get("STT_BASE_URL", "http://127.0.0.1:50004").rstrip("/")
# Model names in responses and reports.
ASR_MODEL_NAME = "PanShi-ASR-2.0"
VAD_MODEL_NAME = "PanShi-VAD-1.0"
# Same default as entrypoint.sh / stt_job_server: the in-container speech-detection process.
VAD_URL = os.environ.get("ASR_VAD_URL", "http://127.0.0.1:50002/v1/stt/vad").rstrip("/")
DEFAULT_VAD_MAX_SEGMENT_MS = 15000
MT_MODEL_NAME = "PanShi-MT-1.0"
MT_BASE_URL = os.environ.get("MT_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
# The translation model's tag on the model server (entrypoint.sh creates it from the model package).
TRANSLATION_MODEL = os.environ.get("TRANSLATION_MODEL", "panshi-mt-1.0")
MAX_WORKERS = int(os.environ.get("SUBTITLE_MAX_WORKERS", "1"))
MAX_DOWNLOAD_BYTES = int(os.environ.get("SUBTITLE_MAX_DOWNLOAD_BYTES", str(2 * 1024 * 1024 * 1024)))
PUBLIC_BASE_URL = os.environ.get("SUBTITLE_PUBLIC_BASE_URL", "").rstrip("/")
API_TOKEN = os.environ.get("SUBTITLE_API_TOKEN", "")
# 发版号：每次往 dev 提交时改这一行。nanzhi Kaniko 不传 BUILD_COMMIT，healthz 和 cues.json 用它。
# 调用方查 GET /open/v1/subtitle/tasks/{id} 的 data.build_commit（任务成功后才有）。
RELEASE = "20261209-eigengap-diag"
BUILD_COMMIT = os.environ.get("BUILD_COMMIT") or RELEASE

TERMINAL_STATUSES = {"completed", "partial", "failed"}
TARGET_NAMES = {
    "en": "English",
    "zh-CN": "Simplified Chinese",
    "zh-TW": "Traditional Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "th": "Thai",
    "vi": "Vietnamese",
    "hi": "Hindi",
}
VIDEO_SUFFIXES = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
}
# HLS (.m3u8) links: ffmpeg fetches the segments and copies them into one MP4, see download_hls.
HLS_CONTENT_TYPES = {"application/vnd.apple.mpegurl", "application/x-mpegurl", "audio/mpegurl", "audio/x-mpegurl"}
MAX_PLAYLIST_BYTES = 16 * 1024 * 1024
# The whole stream, segments included; each read in it has the request's own timeout.
HLS_DOWNLOAD_TIMEOUT_S = 3600
PROXY_ENV = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
# Where a video job looks for its source subtitles (subtitle_source): auto tries a subtitle track, then subtitles
# burned into the picture; subtitle_track and ocr try only that one; asr never looks. Whatever is not found there is
# recognized from the audio track. The last two need a video_url, and none but auto goes with source_cues.
SUBTITLE_SOURCES = ("auto", "subtitle_track", "ocr", "asr")
LANGUAGE_MISMATCH_MODES = ("flag", "redo", "fail")
LANGUAGE_LABELS = {"ja": "日语", "zh": "中文", "en": "英语", "ko": "韩语", "th": "泰语", "vi": "越南语"}
# Text subtitle codecs ffmpeg converts to SRT. Image tracks (PGS, VobSub) are not read; subtitles burned into the
# picture are read by OCR.
TEXT_SUBTITLE_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
# Container language tags (mostly ISO 639-2) that count as each source language.
SUBTITLE_LANGUAGE_TAGS = {
    "zh": {"zh", "zho", "chi", "cmn", "chs", "cht", "zh-cn", "zh-hans", "zh-tw", "zh-hant"},
    "ja": {"ja", "jpn"},
    "en": {"en", "eng"},
    "ko": {"ko", "kor"},
    "fr": {"fr", "fra", "fre"},
    "th": {"th", "tha"},
    "vi": {"vi", "vie"},
}
UNTAGGED_LANGUAGES = {"", "und"}
# Container tags that also say which Chinese script a track is in; other tags give the language only.
TRACK_SCRIPT_TAGS = {
    "chs": "zh-Hans", "zh-cn": "zh-Hans", "zh-sg": "zh-Hans", "zh-hans": "zh-Hans",
    "cht": "zh-Hant", "zh-tw": "zh-Hant", "zh-hk": "zh-Hant", "zh-mo": "zh-Hant", "zh-hant": "zh-Hant",
}
SUBTITLE_MARKUP = re.compile(r"<[^>]*>|\{\\[^}]*\}")
# Scripts a track in these languages must mostly be written in, to catch a mislabelled translation track.
LANGUAGE_SCRIPTS = {
    "zh": re.compile(r"[\u3400-\u9fff]"),
    "ja": re.compile(r"[\u3040-\u30ff\u3400-\u9fff]"),
    "ko": re.compile(r"[\uac00-\ud7af]"),
    "th": re.compile(r"[\u0E00-\u0E7F]"),
    # 越南语：匹配越南特有字母+越南声调拉丁字符
    "vi": re.compile(r"[\u0102\u0103\u0110\u0111\u01A0\u01A1\u01AF\u01B0\u00C0-\u00D1\u00D3-\u00DD\u00E0-\u00F1\u00F3-\u00FD]"),
}

# Burned-in subtitles are read by ocr_subtitles.py (PanShi-OCR-1.0), run as a subprocess in its own virtualenv.
OCR_MODEL_NAME = "PanShi-OCR-1.0"
OCR_PYTHON = os.environ.get("SUBTITLE_OCR_PYTHON", "/opt/ocr-venv/bin/python")
OCR_SCRIPT = Path(__file__).with_name("ocr_subtitles.py")
OCR_LANGUAGES = {"zh"}
OCR_PROBE_BAND = (0.5, 1.0)  # subtitle candidates sit in the lower half of the picture, landscape and portrait alike
OCR_PROBE_READ_BAND = (0.0, 1.0)  # the probe reads the whole frame so corner logos and top titles can be watermarks
OCR_PROBE_EVERY_S = 10
OCR_PROBE_MIN_FRAMES = 12
OCR_PROBE_MAX_FRAMES = 60
OCR_MIN_SUBTITLE_SHARE = 0.15  # of probe frames showing a subtitle line, for the video to count as hard-subbed
OCR_WATERMARK_SHARE = 0.4  # text on this share of probe frames is a logo or watermark, not a subtitle
OCR_MAX_TILT_DEG = 5  # a subtitle line is horizontal; a diagonal platform watermark is tens of degrees
OCR_MAX_LINE_HEIGHT_SHARE = 0.1  # a subtitle line is a small band; a tall box is a title card or a tilted watermark
OCR_MIN_ROW_SHARE = 0.6  # of candidate lines whose centres sit in the densest 3-line-height window
# URLs and hostnames are platform marks, never dialogue. A line that carries one is not a subtitle line.
OCR_NON_DIALOGUE = re.compile(
    r"https?://|www\.|[A-Za-z0-9][A-Za-z0-9-]*\.(?:com|cn|cc|vip|top|app|net|tv|xyz|org|io|info)\b", re.I)
# Text read on this many frames, mostly over a line height away from where it is on average, moves about the picture:
# a floating logo, which can sit on the subtitle row now and then. A subtitle stays where it is each time it is shown.
OCR_MOVING_MIN_READS = 3
OCR_FPS = 4  # interjection subtitles (嗯, 啊, 哼) can be on screen for only 0.3 s
OCR_MIN_SCORE = 0.75
OCR_MAX_CUE_MS = 20000  # text on screen longer than this is a caption or title, not a subtitle
# The probe also reports the subtitles a video shows in any language (cues.json video_subtitles), whichever language
# the job is in, and reads each line with the Korean and Thai recognizers too (OCR_PROBE_RECOGNIZERS; the main one
# has no Hangul or Thai). A line with kana is Japanese, one with Han characters otherwise Chinese, Hangul Korean, Thai
# Thai. A Latin line is Vietnamese when it carries Vietnamese letters or, with its marks taken off (the recognizer
# drops most of them), enough Vietnamese words; the other Latin lines are English when enough of their words are
# common English words, and unknown otherwise. A language is listed when it is on OCR_LANGUAGE_MIN_SHARE of the
# lines, so bilingual subtitles list two.
OCR_PROBE_RECOGNIZERS = ("korean", "th")
ANY_LETTER = re.compile(r"[^\W\d_]")
KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")  # not the long-vowel mark, which looks like 一
HAN = re.compile(r"[\u3400-\u9fff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
THAI = re.compile(r"[\u0e00-\u0e7f]")
LATIN = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]")
VIETNAMESE = re.compile(r"[\u0102\u0103\u0110\u0111\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9]")
ENGLISH_WORDS = frozenset(
    "a about all am and are as at be but can come do don't for get go have he her here him his how i i'm if in is it "
    "it's just know let's like me my no not now of oh ok okay on one so that that's the there they this to up us want "
    "was we well what where who why will with yeah yes you you're your".split()
)
# Common Vietnamese syllables without their marks, leaving out those that are also words in English or another
# language written in Latin letters (an, em, la, toi, ...).
VIETNAMESE_WORDS = frozenset(
    "anh biet chua chung cua cung dang dau duoc dung gi giup hieu hom khi khong lai lam luon minh muon nao nay nghe "
    "ngay nguoi nha nhanh nhau nhe nhieu nhu nhung nua ong phai roi thay thi thich thuong trong vay viec voi xin "
    "yeu".split()
)
ENGLISH_MIN_SHARE = 0.2  # of the words in the Latin lines that are not Vietnamese
VIETNAMESE_MIN_SHARE = 0.2  # of a Latin line's words
OCR_LANGUAGE_MIN_SHARE = 0.2
# Chinese subtitles are in the script --script did not ask for when it rewrote this share of their lines (counting
# lines of at least 4 Han characters: a short line is often the same in both scripts).
OCR_REWRITTEN_SHARE = 0.3

# Subtitle cues from a track or OCR are timed to their speech by the forced aligner (aligner_server.py). Empty when
# FORCED_ALIGNER_ENABLED=0, which also keeps entrypoint.sh from starting it.
ALIGNER_URL = os.environ.get("FORCED_ALIGNER_URL", "") if os.environ.get("FORCED_ALIGNER_ENABLED", "1") == "1" else ""
ALIGN_MODEL_NAME = "PanShi-Align-1.0"
ALIGN_GROUP_GAP_MS = 1000  # cues closer than this are aligned together, as one piece of audio
ALIGN_MAX_GROUP_MS = 60000
ALIGN_PAD_MS = 600  # audio kept around a group, and how far a cue's speech may sit outside its screen time
ALIGN_BATCH = 16
ALIGN_MIN_MS_PER_UNIT = 40  # an aligned cue faster than this per character is a failed alignment
# Where the aligner cannot tell when speech starts (or ends) in the audio it was given, it stretches the first (last)
# unit to the edge of that audio. A unit that touches the edge and outlasts twice the typical unit (at least
# ALIGN_EDGE_MIN_MS) is cut back to that length, measured from its inner end.
ALIGN_EDGE_MS = 40
ALIGN_EDGE_MIN_MS = 250

# Speech no subtitle covers (a narrator over a title sequence, a line the editor left out) is filled in from
# recognition. A recognized cue is left out when it lies mostly inside subtitle time, repeats nearby subtitle text,
# has no character of the source language, or is interjections only.
FILL_MAX_COVERED = 0.5
FILL_NEAR_MS = 2000
FILL_MAX_SIMILAR = 0.5
FILL_SENTENCE_GAP_MS = 1000  # recognized clauses closer than this, the first not ending a sentence, are one sentence
SENTENCE_END_CHARS = set("。！？!?；;…")
FILL_MIN_MS = 200  # what is left of a cue after trimming it to the gap between subtitles
FILL_ALONE_CHARS = 2  # a recognized sentence this short is only added with a subtitle or a longer added sentence
FILL_ALONE_MS = 2000  # within this of it
INTERJECTIONS = frozenset("啊阿哈呵哼嗯唔哦噢喔呃额哎唉呀嘿哇咦诶欸")

# 区分说话人（speaker_diarize.py）：像 OCR 一样在独立 venv 里按任务起子进程，CPU 推理，不常驻、不占 GPU。
SPEAKER_PYTHON = os.environ.get("SUBTITLE_SPEAKER_PYTHON", "/opt/speaker-venv/bin/python")
SPEAKER_SCRIPT = Path(__file__).with_name("speaker_diarize.py")
SPEAKER_MODEL = os.environ.get("SPEAKER_MODEL_PATH", "/models/PanShi-Speaker-1.0/model.onnx")
# 找两人同时说话的分段模型；不在就不找（每条字幕只有一个说话人），不影响区分说话人本身。
SPEAKER_OVERLAP_MODEL = os.environ.get("SPEAKER_OVERLAP_MODEL_PATH", "/models/PanShi-Speaker-1.0/overlap.onnx")
SPEAKER_MODEL_NAME = "PanShi-Speaker-1.0"
SPEAKER_TIMEOUT_S = int(os.environ.get("SUBTITLE_SPEAKER_TIMEOUT_S", "1800"))
SPEAKER_NUM_THREADS = int(os.environ.get("SUBTITLE_SPEAKER_NUM_THREADS", "4"))

# 字幕压制（/v1/subtitle/renders）：ASS 字幕 + ffmpeg(libass) 重新编码出片。
RENDER_ROOT = JOB_ROOT / "renders"
RENDER_MAX_WORKERS = int(os.environ.get("RENDER_MAX_WORKERS", "1"))
RENDER_RETENTION_HOURS = float(os.environ.get("RENDER_RETENTION_HOURS", "48"))
RENDER_MAX_CUES = 3000
RENDER_MODES = {"none", "crop_pad", "crop_scale", "band"}
# 裁掉原字幕的两种：从原字幕行一直裁到较近的画面上/下边，crop_pad 补黑边、crop_scale 再按比例放大回原尺寸。
RENDER_CROP_MODES = {"crop_pad", "crop_scale"}
# 裁掉的一段最多占画面这么多，再多就不裁（原字幕离画面上下边太远，多半在画面中间或认错了）。
RENDER_CROP_MAX = 0.4
# 字体家族名（libass 按名字找，fonts-noto-cjk 提供）。
RENDER_FONTS = {"sans": "Noto Sans CJK SC", "serif": "Noto Serif CJK SC"}
# 字号相对中号的倍率；中号约为画面高的 RENDER_BASE_FONT_FRACTION。
RENDER_FONT_SIZES = {"small": 0.8, "medium": 1.0, "large": 1.2}
RENDER_BASE_FONT_FRACTION = 0.046
# 双语时原文（上面一行）相对正文的字号倍率（小一号）。
RENDER_TOP_FONT_RATIO = 0.8
# 盖字幕的深色底带不透明度（band 模式，盖在模糊过的那一条上）。0.55 时测试环境实片里原来的
# 中文字幕会透出来、和新字幕叠在一起；只盖 0.9 不模糊，亮字仍能隐约认出。
RENDER_BAND_OPACITY = 0.85
# 自动认出的盖字幕区域按原字幕文字本身的上下沿，上下各留这么多个行高。以前用 OCR 读的整条带子，
# 比文字宽出两三行，测试环境实片盖掉了画面下方 31%。
RENDER_COVER_PAD_LINES = 0.4
# 自动认出的区域最高占画面这么多，再高多半是认错了。
RENDER_COVER_MAX = 0.25
# libass 排 Noto CJK 的行高约为字号的 1.45 倍（字体的上伸 + 下伸），算新字幕要多高时用。
RENDER_LINE_HEIGHT = 1.45
# 字幕自己断行（ASS 里 WrapStyle 2，libass 不自动换行）：一行最宽到画面宽减去左右各 RENDER_SIDE_MARGIN（至少 20px），
# 超了就在词间（中日文在字间）断开，各行尽量一样长。10-31 实片里同一说话人并成的一句配音 111 个字母，原先不断行伸出了画面。
RENDER_SIDE_MARGIN = 0.04
# 估字宽用：Noto Sans / Serif CJK 里 ASCII 各字的字宽（千分之一 em，两种字体取宽的，10-31 用 Pillow 量的）。libass 的字号
# 对应字体的上伸 + 下伸（约 1.44 em），1 em ≈ 字号 / RENDER_FONT_EM_RATIO。中日韩全角字和省略号、破折号这类在 CJK 字体里
# 排成全角的符号按 1 em，其他不在表里的按 0.6 em。
RENDER_FONT_EM_RATIO = 1.437
RENDER_ASCII_EM = dict(zip(map(chr, range(32, 127)), (
    256, 323, 474, 574, 555, 923, 779, 278, 364, 364, 478, 580, 327, 347, 327, 392, 557, 555, 558, 557, 555, 558, 558,
    555, 558, 562, 327, 327, 580, 580, 580, 474, 946, 718, 670, 691, 770, 652, 629, 741, 853, 405, 535, 731, 625, 975,
    796, 767, 641, 767, 715, 596, 659, 797, 714, 1053, 700, 687, 605, 344, 392, 344, 580, 563, 606, 563, 638, 538, 629,
    554, 388, 566, 663, 332, 311, 607, 334, 974, 661, 606, 638, 620, 462, 473, 377, 653, 548, 838, 564, 552, 498, 374,
    316, 374, 580)))

# Translation jobs (/v1/subtitle/translations): cues someone else cut, translated as given. Only the gateway calls it.
TRANSLATION_JOB_ROOT = JOB_ROOT / "translations"
TRANSLATION_MAX_WORKERS = int(os.environ.get("TRANSLATION_MAX_WORKERS", "1"))
# Concurrent model calls inside one translation (languages × blocks). Jobs still queue on TRANSLATION_MAX_WORKERS.
TRANSLATION_PARALLEL_CALLS = max(1, int(os.environ.get("TRANSLATION_PARALLEL_CALLS", "8")))
TRANSLATION_MAX_ITEMS = 6000  # cues and context lines together; the gateway caps cues at 3000
# Codes the API takes for the codes the prompts were written with.
LANGUAGE_ALIASES = {"zh": "zh-CN"}
GLOSSARY_TYPES = ("person", "place", "sect", "phrase")
HAN_CHARS = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
TRANSLATION_CALL_TRIES = 2  # a model call that errors (timeout, connection) is made once more before the job fails
# Translations to dub (fit_duration): a line gets the time from its start to the next line's start, less the gap the
# dubbing service leaves between two lines, and as many characters as are spoken in that time at normal speed. A
# translation longer than that is shortened by a chat model (OpenAI-compatible /v1/chat/completions): the translation
# model does not keep to a length it is told (10-30, the sample's English lines too long for their time: told the
# limit and asked again, 10-20% shorter, hardly any fitting).
DUB_GAP_MS = 80
# Lines one speaker says one after another, each starting less than DUB_MERGE_GAP_MS after the one before ends, are
# dubbed as one line, within DUB_MERGE_MAX_MS from the first start to the last end: a voice cloned from a reference
# clip takes about a second for any line however short (10-31, a 12.7 s clip: "No." took 1.07 s), so the four 0.4 s
# lines of 「打不得，骂不得，惹不得，说不得」 could not be dubbed one by one however short their translations; merged, they
# have 2.9 s. The lines must carry the speaker: lines of two people are never merged. Only a sentence cut into lines
# is merged, not a line after one ending a sentence (DUB_SENTENCE_END): telling speakers apart is least sure on short
# lines, and in that clip 「从不体贴。」 and the other speaker's 「哪四德呀？」 had the same speaker id.
DUB_MERGE_GAP_MS = 700
DUB_MERGE_MAX_MS = 10_000
DUB_SENTENCE_END = "。！？!?."
# 问句单独成句。问号已经算句末；「吗 / 呢 / 嘛」常常不带问号，仍是问句。
# 问句并进前一条没说完的半句后，整组改短会被收成一句陈述，后面的问句重翻又不敢动这一组。
DUB_QUESTION_PARTICLE = "吗呢嘛"
# Milliseconds a character (see count_chars) takes to be spoken by the dubbing voice at normal speed, by language.
# Estimates, to be measured on dubbed episodes: about 14 characters a second in English, spaces included (10-31, a
# 7-minute sample dubbed with a registered voice: 64-67 ms in English). A caller who knows the voice gives its own
# (speech_rates): a voice cloned from a reference clip speaks at the reference's pace, and takes about a second more
# for any line (11-02, a 3-minute clip: the two cloned voices about 1 s + 70 ms a character, 93-98 ms on average;
# a monk's 87-character line given 6.5 s at 70 ms took 9.6 s).
SPEECH_MS_PER_CHAR = {"en": 70, "fr": 65, "zh": 220, "ja": 150, "ko": 140, "th": 70, "vi": 50, "hi": 70}
SPEECH_MAX_MS_PER_CHAR = 2000
SPEECH_MAX_FIXED_MS = 10_000
REWRITE_BASE_URL = os.environ.get("REWRITE_BASE_URL", "").rstrip("/")  # empty: fit_duration is refused
REWRITE_API_KEY = os.environ.get("REWRITE_API_KEY", "")
REWRITE_TIMEOUT_S = 60
REWRITE_TRIES = 2  # a rewrite still too long, or cut down to a telegram, is sent back once and told its length
# A duration budget under this cannot hold a spoken sentence (a ~840 ms English line is about 12 characters at 70 ms/char).
# Asking the model to land lower drops the ending or flips the meaning (除了, 落了, 提出来), or yields telegram fragments
# that fail the ~70% floor. 12 is a compromise for short-drama windows: more rewrites than the old 20, without going
# into single digits. Prefer dub_lines merge + speech_rates so the effective budget clears this floor; still over →
# over_limit, never sliced to the character count.
CLIP_MIN_BUDGET = 12
STT_POLL_TRIES = 3  # status checks of a recognition job that fail in a row before the subtitle job fails

JOB_ROOT.mkdir(parents=True, exist_ok=True)
TRANSLATION_JOB_ROOT.mkdir(parents=True, exist_ok=True)
RENDER_ROOT.mkdir(parents=True, exist_ok=True)
if DEBUG_STATIC_DIR:
    DEBUG_STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Cloud Subtitle Pipeline", version="1.0.0")
executor = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS)
# Translation jobs have their own pool, so they do not wait behind recognition jobs (they share the model server).
translation_executor = concurrent.futures.ThreadPoolExecutor(max_workers=TRANSLATION_MAX_WORKERS)
# Blocks (and rechecks) of one translation share this pool. Languages wait on it from their own threads
# so a language sitting on a pool worker cannot deadlock the blocks it submitted.
translation_call_executor = concurrent.futures.ThreadPoolExecutor(max_workers=TRANSLATION_PARALLEL_CALLS)
# Subtitle burn-in (render) jobs run ffmpeg on the CPU, so they have their own pool too.
render_executor = concurrent.futures.ThreadPoolExecutor(max_workers=RENDER_MAX_WORKERS)
status_lock = threading.Lock()


# A worker of translation_call_executor sets this for the task it is running. run_parallel reads it
# so a split inside that task does not wait on the same pool.
_call_pool = threading.local()


def _in_call_pool() -> bool:
    return bool(getattr(_call_pool, "inside", False))


def _enter_call_pool(fn: Any) -> Any:
    """Mark this thread as holding a translation_call_executor slot until fn returns."""

    def run() -> Any:
        previous = getattr(_call_pool, "inside", False)
        _call_pool.inside = True
        try:
            return fn()
        finally:
            _call_pool.inside = previous

    return run


def _run_each(fns: list[Any]) -> list[Any]:
    """Run every callable on this thread. The first failure is raised after the rest have finished."""
    results: list[Any] = [None] * len(fns)
    error: Optional[Exception] = None
    for index, fn in enumerate(fns):
        try:
            results[index] = fn()
        except Exception as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error
    return results


def run_parallel(fns: list[Any]) -> list[Any]:
    """Run callables on translation_call_executor. Results stay in the same order as fns.
    One callable runs here (no extra hop). A call from a worker that already holds a slot also runs
    here: waiting on this same pool for more slots stalls every later translation once the pool is full.
    Every callable is waited out before a failure is raised."""
    if not fns:
        return []
    if len(fns) == 1:
        return [fns[0]()]
    if _in_call_pool():
        return _run_each(fns)
    futures = [translation_call_executor.submit(model_stats.carry(_enter_call_pool(fn))) for fn in fns]
    results: list[Any] = [None] * len(futures)
    error: Optional[Exception] = None
    for index, future in enumerate(futures):
        try:
            results[index] = future.result()
        except Exception as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error
    return results


def run_in_threads(fns: list[Any]) -> list[Any]:
    """Run callables in their own threads (they may wait on run_parallel). Same wait-then-raise as run_parallel."""
    if not fns:
        return []
    if len(fns) == 1:
        return [fns[0]()]
    results: list[Any] = [None] * len(fns)
    error: list[Exception] = []
    error_lock = threading.Lock()

    def run(index: int, fn: Any) -> None:
        try:
            results[index] = fn()
        except Exception as exc:
            with error_lock:
                if not error:
                    error.append(exc)

    threads = [
        threading.Thread(target=run, args=(index, model_stats.carry(fn)))
        for index, fn in enumerate(fns)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if error:
        raise error[0]
    return results


class SourceCue(BaseModel):
    start_ms: int
    end_ms: int
    text: str


class SpeakerOptions(BaseModel):
    # 区分说话人；不传（enabled=false）时整条字幕任务逐字节不变。
    enabled: bool = False
    # 指定人数（1–20），null 时自动判断。enabled 为 false 时其余字段忽略。
    num_speakers: Optional[int] = None
    # 结果里每个说话人是否带平均声纹（L2 归一化，5 位小数）。
    return_embeddings: bool = False
    # 是否在 speakers_review 里带聚类诊断（点数、谱聚类 eigengap、各阶段 k）；默认不带，排查人数判定时开。
    diagnostics: bool = False
    # 按每条字幕算声纹（粒度更细），短句只往相邻空隙里限幅扩窗；默认开（多角色短剧更准）。显式 false 才按话轮。
    per_cue: bool = True
    # 把条数很少/平均很短的碎簇并回最近的可靠簇；呻吟多、台词碎的片子过分割时开，落到保守人数。
    merge_short: bool = False


class SubtitleJobRequest(BaseModel):
    # Given by the caller, so that submitting again after a lost response lands on the same job.
    job_id: Optional[str] = None
    # Exactly one of the two. A video can carry its own subtitles, which beat recognition for text and cue breaks.
    audio_url: Optional[str] = Field(None, description="HTTP(S) audio URL, for example an AWS S3/R2 presigned URL. "
                                     "Both URLs may be an HLS playlist (.m3u8) of a finished, not live, stream.")
    video_url: Optional[str] = Field(
        None,
        description="HTTP(S) video URL. The video's own source-language subtitles (a text subtitle track, else "
        "subtitles burned into the picture) become the source subtitles, timed to the speech; without them, the "
        "audio track is recognized. subtitle_source narrows where to look.",
    )
    subtitle_source: str = Field(
        "auto",
        description="Where a video's own subtitles are looked for: auto (a subtitle track, else burned-in), "
        "subtitle_track, ocr (burned-in only), or asr (none: recognize the audio track). Without them, the audio track "
        "is recognized.",
    )
    source_cues: list[SourceCue] = Field(
        default_factory=list,
        description="Source subtitles the caller already has (their SRT, parsed by the gateway). They beat the video's "
        "own subtitles and recognition: their text and cue breaks are kept, timed to the speech in the audio or video, "
        "which is still needed for that and for the speech they miss.",
    )
    source_language: str = "ja"
    target_languages: list[str] = Field(default_factory=lambda: ["zh-CN"])
    download_headers: dict[str, str] = Field(default_factory=dict)
    # 区分说话人；默认关，关时逐字节不变。
    speakers: SpeakerOptions = Field(default_factory=SpeakerOptions)

    stt_model: str = "auto"
    sample_rate: int = 16000
    itn: bool = True
    hotwords: list[str] = Field(default_factory=list)
    # After recognition, replace a same/near-pinyin fragment with the hotword. The caller can turn it off.
    hotword_correction: bool = True

    asr_workers: int = 1
    batch_size: int = 8
    batch_size_s: int = 300
    max_chunk_ms: int = 90000
    merge_subtitles: bool = True
    hardware_sample_interval_s: float = 5.0
    # stt_model, vad and align are accepted but not used: every job recognizes with PanShi-ASR-2.0 on the speech
    # PanShi-VAD-1.0 finds, timed by PanShi-Align-1.0 where it is deployed (see recognition_request).
    vad: bool = False
    vad_max_segment_ms: int = 15000
    # Stretches between VAD segments at least this long are recognized too (lines the VAD misses under loud music);
    # 0 turns it off. See opus_sidecar_stt_to_srt.DEFAULT_GAP_FILL_MIN_MS.
    gap_fill_min_ms: int = 1500
    align: bool = False
    # Segmentation, passed to the STT job server as given; the defaults are its own. With vad the four silence
    # settings only matter if VAD fails and silence detection takes over; skip_silence=false sends the audio whole.
    skip_silence: bool = True
    silence_threshold: str = "-40dB"
    min_silence_s: float = 0.8
    speech_pad_ms: int = 250
    min_speech_ms: int = 350
    merge_gap_ms: int = 3000
    max_cue_duration_ms: int = 7000
    max_cue_gap_ms: int = 400
    max_chars: int = 38
    # Join cues whose continues_next score is high enough (ASR cuts only). Off by default.
    merge_sentences: bool = False
    # When recognized text does not match source_language: flag (default), redo in the detected language, or fail.
    language_mismatch: str = "flag"

    translate_max_cues: int = 20
    translate_max_chars: int = 1400
    translation_retries: int = 1
    min_split_cues: int = 4
    num_gpu: int = 999
    num_ctx: int = 4096
    num_predict: int = 2048
    keep_alive: str = "30m"

    # How long to wait before asking the STT job again. The first check is immediate; this is only the
    # gap after a reply that is not finished yet. 0.5s instead of 5s: a finished recognition was otherwise
    # held up to 5s before translation could start.
    poll_interval_s: float = 0.5
    job_timeout_s: int = 7200
    request_timeout_s: int = 300
    translation_timeout_s: int = 600


class TranslationItem(BaseModel):
    id: str
    text: str
    # Context lines go to the model with their neighbours, to translate those better, and are not translated back.
    context: bool = False
    # Who says the line, under the ids of reference.relations: the model is told the relations of a chunk's speakers.
    speaker: str = ""
    # The most characters (see count_chars) the translation may have, under the codes of target_languages; a language
    # left out has no limit. A longer translation is kept as it is and flagged over_limit.
    max_chars: dict[str, int] = Field(default_factory=dict)
    # When the line is spoken, context lines too; needed for fit_duration only.
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None


class GlossaryTerm(BaseModel):
    source: str
    # Other forms of the term in the source text (a nickname, a short form), translated the same way.
    aliases: list[str] = Field(default_factory=list)
    # The translation for each target language, under the codes of target_languages; a language left out is free.
    targets: dict[str, str] = Field(default_factory=dict)
    # What the term is: one of GLOSSARY_TYPES, or empty.
    type: str = ""
    # A line whose translation leaves the term out is translated once more. Left out, it follows type: off for a
    # phrase (forms of address, set phrases: their translation depends on context, so they are only flagged), on
    # for the rest.
    retranslate: Optional[bool] = None

    def retranslates(self) -> bool:
        return self.retranslate if self.retranslate is not None else self.type != "phrase"


class Relation(BaseModel):
    speaker_id: str
    listener_id: str = ""
    # How the speaker addresses the listener (师父) and in what tone or politeness (敬语). Not named register:
    # that is an attribute of every model class.
    address: str = ""
    register_: str = Field("", alias="register")


class Reference(BaseModel):
    relations: list[Relation] = Field(default_factory=list)
    # One sentence on the scene.
    scene: str = ""


class SpeechRate(BaseModel):
    # Milliseconds a character (count_chars) of the target language takes to be spoken in this voice; left out, the
    # language's SPEECH_MS_PER_CHAR.
    ms_per_char: Optional[int] = None
    # Milliseconds the voice takes for any line on top of that.
    fixed_ms: int = 0


class TranslationJobRequest(BaseModel):
    # Given by the caller, so that submitting again after a lost response lands on the same job.
    job_id: Optional[str] = None
    source_language: str
    target_languages: list[str]
    # In playback order: neighbouring lines go to the model together.
    items: list[TranslationItem]
    # Terms to translate as given: the model is told the ones a chunk uses, and each line is checked for them.
    glossary: list[GlossaryTerm] = Field(default_factory=list)
    # Only to keep forms of address and politeness consistent: the model is told the scene, and the relations of the
    # speakers a chunk has lines of.
    reference: Reference = Field(default_factory=Reference)
    # For dubbing: each translation is to be spoken in the time of its line (see DUB_GAP_MS), and one too long for it is
    # shortened. Every item needs start_ms and end_ms.
    fit_duration: bool = False
    # For fit_duration: how fast each speaker's dubbing voice speaks, under the codes of target_languages, by speaker
    # id ("*" for every speaker not listed, and lines with no speaker). Not given: SPEECH_MS_PER_CHAR.
    speech_rates: dict[str, dict[str, SpeechRate]] = Field(default_factory=dict)


# Chunk sizes, retries and model options of translation jobs: those of a subtitle job left at its defaults.
TRANSLATION_OPTIONS = SubtitleJobRequest()


class RenderCue(BaseModel):
    start_ms: int
    end_ms: int
    text: str
    # 双语时在上面小一号显示的原文，可选。
    top_text: str = ""


class RenderStyle(BaseModel):
    # 字号：small | medium（默认）| large，按视频高度换算。
    font_size: str = "medium"
    # 字体：sans（默认，黑体）| serif（宋体）。
    font: str = "sans"


class RenderRegion(BaseModel):
    # 盖字幕的区域，占画面高度的比例 0–1。
    top: float
    bottom: float


class RenderCover(BaseModel):
    # none（默认，不盖）| crop_pad（裁掉、补黑边）| crop_scale（裁掉、放大回原尺寸）| band（模糊加深色底带）。
    mode: str = "none"
    # 盖哪里的最高优先级：直接给的区域。
    region: Optional[RenderRegion] = None
    # 退而求其次：上一轮字幕任务的 job_id，用它 OCR 认定的字幕行位置。
    source_job_id: Optional[str] = None


class RenderJobRequest(BaseModel):
    # 给了就幂等：同 id 再提交返回已有任务。
    job_id: Optional[str] = None
    video_url: str
    cues: list[RenderCue] = Field(default_factory=list)
    style: RenderStyle = Field(default_factory=RenderStyle)
    cover: RenderCover = Field(default_factory=RenderCover)


class VadRequest(BaseModel):
    """Standalone speech detection: which parts of the audio have someone speaking (PanShi-VAD-1.0).

    Give exactly one of audio_url or job_id. job_id is a finished (or at least extracted) subtitle job:
    the open /open/v1/subtitle task_id is the same value, so callers can reuse that audio without re-upload.
    """
    audio_url: Optional[str] = None
    job_id: Optional[str] = Field(
        None, description="Subtitle job id / open subtitle task_id; reuse its 16 kHz mono WAV when present."
    )
    max_segment_ms: int = DEFAULT_VAD_MAX_SEGMENT_MS
    download_headers: dict[str, str] = Field(default_factory=dict)
    request_timeout_s: int = 300
    request_id: Optional[str] = None


@dataclass
class Cue:
    index: int
    start: str
    end: str
    text: str
    speaker: str = ""
    # 区分说话人时，这条字幕里同时在说话的别人（speaker_diarize 的 overlap_speaker_ids）。
    overlap_speakers: list[str] = field(default_factory=list)
    # 这条的说话人归属不稳（贴不回锚点、或到簇中心不够像）。写出 cues.json 时并进 risk_flags。
    speaker_uncertain: bool = False
    # Read off the picture: where it was on screen, [x0, y0, x1, y1] in full-frame pixels (see ocr_cues).
    box: Optional[list[int]] = None


def now_s() -> float:
    return time.time()


def elapsed(started: float) -> float:
    return round(time.perf_counter() - started, 3)


def job_dir(job_id: str) -> Path:
    return JOB_ROOT / job_id


def status_path(job_id: str) -> Path:
    return job_dir(job_id) / "status.json"


def report_path(job_id: str) -> Path:
    return job_dir(job_id) / "report.json"


def srt_dir(job_id: str) -> Path:
    return job_dir(job_id) / "srt"


def safe_job_id(job_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=400, detail="invalid job_id")
    return job_id


def public_url(path: str) -> str:
    if PUBLIC_BASE_URL:
        return PUBLIC_BASE_URL + path
    return path


def require_api_token(request: Request) -> None:
    if not API_TOKEN:
        return
    auth_header = request.headers.get("authorization", "")
    prefix = "Bearer "
    if not auth_header.startswith(prefix):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = auth_header[len(prefix) :].strip()
    if not hmac.compare_digest(token, API_TOKEN):
        raise HTTPException(status_code=401, detail="invalid bearer token")


def redact_url(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.query:
        return url
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, parsed.params, "<redacted>", parsed.fragment))


def safe_request_dump(request: SubtitleJobRequest) -> dict[str, Any]:
    if hasattr(request, "model_dump"):
        payload = request.model_dump()
    else:
        payload = request.dict()
    for key in ("audio_url", "video_url"):
        if payload.get(key):
            payload[key] = redact_url(str(payload[key]))
    if payload.get("download_headers"):
        payload["download_headers"] = {key: "<redacted>" for key in payload["download_headers"]}
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def update_status(job_id_value: str, **updates: Any) -> None:
    with status_lock:
        path = status_path(job_id_value)
        current: dict[str, Any] = {}
        if path.exists():
            current = read_json(path)
        current.update(updates)
        current["updated_at"] = now_s()
        write_json_atomic(path, current)


def artifact_urls(job_id: str, languages: list[str], source_language: str) -> dict[str, str]:
    urls = {"source": public_url(f"/v1/subtitle/jobs/{job_id}/srt/source")}
    for language in languages:
        urls[language] = public_url(f"/v1/subtitle/jobs/{job_id}/srt/{language}")
    if source_language not in urls:
        urls[source_language] = urls["source"]
    return urls


def http_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def suffix_from_url(url: str, content_type: str | None = None) -> str:
    parsed = urlparse(url)
    suffix = Path(unquote(parsed.path)).suffix.lower()
    if re.fullmatch(r"\.[a-z0-9]{1,12}", suffix):
        return suffix
    if content_type:
        lowered = content_type.split(";", 1)[0].strip().lower()
        if lowered in {"audio/ogg", "audio/opus"}:
            return ".opus"
        if lowered in {"audio/wav", "audio/wave", "audio/x-wav"}:
            return ".wav"
        if lowered == "audio/mpeg":
            return ".mp3"
        if lowered == "audio/mp4":
            return ".m4a"
        if lowered in VIDEO_SUFFIXES:
            return VIDEO_SUFFIXES[lowered]
    return ".opus"


def media_field(request: SubtitleJobRequest) -> str:
    return "video_url" if request.video_url else "audio_url"


def media_url(request: SubtitleJobRequest) -> str:
    return request.video_url or request.audio_url or ""


def validate_media_url(url: str, field: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"{field} must be http or https")
    if not parsed.netloc:
        raise ValueError(f"{field} host is required")


def is_hls(response: requests.Response) -> bool:
    # endswith, not Path.suffix: some links end in "/.m3u8", which Path takes for a name without a suffix.
    if unquote(urlparse(str(response.url)).path).lower().endswith((".m3u8", ".m3u")):
        return True
    return (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower() in HLS_CONTENT_TYPES


def read_playlist(response: requests.Response) -> bytes:
    data = b""
    for chunk in response.iter_content(chunk_size=64 * 1024):
        data += chunk
        if len(data) > MAX_PLAYLIST_BYTES:
            raise RuntimeError(f"HLS playlist exceeds {MAX_PLAYLIST_BYTES} bytes")
    if not data.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"#EXTM3U"):
        raise RuntimeError("not an HLS playlist: it does not start with #EXTM3U")
    return data


def first_variant_uri(playlist: bytes) -> str:
    lines = [line.strip() for line in playlist.decode("utf-8", "replace").splitlines()]
    for index, line in enumerate(lines):
        if line.startswith("#EXT-X-STREAM-INF"):
            for uri in lines[index + 1:]:
                if uri and not uri.startswith("#"):
                    return uri
    raise RuntimeError("HLS master playlist lists no variant")


def check_hls_vod(session: requests.Session, response: requests.Response, headers: dict[str, str],
                  timeout_s: int) -> None:
    """Only a finished (video on demand) playlist is taken: ffmpeg would follow a live one until the size or time
    limit. A master playlist is judged by its first variant, its variants being all live or all not."""
    playlist = read_playlist(response)
    if b"#EXT-X-STREAM-INF" in playlist:
        variant_url = urljoin(str(response.url), first_variant_uri(playlist))
        with session.get(variant_url, headers=headers, stream=True, timeout=(15, timeout_s)) as variant:
            variant.raise_for_status()
            playlist = read_playlist(variant)
    if b"#EXT-X-ENDLIST" not in playlist:
        raise RuntimeError("live HLS is not supported: the playlist has no #EXT-X-ENDLIST")


def download_hls(session: requests.Session, response: requests.Response, headers: dict[str, str], dest: Path,
                 timeout_s: int) -> int:
    """An HLS stream copied into one MP4 at dest by ffmpeg, which fetches the segments itself with the same headers,
    no proxy and only http(s): not re-encoded, the best variant of a master playlist, subtitle and data streams left
    out. Returns the MP4's size; one reaching MAX_DOWNLOAD_BYTES is refused like any other download."""
    check_hls_vod(session, response, headers, timeout_s)
    user_agent = next((value for key, value in headers.items() if key.lower() == "user-agent"), "")
    extra = "".join(f"{key}: {value}\r\n" for key, value in headers.items() if key.lower() != "user-agent")
    args = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-protocol_whitelist", "http,https,tcp,tls,crypto",
            "-rw_timeout", str(timeout_s * 1_000_000)]
    if user_agent:
        args += ["-user_agent", user_agent]
    if extra:
        args += ["-headers", extra]
    partial = dest.with_name(f"{dest.stem}.part{dest.suffix}")
    args += ["-f", "hls", "-i", str(response.url), "-sn", "-dn", "-c", "copy", "-fs", str(MAX_DOWNLOAD_BYTES),
             "-f", "mp4", str(partial)]
    env = {key: value for key, value in os.environ.items() if key.lower() not in PROXY_ENV}
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=HLS_DOWNLOAD_TIMEOUT_S, env=env)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"HLS download took over {HLS_DOWNLOAD_TIMEOUT_S} seconds") from exc
    if result.returncode != 0:
        raise RuntimeError(f"HLS download failed, ffmpeg exited {result.returncode}: {result.stderr.strip()[-500:]}")
    size = partial.stat().st_size
    if size >= MAX_DOWNLOAD_BYTES:
        partial.unlink()
        raise RuntimeError(f"download exceeds max size {MAX_DOWNLOAD_BYTES} bytes")
    partial.replace(dest)
    return size


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_media(job_id: str, request: SubtitleJobRequest) -> dict[str, Any]:
    url = media_url(request)
    validate_media_url(url, media_field(request))
    download_dir = job_dir(job_id) / "download"
    download_dir.mkdir(parents=True, exist_ok=True)
    session = http_session()
    started = time.perf_counter()
    headers = {"User-Agent": "cloud-subtitle-pipeline/1.0"}
    headers.update(request.download_headers)
    with session.get(url, headers=headers, stream=True, timeout=(15, request.request_timeout_s)) as response:
        response.raise_for_status()
        hls = is_hls(response)
        if hls:
            audio_path = download_dir / "input.mp4"
            size = download_hls(session, response, headers, audio_path, request.request_timeout_s)
            digest = file_sha256(audio_path)
        else:
            suffix = suffix_from_url(str(response.url), response.headers.get("content-type"))
            audio_path = download_dir / f"input{suffix}"
            hasher = hashlib.sha256()
            size = 0
            with audio_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    size += len(chunk)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise RuntimeError(f"download exceeds max size {MAX_DOWNLOAD_BYTES} bytes")
                    hasher.update(chunk)
                    output.write(chunk)
            digest = hasher.hexdigest()
    info = {
        "path": str(audio_path),
        "size_bytes": size,
        "sha256": digest,
        "content_type": response.headers.get("content-type"),
        "final_url": redact_url(str(response.url)),
        "elapsed_s": elapsed(started),
    }
    if hls:
        info["hls"] = True
    return info


def run_ffmpeg(args: list[str], timeout_s: int) -> None:
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s)
    if result.returncode != 0:
        raise RuntimeError(f"{args[0]} exited {result.returncode}: {result.stderr.strip()[-500:]}")


def base_language(language: str) -> str:
    return language.strip().lower().replace("_", "-").split("-", 1)[0]


def probe_subtitle_streams(path: Path) -> list[dict[str, Any]]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "s",
         "-show_entries", "stream=index,codec_name:stream_tags=language,title", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:  # not something ffprobe can read; recognition reports the real error
        return []
    return json.loads(result.stdout or "{}").get("streams", [])


def pick_subtitle_stream(streams: list[dict[str, Any]], source_language: str) -> Optional[dict[str, Any]]:
    """The first text track tagged with the source language. An untagged track only counts when it is the only
    text track, since a video with several usually labels them and an unlabelled extra is often a translation."""
    wanted = SUBTITLE_LANGUAGE_TAGS.get(base_language(source_language), {source_language.lower()})
    text_tracks = [stream for stream in streams if stream.get("codec_name") in TEXT_SUBTITLE_CODECS]
    for stream in text_tracks:
        if (stream.get("tags") or {}).get("language", "").lower() in wanted:
            return stream
    if len(text_tracks) == 1 and (text_tracks[0].get("tags") or {}).get("language", "").lower() in UNTAGGED_LANGUAGES:
        return text_tracks[0]
    return None


def clean_subtitle_text(text: str) -> str:
    return " ".join(SUBTITLE_MARKUP.sub("", text).replace("\\N", " ").split())


def in_language_script(cues: list[Cue], source_language: str) -> bool:
    script = LANGUAGE_SCRIPTS.get(base_language(source_language))
    if script is None:
        return True
    return sum(1 for cue in cues if script.search(cue.text)) * 2 >= len(cues)


def drop_foreign_cues(cues: list[Cue], source_language: str, report: dict[str, Any]) -> list[Cue]:
    """Recognized cues with no character of the source language and no digit (a laugh or a sigh heard as "Ha ha.",
    "Mmm.", "あっ"): left out of the source subtitles, listed in report["foreign_cues_dropped"]."""
    script = LANGUAGE_SCRIPTS.get(base_language(source_language))
    if script is None:
        return cues
    keep = [bool(script.search(cue.text) or any(char.isdigit() for char in cue.text)) for cue in cues]
    if all(keep):
        return cues
    report["foreign_cues_dropped"] = [cue.text for cue, ok in zip(cues, keep) if not ok]
    kept = [cue for cue, ok in zip(cues, keep) if ok]
    return [Cue(index, cue.start, cue.end, cue.text) for index, cue in enumerate(kept, start=1)]


def given_cues(source_cues: list[SourceCue]) -> list[Cue]:
    """The caller's own subtitles, in the order given, with their timing as the screen timing to align from."""
    return [Cue(index, srt_time(cue.start_ms), srt_time(cue.end_ms), clean_subtitle_text(cue.text))
            for index, cue in enumerate(source_cues, start=1)]


def subtitle_track_cues(job_id: str, media_path: Path, request: SubtitleJobRequest) -> tuple[list[Cue], dict[str, Any]]:
    """Source cues from the video's own text subtitle track, with the track's timing; ([], info) when there is none
    usable, so the caller falls back to recognition."""
    streams = probe_subtitle_streams(media_path)
    info: dict[str, Any] = {"streams": streams, "used": None}
    stream = pick_subtitle_stream(streams, request.source_language)
    if stream is None:
        info["reason"] = "no text subtitle track in the source language" if streams else "no subtitle track"
        return [], info
    track_path = job_dir(job_id) / "subtitle_track.srt"
    track_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        ["ffmpeg", "-v", "error", "-y", "-i", str(media_path), "-map", f"0:{stream['index']}", "-c:s", "srt", str(track_path)],
        300,
    )
    cues: list[Cue] = []
    for cue in parse_srt(track_path, join_cue_lines):
        text = clean_subtitle_text(cue.text)
        if text:
            cues.append(Cue(index=len(cues) + 1, start=cue.start, end=cue.end, text=text))
    if not cues:
        info["reason"] = f"subtitle track {stream['index']} is empty"
        return [], info
    if not in_language_script(cues, request.source_language):
        info["reason"] = f"subtitle track {stream['index']} is not written in {request.source_language}"
        return [], info
    languages = subtitle_languages([[cue.text] for cue in cues], "")
    info["used"] = {"index": stream["index"], "codec_name": stream.get("codec_name"), "cue_count": len(cues),
                    "language": track_language(stream) or (languages[0] if languages else None)}
    return cues, info


def track_language(stream: dict[str, Any]) -> Optional[str]:
    """A subtitle track's language from its container tag: zh-Hans / zh-Hant where the tag says the script, one of
    this service's codes where it knows the tag, the tag itself otherwise, None for an untagged track."""
    tag = (stream.get("tags") or {}).get("language", "").strip().lower().replace("_", "-")
    if tag in UNTAGGED_LANGUAGES:
        return None
    if tag in TRACK_SCRIPT_TAGS:
        return TRACK_SCRIPT_TAGS[tag]
    return next((language for language, tags in SUBTITLE_LANGUAGE_TAGS.items() if tag in tags), tag)


def video_subtitles(report: dict[str, Any]) -> dict[str, Any]:
    """The subtitles the video itself carries, for cues.json: a subtitle track (the one used, else the ones there are)
    or subtitles burned into the picture, their languages, and for burned-in ones the rectangle they take up in
    full-frame pixels, with the frame size. type is none when neither was found where the job looked."""
    track_info = report.get("subtitle_track") or {}
    tracks = [{"index": stream.get("index"), "codec": stream.get("codec_name"), "language": track_language(stream)}
              for stream in track_info.get("streams", [])]
    burned_in = (report.get("ocr") or {}).get("burned_in")
    result: dict[str, Any] = {"type": "none", "languages": [], "frame_width": None, "frame_height": None,
                              "region": None, "tracks": tracks}
    used = track_info.get("used")
    if report.get("text_source") == "subtitle_track" and used:
        result.update(type="subtitle_track", languages=[used["language"]] if used.get("language") else [])
    elif burned_in:
        result.update(type="burned_in", **burned_in)
    elif tracks:
        result.update(type="subtitle_track",
                      languages=list(dict.fromkeys(track["language"] for track in tracks if track["language"])))
    return result


def extract_audio(media_path: Path) -> Path:
    """16 kHz mono WAV of the first audio track, so recognition and the aligner get a small file, not the video."""
    audio_path = media_path.with_name("audio.wav")
    if audio_path.exists():  # already extracted for this job
        return audio_path
    partial = media_path.with_name("audio.part.wav")
    run_ffmpeg(
        ["ffmpeg", "-v", "error", "-y", "-i", str(media_path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(partial)],
        1800,
    )
    partial.replace(audio_path)
    return audio_path


def download_vad_media(work_dir: Path, request: VadRequest) -> Path:
    """Download audio_url into work_dir (same rules as subtitle jobs: HTTP(S), size cap, optional HLS)."""
    if not request.audio_url:
        raise ValueError("audio_url is required")
    validate_media_url(request.audio_url, "audio_url")
    download_dir = work_dir / "download"
    download_dir.mkdir(parents=True, exist_ok=True)
    session = http_session()
    headers = {"User-Agent": "cloud-subtitle-pipeline/1.0"}
    headers.update(request.download_headers)
    with session.get(request.audio_url, headers=headers, stream=True,
                     timeout=(15, request.request_timeout_s)) as response:
        response.raise_for_status()
        if is_hls(response):
            media_path = download_dir / "input.mp4"
            download_hls(session, response, headers, media_path, request.request_timeout_s)
            return media_path
        suffix = suffix_from_url(str(response.url), response.headers.get("content-type"))
        media_path = download_dir / f"input{suffix}"
        size = 0
        with media_path.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError(f"download exceeds max size {MAX_DOWNLOAD_BYTES} bytes")
                output.write(chunk)
        return media_path


_VAD_MEDIA_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".mp4", ".mov", ".mkv", ".webm"}


def resolve_job_vad_wav(job_id: str) -> Path:
    """16 kHz mono WAV from an existing subtitle job (open subtitle task_id == job_id)."""
    job_id = safe_job_id(job_id)
    root = job_dir(job_id)
    if not root.is_dir():
        raise HTTPException(status_code=404, detail="job not found")
    # Recognition already extracted download/audio.wav (or another audio.wav under the job).
    wavs = sorted(root.rglob("audio.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if wavs:
        return wavs[0]
    download = root / "download"
    if download.is_dir():
        media = [
            path for path in download.iterdir()
            if path.is_file() and path.suffix.lower() in _VAD_MEDIA_SUFFIXES
        ]
        media.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        if media:
            return extract_audio(media[0])
    raise HTTPException(
        status_code=409,
        detail="job has no extracted audio yet; wait until the subtitle job has started recognition, or pass audio_url",
    )


def call_local_vad(wav_path: Path, max_segment_ms: int) -> dict[str, Any]:
    """POST the WAV to the in-container VAD server; returns its JSON body (segments, duration, elapsed)."""
    data = {"max_segment_ms": str(max(1000, min(60000, max_segment_ms)))}
    with model_stats.call(VAD_MODEL_NAME), wav_path.open("rb") as audio_file:
        response = http_session().post(
            VAD_URL,
            files={"audio": (wav_path.name, audio_file, "audio/wav")},
            data=data,
            timeout=(10, 600),
        )
        response.raise_for_status()
    payload = response.json()
    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise RuntimeError(f"VAD response has no segments list: {response.text[:500]}")
    return payload


def has_audio_track(media_path: Path) -> bool:
    """False only when ffprobe reads the file and finds no audio stream in it (a video without sound). A file it
    cannot read counts as having one, so extracting the audio fails as before, with ffmpeg's error."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json",
         str(media_path)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        return True
    return bool(json.loads(result.stdout or "{}").get("streams"))


def srt_ms(value: str) -> int:
    hours, minutes, rest = value.strip().replace(".", ",").split(":")
    seconds, millis = (rest.split(",") + ["0"])[:2]
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis.ljust(3, "0")[:3])


def srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def media_duration_s(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe exited {result.returncode}: {result.stderr.strip()[-300:]}")
    return float((json.loads(result.stdout or "{}").get("format") or {}).get("duration") or 0.0)


# ---- subtitles burned into the picture ----

def ocr_script(source_language: str) -> str:
    """The script OCR writes Chinese in: traditional for Taiwan, Hong Kong and Macau tags, simplified otherwise."""
    tag = source_language.strip().lower().replace("_", "-")
    return "zh-hant" if any(part in tag.split("-") for part in ("tw", "hk", "mo", "hant")) else "zh-hans"


def run_ocr(media_path: Path, out_path: Path, band: tuple[float, float], timeout_s: int, script: str, *,
            times_s: Optional[list[float]] = None, fps: float = 0.0, rec: tuple[str, ...] = ()) -> dict[str, Any]:
    args = [OCR_PYTHON, str(OCR_SCRIPT), str(media_path), str(out_path), "--band", f"{band[0]:.4f},{band[1]:.4f}",
            "--script", script]
    args += ["--times", ",".join(f"{t:.3f}" for t in times_s)] if times_s else ["--fps", str(fps)]
    args += ["--rec", ",".join(rec)] if rec else []
    with model_stats.call(OCR_MODEL_NAME):
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s)
        if result.returncode != 0:
            raise RuntimeError(f"ocr exited {result.returncode}: {result.stderr.strip()[-500:]}")
    return read_json(out_path)


def text_key(text: str) -> str:
    """Letters and digits only: what two readings of the same subtitle have in common."""
    return "".join(char for char in text if unicodedata.category(char)[0] in "LN").lower()


def line_tilt_deg(line: list[Any]) -> float:
    """Absolute tilt in degrees. Old 6/7-item lines and test-built lines have none, so 0."""
    if len(line) <= 7:
        return 0.0
    try:
        return abs(float(line[7]))
    except (TypeError, ValueError):
        return 0.0


def stoplist_hit(key: str, stoplist: frozenset[str] | set[str]) -> bool:
    """True when key is a watermark, or OCR glued a watermark onto neighbouring text (红豆短剧hddjaivip)."""
    if not key or not stoplist:
        return False
    if key in stoplist:
        return True
    return any(len(stop) >= 4 and stop in key for stop in stoplist)


def subtitle_lines(lines: list[list[Any]], width: int, script: re.Pattern, zone: Optional[tuple[float, float]] = None,
                   stoplist: frozenset[str] | set[str] = frozenset(), max_height: float = 0,
                   height: int = 0) -> list[list[Any]]:
    """The OCR lines of one frame that can be subtitles: read with confidence, horizontal (not a vertical title
    column or a diagonal watermark), centred, in the source language's script, not a URL or watermark, and, once
    the probe has found them, inside the subtitle rows and no taller than a subtitle line can be (a large shape
    in the scene read as one character). height, when given and zone is not, keeps candidates in OCR_PROBE_BAND."""
    if zone is None and height:
        zone = (OCR_PROBE_BAND[0] * height, OCR_PROBE_BAND[1] * height)
    kept = []
    for line in lines:
        text, score, x0, y0, x1, y1 = line[:6]
        if score < OCR_MIN_SCORE or y1 <= y0 or x1 - x0 < 0.8 * (y1 - y0) or (max_height and y1 - y0 > max_height):
            continue
        if line_tilt_deg(line) > OCR_MAX_TILT_DEG or OCR_NON_DIALOGUE.search(str(text)):
            continue
        centre_x, centre_y = (x0 + x1) / 2, (y0 + y1) / 2
        if not (x0 <= width / 2 <= x1 or 0.3 * width <= centre_x <= 0.7 * width):
            continue
        if zone and not zone[0] <= centre_y <= zone[1]:
            continue
        if not script.search(text) or stoplist_hit(text_key(text), stoplist):
            continue
        kept.append(line)
    return kept


def frame_text(lines: list[list[Any]]) -> str:
    """A frame's subtitle lines in reading order: rows top to bottom, boxes within a row left to right."""
    rows: list[list[list[Any]]] = []
    for line in sorted(lines, key=lambda item: item[3] + item[5]):
        if rows:
            last = rows[-1][-1]
            if abs((line[3] + line[5]) - (last[3] + last[5])) / 2 < (last[5] - last[3]) / 2:
                rows[-1].append(line)
                continue
        rows.append([line])
    return " ".join(" ".join(str(item[0]).strip() for item in sorted(row, key=lambda item: item[2])) for row in rows)


def moving_keys(frames: list[dict[str, Any]], script: re.Pattern) -> set[str]:
    """Text that moves about the picture (see OCR_MOVING_MIN_READS), wherever it is read, centred or not. It is never
    a subtitle line, but still counts towards whether a video is hard-subbed: a video with little dialogue on screen
    can pass on the logo's frames, and would otherwise go from OCR to recognition."""
    reads: dict[str, list[tuple[float, float, float]]] = {}
    for frame in frames:
        for line in frame["lines"]:
            text, score, x0, y0, x1, y1 = line[:6]
            key = text_key(text)
            if key and score >= OCR_MIN_SCORE and y1 > y0 and script.search(text):
                reads.setdefault(key, []).append(((x0 + x1) / 2, (y0 + y1) / 2, y1 - y0))
    moving = set()
    for key, places in reads.items():
        if len(places) < OCR_MOVING_MIN_READS:
            continue
        x = statistics.median(place[0] for place in places)
        y = statistics.median(place[1] for place in places)
        line_height = statistics.median(place[2] for place in places)
        still = sum(1 for px, py, _ in places if abs(px - x) <= line_height and abs(py - y) <= line_height)
        if still < len(places) / 2:
            moving.add(key)
    return moving


def watermark_keys(frames: list[dict[str, Any]], _width: int, script: re.Pattern,
                   skip: frozenset[str] | set[str] = frozenset()) -> set[str]:
    """Text that sits on OCR_WATERMARK_SHARE of the probe frames, anywhere in the picture: a corner logo or a
    centred brand mark. Not filtered by subtitle_lines, so an off-centre badge still counts. Keys already in skip
    (typically moving_keys: a logo that drifts about) are left out so they still count toward whether the video is
    hard-subbed until moving is merged into the stoplist."""
    counts: Counter = Counter()
    for frame in frames:
        keys = set()
        for line in frame["lines"]:
            text, score, x0, y0, x1, y1 = line[:6]
            if score < OCR_MIN_SCORE or y1 <= y0 or not script.search(text):
                continue
            key = text_key(text)
            if key:
                keys.add(key)
        counts.update(keys)
    threshold = max(3, OCR_WATERMARK_SHARE * len(frames))
    return {key for key, count in counts.items() if count >= threshold and key not in skip}


def capped_line_height(heights: list[float], height: int) -> float:
    return min(float(statistics.median(heights)), OCR_MAX_LINE_HEIGHT_SHARE * height) if heights else 0.0


def subtitle_row_share(lines: list[list[Any]], height: int) -> float:
    """How many of the lines sit in the densest 3-line-height window of their centres. Real subtitles cluster on
    one or two rows; watermarks and title cards scatter up the picture."""
    if not lines or height <= 0:
        return 0.0
    centres = sorted((line[3] + line[5]) / 2 for line in lines)
    line_height = max(1.0, capped_line_height([line[5] - line[3] for line in lines], height))
    window, best, right = 3 * line_height, 0, 0
    for left, start in enumerate(centres):
        while right < len(centres) and centres[right] - start <= window:
            right += 1
        best = max(best, right - left)
    return best / len(centres)


def subtitle_rows_stable(frames: list[dict[str, Any]], width: int, height: int, script: re.Pattern,
                         stoplist: set[str]) -> bool:
    lines = [line for frame in frames
             for line in subtitle_lines(frame["lines"], width, script, stoplist=stoplist, height=height)]
    return subtitle_row_share(lines, height) >= OCR_MIN_ROW_SHARE


def subtitle_zone(frames: list[dict[str, Any]], width: int, height: int, script: re.Pattern,
                  stoplist: set[str]) -> tuple[float, float, float]:
    """Rows where the probe found subtitle lines (centre y from the 10th to the 90th percentile, widened by 1.5 line
    heights for a second line), and the median line height, capped so a title card cannot open the whole picture."""
    centres, heights = [], []
    for frame in frames:
        for line in subtitle_lines(frame["lines"], width, script, stoplist=stoplist, height=height):
            centres.append((line[3] + line[5]) / 2)
            heights.append(line[5] - line[3])
    centres.sort()
    low = centres[int(0.1 * (len(centres) - 1))]
    high = centres[int(round(0.9 * (len(centres) - 1)))]
    line_height = capped_line_height(heights, height)
    return max(0.0, low - 1.5 * line_height), min(float(height), high + 1.5 * line_height), line_height


def same_subtitle(a: str, b: str) -> bool:
    """OCR misreads a character now and then; the next subtitle differs by more than that."""
    if a == b:
        return True
    if min(len(a), len(b)) < 4 or abs(len(a) - len(b)) > 1:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def ocr_cues(frames: list[dict[str, Any]], width: int, script: re.Pattern, zone: tuple[float, float],
             stoplist: set[str], interval_ms: int, max_height: float = 0) -> list[dict[str, Any]]:
    """Cut frames into cues: a cue is a run of frames showing the same subtitle, allowing one missed frame. It
    starts and ends half a frame interval around its first and last frame (the true change lies in between)."""
    runs: list[dict[str, Any]] = []
    for frame in frames:
        lines = subtitle_lines(frame["lines"], width, script, zone, stoplist, max_height)
        text = " ".join(frame_text(lines).split()) if lines else ""
        key = text_key(text)
        if not key:
            continue
        run = runs[-1] if runs else None
        if run and frame["t_ms"] - run["last_ms"] <= 2.5 * interval_ms and same_subtitle(key, run["key"]):
            run["last_ms"] = frame["t_ms"]
        else:
            run = {"key": key, "first_ms": frame["t_ms"], "last_ms": frame["t_ms"], "reads": []}
            runs.append(run)
        box = [min(line[2] for line in lines), min(line[3] for line in lines),
               max(line[4] for line in lines), max(line[5] for line in lines)]
        run["reads"].append((text, min(line[1] for line in lines), box))

    cues = []
    for run in runs:
        start = max(0, run["first_ms"] - interval_ms // 2)
        end = run["last_ms"] + interval_ms // 2
        scores = [score for _, score, _ in run["reads"]]
        if end - start > OCR_MAX_CUE_MS or (len(scores) == 1 and scores[0] < 0.9):
            continue
        counts = Counter(text for text, _, _ in run["reads"])
        text = max(counts, key=lambda item: (counts[item], statistics.mean(s for t, s, _ in run["reads"] if t == item)))
        boxes = [box for _, _, box in run["reads"]]
        cues.append({
            "start_ms": start, "end_ms": end, "text": text, "frames": len(scores), "score": round(min(scores), 3),
            "box": [int(statistics.median(box[i] for box in boxes)) for i in range(4)],
        })
    return cues


def line_script(text: str) -> str:
    """ja, zh, ko, th or latin: the script a subtitle line is written in; "" for none of them."""
    if KANA.search(text):
        return "ja"
    if HAN.search(text):
        return "zh"
    counts = {"ko": len(HANGUL.findall(text)), "th": len(THAI.findall(text)), "latin": len(LATIN.findall(text))}
    best = max(counts, key=counts.get)
    return best if counts[best] else ""


def chinese_script(lines: list[list[Any]], script_name: str) -> str:
    """zh-Hans or zh-Hant for Chinese subtitle lines OCR wrote in script_name; a line it rewrote carries the text as
    read. Plain zh when OCR wrote them as read."""
    if script_name not in ("zh-hans", "zh-hant"):
        return "zh"
    long_lines = [line for line in lines if len(HAN.findall(str(line[0]))) >= 4] or lines
    rewritten = sum(1 for line in long_lines if len(line) > 6 and line[6]) / len(long_lines)
    asked, other = ("zh-Hans", "zh-Hant") if script_name == "zh-hans" else ("zh-Hant", "zh-Hans")
    return other if rewritten >= OCR_REWRITTEN_SHARE else asked


def vietnamese_line(text: str) -> bool:
    if VIETNAMESE.search(text):
        return True
    bare = "".join(char for char in unicodedata.normalize("NFD", text.lower().replace("đ", "d").replace("ð", "d"))
                   if not unicodedata.combining(char))
    words = re.findall(r"[a-z']+", bare)
    vietnamese = sum(word in VIETNAMESE_WORDS for word in words)
    english = sum(word in ENGLISH_WORDS for word in words)
    return vietnamese >= max(1, VIETNAMESE_MIN_SHARE * len(words)) and vietnamese > english


def latin_language(texts: list[str]) -> str:
    """en or "" (Latin letters, but which language) for Latin lines that are not Vietnamese."""
    words = re.findall(r"[a-z']+", " ".join(texts).lower())
    if words and sum(word in ENGLISH_WORDS for word in words) >= ENGLISH_MIN_SHARE * len(words):
        return "en"
    return ""


def subtitle_languages(lines: list[list[Any]], script_name: str) -> list[str]:
    """The languages of subtitle lines (OCR lines, or [text] for a track's cues), most lines first: each that is on at
    least OCR_LANGUAGE_MIN_SHARE of them and can be told (see ANY_LETTER)."""
    groups: dict[str, list[list[Any]]] = {}
    for line in lines:
        script = line_script(str(line[0]))
        if script == "latin" and vietnamese_line(str(line[0])):
            script = "vi"
        groups.setdefault(script, []).append(line)
    languages = []
    for script, members in sorted(groups.items(), key=lambda item: -len(item[1])):
        if not script or len(members) < OCR_LANGUAGE_MIN_SHARE * len(lines):
            continue
        if script == "zh":
            language = chinese_script(members, script_name)
        elif script == "latin":
            language = latin_language([str(line[0]) for line in members])
        else:
            language = script
        if language:
            languages.append(language)
    return languages


def union_box(boxes: list[Any]) -> Optional[list[int]]:
    boxes = [box for box in boxes if box]
    if not boxes:
        return None
    return [min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes)]


def burned_in_subtitles(frames: list[dict[str, Any]], width: int, height: int, script_name: str,
                        moving: frozenset[str] | set[str] = frozenset(),
                        rows: Optional[tuple[float, float, float]] = None) -> Optional[dict[str, Any]]:
    """The subtitles the probe frames show, in whatever language: None when too few frames show a subtitle line
    (as for the source language, see burned_subtitle_cues), the remaining lines scatter up the picture (watermarks
    and title cards), or all they show is moving text (moving_keys, plus the moving text the full pass found), else
    their languages and the rectangle the lines in the subtitle rows (rows, as the source language's lines found
    them, else found here) take up, in full-frame pixels. As in the full pass, a box over twice the median line
    height is a shape in the scene, not a subtitle line."""
    moving_seen = moving_keys(frames, ANY_LETTER)
    stoplist = watermark_keys(frames, width, ANY_LETTER, skip=moving_seen)
    per_frame = [subtitle_lines(frame["lines"], width, ANY_LETTER, stoplist=stoplist, height=height)
                 for frame in frames]
    if not frames or sum(1 for lines in per_frame if lines) < max(3, OCR_MIN_SUBTITLE_SHARE * len(frames)):
        return None
    stoplist |= moving_seen | moving
    per_frame = [[line for line in lines if not stoplist_hit(text_key(line[0]), stoplist)] for lines in per_frame]
    flat = [line for lines in per_frame for line in lines]
    if not flat or subtitle_row_share(flat, height) < OCR_MIN_ROW_SHARE:
        return None
    low, high, line_height = rows or subtitle_zone(frames, width, height, ANY_LETTER, stoplist)
    lines = [line for line in flat
             if low <= (line[3] + line[5]) / 2 <= high and line[5] - line[3] <= 2 * line_height]
    return {"languages": subtitle_languages(lines, script_name), "frame_width": width, "frame_height": height,
            "region": union_box([line[2:6] for line in lines])}


def burned_subtitle_cues(job_id: str, media_path: Path, request: SubtitleJobRequest) -> tuple[list[Cue], dict[str, Any]]:
    """Source cues read off the picture, with their on-screen timing; ([], info) when the video shows no subtitles in
    the source language, so the caller falls back to recognition.

    A probe reads ~one frame per 10 s of the whole picture. It decides whether the video is hard-subbed (subtitle
    candidates stay in the lower half), which text is a watermark (on too many frames, anywhere), and which rows
    the subtitles use; only then is every 0.25 s of those rows read. Diagonal marks, URLs, and lines that scatter
    up the picture (title cards, drifting brand text) are not subtitle lines. Text moving about in the probe or
    the full pass (a floating logo, see moving_keys) is no subtitle line: when it was in the probe's rows, they
    narrow to where the full pass, without it, finds subtitle lines. The probe runs for every language:
    info["burned_in"] is what it saw in any language (see burned_in_subtitles), and only a language OCR covers
    goes on to the full pass.
    """
    info: dict[str, Any] = {"used": False}
    language = base_language(request.source_language)
    if not Path(OCR_PYTHON).exists():
        info["reason"] = f"OCR is not installed ({OCR_PYTHON})"
        return [], info
    ocr_dir = job_dir(job_id) / "ocr"
    ocr_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        duration_s = media_duration_s(media_path)
        count = int(min(OCR_PROBE_MAX_FRAMES, max(OCR_PROBE_MIN_FRAMES, duration_s // OCR_PROBE_EVERY_S)))
        times = [(index + 0.5) * duration_s / count for index in range(count)]
        script_name = ocr_script(request.source_language)
        probe = run_ocr(media_path, ocr_dir / "probe.json", OCR_PROBE_READ_BAND, 900, script_name, times_s=times,
                        rec=OCR_PROBE_RECOGNIZERS)
        width, height, frames = int(probe["width"]), int(probe["height"]), probe["frames"]
        info["probe"] = {"frames": len(frames), "elapsed_s": probe["stats"].get("elapsed_s")}
        info["burned_in"] = burned_in_subtitles(frames, width, height, script_name)
        if language not in OCR_LANGUAGES:
            info["reason"] = f"subtitle OCR does not cover {request.source_language}"
            return [], info
        script = LANGUAGE_SCRIPTS[language]
        moving_seen = moving_keys(frames, ANY_LETTER)
        stoplist = watermark_keys(frames, width, script, skip=moving_seen)
        with_subtitles = sum(1 for frame in frames
                             if subtitle_lines(frame["lines"], width, script, stoplist=stoplist, height=height))
        info["probe"].update(with_subtitles=with_subtitles, watermarks=sorted(stoplist)[:20])
        if not frames or with_subtitles < max(3, OCR_MIN_SUBTITLE_SHARE * len(frames)):
            info["reason"] = "no burned-in subtitles found"
            return [], info
        if not subtitle_rows_stable(frames, width, height, script, stoplist):
            info["reason"] = "subtitle lines scatter (watermark or titles)"
            info["burned_in"] = None
            return [], info

        low, high, line_height = subtitle_zone(frames, width, height, script, stoplist)
        band = (max(OCR_PROBE_BAND[0], max(0.0, low - line_height) / height),
                min(1.0, min(float(height), high + line_height) / height))
        timeout_s = int(min(request.job_timeout_s, max(900, 3 * duration_s)))
        full = run_ocr(media_path, ocr_dir / "frames.json", band, timeout_s, script_name, fps=OCR_FPS)
        moving = (moving_seen | moving_keys(full["frames"], ANY_LETTER)) - stoplist
        if moving:
            info["moving_watermarks"] = sorted(moving)[:20]
            in_rows = any(text_key(line[0]) in moving for frame in frames
                          for line in subtitle_lines(frame["lines"], width, script, stoplist=stoplist,
                                                     height=height))
            stoplist |= moving
            left = any(subtitle_lines(frame["lines"], width, script, stoplist=stoplist, height=height)
                       for frame in full["frames"])
            if in_rows and left:
                full_low, full_high, _ = subtitle_zone(full["frames"], width, height, script, stoplist)
                if full_low < high and full_high > low:
                    low, high = max(low, full_low), min(high, full_high)
            info["burned_in"] = burned_in_subtitles(frames, width, height, script_name, moving, (low, high, line_height))
        cues = ocr_cues(full["frames"], width, script, (low, high), stoplist, int(1000 / OCR_FPS), 2 * line_height)
        write_json(ocr_dir / "cues.json", cues)
        if cues:  # the rectangle covers every cue in the subtitle rows, not only the probe's
            burned_in = info["burned_in"] or {"languages": [], "frame_width": width, "frame_height": height, "region": None}
            in_rows = [box for box in [burned_in["region"]] + [cue.get("box") for cue in cues]
                       if box and low <= (box[1] + box[3]) / 2 <= high]
            burned_in["region"] = union_box(in_rows)
            info["burned_in"] = burned_in
        info.update({
            "zone_px": [int(low), int(high)], "band": [round(band[0], 4), round(band[1], 4)], "fps": OCR_FPS,
            "frames": full["stats"].get("frames"), "ocr_calls": full["stats"].get("ocr_calls"),
            "reused_frames": full["stats"].get("reused"), "ocr_elapsed_s": full["stats"].get("elapsed_s"),
            "cue_count": len(cues),
        })
    except Exception as exc:
        info["reason"] = f"OCR failed: {type(exc).__name__}: {exc}"[:500]
        return [], info
    finally:
        info["elapsed_s"] = elapsed(started)
    if not cues:
        info["reason"] = "OCR read no subtitle lines"
        return [], info
    info["used"] = True
    return [Cue(index, srt_time(cue["start_ms"]), srt_time(cue["end_ms"]), cue["text"], box=cue["box"])
            for index, cue in enumerate(cues, 1)], info


# ---- timing subtitle cues to their speech ----

def is_cjk(char: str) -> bool:
    code = ord(char)
    return (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0x20000 <= code <= 0x2A6DF
            or 0x2A700 <= code <= 0x2B73F or 0x2B740 <= code <= 0x2B81F or 0x2B820 <= code <= 0x2CEAF
            or 0xF900 <= code <= 0xFAFF)


def aligner_units(text: str) -> list[str]:
    """The units the aligner times, split the way PanShi-Align-1.0 splits Chinese and space-delimited text (its library's
    tokenize_space_lang): whitespace-separated pieces keep only letters, digits and
    apostrophes; each CJK character is a unit, and the runs between them stay whole ("20年" is "20", "年")."""
    units: list[str] = []
    for piece in text.split():
        run = ""
        for char in piece:
            if char != "'" and unicodedata.category(char)[0] not in "LN":
                continue
            if is_cjk(char):
                if run:
                    units.append(run)
                    run = ""
                units.append(char)
            else:
                run += char
        if run:
            units.append(run)
    return units


def alignment_groups(spans: list[tuple[int, int]]) -> list[list[int]]:
    """Consecutive cues less than ALIGN_GROUP_GAP_MS apart are aligned as one piece of audio, so the aligner hears
    no speech whose text it lacks; a group is closed before it would span ALIGN_MAX_GROUP_MS."""
    groups: list[list[int]] = []
    for index, (start, end) in enumerate(spans):
        if groups and start - spans[groups[-1][-1]][1] < ALIGN_GROUP_GAP_MS and end - spans[groups[-1][0]][0] <= ALIGN_MAX_GROUP_MS:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def wav_piece(audio_path: Path, start_ms: int, end_ms: int) -> bytes:
    with wave.open(str(audio_path)) as source:
        rate = source.getframerate()
        source.setpos(min(source.getnframes(), start_ms * rate // 1000))
        frames = source.readframes(max(0, (end_ms - start_ms) * rate // 1000))
        params = source.getparams()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as piece:
        piece.setparams(params)
        piece.writeframes(frames)
    return buffer.getvalue()


def call_aligner(pieces: list[tuple[bytes, str]], language: str) -> list[dict[str, Any]]:
    """aligner_server.py /v1/align: one result per piece, {"ok": true, "items": [[unit, start_ms, end_ms], ...]} with
    times relative to the piece, or {"ok": false, "error": ...}."""
    files = [("audios", (f"piece{index}.wav", data, "audio/wav")) for index, (data, _) in enumerate(pieces)]
    form = {"texts": json.dumps([text for _, text in pieces], ensure_ascii=False), "language": language}
    with model_stats.call(ALIGN_MODEL_NAME, items=len(pieces)):
        response = http_session().post(ALIGNER_URL, files=files, data=form, timeout=(10, 600))
        raise_for_status(response)
    results = response.json().get("results")
    if not isinstance(results, list) or len(results) != len(pieces):
        raise RuntimeError(f"aligner returned {type(results).__name__} for {len(pieces)} pieces")
    return results


def place_group(group: list[int], spans: list[tuple[int, int]], units: list[list[str]], window: tuple[int, int],
                result: dict[str, Any]) -> list[Any]:
    """Speech (start_ms, end_ms) for each cue of an aligned group, or why the cue keeps its screen timing."""
    if not result.get("ok"):
        return [f"aligner error: {str(result.get('error'))[:200]}"] * len(group)
    items = result.get("items") or []
    if [str(item[0]) for item in items] != [unit for index in group for unit in units[index]]:
        return ["aligner split the text differently"] * len(group)
    length = window[1] - window[0]
    durations = [int(item[2]) - int(item[1]) for item in items]
    inner = durations[1:-1] if len(durations) > 2 else durations
    edge_limit = max(ALIGN_EDGE_MIN_MS, 2 * statistics.median(inner)) if inner else ALIGN_EDGE_MIN_MS
    placed: list[Any] = []
    position = 0
    for index in group:
        cue_items = items[position : position + len(units[index])]
        position += len(units[index])
        if not cue_items:
            placed.append("no alignable text")
            continue
        start, end = int(cue_items[0][1]), min(int(cue_items[-1][2]), length)
        if index == group[0] and start <= ALIGN_EDGE_MS and int(cue_items[0][2]) - start > edge_limit:
            start = int(cue_items[0][2]) - edge_limit
        if index == group[-1] and end >= length - ALIGN_EDGE_MS and end - int(cue_items[-1][1]) > edge_limit:
            end = int(cue_items[-1][1]) + edge_limit
        start, end = window[0] + start, window[0] + end
        screen_start, screen_end = spans[index]
        if end - start < ALIGN_MIN_MS_PER_UNIT * len(cue_items):
            placed.append("speech squeezed into too little time")
        elif start >= screen_end + ALIGN_PAD_MS or end <= screen_start - ALIGN_PAD_MS:
            placed.append("speech found away from the screen time")
        else:
            placed.append((start, end))
    return placed


def align_subtitle_cues(job_id: str, media_path: Path, cues: list[Cue], request: SubtitleJobRequest) -> tuple[list[Cue], dict[str, Any]]:
    """Time subtitle cues to their speech. A track's or burned-in subtitle's timing is when the line is on screen,
    which often starts early and lingers; the forced aligner finds each cue's own words in the audio instead. The
    text and the cue breaks stay as they are; cues the aligner cannot place keep their screen timing."""
    write_srt(job_dir(job_id) / "screen.srt", cues, {})  # the screen timing, kept for comparison
    info: dict[str, Any] = {"status": "skipped", "cue_count": len(cues)}
    if not ALIGNER_URL:
        info["reason"] = "no forced aligner (FORCED_ALIGNER_URL unset or FORCED_ALIGNER_ENABLED=0)"
        return cues, info
    started = time.perf_counter()
    try:
        audio_path = extract_audio(media_path)
        with wave.open(str(audio_path)) as audio:
            total_ms = audio.getnframes() * 1000 // audio.getframerate()
        spans = [(srt_ms(cue.start), srt_ms(cue.end)) for cue in cues]
        units = [aligner_units(cue.text) for cue in cues]
        groups = alignment_groups(spans)
        windows = []
        for number, group in enumerate(groups):
            start, end = spans[group[0]][0], spans[group[-1]][1]
            before = spans[groups[number - 1][-1]][1] if number else None
            after = spans[groups[number + 1][0]][0] if number + 1 < len(groups) else None
            pad_before = ALIGN_PAD_MS if before is None else max(0, min(ALIGN_PAD_MS, (start - before) // 2))
            pad_after = ALIGN_PAD_MS if after is None else max(0, min(ALIGN_PAD_MS, (after - end) // 2))
            windows.append((max(0, start - pad_before), min(total_ms, end + pad_after)))

        placed: list[Any] = [None] * len(cues)
        for first in range(0, len(groups), ALIGN_BATCH):
            numbers = range(first, min(len(groups), first + ALIGN_BATCH))
            pieces = [(wav_piece(audio_path, *windows[n]), " ".join(cues[i].text for i in groups[n])) for n in numbers]
            update_status(job_id, stage="align", align_completed_groups=first, align_total_groups=len(groups))
            for n, result in zip(numbers, call_aligner(pieces, request.source_language)):
                for index, place in zip(groups[n], place_group(groups[n], spans, units, windows[n], result)):
                    placed[index] = place
    except Exception as exc:
        info.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:500], elapsed_s=elapsed(started))
        return cues, info

    times = [list(place) if isinstance(place, tuple) else list(span) for place, span in zip(placed, spans)]
    for previous, current in zip(times, times[1:]):  # keep cues in order and apart
        current[0] = max(current[0], previous[0])
        previous[1] = max(previous[0], min(previous[1], current[0]))
    aligned = {index for index, place in enumerate(placed) if isinstance(place, tuple)}
    reasons = Counter(place for place in placed if not isinstance(place, tuple))
    details = [
        {"index": cue.index, "text": cue.text, "screen_ms": list(span), "speech_ms": times[i] if i in aligned else None,
         **({} if i in aligned else {"kept_screen_timing": placed[i]})}
        for i, (cue, span) in enumerate(zip(cues, spans))
    ]
    write_json(job_dir(job_id) / "alignment.json", details)
    shifts_start = [abs(times[i][0] - spans[i][0]) for i in aligned]
    shifts_end = [abs(times[i][1] - spans[i][1]) for i in aligned]
    info.update({
        "status": "aligned" if not reasons else ("partial" if aligned else "failed"),
        "aligned_cues": len(aligned),
        "kept_screen_timing": dict(reasons),
        "groups": len(groups),
        "median_shift_ms": {"start": statistics.median(shifts_start), "end": statistics.median(shifts_end)} if aligned else None,
        "elapsed_s": elapsed(started),
    })
    return [replace(cue, start=srt_time(start), end=srt_time(end)) for cue, (start, end) in zip(cues, times)], info


def raise_for_status(response: requests.Response) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = response.text[:1000]
        raise RuntimeError(f"HTTP {response.status_code} {response.url}: {detail}") from exc


def upload_to_stt(audio_path: Path, request: SubtitleJobRequest) -> dict[str, Any]:
    session = http_session()
    started = time.perf_counter()
    with audio_path.open("rb") as audio:
        response = session.post(
            f"{STT_BASE_URL}/v1/stt/files",
            files={"audio": (audio_path.name, audio, "application/octet-stream")},
            timeout=request.request_timeout_s,
        )
    raise_for_status(response)
    payload = response.json()
    payload["client_elapsed_s"] = elapsed(started)
    return payload


def create_stt_job(file_id: str, request: SubtitleJobRequest) -> dict[str, Any]:
    session = http_session()
    started = time.perf_counter()
    form = {
        "file_id": file_id,
        "model": request.stt_model,
        "language": request.source_language,
        "sample_rate": str(request.sample_rate),
        "itn": "true" if request.itn else "false",
        "hotwords": json.dumps(request.hotwords, ensure_ascii=False),
        "hotword_correction": "true" if request.hotword_correction else "false",
        "asr_workers": str(request.asr_workers),
        "batch_size": str(request.batch_size),
        "batch_size_s": str(request.batch_size_s),
        "max_chunk_ms": str(request.max_chunk_ms),
        "merge_subtitles": "true" if request.merge_subtitles else "false",
        "hardware_sample_interval_s": str(request.hardware_sample_interval_s),
        "vad": "true" if request.vad else "false",
        "vad_max_segment_ms": str(request.vad_max_segment_ms),
        "gap_fill_min_ms": str(request.gap_fill_min_ms),
        "align": "true" if request.align else "false",
        "skip_silence": "true" if request.skip_silence else "false",
        "silence_threshold": request.silence_threshold,
        "min_silence_s": str(request.min_silence_s),
        "speech_pad_ms": str(request.speech_pad_ms),
        "min_speech_ms": str(request.min_speech_ms),
        "merge_gap_ms": str(request.merge_gap_ms),
        "max_cue_duration_ms": str(request.max_cue_duration_ms),
        "max_cue_gap_ms": str(request.max_cue_gap_ms),
        "max_chars": str(request.max_chars),
    }
    response = session.post(f"{STT_BASE_URL}/v1/stt/srt-jobs/from-file", data=form, timeout=request.request_timeout_s)
    raise_for_status(response)
    payload = response.json()
    payload["client_elapsed_s"] = elapsed(started)
    return payload


def get_stt_json(path: str, request: SubtitleJobRequest) -> dict[str, Any]:
    session = http_session()
    response = session.get(f"{STT_BASE_URL}{path}", timeout=request.request_timeout_s)
    raise_for_status(response)
    return response.json()


def get_stt_bytes(path: str, request: SubtitleJobRequest) -> bytes:
    session = http_session()
    response = session.get(f"{STT_BASE_URL}{path}", timeout=request.request_timeout_s)
    raise_for_status(response)
    return response.content


def poll_stt_job(job_id: str, submit: dict[str, Any], request: SubtitleJobRequest) -> dict[str, Any]:
    started = time.perf_counter()
    deadline = time.time() + request.job_timeout_s
    status_url = str(submit["status_url"])
    last_status: dict[str, Any] = {}
    failures = 0
    while time.time() < deadline:
        try:
            payload = get_stt_json(status_url, request)
        except (requests.RequestException, RuntimeError, ValueError):
            # One status check that fails (5xx, connection, a reply that is not JSON) does not fail the job.
            failures += 1
            if failures >= STT_POLL_TRIES:
                raise
            time.sleep(request.poll_interval_s)
            continue
        failures = 0
        last_status = payload
        update_status(
            job_id,
            stage="stt",
            stt_status=payload.get("status"),
            stt_stage=payload.get("stage"),
            stt_progress=payload.get("progress"),
            elapsed_s=elapsed(started),
        )
        if payload.get("status") in TERMINAL_STATUSES:
            payload["client_wait_elapsed_s"] = elapsed(started)
            return payload
        time.sleep(request.poll_interval_s)
    raise TimeoutError(f"STT job timed out; last status={last_status}")


def canonical_request(request: SubtitleJobRequest) -> SubtitleJobRequest:
    """The job under one code per language, the one the prompts were written with (zh is zh-CN): recognition,
    alignment, translation and the report then see the same code whichever the caller sent."""
    language = prompt_language(request.source_language)
    if language == request.source_language:
        return request
    update = {"source_language": language}
    return request.model_copy(update=update) if hasattr(request, "model_copy") else request.copy(update=update)


def recognition_request(request: SubtitleJobRequest) -> SubtitleJobRequest:
    """Every job recognizes the one way this service supports: PanShi-ASR-2.0 on the speech pieces VAD finds, timed
    by the forced aligner where it is deployed. A caller's stt_model / vad / align are not used: the full-audio mode
    needs a backend this image does not have, and without VAD music comes out as text."""
    update = {"stt_model": ASR_MODEL_NAME, "vad": True, "align": bool(ALIGNER_URL)}
    return request.model_copy(update=update) if hasattr(request, "model_copy") else request.copy(update=update)


def start_recognition(job_id: str, audio_path: Path, request: SubtitleJobRequest, report: dict[str, Any]) -> dict[str, Any]:
    """Upload the audio and submit the STT job; it runs on the STT server while this job does other work."""
    upload = report.get("stt_upload")
    if not upload:
        update_status(job_id, stage="upload_to_stt")
        upload = upload_to_stt(audio_path, request)
        report["stt_upload"] = upload

    update_status(job_id, stage="submit_stt")
    stt_submit = create_stt_job(str(upload["file_id"]), request)
    report["stt_submit"] = stt_submit
    return stt_submit


def fail_subtitle_job(job_id: str, report: dict[str, Any], total_started: float, stage: str, error: str) -> None:
    report["status"] = "failed"
    report["failure_stage"] = stage
    report["error"] = error
    report["total_wall_s"] = elapsed(total_started)
    write_json(report_path(job_id), report)
    update_status(job_id, status="failed", stage=stage, failed_stage=stage, error=error)


def language_probe_error(reason: str, detected: Any = None) -> str:
    if reason == "no_speech":
        return "无法确定原文语种：素材里没有可用的人声"
    if reason == "unsupported":
        extra = f"（检测为 {detected}）" if detected else ""
        return f"无法确定原文语种，或该语种不能强制对齐{extra}。请改传 zh、en、ja、ko；泰语、越南语请直接传 th、vi"
    if reason == "mixed":
        return "无法确定原文语种：多段人声语种不一致"
    if reason == "no_audio":
        return "无法确定原文语种：素材没有音轨"
    return "无法确定原文语种"


def probe_source_language(file_id: str, request: "SubtitleJobRequest") -> dict[str, Any]:
    """Ask the STT server to guess the source language from the first speech stretches."""
    session = http_session()
    response = session.post(
        f"{STT_BASE_URL}/v1/stt/probe-language",
        data={"file_id": file_id},
        timeout=request.request_timeout_s,
    )
    raise_for_status(response)
    payload = response.json()
    return payload if isinstance(payload, dict) else {"ok": False, "reason": "undetected"}


def resolve_auto_source_language(
    job_id: str,
    audio_path: Path,
    request: "SubtitleJobRequest",
    report: dict[str, Any],
    total_started: float,
) -> tuple["SubtitleJobRequest", bool]:
    """If the caller sent auto, probe then rewrite source_language. stop=True means the job already failed."""
    if prompt_language(request.source_language) != "auto":
        return request, False
    update_status(job_id, stage="probe_language")
    if not report.get("stt_upload"):
        update_status(job_id, stage="upload_to_stt")
        report["stt_upload"] = upload_to_stt(audio_path, request)
        update_status(job_id, stage="probe_language")
    probe = probe_source_language(str(report["stt_upload"]["file_id"]), request)
    report["language_probe"] = probe
    detected = str(probe.get("language") or "").strip()
    if not probe.get("ok") or not detected:
        fail_subtitle_job(
            job_id, report, total_started, "language_probe",
            language_probe_error(str(probe.get("reason") or "undetected"), probe.get("detected_language")),
        )
        return request, True
    request = request.model_copy(update={"source_language": detected}) if hasattr(request, "model_copy") else request.copy(update={"source_language": detected})
    report["source_language"] = detected
    report["detected_language"] = detected
    return request, False


def finish_recognition(job_id: str, stt_submit: dict[str, Any], request: SubtitleJobRequest, report: dict[str, Any],
                       srt_path: Path) -> bool:
    """Wait for the STT job and record its report; if it passes the production gate, save its SRT to srt_path."""
    update_status(job_id, stage="stt", stt_job_id=stt_submit.get("job_id"))
    report["stt_status"] = poll_stt_job(job_id, stt_submit, request)

    stt_report = get_stt_json(str(stt_submit["report_url"]), request)
    write_json(job_dir(job_id) / "stt.report.json", stt_report)
    passed, gate = gate_passed(stt_report)
    report["stt"] = {
        "job_id": stt_submit.get("job_id"),
        "status": stt_report.get("status"),
        "gate_passed": passed,
        "production_gate": gate,
        # chunking summary incl. which segmenter actually ran (vad, or silence after a VAD fallback)
        "audio": stt_report.get("audio"),
        "timings_s": stt_report.get("timings_s"),
        "problem_summary": stt_report.get("problem_summary"),
        "chunk_coverage": stt_report.get("chunk_coverage")
        or (stt_report.get("problem_summary") or {}).get("chunk_coverage"),
        "hardware_summary": stt_report.get("hardware_summary"),
    }
    if passed:
        srt_path.write_bytes(get_stt_bytes(str(stt_submit["srt_url"]), request))
    return passed


def matched_chars(text: str, other: str) -> int:
    return sum(block.size for block in difflib.SequenceMatcher(None, text, other, autojunk=False).get_matching_blocks())


def fill_gaps(job_id: str, cues: list[Cue], stt_submit: dict[str, Any], request: SubtitleJobRequest,
              report: dict[str, Any]) -> tuple[list[Cue], dict[str, Any]]:
    """Add the recognized speech that no subtitle covers. Kept recognized cues are trimmed to the gaps between
    subtitles and keep their recognized text and timing; the subtitles stay as they are."""
    info: dict[str, Any] = {"status": "skipped"}
    started = time.perf_counter()
    try:
        recognized_path = job_dir(job_id) / "recognition.srt"
        if not finish_recognition(job_id, stt_submit, request, report, recognized_path):
            info["reason"] = "recognition did not pass the production gate"
            return cues, info
        recognized = [cue for cue in parse_srt(recognized_path) if cue.text]
    except Exception as exc:
        info.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:500])
        return cues, info
    finally:
        info["elapsed_s"] = elapsed(started)

    script = LANGUAGE_SCRIPTS.get(base_language(request.source_language))
    spans = [(srt_ms(cue.start), srt_ms(cue.end)) for cue in cues]
    added: list[Cue] = []
    dropped: Counter = Counter()
    candidates: list[Cue] = []
    for cue in recognized:
        key = text_key(cue.text)
        if not key or set(key) <= INTERJECTIONS:
            dropped["interjections only"] += 1
        elif script and not script.search(cue.text):
            dropped["not in the source language"] += 1
        else:
            candidates.append(cue)
    # Whether it is speech the subtitles already have is judged a sentence at a time (recognition cuts a cue per
    # clause): a short clause shares characters with a neighbouring subtitle by chance far more often than its
    # sentence does.
    kept: list[tuple[int, int, str, list[Cue]]] = []
    for sentence in recognized_sentences(candidates):
        start, end = srt_ms(sentence[0].start), srt_ms(sentence[-1].end)
        key = text_key("".join(cue.text for cue in sentence))
        covered = sum(max(0, min(end, e) - max(start, s)) for s, e in spans) / max(1, end - start)
        nearby = text_key("".join(c.text for c, (s, e) in zip(cues, spans) if e > start - FILL_NEAR_MS and s < end + FILL_NEAR_MS))
        if covered >= FILL_MAX_COVERED:
            dropped["inside subtitle time"] += len(sentence)
            continue
        if matched_chars(key, nearby) >= FILL_MAX_SIMILAR * len(key):
            dropped["repeats a subtitle"] += len(sentence)
            continue
        kept.append((start, end, key, sentence))
    # A word or two that nobody subtitled, with nothing said around it, is far more often a breath or a moan heard as
    # a word than a line the subtitles left out; a reply next to other lines is kept.
    context = spans + [(start, end) for start, end, key, _ in kept if len(key) > FILL_ALONE_CHARS]
    for start, end, key, sentence in kept:
        if len(key) <= FILL_ALONE_CHARS and not any(s - end <= FILL_ALONE_MS and start - e <= FILL_ALONE_MS for s, e in context):
            dropped["a word or two on its own"] += len(sentence)
            continue
        for cue in sentence:
            start, end = srt_ms(cue.start), srt_ms(cue.end)
            for s, e in spans:
                if s < end and e > start:
                    start, end = (e, end) if s <= start else (start, s)
            if end - start < FILL_MIN_MS:
                dropped["too short between subtitles"] += 1
            else:
                added.append(Cue(0, srt_time(start), srt_time(end), cue.text))
    merged = sorted(cues + added, key=lambda cue: srt_ms(cue.start))
    info.update({
        "status": "filled", "recognized_cues": len(recognized), "added": len(added), "dropped": dict(dropped),
        "added_cues": [[srt_ms(cue.start), cue.text] for cue in added][:50],
    })
    return [replace(cue, index=index) for index, cue in enumerate(merged, 1)], info


def recognized_sentences(cues: list[Cue]) -> list[list[Cue]]:
    """Recognized cues grouped into sentences: a cue ending in a comma (or in no punctuation) runs on into the next one
    when that starts within FILL_SENTENCE_GAP_MS."""
    sentences: list[list[Cue]] = []
    for cue in cues:
        if sentences:
            last = sentences[-1][-1]
            ends_clause = last.text.rstrip()[-1:] not in SENTENCE_END_CHARS
            if ends_clause and srt_ms(cue.start) - srt_ms(last.end) <= FILL_SENTENCE_GAP_MS:
                sentences[-1].append(cue)
                continue
        sentences.append([cue])
    return sentences


def gate_passed(report: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    gate = report.get("production_gate")
    if isinstance(gate, dict) and "passed" in gate:
        return bool(gate.get("passed")), gate
    problem = report.get("problem_summary") if isinstance(report.get("problem_summary"), dict) else {}
    passed = (
        report.get("status") == "completed"
        and int(problem.get("failed_chunk_count") or 0) == 0
        and int(problem.get("missing_chunk_count") or 0) == 0
        and int(problem.get("incomplete_chunk_coverage_count") or 0) == 0
    )
    return passed, {"passed": passed, "warnings": ["production_gate_missing"], "reasons": [] if passed else ["stt_failed"]}


def join_cue_lines(lines: list[str]) -> str:
    """Lines of a cue someone wrote: a break between two Chinese or Japanese characters (or their punctuation) is only
    where the line wrapped, so they join with nothing between them; any other break joins with a space."""
    text = ""
    for line in lines:
        line = SUBTITLE_MARKUP.sub("", line).strip()
        if text and line and not (wide_char(text[-1]) and wide_char(line[0])):
            text += " "
        text += line
    return text


def wide_char(char: str) -> bool:
    code = ord(char)
    return is_cjk(char) or 0x3000 <= code <= 0x30FF or 0xFF00 <= code <= 0xFFEF


def parse_srt(path: Path, join_lines: Any = " ".join) -> list[Cue]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    blocks = re.split(r"\n\s*\n", text)
    cues: list[Cue] = []
    for block in blocks:
        lines = [line.rstrip() for line in block.splitlines() if line.strip()]
        if len(lines) < 3 or "-->" not in lines[1]:
            continue
        try:
            index = int(lines[0])
        except ValueError:
            continue
        start, end = [part.strip() for part in lines[1].split("-->", 1)]
        cues.append(Cue(index=index, start=start, end=end, text=join_lines(lines[2:]).strip()))
    return cues


def write_srt(path: Path, cues: list[Cue], texts: dict[int, str]) -> None:
    lines: list[str] = []
    for out_index, cue in enumerate(cues, start=1):
        lines.append(str(out_index))
        lines.append(f"{cue.start} --> {cue.end}")
        lines.append(texts.get(cue.index, "").strip() or cue.text)
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def tagged_source(cues: list[Cue]) -> str:
    return "\n".join(f'<sn id="{cue.index}">{html.escape(cue.text, quote=False)}</sn>' for cue in cues)


def language_name(language: str) -> str:
    return TARGET_NAMES.get(language, language)


# Japanese speech-level rules appended when translating into ja (male speakers, です/ます consistency).
JA_STYLE_RULES = (
    "Japanese speech level: "
    "A male speaker must not use feminine sentence endings (のよ, わよ, かしら, だわ, のね as a feminine ending). "
    "When the reference gives a register (敬语 / 常体 / です・ます / plain), keep that level for every line "
    "of the same speaker to the same listener; do not switch between です/ます and plain form across those lines. "
)


def build_prompt(source_language: str, target_language: str, cues: list[Cue], note: str = "") -> str:
    source_name = language_name(source_language)
    target_name = language_name(target_language)
    source = tagged_source(cues)
    lead = f"{note}\n\n" if note else ""
    ja_rules = JA_STYLE_RULES if base_language(target_language) == "ja" else ""
    if target_language in {"zh-CN", "zh-TW"}:
        return (
            f"将以下<source></source>之间的{source_name}字幕翻译为{target_name}。"
            "只输出翻译后的结果，不要额外解释。"
            "必须保留每一个<sn id=\"N\"></sn>标签和相同的 id，不要合并、删除或新增编号。"
            "每个编号只翻译该条原文，不要写成上一条或下一条的意思。"
            "原文是问句的，译文也必须是问句，不要改成陈述句。"
            "必须保留原文中的数字、金额和否定。"
            "输出格式为：<target><sn id=\"N\">译文</sn></target>\n\n"
            f"{lead}"
            f"<source>\n{source}\n</source>"
        )
    return (
        f"Translate the {source_name} subtitles between <source> and </source> into {target_name}. "
        "Output only the translation, with no explanation. "
        "Preserve every <sn id=\"N\">...</sn> tag with the same id. "
        "Do not merge, delete, or add subtitle ids. "
        "Translate only the source inside each id, never the previous or the next subtitle. "
        "If a line is a question, translate it as a question. Do not turn it into a statement. "
        "Keep every number, amount, and negation from the source. "
        f"{ja_rules}"
        "Output format: <target><sn id=\"N\">translated text</sn></target>.\n\n"
        f"{lead}"
        f"<source>\n{source}\n</source>"
    )


def parse_tagged_output(output: str) -> dict[int, str]:
    # 匹配 <sn id=xxx>，内容读到 </sn> / <sn / </target> 任意一个就截止；
    # 译成日文时模型偶尔把 "> 写成 」（<sn id="2」…），也认
    pattern = re.compile(
        r"<sn\s+id=[\"']?(\d+)(?:[\"']?\s*>|」)(.*?)(?=</sn>|<sn|</target>)",
        flags=re.S | re.I
    )
    matches = pattern.findall(output)
    translations: dict[int, str] = {}
    for raw_id, text in matches:
        try:
            cue_id = int(raw_id)
        except ValueError:
            continue
        clean_text = re.sub(r"\s+", " ", html.unescape(text)).strip()
        translations[cue_id] = clean_text
    return translations


def contains_japanese_kana(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff]", text))


def chunk_cues(cues: list[Cue], *, max_cues: int, max_chars: int) -> list[list[Cue]]:
    chunks: list[list[Cue]] = []
    current: list[Cue] = []
    current_chars = 0
    for cue in cues:
        cue_chars = len(cue.text)
        if current and (len(current) >= max_cues or current_chars + cue_chars > max_chars):
            chunks.append(current)
            current = []
            current_chars = 0
        current.append(cue)
        current_chars += cue_chars
    if current:
        chunks.append(current)
    return chunks


def post_mt(prompt: str, request: SubtitleJobRequest) -> tuple[dict[str, Any], float]:
    session = http_session()
    payload = {
        "model": TRANSLATION_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_gpu": request.num_gpu,
            "num_ctx": request.num_ctx,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.6,
            "repeat_penalty": 1.05,
            "num_predict": request.num_predict,
        },
        "keep_alive": request.keep_alive,
    }
    started = time.perf_counter()
    with model_stats.call(MT_MODEL_NAME):
        response = session.post(f"{MT_BASE_URL}/api/generate", json=payload, timeout=request.translation_timeout_s)
        raise_for_status(response)
    return response.json(), time.perf_counter() - started


def translate_block_once(
    source_language: str,
    target_language: str,
    cues: list[Cue],
    request: SubtitleJobRequest,
    *,
    block_id: str,
    attempt: int,
) -> tuple[dict[int, str], dict[str, Any]]:
    prompt = build_prompt(source_language, target_language, cues)
    data, wall_s = post_mt(prompt, request)
    output = str(data.get("response") or "").strip()
    translations = parse_tagged_output(output)
    expected_ids = [cue.index for cue in cues]
    missing = [cue_id for cue_id in expected_ids if cue_id not in translations]
    empty = [cue_id for cue_id in expected_ids if not translations.get(cue_id, "").strip()]
    japanese_leak = [
        cue_id
        for cue_id in expected_ids
        if source_language == "ja" and target_language != "ja" and contains_japanese_kana(translations.get(cue_id, ""))
    ]
    stats = {
        "target_language": target_language,
        "block_id": block_id,
        "attempt": attempt,
        "cue_start": expected_ids[0],
        "cue_end": expected_ids[-1],
        "cue_count": len(cues),
        "wall_s": round(wall_s, 3),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
        "load_duration_s": round((data.get("load_duration") or 0) / 1e9, 3),
        "prompt_eval_duration_s": round((data.get("prompt_eval_duration") or 0) / 1e9, 3),
        "eval_duration_s": round((data.get("eval_duration") or 0) / 1e9, 3),
        "total_duration_s": round((data.get("total_duration") or 0) / 1e9, 3),
        "parsed_count": len(translations),
        "missing_count": len(missing),
        "empty_count": len(empty),
        "japanese_leak_count": len(japanese_leak),
        "missing_ids": missing[:50],
        "empty_ids": empty[:50],
        "japanese_leak_ids": japanese_leak[:50],
        "done_reason": data.get("done_reason"),
    }
    return translations, stats


def block_ok(stats: dict[str, Any]) -> bool:
    return (
        int(stats.get("missing_count") or 0) == 0
        and int(stats.get("empty_count") or 0) == 0
        and int(stats.get("japanese_leak_count") or 0) == 0
    )


def _block_cue_failed(cue: Cue, text: str, source_language: str, target_language: str) -> bool:
    if not (text or "").strip():
        return True
    return source_language == "ja" and target_language != "ja" and contains_japanese_kana(text)


def translate_block_with_recovery(
    source_language: str,
    target_language: str,
    cues: list[Cue],
    request: SubtitleJobRequest,
    *,
    block_id: str,
    events: list[dict[str, Any]],
    retry_missing: bool = True,
) -> dict[int, str]:
    """Send the block once, then only lines still missing, then split in parallel if needed."""
    if not cues:
        return {}

    def send(part: list[Cue], attempt: Any) -> dict[int, str]:
        translations, stats = translate_block_once(
            source_language, target_language, part, request, block_id=block_id, attempt=attempt,
        )
        stats["recovered_by_split"] = False
        events.append(stats)
        return translations

    last_translations = send(cues, 1)
    failed = [cue for cue in cues if _block_cue_failed(cue, last_translations.get(cue.index, ""),
                                                       source_language, target_language)]
    if not failed:
        return last_translations

    # One extra try of the lines that failed, not the whole block. A one-line block still gets that try;
    # a larger block whose every line failed goes on to split/solo so the same prompt is not sent again.
    if retry_missing and request.translation_retries >= 1 and (failed != cues or len(cues) == 1):
        again = send(failed, 2)
        for cue in failed:
            text = again.get(cue.index, "")
            if not _block_cue_failed(cue, text, source_language, target_language):
                last_translations[cue.index] = text
        failed = [cue for cue in cues if _block_cue_failed(cue, last_translations.get(cue.index, ""),
                                                           source_language, target_language)]
        if not failed:
            return last_translations

    if len(cues) > request.min_split_cues:
        events[-1]["recovered_by_split"] = True
        middle = len(cues) // 2

        def run_half(part: list[Cue], suffix: str) -> tuple[dict[int, str], list[dict[str, Any]]]:
            local: list[dict[str, Any]] = []
            result = translate_block_with_recovery(
                source_language, target_language, part, request,
                block_id=block_id + suffix, events=local,
            )
            return result, local

        halves = run_parallel([
            lambda: run_half(cues[:middle], "a"),
            lambda: run_half(cues[middle:], "b"),
        ])
        merged: dict[int, str] = {}
        for result, local in halves:
            merged.update(result)
            events.extend(local)
        return merged
    if len(cues) > 1:
        # Too small to split: a line still left out or empty goes to the model on its own.
        # retry_missing=False: the missing-only try above already covered that line.
        for cue in failed:
            local: list[dict[str, Any]] = []
            alone = translate_block_with_recovery(
                source_language, target_language, [cue], request,
                block_id=f"{block_id}-{cue.index}", events=local, retry_missing=False,
            )
            events.extend(local)
            if not _block_cue_failed(cue, alone.get(cue.index, ""), source_language, target_language):
                last_translations[cue.index] = alone[cue.index]
    return last_translations


def translate_language(
    job_id: str,
    source_language: str,
    target_language: str,
    cues: list[Cue],
    request: SubtitleJobRequest,
    on_block: Any = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    target_path = srt_dir(job_id) / f"{target_language}.srt"
    if target_language == source_language:
        write_srt(target_path, cues, {cue.index: cue.text for cue in cues})
        return {
            "status": "completed",
            "skipped": True,
            "reason": "target_language_equals_source_language",
            "target_language": target_language,
            "cue_count": len(cues),
            "total_translation_s": elapsed(started),
            "srt_url": public_url(f"/v1/subtitle/jobs/{job_id}/srt/{target_language}"),
        }

    chunks = chunk_cues(cues, max_cues=request.translate_max_cues, max_chars=request.translate_max_chars)
    events: list[dict[str, Any]] = []
    translations: dict[int, str] = {}
    gather_lock = threading.Lock()

    def run_chunk(index: int, chunk: list[Cue]) -> None:
        local_events: list[dict[str, Any]] = []
        block_translations = translate_block_with_recovery(
            source_language,
            target_language,
            chunk,
            request,
            block_id=f"{index:04d}",
            events=local_events,
        )
        with gather_lock:
            translations.update(block_translations)
            events.extend(local_events)
        if on_block:
            on_block()

    run_parallel([lambda i=index, c=chunk: run_chunk(i, c) for index, chunk in enumerate(chunks, start=1)])

    write_srt(target_path, cues, translations)
    events_path = job_dir(job_id) / f"translation.{target_language}.events.jsonl"
    events_path.write_text("\n".join(json.dumps(event, ensure_ascii=False) for event in events) + "\n", encoding="utf-8")
    missing = [cue.index for cue in cues if cue.index not in translations]
    empty = [cue.index for cue in cues if not translations.get(cue.index, "").strip()]
    japanese_leak = [
        cue.index
        for cue in cues
        if source_language == "ja" and target_language != "ja" and contains_japanese_kana(translations.get(cue.index, ""))
    ]
    total_eval_count = sum(int(event.get("eval_count") or 0) for event in events)
    total_eval_duration_s = sum(float(event.get("eval_duration_s") or 0.0) for event in events)
    status = "completed" if not missing and not empty and not japanese_leak else "partial"
    return {
        "status": status,
        "skipped": False,
        "target_language": target_language,
        "cue_count": len(cues),
        "initial_block_count": len(chunks),
        "request_count": len(events),
        "retry_or_split_extra_requests": max(0, len(events) - len(chunks)),
        "total_translation_s": elapsed(started),
        "eval_tokens_per_s": round(total_eval_count / total_eval_duration_s, 2) if total_eval_duration_s > 0 else None,
        "missing_count": len(missing),
        "empty_count": len(empty),
        "japanese_leak_count": len(japanese_leak),
        "missing_ids": missing[:100],
        "empty_ids": empty[:100],
        "japanese_leak_ids": japanese_leak[:100],
        "events_path": str(events_path),
        "srt_url": public_url(f"/v1/subtitle/jobs/{job_id}/srt/{target_language}"),
    }


def translate_job_languages(job_id: str, request: SubtitleJobRequest, cues: list[Cue]) -> dict[str, Any]:
    """Translate a subtitle job's cues into every target language; languages and blocks overlap."""
    blocks_total = 0
    for target_language in request.target_languages:
        if target_language == request.source_language:
            continue
        blocks_total += len(chunk_cues(
            cues, max_cues=request.translate_max_cues, max_chars=request.translate_max_chars
        ))
    blocks_done = 0
    languages_done = 0
    progress_lock = threading.Lock()
    translations: dict[str, Any] = {}

    def on_block(language: str) -> None:
        nonlocal blocks_done
        with progress_lock:
            blocks_done += 1
            update_status(
                job_id,
                stage="translate",
                current_target_language=language,
                blocks_done=blocks_done,
                blocks_total=blocks_total,
                languages_done=languages_done,
                translation_total_languages=len(request.target_languages),
            )

    def run_language(target_language: str) -> None:
        nonlocal languages_done
        result = translate_language(
            job_id, request.source_language, target_language, cues, request,
            on_block=lambda language=target_language: on_block(language),
        )
        with progress_lock:
            translations[target_language] = result
            languages_done += 1
            update_status(
                job_id,
                stage="translate",
                completed_target_languages=languages_done,
                languages_done=languages_done,
                translation_total_languages=len(request.target_languages),
                blocks_done=blocks_done,
                blocks_total=blocks_total,
            )

    update_status(
        job_id,
        stage="translate",
        translation_total_languages=len(request.target_languages),
        languages_done=0,
        blocks_done=0,
        blocks_total=blocks_total,
    )
    run_in_threads([lambda language=language: run_language(language) for language in request.target_languages])
    return translations


# ---- translation jobs: cues cut elsewhere, translated one for one (no cue added, split or merged) ----


def prompt_language(language: str) -> str:
    key = (language or "").strip()
    if key.lower() == "auto":
        return "auto"
    return LANGUAGE_ALIASES.get(key, key)


def translation_dir(job_id: str) -> Path:
    return TRANSLATION_JOB_ROOT / job_id


def translation_status_path(job_id: str) -> Path:
    return translation_dir(job_id) / "status.json"


def write_json_atomic(path: Path, payload: Any) -> None:
    # The status file is polled while the job rewrites it; a rename never shows a poller half a file.
    tmp = path.with_name(path.name + ".tmp")
    write_json(tmp, payload)
    os.replace(tmp, path)


def translation_request_error(request: TranslationJobRequest) -> str:
    if request.job_id is not None and not re.fullmatch(r"[0-9a-f]{32}", request.job_id):
        return "job_id must be 32 lowercase hex digits"
    source = prompt_language(request.source_language)
    if source not in TARGET_NAMES:
        return f"unsupported source_language: {request.source_language}"
    if not request.target_languages:
        return "target_languages must not be empty"
    unsupported = [
        language
        for language in request.target_languages
        if prompt_language(language) not in TARGET_NAMES or prompt_language(language) == source
    ]
    if unsupported:
        return f"unsupported target_languages: {unsupported}"
    if len(set(request.target_languages)) < len(request.target_languages):
        return "target_languages has duplicates"
    if not request.items:
        return "items must not be empty"
    if len(request.items) > TRANSLATION_MAX_ITEMS:
        return f"at most {TRANSLATION_MAX_ITEMS} items"
    seen: set[str] = set()
    for index, item in enumerate(request.items):
        if not item.id:
            return f"items[{index}]: id is empty"
        if item.id in seen:
            return f"items[{index}]: duplicate id {item.id!r}"
        seen.add(item.id)
        if not item.text.strip():
            return f"items[{index}] id={item.id!r}: text is empty"
        if any(limit <= 0 for limit in item.max_chars.values()):
            return f"items[{index}] id={item.id!r}: max_chars must be positive"
        if request.fit_duration and (item.start_ms is None or item.end_ms is None):
            return f"items[{index}] id={item.id!r}: fit_duration needs start_ms and end_ms"
        if item.start_ms is not None and item.end_ms is not None and not 0 <= item.start_ms < item.end_ms:
            return f"items[{index}] id={item.id!r}: start_ms must be at least 0 and before end_ms"
    if all(item.context for item in request.items):
        return "every item is context: nothing to translate"
    for language, rates in request.speech_rates.items():
        if language not in request.target_languages:
            return f"speech_rates: {language!r} is not one of target_languages"
        for speaker, rate in rates.items():
            if rate.ms_per_char is not None and not 1 <= rate.ms_per_char <= SPEECH_MAX_MS_PER_CHAR:
                return f"speech_rates.{language}.{speaker}: ms_per_char must be 1 to {SPEECH_MAX_MS_PER_CHAR}"
            if not 0 <= rate.fixed_ms <= SPEECH_MAX_FIXED_MS:
                return f"speech_rates.{language}.{speaker}: fixed_ms must be 0 to {SPEECH_MAX_FIXED_MS}"
    for index, term in enumerate(request.glossary):
        if not term.source.strip():
            return f"glossary[{index}]: source is empty"
        if term.type and term.type not in GLOSSARY_TYPES:
            return f"glossary[{index}]: unsupported type {term.type!r} (one of {', '.join(GLOSSARY_TYPES)})"
    for index, relation in enumerate(request.reference.relations):
        if not relation.speaker_id.strip():
            return f"reference.relations[{index}]: speaker_id is empty"
    return ""


# Numbers and negation that a translation must keep (caller-reported fatal misses).
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_NUM_RE = re.compile(r"[零〇一二三四五六七八九十百千万亿两]+")
_ARABIC_RE = re.compile(r"\d[\d,]*")
_YI_PHRASES = ("一点儿", "一会儿", "一方面", "一起", "一下", "一样", "一些", "一点", "一路", "一定", "一般", "一直", "一种", "一生", "一早")
_NEG_FIXED = ("不过", "没关系", "不错", "不久", "不同", "不客气", "不要紧", "非常", "非洲",
              "对不起", "不好意思", "了不起", "不得了")
_CN_DIGIT_CHAR = set("零〇一二三四五六七八九两")
_EN_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_EN_SMALL = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_EN_SCALES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_EN_HEAD = {"hundred", *_EN_SCALES}
_EN_ORDINAL = {"first": 1, "second": 2, "third": 3, "sixth": 6, "eighth": 8}
_MAGNITUDE = {"千": 1_000, "万": 10_000, "亿": 100_000_000}
_MAG_RE = re.compile(r"(\d[\d,]*)\s*([千万亿])")
_EN_NEG_RE = re.compile(
    r"\b(?:not|no|never|nothing|nobody|none|nor|without|cannot)\b|n['’]t\b",
    re.I,
)
_SOURCE_CLAUSE_SPLIT = re.compile(r"[，,；;。！？!?、]+")
_EN_CLAUSE_SPLIT = re.compile(r"[;；。！？!?]+")
_EN_LIST_SPLIT = re.compile(r",|\bor\b", re.I)
_EN_NEW_SUBJECT = re.compile(r"(?i)(?:he|she|it|they|we|i|you|this|that)\b")
_JA_NEG_RE = re.compile(r"ない|ません|ず|ぬ|なく|無|不|非|未|じゃない|ではない")
_SOURCE_NEG_RE = re.compile(r"[不没别未无非莫勿]")


def _cn_to_int(text: str) -> Optional[int]:
    total = section = number = 0
    for char in text.replace("两", "二"):
        if char in _CN_DIGITS:
            number = _CN_DIGITS[char]
        elif char == "十":
            section += (number or 1) * 10
            number = 0
        elif char == "百":
            section += (number or 1) * 100
            number = 0
        elif char == "千":
            section += (number or 1) * 1000
            number = 0
        elif char == "万":
            total += (section + number) * 10_000
            section = number = 0
        elif char == "亿":
            total += (section + number) * 100_000_000
            section = number = 0
        else:
            return None
    value = total + section + number
    return value if value or text in {"零", "〇"} else None


def _masked_for_numbers(text: str) -> str:
    masked = text
    for phrase in _YI_PHRASES:
        masked = masked.replace(phrase, "　" * len(phrase))
    return masked


def _cn_number_counts(text: str, start: int, end: int) -> bool:
    """A Chinese numeral run is a quantity (二十万、第六) not a one-character line label (三。)."""
    token = text[start:end]
    if any(char in token for char in "十百千万亿"):
        return True
    if start > 0 and text[start - 1] == "第":
        return True
    if end < len(text) and text[end] in "个次岁年块元人天%％":
        return True
    return len(token) >= 2 and any(char in _CN_DIGITS or char == "两" for char in token)


def _normalize_numerals(text: str) -> str:
    """Traditional magnitude characters count as the simplified ones the parsers know."""
    return text.replace("億", "亿").replace("萬", "万").replace("兩", "两")


def _digit_code(token: str) -> Optional[str]:
    """Digits read one by one, not as a quantity. 四四零 is 440, 零四 is 04, 零零零 is 000.

    A 十/百/千/万/亿 in the token is a quantity (二十四, 十万) and is left to _cn_to_int.
    """
    if len(token) < 2 or any(char in "十百千万亿" for char in token):
        return None
    if any(char not in _CN_DIGIT_CHAR for char in token):
        return None
    return "".join(str(_CN_DIGITS[char]) for char in token)


def source_number_spans(text: str) -> list[tuple[str, str]]:
    """(surface, canonical) of numbers the source line asks a translation to keep, in order."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    masked = _masked_for_numbers(_normalize_numerals(text))

    def add(surface: str, value: str) -> None:
        if value not in seen:
            seen.add(value)
            found.append((surface, value))

    for match in _ARABIC_RE.finditer(masked):
        add(match.group(), str(int(match.group().replace(",", ""))))
    for match in _CN_NUM_RE.finditer(masked):
        if not _cn_number_counts(masked, match.start(), match.end()):
            continue
        token = match.group()
        code = _digit_code(token)
        if code is not None:
            add(token, code)
            continue
        parsed = _cn_to_int(token)
        if parsed is not None:
            add(token, str(parsed))
    return found


def source_numbers(text: str) -> list[str]:
    """Canonical decimal strings of numbers the source line asks a translation to keep."""
    return [value for _, value in source_number_spans(text)]


def _english_number_values(text: str) -> set[str]:
    """Values named in English. two hundred thousand is 200000; four four zero is the digits 440; ten is 10."""
    words = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    found: set[str] = set()
    for word in words:
        if word in _EN_ORDINAL:
            found.add(str(_EN_ORDINAL[word]))
    index = 0
    while index < len(words):
        word = words[index]
        if word in _EN_DIGIT:
            end = index + 1
            while end < len(words) and words[end] in _EN_DIGIT:
                end += 1
            if end - index >= 2:
                found.add("".join(_EN_DIGIT[item] for item in words[index:end]))
                index = end
                continue
        starts = word in _EN_SMALL or word == "hundred" or word in _EN_SCALES or (
            word == "a" and index + 1 < len(words) and words[index + 1] in _EN_HEAD
        )
        if not starts:
            index += 1
            continue
        total = current = 0
        saw_zero = False
        while index < len(words):
            word = words[index]
            if word == "and":
                index += 1
                continue
            if word == "a" and current == 0 and total == 0 and index + 1 < len(words) and words[index + 1] in _EN_HEAD:
                current = 1
                index += 1
                continue
            if word in _EN_SMALL:
                saw_zero = saw_zero or word == "zero"
                current += _EN_SMALL[word]
                index += 1
                continue
            if word == "hundred":
                current = (current or 1) * 100
                index += 1
                continue
            if word in _EN_SCALES:
                current = (current or 1) * _EN_SCALES[word]
                total += current
                current = 0
                index += 1
                continue
            break
        value = total + current
        if value or saw_zero:
            found.add(str(value))
    return found


def _translation_numbers(text: str, target_language: str) -> set[str]:
    found: set[str] = set()
    normalized = _normalize_numerals(text)
    for match in _ARABIC_RE.finditer(normalized):
        found.add(str(int(match.group().replace(",", ""))))
    for match in _MAG_RE.finditer(normalized):
        found.add(str(int(match.group(1).replace(",", "")) * _MAGNITUDE[match.group(2)]))
    for match in _CN_NUM_RE.finditer(normalized):
        code = _digit_code(match.group())
        if code is not None:
            found.add(code)
            continue
        parsed = _cn_to_int(match.group())
        if parsed is not None:
            found.add(str(parsed))
    if base_language(prompt_language(target_language)) == "en":
        found.update(_english_number_values(normalized))
    return found


def number_misses(source: str, translation: str, target_language: str) -> list[str]:
    """Source numbers that do not appear in the translation (arabic, English words, or CJK numerals)."""
    have = _translation_numbers(translation, target_language)
    return [number for number in source_numbers(source) if number not in have]


_NUMBER_GAP = re.compile(r"\s*(?:or|to|、|，|,|或|到)\s*", re.I)


def _english_number_spans(text: str) -> list[tuple[int, int, set[str]]]:
    """(start, end, values) of English number phrases, in the same reading as _english_number_values."""
    matches = list(re.finditer(r"[A-Za-z]+", text))
    words = [match.group().lower() for match in matches]
    spans: list[tuple[int, int, set[str]]] = []
    for index, word in enumerate(words):
        if word in _EN_ORDINAL:
            spans.append((matches[index].start(), matches[index].end(), {str(_EN_ORDINAL[word])}))
    index = 0
    while index < len(words):
        word = words[index]
        if word in _EN_DIGIT:
            end = index + 1
            while end < len(words) and words[end] in _EN_DIGIT:
                end += 1
            if end - index >= 2:
                spans.append((
                    matches[index].start(), matches[end - 1].end(),
                    {"".join(_EN_DIGIT[item] for item in words[index:end])},
                ))
                index = end
                continue
        starts = word in _EN_SMALL or word == "hundred" or word in _EN_SCALES or (
            word == "a" and index + 1 < len(words) and words[index + 1] in _EN_HEAD
        )
        if not starts:
            index += 1
            continue
        start = index
        total = current = 0
        saw_zero = False
        while index < len(words):
            word = words[index]
            if word == "and":
                index += 1
                continue
            if word == "a" and current == 0 and total == 0 and index + 1 < len(words) and words[index + 1] in _EN_HEAD:
                current = 1
                index += 1
                continue
            if word in _EN_SMALL:
                saw_zero = saw_zero or word == "zero"
                current += _EN_SMALL[word]
                index += 1
                continue
            if word == "hundred":
                current = (current or 1) * 100
                index += 1
                continue
            if word in _EN_SCALES:
                current = (current or 1) * _EN_SCALES[word]
                total += current
                current = 0
                index += 1
                continue
            break
        value = total + current
        if value or saw_zero:
            spans.append((matches[start].start(), matches[index - 1].end(), {str(value)}))
    return spans


def _number_spans(text: str, target_language: str) -> list[tuple[int, int, set[str]]]:
    """Number phrases in a translation, longer spans winning when two cover the same characters."""
    normalized = _normalize_numerals(text)
    found: list[tuple[int, int, set[str]]] = []
    for match in _MAG_RE.finditer(normalized):
        found.append((match.start(), match.end(), {str(int(match.group(1).replace(",", "")) * _MAGNITUDE[match.group(2)])}))
    for match in _ARABIC_RE.finditer(normalized):
        found.append((match.start(), match.end(), {str(int(match.group().replace(",", "")))}))
    for match in _CN_NUM_RE.finditer(normalized):
        token = match.group()
        code = _digit_code(token)
        if code is not None:
            found.append((match.start(), match.end(), {code}))
            continue
        parsed = _cn_to_int(token)
        if parsed is not None:
            found.append((match.start(), match.end(), {str(parsed)}))
    if base_language(prompt_language(target_language)) == "en":
        found.extend(_english_number_spans(text))
    found.sort(key=lambda span: (span[1] - span[0]), reverse=True)
    kept: list[tuple[int, int, set[str]]] = []
    for start, end, values in found:
        if any(start >= have_start and end <= have_end for have_start, have_end, _ in kept):
            continue
        kept.append((start, end, values))
    kept.sort()
    return kept


def _merge_wrong_spans(text: str, spans: list[tuple[int, int, set[str]]]) -> list[tuple[int, int, set[str]]]:
    """three or four thousand, 三、四千: one misreading, not two numbers."""
    merged: list[tuple[int, int, set[str]]] = []
    for start, end, values in spans:
        if merged and _NUMBER_GAP.fullmatch(text[merged[-1][1]:start]):
            previous = merged[-1]
            merged[-1] = (previous[0], end, previous[2] | values)
            continue
        merged.append((start, end, values))
    return merged


def supply_missing_number(source: str, translation: str, target_language: str) -> str:
    """Write the one missing number over the one wrong number the line used instead.

    三两三千 comes back as three or four thousand, or 三两千. The retry still says that,
    so the digits go in where that wrong number was. A line that names no number at all is left
    alone and stays flagged: there is nowhere to put the digits without inventing a sentence.
    """
    misses = number_misses(source, translation, target_language)
    if len(misses) != 1 or not translation:
        return translation
    wanted = set(source_numbers(source))
    wrong = [
        span for span in _number_spans(translation, target_language)
        if span[2] and span[2].isdisjoint(wanted)
    ]
    wrong = _merge_wrong_spans(translation, wrong)
    if len(wrong) != 1:
        return translation
    start, end, _values = wrong[0]
    revised = translation[:start] + misses[0] + translation[end:]
    if number_misses(source, revised, target_language):
        return translation
    return revised


def _mask_fixed_negation(text: str) -> str:
    masked = text
    for phrase in _NEG_FIXED:
        masked = masked.replace(phrase, "")
    return masked


def source_has_negation(text: str) -> bool:
    return bool(_SOURCE_NEG_RE.search(_mask_fixed_negation(text)))


def source_negation_clauses(text: str) -> int:
    """Clauses that actually negate something. 还没长大 and 别小看 are two; 不过 is none."""
    parts = [part.strip() for part in _SOURCE_CLAUSE_SPLIT.split(_mask_fixed_negation(text)) if part.strip()]
    return sum(1 for part in parts if _SOURCE_NEG_RE.search(part))


def _english_negation_covers(text: str) -> int:
    """English negation markers. One Don't at the head of a bare list covers each item.

    Don't hit, scold, provoke, or speak covers four. He's grown; don't underestimate him does not:
    the clause before the semicolon has no negation, and he's independent is a new subject.
    """
    total = 0
    for clause in _EN_CLAUSE_SPLIT.split(text):
        clause = clause.strip()
        if not clause or not _EN_NEG_RE.search(clause):
            continue
        marks = _EN_NEG_RE.findall(clause)
        parts = [part.strip(" ,") for part in _EN_LIST_SPLIT.split(clause) if part.strip(" ,")]
        spread = (len(marks) == 1 and len(parts) > 1 and _EN_NEG_RE.search(parts[0])
                  and not any(_EN_NEW_SUBJECT.match(part) for part in parts[1:]))
        total += len(parts) if spread else len(marks)
    return total


def negation_miss(source: str, translation: str, target_language: str) -> bool:
    """True when a negated clause has no negation left in the translation.

    One don't does not stand in for two. 还没长大，别小看 translated as He's grown; don't underestimate
    him keeps 别 and drops 还没.
    """
    needed = source_negation_clauses(source)
    if needed == 0:
        return False
    target = base_language(prompt_language(target_language))
    if target == "ja":
        return not bool(_JA_NEG_RE.search(translation))
    if target == "zh":
        return source_negation_clauses(translation) < needed
    if target == "en":
        return _english_negation_covers(translation) < needed
    return False


def fidelity_prefix(chunk: list[Cue], target_language: str) -> str:
    """Numbers and negation the translation of this chunk has to keep, named up front.

    A bare "keep every number" is not enough: 二十四 comes back as 14, 四四零 as 4, 一万 as ten.
    The digits are written out, and a digit-by-digit code is called a code so it is not summed.
    """
    lines: list[str] = []
    for cue in chunk:
        for surface, number in source_number_spans(cue.text):
            if _digit_code(surface):
                line = (
                    f"数字 {number}（原文「{surface}」是逐字读的号码，必须写成阿拉伯数字 {number}，"
                    "不要拆开或改成别的数）"
                )
            else:
                line = (
                    f"数字 {number}（原文「{surface}」，必须写成阿拉伯数字 {number}，"
                    "不要改成别的数，不要省略）"
                )
            if line not in lines:
                lines.append(line)
        if source_has_negation(cue.text) and "这是一句否定句" not in lines:
            lines.append("这是一句否定句")
    return ("下面这些必须在译文里保留：\n" + "\n".join(lines) + "\n\n") if lines else ""


def _han_only(text: str) -> str:
    return "".join(char for char in text if is_cjk(char))


def copied_han(text: str, source_text: str, *, minimum: int = 2) -> bool:
    """Japanese written with only the source's Chinese characters and no kana. 直接撕票 is 你直接撕票。 with 你 dropped.

    A title of one or two characters (陛下) is not this: Japanese keeps those. Three or more is the source left in.
    """
    if contains_japanese_kana(text):
        return False
    han = _han_only(text)
    if len(han) < minimum:
        return False
    return han in _han_only(source_text)


def carries_source(source_language: str, target_language: str, source_text: str, text: str) -> bool:
    """The translation still carries the source: Chinese or Japanese script in a translation into a language not
    written with it, or, into Chinese or Japanese, a translation identical to the source. Japanese with no kana
    that is a run of the source's own characters counts too (直接撕票)."""
    if not text:
        return False
    source = base_language(prompt_language(source_language))
    target = base_language(prompt_language(target_language))
    if target == "ja" and source == "zh" and copied_han(text, source_text, minimum=3):
        return True
    if target in {"zh", "ja"} or source not in {"zh", "ja"}:
        return text.strip() == source_text.strip()
    return bool(HAN_CHARS.search(text)) or contains_japanese_kana(text)


# The translation model's own wording for terms to translate as given, put before the chunk prompt.
GLOSSARY_PROMPT = "参考下面的翻译：\n{lines}\n\n"


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


class GlossaryIndex:
    """Finds a request's glossary terms in source lines and checks translations for them. Forms are matched longest
    first, and a form inside a longer one that matched does not count: 仙子 in 上官仙子 belongs to that term."""

    def __init__(self, terms: list[GlossaryTerm]):
        self.terms = terms
        forms = {
            (form.strip(), number)
            for number, term in enumerate(terms)
            for form in [term.source, *term.aliases]
            if form.strip()
        }
        self.forms = sorted(forms, key=lambda pair: (-len(pair[0]), pair[1]))
        self.cache: dict[str, list[tuple[str, int]]] = {}

    def hits(self, text: str) -> list[tuple[str, int]]:
        """The forms in text, each with its term's number, in the order they appear."""
        if text in self.cache:
            return self.cache[text]
        taken = [False] * len(text)
        found: list[tuple[int, str, int]] = []
        for form, number in self.forms:
            start = text.find(form)
            while start != -1:
                end = start + len(form)
                if any(taken[start:end]):
                    start = text.find(form, start + 1)
                    continue
                taken[start:end] = [True] * len(form)
                found.append((start, form, number))
                start = text.find(form, end)
        self.cache[text] = [(form, number) for _, form, number in sorted(found)]
        return self.cache[text]

    def target(self, number: int, language: str) -> str:
        return self.terms[number].targets.get(language, "").strip()

    def prompt_prefix(self, texts: list[str], language: str) -> str:
        lines: list[str] = []
        for text in texts:
            for form, number in self.hits(text):
                target = self.target(number, language)
                line = f"{form} 翻译成 {target}"
                if target and line not in lines:
                    lines.append(line)
        return GLOSSARY_PROMPT.format(lines="\n".join(lines)) if lines else ""

    def misses(self, text: str, translation: str, language: str, *, retranslate_only: bool = False) -> list[int]:
        """The terms the source line uses whose translation into language the translation leaves out."""
        found = normalized(translation)
        missed: list[int] = []
        for _, number in self.hits(text):
            target = self.target(number, language)
            if not target or number in missed or (retranslate_only and not self.terms[number].retranslates()):
                continue
            if normalized(target) not in found:
                missed.append(number)
        return missed


# Put before the chunk prompt, ahead of the glossary: what the lines are said in, not to be translated.
REFERENCE_PROMPT = "参考下面的信息（只用来定称谓和语气，不用翻译）：\n{lines}\n\n"
# 有人物表时不能写「不用翻译」：整集一块二十句，模型会照原文的「他」译成 he。
REFERENCE_SCENE_PROMPT = "参考下面的信息（称谓、语气和人物代词都要照用；不要把这段话译进字幕）：\n{lines}\n\n"
# 整集按块送时，场景（人物表）已经每块都带上。有 scene 时补上这一句，本块每一句的代词都按场景里的性别来。
SCENE_PRONOUN = (
    "场景里写了人物的性别或代词时，这一块每一句的「他」「她」按场景里的那个人来译，"
    "不要照原文的「他」一律译成 he 或 she。上面的场景对这一块全部句子生效。"
)
# 日文：人物表或 relations 写了性别 / 语气时，补一句硬约束（与 JA_STYLE_RULES 呼应）。
SCENE_JA_STYLE = (
    "译成日文时：场景或关系里标了男性的说话人，不要用女性句尾（のよ、わよ、かしら、だわ）；"
    "同一说话人对同一听者，整块保持关系里写的语气（敬语/常体），不要一句です・ます、下一句常体。"
)


def relation_line(relation: Relation) -> str:
    speaker, listener = relation.speaker_id.strip(), relation.listener_id.strip()
    address, register = relation.address.strip(), relation.register_.strip()
    line = f"{speaker} 对 {listener} 说话" if listener else f"{speaker} 说话"
    if address:
        line += f"时称呼对方「{address}」"
    if register:
        line += f"，语气：{register}"
    return line + "。"


class ReferenceNotes:
    """A request's reference as it applies to a chunk: the scene, then for each speaker with a line in the chunk their
    relations and which lines are theirs. Like glossary terms, a speaker the chunk does not hear is left out."""

    def __init__(self, reference: Reference):
        self.scene = reference.scene.strip()
        self.relations: dict[str, list[str]] = {}
        for relation in reference.relations:
            lines = self.relations.setdefault(relation.speaker_id.strip(), [])
            line = relation_line(relation)
            if line not in lines:
                lines.append(line)

    def used(self, items: list[TranslationItem]) -> bool:
        """Whether any of it reaches the model: a scene, or a relation whose speaker has a line."""
        return bool(self.scene) or any(item.speaker.strip() in self.relations for item in items)

    def prompt_prefix(self, chunk: list[Cue], target_language: str = "") -> str:
        lines = [f"场景：{self.scene}"] if self.scene else []
        spoken: dict[str, list[int]] = {}
        for cue in chunk:
            if cue.speaker in self.relations:
                spoken.setdefault(cue.speaker, []).append(cue.index)
        for speaker, ids in spoken.items():
            lines.extend(self.relations[speaker])
            lines.append(f"id 为 {'、'.join(map(str, ids))} 的字幕是 {speaker} 说的。")
        if self.scene:
            lines.append(SCENE_PRONOUN)
        if base_language(target_language) == "ja" and (self.scene or spoken):
            lines.append(SCENE_JA_STYLE)
        if not lines:
            return ""
        template = REFERENCE_SCENE_PROMPT if self.scene else REFERENCE_PROMPT
        return template.format(lines="\n".join(lines))

    def pronoun_note(self, chunk: list[Cue]) -> str:
        """Repeat the character sheet next to every line that says 他 or 她.

        A sheet at the top of a twenty-line chunk is ignored. The same sheet beside the line is what a short
        batch was doing by accident.
        """
        if not self.scene:
            return ""
        ids = [str(cue.index) for cue in chunk if any(char in cue.text for char in "他她")]
        if not ids:
            return ""
        listed = "、".join(f"id {number}" for number in ids)
        return (
            f"下面这些字幕里的「他」「她」按人物表的性别译，不要照字面的「他」写成 he 或 she：{listed}。\n"
            f"人物表：{self.scene}"
        )


TRANSLATION_CALL_RETRY_S = 5.0


def post_translation(prompt: str) -> tuple[dict[str, Any], float]:
    for attempt in range(1, TRANSLATION_CALL_TRIES + 1):
        try:
            return post_mt(prompt, TRANSLATION_OPTIONS)
        except (requests.RequestException, RuntimeError):
            if attempt == TRANSLATION_CALL_TRIES:
                raise
            time.sleep(TRANSLATION_CALL_RETRY_S)
    raise AssertionError("unreachable")


def translate_chunk_once(
    source_language: str,
    target_language: str,
    chunk: list[Cue],
    wanted: set[int],
    *,
    block_id: str,
    attempt: Any,
    glossary: GlossaryIndex,
    reference: ReferenceNotes,
    note: str = "",
) -> tuple[dict[int, str], dict[str, Any]]:
    beside = "\n".join(part for part in (note, reference.pronoun_note(chunk)) if part)
    prompt = (
        fidelity_prefix(chunk, target_language)
        + reference.prompt_prefix(chunk, target_language)
        + glossary.prompt_prefix([cue.text for cue in chunk], target_language)
        + build_prompt(
            prompt_language(source_language), prompt_language(target_language), chunk,
            note=beside,
        )
    )
    data, wall_s = post_translation(prompt)
    ids = {cue.index for cue in chunk}
    # Only the chunk's own ids: an id the model made up must not overwrite a line of another chunk.
    output = parse_tagged_output(str(data.get("response") or ""))
    translations = {cue_id: text for cue_id, text in output.items() if cue_id in ids}
    missing = sorted(cue_id for cue_id in wanted if cue_id not in translations)
    empty = sorted(cue_id for cue_id in wanted if cue_id in translations and not translations[cue_id])
    stats = {
        "target_language": target_language,
        "block_id": block_id,
        "attempt": attempt,
        "cue_start": chunk[0].index,
        "cue_end": chunk[-1].index,
        "cue_count": len(chunk),
        "wanted_count": len(wanted),
        "wall_s": round(wall_s, 3),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
        "missing_ids": missing[:50],
        "empty_ids": empty[:50],
        "done_reason": data.get("done_reason"),
    }
    return translations, stats

def _term_targets(glossary: GlossaryIndex, source: str, language: str) -> set[str]:
    return {target for _, number in glossary.hits(source) if (target := glossary.target(number, language))}


def carries_neighbor(
    source: str,
    neighbor_source: str,
    translation: str,
    language: str,
    glossary: GlossaryIndex,
) -> bool:
    """The translation has the neighbor line's numbers or glossary targets, and is missing its own.

    A batch sometimes puts line N+1's meaning under id N while leaving the id in place. Numbers and
    terms are the part of that slide that can be seen without another model.
    """
    own_nums = set(source_numbers(source))
    other_nums = set(source_numbers(neighbor_source)) - own_nums
    own_only = own_nums - set(source_numbers(neighbor_source))
    have = _translation_numbers(translation, language)
    if other_nums and own_only and other_nums <= have and not (own_only <= have):
        return True
    own_terms = _term_targets(glossary, source, language)
    other_terms = _term_targets(glossary, neighbor_source, language) - own_terms
    own_only_terms = own_terms - _term_targets(glossary, neighbor_source, language)
    if not other_terms or not own_only_terms:
        return False
    found = normalized(translation)
    return all(normalized(term) in found for term in other_terms) and not all(
        normalized(term) in found for term in own_only_terms
    )


# (opener in the translation, source prefixes that would justify it). Japanese openers have no word boundary.
_SLIDE_OPENERS = (
    ("because", ("因为", "由于")),
    ("but", ("但", "可是", "然而", "不过")),
    ("however", ("但是", "然而", "不过", "但")),
    ("and", ("并", "而且", "并且")),
    ("or", ("或者", "还是")),
    ("so", ("所以", "于是", "因此")),
    ("then", ("然后", "接着")),
    ("でも", ("但", "可是", "然而", "不过")),
    ("しかし", ("但", "可是", "然而", "不过")),
    ("だから", ("所以", "于是", "因此")),
    ("なぜなら", ("因为", "由于")),
)
# Source opens with one of these, but the translation carries on in lowercase: that line took the next line's words.
_SOURCE_OPEN = (
    (("但", "可是", "然而", "不过"), ("but", "however", "でも", "しかし")),
    (("因为", "由于"), ("because", "なぜなら")),
    (("所以", "于是", "因此"), ("so", "だから")),
    (("而且", "并且"), ("and",)),
    (("然后", "接着"), ("then",)),
)


def _opens_with(translation: str, opener: str) -> bool:
    text = translation.strip()
    if opener.isascii():
        return bool(re.match(rf"{re.escape(opener)}\b", text, re.I))
    return text.startswith(opener)


def looks_slid(source: str, translation: str) -> bool:
    """The translation opens like the next sentence, and this source does not.

    A chunk sometimes slides every line one id forward. Numbers and glossary terms miss a slide that has
    neither; a line that starts with because or but, while its own source does not, is that slide.
    """
    src = source.strip()
    for opener, prefixes in _SLIDE_OPENERS:
        if _opens_with(translation, opener) and not src.startswith(prefixes):
            return True
    return False


def source_opening_lost(source: str, translation: str) -> bool:
    """The source starts with 但 or 因为, and the translation continues the previous sentence instead.

    "但同时，" coming back as "you are also lucky" is the line after a slide: its own opening is gone.
    A capitalised sentence that merely drops "But" is left alone.
    """
    text = translation.strip()
    if not text or not text[0].isascii() or not text[0].islower():
        return False
    src = source.strip()
    for prefixes, openers in _SOURCE_OPEN:
        if src.startswith(prefixes) and not any(_opens_with(text, opener) for opener in openers):
            return True
    return False


def _slide_hit(source: str, translation: str) -> bool:
    return looks_slid(source, translation) or source_opening_lost(source, translation)


# 我丢 / 我去 是吃惊的口头禅。旁边有「黑了」时，模型会把它译成上一句的「糟了」（やばい）。
_INTERJECTIONS = ("我丢", "我去", "我勒个去", "卧槽", "我靠", "天哪", "我的天", "妈呀", "哎呀", "好家伙")
_SITUATION = ("黑了", "完了", "糟了", "毁了", "完蛋")
_STOLEN_JA = ("やば", "ヤバ", "ヤバイ", "暗く", "終わ")
_STOLEN_EN = ("oh no", "it's over", "its over", "we're screwed", "we are screwed", "it's dark")


def _bare_line(text: str) -> str:
    return text.strip().strip("，。！？!?,.、… ")


def interjection_slip(source: str, translation: str, neighbors: list[str], language: str) -> bool:
    """A swear of surprise came back as the nearby「黑了 / 糟了」, not as the exclamation."""
    if _bare_line(source) not in _INTERJECTIONS:
        return False
    if not any(any(word in line for word in _SITUATION) for line in neighbors):
        return False
    found = translation.strip()
    if language.split("-")[0] == "ja":
        return any(token in found for token in _STOLEN_JA)
    if language.split("-")[0] == "en":
        lowered = found.lower()
        return any(token in lowered for token in _STOLEN_EN)
    return False


def interjection_ids(chunk: list[Cue], translations: dict[int, str], language: str) -> set[int]:
    """Ids whose exclamation was translated as a neighbor's bad news. The neighbor can sit two lines away."""
    cues = [cue for cue in chunk if translations.get(cue.index, "").strip()]
    found: set[int] = set()
    for index, cue in enumerate(cues):
        window = [other.text for other_index, other in enumerate(cues) if other_index != index and abs(other_index - index) <= 3]
        if interjection_slip(cue.text, translations[cue.index], window, language):
            found.add(cue.index)
    return found


def forced_interjection(source: str, language: str) -> str:
    """The exclamation to use when a second try still repeats the neighbor's「糟了」."""
    comma = source.strip().endswith(("，", ","))
    if language.split("-")[0] == "ja":
        return "うわっ、" if comma else "うわっ"
    if language.split("-")[0] == "en":
        return "Whoa," if comma else "Whoa"
    return ""


def interjection_note(source: str, neighbor: str) -> str:
    word = _bare_line(source)
    return (
        f"「{word}」是吃惊的口头禅，不是「{neighbor}」的意思。译成一声惊叫。\n"
        "日文用「うわっ」，不要用「やばい」「暗くなった」「終わった」。\n"
        "英文用 Whoa，不要用 oh no 或 it's over。"
    )


_EN_CONTENT_STOP = frozenset(
    "a an the of to and or you i me my your is are was were be been being do does did "
    "that this it in on for with how what they them their he she his her we our at as "
    "but if so not no from by all just there have has had will would can could".split()
)


def _source_grams(text: str) -> set[str]:
    """Character pairs of a Chinese source, so two wordings of one line still look alike."""
    chars = [char for char in text if is_cjk(char)]
    if len(chars) < 2:
        return set(chars)
    return {chars[index] + chars[index + 1] for index in range(len(chars) - 1)}


def _overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def _sources_alike(left: str, right: str) -> bool:
    shared = _source_grams(left) & _source_grams(right)
    return len(shared) >= 2 and _overlap(_source_grams(left), _source_grams(right)) >= 0.45


def _translation_pieces(text: str, language: str) -> set[str]:
    """Content words in English; character pairs in Japanese and Chinese. Function words are left out."""
    if base_language(prompt_language(language)) == "en":
        pieces: set[str] = set()
        for word in re.findall(r"[a-z0-9']+", text.lower()):
            if word in _EN_CONTENT_STOP or len(word) < 3:
                continue
            if word.endswith("s") and len(word) > 4:
                word = word[:-1]
            pieces.add(word)
        return pieces
    chars = [char for char in text if is_cjk(char) or "\u3040" <= char <= "\u30ff"]
    if len(chars) < 2:
        return set(chars)
    return {chars[index] + chars[index + 1] for index in range(len(chars) - 1)}


def _restates(source: str, earlier_source: str, translation: str, earlier: str, language: str) -> bool:
    """This translation is the earlier line again, and the two sources are not the same sentence.

    A batch sometimes finishes the first lines, then writes them again under the later ids.
    Shared function words are not enough; orchid / internet / prince against a different source is.
    """
    if _sources_alike(source, earlier_source):
        return False
    own = _translation_pieces(translation, language)
    other = _translation_pieces(earlier, language)
    shared = len(own & other)
    if not shared:
        return False
    coeff = _overlap(own, other)
    if base_language(prompt_language(language)) == "en":
        return (shared >= 4 and coeff >= 0.55) or (shared >= 3 and coeff >= 0.75)
    return (shared >= 8 and coeff >= 0.6) or (shared >= 6 and coeff >= 0.8)


def restart_ids(cues: list[Cue], translations: dict[int, str], language: str) -> set[int]:
    """From the first line that repeats an earlier translation, through the end of this batch.

    Once the model goes back to the top, the lines after that point are the same pass and are
    redone alone. One repeated sentence is enough: the offset drifts, so later lines need not
    match the line directly above them.
    """
    usable = [cue for cue in cues if translations.get(cue.index, "").strip()]
    first: int | None = None
    for index, cue in enumerate(usable):
        translation = translations[cue.index]
        for earlier in usable[:index]:
            if _restates(cue.text, earlier.text, translation, translations[earlier.index], language):
                first = index
                break
        if first is not None:
            break
    if first is None:
        return set()
    return {cue.index for cue in usable[first:]}


def slide_ids(chunk: list[Cue], translations: dict[int, str]) -> set[int]:
    """The slid line, the two before it, and the lowercase lines that keep the same shift going."""
    cues = [cue for cue in chunk if translations.get(cue.index, "").strip()]
    found: set[int] = set()
    for index, cue in enumerate(cues):
        if not _slide_hit(cue.text, translations[cue.index]):
            continue
        found.add(cue.index)
        for back in range(1, 3):
            if index - back >= 0:
                found.add(cues[index - back].index)
        nxt = index + 1
        while nxt < len(cues):
            nxt_text = translations[cues[nxt].index].strip()
            if not nxt_text or not nxt_text[0].isascii() or not nxt_text[0].islower():
                break
            found.add(cues[nxt].index)
            nxt += 1
    return found


@dataclass(frozen=True)
class SheetPerson:
    """One row of a character sheet: the names it gives, and whether that person is female."""

    names: tuple[str, ...]
    female: bool


_FEMALE_WORD = re.compile(r"\bfemale\b|she/her|女性|(?<![a-z])女(?![a-z])")
_MALE_WORD = re.compile(r"\bmale\b|he/him|男性|(?<![a-z])男(?![a-z])")
_HE_WORD = re.compile(r"\b(himself|him|his|he)\b", re.I)
_SHE_WORD = re.compile(r"\b(herself|hers|her|she)\b", re.I)
# speaker_id written into reference.scene next to a gender (S1 = 周砚 — male).
_SPEAKER_TOKEN = re.compile(r"\b(S\d+|role_\d+)\b", re.I)
# Feminine Japanese sentence endings a male speaker must not use.
_JA_FEMININE_END = re.compile(r"(?:のよ|わよ|かしら|だわ)(?:[。．！？!?…]*)?$")


def parse_characters(scene: str) -> list[SheetPerson]:
    """Read "林茜 = Lin Qian — female, she/her" rows out of reference.scene. A line with no gender is skipped."""
    people: list[SheetPerson] = []
    for raw in scene.splitlines():
        line = raw.strip().lstrip("-*•").strip()
        if not line:
            continue
        lower = line.lower()
        female = bool(_FEMALE_WORD.search(lower))
        male = bool(_MALE_WORD.search(lower))
        if female == male:
            continue
        head = re.split(r"[—–]|-{2}", line, maxsplit=1)[0]
        aliases: list[str] = []
        for part in re.split(r"[=＝]", head):
            for name in re.split(r"[、,，/]", part):
                name = name.strip(" -\t")
                if len(name) >= 2 and name.lower() not in {"female", "male"}:
                    aliases.append(name)
        ordered = tuple(dict.fromkeys(sorted(aliases, key=len, reverse=True)))
        if ordered:
            people.append(SheetPerson(ordered, female))
    return people


def parse_speaker_genders(scene: str) -> dict[str, bool]:
    """Map speaker_id → female from scene lines like "S1 = 周砚 — male" or "role_03 — female"."""
    genders: dict[str, bool] = {}
    for raw in scene.splitlines():
        line = raw.strip().lstrip("-*•").strip()
        if not line:
            continue
        ids = _SPEAKER_TOKEN.findall(line)
        if not ids:
            continue
        lower = line.lower()
        female = bool(_FEMALE_WORD.search(lower))
        male = bool(_MALE_WORD.search(lower))
        if female == male:
            continue
        for speaker in ids:
            genders[speaker] = female
    return genders


def ja_feminine_ending(text: str) -> bool:
    """Whether a Japanese line ends in a feminine sentence-ending (のよ / わよ / …)."""
    return bool(_JA_FEMININE_END.search(text.strip()))


def ja_style_fix_note(speaker_id: str) -> str:
    return (
        f"id 对应的说话人是 {speaker_id}（男性）。"
        "译文不要用女性句尾（のよ、わよ、かしら、だわ）；改成男性常体或敬体，保持原意。"
    )


def _mentions(person: SheetPerson, text: str) -> bool:
    for name in person.names:
        if name in text:
            return True
        # 林副总 is said as 副总 in the line that promotes her.
        tail = name[1:]
        if len(tail) >= 2 and tail in text:
            return True
    return False


def nearest_character(people: list[SheetPerson], lines: list[str]) -> Optional[SheetPerson]:
    """The sheet person named closest above this line. A line that names two genders decides nothing."""
    for text in reversed(lines):
        found = [person for person in people if _mentions(person, text)]
        genders = {person.female for person in found}
        if len(genders) == 1:
            return found[0]
    return None


def only_sheet_gender(people: list[SheetPerson]) -> Optional[SheetPerson]:
    """Who 他/她 is when no line has named anyone.

    One person on the sheet: that person. Several people, all the same gender: that gender, without picking a name.
    A sheet with both genders decides nothing.
    """
    if len({person.female for person in people}) != 1:
        return None
    if len(people) == 1:
        return people[0]
    word = "女性" if people[0].female else "男性"
    return SheetPerson((f"人物表中的{word}角色",), people[0].female)


def referent_for_pronoun(
    text: str, people: list[SheetPerson], episode: list[str],
) -> Optional[SheetPerson]:
    """Who 他/她 points at for pronoun repair.

    她 (no 他 in the line) is unambiguously female in modern Chinese — do not let a nearby
    male name or a male-only sheet flip it to 彼 / he (xin229 c004 / shorten s2).
    他 still follows the character sheet: scripts often write 他 for a woman.
    """
    has_she = "她" in text
    has_he = "他" in text
    if has_she and not has_he:
        women = [person for person in people if person.female]
        return nearest_character(women, episode) or (
            women[0] if len(women) == 1 else SheetPerson(("她",), True)
        )
    if not people:
        return None
    return nearest_character(people, episode) or only_sheet_gender(people)


def pronoun_mismatch(translation: str, female: bool, language: str) -> bool:
    """The translation uses the other gender's pronoun. A line that already uses both is left as it is."""
    if language.split("-")[0] == "en":
        he = bool(_HE_WORD.search(translation))
        she = bool(_SHE_WORD.search(translation))
        if he and she:
            return False
        return she if not female else he
    if language.split("-")[0] == "ja":
        she = "彼女" in translation
        he = "彼" in translation.replace("彼女", "")
        if he and she:
            return False
        return she if not female else he
    return False


def _swap_word(text: str, source: str, target: str) -> str:
    def replace(match: re.Match[str]) -> str:
        word = match.group(0)
        if word.isupper():
            return target.upper()
        if word[0].isupper():
            return target[:1].upper() + target[1:]
        return target

    return re.sub(rf"\b{source}\b", replace, text, flags=re.I)


def swap_pronouns(text: str, female: bool, language: str) -> str:
    """Put the sheet's gender into a line the model left as the other one."""
    if language.split("-")[0] == "ja":
        if female:
            held = text.replace("彼女", "\u0000")
            return held.replace("彼", "彼女").replace("\u0000", "彼女")
        return text.replace("彼女", "彼")
    if language.split("-")[0] != "en":
        return text
    if female:
        for source, target in (("himself", "herself"), ("him", "her"), ("his", "her"), ("he", "she")):
            text = _swap_word(text, source, target)
        return text
    for source, target in (("herself", "himself"), ("hers", "his"), ("she", "he")):
        text = _swap_word(text, source, target)

    def her_to_his_or_him(match: re.Match[str]) -> str:
        after = text[match.end():]
        possessive = bool(re.match(r"\s+(?!is\b|was\b|can\b|will\b|would\b|to\b)[A-Za-z]", after))
        target = "his" if possessive else "him"
        word = match.group(0)
        if word[0].isupper():
            return target[:1].upper() + target[1:]
        return target

    return re.sub(r"\bher\b", her_to_his_or_him, text, flags=re.I)


def pronoun_fix_note(
    scene: str, person: SheetPerson, preceding: list[str], language: str = "en",
) -> str:
    chinese = next((name for name in person.names if not name.isascii()), person.names[0])
    who = next((name for name in person.names if name.isascii()), chinese)
    gender = "女" if person.female else "男"
    if language.split("-")[0] == "ja":
        word, other = ("彼女", "彼") if person.female else ("彼", "彼女")
    else:
        word, other = ("she/her", "he/him") if person.female else ("he/him", "she/her")
    before = "\n".join(preceding) if preceding else "（无）"
    return (
        f"这一句的「他」或「她」指{chinese}（{gender}，{who}）。译文必须用 {word}，不要用 {other}。\n"
        f"前面的原文只用来判断是谁，不要翻译：\n{before}\n"
        f"人物表：{scene}"
    )


def adjacent_shifts(
    chunk: list[Cue], translations: dict[int, str], language: str, glossary: GlossaryIndex,
) -> set[int]:
    """Ids in this chunk whose translation carries the previous or next line instead of its own."""
    shifted: set[int] = set()
    usable = [cue for cue in chunk if translations.get(cue.index, "").strip()]
    for left, right in zip(usable, usable[1:]):
        if carries_neighbor(left.text, right.text, translations[left.index], language, glossary):
            shifted.add(left.index)
        if carries_neighbor(right.text, left.text, translations[right.index], language, glossary):
            shifted.add(right.index)
    return shifted


def translation_line_faults(
    source_language: str,
    target_language: str,
    source: str,
    text: str,
    glossary: GlossaryIndex,
) -> int:
    """What another try may fix: source text left in, terms, numbers, negation."""
    missed = glossary.misses(source, text, target_language, retranslate_only=True)
    return (
        int(carries_source(source_language, target_language, source, text))
        + len(missed)
        + len(number_misses(source, text, target_language))
        + int(negation_miss(source, text, target_language))
    )


def translate_chunk(
    source_language: str,
    target_language: str,
    chunk: list[Cue],
    wanted: set[int],
    *,
    block_id: str,
    events: list[dict[str, Any]],
    glossary: GlossaryIndex,
    reference: ReferenceNotes,
    retry_missing: bool = True,
    prior_lines: Optional[list[str]] = None,
) -> dict[int, str]:
    """Send the chunk once, then only missing and faulty lines together, then split in parallel if needed.
    A chunk too small to split keeps the try that translated most of them."""
    wanted_here = {cue.index for cue in chunk} & wanted
    if not wanted_here:
        return {}

    # Source lines before this chunk. A 20-line chunk only sees its own text, so a name said earlier in the
    # episode would otherwise be invisible when this chunk is translated on its own.
    earlier = list(prior_lines or [])
    texts = [cue.text for cue in chunk]
    collected: dict[int, str] = {}
    sources = {cue.index: cue.text for cue in chunk}

    def absorb(trans: dict[int, str]) -> None:
        for cue_id in wanted_here:
            if cue_id not in trans:
                continue
            collected[cue_id] = trans[cue_id]

    def filled() -> set[int]:
        return {cue_id for cue_id in wanted_here if collected.get(cue_id)}

    def send(part: list[Cue], part_wanted: set[int], attempt: Any) -> None:
        translations, stats = translate_chunk_once(
            source_language, target_language, part, part_wanted,
            block_id=block_id, attempt=attempt, glossary=glossary, reference=reference,
        )
        events.append(stats)
        absorb(translations)

    def repair_shifts() -> None:
        """A line whose translation carries the next or previous line is asked again on its own.

        Alone, the prompt has no neighbor to slide into this id. Ids stay put; only the text is replaced.
        """
        shifted = (
            adjacent_shifts(chunk, collected, target_language, glossary)
            | slide_ids(chunk, collected)
            | restart_ids(chunk, collected, target_language)
        ) & wanted_here
        if len(chunk) < 2 or not shifted:
            return
        events[-1]["shifted_ids"] = sorted(shifted)[:50]
        for index, cue in enumerate(chunk):
            if cue.index not in shifted:
                continue
            collected.pop(cue.index, None)
            local: list[dict[str, Any]] = []
            alone = translate_chunk(
                source_language, target_language, [cue], wanted,
                block_id=f"{block_id}-{cue.index}s", events=local,
                glossary=glossary, reference=reference, retry_missing=False,
                prior_lines=earlier + texts[:index],
            )
            events.extend(local)
            absorb(alone)

    def repair_interjections() -> None:
        """「我丢」隔了一句仍被译成上一句「黑了」的 やばい。单独再译；还是那句糟了，就改成惊叫。"""
        slipped = interjection_ids(chunk, collected, target_language) & wanted_here
        if not slipped:
            return
        texts = [cue.text for cue in chunk]
        fixed: list[int] = []
        for index, cue in enumerate(chunk):
            if cue.index not in slipped:
                continue
            window = texts[max(0, index - 3): index] + texts[index + 1: index + 4]
            neighbor = next((line for line in window if any(word in line for word in _SITUATION)), "")
            current = collected[cue.index]
            translations, stats = translate_chunk_once(
                source_language, target_language, [cue], {cue.index},
                block_id=f"{block_id}-{cue.index}i", attempt="interjection",
                glossary=glossary, reference=reference,
                note=interjection_note(cue.text, neighbor),
            )
            events.append(stats)
            revised = translations.get(cue.index, "").strip()
            if not revised or interjection_slip(cue.text, revised, window, target_language):
                revised = forced_interjection(cue.text, target_language) or current
            collected[cue.index] = revised
            fixed.append(cue.index)
        if fixed and events:
            events[-1]["interjection_ids"] = fixed[:50]

    def repair_pronouns() -> None:
        """A 他/她 line whose pronoun disagrees with the referent gender is asked again, then corrected.

        她 (alone) is always female. 他 follows the character sheet (nearest name, or the only gender on
        the sheet). A name at the top of a twenty-line chunk, or in the previous chunk, used to be out of
        reach: the whole episode's source above this line is used instead.
        """
        if target_language.split("-")[0] not in {"en", "ja"}:
            return
        people = parse_characters(reference.scene) if reference.scene else []
        fixed: list[int] = []
        for index, cue in enumerate(chunk):
            if cue.index not in wanted_here or not collected.get(cue.index):
                continue
            if not any(char in cue.text for char in "他她"):
                continue
            episode = earlier + texts[: index + 1]
            person = referent_for_pronoun(cue.text, people, episode)
            current = collected[cue.index]
            if person is None or not pronoun_mismatch(current, person.female, target_language):
                continue
            preceding = episode[max(0, len(episode) - 4): -1]
            named = next((line for line in reversed(episode[:-1]) if _mentions(person, line)), "")
            if named and named not in preceding:
                preceding = [named, *preceding]
            translations, stats = translate_chunk_once(
                source_language, target_language, [cue], {cue.index},
                block_id=f"{block_id}-{cue.index}p", attempt="pronoun",
                glossary=glossary, reference=reference,
                note=pronoun_fix_note(
                    reference.scene, person, preceding, language=target_language,
                ),
            )
            events.append(stats)
            revised = translations.get(cue.index, "").strip() or current
            if pronoun_mismatch(revised, person.female, target_language):
                revised = swap_pronouns(revised, person.female, target_language)
            collected[cue.index] = revised
            fixed.append(cue.index)
        if fixed and events:
            events[-1]["pronoun_ids"] = fixed[:50]

    def repair_ja_gender_style() -> None:
        """Male speaker lines that ended in のよ / わよ / … are asked again.

        Needs speaker_id on the cue and a scene line that ties that id to male
        (e.g. "S1 = 周砚 — male"). Without that mapping, only the prompt rule applies.
        """
        if target_language.split("-")[0] != "ja" or not reference.scene:
            return
        genders = parse_speaker_genders(reference.scene)
        if not genders:
            return
        fixed: list[int] = []
        for cue in chunk:
            if cue.index not in wanted_here or not collected.get(cue.index):
                continue
            if not cue.speaker or genders.get(cue.speaker) is not False:
                continue
            current = collected[cue.index]
            if not ja_feminine_ending(current):
                continue
            translations, stats = translate_chunk_once(
                source_language, target_language, [cue], {cue.index},
                block_id=f"{block_id}-{cue.index}g", attempt="ja_gender",
                glossary=glossary, reference=reference,
                note=ja_style_fix_note(cue.speaker),
            )
            events.append(stats)
            revised = translations.get(cue.index, "").strip() or current
            if not ja_feminine_ending(revised):
                collected[cue.index] = revised
                fixed.append(cue.index)
        if fixed and events:
            events[-1]["ja_gender_ids"] = fixed[:50]

    def repair_numbers() -> None:
        """One more try when the recheck still dropped or changed a number.

        The reminder names the digits the line is missing and the wrong ones it wrote
        (24 written as 14, 10000 written as 10). A try that still misses the number is not kept.
        """
        pending = [
            cue for cue in chunk
            if cue.index in wanted_here and collected.get(cue.index)
            and number_misses(sources[cue.index], collected[cue.index], target_language)
        ]
        if not pending:
            return
        notes: list[str] = []
        for cue in pending:
            misses = number_misses(sources[cue.index], collected[cue.index], target_language)
            wrong = [
                number for number in sorted(
                    _translation_numbers(collected[cue.index], target_language), key=int
                )
                if number not in source_numbers(sources[cue.index])
            ]
            line = f"id {cue.index} 必须写成阿拉伯数字 {'、'.join(misses)}。"
            if wrong:
                line += f"不要写成 {'、'.join(wrong)}。"
            notes.append(line)
        ids = {cue.index for cue in pending}
        translations, stats = translate_chunk_once(
            source_language, target_language, pending, ids,
            block_id=f"{block_id}-n", attempt="number",
            glossary=glossary, reference=reference, note="\n".join(notes),
        )
        events.append(stats)
        for cue in pending:
            text = translations.get(cue.index, "")
            if not text or number_misses(sources[cue.index], text, target_language):
                continue
            before = translation_line_faults(
                source_language, target_language, sources[cue.index], collected[cue.index], glossary,
            )
            after = translation_line_faults(
                source_language, target_language, sources[cue.index], text, glossary,
            )
            if after < before:
                collected[cue.index] = text

    def with_numbers() -> dict[int, str]:
        for cue_id, text in list(collected.items()):
            collected[cue_id] = supply_missing_number(sources[cue_id], text, target_language)
        return collected

    send(chunk, wanted_here, 1)
    repair_shifts()
    repair_interjections()
    missing_ids = wanted_here - filled()
    faulty = {
        cue_id: count
        for cue_id in filled()
        if (count := translation_line_faults(
            source_language, target_language, sources[cue_id], collected[cue_id], glossary,
        ))
    }
    retry_ids = missing_ids | set(faulty)
    retry_cues = [cue for cue in chunk if cue.index in retry_ids]
    # One extra try of the missing and faulty lines, not the whole chunk. A one-line chunk still gets that try;
    # a larger chunk whose every wanted line failed goes on to split/solo so the same prompt is not sent again.
    if (
        retry_missing
        and TRANSLATION_OPTIONS.translation_retries >= 1
        and retry_cues
        and (missing_ids != wanted_here or len(chunk) == 1 or faulty)
    ):
        translations, stats = translate_chunk_once(
            source_language, target_language, retry_cues, retry_ids,
            block_id=block_id, attempt="recheck" if faulty else 2,
            glossary=glossary, reference=reference,
        )
        events.append(stats)
        for cue_id in missing_ids:
            if cue_id in translations:
                collected[cue_id] = translations[cue_id]
        for cue_id, before in faulty.items():
            text = translations.get(cue_id, "")
            if text and translation_line_faults(
                source_language, target_language, sources[cue_id], text, glossary,
            ) < before:
                collected[cue_id] = text
        repair_numbers()
    repair_pronouns()
    repair_ja_gender_style()
    if filled() == wanted_here:
        return with_numbers()

    if len(chunk) > TRANSLATION_OPTIONS.min_split_cues:
        events[-1]["recovered_by_split"] = True
        middle = len(chunk) // 2

        def run_half(part: list[Cue], suffix: str, prior: list[str]) -> tuple[dict[int, str], list[dict[str, Any]]]:
            local: list[dict[str, Any]] = []
            result = translate_chunk(
                source_language, target_language, part, wanted,
                block_id=block_id + suffix, events=local, glossary=glossary, reference=reference,
                prior_lines=prior,
            )
            return result, local

        halves = run_parallel([
            lambda: run_half(chunk[:middle], "a", earlier),
            lambda: run_half(chunk[middle:], "b", earlier + texts[:middle]),
        ])
        merged: dict[int, str] = {}
        for result, local in halves:
            merged.update(result)
            events.extend(local)
        return merged
    if len(chunk) > 1:
        # Too small to split (a title and its synopsis): a line still not translated goes to the model on its own.
        # retry_missing=False: the missing-only try above already covered that line.
        for index, cue in enumerate(chunk):
            if cue.index in wanted_here and not collected.get(cue.index):
                local: list[dict[str, Any]] = []
                alone = translate_chunk(
                    source_language, target_language, [cue], wanted,
                    block_id=f"{block_id}-{cue.index}", events=local,                     glossary=glossary, reference=reference,
                    retry_missing=False,
                    prior_lines=earlier + texts[:index],
                )
                events.extend(local)
                absorb(alone)
    return with_numbers()


def translate_items(
    request: TranslationJobRequest,
    target_language: str,
    on_block: Any,
    on_start: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Results for one target language, one per item to translate and in their order, the model calls made, and with
    fit_duration the lines to dub (see dub_groups; empty without)."""
    source_language = request.source_language
    glossary = GlossaryIndex(request.glossary)
    reference = ReferenceNotes(request.reference)
    cues = [Cue(index, "", "", item.text, item.speaker.strip()) for index, item in enumerate(request.items, start=1)]
    wanted = {cue.index for cue, item in zip(cues, request.items) if not item.context}
    chunks = [
        chunk
        for chunk in chunk_cues(
            cues, max_cues=TRANSLATION_OPTIONS.translate_max_cues, max_chars=TRANSLATION_OPTIONS.translate_max_chars
        )
        if any(cue.index in wanted for cue in chunk)
    ]
    if on_start:
        on_start(len(chunks))
    events: list[dict[str, Any]] = []
    translations: dict[int, str] = {}
    gather_lock = threading.Lock()

    def first_pass(number: int, chunk: list[Cue], prior: list[str]) -> None:
        local_events: list[dict[str, Any]] = []
        part = translate_chunk(
            source_language, target_language, chunk, wanted,
            block_id=f"{number:04d}", events=local_events, glossary=glossary, reference=reference,
            prior_lines=prior,
        )
        with gather_lock:
            translations.update(part)
            events.extend(local_events)
        if on_block:
            on_block()

    run_parallel([
        lambda n=number, c=chunk, p=[cue.text for cue in cues if cue.index < chunk[0].index]: first_pass(n, c, p)
        for number, chunk in enumerate(chunks, start=1)
    ])

    # A later block can repeat a line from an earlier block. That repeat is invisible inside either block.
    # Those lines are asked again on their own; a repeat that survives is flagged below.
    restarted = restart_ids(cues, translations, target_language) & wanted
    for index, cue in enumerate(cues):
        if cue.index not in restarted:
            continue
        local_events: list[dict[str, Any]] = []
        alone = translate_chunk(
            source_language, target_language, [cue], wanted,
            block_id=f"restart-{cue.index}", events=local_events,
            glossary=glossary, reference=reference, retry_missing=False,
            prior_lines=[earlier.text for earlier in cues[:index]],
        )
        events.extend(local_events)
        if alone.get(cue.index):
            translations[cue.index] = alone[cue.index]
    still_restarted = restart_ids(cues, translations, target_language)

    source_texts = {cue.index: cue.text for cue in cues}

    def leaks(cue_id: int, text: str) -> bool:
        return carries_source(source_language, target_language, source_texts[cue_id], text)

    def faults(cue_id: int, text: str) -> int:
        """What another try may fix: source text left in, and terms to be translated as given that are not."""
        return translation_line_faults(
            source_language, target_language, source_texts[cue_id], text, glossary,
        )

    limits: dict[int, Optional[int]] = {
        cue.index: item.max_chars.get(target_language) for cue, item in zip(cues, request.items)
    }
    shortened: set[int] = set()
    groups = dub_groups(request.items) if request.fit_duration else []
    rates = request.speech_rates.get(target_language, {})
    merged = {number for group in groups if len(group) > 1 for number in group}
    if request.fit_duration:
        # A line merged with others to dub has no time of its own: the merged line has (below).
        for index, chars in duration_limits(request.items, target_language, rates).items():
            if index not in merged:
                limits[index] = min(chars, limits[index] or chars)
        # A translation too long for its time is shortened, and a shorter version kept if it has no more faults and
        # no name the translation does not have.
        for cue in cues:
            text = translations.get(cue.index, "")
            limit = limits[cue.index]
            if (cue.index not in wanted or cue.index in merged or not text or limit is None
                    or count_chars(target_language, text) <= limit or limit < CLIP_MIN_BUDGET):
                continue
            lines = (source_texts.get(cue.index - 1, ""), cue.text, source_texts.get(cue.index + 1, ""))
            before = faults(cue.index, text)
            neighbors = [translations.get(cue.index - 1, ""), translations.get(cue.index + 1, "")]
            asked = rewrite_target(limit, cue.text, target_language, text)

            def accept(version: str, own: str = text, source_line: str = cue.text) -> bool:
                return (faults(cue.index, version) <= before and not new_names(own, version)
                        and not borrowed_neighbor(version, own, neighbors)
                        and not shortening_rejected(version, own, source_line, target_language))

            chosen = apply_shortening(
                shorten_line(source_language, target_language, lines, text, asked, cue.index, events),
                text, limit, target_language, accept, cue.text,
            )
            if chosen:
                translations[cue.index] = chosen
                shortened.add(cue.index)

    results: list[dict[str, Any]] = []
    for cue, item in zip(cues, request.items):
        if item.context:
            continue
        text = translations.get(cue.index, "")
        if text:
            chars = count_chars(target_language, text)
            limit = limits[cue.index]
            over_limit = limit is not None and chars > limit
            flags = ["over_limit"] if over_limit else []
            if leaks(cue.index, text):
                flags.append("source_leak")
            if glossary.misses(cue.text, text, target_language):
                flags.append("glossary_miss")
            if number_misses(cue.text, text, target_language):
                flags.append("number_miss")
            if negation_miss(cue.text, text, target_language):
                flags.append("negation_miss")
            if cue.index in still_restarted:
                flags.append("shifted")
            result = {"id": item.id, "status": "succeeded", "text": text, "actual_chars": chars,
                      "over_limit": over_limit, "risk_flags": flags}
            if request.fit_duration:
                # The limit the line was held to (its own max_chars if lower), and whether it was shortened to it.
                result.update(max_chars=limit, shortened=cue.index in shortened)
            results.append(result)
        else:
            # No source text in its place: a line the model left out stays failed, for the caller to submit again.
            error = "empty" if cue.index in translations else "missing"
            results.append({"id": item.id, "status": "failed", "text": None, "error": error})
    if not request.fit_duration:
        return results, events, []

    # The lines to dub. A line of its own is its result as above; a merged line joins its lines' translations and,
    # too long for its time, is shortened as a whole: the dubbing reads it, the subtitles keep each line's own.
    joiner = "" if base_language(prompt_language(target_language)) in {"zh", "ja"} else " "
    source_joiner = "" if base_language(prompt_language(source_language)) in {"zh", "ja"} else " "
    by_number = {number: result for number, result in zip(
        (cue.index for cue, item in zip(cues, request.items) if not item.context), results)}
    lines: list[dict[str, Any]] = []
    for group, line_limit in zip(groups, dub_line_limits(request.items, groups, target_language, rates)):
        done = [number for number in group if by_number[number]["status"] == "succeeded"]
        if not done:
            continue
        first, last = request.items[group[0] - 1], request.items[group[-1] - 1]
        line = {"line": len(lines) + 1, "ids": [request.items[number - 1].id for number in done],
                "start_ms": first.start_ms, "end_ms": last.end_ms, "speaker": first.speaker.strip()}
        if len(group) == 1:
            result = by_number[group[0]]
            line.update(text=result["text"], actual_chars=result["actual_chars"], max_chars=result["max_chars"],
                        over_limit=result["over_limit"], shortened=result["shortened"])
        else:
            source = source_joiner.join(source_texts[number] for number in group)
            text = joined = joiner.join(translations[number] for number in done)
            was_shortened = False
            if count_chars(target_language, text) > line_limit and line_limit >= CLIP_MIN_BUDGET:
                around = (source_texts.get(group[0] - 1, ""), source, source_texts.get(group[-1] + 1, ""))
                before = translation_line_faults(
                    source_language, target_language, source, text, glossary,
                )
                neighbors = [translations.get(group[0] - 1, ""), translations.get(group[-1] + 1, "")]
                asked = rewrite_target(line_limit, source, target_language, text)

                def accept(version: str) -> bool:
                    return (translation_line_faults(
                        source_language, target_language, source, version, glossary,
                    ) <= before and not new_names(joined, version)
                            and not borrowed_neighbor(version, joined, neighbors)
                            and not shortening_rejected(version, joined, source, target_language))

                chosen = apply_shortening(
                    shorten_line(source_language, target_language, around, joined, asked, group[0], events),
                    joined, line_limit, target_language, accept, source,
                )
                if chosen:
                    text, was_shortened = chosen, True
            chars = count_chars(target_language, text)
            line.update(text=text, actual_chars=chars, max_chars=line_limit, over_limit=chars > line_limit,
                        shortened=was_shortened)
        lines.append(line)
        for number in done:
            by_number[number]["dub_line"] = line["line"]
    return results, events, lines


def count_chars(language: str, text: str) -> int:
    """Characters of a line as counted against a caller's limit: every character, spaces and punctuation too; in
    Japanese, whitespace is left out and so is one punctuation mark ending the line (half-width characters count one
    each, like full-width ones)."""
    if prompt_language(language) != "ja":
        return len(text)
    kept = [char for char in text if not char.isspace()]
    if kept and unicodedata.category(kept[-1]).startswith("P"):
        return len(kept) - 1
    return len(kept)


def speech_chars(time_ms: int, language: str, speaker: str, rates: Optional[dict[str, SpeechRate]]) -> int:
    """The most characters (count_chars) the speaker's dubbing voice says in time_ms: at their speech_rates (the "*"
    one if they have none), else SPEECH_MS_PER_CHAR. At least one."""
    rate = (rates or {}).get(speaker.strip()) or (rates or {}).get("*") or SpeechRate()
    ms_per_char = rate.ms_per_char or SPEECH_MS_PER_CHAR.get(base_language(prompt_language(language)),
                                                             SPEECH_MS_PER_CHAR["en"])
    return max(1, (time_ms - rate.fixed_ms) // ms_per_char)


def duration_limits(items: list[TranslationItem], language: str,
                    rates: Optional[dict[str, SpeechRate]] = None) -> dict[int, int]:
    """The most characters (count_chars) the translation of each item may have to be dubbed in its time, by 1-based
    item number: from its start to the next line's start (context lines count), less DUB_GAP_MS; the last line has its
    own time. Spoken as speech_chars has it."""
    starts = sorted({item.start_ms for item in items})
    limits: dict[int, int] = {}
    for index, item in enumerate(items, start=1):
        later = bisect.bisect_right(starts, item.start_ms)
        time_ms = starts[later] - item.start_ms - DUB_GAP_MS if later < len(starts) else item.end_ms - item.start_ms
        limits[index] = speech_chars(time_ms, language, item.speaker, rates)
    return limits


def dub_line_body(text: str) -> str:
    """The line as the merge rule reads it: quotes and brackets at the end do not count."""
    return text.strip().rstrip("\"'”’」』)）").strip()


def is_dub_question(text: str) -> bool:
    """A question stays its own dub line. A question mark counts, and so does 吗 / 呢 / 嘛 with none."""
    body = dub_line_body(text)
    if body.endswith(("？", "?")):
        return True
    bare = body.rstrip("。！？!?.,，、 ")
    return bool(bare) and bare[-1] in DUB_QUESTION_PARTICLE


def dub_groups(items: list[TranslationItem]) -> list[list[int]]:
    """The lines to dub, as lists of 1-based item numbers in time order: a line to translate joins the one just
    before it when the same speaker (not empty) says both, that one does not end a sentence (DUB_SENTENCE_END, quotes
    and brackets aside) and is not a question, this line is not a question either, it starts less than
    DUB_MERGE_GAP_MS after that one ends and the merged line stays within DUB_MERGE_MAX_MS. A context line in
    between keeps them apart."""
    order = sorted(range(1, len(items) + 1), key=lambda number: items[number - 1].start_ms)
    groups: list[list[int]] = []
    previous: Optional[TranslationItem] = None
    for number in order:
        item = items[number - 1]
        speaker = item.speaker.strip()
        if (not item.context and previous is not None and not previous.context and groups
                and speaker and speaker == previous.speaker.strip()
                and not dub_line_body(previous.text).endswith(tuple(DUB_SENTENCE_END))
                and not is_dub_question(previous.text) and not is_dub_question(item.text)
                and item.start_ms - previous.end_ms < DUB_MERGE_GAP_MS
                and item.end_ms - items[groups[-1][0] - 1].start_ms <= DUB_MERGE_MAX_MS):
            groups[-1].append(number)
        elif not item.context:
            groups.append([number])
        previous = item
    return groups


def dub_line_limits(items: list[TranslationItem], groups: list[list[int]], language: str,
                    rates: Optional[dict[str, SpeechRate]] = None) -> list[int]:
    """The most characters each line to dub (see dub_groups) may have, as duration_limits counts them for one line:
    from its first start to the start of the next line after its last, less DUB_GAP_MS; the last its own time."""
    starts = sorted({item.start_ms for item in items})
    limits = []
    for group in groups:
        first, last = items[group[0] - 1], items[group[-1] - 1]
        later = bisect.bisect_right(starts, last.start_ms)
        time_ms = starts[later] - first.start_ms - DUB_GAP_MS if later < len(starts) else last.end_ms - first.start_ms
        limits.append(speech_chars(time_ms, language, first.speaker, rates))
    return limits


# A full line forced under this reads as a telegram: the report's cases are eight or more Chinese
# characters turned into three English words. The model is asked for at least this many characters.
# The duration budget is unchanged, so a line that still cannot be spoken in time stays over_limit.
REWRITE_MIN_CHARS = {"en": 20}
SUBSTANTIAL_SOURCE = 8
REWRITE_PROMPT = (
    "A line of a drama is dubbed into {target}, and its translation is too long to be spoken in the time the actor "
    "speaks the line. Rewrite it into one spoken {target} line that says what the {source} line says. "
    "Keep who does what to whom, and keep names as the translation has them. "
    "Do not drop the grammatical subject or the main content nouns of the translation "
    "(names, pregnancy, kinship terms, and other head nouns). Drop modifiers before you drop those. "
    "Keep the same politeness or speech level as the translation: do not turn です/ます or other polite forms "
    "into plain form, or the other way around; do not change feminine or masculine sentence endings. "
    "Do not reverse the meaning: each negated part stays negative. One don't does not cover a second 还没, 不 or 别. "
    "除了, except and only must point the same way. "
    "Do not use the lines before or after to change what this line means. "
    "If the source line is a question, keep the rewrite a question. "
    "It must be shorter than the translation. Stay within {limit} {unit}, and do not go under {floor}. "
    "Drop modifiers before you drop the action. Do not cut a full sentence down to three words or fewer. "
    "Do not stop in the middle of a word, and do not drop the rest of the sentence. "
    "Do not abbreviate (write 2,000, not 2k). Do not answer with only one word, or with only digits or punctuation. "
    "If you cannot keep the meaning in one complete shorter sentence, return the translation unchanged. "
    "The lines before and after are there only to make the line clear: take nothing from them. "
    "Output only the rewritten line.\n\n"
    "Line before ({source}): {before}\nLine ({source}): {line}\nLine after ({source}): {after}\n"
    "Translation ({target}): {translation}"
)
REWRITE_AGAIN = (
    "That has {chars} {unit}, which is over the limit. "
    "Rewrite it as one complete sentence between {floor} and {limit}, with the same meaning. "
    "Keep the same politeness level and the same subject and head nouns as the translation. "
    "Do not stop in the middle of a word or leave out the ending. "
    "It must be shorter than the previous line. "
    "If you cannot, return the translation unchanged. "
    "Output only the line."
)
REWRITE_NEGATION = (
    "That drops a negation. Each of 还没, 不 and 别 has to stay negative; one don't does not cover another. "
    "Rewrite it between {floor} and {limit} {unit}, as one spoken sentence. "
    "Output only the line."
)
REWRITE_TOO_SHORT = (
    "That has {chars} {unit}, which is too short and drops half the line. "
    "Rewrite it again between {floor} and {limit} {unit}, as one spoken sentence that still says what the line says. "
    "Do not abbreviate, and do not answer with a single word or with only punctuation. "
    "Output only the line."
)
REWRITE_NAMES = ("The translation has no {names}: write every name as the translation does, or leave it out, still in "
                 "at most {limit} {unit}. Output only the line.")
NAME_WORD = re.compile(r"[^\W\d_][\w'’]*")


def new_names(translation: str, version: str) -> list[str]:
    """Capitalized words of a rewrite that its translation does not have: a name the chat model made up or translated
    (10-31, the 27B model wrote "Upper Official Fairy" for Shangguan and "Broken Peaks" for Chaoduan Peak). Not counted:
    a sentence's first word, "I" and its contractions, and a word whose letters are in the translation (case, spaces,
    hyphens and a possessive 's aside: "Xuanyuan" for "Xuan Yuan", "Yin-Yang" for "Yin Yang"). Scripts without
    capitals have none."""
    known = re.sub(r"[\W_]", "", translation.lower())
    found = []
    for match in NAME_WORD.finditer(version):
        word = match.group(0)
        stem = re.sub(r"['’]s$", "", word)
        if not word[0].isupper() or stem == "I" or stem.startswith(("I'", "I’")):
            continue
        preceding = version[:match.start()].rstrip(" \"'“‘(")
        if not preceding or preceding[-1] in ".!?…":
            continue
        if re.sub(r"[\W_]", "", stem.lower()) not in known:
            found.append(stem)
    return found


_CONTENT_WORD = re.compile(r"[A-Za-z][A-Za-z']*|[0-9]+|[\u3040-\u30ff]{2,}|[\u4e00-\u9fff]{2,}|[\uac00-\ud7af]{2,}")
_CONTENT_STOP = {"the", "and", "that", "this", "with", "from", "have", "you", "your", "for", "are", "was", "will"}


def content_words(text: str) -> set[str]:
    return {word.lower() for word in _CONTENT_WORD.findall(text) if word.lower() not in _CONTENT_STOP}


def cjk_count(text: str) -> int:
    return sum(1 for char in text if is_cjk(char))


def substantial_source(text: str) -> bool:
    """A full line, not a one-word cue. Eight Chinese characters is the report's cutoff."""
    return cjk_count(text) >= SUBSTANTIAL_SOURCE


def rewrite_floor(limit: int) -> int:
    """The shortest rewrite worth keeping: under 70% of the budget reads as a telegram and is thrown back."""
    return max(1, (limit * 7) // 10)


def rewrite_target(limit: int, source: str, language: str, current: str = "") -> int:
    """The length the rewrite is asked for. A sub-second window's budget is a few characters; asking for that
    either gets no shorter line or a telegram. Ask for a short sentence instead. over_limit still uses limit.

    A full line (eight or more Chinese characters) is asked for at least 20 English characters. A shorter line
    whose translation is still a sentence is asked for at least 12 English characters, or 8 Japanese ones:
    the window may be a handful of characters, and filling that budget is how "House", "?", and "一" get returned.
    """
    lang = base_language(prompt_language(language))
    cjk = cjk_count(source)
    if lang == "en":
        floor = REWRITE_MIN_CHARS["en"]
        if cjk >= SUBSTANTIAL_SOURCE and limit < floor:
            return floor
        if limit < 12 and (cjk >= 3 or count_chars(language, current) >= 16):
            return 12
    if lang == "ja" and limit < 8 and (cjk >= 3 or count_chars(language, current) >= 6):
        return 8
    return limit


_EN_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_DANGLING_CLAUSE = re.compile(
    r"^(?:if|when|although|though|because|unless|while|even if|even though|so that)\b",
    re.I,
)


def unfinished_shortening(version: str, current: str) -> bool:
    """A chop, not a rewrite: a word cut in half, a bare If/When clause, or an English line that never finishes."""
    words = _EN_WORD.findall(version)
    if words and _clipped_word(words[-1], current):
        return True
    clause = version.strip().rstrip(".!?…？！")
    if _DANGLING_CLAUSE.match(clause) and "," not in clause and ";" not in clause:
        return True
    return bool(words) and not version.rstrip().endswith((".", "?", "!", "…", "？", "！"))


def apply_shortening(versions: list[str], current: str, limit: int, language: str, accept, source: str = "") -> str:
    """The rewrite to keep. One that fits the budget wins. One that is still a complete sentence but over the
    budget is kept whole, and the caller marks over_limit. A half sentence is not returned: the line is not sliced
    to the character count. source is unused; the caller already rejected a question turned into a statement."""
    del source

    def whole(version: str) -> bool:
        return accept(version) and not unfinished_shortening(version, current)

    return choose_shortening(versions, current, limit, language, whole)


def choose_shortening(versions: list[str], current: str, limit: int, language: str, accept) -> str:
    """The rewrite closest to the budget. It has to be shorter than the current line and at least 70% of the
    budget; a telegram under that floor is left out even when it is the only shorter try."""
    floor = rewrite_floor(limit)
    current_chars = count_chars(language, current)
    best = ""
    best_gap: Optional[int] = None
    for version in versions:
        chars = count_chars(language, version)
        if chars >= current_chars or chars < floor or not accept(version):
            continue
        gap = abs(chars - limit)
        if best_gap is None or gap < best_gap:
            best, best_gap = version, gap
    return best


def too_terse(source: str, version: str, language: str) -> bool:
    """English cut to three words or fewer while the source is a full line. Shorter than that drops the action."""
    if base_language(prompt_language(language)) != "en" or not substantial_source(source):
        return False
    return len(_EN_WORD.findall(version)) <= 3


_ABBREV = re.compile(r"\b\d+\s*k\b", re.I)
_ABBREV_WORD = re.compile(r"pls|plz|thx|tho|btw|asap|idk|omg|lol", re.I)


def _abbreviation(word: str) -> bool:
    """Pls, 2k's letters, a token with no vowel. Go and Please are words and are not this."""
    letters = re.sub(r"[^A-Za-z]", "", word)
    if len(letters) < 2:
        return False
    return _ABBREV_WORD.fullmatch(letters) is not None or re.search(r"[aeiouy]", letters, re.I) is None


def _clipped_word(word: str, current: str) -> bool:
    """The rewrite is one word chopped off a longer word of the line it was shortening (House from Household)."""
    stem = word.lower()
    return any(
        piece.lower().startswith(stem) and len(piece) > len(stem)
        for piece in _EN_WORD.findall(current)
    )


def unusable_shortening(version: str, current: str, source: str, language: str) -> bool:
    """A shortening the caller throws out: a fragment, a bare number, or an abbreviation standing in for the line.

    Go. for 走吧 stays. House, ?, 0, 2k, Pls, 一, 破棄, and a kana-free copy of the source (直接撕票) do not.
    A two-word phrase such as No tails stays.
    """
    if _ABBREV.search(version):
        return True
    lang = base_language(prompt_language(language))
    cjk = cjk_count(source)
    if lang == "en":
        words = _EN_WORD.findall(version)
        current_words = _EN_WORD.findall(current)
        if not words and current_words:
            return True
        if len(words) <= 1 and (cjk >= 3 or len(current_words) >= 3):
            return True
        if len(words) == 1 and _clipped_word(words[0], current):
            return True
        if cjk >= 3 and count_chars(language, version) < 8 and count_chars(language, current) >= 12:
            return True
        if words and all(_abbreviation(word) for word in words):
            return True
        return False
    if lang == "ja":
        if copied_han(version, source):
            return True
        shortened = count_chars(language, version)
        original = count_chars(language, current)
        # 一。 shortened to 一. One character is not a spoken line once a longer line exists.
        if shortened <= 1 and shortened < original:
            return True
        return cjk >= 1 and original >= 4 and shortened < 4 and shortened < original
    return False


def drops_question(source: str, version: str) -> bool:
    """A single question cut down to a statement. 没过期吧？ clipped at 20 characters becomes "Did the two thousand".

    A paragraph that merely ends on a question is not one question: shortening it need not keep the question mark.
    """
    if not is_dub_question(source) or is_dub_question(version):
        return False
    body = dub_line_body(source)
    if body.endswith(("？", "?")):
        body = body[:-1]
    return not any(mark in body for mark in "。！？!?")


_EXCEPTION_KEPT = re.compile(r"\b(?:except|besides|other|others|anything|everything|else)\b", re.I)


def drops_exception(source: str, version: str, language: str) -> bool:
    """除了 X，其他都可以 shortened into only X. The exception has to stay visible in English."""
    if "除了" not in source or base_language(prompt_language(language)) != "en":
        return False
    return _EXCEPTION_KEPT.search(version) is None


def drops_negation(source: str, version: str, current: str, language: str) -> bool:
    """The rewrite drops a negation the current translation still has. 还没长大，别小看 becoming
    He's grown; don't underestimate him. A line that was already missing it is not failed again."""
    return negation_miss(source, version, language) and not negation_miss(source, current, language)


# Japanese polite endings the rewrite must not flip into plain form (or the other way).
_JA_POLITE = re.compile(r"(?:です|でした|ます|ました|ません|ましょう)(?:[かね]?[。．！？!?…]*)?$")
# Head-noun cues that shortening must not delete when the longer translation still has them.
# Keep this list tight: a broad kanji match would reject every paraphrase.
_JA_KEY_NOUN = re.compile(
    r"妊娠中?|孕んで|お腹に|懐妊|義理の妹|お義姉さん|小姑|"
    r"結納金?|坐月子|産後の肥立ち|里帰り"
)


def ja_polite(text: str) -> bool:
    """Whether a Japanese line ends in です/ます (polite)."""
    body = text.strip()
    if not body:
        return False
    return _JA_POLITE.search(body) is not None


def drops_register(version: str, current: str, language: str) -> bool:
    """Japanese rewrite flipped です/ます ↔ plain form. xin004 0:25 / xin227 2:33."""
    if base_language(prompt_language(language)) != "ja":
        return False
    return ja_polite(current) != ja_polite(version)


def drops_key_nouns(version: str, current: str, language: str) -> bool:
    """Rewrite dropped a head noun the longer translation still has (怀孕 / 妊娠, a name, …).

    Only Japanese for now: content-word overlap alone is too loose for English paraphrase.
    """
    if base_language(prompt_language(language)) != "ja":
        return False
    kept = {match.group(0) for match in _JA_KEY_NOUN.finditer(current)}
    if not kept:
        return False
    # A name/noun still in the rewrite (possibly as kana) counts as kept when its kanji span is there.
    return any(noun not in version for noun in kept)


def shortening_rejected(version: str, current: str, source: str, language: str) -> bool:
    """A rewrite that is not kept: a telegram of a full line, a fragment, a chopped sentence, a question
    turned into a statement, an exception turned the other way, a negation the current line still has,
    a politeness flip, or a dropped head noun."""
    return (too_terse(source, version, language) or unusable_shortening(version, current, source, language)
            or unfinished_shortening(version, current) or drops_question(source, version)
            or drops_exception(source, version, language)
            or drops_negation(source, version, current, language)
            or drops_register(version, current, language)
            or drops_key_nouns(version, current, language))


def borrowed_neighbor(version: str, own: str, neighbors: list[str]) -> bool:
    """A rewrite shares more wording with a neighboring translation than with the line it was shortening.

    shorten_line is shown the next source line. The chat model sometimes translates that line and hands it
    back as this line. A real shortening still overlaps the translation it came from.
    """
    words = content_words(version)
    if len(words) < 2:
        return False
    own_hit = len(words & content_words(own))
    return any(
        neighbor and (hit := len(words & content_words(neighbor))) >= 2 and hit > own_hit
        for neighbor in neighbors
    )


def post_rewrite(messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
    """The chat model's answer, on one line, and its token usage. The model is the one the service serves (the first
    its /v1/models lists), asked each time: the service may change models without telling this one (10-30 the borrowed
    sa-audit service went from a 12B to a 27B model, and every rewrite asking for the 12B by name failed)."""
    headers = {"Authorization": f"Bearer {REWRITE_API_KEY}"} if REWRITE_API_KEY else {}
    models = http_session().get(f"{REWRITE_BASE_URL}/v1/models", headers=headers, timeout=REWRITE_TIMEOUT_S)
    raise_for_status(models)
    model = str(models.json()["data"][0]["id"])
    payload = {"model": model, "messages": messages, "temperature": 0.3, "max_tokens": 200}
    with model_stats.call(model):
        response = http_session().post(
            f"{REWRITE_BASE_URL}/v1/chat/completions", json=payload, headers=headers, timeout=REWRITE_TIMEOUT_S
        )
        raise_for_status(response)
    data = response.json()
    text = " ".join(str(data["choices"][0]["message"]["content"] or "").split())
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1].strip()
    return text, data.get("usage") or {}


def shorten_line(
    source_language: str,
    target_language: str,
    lines: tuple[str, str, str],
    translation: str,
    limit: int,
    cue_id: int,
    events: list[dict[str, Any]],
) -> list[str]:
    """Shorter versions of a translation, one a try (see REWRITE_TRIES), from the chat model told the source line with
    the lines around it, the translation and the limit; a version with a name the translation does not have (see
    new_names) is sent back with those names even if it fits. A model error ends the tries: the line keeps what it
    has."""
    unit = "characters, not counting spaces" if prompt_language(target_language) == "ja" else (
        "characters, spaces and punctuation included")
    names = {"source": language_name(prompt_language(source_language)),
             "target": language_name(prompt_language(target_language))}
    before, line, after = lines
    floor = rewrite_floor(limit)
    messages = [{"role": "user", "content": REWRITE_PROMPT.format(
        **names, limit=limit, unit=unit, floor=floor, before=before, line=line, after=after, translation=translation)}]
    versions: list[str] = []
    for attempt in range(1, REWRITE_TRIES + 1):
        event: dict[str, Any] = {"target_language": target_language, "rewrite": True, "cue": cue_id,
                                 "attempt": attempt, "limit": limit}
        started = time.perf_counter()
        try:
            text, usage = post_rewrite(messages)
        except (requests.RequestException, RuntimeError, KeyError, IndexError, TypeError, ValueError) as exc:
            event.update(error=f"{type(exc).__name__}: {exc}"[:300], wall_s=round(time.perf_counter() - started, 3))
            events.append(event)
            break
        chars = count_chars(target_language, text)
        made_up = new_names(translation, text)
        event.update(chars=chars, wall_s=round(time.perf_counter() - started, 3),
                     prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
        if made_up:
            event["new_names"] = made_up
        events.append(event)
        if not text:
            break
        versions.append(text)
        rejected = shortening_rejected(text, translation, line, target_language)
        if made_up:
            again = REWRITE_NAMES.format(names=", ".join(f'"{name}"' for name in made_up), limit=limit, unit=unit)
        elif drops_negation(line, text, translation, target_language):
            again = REWRITE_NEGATION.format(floor=floor, limit=limit, unit=unit)
        elif not rejected and floor <= chars <= limit:
            break
        elif rejected or chars < floor:
            again = REWRITE_TOO_SHORT.format(chars=chars, unit=unit, limit=limit, floor=floor)
        else:
            again = REWRITE_AGAIN.format(chars=chars, unit=unit, limit=limit, floor=floor)
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": again}]
    return versions


def process_translation_job(job_id: str, request: TranslationJobRequest) -> None:
    path = translation_status_path(job_id)
    status = read_json(path)
    started = time.perf_counter()
    status.update(status="running", started_at=now_s(), updated_at=now_s())
    write_json_atomic(path, status)
    results: dict[str, list[dict[str, Any]]] = {}
    dub_lines: dict[str, list[dict[str, Any]]] = {}
    events: list[dict[str, Any]] = []
    progress_lock = threading.Lock()
    blocks_done = 0
    languages_done = 0
    # Each language's first-pass chunks count as one block; total is filled in as languages start.
    blocks_total = 0

    def write_progress() -> None:
        status["progress"] = {
            "languages_done": languages_done,
            "languages_total": len(request.target_languages),
            "blocks_done": blocks_done,
            "blocks_total": blocks_total,
        }
        status["updated_at"] = now_s()
        write_json_atomic(path, status)

    def on_block() -> None:
        nonlocal blocks_done
        with progress_lock:
            blocks_done += 1
            write_progress()

    def on_start(n_blocks: int) -> None:
        nonlocal blocks_total
        with progress_lock:
            blocks_total += n_blocks
            write_progress()

    def run_language(target_language: str) -> None:
        nonlocal languages_done
        language_results, language_events, language_dub = translate_items(
            request, target_language, on_block, on_start=on_start)
        with progress_lock:
            results[target_language] = language_results
            events.extend(language_events)
            dub_lines[target_language] = language_dub
            languages_done += 1
            write_progress()

    try:
        run_in_threads(
            [lambda language=language: run_language(language) for language in request.target_languages]
        )
        status.update(status="completed", results=results)
        if request.fit_duration:
            status["dub_lines"] = dub_lines
    except Exception as exc:  # the job fails as a whole; the caller submits it again
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:500])
    status.pop("progress", None)
    calls = [event for event in events if not event.get("rewrite")]
    stats = {
        "source_chars": sum(count_chars(request.source_language, item.text.strip())
                            for item in request.items if not item.context),
        "requests": len(calls),
        "prompt_tokens": sum(int(event.get("prompt_eval_count") or 0) for event in calls),
        "completion_tokens": sum(int(event.get("eval_count") or 0) for event in calls),
        "elapsed_s": elapsed(started),
    }
    if request.fit_duration:
        rewrites = [event for event in events if event.get("rewrite")]
        stats.update(
            rewrite_requests=len(rewrites),
            rewrite_prompt_tokens=sum(int(event.get("prompt_tokens") or 0) for event in rewrites),
            rewrite_completion_tokens=sum(int(event.get("completion_tokens") or 0) for event in rewrites),
            shortened=sum(1 for rows in results.values() for row in rows if row.get("shortened")),
        )
    status.update(
        stats=stats,
        finished_at=now_s(),
        updated_at=now_s(),
    )
    try:
        events_path = translation_dir(job_id) / "events.jsonl"
        events_path.write_text("".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events), encoding="utf-8")
    except OSError:
        pass
    write_json_atomic(path, status)


def fail_unfinished_translations() -> None:
    """Translation jobs run in this process: those queued or running when it stopped will never finish."""
    for path in TRANSLATION_JOB_ROOT.glob("*/status.json"):
        try:
            status = read_json(path)
        except (OSError, ValueError):
            continue
        if status.get("status") in {"queued", "running"}:
            status.pop("progress", None)
            status.update(
                status="failed",
                error="the service restarted before the job finished",
                finished_at=now_s(),
                updated_at=now_s(),
            )
            write_json_atomic(path, status)


fail_unfinished_translations()


# ---- 区分说话人 ----

def speaker_cue_times(cues: list[Cue]) -> list[dict[str, Any]]:
    """交给子进程的字幕时间和文字（按播放顺序）。文字用来把没说完的相邻条合成一轮。"""
    return [{"index": cue.index, "start_ms": srt_ms(cue.start), "end_ms": srt_ms(cue.end), "text": cue.text}
            for cue in cues]


def run_speaker_diarize(audio_path: Path, cues_json: Path, out_path: Path, options: SpeakerOptions) -> dict[str, Any]:
    """起 speaker_diarize.py 子进程（独立 venv），输入 wav + 字幕时间，输出每条字幕的说话人。"""
    args = [SPEAKER_PYTHON, str(SPEAKER_SCRIPT), "--audio", str(audio_path), "--cues", str(cues_json),
            "--out", str(out_path), "--model", SPEAKER_MODEL, "--overlap-model", SPEAKER_OVERLAP_MODEL,
            "--num-threads", str(SPEAKER_NUM_THREADS)]
    if options.num_speakers:
        args += ["--num-speakers", str(int(options.num_speakers))]
    if options.return_embeddings:
        args.append("--return-embeddings")
    if options.diagnostics:
        args.append("--diagnostics")
    if options.per_cue:
        args.append("--per-cue")
    if options.merge_short:
        args.append("--merge-short")
    with model_stats.call(SPEAKER_MODEL_NAME):
        result = subprocess.run(args, capture_output=True, text=True, timeout=SPEAKER_TIMEOUT_S)
        if result.returncode != 0:
            raise RuntimeError(f"speaker diarize exited {result.returncode}: {result.stderr.strip()[-500:]}")
    return read_json(out_path)


def diarize_speakers(job_id: str, media_path: Path, cues: list[Cue],
                     request: SubtitleJobRequest) -> tuple[Optional[list[dict[str, Any]]], dict[str, Any]]:
    """用任务的 16kHz 单声道音轨给每条字幕认一个说话人（PanShi-Speaker-1.0）。成功时在每个 cue 上写 speaker，
    返回每个说话人的汇总和 ok 的 report 片段；任何错都不让任务失败，字幕照出、不带 speaker_id，返回 (None, info)。
    模型目录不存在时 status 为 unavailable。"""
    info: dict[str, Any] = {"status": "ok", "model": SPEAKER_MODEL_NAME,
                            "num_speakers": None, "windows": None, "overlap": None, "elapsed_ms": 0}
    started = time.perf_counter()
    if not Path(SPEAKER_PYTHON).exists():
        info.update(status="unavailable", reason=f"说话人环境没装（{SPEAKER_PYTHON}）")
        return None, info
    if not Path(SPEAKER_MODEL).exists():
        info.update(status="unavailable", reason=f"说话人模型不在（{SPEAKER_MODEL}）")
        return None, info
    speaker_dir = job_dir(job_id) / "speakers"
    speaker_dir.mkdir(parents=True, exist_ok=True)
    try:
        audio_path = extract_audio(media_path)
        cues_json = speaker_dir / "cues.json"
        write_json(cues_json, speaker_cue_times(cues))
        result = run_speaker_diarize(audio_path, cues_json, speaker_dir / "result.json", request.speakers)
        out_cues = result.get("cues") or []
        for position, cue in enumerate(cues):
            out = out_cues[position] if position < len(out_cues) else {}
            cue.speaker = out.get("speaker_id") or ""
            cue.overlap_speakers = [str(x) for x in out.get("overlap_speaker_ids") or [] if x]
            cue.speaker_uncertain = bool(out.get("uncertain"))
        info.update(status="ok", num_speakers=result.get("num_speakers"), windows=result.get("windows"),
                    overlap=result.get("overlap"), review=result.get("review"))
        info["elapsed_ms"] = round(elapsed(started) * 1000)
        return result.get("speakers", []), info
    except Exception as exc:
        for cue in cues:
            cue.speaker = ""
            cue.overlap_speakers = []
            cue.speaker_uncertain = False
        info.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:500],
                    elapsed_ms=round(elapsed(started) * 1000))
        return None, info


def process_job(job_id: str, request: SubtitleJobRequest) -> None:
    request = canonical_request(request)
    total_started = time.perf_counter()
    report: dict[str, Any] = {
        "job_id": job_id,
        "status": "running",
        "created_at": now_s(),
        "source_language": request.source_language,
        "target_languages": request.target_languages,
        "asr_model": ASR_MODEL_NAME,
        "translation_model": MT_MODEL_NAME,
    }
    try:
        update_status(job_id, status="running", stage="download", report_url=public_url(f"/v1/subtitle/jobs/{job_id}/report.json"))
        download = download_media(job_id, request)
        report["download"] = download
        write_json(job_dir(job_id) / "download.json", download)
        media_path = Path(download["path"])
        try:
            report["media_duration_ms"] = round(media_duration_s(media_path) * 1000)
        except Exception as exc:  # only reported, nothing depends on it
            report["media_duration_error"] = f"{type(exc).__name__}: {exc}"[:300]

        source_srt_path = srt_dir(job_id) / "source.srt"
        source_srt_path.parent.mkdir(parents=True, exist_ok=True)
        cues: list[Cue] = []
        report["text_source"] = "asr"
        stt_request = recognition_request(request)
        stt_submit: Optional[dict[str, Any]] = None
        audio_path = media_path
        fill_error = ""
        report["subtitle_source"] = request.subtitle_source
        report["has_audio_track"] = has_audio = has_audio_track(media_path)
        if prompt_language(request.source_language) == "auto":
            if not has_audio:
                fail_subtitle_job(
                    job_id, report, total_started, "language_probe", language_probe_error("no_audio"),
                )
                return
            if request.video_url:
                update_status(job_id, stage="extract_audio")
                audio_path = extract_audio(media_path)
            request, stop = resolve_auto_source_language(job_id, audio_path, request, report, total_started)
            if stop:
                return
            stt_request = recognition_request(request)
        if request.source_cues:
            cues = given_cues(request.source_cues)
            report["text_source"] = "source_srt"
        elif request.video_url and request.subtitle_source in ("auto", "subtitle_track"):
            update_status(job_id, stage="subtitle_track")
            cues, report["subtitle_track"] = subtitle_track_cues(job_id, media_path, request)
            if cues:
                report["text_source"] = "subtitle_track"
        if ALIGNER_URL and has_audio and (request.video_url or cues):
            # Recognition fills the speech the subtitles miss. It starts now, to run while OCR reads the picture
            # and the cues are aligned; if the video turns out to have no subtitles, it is the source instead.
            try:
                if request.video_url and audio_path == media_path:
                    update_status(job_id, stage="extract_audio")
                    audio_path = extract_audio(media_path)
                stt_submit = start_recognition(job_id, audio_path, stt_request, report)
            except Exception as exc:  # costs only the fill; without subtitles recognition is tried again below
                fill_error = f"{type(exc).__name__}: {exc}"[:500]
        if request.video_url and not cues and request.subtitle_source in ("auto", "ocr"):
            update_status(job_id, stage="ocr")
            cues, report["ocr"] = burned_subtitle_cues(job_id, media_path, request)
            if cues:
                report["text_source"] = "ocr"
        if request.video_url and not request.source_cues and request.subtitle_source != "asr":
            report["video_subtitles"] = video_subtitles(report)
        if cues:
            # The caller's or the video's own subtitles: their text and cue breaks, timed to the speech where possible.
            update_status(job_id, stage="align")
            cues, report["alignment"] = align_subtitle_cues(job_id, media_path, cues, request)
            if stt_submit:
                update_status(job_id, stage="fill_gaps")
                cues, report["gap_fill"] = fill_gaps(job_id, cues, stt_submit, stt_request, report)
            elif fill_error:
                report["gap_fill"] = {"status": "failed", "reason": fill_error}
            write_srt(source_srt_path, cues, {})
        elif not has_audio:
            # No sound and no subtitles: there is no speech, so the source has no cues (not a failed job).
            report["stt"] = {"status": "skipped", "reason": "no_audio_track"}
            write_srt(source_srt_path, cues, {})
        else:
            if stt_submit is None:
                if request.video_url and audio_path == media_path:
                    update_status(job_id, stage="extract_audio")
                    audio_path = extract_audio(media_path)
                stt_submit = start_recognition(job_id, audio_path, stt_request, report)
            if not finish_recognition(job_id, stt_submit, stt_request, report, source_srt_path):
                report["status"] = "failed"
                report["failure_stage"] = "stt_gate"
                report["total_wall_s"] = elapsed(total_started)
                write_json(report_path(job_id), report)
                gate = (report.get("stt") or {}).get("production_gate") if isinstance(report.get("stt"), dict) else {}
                reasons = gate.get("reasons") if isinstance(gate, dict) else None
                detail = ", ".join(str(item) for item in reasons[:5]) if reasons else ""
                error = "STT production gate failed"
                if detail:
                    error = f"{error}: {detail}"
                update_status(job_id, status="failed", stage="stt_gate", failed_stage="stt_gate", error=error)
                return
            raw_cues = [cue for cue in parse_srt(source_srt_path) if cue.text]
            raw_cues, stop = apply_language_mismatch(
                job_id, raw_cues, request, report, audio_path, source_srt_path, stt_request,
            )
            if stop:
                return
            cues = drop_foreign_cues(raw_cues, request.source_language, report)
            if request.merge_sentences:
                cues = merge_cues_by_continues(cues, request.max_chars, request.max_cue_duration_ms)
            write_srt(source_srt_path, cues, {})
        report["source_srt"] = {
            "cue_count": len(cues),
            "srt_url": public_url(f"/v1/subtitle/jobs/{job_id}/srt/source"),
        }
        # 区分说话人：源字幕定稿后、cues.json 写出前。出错不让任务失败，只是字幕不带 speaker_id。
        speakers_summary: Optional[list[dict[str, Any]]] = None
        speakers_reason: Optional[str] = None
        if request.speakers.enabled:
            update_status(job_id, stage="speakers")
            speakers_summary, report["speakers"] = diarize_speakers(job_id, media_path, cues, request)
            if report["speakers"].get("status") in {"unavailable", "failed"}:
                speakers_reason = str(report["speakers"].get("reason") or report["speakers"]["status"])
                add_job_warning(job_id, report, f"speakers: {speakers_reason}")
        speakers_review = report["speakers"].get("review") if speakers_summary is not None else None
        write_source_cues(job_id, cues, report, request.max_cue_duration_ms, request.source_language,
                          speakers_summary, speakers_reason=speakers_reason, speakers_review=speakers_review)

        translations: dict[str, Any] = {}
        update_status(job_id, stage="translate", translation_total_languages=len(request.target_languages))
        for target_language in request.target_languages:
            if target_language not in TARGET_NAMES:
                raise RuntimeError(f"unsupported target language: {target_language}")
        translations = translate_job_languages(job_id, request, cues)
        report["translations"] = translations

        status = "completed" if all(item.get("status") == "completed" for item in translations.values()) else "partial"
        report["status"] = status
        report["total_wall_s"] = elapsed(total_started)
        report["srt_urls"] = artifact_urls(job_id, request.target_languages, request.source_language)
        write_json(report_path(job_id), report)
        update_status(
            job_id,
            status=status,
            stage="done",
            total_wall_s=report["total_wall_s"],
            srt_urls=report["srt_urls"],
            report_url=public_url(f"/v1/subtitle/jobs/{job_id}/report.json"),
        )
    except Exception as exc:
        # The stage it failed in (download, ocr, submit_stt …) tells a caller whether the link or the service is to blame.
        failed_stage = read_json(status_path(job_id)).get("stage") if status_path(job_id).exists() else None
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["failure_stage"] = failed_stage
        report["total_wall_s"] = elapsed(total_started)
        write_json(report_path(job_id), report)
        update_status(
            job_id,
            status="failed",
            stage="failed",
            failed_stage=failed_stage,
            error=report["error"],
            total_wall_s=report["total_wall_s"],
        )


def cues_path(job_id: str) -> Path:
    return job_dir(job_id) / "cues.json"


def write_source_cues(job_id: str, cues: list[Cue], report: dict[str, Any], max_duration_ms: int,
                      source_language: str, speakers: Optional[list[dict[str, Any]]] = None,
                      speakers_reason: Optional[str] = None,
                      speakers_review: Optional[dict[str, Any]] = None) -> None:
    """The source subtitles as data (cues.json): what a caller turning them into its own format needs, without
    parsing the SRT or the report. Each cue carries its risk flags (see source_risk_flags); source_chars is the
    characters of all of them (see count_chars). When speaker diarization ran (speakers is not None), each cue also
    carries speaker_id and the file gets a top-level speakers list; otherwise there are no speaker fields. Subtitles
    read off the picture carry box (null on a cue filled in from recognition), and a video job that looked at the
    video's own subtitles has video_subtitles (see video_subtitles)."""
    flags = source_risk_flags(cues, max_duration_ms, source_language, report.get("text_source"))
    score_breaks = report.get("text_source") == "asr"
    from opus_sidecar_stt_to_srt import continues_next_score
    cue_dicts: list[dict[str, Any]] = []
    for i, (cue, cue_flags) in enumerate(zip(cues, flags)):
        entry = {"index": cue.index, "start_ms": srt_ms(cue.start), "end_ms": srt_ms(cue.end), "text": cue.text,
                 "risk_flags": cue_flags}
        if score_breaks and i + 1 < len(cues):
            gap = srt_ms(cues[i + 1].start) - srt_ms(cue.end)
            entry["continues_next"] = round(continues_next_score(cue.text, cues[i + 1].text, gap), 3)
        else:
            entry["continues_next"] = 0
        if report.get("text_source") == "ocr":
            entry["box"] = cue.box
        if speakers is not None:
            entry["speaker_id"] = cue.speaker or None
            if cue.overlap_speakers:
                entry["overlap_speaker_ids"] = cue.overlap_speakers
            if cue.speaker_uncertain and "speaker_uncertain" not in cue_flags:
                entry["risk_flags"] = cue_flags + ["speaker_uncertain"]
        cue_dicts.append(entry)
    payload: dict[str, Any] = {
        "job_id": job_id,
        "text_source": report.get("text_source"),
        "media_duration_ms": report.get("media_duration_ms"),
        "source_chars": sum(count_chars(source_language, cue.text) for cue in cues),
        "cues": cue_dicts,
        "build_commit": BUILD_COMMIT,
    }
    spans = singing_spans(cues, source_language, max_duration_ms)
    if spans:
        payload["music_spans"] = [{"start_ms": start, "end_ms": end} for start, end in spans]
    if report.get("detected_language"):
        payload["detected_language"] = report["detected_language"]
    if speakers_reason:
        payload["speakers_reason"] = speakers_reason
    if speakers_review:
        payload["speakers_review"] = speakers_review
    if "video_subtitles" in report:
        payload["video_subtitles"] = report["video_subtitles"]
    if speakers is not None:
        payload["speakers"] = speakers
    write_json_atomic(cues_path(job_id), payload)


KANA_RE = re.compile(r"[\u3040-\u30ff]")
LATIN_RE = re.compile(r"[A-Za-z]")
HANGUL_RE = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
SINGING_WINDOW_MS = 8000
SINGING_MERGE_MS = 12_000
SINGING_MIN_SPAN_MS = 6_000
SINGING_MAX_UNITS_PER_S = 1.5
SINGING_INSERT_GAP_MS = 1_500
SINGING_INSERT_MAX_UNITS_PER_S = 2.0
SINGING_PERIOD_MAX_MS = 5_000
# 整条只剩这些字的是语气词：不当唱段种子，也不并进 12s 簇（片头前一声「啊」）。
SINGING_FILLER_UNITS = frozenset("啊嗯哦噢呀唉唔哇哼")
LANGUAGE_MISMATCH_RATIO = 0.30
JOINS_NEXT_THRESHOLD = 0.7
_CLAUSE_SPLIT_RE = re.compile(r"[，。、,.]+")


def cue_overlaps_neighbour(cues: list[Cue], index: int) -> bool:
    """True when cue `index` overlaps another cue in time (nested or crossing)."""
    start, end = srt_ms(cues[index].start), srt_ms(cues[index].end)
    for i, cue in enumerate(cues):
        if i == index:
            continue
        other_start, other_end = srt_ms(cue.start), srt_ms(cue.end)
        if start < other_end and other_start < end:
            return True
    return False


def _is_filler_cue(cue: Cue) -> bool:
    """True when the cue is only an interjection (啊 / 嗯 / …), punctuation ignored."""
    units = text_units(cue.text)
    return len(units) == 1 and units[0] in SINGING_FILLER_UNITS


def _is_period_fragment(cue: Cue) -> bool:
    units = text_units(cue.text)
    if not 1 <= len(units) <= 3:
        return False
    if _is_filler_cue(cue):
        return False
    if srt_ms(cue.end) - srt_ms(cue.start) > SINGING_PERIOD_MAX_MS:
        return False
    stripped = cue.text.strip()
    return not stripped.endswith(("！", "!", "？", "?"))


def _is_clause_fragment(cue: Cue) -> bool:
    """A cue of several 1–3 unit clauses (让爱，让爱，让爱 / my mind.爱。) is a lyric fragment."""
    stripped = cue.text.strip()
    if not stripped or stripped.endswith(("！", "!", "？", "?")):
        return False
    parts = [part for part in _CLAUSE_SPLIT_RE.split(stripped) if part.strip()]
    if len(parts) < 2:
        return False
    return all(1 <= len(text_units(part)) <= 3 for part in parts)


def _is_singing_seed(cue: Cue) -> bool:
    return _is_period_fragment(cue) or _is_clause_fragment(cue)


def _is_mixed_script(cue: Cue, source_language: str) -> bool:
    if base_language(source_language) != "zh":
        return False
    return bool(LATIN_RE.search(cue.text) or HANGUL_RE.search(cue.text) or KANA_RE.search(cue.text))


def _is_lyric_bridge(cue: Cue) -> bool:
    """A 4–6 unit fragment with no sentence-final mark, short enough to sit inside a lyric line."""
    units = text_units(cue.text)
    if not 4 <= len(units) <= 6:
        return False
    stripped = cue.text.strip()
    if stripped.endswith(("！", "!", "？", "?", "。", ".")):
        return False
    return srt_ms(cue.end) - srt_ms(cue.start) <= 2000


def _is_singing_absorbable(cue: Cue, source_language: str, max_duration_ms: int) -> bool:
    """Cues that may start or continue a singing cluster. Long lines join afterwards, not here,
    so a nearby 8-second dialogue line does not pull 走吧 / 走吧 into a song.
    A lone 啊 / 嗯 is not absorbable: it must not pull the opening-song cluster 2–3 s early."""
    if _is_filler_cue(cue):
        return False
    if _is_singing_seed(cue) or _is_lyric_bridge(cue):
        return True
    return _is_mixed_script(cue, source_language)


def _is_singing_edge(cue: Cue, source_language: str, max_duration_ms: int) -> bool:
    if _is_singing_absorbable(cue, source_language, max_duration_ms):
        return True
    return srt_ms(cue.end) - srt_ms(cue.start) > max_duration_ms


def singing_mask(cues: list[Cue], source_language: str = "zh", max_duration_ms: int = 7000) -> list[bool]:
    """Which cues look like singing/music rather than dialogue.

    Seeds are short lyric fragments. They only count inside a low-rate window (at
    least 6 s, under 1.5 units/s), so dense dialogue (喂 / 哥 / 对) is not marked.
    Absorbable neighbours — mixed script or a line longer than max_cue_duration_ms —
    join the same window. Isolated 1–3 unit fragments spanning 1.5–6 s (or a pair of
    1-unit fragments more than 1.5 s apart) are an insert song. A lone 啊 / 嗯 does
    not join a cluster. Dialogue between two windows stays out and splits the span.
    """
    n = len(cues)
    mask = [False] * n
    if n == 0 or base_language(source_language) not in {"zh", "ja"}:
        return mask
    seed = [_is_singing_seed(cue) for cue in cues]
    absorb = [_is_singing_absorbable(cue, source_language, max_duration_ms) for cue in cues]
    starts = [srt_ms(cue.start) for cue in cues]
    ends = [srt_ms(cue.end) for cue in cues]
    units = [text_units(cue.text) for cue in cues]

    clusters: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not absorb[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and absorb[j + 1] and starts[j + 1] - ends[j] <= SINGING_MERGE_MS:
            j += 1
        clusters.append((i, j))
        i = j + 1

    for first, last in clusters:
        span_ms = max(1, ends[last] - starts[first])
        n_units = sum(len(units[k]) for k in range(first, last + 1))
        density = n_units / (span_ms / 1000)
        n_seeds = sum(1 for k in range(first, last + 1) if seed[k])
        unique = len({" ".join(units[k]) for k in range(first, last + 1) if seed[k]})
        mixed = any(_is_mixed_script(cues[k], source_language) for k in range(first, last + 1))
        singles = [k for k in range(first, last + 1) if seed[k] and len(units[k]) == 1]
        overlapped = any(cue_overlaps_neighbour(cues, k) for k in range(first, last + 1))
        strong = False
        varied = mixed or span_ms >= 12_000 or unique >= 6
        if span_ms >= SINGING_MIN_SPAN_MS and density <= SINGING_MAX_UNITS_PER_S and n_seeds >= 2 and varied:
            strong = True
        if len(singles) >= 2 and starts[singles[-1]] - ends[singles[0]] >= SINGING_INSERT_GAP_MS \
                and density <= SINGING_MAX_UNITS_PER_S:
            strong = True
        all_period = last >= first and all(_is_period_fragment(cues[k]) for k in range(first, last + 1))
        if all_period and n_seeds >= 2 and SINGING_INSERT_GAP_MS <= span_ms < SINGING_MIN_SPAN_MS \
                and density <= SINGING_INSERT_MAX_UNITS_PER_S:
            strong = True
        if mixed and n_seeds >= 3 and span_ms >= 1500:
            strong = True
        if overlapped and n_seeds >= 2:
            strong = True
        if n_seeds >= 1 and any(repeats_within(units[k]) for k in range(first, last + 1)):
            strong = True
        if strong:
            for k in range(first, last + 1):
                mask[k] = True

    edge = [_is_singing_edge(cue, source_language, max_duration_ms) for cue in cues]
    for i in range(n):
        if mask[i] or not edge[i]:
            continue
        for k in range(n):
            if not mask[k]:
                continue
            if min(abs(starts[i] - ends[k]), abs(starts[k] - ends[i])) <= 1000:
                mask[i] = True
                break
    return mask


def singing_spans(cues: list[Cue], source_language: str = "zh", max_duration_ms: int = 7000) -> list[tuple[int, int]]:
    """Merged [start_ms, end_ms] of consecutive singing cues (gap under 12 s stays one span)."""
    mask = singing_mask(cues, source_language, max_duration_ms)
    spans: list[tuple[int, int]] = []
    current: Optional[tuple[int, int]] = None
    last_end = -10_000
    for cue, flagged in zip(cues, mask):
        if not flagged:
            continue
        start, end = srt_ms(cue.start), srt_ms(cue.end)
        if current is None or start - last_end > SINGING_MERGE_MS:
            if current is not None:
                spans.append(current)
            current = (start, end)
        else:
            current = (current[0], max(current[1], end))
        last_end = end
    if current is not None:
        spans.append(current)
    return spans


def detect_language_mismatch(cues: list[Cue], source_language: str) -> Optional[str]:
    """ja when a Chinese job has kana on enough cues; None when the source matches or the sample is too small."""
    if not cues:
        return None
    wanted = base_language(source_language)
    if wanted == "auto":
        kana_n = sum(1 for cue in cues if KANA_RE.search(cue.text))
        return "ja" if kana_n / len(cues) >= LANGUAGE_MISMATCH_RATIO else "zh"
    if wanted == "zh":
        kana_n = sum(1 for cue in cues if KANA_RE.search(cue.text))
        if kana_n / len(cues) >= LANGUAGE_MISMATCH_RATIO:
            return "ja"
    return None


def apply_language_mismatch(
    job_id: str,
    cues: list[Cue],
    request: "SubtitleJobRequest",
    report: dict[str, Any],
    audio_path: Path,
    source_srt_path: Path,
    stt_request: "SubtitleJobRequest",
) -> tuple[list[Cue], bool]:
    """Flag, redo, or fail when recognized text does not match source_language. stop=True means the job ended."""
    if prompt_language(request.source_language) == "auto":
        return cues, False
    detected = detect_language_mismatch(cues, request.source_language)
    if not detected:
        return cues, False
    report["detected_language"] = detected
    label = LANGUAGE_LABELS.get(detected, detected)
    warning = f"检测为{label}（请求 {request.source_language}）"
    add_job_warning(job_id, report, warning)
    mode = request.language_mismatch
    if mode == "fail":
        report["status"] = "failed"
        report["failure_stage"] = "language"
        report["error"] = warning
        write_json(report_path(job_id), report)
        update_status(job_id, status="failed", stage="language", failed_stage="language", error=warning)
        return cues, True
    if mode == "redo":
        updated = request.model_copy(update={"source_language": detected}) if hasattr(request, "model_copy") else request.copy(update={"source_language": detected})
        new_stt = recognition_request(updated)
        submit = start_recognition(job_id, audio_path, new_stt, report)
        if finish_recognition(job_id, submit, new_stt, report, source_srt_path):
            cues = drop_foreign_cues(
                [cue for cue in parse_srt(source_srt_path) if cue.text], detected, report,
            )
        request.source_language = detected
        report["source_language"] = detected
    return cues, False


def merge_cues_by_continues(cues: list[Cue], max_chars: int, max_duration_ms: int) -> list[Cue]:
    from opus_sidecar_stt_to_srt import SubtitleSegment, merge_by_continues

    segments = [SubtitleSegment(srt_ms(cue.start), srt_ms(cue.end), cue.text, cue.speaker) for cue in cues]
    merged = merge_by_continues(segments, max_chars=max_chars, max_duration_ms=max_duration_ms)
    return [Cue(index, srt_time(seg.start_ms), srt_time(seg.end_ms), seg.text, speaker=seg.speaker or "")
            for index, seg in enumerate(merged, start=1)]


def add_job_warning(job_id: str, report: dict[str, Any], message: str) -> None:
    report.setdefault("warnings", []).append(message)
    current = read_json(status_path(job_id)) if status_path(job_id).exists() else {}
    warnings = list(current.get("warnings") or [])
    warnings.append(message)
    update_status(job_id, warnings=warnings)


# Source cues worth a look, flagged in cues.json; nothing is changed or dropped for them.
SPARSE_MIN_MS = 8000  # a cue this long or longer with fewer than SPARSE_CHARS_PER_SECOND units a second is sparse
SPARSE_CHARS_PER_SECOND = 1.0
# Scripts written a character a word, compared character by character (Han, Hiragana, Katakana, Hangul).
UNIT_CHARS = re.compile(
    "[\u2e80-\u2e99\u2e9b-\u2ef3\u2f00-\u2fd5\u3005\u3007\u3021-\u3029\u3038-\u303b"
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufa6d\ufa70-\ufad9\U00020000-\U0003134f"
    "\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fd-\u30ff\u31f0-\u31ff\u32d0-\u32fe\u3300-\u3357"
    "\uff66-\uff6f\uff71-\uff9d\u1100-\u11ff\u302e\u302f\u3131-\u318e\u3200-\u321e\u3260-\u327e"
    "\ua960-\ua97c\uac00-\ud7a3\ud7b0-\ud7c6\ud7cb-\ud7fb\uffa0-\uffbe\uffc2-\uffc7\uffca-\uffcf"
    "\uffd2-\uffd7\uffda-\uffdc]"
)


def source_risk_flags(cues: list[Cue], max_duration_ms: int, source_language: str = "zh",
                      text_source: Optional[str] = None) -> list[list[str]]:
    """Risk flags of each source cue, in this order:
    - repetition: one stretch repeated within the cue (repeats_within), or the cue's text the same as its
      neighbours' (repeats_across): mostly music or a voice that is not a line, recognized as text;
    - long_duration: longer than max_duration_ms;
    - sparse: SPARSE_MIN_MS or longer with fewer than SPARSE_CHARS_PER_SECOND units a second;
    - singing: a singing/music window (short period-fragments, overlap, Latin in a Chinese job);
    - joins_next: ASR cut likely mid-sentence (only when text_source is asr; not on singing cues)."""
    from opus_sidecar_stt_to_srt import continues_next_score

    units = [text_units(cue.text) for cue in cues]
    keys = [" ".join(cue_units) for cue_units in units]
    singing = singing_mask(cues, source_language, max_duration_ms)
    out: list[list[str]] = []
    for i, cue in enumerate(cues):
        flags: list[str] = []
        if repeats_within(units[i]) or repeats_across(keys, units, i):
            flags.append("repetition")
        duration = srt_ms(cue.end) - srt_ms(cue.start)
        if duration > max_duration_ms:
            flags.append("long_duration")
        if duration > SPARSE_MIN_MS and len(units[i]) / (duration / 1000) < SPARSE_CHARS_PER_SECOND:
            flags.append("sparse")
        if singing[i]:
            flags.append("singing")
        if text_source == "asr" and "singing" not in flags and i + 1 < len(cues):
            gap = srt_ms(cues[i + 1].start) - srt_ms(cue.end)
            if continues_next_score(cue.text, cues[i + 1].text, gap) >= JOINS_NEXT_THRESHOLD:
                flags.append("joins_next")
        out.append(flags)
    return out


def text_units(text: str) -> list[str]:
    """The units a cue is compared in: a Han, kana or Hangul character each; letters and digits by the word,
    lowercased; punctuation and spaces only separate."""
    units: list[str] = []
    word: list[str] = []
    for char in text:
        if UNIT_CHARS.match(char):
            if word:
                units.append("".join(word).lower())
                word = []
            units.append(char)
        elif char.isalpha() or char.isdecimal():
            word.append(char)
        elif word:
            units.append("".join(word).lower())
            word = []
    if word:
        units.append("".join(word).lower())
    return units


def repeats_within(units: list[str]) -> bool:
    """The cue is one stretch of period p laid end to end (the last time may be cut short), at least twice; a period
    of one or two units must come three times, so that 快走快走 or 林清林清 is not flagged. Under 4 units is not judged."""
    n = len(units)
    if n < 4:
        return False
    for period in range(1, n // 2 + 1):
        if n // period < (3 if period <= 2 else 2):
            continue
        if all(units[i] == units[i - period] for i in range(period, n)):
            return True
    return False


def repeats_across(keys: list[str], units: list[list[str]], i: int) -> bool:
    """Cue i reads the same as its neighbours: three or more in a row, or two in a row of 4 units or more."""
    if not keys[i]:
        return False
    start = end = i
    while start > 0 and keys[start - 1] == keys[i]:
        start -= 1
    while end < len(keys) - 1 and keys[end + 1] == keys[i]:
        end += 1
    run = end - start + 1
    return run >= 3 or (run == 2 and len(units[i]) >= 4)


# ---- 字幕压制（/v1/subtitle/renders）----

def render_dir(job_id: str) -> Path:
    return RENDER_ROOT / job_id


def render_status_path(job_id: str) -> Path:
    return render_dir(job_id) / "status.json"


def render_video_path(job_id: str) -> Path:
    return render_dir(job_id) / "output.mp4"


def update_render_status(job_id_value: str, **updates: Any) -> None:
    with status_lock:
        path = render_status_path(job_id_value)
        current = read_json(path) if path.exists() else {}
        current.update(updates)
        current["updated_at"] = now_s()
        write_json_atomic(path, current)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def download_video(url: str, dest_dir: Path, timeout_s: int = 300) -> Path:
    """下载成片要压的视频，和字幕任务一样拦大小、不走代理；m3u8 同样由 ffmpeg 拉分片拼成 mp4。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    session = http_session()
    headers = {"User-Agent": "cloud-subtitle-pipeline/1.0"}
    with session.get(url, headers=headers, stream=True, timeout=(15, timeout_s)) as response:
        response.raise_for_status()
        if is_hls(response):
            path = dest_dir / "input.mp4"
            download_hls(session, response, headers, path, timeout_s)
            return path
        path = dest_dir / f"input{suffix_from_url(str(response.url), response.headers.get('content-type'))}"
        size = 0
        with path.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError(f"download exceeds max size {MAX_DOWNLOAD_BYTES} bytes")
                output.write(chunk)
    return path


def video_dimensions(path: Path) -> tuple[int, int]:
    """显示出来的宽高：竖拍视频带 90/270 度旋转信息，ffmpeg 解码时转正，宽高跟着对调。"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe exited {result.returncode}: {result.stderr.strip()[-300:]}")
    streams = (json.loads(result.stdout or "{}").get("streams") or [])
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
    return width, height


def first_audio_codec(path: Path) -> Optional[str]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "json",
         str(path)],
        capture_output=True, text=True, timeout=120,
    )
    streams = (json.loads(result.stdout or "{}").get("streams") or []) if result.returncode == 0 else []
    return streams[0].get("codec_name") if streams else None


# mp4 能直接收的音频编码，直接拷不重编。
MP4_AUDIO_COPY_CODECS = {"aac", "mp3", "ac3", "eac3", "alac"}


def text_rows(spans: list[tuple[float, float]], height: int) -> Optional[tuple[float, float]]:
    """字幕文字本身占的那几行（占画面高度的比例）：文字框上沿取第 2 百分位、下沿取第 98 百分位（去掉偶发
    认错的），上下各留 RENDER_COVER_PAD_LINES 个行高。spans 是各个文字框的（上沿, 下沿）像素。"""
    spans = [(top, bottom) for top, bottom in spans if bottom > top]
    if not spans or height <= 0:
        return None
    tops = sorted(top for top, _ in spans)
    bottoms = sorted(bottom for _, bottom in spans)
    pad = RENDER_COVER_PAD_LINES * statistics.median(bottom - top for top, bottom in spans)
    top = tops[int(0.02 * (len(tops) - 1))] - pad
    bottom = bottoms[int(round(0.98 * (len(bottoms) - 1)))] + pad
    return clamp01(top / height), clamp01(bottom / height)


def cap_region(region: tuple[float, float]) -> tuple[float, float]:
    """自动认出的区域超过 RENDER_COVER_MAX 多半是把画面里别的字也算进来了，按中线收到这个高度。"""
    top, bottom = region
    if bottom - top <= RENDER_COVER_MAX:
        return region
    centre = (top + bottom) / 2
    return shift_into_frame(centre - RENDER_COVER_MAX / 2, centre + RENDER_COVER_MAX / 2)


def fit_new_subtitles(region: tuple[float, float], style: RenderStyle, cues: list[RenderCue],
                      width: int = 0, height: int = 0) -> tuple[float, float]:
    """盖住的区域装不下新字幕（多为双语两行）时按中线撑开，免得新字幕伸出底带。知道画面宽高（像素）时行数按
    build_ass 断好的算，不知道就只数字幕里自带的换行。"""
    main = RENDER_BASE_FONT_FRACTION * RENDER_FONT_SIZES[style.font_size]
    top_size = main * RENDER_TOP_FONT_RATIO
    main_px, top_px = render_font_px(style, height) if height > 0 else (0, 0)

    def rows(text: str, font_px: int) -> int:
        if width > 0 and font_px > 0:
            text = wrap_render_text(latin_quotes(text), font_px, render_line_px(width))
        return text.count("\n") + 1

    tallest = max((rows(cue.text, main_px) * main
                   + (rows(cue.top_text, top_px) * top_size if cue.top_text else 0)) for cue in cues)
    need = min(1.0, tallest * RENDER_LINE_HEIGHT + main)  # 上下各留半个字号
    top, bottom = region
    if bottom - top >= need:
        return region
    centre = (top + bottom) / 2
    return shift_into_frame(centre - need / 2, centre + need / 2)


def shift_into_frame(top: float, bottom: float) -> tuple[float, float]:
    """把伸出画面上下边的区域整体挪回画面里，高度不变（比画面还高就取整个画面）。"""
    if bottom > 1:
        top, bottom = top - (bottom - 1), 1.0
    if top < 0:
        top, bottom = 0.0, min(1.0, bottom - top)
    return top, bottom


def ocr_zone_fraction_from_job(source_job_id: str, height: int = 0) -> Optional[tuple[float, float]]:
    """上一轮字幕任务 OCR 认定的字幕行位置，换成占画面高度的比例；那次没走 OCR 就返回 None。
    优先按那次读出的各条字幕的文字框（ocr/cues.json，要知道画面高 height）；没有就退回那次 OCR 读的整条带子
    （比文字本身宽出两三行）。"""
    if not re.fullmatch(r"[0-9a-f]{32}", source_job_id or ""):
        return None
    path = report_path(source_job_id)
    if not path.exists():
        return None
    try:
        ocr = (read_json(path).get("ocr") or {})
        if not ocr.get("used"):
            return None
        cues_path = job_dir(source_job_id) / "ocr" / "cues.json"
        if height > 0 and cues_path.exists():
            boxes = [cue.get("box") for cue in read_json(cues_path)]
            rows = text_rows([(box[1], box[3]) for box in boxes if isinstance(box, list) and len(box) == 4], height)
            if rows is not None:
                return rows
        band = ocr.get("band")
        if isinstance(band, list) and len(band) == 2:
            return clamp01(band[0]), clamp01(band[1])
    except (OSError, ValueError, TypeError):
        return None
    return None


def live_ocr_zone(video_path: Path, work_dir: Path) -> Optional[tuple[float, float]]:
    """现场抽样读一次画面，认出字幕行的位置（同 video_url 的抽样步骤），返回占画面高度的比例；认不出返回 None。"""
    if not Path(OCR_PYTHON).exists():
        return None
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        duration_s = media_duration_s(video_path)
        count = int(min(OCR_PROBE_MAX_FRAMES, max(OCR_PROBE_MIN_FRAMES, duration_s // OCR_PROBE_EVERY_S)))
        if count <= 0:
            return None
        times = [(index + 0.5) * duration_s / count for index in range(count)]
        probe = run_ocr(video_path, work_dir / "probe.json", OCR_PROBE_READ_BAND, 900, "zh-hans", times_s=times)
        width, height, frames = int(probe["width"]), int(probe["height"]), probe["frames"]
        script = LANGUAGE_SCRIPTS["zh"]
        moving_seen = moving_keys(frames, ANY_LETTER)
        stoplist = watermark_keys(frames, width, script, skip=moving_seen)
        with_subtitles = sum(1 for frame in frames
                             if subtitle_lines(frame["lines"], width, script, stoplist=stoplist, height=height))
        if not frames or with_subtitles < max(3, OCR_MIN_SUBTITLE_SHARE * len(frames)):
            return None
        if not subtitle_rows_stable(frames, width, height, script, stoplist):
            return None
        low, high, line_height = subtitle_zone(frames, width, height, script, stoplist)
        spans = [(line[3], line[5]) for frame in frames
                 for line in subtitle_lines(frame["lines"], width, script, (low, high), stoplist, 2 * line_height)]
        return text_rows(spans, height)
    except Exception:
        return None


def crop_cut(region: tuple[float, float]) -> tuple[float, float]:
    """裁掉的一段：从原字幕行一直到较近的画面上/下边（字幕行中线在下半部就裁下面）。"""
    top, bottom = region
    return (top, 1.0) if top + bottom >= 1 else (0.0, bottom)


def resolve_cover(request: RenderJobRequest, video_path: Path, work_dir: Path, height: int = 0, width: int = 0,
                  ) -> tuple[Optional[tuple[float, float]], Optional[tuple[float, float]], dict[str, Any]]:
    """盖哪里：请求里的 region > source_job_id 那次任务 OCR 认定的字幕行位置 > 现场按 OCR 抽样认一次。
    请求给的 region 原样用；自动认出的按字幕文字本身的上下沿，最高 RENDER_COVER_MAX，装不下新字幕就撑开。
    band 盖字幕行那一条；crop_* 从字幕行裁到较近的画面边（超过 RENDER_CROP_MAX 不裁），crop_pad 的新字幕放在补的
    黑边里（装不下就多裁一点），crop_scale 的放回原字幕的位置。
    返回（新字幕放在哪个区域或 None，盖住/裁掉的区域或 None，cover 报告），区域都是占画面高度的比例。
    height / width 是画面高、宽（像素），按上一轮文字框算位置、算新字幕断成几行要用。"""
    mode = request.cover.mode
    info: dict[str, Any] = {"applied": False, "mode": mode, "region": None, "reason": None}
    region: Optional[tuple[float, float]] = None
    area: Optional[tuple[float, float]] = None
    auto = request.cover.region is None
    if not auto:
        region = (clamp01(request.cover.region.top), clamp01(request.cover.region.bottom))
    elif request.cover.source_job_id:
        region = ocr_zone_fraction_from_job(request.cover.source_job_id, height)
        if region is None:
            info["reason"] = "source_job_id 那次任务没有画面字幕位置"
    if region is None and mode != "none":
        region = live_ocr_zone(video_path, work_dir / "ocr")
        if region is None and not info["reason"]:
            info["reason"] = "没认出画面字幕位置"
    if region is not None and region[1] <= region[0]:
        region = None
        info["reason"] = "字幕行区域无效（bottom 不大于 top）"
    if region is not None and auto:
        region = cap_region(region)
    fit = auto and bool(request.cues)
    if region is not None and mode == "band":
        if fit:
            region = fit_new_subtitles(region, request.style, request.cues, width, height)
        area = region
    elif region is not None and mode in RENDER_CROP_MODES:
        area = crop_cut(region)
        if mode == "crop_pad" and fit:
            area = fit_new_subtitles(area, request.style, request.cues, width, height)
        elif fit:
            region = fit_new_subtitles(region, request.style, request.cues, width, height)
        if area[1] - area[0] > RENDER_CROP_MAX:
            info["reason"] = f"要裁掉画面的 {area[1] - area[0]:.0%}，超过 {RENDER_CROP_MAX:.0%}（原字幕离画面上下边太远）"
            area = None
        elif mode == "crop_pad":
            region = area
    shown = area or region
    if shown is not None:
        info["region"] = {"top": round(shown[0], 4), "bottom": round(shown[1], 4)}
    info["applied"] = area is not None
    if mode != "none" and area is None and not info["reason"]:
        info["reason"] = "没认出画面字幕位置"
    return region, area, info


def ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    return f"{ms // 3600000:d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000 // 10:02d}"


_CJK_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_CURLY_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def latin_quotes(text: str) -> str:
    """不含中日韩文字的行（英文等）把弯引号换成直引号：压字幕用的中日韩字体里弯引号是全角字形，
    英文里会排成 what’ s 这样多出半个字的空白。"""
    return text if _CJK_CHAR.search(text) else text.translate(_CURLY_QUOTES)


def render_font_px(style: RenderStyle, height: int) -> tuple[int, int]:
    """正文、上方原文的字号（像素）。"""
    main_size = max(1, round(height * RENDER_BASE_FONT_FRACTION * RENDER_FONT_SIZES[style.font_size]))
    return main_size, max(1, round(main_size * RENDER_TOP_FONT_RATIO))


def render_line_px(width: int) -> int:
    """一行字幕最宽多少像素。"""
    return width - 2 * max(20, round(width * RENDER_SIDE_MARGIN))


def render_text_px(text: str, font_px: float) -> float:
    """估一行字压出来多宽（像素），见 RENDER_ASCII_EM。"""
    em = 0.0
    for char in text:
        if char in RENDER_ASCII_EM:
            em += RENDER_ASCII_EM[char] / 1000
        elif unicodedata.combining(char):
            continue
        elif unicodedata.east_asian_width(char) in ("W", "F", "A"):
            em += 1.0
        else:  # 带附加符号的拉丁字母（越南语等）按底字算
            em += RENDER_ASCII_EM.get(unicodedata.normalize("NFD", char)[0], 600) / 1000
    return em * font_px / RENDER_FONT_EM_RATIO


_WRAP_CJK = "\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
# 断行的单位：中日文一个字（连同紧跟的标点），其他按空格分的词（连同后面的空格）。
_WRAP_TOKEN = re.compile(rf"[{_WRAP_CJK}][^\s\w{_WRAP_CJK}]*\s*|[^\s{_WRAP_CJK}]+\s*|\s+")
_WRAP_AFTER_PUNCT = re.compile(r"[,.;:!?…—，。；：！？、)）」』\"'”’]$")


def wrap_render_line(line: str, font_px: float, max_px: float) -> list[str]:
    """一行超过 max_px 就断成最少的几行、各行尽量一样长；断点靠近均分点时优先断在标点后面。"""
    tokens = _WRAP_TOKEN.findall(line)
    total = render_text_px(line, font_px)
    if total <= max_px or len(tokens) < 2:
        return [line]
    ends, width = [], 0.0  # ends[k]：前 k+1 个单位多宽
    for token in tokens:
        width += render_text_px(token, font_px)
        ends.append(width)
    rows = [line]
    for count in range(int(-(-total // max_px)), len(tokens) + 1):
        cuts, last = [], 0
        for index in range(1, count):
            target = total * index / count
            # 断在第 k 个单位后面；给后面的行至少各留一个单位
            choices = range(last + 1, len(tokens) - (count - index) + 1)
            last = min(choices, key=lambda k: abs(ends[k - 1] - target)
                       - (0.12 * total / count if _WRAP_AFTER_PUNCT.search(tokens[k - 1].rstrip()) else 0))
            cuts.append(last)
        rows = ["".join(tokens[a:b]).strip() for a, b in zip([0] + cuts, cuts + [len(tokens)])]
        if all(render_text_px(row, font_px) <= max_px for row in rows):
            break
    return rows


def wrap_render_text(text: str, font_px: float, max_px: float) -> str:
    """字幕文字按画面宽度断行（保留原有的换行），返回用 \\n 连起来的多行。"""
    return "\n".join(row for line in text.replace("\r\n", "\n").split("\n")
                     for row in wrap_render_line(line, font_px, max_px))


def ass_escape(text: str) -> str:
    """字幕文字里不能直接出现 ASS 的控制符：花括号是覆盖块、反斜杠是转义、换行写成 \\N。"""
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\r\n", "\n").replace("\n", "\\N")


def build_ass(width: int, height: int, style: RenderStyle, cues: list[RenderCue],
              placement: str, region: Optional[tuple[float, float]]) -> str:
    """生成 ASS 字幕：白字黑描边；双语时原文小一号在上面。按 placement 放置——盖住时在盖住区域里垂直居中，
    不盖时在原字幕区域上方，认不出就底部居中。超过画面宽的行自己断开（WrapStyle 2，libass 不再断）。"""
    main_size, top_size = render_font_px(style, height)
    max_px = render_line_px(width)
    outline = max(1, round(main_size * 0.08))
    margin_v = max(1, round(height * 0.05))
    font = RENDER_FONTS[style.font]
    center_x = width // 2
    lead = "\\an2"  # 默认底部居中，配合样式里的 MarginV
    if placement == "center" and region is not None:
        lead = f"\\an5\\pos({center_x},{round((region[0] + region[1]) / 2 * height)})"
    elif placement == "above" and region is not None:
        lead = f"\\an2\\pos({center_x},{round(region[0] * height)})"

    head = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Main,{font},{main_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,"
        f"{outline},0,2,20,20,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [head]
    for cue in cues:
        start, end = ass_time(cue.start_ms), ass_time(cue.end_ms)
        main = ass_escape(wrap_render_text(latin_quotes(cue.text), main_size, max_px))
        if cue.top_text:
            top = ass_escape(wrap_render_text(latin_quotes(cue.top_text), top_size, max_px))
            body = f"{{{lead}\\fs{top_size}}}{top}\\N{{\\fs{main_size}}}{main}"
        else:
            body = f"{{{lead}}}{main}"
        lines.append(f"Dialogue: 0,{start},{end},Main,,0,0,0,,{body}\n")
    return "".join(lines)


def _ffmpeg_escape_path(path: str) -> str:
    return path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def crop_rows(area: tuple[float, float], height: int) -> tuple[int, int]:
    """裁掉 area（贴着画面上边或下边）后留下的那段画面：（从第几行起, 留几行），都取偶数（yuv420p）。"""
    top, bottom = area
    if bottom >= 1:  # 裁掉下面
        return 0, max(2, round(top * height) // 2 * 2)
    start = (round(bottom * height) + 1) // 2 * 2
    return start, max(2, (height - start) // 2 * 2)


def render_ffmpeg_args(input_path: Path, output_path: Path, ass_path: Path, width: int, height: int,
                       mode: str, applied: bool, area: Optional[tuple[float, float]],
                       audio_codec: Optional[str]) -> list[str]:
    """ASS 字幕 + ffmpeg(libass) 重编码的命令。band 在压字幕前先盖住原字幕行 area；crop_* 先裁掉 area，crop_pad
    补回黑边，crop_scale 两边按原比例再裁一点、放大回原尺寸。出片尺寸都不变。"""
    sub = f"ass={_ffmpeg_escape_path(str(ass_path))}"
    args = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(input_path), "-progress", "pipe:1", "-nostats"]
    if applied and area is not None and mode == "band":
        top_px = max(0, round(area[0] * height))
        band_h = max(2, min(height - top_px, round((area[1] - area[0]) * height)))
        # 先把原字幕行那一条模糊掉，再盖一层深色底带。只盖深色的话，亮的原字幕
        # 在暗场景里仍能隐约认出字形（测试环境实片 0.9 不透明度下仍可见）。
        radius = max(2, min(band_h, width) // 8)
        fc = (f"[0:v]split=2[base][tmp];"
              f"[tmp]crop={width}:{band_h}:0:{top_px},"
              f"boxblur=luma_radius={radius}:luma_power=2:chroma_radius={radius}:chroma_power=1[blur];"
              f"[base][blur]overlay=0:{top_px},"
              f"drawbox=x=0:y={top_px}:w={width}:h={band_h}:color=black@{RENDER_BAND_OPACITY}:t=fill[cov];"
              f"[cov]{sub}[v]")
        args += ["-filter_complex", fc, "-map", "[v]"]
    elif applied and area is not None and mode in RENDER_CROP_MODES:
        start, keep = crop_rows(area, height)
        if mode == "crop_pad":
            picture = f"crop={width}:{keep}:0:{start},pad={width}:{height}:0:{start}:black"
        else:
            keep_w = max(2, round(width * keep / height / 2) * 2)
            picture = (f"crop={keep_w}:{keep}:{(width - keep_w) // 4 * 2}:{start},"
                       f"scale={width}:{height}:flags=lanczos,setsar=1")
        args += ["-vf", f"{picture},{sub}", "-map", "0:v:0"]
    else:
        args += ["-vf", sub, "-map", "0:v:0"]
    args += ["-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    if audio_codec is None:
        pass  # 没有音轨，-map 0:a:0? 不会报错
    elif audio_codec in MP4_AUDIO_COPY_CODECS:
        args += ["-c:a", "copy"]
    else:
        args += ["-c:a", "aac", "-b:a", "192k"]
    args += ["-movflags", "+faststart", str(output_path)]
    return args


def run_render_ffmpeg(args: list[str], duration_s: float, on_progress: Any) -> None:
    """跑 ffmpeg，按已处理时长报进度（-progress 的 out_time_us）。"""
    with tempfile.TemporaryFile() as err:
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=err, text=True)
        try:
            for line in process.stdout:
                line = line.strip()
                if line.startswith("out_time_us=") and duration_s > 0:
                    value = line.split("=", 1)[1]
                    if value.lstrip("-").isdigit() and int(value) >= 0:
                        on_progress(min(99, int(int(value) / 1e6 / duration_s * 100)))
        finally:
            process.stdout.close()
            code = process.wait()
        if code != 0:
            err.seek(0)
            message = err.read().decode("utf-8", "replace").strip()
            raise RuntimeError(f"ffmpeg exited {code}: {message[-500:]}")


def process_render_job(job_id: str, request: RenderJobRequest) -> None:
    started = time.perf_counter()
    cover_info: dict[str, Any] = {"applied": False, "mode": request.cover.mode, "region": None, "reason": None}
    try:
        work_dir = render_dir(job_id)
        update_render_status(job_id, status="running", stage="download")
        input_path = download_video(request.video_url, work_dir / "download")
        width, height = video_dimensions(input_path)
        duration_s = media_duration_s(input_path)
        region, area, cover_info = resolve_cover(request, input_path, work_dir, height, width)
        if cover_info["applied"]:
            placement = "center"
        elif region is not None:
            placement = "above"
        else:
            placement = "bottom"
        ass_path = work_dir / "subs.ass"
        ass_path.write_text(build_ass(width, height, request.style, request.cues, placement, region), encoding="utf-8")
        update_render_status(job_id, status="running", stage="render", progress=0, cover=cover_info)
        args = render_ffmpeg_args(input_path, render_video_path(job_id), ass_path, width, height,
                                  request.cover.mode, cover_info["applied"], area, first_audio_codec(input_path))
        run_render_ffmpeg(args, duration_s, lambda percent: update_render_status(job_id, progress=percent))
        size_bytes = render_video_path(job_id).stat().st_size
        update_render_status(
            job_id, status="completed", stage="done", progress=100, error=None, cover=cover_info,
            stats={"duration_ms": round(duration_s * 1000), "width": width, "height": height,
                   "size_bytes": size_bytes, "elapsed_ms": round(elapsed(started) * 1000)},
            video_url=public_url(f"/v1/subtitle/renders/{job_id}/video"),
        )
    except Exception as exc:
        update_render_status(job_id, status="failed", stage="failed", error=f"{type(exc).__name__}: {exc}"[:500],
                             cover=cover_info, stats={"elapsed_ms": round(elapsed(started) * 1000)})


def fail_unfinished_renders() -> None:
    """压制任务也在本进程里跑：重启时还在排队或运行中的标成 failed。"""
    for path in RENDER_ROOT.glob("*/status.json"):
        try:
            status = read_json(path)
        except (OSError, ValueError):
            continue
        if status.get("status") in {"queued", "running"}:
            status.update(status="failed", stage="failed", error="the service restarted before the render finished",
                          updated_at=now_s())
            write_json_atomic(path, status)


def clean_renders() -> None:
    """删掉保留期（RENDER_RETENTION_HOURS）已过的压制任务目录。"""
    cutoff = now_s() - RENDER_RETENTION_HOURS * 3600
    for path in RENDER_ROOT.glob("*/status.json"):
        try:
            created = float(read_json(path).get("created_at") or 0)
        except (OSError, ValueError):
            created = path.stat().st_mtime
        if created and created < cutoff:
            shutil.rmtree(path.parent, ignore_errors=True)


def clean_renders_loop() -> None:
    while True:
        time.sleep(3600)
        try:
            clean_renders()
        except Exception:
            pass


def fail_unfinished_jobs() -> None:
    """Subtitle jobs run in this process: those queued or running when it stopped will never finish."""
    for path in JOB_ROOT.glob("*/status.json"):
        try:
            status = read_json(path)
        except (OSError, ValueError):
            continue
        if status.get("status") in {"queued", "running"}:
            status.update(
                status="failed",
                failed_stage=status.get("stage"),
                stage="failed",
                error="the service restarted before the job finished",
                updated_at=now_s(),
            )
            write_json_atomic(path, status)


fail_unfinished_jobs()
fail_unfinished_renders()
clean_renders()
threading.Thread(target=clean_renders_loop, daemon=True).start()


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    stt_ok = False
    translation_ok = False
    try:
        stt_response = http_session().get(f"{STT_BASE_URL}/healthz", timeout=5)
        stt_ok = stt_response.status_code == 200
    except Exception:
        pass
    try:
        mt_response = http_session().get(f"{MT_BASE_URL}/api/tags", timeout=5)
        translation_ok = mt_response.status_code == 200
    except Exception:
        pass
    return {
        "ok": stt_ok and translation_ok,
        "stt_ok": stt_ok,
        "translation_ok": translation_ok,
        "asr_model": ASR_MODEL_NAME,
        "translation_model": MT_MODEL_NAME,
        "max_workers": MAX_WORKERS,
        "auth_required": bool(API_TOKEN),
        # optional pieces for video_url: subtitle OCR, and timing subtitle cues to the speech
        "ocr_installed": Path(OCR_PYTHON).exists(),
        "aligner_configured": bool(ALIGNER_URL),
        # 区分说话人就绪：venv 装好、模型包里有 PanShi-Speaker-1.0（缺则关闭该功能，不影响 ok）
        "speaker_ready": Path(SPEAKER_PYTHON).exists() and Path(SPEAKER_MODEL).exists(),
        # 找两人同时说话的分段模型在不在（缺则每条字幕只有一个说话人）
        "speaker_overlap_ready": Path(SPEAKER_OVERLAP_MODEL).exists(),
        "build_commit": BUILD_COMMIT,
    }


@app.post("/v1/subtitle/jobs", dependencies=[Depends(require_api_token)])
def create_subtitle_job(request: SubtitleJobRequest) -> JSONResponse:
    # target_languages=[] makes the source subtitles only (the gateway translates them with /v1/subtitle/translations).
    request = canonical_request(request)
    if request.job_id is not None and not re.fullmatch(r"[0-9a-f]{32}", request.job_id):
        raise HTTPException(status_code=400, detail="job_id must be 32 lowercase hex digits")
    unsupported = [language for language in request.target_languages if language not in TARGET_NAMES]
    if unsupported:
        raise HTTPException(status_code=400, detail=f"unsupported target_languages: {unsupported}")
    if request.speakers.enabled and request.speakers.num_speakers is not None \
            and not 1 <= request.speakers.num_speakers <= 20:
        raise HTTPException(status_code=400, detail="speakers.num_speakers must be 1-20 or null")
    if bool(request.audio_url) == bool(request.video_url):
        raise HTTPException(status_code=400, detail="give exactly one of audio_url and video_url")
    if request.subtitle_source not in SUBTITLE_SOURCES:
        raise HTTPException(status_code=400, detail=f"subtitle_source must be one of {', '.join(SUBTITLE_SOURCES)}")
    if request.subtitle_source in ("subtitle_track", "ocr") and not request.video_url:
        raise HTTPException(status_code=400, detail=f"subtitle_source={request.subtitle_source} needs a video_url")
    if request.subtitle_source != "auto" and request.source_cues:
        raise HTTPException(status_code=400, detail="source_cues are the source subtitles: leave subtitle_source auto")
    if request.language_mismatch not in LANGUAGE_MISMATCH_MODES:
        raise HTTPException(status_code=400, detail=f"language_mismatch must be one of {', '.join(LANGUAGE_MISMATCH_MODES)}")
    try:
        validate_media_url(media_url(request), media_field(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    for position, cue in enumerate(request.source_cues):
        if not (0 <= cue.start_ms < cue.end_ms and clean_subtitle_text(cue.text)):
            raise HTTPException(status_code=400, detail=f"source_cues[{position}] needs 0 <= start_ms < end_ms and text")
    job_id = request.job_id or uuid.uuid4().hex
    try:
        job_dir(job_id).mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        # Submitted before (a retry after a lost response): report that job rather than run it twice.
        if status_path(job_id).exists():
            return JSONResponse(read_json(status_path(job_id)))
        return JSONResponse({"job_id": job_id, "status": "queued"})
    write_json(job_dir(job_id) / "request.json", safe_request_dump(request))
    update_status(
        job_id,
        job_id=job_id,
        status="queued",
        stage="queued",
        created_at=now_s(),
        source_language=request.source_language,
        target_languages=request.target_languages,
        status_url=public_url(f"/v1/subtitle/jobs/{job_id}"),
        report_url=public_url(f"/v1/subtitle/jobs/{job_id}/report.json"),
        srt_urls=artifact_urls(job_id, request.target_languages, request.source_language),
    )
    executor.submit(model_stats.bind_job("subtitle", job_id, process_job), job_id, request)
    return JSONResponse(read_json(status_path(job_id)))


@app.get("/v1/subtitle/jobs/{job_id}", dependencies=[Depends(require_api_token)])
def get_subtitle_job(job_id: str) -> JSONResponse:
    job_id = safe_job_id(job_id)
    path = status_path(job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="job not found")
    return JSONResponse(read_json(path))


@app.get("/v1/subtitle/jobs/{job_id}/report.json", dependencies=[Depends(require_api_token)])
def get_subtitle_report(job_id: str):
    job_id = safe_job_id(job_id)
    path = report_path(job_id)
    if not path.exists():
        if status_path(job_id).exists():
            return JSONResponse({"status": "not_ready"}, status_code=202)
        raise HTTPException(status_code=404, detail="job not found")
    return FileResponse(path, media_type="application/json", filename=f"{job_id}.report.json")


@app.get("/v1/subtitle/jobs/{job_id}/cues.json", dependencies=[Depends(require_api_token)])
def get_subtitle_cues(job_id: str):
    job_id = safe_job_id(job_id)
    path = cues_path(job_id)
    if not path.exists():
        if status_path(job_id).exists():
            return JSONResponse({"status": "not_ready"}, status_code=202)
        raise HTTPException(status_code=404, detail="job not found")
    return JSONResponse(read_json(path))


@app.get("/v1/subtitle/jobs/{job_id}/srt/{language}", dependencies=[Depends(require_api_token)])
def get_subtitle_srt(job_id: str, language: str):
    job_id = safe_job_id(job_id)
    filename = "source.srt" if language == "source" else f"{language}.srt"
    path = srt_dir(job_id) / filename
    if not path.exists():
        if status_path(job_id).exists():
            return JSONResponse({"status": "not_ready"}, status_code=202)
        raise HTTPException(status_code=404, detail="job not found")
    return FileResponse(path, media_type="application/x-subrip", filename=f"{job_id}.{language}.srt")


def render_request_dump(request: RenderJobRequest) -> dict[str, Any]:
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    if payload.get("video_url"):
        payload["video_url"] = redact_url(str(payload["video_url"]))
    return payload


@app.post("/v1/subtitle/renders", dependencies=[Depends(require_api_token)])
def create_render_job(request: RenderJobRequest) -> JSONResponse:
    if request.job_id is not None and not re.fullmatch(r"[0-9a-f]{32}", request.job_id):
        raise HTTPException(status_code=400, detail="job_id must be 32 lowercase hex digits")
    try:
        validate_media_url(request.video_url, "video_url")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not 1 <= len(request.cues) <= RENDER_MAX_CUES:
        raise HTTPException(status_code=400, detail=f"cues must have 1 to {RENDER_MAX_CUES} items")
    for position, cue in enumerate(request.cues):
        if not (0 <= cue.start_ms < cue.end_ms and cue.text.strip()):
            raise HTTPException(status_code=400, detail=f"cues[{position}] needs 0 <= start_ms < end_ms and text")
    if request.style.font_size not in RENDER_FONT_SIZES:
        raise HTTPException(status_code=400, detail=f"style.font_size must be one of {sorted(RENDER_FONT_SIZES)}")
    if request.style.font not in RENDER_FONTS:
        raise HTTPException(status_code=400, detail=f"style.font must be one of {sorted(RENDER_FONTS)}")
    if request.cover.mode not in RENDER_MODES:
        raise HTTPException(status_code=400, detail=f"cover.mode must be one of {sorted(RENDER_MODES)}")
    if request.cover.region is not None and not 0 <= request.cover.region.top < request.cover.region.bottom <= 1:
        raise HTTPException(status_code=400, detail="cover.region needs 0 <= top < bottom <= 1")
    if request.cover.source_job_id is not None and not re.fullmatch(r"[0-9a-f]{32}", request.cover.source_job_id):
        raise HTTPException(status_code=400, detail="cover.source_job_id must be 32 lowercase hex digits")
    job_id = request.job_id or uuid.uuid4().hex
    try:
        render_dir(job_id).mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        # Submitted before (a retry after a lost response): report that job rather than run it twice.
        if render_status_path(job_id).exists():
            return JSONResponse(read_json(render_status_path(job_id)))
        return JSONResponse({"job_id": job_id, "status": "queued"})
    write_json(render_dir(job_id) / "request.json", render_request_dump(request))
    update_render_status(
        job_id, job_id=job_id, status="queued", stage="queued", progress=0, error=None, created_at=now_s(),
        cover={"applied": False, "mode": request.cover.mode, "region": None, "reason": None},
        status_url=public_url(f"/v1/subtitle/renders/{job_id}"),
        video_url=public_url(f"/v1/subtitle/renders/{job_id}/video"),
    )
    render_executor.submit(model_stats.bind_job("render", job_id, process_render_job), job_id, request)
    return JSONResponse(read_json(render_status_path(job_id)))


@app.get("/v1/subtitle/renders/{job_id}", dependencies=[Depends(require_api_token)])
def get_render_job(job_id: str) -> JSONResponse:
    job_id = safe_job_id(job_id)
    path = render_status_path(job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="render job not found")
    return JSONResponse(read_json(path))


@app.get("/v1/subtitle/renders/{job_id}/video", dependencies=[Depends(require_api_token)])
def get_render_video(job_id: str):
    job_id = safe_job_id(job_id)
    path = render_video_path(job_id)
    if not path.exists():
        if render_status_path(job_id).exists():
            return JSONResponse({"status": "not_ready"}, status_code=202)
        raise HTTPException(status_code=404, detail="render job not found")
    return FileResponse(path, media_type="video/mp4", filename=f"{job_id}.mp4")


@app.post("/v1/subtitle/vad", dependencies=[Depends(require_api_token)])
def detect_speech(request: VadRequest) -> JSONResponse:
    """Speech segments only (PanShi-VAD-1.0). Used by the open /open/v1/vad gateway; not a full subtitle job."""
    has_url = bool(request.audio_url)
    has_job = bool(request.job_id)
    if has_url == has_job:
        raise HTTPException(status_code=400, detail="give exactly one of audio_url and job_id")
    if has_url:
        try:
            validate_media_url(request.audio_url or "", "audio_url")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if request.max_segment_ms < 1000:
        raise HTTPException(status_code=400, detail="max_segment_ms must be at least 1000")

    JOB_ROOT.mkdir(parents=True, exist_ok=True)
    work_dir: Optional[Path] = None
    started = time.perf_counter()
    try:
        if has_job:
            wav_path = resolve_job_vad_wav(request.job_id or "")
        else:
            work_dir = Path(tempfile.mkdtemp(prefix="subtitle-vad-", dir=str(JOB_ROOT)))
            try:
                media_path = download_vad_media(work_dir, request)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"download failed: {exc}") from exc
            try:
                wav_path = extract_audio(media_path)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"audio extract failed: {exc}") from exc
        try:
            payload = call_local_vad(wav_path, request.max_segment_ms)
        except requests.HTTPError as exc:
            detail = (exc.response.text[:500] if exc.response is not None else str(exc))
            raise HTTPException(status_code=502, detail=f"vad upstream error: {detail}") from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"vad failed: {exc}") from exc

        pairs = [
            [int(item[0]), int(item[1])]
            for item in payload.get("segments") or []
            if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1] > item[0]
        ]
        scores = payload.get("scores")
        score_list = scores if isinstance(scores, list) and len(scores) == len(pairs) else None
        # Open gateway prefers objects; keep pairs for older callers that read segments as [[start,end]].
        segment_objects = []
        for index, (start_ms, end_ms) in enumerate(pairs):
            row: dict[str, Any] = {"start_ms": start_ms, "end_ms": end_ms}
            if score_list is not None:
                try:
                    row["confidence"] = float(score_list[index])
                except (TypeError, ValueError):
                    pass
            segment_objects.append(row)

        body: dict[str, Any] = {
            "model": VAD_MODEL_NAME,
            "build_commit": BUILD_COMMIT,
            "segments": pairs,
            "segment_objects": segment_objects,
            "duration": payload.get("duration"),
            "elapsed": round(time.perf_counter() - started, 3),
        }
        if request.request_id is not None:
            body["request_id"] = request.request_id
        if request.job_id is not None:
            body["job_id"] = request.job_id
        return JSONResponse(body)
    finally:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)


@app.post("/v1/subtitle/translations", dependencies=[Depends(require_api_token)])
def create_translation_job(request: TranslationJobRequest) -> JSONResponse:
    problem = translation_request_error(request)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    if request.fit_duration and not REWRITE_BASE_URL:
        raise HTTPException(
            status_code=503,
            detail="[comfyui-subtitle-asr] fit_duration 不可用：缺少环境变量 REWRITE_BASE_URL"
                   "（原内置 rewrite_model.env 密钥与内网地址已脱敏移除，请配置 REWRITE_BASE_URL 及可选 REWRITE_API_KEY）",
        )
    job_id = request.job_id or uuid.uuid4().hex
    path = translation_status_path(job_id)
    try:
        translation_dir(job_id).mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        # Submitted before (a retry after a lost response): report that job rather than run it twice.
        if path.exists():
            return JSONResponse(read_json(path))
        return JSONResponse({"job_id": job_id, "status": "queued"})
    status = {
        "job_id": job_id,
        "status": "queued",
        "created_at": now_s(),
        "updated_at": now_s(),
        "source_language": request.source_language,
        "target_languages": request.target_languages,
        "item_count": len(request.items),
        # Read by the gateway: a service that took the glossary says how many terms it had.
        "glossary_terms": len(request.glossary),
        # Likewise for the reference: whether any of it reaches the model (see ReferenceNotes.used).
        "reference_used": ReferenceNotes(request.reference).used(request.items),
        # Likewise for fit_duration: a service without it leaves this out.
        "fit_duration": request.fit_duration,
        # And whether the lines were held to the caller's speech_rates (only with fit_duration).
        "speech_rates": request.fit_duration and bool(request.speech_rates),
        "model": MT_MODEL_NAME,
    }
    write_json_atomic(path, status)
    translation_executor.submit(model_stats.bind_job("translation", job_id, process_translation_job), job_id, request)
    return JSONResponse(status)


@app.get("/v1/subtitle/translations/{job_id}", dependencies=[Depends(require_api_token)])
def get_translation_job(job_id: str) -> JSONResponse:
    job_id = safe_job_id(job_id)
    path = translation_status_path(job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="job not found")
    return JSONResponse(read_json(path))


if DEBUG_STATIC_DIR:

    @app.get("/debug/files/{filename}", dependencies=[Depends(require_api_token)])
    def get_debug_file(filename: str):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", filename):
            raise HTTPException(status_code=400, detail="invalid filename")
        path = DEBUG_STATIC_DIR / filename
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        return FileResponse(path)



if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "50005")))
