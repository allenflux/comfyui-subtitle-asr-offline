import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from subtitle_core import make_subtitles, parse_srt, to_srt  # noqa: E402


def test_srt_roundtrip():
    subs = make_subtitles([{"start": 1.2, "end": 3.456, "text": "你好"}, {"start": 3661.0, "end": 3662.5, "text": "啊？"}], "zh")
    srt = to_srt(subs)
    assert "00:00:01,200 --> 00:00:03,456" in srt and "01:01:01,000 --> 01:01:02,500" in srt
    back = parse_srt(srt)
    assert [(i["start"], i["end"], i["text"]) for i in back["items"]] == [(1.2, 3.456, "你好"), (3661.0, 3662.5, "啊？")]
    assert [i["id"] for i in back["items"]] == [1, 2]


def test_parse_srt_bom_crlf_and_dot_ms():
    srt = "﻿1\r\n00:00:00.500 --> 00:00:01.000\r\n第一行\r\n第二行\r\n\r\n2\r\n00:00:02,000 --> 00:00:03,000\r\n嗯\r\n"
    subs = parse_srt(srt)
    assert subs["items"][0]["text"] == "第一行\n第二行" and subs["items"][0]["start"] == 0.5
    assert len(subs["items"]) == 2


def test_parse_srt_empty_raises():
    try:
        parse_srt("nothing here")
    except ValueError:
        return
    raise AssertionError("应报错")
