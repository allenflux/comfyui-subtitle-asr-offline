import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import api_format as af  # noqa: E402


def _raises(fn, *a, contains=""):
    try:
        fn(*a)
    except af.InvalidRequest as e:
        assert str(e).startswith("INVALID_REQUEST: ") and contains in str(e), str(e)
        return
    raise AssertionError("应抛 InvalidRequest")


def test_adapter_only_validates_json_shape():
    _raises(af.parse_cues, "[1,", contains="不是合法 JSON")
    _raises(af.parse_cues, "{}", contains="数组")
    assert af.parse_cues("[]") == []
    # 业务校验交给上游，包括缺 id、空文字与无效时间。
    row = {"text": "  ", "start_ms": -1, "end_ms": -2}
    assert af.parse_cues(json.dumps([row]))[0]["_request"] == row


def test_subtitle_and_translate_results():
    src = {"lang": "zh", "meta": {"audio_duration_s": 12.3456},
           "items": [{"id": 1, "start": 1.14, "end": 4.92, "text": "你好", "risk_flags": [],
                      "cue_id": "c1", "_order": 0, "max_chars": {"en": 3}}]}
    en = {"lang": "en", "items": [{"id": 1, "start": 1.14, "end": 4.92, "text": "Hello", "status": "succeeded",
                                   "actual_chars": 5, "risk_flags": ["glossary_miss"], "cue_id": "c1", "_order": 0, "max_chars": {"en": 3}}]}
    ja = {"lang": "ja", "items": [{"id": 1, "start": 1.14, "end": 4.92, "text": None, "status": "failed",
                                   "error": {"code": "empty_output", "message": "x"}, "cue_id": "c1", "_order": 0}]}
    r = af.subtitle_result(src, {"en": en, "ja": ja}, 7038.5)
    assert r["source"]["cues"][0] == {"index": 1, "start_ms": 1140, "end_ms": 4920, "text": "你好", "risk_flags": []}
    assert r["translations"]["en"][0]["actual_chars"] == 5 and r["translations"]["ja"][0]["text"] is None
    assert r["counts"] == {"en": {"succeeded": 1, "failed": 0}, "ja": {"succeeded": 0, "failed": 1}}
    assert r["stats"]["audio_duration_ms"] == 12346 and r["stats"]["elapsed_ms"] == 7038
    t = af.translate_result(src, {"en": en}, {"glossary": True, "reference": False}, 100)
    row = t["results"]["en"][0]
    assert row["cue_id"] == "c1" and "over_limit" not in row and row["risk_flags"] == ["glossary_miss"]
    assert t["effective"] == {"glossary": True, "reference": False} and t["model_version"] == "translate-v1.0"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
