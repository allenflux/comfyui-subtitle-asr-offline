import hashlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sa_bridge as sb  # noqa: E402
from api_format import InvalidRequest, subtitle_result  # noqa: E402

# 星鉴 main 分支 143ffea 的 Git 对象实测 SHA-256。
VENDOR_SHA256 = {
    "aligner_server.py": "e03e16e76a4d2c60f2bc531fb5e93f5173f41c76d9380e6d0a1dfcf903845aa0",
    "asr_server.py": "6f0920300a0fca280437f161da708c648e7543618117e178589a933f8c803ca7",
    "vad_server.py": "6ee392493b3cdfb0249637bea1221148211f20c62aa8494a918eb1721bb4f972",
    "cloud_subtitle_service.py": "a68dee148e4b0d224777fed24c906c20c43bfd81445b6ae762a1d6e3a2c510f8",
    "stt_job_server.py": "44d067cf3bea3571ac20243e1ee9f776684525068ef9e5db7f282d3a6fb61d23",
    "ocr_subtitles.py": "764ac6e893ed533bbfad126793160bfbff29e0ab318543dd154018d2f0c2fd2e",
    "opus_sidecar_stt_to_srt.py": "2b94f8ea273fcec53c5db2d5901c09924f089957e386a125b70f803ab93a121e",
    "speaker_diarize.py": "afeab8dce8d25701cac843278dd6c013d34c4673dfd05857ee60c60a7f003584",
    "model_stats.py": "c3a46f3fa890ff31fbd7c45870ef64489714a0f148a45a9e9a039f2ce71192f9",
    "mt.Modelfile": "f1642f9bd58c0bb5d0fccd1961ffe9194977635c501b5f28a58cc49254c40fae",
}


def test_vendor_files_unchanged():
    for name, digest in VENDOR_SHA256.items():
        data = (sb.VENDOR_DIR / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, name
    # 目录里只有这些原文件（旧版 backend_server.py 已由 asr_server.py + vad_server.py 取代）
    present = {p.name for p in sb.VENDOR_DIR.iterdir() if p.is_file() and p.name != "SOURCE.md"}
    assert present == set(VENDOR_SHA256)


def test_modelfile_template_and_stops():
    template, stops = sb.load_modelfile()
    assert stops == ["<|startoftext|>", "<|extra_4|>", "<|extra_0|>", "<|eos|>"]
    # 原版 post_ollama 不带 system：只拼用户段，{{ .Response }}<|eos|> 不进提示词
    assert sb.render_generate_prompt(template, "翻译这句") == "<|startoftext|>翻译这句<|extra_0|>"
    assert sb.render_generate_prompt(template, "P", system="S") == "<|startoftext|>S<|extra_4|><|startoftext|>P<|extra_0|>"


def test_pick_gguf(tmp_path):
    pkg = tmp_path / "PanShi-MT-1.0"
    pkg.mkdir()
    try:
        sb.pick_gguf(str(pkg))
    except FileNotFoundError as e:
        assert "没有" in str(e)
    else:
        raise AssertionError("空目录应报错")
    (pkg / "other.gguf").write_bytes(b"x")
    assert sb.pick_gguf(str(pkg)).endswith("other.gguf")  # 只有一个就用它
    (pkg / "PanShi-MT-1.0.gguf").write_bytes(b"x")
    assert sb.pick_gguf(str(pkg)).endswith("PanShi-MT-1.0.gguf")  # 与目录同名的优先


def test_llama_options_follow_original_request():
    # 原版 post_ollama 的 options（SubtitleJobRequest 默认值）
    opts = {"num_gpu": 999, "num_ctx": 4096, "temperature": 0.7, "top_k": 20, "top_p": 0.6,
            "repeat_penalty": 1.05, "num_predict": 2048}
    load, sample = sb.llama_options(opts)
    assert load == {"n_ctx": 4096, "n_batch": 512, "n_gpu_layers": -1, "last_n_tokens_size": 64}
    assert sample["temperature"] == 0.7 and sample["top_k"] == 20 and sample["top_p"] == 0.6
    assert sample["repeat_penalty"] == 1.05 and sample["max_tokens"] == 2048
    # 原版没给的取 Ollama 默认：min_p 0、typical_p 1、无 presence/frequency 惩罚
    assert sample["min_p"] == 0.0 and sample["typical_p"] == 1.0
    assert sample["presence_penalty"] == 0.0 and sample["frequency_penalty"] == 0.0


def test_ollama_response_shape():
    r = sb.ollama_response("m", "<target></target>", "length", 10, 5, 3_000, 1_000)
    assert r["response"] == "<target></target>" and r["done_reason"] == "length"
    assert r["prompt_eval_count"] == 10 and r["eval_count"] == 5 and r["eval_duration"] == 2_000


def test_parse_languages():
    assert sb.parse_languages("") == []
    assert sb.parse_languages("en, ja") == ["en", "ja"]
    assert sb.parse_languages('["en","ja"]') == ["en", "ja"]
    try:
        sb.parse_languages("[bad")
    except InvalidRequest:
        pass
    else:
        raise AssertionError("应抛 InvalidRequest")


def test_subtitles_from_job_keeps_text_source():
    cues = {"text_source": "ocr", "media_duration_ms": 420000,
            "cues": [{"index": 1, "start_ms": 1000, "end_ms": 2500, "text": "你好", "risk_flags": ["repetition"]},
                     {"index": 2, "start_ms": 3000, "end_ms": 3200, "text": "", "risk_flags": []}]}
    subs = sb.subtitles_from_job(cues, {"total_wall_s": 12.5}, "zh")
    assert [(i["id"], i["start"], i["end"], i["text"]) for i in subs["items"]] == [(1, 1.0, 2.5, "你好"), (2, 3.0, 3.2, "")]
    assert subs["meta"]["text_source"] == "ocr" and subs["meta"]["audio_duration_s"] == 420.0
    res = subtitle_result(subs, {}, 0)
    assert res["source"]["text_source"] == "ocr" and res["stats"]["audio_duration_ms"] == 420000
    # 风险标记照原版 cues.json；没开区分说话人时不带说话人字段
    assert res["source"]["cues"][0]["risk_flags"] == ["repetition"]
    assert "speaker_id" not in res["source"]["cues"][0] and "speakers" not in res["source"]


def test_subtitles_from_job_speakers():
    speakers = [{"speaker_id": "S1", "cue_count": 1, "speech_ms": 1500, "sample": {"start_ms": 1000, "end_ms": 2500}}]
    review = {"needs_review": True, "reason": "singleton_speakers", "confidence": 0.58}
    cues = {"text_source": "asr", "media_duration_ms": 9000, "speakers": speakers, "speakers_review": review,
            "cues": [{"index": 1, "start_ms": 1000, "end_ms": 2500, "text": "师父", "risk_flags": [], "speaker_id": "S1",
                      "overlap_speaker_ids": ["S2"]},
                     {"index": 2, "start_ms": 3000, "end_ms": 4000, "text": "嗯",
                      "risk_flags": ["speaker_uncertain"], "speaker_id": None}]}
    subs = sb.subtitles_from_job(cues, {}, "zh")
    res = subtitle_result(subs, {}, 0)
    a, b = res["source"]["cues"]
    assert a["speaker_id"] == "S1" and a["overlap_speaker_ids"] == ["S2"]
    assert b["speaker_id"] is None and "overlap_speaker_ids" not in b
    assert b["risk_flags"] == ["speaker_uncertain"]
    assert res["source"]["speakers"] == speakers
    assert "speakers_review" not in res["source"]
    assert res["effective"] == {"speakers": True, "speakers_review": review}
    # 说话人进翻译条目（原版按它给模型讲人物关系）
    items, _ = sb.translation_items(subs)
    assert [i["speaker"] for i in items] == ["S1", ""]


def test_glossary_terms_from_api_format():
    g = json.dumps({"version": "1", "entries": [
        {"zh": "林清", "en": "Lin Qing", "ja": "リン・チン", "aliases": ["清儿", " "], "type": "person"},
        {"zh": "师父", "en": "Master", "type": "phrase", "retranslate": True},
    ]}, ensure_ascii=False)
    terms = sb.glossary_terms(g, ["en"])
    assert terms[0] == {"source": "林清", "aliases": ["清儿", " "], "targets": {"en": "Lin Qing"}, "type": "person"}
    assert terms[1]["retranslate"] is True and terms[1]["targets"] == {"en": "Master"}
    assert sb.glossary_terms("", ["en"]) == []
    native = [{"source": "青云门", "targets": {"en": "Qingyun Sect"}, "type": "sect"}]
    assert sb.glossary_terms(json.dumps(native, ensure_ascii=False), ["en"]) == native  # 原版格式原样传
    assert sb.glossary_terms('{"entries": []}', ["en"]) == []
    assert sb.glossary_terms('{"entries":[{"en":"x"}]}', ["en"]) == [{"targets": {"en": "x"}}]
    en = json.dumps({"entries": [{"en": "Lin Qing", "zh-CN": "林清", "ja": "リン・チン"}]})
    assert sb.glossary_terms(en, ["zh-CN", "ja"], "en")[0] == {"source": "Lin Qing", "targets": {"zh-CN": "林清", "ja": "リン・チン"}}


@pytest.mark.parametrize(
    "source,entry,expected_source",
    [
        ("zh-CN", {"zh": "林清"}, {"source": "林清"}),
        ("zh-CN", {"zh": "林清", "zh-CN": "林青"}, {"source": "林青"}),
        ("zh", {"zh-CN": "林清"}, {"source": "林清"}),
        ("zh", {"zh": "林清", "zh-CN": "林青"}, {"source": "林清"}),
        ("zh-CN", {"zh-CN": None, "zh": "林清"}, {"source": "林清"}),
        ("zh-CN", {"zh-CN": "", "zh": "林清"}, {"source": "林清"}),
        ("zh-CN", {"zh-CN": 0, "zh": "林清"}, {"source": 0}),
        ("zh-CN", {"zh-CN": None}, {"source": None}),
        ("zh-CN", {"zh-CN": ""}, {"source": ""}),
        ("zh-TW", {"zh": "林清", "zh-CN": "林青"}, {}),
        ("zh-CN", {}, {}),
    ],
)
def test_legacy_glossary_simplified_chinese_source_keys(source, entry, expected_source):
    raw = json.dumps({"entries": [{**entry, "en": "Lin Qing"}]}, ensure_ascii=False)
    assert sb.glossary_terms(raw, ["en"], source) == [
        {"targets": {"en": "Lin Qing"}, **expected_source}
    ]


def test_reference_payload():
    ref = sb.reference_payload('{"relations":[{"speaker_id":"S1","listener_id":"S2","address":"师父","register":"敬语"}],'
                               '"scene":"山门前"}')
    assert ref["scene"] == "山门前" and ref["relations"][0]["register"] == "敬语"
    assert sb.reference_payload("") == {}


def test_translation_items_preserve_order_append_legacy_context():
    subs = {"items": [{"id": 1, "start": 2.0, "end": 3.0, "text": "甲"}, {"id": 2, "start": 5.0, "end": 6.0, "text": "乙"}],
            "meta": {"ext_context": [{"start": 0.5, "end": 1.0, "text": "前情"}, {"start": 4.0, "end": 4.5, "text": "插话"}]}}
    items, by_id = sb.translation_items(subs)
    assert [(i["id"], i["context"]) for i in items] == [("c1", False), ("c2", False), ("x1", True), ("x2", True)]
    assert all(i["speaker"] == "" for i in items)
    assert set(by_id) == {"c1", "c2"} and by_id["c2"]["text"] == "乙"


def test_translations_for_lang_maps_failures():
    by_id = {"c1": {"id": 1, "start": 0.0, "end": 1.0, "text": "甲", "cue_id": "a"},
             "c2": {"id": 2, "start": 1.0, "end": 2.0, "text": "乙", "cue_id": "b"}}
    results = [{"id": "c1", "status": "succeeded", "text": "A", "risk_flags": ["source_leak"]},
               {"id": "c2", "status": "failed", "text": None, "error": "missing"}]
    out = sb.translations_for_lang(results, by_id, 1.234)
    a, b = out["items"]
    assert a["text"] == "A" and a["cue_id"] == "a" and a["risk_flags"] == ["source_leak"] and "error" not in a
    assert b["status"] == "failed" and b["text"] is None and b["error"] == "missing"
    assert out["meta"]["timing_s"]["translate"] == 1.23
    json.dumps(out)  # 可序列化


def test_max_chars_to_original_and_its_counts_back():
    # 加载 cues 节点给的 max_chars 原样交给原版；语境条不带
    subs = {"items": [{"id": 1, "start": 1.0, "end": 2.0, "text": "你好", "cue_id": "c1", "_order": 0,
                       "max_chars": {"en": 3}}],
            "meta": {"ext_context": [{"start": 0.5, "end": 0.8, "text": "前情"}]}}
    items, by_id = sb.translation_items(subs)
    assert [(i["id"], i["max_chars"]) for i in items] == [("c1", {"en": 3}), ("x1", {})]
    # 原版算的字数、超长、风险标记原样带到结果里（不再自己数）
    results = [{"id": "c1", "status": "succeeded", "text": "Hello", "actual_chars": 5, "max_chars": 3, "over_limit": True,
                "risk_flags": ["over_limit"]}]
    tr = sb.translations_for_lang(results, by_id, 1.0)
    assert tr["items"][0]["actual_chars"] == 5 and tr["items"][0]["over_limit"] is True
    from api_format import translate_result
    row = translate_result({"items": subs["items"]}, {"en": tr}, {"glossary": False, "reference": False}, 0)["results"]["en"][0]
    assert row["actual_chars"] == 5 and row["max_chars"] == 3 and row["over_limit"] is True
    assert row["risk_flags"] == ["over_limit"]  # 不重复加


def test_source_chars_from_original_cues_json():
    cues = {"text_source": "asr", "media_duration_ms": 3000, "source_chars": 7,
            "cues": [{"index": 1, "start_ms": 0, "end_ms": 1000, "text": "你好", "risk_flags": []}]}
    res = subtitle_result(sb.subtitles_from_job(cues, {}, "zh"), {}, 0)
    assert res["stats"]["source_chars"] == 7


def test_empty_recognition_can_be_packed_without_a_translation_node():
    subs = sb.subtitles_from_job({"cues": [], "source_chars": 0}, {}, "zh")
    assert sb.translation_items(subs) == ([], {})
    res = subtitle_result(subs, {}, 0)
    assert res["source"]["cues"] == [] and res["translations"] == {}


def test_translation_items_keep_times_even_without_fit_duration():
    subs = {"items": [{"id": 1, "start": 2.0, "end": 3.25, "text": "甲"}],
            "meta": {"ext_context": [{"start": .5, "end": 1., "text": "前情"}]}}
    items, _ = sb.translation_items(subs)
    assert [(i["id"], i["start_ms"], i["end_ms"]) for i in items] == [("c1", 2000, 3250), ("x1", 500, 1000)]


def test_fit_duration_results_carry_limit_shortened_and_rewrite_stats():
    from api_format import translate_result
    subs = {"items": [{"id": 1, "start": 0.0, "end": 1.0, "text": "你好", "cue_id": "a", "_order": 0, "max_chars": {"en": 30}},
                      {"id": 2, "start": 1.0, "end": 2.0, "text": "走吧", "cue_id": "b", "_order": 1}]}
    _, by_id = sb.translation_items(subs)
    results = [{"id": "c1", "status": "succeeded", "text": "Hi", "actual_chars": 2, "over_limit": False, "risk_flags": [],
                "max_chars": 12, "shortened": True},
               {"id": "c2", "status": "succeeded", "text": "Let us go now", "actual_chars": 13, "over_limit": True,
                "risk_flags": ["over_limit"], "max_chars": 12, "shortened": False}]
    status = {"results": {"en": results}, "stats": {"elapsed_s": 1., "rewrite_requests": 3,
              "rewrite_prompt_tokens": 300, "rewrite_completion_tokens": 20, "shortened": 1}}
    tr = sb.translations_from_job(status, by_id)["en"]
    res = translate_result(subs, {"en": tr}, {"glossary": False, "reference": False, "fit_duration": True}, 0)
    a, b = res["results"]["en"]
    assert (a["max_chars"], a["shortened"], a["over_limit"]) == (12, True, False)  # 原版给的上限（比自带的 30 小）
    assert (b["max_chars"], b["shortened"], b["over_limit"]) == (12, False, True) and b["risk_flags"] == ["over_limit"]
    assert res["effective"]["fit_duration"] is True
    assert {k: res["stats"][k] for k in ("rewrite_requests", "rewrite_prompt_tokens", "rewrite_completion_tokens", "shortened")} \
        == {"rewrite_requests": 3, "rewrite_prompt_tokens": 300, "rewrite_completion_tokens": 20, "shortened": 1}
    sub = subtitle_result(subs, {"en": tr}, 0)  # 工作流一的打包结果同样带
    assert (sub["translations"]["en"][0]["max_chars"], sub["translations"]["en"][0]["shortened"]) == (12, True)
    assert sub["stats"]["rewrite_requests"] == 3
    # 没开 fit_duration：原版不给这两项，结果也没有，上限仍是自带的 max_chars
    plain = sb.translations_for_lang([{k: v for k, v in r.items() if k not in ("max_chars", "shortened")} for r in results],
                                     by_id, 1.0)
    r0 = translate_result(subs, {"en": plain}, {"glossary": False, "reference": False, "fit_duration": False}, 0)
    assert "shortened" not in r0["results"]["en"][0] and "max_chars" not in r0["results"]["en"][0]
    assert "max_chars" not in r0["results"]["en"][1] and "rewrite_requests" not in r0["stats"]


def test_video_subtitles_and_ocr_box_from_original():
    vs = {"type": "burned_in", "languages": ["zh-Hans", "en"], "frame_width": 1080, "frame_height": 1920,
          "region": [100, 1500, 980, 1700], "tracks": []}
    cues = {"text_source": "ocr", "media_duration_ms": 5000, "video_subtitles": vs,
            "cues": [{"index": 1, "start_ms": 0, "end_ms": 1000, "text": "你好", "risk_flags": [], "box": [120, 1510, 960, 1580]},
                     {"index": 2, "start_ms": 1200, "end_ms": 2000, "text": "嗯", "risk_flags": [], "box": None}]}
    res = subtitle_result(sb.subtitles_from_job(cues, {}, "zh"), {}, 0)
    assert res["source"]["video_subtitles"] == vs
    a, b = res["source"]["cues"]
    assert a["box"] == [120, 1510, 960, 1580] and b["box"] is None  # 识别补进来的为 null
    asr = {"text_source": "asr", "cues": [{"index": 1, "start_ms": 0, "end_ms": 1000, "text": "你好", "risk_flags": []}]}
    res = subtitle_result(sb.subtitles_from_job(asr, {}, "zh"), {}, 0)  # 没读画面：两项都没有
    assert "box" not in res["source"]["cues"][0] and "video_subtitles" not in res["source"]
