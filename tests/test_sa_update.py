"""Regressions for the pinned upstream code loaded through the node adapter."""
import ast
from collections import Counter
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_format
import sa_bridge
import sa_runtime


@pytest.fixture(scope="module")
def mods(tmp_path_factory):
    with sa_runtime._temp_env({"SUBTITLE_JOB_ROOT": str(tmp_path_factory.mktemp("update-jobs")),
                               "MODEL_STATS_URL": ""}):
        stats = sa_runtime._load_module("model_stats", "model_stats.py")
        sidecar = sa_runtime._load_module("opus_sidecar_stt_to_srt", "opus_sidecar_stt_to_srt.py")
        cloud = sa_runtime._load_module("sa_update_cloud", "cloud_subtitle_service.py")
    yield SimpleNamespace(stats=stats, sidecar=sidecar, cloud=cloud)
    for name in ("executor", "translation_executor", "translation_call_executor", "render_executor"):
        executor = getattr(cloud, name, None)
        if executor is not None:
            executor.shutdown(wait=True)


def test_new_recognition_metadata_survives_result_packaging():
    cues = {"text_source": "asr", "media_duration_ms": 2000, "build_commit": "upstream-sha",
            "detected_language": "ja", "speakers_reason": "model missing",
            "speakers_review": {"needs_review": True, "confidence": 0.4},
            "music_spans": [{"start_ms": 0, "end_ms": 1000}],
            "cues": [{"index": 1, "start_ms": 0, "end_ms": 1000, "text": "こんにちは",
                      "continues_next": 0.825, "risk_flags": ["singing", "joins_next"]}]}
    report = {"source_language": "ja", "warnings": ["检测为日语（请求 zh）"]}
    subs = sa_bridge.subtitles_from_job(cues, report, "zh")
    result = api_format.subtitle_result(subs, {}, 0)
    assert result["source"]["cues"][0]["continues_next"] == 0.825
    assert result["source"]["cues"][0]["risk_flags"] == ["singing", "joins_next"]
    assert result["source"]["language"] == subs["lang"] == "ja"
    for key in ("music_spans", "detected_language"):
        assert result["source"][key] == cues[key]
    assert "speakers_reason" not in result["source"] and "speakers_review" not in result["source"]
    assert result["effective"] == {
        "speakers": False,
        "speakers_reason": "model missing",
        "speakers_review": {"needs_review": True, "confidence": 0.4},
    }
    assert result["source"]["warnings"] == report["warnings"]
    assert result["build_commit"] == "upstream-sha"


def test_flag_only_keeps_requested_source_language():
    subs = sa_bridge.subtitles_from_job({"cues": [], "detected_language": "ja"},
                                       {"source_language": "zh"}, "zh")
    assert subs["lang"] == "zh"
    assert subs["meta"]["detected_language"] == "ja"


def test_hindi_translation_and_progress(mods, monkeypatch):
    calls, progress = [], []

    def model(prompt, request):
        calls.append(prompt)
        return {"response": '<target><sn id="1">नमस्ते।</sn></target>'}, 0.01

    monkeypatch.setattr(mods.cloud, "post_mt", model)
    status = sa_runtime.run_translation(mods, "zh", ["hi"], [{"id": "c1", "text": "你好。"}],
                                            on_block=lambda done, total: progress.append((done, total)))
    assert status["results"]["hi"][0]["text"] == "नमस्ते।"
    assert len(calls) == 1 and "Hindi" in calls[0]
    assert progress[-1] == (1, 1)


def test_languages_overlap_keep_order_and_stats_job(mods, monkeypatch):
    barrier = threading.Barrier(2, timeout=2)
    jobs, progress = [], []

    def model(prompt, request):
        jobs.append(mods.stats._job.get())
        barrier.wait()
        answer = "Hello." if "English" in prompt else "こんにちは。"
        return {"response": f'<target><sn id="1">{answer}</sn></target>'}, 0.01

    monkeypatch.setattr(mods.cloud, "post_mt", model)
    status = sa_runtime.run_translation(mods, "zh", ["en", "ja"], [{"id": "c1", "text": "你好。"}],
                                            on_block=lambda done, total: progress.append((done, total)))
    assert set(status["results"]) == {"en", "ja"}
    assert len(jobs) == 2 and jobs[0] == jobs[1] and jobs[0][0] == "translation"
    assert progress[-1] == (1, 1)  # Polling can skip intermediate progress frames.


def test_missing_and_faulty_lines_retry_together(mods, monkeypatch):
    prompts = []

    def model(prompt, request):
        prompts.append(prompt)
        if len(prompts) == 1:
            body = '<sn id="1">I am going.</sn><sn id="3">Go.</sn>'
        else:
            body = '<sn id="1">I am not going.</sn><sn id="2">Wait.</sn>'
        return {"response": f"<target>{body}</target>"}, 0.01

    monkeypatch.setattr(mods.cloud, "post_mt", model)
    status = sa_runtime.run_translation(mods, "zh", ["en"], [
        {"id": "c1", "text": "我不去。"}, {"id": "c2", "text": "等等。"}, {"id": "c3", "text": "走吧。"}])
    assert [r["text"] for r in status["results"]["en"]] == ["I am not going.", "Wait.", "Go."]
    assert len(prompts) == 2
    assert "走吧。" not in prompts[1] and "我不去。" in prompts[1] and "等等。" in prompts[1]


def test_hotword_correction_uses_pinyin_and_keeps_times(mods):
    before = [mods.sidecar.SubtitleSegment(100, 800, "林青。")]
    after, fixes = mods.sidecar.correct_hotwords(before, ["林清"])
    assert [(s.start_ms, s.end_ms, s.text) for s in after] == [(100, 800, "林清。")]
    assert fixes == [{"from": "林青", "to": "林清", "start_ms": 100}]


def test_hotword_corrects_one_character_same_base_and_leaves_two_character_names(mods):
    before = [mods.sidecar.SubtitleSegment(100, 800, "是我吗。")]
    after, fixes = mods.sidecar.correct_hotwords(before, ["是我妈"])
    assert [(s.start_ms, s.end_ms, s.text) for s in after] == [(100, 800, "是我妈。")]
    assert fixes == [{"from": "是我吗", "to": "是我妈", "start_ms": 100}]
    untouched = [mods.sidecar.SubtitleSegment(100, 800, "沉冤。")]
    after, fixes = mods.sidecar.correct_hotwords(untouched, ["陈院"])
    assert [(s.start_ms, s.end_ms, s.text) for s in after] == [(100, 800, "沉冤。")]
    assert fixes == []


def test_standalone_vad_normalizes_cached_audio_without_downloading(mods, monkeypatch):
    import wave
    import numpy as np
    cloud = mods.cloud
    files = []
    def fake_vad(path, max_segment_ms):
        files.append(path)
        assert max_segment_ms == 12000
        with wave.open(str(path), "rb") as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
            assert wav.getnframes() == 16000
            assert any(wav.readframes(16000))
        return {"segments": [[100, 900]], "scores": [0.5], "duration": 1.0}

    monkeypatch.setattr(cloud, "download_vad_media", lambda *args: pytest.fail("unexpected download"))
    monkeypatch.setattr(cloud, "call_local_vad", fake_vad)
    existing = set(cloud.JOB_ROOT.iterdir())
    audio = {"waveform": np.full((1, 2, 48000), 0.25, dtype=np.float32), "sample_rate": 48000}
    body = sa_runtime.run_vad(mods, audio=audio, max_segment_ms=12000, request_id="mix-ep01")
    assert body["model"] == "PanShi-VAD-1.0" and body["build_commit"] == cloud.BUILD_COMMIT
    assert body["segments"] == [[100, 900]]
    assert body["segment_objects"] == [{"start_ms": 100, "end_ms": 900, "confidence": 0.5}]
    assert body["duration"] == 1.0 and body["request_id"] == "mix-ep01" and "job_id" not in body
    assert files and not files[0].exists() and set(cloud.JOB_ROOT.iterdir()) == existing
    monkeypatch.setattr(cloud, "call_local_vad", lambda *args: (_ for _ in ()).throw(RuntimeError("model failed")))
    with pytest.raises(Exception, match="model failed"):
        sa_runtime.run_vad(mods, audio=audio)
    assert set(cloud.JOB_ROOT.iterdir()) == existing


def test_standalone_vad_requires_audio(mods):
    with pytest.raises(TypeError, match="audio"):
        sa_runtime.run_vad(mods)


def test_standalone_vad_rejects_job_input(mods):
    with pytest.raises(TypeError, match="job_id"):
        sa_runtime.run_vad(mods, audio=object(), job_id="a"*32)


def test_enabled_speakers_keep_upstream_clustering_defaults(mods):
    request = mods.cloud.SubtitleJobRequest(
        video_url="https://example.com/a.mp4", source_language="ja", target_languages=[],
        speakers={"enabled": True, "num_speakers": None})
    assert request.speakers.per_cue is True
    assert request.speakers.diagnostics is False
    assert request.speakers.merge_short is False
    assert request.speakers.return_embeddings is False


def test_build_identity_is_upstream_not_comfy_image(tmp_path, monkeypatch):
    monkeypatch.setenv("BUILD_COMMIT", "unrelated-base-image-sha")
    env = sa_runtime._env(str(tmp_path), "cpu")
    commit = "143ffea7209a4b9cfd1b7d4a950d766236fc9a1f"
    assert sa_bridge.UPSTREAM_COMMIT == env["BUILD_COMMIT"] == commit
    assert sa_bridge.MODEL_VERSION == "sa-subtitle-143ffea"
    assert os.environ["BUILD_COMMIT"] == "unrelated-base-image-sha"


@pytest.fixture(scope="module")
def speech_modules(mods, tmp_path_factory):
    paths = tmp_path_factory.mktemp("speech-jobs")
    with sa_runtime._temp_env({"STT_JOB_DIR": str(paths), "STT_UPLOAD_DIR": str(paths / "uploads")}):
        asr = sa_runtime._load_module("sa_update_asr", "asr_server.py")
        stt = sa_runtime._load_module("sa_update_stt", "stt_job_server.py")
    yield asr, stt
    stt._job_executor.shutdown(wait=True)
    sys.modules.pop(asr.__name__, None)
    sys.modules.pop(stt.__name__, None)


def run_speech_batch(speech_modules, tmp_path, monkeypatch, *, requested, detected, hotwords=None):
    asr, stt = speech_modules
    asr_calls, asr_results, alignment_calls = [], [], []
    texts = ["Hello, my friend.", "今日はいい天気です。"][:len(detected)]
    chunks = [stt.AudioChunk(tmp_path / f"{i}.wav", 4000 * i, 4000 * (i + 1))
              for i in range(len(texts))]

    def transcribe(audio, **kwargs):
        asr_calls.append(kwargs)
        assert len(audio) == len(texts)
        return [SimpleNamespace(text=text, language=language)
                for text, language in zip(texts, detected)]

    monkeypatch.setattr(asr, "_ensure_model", lambda: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(asr, "_audio_duration", lambda *args, **kwargs: 4)

    def recognize(paths, settings):
        results = asr._transcribe(paths, settings.language, settings.hotwords or [], 16000, 0)
        asr_results.append(results)
        return results

    def align(items, language, url, timeout_s):
        alignment_calls.append((language, [path for path, _ in items]))
        return [{"ok": True, "items": [[text, 200, 500]]} for _, text in items]

    monkeypatch.setattr(stt, "generate_with_fallback", recognize)
    monkeypatch.setattr(stt, "call_aligner", align)
    settings = stt.JobSettings(language=requested, hotwords=hotwords, align=True)
    segments, stats = stt.transcribe_batch(list(enumerate(chunks, start=1)), settings)
    gate = stt.evaluate_production_gate(
        status="completed", duration_ms=4000 * len(chunks), segments=segments,
        raw_subtitle_segment_count=len(segments), stats=stats, retry_stats=[], remaining_failed=[],
        timestamp_source_counts=Counter(row["timestamp_source"] for row in stats),
        backend_summary={}, problem_summary={}, selected_pipeline="chunked", timings={},
        min_text_chars_per_min=0, min_segments_per_hour=0, align_requested=True,
    )
    return SimpleNamespace(asr_calls=asr_calls, asr_results=asr_results, alignment_calls=alignment_calls,
                           chunks=chunks, stats=stats, gate=gate)


@pytest.mark.parametrize("hotwords", [None, ["林清"]], ids=["plain", "hotword-second-pass"])
def test_auto_language_passes_quality_gate_with_per_language_alignment(
        speech_modules, tmp_path, monkeypatch, hotwords):
    run = run_speech_batch(speech_modules, tmp_path, monkeypatch, requested="auto",
                           detected=["English", "Japanese"], hotwords=hotwords)
    expected_calls = [{"language": None, "context": "林清"}, {"language": None}] if hotwords else [
        {"language": None}]
    assert run.asr_calls == expected_calls
    assert [[(r["language"], r.get("detected_language")) for r in batch] for batch in run.asr_results] == [
        [("auto", "English"), ("auto", "Japanese")]] * len(expected_calls)
    assert run.alignment_calls == [
        ("English", [run.chunks[0].path]), ("Japanese", [run.chunks[1].path])] * len(expected_calls)
    assert [row["timestamp_source"] for row in run.stats] == ["forced_alignment", "forced_alignment"]
    assert all(row.get("cues_cut_without_hotwords", False) == bool(hotwords) for row in run.stats)
    assert run.gate["passed"], run.gate


@pytest.mark.parametrize("requested,model_language", [("zh-CN", "Chinese"), ("ja", "Japanese")])
def test_explicit_language_has_priority_over_asr_detection(
        speech_modules, tmp_path, monkeypatch, requested, model_language):
    run = run_speech_batch(speech_modules, tmp_path, monkeypatch, requested=requested, detected=["English"])
    assert run.asr_calls == [{"language": model_language}]
    assert run.asr_results[0][0]["detected_language"] == "English"
    assert run.alignment_calls == [(requested, [run.chunks[0].path])]
    assert run.gate["passed"], run.gate


@pytest.mark.parametrize("detected", [None, "Chinese,English", "Thai"],
                         ids=["missing", "mixed-chunk", "unsupported"])
def test_auto_without_usable_language_fails_quality_gate_without_aligner_call(
        speech_modules, tmp_path, monkeypatch, detected):
    run = run_speech_batch(speech_modules, tmp_path, monkeypatch, requested="auto", detected=[detected])
    assert run.asr_results[0][0].get("detected_language") == detected
    assert run.alignment_calls == []
    assert run.stats[0]["timestamp_source"] == "text_fallback"
    assert not run.gate["passed"]
    assert "timestamp_alignment_missing" in run.gate["reasons"]


def test_stt_does_not_import_aligner_but_uses_the_same_language_mapping(speech_modules):
    _, stt = speech_modules
    module = ast.parse((sa_bridge.VENDOR_DIR / "stt_job_server.py").read_bytes())
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module == "aligner_server"
        or isinstance(node, ast.Import) and any(name.name == "aligner_server" for name in node.names)
        for node in ast.walk(module)
    )
    aligner_module = ast.parse((sa_bridge.VENDOR_DIR / "aligner_server.py").read_bytes())
    mapping = next(node.value for node in aligner_module.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "LANGUAGES" for target in node.targets))
    assert stt.ALIGNER_LANGUAGES == ast.literal_eval(mapping)


@pytest.mark.parametrize("language,code", [
    ("Chinese", "zh-CN"), ("Cantonese", "zh-CN"), ("zh", "zh-CN"), ("zh-CN", "zh-CN"),
    ("English", "en"), ("Japanese", "ja"), ("Korean", "ko"),
    ("French", None), ("Thai", None), ("Chinese,English", None), ("", None),
])
def test_probe_alignable_language(speech_modules, language, code):
    _, stt = speech_modules
    assert stt.probe_alignable_language(language) == code


def test_select_probe_chunks_skips_gaps_and_caps_short_speech_sampling(speech_modules, tmp_path):
    _, stt = speech_modules
    intervals = [(0, 1200, "gap"), (1400, 1550, "initial"), (2000, 2500, "initial"),
                 (3000, 4500, "initial"), (5000, 5750, "initial"), (6500, 7200, "initial")]
    chunks = [stt.AudioChunk(tmp_path / f"{i}.wav", start, end, label=label)
              for i, (start, end, label) in enumerate(intervals)]
    assert stt.select_probe_chunks(chunks, 350) == chunks[2:5]
    assert stt.select_probe_chunks(chunks[3:], 350) == chunks[3:4]
    assert stt.select_probe_chunks(chunks[:2], 350) == []


@pytest.mark.parametrize("labels,code", [
    (["Chinese", "Cantonese", "English"], "zh-CN"),
    (["English", "French", "English"], "en"),
    (["Japanese"], "ja"),
    (["Korean", "", ""], "ko"),
])
def test_vote_probe_language_picks_majority(speech_modules, labels, code):
    _, stt = speech_modules
    result = stt.vote_probe_language(labels)
    assert result["ok"] and result["language"] == result["detected_language"] == code
    assert [vote["detected_language"] for vote in result["votes"]] == [label or None for label in labels]


@pytest.mark.parametrize("labels,reason", [
    (["Chinese,English"], "unsupported"),
    (["Thai", "French"], "unsupported"),
    (["English", "French", "French"], "mixed"),
    (["Chinese", "English"], "mixed"),
    (["", " "], "undetected"),
])
def test_vote_probe_language_rejects_without_usable_majority(speech_modules, labels, reason):
    _, stt = speech_modules
    result = stt.vote_probe_language(labels)
    assert not result["ok"] and result["reason"] == reason
    assert "language" not in result
