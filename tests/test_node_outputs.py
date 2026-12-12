"""Node output contracts using local fixtures and model substitutes."""
import importlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
from urllib.parse import parse_qs, urlsplit
import wave

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def nodes(tmp_path, monkeypatch):
    package_name = "subtitle_output_test_package"
    package = types.ModuleType(package_name)
    package.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, package_name, package)
    folders = types.ModuleType("folder_paths")
    folders.models_dir = str(tmp_path / "models")
    folders.folder_names_and_paths = {}
    folders.get_folder_paths = lambda name: [str(tmp_path / "models" / name)]
    folders.get_output_directory = lambda: str(tmp_path / "output")

    def save_path(prefix, output_dir):
        relative = Path(prefix)
        directory = Path(output_dir) / relative.parent
        directory.mkdir(parents=True, exist_ok=True)
        return str(directory), relative.name, 1, str(relative.parent), prefix

    folders.get_save_image_path = save_path
    monkeypatch.setitem(sys.modules, "folder_paths", folders)
    try:
        api = importlib.import_module(f"{package_name}.nodes_api")
        sa = importlib.import_module(f"{package_name}.nodes_sa")
        yield api, sa, Path(folders.get_output_directory())
    finally:
        for name in list(sys.modules):
            if name.startswith(package_name + "."):
                sys.modules.pop(name)


def test_vad_workflow_returns_upstream_json(nodes, tmp_path, monkeypatch):
    _, sa, _ = nodes
    graph = json.loads((ROOT / "workflows/工作流4_星鉴原版_语音检测_api.json").read_text())
    inputs = graph["1"]["inputs"]
    assert graph["1"]["class_type"] == "SAVad"
    loader_id, slot = inputs["audio"]
    assert slot == 0 and graph[loader_id]["class_type"] == "LoadAudioFromURLCached_ZHO"
    assert set(graph[loader_id]["inputs"]) == {"url", "filename_prefix", "force_format"}
    spec = sa.SAVad.INPUT_TYPES()
    assert spec["required"]["audio"][0] == "AUDIO"
    assert {"job_id", "audio_url", "download_headers", "request_timeout_s"}.isdisjoint(
        set(spec["required"]) | set(spec["optional"]) | set(inputs))
    ui = json.loads((ROOT / "workflows/工作流4_星鉴原版_语音检测.json").read_text())
    by_id = {str(node["id"]): node for node in ui["nodes"]}
    assert by_id["1"]["widgets_values"] == [inputs[k] for k in ("vad_model", "unload_after", "max_segment_ms", "request_id")]
    wire = ui["links"][0]
    assert wire[1:] == [int(loader_id), 0, 1, 0, "AUDIO"]
    assert by_id[loader_id]["outputs"][0]["links"] == [wire[0]]
    assert by_id["1"]["inputs"][0] == {"name": "audio", "type": "AUDIO", "link": wire[0]}
    monkeypatch.setattr(sa, "_runtime_env", lambda **kwargs: (str(tmp_path), "cpu"))
    monkeypatch.setattr(sa.model_paths, "resolve", lambda *args: "/models/VAD/PanShi-VAD-1.0")
    seen = {}

    def prepare(root, device, **kwargs):
        seen["vad"] = kwargs.get("vad")
        return types.SimpleNamespace()

    def run_vad(mods, **fields):
        seen["fields"] = fields
        return {"model": "PanShi-VAD-1.0", "segments": [[100, 900]], "segment_objects": [{"start_ms": 100, "end_ms": 900}]}

    monkeypatch.setattr(sa.sa_runtime, "prepare", prepare)
    monkeypatch.setattr(sa.sa_runtime, "run_vad", run_vad)
    monkeypatch.setattr(sa.sa_runtime, "unload_all", lambda: None)
    audio = object()
    result = sa.SAVad().run(**{**inputs, "audio": audio})
    assert seen["vad"] == "/models/VAD/PanShi-VAD-1.0"
    assert seen["fields"]["audio"] is audio and "job_id" not in seen["fields"]
    assert seen["fields"]["max_segment_ms"] == 15000
    body = json.loads(result["ui"]["text"][0])
    assert body["segments"] == [[100, 900]]
    assert result["result"] == (result["ui"]["text"][0],)


def test_render_returns_mp4_once_under_gifs(nodes, tmp_path, monkeypatch):
    _, sa, output_dir = nodes
    status = {"status": "completed", "progress": 100, "error": None,
              "cover": {"applied": False}, "stats": {"duration_ms": 2400}}
    monkeypatch.setattr(sa, "_runtime_env", lambda **kwargs: (str(tmp_path / "work"), "cpu"))
    monkeypatch.setattr(sa.sa_runtime, "font_config", lambda *args: "fontconfig.xml")
    monkeypatch.setattr(sa.model_paths, "resolve", lambda *args: str(tmp_path / "fonts"))

    # prepare supplies font names to the node; encoding is the mocked boundary.
    runtime = types.SimpleNamespace(cloud=types.SimpleNamespace(RENDER_FONTS={"sans": "Noto Sans CJK SC"}))
    monkeypatch.setattr(sa.sa_runtime, "prepare", lambda *args: runtime)

    def render(mods, fields, output_path, fontconfig):
        assert fields["cues"][0]["top_text"] == "原文"
        assert fields["cover"] == {"mode": "none", "region": None, "source_job_id": None}
        Path(output_path).write_bytes(b"mock encoded video")
        return status

    monkeypatch.setattr(sa.sa_runtime, "run_render", render)
    result = sa.SARender().run(
        "https://example.com/video.mp4",
        '[{"start_ms":1000,"end_ms":2400,"text":"Translation","top_text":"原文"}]',
        "medium", "sans", "none", "subtitle_render/render",
    )
    assert sa.SARender.OUTPUT_NODE is True
    assert sa.SARender.RETURN_TYPES == ("STRING",)
    assert set(result["ui"]) == {"text", "gifs"}
    assert len(result["ui"]["gifs"]) == 1
    video = result["ui"]["gifs"][0]
    assert video == {"filename": "render_00001_.mp4", "subfolder": "subtitle_render",
                     "type": "output", "format": "video/h264-mp4"}
    assert (output_dir / video["subfolder"] / video["filename"]).read_bytes() == b"mock encoded video"
    assert result["result"] == (result["ui"]["text"][0],)
    metadata = json.loads(result["result"][0])
    assert metadata == {**status, "video": {k: video[k] for k in ("filename", "subfolder", "type")}}


@pytest.mark.parametrize("mode,node_id,workflow", [
    ("subtitle", "4", "工作流1_星鉴原版_音视频转字幕与翻译_api.json"),
    ("translate", "3", "工作流2_星鉴原版_字幕翻译_api.json"),
])
@pytest.mark.parametrize("targets", [[], ["en", "ja"]])
def test_subtitle_workflows_write_json_and_srt_files(nodes, mode, node_id, workflow, targets):
    api, _, output_dir = nodes
    graph = json.loads((ROOT / "workflows" / workflow).read_text())
    assert graph[node_id]["class_type"] == "SubtitleResult"
    assert graph[node_id]["inputs"]["mode"] == mode
    source = api.SubtitleLoadCues().run(
        '[{"cue_id":"c1","start_ms":1000,"end_ms":2400,"text":"你好","speaker_id":"S1"}]', "zh",
    )[0]
    by_lang = {
        lang: {"lang": lang, "items": [{**source["items"][0], "text": text, "status": "succeeded"}]}
        for lang, text in {"en": "Hello", "ja": "こんにちは"}.items() if lang in targets
    }
    result = api.SubtitleResult().run(source, mode, graph[node_id]["inputs"]["filename_prefix"],
                                     {"by_lang": by_lang, "effective": {"glossary": True, "reference": False}})
    assert api.SubtitleResult.OUTPUT_NODE is True
    assert set(result["ui"]) == {"text", "files"}
    assert len(result["ui"]["files"]) == 2 + len(targets)
    assert all(file["type"] == "output" for file in result["ui"]["files"])
    paths = [output_dir / file["subfolder"] / file["filename"] for file in result["ui"]["files"]]
    metadata = json.loads(result["ui"]["text"][0])
    assert json.loads(paths[0].read_text()) == metadata
    assert result["result"] == (result["ui"]["text"][0],)
    assert paths[1].name.endswith("_zh.srt")
    assert paths[1].read_text() == "1\n00:00:01,000 --> 00:00:02,400\n你好\n"
    for path, lang in zip(paths[2:], targets):
        assert path.name.endswith(f"_{lang}.srt")
        assert by_lang[lang]["items"][0]["text"] in path.read_text()
    if mode == "subtitle":
        assert metadata["source"]["cues"][0]["text"] == "你好"
        assert set(metadata["translations"]) == set(targets)
    else:
        assert set(metadata["results"]) == set(targets)
        assert all(metadata["results"][lang][0]["cue_id"] == "c1" for lang in targets)


@pytest.mark.parametrize("options,expected", [
    ({}, {"hotword_correction": True, "merge_sentences": False, "language_mismatch": "flag"}),
    ({"hotword_correction": False, "merge_sentences": True, "language_mismatch": "redo"},
     {"hotword_correction": False, "merge_sentences": True, "language_mismatch": "redo"}),
])
def test_recognition_new_options_and_old_workflow_defaults(nodes, tmp_path, monkeypatch, options, expected):
    _, sa, _ = nodes
    graph = json.loads((ROOT / "workflows/工作流1_星鉴原版_音视频转字幕与翻译_api.json").read_text())
    inputs = graph["1"]["inputs"]
    for key in expected:
        inputs.pop(key, None)  # Saved workflows from before this update have no new fields.
        assert key in sa.SASubtitleRecognize.INPUT_TYPES()["optional"]
    inputs.update(options)
    monkeypatch.setattr(sa, "_runtime_env", lambda **kwargs: (str(tmp_path), "cpu"))
    monkeypatch.setattr(sa.model_paths, "resolve", lambda *args: "/models/unused")
    monkeypatch.setattr(sa.sa_runtime, "prepare", lambda *args, **kwargs: types.SimpleNamespace(cloud=None))
    monkeypatch.setattr(sa.sa_runtime, "unload_all", lambda: None)

    def run_job(mods, fields):
        assert {k: fields[k] for k in expected} == expected
        return {"cues": []}, {}

    monkeypatch.setattr(sa.sa_runtime, "run_subtitle_job", run_job)
    assert sa.SASubtitleRecognize().run(**inputs)[0]["items"] == []


def test_nodes_execute_native_task_with_long_untimed_context(nodes, tmp_path, monkeypatch):
    api, sa, _ = nodes
    root = tmp_path / 'runtime'
    with sa.sa_runtime._temp_env({'SUBTITLE_JOB_ROOT': str(root), 'MODEL_STATS_URL': ''}):
        stats = sa.sa_runtime._load_module('model_stats', 'model_stats.py')
        cloud = sa.sa_runtime._load_module('sa_node_contract_cloud', 'cloud_subtitle_service.py')
    mods = types.SimpleNamespace(stats=stats, cloud=cloud)
    seen = []
    def model(prompt, request):
        seen.append(prompt)
        return {'response': '<target><sn id="2">Hello.</sn></target>', 'prompt_eval_count': 13, 'eval_count': 2}, .01
    monkeypatch.setattr(cloud, 'post_mt', model)
    monkeypatch.setattr(sa, '_runtime_env', lambda **kwargs: (str(root), 'cpu'))
    monkeypatch.setattr(sa, '_gguf_path', lambda name: '/fake/model.gguf')
    monkeypatch.setattr(sa, '_progress', lambda: None)
    monkeypatch.setattr(sa.sa_runtime, 'prepare', lambda *args, **kwargs: mods)
    ctx = '这段是语境' * 120
    source = api.SubtitleLoadCues().run(json.dumps([
        {'id':'context', 'text':ctx, 'context':True}, {'id':'line', 'text':'你好。'}]), 'zh')[0]
    try:
        translated = sa.SATranslate().run(source, 'en', 'fake', False)[0]
        result = api.SubtitleResult().run(source, 'translate', 'contract/result', translated)
        payload = json.loads(result['result'][0])
        assert ctx in seen[0]
        assert [r['cue_id'] for r in payload['results']['en']] == ['line']
        assert payload['stats']['requests'] == 1 and payload['stats']['prompt_tokens'] == 13
        assert payload['stats']['cue_count'] == 1
        assert payload['upstream']['translation'] == translated['upstream']
        assert len(result['ui']['files']) == 1  # Untimed upstream items have no invented SRT timestamps.
        for subs, targets in ((source, ''), (api.SubtitleLoadCues().run('[]','zh')[0], 'en')):
            with pytest.raises(cloud.HTTPException) as got:
                sa.SATranslate().run(subs, targets, 'fake', False)
            assert got.value.status_code == 400
        srt = '1\n00:00:00,000 --> 00:00:01,000\n  原文  \n\ninvalid block\n'
        expected = [{'start_ms':cloud.srt_ms(c.start), 'end_ms':cloud.srt_ms(c.end), 'text':c.text}
                    for c in cloud.parse_srt(_write_srt(tmp_path, srt))]
        assert sa._source_cues(srt, cloud) == expected
    finally:
        for name in ('executor', 'translation_executor', 'translation_call_executor', 'render_executor'):
            getattr(cloud, name).shutdown(wait=True)


@pytest.fixture
def auto_runtime(nodes, tmp_path, monkeypatch):
    _, sa, _ = nodes
    runtime = sa.sa_runtime
    monkeypatch.setenv("MODEL_STATS_URL", "")
    monkeypatch.setenv("FORCED_ALIGNER_ENABLED", "1")
    monkeypatch.setenv("VAD_DEVICE", "cpu")
    monkeypatch.setenv("VAD_MODEL_DIR", "")
    model_management = types.ModuleType("comfy.model_management")
    model_management.get_torch_device = lambda: "cpu"
    model_management.free_memory = lambda *_: None
    model_management.throw_exception_if_processing_interrupted = lambda: None
    utils = types.ModuleType("comfy.utils")
    utils.ProgressBar = lambda _: types.SimpleNamespace(update_absolute=lambda *_: None)
    comfy = types.ModuleType("comfy")
    comfy.model_management = model_management
    comfy.utils = utils
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", model_management)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)

    calls = []
    session_send = requests.Session.send

    def record_request(session, request, **kwargs):
        url = urlsplit(request.url)
        assert f"{url.scheme}://{url.netloc}" in runtime.HOSTS.values(), request.url
        call = types.SimpleNamespace(path=url.path, request=request, response=None)
        calls.append(call)
        call.response = session_send(session, request, **kwargs)
        return call.response

    monkeypatch.setattr(requests.Session, "send", record_request)
    module_names = (
        "model_stats", "opus_sidecar_stt_to_srt", "sa_asr_server", "sa_vad_server",
        "sa_aligner_server", "sa_stt_job_server", "sa_cloud_subtitle_service",
    )
    previous_modules = {name: sys.modules.get(name) for name in module_names}
    with TemporaryDirectory(dir=tmp_path) as work:
        monkeypatch.setattr(sa.folder_paths, "get_temp_directory", lambda: work, raising=False)
        model_dir = Path(work) / "models"
        monkeypatch.setattr(sa.folder_paths, "get_folder_paths", lambda name: [str(model_dir / name)])
        for kind in ("sa_asr", "sa_vad", "sa_aligner", "sa_mt"):
            folder, name, _ = sa.model_paths.EXPECTED[kind]
            (model_dir / folder / name).mkdir(parents=True)
        gguf_dir = Path(sa.model_paths.resolve("sa_mt", "PanShi-MT-1.0"))
        (gguf_dir / "fixture.gguf").touch()
        try:
            # prepare loads the vendored apps and their original in-process HTTP adapter.
            mods = runtime.prepare(str(Path(work) / "sa_subtitle"), "cpu")
            yield sa, mods, Path(work), calls
        finally:
            for module_name, executors in (
                ("sa_stt_job_server", ("_job_executor",)),
                ("sa_cloud_subtitle_service", (
                    "executor", "translation_executor", "translation_call_executor", "render_executor",
                )),
            ):
                module = sys.modules.get(module_name)
                if module is not None and module is not previous_modules[module_name]:
                    for name in executors:
                        getattr(module, name).shutdown(wait=True)
            runtime._STATE.clear()
            for name, previous in previous_modules.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous


def auto_recognition_inputs(auto_runtime, monkeypatch, detected, translated_text="Hello from the park."):
    sa, mods, work, _ = auto_runtime
    text = {
        "Chinese": "林清今天和我们一起去公园散步。",
        "Japanese": "今日はみんなで公園を散歩します。",
        "Korean": "오늘은 우리 모두 공원에서 산책합니다.",
        "English": "We are walking to the park together today.",
    }.get(detected, "Speech fixture.")
    if detected is None:
        media = work / "silent.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
             "-i", "color=size=32x32:duration=1", "-an", "-c:v", "mpeg4", str(media)],
            check=True, timeout=15,
        )
    else:
        media = work / "speech.wav"
        with wave.open(str(media), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x01\x00" * (16000 * 6))

    def download(job_id, _request):
        local = mods.cloud.job_dir(job_id) / media.name
        shutil.copyfile(media, local)
        return {"path": str(local)}

    def transcribe(audio, language):
        assert language in (None, detected)
        return [types.SimpleNamespace(text=text, language=detected) for _ in audio]

    def align(audio, text, language):
        assert language == [detected] * len(audio)
        return [
            [types.SimpleNamespace(text=unit, start_time=0.18 + 0.1 * i, end_time=0.27 + 0.1 * i)
             for i, unit in enumerate(mods.cloud.aligner_units(line))]
            for line in text
        ]

    def translate(payload):
        ids = set(re.findall(r'<sn id="(\d+)">', payload["prompt"]))
        assert ids
        lines = "".join(f'<sn id="{i}">{translated_text}</sn>' for i in sorted(ids))
        return {"response": f"<target>{lines}</target>", "prompt_eval_count": 10, "eval_count": 5}

    monkeypatch.setattr(mods.cloud, "download_media", download)
    vad = types.SimpleNamespace(generate=lambda input: [{"value": [[300, 4200]]}])
    monkeypatch.setattr(mods.vad, "_ensure_vad_model", lambda *_: vad)
    monkeypatch.setattr(mods.asr, "_ensure_model", lambda: types.SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(mods.aligner, "_ensure_model", lambda: types.SimpleNamespace(align=align))
    monkeypatch.setattr(sa.sa_runtime, "_llm_generate", translate)

    graph = json.loads((ROOT / "workflows/工作流1_星鉴原版_音视频转字幕与翻译_api.json").read_text())
    media_type = "video_url" if detected is None else "audio_url"
    return {
        **graph["1"]["inputs"], "media_type": media_type, "url": f"https://fixture.invalid/{media.name}",
        "source_language": "auto", "subtitle_source": "asr", "unload_after": False,
        "request_options": '{"poll_interval_s":0.02}',
    }


@pytest.mark.parametrize("detected,source,target,translated_text", [
    ("Japanese", "ja", "en", "Hello from the park."),
    ("Chinese", "zh-CN", "en", "Hello from the park."),
    ("Korean", "ko", "en", "Hello from the park."),
    ("English", "en", "ja", "公園で散歩します。"),
])
def test_auto_recognition_and_translation_use_in_process_services(
        auto_runtime, monkeypatch, detected, source, target, translated_text):
    sa, _, _, calls = auto_runtime
    inputs = auto_recognition_inputs(auto_runtime, monkeypatch, detected, translated_text)
    subtitles, report_json = sa.SASubtitleRecognize().run(**inputs)
    report = json.loads(report_json)
    assert subtitles["lang"] == report["source_language"] == source
    assert subtitles["meta"]["detected_language"] == report["detected_language"] == source
    assert subtitles["items"]
    assert report["stt"]["production_gate"]["passed"]
    result, = sa.SATranslate().run(subtitles, json.dumps([target]), "PanShi-MT-1.0", False)
    items = result["by_lang"][target]["items"]
    assert {item["status"] for item in items} == {"succeeded"}
    assert {item["text"] for item in items} == {translated_text}

    upload, = [call for call in calls if call.path == "/v1/stt/files"]
    probe, = [call for call in calls if call.path == "/v1/stt/probe-language"]
    submit, = [call for call in calls if call.path == "/v1/stt/srt-jobs/from-file"]
    file_id = upload.response.json()["file_id"]
    assert report["stt_upload"]["file_id"] == file_id
    assert probe.response.json()["language"] == source
    assert parse_qs(probe.request.body)["file_id"] == [file_id]
    assert parse_qs(submit.request.body)["file_id"] == [file_id]
    assert parse_qs(submit.request.body)["language"] == [source]
    paths = [call.path for call in calls]
    assert paths.index(probe.path) < paths.index("/v1/stt/vad") < paths.index("/v1/stt/transcribe")
    assert paths.index("/v1/stt/transcribe") < paths.index(submit.path) < paths.index("/v1/align")
    assert paths.index("/v1/align") < paths.index("/api/generate")


def test_auto_chinese_recognition_uses_legacy_zh_glossary_in_translation(auto_runtime, monkeypatch):
    sa, _, _, calls = auto_runtime
    translated_text = "Lin Qing goes for a walk with us in the park today."
    inputs = auto_recognition_inputs(auto_runtime, monkeypatch, "Chinese", translated_text)
    subtitles, _ = sa.SASubtitleRecognize().run(**inputs)
    assert subtitles["lang"] == subtitles["meta"]["detected_language"] == "zh-CN"
    assert any("林清" in item["text"] for item in subtitles["items"])

    glossary = '{"entries":[{"zh":"林清","en":"Lin Qing"}]}'
    result, = sa.SATranslate().run(subtitles, '["en"]', "PanShi-MT-1.0", False, glossary=glossary)
    assert result["effective"]["glossary"] is True
    assert result["upstream"]["glossary_terms"] == 1
    items = result["by_lang"]["en"]["items"]
    assert {item["status"] for item in items} == {"succeeded"}
    assert {item["text"] for item in items} == {translated_text}
    assert any(
        "林清" in (prompt := json.loads(call.request.body)["prompt"]) and "Lin Qing" in prompt
        for call in calls if call.path == "/api/generate"
    )


def test_auto_recognition_cannot_translate_to_detected_language(auto_runtime, monkeypatch):
    sa, mods, _, calls = auto_runtime
    subtitles, _ = sa.SASubtitleRecognize().run(**auto_recognition_inputs(auto_runtime, monkeypatch, "English"))
    assert subtitles["lang"] == subtitles["meta"]["detected_language"] == "en"
    with pytest.raises(mods.cloud.HTTPException) as got:
        sa.SATranslate().run(subtitles, '["en"]', "PanShi-MT-1.0", False)
    assert got.value.status_code == 400
    assert got.value.detail == "unsupported target_languages: ['en']"
    assert not any(call.path == "/api/generate" for call in calls)


@pytest.mark.parametrize("detected", ["Thai", "French", None], ids=["th", "fr", "no-audio"])
def test_auto_probe_rejects_unusable_language_before_recognition(auto_runtime, monkeypatch, detected):
    sa, mods, _, calls = auto_runtime
    inputs = auto_recognition_inputs(auto_runtime, monkeypatch, detected)
    with pytest.raises(RuntimeError, match="无法确定原文语种"):
        sa.SASubtitleRecognize().run(**inputs)
    status_path, = mods.cloud.JOB_ROOT.glob("*/status.json")
    status = mods.cloud.read_json(status_path)
    report = mods.cloud.read_json(status_path.with_name("report.json"))
    assert status["status"] == "failed"
    assert status["failed_stage"] == report["failure_stage"] == "language_probe"
    assert not any(call.path == "/v1/stt/srt-jobs/from-file" for call in calls)
    if detected is None:
        assert "没有音轨" in status["error"]
        assert calls == []
    else:
        probe, = [call for call in calls if call.path == "/v1/stt/probe-language"]
        assert probe.response.json()["reason"] == report["language_probe"]["reason"] == "unsupported"


def _write_srt(tmp_path, text):
    path = tmp_path / 'source.srt'
    path.write_text(text)
    return path
