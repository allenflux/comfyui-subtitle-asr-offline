"""配音用翻译（fit_duration）走原版代码的整条链路：API cues → 原版 translate_items（假翻译模型、假改写模型）→ 结果 JSON。
要 fastapi、uvicorn、requests（同原版测试）；没有时跳过。"""
import json
import os
import re
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import api_format  # noqa: E402
import sa_bridge  # noqa: E402
import sa_runtime  # noqa: E402
from subtitle_core import make_subtitles  # noqa: E402

SOURCE_LINE = re.compile(r'<sn id="(\d+)">(.*?)</sn>')


@pytest.fixture(scope="module")
def mods(tmp_path_factory):
    with sa_runtime._temp_env({"SUBTITLE_JOB_ROOT": str(tmp_path_factory.mktemp("dubbing-jobs")), "MODEL_STATS_URL": ""}):
        stats = sa_runtime._load_module("model_stats", "model_stats.py")
        cloud = sa_runtime._load_module("sa_dubbing_cloud", "cloud_subtitle_service.py")
    yield SimpleNamespace(stats=stats, cloud=cloud)
    for name in ("executor", "translation_executor", "translation_call_executor", "render_executor"):
        getattr(cloud, name).shutdown(wait=True)


@pytest.fixture
def dubbing(mods, monkeypatch):
    """假翻译模型按 said 逐条作答；假改写模型依次回 rewrites（最后一个重复）。"""
    def start(said, rewrites):
        def post_mt(prompt, request):
            source = prompt.rsplit("<source>\n", 1)[1]
            out = "".join(f'<sn id="{n}">{said[text]}</sn>' for n, text in SOURCE_LINE.findall(source))
            return {"response": f"<target>{out}</target>", "prompt_eval_count": 10, "eval_count": 4}, 0.01

        calls = []

        def post_rewrite(messages):
            calls.append(messages)
            return rewrites[min(len(calls), len(rewrites)) - 1], {"prompt_tokens": 100, "completion_tokens": 8}

        monkeypatch.setattr(mods.cloud, "post_mt", post_mt)
        monkeypatch.setattr(mods.cloud, "post_rewrite", post_rewrite)
        monkeypatch.setattr(mods.cloud, "REWRITE_BASE_URL", "http://rewrite.test")
        return calls

    return start


def _cues(*lines):
    return json.dumps([{"cue_id": cid, "start_ms": s, "end_ms": e, "text": t, "speaker_id": spk}
                       for cid, s, e, t, spk in lines], ensure_ascii=False)


def _translate(mods, subtitles, fit_duration=True, speech_rates=None):
    items, by_id = sa_bridge.translation_items(subtitles)
    used = sa_runtime.run_translation(mods, "zh", ["en"], items, fit_duration=fit_duration,
                                               speech_rates=speech_rates)
    by_lang = sa_bridge.translations_from_job(used, by_id)
    effective = {"glossary": False, "reference": False, "fit_duration": bool(used["fit_duration"]),
                 "speech_rates": bool(used["speech_rates"])}
    return by_lang, effective


def test_dub_lines_join_one_speakers_short_lines(mods, dubbing):
    # 原版 10-31 的例子：同一说话人连着的 0.4 秒短句并成一句配，整句改短；字幕仍用逐条译文
    said = {"打不得，": "Don't hit me,", "骂不得，": "don't scold me,", "惹不得，": "don't provoke me,",
            "说不得。": "don't criticize me.", "走吧。": "Go."}
    calls = dubbing(said, ["Don't hit, scold, provoke or criticize me."])
    subs = make_subtitles(api_format.parse_cues(_cues(
        ("a1", 9600, 10080, "打不得，", "S2"), ("a2", 10080, 10480, "骂不得，", "S2"),
        ("a3", 10560, 10960, "惹不得，", "S2"), ("a4", 11120, 12540, "说不得。", "S2"),
        ("b1", 13000, 14000, "走吧。", "S1"))), "zh")
    by_lang, effective = _translate(mods, subs)

    res = api_format.translate_result(subs, by_lang, effective, 0)
    rows = res["results"]["en"]
    assert [r["text"] for r in rows] == list(said.values()) and [r["dub_line"] for r in rows] == [1, 1, 1, 1, 2]
    first, second = res["dub_lines"]["en"]
    # 整句的时间算到下一句开始前 80 毫秒：(13000 - 80 - 9600) / 70 = 47 字；并起来的 66 字超了，改短
    assert first == {"line": 1, "cue_ids": ["a1", "a2", "a3", "a4"], "start_ms": 9600, "end_ms": 12540,
                     "speaker_id": "S2", "text": "Don't hit, scold, provoke or criticize me.", "actual_chars": 42,
                     "max_chars": 47, "over_limit": False, "shortened": True}
    assert second["cue_ids"] == ["b1"] and second["text"] == "Go." and second["speaker_id"] == "S1"
    assert res["effective"] == {"glossary": False, "reference": False, "fit_duration": True, "speech_rates": False}
    assert res["stats"]["rewrite_requests"] == len(calls) == 1

    # 工作流一（字幕任务结果）同样带，条目按 index
    sub = api_format.subtitle_result(subs, by_lang, 0)
    assert [line["indexes"] for line in sub["dub_lines"]["en"]] == [[1, 2, 3, 4], [5]]
    assert [t["dub_line"] for t in sub["translations"]["en"]] == [1, 1, 1, 1, 2]


def test_speech_rates_reach_the_original(mods, dubbing):
    # 原版 11-02 的例子：按传入的语速（每字 98 毫秒、每句另加 300）算上限，比按语种估计的更紧
    said = {"佛要有魔才算修，": "Buddha needs demons to practice,", "你来乱我的定力。": "you come to disturb my focus."}
    dubbing(said, ["Buddha needs demons. Disturb me."])
    subs = make_subtitles(api_format.parse_cues(_cues(("m1", 0, 1600, "佛要有魔才算修，", "S1"),
                                                      ("m2", 2000, 3000, "你来乱我的定力。", "S1"))), "zh")
    plain, eff = _translate(mods, subs)
    assert plain["en"]["meta"]["dub_lines"][0]["max_chars"] == 3000 // 70 and eff["speech_rates"] is False

    rates = sa_bridge.speech_rates_payload('{"en": {"S1": {"ms_per_char": 98, "fixed_ms": 300}}}')
    by_lang, eff = _translate(mods, subs, speech_rates=rates)
    line = api_format.translate_result(subs, by_lang, eff, 0)["dub_lines"]["en"][0]
    assert line["max_chars"] == (3000 - 300) // 98 and line["shortened"] is True and eff["speech_rates"] is True
    # 不在 target_languages 里的语种原版拒绝
    with pytest.raises(mods.cloud.HTTPException, match="speech_rates"):
        _translate(mods, subs, speech_rates={"ja": {"*": {"ms_per_char": 98}}})


def test_no_dub_lines_without_fit_duration(mods, dubbing):
    dubbing({"走吧。": "Go.", "好。": "OK."}, ["unused"])
    subs = make_subtitles(api_format.parse_cues(_cues(("a", 0, 1000, "走吧。", "S1"), ("b", 1100, 2000, "好。", "S1"))), "zh")
    by_lang, eff = _translate(mods, subs, fit_duration=False)
    res = api_format.translate_result(subs, by_lang, eff, 0)
    assert "dub_lines" not in res and "dub_line" not in res["results"]["en"][0] and eff["fit_duration"] is False


def test_speech_rates_payload():
    assert sa_bridge.speech_rates_payload("") == {}
    with pytest.raises(api_format.InvalidRequest):
        sa_bridge.speech_rates_payload("[1]")


def test_render_cover_modes_are_the_originals(mods):
    # 压制节点给的 cover_mode 选项就是原版收的（11-01 起 none / crop_pad / crop_scale / band，没有 blur）
    src = open(os.path.join(ROOT, "nodes_sa.py"), encoding="utf-8").read()
    options = re.search(r'"cover_mode": \((\[[^\]]*\])', src).group(1)
    assert set(json.loads(options)) == mods.cloud.RENDER_MODES and json.loads(options)[0] == "none"
