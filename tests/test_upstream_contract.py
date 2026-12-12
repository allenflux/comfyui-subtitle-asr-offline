"""Wrapper fidelity: upstream owns validation, limits, ordering and task lifecycle."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_format as af
import sa_bridge
import sa_runtime
from subtitle_core import make_subtitles


@pytest.fixture
def cloud(tmp_path):
    with sa_runtime._temp_env({'SUBTITLE_JOB_ROOT': str(tmp_path), 'MODEL_STATS_URL': ''}):
        stats = sa_runtime._load_module('model_stats', 'model_stats.py')
        module = sa_runtime._load_module('sa_contract_cloud', 'cloud_subtitle_service.py')
    yield SimpleNamespace(cloud=module, stats=stats)
    for name in ('executor', 'translation_executor', 'translation_call_executor', 'render_executor'):
        getattr(module, name).shutdown(wait=True)


def test_inputs_preserve_text_order_duplicates_and_large_payloads():
    text = '  ' + '字' * 700 + '\n'
    raw = [{'cue_id': str(i), 'start_ms': 9000-i, 'end_ms': 10000, 'text': text}
           for i in range(3001)]
    cues = af.parse_cues(json.dumps(raw))
    assert [c['cue_id'] for c in cues] == [c['cue_id'] for c in raw]
    assert all(c['text'] == text for c in cues)
    ctx = af.parse_context(json.dumps([{'text': text}]))
    assert ctx[0]['text'] == text
    words = ['  名字  ', '', '名字', '名字', '长' * 30] * 30
    assert af.parse_hotwords(json.dumps(words)) == words
    assert sa_bridge.parse_languages('[" en ", "", "en", "en"]') == [' en ', '', 'en', 'en']
    assert af.check_source('') == '' and af.check_source(' zh ') == ' zh '


def test_native_items_and_legacy_aliases_keep_request_order():
    raw = [{'id': 'b', 'text': ' 后 ', 'context': True, 'start_ms': 2000, 'end_ms': 3000},
           {'cue_id': 'a', 'text': ' 前 ', 'speaker_id': ' S1 ', 'start_ms': 0, 'end_ms': 1000}]
    subs = make_subtitles(af.parse_cues(json.dumps(raw)), 'zh', {'ext_context': af.parse_context('[{"text":" 语境 "}]')})
    items, by_id = sa_bridge.translation_items(subs)
    assert items[0] == raw[0]
    assert items[1] == {'id': 'a', 'text': ' 前 ', 'speaker': ' S1 ', 'start_ms': 0, 'end_ms': 1000}
    assert items[2]['text'] == ' 语境 ' and items[2]['context'] is True
    assert list(by_id) == ['a']


def test_reference_and_legacy_glossary_are_not_cleaned():
    ref = {'relations': ['invalid', {'speaker_id': ' S1 '}], 'scene': ' 场景 '}
    assert sa_bridge.reference_payload(json.dumps(ref)) == ref
    terms = sa_bridge.glossary_terms('{"entries":[{"zh":" 张三 ","en":" ","aliases":[""," 三 "],"type":" person "}]}', ['en'])
    assert terms == [{'source': ' 张三 ', 'targets': {'en': ' '}, 'aliases': ['', ' 三 '], 'type': ' person '}]


def test_original_task_persists_events_stats_and_reuses_job_id(cloud, monkeypatch):
    calls = []
    def model(prompt, request):
        calls.append(prompt)
        return {'response': '<target><sn id="1">Hello.</sn></target>', 'prompt_eval_count': 11, 'eval_count': 3}, .01
    monkeypatch.setattr(cloud.cloud, 'post_mt', model)
    job_id = 'a' * 32
    status = sa_runtime.run_translation(cloud, 'zh', ['en'], [{'id': 'a', 'text': ' 你好。 '}], job_id=job_id)
    assert status['status'] == 'completed' and status['job_id'] == job_id
    assert status['stats']['requests'] == 1 and status['stats']['prompt_tokens'] == 11
    assert status == cloud.cloud.read_json(cloud.cloud.translation_status_path(job_id))
    events = cloud.cloud.translation_dir(job_id) / 'events.jsonl'
    assert json.loads(events.read_text().splitlines()[0])['prompt_eval_count'] == 11
    again = sa_runtime.run_translation(cloud, 'zh', ['en'], [{'id': 'a', 'text': '变了。'}], job_id=job_id)
    assert again == status and len(calls) == 1


@pytest.mark.parametrize('targets,items', [([], [{'id': 'a', 'text': '你好'}]), (['en'], [])])
def test_empty_translation_reaches_original_validation(cloud, targets, items):
    req = cloud.cloud.TranslationJobRequest(source_language='zh', target_languages=targets, items=items)
    expected = cloud.cloud.translation_request_error(req)
    with pytest.raises(cloud.cloud.HTTPException) as got:
        sa_runtime.run_translation(cloud, 'zh', targets, items)
    assert got.value.status_code == 400 and got.value.detail == expected


def test_no_local_overlimit_flag():
    src = {'items': [{'text': '原文'}]}
    by_lang = {'en': {'items': [{'cue_id': 'a', 'text': 'Hello', 'actual_chars': 5, 'max_chars': {'en': 1}, 'risk_flags': []}]}}
    row = af.translate_result(src, by_lang, {}, 0)['results']['en'][0]
    assert row['risk_flags'] == [] and 'over_limit' not in row


def test_original_limits_and_typed_validation_are_still_enforced(cloud):
    from pydantic import ValidationError
    m = cloud.cloud
    for raw in ([{'id': 'same', 'text': '甲'}, {'id': 'same', 'text': '乙'}],
                [{'id': str(n), 'text': '字'} for n in range(6001)]):
        req = m.TranslationJobRequest(source_language='zh', target_languages=['en'], items=raw)
        with pytest.raises(m.HTTPException) as exc:
            sa_runtime.run_translation(cloud, 'zh', ['en'], raw)
        assert exc.value.detail == m.translation_request_error(req)
    raw = [{'cue_id': 'a', 'text': '字', 'max_chars': {'en': 1.5}}]
    items, _ = sa_bridge.translation_items(make_subtitles(af.parse_cues(json.dumps(raw)), 'zh'))
    with pytest.raises(ValidationError):
        sa_runtime.run_translation(cloud, 'zh', ['en'], items)


def test_original_failure_message_and_503_are_not_rewritten(cloud, monkeypatch):
    m = cloud.cloud
    monkeypatch.setattr(m, 'REWRITE_BASE_URL', '')
    with pytest.raises(m.HTTPException) as got:
        sa_runtime.run_translation(cloud, 'zh', ['en'], [{'id':'a', 'text':'字', 'start_ms':0,'end_ms':1000}], fit_duration=True)
    assert got.value.status_code == 503
    monkeypatch.setattr(m, 'translate_items', lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('原版异常')))
    job_id = 'b' * 32
    with pytest.raises(RuntimeError) as got:
        sa_runtime.run_translation(cloud, 'zh', ['en'], [{'id':'a', 'text':'字'}], job_id=job_id)
    status = m.read_json(m.translation_status_path(job_id))
    assert str(got.value) == status['error'] == 'ValueError: 原版异常'


def test_idempotent_node_mapping_keeps_original_timestamps(cloud, monkeypatch):
    monkeypatch.setattr(cloud.cloud, 'post_mt', lambda *a: ({'response':'<target><sn id="1">Hello.</sn></target>'}, .01))
    job_id = 'c' * 32
    old = make_subtitles(af.parse_cues('[{"cue_id":"a","start_ms":1000,"end_ms":2000,"text":"你好。"}]'), 'zh')
    items, mapped = sa_bridge.translation_items(old)
    status = sa_runtime.run_translation(cloud, 'zh', ['en'], items, job_id=job_id, adapter_items=mapped)
    changed = make_subtitles(af.parse_cues('[{"cue_id":"b","start_ms":9000,"end_ms":10000,"text":"不同。"}]'), 'zh')
    items, mapped = sa_bridge.translation_items(changed)
    again = sa_runtime.run_translation(cloud, 'zh', ['en'], items, job_id=job_id, adapter_items=mapped)
    output = sa_bridge.translations_from_job(again, sa_runtime.translation_item_map(cloud, again))
    assert again == status
    assert [(i['cue_id'], i['start'], i['end']) for i in output['en']['items']] == [('a', 1., 2.)]
