"""星鉴 sa-subtitle 原版流程在 ComfyUI 进程内运行。

sa_vendor/ 是对方的原文件（不改）。原服务是 5 个进程 + Ollama，用 HTTP 互相调用；这里把它们的 FastAPI 应用加载进
ComfyUI 进程，原文件发往这几个内部地址的请求由 FastAPI TestClient 在进程内处理，发往外部的请求（下载音视频）照常走网络。
Ollama 换成进程内 llama.cpp 跑同一个 GGUF：提示词模板、停止词取自原版 mt.Modelfile，采样参数取自原版请求。
环境变量取值同原版 Dockerfile / .env，只把各服务地址换成进程内地址、目录换到 ComfyUI 临时目录。
"""
import gc
import importlib.util
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

try:
    from . import sa_bridge
except ImportError:  # 单测时作为顶层模块导入
    import sa_bridge

logger = logging.getLogger("sa_subtitle")

HOSTS = {
    "stt": "http://sa-stt.internal",
    "asr": "http://sa-asr.internal",
    "vad": "http://sa-vad.internal",
    "aligner": "http://sa-aligner.internal",
    "mt": "http://sa-mt.internal",
}
LLAMA_HINT = (
    "字幕翻译需要 llama-cpp-python 加载节点参数 mt_model 选中的 GGUF。"
    "请提前准备匹配宿主机与 CUDA 版本的 wheel，再在 ComfyUI 的 Python 环境中离线安装，"
    "例如 python -m pip install --no-index --no-deps /offline/wheels/llama_cpp_python-*.whl。"
)
_LOCK = threading.RLock()
_LLM_LOCK = threading.Lock()
_STATE: Dict = {}
# 原版 vad_server 加载模型时才读的环境变量（其余只在导入原文件时读）；VAD_DEVICE 由原版 vad_server 启动时按 --device 设
_CALL_ENV = ("VAD_DEVICE", "VAD_MODEL_DIR")


def _env(work_root: str, device: str) -> Dict[str, str]:
    env = {
        # 原版 Dockerfile / entrypoint.sh 的取值
        "ASR_DEVICE": device, "VAD_DEVICE": device,
        "STT_MAX_WORKERS": "1", "STT_ASR_WORKERS": "1", "STT_DEFAULT_BATCH_SIZE": "8",
        "STT_DEFAULT_BATCH_SIZE_S": "300", "STT_DEFAULT_MAX_CHUNK_MS": "90000",
        "STT_AUTO_SKIP_FULL_AUDIO_LANGUAGES": "ja,japanese,日本語,日文",
        "TRANSLATION_MODEL": "panshi-mt-1.0", "SUBTITLE_MAX_WORKERS": "1",
        "BUILD_COMMIT": sa_bridge.UPSTREAM_COMMIT,
        "FORCED_ALIGNER_ENABLED": "1", "FORCED_ALIGNER_DEVICE": device,
        # 目录：ComfyUI 临时目录
        "STT_JOB_DIR": f"{work_root}/stt-jobs", "STT_UPLOAD_DIR": f"{work_root}/stt-jobs/_uploads",
        "SUBTITLE_JOB_ROOT": f"{work_root}/subtitle-jobs",
        # 各服务地址 → 进程内；不接整段识别后端（原版一体版也不接）
        "STT_BASE_URL": HOSTS["stt"], "MT_BASE_URL": HOSTS["mt"],
        "ASR_BACKEND_URL": f"{HOSTS['asr']}/v1/stt/transcribe",
        "ASR_BACKEND_BATCH_URL": f"{HOSTS['asr']}/v1/stt/transcribe-batch",
        "ASR_VAD_URL": f"{HOSTS['vad']}/v1/stt/vad", "ASR_FULL_AUDIO_URL": "",
        "FORCED_ALIGNER_URL": f"{HOSTS['aligner']}/v1/align",
        # 画面字幕 OCR、区分说话人原版各用独立 venv 的 python 起子进程；这里用 ComfyUI 自己的 python
        # （OCR 经启动脚本垫 pkg_resources；区分说话人要的 onnxruntime / kaldi-native-fbank / scipy 镜像里都有）
        "SUBTITLE_OCR_PYTHON": _ocr_python(work_root),
        "SUBTITLE_SPEAKER_PYTHON": sys.executable,
    }

    # 业务配置沿用上游部署默认值；部署显式设置时尊重环境变量。
    for key in ("STT_MAX_WORKERS", "STT_ASR_WORKERS", "STT_DEFAULT_BATCH_SIZE", "STT_DEFAULT_BATCH_SIZE_S",
                "STT_DEFAULT_MAX_CHUNK_MS", "STT_AUTO_SKIP_FULL_AUDIO_LANGUAGES", "TRANSLATION_MODEL",
                "SUBTITLE_MAX_WORKERS", "FORCED_ALIGNER_ENABLED"):
        env[key] = os.environ.get(key, env[key])
    return env


def _ocr_python(work_root: str) -> str:
    """OCR 子进程的启动脚本：ComfyUI 的 python + 只对这个子进程生效的 pkg_resources 替身（见 sa_compat/）。"""
    compat = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sa_compat")
    path = os.path.join(work_root, "ocr_python")
    os.makedirs(work_root, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'#!/bin/sh\nPYTHONPATH="{compat}${{PYTHONPATH:+:$PYTHONPATH}}" exec "{sys.executable}" "$@"\n')
    os.chmod(path, 0o755)
    return path


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, sa_bridge.VENDOR_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _requests_proxy(apps: Dict[str, object]):
    """原文件里的 requests：内部地址交给进程内 FastAPI 应用，其余照常走网络。"""
    import requests
    from requests.structures import CaseInsensitiveDict
    from starlette.testclient import TestClient

    class AsgiAdapter(requests.adapters.BaseAdapter):
        def __init__(self, app):
            super().__init__()
            self.client = TestClient(app, raise_server_exceptions=False)

        def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
            body = request.body or b""
            if isinstance(body, str):
                body = body.encode("utf-8")
            headers = {k: v for k, v in request.headers.items() if k.lower() not in ("content-length", "host")}
            r = self.client.request(request.method, request.path_url, content=body, headers=headers)
            resp = requests.Response()
            resp.status_code = r.status_code
            resp.reason = r.reason_phrase
            resp.headers = CaseInsensitiveDict(r.headers)
            resp._content = r.content
            resp.raw = io.BytesIO(r.content)
            resp.url = request.url
            resp.request = request
            resp.encoding = requests.utils.get_encoding_from_headers(resp.headers)
            return resp

        def close(self):
            pass

    adapters = {prefix: AsgiAdapter(app) for prefix, app in apps.items()}

    class Proxy:
        def __getattr__(self, name):
            return getattr(requests, name)

        def Session(self):  # noqa: N802 —— 与 requests.Session 同名
            session = requests.Session()
            for prefix, adapter in adapters.items():
                session.mount(prefix, adapter)
            return session

        def request(self, method, url, **kwargs):
            with self.Session() as session:
                return session.request(method, url, **kwargs)

        def get(self, url, **kwargs):
            return self.request("GET", url, **kwargs)

        def post(self, url, **kwargs):
            return self.request("POST", url, **kwargs)

    return Proxy()


class _PathSoundfile:
    """soundfile 的替身，只给对齐服务用：从内存读改为写临时文件后按路径读（读出的数据相同）。

    ComfyUI 0.32 内置的 comfy_extras/nodes_glsl.py 启动时加载 comfy_angle 的 libGLESv2.so，它全局导出了一份自带的
    libffi（ffi_prep_closure_loc 等），cffi 链到它后建不了回调（报 ffi_prep_closure(): bad user_data）；
    soundfile 从内存读要用回调，按路径读不用。
    """

    def __init__(self):
        import soundfile
        self._sf = soundfile

    def __getattr__(self, name):
        return getattr(self._sf, name)

    def read(self, file, *args, **kwargs):
        if not hasattr(file, "read"):
            return self._sf.read(file, *args, **kwargs)
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(file.read())
            tmp.flush()
            return self._sf.read(tmp.name, *args, **kwargs)


# --------------------------------------------------------------------------- #
# Ollama /api/generate → 进程内 llama.cpp
# --------------------------------------------------------------------------- #
def _ensure_llm(load_kw: Dict):
    key = (_STATE.get("gguf"), tuple(sorted(load_kw.items())))
    if _STATE.get("llm") is not None and _STATE.get("llm_key") == key:
        return _STATE["llm"]
    _close_llm()
    if not _STATE.get("gguf"):
        raise RuntimeError(
            "字幕翻译缺少节点参数 mt_model 的 GGUF。"
            "请把完整模型目录放进 ComfyUI/models/LLM，例如 models/LLM/PanShi-MT-1.0/，"
            "然后在节点中选择该目录。"
        )
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError(f"{LLAMA_HINT}\n原始错误: {exc}") from exc
    _STATE["llm"] = Llama(model_path=_STATE["gguf"], verbose=False, **load_kw)
    _STATE["llm_key"] = key
    return _STATE["llm"]


def _close_llm():
    llm = _STATE.pop("llm", None)
    _STATE.pop("llm_key", None)
    if llm is not None:
        llm.close()


def _llm_generate(payload: Dict) -> Dict:
    load_kw, sample_kw = sa_bridge.llama_options(payload.get("options") or {})
    template, stops = _STATE["modelfile"]
    prompt = sa_bridge.render_generate_prompt(template, payload.get("prompt") or "", payload.get("system") or "")
    with _LLM_LOCK:
        llm = _ensure_llm(load_kw)
        started = time.perf_counter_ns()
        # 与 Ollama llama 引擎相同：add_special=true（按模型配置加 BOS）、parse_special=true（模板里的特殊记号按记号解析）
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
        out = llm.create_completion(tokens, stop=stops, **sample_kw)
        total_ns = time.perf_counter_ns() - started
    choice = out["choices"][0]
    usage = out.get("usage") or {}
    return sa_bridge.ollama_response(payload.get("model") or "", choice.get("text") or "",
                                     choice.get("finish_reason") or "stop", int(usage.get("prompt_tokens", len(tokens))),
                                     int(usage.get("completion_tokens", 0)), total_ns, 0)


def _mt_app():
    from fastapi import Body, FastAPI, HTTPException

    app = FastAPI(title="Ollama-compatible generate (llama.cpp in ComfyUI)")

    @app.post("/api/generate")
    def generate(payload: dict = Body(...)):
        try:
            return _llm_generate(payload)
        except Exception as exc:
            logger.exception("llama.cpp generate failed")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/tags")
    def tags():
        return {"models": [{"name": os.environ.get("TRANSLATION_MODEL", "")}]}

    return app


# --------------------------------------------------------------------------- #
# 加载 / 卸载
# --------------------------------------------------------------------------- #
@contextmanager
def _temp_env(values: Dict[str, str]):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def prepare(work_root: str, device: str, asr: str = "", vad: str = "", aligner: str = "", gguf: str = "",
            speaker: str = ""):
    """加载原版模块（只加载代码，模型首次用到时由原版代码自己加载）；模型路径变了先卸载旧模型。"""
    with _LOCK:
        env = _env(work_root, device)
        if asr:
            env["ASR_MODEL_DIR"] = asr
        if vad:
            env["VAD_MODEL_DIR"] = vad
        if aligner:
            env["ALIGN_MODEL_DIR"] = aligner
        # 原版 vad_server 加载模型时才读这几项，需常驻；其余只在导入原文件时读，导入完即还原，不改 ComfyUI 进程环境
        os.environ.update({k: env[k] for k in _CALL_ENV if k in env})
        mods = _STATE.get("mods")
        if mods is None:
            with _temp_env(env):
                mods = _load_all()
        _sync_paths(mods, device, asr, vad, aligner, gguf, speaker)
        return mods


def _load_all():
    """导入原文件并把内部请求接到进程内（调用方负责先设好环境变量）。"""
    stats = _load_module("model_stats", "model_stats.py")  # 下面几个原文件按此名 import
    sidecar = _load_module("opus_sidecar_stt_to_srt", "opus_sidecar_stt_to_srt.py")  # 作业服务按此名导入
    asr = _load_module("sa_asr_server", "asr_server.py")
    vad = _load_module("sa_vad_server", "vad_server.py")
    aligner = _load_module("sa_aligner_server", "aligner_server.py")
    stt = _load_module("sa_stt_job_server", "stt_job_server.py")
    cloud = _load_module("sa_cloud_subtitle_service", "cloud_subtitle_service.py")
    proxy = _requests_proxy({HOSTS["stt"]: stt.app, HOSTS["asr"]: asr.app, HOSTS["vad"]: vad.app,
                             HOSTS["aligner"]: aligner.app, HOSTS["mt"]: _mt_app()})
    for module in (sidecar, stt, cloud):
        module.requests = proxy
    aligner.sf = _PathSoundfile()
    mods = SimpleNamespace(stats=stats, sidecar=sidecar, asr=asr, vad=vad, aligner=aligner, stt=stt, cloud=cloud)
    _STATE["mods"] = mods
    _STATE["modelfile"] = sa_bridge.load_modelfile()
    return mods


def _sync_paths(mods, device: str, asr: str, vad: str, aligner: str, gguf: str, speaker: str = ""):
    """节点里换了模型：原文件导入时读入的常量同步过去，路径变了先卸载旧模型。"""
    if asr and asr != mods.asr.MODEL:
        mods.asr._model = None
    if asr:
        mods.asr.MODEL, mods.asr.DEVICE = asr, device
    if vad and vad != _STATE.get("vad"):
        mods.vad.vad_models.clear()
        _STATE["vad"] = vad
    if aligner and aligner != mods.aligner.MODEL:
        mods.aligner._model = None
    if aligner:
        mods.aligner.MODEL, mods.aligner.DEVICE = aligner, device
    if speaker:  # 声纹模型按任务在子进程里加载，只传路径（原版文件名 model.onnx / overlap.onnx）
        mods.cloud.SPEAKER_MODEL = os.path.join(speaker, "model.onnx")
        mods.cloud.SPEAKER_OVERLAP_MODEL = os.path.join(speaker, "overlap.onnx")
    if gguf and gguf != _STATE.get("gguf"):
        _close_llm()
        _STATE["gguf"] = gguf


def unload_all():
    with _LOCK:
        mods = _STATE.get("mods")
        if mods is not None:
            mods.asr._model = None
            mods.vad.vad_models.clear()
            mods.aligner._model = None
        with _LLM_LOCK:
            _close_llm()
    gc.collect()
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# 字幕任务 / 翻译任务 / 字幕压制
# --------------------------------------------------------------------------- #
def _wait_job(cloud, path, on_block=None):
    """节点同步等待原版异步任务；不改任务调度、回调、状态或统计。"""
    last_progress = None
    interrupted = None
    while True:
        status = cloud.read_json(path)
        progress = status.get("progress")
        if on_block and isinstance(progress, dict) and progress.get("blocks_total"):
            current = (progress["blocks_done"], progress["blocks_total"])
            if current != last_progress and interrupted is None:
                try:
                    on_block(*current)
                except BaseException as exc:
                    # 等原版工作线程退出再释放模型，避免中断后线程仍使用已卸载的模型。
                    interrupted = exc
                last_progress = current
        if status.get("status") in cloud.TERMINAL_STATUSES:
            if interrupted is not None:
                raise interrupted
            if status["status"] == "failed":
                raise RuntimeError(status.get("error"))
            if on_block:
                on_block(1, 1)
            return status
        time.sleep(0.05)


def _submit(cloud, model, endpoint, status_path, fields, on_block=None, adapter_items=None):
    # 保留 Pydantic 和 HTTPException 的原始错误及 HTTP 状态码。
    request = model(**fields)
    existed = request.job_id is not None and status_path(request.job_id).exists()
    response = endpoint(request)
    job_id = json.loads(response.body)["job_id"]
    if adapter_items is not None and not existed:
        # 仅存 ComfyUI 字段映射。复用原版 job_id 时不能把旧译文配到本次输入的时间轴上。
        mapped = {key: dict(value) for key, value in adapter_items.items()}
        for item in request.items:
            if item.id in mapped:
                for key in ("start", "end"):
                    value = getattr(item, key + "_ms")
                    if value is not None:
                        mapped[item.id][key] = value / 1000
        cloud.write_json_atomic(status_path(job_id).parent / "comfy-items.json", mapped)
    return _wait_job(cloud, status_path(job_id), on_block)


def run_subtitle_job(mods, fields: Dict) -> Tuple[Dict, Dict]:
    cloud = mods.cloud
    status = _submit(cloud, cloud.SubtitleJobRequest, cloud.create_subtitle_job, cloud.status_path, fields)
    job_id = status["job_id"]
    report = cloud.read_json(cloud.report_path(job_id))
    return cloud.read_json(cloud.cues_path(job_id)), report


def run_translation(mods, source_language: str, targets: List[str], items: List[Dict],
                    glossary: Optional[List[Dict]] = None, reference: Optional[Dict] = None,
                    on_block: Optional[Callable[[int, int], None]] = None, fit_duration: bool = False,
                    speech_rates: Optional[Dict] = None, job_id: Optional[str] = None, adapter_items: Optional[Dict] = None) -> Dict:
    """调用原版完整翻译任务，保留任务目录、事件、幂等性与原版统计。"""
    cloud = mods.cloud
    fields = dict(source_language=source_language, target_languages=targets, items=items,
                  fit_duration=fit_duration, job_id=job_id)
    for key, value in (("glossary", glossary), ("reference", reference), ("speech_rates", speech_rates)):
        if value is not None:
            fields[key] = value
    return _submit(cloud, cloud.TranslationJobRequest, cloud.create_translation_job,
                   cloud.translation_status_path, fields, on_block, adapter_items)


def translation_item_map(mods, status):
    path = mods.cloud.translation_dir(status["job_id"]) / "comfy-items.json"
    return mods.cloud.read_json(path) if path.exists() else {}


def font_config(work_root: str, fonts_dir: str) -> str:
    """字幕压制用的 fontconfig 配置：系统配置照常加载，再加上模型目录里的字体（原版是往镜像里装 fonts-noto-cjk）。
    字体缓存目录排在最前：fontconfig 往第一个可写的缓存目录写，排在系统配置后面就会写进 /var/cache/fontconfig。"""
    os.makedirs(work_root, exist_ok=True)
    path = os.path.join(work_root, "fonts.conf")
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">\n<fontconfig>\n'
                f"  <cachedir>{escape(os.path.join(work_root, 'fontcache'))}</cachedir>\n"
                '  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>\n'
                f"  <dir>{escape(fonts_dir)}</dir>\n</fontconfig>\n")
    return path


@contextmanager
def _vad_audio_job(cloud, audio):
    """把一条 ComfyUI AUDIO 暂存为本地任务音频，复用原版 job_id 路径的转码和 VAD。"""
    import numpy as np
    import soundfile as sf

    waveform = audio["waveform"]
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().float().cpu().numpy()
    data = np.asarray(waveform, dtype=np.float32)
    rate = int(audio["sample_rate"])
    if data.ndim != 3 or data.shape[0] != 1 or min(data.shape[1:]) < 1 or rate < 1:
        raise ValueError("语音检测需要单条 AUDIO，形状为 [1, channels, samples]，采样率必须为正")

    job_id = uuid.uuid4().hex
    root = cloud.job_dir(job_id)
    root.mkdir(mode=0o700)  # 不复用、不删除既有任务
    try:
        download = root / "download"
        download.mkdir()
        if rate == 16000 and data.shape[1] == 1:
            sf.write(download / "audio.wav", data[0, 0], rate, subtype="PCM_16")
        else:
            # 原版 resolve_job_vad_wav 将 input.wav 转为 16 kHz 单声道 PCM。
            sf.write(download / "input.wav", data[0].T, rate, subtype="FLOAT")
        yield job_id
    finally:
        shutil.rmtree(root)


def run_vad(mods, *, audio, max_segment_ms=15000, request_id="") -> Dict:
    """使用工作流传入的 AUDIO。临时任务标识只传给上游函数。"""
    cloud = mods.cloud
    with _vad_audio_job(cloud, audio) as local_id:
        request = cloud.VadRequest(job_id=local_id, max_segment_ms=max_segment_ms, request_id=request_id or None)
        body = json.loads(cloud.detect_speech(request).body)
    body.pop("job_id", None)  # 临时任务仅用于本次推理，不对调用方暴露
    return body


def run_render(mods, fields: Dict, output_path: str, fontconfig_file: str) -> Dict:
    """原版压制任务，成片复制到 ComfyUI output；原版任务与素材保留。"""
    cloud = mods.cloud
    with _temp_env({"FONTCONFIG_FILE": fontconfig_file}):
        status = _submit(cloud, cloud.RenderJobRequest, cloud.create_render_job, cloud.render_status_path, fields)
    shutil.copy2(cloud.render_video_path(status["job_id"]), output_path)
    return status
