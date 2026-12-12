import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import sa_runtime  # noqa: E402


def _shim():
    # 用别的模块名加载，避免在测试进程里盖掉真正的 pkg_resources
    spec = importlib.util.spec_from_file_location("sa_compat_pkg_resources", os.path.join(ROOT, "sa_compat", "pkg_resources.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resource_stream_relative_to_module_dir(tmp_path):
    pkg = tmp_path / "fakezh"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "conv.py").write_text("")
    (pkg / "dict.json").write_bytes(b'{"a": 1}')
    sys.path.insert(0, str(tmp_path))
    try:
        shim = _shim()
        with shim.resource_stream("fakezh.conv", "dict.json") as f:  # zhconv 的用法：resource_stream(__name__, ...)
            assert f.read() == b'{"a": 1}'
        with shim.resource_stream("fakezh", "dict.json") as f:
            assert f.read() == b'{"a": 1}'
    finally:
        sys.path.remove(str(tmp_path))


def test_ocr_python_wrapper_puts_shim_first_only_for_subprocess(tmp_path):
    script = sa_runtime._ocr_python(str(tmp_path))
    out = subprocess.run([script, "-c", "import pkg_resources; print(pkg_resources.__file__)"],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == os.path.join(ROOT, "sa_compat", "pkg_resources.py")
    assert "sa_compat" not in os.environ.get("PYTHONPATH", "")  # 主进程环境不受影响


def test_path_soundfile_reads_same_as_memory(tmp_path):
    import io
    import wave

    import pytest
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.arange(1600) % 200 * 100).astype(np.int16).tobytes())
    shim = sa_runtime._PathSoundfile()
    got, rate = shim.read(io.BytesIO(buf.getvalue()), dtype="float32", always_2d=True)
    want, _ = sf.read(io.BytesIO(buf.getvalue()), dtype="float32", always_2d=True)
    assert rate == 16000 and (got == want).all()
    assert shim.SoundFile is sf.SoundFile  # 其余属性透传


def test_font_config_adds_model_fonts_dir_and_keeps_system_config(tmp_path):
    conf = sa_runtime.font_config(str(tmp_path / "work"), "/models/fonts/NotoCJK & co")
    text = open(conf, encoding="utf-8").read()
    assert '<include ignore_missing="yes">/etc/fonts/fonts.conf</include>' in text
    assert "<dir>/models/fonts/NotoCJK &amp; co</dir>" in text  # XML 转义
    assert f"<cachedir>{tmp_path / 'work' / 'fontcache'}</cachedir>" in text
    # 缓存目录排在系统配置之前，缓存才写在 ComfyUI 临时目录、不写进 /var/cache/fontconfig
    assert text.index("<cachedir>") < text.index("<include")
    import xml.dom.minidom
    xml.dom.minidom.parse(conf)  # 合法 XML


def test_runtime_leaves_configuration_to_original_environment(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.delenv("MODEL_STATS_URL", raising=False)
    monkeypatch.delenv("MODEL_STATS_TOKEN", raising=False)
    stats = sa_runtime._load_module("sa_test_stats_env", "model_stats.py")
    assert stats.reporter() is None
    # No adapter-specific automatic env-file loading remains.
    assert not hasattr(sa_runtime, "_configure_model_stats")
    assert not hasattr(sa_runtime, "_configure_rewrite")
