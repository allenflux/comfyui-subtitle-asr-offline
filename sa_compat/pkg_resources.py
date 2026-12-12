"""pkg_resources 的最小替身，只放进画面字幕 OCR 子进程的 PYTHONPATH（见 sa_runtime._ocr_python）。

镜像自带 setuptools 65 的 pkg_resources 在 Python 3.12 下一导入就报 AttributeError（pkgutil.ImpImporter 已移除），
OCR 用到的 zhconv 只接 ImportError 退路，于是整个 OCR 子进程失败；zhconv 只用 resource_stream 读自带词典。
"""
import importlib
import os


def resource_stream(package_or_requirement: str, resource_name: str):
    """与 pkg_resources 相同：资源相对模块（或包）所在目录。"""
    module = importlib.import_module(package_or_requirement)
    return open(os.path.join(os.path.dirname(module.__file__), resource_name), "rb")
