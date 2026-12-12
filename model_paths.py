"""模型目录：models/ASR、models/VAD、models/LLM（大小写固定）；字幕压制用的字体放 models/fonts。

通过 folder_paths 注册，extra_model_paths.yaml 里配置同名 key（ASR / VAD / LLM）的外挂目录也会被识别。
模型来自星鉴 Harbor 模型包，不随节点分发、不联网下载，使用前按 README 手动放置。
"""
import os

import folder_paths

FOLDERS = ("ASR", "VAD", "LLM", "fonts")

for _name in FOLDERS:
    _default = os.path.join(folder_paths.models_dir, _name)
    if _name in folder_paths.folder_names_and_paths:
        paths, exts = folder_paths.folder_names_and_paths[_name]
        if _default not in paths:
            folder_paths.folder_names_and_paths[_name] = ([*paths, _default], exts)
    else:
        folder_paths.folder_names_and_paths[_name] = ([_default], set())

_HARBOR = os.environ.get("SUBTITLE_MODEL_PACKAGE", "local:panshi-subtitle-models:2.0")
_HARBOR_SPEAKER = os.environ.get("SUBTITLE_SPEAKER_PACKAGE", "local:panshi-subtitle-models:2.0-speaker-1.0")

# 期望的模型（README 里有取法）：权重来自星鉴模型包（Harbor 上只有文件的镜像），不从 HuggingFace 下载
EXPECTED = {
    "sa_asr": ("ASR", "PanShi-ASR-2.0", _HARBOR),
    "sa_vad": ("VAD", "PanShi-VAD-1.0", _HARBOR),
    "sa_aligner": ("ASR", "PanShi-Align-1.0", _HARBOR),
    "sa_mt": ("LLM", "PanShi-MT-1.0", _HARBOR),
    "sa_speaker": ("ASR", "PanShi-Speaker-1.0", _HARBOR_SPEAKER),
    # 字幕压制的中日文字体（原版 Dockerfile 装 fonts-noto-cjk；这里不进镜像，放模型目录）
    "sa_fonts": ("fonts", "NotoCJK", "apt:fonts-noto-cjk"),
}
MODEL_INPUTS = {
    "sa_asr": "asr_model",
    "sa_vad": "vad_model",
    "sa_aligner": "aligner_model",
    "sa_mt": "mt_model",
    "sa_speaker": "speaker_model",
}


def list_model_dirs(folder: str, include="", exclude: str = "") -> list:
    """列出 models/<folder>/ 下的子目录名（含 extra_model_paths 的外挂目录）。include 可为字符串或元组（任一命中即可）。"""
    incs = tuple(x.lower() for x in ((include,) if isinstance(include, str) else include) if x)
    names = set()
    for base in folder_paths.get_folder_paths(folder):
        if not os.path.isdir(base):
            continue
        for d in os.listdir(base):
            if d.startswith(".") or not os.path.isdir(os.path.join(base, d)):
                continue
            low = d.lower()
            if (incs and not any(x in low for x in incs)) or (exclude and exclude.lower() in low):
                continue
            names.add(d)
    return sorted(names)


def options(kind: str, include="", exclude: str = "") -> list:
    """下拉框选项；目录为空时放入期望名称，运行时会给出放置提示。"""
    folder, default_name, _ = EXPECTED[kind]
    found = list_model_dirs(folder, include, exclude)
    if default_name in found:
        found.remove(default_name)
    return [default_name, *found]


def resolve(kind: str, name: str) -> str:
    """模型名 → 绝对路径；找不到时报出缺哪个模型、该放哪、怎么下载。"""
    folder, _, repo = EXPECTED[kind]
    for base in folder_paths.get_folder_paths(folder):
        p = os.path.join(base, name)
        if os.path.isdir(p):
            return p
    target = os.path.join(folder_paths.get_folder_paths(folder)[0], name)
    if repo.startswith("apt:"):
        raise FileNotFoundError(
            f"未找到字体 {folder}/{name}。字幕压制要用中日文字体：请把 {repo[len('apt:'):]} 里的 NotoSansCJK-Regular.ttc、"
            f"NotoSerifCJK-Regular.ttc 放到 {target}（步骤见 README）"
        )
    model_package = repo.removeprefix("harbor:").removeprefix("local:")
    model_env = "SUBTITLE_SPEAKER_PACKAGE" if kind == "sa_speaker" else "SUBTITLE_MODEL_PACKAGE"
    raise FileNotFoundError(
        f"字幕 ASR 找不到节点参数 `{MODEL_INPUTS[kind]}` 选择的本地模型 {folder}/{name}。"
        f"请从 {model_env} 对应的模型包 {model_package} 取出 {name} 目录，放到 `{target}`，"
        f"或在 extra_model_paths.yaml 配置 `{folder}` 模型目录，然后刷新下拉选项。"
    )
