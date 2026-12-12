"""
@title: Subtitle ASR
@nickname: 字幕识别
@description: 星鉴 sa-subtitle 字幕服务原样封装：短剧音视频 → 带时间轴中文字幕（可区分说话人）、字幕翻译、字幕压制。
"""

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

try:
    from .nodes_api import NODE_CLASS_MAPPINGS as _API_CLS, NODE_DISPLAY_NAME_MAPPINGS as _API_NAMES
    from .nodes_sa import NODE_CLASS_MAPPINGS as _SA_CLS, NODE_DISPLAY_NAME_MAPPINGS as _SA_NAMES

    NODE_CLASS_MAPPINGS.update(_API_CLS)
    NODE_CLASS_MAPPINGS.update(_SA_CLS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_API_NAMES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_SA_NAMES)
    print("### SubtitleASR: Loaded")
except ImportError as exc:
    print(f"### SubtitleASR: Import failed with error: {exc}")
    print("### SubtitleASR: 依赖安装见 README（需 --no-deps）")


__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
