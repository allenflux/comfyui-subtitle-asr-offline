# 星鉴 sa-subtitle 原版源码（只读，不要改）

本目录是 `https://github.com/allenflux/comfyui-subtitle-asr-offline` main 分支提交 `143ffea7209a4b9cfd1b7d4a950d766236fc9a1f`
（2026-12-10）的原文件，一字未改。相对上一固定点 `0f98acc`，本次覆盖 `cloud_subtitle_service.py`、
`speaker_diarize.py`、`opus_sidecar_stt_to_srt.py`、`vad_server.py`。翻译修正错位、代称、数字和改短；
区分说话人默认按条聚类，并可带 `speakers_review`；热词纠正同一声母韵母、只差一个字的写法；
VAD 在分段都有置信度时多返回 `scores`。`Dockerfile`、`entrypoint.sh` 与另外 6 个原文件未变。
节点包通过 `sa_runtime.py` 在 ComfyUI 进程内加载它们：
各进程之间的 HTTP 调用改为进程内直连，Ollama 换成进程内 llama.cpp 跑同一个 GGUF，业务逻辑和参数全部走原文件。

模型权重不在源码里：原版单独交付模型包 `PanShi-Subtitle-Models-2.0`（Harbor：`registry.example.com/models:latest`，
区分说话人另有 `:2.0-speaker-1.0`），用法见 README 第 7 节。画面字幕判语种另用 rapidocr 的韩文、泰文识别模型（约 21MB，原版构建镜像时
从 ModelScope 下进 rapidocr 的 `models/`，见 README 第 1、6 节）。

本表按 `git show 143ffea7209a4b9cfd1b7d4a950d766236fc9a1f:<文件>` 实算，本目录的原版文件与该 commit 逐字节相同。

更新方式：从对方仓库拷新版本覆盖，同步更新下表和 `tests/test_sa_bridge.py` 里的校验值；再看对方 Dockerfile / entrypoint.sh
的环境变量和文件名有没有变（`sa_runtime.py` 的 `_env` 按它们设）。

| 文件 | sha256（从固定 commit 的 Git 文件内容计算） |
|---|---|
| aligner_server.py | e03e16e76a4d2c60f2bc531fb5e93f5173f41c76d9380e6d0a1dfcf903845aa0 |
| asr_server.py | 6f0920300a0fca280437f161da708c648e7543618117e178589a933f8c803ca7 |
| vad_server.py | 6ee392493b3cdfb0249637bea1221148211f20c62aa8494a918eb1721bb4f972 |
| cloud_subtitle_service.py | a68dee148e4b0d224777fed24c906c20c43bfd81445b6ae762a1d6e3a2c510f8 |
| stt_job_server.py | 44d067cf3bea3571ac20243e1ee9f776684525068ef9e5db7f282d3a6fb61d23 |
| ocr_subtitles.py | 764ac6e893ed533bbfad126793160bfbff29e0ab318543dd154018d2f0c2fd2e |
| opus_sidecar_stt_to_srt.py | 2b94f8ea273fcec53c5db2d5901c09924f089957e386a125b70f803ab93a121e |
| speaker_diarize.py | afeab8dce8d25701cac843278dd6c013d34c4673dfd05857ee60c60a7f003584 |
| model_stats.py | c3a46f3fa890ff31fbd7c45870ef64489714a0f148a45a9e9a039f2ce71192f9 |
| mt.Modelfile | f1642f9bd58c0bb5d0fccd1961ffe9194977635c501b5f28a58cc49254c40fae |
