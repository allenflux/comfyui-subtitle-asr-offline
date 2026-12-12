#!/usr/bin/env python3
"""给一段音轨里的每条字幕认一个说话人（PanShi-Speaker-1.0），为字幕服务的「区分说话人」用。

在独立 venv（/opt/speaker-venv：onnxruntime、kaldi-native-fbank、numpy、scipy）里跑，由 cloud_subtitle_service.py
按任务起子进程调用，声纹模型和它的 ONNX Runtime 不和识别栈共用进程或 site-packages。只做「切片、算声纹、聚类、
把每条字幕归到一个人、找两人同时说话的地方」，不改字幕的文字和时间。没说完的相邻条合成一轮再算声纹。

    python speaker_diarize.py --audio AUDIO.wav --cues CUES.json --out OUT.json \
        [--model /models/PanShi-Speaker-1.0/model.onnx] [--overlap-model /models/PanShi-Speaker-1.0/overlap.onnx] \
        [--num-speakers N] [--return-embeddings]
    python speaker_diarize.py --check --model … [--overlap-model …]    加载一次模型就退出（镜像构建或自检用）

CUES.json 是 [{"index", "start_ms", "end_ms", "text"?}, …]（按播放顺序）。OUT.json 是
{"num_speakers", "windows", "overlap": {"status", "regions", "overlap_ms"},
 "cues": [{"index", "speaker_id", "overlap_speaker_ids"?, "uncertain"?}, …]（与输入同序）,
 "speakers": [{"speaker_id", "cue_count", "speech_ms", "sample": {"start_ms", "end_ms"}, "embedding"?}, …],
 "review": {"needs_review", "confidence", "reason"?}}。
overlap_speaker_ids 只在这条字幕里有别人同时说话时才有。uncertain 只在这条归属不稳时才有。
纯语气词不进聚类；喊句小簇在够像、且不是紧挨着的对白对象时贴回锚点。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

# 切片：短于 0.5 秒的字幕先以中点向两边扩到 0.5 秒；每条字幕从头起每 0.75 秒切一片、每片最长 1.5 秒（最后一片到字幕结束），
# 起点要早于「结束 − 0.75 秒」；一片都切不出（不超过 0.75 秒）就整条一片。同一条里短的片循环补齐到这条最长的片再算声纹。
WINDOW_MS = 1500
STEP_MS = 750
MIN_CUE_MS = 500
# 声纹模型要求的采样率（16 kHz 单声道）和特征：80 维 fbank，每片减去自己的均值。
SAMPLE_RATE = 16000
FBANK_BINS = 80
# 聚类以「每一轮一个声纹」（轮里各片声纹的均值）为单位。轮数少于这个数用层次聚类，否则用谱聚类。
AHC_MAX_POINTS = 40
# 层次聚类（平均连接）：两组之间平均余弦相似度不低于这个值就并成一组。
AHC_MERGE_COSINE = 0.4
# 谱聚类：自动判断人数的上限；亲和矩阵每行只留相似度最高的 max(6, ceil(0.012·N)) 个邻居。
MAX_SPEAKERS = 15
PRUNE_MIN_NEIGHBORS = 6
PRUNE_NEIGHBOR_FRACTION = 0.012
# k-means 跑这么多次（种子 0…9）取簇内平方和最小的一次，结果可复现。
KMEANS_SEED = 0
KMEANS_RESTARTS = 10
# 后处理：不超过这么多条的簇算小簇，成员和某个大簇中心够像才并进去；两簇中心余弦高于这个值就合并。
MIN_CLUSTER_SIZE = 4
MERGE_CENTER_COSINE = 0.8
# 谱聚类不纯抬 k 的间隔置信门槛：下一个 eigengap 不到当前这个的比例就不抬，避免在间隔平坦处过拆（如 7→8）。
RAISE_GAP_RATIO = 0.5
# 碎/稀簇并回：不超过这么多条、或平均每条短于这么多毫秒的簇算「不可靠」，并回最近的可靠簇（治短句/呻吟各成一人）。
SHORT_MERGE_MAX_CUES = 2
SHORT_MERGE_MIN_AVG_MS = 400
# 喊句小簇贴回锚点：余弦、与次近的差距、紧挨着的对白对象不贴。锚点少于 2 个整步不贴。
# 阈值必须低于层次聚类 0.4：喊句被拆开时余弦已 < 0.4，0.45 永远贴不回去。
OUTLIER_MERGE_COSINE = 0.25
OUTLIER_MARGIN = 0.08
OUTLIER_ADJACENT_MS = 800
# 复核：单人仅 1 条且短于此时长；人数/条数过高；有簇条间平均余弦过低或到中心不够近。
SPLIT_RATIO = 0.35
UNDERSEGMENT_COSINE = 0.55
REVIEW_CONFIDENCE = 0.75
UNCERTAIN_COSINE = 0.5
# 相邻两条合成一轮：间隔不超过这个值，且上一条不是句末。
TURN_GAP_MS = 700
_TURN_END = tuple("。！？；.!?;")
_FILLER = set("呜啊呃哦嗯唉唔哇哼")
_EN_FILLER = frozenset({"ah", "oh", "uh", "um", "hmm", "mm", "mmm", "huh", "ugh", "ha", "hah"})
_PUNCT = set("。！？.!?;…，,、 \t\n")
_SHOUT_MARKERS = set("啊呀哇死滚妈")
# 字幕太多时先均匀抽这么多条聚类，其余按最近的中心归类。
SAMPLE_CAP = 3000
# 给前端试听的 sample：优先取这个人时长在此区间、最接近声纹中心的一条字幕。
SAMPLE_MIN_MS = 1500
SAMPLE_MAX_MS = 8000
# 两人同时说话：分段模型 10 秒窗、1 秒步长，每帧 7 类（没人 / 单人 ×3 / 两人 ×3），帧移 270 点、帧长 991 点。
# 各窗按帧平均人数再取整，≥2 的连续帧并成段，短于 0.3 秒的不算；一条字幕里这样的段累计 ≥0.3 秒才补第二个人。
OVERLAP_WINDOW_SAMPLES = 160000
OVERLAP_STEP_SAMPLES = 16000
OVERLAP_FRAME_SHIFT = 270
OVERLAP_FRAME_SIZE = 991
OVERLAP_CLASS_COUNTS = np.array([0, 1, 1, 1, 2, 2, 2])
OVERLAP_MIN_MS = 300
OVERLAP_BATCH = 16


# ---- 模型（唯一碰模型的地方；测试用假的代替）----

class SpeakerEmbedder:
    """声纹模型：80 维 kaldi fbank（25 ms 帧、10 ms 移、不加抖动），按片减均值。"""

    def __init__(self, model_path: str, num_threads: int = 1):
        import kaldi_native_fbank as knf
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.fbank_options = knf.FbankOptions()
        self.fbank_options.frame_opts.dither = 0.0
        self.fbank_options.frame_opts.samp_freq = SAMPLE_RATE
        self.fbank_options.frame_opts.snip_edges = True
        self.fbank_options.mel_opts.num_bins = FBANK_BINS
        self._knf = knf

    def features(self, samples: np.ndarray) -> np.ndarray:
        fbank = self._knf.OnlineFbank(self.fbank_options)
        fbank.accept_waveform(SAMPLE_RATE, samples.tolist())
        fbank.input_finished()
        frames = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
        return frames - frames.mean(axis=0, keepdims=True)

    def embed(self, samples: np.ndarray, length: int = 0) -> np.ndarray:
        """一片的声纹（未归一化）。给了 length 且片更短时，先循环补齐到 length 个采样点。"""
        if length and len(samples) < length:
            samples = np.resize(samples, length)
        features = self.features(np.ascontiguousarray(samples, dtype=np.float32))[None].astype(np.float32)
        return np.asarray(self.session.run(None, {self.input_name: features})[0][0], dtype=np.float64)


class OverlapDetector:
    """分段模型：找两人以上同时说话的时间段。"""

    def __init__(self, model_path: str, num_threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def frame_classes(self, chunks: np.ndarray) -> np.ndarray:
        """(n, 窗长) → (n, 帧数) 每帧最可能的类别。"""
        scores = self.session.run(None, {self.input_name: chunks[:, None, :].astype(np.float32)})[0]
        return np.asarray(scores).argmax(axis=-1)

    def regions(self, samples: np.ndarray) -> list[tuple[int, int]]:
        return overlap_regions(samples, self.frame_classes)


def load_extractor(model_path: str, num_threads: int = 1) -> SpeakerEmbedder:
    return SpeakerEmbedder(model_path, num_threads)


def load_overlap_detector(model_path: Optional[str], num_threads: int = 1) -> Optional[OverlapDetector]:
    """分段模型文件不在就不找重叠（返回 None），说话人照常出。"""
    if not model_path or not Path(model_path).exists():
        return None
    return OverlapDetector(model_path, num_threads)


def embed_windows(extractor: Any, samples: np.ndarray, windows: list[tuple[int, int, int]],
                  sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """每片算一个声纹（未归一化），按行堆成矩阵（n 片 × 维度）。同一条字幕里短的片循环补齐到这条最长的片。
    samples 是 [-1, 1] 的单声道 float32。"""
    longest: dict[int, int] = defaultdict(int)
    for position, start_ms, end_ms in windows:
        longest[position] = max(longest[position], end_ms - start_ms)
    rows = [extractor.embed(samples[int(start_ms * sample_rate / 1000): int(end_ms * sample_rate / 1000)],
                            int(longest[position] * sample_rate / 1000))
            for position, start_ms, end_ms in windows]
    if not rows:
        return np.empty((0, 0), dtype=np.float64)
    return np.vstack(rows).astype(np.float64)


# ---- 切片与几何（纯函数）----

def cue_windows(cues: list[dict[str, Any]], audio_ms: Optional[int] = None,
                widen_positions: Optional[set[int]] = None,
                skip_positions: Optional[set[int]] = None,
                bounded: bool = False) -> list[tuple[int, int, int]]:
    """每条字幕切成若干片，返回 (字幕在列表里的下标, 片起始 ms, 片结束 ms)。短于 0.5 秒且在 widen_positions
    （默认全部）里的，先扩到 0.5 秒再切；一轮里有多条时不扩，只切自己的起止。audio_ms 给了时都裁在音轨以内，
    裁完没有时长的字幕（整条在音轨之外）不取。skip_positions 里的不切（非台词）。
    bounded 为真时短句只往相邻字幕之间的空隙里扩，不越过邻居（见 widen_bounded）。"""
    windows: list[tuple[int, int, int]] = []
    for position, cue in enumerate(cues):
        if skip_positions is not None and position in skip_positions:
            continue
        start_ms, end_ms = int(cue["start_ms"]), int(cue["end_ms"])
        if widen_positions is None or position in widen_positions:
            if bounded:
                prev_end = int(cues[position - 1]["end_ms"]) if position > 0 else None
                next_start = int(cues[position + 1]["start_ms"]) if position + 1 < len(cues) else None
                start_ms, end_ms = widen_bounded(start_ms, end_ms, audio_ms, prev_end, next_start)
            else:
                start_ms, end_ms = widen(start_ms, end_ms, audio_ms)
        if audio_ms is not None:
            start_ms, end_ms = max(0, start_ms), min(end_ms, audio_ms)
        if end_ms <= start_ms:
            continue
        pieces = []
        piece_start = start_ms
        while piece_start + WINDOW_MS < end_ms + STEP_MS:
            pieces.append((position, piece_start, min(piece_start + WINDOW_MS, end_ms)))
            piece_start += STEP_MS
        windows.extend(pieces or [(position, start_ms, end_ms)])
    return windows


def speaking_turns(cues: list[dict[str, Any]]) -> list[list[int]]:
    """按播放顺序把相邻字幕合成话轮。两条都有非空文字、间隔 0～TURN_GAP_MS、上一条不是句末时并进同一轮；
    没有文字、间隔为负（重叠）或超过 TURN_GAP_MS 的各自成一轮。"""
    if not cues:
        return []
    turns: list[list[int]] = [[0]]
    for position in range(1, len(cues)):
        previous, current = cues[position - 1], cues[position]
        left = str(previous.get("text") or "").strip()
        right = str(current.get("text") or "").strip()
        gap = int(current["start_ms"]) - int(previous["end_ms"])
        if left and right and 0 <= gap <= TURN_GAP_MS and not left.endswith(_TURN_END):
            turns[-1].append(position)
        else:
            turns.append([position])
    return turns


def is_non_lexical(text: Any) -> bool:
    """去掉标点空白后非空，且每个字都是语气词（呜 / 啊 / 嗯…）；或按标点切开后每个 token 都是英语语气词（ah / oh / hmm…）。"""
    raw = str(text or "")
    chars = [c for c in raw if c not in _PUNCT]
    if not chars:
        return False
    if all(c in _FILLER for c in chars):
        return True
    tokens: list[str] = []
    buf: list[str] = []
    for char in raw:
        if char in _PUNCT:
            if buf:
                tokens.append("".join(buf).lower())
                buf = []
        else:
            buf.append(char)
    if buf:
        tokens.append("".join(buf).lower())
    return bool(tokens) and all(token in _EN_FILLER for token in tokens)


def is_shout_text(text: str) -> bool:
    """去标点后含「救命」，或不超过 4 字且带啊/呀/哇/死/滚/妈。"""
    stripped = "".join(c for c in str(text or "") if c not in _PUNCT)
    if not stripped:
        return False
    if "救命" in stripped:
        return True
    return len(stripped) <= 4 and any(c in _SHOUT_MARKERS for c in stripped)


def widen(start_ms: int, end_ms: int, audio_ms: Optional[int] = None) -> tuple[int, int]:
    """短于 0.5 秒的字幕以中点向两边扩到 0.5 秒，裁在 [0, audio_ms] 里。"""
    if end_ms - start_ms >= MIN_CUE_MS:
        return start_ms, end_ms
    center = (start_ms + end_ms) / 2
    start_ms, end_ms = int(round(center - MIN_CUE_MS / 2)), int(round(center + MIN_CUE_MS / 2))
    return max(0, start_ms), (end_ms if audio_ms is None else min(audio_ms, end_ms))


def widen_bounded(start_ms: int, end_ms: int, audio_ms: Optional[int],
                  prev_end_ms: Optional[int], next_start_ms: Optional[int]) -> tuple[int, int]:
    """短于 0.5 秒的字幕只往两侧的空隙（到相邻字幕为止）各补最多 0.25 秒，不越过邻居、不吃进别人的声音。
    邻居紧挨着、没有空隙时就维持原样（宁可短一点，也不把下一个人扩进来）。"""
    if end_ms - start_ms >= MIN_CUE_MS:
        return start_ms, end_ms
    half = MIN_CUE_MS // 2
    left_room = (start_ms - prev_end_ms) if prev_end_ms is not None else start_ms
    right_room = (next_start_ms - end_ms) if next_start_ms is not None else (MIN_CUE_MS - half)
    start_ms = max(0, start_ms - min(half, max(0, left_room)))
    end_ms = end_ms + min(half, max(0, right_room))
    return start_ms, (end_ms if audio_ms is None else min(audio_ms, end_ms))


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _l2_row(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def cue_embedding_matrix(windows: list[tuple[int, int, int]],
                         embeddings: np.ndarray) -> tuple[list[int], np.ndarray]:
    """每条字幕一个声纹：名下各片声纹（未归一化）的均值再归一化。返回 (有声纹的字幕下标，升序；对应的矩阵)。"""
    rows = _cue_embeddings(windows, embeddings)
    positions = sorted(rows)
    if not positions:
        return [], np.empty((0, 0), dtype=np.float64)
    return positions, l2_normalize(np.vstack([rows[p] for p in positions]))


# ---- 聚类（纯函数）：字幕少用层次聚类，多用谱聚类，聚完并小簇、并相近的簇 ----

def ahc_labels(embeddings: np.ndarray, num_speakers: Optional[int] = None) -> np.ndarray:
    """平均连接层次聚类，距离 = 1 − 余弦。给了人数就切成那么多组，否则组间平均余弦低于 0.4 就不再合并。"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    distance = np.clip(1.0 - embeddings @ embeddings.T, 0.0, 2.0)
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="average")
    if num_speakers:
        labels = fcluster(tree, int(num_speakers), criterion="maxclust")
    else:
        labels = fcluster(tree, 1.0 - AHC_MERGE_COSINE, criterion="distance")
    return np.asarray(labels, dtype=int) - 1


def prune_rows(affinity: np.ndarray) -> np.ndarray:
    """按行剪枝：每行只保留相似度最高的 max(6, ceil(0.012·N)) 个元素，其余清零，再对称化 A=(A+Aᵀ)/2。"""
    n = affinity.shape[0]
    keep = min(n, max(PRUNE_MIN_NEIGHBORS, math.ceil(PRUNE_NEIGHBOR_FRACTION * n)))
    pruned = np.zeros_like(affinity)
    top = np.argpartition(-affinity, keep - 1, axis=1)[:, :keep]  # 每行最大的 keep 个列
    rows = np.arange(n)[:, None]
    pruned[rows, top] = affinity[rows, top]
    return (pruned + pruned.T) / 2.0


def laplacian(affinity: np.ndarray) -> np.ndarray:
    """非归一化拉普拉斯 L = D − A（对角线不计，度按绝对值算）。"""
    off_diagonal = affinity.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    return np.diag(np.abs(off_diagonal).sum(axis=1)) - off_diagonal


def eigengap_num_speakers(eigenvalues: np.ndarray, max_speakers: int = MAX_SPEAKERS,
                          min_speakers: int = 1) -> int:
    """特征值间隔定人数：升序特征值里，相邻两个差最大处的位置就是簇数（上限 max_speakers，下限 min_speakers）。"""
    count = len(eigenvalues)
    if count <= 1:
        return 1
    limit = min(max_speakers, count - 1)
    min_speakers = max(1, min(int(min_speakers), limit))
    gaps = [eigenvalues[k] - eigenvalues[k - 1] for k in range(1, limit + 1)]
    start = min_speakers - 1
    return int(np.argmax(gaps[start:])) + start + 1


def kmeans_labels(features: np.ndarray, k: int, seed: int = KMEANS_SEED,
                  restarts: int = KMEANS_RESTARTS) -> np.ndarray:
    """k-means（scipy，++ 初始化），种子 seed…seed+restarts−1 各跑一次，取簇内平方和最小的。"""
    from scipy.cluster.vq import kmeans2

    best_labels, best_inertia = None, math.inf
    for attempt in range(restarts):
        centroids, labels = kmeans2(features, k, minit="++", seed=seed + attempt, missing="warn")
        inertia = float(((features - centroids[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    return np.asarray(best_labels, dtype=int)


def _mean_pairwise_matrix(embeddings: np.ndarray) -> float:
    n = embeddings.shape[0]
    if n < 2:
        return 1.0
    vecs = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    sim = vecs @ vecs.T
    return float(sim.sum() - n) / (n * (n - 1))


def spectral_labels(embeddings: np.ndarray, num_speakers: Optional[int] = None,
                    max_speakers: int = MAX_SPEAKERS,
                    diag: Optional[dict[str, Any]] = None) -> np.ndarray:
    """谱聚类：余弦亲和 → 按行剪枝 → 非归一化拉普拉斯 → 特征值间隔定人数（或按给定人数）→ 前 k 个特征向量做 k-means。
    没给人数且间隔给出 k=1 时，全点平均余弦低于 UNDERSEGMENT_COSINE 则改选下一间隔（至少 2 人）。
    diag 给了就把特征值间隔、默认 eigengap 与最终 k 记进去（用于线上核对人数判定）。"""
    n = embeddings.shape[0]
    affinity = prune_rows(embeddings @ embeddings.T)
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian(affinity))
    if diag is not None:
        limit = min(max_speakers + 1, len(eigenvalues))
        diag["eigen_gaps"] = [round(float(eigenvalues[i] - eigenvalues[i - 1]), 4) for i in range(1, limit)]
    if num_speakers:
        k = max(1, min(int(num_speakers), n))
    else:
        k = max(1, min(eigengap_num_speakers(eigenvalues, max_speakers), n))
        if diag is not None:
            diag["eigengap_default"] = int(k)
        if k == 1 and n >= 2 and _mean_pairwise_matrix(embeddings) < UNDERSEGMENT_COSINE:
            k = max(2, min(eigengap_num_speakers(eigenvalues, max_speakers, min_speakers=2), n))
            if diag is not None:
                diag["k_after_k1_gate"] = int(k)
    if diag is not None:
        diag["k_spectral"] = int(k)
    if k == 1:
        return np.zeros(n, dtype=int)
    return kmeans_labels(eigenvectors[:, :k], k)


def cluster_centers(embeddings: np.ndarray, labels: np.ndarray, ids: list[int]) -> np.ndarray:
    """每个簇的中心：簇内声纹均值再 L2 归一化，按 ids 顺序堆成矩阵。"""
    return np.vstack([_l2_row(embeddings[labels == c].mean(axis=0)) for c in ids])


def merge_small_clusters(embeddings: np.ndarray, labels: np.ndarray,
                         min_size: int = MIN_CLUSTER_SIZE,
                         threshold: float = MERGE_CENTER_COSINE) -> np.ndarray:
    """不超过 min_size 条的小簇，成员和某个大簇中心的余弦达到 threshold 才并进去；不够像的留下。
    没有大簇时保持原编号。"""
    labels = labels.copy()
    ids, counts = np.unique(labels, return_counts=True)
    big = [int(c) for c, n in zip(ids, counts) if n > min_size]
    small = [int(c) for c, n in zip(ids, counts) if n <= min_size]
    if not small or not big:
        return labels
    centers = cluster_centers(embeddings, labels, big)
    for c in small:
        mask = labels == c
        scores = embeddings[mask] @ centers.T
        best = scores.argmax(axis=1)
        for row, index in enumerate(np.flatnonzero(mask)):
            if float(scores[row, best[row]]) >= threshold:
                labels[index] = big[int(best[row])]
    return labels


def _cue_gap_ms(left: dict[str, Any], right: dict[str, Any]) -> int:
    a_s, a_e = int(left["start_ms"]), int(left["end_ms"])
    b_s, b_e = int(right["start_ms"]), int(right["end_ms"])
    if a_e <= b_s:
        return b_s - a_e
    if b_e <= a_s:
        return a_s - b_e
    return 0


def attach_outliers(embeddings: np.ndarray, labels: np.ndarray,
                    turn_members: list[list[int]], cues: list[dict[str, Any]],
                    threshold: float = OUTLIER_MERGE_COSINE,
                    margin: float = OUTLIER_MARGIN,
                    adjacent_ms: int = OUTLIER_ADJACENT_MS) -> np.ndarray:
    """喊句小簇贴回锚点：最近余弦达标且明显好于次近；紧挨着的对白对象不当锚点。
    锚点少于 2 个时保持原编号。贴完只剩 1 簇且贴前多于 1 簇则撤回。turn_members[i] 是第 i 个声纹对应的字幕下标。"""
    labels = labels.copy()
    ids = sorted({int(c) for c in labels.tolist()})
    if len(ids) < 2 or embeddings.shape[0] != len(turn_members):
        return labels
    rows_of = {c: np.flatnonzero(labels == c).tolist() for c in ids}
    cues_of = {c: [i for row in rows_of[c] for i in turn_members[row]] for c in ids}

    def outlier(c: int) -> bool:
        if len(rows_of[c]) > 2:
            return False
        text = "".join(str(cues[i].get("text") or "") for i in cues_of[c])
        return is_shout_text(text)

    small = [c for c in ids if outlier(c)]
    anchors = [c for c in ids if c not in small]
    if not small or len(anchors) < 2:
        return labels
    center_of = {c: row for c, row in zip(ids, cluster_centers(embeddings, labels, ids))}

    def adjacent(out_c: int, anc_c: int) -> bool:
        return any(_cue_gap_ms(cues[i], cues[j]) < adjacent_ms
                   for i in cues_of[out_c] for j in cues_of[anc_c])

    before = labels.copy()
    for c in small:
        scores = [(anc, float(center_of[c] @ center_of[anc]))
                  for anc in anchors if not adjacent(c, anc)]
        if not scores:
            continue
        scores.sort(key=lambda item: item[1], reverse=True)
        best_id, best = scores[0]
        second = scores[1][1] if len(scores) > 1 else -1.0
        if best >= threshold and best - second >= margin:
            labels[labels == c] = best_id
    if len(set(before.tolist())) > 1 and len(set(labels.tolist())) == 1:
        return before
    return labels


def merge_close_centers(embeddings: np.ndarray, labels: np.ndarray,
                        threshold: float = MERGE_CENTER_COSINE) -> np.ndarray:
    """两簇中心余弦不低于阈值就合并，反复直到没有可合并的。"""
    labels = labels.copy()
    while True:
        ids = sorted(set(labels.tolist()))
        if len(ids) < 2:
            break
        centers = cluster_centers(embeddings, labels, ids)
        similarity = centers @ centers.T
        np.fill_diagonal(similarity, -1.0)
        i, j = np.unravel_index(int(np.argmax(similarity)), similarity.shape)
        if similarity[i, j] < threshold:
            break
        labels[labels == ids[j]] = ids[i]  # 把 ids[j] 并进 ids[i]
    return labels


def relabel(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """把簇号重排成 0..k-1，返回 (labels, k)。"""
    ids = sorted(set(labels.tolist()))
    mapping = {c: i for i, c in enumerate(ids)}
    return np.array([mapping[int(c)] for c in labels], dtype=int), len(ids)


def _check_cluster_purity(embeddings: np.ndarray, labels: np.ndarray) -> bool:
    """每簇（≥2 点）平均余弦都 >= UNDERSEGMENT_COSINE 才算纯。只有 1 簇也要看余弦。"""
    for c in set(labels.tolist()):
        mask = labels == c
        if int(mask.sum()) < 2:
            continue
        if _mean_pairwise_matrix(embeddings[mask]) < UNDERSEGMENT_COSINE:
            return False
    return True


def _passes_gap_gate(eigenvalues: np.ndarray, k: int, next_k: int,
                     ratio: float = RAISE_GAP_RATIO) -> bool:
    """下一个 eigengap 是否强到（>= ratio×当前 k 的间隔）值得再切一格；当前间隔小到测不出时放行。"""
    if next_k <= k or next_k >= len(eigenvalues):
        return True
    current = float(eigenvalues[k] - eigenvalues[k - 1])
    following = float(eigenvalues[next_k] - eigenvalues[next_k - 1])
    if current <= 1e-9:
        return True
    return following >= ratio * current


def _raise_spectral_k_if_impure(embeddings: np.ndarray, labels: np.ndarray,
                                diag: Optional[dict[str, Any]] = None) -> np.ndarray:
    """谱聚类之后：有簇不纯则按 min_speakers=k+1 的下一 eigengap 再切一次，不逐步 +1。
    只跳一轮：短句垃圾桶簇往往永远不纯，循环加 k 会在间隔平坦时变成 k+1 过拆。
    切完仍走小簇/中心合并；合并后人数没有增加则退回。diag 给了就把跳转决策记进去。"""
    n = embeddings.shape[0]
    labels, k = relabel(labels)
    if diag is not None:
        diag["k_after_merge"] = int(k)
    if k >= min(MAX_SPEAKERS, n) or _check_cluster_purity(embeddings, labels):
        if diag is not None:
            diag["raise"] = {"triggered": False, "reason": "pure_or_at_max"}
        return labels
    affinity = prune_rows(embeddings @ embeddings.T)
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian(affinity))
    next_k = eigengap_num_speakers(eigenvalues, MAX_SPEAKERS, min_speakers=k + 1)
    next_k = min(n, MAX_SPEAKERS, max(k + 1, next_k))
    if diag is not None:
        diag["eigengap_next"] = int(next_k)
    if next_k <= k:
        if diag is not None:
            diag["raise"] = {"triggered": True, "next_k": int(next_k), "final_k": int(k), "accepted": False}
        return labels
    if not _passes_gap_gate(eigenvalues, k, next_k):
        if diag is not None:
            diag["raise"] = {"triggered": True, "next_k": int(next_k), "final_k": int(k),
                             "accepted": False, "gate": "gap_ratio"}
        return labels
    candidate = kmeans_labels(eigenvectors[:, :next_k], next_k)
    candidate = merge_small_clusters(embeddings, candidate)
    candidate = merge_close_centers(embeddings, candidate)
    candidate, new_k = relabel(candidate)
    if new_k <= k:
        if diag is not None:
            diag["raise"] = {"triggered": True, "next_k": int(next_k), "final_k": int(k),
                             "accepted": False, "merged_back_to": int(new_k)}
        return labels
    if diag is not None:
        diag["raise"] = {"triggered": True, "next_k": int(next_k), "final_k": int(new_k), "accepted": True}
    return candidate


def cluster_points(embeddings: np.ndarray, num_speakers: Optional[int] = None,
                   diag: Optional[dict[str, Any]] = None) -> tuple[np.ndarray, int]:
    """把声纹聚成人：返回每个点的簇号和簇数。少于 40 个点用层次聚类，否则谱聚类；
    没给人数时聚完并够像的小簇、并中心相近的簇（给了 num_speakers 就按它，不做这两步）。
    谱聚类自动人数时，若簇不纯则改选下一 eigengap 再切一次；层次聚类不走这步。
    diag 给了就记路径、点数与各阶段的 k（用于线上核对人数判定）。"""
    n = embeddings.shape[0]
    if diag is not None:
        diag["points"] = int(n)
    if n == 0:
        return np.empty(0, dtype=int), 0
    if n == 1:
        return np.zeros(1, dtype=int), 1
    if n < AHC_MAX_POINTS:
        if diag is not None:
            diag["path"] = "ahc"
        labels = ahc_labels(embeddings, num_speakers)
    else:
        if diag is not None:
            diag["path"] = "spectral"
        labels = spectral_labels(embeddings, num_speakers, diag=diag)
    if not num_speakers:
        labels = merge_small_clusters(embeddings, labels)
        labels = merge_close_centers(embeddings, labels)
        if n >= AHC_MAX_POINTS:
            labels = _raise_spectral_k_if_impure(embeddings, labels, diag=diag)
    labels, k = relabel(labels)
    if diag is not None:
        diag["k_final"] = int(k)
    return labels, k


def cluster_cues(embeddings: np.ndarray, num_speakers: Optional[int] = None,
                 diag: Optional[dict[str, Any]] = None) -> tuple[np.ndarray, int]:
    """给每条有声纹的字幕一个簇号。不超过 SAMPLE_CAP 条时直接聚；多了先均匀抽样聚类定中心，其余按最近的中心归类。"""
    n = embeddings.shape[0]
    if n <= SAMPLE_CAP:
        return cluster_points(embeddings, num_speakers, diag=diag)
    if diag is not None:
        diag["sampled_from"] = int(n)
        diag["sample_cap"] = SAMPLE_CAP
    sample_index = np.unique(np.linspace(0, n - 1, SAMPLE_CAP).round().astype(int))
    sample_labels, k = cluster_points(embeddings[sample_index], num_speakers, diag=diag)
    centers = np.vstack([_l2_row(embeddings[sample_index][sample_labels == c].mean(axis=0)) for c in range(k)])
    labels = (embeddings @ centers.T).argmax(axis=1).astype(int)
    return labels, k


# ---- 把簇号落到每条字幕（纯函数）----

def fill_unlabeled(cues: list[dict[str, Any]], cue_label: list[Optional[int]]) -> list[Optional[int]]:
    """太短没取到片的字幕，按时间最近的有簇号的字幕。"""
    centers = [(int(cue["start_ms"]) + int(cue["end_ms"])) / 2 for cue in cues]
    labeled = [i for i in range(len(cues)) if cue_label[i] is not None]
    filled = list(cue_label)
    if labeled:
        for i in range(len(cues)):
            if filled[i] is None:
                nearest = min(labeled, key=lambda j: abs(centers[j] - centers[i]))
                filled[i] = cue_label[nearest]
    return filled


def number_speakers(cue_label: list[Optional[int]]) -> tuple[list[Optional[str]], dict[int, str]]:
    """说话人编号 S1、S2… 按第一次出现的顺序。"""
    mapping: dict[int, str] = {}
    speaker_ids: list[Optional[str]] = []
    for label in cue_label:
        if label is None:
            speaker_ids.append(None)
            continue
        if label not in mapping:
            mapping[label] = f"S{len(mapping) + 1}"
        speaker_ids.append(mapping[label])
    return speaker_ids, mapping


def merge_short_labels(cue_emb: dict[int, np.ndarray], cue_label: list[Optional[int]],
                       cues: list[dict[str, Any]], max_short_cues: int = SHORT_MERGE_MAX_CUES,
                       min_avg_ms: int = SHORT_MERGE_MIN_AVG_MS) -> list[Optional[int]]:
    """把「不可靠」的簇并回最近的可靠簇：条数 ≤ max_short_cues、或平均每条短于 min_avg_ms 的算不可靠
    （短句/呻吟声纹不稳，各成一人会过分割）。可靠簇不足 1 个时原样返回。"""
    ids = sorted({lab for lab in cue_label if lab is not None})
    if len(ids) < 2:
        return cue_label
    cues_of = {lab: [i for i, value in enumerate(cue_label) if value == lab] for lab in ids}
    ms_of = {lab: sum(int(cues[i]["end_ms"]) - int(cues[i]["start_ms"]) for i in cues_of[lab]) for lab in ids}

    def unreliable(lab: int) -> bool:
        count = len(cues_of[lab])
        return count <= max_short_cues or ms_of[lab] / max(1, count) < min_avg_ms

    def center(lab: int) -> Optional[np.ndarray]:
        rows = [_l2_row(np.asarray(cue_emb[i], dtype=np.float64)) for i in cues_of[lab] if i in cue_emb]
        return _l2_row(np.mean(rows, axis=0)) if rows else None

    centers = {lab: center(lab) for lab in ids}
    anchors = {lab: centers[lab] for lab in ids if not unreliable(lab) and centers[lab] is not None}
    if not anchors:
        return cue_label
    merged = list(cue_label)
    for lab in ids:
        if not unreliable(lab) or centers[lab] is None:
            continue
        best = max(anchors, key=lambda other: float(centers[lab] @ anchors[other]))
        for i in cues_of[lab]:
            merged[i] = best
    return merged


def _mean_pairwise_cosine(cue_emb: dict[int, np.ndarray], positions: list[int]) -> float:
    if len(positions) < 2:
        return 1.0
    vecs = np.vstack([_l2_row(np.asarray(cue_emb[i], dtype=np.float64)) for i in positions])
    return _mean_pairwise_matrix(vecs)


def speaker_review(cue_emb: dict[int, np.ndarray], cue_label: list[Optional[int]],
                   cues: list[dict[str, Any]]) -> tuple[dict[str, Any], list[bool]]:
    """只打标、不改编号。返回 (任务级 review, 每条是否 uncertain)。"""
    uncertain = [False] * len(cues)
    labeled = [(i, int(lab)) for i, lab in enumerate(cue_label) if lab is not None]
    if not labeled:
        return {"needs_review": False, "confidence": 0.0}, uncertain
    ids = sorted({lab for _, lab in labeled})
    centers: dict[int, np.ndarray] = {}
    for c in ids:
        rows = [_l2_row(np.asarray(cue_emb[i], dtype=np.float64))
                for i, lab in labeled if lab == c and i in cue_emb]
        if rows:
            centers[c] = _l2_row(np.mean(rows, axis=0))
    scores: list[float] = []
    for i, lab in labeled:
        if i not in cue_emb or lab not in centers:
            continue
        vec = _l2_row(np.asarray(cue_emb[i], dtype=np.float64))
        sims = {c: float(vec @ center) for c, center in centers.items()}
        own = sims[lab]
        scores.append(own)
        others = [value for c, value in sims.items() if c != lab]
        second = max(others) if others else -1.0
        if own < UNCERTAIN_COSINE or (second >= 0.0 and own - second < OUTLIER_MARGIN):
            uncertain[i] = True
    confidence = round(float(np.mean(scores)), 2) if scores else 0.0
    cues_of: dict[int, list[int]] = defaultdict(list)
    for i, lab in labeled:
        cues_of[lab].append(i)
    shout_ids = [c for c, idxs in cues_of.items()
                 if len(idxs) <= MIN_CLUSTER_SIZE
                 and is_shout_text("".join(str(cues[i].get("text") or "") for i in idxs))]
    leftover_shout = len(cues_of) >= 2 and shout_ids and len(shout_ids) < len(cues_of)
    if leftover_shout:
        for c in shout_ids:
            for i in cues_of[c]:
                uncertain[i] = True
    reason: Optional[str] = None
    if any(len(idxs) == 1 and int(cues[idxs[0]]["end_ms"]) - int(cues[idxs[0]]["start_ms"]) < SAMPLE_MIN_MS
           for idxs in cues_of.values()):
        reason = "singleton_speakers"
    elif leftover_shout:
        reason = "shout_cluster"
    elif len(cues_of) >= 3 and all(len(idxs) <= MIN_CLUSTER_SIZE for idxs in cues_of.values()):
        reason = "small_clusters"
    elif cues and len(cues_of) / len(cues) > SPLIT_RATIO:
        reason = "high_split_ratio"
    else:
        impure = False
        for idxs in cues_of.values():
            positions = [i for i in idxs if i in cue_emb]
            if len(positions) >= 2 and _mean_pairwise_cosine(cue_emb, positions) < UNDERSEGMENT_COSINE:
                impure = True
                break
        if impure or confidence < REVIEW_CONFIDENCE:
            reason = "possible_undersegment"
    review: dict[str, Any] = {"needs_review": bool(reason), "confidence": confidence}
    if reason:
        review["reason"] = reason
    return review, uncertain


# ---- 两人同时说话（纯函数 + 一个模型回调）----

def overlap_regions(samples: np.ndarray, frame_classes: Any) -> list[tuple[int, int]]:
    """按 10 秒窗、1 秒步长过分段模型（最后一窗不足补零），各窗每帧的人数按绝对帧位置平均再取整，
    ≥2 人的连续帧并成段，返回不短于 0.3 秒的段 [(起 ms, 止 ms)]。frame_classes: (n, 窗长) → (n, 帧数)。"""
    total = len(samples)
    if total == 0:
        return []
    starts = list(range(0, max(total - OVERLAP_WINDOW_SAMPLES, 0) + 1, OVERLAP_STEP_SAMPLES))
    if starts[-1] + OVERLAP_WINDOW_SAMPLES < total:
        starts.append(starts[-1] + OVERLAP_STEP_SAMPLES)
    frames_total = int(math.ceil((starts[-1] + OVERLAP_WINDOW_SAMPLES) / OVERLAP_FRAME_SHIFT)) + 1
    count_sum = np.zeros(frames_total)
    count_hits = np.zeros(frames_total)
    for batch_start in range(0, len(starts), OVERLAP_BATCH):
        batch = starts[batch_start: batch_start + OVERLAP_BATCH]
        chunks = np.zeros((len(batch), OVERLAP_WINDOW_SAMPLES), dtype=np.float32)
        for row, start in enumerate(batch):
            piece = samples[start: start + OVERLAP_WINDOW_SAMPLES]
            chunks[row, :len(piece)] = piece
        counts = OVERLAP_CLASS_COUNTS[np.asarray(frame_classes(chunks))]
        for row, start in enumerate(batch):
            offset = int(round(start / OVERLAP_FRAME_SHIFT))
            frames = counts[row][: frames_total - offset]
            count_sum[offset: offset + len(frames)] += frames
            count_hits[offset: offset + len(frames)] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        speakers = np.rint(np.where(count_hits > 0, count_sum / np.maximum(count_hits, 1), 0))
    regions: list[tuple[int, int]] = []
    frame_ms = OVERLAP_FRAME_SHIFT * 1000 / SAMPLE_RATE
    half_frame_ms = OVERLAP_FRAME_SIZE * 1000 / SAMPLE_RATE / 2
    audio_ms = total * 1000 // SAMPLE_RATE
    run_start: Optional[int] = None
    for g, many in enumerate(np.append(speakers >= 2, False)):
        if many and run_start is None:
            run_start = g
        elif not many and run_start is not None:
            start_ms = int(round(run_start * frame_ms + half_frame_ms - frame_ms / 2))
            end_ms = min(audio_ms, int(round((g - 1) * frame_ms + half_frame_ms + frame_ms / 2)))
            if end_ms - start_ms >= OVERLAP_MIN_MS:
                regions.append((max(0, start_ms), end_ms))
            run_start = None
    return regions


def overlap_labels(cues: list[dict[str, Any]], cue_label: list[Optional[int]], regions: list[tuple[int, int]],
                   embed_piece: Any, centers: dict[int, np.ndarray]) -> list[list[int]]:
    """每条字幕和重叠段相交累计 ≥0.3 秒时，取相交部分的声纹，配给除这条字幕本人以外最像的那个人。"""
    extra: list[list[int]] = [[] for _ in cues]
    if not regions or len(centers) < 2:
        return extra
    for position, cue in enumerate(cues):
        own = cue_label[position]
        if own is None:
            continue
        start_ms, end_ms = int(cue["start_ms"]), int(cue["end_ms"])
        pieces = [(max(start_ms, a), min(end_ms, b)) for a, b in regions if min(end_ms, b) > max(start_ms, a)]
        if sum(b - a for a, b in pieces) < OVERLAP_MIN_MS:
            continue
        vector = _l2_row(np.mean([embed_piece(a, b) for a, b in pieces], axis=0))
        others = {label: float(vector @ center) for label, center in centers.items() if label != own}
        if others:
            extra[position] = [max(others, key=others.get)]
    return extra


# ---- 汇总每个说话人（纯函数）----

def _cue_embeddings(windows: list[tuple[int, int, int]], embeddings: np.ndarray) -> dict[int, np.ndarray]:
    """每条字幕的声纹：它名下所有片声纹的均值（没取到片的字幕没有）。"""
    rows: dict[int, list[np.ndarray]] = defaultdict(list)
    for (position, _, _), row in zip(windows, embeddings):
        rows[position].append(row)
    return {position: np.mean(group, axis=0) for position, group in rows.items()}


def build_speakers(cues: list[dict[str, Any]], windows: list[tuple[int, int, int]], embeddings: np.ndarray,
                   speaker_ids: list[Optional[str]], return_embeddings: bool) -> list[dict[str, Any]]:
    """每个说话人一条汇总：条数、总时长、试听样本、（可选）平均声纹。"""
    order: list[str] = []
    cues_of: dict[str, list[int]] = defaultdict(list)
    for position, speaker_id in enumerate(speaker_ids):
        if speaker_id is None:
            continue
        if speaker_id not in cues_of:
            order.append(speaker_id)
        cues_of[speaker_id].append(position)
    window_rows: dict[str, list[np.ndarray]] = defaultdict(list)
    for (position, _, _), row in zip(windows, l2_normalize(embeddings)):
        speaker_id = speaker_ids[position]
        if speaker_id is not None:
            window_rows[speaker_id].append(row)
    cue_embeddings = _cue_embeddings(windows, embeddings)

    speakers: list[dict[str, Any]] = []
    for speaker_id in order:
        positions = cues_of[speaker_id]
        center = _l2_row(np.mean(window_rows[speaker_id], axis=0)) if window_rows.get(speaker_id) else None
        sample = _pick_sample(cues, positions, cue_embeddings, center)
        entry: dict[str, Any] = {
            "speaker_id": speaker_id,
            "cue_count": len(positions),
            "speech_ms": sum(int(cues[i]["end_ms"]) - int(cues[i]["start_ms"]) for i in positions),
            "sample": sample,
        }
        if return_embeddings and center is not None:
            entry["embedding"] = [round(float(value), 5) for value in center]
        speakers.append(entry)
    return speakers


def _pick_sample(cues: list[dict[str, Any]], positions: list[int], cue_embeddings: dict[int, np.ndarray],
                 center: Optional[np.ndarray]) -> Optional[dict[str, int]]:
    """试听样本：这个人时长 1.5–8 秒、声纹最接近中心的一条；没有就取最长的一条。"""
    if not positions:
        return None
    candidates = [i for i in positions
                  if SAMPLE_MIN_MS <= int(cues[i]["end_ms"]) - int(cues[i]["start_ms"]) <= SAMPLE_MAX_MS
                  and i in cue_embeddings]
    if candidates and center is not None:
        best = max(candidates, key=lambda i: float(np.dot(_l2_row(cue_embeddings[i]), center)))
    else:
        best = max(positions, key=lambda i: int(cues[i]["end_ms"]) - int(cues[i]["start_ms"]))
    return {"start_ms": int(cues[best]["start_ms"]), "end_ms": int(cues[best]["end_ms"])}


# ---- 串起来 ----

def diarize(extractor: Any, samples: np.ndarray, cues: list[dict[str, Any]],
            num_speakers: Optional[int] = None, return_embeddings: bool = False,
            sample_rate: int = SAMPLE_RATE, overlap_detector: Any = None,
            with_diagnostics: bool = False, per_cue: bool = False,
            merge_short: bool = False) -> dict[str, Any]:
    """从音频和字幕时间得出每条字幕的说话人、同时说话的另一个人，以及每个说话人的汇总。
    默认按话轮算声纹：没说完的相邻条合成一轮再聚类，同一轮写同一个 speaker_id。纯语气词不进聚类；喊句小簇贴回锚点。
    per_cue 为真时改回按每条字幕算声纹（粒度更细），短句只往相邻空隙里限幅扩窗、不越过邻居。
    merge_short 为真时把「条数很少/平均很短」的碎簇并回最近的可靠簇，治短句/呻吟各成一人的过分割。
    with_diagnostics 为真时额外产出聚类诊断（点数、谱聚类 eigengap、各阶段 k、走的哪条路），塞进 review 与结果顶层。"""
    turns = speaking_turns(cues)
    turn_of = [0] * len(cues)
    for turn_index, members in enumerate(turns):
        for position in members:
            turn_of[position] = turn_index
    skip_turns = {i for i, members in enumerate(turns)
                  if members and all(is_non_lexical(cues[p].get("text")) for p in members)}
    skip_positions = {p for i, members in enumerate(turns) if i in skip_turns for p in members}
    audio_ms = len(samples) * 1000 // sample_rate
    if per_cue:
        widen_positions = set(range(len(cues))) - skip_positions
        windows = cue_windows(cues, audio_ms, widen_positions=widen_positions,
                              skip_positions=skip_positions, bounded=True)
    else:
        widen_positions = {position for members in turns if len(members) == 1 for position in members} - skip_positions
        windows = cue_windows(cues, audio_ms, widen_positions=widen_positions, skip_positions=skip_positions)
    cue_out: list[dict[str, Any]] = [{"index": cue.get("index", position), "speaker_id": None}
                                     for position, cue in enumerate(cues)]
    overlap_info: dict[str, Any] = {"status": "off" if overlap_detector is None else "ok", "regions": 0,
                                    "overlap_ms": 0}
    if not windows:
        result = {"num_speakers": 0, "windows": 0, "overlap": overlap_info, "cues": cue_out, "speakers": []}
        if with_diagnostics:
            result["diagnostics"] = {}
        return result
    embeddings = embed_windows(extractor, samples, windows, sample_rate)
    if per_cue:
        positions, cue_matrix = cue_embedding_matrix(windows, embeddings)
    else:
        turn_windows = [(turn_of[position], start_ms, end_ms) for position, start_ms, end_ms in windows]
        positions, cue_matrix = cue_embedding_matrix(turn_windows, embeddings)
    diagnostics: Optional[dict[str, Any]] = {} if with_diagnostics else None
    if diagnostics is not None:
        diagnostics["mode"] = "per_cue" if per_cue else "per_turn"
        diagnostics["merge_short"] = bool(merge_short)
    labels, k_clusters = cluster_cues(cue_matrix, num_speakers, diag=diagnostics)
    if not num_speakers and len(positions):
        members = [[p] for p in positions] if per_cue else [turns[p] for p in positions]
        labels = attach_outliers(cue_matrix, labels, members, cues)
    if per_cue:
        cue_label: list[Optional[int]] = [None] * len(cues)
        for position, label in zip(positions, labels):
            cue_label[position] = int(label)
    else:
        turn_label: list[Optional[int]] = [None] * len(turns)
        for position, label in zip(positions, labels):
            turn_label[position] = int(label)
        cue_label = [turn_label[turn_of[position]] for position in range(len(cues))]
    cue_label = fill_unlabeled(cues, cue_label)
    if per_cue:
        cue_emb = {position: vec for position, vec in zip(positions, cue_matrix)}
    else:
        cue_emb = {cue_i: vec for turn_index, vec in zip(positions, cue_matrix) for cue_i in turns[turn_index]}
    if merge_short:
        before = len({value for value in cue_label if value is not None})
        cue_label = merge_short_labels(cue_emb, cue_label, cues)
        if diagnostics is not None:
            diagnostics["merge_short_before"] = before
            diagnostics["merge_short_after"] = len({value for value in cue_label if value is not None})
    speaker_ids, mapping = number_speakers(cue_label)
    review, uncertain = speaker_review(cue_emb, cue_label, cues)
    for entry, speaker_id, flag in zip(cue_out, speaker_ids, uncertain):
        entry["speaker_id"] = speaker_id
        if flag:
            entry["uncertain"] = True

    if overlap_detector is not None:
        regions = overlap_detector.regions(samples)
        overlap_info.update(regions=len(regions), overlap_ms=sum(b - a for a, b in regions))
        label_array = np.asarray(labels, dtype=int)
        centers = {int(c): _l2_row(cue_matrix[label_array == c].mean(axis=0)) for c in set(label_array.tolist())}

        def embed_piece(start_ms: int, end_ms: int) -> np.ndarray:
            start_ms, end_ms = widen(start_ms, end_ms, len(samples) * 1000 // sample_rate)
            return _l2_row(extractor.embed(samples[int(start_ms * sample_rate / 1000): int(end_ms * sample_rate / 1000)]))

        for entry, extra in zip(cue_out, overlap_labels(cues, cue_label, regions, embed_piece, centers)):
            if extra:
                entry["overlap_speaker_ids"] = [mapping[label] for label in extra if label in mapping]

    speakers = build_speakers(cues, windows, embeddings, speaker_ids, return_embeddings)
    result = {"num_speakers": len(speakers), "windows": len(windows), "overlap": overlap_info,
              "cues": cue_out, "speakers": speakers, "review": review}
    if diagnostics is not None:
        diagnostics["clusters"] = int(k_clusters)
        diagnostics["num_speakers"] = len(speakers)
        review["diagnostics"] = diagnostics
        result["diagnostics"] = diagnostics
    return result


def read_wav(path: Path) -> np.ndarray:
    """读 16 kHz 单声道 WAV 成 [-1, 1] 的 float32（只用标准库，不引 soundfile）。"""
    with wave.open(str(path)) as wav:
        channels, width, rate, frames = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes())
        raw = wav.readframes(frames)
    if width != 2:
        raise RuntimeError(f"只支持 16 位 PCM WAV，拿到 {width * 8} 位")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:  # 字幕服务传进来的音轨已是 16k 单声道；万一不是，线性重采样兜底
        target = int(round(len(samples) * SAMPLE_RATE / rate))
        samples = np.interp(np.linspace(0, len(samples) - 1, target), np.arange(len(samples)), samples).astype(np.float32)
    return samples


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--cues", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", default="/models/PanShi-Speaker-1.0/model.onnx")
    parser.add_argument("--overlap-model", default="/models/PanShi-Speaker-1.0/overlap.onnx",
                        help="分段模型；文件不在就不找两人同时说话")
    parser.add_argument("--num-speakers", type=int, default=0, help="1–20，0 表示自动判断")
    parser.add_argument("--return-embeddings", action="store_true")
    parser.add_argument("--diagnostics", action="store_true", help="在 review 与结果顶层带聚类诊断（点数、eigengap、各阶段 k）")
    parser.add_argument("--per-cue", action="store_true", help="按每条字幕算声纹（粒度更细），短句限幅扩窗不越过邻居")
    parser.add_argument("--merge-short", action="store_true", help="把条数很少/平均很短的碎簇并回最近的可靠簇，治过分割")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--check", action="store_true", help="加载一次模型就退出")
    args = parser.parse_args(argv)

    if args.check:
        load_extractor(args.model, args.num_threads)
        load_overlap_detector(args.overlap_model, args.num_threads)
        return 0
    if not (args.audio and args.cues and args.out):
        parser.error("要给 --audio、--cues、--out")

    cues = json.loads(args.cues.read_text(encoding="utf-8"))
    extractor = load_extractor(args.model, args.num_threads)
    detector = load_overlap_detector(args.overlap_model, args.num_threads)
    result = diarize(extractor, read_wav(args.audio), cues, num_speakers=args.num_speakers or None,
                     return_embeddings=args.return_embeddings, overlap_detector=detector,
                     with_diagnostics=args.diagnostics, per_cue=args.per_cue, merge_short=args.merge_short)
    args.out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
