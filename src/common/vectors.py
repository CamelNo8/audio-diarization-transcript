"""埋め込みベクトルの基本計算。

話者照合では「向きだけ」を見る（コサイン距離）ため、ベクトルは必ず長さ1に
揃えてから扱う。凝集度の計算（:mod:`src.diarization.cluster_cohesion`）と
代表値の計算（:mod:`src.diarization.representative`）の両方から使う。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.spatial.distance import cdist


def to_unit_vector(vector: np.ndarray) -> np.ndarray:
    """ベクトルを L2 ノルムで割り、長さ1の1次元配列にして返す。

    Args:
        vector: 任意の形のベクトル（``(1, N)`` でも ``(N,)`` でもよい）。

    Returns:
        長さ1の ``(N,)`` 形の配列。

    Raises:
        ValueError: ノルムが 0 の場合（無音・極端に短い音声）。
    """
    flat = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm == 0:
        raise ValueError(
            "ベクトルのノルムが 0 です。音声が短すぎるか無音の可能性があります。"
        )
    return flat / norm


def centroid(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """ベクトルの集まりの重心（同じ位置の数字どうしの平均）を返す。

    平均したあと長さ1に直す。実在するベクトルではなく、平均して作る値。

    Args:
        vectors: 長さ1に揃えたベクトルの集まり。

    Returns:
        長さ1の ``(N,)`` 形の重心ベクトル。

    Raises:
        ValueError: 集まりが空の場合、または平均が長さ0になる場合。
    """
    if len(vectors) == 0:
        raise ValueError("ベクトルの集まりが空のため重心を求められません。")
    stacked = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in vectors])
    return to_unit_vector(stacked.mean(axis=0))


def cosine_distances_to(
    vectors: Sequence[np.ndarray], target: np.ndarray
) -> np.ndarray:
    """各ベクトルと ``target`` とのコサイン距離を順番に並べて返す。

    Args:
        vectors: 距離を測りたいベクトルの集まり。
        target: 基準になるベクトル（ふつうは重心）。

    Returns:
        ``vectors`` と同じ並び順の距離の配列。
    """
    if len(vectors) == 0:
        return np.empty(0, dtype=np.float32)
    stacked = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in vectors])
    base = np.asarray(target, dtype=np.float32).reshape(1, -1)
    return cdist(stacked, base, metric="cosine")[:, 0]
