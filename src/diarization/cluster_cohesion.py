"""クラスタの凝集度を測り、クラスタ単位で照合してよいかを判定する。

話者分離が出したクラスタは「クラスタ内はすべて同一話者」という前提で使うが、
別の話者が混ざることがある（クラスタの汚染）。その前提が成り立っているかを、
クラスタ内のばらつき＝凝集度で確かめる。

アウトになったクラスタは、クラスタ単位ではなく区間ごとに照合する
（:mod:`src.diarization.segment_identify`）。
"""

from __future__ import annotations

import statistics
from typing import Sequence

import numpy as np

from src.common.vectors import centroid, cosine_distances_to
from src.config import CLUSTER_COHESION_LIMIT, CLUSTER_MIN_SEGMENTS


def cohesion(embeddings: Sequence[np.ndarray]) -> float:
    """クラスタの凝集度を返す。小さいほど固まっている。

    各区間の埋め込みと重心とのコサイン距離の**中央値**。平均ではなく中央値を使うのは、
    1区間だけ大きく外れたときに値が引きずられないようにするため。

    Args:
        embeddings: クラスタ内の各区間の埋め込み（長さ1に揃えたもの）。

    Returns:
        重心との距離の中央値。

    Raises:
        ValueError: 集まりが空の場合。
    """
    if len(embeddings) == 0:
        raise ValueError("クラスタの埋め込みが空のため凝集度を求められません。")
    distances = cosine_distances_to(embeddings, centroid(embeddings))
    return float(statistics.median(distances))


def is_cluster_reliable(cohesion_value: float, segment_count: int) -> bool:
    """クラスタ単位で照合してよいかを返す。

    通すのは「凝集度が高く、かつ標本数が十分ある」クラスタだけ。
    区間が少ないと凝集度そのものが当てにならないため、凝集度がどれだけ高くても通さない。

    Args:
        cohesion_value: :func:`cohesion` の値。
        segment_count: クラスタ内の区間数。

    Returns:
        クラスタ単位で照合してよいなら ``True``、区間ごとに照合すべきなら ``False``。
    """
    if segment_count < CLUSTER_MIN_SEGMENTS:
        return False
    return cohesion_value <= CLUSTER_COHESION_LIMIT
