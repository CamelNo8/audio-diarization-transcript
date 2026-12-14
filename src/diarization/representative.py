"""クラスタの代表値（外れ値を除いた重心）を作る。

以前は「クラスタ内で最も長い区間1つ」を代表にしていたが、たまたま選ばれた
1区間に別の話者が混ざっていると、クラスタ全体の判定がそれに引きずられた
（2026-12-14 の実測では 90 行が誤ラベルになった）。

全区間の平均を取れば、混ざった少数の区間は多数派に薄められる。

1.5IQR で外れ値とみなした区間は重心から外すだけでなく、呼び出し元で**区間ごとに
照合し直す**（:func:`split_by_outlier` で位置を受け取る）。重心から外した区間に
クラスタの名前を付けてしまうと、汚染を疑ったのにその汚染したラベルを配ることになるため。
"""

from __future__ import annotations

import statistics
from typing import Sequence

import numpy as np

from src.common.vectors import centroid, cosine_distances_to
from src.config import OUTLIER_IQR_FACTOR

#: 四分位を出すのに必要な最小の個数。これ以下では外れ値判定をしない。
_MIN_SIZE_FOR_QUARTILES = 4


def outlier_mask(distances: np.ndarray) -> np.ndarray:
    """1.5IQR で外れ値と判定される位置に ``True`` を立てた配列を返す。

    境界は ``Q3 + OUTLIER_IQR_FACTOR × (Q3 - Q1)``。

    Args:
        distances: 各区間と重心とのコサイン距離。

    Returns:
        ``distances`` と同じ長さの真偽値の配列。個数が少なく四分位を出せない
        場合はすべて ``False``。
    """
    values = np.asarray(distances, dtype=np.float64)
    if len(values) < _MIN_SIZE_FOR_QUARTILES:
        return np.zeros(len(values), dtype=bool)

    quartiles = statistics.quantiles(sorted(values), n=4)
    q1, q3 = quartiles[0], quartiles[2]
    fence = q3 + OUTLIER_IQR_FACTOR * (q3 - q1)
    return values > fence


def split_by_outlier(
    embeddings: Sequence[np.ndarray],
) -> tuple[list[int], list[int]]:
    """区間を「重心に残す位置」と「外れ値の位置」に振り分ける。

    Args:
        embeddings: クラスタ内の各区間の埋め込み（長さ1に揃えたもの）。

    Returns:
        ``(残す位置のリスト, 外れ値の位置のリスト)``。個数が少なく四分位を
        出せない場合は、すべて残す側に入る。

    Raises:
        ValueError: 集まりが空の場合。
    """
    if len(embeddings) == 0:
        raise ValueError("クラスタの埋め込みが空のため振り分けられません。")

    distances = cosine_distances_to(embeddings, centroid(embeddings))
    mask = outlier_mask(distances)
    kept = [i for i, is_outlier in enumerate(mask) if not is_outlier]
    outliers = [i for i, is_outlier in enumerate(mask) if is_outlier]
    return kept, outliers


def representative_embedding(
    embeddings: Sequence[np.ndarray], remove_outliers: bool = True
) -> np.ndarray:
    """クラスタの代表となる埋め込みを返す。

    外れ値を除いた全区間の重心。実在する区間ではなく、平均して作る値。

    Args:
        embeddings: クラスタ内の各区間の埋め込み（長さ1に揃えたもの）。
        remove_outliers: ``True`` なら 1.5IQR で外れ値を除いてから平均する。

    Returns:
        長さ1の代表ベクトル。

    Raises:
        ValueError: 集まりが空の場合、または向きが打ち消し合って重心が作れない場合。
    """
    if len(embeddings) == 0:
        raise ValueError("クラスタの埋め込みが空のため代表値を求められません。")

    if not remove_outliers:
        return centroid(embeddings)

    kept, _ = split_by_outlier(embeddings)
    return centroid([embeddings[i] for i in kept] or list(embeddings))
