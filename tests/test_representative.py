"""クラスタの代表値（外れ値を除いた重心）のテスト。"""

from __future__ import annotations

import numpy as np
import pytest

from src.common.vectors import cosine_distances_to, to_unit_vector
from src.diarization.representative import (
    outlier_mask,
    representative_embedding,
    split_by_outlier,
)


def _方向(度: float) -> np.ndarray:
    radian = np.deg2rad(度)
    return to_unit_vector(np.array([np.cos(radian), np.sin(radian)], dtype=np.float32))


def test_同じ向きばかりなら代表値もその向きになる():
    vectors = [_方向(0), _方向(0), _方向(0)]

    result = representative_embedding(vectors)

    assert np.allclose(result, _方向(0), atol=1e-6)


def test_代表値は全区間の平均なので多数派に寄る():
    # 0度が3本、90度が1本 → 平均は0度寄りになる
    vectors = [_方向(0), _方向(0), _方向(0), _方向(90)]

    result = representative_embedding(vectors)

    assert (
        cosine_distances_to([result], _方向(0))[0]
        < cosine_distances_to([result], _方向(90))[0]
    )


def test_代表値は長さ1になる():
    vectors = [_方向(0), _方向(30), _方向(60), _方向(90)]

    result = representative_embedding(vectors)

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_ベクトルが1つなら代表値はそれ自身になる():
    result = representative_embedding([_方向(42)])

    assert np.allclose(result, _方向(42), atol=1e-6)


def test_空のリストで代表値を求めるとエラーになる():
    with pytest.raises(ValueError, match="空"):
        representative_embedding([])


def test_大きく外れた1本は外れ値と判定される():
    distances = np.array([0.21, 0.24, 0.25, 0.31, 0.33, 0.47, 0.89])

    mask = outlier_mask(distances)

    assert list(mask) == [False, False, False, False, False, False, True]


def test_外れ値がなければ誰も外れ値と判定されない():
    distances = np.array([0.21, 0.24, 0.25, 0.31, 0.33, 0.35])

    assert not outlier_mask(distances).any()


def test_区間が3つ以下だと四分位を出せないので外れ値判定をしない():
    distances = np.array([0.1, 0.2, 0.9])

    assert not outlier_mask(distances).any()


def test_外れ値を除くと代表値が多数派に近づく():
    vectors = [_方向(0), _方向(2), _方向(4), _方向(6), _方向(8), _方向(170)]

    除去なし = representative_embedding(vectors, remove_outliers=False)
    除去あり = representative_embedding(vectors, remove_outliers=True)

    中心 = _方向(4)
    assert (
        cosine_distances_to([除去あり], 中心)[0]
        < cosine_distances_to([除去なし], 中心)[0]
    )


def test_外れ値の位置と残す位置に振り分けられる():
    vectors = [_方向(0), _方向(2), _方向(4), _方向(6), _方向(8), _方向(170)]

    kept, outliers = split_by_outlier(vectors)

    assert outliers == [5]
    assert kept == [0, 1, 2, 3, 4]


def test_外れ値がなければ全部が残る側に入る():
    vectors = [_方向(0), _方向(2), _方向(4), _方向(6)]

    kept, outliers = split_by_outlier(vectors)

    assert outliers == []
    assert kept == [0, 1, 2, 3]


def test_区間が3つ以下なら振り分けをしない():
    vectors = [_方向(0), _方向(90), _方向(170)]

    kept, outliers = split_by_outlier(vectors)

    assert outliers == []
    assert kept == [0, 1, 2]
