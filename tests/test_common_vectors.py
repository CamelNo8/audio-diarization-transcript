"""埋め込みベクトルの基本計算（正規化・重心・重心との距離）のテスト。"""

from __future__ import annotations

import numpy as np
import pytest

from src.common.vectors import centroid, cosine_distances_to, to_unit_vector


def test_単位ベクトルに直すと長さが1になる():
    vector = np.array([3.0, 4.0], dtype=np.float32)

    unit = to_unit_vector(vector)

    assert np.isclose(np.linalg.norm(unit), 1.0)


def test_単位ベクトルに直しても向きは変わらない():
    vector = np.array([3.0, 4.0], dtype=np.float32)

    unit = to_unit_vector(vector)

    assert np.allclose(unit, np.array([0.6, 0.8], dtype=np.float32))


def test_長さ0のベクトルを渡すとエラーになる():
    with pytest.raises(ValueError, match="ノルムが 0"):
        to_unit_vector(np.zeros(3, dtype=np.float32))


def test_重心は同じ位置の数字どうしの平均になる():
    vectors = [
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
    ]

    result = centroid(vectors)

    # (0.5, 0.5) を長さ1に直したもの
    expected = np.array([1.0, 1.0], dtype=np.float32) / np.sqrt(2.0)
    assert np.allclose(result, expected)


def test_同じベクトルばかりなら重心もそのベクトルになる():
    vector = to_unit_vector(np.array([1.0, 2.0], dtype=np.float32))

    result = centroid([vector, vector, vector])

    assert np.allclose(result, vector)


def test_ベクトルが1つなら重心はそれ自身になる():
    vector = to_unit_vector(np.array([2.0, 5.0], dtype=np.float32))

    result = centroid([vector])

    assert np.allclose(result, vector)


def test_空のリストで重心を求めるとエラーになる():
    with pytest.raises(ValueError, match="空"):
        centroid([])


def test_重心との距離は同じ向きなら0になる():
    vector = to_unit_vector(np.array([1.0, 1.0], dtype=np.float32))

    distances = cosine_distances_to([vector, vector], vector)

    assert np.allclose(distances, [0.0, 0.0], atol=1e-6)


def test_重心との距離は直角なら1になる():
    target = np.array([1.0, 0.0], dtype=np.float32)
    vector = np.array([0.0, 1.0], dtype=np.float32)

    distances = cosine_distances_to([vector], target)

    assert np.isclose(distances[0], 1.0, atol=1e-6)
