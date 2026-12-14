"""クラスタの凝集度と、クラスタ単位で照合してよいかの判定のテスト。"""

from __future__ import annotations

import numpy as np
import pytest

from src.common.vectors import to_unit_vector
from src.config import CLUSTER_MIN_SEGMENTS
from src.diarization.cluster_cohesion import cohesion, is_cluster_reliable


def _方向(度: float) -> np.ndarray:
    """指定した角度の単位ベクトルを作る（2次元なので角度で散らばりを作れる）。"""
    radian = np.deg2rad(度)
    return to_unit_vector(np.array([np.cos(radian), np.sin(radian)], dtype=np.float32))


def test_同じ向きばかりなら凝集度は0になる():
    vectors = [_方向(0), _方向(0), _方向(0)]

    assert cohesion(vectors) == pytest.approx(0.0, abs=1e-6)


def test_散らばるほど凝集度の値は大きくなる():
    まとまり = [_方向(-5), _方向(0), _方向(5)]
    ばらつき = [_方向(-60), _方向(0), _方向(60)]

    assert cohesion(まとまり) < cohesion(ばらつき)


def test_凝集度は中央値なので外れ値1つには引きずられない():
    外れ値あり = [_方向(0), _方向(3), _方向(6), _方向(170)]

    # 中央値なので、170度の1本があっても小さいまま
    assert cohesion(外れ値あり) < 0.2


def test_ベクトルが1つなら凝集度は0になる():
    assert cohesion([_方向(30)]) == pytest.approx(0.0, abs=1e-6)


def test_空のリストで凝集度を求めるとエラーになる():
    with pytest.raises(ValueError, match="空"):
        cohesion([])


def test_凝集度が上限以下なら通過する():
    assert is_cluster_reliable(cohesion_value=0.30, segment_count=10) is True


def test_凝集度が上限を超えるとアウトになる():
    assert is_cluster_reliable(cohesion_value=0.47, segment_count=10) is False


def test_凝集度が上限ちょうどなら通過する():
    assert is_cluster_reliable(cohesion_value=0.40, segment_count=10) is True


def test_区間数が少なすぎれば凝集度が高くてもアウトになる():
    # 区間が少ないと凝集度そのものが当てにならないため
    assert is_cluster_reliable(cohesion_value=0.01, segment_count=2) is False


def test_区間数が下限ちょうどなら凝集度で判定する():
    assert (
        is_cluster_reliable(cohesion_value=0.38, segment_count=CLUSTER_MIN_SEGMENTS)
        is True
    )


def test_区間が1つだけならアウトになる():
    assert is_cluster_reliable(cohesion_value=0.0, segment_count=1) is False
