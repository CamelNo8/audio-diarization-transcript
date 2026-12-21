"""アウト判定されたクラスタを区間ごとに照合する処理のテスト。"""

from __future__ import annotations

import re

import numpy as np
import pytest

from src.common.vectors import to_unit_vector
from src.diarization.segment_identify import identify_each_segment


class _擬似照合器:
    """SpeakerIdentifier の代わり。登録話者との距離を決め打ちで返す。"""

    def __init__(self, 距離表: list[dict[str, float]]):
        self._距離表 = list(距離表)

    def match_within_threshold(self, embedding):
        candidates = self._距離表.pop(0)
        if not candidates:
            return None, None, None
        best = min(candidates, key=candidates.get)
        if candidates[best] <= 0.6:
            return best, candidates[best], candidates
        return None, candidates[best], candidates


def _埋め込み(n: int) -> list[np.ndarray]:
    return [to_unit_vector(np.array([1.0, i], dtype=np.float32)) for i in range(n)]


def _区間(n: int) -> list[tuple[float, float]]:
    return [(float(i), float(i) + 1.0) for i in range(n)]


#: 照合するクラスタのID。不明な区間のラベルはこの番号から作られる。
_クラスタ = "SPEAKER_06"


def test_しきい値以内の区間には登録話者の名前が付く():
    照合器 = _擬似照合器([{"三上": 0.2, "田村": 0.8}])

    結果 = identify_each_segment(_区間(1), _埋め込み(1), 照合器, _クラスタ)

    assert 結果[0].speaker == "三上"
    assert 結果[0].distance == pytest.approx(0.2)


def test_しきい値を超える区間は元のクラスタ番号のUnknownになる():
    照合器 = _擬似照合器([{"三上": 0.9, "田村": 0.95}])

    結果 = identify_each_segment(_区間(1), _埋め込み(1), 照合器, _クラスタ)

    assert 結果[0].speaker == "Unknown_06"


def test_Unknownでも最も近かった候補と距離は残る():
    照合器 = _擬似照合器([{"三上": 0.9, "田村": 0.95}])

    結果 = identify_each_segment(_区間(1), _埋め込み(1), 照合器, _クラスタ)

    assert 結果[0].nearest == "三上"
    assert 結果[0].distance == pytest.approx(0.9)
    assert 結果[0].candidate_distances == {"三上": 0.9, "田村": 0.95}


def test_同じクラスタでも区間ごとに違う話者名が付く():
    照合器 = _擬似照合器([{"三上": 0.2}, {"田村": 0.1}])

    結果 = identify_each_segment(_区間(2), _埋め込み(2), 照合器, _クラスタ)

    assert [r.speaker for r in 結果] == ["三上", "田村"]


def test_区間の時刻がそのまま残る():
    照合器 = _擬似照合器([{"三上": 0.2}])

    結果 = identify_each_segment([(12.5, 14.0)], _埋め込み(1), 照合器, _クラスタ)

    assert (結果[0].start, 結果[0].end) == (12.5, 14.0)


def test_登録話者がいなければすべてUnknownになる():
    照合器 = _擬似照合器([{}, {}])

    結果 = identify_each_segment(_区間(2), _埋め込み(2), 照合器, _クラスタ)

    assert [r.speaker for r in 結果] == ["Unknown_06", "Unknown_06"]
    assert all(r.nearest is None for r in 結果)


def test_区間が空なら空のリストが返る():
    assert identify_each_segment([], [], _擬似照合器([]), _クラスタ) == []


def test_区間と埋め込みの数が合わないとエラーになる():
    with pytest.raises(ValueError, match="数が一致しません"):
        identify_each_segment(_区間(2), _埋め込み(1), _擬似照合器([]), _クラスタ)


class _壊れた照合器(_擬似照合器):
    def match_within_threshold(self, embedding):
        raise RuntimeError("GPU が落ちた")


def test_照合が失敗した区間はUnknownになる():
    結果 = identify_each_segment(
        [(12.5, 14.0)], _埋め込み(1), _壊れた照合器([]), _クラスタ
    )

    assert (結果[0].speaker, 結果[0].nearest, 結果[0].distance) == (
        "Unknown_06",
        None,
        None,
    )


def test_照合が失敗したらクラスタと区間の時刻を添えて警告が出る(caplog):
    with caplog.at_level("WARNING"):
        identify_each_segment(
            [(12.5, 14.0)], _埋め込み(1), _壊れた照合器([]), _クラスタ
        )

    assert re.search(r"SPEAKER_06.*12\.500.*GPU が落ちた", caplog.text)


def test_照合が失敗しても残りの区間は照合される():
    class _1回目だけ壊れる照合器(_擬似照合器):
        def match_within_threshold(self, embedding):
            if not hasattr(self, "_呼んだ"):
                self._呼んだ = True
                raise RuntimeError("GPU が落ちた")
            return super().match_within_threshold(embedding)

    結果 = identify_each_segment(
        _区間(2), _埋め込み(2), _1回目だけ壊れる照合器([{"三上": 0.2}]), _クラスタ
    )

    assert [r.speaker for r in 結果] == ["Unknown_06", "三上"]


def test_照合が成功する限りクラスタIDの形は問わない():
    照合器 = _擬似照合器([{"三上": 0.2}])

    結果 = identify_each_segment(_区間(1), _埋め込み(1), 照合器, "A")

    assert 結果[0].speaker == "三上"


class Test不明区間のラベル:
    """同じクラスタの不明区間は、1つの Unknown ラベルを共有する。"""

    def test_不明な区間が複数あっても同じラベルになる(self):
        照合器 = _擬似照合器([{"三上": 0.9}, {"三上": 0.9}, {"三上": 0.9}])

        結果 = identify_each_segment(_区間(3), _埋め込み(3), 照合器, _クラスタ)

        assert {r.speaker for r in 結果} == {"Unknown_06"}

    def test_照合できた区間は影響を受けない(self):
        照合器 = _擬似照合器([{"三上": 0.1}, {"三上": 0.9}, {"田村": 0.2}])

        結果 = identify_each_segment(_区間(3), _埋め込み(3), 照合器, _クラスタ)

        assert 結果[0].speaker == "三上"
        assert 結果[2].speaker == "田村"
        assert 結果[1].speaker == "Unknown_06"
