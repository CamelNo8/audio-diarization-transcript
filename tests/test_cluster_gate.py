"""クラスタの品質判定による分岐（クラスタ単位 ⇔ 区間ごと）のテスト。

pyannote は呼ばず、波形の切り出しと埋め込み抽出はモックに差し替える。
"""

from __future__ import annotations

import numpy as np
import pytest
from pyannote.core import Annotation, Segment

from src.common.vectors import to_unit_vector
from src.diarization import clusters
from src.diarization.clusters import ClusterAssignments
from src.diarization.speaker_identifier import SilentSegmentError


def _方向(度: float) -> np.ndarray:
    radian = np.deg2rad(度)
    return to_unit_vector(np.array([np.cos(radian), np.sin(radian)], dtype=np.float32))


class _擬似照合器:
    """代表値・区間ごとのどちらで呼ばれたかを記録する照合器。"""

    def __init__(self, 判定):
        self.判定 = 判定
        self.calls: list[np.ndarray] = []

    def get_embedding_from_waveform(self, waveform, sample_rate):
        return waveform

    def match_within_threshold(self, embedding):
        # クラスタ単位・区間ごとのどちらの照合もここを通る
        self.calls.append(embedding)
        return self.判定(embedding)


def _遠い(embedding):
    """どの登録話者からも 0.6 より遠い、という判定。"""
    return None, 0.9, {"三上": 0.9}


#: 0〜8度に5本、170度に1本。凝集度は低くないが 170度が外れ値になる。
_外れ値つき = [
    (0.0, 2.0, "SPEAKER_00"),
    (2.0, 4.0, "SPEAKER_00"),
    (4.0, 6.0, "SPEAKER_00"),
    (6.0, 8.0, "SPEAKER_00"),
    (8.0, 10.0, "SPEAKER_00"),
    (170.0, 172.0, "SPEAKER_00"),
]


def _分離結果(区間ごとのクラスタ: list[tuple[float, float, str]]) -> Annotation:
    annotation = Annotation()
    for start, end, cluster_id in 区間ごとのクラスタ:
        annotation[Segment(start, end)] = cluster_id
    return annotation


@pytest.fixture
def 波形を向きにする(monkeypatch):
    """区間の開始秒を「度」とみなした単位ベクトルを波形として返す。"""

    class _擬似Audio:
        def crop(self, path, segment, mode=None):
            return _方向(segment.start), 16000

    monkeypatch.setattr(clusters, "Audio", _擬似Audio)


class Test凝集度による分岐:
    def test_固まったクラスタはクラスタ単位で1回だけ照合される(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果(
            [
                (0.0, 2.0, "A"),
                (1.0, 3.0, "A"),
                (2.0, 4.0, "A"),
                (3.0, 5.0, "A"),
                (4.0, 6.0, "A"),
            ]
        )
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert len(照合器.calls) == 1
        assert assignments.speaker_mapping["A"] == "三上"
        assert assignments.segment_assignments.get("A") is None

    def test_散らばったクラスタは区間ごとに照合される(self, 波形を向きにする, tmp_path):
        # 0度・80度・160度 → 凝集度が上限を超える
        diarization = _分離結果(
            [(0.0, 2.0, "B"), (80.0, 82.0, "B"), (160.0, 162.0, "B")]
        )
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert len(照合器.calls) == 3
        assert len(assignments.segment_assignments["B"]) == 3

    def test_凝集度がマッピングに記録される(self, 波形を向きにする, tmp_path):
        diarization = _分離結果(
            [
                (0.0, 2.0, "A"),
                (1.0, 3.0, "A"),
                (2.0, 4.0, "A"),
                (3.0, 5.0, "A"),
                (4.0, 6.0, "A"),
            ]
        )
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        # 0度・1度・2度 とほぼ同じ向きなので、凝集度はごく小さい値になる
        assert 0.0 <= assignments.cohesion_mapping["A"] < 0.01

    def test_短すぎる区間は埋め込み抽出から外れる(self, 波形を向きにする, tmp_path):
        # 0.2秒 は MIN_EMBEDDING_SEGMENT_SEC 未満
        diarization = _分離結果([(0.0, 2.0, "A"), (10.0, 10.2, "A"), (20.0, 22.0, "A")])
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert assignments.embedding_counts["A"] == 2

    def test_全区間が短すぎても最長区間で照合して続行する(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果([(0.0, 0.2, "A"), (10.0, 10.3, "A")])
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert assignments.speaker_mapping["A"] == "三上"


class Test区間ごとの話者名の引き当て:
    def test_区間ごとの割り当てがあれば時刻で引ける(self):
        from src.diarization.segment_identify import SegmentAssignment

        assignments = ClusterAssignments()
        assignments.set_speaker("B", "三上", None, None)
        assignments.set_segment_assignments(
            "B",
            [
                SegmentAssignment(0.0, 2.0, "三上", "三上", 0.1, {"三上": 0.1}),
                SegmentAssignment(5.0, 7.0, "田村", "田村", 0.2, {"田村": 0.2}),
            ],
        )

        assert assignments.speaker_at("B", 5.2, 6.0)[0] == "田村"

    def test_区間ごとの割り当てが無ければクラスタの名前を返す(self):
        assignments = ClusterAssignments()
        assignments.set_speaker("A", "大賢者", 0.2, {"大賢者": 0.2})

        assert assignments.speaker_at("A", 1.0, 2.0)[0] == "大賢者"

    def test_どの区間とも重ならなければクラスタの名前を返す(self):
        from src.diarization.segment_identify import SegmentAssignment

        assignments = ClusterAssignments()
        assignments.set_speaker("B", "三上", None, None)
        assignments.set_segment_assignments(
            "B", [SegmentAssignment(0.0, 2.0, "田村", "田村", 0.2, {"田村": 0.2})]
        )

        assert assignments.speaker_at("B", 50.0, 51.0)[0] == "三上"

    def test_最も長く重なる区間の名前が選ばれる(self):
        from src.diarization.segment_identify import SegmentAssignment

        assignments = ClusterAssignments()
        assignments.set_speaker("B", "三上", None, None)
        assignments.set_segment_assignments(
            "B",
            [
                SegmentAssignment(0.0, 5.0, "三上", "三上", 0.1, {"三上": 0.1}),
                SegmentAssignment(5.0, 6.0, "田村", "田村", 0.2, {"田村": 0.2}),
            ],
        )

        # 4.0〜5.5 は 三上 の区間と1.0秒、田村 の区間と0.5秒 重なる
        assert assignments.speaker_at("B", 4.0, 5.5)[0] == "三上"


class Test外れ値区間の個別照合:
    """1.5IQR で重心から外した区間は、クラスタ名を配らず個別に照合し直す。"""

    def test_通過クラスタでも外れ値区間は個別に照合される(
        self, 波形を向きにする, tmp_path
    ):
        # 0〜8度に5本、170度に1本 → 凝集度は低くないが170度が外れ値になる
        diarization = _分離結果(
            [
                (0.0, 2.0, "A"),
                (2.0, 4.0, "A"),
                (4.0, 6.0, "A"),
                (6.0, 8.0, "A"),
                (8.0, 10.0, "A"),
                (170.0, 172.0, "A"),
            ]
        )
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        # 代表値で1回 ＋ 外れ値1区間で1回
        assert len(照合器.calls) == 2
        assert [a.start for a in assignments.segment_assignments["A"]] == [170.0]

    def test_外れ値の数が記録される(self, 波形を向きにする, tmp_path):
        diarization = _分離結果(
            [
                (0.0, 2.0, "A"),
                (2.0, 4.0, "A"),
                (4.0, 6.0, "A"),
                (6.0, 8.0, "A"),
                (8.0, 10.0, "A"),
                (170.0, 172.0, "A"),
            ]
        )
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert assignments.outlier_counts["A"] == 1

    def test_外れ値が無ければ個別照合は走らない(self, 波形を向きにする, tmp_path):
        diarization = _分離結果(
            [
                (0.0, 2.0, "A"),
                (2.0, 4.0, "A"),
                (4.0, 6.0, "A"),
                (6.0, 8.0, "A"),
                (8.0, 10.0, "A"),
            ]
        )
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert len(照合器.calls) == 1
        assert assignments.outlier_counts["A"] == 0

    def test_外れ値区間の時刻だけ別の話者名が引ける(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果(
            [
                (0.0, 2.0, "A"),
                (2.0, 4.0, "A"),
                (4.0, 6.0, "A"),
                (6.0, 8.0, "A"),
                (8.0, 10.0, "A"),
                (170.0, 172.0, "A"),
            ]
        )

        def 判定(embedding):
            # 170度の区間だけ田村にする（170度は cos が負になる）
            import numpy as np

            if float(np.asarray(embedding).reshape(-1)[0]) < 0:
                return "田村", 0.2, {"田村": 0.2}
            return "三上", 0.1, {"三上": 0.1}

        照合器 = _擬似照合器(判定)
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert assignments.speaker_at("A", 170.5, 171.0)[0] == "田村"
        assert assignments.speaker_at("A", 1.0, 2.0)[0] == "三上"

    def test_区間数が少なすぎるクラスタは全区間が個別照合になる(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果([(0.0, 2.0, "A"), (1.0, 3.0, "A")])
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert len(assignments.segment_assignments["A"]) == 2


class Test不明話者のラベル:
    """不明になった理由ごとに、元のクラスタ番号の付いたラベルにする。"""

    def test_誰とも遠いクラスタはバラして照合され遠い区間はUnknownになる(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果(
            [(float(i), float(i) + 2.0, "SPEAKER_02") for i in range(5)]
        )
        assignments = ClusterAssignments()

        clusters.identify_clusters(
            diarization, _擬似照合器(_遠い), tmp_path / "x.wav", assignments
        )

        assert {a.speaker for a in assignments.segment_assignments["SPEAKER_02"]} == {
            "Unknown_02"
        }

    def test_重心が遠くてもバラした区間が近ければその名前になる(
        self, 波形を向きにする, tmp_path
    ):
        # 0〜4度の5区間。重心（約2度）は遠く、4度の区間だけ三上に近いとする
        def 判定(embedding):
            度 = np.rad2deg(np.arcsin(float(np.asarray(embedding).reshape(-1)[1])))
            if 度 > 3.5:
                return "三上", 0.2, {"三上": 0.2}
            return _遠い(embedding)

        diarization = _分離結果(
            [(float(i), float(i) + 2.0, "SPEAKER_02") for i in range(5)]
        )
        assignments = ClusterAssignments()

        clusters.identify_clusters(
            diarization, _擬似照合器(判定), tmp_path / "x.wav", assignments
        )

        assert assignments.speaker_at("SPEAKER_02", 4.5, 5.5)[0] == "三上"

    def test_重心が遠いクラスタの行は区間ごとの照合として記録される(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果(
            [(float(i), float(i) + 2.0, "SPEAKER_02") for i in range(5)]
        )
        assignments = ClusterAssignments()

        clusters.identify_clusters(
            diarization, _擬似照合器(_遠い), tmp_path / "x.wav", assignments
        )

        assert assignments.match_method_at("SPEAKER_02", 0.5, 1.0) == "segment"

    def test_外れ値の区間が遠ければ元のクラスタ番号のUnknownになる(
        self, 波形を向きにする, tmp_path
    ):
        def 判定(embedding):
            if float(np.asarray(embedding).reshape(-1)[0]) < 0:
                return _遠い(embedding)
            return "三上", 0.1, {"三上": 0.1}

        assignments = ClusterAssignments()

        clusters.identify_clusters(
            _分離結果(_外れ値つき), _擬似照合器(判定), tmp_path / "x.wav", assignments
        )

        assert assignments.speaker_at("SPEAKER_00", 170.5, 171.0)[0] == "Unknown_00"
        assert assignments.speaker_mapping["SPEAKER_00"] == "三上"

    def test_区間ごとに照合して遠い区間は元のクラスタ番号のUnknownになる(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果([(0.0, 2.0, "SPEAKER_04"), (1.0, 3.0, "SPEAKER_04")])
        assignments = ClusterAssignments()

        clusters.identify_clusters(
            diarization, _擬似照合器(_遠い), tmp_path / "x.wav", assignments
        )

        assert {a.speaker for a in assignments.segment_assignments["SPEAKER_04"]} == {
            "Unknown_04"
        }

    def test_代表区間だけで照合して遠ければUnknownになる(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果([(0.0, 0.2, "SPEAKER_03"), (10.0, 10.3, "SPEAKER_03")])
        assignments = ClusterAssignments()

        clusters.identify_clusters(
            diarization, _擬似照合器(_遠い), tmp_path / "x.wav", assignments
        )

        assert assignments.speaker_mapping["SPEAKER_03"] == "Unknown_03"

    def test_代表区間だけで照合したクラスタが記録される(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果([(0.0, 0.2, "SPEAKER_03")])
        assignments = ClusterAssignments()

        clusters.identify_clusters(
            diarization, _擬似照合器(_遠い), tmp_path / "x.wav", assignments
        )

        assert assignments.representative_clusters == {"SPEAKER_03"}


class Test照合中のエラー:
    """照合のエラーは警告を出して続け、照合できなかったところは Unknown_NN にする。"""

    def _壊れた判定(self, embedding):
        raise RuntimeError("GPU が落ちた")

    def test_クラスタ単位の照合だけ失敗したらバラして照合される(
        self, 波形を向きにする, tmp_path
    ):
        呼び出し = []

        def 判定(embedding):
            呼び出し.append(embedding)
            if len(呼び出し) == 1:  # 最初の1回（重心での照合）だけ失敗させる
                raise RuntimeError("GPU が落ちた")
            return "三上", 0.1, {"三上": 0.1}

        diarization = _分離結果(
            [(float(i), float(i) + 2.0, "SPEAKER_00") for i in range(5)]
        )
        assignments = ClusterAssignments()

        clusters.identify_clusters(
            diarization, _擬似照合器(判定), tmp_path / "x.wav", assignments
        )

        assert assignments.speaker_at("SPEAKER_00", 0.5, 1.0)[0] == "三上"

    def test_区間ごとの照合で失敗した区間はUnknownになる(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果([(0.0, 2.0, "SPEAKER_04"), (1.0, 3.0, "SPEAKER_04")])
        assignments = ClusterAssignments()

        clusters.identify_clusters(
            diarization,
            _擬似照合器(self._壊れた判定),
            tmp_path / "x.wav",
            assignments,
        )

        assert {a.speaker for a in assignments.segment_assignments["SPEAKER_04"]} == {
            "Unknown_04"
        }

    def test_代表区間だけの照合で失敗したらクラスタ丸ごとUnknownになる(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果([(0.0, 0.2, "SPEAKER_03")])
        assignments = ClusterAssignments()

        clusters.identify_clusters(
            diarization,
            _擬似照合器(self._壊れた判定),
            tmp_path / "x.wav",
            assignments,
        )

        assert assignments.speaker_mapping["SPEAKER_03"] == "Unknown_03"

    def test_クラスタ単位の照合の失敗は警告に残る(
        self, 波形を向きにする, tmp_path, caplog
    ):
        diarization = _分離結果(
            [(float(i), float(i) + 2.0, "SPEAKER_00") for i in range(5)]
        )

        with caplog.at_level("WARNING"):
            clusters.identify_clusters(
                diarization,
                _擬似照合器(self._壊れた判定),
                tmp_path / "x.wav",
                ClusterAssignments(),
            )

        assert "SPEAKER_00" in caplog.text and "GPU が落ちた" in caplog.text


class Test埋め込み抽出の失敗:
    """無音の区間だけは飛ばし、それ以外の失敗は止める。"""

    def test_無音の区間は飛ばして残りで照合する(self, 波形を向きにする, tmp_path):
        diarization = _分離結果(
            [
                (0.0, 2.0, "SPEAKER_00"),
                (30.0, 32.0, "SPEAKER_00"),
                (60.0, 62.0, "SPEAKER_00"),
            ]
        )
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))

        def 抽出(waveform, sample_rate):
            if abs(float(np.asarray(waveform).reshape(-1)[1]) - 0.5) < 0.01:  # 30度
                raise SilentSegmentError("ノルムが 0 です")
            return waveform

        照合器.get_embedding_from_waveform = 抽出
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert assignments.embedding_counts["SPEAKER_00"] == 2

    def test_無音以外の抽出の失敗も飛ばして続ける(self, 波形を向きにする, tmp_path):
        diarization = _分離結果(
            [
                (0.0, 2.0, "SPEAKER_00"),
                (30.0, 32.0, "SPEAKER_00"),
                (60.0, 62.0, "SPEAKER_00"),
            ]
        )
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))

        def 抽出(waveform, sample_rate):
            if abs(float(np.asarray(waveform).reshape(-1)[1]) - 0.5) < 0.01:  # 30度
                raise RuntimeError("切り出しに失敗")
            return waveform

        照合器.get_embedding_from_waveform = 抽出
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert assignments.embedding_counts["SPEAKER_00"] == 2

    def test_全区間の抽出に失敗したクラスタは丸ごとUnknownになる(
        self, 波形を向きにする, tmp_path
    ):
        diarization = _分離結果([(0.0, 2.0, "SPEAKER_00")])
        照合器 = _擬似照合器(lambda e: ("三上", 0.1, {"三上": 0.1}))

        def 抽出(waveform, sample_rate):
            raise RuntimeError("切り出しに失敗")

        照合器.get_embedding_from_waveform = 抽出
        assignments = ClusterAssignments()

        clusters.identify_clusters(diarization, 照合器, tmp_path / "x.wav", assignments)

        assert assignments.speaker_mapping["SPEAKER_00"] == "Unknown_00"
