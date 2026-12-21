"""話者照合のログCSV（src/diarization/verification_log.py）。

照合のやり直しはせず、``ClusterAssignments`` が持っている値を書き出すだけ。
"""

from src.common.csv_io import read_dict_rows, read_rows
from src.config import (
    LOGS_DIR_ENV,
    SPEAKER_DISTANCES_LOG_NAME,
    SPEAKER_MATCHING_LOG_NAME,
)
from src.diarization.clusters import ClusterAssignments
from src.diarization import verification_log


def _割り当て() -> ClusterAssignments:
    assignments = ClusterAssignments()
    assignments.set_speaker(
        "SPEAKER_00", "ヴェルドラ", 0.188, {"ヴェルドラ": 0.188, "スライム": 0.274}
    )
    assignments.set_speaker(
        "SPEAKER_01", "スライム", 0.205, {"ヴェルドラ": 0.262, "スライム": 0.205}
    )
    return assignments


class Test照合結果のCSV:
    def test_クラスタごとに1行書かれる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        verification_log.write_logs(_割り当て())

        rows = read_dict_rows(tmp_path / SPEAKER_MATCHING_LOG_NAME)
        assert [r["cluster_label"] for r in rows] == ["SPEAKER_00", "SPEAKER_01"]
        assert rows[0]["matched_label"] == "ヴェルドラ"
        assert rows[0]["matched_score"] == "0.188"

    def test_2番目に近い話者とその差が入る(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        verification_log.write_logs(_割り当て())

        rows = read_dict_rows(tmp_path / SPEAKER_MATCHING_LOG_NAME)
        assert rows[0]["second_label"] == "スライム"
        assert rows[0]["second_score"] == "0.274"
        assert rows[0]["margin"] == "0.086"

    def test_Unknownのクラスタはそう記録される(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))
        assignments = ClusterAssignments()
        assignments.set_speaker("SPEAKER_00", "Unknown_01", 0.72, {"三上": 0.72})

        verification_log.write_logs(assignments)

        rows = read_dict_rows(tmp_path / SPEAKER_MATCHING_LOG_NAME)
        assert rows[0]["matched_label"] == "Unknown_01"
        assert rows[0]["is_unknown"] == "yes"

    def test_新規話者のクラスタも不明として記録される(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))
        assignments = ClusterAssignments()
        assignments.set_speaker("SPEAKER_02", "new_02", 0.72, {"三上": 0.72})

        verification_log.write_logs(assignments)

        rows = read_dict_rows(tmp_path / SPEAKER_MATCHING_LOG_NAME)
        assert rows[0]["is_unknown"] == "yes"


class Test全話者の距離のCSV:
    def test_登録話者が列になる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        verification_log.write_logs(_割り当て())

        rows = read_rows(tmp_path / SPEAKER_DISTANCES_LOG_NAME)
        assert rows[0] == ["cluster_label", "スライム", "ヴェルドラ"]
        assert rows[1] == ["SPEAKER_00", "0.274", "0.188"]

    def test_距離が無い話者の欄は空になる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))
        assignments = ClusterAssignments()
        assignments.set_speaker("SPEAKER_00", "三上", 0.2, {"三上": 0.2})
        assignments.set_speaker("SPEAKER_01", "花子", 0.3, {"花子": 0.3})

        verification_log.write_logs(assignments)

        rows = read_rows(tmp_path / SPEAKER_DISTANCES_LOG_NAME)
        assert rows[0] == ["cluster_label", "三上", "花子"]
        assert rows[1] == ["SPEAKER_00", "0.2", ""]


class Test境界値:
    def test_クラスタが無ければヘッダだけ書かれる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        verification_log.write_logs(ClusterAssignments())

        assert read_rows(tmp_path / SPEAKER_MATCHING_LOG_NAME) == [
            verification_log.MATCHING_HEADER
        ]
        assert read_rows(tmp_path / SPEAKER_DISTANCES_LOG_NAME) == [["cluster_label"]]

    def test_候補距離が無いクラスタでも落ちない(self, monkeypatch, tmp_path):
        # 照合器が無い（DB未選択）ときは距離も候補も None になる。
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))
        assignments = ClusterAssignments()
        assignments.set_speaker("SPEAKER_00", "Unknown_01", None, None)

        verification_log.write_logs(assignments)

        rows = read_dict_rows(tmp_path / SPEAKER_MATCHING_LOG_NAME)
        assert rows[0]["matched_score"] == ""
        assert rows[0]["second_label"] == ""
        assert rows[0]["margin"] == ""

    def test_候補が1人だけなら2番目は空になる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))
        assignments = ClusterAssignments()
        assignments.set_speaker("SPEAKER_00", "三上", 0.3, {"三上": 0.3})

        verification_log.write_logs(assignments)

        rows = read_dict_rows(tmp_path / SPEAKER_MATCHING_LOG_NAME)
        assert rows[0]["second_label"] == ""
        assert rows[0]["second_score"] == ""
        assert rows[0]["margin"] == ""


class Test凝集度とUnknown区間の記録:
    """2026-12-15 追加 — クラスタ品質の判定結果もログに残す。"""

    def test_speaker_matchingに凝集度と区間数が入る(self):
        from src.diarization.clusters import ClusterAssignments
        from src.diarization.verification_log import MATCHING_HEADER, _matching_rows

        assignments = ClusterAssignments()
        assignments.set_speaker("A", "三上", 0.2, {"三上": 0.2, "田村": 0.8})
        assignments.cohesion_mapping["A"] = 0.337
        assignments.embedding_counts["A"] = 59

        rows = _matching_rows(assignments)

        assert MATCHING_HEADER[-4:] == [
            "cohesion",
            "segment_count",
            "outliers",
            "per_segment",
        ]
        assert rows[1][-4:] == ["0.337", "59", "0", "no"]

    def test_区間ごとに照合したクラスタには印が付く(self):
        from src.diarization.clusters import ClusterAssignments
        from src.diarization.segment_identify import SegmentAssignment
        from src.diarization.verification_log import _matching_rows

        assignments = ClusterAssignments()
        assignments.set_speaker("B", "三上", None, None)
        assignments.cohesion_mapping["B"] = 0.467
        assignments.embedding_counts["B"] = 115
        assignments.set_segment_assignments(
            "B", [SegmentAssignment(0.0, 1.0, "三上", "三上", 0.1, {"三上": 0.1})]
        )
        assignments.per_segment_clusters.add("B")

        rows = _matching_rows(assignments)

        assert rows[1][-1] == "yes"

    def test_凝集度が無いクラスタは空欄になる(self):
        from src.diarization.clusters import ClusterAssignments
        from src.diarization.verification_log import _matching_rows

        assignments = ClusterAssignments()
        assignments.set_speaker("A", "三上", 0.2, {"三上": 0.2})

        rows = _matching_rows(assignments)

        assert rows[1][-4:] == ["", "0", "0", "no"]

    def test_外れ値だけ個別照合したクラスタは区間ごと扱いにしない(self):
        from src.diarization.clusters import ClusterAssignments
        from src.diarization.segment_identify import SegmentAssignment
        from src.diarization.verification_log import _matching_rows

        assignments = ClusterAssignments()
        assignments.set_speaker("A", "大賢者", 0.2, {"大賢者": 0.2})
        assignments.cohesion_mapping["A"] = 0.337
        assignments.embedding_counts["A"] = 59
        assignments.outlier_counts["A"] = 2
        assignments.set_segment_assignments(
            "A", [SegmentAssignment(0.0, 1.0, "三上", "三上", 0.1, {"三上": 0.1})]
        )

        rows = _matching_rows(assignments)

        assert rows[1][-2:] == ["2", "no"]
