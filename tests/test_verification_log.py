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
