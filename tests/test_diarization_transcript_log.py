"""分離ラベル付き文字起こしのログCSV（src/diarization/transcript_log.py）。

文字起こしCSVの ``speaker`` 列は照合後の名前しか持たないため、分離の誤りと
照合の誤りを分けて測れない。クラスタIDを並べたログをここで残す。
"""

from pyannote.core import Segment

from src.common.csv_io import read_dict_rows
from src.config import DIARIZATION_TRANSCRIPT_LOG_NAME, LOGS_DIR_ENV
from src.diarization import transcript, transcript_log
from src.diarization.clusters import ClusterAssignments


class _話者分離:
    """0.0〜2.0 秒が SPEAKER_00、3.0〜4.0 秒が SPEAKER_01。"""

    def itertracks(self, yield_label=False):
        return iter(
            [
                (Segment(0.0, 2.0), "_", "SPEAKER_00"),
                (Segment(3.0, 4.0), "_", "SPEAKER_01"),
            ]
        )


def _割り当て() -> ClusterAssignments:
    assignments = ClusterAssignments()
    assignments.set_speaker("SPEAKER_00", "スライム", 0.21, {"スライム": 0.21})
    return assignments


class Testログ行の組み立て:
    def test_分離時点のクラスタIDが入る(self):
        segments = [{"start": 0.0, "end": 1.5, "text": "こんにちは"}]

        _, ログ行 = transcript.build_rows(_話者分離(), segments, _割り当て())

        assert ログ行[0] == transcript_log.LOG_HEADER
        assert ログ行[1][2] == "SPEAKER_00"
        assert ログ行[1][3] == "スライム"
        assert ログ行[1][4] == "こんにちは"

    def test_照合されなかったクラスタは話者名にクラスタIDが残り距離は空(self):
        segments = [{"start": 3.1, "end": 3.9, "text": "だ...誰？"}]

        _, ログ行 = transcript.build_rows(_話者分離(), segments, _割り当て())

        assert ログ行[1][2] == "SPEAKER_01"
        assert ログ行[1][3] == "SPEAKER_01"
        assert ログ行[1][5] == ""

    def test_どのクラスタとも重ならない区間はクラスタIDが空(self):
        segments = [{"start": 10.0, "end": 11.0, "text": "ナレーション"}]

        _, ログ行 = transcript.build_rows(_話者分離(), segments, _割り当て())

        assert ログ行[1][2] == ""
        assert ログ行[1][3] == "Unknown"

    def test_幻聴とみなした区間はログにも入らない(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "こんにちは"},
            {"start": 1.0, "end": 2.0, "text": "ご視聴ありがとうございました"},
        ]

        _, ログ行 = transcript.build_rows(_話者分離(), segments, _割り当て())

        assert len(ログ行) == 2, "ヘッダ＋本文1行だけになるはず"

    def test_本文が空の区間はログにも入らない(self):
        segments = [{"start": 0.0, "end": 1.0, "text": "   "}]

        _, ログ行 = transcript.build_rows(_話者分離(), segments, _割り当て())

        assert ログ行 == [transcript_log.LOG_HEADER]

    def test_文字起こしCSVの行とログの行は同じ件数になる(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "ひとつ"},
            {"start": 3.1, "end": 3.9, "text": "ふたつ"},
        ]

        csv行, ログ行 = transcript.build_rows(_話者分離(), segments, _割り当て())

        assert len(csv行) == len(ログ行) == 3

    def test_文字起こしCSVの列構成は変わっていない(self):
        segments = [{"start": 0.0, "end": 1.5, "text": "こんにちは"}]

        csv行, _ = transcript.build_rows(_話者分離(), segments, _割り当て())

        assert csv行[0] == transcript.CSV_HEADER
        assert len(csv行[1]) == len(transcript.CSV_HEADER)


class Testログの書き出し:
    def test_ログ置き場にCSVが書かれる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))
        segments = [{"start": 0.0, "end": 1.5, "text": "こんにちは"}]
        _, ログ行 = transcript.build_rows(_話者分離(), segments, _割り当て())

        transcript_log.write_log(ログ行)

        行 = read_dict_rows(tmp_path / DIARIZATION_TRANSCRIPT_LOG_NAME)
        assert 行[0]["cluster_label"] == "SPEAKER_00"
        assert 行[0]["speaker"] == "スライム"
        assert 行[0]["text"] == "こんにちは"
