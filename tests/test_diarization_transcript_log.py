"""分離ラベル付き文字起こしのログCSV（src/diarization/transcript_log.py）。

文字起こしCSVの ``speaker`` 列は照合後の名前しか持たないため、分離の誤りと
照合の誤りを分けて測れない。クラスタIDを並べたログをここで残す。
"""

from pyannote.core import Segment

from src.common.csv_io import read_dict_rows
from src.config import DIARIZATION_TRANSCRIPT_LOG_NAME, LOGS_DIR_ENV
from src.diarization import transcript, transcript_log
from src.diarization.clusters import ClusterAssignments
from src.diarization.segment_identify import SegmentAssignment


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


def _1行目(assignments: ClusterAssignments, start=0.0, end=1.5) -> dict:
    """1区間だけ文字起こしして、ログの1行目を列名つきの辞書で返す。"""
    segments = [{"start": start, "end": end, "text": "こんにちは"}]
    _, ログ行 = transcript.build_rows(_話者分離(), segments, assignments)
    return dict(zip(ログ行[0], ログ行[1]))


def _区間(start, end, speaker, nearest, distance) -> SegmentAssignment:
    return SegmentAssignment(
        start, end, speaker, nearest, distance, {nearest: distance}
    )


class Test照合のしかた:
    """match_method — その行の話者名がどの照合で決まったか。"""

    def test_クラスタ単位で名前を配った行はclusterになる(self):
        assert _1行目(_割り当て())["match_method"] == "cluster"

    def test_代表区間だけで照合したクラスタの行はrepresentativeになる(self):
        assignments = _割り当て()
        assignments.representative_clusters.add("SPEAKER_00")

        assert _1行目(assignments)["match_method"] == "representative"

    def test_外れ値として個別に照合した区間の行はoutlierになる(self):
        assignments = _割り当て()
        assignments.set_segment_assignments(
            "SPEAKER_00", [_区間(0.0, 2.0, "Unknown_00", "三上", 0.7)]
        )

        assert _1行目(assignments)["match_method"] == "outlier"

    def test_区間ごとに照合したクラスタの行はsegmentになる(self):
        assignments = _割り当て()
        assignments.per_segment_clusters.add("SPEAKER_00")
        assignments.set_segment_assignments(
            "SPEAKER_00", [_区間(0.0, 2.0, "三上", "三上", 0.2)]
        )

        assert _1行目(assignments)["match_method"] == "segment"

    def test_照合した区間と重ならず多数決の名前が付いた行はmajorityになる(self):
        assignments = _割り当て()
        assignments.per_segment_clusters.add("SPEAKER_00")
        assignments.set_segment_assignments(
            "SPEAKER_00", [_区間(5.0, 6.0, "三上", "三上", 0.2)]
        )

        assert _1行目(assignments)["match_method"] == "majority"

    def test_どのクラスタとも重ならない行はnoneになる(self):
        assert _1行目(_割り当て(), 10.0, 11.0)["match_method"] == "none"


class Test最寄りの話者:
    """nearest — しきい値を無視して一番近かった登録話者。"""

    def test_クラスタ単位なら全候補のうち最も近い話者が入る(self):
        assignments = ClusterAssignments()
        assignments.set_speaker(
            "SPEAKER_00", "Unknown_00", 0.9, {"三上": 0.9, "田村": 0.95}
        )

        assert _1行目(assignments)["nearest"] == "三上"

    def test_区間ごとならその区間の最寄りが入る(self):
        assignments = _割り当て()
        assignments.per_segment_clusters.add("SPEAKER_00")
        assignments.set_segment_assignments(
            "SPEAKER_00", [_区間(0.0, 2.0, "Unknown_00", "井沢静江", 0.7)]
        )

        assert _1行目(assignments)["nearest"] == "井沢静江"

    def test_距離が無ければ空になる(self):
        assignments = ClusterAssignments()
        assignments.set_speaker("SPEAKER_00", "Unknown_00", None, None)

        assert _1行目(assignments)["nearest"] == ""

    def test_どのクラスタとも重ならない行は空になる(self):
        assert _1行目(_割り当て(), 10.0, 11.0)["nearest"] == ""
