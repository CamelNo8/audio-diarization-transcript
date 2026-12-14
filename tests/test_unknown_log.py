"""Unknown になった区間のログCSVのテスト。"""

from __future__ import annotations

from src.diarization.segment_identify import SegmentAssignment
from src.diarization.unknown_log import unknown_segment_rows


def _区間(
    speaker="Unknown_01",
    nearest="三上",
    distance=0.82,
    candidates=None,
    start=10.0,
    end=11.5,
):
    return SegmentAssignment(
        start=start,
        end=end,
        speaker=speaker,
        nearest=nearest,
        distance=distance,
        candidate_distances=candidates
        if candidates is not None
        else {"三上": 0.82, "田村": 0.9},
    )


def test_ヘッダに登録話者の列が並ぶ():
    rows = unknown_segment_rows({"SPEAKER_05": [_区間()]})

    assert rows[0] == [
        "cluster_label",
        "start",
        "end",
        "duration",
        "unknown_label",
        "nearest",
        "nearest_distance",
        "margin",
        "三上",
        "田村",
    ]


def test_Unknownの区間が1行として書かれる():
    rows = unknown_segment_rows({"SPEAKER_05": [_区間()]})

    assert rows[1] == [
        "SPEAKER_05",
        "00:00:10:000",
        "00:00:11:500",
        "1.5",
        "Unknown_01",
        "三上",
        "0.82",
        "0.08",
        "0.82",
        "0.9",
    ]


def test_名前が付いた区間は書かれない():
    rows = unknown_segment_rows({"SPEAKER_05": [_区間(speaker="三上")]})

    assert len(rows) == 1


def test_Unknownが1件もなければヘッダだけになる():
    rows = unknown_segment_rows({"SPEAKER_00": [_区間(speaker="大賢者")]})

    assert len(rows) == 1


def test_登録話者がいない場合は距離の列が空になる():
    rows = unknown_segment_rows(
        {"SPEAKER_05": [_区間(nearest=None, distance=None, candidates={})]}
    )

    assert rows[1] == [
        "SPEAKER_05",
        "00:00:10:000",
        "00:00:11:500",
        "1.5",
        "Unknown_01",
        "",
        "",
        "",
    ]


def test_複数クラスタの区間が時刻順に並ぶ():
    rows = unknown_segment_rows(
        {
            "SPEAKER_05": [_区間(start=30.0, end=31.0)],
            "SPEAKER_02": [_区間(start=10.0, end=11.0)],
        }
    )

    assert [r[1] for r in rows[1:]] == ["00:00:10:000", "00:00:30:000"]


def test_候補が1人だけならマージンは空になる():
    rows = unknown_segment_rows({"SPEAKER_05": [_区間(candidates={"三上": 0.82})]})

    assert rows[1][7] == ""
