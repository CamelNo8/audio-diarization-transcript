"""Unknown になった区間を、近かった候補つきでログCSVへ書き出す。

なぜ拾えなかったのかを後から追うためのもの。時刻を残すので音声を聞き返せる。
``logs/`` に出すため spark_logs への回収対象に自動で入る。

1行 = 1区間。クラスタ単位の ``speaker_distances.csv`` とは粒度が違う。
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

from src.common.log_csv import write_log_csv
from src.common.logging import get_logger
from src.common.timecode import format_time
from src.config import UNKNOWN_LABEL_PREFIX, UNKNOWN_SEGMENTS_LOG_NAME
from src.diarization.segment_identify import SegmentAssignment

logger = get_logger(__name__)

#: 登録話者ごとの距離の列より前に並ぶ固定の列。
FIXED_HEADER = [
    "cluster_label",
    "start",
    "end",
    "duration",
    "unknown_label",
    "nearest",
    "nearest_distance",
    "margin",
]

#: 距離を文字列にするときの小数点以下の桁数。
_SCORE_DIGITS = 3


def write_unknown_log(
    assignments_by_cluster: Mapping[str, Sequence[SegmentAssignment]],
) -> None:
    """Unknown 区間のログCSVを書き出す。

    Args:
        assignments_by_cluster: クラスタIDごとの区間照合結果。
    """
    write_log_csv(
        UNKNOWN_SEGMENTS_LOG_NAME, unknown_segment_rows(assignments_by_cluster)
    )


def unknown_segment_rows(
    assignments_by_cluster: Mapping[str, Sequence[SegmentAssignment]],
) -> list[list[str]]:
    """ログCSVの行を作る（1行目はヘッダ）。

    Unknown になった区間だけを、クラスタをまたいで時刻順に並べる。

    Args:
        assignments_by_cluster: クラスタIDごとの区間照合結果。

    Returns:
        ヘッダを含む行のリスト。Unknown が無ければヘッダだけ。
    """
    unknowns = [
        (cluster_id, assignment)
        for cluster_id, assignments in assignments_by_cluster.items()
        for assignment in assignments
        if assignment.speaker.startswith(UNKNOWN_LABEL_PREFIX)
    ]
    unknowns.sort(key=lambda item: item[1].start)

    speakers = sorted(
        {
            name
            for _, assignment in unknowns
            for name in (assignment.candidate_distances or {})
        }
    )
    rows = [[*FIXED_HEADER, *speakers]]
    for cluster_id, assignment in unknowns:
        rows.append(_row(cluster_id, assignment, speakers))
    return rows


def _row(
    cluster_id: str, assignment: SegmentAssignment, speakers: Sequence[str]
) -> list[str]:
    """1区間ぶんの行を作る。"""
    candidates = assignment.candidate_distances or {}
    return [
        cluster_id,
        format_time(assignment.start),
        format_time(assignment.end),
        _format_score(assignment.duration),
        assignment.speaker,
        assignment.nearest or "",
        _format_score(assignment.distance),
        _format_score(_margin(candidates)),
        *(_format_score(candidates.get(name)) for name in speakers),
    ]


def _margin(candidates: Dict[str, float]) -> Optional[float]:
    """1位と2位の距離の差を返す。差が小さいほど「全員から等しく遠い」。"""
    if len(candidates) < 2:
        return None
    ordered = sorted(candidates.values())
    return ordered[1] - ordered[0]


def _format_score(score: Optional[float]) -> str:
    """距離を CSV 用の文字列にする。``None`` は空文字。"""
    if score is None:
        return ""
    return f"{round(float(score), _SCORE_DIGITS):g}"
