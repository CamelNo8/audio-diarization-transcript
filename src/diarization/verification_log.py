"""話者照合の結果をログCSVへ書き出す。

照合（:mod:`src.speaker_verification`）のやり直しはしない。
:class:`~src.diarization.clusters.ClusterAssignments` が持っている値を並べるだけ。

2種類を書く。

- ``speaker_matching.csv`` … 1行 = 1クラスタ。割り当て結果と2番目の候補
- ``speaker_distances.csv`` … クラスタ × 登録話者すべての距離（しきい値の調整用）
- ``unknown_segments.csv`` … Unknown になった区間ごとの候補距離（原因調べ用）
  … 書き出しは :mod:`src.diarization.unknown_log`
"""

from __future__ import annotations

from typing import Optional

from src.common.log_csv import write_log_csv
from src.common.logging import get_logger
from src.config import (
    SPEAKER_DISTANCES_LOG_NAME,
    SPEAKER_MATCHING_LOG_NAME,
)
from src.diarization.clusters import ClusterAssignments
from src.diarization.unknown_labels import is_unidentified
from src.diarization.unknown_log import write_unknown_log

logger = get_logger(__name__)

#: ``speaker_matching.csv`` のヘッダ。
MATCHING_HEADER = [
    "cluster_label",
    "matched_label",
    "matched_score",
    "second_label",
    "second_score",
    "margin",
    "is_unknown",
    "cohesion",
    "segment_count",
    "outliers",
    "per_segment",
]

#: 距離を文字列にするときの小数点以下の桁数。
_SCORE_DIGITS = 3


def write_logs(assignments: ClusterAssignments) -> None:
    """照合結果の2つのログCSVを書き出す。

    Args:
        assignments: 照合済みの割り当て結果。
    """
    write_log_csv(SPEAKER_MATCHING_LOG_NAME, _matching_rows(assignments))
    write_log_csv(SPEAKER_DISTANCES_LOG_NAME, _distance_rows(assignments))
    write_unknown_log(assignments.segment_assignments)


def _matching_rows(assignments: ClusterAssignments) -> list[list[str]]:
    """``speaker_matching.csv`` の行を作る。"""
    rows = [list(MATCHING_HEADER)]
    for cluster_id, speaker in assignments.speaker_mapping.items():
        distance = assignments.distance_mapping.get(cluster_id)
        candidates = assignments.candidate_distance_mapping.get(cluster_id) or {}
        second = _second_nearest(candidates)

        second_label, second_score = ("", None) if second is None else second
        rows.append(
            [
                cluster_id,
                speaker,
                _format_score(distance),
                second_label,
                _format_score(second_score),
                _format_score(_margin(distance, second_score)),
                "yes" if is_unidentified(speaker) else "no",
                _format_score(assignments.cohesion_mapping.get(cluster_id)),
                str(assignments.embedding_counts.get(cluster_id, 0)),
                str(assignments.outlier_counts.get(cluster_id, 0)),
                "yes" if cluster_id in assignments.per_segment_clusters else "no",
            ]
        )
    return rows


def _distance_rows(assignments: ClusterAssignments) -> list[list[str]]:
    """``speaker_distances.csv`` の行を作る（列 = 登録話者）。"""
    speakers = sorted(
        {
            name
            for candidates in assignments.candidate_distance_mapping.values()
            for name in (candidates or {})
        }
    )
    rows = [["cluster_label", *speakers]]
    for cluster_id in assignments.speaker_mapping:
        candidates = assignments.candidate_distance_mapping.get(cluster_id) or {}
        rows.append(
            [cluster_id, *(_format_score(candidates.get(name)) for name in speakers)]
        )
    return rows


def _second_nearest(
    candidates: dict[str, float],
) -> Optional[tuple[str, float]]:
    """距離が2番目に小さい登録話者を返す。候補が1人以下なら ``None``。"""
    if len(candidates) < 2:
        return None
    ordered = sorted(candidates.items(), key=lambda item: item[1])
    return ordered[1]


def _margin(best: Optional[float], second: Optional[float]) -> Optional[float]:
    """1番目と2番目の距離の差を返す。差が小さいほど判断があやしい。"""
    if best is None or second is None:
        return None
    return second - best


def _format_score(score: Optional[float]) -> str:
    """距離を CSV 用の文字列にする。``None`` は空文字。"""
    if score is None:
        return ""
    return f"{round(float(score), _SCORE_DIGITS):g}"
