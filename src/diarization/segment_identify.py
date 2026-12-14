"""アウト判定されたクラスタを、区間ごとに1つずつ照合する。

凝集度が低いクラスタ（:mod:`src.diarization.cluster_cohesion` がアウトと判定）は
「クラスタ内はすべて同一話者」という前提が崩れているため、クラスタ単位の割り当てを
やめて区間ごとに独立して照合する。**同じクラスタの中で話者名が混ざることを認める。**
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from src.common.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class SegmentAssignment:
    """1区間ぶんの照合結果。"""

    #: 区間の開始時刻（秒）
    start: float
    #: 区間の終了時刻（秒）
    end: float
    #: 割り当てた話者名（実名 または ``Unknown_NN``）
    speaker: str
    #: 最も近かった登録話者。登録話者がいなければ ``None``
    nearest: Optional[str]
    #: 最も近かった登録話者との距離。登録話者がいなければ ``None``
    distance: Optional[float]
    #: 全登録話者との距離。登録話者がいなければ ``None``
    candidate_distances: Optional[Dict[str, float]]

    @property
    def duration(self) -> float:
        """区間の長さ（秒）。短さが誤判定の原因かを見るために使う。"""
        return self.end - self.start


def identify_each_segment(
    segments: Sequence[Tuple[float, float]],
    embeddings: Sequence[np.ndarray],
    identifier,
) -> list[SegmentAssignment]:
    """区間を1つずつ登録話者と照合する。

    どこかの区間で失敗しても、その区間を不明扱いにして処理を続ける。

    閾値を超えた区間と照合に失敗した区間には、**この呼び出し全体で1つの**
    ``Unknown_NN`` を共有させる。区間ごとに採番すると、ひとまとまりの声が
    「別々の話者が何十人もいる」ように見えてしまうため。

    Args:
        segments: 区間の ``(開始秒, 終了秒)`` の並び。
        embeddings: ``segments`` と同じ並び順の埋め込み。
        identifier: :class:`~src.diarization.speaker_identifier.SpeakerIdentifier`。

    Returns:
        ``segments`` と同じ並び順の照合結果。

    Raises:
        ValueError: 区間と埋め込みの数が合わない場合。
    """
    if len(segments) != len(embeddings):
        raise ValueError(
            f"区間と埋め込みの数が一致しません: 区間 {len(segments)} 個 / "
            f"埋め込み {len(embeddings)} 個"
        )

    unknown_label = _SharedUnknownLabel(identifier)
    return [
        _identify_one(start, end, embedding, identifier, unknown_label)
        for (start, end), embedding in zip(segments, embeddings)
    ]


class _SharedUnknownLabel:
    """不明な区間すべてで使い回す ``Unknown_NN`` を、必要になったときだけ採番する。"""

    def __init__(self, identifier):
        self._identifier = identifier
        self._label: Optional[str] = None

    def get(self) -> str:
        if self._label is None:
            self._label = self._identifier._next_unknown_name()
        return self._label


def _identify_one(
    start: float,
    end: float,
    embedding: np.ndarray,
    identifier,
    unknown_label: "_SharedUnknownLabel",
) -> SegmentAssignment:
    """1区間ぶんを照合する。失敗したら共有の ``Unknown_NN`` にして返す。"""
    try:
        speaker, distance, candidates = identifier.match_within_threshold(embedding)
    except Exception as e:
        logger.warning(f"区間 [{start:.3f} - {end:.3f}] の照合に失敗しました: {e}")
        return SegmentAssignment(
            start=start,
            end=end,
            speaker=unknown_label.get(),
            nearest=None,
            distance=None,
            candidate_distances=None,
        )

    nearest = min(candidates, key=candidates.get) if candidates else None
    return SegmentAssignment(
        start=start,
        end=end,
        speaker=speaker if speaker is not None else unknown_label.get(),
        nearest=nearest,
        distance=distance,
        candidate_distances=candidates,
    )
