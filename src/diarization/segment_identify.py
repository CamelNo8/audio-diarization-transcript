"""アウト判定されたクラスタを、区間ごとに1つずつ照合する。

凝集度が低いクラスタ（:mod:`src.diarization.cluster_cohesion` がアウトと判定）は
「クラスタ内はすべて同一話者」という前提が崩れているため、クラスタ単位の割り当てを
やめて区間ごとに独立して照合する。**同じクラスタの中で話者名が混ざることを認める。**
クラスタ単位で照合したクラスタの外れ値の区間にも使う。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from src.common.logging import get_logger
from src.diarization.unknown_labels import unknown_speaker_label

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
    cluster_id: str,
) -> list[SegmentAssignment]:
    """区間を1つずつ登録話者と照合する。

    閾値を超えた区間には、元のクラスタ番号の付いた ``Unknown_NN`` を付ける
    （SPEAKER_06 → Unknown_06）。同じクラスタの不明な区間は同じラベルになり、
    どのクラスタから出た不明かをラベルだけで追える。

    Args:
        segments: 区間の ``(開始秒, 終了秒)`` の並び。
        embeddings: ``segments`` と同じ並び順の埋め込み。
        identifier: :class:`~src.diarization.speaker_identifier.SpeakerIdentifier`。
        cluster_id: 区間が属するクラスタのID。不明なときのラベルに使う。

    Returns:
        ``segments`` と同じ並び順の照合結果。

    Raises:
        ValueError: 区間と埋め込みの数が合わない場合。不明な区間があるのに
            クラスタIDが ``SPEAKER_数字`` の形でない場合。

    照合に失敗した区間は、警告を出して ``Unknown_NN`` にする（処理は止めない）。
    """
    if len(segments) != len(embeddings):
        raise ValueError(
            f"区間と埋め込みの数が一致しません: 区間 {len(segments)} 個 / "
            f"埋め込み {len(embeddings)} 個"
        )

    return [
        _identify_one(start, end, embedding, identifier, cluster_id)
        for (start, end), embedding in zip(segments, embeddings)
    ]


def _identify_one(
    start: float,
    end: float,
    embedding: np.ndarray,
    identifier,
    cluster_id: str,
) -> SegmentAssignment:
    """1区間ぶんを照合する。"""
    try:
        speaker, distance, candidates = identifier.match_within_threshold(embedding)
    except Exception as e:
        # 1区間の失敗で全体を止めない（ユーザー決定）。原因を追えるよう場所と内容を残す
        # 照合器の中で何が起きるか（GPU・モデル）を限定できないので広く受ける
        logger.warning(
            f"クラスタ {cluster_id} の区間 [{start:.3f} - {end:.3f}] の照合に"
            f"失敗したため Unknown にします: {e!r}"
        )
        return SegmentAssignment(
            start=start,
            end=end,
            speaker=unknown_speaker_label(cluster_id),
            nearest=None,
            distance=None,
            candidate_distances=None,
        )

    nearest = min(candidates, key=candidates.get) if candidates else None
    return SegmentAssignment(
        start=start,
        end=end,
        speaker=speaker if speaker is not None else unknown_speaker_label(cluster_id),
        nearest=nearest,
        distance=distance,
        candidate_distances=candidates,
    )
