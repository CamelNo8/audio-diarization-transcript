"""文字起こしセグメントへの話者割り当てと、文字起こし CSV の行の組み立て。

Whisper が返すセグメントと、話者分離が返すクラスタは境界が一致しない。
各セグメントに最も長く重なるクラスタを選び、そのクラスタに割り当てられた
話者名を持たせる。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pyannote.core import Segment

from src.common.logging import get_logger
from src.common.timecode import format_time
from src.config import MATCH_METHOD_NONE, NO_CLUSTER_LABEL
from src.diarization.clusters import ClusterAssignments, dominant_cluster
from src.diarization.transcript_log import LOG_HEADER
from src.whisper_backends.hallucination import HallucinationFilter

logger = get_logger(__name__)

#: 文字起こし CSV の列。順序も含めて後段（Web UI・字幕生成）が依存する。
CSV_HEADER = ["start", "end", "speaker", "text", "cosine_distance"]


def build_rows(
    diarization, segments: List[Dict], assignments: ClusterAssignments
) -> Tuple[List[List[str]], List[List[str]]]:
    """文字起こしセグメントから、CSV とログCSV の全行（ヘッダ込み）を組み立てる。

    クラスタIDは割り当ての途中で分かるので、同じ1回の走査でログ行も作る
    （:mod:`src.diarization.transcript_log` 参照）。

    Args:
        diarization: 話者分離の結果（``Annotation``）。
        segments: Whisper のセグメント。
        assignments: クラスタごとの照合結果。

    Returns:
        ``(文字起こしCSVの行, ログCSVの行)``。どちらも1行目がヘッダ。
        本文が空のセグメントと幻聴とみなしたセグメントは、どちらからも除く。
    """
    rows = [CSV_HEADER]
    log_rows = [list(LOG_HEADER)]
    # 直前の行との比較を行うため、1回の文字起こしで1インスタンスを使い回す
    hallucination = HallucinationFilter()
    for seg in segments:
        built = _build_row(diarization, seg, assignments, hallucination)
        if built is None:
            continue
        row, log_row = built
        rows.append(row)
        log_rows.append(log_row)
    return rows, log_rows


def write_rttm(diarization, assignments: ClusterAssignments, path: Path) -> None:
    """話者分離の結果を RTTM として書き出す。

    文字起こし CSV は「Whisper の1区間に話者を1人だけ」割り当てた表なので、
    同時刻に複数話者が居るという情報が残らない。あとから重なりを確認できるよう、
    分離結果そのものを保存する。

    話者名はクラスタIDではなく**照合後の話者名**を入れる（RTTM 単体で読めるように）。

    Args:
        diarization: 話者分離の結果（``Annotation``）。
        assignments: クラスタごとの照合結果。
        path: 出力先。親ディレクトリが無ければ作る。

    Raises:
        OSError: 書き込みに失敗した場合。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    uri = path.stem
    lines = []
    for segment, _, cluster_id in diarization.itertracks(yield_label=True):
        speaker = assignments.speaker_mapping.get(cluster_id, cluster_id)
        lines.append(
            f"SPEAKER {uri} 1 {segment.start:.3f} {segment.duration:.3f} "
            f"<NA> <NA> {speaker} <NA> <NA>"
        )
    path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")


def _build_row(
    diarization,
    seg: Dict,
    assignments: ClusterAssignments,
    hallucination: HallucinationFilter,
) -> Optional[Tuple[List[str], List[str]]]:
    """1つのセグメントを CSV の1行とログCSVの1行にする。

    Returns:
        ``(CSV の1行, ログCSVの1行)``。本文が空、または幻聴とみなした場合は
        ``None``。ログCSVの列は :data:`~src.diarization.transcript_log.LOG_HEADER`。
    """
    text = seg["text"].strip()
    if not text:
        return None

    reason = hallucination.reason_to_drop(text)
    if reason is not None:
        logger.info(
            f"  [{format_time(seg['start'])} - {format_time(seg['end'])}] "
            f"ハルシネーションとして除去（{reason}）: {text}"
        )
        return None

    cluster_id = dominant_cluster(diarization, Segment(seg["start"], seg["end"]))
    speaker, distance, candidates = _resolve_speaker(
        cluster_id, assignments, seg["start"], seg["end"]
    )

    start_str = format_time(seg["start"])
    end_str = format_time(seg["end"])
    distance_str = f"{distance:.6f}" if distance is not None else ""
    _log_row(
        start_str, end_str, cluster_id or "", speaker, text, distance_str, candidates
    )
    if cluster_id is None:
        method = MATCH_METHOD_NONE
    else:
        method = assignments.match_method_at(cluster_id, seg["start"], seg["end"])
    nearest = min(candidates, key=candidates.get) if candidates else ""
    log_row = [
        start_str,
        end_str,
        cluster_id or "",
        speaker,
        text,
        distance_str,
        method,
        nearest,
    ]
    return [start_str, end_str, speaker, text, distance_str], log_row


def _resolve_speaker(
    cluster_id: Optional[str],
    assignments: ClusterAssignments,
    start: float,
    end: float,
):
    """クラスタIDと時刻から話者名・距離・全候補距離を引く。

    区間ごとに照合したクラスタでは、同じクラスタでも時刻によって話者名が変わる。
    時刻を渡すのはそのため。

    Returns:
        (話者名, 距離, 全候補距離) の組。クラスタが無い場合は
        :data:`~src.config.NO_CLUSTER_LABEL` と ``None`` を返す。
    """
    if cluster_id is None:
        return NO_CLUSTER_LABEL, None, None
    return assignments.speaker_at(cluster_id, start, end)


def _log_row(
    start_str: str,
    end_str: str,
    cluster_id: str,
    speaker: str,
    text: str,
    distance_str: str,
    candidates: Optional[Dict[str, float]],
) -> None:
    """1行分の割り当て結果と候補距離をログに出す。"""
    logger.info(
        f"  [{start_str} - {end_str}] {speaker}: {text} "
        f"(cosine_distance={distance_str or 'N/A'})"
    )
    if candidates:
        candidates_str = ", ".join(
            f"{name}={dist:.6f}"
            for name, dist in sorted(candidates.items(), key=lambda item: item[1])
        )
    else:
        candidates_str = "N/A"
    logger.info(
        f"  [{start_str} - {end_str}] cluster={cluster_id} "
        f"speaker={speaker} candidates: {candidates_str}"
    )
