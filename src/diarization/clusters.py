"""話者クラスタの照合結果の保持と、未知クラスタの抽出・永続化・再マッピング。

話者分離が返す「クラスタID」は音声内での話者の区別でしかないため、声紋DBと
照合して実名（または不明のラベル。:mod:`src.diarization.unknown_labels`）へ対応づける。その対応と、照合に使った
代表区間・埋め込みを :class:`ClusterAssignments` にまとめて持ち回る。

照合は2段構え。まずクラスタ内の全区間から埋め込みを取り、凝集度
（:mod:`src.diarization.cluster_cohesion`）で「クラスタ内はすべて同一話者」という
前提が成り立つかを確かめる。成り立てば外れ値を除いた重心を代表値にして
クラスタ単位で照合し、崩れていれば区間ごとに照合する
（:mod:`src.diarization.segment_identify`）。
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyannote.audio.core.io import Audio
from pyannote.core import Segment

from src.common.audio import extract_audio
from src.common.logging import get_logger
from src.common.vectors import centroid, to_unit_vector
from src.config import (
    CLUSTER_COHESION_LIMIT,
    CLUSTER_MIN_SEGMENTS,
    MATCH_METHOD_CLUSTER,
    MATCH_METHOD_MAJORITY,
    MATCH_METHOD_OUTLIER,
    MATCH_METHOD_REPRESENTATIVE,
    MATCH_METHOD_SEGMENT,
    MIN_EMBEDDING_SEGMENT_SEC,
    MIN_REPRESENTATIVE_SEC,
)
from src.diarization.cluster_cohesion import cohesion, is_cluster_reliable
from src.diarization.representative import split_by_outlier
from src.diarization.segment_identify import SegmentAssignment, identify_each_segment
from src.diarization.speaker_identifier import SilentSegmentError
from src.diarization.unknown_labels import unknown_speaker_label

logger = get_logger(__name__)


@dataclass
class ClusterAssignments:
    """クラスタIDごとの照合結果と、照合に使った材料をまとめて持つ。"""

    #: クラスタID → 話者名（実名・``Unknown_NN`` のいずれか）
    speaker_mapping: Dict[str, str] = field(default_factory=dict)
    #: クラスタID → 最近傍の登録話者とのコサイン距離
    distance_mapping: Dict[str, Optional[float]] = field(default_factory=dict)
    #: クラスタID → 全登録話者との距離
    candidate_distance_mapping: Dict[str, Optional[Dict[str, float]]] = field(
        default_factory=dict
    )
    #: クラスタID → 代表音声区間
    segments: Dict[str, Segment] = field(default_factory=dict)
    #: クラスタID → 抽出済み埋め込み（代表値）
    embeddings: Dict[str, np.ndarray] = field(default_factory=dict)
    #: クラスタID → 凝集度（重心との距離の中央値）
    cohesion_mapping: Dict[str, Optional[float]] = field(default_factory=dict)
    #: クラスタID → 埋め込みを取れた区間の数
    embedding_counts: Dict[str, int] = field(default_factory=dict)
    #: クラスタID → 1.5IQR で外れ値とみなした区間の数
    outlier_counts: Dict[str, int] = field(default_factory=dict)
    #: クラスタ全体を区間ごとに照合したクラスタID（外れ値だけの個別照合とは区別する）
    per_segment_clusters: set = field(default_factory=set)
    #: 十分な長さの区間が無く、代表区間1つだけで照合したクラスタID
    representative_clusters: set = field(default_factory=set)
    #: クラスタID → 区間ごとの照合結果（アウト判定されたクラスタだけ入る）
    segment_assignments: Dict[str, List[SegmentAssignment]] = field(
        default_factory=dict
    )

    def set_speaker(
        self,
        cluster_id: str,
        speaker_name: str,
        distance: Optional[float],
        candidate_distances: Optional[Dict[str, float]],
    ) -> None:
        """クラスタの話者名・距離・全候補距離をまとめて記録する。"""
        self.speaker_mapping[cluster_id] = speaker_name
        self.distance_mapping[cluster_id] = distance
        self.candidate_distance_mapping[cluster_id] = candidate_distances

    def set_segment_assignments(
        self, cluster_id: str, assignments: List[SegmentAssignment]
    ) -> None:
        """区間ごとに照合したクラスタの結果を記録する。"""
        self.segment_assignments[cluster_id] = list(assignments)

    def speaker_at(
        self, cluster_id: str, start: float, end: float
    ) -> Tuple[str, Optional[float], Optional[Dict[str, float]]]:
        """指定した時刻の話者名・距離・全候補距離を返す。

        区間ごとに照合したクラスタなら、最も長く重なる区間の結果を返す。
        そうでなければクラスタ単位の結果を返す。

        Args:
            cluster_id: クラスタID。
            start: 知りたい区間の開始秒。
            end: 知りたい区間の終了秒。

        Returns:
            ``(話者名, 距離, 全候補距離)`` の組。
        """
        cluster_level = (
            self.speaker_mapping.get(cluster_id, cluster_id),
            self.distance_mapping.get(cluster_id),
            self.candidate_distance_mapping.get(cluster_id),
        )
        best = _longest_overlapping(
            self.segment_assignments.get(cluster_id, []), start, end
        )
        if best is None:
            return cluster_level
        return best.speaker, best.distance, best.candidate_distances

    def match_method_at(self, cluster_id: str, start: float, end: float) -> str:
        """指定した時刻の話者名が、どの照合で決まったかを返す。

        誤りを「クラスタ単位で間違えた」か「個別に照合して間違えた」かに
        分けて数えるために使う（:mod:`src.evaluation.speaker_accuracy`）。

        Args:
            cluster_id: クラスタID。
            start: 知りたい区間の開始秒。
            end: 知りたい区間の終了秒。

        Returns:
            ``config.MATCH_METHOD_*`` のいずれか（``none`` を除く）。
        """
        overlapping = _longest_overlapping(
            self.segment_assignments.get(cluster_id, []), start, end
        )
        if cluster_id in self.per_segment_clusters:
            if overlapping is None:
                return MATCH_METHOD_MAJORITY
            return MATCH_METHOD_SEGMENT
        if overlapping is not None:
            return MATCH_METHOD_OUTLIER
        if cluster_id in self.representative_clusters:
            return MATCH_METHOD_REPRESENTATIVE
        return MATCH_METHOD_CLUSTER

    def unknown_cluster_ids(self) -> List[str]:
        """``Unknown_NN`` を含むクラスタのIDを、記録した順で返す。

        Web で名前を付けて声紋DBへ登録する対象。クラスタ丸ごと ``Unknown_NN`` の
        ものと、区間ごとに照合して一部の区間が ``Unknown_NN`` になったものの両方。
        """
        return [cid for cid in self.speaker_mapping if self._has_unknown(cid)]

    def _has_unknown(self, cluster_id: str) -> bool:
        """クラスタのどこかに ``Unknown_NN`` が付いているかを返す。"""
        label = unknown_speaker_label(cluster_id)
        if self.speaker_mapping.get(cluster_id) == label:
            return True
        return any(
            a.speaker == label for a in self.segment_assignments.get(cluster_id, [])
        )

    def unknown_segment(
        self, cluster_id: str
    ) -> Optional[Tuple[Segment, Optional[float], Optional[Dict[str, float]]]]:
        """Web で試聴・登録に使う ``Unknown_NN`` の区間と、その照合距離を返す。

        区間ごとに照合したクラスタでは、``Unknown_NN`` になった区間のうち最長を
        使う。クラスタ全体の最長区間だと、既知の人の声のことがあるため。
        クラスタ丸ごと ``Unknown_NN`` のときは、クラスタの代表区間を使う。

        Returns:
            ``(区間, 距離, 全登録話者との距離)``。``Unknown_NN`` が無い、または
            代表区間が記録されていなければ ``None``。
        """
        label = unknown_speaker_label(cluster_id)
        unknowns = [
            a
            for a in self.segment_assignments.get(cluster_id, [])
            if a.speaker == label
        ]
        if unknowns:
            longest = max(unknowns, key=lambda a: a.duration)
            return (
                Segment(longest.start, longest.end),
                longest.distance,
                longest.candidate_distances,
            )
        if self.speaker_mapping.get(cluster_id) != label:
            return None
        segment = self.segments.get(cluster_id)
        if segment is None:
            return None
        return (
            segment,
            self.distance_mapping.get(cluster_id),
            self.candidate_distance_mapping.get(cluster_id),
        )


def pick_representative_segment(timeline) -> Segment:
    """クラスタの代表となる音声区間（最長）を選ぶ。

    特徴量抽出の安定性を高めるため :data:`MIN_REPRESENTATIVE_SEC` 秒以上の区間を
    優先し、無ければ全区間の中の最長を使う。
    """
    segments = list(timeline)
    valid = [s for s in segments if s.duration >= MIN_REPRESENTATIVE_SEC]
    return max(valid or segments, key=lambda s: s.duration)


def collect_representative_segments(
    diarization, assignments: ClusterAssignments
) -> None:
    """全クラスタの代表区間を :class:`ClusterAssignments` に記録する。"""
    for cluster_id in diarization.labels():
        assignments.segments[cluster_id] = pick_representative_segment(
            diarization.label_timeline(cluster_id)
        )


def label_all_as_unknown(diarization, assignments: ClusterAssignments) -> None:
    """識別器が無い場合に、全クラスタを未知の話者 ``Unknown_NN`` として記録する。

    声紋DBが無ければ全員が未登録の話者なので、Web で名前を付けられるようにする。
    """
    for cluster_id in sorted(diarization.labels()):
        assignments.segments[cluster_id] = pick_representative_segment(
            diarization.label_timeline(cluster_id)
        )
        assignments.set_speaker(
            cluster_id, unknown_speaker_label(cluster_id), None, None
        )


def identify_clusters(
    diarization, identifier, wav_path: Path, assignments: ClusterAssignments
) -> None:
    """クラスタ内の全区間から埋め込みを抽出し、品質に応じて照合の粒度を切り替える。

    固まったクラスタは代表値（外れ値を除いた重心）でクラスタ単位に照合し、
    散らばったクラスタは区間ごとに照合する。埋め込みの抽出や照合に失敗しても
    止めず、警告を出して続ける（照合できなかったところは ``Unknown_NN``）。
    """
    collect_representative_segments(diarization, assignments)

    audio_io = Audio()
    for cluster_id in diarization.labels():
        segments, embeddings = _collect_cluster_embeddings(
            diarization, cluster_id, wav_path, audio_io, identifier
        )
        assignments.embedding_counts[cluster_id] = len(embeddings)

        if not embeddings:
            _identify_by_representative_segment(
                cluster_id, wav_path, audio_io, identifier, assignments
            )
            continue

        cohesion_value = cohesion(embeddings)
        assignments.cohesion_mapping[cluster_id] = cohesion_value

        if is_cluster_reliable(cohesion_value, len(embeddings)):
            _identify_whole_cluster(
                cluster_id,
                segments,
                embeddings,
                identifier,
                assignments,
                cohesion_value,
            )
        else:
            _identify_per_segment(
                cluster_id,
                segments,
                embeddings,
                identifier,
                assignments,
                _gate_failure_reason(len(embeddings), cohesion_value),
            )


def _collect_cluster_embeddings(
    diarization, cluster_id: str, wav_path: Path, audio_io, identifier
) -> Tuple[List[Tuple[float, float]], List[np.ndarray]]:
    """クラスタ内の十分な長さの区間すべてから埋め込みを抽出する。

    短すぎる区間は特徴量が安定しないので外す。無音に近く特徴が取れない区間も、
    話者分離の区間に混ざるのは避けられないので外して続ける。それ以外の理由で
    切り出しや抽出に失敗した区間も、警告を出して外す（処理は止めない）。

    Returns:
        ``(区間の (開始秒, 終了秒) の並び, 同じ並び順の埋め込み)``。
    """
    segments: List[Tuple[float, float]] = []
    embeddings: List[np.ndarray] = []
    for segment in diarization.label_timeline(cluster_id):
        if segment.duration < MIN_EMBEDDING_SEGMENT_SEC:
            continue
        try:
            # 最終区間が端数でファイル長をわずかに超えるので mode="pad" で丸める
            waveform, sample_rate = audio_io.crop(str(wav_path), segment, mode="pad")
            embedding = identifier.get_embedding_from_waveform(waveform, sample_rate)
        except SilentSegmentError as e:
            logger.warning(
                f"クラスタ {cluster_id} の区間 "
                f"[{segment.start:.3f} - {segment.end:.3f}] は無音に近いため"
                f"飛ばします: {e}"
            )
            continue
        except Exception as e:
            # 1区間の失敗で全体を止めない（ユーザー決定）。音声の読み込み・モデルの
            # どこで起きるか限定できないので広く受け、場所と内容を警告に残す
            logger.warning(
                f"クラスタ {cluster_id} の区間 "
                f"[{segment.start:.3f} - {segment.end:.3f}] の埋め込みを取り出せ"
                f"なかったため飛ばします: {e!r}"
            )
            continue
        segments.append((float(segment.start), float(segment.end)))
        embeddings.append(to_unit_vector(embedding))
    return segments, embeddings


def _identify_whole_cluster(
    cluster_id: str,
    segments: List[Tuple[float, float]],
    embeddings: List[np.ndarray],
    identifier,
    assignments: ClusterAssignments,
    cohesion_value: float,
) -> None:
    """代表値（外れ値を除いた重心）でクラスタ単位に照合する。

    重心がどの登録話者からも遠ければ、クラスタをバラして区間ごとに照合する。
    近い区間はその名前、遠い区間は ``Unknown_NN``（未知の話者）になる。

    1.5IQR で外れ値とみなした区間には、このクラスタの名前を配らない。
    汚染を疑って重心から外した区間なので、区間ごとに照合し直す。
    """
    kept, outliers = split_by_outlier(embeddings)
    assignments.outlier_counts[cluster_id] = len(outliers)

    representative = centroid([embeddings[i] for i in kept] or list(embeddings))
    assignments.embeddings[cluster_id] = representative.reshape(1, -1)
    try:
        matched, distance, candidates = identifier.match_within_threshold(
            representative.reshape(1, -1)
        )
    except Exception as e:
        # 照合器の中で何が起きるか限定できないので広く受ける。止めずにバラして照合する
        logger.warning(f"クラスタ {cluster_id} の重心の照合に失敗しました: {e!r}")
        _identify_per_segment(
            cluster_id,
            segments,
            embeddings,
            identifier,
            assignments,
            "重心の照合に失敗したため",
        )
        return
    if matched is None:
        遠さ = f"（距離 {distance:.3f}）" if distance is not None else ""
        _identify_per_segment(
            cluster_id,
            segments,
            embeddings,
            identifier,
            assignments,
            f"重心がどの登録話者からも遠いため{遠さ}",
        )
        return

    assignments.set_speaker(cluster_id, matched, distance, candidates)
    logger.info(
        f"Cluster '{cluster_id}' (凝集度 {cohesion_value:.3f}, "
        f"{len(kept)}/{len(embeddings)}区間) -> {matched}"
        + (f" (cosine_distance={distance:.6f})" if distance is not None else "")
    )

    if outliers:
        _identify_outlier_segments(
            cluster_id, segments, embeddings, outliers, identifier, assignments
        )


def _identify_outlier_segments(
    cluster_id: str,
    segments: List[Tuple[float, float]],
    embeddings: List[np.ndarray],
    outliers: List[int],
    identifier,
    assignments: ClusterAssignments,
) -> None:
    """外れ値とみなした区間だけを1つずつ照合する。"""
    logger.info(
        f"Cluster '{cluster_id}' の外れ値 {len(outliers)}区間を1つずつ照合します。"
    )
    results = identify_each_segment(
        [segments[i] for i in outliers],
        [embeddings[i].reshape(1, -1) for i in outliers],
        identifier,
        cluster_id,
    )
    assignments.set_segment_assignments(cluster_id, results)
    for name, count in _speaker_counts(results).items():
        logger.info(f"    {name}: {count}区間")


def _gate_failure_reason(embedding_count: int, cohesion_value: float) -> str:
    """クラスタ単位の照合の条件を満たさなかった理由を返す。

    どちらの条件で落ちたかが分からないと、しきい値の調整ができないため。
    """
    if embedding_count < CLUSTER_MIN_SEGMENTS:
        return f"区間数 {embedding_count} が下限 {CLUSTER_MIN_SEGMENTS} に満たないため"
    return f"凝集度 {cohesion_value:.3f} が上限 {CLUSTER_COHESION_LIMIT} を超えたため"


def _identify_per_segment(
    cluster_id: str,
    segments: List[Tuple[float, float]],
    embeddings: List[np.ndarray],
    identifier,
    assignments: ClusterAssignments,
    理由: str,
) -> None:
    """クラスタを1つの名前で呼べないので、区間ごとに照合する。

    Args:
        理由: 区間ごとに照合する理由（ログに出す）。
    """
    logger.info(
        f"Cluster '{cluster_id}' は{理由}、{len(segments)}区間を1つずつ照合します。"
    )
    results = identify_each_segment(
        segments, [e.reshape(1, -1) for e in embeddings], identifier, cluster_id
    )
    assignments.set_segment_assignments(cluster_id, results)
    assignments.per_segment_clusters.add(cluster_id)
    assignments.outlier_counts[cluster_id] = 0

    # RTTM など「クラスタに1つの名前」が要る場所のために多数決の名前を入れる。
    # 距離は区間ごとに違うので、クラスタ単位の距離は持たせない。
    assignments.set_speaker(cluster_id, _majority_speaker(results), None, None)
    for name, count in _speaker_counts(results).items():
        logger.info(f"    {name}: {count}区間")


def _majority_speaker(results: List[SegmentAssignment]) -> str:
    """区間ごとの結果のうち最も多かった話者名を返す。"""
    counts = _speaker_counts(results)
    return max(counts, key=counts.get)


def _speaker_counts(results: List[SegmentAssignment]) -> Dict[str, int]:
    """話者名ごとの区間数を、多い順に並べて返す。"""
    counts: Dict[str, int] = {}
    for result in results:
        counts[result.speaker] = counts.get(result.speaker, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def _identify_by_representative_segment(
    cluster_id: str,
    wav_path: Path,
    audio_io,
    identifier,
    assignments: ClusterAssignments,
) -> None:
    """十分な長さの区間が1つも無かったクラスタを、代表区間だけで照合する。

    全区間が短いクラスタをまるごと落とさないための逃げ道。材料が短い区間1つしか
    無いので、遠ければクラスタ丸ごと ``Unknown_NN`` にする。切り出し・抽出・照合
    に失敗したときも、警告を出してクラスタ丸ごと ``Unknown_NN`` にする。

    Raises:
        ValueError: 代表区間が記録されていない場合。
    """
    segment = assignments.segments.get(cluster_id)
    if segment is None:
        raise ValueError(f"クラスタ {cluster_id} の代表区間が記録されていません。")
    logger.warning(
        f"クラスタ {cluster_id} は十分な長さの区間が無いため、"
        "代表区間だけで照合します。"
    )
    assignments.representative_clusters.add(cluster_id)
    try:
        waveform, sample_rate = audio_io.crop(str(wav_path), segment, mode="pad")
        embedding = identifier.get_embedding_from_waveform(waveform, sample_rate)
        matched, distance, candidates = identifier.match_within_threshold(embedding)
    except Exception as e:
        # 無音・読み込み・モデルのどれで失敗しても照合できないことは同じなので広く受ける
        logger.warning(
            f"クラスタ {cluster_id} の代表区間 [{segment.start:.3f} - "
            f"{segment.end:.3f}] を照合できなかったため Unknown にします: {e!r}"
        )
        name = unknown_speaker_label(cluster_id)
        assignments.set_speaker(cluster_id, name, None, None)
        _log_identification(cluster_id, name, None)
        return
    assignments.embeddings[cluster_id] = embedding
    name = matched if matched is not None else unknown_speaker_label(cluster_id)
    assignments.set_speaker(cluster_id, name, distance, candidates)
    _log_identification(cluster_id, name, distance)


def _longest_overlapping(
    assignments: List[SegmentAssignment], start: float, end: float
) -> Optional[SegmentAssignment]:
    """指定区間と最も長く重なる区間の結果を返す。重なりが無ければ ``None``。"""
    best: Optional[SegmentAssignment] = None
    best_overlap = 0.0
    for assignment in assignments:
        overlap = min(end, assignment.end) - max(start, assignment.start)
        if overlap > best_overlap:
            best, best_overlap = assignment, overlap
    return best


def _log_identification(cluster_id: str, name: str, distance: Optional[float]) -> None:
    """照合結果を1行でログに出す。"""
    if distance is None:
        logger.info(f"Cluster '{cluster_id}' identified as -> {name}")
    else:
        logger.info(
            f"Cluster '{cluster_id}' identified as -> {name} "
            f"(cosine_distance={distance:.6f})"
        )


def dominant_cluster(diarization, segment: Segment) -> Optional[str]:
    """指定区間と最も長く重なるクラスタIDを返す。重なりが無ければ ``None``。"""
    durations: Dict[str, float] = {}
    for cluster_segment, _, cluster_id in diarization.itertracks(yield_label=True):
        overlap = segment & cluster_segment
        if overlap:
            durations[cluster_id] = durations.get(cluster_id, 0.0) + overlap.duration
    if not durations:
        return None
    return max(durations, key=durations.get)


def persist_unknown_clusters(
    assignments: ClusterAssignments, wav_path: Optional[Path], output_dir: Path
) -> List[Dict[str, Any]]:
    """``Unknown_NN`` を含むクラスタの音声を書き出し、メタ情報を返す。

    Web UI で事後ラベル付けするために使う。

    Args:
        assignments: 照合結果。
        wav_path: 切り出し元の WAV。``None`` や不在なら何もしない。
        output_dir: 代表音声の出力先。

    Returns:
        各要素が ``cluster_id`` / ``unknown_label`` / ``distance`` /
        ``candidate_distances`` / ``clip_filename`` / ``segment_start`` /
        ``segment_end`` を持つ辞書のリスト。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if wav_path is None or not Path(wav_path).exists():
        logger.warning("一時 WAV が無いため Unknown クラスタを永続化できません。")
        return []

    result = []
    for cluster_id in assignments.unknown_cluster_ids():
        entry = _persist_one_unknown(assignments, wav_path, output_dir, cluster_id)
        if entry is not None:
            result.append(entry)
    return result


def _persist_one_unknown(
    assignments: ClusterAssignments,
    wav_path: Path,
    output_dir: Path,
    cluster_id: str,
) -> Optional[Dict[str, Any]]:
    """1クラスタ分の ``Unknown_NN`` の音声を書き出し、メタ情報を返す。

    失敗時は ``None``。
    """
    found = assignments.unknown_segment(cluster_id)
    if found is None:
        return None
    segment, distance, candidate_distances = found

    clip_filename = f"clip_{cluster_id}.wav"
    try:
        extract_audio(
            wav_path,
            output_dir / clip_filename,
            start=segment.start,
            end=segment.end,
        )
    except subprocess.CalledProcessError as e:
        logger.warning(f"クラスタ {cluster_id} の音声切り出し失敗: {e.stderr}")
        return None

    return {
        "cluster_id": cluster_id,
        "unknown_label": unknown_speaker_label(cluster_id),
        "distance": distance,
        "candidate_distances": candidate_distances,
        "clip_filename": clip_filename,
        "segment_start": float(segment.start),
        "segment_end": float(segment.end),
    }
