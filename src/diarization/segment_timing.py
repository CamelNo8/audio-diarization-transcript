"""文字起こしの区間を、話者分離が見つけた発話区間の内側へ詰める。

whisper.cpp は区間の端に前後の無音やBGMを抱え込むことがある（15分素材で
「60.00〜87.58秒に『平和だな』4文字だけ」のような区間が出る）。話者分離は
人が話している区間だけを返すので、端の時刻はそちらのほうが正確。

ただし、前のセリフの終わりが少しでも重なっていると「もう話している」ように見え、
炎の音などに重なった声は話者分離が取りこぼす。そこで whisper.cpp の DTW が示す
話し始めの目安（``speech_start``）で、どの発話区間に合わせるかを決める。

**縮めるだけで伸ばさない。** 話者分離が小さい声を取りこぼしたときに、
聞こえていない所へ字幕を広げてしまわないため。
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

from src.config import (
    MAX_ONSET_REGION_GAP_SEC,
    MIN_SNAPPED_SEGMENT_SEC,
    REGION_START_TOLERANCE_SEC,
)


def speech_regions_from_diarization(diarization: Any) -> list[tuple[float, float]]:
    """話者分離の結果から、話者をまとめた発話区間のリストを作る。

    誰が話しているかは問わないので、重なりを ``support()`` でまとめてから返す。

    Args:
        diarization: 話者分離の結果（``pyannote.core.Annotation``）。

    Returns:
        ``(開始秒, 終了秒)`` のリスト。開始時刻の昇順。
    """
    return [
        (float(segment.start), float(segment.end))
        for segment in diarization.get_timeline().support()
    ]


def snap_segments_to_speech(
    segments: Iterable[dict[str, Any]],
    speech_regions: Sequence[tuple[float, float]],
) -> list[dict[str, Any]]:
    """各区間の開始・終了を、重なる発話区間の内側へ詰める。

    ``speech_start`` を持つ区間は、開始がそれに最も近い発話区間に合わせる。
    差が :data:`MAX_ONSET_REGION_GAP_SEC` を超えるか、重なる発話区間が無ければ
    ``speech_start`` そのものを開始にする。持たない区間は最初の発話区間に合わせる。

    発話区間に詰めると :data:`MIN_SNAPPED_SEGMENT_SEC` より短くなる区間は、
    開始を ``speech_start`` に合わせるだけにする。それも使えない区間と、
    手がかりが何も無い区間は、元の時刻のまま返す。

    Args:
        segments: ``{"start": 秒, "end": 秒, ...}`` の並び。書き換えない。
            ``"speech_start"``（話し始めの目安、秒）は省略可。
        speech_regions: ``(開始秒, 終了秒)`` のリスト。

    Returns:
        時刻を詰めた新しい辞書のリスト。``start`` / ``end`` 以外のキーは残す。

    Raises:
        TypeError: 時刻が数値でない場合。
        ValueError: 開始が終了より後の場合。
    """
    return [_snap_one(segment, speech_regions) for segment in segments]


def _snap_one(
    segment: dict[str, Any], speech_regions: Sequence[tuple[float, float]]
) -> dict[str, Any]:
    """1つの区間を詰める。詰めない場合は元の値のまま複製して返す。"""
    start, end = _validate_times(segment)

    overlapped = [
        region for region in speech_regions if region[1] > start and region[0] < end
    ]
    speech_start = _speech_start_of(segment)
    if not overlapped and speech_start is None:
        return dict(segment)

    # 伸ばさないので、内側へ動かす方向だけを採用する
    snapped_start = _choose_start(start, overlapped, speech_start)
    snapped_end = min(end, max((region[1] for region in overlapped), default=end))
    if snapped_end - snapped_start >= MIN_SNAPPED_SEGMENT_SEC:
        return {**segment, "start": snapped_start, "end": snapped_end}

    # 発話区間が短すぎて使えなくても、話し始めが分かれば前の無音は除ける
    if speech_start is not None and end - speech_start >= MIN_SNAPPED_SEGMENT_SEC:
        return {**segment, "start": max(start, speech_start)}
    return dict(segment)


def _choose_start(
    start: float,
    overlapped: Sequence[tuple[float, float]],
    speech_start: Optional[float],
) -> float:
    """発話区間と話し始めの目安から、区間の開始を決める。``start`` より早くはしない。"""
    if speech_start is None:
        return max(start, min(region[0] for region in overlapped))

    # 区間より前から続く発話は前のセリフの残りのことが多いので、
    # 途中で始まる発話が無いときだけ候補にする
    candidates = [
        max(start, region[0])
        for region in overlapped
        if region[0] >= start - REGION_START_TOLERANCE_SEC
    ]
    if not candidates and overlapped:
        candidates = [start]

    nearest = min(candidates, key=lambda c: abs(c - speech_start), default=None)
    if nearest is not None and abs(nearest - speech_start) <= MAX_ONSET_REGION_GAP_SEC:
        return nearest
    return max(start, speech_start)


def _speech_start_of(segment: dict[str, Any]) -> Optional[float]:
    """話し始めの目安を取り出して検証する。無ければ ``None``。

    Raises:
        TypeError: 数値でない場合。
    """
    speech_start = segment.get("speech_start")
    if speech_start is None:
        return None
    if isinstance(speech_start, bool) or not isinstance(speech_start, (int, float)):
        raise TypeError(f"話し始めの時刻が数値ではありません: {speech_start}")
    return float(speech_start)


def _validate_times(segment: dict[str, Any]) -> tuple[float, float]:
    """区間の開始・終了を取り出して検証する。

    Raises:
        TypeError: 時刻が数値でない場合。
        ValueError: 開始が終了より後の場合。
    """
    start, end = segment.get("start"), segment.get("end")
    if isinstance(start, bool) or isinstance(end, bool):
        raise TypeError(f"区間の時刻が数値ではありません: start={start}, end={end}")
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        raise TypeError(f"区間の時刻が数値ではありません: start={start}, end={end}")
    if start > end:
        raise ValueError(f"区間の開始が終了より後です: start={start}, end={end}")
    return float(start), float(end)
