"""文字起こしの区間を、話者分離が見つけた発話区間の内側へ詰める。

whisper.cpp は区間の端に前後の無音やBGMを抱え込むことがある（15分素材で
「60.00〜87.58秒に『平和だな』4文字だけ」のような区間が出る）。話者分離は
人が話している区間だけを返すので、端の時刻はそちらのほうが正確。

**縮めるだけで伸ばさない。** 話者分離が小さい声を取りこぼしたときに、
聞こえていない所へ字幕を広げてしまわないため。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from src.config import MIN_SNAPPED_SEGMENT_SEC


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

    重なる発話区間が無い区間、詰めると :data:`MIN_SNAPPED_SEGMENT_SEC` より
    短くなる区間は、元の時刻のまま返す。

    Args:
        segments: ``{"start": 秒, "end": 秒, ...}`` の並び。書き換えない。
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
    if not overlapped:
        return dict(segment)

    # 伸ばさないので、内側へ動かす方向だけを採用する
    snapped_start = max(start, min(region[0] for region in overlapped))
    snapped_end = min(end, max(region[1] for region in overlapped))
    if snapped_end - snapped_start < MIN_SNAPPED_SEGMENT_SEC:
        return dict(segment)

    return {**segment, "start": snapped_start, "end": snapped_end}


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
