"""whisper.cpp のセグメント時刻を、字幕として使える形に整える。

whisper.cpp は絶対時刻を「実際に処理した窓の位置」から計算するため
（``t0 = seek + タイムスタンプトークン``、崩壊した窓では ``seek`` を30秒丸ごと進める）、
幻聴で窓が崩壊しても時刻が30秒ずつ早くなるようなずれは起きない。

ただし次の2点は通常の経路では保証されていないので、ここで保険をかける。

- 長さゼロのセグメント（``t0 == t1``）… 最小長の保証は VAD を使った経路にしかない
- 時刻の逆行・重なり … 前のセグメントで切り上げる処理は並列実行の経路にしかない
"""

from __future__ import annotations

from typing import Any, Iterable

#: whisper.cpp の時刻の単位（10ミリ秒）を秒へ直すための除数。
CENTISECONDS_PER_SECOND = 100.0

#: 字幕として成立する最小の長さ（秒）。長さゼロの字幕を作らないため。
MIN_SEGMENT_SEC = 0.01


def normalize_segments(
    raw_segments: Iterable[tuple[int, int, str]],
) -> list[dict[str, Any]]:
    """whisper.cpp のセグメントを共通形式へ整える。

    Args:
        raw_segments: ``(t0, t1, text)`` の並び。``t0`` / ``t1`` は
            whisper.cpp の 10ミリ秒単位の時刻。

    Returns:
        ``[{"start": 秒, "end": 秒, "text": 本文}, ...]``。
        本文が空白だけのセグメントは含めない。
    """
    segments: list[dict[str, Any]] = []
    previous_end = 0.0

    for t0, t1, text in raw_segments:
        body = text.strip()
        if not body:
            continue

        start = max(t0 / CENTISECONDS_PER_SECOND, previous_end)
        end = max(t1 / CENTISECONDS_PER_SECOND, start + MIN_SEGMENT_SEC)

        segments.append({"start": start, "end": end, "text": body})
        previous_end = end

    return segments
