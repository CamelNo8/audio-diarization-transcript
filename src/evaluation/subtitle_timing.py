"""生成した字幕と正解字幕を突き合わせ、時刻のずれを数値にする。

修論の評価で改善前後を比べるために使う。本処理（窓口1〜4）からは呼ばない。

使い方::

    uv run python -m src.evaluation.subtitle_timing 字幕.srt 正解字幕.csv
    uv run python -m src.evaluation.subtitle_timing 字幕.srt 正解字幕.csv --csv 結果.csv

正解字幕CSVは ``開始時刻`` / ``終了時刻`` / ``字幕`` 列を持つもの（``話者`` 列は任意）。

**SRT の読み込みは :func:`~src.subtitle.loader.load_stt_from_srt` を使わない。**
あちらは長さ0や反復テキストの区間を捨てるが、ここではその不具合そのものを
数えたいため、捨てずに全部読む。
"""

from __future__ import annotations

import argparse
import csv
import difflib
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.common.csv_io import read_dict_rows
from src.common.logging import configure_logging, get_logger
from src.common.timecode import time_str_to_seconds

logger = get_logger(__name__)

#: 対応付けを探す時間の幅（秒）。同じ短い文が何度も出る素材で、
#: 遠い位置の同じ文に誤って対応付かないようにする。
DEFAULT_WINDOW_SEC = 15.0

#: 対応付けに使う本文の最小文字数。短い文は偶然一致しやすい。
DEFAULT_MIN_CHARS = 6

#: 対応付けと認める文字の一致率（0〜1）。
DEFAULT_MIN_RATIO = 0.72

#: 「ずれていない」とみなす幅（秒）。
HALF_SEC = 0.5

#: 1文字あたりの表示時間がこれを超え、かつ :data:`LONG_CUE_MIN_SEC` より長い字幕は
#: 無音やBGMを抱え込んでいる疑いがある。
LONG_CUE_SEC_PER_CHAR = 0.6
LONG_CUE_MIN_SEC = 4.0

#: 正解字幕CSVの列名。
_TRUTH_START_COLUMN = "開始時刻"
_TRUTH_END_COLUMN = "終了時刻"
_TRUTH_TEXT_COLUMN = "字幕"
_TRUTH_SPEAKER_COLUMN = "話者"

#: 字幕の時刻行（``00:00:01,000 --> 00:00:03,000``）。
_TIME_LINE_RE = re.compile(r"([\d:,.]+)\s*-->\s*([\d:,.]+)")

#: 話者名の括弧・効果音の角括弧・心の声の山括弧。
_ANNOTATION_RE = re.compile(r"\([^)]*\)|（[^）]*）|\[[^\]]*\]|［[^］]*］|[<>＜＞]")

#: 比較の邪魔になる記号と空白。
_NOISE_RE = re.compile(r"[\s　!?！？。、,，.．・…〜~「」『』♬♪〜ー—–\-]")


def read_srt_cues(path: str | Path) -> list[dict[str, Any]]:
    """字幕SRTを読み、``start`` / ``end`` / ``text`` の辞書のリストを返す。

    Args:
        path: 字幕SRTのパス。

    Returns:
        ファイルに書かれた順の字幕。長さ0の字幕も捨てずに含める。

    Raises:
        FileNotFoundError: ファイルが存在しない場合。
    """
    body = Path(path).read_text(encoding="utf-8").strip()
    if not body:
        return []

    cues = []
    for block in body.split("\n\n"):
        cue = _parse_cue(block)
        if cue is not None:
            cues.append(cue)
    return cues


def _parse_cue(block: str) -> Optional[dict[str, Any]]:
    """SRT の1ブロックを辞書にする。時刻行が無いブロックは ``None``。"""
    lines = [line for line in block.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    matched = _TIME_LINE_RE.search(lines[1])
    if matched is None:
        return None
    return {
        "start": time_str_to_seconds(matched.group(1)),
        "end": time_str_to_seconds(matched.group(2)),
        "text": " ".join(lines[2:]).strip(),
    }


def read_truth_csv(path: str | Path) -> list[dict[str, Any]]:
    """正解字幕CSVを読み、``start`` / ``end`` / ``text`` / ``speaker`` を返す。

    Args:
        path: 正解字幕CSVのパス。

    Returns:
        時刻と本文がそろっている行だけのリスト。

    Raises:
        FileNotFoundError: ファイルが存在しない場合。
        ValueError: 必要な列が無い場合。
    """
    rows = list(read_dict_rows(str(path)))
    if rows and _TRUTH_START_COLUMN not in rows[0]:
        raise ValueError(
            f"正解字幕CSVに必要な列が見つかりません: "
            f"{_TRUTH_START_COLUMN} / {_TRUTH_END_COLUMN} / {_TRUTH_TEXT_COLUMN}"
            f"（実際の列: {list(rows[0])}）"
        )

    truth = []
    for row in rows:
        start = (row.get(_TRUTH_START_COLUMN) or "").strip()
        end = (row.get(_TRUTH_END_COLUMN) or "").strip()
        text = (row.get(_TRUTH_TEXT_COLUMN) or "").strip()
        if not start or not end or not text:
            continue
        truth.append(
            {
                "start": time_str_to_seconds(start),
                "end": time_str_to_seconds(end),
                "text": text,
                "speaker": (row.get(_TRUTH_SPEAKER_COLUMN) or "").strip(),
            }
        )
    return truth


def normalize_subtitle_text(text: str) -> str:
    """比較用に本文をそろえる。話者名・効果音・記号・空白を落とす。

    Args:
        text: 字幕の本文。

    Returns:
        比較に使う文字列。比較材料が無ければ空文字。
    """
    return _NOISE_RE.sub("", _ANNOTATION_RE.sub("", text))


def measure_offsets(
    cues: Sequence[dict[str, Any]],
    truth: Sequence[dict[str, Any]],
    window_sec: float = DEFAULT_WINDOW_SEC,
    min_chars: int = DEFAULT_MIN_CHARS,
    min_ratio: float = DEFAULT_MIN_RATIO,
) -> list[dict[str, Any]]:
    """生成字幕と正解字幕を文字で対応付け、時刻の差を測る。

    ``window_sec`` の中で最も文字が似ている正解字幕を相手に選ぶ。時間の幅を
    区切るのは、「成功しました」のように何度も出る文が遠い位置の同じ文に
    対応付いてしまうのを防ぐため。

    Args:
        cues: 生成字幕（:func:`read_srt_cues` の戻り値）。
        truth: 正解字幕（:func:`read_truth_csv` の戻り値）。
        window_sec: 対応付けを探す時間の幅（秒）。
        min_chars: 対応付けに使う本文の最小文字数。
        min_ratio: 対応付けと認める文字の一致率。

    Returns:
        対応付いた字幕ごとの辞書。``start_offset`` と ``end_offset`` は
        「生成 − 正解」の秒数で、負なら生成字幕のほうが早い。
    """
    normalized_truth = [(t, normalize_subtitle_text(t["text"])) for t in truth]

    offsets = []
    for cue in cues:
        normalized = normalize_subtitle_text(cue["text"])
        if len(normalized) < min_chars:
            continue
        best = _best_match(cue, normalized, normalized_truth, window_sec, min_ratio)
        if best is None:
            continue
        matched, ratio = best
        offsets.append(
            {
                "start": cue["start"],
                "end": cue["end"],
                "text": cue["text"],
                "truth_text": matched["text"],
                "truth_start": matched["start"],
                "ratio": ratio,
                "start_offset": cue["start"] - matched["start"],
                "end_offset": cue["end"] - matched["end"],
            }
        )
    return offsets


def _best_match(
    cue: dict[str, Any],
    normalized: str,
    normalized_truth: Sequence[tuple[dict[str, Any], str]],
    window_sec: float,
    min_ratio: float,
) -> Optional[tuple[dict[str, Any], float]]:
    """時間の幅の中で最も文字が似ている正解字幕と、その一致率を返す。"""
    best_row: Optional[dict[str, Any]] = None
    best_ratio = 0.0
    for row, row_normalized in normalized_truth:
        if not row_normalized:
            continue
        if abs(row["start"] - cue["start"]) > window_sec:
            continue
        ratio = difflib.SequenceMatcher(None, normalized, row_normalized).ratio()
        if ratio > best_ratio:
            best_ratio, best_row = ratio, row
    if best_row is None or best_ratio < min_ratio:
        return None
    return best_row, best_ratio


def summarize_offsets(offsets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """ずれの統計を1つの辞書にまとめる。

    Args:
        offsets: :func:`measure_offsets` の戻り値。

    Returns:
        件数・中央値・平均・標準偏差・±0.5秒以内の件数・早い/遅いの件数。
        1件も無い場合、統計値は ``None``。
    """
    if not offsets:
        return {
            "count": 0,
            "start_median": None,
            "start_mean": None,
            "start_stdev": None,
            "end_median": None,
            "within_half_sec": 0,
            "early": 0,
            "late": 0,
        }

    starts = [o["start_offset"] for o in offsets]
    ends = [o["end_offset"] for o in offsets]
    return {
        "count": len(offsets),
        "start_median": statistics.median(starts),
        "start_mean": statistics.mean(starts),
        "start_stdev": statistics.pstdev(starts),
        "end_median": statistics.median(ends),
        "within_half_sec": sum(1 for s in starts if abs(s) <= HALF_SEC),
        "early": sum(1 for s in starts if s < -HALF_SEC),
        "late": sum(1 for s in starts if s > HALF_SEC),
    }


def find_zero_length_cues(cues: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """長さが 0 以下の字幕を返す（画面に出ないため不具合）。"""
    return [cue for cue in cues if cue["end"] - cue["start"] <= 0]


def find_long_cues(
    cues: Sequence[dict[str, Any]],
    sec_per_char: float = LONG_CUE_SEC_PER_CHAR,
    min_sec: float = LONG_CUE_MIN_SEC,
) -> list[dict[str, Any]]:
    """1文字あたりの表示時間が長すぎる字幕を返す。

    無音やBGMを区間に抱え込んでいる疑いがあるもの（例: 27秒間「平和だな」）。

    Args:
        cues: 生成字幕。
        sec_per_char: 1文字あたりの表示時間の上限（秒）。
        min_sec: この長さ以下の字幕は短いので対象にしない（秒）。

    Returns:
        条件に当てはまる字幕のリスト。
    """
    long_cues = []
    for cue in cues:
        normalized = normalize_subtitle_text(cue["text"])
        duration_sec = cue["end"] - cue["start"]
        if not normalized or duration_sec <= min_sec:
            continue
        if duration_sec / len(normalized) > sec_per_char:
            long_cues.append(cue)
    return long_cues


def build_report(
    cues: Sequence[dict[str, Any]], truth: Sequence[dict[str, Any]]
) -> list[str]:
    """人が読む形のレポート行を組み立てる。

    Args:
        cues: 生成字幕。
        truth: 正解字幕。

    Returns:
        1要素 = 1行の文字列。
    """
    offsets = measure_offsets(cues, truth)
    summary = summarize_offsets(offsets)

    lines = [
        f"字幕 {len(cues)}件 / 正解字幕 {len(truth)}件 / "
        f"対応付いた {summary['count']}件",
    ]
    if summary["count"] == 0:
        lines.append("対応付いた字幕がありません。正解字幕の中身を確認してください。")
        return lines

    lines += [
        "",
        "【開始時刻のずれ】（生成 − 正解。負なら字幕のほうが早い）",
        f"  中央値 {summary['start_median']:+.2f}秒 / "
        f"平均 {summary['start_mean']:+.2f}秒 / "
        f"ばらつき {summary['start_stdev']:.2f}秒",
        f"  ±0.5秒以内 {summary['within_half_sec']}件 "
        f"({summary['within_half_sec'] / summary['count'] * 100:.0f}%) / "
        f"早すぎ {summary['early']}件 / 遅れ {summary['late']}件",
        f"  終了時刻のずれ 中央値 {summary['end_median']:+.2f}秒",
    ]

    zero_cues = find_zero_length_cues(cues)
    long_cues = find_long_cues(cues)
    lines += [
        "",
        f"【長さ0の字幕】{len(zero_cues)}件（画面に出ない）",
    ]
    lines += [f"  {_cue_line(cue)}" for cue in zero_cues]
    lines += [
        "",
        f"【表示が長すぎる字幕】{len(long_cues)}件（無音やBGMを抱えている疑い）",
    ]
    lines += [f"  {_cue_line(cue)}" for cue in long_cues]
    return lines


def _cue_line(cue: dict[str, Any]) -> str:
    """1件の字幕を1行の文字列にする。"""
    duration_sec = cue["end"] - cue["start"]
    return (
        f"{cue['start']:8.2f}〜{cue['end']:8.2f}秒 "
        f"({duration_sec:6.2f}秒) {cue['text'][:40]}"
    )


#: ずれの一覧CSVの列。
OFFSETS_CSV_HEADER = [
    "start",
    "end",
    "start_offset",
    "end_offset",
    "ratio",
    "subtitle_text",
    "truth_text",
]


def write_offsets_csv(path: str | Path, offsets: Sequence[dict[str, Any]]) -> None:
    """ずれの一覧をCSVに書き出す（表計算で並べ替えて見るため）。

    Args:
        path: 出力先のパス。
        offsets: :func:`measure_offsets` の戻り値。

    Raises:
        OSError: 書き込みに失敗した場合。
    """
    with open(path, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(OFFSETS_CSV_HEADER)
        for offset in offsets:
            writer.writerow(
                [
                    f"{offset['start']:.3f}",
                    f"{offset['end']:.3f}",
                    f"{offset['start_offset']:.3f}",
                    f"{offset['end_offset']:.3f}",
                    f"{offset['ratio']:.3f}",
                    offset["text"],
                    offset["truth_text"],
                ]
            )


def main(argv: list[str] | None = None) -> int:
    """CLI エントリポイント。

    Args:
        argv: コマンドライン引数（プログラム名を除く）。省略時は ``sys.argv``。

    Returns:
        終了コード。対応付いた字幕が1件も無ければ 1。
    """
    configure_logging()
    parser = argparse.ArgumentParser(
        description="生成した字幕と正解字幕を突き合わせ、時刻のずれを測る。"
    )
    parser.add_argument("subtitles_srt", help="生成した字幕SRTのパス")
    parser.add_argument("truth_csv", help="正解字幕CSVのパス")
    parser.add_argument(
        "--csv", dest="offsets_csv", help="ずれの一覧を書き出すCSVのパス（任意）"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    cues = read_srt_cues(args.subtitles_srt)
    truth = read_truth_csv(args.truth_csv)
    for line in build_report(cues, truth):
        logger.info(line)

    offsets = measure_offsets(cues, truth)
    if args.offsets_csv:
        write_offsets_csv(args.offsets_csv, offsets)
        logger.info(f"ずれの一覧を書き出しました: {args.offsets_csv}")
    return 0 if offsets else 1


if __name__ == "__main__":
    sys.exit(main())
