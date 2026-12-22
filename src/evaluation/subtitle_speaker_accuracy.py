"""生成字幕の話者名を正解字幕と突き合わせ、正解率を出す。

修論の評価で使う。本処理（窓口1〜4）からは呼ばない。

使い方::

    uv run python -m src.evaluation.subtitle_speaker_accuracy 正解字幕.csv \\
        対応表.csv [--csv 明細.csv]

生成字幕は SRT ではなく、その元の**対応表 CSV** を読む。SRT は「直前と同じ話者」と
「話者名が空欄」のどちらも名前を省くので、区別できないため。

採点のしかたは音声認識の採点（:mod:`src.evaluation.speaker_accuracy`）の厳しめと
同じ。対応する音声認識が無く話者名が空欄の行は「名前なし」に数える。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

from src.common.csv_io import write_rows
from src.common.logging import configure_logging, get_logger
from src.common.speaker_names import normalize_speaker_name
from src.common.timecode import time_str_to_seconds
from src.config import MATCH_METHOD_NONE
from src.evaluation.speaker_accuracy import (
    OutputLine,
    describe_confusions,
    describe_truth,
    format_count,
    format_percent,
    prepare_truth,
    score_line,
    summarize,
    verdict,
)
from src.evaluation.subtitle_timing import read_truth_csv
from src.subtitle_gen import load_subtitle_data

logger = get_logger(__name__)

#: 明細CSVのヘッダ。
DETAIL_HEADER = [
    "開始秒",
    "終了秒",
    "字幕",
    "正解話者",
    "話者欄を埋めた",
    "生成字幕の話者",
    "得点",
    "判定",
]


def read_subtitle_lines(path: str | Path) -> list[OutputLine]:
    """対応表 CSV から、字幕になる行だけを読む。

    Args:
        path: 対応表 CSV のパス。

    Returns:
        生成字幕の行のリスト。話者名が空欄の行も含む。対応表に無い照合方法は
        「なし」、最寄りの話者は空文字にする。

    Raises:
        FileNotFoundError: ファイルが存在しない場合。
        ValueError: 字幕にできる行が1つも無い場合。
    """
    # load_subtitle_data は失敗を空リストで返すので、ここで見分ける
    if not Path(path).exists():
        raise FileNotFoundError(f"対応表 CSV が見つかりません: {path}")
    rows = load_subtitle_data(str(path))
    if not rows:
        raise ValueError(
            f"字幕にできる行がありません: {path}。"
            "Step 2 の対応表 CSV を指定してください。"
        )
    return [
        OutputLine(
            start=time_str_to_seconds(row["start_time"]),
            end=time_str_to_seconds(row["end_time"]),
            speaker=normalize_speaker_name(row["speaker"].strip()),
            match_method=MATCH_METHOD_NONE,
            nearest="",
        )
        for row in rows
    ]


def build_report(
    truth_rows: Sequence[dict[str, Any]], subtitles: Sequence[OutputLine]
) -> list[str]:
    """画面に出す報告の行を作る。"""
    lines, _ = prepare_truth(truth_rows)
    summary = summarize([score_line(t, subtitles, lenient=False) for t in lines])
    columns = ("correct", "error", "unknown", "nameless", "no_output")
    return [
        *describe_truth(truth_rows),
        "",
        f"{'':<16}{'正解':>8}{'誤り':>8}{'Unknown':>9}{'名前なし':>8}{'出力なし':>8}",
        f"{'厳しめ':<16}"
        + "".join(f"{format_percent(summary[c]):>9}" for c in columns),
        "",
        "誤りの内訳（正解 → 生成字幕）",
        *describe_confusions(summary),
    ]


def write_detail_csv(
    path: str | Path,
    truth_rows: Sequence[dict[str, Any]],
    subtitles: Sequence[OutputLine],
) -> None:
    """正解字幕1行ごとの採点の明細を CSV に書き出す。"""
    lines, _ = prepare_truth(truth_rows)
    rows: list[list[str]] = [list(DETAIL_HEADER)]
    for line in lines:
        score = score_line(line, subtitles, lenient=False)
        rows.append(
            [
                f"{line.start:.3f}",
                f"{line.end:.3f}",
                line.text,
                "・".join(sorted(line.speakers)),
                "yes" if line.filled else "no",
                "・".join(score.predicted),
                format_count(score.correct),
                verdict(score),
            ]
        )
    write_rows(Path(path), rows)


def main(argv: list[str] | None = None) -> int:
    """CLI エントリポイント。

    Args:
        argv: コマンドライン引数（プログラム名を除く）。省略時は ``sys.argv``。

    Returns:
        終了コード。採点できる行が1つも無ければ 1。
    """
    configure_logging()
    parser = argparse.ArgumentParser(
        description="生成字幕の話者名を正解字幕と突き合わせ、正解率を出す。"
    )
    parser.add_argument("truth_csv", help="正解字幕CSVのパス")
    parser.add_argument("mapping_csv", help="生成字幕の元になった対応表CSVのパス")
    parser.add_argument(
        "--csv", dest="detail_csv", help="正解1行ごとの明細を書き出すCSVのパス（任意）"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    truth_rows = read_truth_csv(args.truth_csv)
    subtitles = read_subtitle_lines(args.mapping_csv)
    for line in build_report(truth_rows, subtitles):
        logger.info(line)

    if args.detail_csv:
        write_detail_csv(args.detail_csv, truth_rows, subtitles)
        logger.info(f"明細を書き出しました: {args.detail_csv}")
    lines, _ = prepare_truth(truth_rows)
    return 0 if lines else 1


if __name__ == "__main__":
    sys.exit(main())
