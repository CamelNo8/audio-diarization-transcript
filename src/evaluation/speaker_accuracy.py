"""出力した話者名を正解字幕と突き合わせ、話者の認識率を出す。

修論の評価で使う。本処理（窓口1〜4）からは呼ばない。

使い方::

    uv run python -m src.evaluation.speaker_accuracy 正解字幕.csv \\
        logs/diarization_transcript.csv [--csv 明細.csv]

採点の単位は**正解字幕の1行**。その行と時刻が重なる出力行（ログCSVの1行）の
話者名で採点する。

- 話者欄が空の行は、直前に話者が書かれた行の話者で埋める
  （字幕は前の行と同じ人なら話者名を省くため）
- 効果音・音楽だけの行と、話者が「なし」だけの行は母数から外す
- 正解が1人なら、一番長く重なる出力行の話者で判定する
- 正解が複数人なら、当てた人数 ÷ 正解の人数を得点にする

**厳しめ** は出力そのままで採点し、**ゆるめ** は不明ラベル（``Unknown_NN``）を、
しきい値を無視した最寄りの話者（ログの ``nearest``）に置き換えて採点する。
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from src.common.csv_io import read_dict_rows, write_rows
from src.common.logging import configure_logging, get_logger
from src.common.speaker_names import normalize_speaker_name
from src.common.timecode import colon_ms_to_comma_ms, time_str_to_seconds
from src.config import (
    MATCH_METHOD_CLUSTER,
    MATCH_METHOD_MAJORITY,
    MATCH_METHOD_NONE,
    MATCH_METHOD_OUTLIER,
    MATCH_METHOD_REPRESENTATIVE,
    MATCH_METHOD_SEGMENT,
)
from src.diarization.unknown_labels import is_unidentified
from src.evaluation.subtitle_timing import read_truth_csv
from src.subtitle.sound_effects import is_sound_only

logger = get_logger(__name__)

#: 正解字幕の話者欄で「話者がいない（効果音など）」を表す語。
_NO_SPEAKER = "なし"

#: 正解字幕の話者欄で、複数の話者を区切る文字。
_SPEAKER_SEPARATORS = ("\n", "・")

#: 母数から外した理由。
EXCLUDED_SOUND = "効果音・音楽"
EXCLUDED_NO_SPEAKER = "話者が決まらない"

#: 照合方法を、教授の指示どおりの分類にまとめる。
GROUP_CLUSTER = "クラスタ単位"
GROUP_INDIVIDUAL = "個別"
GROUP_MAJORITY = "多数決"
GROUP_NONE = "重なりなし"
_METHOD_GROUPS = {
    MATCH_METHOD_CLUSTER: GROUP_CLUSTER,
    MATCH_METHOD_REPRESENTATIVE: GROUP_CLUSTER,
    MATCH_METHOD_OUTLIER: GROUP_INDIVIDUAL,
    MATCH_METHOD_SEGMENT: GROUP_INDIVIDUAL,
    MATCH_METHOD_MAJORITY: GROUP_MAJORITY,
    MATCH_METHOD_NONE: GROUP_NONE,
}

#: ログCSVで必要な列。
_REQUIRED_LOG_COLUMNS = ("start", "end", "speaker", "match_method", "nearest")

#: 明細CSVのヘッダ。
DETAIL_HEADER = [
    "開始秒",
    "終了秒",
    "字幕",
    "正解話者",
    "話者欄を埋めた",
    "出力話者",
    "照合方法",
    "最寄り",
    "得点_厳しめ",
    "判定_厳しめ",
    "得点_ゆるめ",
    "判定_ゆるめ",
]


@dataclass(frozen=True)
class TruthLine:
    """採点に使う正解字幕の1行。"""

    start: float
    end: float
    text: str
    #: 正解の話者（「なし」は除いたもの）
    speakers: frozenset
    #: 話者欄が空で、直前の話者で埋めたか
    filled: bool


@dataclass(frozen=True)
class OutputLine:
    """出力（ログCSV ``diarization_transcript.csv``）の1行。"""

    start: float
    end: float
    speaker: str
    match_method: str
    #: しきい値を無視した最寄りの登録話者。無ければ空文字
    nearest: str


@dataclass(frozen=True)
class LineScore:
    """正解字幕1行ぶんの採点結果。

    correct + error + unknown + nameless は 1。出力が無いときだけ 0。
    """

    truth: TruthLine
    correct: float
    error: float
    unknown: float
    #: 時刻の重なる出力行が無かったか（このとき得点はすべて 0）
    no_output: bool
    #: 判定に使った出力行（一番長く重なるもの）の照合方法
    match_method: str
    #: 判定に使った出力の話者名（ゆるめなら置き換え後）
    predicted: tuple
    #: 出力行はあるが話者名が空欄（生成字幕だけで起きる）
    nameless: float = 0.0


def parse_truth_speakers(raw: str) -> frozenset:
    """正解字幕の話者欄を、話者の集まりにする。

    ``ヴェルドラ\\nスライム`` のような改行区切りと、``沢渡・田村`` のような
    中黒区切りの両方を分ける。「なし」（効果音など）は除く。

    Args:
        raw: 話者欄の文字列。

    Returns:
        話者名の集まり。空欄や「なし」だけなら空。
    """
    names = [raw]
    for separator in _SPEAKER_SEPARATORS:
        names = [part for name in names for part in name.split(separator)]
    cleaned = (_normalize_name(name) for name in names)
    return frozenset(name for name in cleaned if name and name != _NO_SPEAKER)


def prepare_truth(
    truth_rows: Sequence[dict[str, Any]],
) -> tuple[list[TruthLine], dict[str, int]]:
    """正解字幕から、採点に使う行を作る。

    Args:
        truth_rows: :func:`~src.evaluation.subtitle_timing.read_truth_csv` の結果。

    Returns:
        ``(採点に使う行, 外した理由ごとの行数)``。
    """
    lines: list[TruthLine] = []
    excluded = {EXCLUDED_SOUND: 0, EXCLUDED_NO_SPEAKER: 0}
    last_speakers: frozenset = frozenset()
    for row in truth_rows:
        raw = row["speaker"]
        speakers = parse_truth_speakers(raw)
        if is_sound_only(row["text"]) or (raw.strip() and not speakers):
            excluded[EXCLUDED_SOUND] += 1
            continue
        filled = not raw.strip()
        if filled:
            speakers = last_speakers
        if not speakers:
            excluded[EXCLUDED_NO_SPEAKER] += 1
            continue
        last_speakers = speakers
        lines.append(TruthLine(row["start"], row["end"], row["text"], speakers, filled))
    return lines, excluded


def read_output_log(path: str | Path) -> list[OutputLine]:
    """ログCSV ``diarization_transcript.csv`` を読む。

    Args:
        path: ログCSVのパス。

    Returns:
        出力行のリスト。

    Raises:
        FileNotFoundError: ファイルが存在しない場合。
        ValueError: 必要な列が無い場合（照合方法の列が無い古いログなど）。
    """
    rows = read_dict_rows(str(path))
    missing = [c for c in _REQUIRED_LOG_COLUMNS if rows and c not in rows[0]]
    if missing:
        raise ValueError(
            f"ログCSVに必要な列がありません: {missing}（ファイル: {path}）。"
            "照合方法の列が無い古いログです。音声を処理し直してください。"
        )
    return [
        OutputLine(
            start=_log_time_to_seconds(row["start"]),
            end=_log_time_to_seconds(row["end"]),
            speaker=_normalize_name(row["speaker"]),
            match_method=row["match_method"],
            nearest=_normalize_name(row["nearest"]),
        )
        for row in rows
    ]


def method_group(match_method: str) -> str:
    """照合方法を、クラスタ単位／個別／多数決／重なりなし のどれかにまとめる。

    Raises:
        ValueError: 知らない照合方法の場合。
    """
    if match_method not in _METHOD_GROUPS:
        raise ValueError(
            f"知らない照合方法です: {match_method!r}（対応: {list(_METHOD_GROUPS)}）"
        )
    return _METHOD_GROUPS[match_method]


def score_line(
    truth: TruthLine, outputs: Sequence[OutputLine], lenient: bool
) -> LineScore:
    """正解字幕1行を採点する。

    Args:
        truth: 正解字幕の1行。
        outputs: 出力行のすべて（重なる行はこの中から探す）。
        lenient: True なら不明ラベルを最寄りの話者に置き換えて採点する。

    Returns:
        採点結果。
    """
    overlaps = [
        (_overlap(truth, output), output)
        for output in outputs
        if _overlap(truth, output) > 0
    ]
    if not overlaps:
        return LineScore(truth, 0.0, 0.0, 0.0, True, MATCH_METHOD_NONE, ())

    longest = max(overlaps, key=lambda item: item[0])[1]
    if len(truth.speakers) == 1:
        predicted = (_label(longest, lenient),)
    else:
        predicted = tuple(dict.fromkeys(_label(o, lenient) for _, o in overlaps))

    hits = len(truth.speakers & set(predicted))
    correct = hits / len(truth.speakers)
    missed = 1.0 - correct
    has_wrong_name = any(
        name and name not in truth.speakers and not is_unidentified(name)
        for name in predicted
    )
    is_nameless = "" in predicted and not any(is_unidentified(n) for n in predicted)
    error = unknown = nameless = 0.0
    if has_wrong_name:
        error = missed
    elif is_nameless:
        nameless = missed
    else:
        unknown = missed
    return LineScore(
        truth, correct, error, unknown, False, longest.match_method, predicted, nameless
    )


def summarize(scores: Sequence[LineScore]) -> dict[str, Any]:
    """採点結果をまとめる。

    Returns:
        ``rows``（行数）、``correct`` / ``error`` / ``unknown`` / ``nameless`` /
        ``no_output``（割合）、``by_method``（分類ごとの誤り・Unknown の行数）、
        ``confusions``（``(正解, 出力)`` ごとの誤りの行数）を持つ辞書。
    """
    rows = len(scores)
    by_method = {
        group: {"error": 0.0, "unknown": 0.0}
        for group in (GROUP_CLUSTER, GROUP_INDIVIDUAL, GROUP_MAJORITY, GROUP_NONE)
    }
    confusions: Counter = Counter()
    for score in scores:
        if score.no_output:
            continue
        group = by_method[method_group(score.match_method)]
        group["error"] += score.error
        group["unknown"] += score.unknown
        if score.error > 0:
            confusions[
                ("・".join(sorted(score.truth.speakers)), "・".join(score.predicted))
            ] += score.error

    def ratio(total: float) -> float:
        return total / rows if rows else 0.0

    return {
        "rows": rows,
        "correct": ratio(sum(s.correct for s in scores)),
        "error": ratio(sum(s.error for s in scores)),
        "unknown": ratio(sum(s.unknown for s in scores)),
        "nameless": ratio(sum(s.nameless for s in scores)),
        "no_output": ratio(sum(1 for s in scores if s.no_output)),
        "by_method": by_method,
        "confusions": dict(confusions),
    }


def build_report(
    truth_rows: Sequence[dict[str, Any]], outputs: Sequence[OutputLine]
) -> list[str]:
    """画面に出す報告の行を作る。"""
    lines, _ = prepare_truth(truth_rows)
    report = [
        *describe_truth(truth_rows),
        "",
        f"{'':<16}{'正解':>8}{'誤り':>8}{'Unknown':>9}{'出力なし':>8}",
    ]
    summaries = {}
    for title, lenient in (("厳しめ", False), ("ゆるめ（最寄り）", True)):
        summary = summarize([score_line(t, outputs, lenient) for t in lines])
        summaries[title] = summary
        report.append(
            f"{title:<16}{format_percent(summary['correct']):>8}"
            f"{format_percent(summary['error']):>8}{format_percent(summary['unknown']):>9}"
            f"{format_percent(summary['no_output']):>8}"
        )
    for title, summary in summaries.items():
        report += ["", f"誤り・Unknown の照合方法別（{title}、行数）"]
        for group, counts in summary["by_method"].items():
            error, unknown = (
                format_count(counts["error"]),
                format_count(counts["unknown"]),
            )
            report.append(f"  {group:<10} 誤り {error:>5}  Unknown {unknown:>5}")
        report.append(f"誤りの内訳（{title}、正解 → 出力）")
        report += describe_confusions(summary)
    return report


def describe_truth(truth_rows: Sequence[dict[str, Any]]) -> list[str]:
    """採点した行・外した行・話者を埋めた行の数を、報告の行にする。"""
    lines, excluded = prepare_truth(truth_rows)
    filled_count = sum(1 for line in lines if line.filled)
    return [
        f"採点した行: {len(lines)} 行（正解字幕 {len(truth_rows)} 行のうち）",
        "  外した行: "
        + " / ".join(f"{reason} {count}" for reason, count in excluded.items()),
        f"  話者欄が空で、直前の話者で埋めた行: {filled_count}",
    ]


def describe_confusions(summary: dict[str, Any]) -> list[str]:
    """誤りの内訳（正解 → 出力）を、多い順の報告の行にする。"""
    confusions = sorted(summary["confusions"].items(), key=lambda kv: -kv[1])
    return [
        f"  {truth} → {predicted}  {format_count(count)}"
        for (truth, predicted), count in confusions
    ] or ["  なし"]


def write_detail_csv(
    path: str | Path,
    truth_rows: Sequence[dict[str, Any]],
    outputs: Sequence[OutputLine],
) -> None:
    """正解字幕1行ごとの採点の明細を CSV に書き出す。"""
    lines, _ = prepare_truth(truth_rows)
    rows: list[list[str]] = [list(DETAIL_HEADER)]
    for line in lines:
        strict = score_line(line, outputs, lenient=False)
        lenient = score_line(line, outputs, lenient=True)
        nearest = _longest_output(line, outputs)
        rows.append(
            [
                f"{line.start:.3f}",
                f"{line.end:.3f}",
                line.text,
                "・".join(sorted(line.speakers)),
                "yes" if line.filled else "no",
                "・".join(strict.predicted),
                strict.match_method,
                nearest.nearest if nearest is not None else "",
                format_count(strict.correct),
                verdict(strict),
                format_count(lenient.correct),
                verdict(lenient),
            ]
        )
    write_rows(Path(path), rows)


def _normalize_name(name: str) -> str:
    """話者名の文字の表し方をそろえる。

    声紋DBのファイル名から付いた話者名は、Mac で作ると「ウ＋濁点」のように
    濁点が分かれた形（NFD）になり、正解字幕の「ヴ」と文字列が一致しない。
    """
    return normalize_speaker_name(name.strip())


def _label(output: OutputLine, lenient: bool) -> str:
    """採点に使う話者名。ゆるめなら不明ラベルを最寄りの話者に置き換える。"""
    if lenient and is_unidentified(output.speaker) and output.nearest:
        return output.nearest
    return output.speaker


def _overlap(truth: TruthLine, output: OutputLine) -> float:
    """2つの区間が重なる長さ（秒）。重ならなければ 0 以下。"""
    return min(truth.end, output.end) - max(truth.start, output.start)


def _longest_output(
    truth: TruthLine, outputs: Sequence[OutputLine]
) -> Optional[OutputLine]:
    """一番長く重なる出力行。重なりが無ければ ``None``。"""
    overlapping = [o for o in outputs if _overlap(truth, o) > 0]
    if not overlapping:
        return None
    return max(overlapping, key=lambda o: _overlap(truth, o))


def verdict(score: LineScore) -> str:
    """明細に出す判定の言葉。"""
    if score.no_output:
        return "出力なし"
    if score.correct == 1.0:
        return "正解"
    if score.correct > 0:
        return "一部正解"
    if score.error > 0:
        return "誤り"
    return "名前なし" if score.nameless > 0 else "Unknown"


def _log_time_to_seconds(time_str: str) -> float:
    """ログの時刻 ``HH:MM:SS:mmm`` を秒にする。"""
    return time_str_to_seconds(colon_ms_to_comma_ms(time_str))


def format_percent(value: float) -> str:
    """割合を表示用のパーセントにする。"""
    return f"{value * 100:.1f}%"


def format_count(value: float) -> str:
    """行数を表示用にする。複数話者の行で 0.5 などの端数が出る。"""
    return f"{value:g}"


def main(argv: list[str] | None = None) -> int:
    """CLI エントリポイント。

    Args:
        argv: コマンドライン引数（プログラム名を除く）。省略時は ``sys.argv``。

    Returns:
        終了コード。採点できる行が1つも無ければ 1。
    """
    configure_logging()
    parser = argparse.ArgumentParser(
        description="出力した話者名を正解字幕と突き合わせ、話者の認識率を出す。"
    )
    parser.add_argument("truth_csv", help="正解字幕CSVのパス")
    parser.add_argument(
        "log_csv", help="ログCSV（logs/diarization_transcript.csv）のパス"
    )
    parser.add_argument(
        "--csv", dest="detail_csv", help="正解1行ごとの明細を書き出すCSVのパス（任意）"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    truth_rows = read_truth_csv(args.truth_csv)
    outputs = read_output_log(args.log_csv)
    for line in build_report(truth_rows, outputs):
        logger.info(line)

    if args.detail_csv:
        write_detail_csv(args.detail_csv, truth_rows, outputs)
        logger.info(f"明細を書き出しました: {args.detail_csv}")
    lines, _ = prepare_truth(truth_rows)
    return 0 if lines else 1


if __name__ == "__main__":
    sys.exit(main())
