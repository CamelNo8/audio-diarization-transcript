"""字幕マッチングの結果をログCSVへ書き出す。

マッチング（:mod:`src.matching`）のやり直しはしない。
WLIS が採用した対応ペアを、持っている値のまま並べるだけ。

- ``subtitle_matching.csv`` … 1行 = 採用された1ペア
"""

from __future__ import annotations

from typing import Any, Optional

from src.common.log_csv import write_log_csv
from src.config import SUBTITLE_MATCHING_LOG_NAME

#: ``subtitle_matching.csv`` のヘッダ。
MATCHING_HEADER = [
    "similarity",
    "script_text",
    "stt_text",
    "stt_start",
    "stt_end",
    "script_ngram_n",
]

#: 類似度・時刻を文字列にするときの小数点以下の桁数。
_VALUE_DIGITS = 3


def write_log(matched_pairs: list[dict[str, Any]]) -> None:
    """採用された対応ペアのログCSVを書き出す。

    Args:
        matched_pairs: :func:`~src.subtitle.alignment.process_final_results`
            が返したペアのリスト。
    """
    write_log_csv(SUBTITLE_MATCHING_LOG_NAME, _rows(matched_pairs))


def _rows(matched_pairs: list[dict[str, Any]]) -> list[list[str]]:
    """CSV の行を作る。"""
    rows = [list(MATCHING_HEADER)]
    for pair in matched_pairs:
        script_ng = pair["script_ng"]
        stt_ng = pair["stt_ng"]
        rows.append(
            [
                _format_value(pair["similarity"]),
                script_ng["text"],
                stt_ng["text"],
                _format_value(stt_ng.get("start_time")),
                _format_value(stt_ng.get("end_time")),
                str(script_ng["n"]),
            ]
        )
    return rows


def _format_value(value: Optional[float]) -> str:
    """数値を CSV 用の文字列にする。``None`` は空文字。"""
    if value is None:
        return ""
    return f"{round(float(value), _VALUE_DIGITS):g}"
