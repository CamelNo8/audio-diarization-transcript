"""分離ラベル付き文字起こしをログCSVへ書き出す。

文字起こしCSV（:data:`~src.diarization.transcript.CSV_HEADER`）の ``speaker`` 列には
照合が終わったあとの名前しか入らないため、「分離がどこで区切りを間違えたか」と
「照合がどこで人を間違えたか」を分けて測れない。クラスタIDを並べたCSVをここで残す。

行の組み立ては :func:`~src.diarization.transcript.build_rows` が本処理のついでに
行う（クラスタIDは既に計算済みなので、ここで引き直さない）。
"""

from __future__ import annotations

from typing import Optional
from pathlib import Path

from src.common.log_csv import write_log_csv
from src.config import DIARIZATION_TRANSCRIPT_LOG_NAME

#: ログCSVの列。
LOG_HEADER = [
    "start",
    "end",
    "cluster_label",
    "speaker",
    "text",
    "cosine_distance",
    # 話者名がどの照合で決まったか（config.MATCH_METHOD_*）
    "match_method",
    # しきい値を無視して最も近かった登録話者。距離が無い行は空
    "nearest",
]


def write_log(rows: list[list[str]]) -> Optional[Path]:
    """分離ラベル付き文字起こしのログCSVを書き出す（既存ファイルは上書き）。

    Args:
        rows: 1行目に :data:`LOG_HEADER` を含む行のリスト。

    Returns:
        書き出したパス。書けなかった場合は ``None``。
    """
    return write_log_csv(DIARIZATION_TRANSCRIPT_LOG_NAME, rows)
