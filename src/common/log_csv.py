"""ログCSVの置き場を決めて書き出す。

照合スコア・マッチングスコア・工程の所要時間といった「画面には出さないが
あとで見たい数値」を、リポジトリ直下の ``logs/`` へ毎回上書きで書く。

ログは副産物なので、**書けなくても本処理を止めない**（警告だけ出す）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from src.common.csv_io import write_rows
from src.common.logging import get_logger
from src.config import DEFAULT_LOGS_DIR, LOGS_DIR_ENV

logger = get_logger(__name__)


def resolve_logs_dir() -> Path:
    """ログCSVを置くディレクトリを返す。

    Returns:
        環境変数 :data:`~src.config.LOGS_DIR_ENV` が指すディレクトリ。
        未設定・空文字なら :data:`~src.config.DEFAULT_LOGS_DIR`。
    """
    configured = (os.environ.get(LOGS_DIR_ENV) or "").strip()
    if not configured:
        return DEFAULT_LOGS_DIR
    return Path(configured).expanduser()


def write_log_csv(file_name: str, rows: list[list[str]]) -> Optional[Path]:
    """ログCSVを書き出す（既存ファイルは上書き）。

    Args:
        file_name: :func:`resolve_logs_dir` の下に作るファイル名。
        rows: 1行目にヘッダを含む行のリスト。

    Returns:
        書き出したパス。書けなかった場合は ``None``。
    """
    path = resolve_logs_dir() / file_name
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_rows(path, rows)
    except OSError as e:
        logger.warning(f"ログCSVを書けませんでした ({path}): {e}")
        return None
    logger.info(f"ログCSVを書き出しました: {path}")
    return path
