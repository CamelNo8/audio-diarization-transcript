"""ggml モデルファイルの置き場を決める。

既定ではリポジトリ直下の ``models/`` に置き、無ければ初回に
HuggingFace（ggerganov/whisper.cpp）から取得する（取得は pywhispercpp が行う）。
プロキシやオフラインの環境では、手で置いた場所を環境変数で指せるようにしている。
"""

from __future__ import annotations

import os
from pathlib import Path

from src.config import PROJECT_ROOT

#: ggml モデルの置き場を指す環境変数。
MODEL_DIR_ENV = "WHISPER_CPP_MODEL_DIR"

#: 環境変数が無いときの置き場（リポジトリ直下）。
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


def resolve_model_dir() -> Path:
    """ggml モデルを探す／置くディレクトリを返す。

    Returns:
        :data:`MODEL_DIR_ENV` が指すディレクトリ。未設定・空文字なら
        :data:`DEFAULT_MODEL_DIR`。存在しない場合もパスとして返す
        （ダウンロード時に作られる）。
    """
    configured = (os.environ.get(MODEL_DIR_ENV) or "").strip()
    if not configured:
        return DEFAULT_MODEL_DIR
    return Path(configured).expanduser()
