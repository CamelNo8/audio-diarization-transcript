"""Whisper のモデル指定を whisper.cpp の ggml モデル名へ正規化する。

呼び出し側は品質キー（``large-v3`` 等）・旧バックエンドのリポジトリ指定
（``mlx-community/...`` / ``openai/...``）・ggml ファイルのパスのどれを渡してもよい。
"""

from __future__ import annotations

from src.common.logging import get_logger

logger = get_logger(__name__)

#: 判別に使うサイズ名。
#:
#: 判定は部分一致（``size in lowered``）で先頭から走査するため、
#: **他の候補を部分文字列として含む名前ほど先に置く**こと。
#: 例えば ``distil-large-v3`` は ``large-v3`` を含むので、
#: ``large-v3`` より後ろにあると永久に選ばれない。
#: この並び順はテストで固定している。
WHISPER_SIZES = [
    "distil-large-v3",
    "distil-large-v2",
    "large-v3-turbo",
    "large-v3",
    "large-v2",
    "large-v1",
    "turbo",
    "large",
    "medium",
    "small",
    "base",
    "tiny",
]

#: 判別できない指定に使う ggml モデル名。
DEFAULT_GGML_MODEL = "large-v3"

#: サイズ名 → ggerganov/whisper.cpp が配布する ggml モデル名（f16）。
#:
#: distil 系は ggml モデルが配布されていないため、ここには入れない
#: （:func:`to_ggml_model_name` が警告を出して既定へ落とす）。
_GGML_MODEL = {
    "large-v3-turbo": "large-v3-turbo",
    "turbo": "large-v3-turbo",
    "large-v3": "large-v3",
    "large-v2": "large-v2",
    "large-v1": "large-v1",
    "large": DEFAULT_GGML_MODEL,
    "medium": "medium",
    "small": "small",
    "base": "base",
    "tiny": "tiny",
}

#: モデルファイルの直接指定とみなす拡張子。
_MODEL_FILE_SUFFIX = ".bin"


def to_ggml_model_name(model_id: str) -> str:
    """モデル指定を whisper.cpp の ggml モデル名へ変換する。

    Args:
        model_id: 品質キー、旧バックエンドのリポジトリ指定、
            または ggml モデルファイル（``.bin``）のパス。

    Returns:
        ggml モデル名。``.bin`` の指定はそのまま返す
        （pywhispercpp がファイルとして解決する）。
        判別できない場合は :data:`DEFAULT_GGML_MODEL`。
    """
    if model_id.lower().endswith(_MODEL_FILE_SUFFIX):
        return model_id

    lowered = model_id.lower()
    for size in WHISPER_SIZES:
        if size in lowered:
            if size not in _GGML_MODEL:
                logger.warning(
                    f"whisper.cpp は {size} の ggml モデルを配布していないため "
                    f"{DEFAULT_GGML_MODEL} を使用します。"
                )
                return DEFAULT_GGML_MODEL
            return _GGML_MODEL[size]
    return DEFAULT_GGML_MODEL
