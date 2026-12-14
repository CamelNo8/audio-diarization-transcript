"""文字起こしの公開 API（whisper.cpp / pywhispercpp）。

macOS・Linux(CUDA)・Windows をこの1実装で見る。GPU の使い分けは whisper.cpp 側が
行う（Metal / CUDA があれば使い、無ければ CPU に落ちる）ので、呼び出し側は
デバイスを意識しない。

戻り値は ``{"segments": [{"start", "end", "text"}, ...]}``。話し始めの目安が
分かるセグメントには ``"speech_start"`` も付く
（:mod:`src.whisper_backends.token_timing`）。時刻の秒換算と
逆行・長さゼロの手当ては :mod:`src.whisper_backends.segments` に任せる。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.logging import get_logger
from src.config import (
    DEFAULT_WHISPER_MODEL,
    WHISPER_CPP_BEST_OF,
    WHISPER_CPP_DECODE_PARAMS,
    WHISPER_CPP_SAMPLING_STRATEGY,
)
from src.whisper_backends.model_files import resolve_model_dir
from src.whisper_backends.model_ids import to_ggml_model_name
from src.whisper_backends.segments import normalize_segments
from src.whisper_backends.token_timing import dtw_context_params, read_speech_starts

logger = get_logger(__name__)

#: モデルの読み込み（数GBの ggml 読み込み）が重いため ggml モデル名でキャッシュする。
_MODEL_CACHE: dict[str, Any] = {}

#: pywhispercpp を import できないときの案内。
#:
#: 「未導入」と「導入済みだが共有ライブラリを読めない」を取り違えないよう、
#: 元の例外メッセージを必ず添える（CUDA ソースビルドで rpath が
#: 一時ディレクトリを指すと ``libwhisper.so.1`` が見つからず後者になる）。
_INSTALL_HINT = (
    "pywhispercpp を読み込めません: {reason}\n"
    "未導入なら `uv pip install pywhispercpp`、"
    "共有ライブラリが見つからない場合は README の CUDA ビルド手順を参照してください。"
)


def transcribe_full(
    audio_path: Path,
    model_id: str = DEFAULT_WHISPER_MODEL,
    language: str = "ja",
) -> dict[str, Any]:
    """音声全体を文字起こしする。

    Args:
        audio_path: 音声ファイルのパス（16kHz モノラル WAV を想定）。
        model_id: 品質キー（``large-v3`` 等）、旧バックエンドのリポジトリ指定、
            または ggml モデルファイル（``.bin``）のパス。
        language: 言語コード（例: ``ja``）。

    Returns:
        ``{"segments": [{"start", "end", "text"}, ...]}``。話し始めの目安が
        分かるセグメントには ``"speech_start"``（秒）も付く。

    Raises:
        ImportError: pywhispercpp が導入されていない場合。
    """
    ggml_model = to_ggml_model_name(model_id)
    model = _get_model(ggml_model)

    logger.info(f"Running whisper.cpp transcription ({ggml_model})...")
    raw_segments = model.transcribe(str(audio_path), language=language)

    return {
        "segments": normalize_segments(
            ((segment.t0, segment.t1, segment.text) for segment in raw_segments),
            speech_starts=read_speech_starts(model, len(raw_segments)),
        )
    }


def _get_model(ggml_model: str) -> Any:
    """キャッシュ済みのモデルを返す。無ければ読み込んでキャッシュする。

    Args:
        ggml_model: ggml モデル名、またはモデルファイルのパス。

    Returns:
        pywhispercpp の ``Model``。

    Raises:
        ImportError: pywhispercpp が導入されていない場合。
    """
    model = _MODEL_CACHE.get(ggml_model)
    if model is not None:
        return model

    try:
        from pywhispercpp.model import Model  # 遅延インポート（読み込みが重い）
    except ImportError as e:
        raise ImportError(_INSTALL_HINT.format(reason=e)) from e

    models_dir = resolve_model_dir()
    logger.info(f"Loading whisper.cpp model ({ggml_model}, models_dir={models_dir})...")
    model = Model(
        ggml_model,
        models_dir=str(models_dir),
        params_sampling_strategy=WHISPER_CPP_SAMPLING_STRATEGY,
        context_params={"use_gpu": True, **dtw_context_params(ggml_model)},
        greedy={"best_of": WHISPER_CPP_BEST_OF},
        **WHISPER_CPP_DECODE_PARAMS,
    )
    _MODEL_CACHE[ggml_model] = model
    return model
