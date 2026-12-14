"""whisper.cpp の DTW から、各区間の話し始めの時刻を取り出す。

区間の時刻（``t0``）は前の無音やBGMを抱え込むことがある（声が49秒付近にある
叫び声が 30.00 秒開始になる等）。DTW はモデルが音のどこに注目したかから
単語ごとの時刻を割り出すので、話し始めの目安として使える。

pywhispercpp はこの時刻を公開 API で返さないため、同梱の低水準モジュール
``_pywhispercpp`` から直接読む。
"""

from __future__ import annotations

from typing import Any, Optional

#: ggml モデル名 → DTW に使う設定の名前（``whisper_alignment_heads_preset``）。
_DTW_PRESET_NAMES = {
    "large-v3-turbo": "WHISPER_AHEADS_LARGE_V3_TURBO",
    "large-v3": "WHISPER_AHEADS_LARGE_V3",
    "large-v2": "WHISPER_AHEADS_LARGE_V2",
    "large-v1": "WHISPER_AHEADS_LARGE_V1",
    "medium": "WHISPER_AHEADS_MEDIUM",
    "small": "WHISPER_AHEADS_SMALL",
    "base": "WHISPER_AHEADS_BASE",
    "tiny": "WHISPER_AHEADS_TINY",
}


def dtw_context_params(ggml_model: str) -> dict[str, Any]:
    """DTW を有効にするための、モデル読み込み時の設定を返す。

    Args:
        ggml_model: ggml モデル名、またはモデルファイルのパス。

    Returns:
        ``context_params`` に足す設定。モデルの種類が分からない場合
        （ファイルの直接指定など）は空の辞書（DTW を使わない）。
    """
    preset_name = _DTW_PRESET_NAMES.get(ggml_model)
    if preset_name is None:
        return {}

    import _pywhispercpp as whisper_cpp  # 遅延インポート（読み込みが重い）

    return {
        "dtw_token_timestamps": True,
        "dtw_aheads_preset": getattr(
            whisper_cpp.whisper_alignment_heads_preset, preset_name
        ),
        # flash_attn が有効だと whisper.cpp 側で DTW が無効にされる
        "flash_attn": False,
    }


def read_speech_starts(model: Any, segment_count: int) -> list[Optional[int]]:
    """直前の文字起こしの各区間について、話し始めの時刻を返す。

    Args:
        model: 文字起こしを終えた pywhispercpp の ``Model``。
        segment_count: ``Model.transcribe`` が返した区間の件数。

    Returns:
        区間ごとの、最初の単語の時刻（10ミリ秒単位）。分からない区間は ``None``。
        件数が食い違うと別の区間の時刻を付けてしまうので、その場合は全て ``None``。
    """
    context = getattr(model, "_ctx", None)
    if context is None:
        return [None] * segment_count

    import _pywhispercpp as whisper_cpp

    if whisper_cpp.whisper_full_n_segments(context) != segment_count:
        return [None] * segment_count
    return [
        _first_word_time(whisper_cpp, context, index) for index in range(segment_count)
    ]


def _first_word_time(whisper_cpp: Any, context: Any, index: int) -> Optional[int]:
    """1区間の、最初の単語の DTW 時刻を返す。求まっていなければ ``None``。"""
    first_control_token = whisper_cpp.whisper_token_eot(context)
    for position in range(whisper_cpp.whisper_full_n_tokens(context, index)):
        token = whisper_cpp.whisper_full_get_token_data(context, index, position)
        if token.id >= first_control_token:
            continue
        # whisper.cpp は求まっていない時刻を -1 で表す
        return token.t_dtw if token.t_dtw >= 0 else None
    return None
