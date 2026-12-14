"""単語ごとの時刻から話し始めを取り出す処理（src/whisper_backends/token_timing.py）。

whisper.cpp 本体（``_pywhispercpp``）だけを偽物に差し替える。
"""

import sys
import types

import pytest

from src.whisper_backends.token_timing import dtw_context_params, read_speech_starts

#: この番号以上は本文ではない制御用トークン。
_制御トークンの先頭 = 50257


class _偽のモデル:
    _ctx = "ctx"


def _偽のwhisper(monkeypatch, トークン: list[list[tuple[int, int]]]) -> None:
    """``[区間ごとの [(トークンID, t_dtw), ...]]`` を返す偽物を差し込む。"""
    偽物 = types.ModuleType("_pywhispercpp")
    偽物.whisper_full_n_segments = lambda ctx: len(トークン)
    偽物.whisper_full_n_tokens = lambda ctx, i: len(トークン[i])
    偽物.whisper_full_get_token_data = lambda ctx, i, k: types.SimpleNamespace(
        id=トークン[i][k][0], t_dtw=トークン[i][k][1]
    )
    偽物.whisper_token_eot = lambda ctx: _制御トークンの先頭
    monkeypatch.setitem(sys.modules, "_pywhispercpp", 偽物)


class Test話し始めの取り出し:
    def test_区間ごとに最初の単語の時刻が返る(self, monkeypatch):
        _偽のwhisper(monkeypatch, [[(10, 4728), (11, 4742)], [(12, 8584)]])

        assert read_speech_starts(_偽のモデル(), 2) == [4728, 8584]

    def test_制御用トークンは飛ばす(self, monkeypatch):
        _偽のwhisper(monkeypatch, [[(_制御トークンの先頭, 100), (10, 300)]])

        assert read_speech_starts(_偽のモデル(), 1) == [300]

    def test_時刻が求まっていない区間はNoneになる(self, monkeypatch):
        _偽のwhisper(monkeypatch, [[(10, -1)], []])

        assert read_speech_starts(_偽のモデル(), 2) == [None, None]

    def test_区間が無ければ空のリストが返る(self, monkeypatch):
        _偽のwhisper(monkeypatch, [])

        assert read_speech_starts(_偽のモデル(), 0) == []

    def test_区間の件数が合わなければ全てNoneになる(self, monkeypatch):
        _偽のwhisper(monkeypatch, [[(10, 100)]])

        assert read_speech_starts(_偽のモデル(), 2) == [None, None]

    def test_内部情報を持たないモデルでは全てNoneになる(self):
        assert read_speech_starts(object(), 2) == [None, None]


class Test読み込み時の設定:
    @pytest.mark.parametrize(
        "ggml_model",
        ["large-v3", "large-v3-turbo", "large-v2", "large-v1"]
        + ["medium", "small", "base", "tiny"],
    )
    def test_配布モデルではDTWを有効にしflash_attnを切る(self, ggml_model):
        params = dtw_context_params(ggml_model)

        assert params["dtw_token_timestamps"] is True
        assert params["flash_attn"] is False

    @pytest.mark.parametrize("ggml_model", ["/models/自作.bin", "unknown", ""])
    def test_種類が分からないモデルでは何も指定しない(self, ggml_model):
        assert dtw_context_params(ggml_model) == {}
