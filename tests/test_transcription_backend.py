"""whisper.cpp バックエンドの公開API（src/whisper_backends/backend.py）。

pywhispercpp の ``Model`` は重いので、偽物に差し替えて
「どのモデルをどのパラメータで読み込み、結果をどう整えるか」だけを検証する。
"""

import sys
import types
from pathlib import Path

import pytest

from src.config import WHISPER_CPP_BEST_OF, WHISPER_CPP_DECODE_PARAMS
from src.whisper_backends import backend
from src.whisper_backends import model_files


class _FakeSegment:
    """pywhispercpp の Segment（時刻は10ミリ秒単位）。"""

    def __init__(self, t0: int, t1: int, text: str):
        self.t0 = t0
        self.t1 = t1
        self.text = text


class _FakeModel:
    """読み込み回数と受け取った引数を記録する偽の Model。"""

    instances: list["_FakeModel"] = []
    segments_to_return: list[_FakeSegment] = []

    def __init__(self, model, **kwargs):
        self.model = model
        self.kwargs = kwargs
        self.transcribe_calls: list[tuple] = []
        _FakeModel.instances.append(self)

    def transcribe(self, media, **params):
        self.transcribe_calls.append((media, params))
        return list(_FakeModel.segments_to_return)


@pytest.fixture
def 偽モデル(monkeypatch):
    """pywhispercpp.model.Model を偽物へ差し替え、モデルキャッシュを空にする。"""
    _FakeModel.instances = []
    _FakeModel.segments_to_return = [_FakeSegment(0, 150, "こんにちは")]

    偽モジュール = types.ModuleType("pywhispercpp.model")
    偽モジュール.Model = _FakeModel
    monkeypatch.setitem(sys.modules, "pywhispercpp.model", 偽モジュール)
    monkeypatch.setattr(backend, "_MODEL_CACHE", {})
    return _FakeModel


class Test正常系:
    def test_セグメントが秒に直って返る(self, 偽モデル):
        偽モデル.segments_to_return = [
            _FakeSegment(0, 150, "こんにちは"),
            _FakeSegment(150, 320, "さようなら"),
        ]

        result = backend.transcribe_full(Path("audio.wav"))

        assert result == {
            "segments": [
                {"start": 0.0, "end": 1.5, "text": "こんにちは"},
                {"start": 1.5, "end": 3.2, "text": "さようなら"},
            ]
        }

    def test_モデル指定はggmlモデル名に直して読み込む(self, 偽モデル):
        backend.transcribe_full(
            Path("audio.wav"), model_id="mlx-community/whisper-medium-mlx"
        )

        assert 偽モデル.instances[0].model == "medium"

    def test_言語は呼び出しごとに渡す(self, 偽モデル):
        backend.transcribe_full(Path("audio.wav"), language="en")

        _media, params = 偽モデル.instances[0].transcribe_calls[0]
        assert params["language"] == "en"

    def test_greedyと幻聴対策のパラメータを渡す(self, 偽モデル):
        # ビームサーチは幻聴から復帰できないため使わない（src/config.py の注記）。
        backend.transcribe_full(Path("audio.wav"))

        kwargs = 偽モデル.instances[0].kwargs
        assert kwargs["params_sampling_strategy"] == 0
        assert "beam_search" not in kwargs
        assert kwargs["greedy"]["best_of"] == WHISPER_CPP_BEST_OF
        assert kwargs["no_context"] is WHISPER_CPP_DECODE_PARAMS["no_context"]
        # 窓をまたぐ文脈の引き継ぎを切る（no_context だけでは止まらない）。
        assert kwargs["n_max_text_ctx"] == 0
        assert kwargs["context_params"]["use_gpu"] is True

    def test_モデルの置き場を渡す(self, 偽モデル, monkeypatch, tmp_path):
        monkeypatch.setenv(model_files.MODEL_DIR_ENV, str(tmp_path))

        backend.transcribe_full(Path("audio.wav"))

        assert 偽モデル.instances[0].kwargs["models_dir"] == str(tmp_path)

    def test_同じモデルなら2回目は読み込み直さない(self, 偽モデル):
        backend.transcribe_full(Path("a.wav"))
        backend.transcribe_full(Path("b.wav"))

        assert len(偽モデル.instances) == 1

    def test_別のモデルなら読み込み直す(self, 偽モデル):
        backend.transcribe_full(Path("a.wav"), model_id="large-v3")
        backend.transcribe_full(Path("b.wav"), model_id="small")

        assert [m.model for m in 偽モデル.instances] == ["large-v3", "small"]

    def test_話し始めの時刻がセグメントに付く(self, 偽モデル, monkeypatch):
        monkeypatch.setattr(backend, "read_speech_starts", lambda model, count: [80])

        result = backend.transcribe_full(Path("audio.wav"))

        assert result["segments"][0]["speech_start"] == 0.8

    def test_単語ごとの時刻を出す設定で読み込む(self, 偽モデル):
        backend.transcribe_full(Path("audio.wav"), model_id="large-v3")

        context_params = 偽モデル.instances[0].kwargs["context_params"]
        assert context_params["dtw_token_timestamps"] is True


class Test境界値:
    def test_セグメントが無ければ空のリストが返る(self, 偽モデル):
        偽モデル.segments_to_return = []

        assert backend.transcribe_full(Path("audio.wav")) == {"segments": []}

    def test_音声パスは文字列で渡す(self, 偽モデル):
        backend.transcribe_full(Path("dir/audio.wav"))

        media, _params = 偽モデル.instances[0].transcribe_calls[0]
        assert media == "dir/audio.wav"


class Test異常系:
    def test_読み込めなければ元の理由つきのエラーになる(self, monkeypatch):
        # 「未導入」と「共有ライブラリが見つからない」を取り違えないよう理由を残す。
        def 読み込み失敗(*_args, **_kwargs):
            raise ImportError("libwhisper.so.1: cannot open shared object file")

        monkeypatch.setattr(backend, "_MODEL_CACHE", {})
        monkeypatch.setattr("builtins.__import__", 読み込み失敗)

        with pytest.raises(ImportError, match="libwhisper.so.1"):
            backend.transcribe_full(Path("audio.wav"))
