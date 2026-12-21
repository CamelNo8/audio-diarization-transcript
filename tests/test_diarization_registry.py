"""話者識別器の生成（src/diarization/registry.py）。

識別器は、話者分離パイプラインが持つ埋め込みモデルを借りて作る
（同じモデルを2回読み込まないため）。
モデルがローカルに無い初回だけオフライン指定を一時的に外す。
「一時的に」である以上、元の値へ戻さなければならない。
重いパイプラインは読み込まず、生成の成否だけをモックで再現する。
"""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.diarization import registry

DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
EMBEDDING_NAME = "pyannote/wespeaker-voxceleb-resnet34-LM"


@pytest.fixture(autouse=True)
def 識別器のキャッシュを空にする(monkeypatch):
    monkeypatch.setattr(registry, "_SPEAKER_IDENTIFIER_CACHE", {})


class _偽識別器:
    def __init__(self, model_name, model, threshold):
        self.model_name = model_name
        self.model = model
        self.threshold = threshold
        self.registry_embeddings = {}


def _パイプラインを差し替える(monkeypatch, *, 初回失敗=False, 二回目も失敗=False):
    """パイプラインの取得を、呼ばれた時点の引数と環境変数を記録する偽物にする。"""
    呼び出し = []

    def _偽の取得(model_id, hf_token, device):
        呼び出し.append(
            {
                "model_id": model_id,
                "hf_token": hf_token,
                "offline": os.environ.get("HF_HUB_OFFLINE"),
            }
        )
        if len(呼び出し) == 1 and 初回失敗:
            raise RuntimeError("model not found locally")
        if len(呼び出し) == 2 and 二回目も失敗:
            raise RuntimeError("network unreachable")
        return SimpleNamespace(embedding=EMBEDDING_NAME, model=f"モデル({model_id})")

    monkeypatch.setattr(registry, "get_cached_pipeline", _偽の取得)
    monkeypatch.setattr(
        registry, "extract_embedding_model", lambda p: (p.embedding, p.model)
    )
    monkeypatch.setattr(registry, "SpeakerIdentifier", _偽識別器)
    return 呼び出し


class Test話者分離モデルの共有:
    def test_話者分離モデルIDとトークンでパイプラインを取得する(self, monkeypatch):
        呼び出し = _パイプラインを差し替える(monkeypatch)

        registry.get_cached_speaker_identifier(DIARIZATION_MODEL, "token", 0.5)

        assert 呼び出し[0]["model_id"] == DIARIZATION_MODEL
        assert 呼び出し[0]["hf_token"] == "token"

    def test_パイプラインの埋め込みモデルで識別器が作られる(self, monkeypatch):
        _パイプラインを差し替える(monkeypatch)

        identifier = registry.get_cached_speaker_identifier(
            DIARIZATION_MODEL, "token", 0.5
        )

        assert identifier.model == f"モデル({DIARIZATION_MODEL})"

    def test_識別器には埋め込みモデルの名前が渡る(self, monkeypatch):
        _パイプラインを差し替える(monkeypatch)

        identifier = registry.get_cached_speaker_identifier(
            DIARIZATION_MODEL, "token", 0.5
        )

        assert identifier.model_name == EMBEDDING_NAME

    def test_トークンが空ならエラーになる(self, monkeypatch):
        呼び出し = _パイプラインを差し替える(monkeypatch)

        with pytest.raises(ValueError, match="HF_TOKEN"):
            registry.get_cached_speaker_identifier(DIARIZATION_MODEL, "", 0.5)

        assert 呼び出し == []


class Testオフライン指定の復元:
    @pytest.mark.parametrize("元の値", ["1", "0"])
    def test_フォールバック後も元の値に戻る(self, monkeypatch, 元の値):
        monkeypatch.setenv("HF_HUB_OFFLINE", 元の値)
        呼び出し = _パイプラインを差し替える(monkeypatch, 初回失敗=True)

        registry.get_cached_speaker_identifier(DIARIZATION_MODEL, "token", 0.5)

        assert [c["offline"] for c in 呼び出し] == [元の値, "0"], (
            "2回目は必ずオンラインで試みる"
        )
        assert os.environ["HF_HUB_OFFLINE"] == 元の値

    def test_未設定だった場合は未設定に戻る(self, monkeypatch):
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        _パイプラインを差し替える(monkeypatch, 初回失敗=True)

        registry.get_cached_speaker_identifier(DIARIZATION_MODEL, "token", 0.5)

        assert "HF_HUB_OFFLINE" not in os.environ

    def test_2回目も失敗したら例外を送出しつつ元の値に戻る(self, monkeypatch):
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
        _パイプラインを差し替える(monkeypatch, 初回失敗=True, 二回目も失敗=True)

        with pytest.raises(RuntimeError):
            registry.get_cached_speaker_identifier(DIARIZATION_MODEL, "token", 0.5)

        assert os.environ["HF_HUB_OFFLINE"] == "0"

    def test_初回で成功したら環境変数に触れない(self, monkeypatch):
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        呼び出し = _パイプラインを差し替える(monkeypatch)

        registry.get_cached_speaker_identifier(DIARIZATION_MODEL, "token", 0.5)

        assert [c["offline"] for c in 呼び出し] == ["1"]
        assert os.environ["HF_HUB_OFFLINE"] == "1"


class Test識別器のキャッシュ:
    def test_同じ話者分離モデルなら再利用され登録話者がリセットされる(
        self, monkeypatch
    ):
        _パイプラインを差し替える(monkeypatch)

        最初 = registry.get_cached_speaker_identifier(DIARIZATION_MODEL, "t", 0.5)
        最初.registry_embeddings["アイ"] = object()
        二回目 = registry.get_cached_speaker_identifier(DIARIZATION_MODEL, "t", 0.3)

        assert 二回目 is 最初
        assert 二回目.registry_embeddings == {}
        assert 二回目.threshold == 0.3


class Test登録ファイルの話者名:
    def test_濁点が分かれたファイル名でも話者名は合成した形になる(self, tmp_path):
        分解 = unicodedata.normalize("NFD", "ヴェルドラ")
        (tmp_path / f"{分解}.wav").write_bytes(b"")

        登録ファイル = registry.collect_registry_files(tmp_path)

        assert list(登録ファイル) == ["ヴェルドラ"]

    def test_そろえると同じ名前になるファイルが2つあるとエラーになる(
        self, tmp_path, monkeypatch
    ):
        # Mac（APFS）は NFC と NFD を同じ名前として扱い同居させられないため、
        # Linux（Spark）で起きる「2つ並んでいる」状況をディレクトリの読み出しで作る
        合成 = tmp_path / "ヴェルドラ.wav"
        分解 = tmp_path / f"{unicodedata.normalize('NFD', 'ヴェルドラ')}.wav"
        monkeypatch.setattr(Path, "iterdir", lambda self: iter([合成, 分解]))
        monkeypatch.setattr(Path, "is_file", lambda self: True)

        with pytest.raises(ValueError, match="重複"):
            registry.collect_registry_files(tmp_path)
