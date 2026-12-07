"""モデル指定の正規化（src/whisper_backends/model_ids.py）。

旧バックエンド時代の指定（mlx リポジトリ・HF リポジトリ）が設定や DB に
残っていても動くように、whisper.cpp の ggml モデル名へ寄せる。
"""

import pytest

from src.whisper_backends import model_ids


class Test正常系:
    @pytest.mark.parametrize(
        "model_id, expected",
        [
            ("large-v3", "large-v3"),
            ("large-v2", "large-v2"),
            ("medium", "medium"),
            ("small", "small"),
            ("base", "base"),
            ("tiny", "tiny"),
            ("turbo", "large-v3-turbo"),
            ("large-v3-turbo", "large-v3-turbo"),
            ("large", "large-v3"),
        ],
    )
    def test_品質キーがggmlモデル名になる(self, model_id, expected):
        assert model_ids.to_ggml_model_name(model_id) == expected

    @pytest.mark.parametrize(
        "model_id, expected",
        [
            ("mlx-community/whisper-large-v3-mlx", "large-v3"),
            ("mlx-community/whisper-large-v3-turbo", "large-v3-turbo"),
            ("mlx-community/whisper-medium-mlx", "medium"),
            ("openai/whisper-large-v3", "large-v3"),
            ("openai/whisper-small", "small"),
        ],
    )
    def test_旧バックエンドのリポジトリ指定もggmlモデル名になる(
        self, model_id, expected
    ):
        assert model_ids.to_ggml_model_name(model_id) == expected

    def test_大文字でも判別できる(self):
        assert model_ids.to_ggml_model_name("LARGE-V3") == "large-v3"


class Test境界値:
    def test_モデルファイルのパスはそのまま返る(self):
        path = "/opt/models/ggml-large-v3.bin"

        assert model_ids.to_ggml_model_name(path) == path

    def test_ggmlファイル名はそのまま返る(self):
        assert model_ids.to_ggml_model_name("ggml-large-v3.bin") == "ggml-large-v3.bin"

    def test_既定のモデル名はlarge_v3(self):
        assert model_ids.DEFAULT_GGML_MODEL == "large-v3"


class Test異常系:
    def test_判別できない指定は既定のモデルになる(self):
        assert model_ids.to_ggml_model_name("unknown-model") == "large-v3"

    def test_空文字は既定のモデルになる(self):
        assert model_ids.to_ggml_model_name("") == "large-v3"

    @pytest.mark.parametrize(
        "model_id", ["distil-large-v3", "distil-whisper/distil-large-v2"]
    )
    def test_distil指定は警告つきで既定のモデルになる(self, model_id, caplog):
        # ggerganov/whisper.cpp には distil 系の ggml モデルが無い。
        with caplog.at_level("WARNING"):
            name = model_ids.to_ggml_model_name(model_id)

        assert name == "large-v3"
        assert "distil" in caplog.text
