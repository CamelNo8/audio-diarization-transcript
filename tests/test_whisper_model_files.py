"""ggml モデルの置き場の解決（src/whisper_backends/model_files.py）。"""

from pathlib import Path

from src.config import PROJECT_ROOT
from src.whisper_backends import model_files


class Test正常系:
    def test_環境変数が指すディレクトリを使う(self, monkeypatch, tmp_path):
        monkeypatch.setenv(model_files.MODEL_DIR_ENV, str(tmp_path))

        assert model_files.resolve_model_dir() == tmp_path

    def test_環境変数が無ければリポジトリ直下のmodelsを使う(self, monkeypatch):
        monkeypatch.delenv(model_files.MODEL_DIR_ENV, raising=False)

        assert model_files.resolve_model_dir() == PROJECT_ROOT / "models"


class Test境界値:
    def test_空文字の環境変数は未設定として扱う(self, monkeypatch):
        monkeypatch.setenv(model_files.MODEL_DIR_ENV, "")

        assert model_files.resolve_model_dir() == PROJECT_ROOT / "models"

    def test_前後の空白は取り除く(self, monkeypatch, tmp_path):
        monkeypatch.setenv(model_files.MODEL_DIR_ENV, f"  {tmp_path}  ")

        assert model_files.resolve_model_dir() == tmp_path

    def test_存在しないディレクトリでもパスとして返る(self, monkeypatch, tmp_path):
        missing = tmp_path / "not-yet"
        monkeypatch.setenv(model_files.MODEL_DIR_ENV, str(missing))

        result = model_files.resolve_model_dir()

        assert result == missing
        assert isinstance(result, Path)


class Test異常系:
    def test_チルダは展開される(self, monkeypatch):
        monkeypatch.setenv(model_files.MODEL_DIR_ENV, "~/whisper-models")

        assert model_files.resolve_model_dir() == Path.home() / "whisper-models"
