"""CLI（src/cli/runner.py）のモデル指定。

照合は話者分離モデルの中の埋め込みモデルを使うので、
埋め込みモデルを別に指定するオプションは持たない。
"""

from __future__ import annotations

import pytest

from src.cli import runner


class Testモデルの指定:
    def test_埋め込みモデルのオプションは受け付けない(self):
        with pytest.raises(SystemExit):
            runner.parse_args(["a.wav", "--embedding_model", "pyannote/embedding"])

    def test_照合器は話者分離モデルIDで作られる(self, monkeypatch):
        記録 = {}
        monkeypatch.setattr(
            runner, "load_verifier", lambda db_dir, **kwargs: 記録.update(kwargs)
        )
        args = runner.parse_args(
            ["a.wav", "--registry_dir", "db", "--pyannote_model_id", "テスト/分離"]
        )

        runner._prepare_identifier(args)

        assert 記録["diarization_model_id"] == "テスト/分離"


def test_声紋登録ディレクトリが無ければ照合器を作らない():
    args = runner.parse_args(["a.wav"])

    assert runner._prepare_identifier(args) is None
