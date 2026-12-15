"""話者分離パイプラインから埋め込みモデルを取り出す（src/diarization/pipeline.py）。

照合が話者分離と同じモデルを使い、読み込みを1回で済ませるための部品。
pyannote のパイプラインは読み込まず、属性の形だけを再現する。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pyannote.audio import Model

from src.diarization.pipeline import extract_embedding_model

EMBEDDING_NAME = "pyannote/wespeaker-voxceleb-resnet34-LM"


def _擬似パイプライン(model_holder) -> SimpleNamespace:
    return SimpleNamespace(embedding=EMBEDDING_NAME, _embedding=model_holder)


class Test埋め込みモデルの取り出し:
    def test_パイプラインが持つモデルそのものが返る(self):
        model = Model()
        pipeline = _擬似パイプライン(SimpleNamespace(model_=model))

        _, extracted = extract_embedding_model(pipeline)

        assert extracted is model

    def test_埋め込みモデルの名前が返る(self):
        pipeline = _擬似パイプライン(SimpleNamespace(model_=Model()))

        name, _ = extract_embedding_model(pipeline)

        assert name == EMBEDDING_NAME

    def test_モデルを持たない埋め込みならエラーになる(self):
        pipeline = _擬似パイプライン(SimpleNamespace())

        with pytest.raises(ValueError, match=EMBEDDING_NAME):
            extract_embedding_model(pipeline)

    def test_pyannoteのモデルでなければエラーになる(self):
        pipeline = _擬似パイプライン(SimpleNamespace(model_=object()))

        with pytest.raises(ValueError, match=EMBEDDING_NAME):
            extract_embedding_model(pipeline)
