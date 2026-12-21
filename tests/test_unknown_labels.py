"""不明話者のラベル（new_NN / Unknown_NN / Unknown）のテスト。"""

from __future__ import annotations

import pytest

from src.diarization.unknown_labels import (
    is_unidentified,
    new_speaker_label,
    unstable_label,
)


class Test新規話者のラベル:
    def test_クラスタ番号がそのまま付く(self):
        assert new_speaker_label("SPEAKER_02") == "new_02"

    def test_3桁のクラスタ番号もそのまま付く(self):
        assert new_speaker_label("SPEAKER_123") == "new_123"

    def test_形の違うクラスタIDはエラーになる(self):
        with pytest.raises(ValueError, match="A"):
            new_speaker_label("A")


class Test照合が不安定な区間のラベル:
    def test_クラスタ番号がそのまま付く(self):
        assert unstable_label("SPEAKER_06") == "Unknown_06"

    def test_番号の無いクラスタIDはエラーになる(self):
        with pytest.raises(ValueError, match="SPEAKER_"):
            unstable_label("SPEAKER_")


class Test不明ラベルの判定:
    @pytest.mark.parametrize("label", ["new_02", "Unknown_06", "Unknown"])
    def test_不明ラベルはTrueになる(self, label):
        assert is_unidentified(label) is True

    @pytest.mark.parametrize("label", ["三上", "SPEAKER_00", "", "newcomer"])
    def test_話者名や空文字はFalseになる(self, label):
        assert is_unidentified(label) is False
