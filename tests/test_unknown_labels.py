"""不明話者のラベル（Unknown_NN / Unknown）のテスト。"""

from __future__ import annotations

import pytest

from src.diarization.unknown_labels import (
    is_unidentified,
    subtitle_speaker_name,
    unknown_speaker_label,
)


class Test未知の話者のラベル:
    def test_クラスタ番号がそのまま付く(self):
        assert unknown_speaker_label("SPEAKER_06") == "Unknown_06"

    def test_3桁のクラスタ番号もそのまま付く(self):
        assert unknown_speaker_label("SPEAKER_123") == "Unknown_123"

    def test_番号の無いクラスタIDはエラーになる(self):
        with pytest.raises(ValueError, match="SPEAKER_"):
            unknown_speaker_label("SPEAKER_")


class Test最終字幕に出す話者名:
    def test_番号付きのUnknownは番号を外す(self):
        assert subtitle_speaker_name("Unknown_05") == "Unknown"

    @pytest.mark.parametrize("name", ["三上", "Unknown", ""])
    def test_それ以外はそのまま(self, name):
        assert subtitle_speaker_name(name) == name


class Test不明ラベルの判定:
    @pytest.mark.parametrize("label", ["Unknown_06", "Unknown"])
    def test_不明ラベルはTrueになる(self, label):
        assert is_unidentified(label) is True

    @pytest.mark.parametrize("label", ["三上", "SPEAKER_00", "", "new_02"])
    def test_話者名や空文字はFalseになる(self, label):
        assert is_unidentified(label) is False
