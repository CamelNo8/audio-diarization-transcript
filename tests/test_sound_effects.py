"""効果音・音楽の行の判定（src/subtitle/sound_effects.py）。"""

import pytest

from src.subtitle.sound_effects import is_sound_only, is_standalone_line


class Test音だけの行:
    @pytest.mark.parametrize(
        "text",
        ["[街のざわめき]", " [街のざわめき] ", "♬", "♪", "♪〜", "[雨の音]\n[雷鳴]"],
    )
    def test_角括弧か音符だけの行は音だけと判定される(self, text):
        assert is_sound_only(text) is True

    @pytest.mark.parametrize(
        "text", ["平和だな", "[驚いて] 平和だな", "平和だな [笑い声]", "♪ 歌詞", "〜"]
    )
    def test_ほかの文字を含む行は音だけと判定されない(self, text):
        assert is_sound_only(text) is False

    def test_空文字は音だけと判定されない(self):
        assert is_sound_only("") is False

    def test_角括弧が閉じていない行は音だけと判定されない(self):
        assert is_sound_only("[街のざわめき") is False


class Test独立させる行:
    @pytest.mark.parametrize("text", ["[街のざわめき]", "♬", "♪ 歌詞", " ♪歌詞♪"])
    def test_音だけの行と音符で始まる行は独立させる(self, text):
        assert is_standalone_line(text) is True

    @pytest.mark.parametrize("text", ["平和だな", "[驚いて] 平和だな", "歌詞 ♪", ""])
    def test_ふつうのセリフは独立させない(self, text):
        assert is_standalone_line(text) is False
