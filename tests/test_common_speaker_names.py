"""話者名の濁点の表し方をそろえる（src/common/speaker_names.py）。

Mac で作ったファイル名は「ウ＋濁点」のように濁点が分かれた形（NFD）になりやすく、
台本や正解字幕の「ヴ」（合成した形＝NFC）と文字列が一致しない。
"""

from __future__ import annotations

import unicodedata

from src.common.speaker_names import normalize_speaker_name

合成 = "ヴェルドラ"
分解 = unicodedata.normalize("NFD", 合成)


def test_濁点が分かれた名前は合成した形になる():
    assert 分解 != 合成

    名前 = normalize_speaker_name(分解)

    assert 名前 == 合成


def test_合成した形の名前はそのまま返る():
    名前 = normalize_speaker_name(合成)

    assert 名前 == 合成


def test_空文字はそのまま返る():
    名前 = normalize_speaker_name("")

    assert 名前 == ""


def test_全角英数は半角にしない():
    名前 = normalize_speaker_name("Ａさん")

    assert 名前 == "Ａさん"
