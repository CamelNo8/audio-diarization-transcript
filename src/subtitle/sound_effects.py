"""効果音・音楽の行の判定。

書き起こしの ``[街のざわめき]`` や ``♬`` は、それ自体で1つの字幕になる。
セリフとつなぐと、効果音の時刻がセリフの時刻に引きずられ、1つの字幕に
まとまってしまうため、対応付けの前に見分けて独立させる。
"""

from __future__ import annotations

import re

#: 音楽を表す記号。
_MUSIC_NOTES = "♪♫♬♩"

#: ``[...]`` か音符だけでできた本文。``♪〜`` のように伸ばす記号が続く形も含む。
_SOUND_ONLY_RE = re.compile(rf"(?:\s*(?:\[[^\]]*\]|[{_MUSIC_NOTES}][〜～]*))+\s*")


def is_sound_only(text: str) -> bool:
    """セリフを含まない、効果音・音楽だけの行かを返す。

    Args:
        text: 台詞の本文（改行を含んでもよい）。

    Returns:
        ``[...]`` か音符だけなら True。空文字は False。
    """
    return _SOUND_ONLY_RE.fullmatch(text) is not None


def is_standalone_line(text: str) -> bool:
    """ほかの行とつないではいけない行かを返す。

    Args:
        text: 台詞の本文。

    Returns:
        効果音・音楽だけの行、または音符で始まる歌詞の行なら True。
    """
    return is_sound_only(text) or text.lstrip().startswith(tuple(_MUSIC_NOTES))
