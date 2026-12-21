"""話者名の文字の表し方をそろえる。

声紋DBの話者名はファイル名から付く。Mac で作ったファイル名は「ウ＋濁点」の
ように濁点が分かれた形（NFD）になりやすく、見た目が同じでも台本や正解字幕の
「ヴ」（合成した形＝NFC）と文字列が一致しない。
"""

from __future__ import annotations

import unicodedata

#: 濁点・半濁点を1文字に合成する形。NFKC は全角英数を半角にするなど
#: 名前の見た目そのものを変えてしまうので使わない。
SPEAKER_NAME_FORM = "NFC"


def normalize_speaker_name(name: str) -> str:
    """話者名の濁点・半濁点の表し方を、合成した形（NFC）にそろえる。

    Args:
        name: 話者名。

    Returns:
        NFC にそろえた話者名。前後の空白などそれ以外は変えない。
    """
    return unicodedata.normalize(SPEAKER_NAME_FORM, name)
