"""不明な話者に付けるラベルを作る。

- ``Unknown_NN`` … 未知の話者。どの登録話者とも 0.6 より遠かった区間・クラスタ
- ``Unknown`` … 話者分離のどのクラスタとも重ならない行（比べる声が無い）

NN は話者分離で分けたときの元のクラスタ番号（SPEAKER_06 → Unknown_06）。
どのクラスタから出た不明かをラベルだけで追えるようにするため。クラスタ番号は
実行ごとに変わるので、同じ1回の結果の中でだけ意味を持つ。
"""

from __future__ import annotations

import re

from src.config import NO_CLUSTER_LABEL, UNKNOWN_LABEL_PREFIX

#: 話者分離が付けるクラスタIDの形（pyannote の ``SPEAKER_00`` など）。
_CLUSTER_ID_RE = re.compile(r"^SPEAKER_(\d+)$")


def unknown_speaker_label(cluster_id: str) -> str:
    """未知の話者に付けるラベルを返す。

    Args:
        cluster_id: 区間が属していたクラスタのID（``SPEAKER_06`` など）。

    Returns:
        ``Unknown_06`` のようなラベル。

    Raises:
        ValueError: クラスタIDが ``SPEAKER_数字`` の形でない場合。
    """
    return f"{UNKNOWN_LABEL_PREFIX}{_cluster_number(cluster_id)}"


def is_unidentified(label: str) -> bool:
    """不明な話者のラベル（``Unknown_NN`` / ``Unknown``）かを返す。"""
    return label.startswith(UNKNOWN_LABEL_PREFIX) or label == NO_CLUSTER_LABEL


def subtitle_speaker_name(name: str) -> str:
    """最終字幕に出す話者名を返す。

    見る人にとってクラスタ番号は意味が無いので、``Unknown_NN`` は番号を外して
    ``Unknown`` にする。それ以外（実名・``Unknown``・空欄）はそのまま返す。

    Args:
        name: 対応表の話者名。

    Returns:
        字幕に表示する話者名。
    """
    if name.startswith(UNKNOWN_LABEL_PREFIX):
        return NO_CLUSTER_LABEL
    return name


def _cluster_number(cluster_id: str) -> str:
    """クラスタIDから番号の部分（0埋めのまま）を取り出す。"""
    matched = _CLUSTER_ID_RE.match(cluster_id)
    if matched is None:
        raise ValueError(
            f"クラスタIDの形が想定と違います: {cluster_id!r}"
            "（SPEAKER_00 のように SPEAKER_ と数字を期待しています）"
        )
    return matched.group(1)
