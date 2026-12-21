"""不明な話者に付けるラベルを作る。

不明になった理由で付け方を分ける。

- ``new_NN`` … まとまっているのに誰とも遠いクラスタ。未登録の新しい話者の候補
- ``Unknown_NN`` … 既知の話者だが、区間が短いなどで照合が不安定だった区間
- ``Unknown`` … 話者分離のどのクラスタとも重ならない行（比べる声が無い）

NN は元のクラスタ番号（SPEAKER_06 → Unknown_06）。どのクラスタから出た不明かを
ラベルだけで追えるようにするため。クラスタ番号は実行ごとに変わるので、
同じ1回の結果の中でだけ意味を持つ。
"""

from __future__ import annotations

import re

from src.config import (
    NEW_SPEAKER_LABEL_PREFIX,
    NO_CLUSTER_LABEL,
    UNKNOWN_LABEL_PREFIX,
)

#: 話者分離が付けるクラスタIDの形（pyannote の ``SPEAKER_00`` など）。
_CLUSTER_ID_RE = re.compile(r"^SPEAKER_(\d+)$")


def new_speaker_label(cluster_id: str) -> str:
    """未登録の新しい話者の候補に付けるラベルを返す。

    Args:
        cluster_id: 話者分離のクラスタID（``SPEAKER_02`` など）。

    Returns:
        ``new_02`` のようなラベル。

    Raises:
        ValueError: クラスタIDが ``SPEAKER_数字`` の形でない場合。
    """
    return f"{NEW_SPEAKER_LABEL_PREFIX}{_cluster_number(cluster_id)}"


def unstable_label(cluster_id: str) -> str:
    """照合が不安定だった区間に付けるラベルを返す。

    Args:
        cluster_id: 区間が属していたクラスタのID（``SPEAKER_06`` など）。

    Returns:
        ``Unknown_06`` のようなラベル。

    Raises:
        ValueError: クラスタIDが ``SPEAKER_数字`` の形でない場合。
    """
    return f"{UNKNOWN_LABEL_PREFIX}{_cluster_number(cluster_id)}"


def is_unidentified(label: str) -> bool:
    """不明な話者のラベル（``new_NN`` / ``Unknown_NN`` / ``Unknown``）かを返す。"""
    return (
        label.startswith(NEW_SPEAKER_LABEL_PREFIX)
        or label.startswith(UNKNOWN_LABEL_PREFIX)
        or label == NO_CLUSTER_LABEL
    )


def _cluster_number(cluster_id: str) -> str:
    """クラスタIDから番号の部分（0埋めのまま）を取り出す。"""
    matched = _CLUSTER_ID_RE.match(cluster_id)
    if matched is None:
        raise ValueError(
            f"クラスタIDの形が想定と違います: {cluster_id!r}"
            "（SPEAKER_00 のように SPEAKER_ と数字を期待しています）"
        )
    return matched.group(1)
