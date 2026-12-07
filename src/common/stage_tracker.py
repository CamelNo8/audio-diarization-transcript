"""工程（前処理・話者分離など）の開始と完了を記録する。

``with tracker.stage("話者分離"):`` で囲むだけで、

- 開始・終了のたびに ``on_change`` へ工程の一覧を渡す（Web はこれで画面に出す）
- 抜けるときに所要時間を記録する（例外が出た工程は ``error``）
- :meth:`StageTracker.rows` で ``stage_durations.csv`` 用の行を返す

という3つを行う。進捗の割合は扱わない（工程の区切りだけ）。
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

#: 工程の状態。
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_ERROR = "error"

#: 所要時間を文字列にするときの小数点以下の桁数。
_SECONDS_DIGITS = 1


class StageTracker:
    """工程の進み方と所要時間を覚えておく入れもの。"""

    #: ``stage_durations.csv`` のヘッダ。
    HEADER = ["stage", "seconds", "status"]

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        on_change: Optional[Callable[[list[dict[str, str]]], None]] = None,
    ):
        """
        Args:
            clock: 現在時刻（秒）を返す関数。テストで差し替えるために受け取る。
            on_change: 工程が変わるたびに呼ぶ関数。工程の一覧を受け取る。
        """
        self._clock = clock
        self._on_change = on_change
        self._stages: list[dict[str, Any]] = []

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """1つの工程を囲む。

        Args:
            name: 工程の名前（画面と CSV で同じものを使う）。

        Yields:
            何も返さない。中の処理をそのまま実行する。
        """
        started_at = self._clock()
        record: dict[str, Any] = {"name": name, "status": STATUS_RUNNING}
        self._stages.append(record)
        self._notify()
        try:
            yield
        except BaseException:
            record["status"] = STATUS_ERROR
            record["seconds"] = self._clock() - started_at
            self._notify()
            raise
        record["status"] = STATUS_DONE
        record["seconds"] = self._clock() - started_at
        self._notify()

    def stages(self) -> list[dict[str, str]]:
        """工程の一覧（名前と状態）を、囲んだ順に返す。"""
        return [
            {"name": record["name"], "status": record["status"]}
            for record in self._stages
        ]

    def rows(self) -> list[list[str]]:
        """``stage_durations.csv`` 用の行を返す（1行目はヘッダ）。"""
        rows = [list(self.HEADER)]
        for record in self._stages:
            rows.append(
                [
                    record["name"],
                    _format_seconds(record.get("seconds")),
                    record["status"],
                ]
            )
        return rows

    def _notify(self) -> None:
        """工程が変わったことを ``on_change`` へ伝える。"""
        if self._on_change is None:
            return
        self._on_change(self.stages())


def _format_seconds(seconds: Optional[float]) -> str:
    """所要時間を CSV 用の文字列にする。``None``（実行中）は空文字。"""
    if seconds is None:
        return ""
    return f"{round(float(seconds), _SECONDS_DIGITS):g}"
