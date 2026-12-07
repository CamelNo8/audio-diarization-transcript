"""工程の記録（src/common/stage_tracker.py）。

所要時間は実時間に左右されないよう、時計を差し替えて検証する。
"""

import pytest

from src.common.stage_tracker import StageTracker


class _偽時計:
    """``stage()`` ごとに決まった秒数だけ進む時計。"""

    def __init__(self, 刻み: float = 1.0):
        self.now = 0.0
        self.刻み = 刻み

    def __call__(self) -> float:
        値 = self.now
        self.now += self.刻み
        return 値


class Test工程の進み方:
    def test_囲んだ工程が完了として記録される(self):
        tracker = StageTracker(clock=_偽時計())

        with tracker.stage("話者分離"):
            pass

        assert tracker.rows()[1] == ["話者分離", "1", "done"]

    def test_工程は囲んだ順に並ぶ(self):
        tracker = StageTracker(clock=_偽時計())

        with tracker.stage("前処理"):
            pass
        with tracker.stage("話者分離"):
            pass

        assert [row[0] for row in tracker.rows()[1:]] == ["前処理", "話者分離"]

    def test_いまの工程は実行中として見える(self):
        tracker = StageTracker(clock=_偽時計())

        with tracker.stage("文字起こし"):
            assert tracker.stages() == [{"name": "文字起こし", "status": "running"}]


class Test通知:
    def test_開始と終了のたびに通知される(self):
        通知 = []
        tracker = StageTracker(clock=_偽時計(), on_change=通知.append)

        with tracker.stage("前処理"):
            pass

        assert len(通知) == 2

    def test_通知には工程の一覧が渡る(self):
        通知 = []
        tracker = StageTracker(clock=_偽時計(), on_change=通知.append)

        with tracker.stage("前処理"):
            pass

        assert 通知[-1] == [{"name": "前処理", "status": "done"}]


class Test異常系:
    def test_例外が出た工程はerrorになる(self):
        tracker = StageTracker(clock=_偽時計())

        with pytest.raises(ValueError):
            with tracker.stage("話者分離"):
                raise ValueError("失敗")

        assert tracker.rows()[1] == ["話者分離", "1", "error"]

    def test_例外はそのまま外に出る(self):
        tracker = StageTracker(clock=_偽時計())

        with pytest.raises(ValueError, match="失敗"):
            with tracker.stage("話者分離"):
                raise ValueError("失敗")


class Test境界値:
    def test_工程が無ければヘッダだけ返る(self):
        tracker = StageTracker(clock=_偽時計())

        assert tracker.rows() == [StageTracker.HEADER]

    def test_通知する関数を渡さなくても動く(self):
        tracker = StageTracker(clock=_偽時計())

        with tracker.stage("前処理"):
            pass

        assert tracker.stages() == [{"name": "前処理", "status": "done"}]
