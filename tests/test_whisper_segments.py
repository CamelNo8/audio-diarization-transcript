"""whisper.cpp のセグメント時刻の正規化（src/whisper_backends/segments.py）。

whisper.cpp は絶対時刻を窓位置から計算するので、30秒ずつずれる問題は起きない。
ただし長さゼロのセグメントや時刻の逆行は通常経路では防がれていないため、
ここで保険をかける。その振る舞いを固定する。
"""

import pytest

from src.whisper_backends.segments import MIN_SEGMENT_SEC, normalize_segments


class Test正常系:
    def test_10ミリ秒単位の時刻が秒に変換される(self):
        raw = [(0, 150, "こんにちは")]

        result = normalize_segments(raw)

        assert result == [{"start": 0.0, "end": 1.5, "text": "こんにちは"}]

    def test_複数のセグメントが順番どおりに返る(self):
        raw = [(0, 150, "一つ目"), (150, 320, "二つ目"), (400, 500, "三つ目")]

        result = normalize_segments(raw)

        assert [r["text"] for r in result] == ["一つ目", "二つ目", "三つ目"]
        assert [r["start"] for r in result] == [0.0, 1.5, 4.0]
        assert [r["end"] for r in result] == [1.5, 3.2, 5.0]

    def test_本文の前後の空白は取り除かれる(self):
        raw = [(0, 100, "  こんにちは  ")]

        result = normalize_segments(raw)

        assert result[0]["text"] == "こんにちは"


class Test境界値:
    def test_空のリストを渡すと空のリストが返る(self):
        assert normalize_segments([]) == []

    def test_1件だけでも変換される(self):
        result = normalize_segments([(1234, 2345, "ひとつ")])

        assert result == [{"start": 12.34, "end": 23.45, "text": "ひとつ"}]

    def test_開始と終了が同じなら最小の長さだけ伸びる(self):
        raw = [(500, 500, "長さゼロ")]

        result = normalize_segments(raw)

        assert result[0]["start"] == 5.0
        assert result[0]["end"] == pytest.approx(5.0 + MIN_SEGMENT_SEC)

    def test_開始が0でも変換される(self):
        assert normalize_segments([(0, 1, "短い")])[0]["start"] == 0.0


class Test異常系:
    def test_直前の終了より前に戻る開始は直前の終了に合わせられる(self):
        # 幻聴で閉じのタイムスタンプを欠いた窓のあとに起こりうる。
        raw = [(0, 300, "先の行"), (100, 400, "戻った行")]

        result = normalize_segments(raw)

        assert result[1]["start"] == 3.0
        assert result[1]["end"] == 4.0

    def test_終了が開始より前なら最小の長さだけ伸びる(self):
        raw = [(300, 100, "逆転")]

        result = normalize_segments(raw)

        assert result[0]["start"] == 3.0
        assert result[0]["end"] == pytest.approx(3.0 + MIN_SEGMENT_SEC)

    def test_負の開始時刻は0秒に直される(self):
        raw = [(-50, 100, "負の開始")]

        result = normalize_segments(raw)

        assert result[0]["start"] == 0.0
        assert result[0]["end"] == 1.0

    def test_本文が空白だけのセグメントは落ちる(self):
        raw = [(0, 100, "   "), (100, 200, "残る行"), (200, 300, "")]

        result = normalize_segments(raw)

        assert [r["text"] for r in result] == ["残る行"]

    def test_落ちたセグメントは逆行の基準にならない(self):
        # 幻聴行を挟んでも、その前の本物の行との前後関係で判断する。
        raw = [(0, 300, "本物"), (300, 900, "   "), (200, 400, "次の本物")]

        result = normalize_segments(raw)

        assert [r["text"] for r in result] == ["本物", "次の本物"]
        assert result[1]["start"] == 3.0


class Test話し始めの時刻:
    def test_話し始めの時刻が秒に直って入る(self):
        result = normalize_segments([(3000, 5294, "お母さん")], speech_starts=[4728])

        assert result[0]["speech_start"] == 47.28

    def test_空白の行が落ちても対応はずれない(self):
        raw = [(0, 100, "  "), (100, 500, "残る行")]

        result = normalize_segments(raw, speech_starts=[50, 300])

        assert result[0]["speech_start"] == 3.0

    def test_話し始めが分からない行にはキーが付かない(self):
        result = normalize_segments([(0, 100, "本文")], speech_starts=[None])

        assert "speech_start" not in result[0]

    def test_件数が合わなければエラーになる(self):
        with pytest.raises(ValueError, match="件数"):
            normalize_segments([(0, 100, "本文")], speech_starts=[1, 2])
