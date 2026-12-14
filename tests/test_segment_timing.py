"""文字起こし区間を発話区間に詰める処理（src/diarization/segment_timing.py）。

whisper.cpp の区間は前後の無音やBGMを抱え込むことがある。話者分離が返す
発話区間のほうが端が正確なので、その内側へ詰める。縮めるだけで伸ばさない。
"""

import pytest

from src.config import MAX_ONSET_REGION_GAP_SEC, MIN_SNAPPED_SEGMENT_SEC
from src.diarization.segment_timing import (
    snap_segments_to_speech,
    speech_regions_from_diarization,
)


def _区間(start: float, end: float, text: str = "本文") -> dict:
    return {"start": start, "end": end, "text": text}


class Test正常系:
    def test_前の無音を抱えた区間は発話の開始まで詰められる(self):
        segments = [_区間(60.0, 87.58, "平和だな")]

        result = snap_segments_to_speech(segments, [(86.8, 88.2)])

        assert result == [{"start": 86.8, "end": 87.58, "text": "平和だな"}]

    def test_後ろの無音を抱えた区間は発話の終了まで詰められる(self):
        segments = [_区間(10.0, 30.0)]

        result = snap_segments_to_speech(segments, [(9.0, 12.0)])

        assert result[0]["start"] == 10.0
        assert result[0]["end"] == 12.0

    def test_前後どちらも抱えた区間は両端が詰められる(self):
        segments = [_区間(10.0, 30.0)]

        result = snap_segments_to_speech(segments, [(15.0, 22.0)])

        assert result[0] == {"start": 15.0, "end": 22.0, "text": "本文"}

    def test_複数の発話区間に重なる場合は最初の開始と最後の終了に合わせる(self):
        segments = [_区間(30.0, 52.94)]

        result = snap_segments_to_speech(segments, [(33.6, 40.0), (48.0, 53.3)])

        assert result[0]["start"] == 33.6
        assert result[0]["end"] == 52.94

    def test_複数の区間がそれぞれ詰められる(self):
        segments = [_区間(0.0, 20.0, "一つ目"), _区間(20.0, 40.0, "二つ目")]

        result = snap_segments_to_speech(segments, [(5.0, 10.0), (25.0, 30.0)])

        assert [(r["start"], r["end"]) for r in result] == [(5.0, 10.0), (25.0, 30.0)]

    def test_本文などの他のキーはそのまま残る(self):
        segments = [{"start": 10.0, "end": 30.0, "text": "本文", "memo": "残す"}]

        result = snap_segments_to_speech(segments, [(15.0, 22.0)])

        assert result[0]["memo"] == "残す"

    def test_元のリストは書き換えられない(self):
        segments = [_区間(10.0, 30.0)]

        snap_segments_to_speech(segments, [(15.0, 22.0)])

        assert segments[0] == {"start": 10.0, "end": 30.0, "text": "本文"}


class Test伸ばさない:
    def test_発話区間が区間より外へ広がっていても伸ばさない(self):
        segments = [_区間(12.0, 18.0)]

        result = snap_segments_to_speech(segments, [(5.0, 25.0)])

        assert result[0] == {"start": 12.0, "end": 18.0, "text": "本文"}

    def test_重なる発話区間が無い区間は元の時刻のまま残る(self):
        segments = [_区間(10.0, 30.0)]

        result = snap_segments_to_speech(segments, [(40.0, 50.0)])

        assert result[0] == {"start": 10.0, "end": 30.0, "text": "本文"}

    def test_発話区間が1つも無ければ全ての区間が元のまま返る(self):
        segments = [_区間(0.0, 20.0, "一つ目"), _区間(20.0, 40.0, "二つ目")]

        result = snap_segments_to_speech(segments, [])

        assert result == segments


class Test境界値:
    def test_空のリストを渡すと空のリストが返る(self):
        assert snap_segments_to_speech([], [(1.0, 2.0)]) == []

    def test_端が接しているだけの発話区間は重なりとみなさない(self):
        segments = [_区間(20.0, 30.0)]

        result = snap_segments_to_speech(segments, [(10.0, 20.0)])

        assert result[0] == {"start": 20.0, "end": 30.0, "text": "本文"}

    def test_詰めた結果が最小長未満になる場合は詰めない(self):
        segments = [_区間(10.0, 30.0)]
        短い発話 = (20.0, 20.0 + MIN_SNAPPED_SEGMENT_SEC / 2)

        result = snap_segments_to_speech(segments, [短い発話])

        assert result[0] == {"start": 10.0, "end": 30.0, "text": "本文"}

    def test_詰めた結果が最小長ちょうどなら詰める(self):
        segments = [_区間(10.0, 30.0)]
        発話 = (20.0, 20.0 + MIN_SNAPPED_SEGMENT_SEC)

        result = snap_segments_to_speech(segments, [発話])

        assert result[0]["start"] == 20.0
        assert result[0]["end"] == pytest.approx(発話[1])

    def test_区間と発話区間が完全に一致していればそのまま返る(self):
        segments = [_区間(10.0, 30.0)]

        result = snap_segments_to_speech(segments, [(10.0, 30.0)])

        assert result[0] == {"start": 10.0, "end": 30.0, "text": "本文"}


class Test異常系:
    def test_開始と終了が逆の区間はエラーになる(self):
        with pytest.raises(ValueError, match="開始が終了より後"):
            snap_segments_to_speech([_区間(30.0, 10.0)], [(15.0, 20.0)])

    def test_時刻が数値でない区間はエラーになる(self):
        with pytest.raises(TypeError, match="時刻が数値ではありません"):
            snap_segments_to_speech([{"start": "10", "end": 30.0}], [(15.0, 20.0)])


def _話し始めつき区間(start: float, end: float, onset) -> dict:
    return {"start": start, "end": end, "text": "本文", "speech_start": onset}


class Test話し始めの時刻があるとき:
    """whisper.cpp の DTW が示す話し始めの目安（speech_start）を使う。"""

    def test_前のセリフの残りに重なっていても次の発話の開始に合わせる(self):
        segments = [_話し始めつき区間(475.1, 481.32, 479.3)]

        result = snap_segments_to_speech(segments, [(474.03, 475.16), (479.5, 481.32)])

        assert result[0]["start"] == 479.5

    def test_前から続く発話区間より途中で始まる発話区間を優先する(self):
        # 目安が少し早く、前のセリフの残りのほうに近い場合（実データで発生）
        segments = [_話し始めつき区間(581.8, 586.47, 582.2)]

        result = snap_segments_to_speech(segments, [(581.53, 582.02), (583.1, 586.47)])

        assert result[0]["start"] == 583.1

    def test_前から続く発話区間しか無ければ開始は変わらない(self):
        segments = [_話し始めつき区間(10.0, 14.0, 10.4)]

        result = snap_segments_to_speech(segments, [(5.0, 14.0)])

        assert result[0]["start"] == 10.0

    def test_発話の開始がわずかに前なら丸め誤差とみなしてその発話に合わせる(self):
        # whisper.cpp の時刻は粗いので、同じ発話の開始が少し前に出る（実データで発生）
        segments = [_話し始めつき区間(383.1, 385.1, 383.2)]

        result = snap_segments_to_speech(segments, [(383.04, 383.85), (384.26, 385.1)])

        assert result[0]["start"] == 383.1

    def test_詰めると短すぎるときは話し始めの時刻だけを使う(self):
        segments = [_話し始めつき区間(697.06, 699.36, 698.7)]

        result = snap_segments_to_speech(segments, [(699.1, 699.28)])

        assert (result[0]["start"], result[0]["end"]) == (698.7, 699.36)

    def test_発話区間が見つからない区間は話し始めの時刻に合わせる(self):
        segments = [_話し始めつき区間(30.0, 52.94, 47.28)]

        result = snap_segments_to_speech(segments, [])

        assert (result[0]["start"], result[0]["end"]) == (47.28, 52.94)

    def test_発話区間の開始が遠すぎるときは話し始めの時刻に合わせる(self):
        segments = [_話し始めつき区間(10.0, 30.0, 15.0)]

        result = snap_segments_to_speech(segments, [(20.0, 30.0)])

        assert result[0]["start"] == 15.0

    def test_発話区間の開始との差が上限ちょうどなら発話区間に合わせる(self):
        onset = 20.0 - MAX_ONSET_REGION_GAP_SEC
        segments = [_話し始めつき区間(10.0, 30.0, onset)]

        result = snap_segments_to_speech(segments, [(20.0, 30.0)])

        assert result[0]["start"] == 20.0

    def test_話し始めの時刻が区間より前でも開始は早めない(self):
        segments = [_話し始めつき区間(10.0, 30.0, 5.0)]

        result = snap_segments_to_speech(segments, [])

        assert result[0]["start"] == 10.0

    def test_話し始めの時刻が区間より後なら元の時刻のまま残る(self):
        segments = [_話し始めつき区間(10.0, 30.0, 35.0)]

        result = snap_segments_to_speech(segments, [])

        assert (result[0]["start"], result[0]["end"]) == (10.0, 30.0)

    def test_話し始めの時刻が空なら今までどおり最初の発話区間に合わせる(self):
        segments = [_話し始めつき区間(10.0, 30.0, None)]

        result = snap_segments_to_speech(segments, [(12.0, 13.0), (20.0, 30.0)])

        assert result[0]["start"] == 12.0

    def test_話し始めの時刻が数値でなければエラーになる(self):
        segments = [_話し始めつき区間(10.0, 30.0, "12.0")]

        with pytest.raises(TypeError, match="話し始めの時刻が数値ではありません"):
            snap_segments_to_speech(segments, [(12.0, 30.0)])


class Test発話区間の取り出し:
    def test_話者分離の結果から重なりをまとめた発話区間が返る(self):
        class _偽の区間:
            def __init__(self, start, end):
                self.start = start
                self.end = end

        class _偽のタイムライン:
            def support(self):
                return [_偽の区間(1.0, 2.5), _偽の区間(4.0, 6.0)]

        class _偽の分離結果:
            def get_timeline(self):
                return _偽のタイムライン()

        assert speech_regions_from_diarization(_偽の分離結果()) == [
            (1.0, 2.5),
            (4.0, 6.0),
        ]
