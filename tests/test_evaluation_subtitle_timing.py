"""字幕の時刻ずれの評価（src/evaluation/subtitle_timing.py）。

生成した字幕を正解字幕と突き合わせ、時刻のずれを数値にする。
修論の評価で改善前後を比べるために使う。
"""

import pytest

from src.evaluation.subtitle_timing import (
    find_long_cues,
    find_zero_length_cues,
    measure_offsets,
    normalize_subtitle_text,
    read_srt_cues,
    read_truth_csv,
    summarize_offsets,
)

_SRT = """1
00:00:01,000 --> 00:00:03,000
(太郎)おはよう ございます

2
00:00:05,000 --> 00:00:05,000
え？

3
00:00:10,000 --> 00:00:40,000
[街のざわめき] 平和だな
"""

_TRUTH = """番号,開始時刻,終了時刻,話者,字幕
1,"00:00:01,500","00:00:03,000",太郎,おはようございます
2,"00:00:05,000","00:00:06,000",花子,え？
3,"00:00:38,000","00:00:40,000",太郎,平和だな
"""


@pytest.fixture
def 字幕ファイル(tmp_path):
    path = tmp_path / "subtitles.srt"
    path.write_text(_SRT, encoding="utf-8")
    return path


@pytest.fixture
def 正解ファイル(tmp_path):
    path = tmp_path / "正解字幕.csv"
    path.write_text(_TRUTH, encoding="utf-8")
    return path


class TestSRTの読み込み:
    def test_すべての字幕が読まれる(self, 字幕ファイル):
        cues = read_srt_cues(字幕ファイル)

        assert len(cues) == 3

    def test_時刻が秒に変換される(self, 字幕ファイル):
        cues = read_srt_cues(字幕ファイル)

        assert cues[0]["start"] == 1.0
        assert cues[0]["end"] == 3.0

    def test_長さ0の字幕も捨てずに読む(self, 字幕ファイル):
        # 不具合を数えるための読み込みなので、本処理と違って捨ててはいけない
        cues = read_srt_cues(字幕ファイル)

        assert cues[1]["start"] == cues[1]["end"] == 5.0

    def test_複数行の本文は1つにつながる(self, tmp_path):
        path = tmp_path / "a.srt"
        path.write_text("1\n00:00:01,000 --> 00:00:02,000\n上の行\n下の行\n", "utf-8")

        assert read_srt_cues(path)[0]["text"] == "上の行 下の行"

    def test_空のファイルは空のリストになる(self, tmp_path):
        path = tmp_path / "empty.srt"
        path.write_text("", encoding="utf-8")

        assert read_srt_cues(path) == []

    def test_存在しないファイルはエラーになる(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_srt_cues(tmp_path / "ない.srt")


class Test正解字幕の読み込み:
    def test_各行が時刻と本文になる(self, 正解ファイル):
        truth = read_truth_csv(正解ファイル)

        assert len(truth) == 3
        assert truth[0]["start"] == 1.5
        assert truth[0]["text"] == "おはようございます"

    def test_話者も読まれる(self, 正解ファイル):
        assert read_truth_csv(正解ファイル)[1]["speaker"] == "花子"

    def test_必要な列が無ければエラーになる(self, tmp_path):
        path = tmp_path / "変.csv"
        path.write_text("列A,列B\n1,2\n", encoding="utf-8")

        with pytest.raises(ValueError, match="列が見つかりません"):
            read_truth_csv(path)


class Test本文の正規化:
    def test_話者名と効果音と記号が取り除かれる(self):
        assert normalize_subtitle_text("(太郎)[足音] おはよう、ございます！") == (
            "おはようございます"
        )

    def test_心の声の山括弧も取り除かれる(self):
        assert normalize_subtitle_text("<熱すぎる…>") == "熱すぎる"

    def test_音符だけの字幕は空になる(self):
        assert normalize_subtitle_text("♬") == ""


class Testずれの計測:
    def test_文字が一致する字幕どうしが対応付く(self, 字幕ファイル, 正解ファイル):
        offsets = measure_offsets(
            read_srt_cues(字幕ファイル), read_truth_csv(正解ファイル)
        )

        対応 = {o["text"]: o for o in offsets}
        assert "おはよう ございます" in str(list(対応))

    def test_開始が早い字幕は負のずれになる(self, 字幕ファイル, 正解ファイル):
        offsets = measure_offsets(
            read_srt_cues(字幕ファイル), read_truth_csv(正解ファイル)
        )

        最初 = offsets[0]
        assert 最初["start_offset"] == pytest.approx(-0.5)

    def test_時間の離れた同じ文は対応付けない(self, tmp_path, 正解ファイル):
        path = tmp_path / "b.srt"
        path.write_text(
            "1\n00:05:00,000 --> 00:05:02,000\nおはようございます\n", "utf-8"
        )

        offsets = measure_offsets(read_srt_cues(path), read_truth_csv(正解ファイル))

        assert offsets == []

    def test_短すぎる本文は対応付けない(self, tmp_path, 正解ファイル):
        path = tmp_path / "c.srt"
        path.write_text("1\n00:00:05,000 --> 00:00:06,000\nえ？\n", "utf-8")

        offsets = measure_offsets(read_srt_cues(path), read_truth_csv(正解ファイル))

        assert offsets == []


class Test統計:
    def test_中央値と平均とばらつきが出る(self):
        offsets = [
            {"start_offset": -1.0, "end_offset": -1.0},
            {"start_offset": -0.5, "end_offset": -0.5},
            {"start_offset": 0.0, "end_offset": 0.0},
        ]

        summary = summarize_offsets(offsets)

        assert summary["count"] == 3
        assert summary["start_median"] == pytest.approx(-0.5)
        assert summary["start_mean"] == pytest.approx(-0.5)
        assert summary["start_stdev"] > 0

    def test_半秒以内の件数が数えられる(self):
        offsets = [
            {"start_offset": -0.4, "end_offset": 0.0},
            {"start_offset": -2.0, "end_offset": 0.0},
        ]

        assert summarize_offsets(offsets)["within_half_sec"] == 1

    def test_1件もなければ件数0で統計はNone(self):
        summary = summarize_offsets([])

        assert summary["count"] == 0
        assert summary["start_median"] is None


class Test不具合の洗い出し:
    def test_長さ0の字幕が見つかる(self, 字幕ファイル):
        zero = find_zero_length_cues(read_srt_cues(字幕ファイル))

        assert len(zero) == 1
        assert zero[0]["text"] == "え？"

    def test_1文字あたりの表示が長すぎる字幕が見つかる(self, 字幕ファイル):
        long_cues = find_long_cues(read_srt_cues(字幕ファイル))

        assert [c["text"] for c in long_cues] == ["[街のざわめき] 平和だな"]

    def test_普通の長さの字幕は長すぎ扱いにならない(self, tmp_path):
        path = tmp_path / "d.srt"
        path.write_text(
            "1\n00:00:01,000 --> 00:00:03,000\nおはようございます\n", "utf-8"
        )

        assert find_long_cues(read_srt_cues(path)) == []
