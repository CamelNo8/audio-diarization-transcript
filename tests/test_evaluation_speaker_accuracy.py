"""話者の認識率の評価（src/evaluation/speaker_accuracy.py）。

正解字幕の1行ごとに、時刻が重なる出力行の話者名で採点する。
"""

import unicodedata

import pytest

from src.evaluation.speaker_accuracy import (
    OutputLine,
    TruthLine,
    main,
    method_group,
    parse_truth_speakers,
    prepare_truth,
    read_output_log,
    score_line,
    summarize,
)


def _正解(start, end, *speakers, text="セリフ") -> TruthLine:
    return TruthLine(start, end, text, frozenset(speakers), filled=False)


def _出力(start, end, speaker, method="cluster", nearest="") -> OutputLine:
    return OutputLine(start, end, speaker, method, nearest)


class Test正解字幕の話者欄:
    def test_1人ならその人になる(self):
        assert parse_truth_speakers("三上") == {"三上"}

    def test_改行で区切られた2人は2人になる(self):
        assert parse_truth_speakers("ヴェルドラ\nスライム") == {
            "ヴェルドラ",
            "スライム",
        }

    def test_なしは除き中黒で区切られた人も分ける(self):
        assert parse_truth_speakers("なし\n沢渡・田村") == {"沢渡", "田村"}

    def test_なしだけなら空になる(self):
        assert parse_truth_speakers("なし") == frozenset()

    def test_空欄なら空になる(self):
        assert parse_truth_speakers("") == frozenset()

    def test_濁点が分かれた話者名は合成した形にそろう(self):
        分解 = unicodedata.normalize("NFD", "ヴェルドラ")

        assert parse_truth_speakers(分解) == {"ヴェルドラ"}


class Test正解字幕の下ごしらえ:
    def _行(self, speaker, text="セリフ", start=0.0):
        return {"start": start, "end": start + 1.0, "text": text, "speaker": speaker}

    def test_話者欄が空の行は直前の話者で埋まる(self):
        lines, _ = prepare_truth([self._行("三上"), self._行("", start=2.0)])

        assert lines[1].speakers == {"三上"}
        assert lines[1].filled is True

    def test_話者が書かれた行は埋めた扱いにならない(self):
        lines, _ = prepare_truth([self._行("三上")])

        assert lines[0].filled is False

    def test_効果音だけの行は母数から外れる(self):
        lines, excluded = prepare_truth(
            [self._行("なし", "[炎が燃え盛る音]"), self._行("", "♬")]
        )

        assert lines == []
        assert excluded["効果音・音楽"] == 2

    def test_効果音の行のあとの空欄はその前の話者で埋まる(self):
        lines, _ = prepare_truth(
            [self._行("三上"), self._行("なし", "[刃物が刺さる音]"), self._行("")]
        )

        assert lines[-1].speakers == {"三上"}

    def test_最初の話者より前の空欄は母数から外れる(self):
        lines, excluded = prepare_truth([self._行(""), self._行("三上")])

        assert len(lines) == 1
        assert excluded["話者が決まらない"] == 1

    def test_効果音とセリフが混ざった行はなしを除いた話者で残る(self):
        lines, _ = prepare_truth([self._行("なし\n沢渡・田村", "[女性の悲鳴] ん？")])

        assert lines[0].speakers == {"沢渡", "田村"}


class Test1人の行の採点:
    def test_話者が一致すれば正解(self):
        結果 = score_line(_正解(0, 2, "三上"), [_出力(0, 2, "三上")], lenient=False)

        assert (結果.correct, 結果.error, 結果.unknown) == (1.0, 0.0, 0.0)

    def test_別の実名なら誤り(self):
        結果 = score_line(_正解(0, 2, "三上"), [_出力(0, 2, "田村")], lenient=False)

        assert (結果.correct, 結果.error, 結果.unknown) == (0.0, 1.0, 0.0)

    def test_不明ラベルならUnknown(self):
        結果 = score_line(
            _正解(0, 2, "三上"), [_出力(0, 2, "Unknown_06")], lenient=False
        )

        assert (結果.correct, 結果.error, 結果.unknown) == (0.0, 0.0, 1.0)

    def test_重なる出力が無ければ出力なしで0点(self):
        結果 = score_line(_正解(0, 2, "三上"), [_出力(5, 6, "三上")], lenient=False)

        assert 結果.no_output is True
        assert 結果.correct == 0.0

    def test_端が接しているだけなら重なりに数えない(self):
        結果 = score_line(_正解(0, 2, "三上"), [_出力(2, 3, "三上")], lenient=False)

        assert 結果.no_output is True

    def test_一番長く重なる出力行で判定する(self):
        結果 = score_line(
            _正解(0, 3, "三上"),
            [_出力(0, 0.5, "田村"), _出力(0.5, 3, "三上")],
            lenient=False,
        )

        assert 結果.correct == 1.0


class Test複数人の行の採点:
    def test_2人とも当てれば1点(self):
        結果 = score_line(
            _正解(0, 4, "ヴェルドラ", "スライム"),
            [_出力(0, 2, "ヴェルドラ"), _出力(2, 4, "スライム")],
            lenient=False,
        )

        assert 結果.correct == 1.0

    def test_1人だけ当てて残りが不明なら半分がUnknown(self):
        結果 = score_line(
            _正解(0, 4, "ヴェルドラ", "スライム"),
            [_出力(0, 2, "ヴェルドラ"), _出力(2, 4, "Unknown_03")],
            lenient=False,
        )

        assert (結果.correct, 結果.error, 結果.unknown) == (0.5, 0.0, 0.5)

    def test_1人だけ当てて別の実名も出たら半分が誤り(self):
        結果 = score_line(
            _正解(0, 4, "ヴェルドラ", "スライム"),
            [_出力(0, 2, "ヴェルドラ"), _出力(2, 4, "大賢者")],
            lenient=False,
        )

        assert (結果.correct, 結果.error, 結果.unknown) == (0.5, 0.5, 0.0)

    def test_2人とも外せば0点(self):
        結果 = score_line(
            _正解(0, 4, "ヴェルドラ", "スライム"),
            [_出力(0, 4, "大賢者")],
            lenient=False,
        )

        assert (結果.correct, 結果.error) == (0.0, 1.0)


class Test話者名が空欄の出力の採点:
    """生成字幕では、対応する音声認識が無い行の話者名が空欄になる。"""

    def test_空欄は誤りではなく名前なしになる(self):
        score = score_line(_正解(0, 2, "三上"), [_出力(0, 2, "")], lenient=False)

        assert (score.nameless, score.error, score.unknown) == (1.0, 0.0, 0.0)

    def test_2人の行で1人だけ当てて残りが空欄なら半分が名前なし(self):
        outputs = [_出力(0, 1, "三上"), _出力(1, 2, "")]

        score = score_line(_正解(0, 2, "三上", "田村"), outputs, lenient=False)

        assert (score.correct, score.nameless) == (0.5, 0.5)

    def test_空欄と不明が混ざったらUnknownになる(self):
        outputs = [_出力(0, 1, "Unknown_05"), _出力(1, 2, "")]

        score = score_line(_正解(0, 2, "三上", "田村"), outputs, lenient=False)

        assert (score.unknown, score.nameless) == (1.0, 0.0)

    def test_集計に名前なしの割合が出る(self):
        scores = [
            score_line(_正解(0, 2, "三上"), [_出力(0, 2, "三上")], lenient=False),
            score_line(_正解(0, 2, "三上"), [_出力(0, 2, "")], lenient=False),
        ]

        assert summarize(scores)["nameless"] == 0.5


class Testゆるめの採点:
    """不明ラベルを、しきい値を無視した最寄りの話者に置き換えて採点する。"""

    def test_Unknown_NNは最寄りの話者として採点される(self):
        結果 = score_line(
            _正解(0, 2, "三上"),
            [_出力(0, 2, "Unknown_06", "segment", nearest="三上")],
            lenient=True,
        )

        assert 結果.correct == 1.0

    def test_最寄りが無いUnknownはUnknownのまま(self):
        結果 = score_line(
            _正解(0, 2, "三上"), [_出力(0, 2, "Unknown", "none")], lenient=True
        )

        assert 結果.unknown == 1.0

    def test_実名の行は置き換えない(self):
        結果 = score_line(
            _正解(0, 2, "三上"), [_出力(0, 2, "三上", nearest="田村")], lenient=True
        )

        assert 結果.correct == 1.0


class Test照合方法の分類:
    @pytest.mark.parametrize(
        ("method", "group"),
        [
            ("cluster", "クラスタ単位"),
            ("representative", "クラスタ単位"),
            ("outlier", "個別"),
            ("segment", "個別"),
            ("majority", "多数決"),
            ("none", "重なりなし"),
        ],
    )
    def test_照合方法が4つの分類にまとまる(self, method, group):
        assert method_group(method) == group

    def test_知らない照合方法はエラーになる(self):
        with pytest.raises(ValueError, match="unknown_method"):
            method_group("unknown_method")


class Test集計:
    def test_割合と照合方法別の件数が出る(self):
        scores = [
            score_line(_正解(0, 2, "三上"), [_出力(0, 2, "三上")], False),
            score_line(_正解(3, 4, "三上"), [_出力(3, 4, "田村", "cluster")], False),
            score_line(
                _正解(5, 6, "三上"), [_出力(5, 6, "Unknown_06", "segment")], False
            ),
            score_line(_正解(7, 8, "三上"), [], False),
        ]

        集計 = summarize(scores)

        assert 集計["rows"] == 4
        assert 集計["correct"] == pytest.approx(0.25)
        assert 集計["error"] == pytest.approx(0.25)
        assert 集計["unknown"] == pytest.approx(0.25)
        assert 集計["no_output"] == pytest.approx(0.25)
        assert 集計["by_method"]["クラスタ単位"]["error"] == 1
        assert 集計["by_method"]["個別"]["unknown"] == 1

    def test_誤りの内訳が正解と出力の組で数えられる(self):
        scores = [
            score_line(_正解(0, 1, "スライム"), [_出力(0, 1, "大賢者")], False),
            score_line(_正解(2, 3, "スライム"), [_出力(2, 3, "大賢者")], False),
        ]

        assert summarize(scores)["confusions"] == {("スライム", "大賢者"): 2}

    def test_採点する行が無くても割合は0になる(self):
        集計 = summarize([])

        assert (集計["rows"], 集計["correct"]) == (0, 0.0)


class Test出力ログの読み込み:
    def test_時刻が秒になり照合方法と最寄りが読める(self, tmp_path):
        path = tmp_path / "log.csv"
        path.write_text(
            "start,end,cluster_label,speaker,text,cosine_distance,match_method,nearest\n"
            "00:00:08:000,00:00:09:500,SPEAKER_06,Unknown_06,平和だな,0.65,segment,三上\n",
            encoding="utf-8",
        )

        lines = read_output_log(path)

        assert lines == [OutputLine(8.0, 9.5, "Unknown_06", "segment", "三上")]

    def test_濁点が分かれた話者名は合成した形にそろう(self, tmp_path):
        # Mac で作ったファイル名由来の話者名は「ウ＋濁点」に分かれていることがある
        分解 = unicodedata.normalize("NFD", "ヴェルドラ")
        path = tmp_path / "log.csv"
        path.write_text(
            "start,end,cluster_label,speaker,text,cosine_distance,match_method,nearest\n"
            f"00:00:01:000,00:00:02:000,SPEAKER_06,{分解},a,0.1,cluster,{分解}\n",
            encoding="utf-8",
        )

        line = read_output_log(path)[0]

        assert (line.speaker, line.nearest) == ("ヴェルドラ", "ヴェルドラ")

    def test_照合方法の列が無い古いログはエラーになる(self, tmp_path):
        path = tmp_path / "old.csv"
        path.write_text(
            "start,end,cluster_label,speaker,text,cosine_distance\n"
            "00:00:08:000,00:00:09:500,SPEAKER_06,三上,平和だな,0.1\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="match_method"):
            read_output_log(path)


class Testコマンド:
    def test_正解字幕とログから認識率を出して明細を書く(self, tmp_path):
        truth = tmp_path / "truth.csv"
        truth.write_text(
            "番号,開始時刻,終了時刻,話者,字幕\n"
            '1,"00:00:01,000","00:00:02,000",三上,こんにちは\n'
            '2,"00:00:03,000","00:00:04,000",,元気？\n',
            encoding="utf-8",
        )
        log = tmp_path / "log.csv"
        log.write_text(
            "start,end,cluster_label,speaker,text,cosine_distance,match_method,nearest\n"
            "00:00:01:000,00:00:02:000,SPEAKER_00,三上,こんにちは,0.1,cluster,三上\n"
            "00:00:03:000,00:00:04:000,SPEAKER_00,田村,元気？,0.2,cluster,田村\n",
            encoding="utf-8",
        )
        detail = tmp_path / "detail.csv"

        終了コード = main([str(truth), str(log), "--csv", str(detail)])

        assert 終了コード == 0
        明細 = detail.read_text(encoding="utf-8-sig").splitlines()
        assert len(明細) == 3
        assert "元気？" in 明細[2]
