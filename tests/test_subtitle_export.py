"""対応表CSVの出力と字幕SRT生成の特性テスト。

リファクタリング前の ``subtitle_matcher.export_results_to_csv`` と
``subtitle_exporter.py`` の振る舞いを固定する。分割後は
``src/subtitle/report.py`` / ``src/subtitle/exporter.py`` に対して同じ期待値を保つ。
"""

from __future__ import annotations

import csv

import pytest

from src.subtitle_gen import (
    format_subtitle_text,
    generate_srt,
    generate_srt_content,
    load_subtitle_data,
    write_srt_file,
)
from src.common.timecode import time_str_to_seconds
from src.config import MIN_SUBTITLE_SEC
from src.subtitle.report import export_results_to_csv

#: 対応表CSVの列。順序も含めて後段（字幕生成・Web UI）が依存する。
対応表の列 = [
    "type",
    "script_start_id",
    "script_end_id",
    "script_speaker",
    "script_dialogue",
    "stt_start_id",
    "stt_end_id",
    "stt_speaker",
    "stt_text",
    "start_time",
    "end_time",
    "speaker",
    "subtitle_text",
]


def _対応表を読む(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def 台本():
    return [
        {"id": 0, "speaker": "太郎", "dialogue": "おはよう"},
        {"id": 1, "speaker": "花子", "dialogue": "おはようございます"},
        {"id": 2, "speaker": "太郎", "dialogue": "いい天気だね"},
    ]


@pytest.fixture
def 音声認識():
    return [
        {
            "id": 0,
            "start": "00:00:01,000",
            "end": "00:00:02,000",
            "text": "おはよう",
            "stt_speaker": "SPEAKER_00",
        },
        {
            "id": 1,
            "start": "00:00:05,000",
            "end": "00:00:06,000",
            "text": "いい天気だね",
            "stt_speaker": "SPEAKER_01",
        },
        {
            "id": 2,
            "start": "00:00:09,000",
            "end": "00:00:10,000",
            "text": "ええ",
            "stt_speaker": "SPEAKER_01",
        },
    ]


@pytest.fixture
def マッチ結果():
    return [
        {
            "script_ng": {
                "id": 0,
                "text": "おはよう",
                "original_ids": [0],
                "n": 1,
                "speaker": "太郎",
            },
            "stt_ng": {"id": 0, "text": "おはよう", "original_ids": [0], "n": 1},
            "similarity": 0.95,
        },
        {
            "script_ng": {
                "id": 2,
                "text": "いい天気だね",
                "original_ids": [2],
                "n": 1,
                "speaker": "太郎",
            },
            "stt_ng": {"id": 1, "text": "いい天気だね", "original_ids": [1], "n": 1},
            "similarity": 0.90,
        },
    ]


@pytest.fixture
def 対応表(tmp_path, 台本, 音声認識, マッチ結果):
    出力先 = tmp_path / "対応表.csv"
    export_results_to_csv(
        台本, 音声認識, マッチ結果, {0, 2}, {0, 1}, filename=str(出力先)
    )
    return _対応表を読む(出力先)


class Test対応表CSVの出力:
    """export_results_to_csv — 時系列に並べた対応表を書き出す。"""

    def test_列構成が固定の順序で出力される(self, 対応表):
        assert list(対応表[0].keys()) == 対応表の列

    def test_マッチと未使用の行がすべて出力される(self, 対応表):
        # Matched 2件 + Unmatched_Script 1件 + Unmatched_STT 1件
        assert len(対応表) == 4
        assert [row["type"] for row in 対応表] == [
            "Matched",
            "Unmatched_Script",
            "Matched",
            "Unmatched_STT",
        ]

    def test_未使用の台本はマッチ行の台本idの直前に差し込まれる(self, 対応表):
        未使用台本 = 対応表[1]

        assert 未使用台本["script_start_id"] == "1"
        assert 未使用台本["script_dialogue"] == "おはようございます"

    def test_マッチ行の時刻は元の音声認識セグメントから引かれる(self, 対応表):
        assert 対応表[0]["start_time"] == "00:00:01,000"
        assert 対応表[0]["end_time"] == "00:00:02,000"

    def test_未使用台本の時刻は前後の空きに等分で補完される(self, 対応表):
        # 直前の Matched の終了 2 秒 〜 直後の Matched の開始 5 秒 を 1 件で埋める
        assert 対応表[1]["start_time"] == "00:00:02,000"
        assert 対応表[1]["end_time"] == "00:00:05,000"

    def test_台本に話者があるときは台本の話者が採用される(self, 対応表):
        assert 対応表[0]["speaker"] == "太郎"
        assert 対応表[0]["subtitle_text"] == "おはよう"

    def test_未使用の音声認識には音声認識の話者と本文が入る(self, 対応表):
        未使用字幕 = 対応表[3]

        assert 未使用字幕["speaker"] == "SPEAKER_01"
        assert 未使用字幕["subtitle_text"] == "ええ"
        assert 未使用字幕["script_start_id"] == ""

    def test_台本に話者がないときは音声認識の話者で補われる(self, tmp_path, 音声認識):
        台本 = [{"id": 0, "speaker": "", "dialogue": "おはよう"}]
        マッチ = [
            {
                "script_ng": {
                    "id": 0,
                    "text": "おはよう",
                    "original_ids": [0],
                    "n": 1,
                    "speaker": "",
                },
                "stt_ng": {"id": 0, "text": "おはよう", "original_ids": [0], "n": 1},
                "similarity": 0.9,
            }
        ]
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(
            台本, 音声認識[:1], マッチ, {0}, {0}, filename=str(出力先)
        )

        assert _対応表を読む(出力先)[0]["speaker"] == "SPEAKER_00"

    def test_複数idのngramは開始idと終了idが両端になる(self, tmp_path, 音声認識):
        台本 = [
            {"id": 0, "speaker": "太郎", "dialogue": "おはよう"},
            {"id": 1, "speaker": "太郎", "dialogue": "いい天気だね"},
        ]
        マッチ = [
            {
                "script_ng": {
                    "id": 0,
                    "text": "おはよう いい天気だね",
                    "original_ids": [0, 1],
                    "n": 2,
                    "speaker": "太郎",
                },
                "stt_ng": {
                    "id": 0,
                    "text": "おはよう いい天気だね",
                    "original_ids": [0, 1],
                    "n": 2,
                },
                "similarity": 0.9,
            }
        ]
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(
            台本, 音声認識[:2], マッチ, {0, 1}, {0, 1}, filename=str(出力先)
        )
        行 = _対応表を読む(出力先)[0]

        assert (行["script_start_id"], 行["script_end_id"]) == ("0", "1")
        assert (行["stt_start_id"], 行["stt_end_id"]) == ("0", "1")
        assert 行["start_time"] == "00:00:01,000"
        assert 行["end_time"] == "00:00:06,000"

    def test_マッチが1件もなくても未使用行だけで出力される(
        self, tmp_path, 台本, 音声認識
    ):
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(台本, 音声認識, [], set(), set(), filename=str(出力先))
        行 = _対応表を読む(出力先)

        assert len(行) == 6
        assert {row["type"] for row in 行} == {"Unmatched_STT", "Unmatched_Script"}

    def test_BOM付きUTF8で書き出される(self, tmp_path, 台本, 音声認識, マッチ結果):
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(
            台本, 音声認識, マッチ結果, {0, 2}, {0, 1}, filename=str(出力先)
        )

        assert 出力先.read_bytes().startswith(b"\xef\xbb\xbf")


class Test字幕テキストの整形:
    """format_subtitle_text — 話者が変わったときだけ話者名を前置する。"""

    def test_直前と話者が変わったら話者名が前置される(self):
        assert format_subtitle_text("太郎", "おはよう", "花子") == "(太郎)おはよう"

    def test_最初の字幕には話者名が前置される(self):
        assert format_subtitle_text("太郎", "おはよう", None) == "(太郎)おはよう"

    def test_直前と話者が同じなら本文だけになる(self):
        assert format_subtitle_text("太郎", "おはよう", "太郎") == "おはよう"

    def test_話者が空欄なら本文だけになる(self):
        assert format_subtitle_text("", "おはよう", "太郎") == "おはよう"


class TestSRTコンテンツの生成:
    """generate_srt_content — 対応表データから SRT 本文を組み立てる。"""

    def test_ブロックが1から連番で採番される(self):
        データ = [
            {
                "start_time": "00:00:01,000",
                "end_time": "00:00:02,000",
                "speaker": "太郎",
                "subtitle_text": "おはよう",
            },
            {
                "start_time": "00:00:03,000",
                "end_time": "00:00:04,000",
                "speaker": "花子",
                "subtitle_text": "おはようございます",
            },
        ]

        srt = generate_srt_content(データ)

        assert srt == (
            "1\n00:00:01,000 --> 00:00:02,000\n(太郎)おはよう\n"
            "\n"
            "2\n00:00:03,000 --> 00:00:04,000\n(花子)おはようございます\n"
        )

    def test_同じ話者が続くと2件目以降は話者名が省かれる(self):
        データ = [
            {
                "start_time": "00:00:01,000",
                "end_time": "00:00:02,000",
                "speaker": "太郎",
                "subtitle_text": "おはよう",
            },
            {
                "start_time": "00:00:03,000",
                "end_time": "00:00:04,000",
                "speaker": "太郎",
                "subtitle_text": "いい天気だね",
            },
        ]

        srt = generate_srt_content(データ)

        assert "(太郎)おはよう" in srt
        assert "\nいい天気だね\n" in srt

    def test_話者名の前後の空白は除去される(self):
        データ = [
            {
                "start_time": "00:00:01,000",
                "end_time": "00:00:02,000",
                "speaker": " 太郎 ",
                "subtitle_text": "おはよう",
            }
        ]

        assert "(太郎)おはよう" in generate_srt_content(データ)

    def test_話者が空欄の次の行は必ず話者名が付く(self):
        データ = [
            {
                "start_time": "00:00:01,000",
                "end_time": "00:00:02,000",
                "speaker": "太郎",
                "subtitle_text": "おはよう",
            },
            {
                "start_time": "00:00:03,000",
                "end_time": "00:00:04,000",
                "speaker": "",
                "subtitle_text": "……",
            },
            {
                "start_time": "00:00:05,000",
                "end_time": "00:00:06,000",
                "speaker": "太郎",
                "subtitle_text": "いい天気だね",
            },
        ]

        srt = generate_srt_content(データ)

        assert "\n……\n" in srt
        assert "(太郎)いい天気だね" in srt

    def test_空のデータからは空文字が返る(self):
        assert generate_srt_content([]) == ""

    def test_番号付きのUnknownはUnknownと表示される(self):
        データ = [
            {
                "start_time": "00:00:01,000",
                "end_time": "00:00:02,000",
                "speaker": "Unknown_05",
                "subtitle_text": "平和だな",
            }
        ]

        assert "(Unknown)平和だな" in generate_srt_content(データ)

    def test_番号違いのUnknownが続くと2件目は話者名が省かれる(self):
        データ = [
            {
                "start_time": "00:00:01,000",
                "end_time": "00:00:02,000",
                "speaker": "Unknown_04",
                "subtitle_text": "えっ",
            },
            {
                "start_time": "00:00:03,000",
                "end_time": "00:00:04,000",
                "speaker": "Unknown_06",
                "subtitle_text": "なに？",
            },
        ]

        assert "\nなに？\n" in generate_srt_content(データ)


class Test対応表からの字幕データ読み込み:
    """load_subtitle_data — 字幕生成に必要な4列だけを取り出す。"""

    def _対応表を書く(self, path, rows, header=None):
        header = header or ["start_time", "end_time", "speaker", "subtitle_text"]
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_必要な4列だけが取り出される(self, tmp_path):
        path = self._対応表を書く(
            tmp_path / "in.csv",
            [
                {
                    "type": "Matched",
                    "start_time": "00:00:01,000",
                    "end_time": "00:00:02,000",
                    "speaker": "太郎",
                    "subtitle_text": "おはよう",
                }
            ],
            header=["type", "start_time", "end_time", "speaker", "subtitle_text"],
        )

        データ = load_subtitle_data(str(path))

        assert データ == [
            {
                "start_time": "00:00:01,000",
                "end_time": "00:00:02,000",
                "speaker": "太郎",
                "subtitle_text": "おはよう",
            }
        ]

    def test_話者が空欄の行は残る(self, tmp_path):
        path = self._対応表を書く(
            tmp_path / "in.csv",
            [
                {
                    "start_time": "00:00:01,000",
                    "end_time": "00:00:02,000",
                    "speaker": "",
                    "subtitle_text": "……",
                }
            ],
        )

        assert len(load_subtitle_data(str(path))) == 1

    def test_話者が空欄でも警告は出ない(self, tmp_path, caplog):
        # 話者名の空欄は仕様どおりの正常系。採用するのに「スキップします」と
        # 警告すると、本当の警告が埋もれる。
        path = self._対応表を書く(
            tmp_path / "in.csv",
            [
                {
                    "start_time": "00:00:01,000",
                    "end_time": "00:00:02,000",
                    "speaker": "",
                    "subtitle_text": "……",
                }
            ],
        )

        with caplog.at_level("WARNING"):
            load_subtitle_data(str(path))

        assert caplog.records == []

    @pytest.mark.parametrize("欠損列", ["start_time", "end_time", "subtitle_text"])
    def test_時刻か本文が空の行は捨てられる(self, tmp_path, 欠損列):
        行 = {
            "start_time": "00:00:01,000",
            "end_time": "00:00:02,000",
            "speaker": "太郎",
            "subtitle_text": "おはよう",
        }
        行[欠損列] = ""
        path = self._対応表を書く(tmp_path / "in.csv", [行])

        assert load_subtitle_data(str(path)) == []

    @pytest.mark.parametrize("欠損列", ["start_time", "end_time", "subtitle_text"])
    def test_時刻か本文が空の行はスキップを警告する(self, tmp_path, caplog, 欠損列):
        行 = {
            "start_time": "00:00:01,000",
            "end_time": "00:00:02,000",
            "speaker": "太郎",
            "subtitle_text": "おはよう",
        }
        行[欠損列] = ""
        path = self._対応表を書く(tmp_path / "in.csv", [行])

        with caplog.at_level("WARNING"):
            load_subtitle_data(str(path))

        assert "スキップ" in caplog.text

    def _型つきの行(self, 種類: str, 本文: str) -> dict[str, str]:
        return {
            "type": 種類,
            "start_time": "00:00:01,000",
            "end_time": "00:00:02,000",
            "speaker": "",
            "subtitle_text": 本文,
        }

    def _型つきの対応表を書く(self, path, rows):
        return self._対応表を書く(
            path,
            rows,
            header=["type", "start_time", "end_time", "speaker", "subtitle_text"],
        )

    def test_本文が空の未使用音声認識は字幕にならない(self, tmp_path):
        path = self._型つきの対応表を書く(
            tmp_path / "in.csv", [self._型つきの行("Unmatched_STT", "")]
        )

        assert load_subtitle_data(str(path)) == []

    def test_本文が空の未使用音声認識では警告が出ない(self, tmp_path, caplog):
        path = self._型つきの対応表を書く(
            tmp_path / "in.csv", [self._型つきの行("Unmatched_STT", "")]
        )

        with caplog.at_level("WARNING"):
            load_subtitle_data(str(path))

        assert caplog.records == []

    def test_本文を書き足した未使用音声認識は字幕になる(self, tmp_path):
        path = self._型つきの対応表を書く(
            tmp_path / "in.csv", [self._型つきの行("Unmatched_STT", "うん")]
        )

        assert [d["subtitle_text"] for d in load_subtitle_data(str(path))] == ["うん"]

    def test_本文が空のマッチ行はスキップを警告する(self, tmp_path, caplog):
        path = self._型つきの対応表を書く(
            tmp_path / "in.csv", [self._型つきの行("Matched", "")]
        )

        with caplog.at_level("WARNING"):
            load_subtitle_data(str(path))

        assert "スキップ" in caplog.text

    def test_必要な列がないCSVからは何も読めない(self, tmp_path):
        path = self._対応表を書く(
            tmp_path / "in.csv",
            [{"start_time": "00:00:01,000", "end_time": "00:00:02,000"}],
            header=["start_time", "end_time"],
        )

        assert load_subtitle_data(str(path)) == []

    def test_ファイルがない場合は空リストが返る(self, tmp_path):
        assert load_subtitle_data(str(tmp_path / "存在しない.csv")) == []


class TestSRTファイルの書き出し:
    """write_srt_file — BOM なし UTF-8 で書き出す。"""

    def test_内容がそのまま書き出される(self, tmp_path):
        出力先 = tmp_path / "out.srt"

        write_srt_file(str(出力先), "1\n00:00:01,000 --> 00:00:02,000\n本文\n")

        assert 出力先.read_text(encoding="utf-8") == (
            "1\n00:00:01,000 --> 00:00:02,000\n本文\n"
        )
        assert not 出力先.read_bytes().startswith(b"\xef\xbb\xbf")


class Test窓口の字幕生成:
    """generate_srt — 対応表CSV1本から字幕SRT1本を作る入口。"""

    def _対応表を書く(self, path, rows):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["start_time", "end_time", "speaker", "subtitle_text"]
            )
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_書き出した件数が返りSRTが作られる(self, tmp_path):
        対応表 = self._対応表を書く(
            tmp_path / "対応表.csv",
            [
                {
                    "start_time": "00:00:01,000",
                    "end_time": "00:00:02,000",
                    "speaker": "太郎",
                    "subtitle_text": "おはよう",
                },
                {
                    "start_time": "00:00:02,000",
                    "end_time": "00:00:03,000",
                    "speaker": "太郎",
                    "subtitle_text": "いい天気だね",
                },
            ],
        )
        出力先 = tmp_path / "字幕.srt"

        件数 = generate_srt(対応表, 出力先)

        assert 件数 == 2
        assert "(太郎)おはよう" in 出力先.read_text(encoding="utf-8")

    def test_対応表が無いときは0が返りSRTを作らない(self, tmp_path):
        出力先 = tmp_path / "字幕.srt"

        件数 = generate_srt(tmp_path / "存在しない.csv", 出力先)

        assert 件数 == 0
        assert not 出力先.exists()


class Testアドリブを残すかの切り替え:
    """台本CSVはアドリブがあり得るので、未使用の音声認識を残す（既定）。

    手動書き起こし（全文がある）では、マッチしなかった音声認識は幻聴・
    聞き間違い・BGMの歌詞なので落とす。
    """

    def test_既定では未使用の音声認識が残る(self, 対応表):
        未使用音声認識 = [r for r in 対応表 if r["type"] == "Unmatched_STT"]

        assert len(未使用音声認識) == 1
        assert 未使用音声認識[0]["subtitle_text"] == "ええ"
        assert 未使用音声認識[0]["speaker"] == "SPEAKER_01"

    def _落とす指定で書き出す(self, tmp_path, 台本, 音声認識, マッチ結果):
        出力先 = tmp_path / "対応表.csv"
        export_results_to_csv(
            台本,
            音声認識,
            マッチ結果,
            {0, 2},
            {0, 1},
            filename=str(出力先),
            keep_unmatched_stt=False,
        )
        return _対応表を読む(出力先)

    def test_落とす指定でも未使用の音声認識は対応表に出る(
        self, tmp_path, 台本, 音声認識, マッチ結果
    ):
        行 = self._落とす指定で書き出す(tmp_path, 台本, 音声認識, マッチ結果)

        未使用音声認識 = [r for r in 行 if r["type"] == "Unmatched_STT"]
        assert [r["stt_start_id"] for r in 未使用音声認識] == ["2"]

    def test_落とす指定の未使用の音声認識は字幕の本文と話者が空になる(
        self, tmp_path, 台本, 音声認識, マッチ結果
    ):
        行 = self._落とす指定で書き出す(tmp_path, 台本, 音声認識, マッチ結果)

        未使用音声認識 = [r for r in 行 if r["type"] == "Unmatched_STT"][0]
        assert (未使用音声認識["subtitle_text"], 未使用音声認識["speaker"]) == ("", "")

    def test_落とす指定の未使用の音声認識には音声認識の本文と時刻が入る(
        self, tmp_path, 台本, 音声認識, マッチ結果
    ):
        行 = self._落とす指定で書き出す(tmp_path, 台本, 音声認識, マッチ結果)

        未使用音声認識 = [r for r in 行 if r["type"] == "Unmatched_STT"][0]
        assert (
            未使用音声認識["stt_text"],
            未使用音声認識["stt_speaker"],
            未使用音声認識["start_time"],
            未使用音声認識["end_time"],
        ) == ("ええ", "SPEAKER_01", "00:00:09,000", "00:00:10,000")

    def test_落とす指定なら未使用の音声認識は字幕の本文に入らない(
        self, tmp_path, 台本, 音声認識, マッチ結果
    ):
        行 = self._落とす指定で書き出す(tmp_path, 台本, 音声認識, マッチ結果)

        assert all("ええ" not in r["subtitle_text"] for r in 行)

    def test_落とす指定でマッチが0件でも音声認識は全部出る(
        self, tmp_path, 台本, 音声認識
    ):
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(
            台本,
            音声認識,
            [],
            set(),
            set(),
            filename=str(出力先),
            keep_unmatched_stt=False,
        )

        行 = _対応表を読む(出力先)
        assert [r["stt_start_id"] for r in 行 if r["type"] == "Unmatched_STT"] == [
            "0",
            "1",
            "2",
        ]

    def test_どちらの指定でも書き起こしの行は全部残る(
        self, tmp_path, 台本, 音声認識, マッチ結果
    ):
        台詞 = sorted(s["dialogue"] for s in 台本)

        for 残すか in (True, False):
            出力先 = tmp_path / f"対応表_{残すか}.csv"
            export_results_to_csv(
                台本,
                音声認識,
                マッチ結果,
                {0, 2},
                {0, 1},
                filename=str(出力先),
                keep_unmatched_stt=残すか,
            )

            台本の行 = [r for r in _対応表を読む(出力先) if r["script_dialogue"]]
            assert sorted(r["script_dialogue"] for r in 台本の行) == 台詞


class Test未使用台本の時刻が空きを得る:
    """音声認識を落とす指定のときは、その時間が未使用台本の空きになる。"""

    def _素材(self):
        台本 = [
            {"id": 0, "speaker": "太郎", "dialogue": "おはよう"},
            {"id": 1, "speaker": "花子", "dialogue": "声にならない台詞"},
            {"id": 2, "speaker": "太郎", "dialogue": "いい天気だね"},
        ]
        音声認識 = [
            {
                "id": 0,
                "start": "00:00:01,000",
                "end": "00:00:02,000",
                "text": "おはよう",
                "stt_speaker": "SPEAKER_00",
            },
            {
                "id": 1,
                "start": "00:00:02,000",
                "end": "00:00:03,000",
                "text": "ううん",
                "stt_speaker": "SPEAKER_01",
            },
            {
                "id": 2,
                "start": "00:00:08,000",
                "end": "00:00:09,000",
                "text": "いい天気だね",
                "stt_speaker": "SPEAKER_00",
            },
        ]
        マッチ = [
            {
                "script_ng": {
                    "id": 0,
                    "text": "おはよう",
                    "original_ids": [0],
                    "n": 1,
                    "speaker": "太郎",
                },
                "stt_ng": {"id": 0, "text": "おはよう", "original_ids": [0], "n": 1},
                "similarity": 0.95,
            },
            {
                "script_ng": {
                    "id": 2,
                    "text": "いい天気だね",
                    "original_ids": [2],
                    "n": 1,
                    "speaker": "太郎",
                },
                "stt_ng": {
                    "id": 2,
                    "text": "いい天気だね",
                    "original_ids": [2],
                    "n": 1,
                },
                "similarity": 0.90,
            },
        ]
        return 台本, 音声認識, マッチ

    def test_落とす指定なら未使用台本が長さ0にならない(self, tmp_path):
        台本, 音声認識, マッチ = self._素材()
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(
            台本,
            音声認識,
            マッチ,
            {0, 2},
            {0, 2},
            filename=str(出力先),
            keep_unmatched_stt=False,
        )

        未使用台本 = [
            r for r in _対応表を読む(出力先) if r["type"] == "Unmatched_Script"
        ]
        assert 未使用台本[0]["start_time"] == "00:00:02,000"
        assert 未使用台本[0]["end_time"] == "00:00:08,000"

    def test_落とす指定の未使用の音声認識はid順の位置で未使用台本より前に並ぶ(
        self, tmp_path
    ):
        台本, 音声認識, マッチ = self._素材()
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(
            台本,
            音声認識,
            マッチ,
            {0, 2},
            {0, 2},
            filename=str(出力先),
            keep_unmatched_stt=False,
        )

        行 = _対応表を読む(出力先)
        assert [(r["type"], r["stt_start_id"]) for r in 行] == [
            ("Matched", "0"),
            ("Unmatched_STT", "1"),
            ("Unmatched_Script", ""),
            ("Matched", "2"),
        ]


class Test字幕にしない未使用音声認識は時刻の補完で無視される:
    """手動書き起こし入力の未使用の音声認識は、対応表には出すが字幕にしない。

    字幕にしない行から時間を借りたり、その行の時刻を空きの端に使ったりすると、
    できあがる字幕が変わってしまう。字幕にする行だけで時刻を補う。
    """

    def _書き出す(self, tmp_path) -> list[dict[str, str]]:
        台本 = [
            {"id": 0, "speaker": "太郎", "dialogue": "おはよう"},
            {"id": 1, "speaker": "花子", "dialogue": "声にならない台詞"},
            {"id": 2, "speaker": "太郎", "dialogue": "いい天気だね"},
        ]
        # マッチ行の間の空きは 5.0〜5.2 の 0.2 秒だけで、そこを未使用の音声認識が埋める
        音声認識 = [
            {
                "id": 0,
                "start": "00:00:01,000",
                "end": "00:00:05,000",
                "text": "おはよう",
                "stt_speaker": "SPEAKER_00",
            },
            {
                "id": 1,
                "start": "00:00:05,000",
                "end": "00:00:05,200",
                "text": "ううん",
                "stt_speaker": "SPEAKER_01",
            },
            {
                "id": 2,
                "start": "00:00:05,200",
                "end": "00:00:06,000",
                "text": "いい天気だね",
                "stt_speaker": "SPEAKER_00",
            },
        ]
        マッチ = [
            {
                "script_ng": {
                    "id": 0,
                    "text": "おはよう",
                    "original_ids": [0],
                    "n": 1,
                    "speaker": "太郎",
                },
                "stt_ng": {"id": 0, "text": "おはよう", "original_ids": [0], "n": 1},
                "similarity": 0.95,
            },
            {
                "script_ng": {
                    "id": 2,
                    "text": "いい天気だね",
                    "original_ids": [2],
                    "n": 1,
                    "speaker": "太郎",
                },
                "stt_ng": {
                    "id": 2,
                    "text": "いい天気だね",
                    "original_ids": [2],
                    "n": 1,
                },
                "similarity": 0.90,
            },
        ]
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(
            台本,
            音声認識,
            マッチ,
            {0, 2},
            {0, 2},
            filename=str(出力先),
            keep_unmatched_stt=False,
        )

        return _対応表を読む(出力先)

    def test_未使用台本は直前のマッチ行から時間を借りる(self, tmp_path):
        行 = self._書き出す(tmp_path)

        前の行 = [r for r in 行 if r["type"] == "Matched"][0]
        未使用台本 = [r for r in 行 if r["type"] == "Unmatched_Script"][0]
        # 足りない 0.3 秒（0.5 - 0.2）を前のマッチ行から借りる
        assert (前の行["end_time"], 未使用台本["start_time"]) == (
            "00:00:04,700",
            "00:00:04,700",
        )

    def test_字幕にしない音声認識の時刻は変わらない(self, tmp_path):
        行 = self._書き出す(tmp_path)

        未使用音声認識 = [r for r in 行 if r["type"] == "Unmatched_STT"][0]
        assert (未使用音声認識["start_time"], 未使用音声認識["end_time"]) == (
            "00:00:05,000",
            "00:00:05,200",
        )

    def test_落とす指定の対応表から作る字幕は台本の行だけになる(self, tmp_path):
        行 = self._書き出す(tmp_path)
        対応表 = tmp_path / "編集済み.csv"
        with open(対応表, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=対応表の列)
            writer.writeheader()
            writer.writerows(行)

        字幕 = load_subtitle_data(str(対応表))

        assert [d["subtitle_text"] for d in 字幕] == [
            "おはよう",
            "声にならない台詞",
            "いい天気だね",
        ]


class Test空きが無い未使用台本の最低表示時間:
    """前のマッチ行の終わりから時間を借り、長さ0の字幕を作らない。

    実機の15分素材で `276.640 --> 276.640` のような長さ0の字幕が4件出ていた。
    マッチ行が隙間なく並んでいる所に未使用台本が挟まると、等分する空きが
    無くなるため。
    """

    def _素材(self, 台本の台詞: list[str]):
        台本 = [{"id": 0, "speaker": "太郎", "dialogue": "おはよう"}]
        台本 += [
            {"id": i + 1, "speaker": "花子", "dialogue": 台詞}
            for i, 台詞 in enumerate(台本の台詞)
        ]
        台本.append({"id": len(台本), "speaker": "太郎", "dialogue": "いい天気だね"})
        最後 = 台本[-1]["id"]
        # 2つのマッチ行が隙間なく並ぶ（1.0〜5.0 と 5.0〜6.0）
        音声認識 = [
            {
                "id": 0,
                "start": "00:00:01,000",
                "end": "00:00:05,000",
                "text": "おはよう",
                "stt_speaker": "SPEAKER_00",
            },
            {
                "id": 1,
                "start": "00:00:05,000",
                "end": "00:00:06,000",
                "text": "いい天気だね",
                "stt_speaker": "SPEAKER_00",
            },
        ]
        マッチ = [
            {
                "script_ng": {
                    "id": 0,
                    "text": "おはよう",
                    "original_ids": [0],
                    "n": 1,
                    "speaker": "太郎",
                },
                "stt_ng": {"id": 0, "text": "おはよう", "original_ids": [0], "n": 1},
                "similarity": 0.95,
            },
            {
                "script_ng": {
                    "id": 最後,
                    "text": "いい天気だね",
                    "original_ids": [最後],
                    "n": 1,
                    "speaker": "太郎",
                },
                "stt_ng": {
                    "id": 1,
                    "text": "いい天気だね",
                    "original_ids": [1],
                    "n": 1,
                },
                "similarity": 0.90,
            },
        ]
        return 台本, 音声認識, マッチ, 最後

    def _書き出す(self, tmp_path, 台本の台詞: list[str]) -> list[dict[str, str]]:
        台本, 音声認識, マッチ, 最後 = self._素材(台本の台詞)
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(
            台本,
            音声認識,
            マッチ,
            {0, 最後},
            {0, 1},
            filename=str(出力先),
            keep_unmatched_stt=False,
        )

        return _対応表を読む(出力先)

    def test_空きが無くても長さ0にならない(self, tmp_path):
        行 = self._書き出す(tmp_path, ["声にならない台詞"])

        未使用台本 = [r for r in 行 if r["type"] == "Unmatched_Script"][0]
        長さ = time_str_to_seconds(未使用台本["end_time"]) - time_str_to_seconds(
            未使用台本["start_time"]
        )
        assert 長さ >= MIN_SUBTITLE_SEC

    def test_借りた分だけ前の行の終わりが早まる(self, tmp_path):
        行 = self._書き出す(tmp_path, ["声にならない台詞"])

        前の行 = [r for r in 行 if r["type"] == "Matched"][0]
        未使用台本 = [r for r in 行 if r["type"] == "Unmatched_Script"][0]

        assert 前の行["end_time"] == 未使用台本["start_time"], (
            "字幕が重なってはいけない"
        )
        assert time_str_to_seconds(前の行["end_time"]) < 5.0, "前の行から借りていない"

    def test_前の行を食いつぶさない(self, tmp_path):
        # 10件ぶん必要でも、前の行（1.0〜5.0の4秒）の半分までしか借りない
        行 = self._書き出す(tmp_path, [f"台詞{i}" for i in range(10)])

        前の行 = [r for r in 行 if r["type"] == "Matched"][0]
        前の行の長さ = time_str_to_seconds(前の行["end_time"]) - time_str_to_seconds(
            前の行["start_time"]
        )
        assert 前の行の長さ >= 2.0, "前の行が半分より短くなっている"

    def test_並び順と時系列は崩れない(self, tmp_path):
        行 = self._書き出す(tmp_path, ["台詞A", "台詞B"])

        時刻 = [
            (time_str_to_seconds(r["start_time"]), time_str_to_seconds(r["end_time"]))
            for r in 行
        ]
        for (開始, 終了), (次の開始, _) in zip(時刻, 時刻[1:]):
            assert 開始 <= 終了
            assert 終了 <= 次の開始, "字幕が重なっている"

    def test_末尾の未使用台本も前の行から借りて表示される(self, tmp_path):
        台本 = [
            {"id": 0, "speaker": "太郎", "dialogue": "おはよう"},
            {"id": 1, "speaker": "花子", "dialogue": "最後の台詞"},
        ]
        音声認識 = [
            {
                "id": 0,
                "start": "00:00:01,000",
                "end": "00:00:05,000",
                "text": "おはよう",
                "stt_speaker": "SPEAKER_00",
            }
        ]
        マッチ = [
            {
                "script_ng": {
                    "id": 0,
                    "text": "おはよう",
                    "original_ids": [0],
                    "n": 1,
                    "speaker": "太郎",
                },
                "stt_ng": {"id": 0, "text": "おはよう", "original_ids": [0], "n": 1},
                "similarity": 0.95,
            }
        ]
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(台本, 音声認識, マッチ, {0}, {0}, filename=str(出力先))

        未使用台本 = [
            r for r in _対応表を読む(出力先) if r["type"] == "Unmatched_Script"
        ][0]
        長さ = time_str_to_seconds(未使用台本["end_time"]) - time_str_to_seconds(
            未使用台本["start_time"]
        )
        assert 長さ >= MIN_SUBTITLE_SEC

    def test_直前に行が無ければ借りずに警告を出す(self, tmp_path, caplog):
        台本 = [{"id": 0, "speaker": "太郎", "dialogue": "誰も話していない台詞"}]
        出力先 = tmp_path / "対応表.csv"

        export_results_to_csv(台本, [], [], set(), set(), filename=str(出力先))

        未使用台本 = _対応表を読む(出力先)[0]
        assert 未使用台本["start_time"] == 未使用台本["end_time"]
        assert "割り当てる時間がありません" in caplog.text
