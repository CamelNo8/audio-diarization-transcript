"""Web UI のファイル変換処理の特性テスト。

対象は窓口1・窓口3 の公開関数（文字起こしCSV→SRT、テキスト→台本CSV）。
"""

from __future__ import annotations

import csv
import io
import logging

from src.matching import script_csv_from_text
from src.subtitle.sound_effects import is_sound_only
from src.transcription import rebuild_srt_from_csv

TRANSCRIPT_HEADER = "start,end,speaker,text\n"


def _write_transcript_csv(path, body: str) -> None:
    path.write_text(TRANSCRIPT_HEADER + body, encoding="utf-8-sig")


def _read_script_rows(csv_bytes: bytes) -> list[list[str]]:
    return list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))


class Test文字起こしCSVからSRTへの変換:
    def test_話者名が本文の先頭に付与される(self, tmp_path):
        csv_path = tmp_path / "transcript.csv"
        srt_path = tmp_path / "out.srt"
        _write_transcript_csv(
            csv_path,
            "00:00:01:000,00:00:02:500,太郎,こんにちは\n"
            "00:00:03:000,00:00:04:000,花子,はじめまして\n",
        )

        count = rebuild_srt_from_csv(csv_path, srt_path)

        assert count == 2
        assert srt_path.read_text(encoding="utf-8") == (
            "1\n00:00:01,000 --> 00:00:02,500\n[太郎] こんにちは\n"
            "\n"
            "2\n00:00:03,000 --> 00:00:04,000\n[花子] はじめまして\n"
        )

    def test_話者が空欄の行は本文だけが書き出される(self, tmp_path):
        csv_path = tmp_path / "transcript.csv"
        srt_path = tmp_path / "out.srt"
        _write_transcript_csv(csv_path, "00:00:01:000,00:00:02:000,,本文のみ\n")

        rebuild_srt_from_csv(csv_path, srt_path)

        assert "[" not in srt_path.read_text(encoding="utf-8")
        assert "本文のみ" in srt_path.read_text(encoding="utf-8")

    def test_開始終了本文のいずれかが欠けた行は飛ばされる(self, tmp_path):
        csv_path = tmp_path / "transcript.csv"
        srt_path = tmp_path / "out.srt"
        _write_transcript_csv(
            csv_path,
            ",00:00:02:000,太郎,開始なし\n"
            "00:00:03:000,,太郎,終了なし\n"
            "00:00:05:000,00:00:06:000,太郎,\n"
            "00:00:07:000,00:00:08:000,太郎,有効な行\n",
        )

        count = rebuild_srt_from_csv(csv_path, srt_path)

        assert count == 1, "有効な1行だけが書き出されるはず"
        assert srt_path.read_text(encoding="utf-8").startswith("1\n")

    def test_有効な行が無いとき空のSRTが作られる(self, tmp_path):
        csv_path = tmp_path / "transcript.csv"
        srt_path = tmp_path / "out.srt"
        _write_transcript_csv(csv_path, "")

        count = rebuild_srt_from_csv(csv_path, srt_path)

        assert count == 0
        assert srt_path.read_text(encoding="utf-8") == ""

    def test_入力CSVが存在しないとき0を返しSRTを作らない(self, tmp_path):
        srt_path = tmp_path / "out.srt"

        count = rebuild_srt_from_csv(tmp_path / "missing.csv", srt_path)

        assert count == 0
        assert not srt_path.exists()


class Testテキストから台本CSVへの変換:
    def test_ヘッダ行が固定の5列で出力される(self):
        rows = _read_script_rows(script_csv_from_text("台詞".encode("utf-8")))

        assert rows[0] == ["id", "scene_id", "type", "speaker", "contents"]

    def test_話者付きの行が対話行として分解される(self):
        rows = _read_script_rows(
            script_csv_from_text("太郎: こんにちは".encode("utf-8"))
        )[1:]

        assert rows == [["1", "", "dialogue", "太郎", "こんにちは"]]

    def test_全角コロンでも話者が分解される(self):
        rows = _read_script_rows(
            script_csv_from_text("花子：おはよう".encode("utf-8"))
        )[1:]

        assert rows == [["1", "", "dialogue", "花子", "おはよう"]]

    def test_シャープ始まりの行はシーンになる(self):
        rows = _read_script_rows(script_csv_from_text("# 教室".encode("utf-8")))[1:]

        assert rows == [["1", "", "scene", "", "教室"]]

    def test_括弧で囲まれた行はシーンになる(self):
        rows = _read_script_rows(
            script_csv_from_text("（夕方の校庭）".encode("utf-8"))
        )[1:]

        assert rows == [["1", "", "scene", "", "夕方の校庭"]]

    def test_話者のない行は話者空欄の対話行になる(self):
        rows = _read_script_rows(script_csv_from_text("ただの地の文".encode("utf-8")))[
            1:
        ]

        assert rows == [["1", "", "dialogue", "", "ただの地の文"]]

    def test_空行は飛ばしてidが連番になる(self):
        text = "太郎: 一行目\n\n   \n花子: 三行目"

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert [row[0] for row in rows] == ["1", "2"]

    def test_話者名が32文字以上の行は話者として分解されない(self):
        # 話者名として認識される上限は31文字（正規表現 [^...]{0,30} + 先頭1文字）
        long_name = "あ" * 32
        text = f"{long_name}: 本文"

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert rows == [["1", "", "dialogue", "", text]]

    def test_話者名が31文字ちょうどなら話者として分解される(self):
        boundary_name = "あ" * 31
        text = f"{boundary_name}: 本文"

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert rows == [["1", "", "dialogue", boundary_name, "本文"]]

    def test_入力のBOMが除去され出力にBOMが付く(self):
        result = script_csv_from_text("﻿太郎: こんにちは".encode("utf-8"))

        assert result.startswith(b"\xef\xbb\xbf"), "Excel 互換のため BOM 付きで出力する"
        rows = _read_script_rows(result)[1:]
        assert rows[0][3] == "太郎", "入力側の BOM が話者名に混入しないこと"

    def test_空のテキストはヘッダだけのCSVになる(self):
        result = script_csv_from_text(b"")

        assert _read_script_rows(result) == [
            ["id", "scene_id", "type", "speaker", "contents"]
        ]


class Test書き起こしテキストのセル内改行:
    """表計算ソフトの書き出しで ``"…"`` に囲まれた折り返しを1つの台詞として読む。

    正解字幕の字幕列だけを ``.txt`` に書き出すと、セル内改行のある字幕は
    CSV の引用規則で囲まれて物理的に2行になる。
    """

    def test_引用で囲まれた2行が1つの台詞になる(self):
        text = '平和だな\r\n"一応大手と言われる\nゼネコンに入社し"\r\n何不自由ない37歳'

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert [row[0] for row in rows] == ["1", "2", "3"]

    def test_セル内の改行が本文に残る(self):
        text = '"一応大手と言われる\nゼネコンに入社し"'

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert rows[0][4] == "一応大手と言われる\nゼネコンに入社し"

    def test_囲みの引用符は本文に残らない(self):
        text = '"耐熱耐性獲得\n成功しました"'

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert '"' not in rows[0][4]

    def test_二重の引用符は1つに戻る(self):
        text = '"かぎ ""引用"" あり"'

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert rows[0][4] == 'かぎ "引用" あり'

    def test_話者名は1行目だけで判定され2行目は本文に繋がる(self):
        text = '"大賢者: 耐熱耐性獲得\n成功しました"'

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert rows[0][3:] == ["大賢者", "耐熱耐性獲得\n成功しました"]

    def test_引用の外の半角カンマは本文に残る(self):
        # 表計算ソフトのタブ区切り書き出しでは本文の半角カンマが引用されない
        rows = _read_script_rows(script_csv_from_text("あ,い".encode("utf-8")))[1:]

        assert rows[0][4] == "あ,い"

    def test_行末がCRCRLFでも空の台詞が増えない(self):
        # 手作業で編集した .txt に現れる改行の崩れ
        text = "一行目\r\r\n二行目\r\r\n"

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert [row[4] for row in rows] == ["一行目", "二行目"]

    def test_セル内の各行の前後の空白は落ちる(self):
        text = '"先輩！ \nん？"'

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert rows[0][4] == "先輩！\nん？"

    def test_改行が多すぎる台詞は警告になる(self, caplog):
        # 引用符の対応が崩れると以降が1つの台詞に吸い込まれるため気づけるようにする
        text = '"1\n2\n3\n4\n5\n6"'

        with caplog.at_level(logging.WARNING, logger="src.matching"):
            script_csv_from_text(text.encode("utf-8"))

        assert "改行" in caplog.text

    def test_改行が上限ちょうどなら警告にならない(self, caplog):
        text = '"1\n2\n3\n4\n5"'

        with caplog.at_level(logging.WARNING, logger="src.matching"):
            script_csv_from_text(text.encode("utf-8"))

        assert caplog.text == ""


def _台詞の一覧(text: str) -> list[str]:
    rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]
    return [row[4] for row in rows]


class Test書き起こしテキストの縦棒の改行:
    """半角の ``|`` は、1つの字幕を折り返して表示する位置を表す。"""

    def test_縦棒が本文の改行になる(self):
        assert _台詞の一覧("一応大手と言われる|ゼネコンに入社し") == [
            "一応大手と言われる\nゼネコンに入社し"
        ]

    def test_縦棒の前後の空白は落ちる(self):
        assert _台詞の一覧("先輩！ | ん？") == ["先輩！\nん？"]

    def test_縦棒だけの行は捨てられる(self):
        assert _台詞の一覧("平和だな\n|\n大学を出て") == ["平和だな", "大学を出て"]

    def test_全角の縦棒は本文に残る(self):
        assert _台詞の一覧("あ｜い") == ["あ｜い"]

    def test_話者名は縦棒の前だけで判定される(self):
        text = "大賢者: 確認しました|結果: 成功"

        rows = _read_script_rows(script_csv_from_text(text.encode("utf-8")))[1:]

        assert rows[0][3:] == ["大賢者", "確認しました\n結果: 成功"]


class Test書き起こしテキストの行番号:
    """すべての台詞が「数字＋タブ」で始まるときだけ、番号を取り除く。"""

    def test_全行に番号があれば取り除かれる(self):
        assert _台詞の一覧("1\t平和だな\n2\t大学を出て") == ["平和だな", "大学を出て"]

    def test_空行が混ざっていても番号は取り除かれる(self):
        assert _台詞の一覧("1\t平和だな\n\n2\t大学を出て\n") == [
            "平和だな",
            "大学を出て",
        ]

    def test_番号の無い行が1つでもあれば取り除かれない(self):
        assert _台詞の一覧("1\t平和だな\n大学を出て") == ["1\t平和だな", "大学を出て"]

    def test_番号の後ろにある本文の数字は残る(self):
        assert _台詞の一覧("94\t30歳童貞で") == ["30歳童貞で"]

    def test_タブの無い本文の数字は残る(self):
        assert _台詞の一覧("30歳童貞で\n40近い俺は") == ["30歳童貞で", "40近い俺は"]

    def test_番号だけの行は捨てられる(self):
        assert _台詞の一覧("1\t平和だな\n2\t\n3\t大学を出て") == [
            "平和だな",
            "大学を出て",
        ]

    def test_番号付きの効果音の行が効果音と判定される(self):
        台詞 = _台詞の一覧("1\t[街のざわめき]\n2\t平和だな")

        assert is_sound_only(台詞[0])

    def test_番号付きの行でも話者名が分解される(self):
        rows = _read_script_rows(
            script_csv_from_text("1\t太郎: こんにちは".encode("utf-8"))
        )[1:]

        assert rows == [["1", "", "dialogue", "太郎", "こんにちは"]]
