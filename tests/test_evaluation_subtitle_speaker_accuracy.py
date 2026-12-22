"""生成字幕の話者名の正解率（src/evaluation/subtitle_speaker_accuracy.py）。"""

import csv
import unicodedata

import pytest

from src.evaluation.subtitle_speaker_accuracy import (
    build_report,
    main,
    read_subtitle_lines,
)

_ヘッダ = ["type", "start_time", "end_time", "speaker", "subtitle_text"]


def _対応表(tmp_path, *rows):
    path = tmp_path / "対応表.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([_ヘッダ, *rows])
    return path


def _行(秒, 話者, 本文="セリフ", 種類="Matched"):
    return [種類, f"00:00:0{秒},000", f"00:00:0{秒 + 1},000", 話者, 本文]


def _正解行(秒, 話者):
    return {"start": 秒, "end": 秒 + 1, "speaker": 話者, "text": "セリフ"}


class Test対応表の読み込み:
    def test_時刻が秒になり話者名が読める(self, tmp_path):
        lines = read_subtitle_lines(_対応表(tmp_path, _行(1, "三上")))

        assert [(o.start, o.end, o.speaker) for o in lines] == [(1.0, 2.0, "三上")]

    def test_話者名が空欄の字幕も残る(self, tmp_path):
        lines = read_subtitle_lines(_対応表(tmp_path, _行(1, "")))

        assert [o.speaker for o in lines] == [""]

    def test_字幕にしない音声認識の行は入らない(self, tmp_path):
        path = _対応表(
            tmp_path, _行(1, "三上"), _行(3, "田村", 本文="", 種類="Unmatched_STT")
        )

        assert [o.speaker for o in read_subtitle_lines(path)] == ["三上"]

    def test_濁点が分かれた話者名は合成した形にそろう(self, tmp_path):
        nfd = unicodedata.normalize("NFD", "ヴェルドラ")

        lines = read_subtitle_lines(_対応表(tmp_path, _行(1, nfd)))

        assert lines[0].speaker == unicodedata.normalize("NFC", "ヴェルドラ")

    def test_字幕にできる行が無ければエラーになる(self, tmp_path):
        with pytest.raises(ValueError, match="字幕にできる行がありません"):
            read_subtitle_lines(_対応表(tmp_path))

    def test_ファイルが無ければエラーになる(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_subtitle_lines(tmp_path / "無い.csv")


def test_報告に5つの判定の割合が出る(tmp_path):
    truth = [_正解行(秒, "三上") for 秒 in (0, 2, 4, 6, 8)]
    path = _対応表(
        tmp_path, _行(0, "三上"), _行(2, "田村"), _行(4, "Unknown_05"), _行(6, "")
    )

    report = build_report(truth, read_subtitle_lines(path))

    assert any(line.split() == ["厳しめ"] + ["20.0%"] * 5 for line in report)


def test_コマンドで正解1行ごとの明細が書き出される(tmp_path):
    truth = tmp_path / "truth.csv"
    truth.write_text(
        "番号,開始時刻,終了時刻,話者,字幕\n"
        '1,"00:00:01,000","00:00:02,000",三上,こんにちは\n'
        '2,"00:00:03,000","00:00:04,000",,元気？\n',
        encoding="utf-8",
    )
    path = _対応表(tmp_path, _行(1, "三上"), _行(3, ""))
    detail = tmp_path / "detail.csv"

    終了コード = main([str(truth), str(path), "--csv", str(detail)])

    with detail.open(encoding="utf-8-sig", newline="") as f:
        判定 = [row["判定"] for row in csv.DictReader(f)]
    assert (終了コード, 判定) == (0, ["正解", "名前なし"])
