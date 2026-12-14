"""効果音の行が、対応表でも独立した1行になること（src/matching.py の通し）。

文埋め込みと近傍探索だけを、文字の一致率を返す偽物に差し替える。
"""

import difflib

import numpy as np
import pytest

from src import matching
from src.common.csv_io import read_dict_rows
from src.config import LOGS_DIR_ENV

_認識SRT = """1
00:00:10,000 --> 00:00:12,000
[三上] 何してるの

2
00:00:30,000 --> 00:00:31,000
[三上] 平和だな
"""


def _文字の一致率で探す(script_ngrams, stt_ngrams):
    類似度 = np.array(
        [
            [
                difflib.SequenceMatcher(
                    None, s["normalized_text"], t["normalized_text"]
                ).ratio()
                for t in stt_ngrams
            ]
            for s in script_ngrams
        ]
    )
    順番 = np.argsort(-類似度, axis=1)
    return np.take_along_axis(類似度, 順番, axis=1), 順番


@pytest.fixture
def 対応表を作る(monkeypatch, tmp_path):
    monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(matching, "_search_similar", _文字の一致率で探す)

    def _作る(書き起こし: str) -> list[dict]:
        台本 = tmp_path / "台本.csv"
        認識 = tmp_path / "認識.srt"
        出力 = tmp_path / "対応表.csv"
        台本.write_bytes(matching.script_csv_from_text(書き起こし.encode("utf-8")))
        認識.write_text(_認識SRT, encoding="utf-8")
        matching.run_matching(str(台本), str(認識), str(出力), keep_unmatched_stt=False)
        return read_dict_rows(出力)

    return _作る


def test_効果音は次のセリフと別の行になる(対応表を作る):
    行 = 対応表を作る("何してるの\n[街のざわめき]\n平和だな\n")

    assert [r["subtitle_text"] for r in 行] == [
        "何してるの",
        "[街のざわめき]",
        "平和だな",
    ]


def test_効果音は前後の空き時間に表示される(対応表を作る):
    行 = 対応表を作る("何してるの\n[街のざわめき]\n平和だな\n")

    assert (行[1]["start_time"], 行[1]["end_time"]) == ("00:00:12,000", "00:00:30,000")


def test_効果音の次のセリフは認識された時刻のままになる(対応表を作る):
    行 = 対応表を作る("何してるの\n[街のざわめき]\n平和だな\n")

    assert (行[2]["start_time"], 行[2]["end_time"]) == ("00:00:30,000", "00:00:31,000")
