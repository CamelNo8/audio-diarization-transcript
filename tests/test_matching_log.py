"""字幕マッチングのログCSV（src/subtitle/matching_log.py）。

マッチングのやり直しはせず、採用された対応ペアをそのまま書き出すだけ。
"""

from src.common.csv_io import read_dict_rows, read_rows
from src.config import LOGS_DIR_ENV, SUBTITLE_MATCHING_LOG_NAME
from src import matching
from src.subtitle import matching_log


def _ペア(similarity: float = 0.912) -> dict:
    return {
        "script_ng": {"text": "お前は誰だ", "n": 1},
        "stt_ng": {
            "text": "お前は誰だ",
            "n": 1,
            "start_time": 12.5,
            "end_time": 14.25,
        },
        "similarity": similarity,
    }


class Test採用ペアのCSV:
    def test_ペアごとに1行書かれる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        matching_log.write_log([_ペア(0.912), _ペア(0.834)])

        rows = read_dict_rows(tmp_path / SUBTITLE_MATCHING_LOG_NAME)
        assert [r["similarity"] for r in rows] == ["0.912", "0.834"]

    def test_台本と音声認識の本文が入る(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        matching_log.write_log([_ペア()])

        rows = read_dict_rows(tmp_path / SUBTITLE_MATCHING_LOG_NAME)
        assert rows[0]["script_text"] == "お前は誰だ"
        assert rows[0]["stt_text"] == "お前は誰だ"

    def test_音声認識側の時刻とNgramの長さが入る(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        matching_log.write_log([_ペア()])

        rows = read_dict_rows(tmp_path / SUBTITLE_MATCHING_LOG_NAME)
        assert rows[0]["stt_start"] == "12.5"
        assert rows[0]["stt_end"] == "14.25"
        assert rows[0]["script_ngram_n"] == "1"


class Test境界値:
    def test_採用ペアが0件ならヘッダだけ書かれる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        matching_log.write_log([])

        assert read_rows(tmp_path / SUBTITLE_MATCHING_LOG_NAME) == [
            matching_log.MATCHING_HEADER
        ]

    def test_時刻を持たないペアでも落ちない(self, monkeypatch, tmp_path):
        # 台本同士の比較など、音声認識側に時刻が無い N-gram もあり得る。
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))
        ペア = _ペア()
        del ペア["stt_ng"]["start_time"]
        del ペア["stt_ng"]["end_time"]

        matching_log.write_log([ペア])

        rows = read_dict_rows(tmp_path / SUBTITLE_MATCHING_LOG_NAME)
        assert rows[0]["stt_start"] == ""
        assert rows[0]["stt_end"] == ""


class Testrun_matchingからの呼び出し:
    """重い工程（埋め込み・近傍探索）は差し替え、ログを書く位置だけを見る。"""

    @staticmethod
    def _重い工程を差し替える(monkeypatch, matched_pairs):
        monkeypatch.setattr(matching, "load_scripts_from_csv", lambda path: [{"id": 1}])
        monkeypatch.setattr(matching, "load_stt_from_srt", lambda path: [{"id": 1}])
        monkeypatch.setattr(matching, "_build_ngrams", lambda scripts, stt: ([], []))
        monkeypatch.setattr(matching, "_search_similar", lambda a, b: (None, None))
        monkeypatch.setattr(
            matching, "_align", lambda *args: (matched_pairs, set(), set())
        )
        monkeypatch.setattr(matching, "export_results_to_csv", lambda *a, **k: None)
        monkeypatch.setattr(matching, "display_summary", lambda *args: None)

    def test_採用ペアがログCSVに書かれる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path / "logs"))
        self._重い工程を差し替える(monkeypatch, [_ペア()])

        matching.run_matching("台本.csv", "認識.srt", str(tmp_path / "対応表.csv"))

        rows = read_dict_rows(tmp_path / "logs" / SUBTITLE_MATCHING_LOG_NAME)
        assert [r["script_text"] for r in rows] == ["お前は誰だ"]

    def test_読み込みに失敗したらログは書かれない(self, monkeypatch, tmp_path):
        置き場 = tmp_path / "logs"
        monkeypatch.setenv(LOGS_DIR_ENV, str(置き場))
        self._重い工程を差し替える(monkeypatch, [_ペア()])
        monkeypatch.setattr(matching, "load_scripts_from_csv", lambda path: [])

        matching.run_matching("台本.csv", "認識.srt", str(tmp_path / "対応表.csv"))

        assert not (置き場 / SUBTITLE_MATCHING_LOG_NAME).exists()
