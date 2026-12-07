"""ログCSVの置き場と書き出し（src/common/log_csv.py）。"""

from pathlib import Path

from src.common.csv_io import read_rows
from src.common import log_csv
from src.config import DEFAULT_LOGS_DIR, LOGS_DIR_ENV


class Test置き場の解決:
    def test_環境変数が指すディレクトリを使う(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        assert log_csv.resolve_logs_dir() == tmp_path

    def test_環境変数が無ければリポジトリ直下のlogsを使う(self, monkeypatch):
        monkeypatch.delenv(LOGS_DIR_ENV, raising=False)

        assert log_csv.resolve_logs_dir() == DEFAULT_LOGS_DIR

    def test_空文字の環境変数は未設定として扱う(self, monkeypatch):
        monkeypatch.setenv(LOGS_DIR_ENV, "")

        assert log_csv.resolve_logs_dir() == DEFAULT_LOGS_DIR

    def test_チルダは展開される(self, monkeypatch):
        monkeypatch.setenv(LOGS_DIR_ENV, "~/pipeline-logs")

        assert log_csv.resolve_logs_dir() == Path.home() / "pipeline-logs"


class Test書き出し:
    def test_ディレクトリが無ければ作って書く(self, monkeypatch, tmp_path):
        置き場 = tmp_path / "logs"
        monkeypatch.setenv(LOGS_DIR_ENV, str(置き場))

        path = log_csv.write_log_csv("sample.csv", [["a", "b"], ["1", "2"]])

        assert path == 置き場 / "sample.csv"
        assert read_rows(path) == [["a", "b"], ["1", "2"]]

    def test_同名ファイルは上書きされる(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))
        log_csv.write_log_csv("sample.csv", [["古い"], ["1"]])

        path = log_csv.write_log_csv("sample.csv", [["新しい"], ["2"]])

        assert read_rows(path) == [["新しい"], ["2"]]

    def test_ヘッダだけでも書ける(self, monkeypatch, tmp_path):
        monkeypatch.setenv(LOGS_DIR_ENV, str(tmp_path))

        path = log_csv.write_log_csv("empty.csv", [["a", "b"]])

        assert read_rows(path) == [["a", "b"]]

    def test_書けなくても例外を外に出さない(self, monkeypatch, tmp_path):
        # ログは副産物なので、書けないことで本処理を止めない。
        ファイル = tmp_path / "file"
        ファイル.write_text("", encoding="utf-8")
        monkeypatch.setenv(LOGS_DIR_ENV, str(ファイル / "logs"))

        assert log_csv.write_log_csv("sample.csv", [["a"]]) is None
