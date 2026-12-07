"""マッチングCLIの引数の解釈（src/matching.py の main）。

アドリブを残すかのフラグが ``run_matching`` へ正しく渡ることを見る。
重い工程は呼ばせない。
"""

from src import matching
from src.matching import DROP_UNMATCHED_STT_FLAG


def _呼び出しを記録する(monkeypatch) -> list[dict]:
    記録: list[dict] = []
    monkeypatch.setattr(
        matching,
        "run_matching",
        lambda *args, **kwargs: 記録.append({"args": args, "kwargs": kwargs}),
    )
    return 記録


class Test正常系:
    def test_3つのパスだけならアドリブを残す(self, monkeypatch):
        記録 = _呼び出しを記録する(monkeypatch)

        終了コード = matching.main(["台本.csv", "認識.srt", "対応表.csv"])

        assert 終了コード == 0
        assert 記録[0]["args"] == ("台本.csv", "認識.srt", "対応表.csv")
        assert 記録[0]["kwargs"]["keep_unmatched_stt"] is True

    def test_落とすフラグを付けると残さない(self, monkeypatch):
        記録 = _呼び出しを記録する(monkeypatch)

        終了コード = matching.main(
            ["台本.csv", "認識.srt", "対応表.csv", DROP_UNMATCHED_STT_FLAG]
        )

        assert 終了コード == 0
        assert 記録[0]["args"] == ("台本.csv", "認識.srt", "対応表.csv")
        assert 記録[0]["kwargs"]["keep_unmatched_stt"] is False

    def test_フラグの位置は前でもよい(self, monkeypatch):
        記録 = _呼び出しを記録する(monkeypatch)

        matching.main([DROP_UNMATCHED_STT_FLAG, "台本.csv", "認識.srt", "対応表.csv"])

        assert 記録[0]["args"] == ("台本.csv", "認識.srt", "対応表.csv")
        assert 記録[0]["kwargs"]["keep_unmatched_stt"] is False


class Test異常系:
    def test_パスが足りなければ終了コード1で何も実行しない(self, monkeypatch):
        記録 = _呼び出しを記録する(monkeypatch)

        終了コード = matching.main(["台本.csv", "認識.srt"])

        assert 終了コード == 1
        assert 記録 == []

    def test_フラグだけ付けてもパスが足りなければ実行しない(self, monkeypatch):
        記録 = _呼び出しを記録する(monkeypatch)

        終了コード = matching.main(["台本.csv", "認識.srt", DROP_UNMATCHED_STT_FLAG])

        assert 終了コード == 1
        assert 記録 == []
