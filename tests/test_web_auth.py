"""簡易 API キー認証と、待ち受け設定の決定ロジックのテスト。

外部公開（``APP_HOST=0.0.0.0``）したときに、キーを知っている人だけ通ることを固定する。
キー未設定のときは従来どおり素通しにする（Mac ローカル運用を壊さないため）。
"""

from __future__ import annotations

import pytest

from src.web import auth, serving

#: テストで使う API キー。HTTP ヘッダに載せるため ASCII にする。
_KEY = "test-api-key-12345"


@pytest.fixture
def キーを設定(monkeypatch):
    """``APP_API_KEY`` を設定し、認証が有効な状態にする。"""
    monkeypatch.setenv(auth.API_KEY_ENV, _KEY)
    return _KEY


class Test認証が有効なとき:
    def test_正しいAPIキーをヘッダで渡すとページが開ける(self, client, キーを設定):
        response = client.get("/", headers={auth.API_KEY_HEADER: キーを設定})

        assert response.status_code == 200

    def test_APIキーが無いブラウザからのアクセスはログイン画面へ誘導される(
        self, client, キーを設定
    ):
        response = client.get(
            "/", headers={"Accept": "text/html"}, follow_redirects=False
        )

        assert response.status_code == 303
        assert response.headers["location"] == "/login"

    def test_APIキーが間違っているとログイン画面へ誘導される(self, client, キーを設定):
        response = client.get(
            "/",
            headers={auth.API_KEY_HEADER: "wrong-key", "Accept": "text/html"},
            follow_redirects=False,
        )

        assert response.status_code == 303

    def test_APIキーが無いPOSTリクエストは401になる(self, client, キーを設定):
        response = client.post("/process/generation")

        assert response.status_code == 401

    def test_静的ファイルは認証なしで取得できる(self, client, キーを設定):
        response = client.get("/static/css/dads.css")

        assert response.status_code == 200

    def test_ログイン画面は認証なしで表示できる(self, client, キーを設定):
        response = client.get("/login")

        assert response.status_code == 200


class Test認証が無効なとき:
    def test_APIキーが未設定なら認証なしで通る(self, client, monkeypatch):
        monkeypatch.delenv(auth.API_KEY_ENV, raising=False)

        response = client.get("/")

        assert response.status_code == 200

    def test_APIキーが空文字なら認証なしで通る(self, client, monkeypatch):
        monkeypatch.setenv(auth.API_KEY_ENV, "   ")

        response = client.get("/")

        assert response.status_code == 200


class Testログイン画面:
    def test_正しいキーを送るとCookieが設定される(self, client, キーを設定):
        response = client.post(
            "/login", data={"api_key": キーを設定}, follow_redirects=False
        )

        assert response.status_code == 303
        assert response.cookies.get(auth.COOKIE_NAME) == キーを設定

    def test_Cookieが付いていれば以降のページが開ける(self, client, キーを設定):
        client.post("/login", data={"api_key": キーを設定}, follow_redirects=False)

        response = client.get("/")

        assert response.status_code == 200

    def test_間違ったキーを送ると再入力を促される(self, client, キーを設定):
        response = client.post("/login", data={"api_key": "wrong-key"})

        assert response.status_code == 200
        assert "キーが違います" in response.text
        assert auth.COOKIE_NAME not in response.cookies


class Test待ち受け設定:
    def test_既定ではローカルのみを待ち受ける(self, monkeypatch):
        monkeypatch.delenv(serving.HOST_ENV, raising=False)
        monkeypatch.delenv(serving.PORT_ENV, raising=False)

        options = serving.resolve_server_options()

        assert options.host == "127.0.0.1"
        assert options.port == 8000

    def test_環境変数で外部公開アドレスに変えられる(self, monkeypatch):
        monkeypatch.setenv(serving.HOST_ENV, "0.0.0.0")
        monkeypatch.setenv(serving.PORT_ENV, "8443")

        options = serving.resolve_server_options()

        assert options.host == "0.0.0.0"
        assert options.port == 8443

    def test_証明書と鍵の両方があるとHTTPSになる(self, monkeypatch, tmp_path):
        cert = tmp_path / "server.crt"
        key = tmp_path / "server.key"
        cert.write_text("dummy")
        key.write_text("dummy")
        monkeypatch.setenv(serving.TLS_CERT_ENV, str(cert))
        monkeypatch.setenv(serving.TLS_KEY_ENV, str(key))

        options = serving.resolve_server_options()

        assert options.is_tls is True
        assert options.as_uvicorn_kwargs()["ssl_certfile"] == str(cert)

    def test_証明書が片方だけならHTTPSにしない(self, monkeypatch, tmp_path):
        cert = tmp_path / "server.crt"
        cert.write_text("dummy")
        monkeypatch.setenv(serving.TLS_CERT_ENV, str(cert))
        monkeypatch.delenv(serving.TLS_KEY_ENV, raising=False)

        options = serving.resolve_server_options()

        assert options.is_tls is False
        assert "ssl_certfile" not in options.as_uvicorn_kwargs()

    def test_証明書ファイルが存在しなければHTTPSにしない(self, monkeypatch, tmp_path):
        monkeypatch.setenv(serving.TLS_CERT_ENV, str(tmp_path / "missing.crt"))
        monkeypatch.setenv(serving.TLS_KEY_ENV, str(tmp_path / "missing.key"))

        options = serving.resolve_server_options()

        assert options.is_tls is False

    def test_ポート番号が数値でなければ既定値を使う(self, monkeypatch):
        monkeypatch.setenv(serving.PORT_ENV, "abc")

        options = serving.resolve_server_options()

        assert options.port == 8000
