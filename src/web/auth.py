"""簡易 API キー認証。

外部へ公開（``APP_HOST=0.0.0.0``）したとき、キーを知っている人だけ通すための門。
アプリのロジックには触らず、リクエストを通すか弾くかだけを決める。

キー（環境変数 ``APP_API_KEY``）が未設定なら**素通し**にする。Mac ローカルで
``127.0.0.1`` だけを待ち受ける従来の使い方では認証が邪魔になるため。
外部公開アドレスで待ち受けているのにキーが無い場合は、
:func:`src.web.serving.resolve_server_options` 側が起動時に警告する。

キーの比較には :func:`hmac.compare_digest` を使う。``==`` は一致しない文字が
見つかった時点で返るため、応答時間の差からキーを1文字ずつ推測されうる。
"""

from __future__ import annotations

import hmac
import os
from typing import Optional

from fastapi import Request, Response
from fastapi.responses import JSONResponse, RedirectResponse

from src.common.logging import get_logger

logger = get_logger(__name__)

#: キーを入れておく環境変数名（``.env`` に書く。``.gitignore`` 済み）。
API_KEY_ENV = "APP_API_KEY"

#: API から渡すときの HTTP ヘッダ名。
API_KEY_HEADER = "X-API-Key"

#: ブラウザでログイン後にキーを覚えておく Cookie 名。
COOKIE_NAME = "app_api_key"

#: Cookie の保持期間（秒）。30日。
COOKIE_MAX_AGE_SEC = 60 * 60 * 24 * 30

#: ログイン画面のパス。
LOGIN_PATH = "/login"

#: 認証を要らないパスの接頭辞（CSS などの静的ファイル）。
_PUBLIC_PREFIXES = ("/static/",)

#: 認証失敗時にブラウザをログイン画面へ送るときのステータス。
_SEE_OTHER = 303

#: API から認証失敗で返すステータス。
_UNAUTHORIZED = 401


def configured_api_key() -> str:
    """設定されている API キーを返す。未設定なら空文字。"""
    return os.getenv(API_KEY_ENV, "").strip()


def is_auth_enabled() -> bool:
    """認証が有効か（＝キーが設定されているか）を返す。"""
    return bool(configured_api_key())


def is_public_path(path: str) -> bool:
    """認証なしで通すパスかを返す。"""
    return path == LOGIN_PATH or path.startswith(_PUBLIC_PREFIXES)


def matches_api_key(expected: str, given: Optional[str]) -> bool:
    """受け取ったキーが正しいかを返す。

    Args:
        expected: 設定されている正しいキー。空なら常に ``False``。
        given: リクエストから取り出したキー。``None`` なら ``False``。

    Returns:
        一致すれば True。
    """
    if not expected or not given:
        return False
    return hmac.compare_digest(expected, given)


def is_authorized(request: Request) -> bool:
    """このリクエストを通してよいかを返す。

    ヘッダと Cookie のどちらかが一致すれば通す。
    キーが未設定のときは認証そのものを無効として常に通す。
    """
    expected = configured_api_key()
    if not expected:
        return True
    candidates = (
        request.headers.get(API_KEY_HEADER),
        request.cookies.get(COOKIE_NAME),
    )
    return any(matches_api_key(expected, given) for given in candidates)


def set_api_key_cookie(response: Response, api_key: str, *, is_secure: bool) -> None:
    """ログイン成功時に、キーを Cookie へ入れる。

    Args:
        response: Cookie を付けるレスポンス。
        api_key: 保存するキー。
        is_secure: HTTPS で接続しているか。True なら ``Secure`` を付け、
            平文 HTTP で Cookie が送られないようにする。
    """
    response.set_cookie(
        COOKIE_NAME,
        api_key,
        max_age=COOKIE_MAX_AGE_SEC,
        httponly=True,  # JavaScript から読めないようにする
        samesite="lax",
        secure=is_secure,
    )


def _wants_html(request: Request) -> bool:
    """ブラウザが画面を見に来たリクエストかを判定する。

    画面なら 401 を出すよりログイン画面へ送るほうが分かりやすい。
    htmx の部分取得や API 呼び出しは ``text/html`` を明示しないため 401 になる。
    """
    if request.method != "GET":
        return False
    return "text/html" in request.headers.get("accept", "")


async def api_key_middleware(request: Request, call_next):
    """API キーを確認し、通らないリクエストを弾むミドルウェア。

    画面を見に来たブラウザはログイン画面へ、それ以外は 401 を返す。
    """
    if is_public_path(request.url.path) or is_authorized(request):
        return await call_next(request)

    # キー本体はログに出さない（漏れた経路の痕跡になるため）
    logger.warning(f"認証に失敗しました: {request.method} {request.url.path}")

    if _wants_html(request):
        return RedirectResponse(LOGIN_PATH, status_code=_SEE_OTHER)
    return JSONResponse(
        {
            "detail": (
                f"APIキーが必要です。HTTPヘッダ {API_KEY_HEADER} に指定するか、"
                f"{LOGIN_PATH} からログインしてください。"
            )
        },
        status_code=_UNAUTHORIZED,
    )
