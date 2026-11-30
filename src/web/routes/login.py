"""ログイン画面。

API キーを1回入力させ、Cookie に覚えさせるだけの画面。
認証の判定そのものは :mod:`src.web.auth` が持つ。
"""

from __future__ import annotations

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from src.common.logging import get_logger
from src.web import auth
from src.web.templating import templates

logger = get_logger(__name__)

router = APIRouter()

#: ログイン後に送る先。
_HOME_PATH = "/"

#: リダイレクトのステータス（POST の結果を GET で見せる）。
_SEE_OTHER = 303

#: キーが違ったときに画面へ出す文言。
_WRONG_KEY_MESSAGE = "キーが違います。もう一度入力してください。"


@router.get(auth.LOGIN_PATH, response_class=HTMLResponse)
async def login_form(request: Request):
    """キーの入力画面を出す。"""
    return templates.TemplateResponse(request, "login.html", {"error": None})


@router.post(auth.LOGIN_PATH)
async def login(request: Request, api_key: str = Form("")):
    """入力されたキーを確認し、合っていれば Cookie に保存してトップへ送る。"""
    expected = auth.configured_api_key()
    if not expected:
        # 認証が無効な設定（キー未設定）なら、ログインは不要なのでそのまま通す
        return RedirectResponse(_HOME_PATH, status_code=_SEE_OTHER)

    given = api_key.strip()
    if not auth.matches_api_key(expected, given):
        logger.warning("ログインに失敗しました（キーが一致しません）")
        return templates.TemplateResponse(
            request, "login.html", {"error": _WRONG_KEY_MESSAGE}
        )

    response = RedirectResponse(_HOME_PATH, status_code=_SEE_OTHER)
    auth.set_api_key_cookie(response, given, is_secure=request.url.scheme == "https")
    return response
