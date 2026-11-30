"""FastAPI アプリの組み立て。

ルータの登録と、作業ディレクトリの用意だけを行う。処理の実体は
``src/web/routes/`` 以下の各モジュールにある。
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.config import STATIC_DIR
from src.web import auth, jobs, storage
from src.web.routes import (
    databases,
    generation,
    login,
    matching,
    pages,
    transcription,
    unknowns,
)

#: ブラウザのタブと OpenAPI に出るアプリ名。
APP_TITLE = "音声→字幕 統合アプリ"


def create_app() -> FastAPI:
    """ルータを登録した FastAPI アプリを作る。"""
    storage.TEMP_DIR.mkdir(exist_ok=True)
    jobs.CLUSTERS_ROOT.mkdir(exist_ok=True)

    app = FastAPI(title=APP_TITLE)
    # 外部公開時の門。APP_API_KEY が未設定なら素通しになる（src/web/auth.py）
    app.middleware("http")(auth.api_key_middleware)
    # CSS は外部CDNに頼らず自分で配信する（プロキシ下やオフラインでも崩れないため）
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    for module in (
        pages,
        login,
        transcription,
        matching,
        generation,
        databases,
        unknowns,
    ):
        app.include_router(module.router)
    return app


app = create_app()
