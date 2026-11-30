"""待ち受けアドレスと HTTPS の設定を環境変数から決める。

既定は ``127.0.0.1``（ローカルのみ）。``APP_HOST=0.0.0.0`` を**明示したときだけ**
外から届くようになる。うっかり公開しないよう、既定値は変えない。

HTTPS は証明書と鍵の**両方**が実在するときだけ有効にする。片方だけ指定された
状態で起動すると uvicorn が落ちるため、ここで弾いて警告に留める。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from src.common.logging import get_logger

logger = get_logger(__name__)

#: 待ち受けアドレスを指定する環境変数名。
HOST_ENV = "APP_HOST"

#: 待ち受けポートを指定する環境変数名。
PORT_ENV = "APP_PORT"

#: HTTPS 証明書（公開鍵）のパスを指定する環境変数名。
TLS_CERT_ENV = "APP_TLS_CERTFILE"

#: HTTPS 秘密鍵のパスを指定する環境変数名。
TLS_KEY_ENV = "APP_TLS_KEYFILE"

#: 既定の待ち受けアドレス（ローカルのみ）。
DEFAULT_HOST = "127.0.0.1"

#: 既定の待ち受けポート。
DEFAULT_PORT = 8000

#: 外部からも届く待ち受けアドレス。認証の有無を警告する判定に使う。
_PUBLIC_HOSTS = ("0.0.0.0", "::")


@dataclass(frozen=True)
class ServerOptions:
    """uvicorn に渡す待ち受け設定。"""

    #: 待ち受けアドレス。
    host: str
    #: 待ち受けポート。
    port: int
    #: HTTPS 証明書のパス。HTTPS を使わないなら ``None``。
    tls_certfile: Optional[str] = None
    #: HTTPS 秘密鍵のパス。HTTPS を使わないなら ``None``。
    tls_keyfile: Optional[str] = None

    @property
    def is_tls(self) -> bool:
        """HTTPS で待ち受けるかを返す。"""
        return self.tls_certfile is not None and self.tls_keyfile is not None

    @property
    def is_public(self) -> bool:
        """外部からも届くアドレスで待ち受けるかを返す。"""
        return self.host in _PUBLIC_HOSTS

    @property
    def url(self) -> str:
        """案内に出す接続先 URL。"""
        scheme = "https" if self.is_tls else "http"
        host = "127.0.0.1" if self.is_public else self.host
        return f"{scheme}://{host}:{self.port}/"

    def as_uvicorn_kwargs(self) -> Dict[str, Any]:
        """``uvicorn.run`` へ渡すキーワード引数を返す。"""
        kwargs: Dict[str, Any] = {"host": self.host, "port": self.port}
        if self.is_tls:
            kwargs["ssl_certfile"] = self.tls_certfile
            kwargs["ssl_keyfile"] = self.tls_keyfile
        return kwargs


def resolve_server_options() -> ServerOptions:
    """環境変数から待ち受け設定を組み立てる。

    Returns:
        待ち受けアドレス・ポートと、使えるなら HTTPS の証明書を含む設定。
    """
    options = ServerOptions(
        host=os.getenv(HOST_ENV, "").strip() or DEFAULT_HOST,
        port=_resolve_port(),
        **_resolve_tls_paths(),
    )
    _warn_if_unprotected(options)
    return options


def _resolve_port() -> int:
    """ポート番号を読む。数値でなければ既定値を使う。"""
    raw = os.getenv(PORT_ENV, "").strip()
    if not raw:
        return DEFAULT_PORT
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            f"{PORT_ENV} が数値ではないため既定値を使います: "
            f"{raw!r}（既定: {DEFAULT_PORT}）"
        )
        return DEFAULT_PORT


def _resolve_tls_paths() -> Dict[str, Optional[str]]:
    """証明書と鍵のパスを読む。両方そろっていなければどちらも ``None``。"""
    cert = _existing_file(TLS_CERT_ENV)
    key = _existing_file(TLS_KEY_ENV)
    if cert is None or key is None:
        if cert is not None or key is not None:
            logger.warning(
                f"HTTPS には {TLS_CERT_ENV} と {TLS_KEY_ENV} の両方が必要です。"
                "片方しか無いため HTTP で起動します。"
            )
        return {"tls_certfile": None, "tls_keyfile": None}
    return {"tls_certfile": cert, "tls_keyfile": key}


def _existing_file(env_name: str) -> Optional[str]:
    """環境変数の指すファイルが実在すればそのパスを返す。無ければ ``None``。"""
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return None
    if not Path(raw).is_file():
        logger.warning(f"{env_name} のファイルが見つかりません: {raw}")
        return None
    return raw


def _warn_if_unprotected(options: ServerOptions) -> None:
    """外部公開なのに認証や暗号化が無い場合に警告する。"""
    if not options.is_public:
        return

    # 循環 import を避けるため、ここで読む（auth は Request を扱う層）
    from src.web.auth import API_KEY_ENV, is_auth_enabled

    if not is_auth_enabled():
        logger.warning(
            f"外部公開アドレス({options.host})で待ち受けますが {API_KEY_ENV} が"
            "未設定です。誰でもアクセスできる状態になります。"
        )
    if not options.is_tls:
        logger.warning(
            f"HTTP(平文)で外部公開します。{TLS_CERT_ENV} と {TLS_KEY_ENV} を"
            "設定すると経路上の盗聴を防げます。"
        )
