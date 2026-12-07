#!/usr/bin/env bash
# ===================================================================
# spark-serve.sh — Spark 上で app.py を「外部公開 + HTTPS」で常駐させる
# ===================================================================
# SSH トンネル（spark-up.sh）を張らずに、Mac のブラウザから
#   https://<SparkのIP>:8000/
# へ直接つなぐための起動スクリプト。**Spark 上で実行する。**
#
# 使い方:
#   ./spark-serve.sh --init-cert   自己署名証明書を certs/ に作る（初回のみ）
#   ./spark-serve.sh               起動（nohup。ログは /tmp/app.log）
#   ./spark-serve.sh --status      応答確認
#   ./spark-serve.sh --stop        停止
#
# 事前に .env へアクセスキーを入れておくこと（未設定だと誰でも入れてしまう）:
#   printf '\nAPP_API_KEY=%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" >> .env
#   ※ 先頭の改行が要る。.env の最終行に改行が無いと、追記が前の行とつながって読めなくなる。
#   ※ 値を < > で囲まないこと。記号ごとキーになってしまう。
#
# 設定は環境変数で上書き可:
#   APP_HOST / APP_PORT / CERT_DIR / CERT_CN / HTTP_ONLY=1（HTTPSを使わない）
#
# トンネル運用（spark-up.sh / spark-down.sh）は従来どおり使える。
# ポートが塞がれていた場合はそちらへ戻せばよい。
# ===================================================================
set -uo pipefail

cd "$(dirname "$0")" || exit 1

APP_HOST=${APP_HOST:-0.0.0.0}
APP_PORT=${APP_PORT:-8000}
CERT_DIR=${CERT_DIR:-certs}
# 証明書の名前に入れるホスト（Mac からアクセスするときのIP/ホスト名）
CERT_CN=${CERT_CN:-147.157.219.31}
CERT_DAYS=825
PYTHON_BIN=${PYTHON_BIN:-.venv/bin/python}
LOG_FILE=${LOG_FILE:-/tmp/app.log}
# プロキシ関数 ntut が使えないときのフォールバック
FALLBACK_PROXY=${FALLBACK_PROXY:-http://gw.a.tsukuba-tech.ac.jp:8080}

CERT_FILE="${CERT_DIR}/server.crt"
KEY_FILE="${CERT_DIR}/server.key"

say() { printf '\033[1;36m[spark-serve]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[spark-serve]\033[0m %s\n' "$*" >&2; }

# ------------------------------------------------------------------
# 自己署名証明書を作る
# ------------------------------------------------------------------
# IP アドレスで接続するため、subjectAltName に IP を入れる（CN だけでは
# 最近のブラウザが証明書を見てくれない）。
init_cert() {
  if [[ -f "$CERT_FILE" && -f "$KEY_FILE" ]]; then
    say "証明書は既にあります: ${CERT_FILE}"
    say "作り直すなら、先に ${CERT_DIR}/ の中身を手で片付けてください。"
    return 0
  fi

  mkdir -p "$CERT_DIR" || return 1
  say "自己署名証明書を作ります（CN=${CERT_CN}, 有効 ${CERT_DAYS} 日）"
  openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "$KEY_FILE" -out "$CERT_FILE" -days "$CERT_DAYS" \
    -subj "/CN=${CERT_CN}" \
    -addext "subjectAltName=IP:${CERT_CN},DNS:localhost,IP:127.0.0.1" || {
    err "証明書の作成に失敗しました。openssl が入っているか確認してください。"
    return 1
  }
  chmod 600 "$KEY_FILE"
  say "できました: ${CERT_FILE} / ${KEY_FILE}（certs/ は .gitignore 済み）"
}

# ------------------------------------------------------------------
# 起動中のプロセスID（無ければ空）
# ------------------------------------------------------------------
server_pid() {
  pgrep -f "${PYTHON_BIN} app.py" 2>/dev/null | head -1
}

# ------------------------------------------------------------------
# プロキシを有効にする（HF からモデルを取れるようにする）
# ------------------------------------------------------------------
enable_proxy() {
  # ~/.bashrc に定義されたユーザー関数 ntut を使えるなら使う
  # shellcheck disable=SC1090
  source "$HOME/.bashrc" >/dev/null 2>&1 || true
  if declare -F ntut >/dev/null 2>&1; then
    ntut
    say "プロキシ: ntut を適用しました"
    return 0
  fi
  export http_proxy="$FALLBACK_PROXY"
  export https_proxy="$FALLBACK_PROXY"
  export no_proxy="localhost,127.0.0.1"
  say "プロキシ: ntut が無いため ${FALLBACK_PROXY} を使います"
}

# ------------------------------------------------------------------
# 起動
# ------------------------------------------------------------------
start_server() {
  local pid
  pid=$(server_pid)
  if [[ -n "$pid" ]]; then
    say "既に起動しています (PID ${pid})。停止するには ./spark-serve.sh --stop"
    return 0
  fi

  if [[ ! -x "$PYTHON_BIN" ]]; then
    err "Python が見つかりません: ${PYTHON_BIN}"
    return 1
  fi

  # アクセスキーの有無を知らせる。
  # 書式の解釈（引用符・空行・改行崩れ）はアプリと同じ python-dotenv に任せる。
  # grep で .env を自前で読むと、アプリの解釈と食い違って誤検知する。
  if ! "$PYTHON_BIN" -c 'import os, sys
from dotenv import load_dotenv
load_dotenv()
sys.exit(0 if os.getenv("APP_API_KEY", "").strip() else 1)' 2>/dev/null; then
    err "警告: APP_API_KEY が読み取れません。認証なしで公開されます。"
    err "       次の形で .env に書き直してください（先頭の改行が要る。< > は付けない）:"
    err "         printf '\\nAPP_API_KEY=%%s\\n' \"\$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')\" >> .env"
  fi

  export APP_HOST APP_PORT
  export HF_HUB_OFFLINE=0

  local scheme="http"
  if [[ "${HTTP_ONLY:-0}" != "1" ]]; then
    if [[ -f "$CERT_FILE" && -f "$KEY_FILE" ]]; then
      export APP_TLS_CERTFILE="$CERT_FILE"
      export APP_TLS_KEYFILE="$KEY_FILE"
      scheme="https"
    else
      err "証明書が無いため HTTP(平文)で起動します。"
      err "       HTTPS にするには ./spark-serve.sh --init-cert を先に実行してください。"
    fi
  fi

  enable_proxy

  say "起動します: ${scheme}://${CERT_CN}:${APP_PORT}/ （ログ: ${LOG_FILE}）"
  nohup "$PYTHON_BIN" app.py >"$LOG_FILE" 2>&1 &
  sleep 3

  pid=$(server_pid)
  if [[ -z "$pid" ]]; then
    err "起動に失敗しました。ログを確認してください: tail -50 ${LOG_FILE}"
    return 1
  fi
  say "起動しました (PID ${pid})"
  say "Mac のブラウザで ${scheme}://${CERT_CN}:${APP_PORT}/ を開いてください。"
  if [[ "$scheme" == "https" ]]; then
    say "初回は証明書の警告が出ます（自己署名のため）。詳細設定から進んでください。"
  fi
}

# ------------------------------------------------------------------
# 停止 / 状態確認
# ------------------------------------------------------------------
stop_server() {
  local pid
  pid=$(server_pid)
  if [[ -z "$pid" ]]; then
    say "起動していません。"
    return 0
  fi
  kill "$pid" && say "停止しました (PID ${pid})"
}

# 応答した HTTP ステータスコードを返す。繋がらなければ 000。
#
# -f を使わないのが要点。APP_API_KEY を設定していると未ログインの `/` は
# 401 を返すので、-f（HTTPエラーを失敗にする）だと「動いているのに
# 応答しません」と出てしまう。コードが返ってきた＝サーバーは応答している。
http_code() {
  local scheme=$1
  # 自己署名証明書なので -k（検証をとばす）で応答だけ見る
  curl -sk -o /dev/null -w '%{http_code}' --max-time 5 \
    "${scheme}://127.0.0.1:${APP_PORT}/" 2>/dev/null
}

# 認証の門が閉まっている状態を表すコード（未ログインなら正常にこれが返る）。
HTTP_UNAUTHORIZED=401
# curl が接続すらできなかったときのコード。
HTTP_NO_RESPONSE=000

report_response() {
  local scheme=$1 code=$2
  if [[ "$code" == "$HTTP_UNAUTHORIZED" ]]; then
    say "${scheme} で応答しています（${code}: アクセスキー待ち。正常です）。"
  else
    say "${scheme} で応答しています（${code}）。"
  fi
}

show_status() {
  local pid https_code http_code_plain
  pid=$(server_pid)
  if [[ -z "$pid" ]]; then
    say "起動していません。"
    return 1
  fi
  say "プロセスは動いています (PID ${pid})"

  https_code=$(http_code https)
  if [[ "$https_code" != "$HTTP_NO_RESPONSE" ]]; then
    report_response HTTPS "$https_code"
    return 0
  fi

  http_code_plain=$(http_code http)
  if [[ "$http_code_plain" != "$HTTP_NO_RESPONSE" ]]; then
    report_response HTTP "$http_code_plain"
    return 0
  fi

  err "ポート ${APP_PORT} が応答しません。ログ: tail -50 ${LOG_FILE}"
  return 1
}

case "${1:-start}" in
  --init-cert) init_cert ;;
  --stop) stop_server ;;
  --status) show_status ;;
  start | "") start_server ;;
  -h | --help)
    sed -n '2,25p' "$0"
    ;;
  *)
    err "不明な引数: $1（--init-cert / --stop / --status / --help）"
    exit 1
    ;;
esac
