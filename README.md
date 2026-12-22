# 話者照合 ＋ 文字起こし ＋ 字幕生成 統合アプリ (Audio Diarization & Subtitle)

音声・動画ファイルから文字起こしを行い、**事前に登録した話者の声と照合して「誰が話したか」を特定**し、
さらに**台本と突き合わせて字幕（SRT）まで生成**する統合アプリです。

- **文字起こし** … 環境に応じた Whisper 実装で日本語を高速・高精度に書き起こし
- **話者分離 (Diarization)** … pyannote で発話区間を検出
- **話者照合 (Identification)** … 話者分離モデルの中にある埋め込みモデル（pyannote/wespeaker-voxceleb-resnet34-LM）をそのまま借りて（読み込みは1回）、コサイン距離の最近傍探索で登録済み話者の実名を付与
- **字幕生成** … 台本／手動書き起こしテキストと文字起こし結果をマッチングし、対応表 CSV → 字幕 SRT を出力

CLI（`main.py`）と、3 ステップを通しで行える **FastAPI + htmx の Web UI**（`app.py`）の両方を提供します。

---

## 動作環境

### OS と文字起こしエンジン

文字起こしは **whisper.cpp 1本**です（Python バインディングは
[`pywhispercpp`](https://github.com/absadiki/pywhispercpp)、実装は `src/whisper_backends/`）。
OS ごとにライブラリを切り替えることはしません。GPU を使うかどうかは whisper.cpp が自分で決め、
使えなければ CPU で動きます。

| 環境 | インストール | GPU |
|---|---|---|
| macOS (Apple Silicon) | PyPI の wheel そのまま | **Metal が効く**（wheel に同梱） |
| Windows / Linux (x86_64) | PyPI の wheel は CPU のみ | CUDA を使うなら後述のソースビルド |
| DGX Spark (GB10 / aarch64) | PyPI の wheel は CPU のみ | CUDA を使うなら後述のソースビルド |

モデルは whisper.cpp 用の **ggml 形式**（`ggml-large-v3.bin` 等、f16）を使います。
初回実行時に HuggingFace の
[`ggerganov/whisper.cpp`](https://huggingface.co/ggerganov/whisper.cpp) から
`models/` 配下へ自動ダウンロードします（large-v3 は約 3.1GB）。

- 置き場を変えるときは環境変数 `WHISPER_CPP_MODEL_DIR` にディレクトリを指定します。
- プロキシやオフラインの環境では、別のマシンで落とした `.bin` をそのディレクトリに置けば
  ダウンロードは走りません。ファイルのパスを直接指定することもできます
  （`--whisper_model /path/to/ggml-large-v3.bin`）。

- **Python**: 3.10 以上
- **FFmpeg**: システムにインストールされていること（音声の前処理に使用）
  - macOS: `brew install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg` もしくは <https://www.gyan.dev/ffmpeg/builds/> から取得し PATH を通す
  - Linux: `apt install ffmpeg` 等

---

## インストール

### 標準環境（macOS / Windows / Linux）

高速なパッケージマネージャ [uv](https://github.com/astral-sh/uv) の使用を推奨します。

```bash
uv pip install -r pyproject.toml
# 標準の pip を使う場合: pip install .
```

`pyproject.toml` がプラットフォーム条件で依存を自動的に切り替えます
（Mac: `audio-separator[cpu]` / Win・Linux: `audio-separator[gpu]`）。
これだけで文字起こしは動きます（Mac は Metal、Windows / Linux は CPU）。

### NVIDIA GPU で文字起こしする（whisper.cpp の CUDA ビルド）

PyPI の `pywhispercpp` は CPU 専用ビルドです。NVIDIA GPU を使う場合は
`GGML_CUDA=1` を付けてソースからビルドし直します（CUDA Toolkit が必要）。

**Linux（Spark / x86_64 どちらも）**

```bash
GGML_CUDA=1 CMAKE_ARGS='-DCMAKE_INSTALL_RPATH=$ORIGIN -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON' uv pip install --no-cache --force-reinstall --no-deps "git+https://github.com/absadiki/pywhispercpp"
```

- **`CMAKE_ARGS` の rpath 指定は必須**です。付けないとビルド後の `_pywhispercpp*.so` が
  一時ビルドディレクトリを探し、`ImportError: libwhisper.so.1: cannot open shared object file`
  で落ちます（2026-12-07 に Spark で実際に踏みました）。
- `--no-deps` を付けるのは、固定済みの依存（Spark の torch cu129 など）を
  入れ替えられないようにするためです。
- Spark (GB10 / sm_121) では `-DCMAKE_CUDA_ARCHITECTURES=121` も足します
  （[`requirements-spark.txt`](requirements-spark.txt) の手順にまとめてあります）。

**Windows**

```bat
:: 前提: Visual Studio 2022 Build Tools（C++ デスクトップ開発）と CUDA Toolkit
set GGML_CUDA=1
uv pip install --no-cache --force-reinstall --no-deps "git+https://github.com/absadiki/pywhispercpp"
```

GPU が効いているかは、モデル読み込み時に whisper.cpp が出すログで分かります
（`ggml_cuda_init: ...` や `found device: Apple M2` のような行）。確認したいときは一時的に
`src/whisper_backends/backend.py` の `Model(...)` に
`redirect_whispercpp_logs_to=sys.stdout` を渡してください。

### Windows（GPU）での追加セットアップ

話者分離（pyannote）を GPU で動かす場合、CUDA 対応版 PyTorch を別途入れてください
（既定では CPU 版が入るため）。

```bash
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

- `cu124` は CUDA 12.4 向け。環境の CUDA バージョンに合わせて選択してください。
- GPU が無い／認識されない場合は自動で CPU 実行へフォールバックします。
- 話者分離（pyannote）・背景音除去（audio-separator）も CUDA を自動検出して使用します。

### DGX Spark (GB10 / Blackwell sm_121 / aarch64) — `requirements-spark.txt`

**この特定マシンだけは `pyproject.toml` を使えません。専用の [`requirements-spark.txt`](requirements-spark.txt) を使います。**

> **なぜ別ファイルなのか**
> GB10 (sm_121) は **CUDA cu129** でないと実行時に nvrtc JIT が落ちます。cu129 に上げると
> torchaudio が 2.8+ になり pyannote 3.x が壊れるため **pyannote-audio 4.x** が連鎖し、さらに
> huggingface-hub 1.x / transformers 最新化まで必要になります。これは `pyproject.toml`
> （torch<2.8 / pyannote<4.0 / hub<1.0 を想定した Mac・一般 Linux/Win 用）とは**真逆のスタック**で、
> 1 つの定義に同居できません。`requirements-spark.txt` は、この**動作確定済みの組み合わせを凍結し、
> ゼロから再現可能にする**ためのものです（GB10 環境を `uv sync` で壊さないための保険でもあります）。
>
> Spark では **`uv sync` / `uv pip install -e .` は使わない**でください。

```bash
ntut                                       # 大学プロキシ（新 SSH セッションごとに必須）
uv pip install -r requirements-spark.txt   # torch 3点は +cu129 でピン済み
```

詳細なインストール順序・検証コマンド・起動方法は [`requirements-spark.txt`](requirements-spark.txt) 冒頭のコメントに記載しています。
標準環境（x86_64 の Linux/Windows）では **このファイルは使わず** `pyproject.toml` を参照してください。

#### Mac から1コマンドで起動（Path 1）

「手元の Mac で操作 → 重い処理は Spark の GPU が実行」という運用を、Mac 側のスクリプト2本で行えます。
`app.py` 自体は **Spark 上で**動き、Mac はそれを起動してブラウザを開くだけです。

```bash
./spark-up.sh     # Spark で app.py を起動 → SSHトンネル確立 → ブラウザで http://127.0.0.1:8001/ を自動オープン
./spark-down.sh   # トンネルを閉じる（Spark の app.py も止めるなら ./spark-down.sh --stop-server）
```

- SSH パスワードは ControlMaster（接続多重化）で原則1回だけ。接続先は `SPARK_USER` / `SPARK_HOST` / `REMOTE_REPO` / `LOCAL_PORT` 等の環境変数で上書きできます。
- ブラウザに出るのは `http://127.0.0.1:8001` ですが、**文字起こし・話者分離・音声特徴照合・マッチングはすべて Spark の GPU で実行**されます。動画やテキストのアップロードはトンネル越しに Spark へ届きます。
- **音声特徴DB は Spark 上の GUI（[`/databases`](http://127.0.0.1:8001/databases)）で作成・管理**します（DB は Spark に常駐。Mac からの scp は不要）。
- 将来は Mac 側 `app.py` をプロキシ化して Spark を完全なヘッドレス API にする構成（大規模音声特徴DB向けの埋め込みキャッシュ含む）への拡張を予定しています。

#### SSH トンネル無しで直接つなぐ（Path 1 直結）

毎回トンネルを張るのが面倒な場合、Spark 側を**外部公開 + HTTPS**で常駐させ、
ブラウザから直接つなげます。構成は Path 1 と同じ（処理も音声特徴DBも Spark 側）で、
変わるのは「どこで待ち受けるか」と「誰が入れるか」だけです。

```bash
# --- Spark 上で（最初の1回だけ）---
# アクセスキーを作って .env へ追記する（画面に出さず、改行崩れも起きない形で書く）
printf '\nAPP_API_KEY=%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" >> .env
./spark-serve.sh --init-cert   # 自己署名証明書を certs/ に作る

# ログインで使うキーを確認する（ブラウザに貼る値）
grep '^APP_API_KEY=' .env | cut -d= -f2-

# --- Spark 上で（起動・停止）---
./spark-serve.sh            # 0.0.0.0:8000 で HTTPS 起動（ログは /tmp/app.log）
./spark-serve.sh --status   # 応答確認
./spark-serve.sh --stop     # 停止
```

Mac のブラウザで `https://<SparkのIP>:8000/` を開き、ログイン画面でアクセスキーを入力します。

- **アクセスキー（`APP_API_KEY`）が必須**です。グローバルIPに公開するため、未設定だと誰でも
  GPU と音声特徴DB を使えてしまいます。未設定のまま起動すると警告が出ます。
- **HTTPS は自己署名証明書**です。初回に警告画面が出るので「詳細設定」から進んでください。
  以降も Chrome のアドレスバーには「保護されていない通信」と出続けますが、これは
  **「証明書を第三者が保証していない」という意味で、暗号化されていないという意味ではありません**。
  アクセスキーとアップロード音声は経路上で読めません。表示を消すには証明書を Mac の
  キーチェーンで「常に信頼」にする必要があり、有効期限の上限（398日）に合わせて毎年
  作り直すことになるため、現状は警告を出したまま運用しています。
- **Mac に学内プロキシが設定されていると繋がりません。** Spark へは直接つなぐため、
  プロキシの除外リストに Spark の IP を入れてください（`curl` なら `--noproxy '*'`）。
  プロキシ経由になると `403` で蹴られます。
- **8000番が届かない場合**は学内ファイアウォールの可能性があります。Spark 上で
  `sudo ufw allow 8000/tcp` を試し、それでも駄目なら従来の `./spark-up.sh`（トンネル）に
  戻せばそのまま使えます。
- `certs/` は `.gitignore` 済みです（秘密鍵をコミットしないため）。
- 起動時に「`.env` に `APP_API_KEY` がありません」と出たら、キーが読めていません。
  `.env` の最終行に改行が無いと追記が前の行とつながってしまうため、上の `printf`（先頭に改行を入れる形）
  を使ってください。`<` `>` で囲むと記号ごとキーになってしまうので付けないこと。

#### 推論 API としてだけ使う（Path 2 / 未使用）

Spark を GUI 無しの推論 API として動かす経路も用意してあります（現在の運用は上の Path 1）。

```bash
# Spark 側
uv run uvicorn src.spark.server:app --host 0.0.0.0 --port 8000

# PC 側（動作確認）
uv run python -m src.spark.client 音声.wav 3
```

話者照合（音声特徴DB）と GUI は PC 側に残す設計で、サーバーは cluster_id 付きセグメントと
照合用の処理済み WAV だけを返します。接続先は環境変数 `SPARK_URL` で指定します。

---

## Hugging Face トークンの準備

pyannote のモデルを使うには Hugging Face アカウントとアクセストークンが必要です。
以下のページで利用規約に同意しておいてください。

- [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)

プロジェクト直下に `.env` を作成し、トークンを記述します（`.env` は `.gitignore` 済み）。

```dotenv
HF_TOKEN=hf_ここにあなたのHuggingFaceトークン
```

### オフライン設定について

速度優先のため、モデル読み込み時のオンライン確認をスキップする設定（`HF_HUB_OFFLINE=1`）を既定で入れています。
その結果、モデルの自動更新は取得されません。更新を確認したいときや、**モデルキャッシュが空の環境（新規 Spark 等）で
初回ダウンロードを行うとき**は、`HF_HUB_OFFLINE=0` にして実行してください。

```bash
HF_HUB_OFFLINE=0 uv run python main.py 対象の会議録音.mp4
```

---

## 使い方（CLI / `main.py`）

音声特徴を登録する音声をひとつのディレクトリにまとめ、`--registry_dir` で指定します。
直下の対応音声（`.wav .mp3 .m4a .flac .mp4 .mov .ogg .opus .aac .wma`）を自動登録し、**話者名はファイル名（拡張子なし）**がそのまま使われます。
ただし濁点・半濁点の表し方だけは NFC（「ヴ」を1文字にした形）にそろえます。Mac で作ったファイル名は「ウ＋゛」に分かれた形（NFD）になりやすく、そのままだと台本や正解字幕の「ヴ」と一致しないためです。Web UI から新しく登録するファイル名も同じく NFC で保存します。

```bash
# 登録話者ありで実行（voiceprints/UserA.wav, UserB.wav → UserA, UserB として登録）
uv run python main.py 対象の会議録音.mp4 --registry_dir ./voiceprints

# 登録話者なし（分離＋文字起こしのみ。話者は SPEAKER_00 等の匿名クラスタID）
uv run python main.py 対象の会議録音.mp4
```

登録音声は前後 0.5 秒をノイズ排除のためトリミングしてから音声特徴を抽出します（短すぎる場合はスキップ）。

### オプション引数

| 引数 | 説明 | デフォルト |
|---|---|---|
| `audio_file_path` | **[必須]** 処理対象の音声/動画ファイルのパス | (なし) |
| `--registry_dir` | 音声特徴の登録用ディレクトリ（直下の対応音声を自動登録、話者名 = ファイル名 stem） | None |
| `--output_csv_path` | 出力 CSV のパス | 自動生成（現在時刻） |
| `--threshold` | 話者一致判定のしきい値。これより距離が遠いと Unknown 扱い | 0.6 |
| `--num_speakers` | 既知の総話者数（指定すると精度向上） | None（自動推定） |
| `--hf_token` | Hugging Face トークン（`.env` より優先） | `.env` の値 |
| `--whisper_model` | Whisper モデルの品質、または ggml モデルファイル(.bin)のパス | large-v3 |
| `--pyannote_model_id` | 話者分離・照合のモデルID（照合はこの中の埋め込みモデルを使う） | pyannote/speaker-diarization-3.1 |

### 処理の仕組み（照合ロジック）

1. `--registry_dir` 内の各音声から音声特徴（埋め込みベクトル）を抽出・正規化してメモリに保持（各音声は前後 0.5 秒トリミング）。
2. 対象音声を pyannote で話者分離し、各クラスター（声のまとまり）の**0.5 秒以上の区間すべて**から音声特徴を抽出。
3. クラスターの**凝集度**（各区間と重心とのコサイン距離の中央値）を測り、照合の粒度を決める。
   - **クラスター単位で照合する**… 凝集度が `CLUSTER_COHESION_LIMIT`（既定 0.40）以下で、かつ区間数が `CLUSTER_MIN_SEGMENTS`（既定 5）以上のもの（4a へ）
   - **区間ごとに照合する**… 凝集度がそれを超えたもの、区間数が足りないもの（4b へ）。
     「クラスター内はすべて同一話者」という前提が崩れているため。
4. a. 1.5IQR で外れ値を除いた区間の**重心**を代表値にして、登録話者とのコサイン距離を計算する。
     **外れ値として除いた区間にはこのクラスターの名前を配らず、4b と同じく1つずつ照合し直す**
     （汚染を疑って重心から外した区間に、その汚染したラベルを付けないため）。
     **重心がどの登録話者からも遠ければ、クラスターをバラして 4b と同じく1つずつ照合する。**
   b. 区間を1つずつ照合する。**同じクラスターの中で区間ごとに違う話者名が付くことを認める。**
     照合しない 0.5 秒未満の区間には、そのクラスターで一番多かった結果を付ける（多数決）。
   c. 0.5 秒以上の区間が1つも無いクラスターは、一番長い区間1つだけで照合する
     （話者分離が小さいクラスターを吸収するので、ほぼ起きない）。
5. 候補との距離が `--threshold`（既定 0.6）以下ならその名前を割り当てる。超えたときは
   **未知の話者**として `Unknown_NN` を付ける。NN は話者分離で分けたときの元のクラスター番号
   （SPEAKER_06 → Unknown_06）なので、どのクラスターから出た不明かをラベルだけで追える
   （番号は実行ごとに変わる）。

   | ラベル | いつ付くか | 意味 |
   | --- | --- | --- |
   | `Unknown_NN` | 4a の外れ値・4b・4c で、照合した区間がどの登録話者からも遠い | 未知の話者。Web で名前を付けて登録できる |
   | `Unknown` | 字幕の区間がどのクラスターとも重ならない（話者分離が「誰も話していない」と判断した時間に字幕がある） | 比べる声が無い |

   声紋DBを選ばずに実行したときは、全クラスターが `Unknown_NN` になる。
   照合や埋め込みの抽出でエラーが起きても処理は止めず、警告（クラスタIDと区間の時刻・エラーの内容）
   をログに出して続ける。特徴を取り出せない区間（無音を含む）は照合の材料から外し、クラスタ単位の
   照合に失敗したらバラして照合する。照合できなかった区間・クラスタは `Unknown_NN` になる。
   最終字幕（Step 3）では `Unknown_NN` をすべて `Unknown` と表示する（番号は見る人には意味が無いため）。
   文字起こし SRT・CSV・対応表は `Unknown_NN` のまま残す（ラベル付け・評価・Step 2 で使うため）。
6. 文字起こしの各区間を、2. で見つけた**発話区間の内側へ詰める**。whisper.cpp は区間の端に
   前後の無音や BGM を抱え込むことがあるため（`src/diarization/segment_timing.py`）。
   縮めるだけで伸ばさないので、分離が小さい声を取りこぼしても字幕は広がりません。
   **開始時刻は、whisper.cpp の DTW**（モデルが音のどこに注目したかから単語ごとの時刻を
   割り出す機能）が示す話し始めに最も近い発話区間に合わせます。差が
   `MAX_ONSET_REGION_GAP_SEC`（既定 1.2 秒）を超えるか、発話区間が無いときは DTW の時刻を
   使います。モデルを `.bin` のパスで直接指定した場合は DTW を使わず、最初の発話区間に合わせます。

### 出力例（`result.csv`）

```csv
"start","end","speaker","text","cosine_distance"
"00:00:01:000","00:00:05:000","UserA","こんにちは、本日の会議を始めます。","0.123456"
"00:00:05:000","00:00:08:000","UserB","よろしくお願いします。","0.234567"
"00:00:09:000","00:00:12:000","Unknown_02","（※登録外の人の発言）音声テストです。","0.812345"
```

CSV と同じ名前で、字幕 SRT（`result.srt`。本文は `[話者] 本文`）と
話者分離の生結果（`result.rttm`）も同じ場所に書き出します。
SRT は Step 2 のマッチング（窓口3）がそのまま入力に使えます。

---

## Web UI（FastAPI + htmx）

CLI に加えて、音声 →（対応表）→ 字幕までを通しで行える Web UI を提供します。

```bash
uv run python app.py
# または: uv run uvicorn app:app --host 127.0.0.1 --port 8000
```

起動後、ブラウザで <http://127.0.0.1:8000> にアクセスします。
（HTTPS への自動昇格で繋がらない場合は `http://` を手打ちしてください。）

待ち受け先と認証は環境変数で変えられます（既定はローカルのみ・認証なし）。

| 環境変数 | 既定 | 内容 |
|---|---|---|
| `APP_HOST` | `127.0.0.1` | 待ち受けアドレス。`0.0.0.0` にすると外部からも届く |
| `APP_PORT` | `8000` | 待ち受けポート |
| `APP_API_KEY` | （未設定） | 設定するとアクセスキー認証が有効になる。未設定なら素通し |
| `APP_TLS_CERTFILE` | （未設定） | HTTPS 証明書のパス。鍵と**両方**そろったときだけ HTTPS になる |
| `APP_TLS_KEYFILE` | （未設定） | HTTPS 秘密鍵のパス |

認証が有効なとき、ブラウザは `/login` でキーを1回入力すれば Cookie に記憶されます。
API から叩く場合は HTTP ヘッダ `X-API-Key` に渡してください。

UI は**手順ごとに1画面**です。画面の上にあるステップ表示で現在位置が分かります。

| URL | 画面 | 内容 |
|---|---|---|
| `/` | **Step 1: 文字起こし & 話者分離** | 音声/動画 ＋ 音声特徴の登録ファイル群（任意）から文字起こし SRT を生成（本文は `[speaker] text` 形式）。内部で `main.py` と同じ窓口1（`src/transcription.py`）を呼び出し、サイドカー CSV と RTTM も `temp/` に保存。詳細設定でしきい値・話者数・モデル名・HF_TOKEN・denoise を指定可能。 |
| `/matching?job_id=...` | **Step 2: マッチング（対応表作成）** | 台本（`.csv`）または手動書き起こしテキスト（`.txt`）＋ Step 1 の SRT から、SentenceTransformer + FAISS + WLIS で対応表 CSV を生成（窓口3 `src/matching.py`）。`.txt` は `話者:本文` / `（ト書き）` / `# 場面` を解釈して台本 CSV に自動変換（セル内改行と `|` は 1 つの台詞の中の改行として扱います）。マッチしなかった音声認識文の扱いは入力で変わります（下記）。台本側の行は1つも落としません。連続する行をつないで（N-gram）探すとき、台本・音声認識（SRT の `[話者]`）のどちらも話者が違う行はつなぎません。 |
| `/generation?csv=...` | **Step 3: 字幕生成** | 編集済み対応表 CSV から字幕 SRT を生成（`src/subtitle_gen.py`）。話者名の `Unknown_NN` は `Unknown` と表示する（番号違いの Unknown が続いたら2行目の話者名は省く）。 |
| `/databases` | 音声特徴データベース管理 | DB の作成・話者の追加・リネーム・トリミング・削除。 |
| `/unknowns/{job_id}` | 未登録話者のラベル付け | Step 1 で `Unknown_NN`（未知の話者）が出たクラスタを、NN ごとにまとめて出す。試聴・登録に使う音声は、そのクラスタで `Unknown_NN` になった区間のうち一番長いもの。名前を付けると、その `Unknown_NN` の行がすべてその名前に変わる。既知の人の短い声が混ざることもあるので、登録前に試聴して確かめる。 |
| `/login` | ログイン | `APP_API_KEY` が設定されているときだけ使う。キーを入力して Cookie に記憶させる。 |

**マッチしなかった音声認識文の扱い**: 入力の種類で変わります。

| 入力 | 対応表 | 字幕 | 理由 |
| --- | --- | --- | --- |
| **台本 CSV**（`.csv`） | `Unmatched_STT` として出す | **する**（`subtitle_text` に音声認識文） | 台本に無い台詞はアドリブの可能性がある |
| **手動書き起こし**（`.txt`） | `Unmatched_STT` として出す | **しない**（`subtitle_text` は空欄） | 全文がある以上、マッチしなかった分は幻聴・聞き間違い・BGM の歌詞 |

`Unmatched_STT` の行は、どちらの入力でも音声認識の id 順（＝時刻順）の位置に並びます。
同じすき間にマッチしなかった台本行もあるときは、音声認識の行が先です。
手動書き起こしで字幕にしない行は、Step 3 で黙って読み飛ばします。字幕にしたい行が
あれば、対応表の `subtitle_text`（と `speaker`）を書き足してください。字幕にしない行は
マッチしなかった台本行の時刻の割り当てにも使わないので、字幕は対応表に出す前と同じです。

どちらの場合も台本側の行は全部使います。CLI では既定が「字幕にする」で、字幕にしない
ときだけ `--drop-unmatched-stt` を付けてください。

**手動書き起こしテキスト（`.txt`）の書き方**: 1 行 1 台詞です。表計算ソフトで
字幕の列だけを `.txt` に書き出すと、**セル内改行のある字幕は `"…"` で囲まれて
複数行になります**。この形のまま渡せます（CSV の引用規則で読むため、1 つの台詞に
まとまり、引用符は本文に残りません）。字幕の中の改行はそのまま残り、SRT でも
同じ行数で表示されます。照合に使うテキストは改行を半角スペースにまとめるので、
マッチング結果は 1 行に直した場合と同じです。

`"…"` で囲む代わりに、折り返す位置へ半角の `|` を書くこともできます
（`一応大手と言われる|ゼネコンに入社し` は 2 行の字幕になります）。

- `.txt` の半角 `|` は必ず改行になります。全角の `｜` は文字のまま残ります。
- 行頭に「番号＋タブ」が付いたファイルも渡せます。**すべての台詞が「数字＋タブ」で始まるときだけ**
  番号を取り除きます。番号の無い台詞が 1 つでもあれば、本文の数字とみなして何も消しません。
- **書き出しは UTF-8 で行ってください。** Excel の「Unicode テキスト」は UTF-16 に
  なるため読み込めません。
- 引用符の対応が崩れていると、以降が 1 つの台詞に吸い込まれます。1 つの台詞の改行が
  `MAX_SCRIPT_LINE_BREAKS`（既定 4）を超えたら警告をログに出します。

**効果音・音楽の行**: `[街のざわめき]` や `♬` のような、角括弧か音符だけの行は、必ず独立した
1つの字幕になります。音声認識には現れないので対応付けには使わず、前後の空き時間に表示します。
`♪ 歌詞` のように音符で始まる行は、ほかの行とつながずに単独で対応付けます。

音声にマッチしなかった台詞は、前後の空き時間を等分した時刻で入ります。空きが足りない
ときは**直前の字幕の終わりを早めて時間を借り**（借りるのは直前の長さの半分まで）、
最低 0.5 秒は表示します。それでも足りない場合は警告をログに出します。

**手順のつなぎ方**: Step 1 の完了パネルにある「Step 2 へ進む」を押すと、ジョブ ID（`?job_id=`）を付けて
Step 2 へ移ります。Step 2 はそのジョブの SRT を自動で使うので、SRT を選び直す必要はありません。
同様に Step 2 の完了パネルから「Step 3 へ進む」で対応表のファイル名を引き継ぎます
（対応表は人が編集する前提なので、Step 3 ではアップロードし直します）。
生成物は `temp/` 配下に保存されます（再起動しても残ります）。

### 画面デザイン

[デジタル庁デザインシステム（DADS β版）](https://design.digital.go.jp/dads/)に合わせています。
色・文字サイズ・部品の寸法は公式の HTML 実装例
（[digital-go-jp/design-system-example-components-html](https://github.com/digital-go-jp/design-system-example-components-html)、MIT）
の CSS の値を `static/css/dads.css` に書き写したものです。外部の CSS フレームワークは使っていません
（プロキシ下やオフラインでも見た目が崩れないようにするため）。フォーカス表示の黄＋黒の二重枠は
DADS が変更を禁じているので、そのまま使っています。

#### Step 1 は非同期ジョブ

文字起こしはアップロード完了時点で受け付けだけ返し、処理は裏で走ります。画面は 2 秒ごとに
進捗を取りに行き、「文字起こし中です」を出したまま、完了すると結果パネルへ切り替わります。

- **長尺でも接続が切れません。** 処理中も他の画面（音声特徴DB管理など）は通常どおり開けます。
- ジョブの状態は `temp/clusters/<job_id>/job.json` に持ちます。**メモリには載せていない**ので、
  ページを再読み込みしても進捗を追えます。
- **ページを閉じても処理は続きます**が、結果パネルはその画面にしか出ません。
  生成物は `temp/` に残るので、閉じてしまった場合は `/download/<ファイル名>` から取得できます。
- サーバーを止めると処理も止まります。状態が `running` のまま残ったジョブは、
  実行し直してください（途中から再開する仕組みはありません）。

> **uvicorn は 1 ワーカーで起動してください。** ジョブの状態はファイルで共有しているので
> 複数ワーカーでも壊れませんが、重いモデルがワーカーの数だけメモリに載ります。

### 音声特徴データベース（`voice_databases/`）

Web UI では音声特徴 DB を `voice_databases/<DB名>/<話者名>.wav` の構造で管理し、GUI から作成・話者追加・リネーム・トリミング・削除ができます（[`/databases`](http://127.0.0.1:8000/databases) ページ）。

- このディレクトリは **`.gitignore` 済み**（音声を Git/GitHub に上げないため）。`git clone` には含まれません。
- 中身はサーバーのディスクに永続します（`git pull`・再起動では消えません）。
- **別サーバーへ移植**したいときは、Git ではなく `scp` で直接コピーします（SSH 暗号化・外部を経由しない）:

  ```bash
  scp -r voice_databases user@new-server:~/path/to/audio-diarization-transcript/
  ```

#### 短いクリップをまとめて1人にする

話者照合には **1人あたり3秒以上**（安定して欲しいのは5〜10秒）の音声が要ります。1本では足りないときは、DB管理画面の「**短いクリップをまとめて1人にする**」に話者名と複数のクリップを入れてください。裏で1本に繋いで登録します。

```
voice_databases/<DB名>/
├── 田村.wav                    # 繋いだ結果。照合に使われる
└── _clips/                     # 繋ぐ前の素材。照合には使われない
    └── 田村/
        ├── 001_tamura_a.wav
        └── 002_tamura_b.wav
```

- 素材が残るので、**同じ話者名で追加**すれば前のクリップも含めて繋ぎ直されます。
- 繋いでよいのは**同じ口調の声だけ**です。埋め込みはファイル全体の平均になるため、通常の声と泣き声を繋ぐと両者の中間に寄り、どちらにも遠くなります。口調が違う声は `田村_泣き` のように**別の話者名**で登録してください。
- 話者一覧には**登録音声の長さと素材の本数**が出ます。3秒未満なら注意が表示されます。
- 改名・削除すると `_clips/` も一緒に移動・退避します。


#### 削除とゴミ箱（`voice_databases/.trash/`）

GUI からの削除は**その場では消さず**、`voice_databases/.trash/` へ退避します。
確認ダイアログを押し間違えても戻せるようにするためです。

```
voice_databases/
├── 会議A/                              # 通常のDB
└── .trash/
    ├── 20260728-143000_会議B/          # DB ごと削除したもの
    └── 20260728-143512_会議A_太郎.wav  # 話者1件を削除したもの
```

- **戻すとき**は、`.trash/` の中身を元の名前に直して `voice_databases/` 直下へ移すだけです。

  ```bash
  mv voice_databases/.trash/20260728-143000_会議B voice_databases/会議B
  ```

- `.trash/` は DB 一覧には出ません。DB 名としても指定できません。
- **自動削除はしません。** 削除してもディスク使用量は減らないので、
  溜まってきたら手で空にしてください。

  ```bash
  rm -rf voice_databases/.trash/*
  ```

### 背景音除去（denoise）

Step 1 の詳細設定で BGM/背景音の除去モードを選べます。

| モード | モデル | 実行系 | 用途 |
|---|---|---|---|
| `off` | （なし） | — | BGM が無い音声向け。Whisper はノイズ耐性が高く、まず `off` 推奨 |
| `fast` | Kim_Vocal_2.onnx | onnxruntime | 穏やかな除去。`off` で物足りないとき |
| `high` | mel_band_roformer | PyTorch (GPU) | 攻撃的。音楽のリード/バック分離向けで、トーク音声では用途違いになりがち |

> Spark (aarch64) では `onnxruntime-gpu` の wheel が無いため `fast`（ONNX）は CPU 実行になります。
> `high`（PyTorch）は cu129 で GPU 実行されます。

---

## CLI コマンド版（個別実行）

```bash
uv run python -m src.matching 台本.csv 音声認識.srt 対応表.csv
uv run python -m src.subtitle_gen 対応表.csv 字幕.srt
```

入力が全文の手動書き起こしのときは `--drop-unmatched-stt` を付けます
（マッチしなかった音声認識文を字幕にしない。対応表には `subtitle_text` を空欄にして
残ります）。台本 CSV では付けないでください（アドリブが字幕から消えます）。

```bash
uv run python -m src.matching 書き起こし.csv 音声認識.srt 対応表.csv --drop-unmatched-stt
```

台本 CSV の形式:

```csv
type,speaker,contents
dialogue,話者A,こんにちは、世界
dialogue,話者B,お疲れ様です
```

---

## 話者分離結果（RTTM）

文字起こしの実行時に、話者分離の結果を RTTM としても保存します（出力CSVと同じ場所に `<CSV名>.rttm`）。
文字起こしCSVは「1区間に話者1人」なので同時刻の重なりが残りませんが、RTTM には残るので、
あとから重なりを確認できます。保存に失敗しても字幕生成は続行します。

**Web UI の Step 1 では出力ファイル名を素材ごとに変えてください。** 既定の `transcription.srt`
のままだと、複数の素材が互いに上書きします。`転スラ.srt` と入れれば `temp/転スラ.csv` と
`temp/転スラ.rttm` が残ります。

---

## 精度調整用のログ（`logs/`）

実行するたびに、リポジトリ直下の `logs/` へ5つの CSV を書きます（**毎回上書き**。
画面には出さないので、精度を見直したいときにここを見てください）。同時に2件走らせると
混ざるので、1件ずつ流してください。

| ファイル | いつ書かれるか | 内容 |
| --- | --- | --- |
| `speaker_matching.csv` | Step 1（話者照合の直後） | 1行 = 1クラスタ。割り当てた話者・そのコサイン距離・2番目に近かった話者とその距離・差（`margin`）・不明（`Unknown_NN`）になったか・凝集度（`cohesion`）・区間数・外れ値の数（`outliers`）・クラスター全体を区間ごとに照合したか（`per_segment`） |
| `speaker_distances.csv` | Step 1（同上） | 1行 = 1クラスタ、列 = 登録話者すべての距離。しきい値を決め直すとき用 |
| `unknown_segments.csv` | Step 1（同上） | 1行 = 1区間。区間ごとに照合して `Unknown_NN` になったものだけ（外れ値として除かれた区間を含む）。時刻・長さ・最も近かった登録話者と距離・`margin`・全登録話者との距離。なぜ拾えなかったのかを調べる用（時刻があるので音声を聞き返せる） |
| `diarization_transcript.csv` | Step 1（文字起こしCSVの書き出し直後） | 1行 = 1区間。`cluster_label`（話者分離の時点のラベル）と `speaker`（照合後の名前）を並べたもの。分離の誤りと照合の誤りを分けて数えるとき用。`match_method` はその名前がどの照合で決まったか（`cluster` クラスター単位 / `representative` 代表区間1つ / `outlier` 外れ値の個別照合 / `segment` 区間ごと / `majority` 区間ごとのクラスターの多数決 / `none` 重なりなし）、`nearest` はしきい値を無視して最も近かった登録話者。話者の認識率の評価（下記）はこのファイルを読む |
| `stage_durations.csv` | Step 1（ジョブ終了時） | 工程ごとの所要時間と状態（`done` / `error`） |
| `subtitle_matching.csv` | Step 3（対応表の書き出し直後） | 採用された対応ペアだけ。類似度・台本側の本文・音声認識側の本文と時刻 |

置き場は環境変数 `PIPELINE_LOGS_DIR` で変えられます（Mac と Spark で分けたいとき用）。
`logs/` は `.gitignore` 済みです。Spark の Web アプリで動かした場合、ログは **Spark 側の**
リポジトリ直下にできるので、`ssh spark 'cat ~/yamada/dev/audio-diarization-transcript/logs/speaker_matching.csv'`
のように取り出してください。

ログは副産物なので、書き出しに失敗しても本処理は止めずに警告だけ出します。

---

## 字幕の時刻ずれを測る（評価用）

生成した字幕を正解字幕と突き合わせ、時刻のずれを数値にします。改善の前後を
同じ測り方で比べるためのもので、本処理からは呼ばれません。

```bash
uv run python -m src.evaluation.subtitle_timing 字幕.srt 正解字幕.csv
```

ずれの一覧を表計算で見たいときは `--csv` を付けます。

```bash
uv run python -m src.evaluation.subtitle_timing 字幕.srt 正解字幕.csv --csv ずれ.csv
```

正解字幕CSVは `開始時刻` / `終了時刻` / `字幕` 列を持つもの（`話者` 列は任意）。
出るのは次の3つです。

| 項目 | 内容 |
| --- | --- |
| 開始時刻のずれ | 「生成 − 正解」の中央値・平均・ばらつき。**負なら字幕のほうが早い** |
| 長さ0の字幕 | 画面に出ない字幕。0件が正常 |
| 表示が長すぎる字幕 | 1文字あたり0.6秒を超えるもの。無音やBGMを抱え込んでいる疑い |

対応付けは本文の文字の似かたで行い、前後15秒の範囲だけを探します（「成功しました」
のように何度も出る文が、遠い位置の同じ文に対応付くのを防ぐため）。6文字未満の本文は
偶然一致しやすいので対応付けに使いません。

---

## 話者の認識率を測る（評価用）

Step 1 で付けた話者名を正解字幕と突き合わせ、認識率を出します。本処理からは呼ばれません。
読むのは Step 1 が書いたログ `logs/diarization_transcript.csv` です
（`match_method` 列の無い古いログはエラーになるので、音声を処理し直してください）。

```bash
uv run python -m src.evaluation.speaker_accuracy 正解字幕.csv logs/diarization_transcript.csv
```

正解1行ごとの明細を表計算で見たいときは `--csv` を付けます。

```bash
uv run python -m src.evaluation.speaker_accuracy 正解字幕.csv logs/diarization_transcript.csv --csv 明細.csv
```

採点のしかた:

- 単位は**正解字幕の1行**。時刻が重なる出力行の話者名で採点する
- 話者欄が空の行は、直前に話者が書かれた行の話者で埋める（字幕は同じ人が続くと話者名を省くため）
- 効果音・音楽だけの行と、話者が「なし」だけの行は母数から外す
- 正解が1人なら一番長く重なる出力行で判定する。複数人なら「当てた人数 ÷ 正解の人数」を得点にする
- **厳しめ**は出力そのまま、**ゆるめ**は `Unknown_NN` をしきい値を無視した最寄りの話者（`nearest`）に置き換えて採点する
- 誤りと Unknown は、照合のしかたで「クラスタ単位」「個別」「多数決」「重なりなし」に分けて数える

### 生成字幕の話者名の正解率

上の認識率は**音声認識（Step 1）**の話者名を測ったものです。書き起こしと照合した後の
**生成字幕**の話者名は、次のコマンドで測ります。話者名の無い書き起こしを使った場合の、
見る人に届く字幕の正しさが分かります（書き起こしに話者名があれば、そちらが優先して
字幕に入るので、話者照合の力を測ったことにはなりません）。

```bash
uv run python -m src.evaluation.subtitle_speaker_accuracy 正解字幕.csv 対応表.csv --csv 明細.csv
```

- 渡すのは字幕 SRT ではなく、その元の**対応表 CSV**（SRT は名前を省くので、「前と同じ人」と「名前が空欄」を区別できない）
- 採点のしかたは上の**厳しめ**と同じ。**ゆるめ**は出ない（対応表に最寄りの話者が無いため）
- 対応する音声認識が見つからず話者名が空欄の行は「名前なし」に数える

---

## プロジェクト構成

処理の流れは **4つの窓口**に分かれています。主要な流れはこの4ファイルだけ読めば追えます。

| 窓口 | ファイル | 入力 → 出力 |
|---|---|---|
| 1 | `src/transcription.py` | 映像/音声 → 文字起こし SRT（＋CSV・RTTM） |
| 2 | `src/speaker_verification.py` | 話者分離の区間 × 音声特徴DB → 話者名 |
| 3 | `src/matching.py` | 台本(`.csv`/`.txt`) ＋ 文字起こしSRT → 対応表CSV |
| 4 | `src/subtitle_gen.py` | 対応表CSV → 字幕SRT |

窓口2 は**自分では話者分離をしません**。窓口1 が1回だけ分離した結果を受け取ります
（同じ音声を2回分離すると、一番重い工程が二重に走るため）。

エントリポイントはルートに置き、実体は `src/` 配下に機能ごとのパッケージとして持ちます。

```
audio-diarization-transcript/
├── main.py                     # CLI のエントリポイント（実体は src/cli/）
├── app.py                      # Web のエントリポイント（実体は src/web/）
├── spark-up.sh / -down.sh / -logs.sh   # Spark 上の app.py を Mac から操作する（SSHトンネル）
├── spark-serve.sh              # Spark 上で外部公開+HTTPS 常駐させる（トンネル無し運用）
├── src/
│   ├── transcription.py        # ★窓口1 映像/音声 → 文字起こしSRT
│   ├── speaker_verification.py # ★窓口2 区間 × 音声特徴DB → 話者名
│   ├── matching.py             # ★窓口3 台本 + 文字起こし → 対応表CSV
│   ├── subtitle_gen.py         # ★窓口4 対応表CSV → 字幕SRT
│   ├── config.py               # 定数・既定値・パス（しきい値/モデル名/出力名）
│   ├── common/                 # 複数機能から使う共通処理
│   │   ├── audio.py            #   ffmpeg 呼び出し（切り出し・16kHz mono 変換）
│   │   ├── csv_io.py           #   BOM 付き UTF-8 CSV の読み書き
│   │   ├── json_io.py          #   JSON のアトミックな読み書き（ジョブ状態用）
│   │   ├── files.py            #   一時ファイルの後始末
│   │   ├── filenames.py        #   出力ファイル名の検証（パストラバーサル対策）
│   │   ├── logging.py          #   ロギング設定と get_logger
│   │   ├── speaker_names.py    #   話者名の濁点の表し方を NFC にそろえる
│   │   └── timecode.py         #   時刻文字列 ⇔ 秒の相互変換
│   ├── cli/runner.py           # CLI 本体（引数解析 → 窓口2 → 窓口1）
│   ├── diarization/            # 窓口1・2 の中身（前処理・話者分離・照合）
│   │   ├── processor.py        #   AudioProcessor（前処理〜CSV出力の司令塔）
│   │   ├── pipeline.py         #   pyannote パイプラインの読み込み・実行
│   │   ├── vocals.py           #   背景音除去（audio-separator）
│   │   ├── clusters.py         #   クラスタの代表区間・未知クラスタの永続化
│   │   ├── speaker_identifier.py   # 埋め込み抽出とコサイン距離による照合
│   │   ├── unknown_labels.py   #   不明な話者のラベル（Unknown_NN / Unknown）
│   │   ├── embedding_cache.py  #   話者エンベディングの永続キャッシュ
│   │   ├── registry.py         #   音声特徴の登録ファイルの収集・照合器のキャッシュ
│   │   ├── transcript.py       #   文字起こし結果 → CSV（＋ログCSVの行）
│   │   ├── transcript_log.py   #   分離ラベル付き文字起こしのログCSV
│   │   ├── segment_timing.py   #   文字起こし区間を発話区間の内側へ詰める
│   │   └── torch_compat.py     #   torch のバージョン差異の吸収
│   ├── evaluation/             # 評価用（本処理からは呼ばない）
│   │   ├── subtitle_timing.py  #   字幕の時刻ずれを正解字幕と比べる
│   │   ├── speaker_accuracy.py #   音声認識の話者名を正解字幕と比べる
│   │   └── subtitle_speaker_accuracy.py # 生成字幕の話者名を正解字幕と比べる
│   ├── whisper_backends/       # 窓口1 の中身（whisper.cpp による文字起こし）
│   │   ├── backend.py          #   公開API（モデル読み込みと実行）
│   │   ├── model_ids.py        #   モデル指定 → ggml モデル名
│   │   ├── model_files.py      #   ggml モデルの置き場の解決
│   │   ├── segments.py         #   セグメント時刻の正規化
│   │   ├── token_timing.py     #   DTW による話し始めの時刻の取り出し
│   │   ├── hallucination.py    #   幻聴フレーズの除外
│   ├── subtitle/               # 窓口3・4 の中身（対応付けのアルゴリズム）
│   │   ├── loader.py           #   台本CSV / SRT の読み込み
│   │   ├── ngram.py            #   テキスト正規化と N-gram 生成
│   │   ├── sound_effects.py    #   効果音・音楽の行の判定
│   │   ├── embedding.py        #   SentenceTransformer + FAISS 近傍探索
│   │   ├── alignment.py        #   候補ペア生成と WLIS
│   │   └── report.py           #   マッチ結果の CSV 出力・集計表示
│   ├── voice_db/registry.py    # 音声特徴データベース（作成・話者の追加/削除/改名）
│   ├── web/                    # FastAPI + htmx の Web アプリ層（窓口を呼ぶだけ）
│   │   ├── application.py      #   ルータ登録（create_app）＋認証ミドルウェア
│   │   ├── auth.py             #   アクセスキー認証（APP_API_KEY。未設定なら素通し）
│   │   ├── serving.py          #   待ち受けアドレス・ポート・HTTPS の決定
│   │   ├── templating.py       #   Jinja2 環境とエラー表示
│   │   ├── storage.py          #   temp/ への保存とパス解決
│   │   ├── jobs.py             #   ジョブの発行・永続化・進捗・CSV再ラベル
│   │   ├── log_capture.py      #   処理ログの捕捉（失敗時のエラー表示用）
│   │   ├── forms.py            #   フォーム値のパース・HFトークンの解決
│   │   ├── errors.py           #   そのまま画面に出す入力エラー
│   │   └── routes/             #   pages / login / transcription / matching /
│   │                           #   generation / databases / unknowns
│   └── spark/                  # DGX Spark へ推論をオフロードする API
│                               #   （Path 2。**現在未使用**のまま維持している）
├── templates/                  # Jinja2 テンプレート
│   ├── base.html               #   全画面の土台（ヘッダー・フッター）
│   ├── step1.html / step2.html / step3.html   # 手順ごとの画面
│   ├── databases.html / unknowns.html
│   └── partials/               #   htmx の差し替え片・ステップ表示
├── static/css/dads.css         # デジタル庁デザインシステムに合わせたCSS
├── tests/                      # pytest（重いモデルはモック）
├── temp/                       # 作業ディレクトリ（.gitignore 済み）
└── voice_databases/            # 音声特徴DB（.gitignore 済み。.trash/ が削除済みの退避先）
```

---

## 開発

テストとリンタは開発用の依存（`pytest` / `httpx` / `ruff`）を入れてから実行します。

```bash
uv sync --group dev
# 標準の pip を使う場合: pip install pytest httpx ruff
```

```bash
uv run pytest -q                  # テスト（重いモデルとネットワークはモック）
uv run pytest tests/test_web_transcription.py -q   # ファイル単位
uv run ruff check .               # リンタ
uv run ruff format .              # フォーマッタ
```

- テストは**重いモデル（pyannote / Whisper / SentenceTransformer / audio-separator）を読み込みません**。
  ロジック層とルーティングだけを検証するため、GPU も HF トークンも不要です。
- テスト名は日本語で「何がどうなるか」を書いています。
- Web ルートのテストで差し替えるモジュールは [`tests/conftest.py`](tests/conftest.py) に集約しています。
  実装の置き場所を動かしたときは、まずここを直してください。
