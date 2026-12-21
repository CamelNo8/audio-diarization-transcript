"""プロジェクト全体で共有する定数・既定値。

閾値・モデル名・パスはここに集約する（規約4.5）。
モジュール固有の値は各モジュール側に置く。
"""

from __future__ import annotations

from pathlib import Path

# ===================================================================
# パス
# ===================================================================
#: リポジトリのルート（このファイルは <root>/src/config.py にある）
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Web UI の作業ディレクトリ（アップロード音声・生成物の置き場）
TEMP_DIR = PROJECT_ROOT / "temp"

#: 未知話者クラスタのジョブ保存先
CLUSTERS_ROOT = TEMP_DIR / "clusters"

#: Jinja2 テンプレートの置き場
TEMPLATES_DIR = PROJECT_ROOT / "templates"

#: CSS などの静的ファイルの置き場（Web UI が /static として配信する）
STATIC_DIR = PROJECT_ROOT / "static"

#: パイプラインのログ CSV の置き場（環境変数 PIPELINE_LOGS_DIR で上書き可）。
#: 画面には出さない数値（照合スコア・マッチングスコア・工程の所要時間）を
#: ここへ毎回上書きで書く。
DEFAULT_LOGS_DIR = PROJECT_ROOT / "logs"

#: :data:`DEFAULT_LOGS_DIR` を差し替える環境変数の名前。
LOGS_DIR_ENV = "PIPELINE_LOGS_DIR"

#: 話者照合の結果（1行 = 1クラスタ）
SPEAKER_MATCHING_LOG_NAME = "speaker_matching.csv"

#: クラスタ × 登録話者すべてのコサイン距離
SPEAKER_DISTANCES_LOG_NAME = "speaker_distances.csv"

#: Unknown になった区間ごとの候補距離のログCSV（原因調べ用）
UNKNOWN_SEGMENTS_LOG_NAME = "unknown_segments.csv"

#: 分離ラベル（クラスタID）付きの文字起こし。
#: 分離の誤りと照合の誤りを分けて測るために残す。
DIARIZATION_TRANSCRIPT_LOG_NAME = "diarization_transcript.csv"

#: 字幕マッチングで採用された対応ペア
SUBTITLE_MATCHING_LOG_NAME = "subtitle_matching.csv"

#: 工程ごとの所要時間
STAGE_DURATIONS_LOG_NAME = "stage_durations.csv"

#: 声紋データベースの既定ルート（環境変数 VOICE_DB_ROOT で上書き可）
DEFAULT_VOICE_DB_ROOT = PROJECT_ROOT / "voice_databases"

#: 繋ぐ前の素材クリップを置くフォルダ名（DB直下）。
#: ディレクトリなので話者ファイルの一覧・照合対象には入らない。
CLIPS_DIR_NAME = "_clips"

#: 登録音声として最低限あってほしい長さ（秒）。これ未満なら画面で注意する。
RECOMMENDED_REGISTRATION_SEC = 3.0

#: 話者エンベディング永続キャッシュの既定ルート
#: （環境変数 EMBEDDING_CACHE_DIR で上書き可）
DEFAULT_EMBEDDING_CACHE_DIR = PROJECT_ROOT / "embedding_cache"

# ===================================================================
# 音声フォーマット
# ===================================================================
#: pyannote / Whisper へ渡す音声のサンプリングレート
TARGET_SAMPLE_RATE_HZ = 16000

#: 同上（モノラル）
TARGET_CHANNELS = 1

# ===================================================================
# 話者分離・話者照合
# ===================================================================
#: 同一話者と判定するコサイン距離の既定閾値。
#: 2026-12-14 に転スラ第1話で実測した値から決めた。正しく当たったクラスタの距離は
#: 最大 0.501、唯一外したものは 0.673 だったので、その間に線を引くと誤りだけ落とせる。
#: 下げるほど Unknown が増え、上げるほど別人を同一話者と誤判定しやすくなる。
DEFAULT_SPEAKER_THRESHOLD = 0.6

#: 話者分離（ダイアライゼーション）パイプライン。
#: 話者照合も、この中の埋め込みモデル（wespeaker-voxceleb-resnet34-LM）を借りて使う。
#: 読み込みが1回で済み、「分離が同一話者とみなす基準」と「照合の基準」も揃う。
DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"

#: クラスタ内の各区間から埋め込みを取るのに必要な最短の長さ（秒）。
#: これより短い区間は特徴量が安定しないので抽出しない。
MIN_EMBEDDING_SEGMENT_SEC = 0.5

#: クラスタの凝集度（各区間と重心とのコサイン距離の中央値）の上限。
#: 2026-12-14 の実測では正常なクラスタが 0.307〜0.347、
#: 別話者が混ざったクラスタが 0.467 だったので、その間に線を引いた。
CLUSTER_COHESION_LIMIT = 0.40

#: 区間数がこれ未満のクラスタは、凝集度によらず区間ごとの照合に回す。
#: 凝集度は距離の「中央値」なので、標本が少ないと統計量として当てにならないため。
#: 5 は、中央値が意味を持つ最小限であり、1.5IQR の四分位計算（4個以上が必要）も
#: 満たせる値。実測では 3 と 5 で結果が変わらず、10 以上に上げると
#: 正解が減って Unknown が増えた（2026-12-15, 転スラ第1話）。
CLUSTER_MIN_SEGMENTS = 5

#: 外れ値判定（1.5IQR）の係数。Q3 + この値 × (Q3 - Q1) より遠い区間を重心計算から外す。
OUTLIER_IQR_FACTOR = 1.5

#: 登録音声の前後を切り落とす秒数（無音・言い出しのブレを除くため）
REGISTRATION_TRIM_SEC = 0.5

#: トリミング後に最低限残したい音声長（秒）
REGISTRATION_MIN_REMAINING_SEC = 0.5

#: 文字起こし区間を発話区間へ詰めたあと、最低限残したい長さ（秒）。
#: これより短くなる場合は詰めない（字幕が一瞬で消えるのを防ぐ）。
MIN_SNAPPED_SEGMENT_SEC = 0.3

#: 話し始めの目安（whisper.cpp の DTW）と、話者分離の発話区間の開始との差が
#: これ以下なら、同じ発話とみなして発話区間の開始に合わせる（秒）。
#: 2026-12-15 に転スラ第1話で決めた値。0.8 だと「平和だな」の開始が
#: 発話区間に届かず1秒早くなり、1.2 なら正しく合う。
MAX_ONSET_REGION_GAP_SEC = 1.2

#: 発話区間の開始が文字起こし区間の開始よりこれ以下だけ早い場合は、
#: 時刻の粗さによる誤差とみなし、前のセリフの残りとして扱わない（秒）。
REGION_START_TOLERANCE_SEC = 0.1

#: 音声にマッチしなかった台詞を字幕として出すときの、最低の表示時間（秒）。
#: 前後のマッチ行が隙間なく並んでいると空きが無く、長さ0の字幕ができてしまう。
MIN_SUBTITLE_SEC = 0.5

#: 空きが足りないとき、直前の字幕から借りてよい時間の割合。
#: 借りすぎると実際に話している行が読めなくなるため半分までとする。
SUBTITLE_BORROW_RATIO = 0.5

#: クラスタの代表区間として優先する最短の長さ（秒）。
#: これ未満しか無いクラスタは、その中の最長区間を使う。
MIN_REPRESENTATIVE_SEC = 1.0

#: 照合が不安定だった区間（既知の話者だが短くて決めきれない）に付けるラベルの接頭辞。
#: 後ろに元のクラスタ番号が付く（SPEAKER_06 → Unknown_06）。
UNKNOWN_LABEL_PREFIX = "Unknown_"

#: まとまっているのに誰とも遠いクラスタ（未登録の新しい話者の候補）の接頭辞。
#: 後ろに元のクラスタ番号が付く（SPEAKER_02 → new_02）。
NEW_SPEAKER_LABEL_PREFIX = "new_"

#: 話者分離のどのクラスタとも重ならない行に付けるラベル（比べる声が無い）。
NO_CLUSTER_LABEL = "Unknown"

#: 字幕の行の話者名がどの照合で決まったか。
#: diarization_transcript.csv の match_method 列に入る。
#: クラスタ単位で名前を配った
MATCH_METHOD_CLUSTER = "cluster"
#: 0.5秒以上の区間が無く、代表区間1つだけで照合したクラスタの名前を配った
MATCH_METHOD_REPRESENTATIVE = "representative"
#: クラスタ単位で照合したクラスタの外れ値として、区間を個別に照合した
MATCH_METHOD_OUTLIER = "outlier"
#: クラスタ全体を区間ごとに照合した
MATCH_METHOD_SEGMENT = "segment"
#: 区間ごとに照合したクラスタで、照合した区間と重ならず多数決の名前を配った
MATCH_METHOD_MAJORITY = "majority"
#: どのクラスタとも重ならない
MATCH_METHOD_NONE = "none"

# ===================================================================
# 文字起こし
# ===================================================================
#: Whisper の既定モデル（whisper.cpp の ggml モデル名）
DEFAULT_WHISPER_MODEL = "large-v3"

#: whisper.cpp のサンプリング方式（0 = greedy / 1 = ビームサーチ）。
#:
#: **ビームサーチは使わない。** 実測（アニメ1話の冒頭3分、large-v3）で、
#: ビームサーチ（幅5）は冒頭の音楽区間で「♪ 音楽」を出したあと復帰できず、
#: 120秒以降の会話をすべて落とした。greedy は同じ素材で正しく復帰する。
WHISPER_CPP_SAMPLING_STRATEGY = 0

#: greedy の候補数。温度フォールバック時に複数候補から選ぶ
#: （whisper.cpp 付属 CLI の既定値と同じ）。
WHISPER_CPP_BEST_OF = 5

#: whisper.cpp のデコード設定。
#:
#: 幻聴（ハルシネーション）対策は whisper.cpp の既定値がそのまま使えるので、
#: 既定と同じ値を明示して固定している
#: （ライブラリ更新で既定が変わっても挙動を変えないため）。
#:
#: - ``n_max_text_ctx`` … **0 にして前の窓の文を引き継がせない。幻聴対策の本体。**
#:   ``no_context`` は処理開始時に履歴を消すだけで、各窓の出力は毎回
#:   プロンプトに積み直されてしまう（whisper.cpp:7095 と :7792 / :7285）。
#:   15分のアニメ素材では、一度幻聴ループに入ると最後まで戻らなかった
#:   （実測: 幻聴除去後 90行/715文字 → 0 にすると 242行/2703文字。
#:   処理時間も 308秒 → 127秒）。
#: - ``no_context`` … 念のため併用する（開始時の履歴を消す）
#: - ``temperature_inc`` … 崩壊した窓を温度を上げて再試行する
#: - ``entropy_thold`` / ``logprob_thold`` … 再試行するかの閾値
#: - ``no_speech_thold`` … 無音と判定する閾値
WHISPER_CPP_DECODE_PARAMS = {
    "n_max_text_ctx": 0,
    "no_context": True,
    "temperature": 0.0,
    "temperature_inc": 0.2,
    "entropy_thold": 2.4,
    "logprob_thold": -1.0,
    "no_speech_thold": 0.6,
    "translate": False,
    "suppress_blank": True,
    # 進捗や時刻の表示はライブラリ側では出さず、src/common/logging.py に任せる
    "print_progress": False,
    "print_realtime": False,
    "print_timestamps": False,
}

#: 幻聴（ハルシネーション）とみなす定型フレーズ。
#: 無音・音楽だけの区間で Whisper が出力しがちな、学習データ由来の決まり文句。
#: 環境変数 HALLUCINATION_PHRASES_FILE で素材ごとに追記できる
#: （src/whisper_backends/hallucination.py を参照）。
DEFAULT_HALLUCINATION_PHRASES = (
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "ご清聴ありがとうございました",
    "ご清聴ありがとうございます",
    "最後までご視聴いただきありがとうございます",
    "最後までご視聴いただきありがとうございました",
    "チャンネル登録をお願いします",
    "チャンネル登録よろしくお願いします",
    "おわり",
    "END",
)

# ===================================================================
# 背景音 / BGM 除去
# ===================================================================
#: audio-separator の既定分離モデル
#: （HuggingFace の karaokenerds/all-uvr-models から取得）
DEFAULT_SEPARATOR_MODEL = "Kim_Vocal_2.onnx"

#: 除去の強度と audio-separator のモデルの対応。``None`` は除去しない。
#: 未知のキーも「除去しない」として扱う（``.get()`` が ``None`` を返すため）。
DENOISE_MODELS = {
    "off": None,
    "fast": DEFAULT_SEPARATOR_MODEL,
    "high": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
}

#: 手動書き起こし .txt の 1 台詞に許す改行の数。
#: 表計算ソフトの書き出しでは、セル内改行のある字幕が `"…"` で囲まれて
#: 複数行になる。引用符の対応が崩れた入力では、以降が1つの台詞に
#: 吸い込まれてしまうため、これを超えたら警告する（処理は続ける）。
MAX_SCRIPT_LINE_BREAKS = 4

# ===================================================================
# 字幕マッチング
# ===================================================================
#: 台本・音声認識テキストをまとめる N-gram の最大長
NGRAM_MAX_N = 3

#: 近傍探索で1件あたり取得する候補数
SIMILAR_VECTOR_TOP_K = 10

#: 文埋め込みモデル（多言語 STS）
SENTENCE_EMBEDDING_MODEL = "stsb-xlm-r-multilingual"

# ===================================================================
# 名前の検証
# ===================================================================
#: DB名・話者名に使えない文字（ファイル名として不正になるもの）
INVALID_NAME_CHARS = set('/\\:*?"<>|')

# ===================================================================
# 出力ファイルの既定名
# ===================================================================
#: 文字起こしの字幕 SRT（Web の Step 1）
DEFAULT_TRANSCRIPTION_SRT_NAME = "transcription.srt"

#: 台本と音声認識の対応表 CSV（Web の Step 2）
DEFAULT_MATCHING_CSV_NAME = "対応表.csv"

#: 編集済み対応表から生成する字幕 SRT（Web の Step 3）
DEFAULT_SUBTITLE_SRT_NAME = "subtitles.srt"
