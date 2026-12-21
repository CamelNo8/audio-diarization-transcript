"""声紋登録ディレクトリの読み取りと、話者識別器のプロセス内キャッシュ。

識別器は、話者分離パイプラインが内部で持つ埋め込みモデルを借りて作る。
同じモデルを2回読み込まず、分離と照合で「同一話者」の基準も揃うため。
識別器は話者分離モデルごとに1つだけ作って使い回す。使い回す際は登録済みの
話者をいったん空にして、呼び出しごとの登録内容が混ざらないようにする。
"""

from __future__ import annotations

import os
from pathlib import Path

from src.common.logging import get_logger
from src.common.speaker_names import normalize_speaker_name
from src.diarization.pipeline import (
    extract_embedding_model,
    get_cached_pipeline,
    select_device,
)
from src.diarization.speaker_identifier import SpeakerIdentifier

logger = get_logger(__name__)

#: 声紋登録ディレクトリで対象とする拡張子。
SUPPORTED_REGISTRY_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".mp4",
    ".mov",
    ".ogg",
    ".opus",
    ".aac",
    ".wma",
}

#: 話者分離モデルID → 初期化済みの識別器
_SPEAKER_IDENTIFIER_CACHE: dict[str, SpeakerIdentifier] = {}

#: Hugging Face のオフライン取得を制御する環境変数。
_HF_HUB_OFFLINE = "HF_HUB_OFFLINE"


def get_cached_speaker_identifier(
    diarization_model_id: str, hf_token: str, threshold: float
) -> SpeakerIdentifier:
    """識別器を取得する（同じ話者分離モデルなら初期化済みのものを再利用する）。

    Args:
        diarization_model_id: 話者分離モデルID。この中の埋め込みモデルで照合する。
        hf_token: Hugging Face アクセストークン。
        threshold: 話者一致判定のコサイン距離しきい値。

    Returns:
        登録話者が空の状態にリセットされた識別器。

    Raises:
        ValueError: Hugging Face トークンが空の場合。
    """
    cached = _SPEAKER_IDENTIFIER_CACHE.get(diarization_model_id)
    if cached is not None:
        cached.threshold = threshold
        cached.registry_embeddings = {}
        return cached

    if not hf_token:
        raise ValueError(
            "Hugging Face トークンが未設定です。"
            "環境変数 HF_TOKEN か --hf_token で指定してください。"
        )
    _SPEAKER_IDENTIFIER_CACHE[diarization_model_id] = _create_identifier(
        diarization_model_id, hf_token, threshold
    )
    return _SPEAKER_IDENTIFIER_CACHE[diarization_model_id]


def _create_identifier(
    diarization_model_id: str, hf_token: str, threshold: float
) -> SpeakerIdentifier:
    """識別器を作る。オフラインで作れない場合だけ一度オンラインで再試行する。"""
    try:
        return _build_identifier(diarization_model_id, hf_token, threshold)
    except Exception:
        # モデルがローカルに無い初回のみ、オフライン指定を一時的に外して取得する
        previous = os.environ.get(_HF_HUB_OFFLINE)
        os.environ[_HF_HUB_OFFLINE] = "0"
        try:
            return _build_identifier(diarization_model_id, hf_token, threshold)
        finally:
            _restore_env(_HF_HUB_OFFLINE, previous)


def _build_identifier(
    diarization_model_id: str, hf_token: str, threshold: float
) -> SpeakerIdentifier:
    """話者分離パイプラインの埋め込みモデルを借りて識別器を作る。"""
    pipeline = get_cached_pipeline(diarization_model_id, hf_token, select_device())
    model_name, model = extract_embedding_model(pipeline)
    logger.info(f"話者照合は話者分離の埋め込みモデルを使います: {model_name}")
    return SpeakerIdentifier(model_name=model_name, model=model, threshold=threshold)


def _restore_env(key: str, previous: str | None) -> None:
    """環境変数を元の状態へ戻す（元が未設定ならキーごと削除する）。"""
    if previous is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = previous


def collect_registry_files(registry_dir: Path) -> dict[str, Path]:
    """声紋登録ディレクトリ内の音声ファイルを収集する。

    Args:
        registry_dir: 登録用音声を置いたディレクトリ。

    Returns:
        ``{話者名: パス}``。話者名はファイル名の stem を NFC にそろえたもの
        （Mac で作ったファイル名の濁点の分かれた形を、台本の名前と一致させるため）。

    Raises:
        NotADirectoryError: ディレクトリが存在しない場合。
        ValueError: ファイル名の stem が空、重複（NFC にそろえて同じになるものを含む）、
            または対象ファイルが無い場合。
    """
    if not registry_dir.is_dir():
        raise NotADirectoryError(f"声紋登録ディレクトリが存在しません: {registry_dir}")

    parsed: dict[str, Path] = {}
    for path in sorted(registry_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_REGISTRY_EXTENSIONS:
            continue
        name = normalize_speaker_name(path.stem)
        if not name:
            raise ValueError(f"ファイル名が空のため登録できません: {path}")
        if name in parsed:
            raise ValueError(
                f"登録ファイル名（stem）が重複しています: {name} "
                f"({parsed[name]} と {path})"
            )
        parsed[name] = path

    if not parsed:
        raise ValueError(
            f"声紋登録ディレクトリ内に対象音声ファイルが見つかりません: {registry_dir} "
            f"(対象拡張子: {sorted(SUPPORTED_REGISTRY_EXTENSIONS)})"
        )

    return parsed
