"""Step 1: 音声から文字起こし CSV / SRT を作る。"""

from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse

import src.voice_db.registry as vdb
from src.common.files import remove_quietly
from src.common.filenames import safe_output_name
from src.common.log_csv import write_log_csv
from src.common.logging import get_logger
from src.common.stage_tracker import STATUS_PENDING, StageTracker
from src.config import (
    DEFAULT_DIARIZATION_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SPEAKER_THRESHOLD,
    DEFAULT_TRANSCRIPTION_SRT_NAME,
    DEFAULT_WHISPER_MODEL,
    STAGE_DURATIONS_LOG_NAME,
)
from src.diarization.processor import STAGE_NAMES
from src.diarization.registry import SUPPORTED_REGISTRY_EXTENSIONS
from src.speaker_verification import load_verifier
from src.transcription import (
    TranscriptionOutputs,
    TranscriptionSettings,
    transcribe_to_srt,
)
from src.web import jobs, storage
from src.web.errors import WebInputError
from src.web.forms import parse_opt_int, resolve_hf_token
from src.web.log_capture import capture_root_logs
from src.web.templating import render_error, templates

logger = get_logger(__name__)

router = APIRouter()

#: 失敗したときにエラー画面へ出すログ末尾の長さ（文字数）。
_FAILURE_LOG_CHARS = 2000

#: 進捗を取り直す間隔（htmx の hx-trigger に埋め込む）。
POLL_INTERVAL = "2s"


@dataclass(frozen=True)
class _TranscriptionRun:
    """検証を通したあとの、1回分の実行条件。"""

    job_id: str
    audio_path: Path
    options: "TranscriptionOptions"
    registry_dir: Optional[Path]
    hf_token: str


@dataclass
class TranscriptionOptions:
    """Step 1 のフォーム入力（音声ファイル以外）。"""

    db_choice: str = Form("none")  # "none" / "existing" / "new"
    db_existing_name: str = Form("")
    db_new_name: str = Form("")
    output_srt_name: str = Form(DEFAULT_TRANSCRIPTION_SRT_NAME)
    threshold: float = Form(DEFAULT_SPEAKER_THRESHOLD)
    num_speakers: str = Form("")
    embedding_model: str = Form(DEFAULT_EMBEDDING_MODEL)
    whisper_quality: str = Form("")  # "large-v3" / "medium" / "small" / "__custom__"
    whisper_custom_model: str = Form("")
    pyannote_model_id: str = Form(DEFAULT_DIARIZATION_MODEL)
    hf_token_override: str = Form("")
    denoise_mode: str = Form("off")

    @property
    def whisper_model(self) -> str:
        """Whisper のモデル ID を決める。

        品質ドロップダウンを優先し、``__custom__`` のときだけ自由入力を使う。
        どちらも空なら既定モデル。
        """
        if self.whisper_quality == "__custom__":
            return self.whisper_custom_model.strip() or DEFAULT_WHISPER_MODEL
        return self.whisper_quality or DEFAULT_WHISPER_MODEL


@router.post("/process/transcription", response_class=HTMLResponse)
async def process_transcription(
    request: Request,
    audio_file: UploadFile = File(...),
    registry_files: List[UploadFile] = File(default=[]),
    options: TranscriptionOptions = Depends(),
):
    """入力を検証してジョブを登録し、進捗パネルを即座に返す。

    重い処理はワーカースレッドへ渡す。同期で走らせるとイベントループを
    占有し、処理中にアプリ全体が応答しなくなるため。
    """
    try:
        _require_ffmpeg()
        hf_token = resolve_hf_token(options.hf_token_override)
        audio_path = _save_audio_upload(audio_file)

        registry_dir = _resolve_registry_dir(options)
        _store_registry_uploads(registry_files, registry_dir)

        run = _TranscriptionRun(
            job_id=jobs.new_job_id(),
            audio_path=audio_path,
            options=options,
            registry_dir=registry_dir,
            hf_token=hf_token,
        )
        start_worker(run)
        return _render_progress(request, run.job_id, jobs.load_job(run.job_id))

    except WebInputError as e:
        return render_error(request, str(e))
    except Exception as e:
        logger.exception("transcription failed")
        return render_error(request, f"エラーが発生しました: {e}")


@router.get("/process/transcription/{job_id}/status", response_class=HTMLResponse)
async def transcription_status(request: Request, job_id: str):
    """進捗を返す。完了・失敗時はポーリングを含まない断片を返して止める。"""
    job = jobs.load_job(job_id)
    if job is None:
        return render_error(request, f"ジョブが見つかりません: {job_id}")
    if job.get("status") == jobs.STATUS_ERROR:
        message = job.get("error") or "文字起こし処理に失敗しました。"
        return render_error(request, message)
    if job.get("status") == jobs.STATUS_DONE:
        return _render_success(request, job)
    return _render_progress(request, job_id, job)


def start_worker(run: _TranscriptionRun) -> None:
    """ジョブを登録し、文字起こしをワーカースレッドで走らせる。

    テストではこの関数を差し替えて同期実行にする。
    """
    jobs.save_job(run.job_id, _initial_job(run))
    threading.Thread(target=run_job, args=(run,), daemon=True).start()


def run_job(run: _TranscriptionRun) -> None:
    """1件の文字起こしを最後まで処理し、結果をジョブへ書く。

    ワーカースレッドの入口。ここから先で起きた例外は画面に届かないため、
    すべて捕まえてジョブの ``error`` に残す。
    """
    tracker = _make_stage_tracker(run.job_id)
    try:
        jobs.update_job(run.job_id, status=jobs.STATUS_RUNNING)
        with capture_root_logs() as log_buffer:
            result = _run_transcription(run, tracker)
        log_text = log_buffer.getvalue()

        if result is None:
            jobs.update_job(
                run.job_id,
                status=jobs.STATUS_ERROR,
                error="文字起こし処理に失敗しました。\n"
                + log_text[-_FAILURE_LOG_CHARS:],
            )
            return

        jobs.save_job(run.job_id, _build_job(run, result))
    except Exception as e:
        logger.exception("transcription failed")
        jobs.update_job(
            run.job_id,
            status=jobs.STATUS_ERROR,
            error=f"エラーが発生しました: {e}",
        )
    finally:
        write_log_csv(STAGE_DURATIONS_LOG_NAME, tracker.rows())


def _make_stage_tracker(job_id: str) -> StageTracker:
    """工程が進むたびにジョブへ書き込むトラッカーを作る。

    画面はジョブの ``stages`` を読むだけなので、通知の中身は保存するだけでよい。
    """
    return StageTracker(on_change=lambda stages: jobs.update_job(job_id, stages=stages))


def _require_ffmpeg() -> None:
    """ffmpeg が使えることを確認する。

    Raises:
        WebInputError: PATH に見つからない場合。
    """
    if not shutil.which("ffmpeg"):
        raise WebInputError(
            "ffmpeg が PATH に見つかりません。"
            "`brew install ffmpeg` でインストールしてください。"
        )


def _save_audio_upload(audio_file: UploadFile) -> Path:
    """アップロードされた音声/動画を作業ディレクトリへ保存する。

    Raises:
        WebInputError: ファイルが選ばれていない場合。
    """
    if not audio_file.filename:
        raise WebInputError("音声/動画ファイルが指定されていません。")
    safe_name = Path(audio_file.filename).name
    return storage.save_upload(audio_file, f"upload_audio_{safe_name}")


def _resolve_registry_dir(options: TranscriptionOptions) -> Optional[Path]:
    """声紋DB の選択／新規作成を解決する。``none`` なら ``None``。

    Raises:
        WebInputError: 選択が不正、または DB を用意できない場合。
    """
    if options.db_choice == "existing":
        if not options.db_existing_name:
            raise WebInputError("既存DBが選択されていません。")
        try:
            return vdb.database_dir(options.db_existing_name)
        except (ValueError, FileNotFoundError) as e:
            raise WebInputError(f"DBエラー: {e}") from e

    if options.db_choice == "new":
        safe_new = vdb.sanitize_name(options.db_new_name)
        if safe_new is None:
            raise WebInputError("新規DB名が無効です。")
        try:
            return vdb.create_database(safe_new)
        except ValueError as e:
            # 既存ならそれを使う
            try:
                return vdb.database_dir(safe_new)
            except Exception as lookup_error:
                raise WebInputError(f"DB作成エラー: {e}") from lookup_error

    return None


def _store_registry_uploads(
    registry_files: List[UploadFile], registry_dir: Optional[Path]
) -> None:
    """アップロードされた声紋ファイルを DB へ取り込む。

    Raises:
        WebInputError: 取り込む対象があるのに保存先DB が選ばれていない場合。
    """
    valid_uploads = [
        rf
        for rf in registry_files
        if rf
        and rf.filename
        and Path(rf.filename).suffix.lower() in SUPPORTED_REGISTRY_EXTENSIONS
    ]
    if not valid_uploads:
        return
    if registry_dir is None:
        raise WebInputError(
            "声紋ファイルがアップロードされていますが、保存先DBが選択されていません。"
            "「既存DBを使う」または「新規DBを作成」を選択してください。"
        )
    for rf in valid_uploads:
        rname = Path(rf.filename).name
        tmp_upload = storage.save_upload(rf, f"upload_registry_{rname}")
        try:
            vdb.add_speaker_file(registry_dir.name, tmp_upload, dest_filename=rname)
        finally:
            remove_quietly(tmp_upload)


def _resolve_output_paths(output_srt_name: str) -> Tuple[Path, Path]:
    """出力する ``(CSV, SRT)`` のパスを決める。

    名前はフォームから来るため、パス結合の前に検証する（規約7.1）。
    """
    srt_name = safe_output_name(output_srt_name, DEFAULT_TRANSCRIPTION_SRT_NAME)
    csv_name = f"{Path(srt_name).stem or 'transcription'}.csv"
    return storage.temp_path(csv_name), storage.temp_path(srt_name)


def _run_transcription(
    run: _TranscriptionRun, stage_tracker: StageTracker
) -> Optional[TranscriptionOutputs]:
    """文字起こしを実行して生成物を返す。失敗時は ``None``。"""
    csv_path, srt_path = _resolve_output_paths(run.options.output_srt_name)

    identifier = None
    if run.registry_dir is not None:
        identifier = load_verifier(
            run.registry_dir,
            hf_token=run.hf_token,
            model_name=run.options.embedding_model,
            threshold=run.options.threshold,
        )

    return transcribe_to_srt(
        run.audio_path,
        srt_path,
        csv_path,
        settings=_to_settings(run),
        identifier=identifier,
        unknown_clusters_dir=jobs.job_dir(run.job_id),
        stage_tracker=stage_tracker,
    )


def _to_settings(run: _TranscriptionRun) -> TranscriptionSettings:
    """フォーム入力を窓口に渡す設定へ変換する。"""
    options = run.options
    return TranscriptionSettings(
        model_id=options.whisper_model,
        diarization_model_id=options.pyannote_model_id,
        hf_token=run.hf_token,
        num_speakers=parse_opt_int(options.num_speakers),
        denoise_mode=options.denoise_mode,
    )


def _initial_job(run: _TranscriptionRun) -> Dict[str, Any]:
    """処理開始前のジョブ状態。進捗の問い合わせはこれを読む。

    ``clusters`` を空で入れておくのは、完了前に ``/unknowns/<job_id>`` を
    開かれてもテンプレートが壊れないようにするため。
    """
    return {
        "job_id": run.job_id,
        "status": jobs.STATUS_RUNNING,
        "db_name": run.registry_dir.name if run.registry_dir is not None else None,
        "threshold": run.options.threshold,
        "embedding_model": run.options.embedding_model,
        "clusters": [],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def _build_job(run: _TranscriptionRun, result: TranscriptionOutputs) -> Dict[str, Any]:
    """完了後のジョブ状態を組み立てる。ラベル付け画面もこれを読む。"""
    for cluster in result.unknown_clusters:
        cluster["resolved"] = False
        cluster["resolved_name"] = None
    return {
        **_initial_job(run),
        "status": jobs.STATUS_DONE,
        "csv_path": str(result.csv_path),
        "csv_filename": result.csv_path.name,
        "srt_path": str(result.srt_path),
        "srt_filename": result.srt_path.name,
        "clusters": result.unknown_clusters,
    }


def _render_progress(
    request: Request, job_id: str, job: Optional[Dict[str, Any]] = None
):
    """進捗パネルを返す。htmx がこの断片自身を定期的に取り直す。"""
    return templates.TemplateResponse(
        request,
        "partials/transcription_progress.html",
        {
            "job_id": job_id,
            "poll_interval": POLL_INTERVAL,
            "stages": _progress_stages(job),
        },
    )


def _progress_stages(job: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """画面に出す工程の一覧を作る。

    工程の数と並びは常に :data:`~src.diarization.processor.STAGE_NAMES` に
    従い、ジョブに記録があるものだけ状態を差し替える（まだ始まっていない
    工程も「待機」として見せるため）。
    """
    recorded = {
        stage["name"]: stage.get("status", STATUS_PENDING)
        for stage in ((job or {}).get("stages") or [])
    }
    return [
        {"name": name, "status": recorded.get(name, STATUS_PENDING)}
        for name in STAGE_NAMES
    ]


def _render_success(request: Request, job: Dict[str, Any]):
    """完了パネルを返す。ポーリング属性を含まないため、取得はここで止まる。"""
    srt_filename = job.get("srt_filename", "")
    return templates.TemplateResponse(
        request,
        "partials/success_transcription.html",
        {
            "filename": srt_filename,
            "download_url": f"/download/{srt_filename}",
            "job_id": job["job_id"],
            "unknown_count": len(job.get("clusters", [])),
        },
    )
