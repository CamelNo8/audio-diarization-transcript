"""窓口3: 台本と文字起こしを対応付けて対応表を作る。

入口は2つ。

- :func:`run_matching` … 台本CSV＋文字起こしSRT → 対応表CSV
- :func:`script_csv_from_text` … 手動書き起こし .txt → 台本CSV

Web UI からは別プロセス（``python -m src.matching``）として起動され、
標準出力が画面に転載される。そのため CLI ではログを標準出力へ流す。
"""

from __future__ import annotations

import csv
import io
import re
import sys
import time

# embedding が OpenMP の環境変数を設定するため、numpy / faiss / torch を
# 読み込む他のモジュール（alignment 等）より先に import する。
from src.subtitle.embedding import (
    encode_texts,
    find_similar_vectors,
    release_model_memory,
)
from src.common.logging import configure_logging, get_logger
from src.config import (
    MAX_SCRIPT_LINE_BREAKS,
    NGRAM_MAX_N,
    SIMILAR_VECTOR_TOP_K,
)
from src.subtitle.alignment import (
    apply_wlis,
    create_candidate_pairs,
    process_final_results,
)
from src.subtitle.loader import load_scripts_from_csv, load_stt_from_srt
from src.subtitle import matching_log
from src.subtitle.ngram import create_ngrams
from src.subtitle.report import display_summary, export_results_to_csv

logger = get_logger(__name__)

#: CLI の位置引数の数（台本CSV・音声認識SRT・出力CSV）。
_EXPECTED_ARG_COUNT = 3

#: マッチしなかった音声認識を字幕から落とすときに指定するフラグ（対応表には残る）。
DROP_UNMATCHED_STT_FLAG = "--drop-unmatched-stt"

_USAGE = (
    "使い方: python -m src.matching 台本CSVファイルパス "
    "音声認識SRTファイルパス 出力CSVファイル名（対応表） "
    f"[{DROP_UNMATCHED_STT_FLAG}]\n"
    f"  {DROP_UNMATCHED_STT_FLAG}: 入力が全文の手動書き起こしのとき指定する。"
    "マッチしなかった音声認識文を字幕にしない"
    "（対応表には subtitle_text を空欄にして残す）"
)

#: ``話者:本文`` 形式の行。話者名は行頭の記号を除いた 31 文字未満に限る。
_SPEAKER_LINE_RE = re.compile(r"^\s*([^\s:：（(][^:：]{0,30}?)\s*[:：]\s*(.+)$")

#: 丸括弧だけで囲まれた行（ト書き・場面説明）。
_SCENE_PAREN_RE = re.compile(r"^\s*[（(](.+)[)）]\s*$")

#: 書き起こし .txt を CSV として読むときの区切り文字。
#: 入力は1列だけの想定。表計算ソフトのタブ区切り書き出しでは本文中の
#: 半角カンマが引用されず列が割れるため、この文字で繋ぎ直す。
_SCRIPT_TEXT_DELIMITER = ","

#: 書き起こし .txt で、1つの字幕を折り返す位置を表す文字。
_SCRIPT_LINE_BREAK_MARK = "|"

#: 書き起こし .txt の行頭の番号（``11<タブ>本文``）。
_LINE_NUMBER_RE = re.compile(r"[0-9]+\t")

#: 警告メッセージに載せる台詞の先頭の文字数。
_WARNING_EXCERPT_CHARS = 40


def run_matching(
    script_csv_path: str,
    transcript_srt_path: str,
    mapping_csv_path: str,
    keep_unmatched_stt: bool = True,
) -> None:
    """台本と文字起こしを対応付け、対応表 CSV を書き出す。

    処理の流れは「読み込み → N-gram 生成 → 文埋め込み → 近傍探索 →
    候補ペア → WLIS で最適経路 → 対応表の書き出し」。

    Args:
        script_csv_path: 台本 CSV のパス。
        transcript_srt_path: 文字起こし SRT のパス。
        mapping_csv_path: 出力する対応表 CSV のパス。
        keep_unmatched_stt: マッチしなかった音声認識を字幕に残すか。
            台本CSV が入力ならアドリブの可能性があるので ``True``、
            全文の手動書き起こしなら ``False``。どちらでも対応表には出す。
    """
    t_start = time.time()
    logger.info(
        f"[run_matching] start: script={script_csv_path}, "
        f"stt={transcript_srt_path}, out={mapping_csv_path}"
    )

    scripts = load_scripts_from_csv(script_csv_path)
    stt = load_stt_from_srt(transcript_srt_path)
    if not scripts or not stt:
        logger.info("データ読み込みに失敗したため、処理を中断します。")
        return

    script_ngrams, stt_ngrams = _build_ngrams(scripts, stt)
    distances, indices = _search_similar(script_ngrams, stt_ngrams)
    matched_pairs, matched_script_ids, matched_stt_ids = _align(
        script_ngrams, stt_ngrams, distances, indices
    )
    export_results_to_csv(
        scripts,
        stt,
        matched_pairs,
        matched_script_ids,
        matched_stt_ids,
        filename=mapping_csv_path,
        keep_unmatched_stt=keep_unmatched_stt,
    )
    matching_log.write_log(matched_pairs)
    display_summary(scripts, stt, matched_pairs, matched_script_ids, matched_stt_ids)
    logger.info(f"[run_matching] DONE in {time.time() - t_start:.2f}s")


def _build_ngrams(
    scripts: list[dict], stt: list[dict]
) -> tuple[list[dict], list[dict]]:
    """台本・音声認識それぞれの N-gram を生成する。

    Returns:
        (台本の N-gram, 音声認識の N-gram) の組。
    """
    logger.info("\nn-gramチャンクを生成しています...")
    script_ngrams = create_ngrams(
        scripts, text_key="dialogue", max_n=NGRAM_MAX_N, speaker_key="speaker"
    )
    stt_ngrams = create_ngrams(
        stt,
        text_key="text",
        max_n=NGRAM_MAX_N,
        has_time=True,
        speaker_key="stt_speaker",
    )
    logger.info(
        f"台本n-gram: {len(script_ngrams)}個、"
        f"音声認識n-gram: {len(stt_ngrams)}個を生成しました。"
    )
    return script_ngrams, stt_ngrams


def _search_similar(script_ngrams: list[dict], stt_ngrams: list[dict]):
    """N-gram をベクトル化し、台本の各 N-gram に近い音声認識 N-gram を探す。

    Returns:
        (類似度, インデックス) の組。
    """
    script_embeddings, stt_embeddings = _encode_ngrams(script_ngrams, stt_ngrams)
    logger.info("[run_matching] calling find_similar_vectors...")
    distances, indices = find_similar_vectors(
        script_embeddings, stt_embeddings, k=SIMILAR_VECTOR_TOP_K
    )
    logger.info(
        f"[run_matching] find_similar_vectors returned: "
        f"distances={distances.shape}, indices={indices.shape}"
    )
    return distances, indices


def _encode_ngrams(script_ngrams: list[dict], stt_ngrams: list[dict]):
    """台本・音声認識の N-gram をベクトル化する。

    モデルへの参照を残さず、変換後すぐに MPS / GPU のメモリを解放する。

    Returns:
        (台本のベクトル, 音声認識のベクトル) の組。
    """
    _, script_embeddings = encode_texts([ng["normalized_text"] for ng in script_ngrams])
    _, stt_embeddings = encode_texts([ng["normalized_text"] for ng in stt_ngrams])
    release_model_memory()
    logger.info("[run_matching] embedding cleanup done")
    return script_embeddings, stt_embeddings


def _align(script_ngrams: list[dict], stt_ngrams: list[dict], distances, indices):
    """候補ペアの生成から最適経路の決定・整形までをまとめて行う。

    Returns:
        (マッチしたペア, 使用済み台本 id, 使用済み音声認識 id) の組。
    """
    candidate_pairs_df = create_candidate_pairs(
        script_ngrams, stt_ngrams, distances, indices
    )
    logger.info(f"[run_matching] candidate_pairs_df: {len(candidate_pairs_df)} rows")
    best_path_indices = apply_wlis(candidate_pairs_df)
    logger.info(f"[run_matching] apply_wlis returned {len(best_path_indices)} paths")
    return process_final_results(
        best_path_indices, candidate_pairs_df, script_ngrams, stt_ngrams
    )


def script_csv_from_text(txt_bytes: bytes) -> bytes:
    """手動書き起こしのテキストを台本 CSV（id,scene_id,type,speaker,contents）にする。

    1 台詞を 1 行に変換する:

    - ``# <内容>`` または ``（...）`` ``(...)`` → type=scene, speaker=空
    - ``<話者>:<本文>`` / ``<話者>：<本文>`` → type=dialogue, speaker=話者
    - それ以外 → type=dialogue, speaker=空, contents=台詞

    1 台詞の中の折り返し（セル内改行と半角の ``|``）は改行として残す。字幕 SRT は
    1 つの字幕の中の改行をそのまま扱えるため、入力どおりの行数で表示される。
    すべての台詞が「数字＋タブ」で始まるときは、行番号とみなして取り除く。

    id は 1 から連番、scene_id は空欄。

    Args:
        txt_bytes: UTF-8（BOM 付き可）のテキスト。

    Returns:
        BOM 付き UTF-8 の CSV バイト列。
    """
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["id", "scene_id", "type", "speaker", "contents"])
    entries = _script_entries(txt_bytes.decode("utf-8-sig"))
    for idx, entry in enumerate(entries, start=1):
        writer.writerow([idx, *_classify_script_entry(entry)])
    return buf.getvalue().encode("utf-8-sig")


def _script_entries(text: str) -> list[str]:
    """書き起こしテキストを 1 台詞ずつの文字列に切り分ける。

    物理行ごとではなく **CSV の引用規則** で読む。表計算ソフトの書き出しでは
    セル内改行のある字幕が ``"…"`` で囲まれて複数行になるため、行ごとに読むと
    1 つの字幕が複数の台詞に割れ、引用符が本文に残ってしまう。

    Args:
        text: 書き起こしテキストの全文。

    Returns:
        台詞の文字列のリスト（空の台詞は含まない）。
    """
    records = [_join_record(r) for r in csv.reader(io.StringIO(text, newline=""))]
    # 番号だけの行はタブが行末に来る。空白を落とすと番号と見分けられなくなるため、
    # 整形より先に番号を取り除く。
    records = _strip_line_numbers([r for r in records if r.strip()])
    entries = [entry for entry in map(_strip_each_line, records) if entry]
    for entry in entries:
        _warn_if_too_many_line_breaks(entry)
    return entries


def _join_record(record: list[str]) -> str:
    """CSV の 1 レコードを 1 つの台詞の文字列に戻す。

    割れた列を繋ぎ直し、改行と折り返しの記号（``|``）を ``\n`` に揃える。

    Args:
        record: :class:`csv.reader` が返した 1 レコード。

    Returns:
        台詞の文字列（前後の空白や空行は残っている）。
    """
    joined = _SCRIPT_TEXT_DELIMITER.join(record)
    joined = joined.replace("\r\n", "\n").replace("\r", "\n")
    return joined.replace(_SCRIPT_LINE_BREAK_MARK, "\n")


def _strip_line_numbers(records: list[str]) -> list[str]:
    """すべての台詞が番号で始まるときだけ、行頭の番号とタブを取り除く。

    一部だけが番号で始まる場合は、本文の数字かもしれないので何もしない。

    Args:
        records: 空の台詞を除いた台詞のリスト。

    Returns:
        番号を取り除いた台詞のリスト。
    """
    if not all(_LINE_NUMBER_RE.match(record) for record in records):
        return records
    return [_LINE_NUMBER_RE.sub("", record, count=1) for record in records]


def _strip_each_line(record: str) -> str:
    """各行の前後の空白と空行を落とす。中身が空白だけなら空文字を返す。"""
    lines = [line.strip() for line in record.split("\n")]
    return "\n".join(line for line in lines if line)


def _warn_if_too_many_line_breaks(entry: str) -> None:
    """1 台詞の改行が多すぎる場合に警告する（処理は続ける）。

    引用符の対応が崩れた入力では、閉じ引用符が見つからず以降が 1 つの台詞に
    吸い込まれる。気づけるようにするための安全弁。

    Args:
        entry: 整形後の台詞。
    """
    line_breaks = entry.count("\n")
    if line_breaks <= MAX_SCRIPT_LINE_BREAKS:
        return
    logger.warning(
        f"1つの台詞に改行が {line_breaks} 個あります"
        f"（上限 {MAX_SCRIPT_LINE_BREAKS}）。"
        "引用符の対応が崩れていないか確認してください: "
        f"{entry[:_WARNING_EXCERPT_CHARS]}..."
    )


def _classify_script_entry(entry: str) -> tuple[str, str, str, str]:
    """台詞 1 件を ``(scene_id, type, speaker, contents)`` に振り分ける。

    話者名・シーンの判定は **1 行目だけ** に当てる。複数行の文字列へそのまま
    正規表現を当てると、改行をまたいで誤判定してしまうため。

    Args:
        entry: 整形後の台詞（複数行の場合がある）。

    Returns:
        ``(scene_id, type, speaker, contents)``。
    """
    first_line, _, rest = entry.partition("\n")
    scene_id, entry_type, speaker, contents = _classify_script_line(first_line)
    if rest:
        contents = f"{contents}\n{rest}"
    return scene_id, entry_type, speaker, contents


def _classify_script_line(line: str) -> tuple[str, str, str, str]:
    """台本 1 行を ``(scene_id, type, speaker, contents)`` に振り分ける。"""
    if line.startswith("#"):
        return "", "scene", "", line.lstrip("#").strip()
    m_scene = _SCENE_PAREN_RE.match(line)
    if m_scene:
        return "", "scene", "", m_scene.group(1).strip()
    m_speaker = _SPEAKER_LINE_RE.match(line)
    if m_speaker:
        return "", "dialogue", m_speaker.group(1).strip(), m_speaker.group(2).strip()
    return "", "dialogue", "", line


def main(argv: list[str] | None = None) -> int:
    """CLI エントリポイント。

    Args:
        argv: コマンドライン引数（プログラム名を除く）。省略時は ``sys.argv`` を使う。

    Returns:
        終了コード。引数の数が合わない場合は 1。
    """
    configure_logging()
    args = sys.argv[1:] if argv is None else argv
    keep_unmatched_stt = DROP_UNMATCHED_STT_FLAG not in args
    paths = [a for a in args if a != DROP_UNMATCHED_STT_FLAG]
    if len(paths) != _EXPECTED_ARG_COUNT:
        logger.error("エラー: 引数の数が正しくありません。")
        logger.error(_USAGE)
        return 1
    run_matching(paths[0], paths[1], paths[2], keep_unmatched_stt=keep_unmatched_stt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
