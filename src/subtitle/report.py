"""対応表 CSV の出力と、マッチング結果のサマリ表示。

対応表は「マッチした行」「使われなかった音声認識」「使われなかった台本」を
1つの時系列にまとめたもので、人が編集したうえで字幕生成
（:mod:`src.subtitle_gen`）に渡す中間成果物にあたる。

使われなかった音声認識は、どちらの入力でも対応表に音声認識の id 順で出す。
字幕にするかは入力の種類で決める（``keep_unmatched_stt``）。

- **台本CSV** … 字幕にする。台本に無い台詞はアドリブの可能性がある
- **手動書き起こし（全文）** … 字幕にしない（``subtitle_text`` を空欄にする）。
  全文がある以上、マッチしなかった分は幻聴・聞き間違い・BGMの歌詞のため。
  対応表に出すのは、どの音声が使われなかったかを人が確かめられるようにするため
"""

from __future__ import annotations

import csv
from typing import Any

from src.common.csv_io import CSV_ENCODING
from src.common.logging import get_logger
from src.common.timecode import seconds_to_time_str, time_str_to_seconds
from src.config import MIN_SUBTITLE_SEC, SUBTITLE_BORROW_RATIO

logger = get_logger(__name__)

#: 対応表 CSV の列。順序も含めて後段（字幕生成・Web UI）が依存する。
CSV_HEADER = [
    "type",
    "script_start_id",
    "script_end_id",
    "script_speaker",
    "script_dialogue",
    "stt_start_id",
    "stt_end_id",
    "stt_speaker",
    "stt_text",
    "start_time",
    "end_time",
    "speaker",
    "subtitle_text",
]

#: 時系列の並べ替えにだけ使う一時キー。CSV には書き出さない。
_SORT_KEY = "sort_key"

#: 台本のどの行にも対応しなかった音声認識を表す ``type`` 列の値。
UNMATCHED_STT_TYPE = "Unmatched_STT"


def is_unsubtitled_stt_row(row: dict[str, Any]) -> bool:
    """字幕にしない未使用の音声認識の行かを返す。

    手動書き起こし入力では、未使用の音声認識を ``subtitle_text`` を空欄にして
    対応表に出す。人が本文を書き足した行は字幕にするので、空欄かどうかで判定する。

    Args:
        row: 対応表の1行。

    Returns:
        ``type`` が未使用の音声認識で、``subtitle_text`` が空なら ``True``。
    """
    return row.get("type") == UNMATCHED_STT_TYPE and not row.get("subtitle_text")


def export_results_to_csv(
    scripts: list[dict],
    stt: list[dict],
    matched_pairs: list[dict],
    matched_script_indices: set[int],
    matched_stt_indices: set[int],
    filename: str,
    keep_unmatched_stt: bool = True,
) -> None:
    """マッチング結果を時系列に並べ、未使用データと合わせて CSV に出力する。

    書き起こし（台本）側の行も、未使用の音声認識の行も、どちらの指定でも
    1つも落とさない。

    Args:
        scripts: 台本データ。
        stt: 音声認識データ。
        matched_pairs: マッチしたペアのリスト。
        matched_script_indices: 使用済みの台本 id。
        matched_stt_indices: 使用済みの音声認識 id。
        filename: 出力先の CSV パス。
        keep_unmatched_stt: マッチしなかった音声認識を字幕に残すか。
            台本CSV が入力ならアドリブの可能性があるので ``True``、
            全文の手動書き起こしなら ``False``。``False`` でも対応表には出し、
            ``subtitle_text`` を空欄にする。
    """
    logger.info(f"最終結果をCSVファイル '{filename}' に生成しています...")

    timed_rows = [_build_matched_row(match, stt) for match in matched_pairs]
    timed_rows += [
        _build_unmatched_stt_row(s, is_subtitled=keep_unmatched_stt)
        for s in stt
        if s["id"] not in matched_stt_indices
    ]
    timed_rows.sort(key=lambda row: row[_SORT_KEY])

    unmatched_script_rows = [
        _build_unmatched_script_row(s)
        for s in scripts
        if s["id"] not in matched_script_indices
    ]
    unmatched_script_rows.sort(key=lambda row: row["script_start_id"])

    merged_rows = _merge_rows(timed_rows, unmatched_script_rows)
    logger.info("Unmatched_Script の時系列を補完しています...")
    # 字幕にしない行は時刻の補完に使わない。使うと、その行の時刻が空きの端に
    # なったり、その行から時間を借りたりして、できあがる字幕が変わってしまう
    subtitle_rows = [r for r in merged_rows if not is_unsubtitled_stt_row(r)]
    _fill_unmatched_script_times(subtitle_rows)
    _write_csv(filename, merged_rows)


def _build_matched_row(match: dict, stt: list[dict]) -> dict[str, Any]:
    """マッチしたペアを対応表の1行にする。"""
    script_ng, stt_ng = match["script_ng"], match["stt_ng"]
    first_stt = stt[stt_ng["original_ids"][0]]
    last_stt = stt[stt_ng["original_ids"][-1]]
    script_speaker = script_ng.get("speaker", "")
    stt_speaker = first_stt.get("stt_speaker", "")

    return {
        "type": "Matched",
        "script_start_id": script_ng["original_ids"][0],
        "script_end_id": script_ng["original_ids"][-1],
        "script_speaker": script_speaker,
        "script_dialogue": script_ng["text"],
        "stt_start_id": stt_ng["original_ids"][0],
        "stt_end_id": stt_ng["original_ids"][-1],
        "stt_text": stt_ng["text"],
        "stt_speaker": stt_speaker,
        "start_time": first_stt["start"],
        "end_time": last_stt["end"],
        # 台本に話者がない場合のみ音声認識の話者で補う
        "speaker": script_speaker if script_speaker else stt_speaker,
        "subtitle_text": script_ng["text"],
        _SORT_KEY: time_str_to_seconds(first_stt["start"]),
    }


def _build_unmatched_stt_row(s: dict, is_subtitled: bool) -> dict[str, Any]:
    """どの台詞にも対応しなかった音声認識を対応表の1行にする。

    字幕にする場合は、アドリブの可能性があるので字幕の本文に音声認識の文を
    そのまま入れる。字幕にしない場合は、字幕の本文と話者を空欄にする。

    Args:
        s: 音声認識の1件。
        is_subtitled: 字幕にするか。
    """
    stt_speaker = s.get("stt_speaker", "")
    return {
        "type": UNMATCHED_STT_TYPE,
        "script_start_id": "",
        "script_end_id": "",
        "script_speaker": "",
        "script_dialogue": "",
        "stt_start_id": s["id"],
        "stt_end_id": s["id"],
        "stt_text": s["text"],
        "stt_speaker": stt_speaker,
        "start_time": s["start"],
        "end_time": s["end"],
        # 台本がないため字幕は音声認識を使う → 話者も音声認識のものを使う
        "speaker": stt_speaker if is_subtitled else "",
        "subtitle_text": s["text"] if is_subtitled else "",
        _SORT_KEY: time_str_to_seconds(s["start"]),
    }


def _build_unmatched_script_row(s: dict) -> dict[str, Any]:
    """どの音声にも対応しなかった台詞を対応表の1行にする（時刻は後で補完）。"""
    script_speaker = s.get("speaker", "")
    script_dialogue = s.get("dialogue", "")
    return {
        "type": "Unmatched_Script",
        "script_start_id": s["id"],
        "script_end_id": s["id"],
        "script_speaker": script_speaker,
        "script_dialogue": script_dialogue,
        "stt_start_id": "",
        "stt_end_id": "",
        "stt_text": "",
        "stt_speaker": "",
        "start_time": "",
        "end_time": "",
        "speaker": script_speaker,
        "subtitle_text": script_dialogue,
    }


def _merge_rows(
    timed_rows: list[dict], unmatched_script_rows: list[dict]
) -> list[dict[str, Any]]:
    """時刻を持つ行の列に、未使用の台詞を台本の順序どおり差し込む。

    未使用の台詞は時刻を持たないため、次に現れるマッチ行の台本 id より小さい
    ものを、その直前に挿入していく。残りは末尾にまとめる。
    """
    merged: list[dict[str, Any]] = []
    unmatched_idx = 0

    for row in timed_rows:
        if row["type"] == "Matched":
            while (
                unmatched_idx < len(unmatched_script_rows)
                and unmatched_script_rows[unmatched_idx]["script_start_id"]
                < row["script_start_id"]
            ):
                merged.append(unmatched_script_rows[unmatched_idx])
                unmatched_idx += 1
        merged.append(row)

    merged.extend(unmatched_script_rows[unmatched_idx:])
    return merged


def _fill_unmatched_script_times(rows: list[dict]) -> None:
    """未使用の台詞に、前後の行の空き時間を等分した時刻を割り当てる。"""
    i = 0
    while i < len(rows):
        if rows[i]["type"] != "Unmatched_Script":
            i += 1
            continue
        block_end = _find_block_end(rows, i)
        prev_sec, next_sec = _surrounding_seconds(rows, i, block_end)
        prev_sec = _borrow_from_previous(rows, i, block_end, prev_sec, next_sec)
        _assign_block_times(rows, i, block_end, prev_sec, next_sec)
        i = block_end + 1


def _borrow_from_previous(
    rows: list[dict],
    block_start: int,
    block_end: int,
    prev_sec: float,
    next_sec: float,
) -> float:
    """空きが足りないとき、直前の字幕の終わりを早めて時間を借りる。

    前後のマッチ行が隙間なく並んでいると空きが 0 になり、長さ0の字幕が
    できてしまう。直前の行の台詞は既に話し終えているので、その表示の
    終わりを少し早めるのが一番害が小さい。

    借りるのは直前の行の長さの :data:`~src.config.SUBTITLE_BORROW_RATIO` まで。
    借りても足りない場合は、借りられるだけ借りる。

    Returns:
        ブロックの開始に使う秒数（借りた分だけ ``prev_sec`` より早い）。
    """
    block_size = block_end - block_start + 1
    shortage_sec = block_size * MIN_SUBTITLE_SEC - (next_sec - prev_sec)
    if shortage_sec <= 0:
        return prev_sec

    borrowed_sec = min(shortage_sec, _borrowable_seconds(rows, block_start, prev_sec))
    if borrowed_sec <= 0:
        logger.warning(
            f"未使用台詞 {block_size} 件に割り当てる時間がありません"
            f"（{seconds_to_time_str(prev_sec)} 付近）。長さの短い字幕になります。"
        )
        return prev_sec

    new_prev_sec = prev_sec - borrowed_sec
    rows[block_start - 1]["end_time"] = seconds_to_time_str(new_prev_sec)
    return new_prev_sec


def _borrowable_seconds(rows: list[dict], block_start: int, prev_sec: float) -> float:
    """直前の字幕から借りられる秒数を返す。借りられないときは 0。

    直前の行が無い、または時刻を持たない場合は借りられない。
    """
    if block_start == 0:
        return 0.0
    previous = rows[block_start - 1]
    if not previous.get("start_time") or not previous.get("end_time"):
        return 0.0
    previous_start_sec = time_str_to_seconds(previous["start_time"])
    return (prev_sec - previous_start_sec) * SUBTITLE_BORROW_RATIO


def _find_block_end(rows: list[dict], block_start: int) -> int:
    """未使用の台詞が連続する範囲の末尾インデックスを返す。"""
    block_end = block_start
    while (
        block_end + 1 < len(rows) and rows[block_end + 1]["type"] == "Unmatched_Script"
    ):
        block_end += 1
    return block_end


def _surrounding_seconds(
    rows: list[dict], block_start: int, block_end: int
) -> tuple[float, float]:
    """連続ブロックの直前の終了時刻と直後の開始時刻を秒で返す。

    直前が無ければ 0 秒、直後が無ければ直前と同じ（期間ゼロ）とみなす。
    """
    prev_sec = 0.0
    if block_start > 0:
        prev_row = rows[block_start - 1]
        if prev_row.get("end_time"):
            prev_sec = time_str_to_seconds(prev_row["end_time"])
        elif prev_row.get("start_time"):
            prev_sec = time_str_to_seconds(prev_row["start_time"])

    next_sec = prev_sec
    if block_end + 1 < len(rows) and rows[block_end + 1].get("start_time"):
        next_sec = time_str_to_seconds(rows[block_end + 1]["start_time"])
    return prev_sec, next_sec


def _assign_block_times(
    rows: list[dict],
    block_start: int,
    block_end: int,
    prev_sec: float,
    next_sec: float,
) -> None:
    """ブロック内の各行に、空き時間を等分した開始・終了時刻を書き込む。"""
    block_size = block_end - block_start + 1
    duration_sec = max(0.0, next_sec - prev_sec)

    if duration_sec <= 0:
        # 空きがない（直後がすぐ来る、または末尾）ので期間ゼロで埋める
        prev_str = seconds_to_time_str(prev_sec)
        next_str = seconds_to_time_str(next_sec)
        for j in range(block_start, block_end + 1):
            rows[j]["start_time"] = prev_str
            rows[j]["end_time"] = next_str
        return

    chunk_duration_sec = duration_sec / block_size
    current_sec = prev_sec
    for j in range(block_start, block_end + 1):
        rows[j]["start_time"] = seconds_to_time_str(current_sec)
        current_sec += chunk_duration_sec
        # 最後の要素はきっちり next_sec に合わせる（浮動小数点誤差の吸収）
        rows[j]["end_time"] = seconds_to_time_str(
            next_sec if j == block_end else current_sec
        )


def _write_csv(filename: str, rows: list[dict]) -> None:
    """対応表を CSV として書き出す。書き込みに失敗してもログのみで続行する。"""
    try:
        with open(filename, "w", newline="", encoding=CSV_ENCODING) as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=CSV_HEADER)
            writer.writeheader()
            for row in rows:
                row.pop(_SORT_KEY, None)
                writer.writerow(row)
        logger.info(f"CSVファイル '{filename}' の生成が完了しました。")
    except IOError as e:
        logger.error(f"エラー: CSVファイルの書き込みに失敗しました: {e}")


def display_summary(
    scripts: list[dict],
    stt: list[dict],
    matched_pairs: list[dict],
    matched_script_indices: set[int],
    matched_stt_indices: set[int],
) -> None:
    """マッチングの詳細と統計情報をログに出力する。

    Args:
        scripts: 台本データ。
        stt: 音声認識データ。
        matched_pairs: マッチしたペアのリスト。
        matched_script_indices: 使用済みの台本 id。
        matched_stt_indices: 使用済みの音声認識 id。
    """
    _log_match_details(matched_pairs, stt)
    _log_unmatched_scripts(scripts, matched_script_indices)
    _log_unmatched_stt(stt, matched_stt_indices)
    _log_statistics(
        scripts, stt, matched_pairs, matched_script_indices, matched_stt_indices
    )


def _format_id_range(original_ids: list[int]) -> str:
    """元 id のリストを ``No.3`` / ``No.3-5`` の形に整える。"""
    if len(original_ids) == 1:
        return f"No.{original_ids[0]}"
    return f"No.{original_ids[0]}-{original_ids[-1]}"


def _log_match_details(matched_pairs: list[dict], stt: list[dict]) -> None:
    """マッチした組を1件ずつログに出す。"""
    logger.info("--- マッチング詳細 ---")
    for i, match in enumerate(matched_pairs, 1):
        script_ng, stt_ng = match["script_ng"], match["stt_ng"]
        logger.info(
            f"◆ マッチ {i}: 台本 {_format_id_range(script_ng['original_ids'])} "
            f"({script_ng['n']}-gram) ⇔ 音声認識 "
            f"{_format_id_range(stt_ng['original_ids'])} ({stt_ng['n']}-gram)"
        )
        logger.info(
            f"  [時刻]     : {stt[stt_ng['original_ids'][0]]['start']} "
            f"--> {stt[stt_ng['original_ids'][-1]]['end']}"
        )
        logger.info(f"  [台本]     : {script_ng['text']}")
        logger.info(f"  [音声認識] : {stt_ng['text']}")
        logger.info(f"  [類似度]   : {match['similarity']:.4f}\n" + "-" * 80)


def _log_unmatched_scripts(
    scripts: list[dict], matched_script_indices: set[int]
) -> None:
    """使われなかった台詞をログに出す。"""
    logger.info("--- 未使用の台本 ---")
    unmatched = [s for s in scripts if s["id"] not in matched_script_indices]
    for s in unmatched:
        logger.info(f"◆ 台本 No.{s['id']}: {s['speaker']}「{s['dialogue']}」")
    if not unmatched:
        logger.info("全ての台本要素が使用されました。")


def _log_unmatched_stt(stt: list[dict], matched_stt_indices: set[int]) -> None:
    """使われなかった音声認識をログに出す。"""
    logger.info("--- 未使用の音声認識 ---")
    unmatched = [s for s in stt if s["id"] not in matched_stt_indices]
    for s in unmatched:
        logger.info(f"◆ 音声認識 No.{s['id']} ({s['start']}): {s['text']}")
    if not unmatched:
        logger.info("全ての音声認識要素が使用されました。")


def _log_statistics(
    scripts: list[dict],
    stt: list[dict],
    matched_pairs: list[dict],
    matched_script_indices: set[int],
    matched_stt_indices: set[int],
) -> None:
    """使用率の統計をログに出す。"""
    logger.info("--- 統計情報 ---")
    logger.info(f"マッチング数: {len(matched_pairs)}組")
    logger.info(
        f"使用された台本要素: {_使用率(len(matched_script_indices), len(scripts))}"
    )
    logger.info(
        f"使用された音声認識要素: {_使用率(len(matched_stt_indices), len(stt))}"
    )


def _使用率(使用数: int, 総数: int) -> str:
    """``使用数/総数 (百分率)`` の形に整える。

    Args:
        使用数: 使われた要素の数。
        総数: 全要素の数。0 でもよい。

    Returns:
        表示用の文字列。総数が 0 のときは ``0.0%`` とする（0 除算を避ける）。
    """
    百分率 = 使用数 / 総数 * 100 if 総数 else 0.0
    return f"{使用数}/{総数} ({百分率:.1f}%)"
