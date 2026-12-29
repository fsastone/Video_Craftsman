"""End-to-end One-Click Full Pipeline background runner.

Orchestrates multi-folder original videos through the complete workflow:
  1. FFmpeg Proxy + 16kHz WAV (auto-skips existing outputs, registers original path in manifest)
  2. Whisper CUDA STT + optional SenseVoice Dual-Ear Assist + Ollama Proofreading (auto-skips existing SRT)
  3. Gemini Cloud Batch API submission (50% off, immune to 503 spikes, shut-down-PC safe)

Runs in a resilient server-side background thread with Windows sleep prevention and `.vbs` watchdog lock.
"""

from __future__ import annotations

import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import threading
from typing import Literal, Optional

from pydantic import BaseModel, Field

from core.config import (
    AUDIO_DIR,
    OUTPUTS_DIR,
    PROXIES_DIR,
    check_sensevoice_status,
    ensure_workspace_dirs,
    register_proxy_source,
    resolve_batch_subdirs,
)
from core.ffmpeg_tools import create_proxy, extract_whisper_audio
from core.gemini_analyzer import AnalysisMode, EditingCriteria
from core.gemini_batch_api import BatchSubmissionCancelled, submit_cloud_batch_job
from core.whisper_engine import (
    TranscriptResult,
    build_initial_prompt,
    export_transcript_outputs,
    proofread_with_ollama,
    sanitize_model_tag,
    transcribe_media,
)
from core.xml_exporter import AutoCutMode

PipelineStatus = Literal["running", "completed", "stopped", "failed"]
StageStatus = Literal["pending", "running", "done", "skipped", "error"]

PIPELINE_STATE_FILE = OUTPUTS_DIR / "_full_pipeline_job.json"

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001

_PIPE_LOCK = threading.Lock()
_PIPE_STATE: Optional["PipelineJobState"] = None
_PIPE_THREAD: Optional[threading.Thread] = None


class PipelineItemState(BaseModel):
    original_path: str
    folder_label: str
    video_name: str
    stage_proxy: StageStatus = "pending"
    stage_stt: StageStatus = "pending"
    stage_batch: StageStatus = "pending"
    proxy_path: str = ""
    srt_path: str = ""
    message: str = "等待中"


class PipelineJobState(BaseModel):
    pipeline_id: str
    status: PipelineStatus = "running"
    started_at: str
    finished_at: str = ""
    total: int = 0
    overall_progress: float = 0.0
    current_message: str = ""
    stop_requested: bool = False
    submitted_batch_job_name: str = ""
    items: list[PipelineItemState] = Field(default_factory=list)


def _set_prevent_sleep(prevent: bool) -> None:
    if os.name != "nt":
        return
    try:
        flags = (_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED) if prevent else _ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _persist_unlocked(state: PipelineJobState) -> None:
    try:
        ensure_workspace_dirs()
        tmp = PIPELINE_STATE_FILE.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(state.model_dump(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(PIPELINE_STATE_FILE)
    except Exception:
        pass


def _load_persisted() -> Optional[PipelineJobState]:
    if not PIPELINE_STATE_FILE.is_file():
        return None
    try:
        st = PipelineJobState.model_validate_json(PIPELINE_STATE_FILE.read_text(encoding="utf-8"))
        if st.status == "running":
            st.status = "stopped"
            st.current_message = "上次一鍵管線因程式重啟而中止（已完成階段皆已保留，重跑會自動跳過）。"
            st.finished_at = datetime.now().isoformat(timespec="seconds")
            _persist_unlocked(st)
        return st
    except Exception:
        return None


def is_pipeline_running() -> bool:
    with _PIPE_LOCK:
        return bool(
            _PIPE_THREAD is not None
            and _PIPE_THREAD.is_alive()
            and _PIPE_STATE is not None
            and _PIPE_STATE.status == "running"
        )


def get_pipeline_state() -> Optional[PipelineJobState]:
    with _PIPE_LOCK:
        if _PIPE_STATE is not None:
            return _PIPE_STATE.model_copy(deep=True)
    return _load_persisted()


def request_stop_pipeline() -> bool:
    with _PIPE_LOCK:
        if _PIPE_STATE is not None and _PIPE_STATE.status == "running":
            _PIPE_STATE.stop_requested = True
            _PIPE_STATE.current_message = "已收到停止請求：完成目前步驟後即安全停止..."
            _persist_unlocked(_PIPE_STATE)
            return True
    return False


def clear_pipeline_state() -> None:
    with _PIPE_LOCK:
        global _PIPE_STATE
        if (
            _PIPE_THREAD is not None
            and _PIPE_THREAD.is_alive()
            and _PIPE_STATE is not None
            and _PIPE_STATE.status == "running"
        ):
            return
        _PIPE_STATE = None
        try:
            PIPELINE_STATE_FILE.unlink(missing_ok=True)
        except Exception:
            pass


def find_existing_proxy_for_original(orig: Path, resolution: str = "480p") -> Optional[Path]:
    bdirs = resolve_batch_subdirs(orig, create=False, register=False)
    search_dirs = [bdirs.proxies]
    if bdirs.proxies != PROXIES_DIR:
        search_dirs.append(PROXIES_DIR)
    for d in search_dirs:
        if not d.is_dir():
            continue
        cand = d / f"{orig.stem}_proxy_{resolution}.mp4"
        if cand.is_file():
            return cand
        for alt in d.glob(f"{orig.stem}_proxy_*.mp4"):
            if alt.is_file():
                return alt
    return None


def find_existing_wav_for_original(orig: Path) -> Optional[Path]:
    bdirs = resolve_batch_subdirs(orig, create=False, register=False)
    search_dirs = [bdirs.audio]
    if bdirs.audio != AUDIO_DIR:
        search_dirs.append(AUDIO_DIR)
    for d in search_dirs:
        if not d.is_dir():
            continue
        cand = d / f"{orig.stem}_16k_mono.wav"
        if cand.is_file():
            return cand
    return None


def find_exact_srt_for_original(
    orig: Path,
    ollama_model: str = "",
    enable_proofread: bool = True,
) -> Optional[Path]:
    bdirs = resolve_batch_subdirs(orig, create=False, register=False)
    search_dirs = [bdirs.transcripts]
    if bdirs.transcripts != OUTPUTS_DIR:
        search_dirs.append(OUTPUTS_DIR)
    for d in search_dirs:
        if not d.is_dir():
            continue
        if enable_proofread and ollama_model:
            pr = d / f"{orig.stem}_{sanitize_model_tag(ollama_model)}.srt"
            if pr.is_file():
                return pr
        else:
            raw = d / f"{orig.stem}.srt"
            if raw.is_file():
                return raw
    return None


def find_existing_srt_for_original(orig: Path, ollama_model: str = "") -> Optional[Path]:
    bdirs = resolve_batch_subdirs(orig, create=False, register=False)
    search_dirs = [bdirs.transcripts]
    if bdirs.transcripts != OUTPUTS_DIR:
        search_dirs.append(OUTPUTS_DIR)
    for d in search_dirs:
        if not d.is_dir():
            continue
        if ollama_model:
            tag = sanitize_model_tag(ollama_model)
            pr = d / f"{orig.stem}_{tag}.srt"
            if pr.is_file():
                return pr
        for cand in sorted(d.glob(f"{orig.stem}_*.srt"), key=lambda p: p.stat().st_mtime, reverse=True):
            if cand.is_file():
                return cand
        raw = d / f"{orig.stem}.srt"
        if raw.is_file():
            return raw
    return None


def start_full_pipeline_job(
    original_videos: list[Path],
    *,
    proxy_resolution: Literal["480p", "720p"] = "480p",
    proxy_bitrate_mbps: float = 1.0,
    use_nvenc: bool = True,
    whisper_model: str = "large-v3-turbo",
    whisper_device: Literal["cuda", "cpu"] = "cuda",
    whisper_compute: str = "float16",
    glossary_terms: Optional[list[str]] = None,
    ollama_model: str = "",
    enable_proofread: bool = True,
    remove_stutter: bool = True,
    max_chars_per_line: int = 15,
    gemini_model: str = "gemini-3.8-flash",
    gemini_mode: AnalysisMode = "agentic",
    criteria: Optional[EditingCriteria] = None,
    auto_export_xml: bool = True,
    auto_cut_mode: AutoCutMode = "green_yellow",
    normalize_audio: bool = True,
) -> PipelineJobState:
    """Launch background full pipeline: Proxy+WAV -> Whisper+Proofread -> Gemini Cloud Batch submit."""
    global _PIPE_STATE, _PIPE_THREAD

    if not original_videos:
        raise ValueError("請至少加入 1 支原始影片。")

    with _PIPE_LOCK:
        if _PIPE_THREAD is not None and _PIPE_THREAD.is_alive():
            raise RuntimeError("目前已有「一鍵批次管線」正在背景執行中。")

        items = [
            PipelineItemState(
                original_path=str(p.resolve()),
                folder_label=p.parent.name,
                video_name=p.name,
            )
            for p in original_videos
        ]
        state = PipelineJobState(
            pipeline_id=f"pipe_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            status="running",
            started_at=datetime.now().isoformat(timespec="seconds"),
            total=len(items),
            current_message=f"一鍵批次管線已啟動（共 {len(items)} 支跨資料夾原片）...",
            items=items,
        )
        _PIPE_STATE = state
        _persist_unlocked(state)

        terms_list = list(glossary_terms or [])
        crit_obj = criteria or EditingCriteria()
        use_dual_ear = bool(check_sensevoice_status().get("ready"))

        def _worker() -> None:
            _set_prevent_sleep(True)
            total = len(state.items)
            ready_for_batch: list[tuple[int, Path, str, Optional[Path]]] = []
            try:
                # ── Phase 1 & 2: Per-video local FFmpeg + Whisper/Ollama ──
                for idx in range(total):
                    with _PIPE_LOCK:
                        if state.stop_requested:
                            state.status = "stopped"
                            state.finished_at = datetime.now().isoformat(timespec="seconds")
                            state.current_message = "已安全停止（已完成階段均已保留）。"
                            _persist_unlocked(state)
                            return
                        orig_p = Path(state.items[idx].original_path)
                        v_name = state.items[idx].video_name

                    # Stage 1: Proxy + WAV (auto-routed to workspace/batches/<folder>/proxies for external folders)
                    bdirs = resolve_batch_subdirs(orig_p, create=False, register=True)
                    proxy_p = find_existing_proxy_for_original(orig_p, proxy_resolution)
                    wav_p = bdirs.audio / f"{orig_p.stem}_16k_mono.wav"
                    if not wav_p.is_file() and bdirs.audio != AUDIO_DIR:
                        legacy_wav = AUDIO_DIR / f"{orig_p.stem}_16k_mono.wav"
                        if legacy_wav.is_file():
                            wav_p = legacy_wav
                    try:
                        if proxy_p and proxy_p.is_file() and wav_p.is_file():
                            register_proxy_source(proxy_p, orig_p)
                            with _PIPE_LOCK:
                                state.items[idx].stage_proxy = "skipped"
                                state.items[idx].proxy_path = str(proxy_p)
                                state.items[idx].message = "已有 Proxy＋WAV，自動跳過"
                                state.overall_progress = ((idx + 0.3) / total) * 0.72
                                _persist_unlocked(state)
                        else:
                            with _PIPE_LOCK:
                                state.items[idx].stage_proxy = "running"
                                state.items[idx].message = "轉檔 Proxy＋WAV 中..."
                                state.current_message = f"[{idx + 1}/{total}] 階段 1/3 FFmpeg 轉檔：{v_name}"
                                _persist_unlocked(state)
                            if not (proxy_p and proxy_p.is_file()):
                                target_proxy = bdirs.proxies / f"{orig_p.stem}_proxy_{proxy_resolution}.mp4"
                                proxy_p = create_proxy(
                                    orig_p,
                                    output_path=target_proxy,
                                    resolution=proxy_resolution,
                                    video_bitrate_mbps=proxy_bitrate_mbps,
                                    use_nvenc=use_nvenc,
                                )
                            else:
                                register_proxy_source(proxy_p, orig_p)
                            if not wav_p.is_file():
                                target_wav = bdirs.audio / f"{orig_p.stem}_16k_mono.wav"
                                wav_p = extract_whisper_audio(orig_p, output_path=target_wav)
                            with _PIPE_LOCK:
                                state.items[idx].stage_proxy = "done"
                                state.items[idx].proxy_path = str(proxy_p)
                                state.items[idx].message = "Proxy＋WAV 完成"
                                state.overall_progress = ((idx + 0.35) / total) * 0.72
                                _persist_unlocked(state)
                    except Exception as exc:
                        with _PIPE_LOCK:
                            state.items[idx].stage_proxy = "error"
                            state.items[idx].stage_stt = "skipped"
                            state.items[idx].stage_batch = "error"
                            state.items[idx].message = f"FFmpeg 失敗：{exc}"
                            _persist_unlocked(state)
                        continue

                    with _PIPE_LOCK:
                        if state.stop_requested:
                            state.status = "stopped"
                            state.finished_at = datetime.now().isoformat(timespec="seconds")
                            state.current_message = "已安全停止（已完成階段均已保留）。"
                            _persist_unlocked(state)
                            return

                    # Stage 2: Whisper + optional Ollama proofreading
                    existing_srt: Optional[Path] = None
                    tr_search_dirs = [bdirs.transcripts] + ([OUTPUTS_DIR] if bdirs.transcripts != OUTPUTS_DIR else [])
                    for td in tr_search_dirs:
                        if enable_proofread and ollama_model:
                            pr_cand = td / f"{orig_p.stem}_{sanitize_model_tag(ollama_model)}.srt"
                            if pr_cand.is_file():
                                existing_srt = pr_cand
                                break
                        else:
                            raw_cand = td / f"{orig_p.stem}.srt"
                            if raw_cand.is_file():
                                existing_srt = raw_cand
                                break

                    final_srt: Optional[Path] = existing_srt
                    try:
                        if existing_srt is not None:
                            with _PIPE_LOCK:
                                state.items[idx].stage_stt = "skipped"
                                state.items[idx].srt_path = str(existing_srt)
                                state.items[idx].message = "已有校對字幕，自動跳過"
                                state.overall_progress = ((idx + 0.95) / total) * 0.72
                                _persist_unlocked(state)
                        else:
                            with _PIPE_LOCK:
                                state.items[idx].stage_stt = "running"
                                state.items[idx].message = "Whisper 轉錄中..."
                                state.current_message = f"[{idx + 1}/{total}] 階段 2/3 語音轉錄與校對：{v_name}"
                                _persist_unlocked(state)

                            tr_res: Optional[TranscriptResult] = None
                            for td in tr_search_dirs:
                                tr_json = td / f"{orig_p.stem}_transcript.json"
                                if tr_json.is_file():
                                    try:
                                        tr_res = TranscriptResult.model_validate_json(
                                            tr_json.read_text(encoding="utf-8")
                                        )
                                        break
                                    except Exception:
                                        tr_res = None

                            if tr_res is None:
                                def _stt_cb(ratio: float, msg: str, _i: int = idx, _vn: str = v_name) -> None:
                                    with _PIPE_LOCK:
                                        state.items[_i].message = msg
                                        state.current_message = f"[{_i + 1}/{total}] 階段 2/3 {_vn} — {msg}"
                                        state.overall_progress = ((_i + 0.35 + ratio * 0.35) / total) * 0.72

                                tr_res = transcribe_media(
                                    input_path=wav_p,
                                    model_name=whisper_model,
                                    device=whisper_device,
                                    compute_type=whisper_compute,
                                    initial_prompt=build_initial_prompt(terms_list),
                                    progress_callback=_stt_cb,
                                )

                            if enable_proofread and ollama_model:
                                def _po_cb(ratio: float, msg: str, _i: int = idx, _vn: str = v_name) -> None:
                                    with _PIPE_LOCK:
                                        state.items[_i].message = msg
                                        state.current_message = f"[{_i + 1}/{total}] 階段 2/3 {_vn} — {msg}"
                                        state.overall_progress = ((_i + 0.70 + ratio * 0.25) / total) * 0.72

                                with _PIPE_LOCK:
                                    state.items[idx].message = f"Ollama ({ollama_model}) 校對中..."
                                    state.current_message = f"[{idx + 1}/{total}] 階段 2/3 本地校對 ({ollama_model})：{v_name}"
                                tr_res.proofread_model = ollama_model
                                tr_res.proofread_segments = proofread_with_ollama(
                                    tr_res.segments,
                                    model=ollama_model,
                                    glossary_terms=terms_list,
                                    max_chars_per_line=max_chars_per_line,
                                    remove_stutter=remove_stutter,
                                    audio_path=tr_res.audio_path,
                                    use_dual_ear=use_dual_ear,
                                    progress_callback=_po_cb,
                                )

                            exported = export_transcript_outputs(
                                tr_res,
                                output_dir=bdirs.transcripts,
                                max_chars_per_line=max_chars_per_line,
                            )
                            final_srt = (
                                (exported.get(f"model_srt::{ollama_model}") if ollama_model else None)
                                or exported.get("srt")
                            )
                            with _PIPE_LOCK:
                                state.items[idx].stage_stt = "done"
                                state.items[idx].srt_path = str(final_srt) if final_srt else ""
                                state.items[idx].message = "字幕完成，待送出 Batch"
                                state.overall_progress = ((idx + 1.0) / total) * 0.72
                                _persist_unlocked(state)
                    except Exception as exc:
                        with _PIPE_LOCK:
                            state.items[idx].stage_stt = "error"
                            state.items[idx].stage_batch = "skipped"
                            state.items[idx].message = f"轉錄/校對失敗（未送出 Batch）：{exc}"
                            _persist_unlocked(state)
                        continue

                    ready_for_batch.append((idx, proxy_p, str(orig_p), final_srt))

                # ── Phase 3: Strict gate — ALL local tasks must succeed before paid Cloud Batch ──
                with _PIPE_LOCK:
                    if state.stop_requested:
                        state.status = "stopped"
                        state.finished_at = datetime.now().isoformat(timespec="seconds")
                        state.current_message = "已於送出雲端 Batch 前安全停止（零雲端花費）。"
                        _persist_unlocked(state)
                        return

                failed_local_cnt = total - len(ready_for_batch)
                if failed_local_cnt > 0 or not ready_for_batch:
                    with _PIPE_LOCK:
                        for i_idx, _, _, _ in ready_for_batch:
                            state.items[i_idx].stage_batch = "skipped"
                            state.items[i_idx].message = "同批有項目本機失敗，已攔截未送出 Batch（零花費）"
                        state.status = "failed"
                        state.finished_at = datetime.now().isoformat(timespec="seconds")
                        state.current_message = (
                            f"🛑 本機前製有 {failed_local_cnt}/{total} 支失敗，已自動攔截雲端 Batch 送出（NT$0 花費）。"
                            "請修正失敗項目後重跑（已完成的 Proxy 與字幕會自動跳過）。"
                        )
                        _persist_unlocked(state)
                    return

                with _PIPE_LOCK:
                    for i_idx, _, _, _ in ready_for_batch:
                        state.items[i_idx].stage_batch = "running"
                        state.items[i_idx].message = "準備上傳並送出雲端 Batch..."
                    state.current_message = f"階段 3/3：上傳 {len(ready_for_batch)} 支代理影片並建立 Gemini 雲端 Batch..."
                    _persist_unlocked(state)

                def _batch_cb(ratio: float, msg: str) -> None:
                    with _PIPE_LOCK:
                        state.overall_progress = min(0.99, 0.72 + ratio * 0.27)
                        state.current_message = f"階段 3/3：{msg}"

                def _check_stop() -> bool:
                    with _PIPE_LOCK:
                        return bool(state.stop_requested)

                try:
                    batch_rec = submit_cloud_batch_job(
                        items=[(pp, op, sp) for _, pp, op, sp in ready_for_batch],
                        model=gemini_model,
                        mode=gemini_mode,
                        criteria=crit_obj,
                        auto_export_xml=auto_export_xml,
                        auto_cut_mode=auto_cut_mode,
                        normalize_audio=normalize_audio,
                        progress_callback=_batch_cb,
                        should_stop=_check_stop,
                    )
                except BatchSubmissionCancelled as cancel_exc:
                    with _PIPE_LOCK:
                        for i_idx, _, _, _ in ready_for_batch:
                            state.items[i_idx].stage_batch = "skipped"
                            state.items[i_idx].message = "已取消送出（零雲端計費）"
                        state.status = "stopped"
                        state.finished_at = datetime.now().isoformat(timespec="seconds")
                        state.current_message = str(cancel_exc)
                        _persist_unlocked(state)
                    return

                with _PIPE_LOCK:
                    for i_idx, _, _, _ in ready_for_batch:
                        state.items[i_idx].stage_batch = "done"
                        state.items[i_idx].message = "已送出雲端 Batch"
                    state.submitted_batch_job_name = batch_rec.job_name
                    state.status = "completed"
                    state.overall_progress = 1.0
                    state.finished_at = datetime.now().isoformat(timespec="seconds")
                    state.current_message = (
                        f"🎉 一鍵管線完成！已將 {len(ready_for_batch)} 支影片送出 Gemini 雲端 Batch，"
                        "現在可以關閉網頁或電腦，稍後於下方「雲端 Batch 接收視窗」領取全部 JSON 與 Premiere XML！"
                    )
                    _persist_unlocked(state)
            except Exception as fatal_exc:
                with _PIPE_LOCK:
                    state.status = "failed"
                    state.finished_at = datetime.now().isoformat(timespec="seconds")
                    state.current_message = f"一鍵管線異常中止：{fatal_exc}"
                    _persist_unlocked(state)
            finally:
                _set_prevent_sleep(False)

        t = threading.Thread(target=_worker, daemon=True, name=f"vc-full-pipeline-{state.pipeline_id}")
        _PIPE_THREAD = t
        t.start()
        return state.model_copy(deep=True)
