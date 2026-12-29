"""Background batch runner for Module 3 (Gemini video editing analysis).

Decouples long-running Flex / multi-video Gemini batch jobs from Streamlit UI reruns:
- Supports concurrent parallel queueing (`max_concurrency` 1..5, default 3 for Flex) so N videos
  queue simultaneously on Gemini's Flex scheduler instead of waiting sequentially.
- Survives browser refreshes (F5), tab switches, and accidental tab closures.
- Cooperates with the `.vbs` auto-exit watchdog (`is_batch_running()`).
- Prevents Windows auto-sleep via `SetThreadExecutionState` while running.
- Uploads each video once (zero re-upload on 503/network retries) and saves JSON + XML atomically.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import threading
import time
from typing import Literal, Optional

from pydantic import BaseModel, Field

from core.config import OUTPUTS_DIR, ensure_workspace_dirs, resolve_batch_subdirs
from core.gemini_analyzer import (
    USD_TO_TWD,
    AnalysisMode,
    EditingCriteria,
    ServiceTierOption,
    ThinkingLevelOption,
    _get_client,
    analyze_video,
    compute_run_cost_usd,
    save_analysis_run,
    upload_video_to_gemini,
)
from core.whisper_engine import srt_to_compact_text
from core.xml_exporter import AutoCutMode, export_premiere_xml

JobStatus = Literal["running", "completed", "stopped", "failed"]
ItemStatus = Literal["pending", "running", "done", "error", "skipped"]

BATCH_JOB_STATE_FILE = OUTPUTS_DIR / "_batch_gemini_job.json"

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001

_RUNNER_LOCK = threading.Lock()
_CURRENT_STATE: Optional["BatchJobState"] = None
_ACTIVE_THREAD: Optional[threading.Thread] = None


class BatchJobItem(BaseModel):
    """Per-video status record inside a background Gemini batch job."""

    proxy_path: str
    original_path: str
    transcript_path: str = ""
    video_name: str
    status: ItemStatus = "pending"
    started_at: str = ""
    progress: float = 0.0
    message: str = "等待中"
    segments_count: int = 0
    tokens: int = 0
    cost_twd: float = 0.0
    json_name: str = ""
    xml_name: str = "—"
    retries: int = 0


class BatchJobState(BaseModel):
    """Thread-safe persisted state of the active or most recent background Gemini batch job."""

    job_id: str
    status: JobStatus = "running"
    started_at: str
    finished_at: str = ""
    model: str
    mode: AnalysisMode
    service_tier: ServiceTierOption = "standard"
    max_concurrency: int = 1
    auto_export_xml: bool = True
    auto_cut_mode: AutoCutMode = "none"
    normalize_audio: bool = True
    total: int = 0
    completed_count: int = 0
    current_index: int = 0
    current_item_started_at: str = ""
    current_message: str = ""
    overall_progress: float = 0.0
    stop_requested: bool = False
    items: list[BatchJobItem] = Field(default_factory=list)


def should_use_background_batch(
    service_tier: str,
    video_count: int,
    total_duration_sec: float,
) -> bool:
    """Decide whether a Tab 3 batch analysis must run on the resilient server background thread.

    Rule:
    - Flex mode: ALWAYS run in background regardless of count or duration.
    - Standard mode: run in background when count >= 3 OR total duration > 10 minutes (600s).
    """
    if service_tier == "flex":
        return True
    return video_count >= 3 or total_duration_sec > 600.0


def _set_windows_prevent_sleep(prevent: bool) -> None:
    """Prevent/restore Windows automatic system sleep while a background batch job is active."""
    if os.name != "nt":
        return
    try:
        flags = (_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED) if prevent else _ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _is_transient_error(exc: Exception) -> bool:
    """Return True if an exception looks like a retryable transient network/rate/server error."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    transient_markers = (
        "timeout",
        "timed out",
        "connection",
        "reset",
        "broken pipe",
        "remoteprotocol",
        "readerror",
        "connecterror",
        "eof",
        "429",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "resource_exhausted",
        "deadline",
        "temporarily",
        "network",
        "ssl",
    )
    return any(tok in msg for tok in transient_markers)


def _persist_state_unlocked(state: BatchJobState) -> None:
    try:
        ensure_workspace_dirs()
        tmp = BATCH_JOB_STATE_FILE.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(state.model_dump(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(BATCH_JOB_STATE_FILE)
    except Exception:
        pass


def _recompute_overall_unlocked(state: BatchJobState) -> None:
    total = max(1, len(state.items))
    acc = 0.0
    running_names: list[str] = []
    for it in state.items:
        if it.status in ("done", "error", "skipped"):
            acc += 1.0
        elif it.status == "running":
            acc += min(max(it.progress, 0.0), 0.99)
            running_names.append(it.video_name)
    state.overall_progress = min(max(acc / total, 0.0), 1.0)
    if state.status == "running" and not state.stop_requested and running_names:
        if len(running_names) == 1:
            active_it = next((x for x in state.items if x.status == "running"), None)
            msg = active_it.message if active_it else "執行中..."
            state.current_message = f"{running_names[0]} — {msg}"
        else:
            state.current_message = (
                f"並行處理中（{len(running_names)} 支同時排程）："
                + "、".join(running_names[:3])
                + ("..." if len(running_names) > 3 else "")
            )


def _load_persisted_state() -> Optional[BatchJobState]:
    if not BATCH_JOB_STATE_FILE.is_file():
        return None
    try:
        st_obj = BatchJobState.model_validate_json(BATCH_JOB_STATE_FILE.read_text(encoding="utf-8"))
        if st_obj.status == "running":
            st_obj.status = "stopped"
            st_obj.current_message = "上次背景任務因程式重啟而中止（已完成項目已自動存檔）。"
            st_obj.finished_at = datetime.now().isoformat(timespec="seconds")
            _persist_state_unlocked(st_obj)
        return st_obj
    except Exception:
        return None


def is_batch_running() -> bool:
    """Return True while a background Gemini batch coordinator thread is actively executing."""
    with _RUNNER_LOCK:
        return bool(
            _ACTIVE_THREAD is not None
            and _ACTIVE_THREAD.is_alive()
            and _CURRENT_STATE is not None
            and _CURRENT_STATE.status == "running"
        )


def get_batch_state() -> Optional[BatchJobState]:
    """Return a thread-safe snapshot of the current or most recent background batch job."""
    with _RUNNER_LOCK:
        if _CURRENT_STATE is not None:
            return _CURRENT_STATE.model_copy(deep=True)
    return _load_persisted_state()


def request_stop_batch() -> bool:
    """Gracefully request stop: let currently in-flight videos finish saving, skip unstarted ones."""
    with _RUNNER_LOCK:
        if _CURRENT_STATE is not None and _CURRENT_STATE.status == "running":
            _CURRENT_STATE.stop_requested = True
            _CURRENT_STATE.current_message = (
                "已收到停止請求：等待目前進行中的影片完成存檔後即停止，未開始的將自動略過（不浪費 Token）..."
            )
            _persist_state_unlocked(_CURRENT_STATE)
            return True
    return False


def clear_batch_state() -> None:
    """Clear a completed/stopped batch job summary from memory and disk."""
    with _RUNNER_LOCK:
        global _CURRENT_STATE
        if (
            _ACTIVE_THREAD is not None
            and _ACTIVE_THREAD.is_alive()
            and _CURRENT_STATE is not None
            and _CURRENT_STATE.status == "running"
        ):
            return
        _CURRENT_STATE = None
        try:
            BATCH_JOB_STATE_FILE.unlink(missing_ok=True)
        except Exception:
            pass


def _read_transcript_compact(srt_path: str) -> str:
    if not srt_path:
        return ""
    p = Path(srt_path)
    if not p.is_file():
        return ""
    raw = p.read_text(encoding="utf-8", errors="replace")
    return srt_to_compact_text(raw) if (p.suffix.lower() == ".srt" or "-->" in raw) else raw


def start_gemini_batch_job(
    items: list[tuple[Path, str, Optional[Path]]],
    model: str,
    mode: AnalysisMode,
    service_tier: ServiceTierOption,
    criteria: EditingCriteria,
    thinking_level: ThinkingLevelOption = "default",
    max_concurrency: int = 3,
    auto_export_xml: bool = True,
    auto_cut_mode: AutoCutMode = "none",
    normalize_audio: bool = True,
    max_retries: int = 2,
) -> BatchJobState:
    """Launch a resilient server-side background coordinator with configurable concurrency (1..5)."""
    global _CURRENT_STATE, _ACTIVE_THREAD

    effective_workers = max(1, min(int(max_concurrency), 5, max(1, len(items))))

    with _RUNNER_LOCK:
        if _ACTIVE_THREAD is not None and _ACTIVE_THREAD.is_alive():
            raise RuntimeError("目前已有批次分析任務正在背景執行中，請先等待完成或停止後再啟動新任務。")

        job_items = [
            BatchJobItem(
                proxy_path=str(pp),
                original_path=str(orig_p),
                transcript_path=str(tr_p) if (tr_p and tr_p.is_file()) else "",
                video_name=pp.name,
            )
            for pp, orig_p, tr_p in items
        ]
        state = BatchJobState(
            job_id=f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            status="running",
            started_at=datetime.now().isoformat(timespec="seconds"),
            model=model,
            mode=mode,
            service_tier=service_tier,
            max_concurrency=effective_workers,
            auto_export_xml=auto_export_xml,
            auto_cut_mode=auto_cut_mode,
            normalize_audio=normalize_audio,
            total=len(job_items),
            current_message=(
                f"背景任務已啟動（共 {len(job_items)} 支影片"
                + (f"，{effective_workers} 路並行排程" if effective_workers > 1 else "")
                + "）..."
            ),
            items=job_items,
        )
        _CURRENT_STATE = state
        _persist_state_unlocked(state)

        def _process_one(idx: int) -> None:
            with _RUNNER_LOCK:
                if state.stop_requested:
                    state.items[idx].status = "skipped"
                    state.items[idx].message = "使用者取消剩餘排程"
                    _recompute_overall_unlocked(state)
                    _persist_state_unlocked(state)
                    return
                item = state.items[idx]
                now_iso = datetime.now().isoformat(timespec="seconds")
                item.status = "running"
                item.started_at = now_iso
                item.progress = 0.02
                item.message = "上傳代理影片中..."
                state.current_index = idx
                state.current_item_started_at = now_iso
                _recompute_overall_unlocked(state)
                _persist_state_unlocked(state)

            tr_txt = _read_transcript_compact(item.transcript_path)
            last_exc: Optional[Exception] = None
            succeeded = False
            client = None
            uploaded_ref = None

            def _cb(ratio: float, msg: str) -> None:
                with _RUNNER_LOCK:
                    state.items[idx].progress = min(max(ratio, 0.0), 0.99)
                    state.items[idx].message = msg
                    _recompute_overall_unlocked(state)

            try:
                client = _get_client()
                uploaded_ref = upload_video_to_gemini(
                    client,
                    Path(item.proxy_path),
                    progress_callback=_cb,
                )

                for attempt in range(max_retries + 1):
                    try:
                        run = analyze_video(
                            proxy_video_path=item.proxy_path,
                            original_video_path=item.original_path,
                            model=model,
                            mode=mode,
                            service_tier=service_tier,
                            thinking_level=thinking_level,
                            criteria=criteria,
                            transcript_text=tr_txt,
                            uploaded_file=uploaded_ref,
                            delete_remote_file=False,
                            progress_callback=_cb,
                        )
                        bdirs = resolve_batch_subdirs(item.original_path or item.proxy_path, create=False, register=True)
                        bdirs.xml.mkdir(parents=True, exist_ok=True)
                        saved_json = save_analysis_run(run, output_dir=bdirs.xml)
                        xml_name = "—"
                        if auto_export_xml:
                            out_xml = bdirs.xml / f"{Path(item.original_path).stem}_{run.run_id}.xml"
                            export_premiere_xml(
                                original_video_path=item.original_path,
                                segments=run.segments,
                                output_path=out_xml,
                                auto_cut_mode=auto_cut_mode,
                                model_name=run.model,
                                normalize_audio=normalize_audio,
                            )
                            xml_name = f"{bdirs.batch_key}/xml/{out_xml.name}" if bdirs.batch_key else out_xml.name

                        cost_twd = round(compute_run_cost_usd(run) * USD_TO_TWD, 2)
                        with _RUNNER_LOCK:
                            it = state.items[idx]
                            it.status = "done"
                            it.progress = 1.0
                            it.message = "完成"
                            it.segments_count = len(run.segments)
                            it.tokens = int(run.token_usage.get("total_token_count", 0))
                            it.cost_twd = cost_twd
                            it.json_name = saved_json.name
                            it.xml_name = xml_name
                            state.completed_count += 1
                            _recompute_overall_unlocked(state)
                            _persist_state_unlocked(state)
                        succeeded = True
                        break
                    except Exception as exc:
                        last_exc = exc
                        if attempt < max_retries and _is_transient_error(exc):
                            with _RUNNER_LOCK:
                                if state.stop_requested:
                                    break
                                err_l = str(exc).lower()
                                is_overload = ("503" in err_l or "unavailable" in err_l or "429" in err_l)
                                wait_s = (15 * (3 ** attempt)) if is_overload else (5 * (3 ** attempt))
                                reason = "尖峰滿載 (503)" if is_overload else "網路暫時異常"
                                state.items[idx].retries = attempt + 1
                                state.items[idx].message = f"{reason}，{wait_s}s 後免重傳重試（第 {attempt + 1} 次）..."
                                _recompute_overall_unlocked(state)
                                _persist_state_unlocked(state)
                            time.sleep(wait_s)
                            continue
                        break
            except Exception as upload_exc:
                last_exc = upload_exc
            finally:
                if client is not None and uploaded_ref is not None:
                    try:
                        client.files.delete(name=uploaded_ref.name)
                    except Exception:
                        pass

            if not succeeded:
                with _RUNNER_LOCK:
                    it = state.items[idx]
                    it.status = "error"
                    it.progress = 1.0
                    it.message = str(last_exc or "未知錯誤")
                    _recompute_overall_unlocked(state)
                    _persist_state_unlocked(state)

        def _coordinator() -> None:
            _set_windows_prevent_sleep(True)
            total = len(state.items)
            try:
                with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="vc-gem-w") as pool:
                    futures = [pool.submit(_process_one, idx) for idx in range(total)]
                    for fut in as_completed(futures):
                        try:
                            fut.result()
                        except Exception:
                            pass

                with _RUNNER_LOCK:
                    ok_n = sum(1 for x in state.items if x.status == "done")
                    err_n = sum(1 for x in state.items if x.status == "error")
                    skip_n = sum(1 for x in state.items if x.status == "skipped")
                    tot_twd = sum(x.cost_twd for x in state.items if x.status == "done")
                    state.finished_at = datetime.now().isoformat(timespec="seconds")
                    state.overall_progress = 1.0
                    if state.stop_requested and skip_n > 0:
                        state.status = "stopped"
                        state.current_message = (
                            f"已安全停止：完成 {ok_n}/{total} 支（略過 {skip_n} 支）｜累計約 NT${tot_twd:.2f}"
                        )
                    else:
                        state.status = "completed"
                        state.current_message = (
                            f"批次背景分析完成：成功 {ok_n}/{total} 支"
                            + (f"（失敗 {err_n} 支）" if err_n else "")
                            + f"｜累計約 NT${tot_twd:.2f}"
                        )
                    _persist_state_unlocked(state)
            except Exception as fatal_exc:
                with _RUNNER_LOCK:
                    state.status = "failed"
                    state.finished_at = datetime.now().isoformat(timespec="seconds")
                    state.current_message = f"背景任務異常中止：{fatal_exc}"
                    _persist_state_unlocked(state)
            finally:
                _set_windows_prevent_sleep(False)

        t = threading.Thread(target=_coordinator, daemon=True, name=f"vc-gemini-batch-{state.job_id}")
        _ACTIVE_THREAD = t
        t.start()
        return state.model_copy(deep=True)
