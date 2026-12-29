"""Gemini Developer Cloud Batch API (`client.batches.create`) for Video_Craftsman.

Why Cloud Batch API instead of Flex for large multi-video batches:
- Identical 50% cost discount as Flex.
- Asynchronous server-side scheduling (24-hour SLA): immune to transient 503 high-demand spikes.
- Pull-based authenticated retrieval: after submission, the user can close the browser or shut down
  the PC; later, calling `refresh_and_collect_cloud_batch_job()` authenticates with `GEMINI_API_KEY`
  to pull completed responses, save local JSONs, generate Premiere Pro XMLs, and delete remote files.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import threading
from typing import Callable, Optional

from google.genai import types
from pydantic import BaseModel, Field

from core.config import OUTPUTS_DIR, clean_user_path, ensure_workspace_dirs, resolve_batch_subdirs
from core.ffmpeg_tools import probe_media
from core.gemini_analyzer import (
    USD_TO_TWD,
    AnalysisMode,
    AnalysisOutput,
    AnalysisRun,
    EditingCriteria,
    GeminiAnalyzerError,
    _build_analysis_prompt,
    _extract_token_usage,
    _get_client,
    _normalize_segments,
    compute_run_cost_usd,
    estimate_cost_from_tokens,
    save_analysis_run,
    upload_video_to_gemini,
)
from core.whisper_engine import srt_to_compact_text
from core.xml_exporter import AutoCutMode, export_premiere_xml

ProgressCallback = Callable[[float, str], None]

CLOUD_BATCH_STORE_FILE = OUTPUTS_DIR / "_gemini_cloud_batches.json"
_STORE_LOCK = threading.Lock()

ACTIVE_BATCH_STATES: set[str] = {
    "JOB_STATE_UNSPECIFIED",
    "JOB_STATE_QUEUED",
    "JOB_STATE_PENDING",
    "JOB_STATE_RUNNING",
    "JOB_STATE_UPDATING",
    "JOB_STATE_PAUSED",
}
DONE_SUCCESS_STATES: set[str] = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
}
TERMINAL_FAIL_STATES: set[str] = {
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


class CloudBatchItem(BaseModel):
    """Per-video metadata tracked across async Cloud Batch submission and collection."""

    idx: int
    proxy_path: str
    original_path: str
    transcript_path: str = ""
    video_name: str
    duration_sec: float = 0.0
    uploaded_file_name: str = ""
    status: str = "queued"  # queued / done / error
    segments_count: int = 0
    tokens: int = 0
    cost_twd: float = 0.0
    json_name: str = ""
    xml_name: str = "—"
    error_msg: str = ""


class CloudBatchJobRecord(BaseModel):
    """Persisted record of one Gemini Cloud Batch job (`batches/...`)."""

    job_name: str
    display_name: str
    created_at: str
    updated_at: str
    model: str
    mode: AnalysisMode
    state: str = "JOB_STATE_PENDING"
    prompt_instruction: str = ""
    auto_export_xml: bool = True
    auto_cut_mode: AutoCutMode = "none"
    normalize_audio: bool = True
    results_downloaded: bool = False
    remote_files_cleaned: bool = False
    error_message: str = ""
    items: list[CloudBatchItem] = Field(default_factory=list)


class CloudBatchStore(BaseModel):
    jobs: list[CloudBatchJobRecord] = Field(default_factory=list)


def load_cloud_batch_store() -> CloudBatchStore:
    with _STORE_LOCK:
        if not CLOUD_BATCH_STORE_FILE.is_file():
            return CloudBatchStore()
        try:
            return CloudBatchStore.model_validate_json(
                CLOUD_BATCH_STORE_FILE.read_text(encoding="utf-8")
            )
        except Exception:
            return CloudBatchStore()


def save_cloud_batch_store(store: CloudBatchStore) -> Path:
    with _STORE_LOCK:
        ensure_workspace_dirs()
        tmp = CLOUD_BATCH_STORE_FILE.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(store.model_dump(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(CLOUD_BATCH_STORE_FILE)
        return CLOUD_BATCH_STORE_FILE


def upsert_cloud_batch_record(record: CloudBatchJobRecord) -> CloudBatchStore:
    store = load_cloud_batch_store()
    replaced = False
    for i, existing in enumerate(store.jobs):
        if existing.job_name == record.job_name:
            store.jobs[i] = record
            replaced = True
            break
    if not replaced:
        store.jobs.insert(0, record)
    save_cloud_batch_store(store)
    return store


def delete_cloud_batch_record(job_name: str) -> CloudBatchStore:
    store = load_cloud_batch_store()
    store.jobs = [j for j in store.jobs if j.job_name != job_name]
    save_cloud_batch_store(store)
    return store


def _read_transcript_compact(srt_path: Optional[Path]) -> str:
    if not srt_path or not srt_path.is_file():
        return ""
    raw = srt_path.read_text(encoding="utf-8", errors="replace")
    return srt_to_compact_text(raw) if (srt_path.suffix.lower() == ".srt" or "-->" in raw) else raw


def _state_str(state_obj: object) -> str:
    if state_obj is None:
        return "JOB_STATE_UNSPECIFIED"
    name = getattr(state_obj, "name", None)
    if isinstance(name, str) and name:
        return name
    raw = str(state_obj)
    return raw.split(".")[-1] if "." in raw else raw


def _build_video_part(file_ref: types.File, mode: AnalysisMode) -> tuple[types.Part, dict[str, object]]:
    file_data = types.FileData(
        file_uri=file_ref.uri,
        mime_type=file_ref.mime_type or "video/mp4",
    )
    extra_cfg: dict[str, object] = {}
    if mode == "agentic":
        return types.Part(file_data=file_data, media_processing=types.MediaProcessing.AGENTIC), extra_cfg
    if mode == "static_1fps":
        extra_cfg["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_LOW
        return (
            types.Part(
                file_data=file_data,
                media_processing=types.MediaProcessing.STATIC,
                video_metadata=types.VideoMetadata(fps=1.0),
            ),
            extra_cfg,
        )
    extra_cfg["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
    return (
        types.Part(
            file_data=file_data,
            media_processing=types.MediaProcessing.STATIC,
            video_metadata=types.VideoMetadata(fps=2.0),
        ),
        extra_cfg,
    )


class BatchSubmissionCancelled(GeminiAnalyzerError):
    """Raised when a user cancels Cloud Batch submission before `client.batches.create`."""


def submit_cloud_batch_job(
    items: list[tuple[Path, str, Optional[Path]]],
    model: str,
    mode: AnalysisMode,
    criteria: EditingCriteria,
    auto_export_xml: bool = True,
    auto_cut_mode: AutoCutMode = "none",
    normalize_audio: bool = True,
    display_name: str = "",
    api_key: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> CloudBatchJobRecord:
    """Upload all proxies via File API and submit ONE async Gemini Cloud Batch job (50% off)."""
    if not items:
        raise GeminiAnalyzerError("批次清單為空，無法送出雲端 Batch 任務。")

    ensure_workspace_dirs()
    client = _get_client(api_key=api_key)
    total = len(items)
    instruction_text = criteria.to_display_text()

    uploaded_refs: list[types.File] = []
    batch_items: list[CloudBatchItem] = []
    inlined_requests: list[types.InlinedRequest] = []
    fallback_requests: list[types.InlinedRequest] = []

    try:
        for idx, (proxy_p, orig_p, srt_p) in enumerate(items):
            if should_stop and should_stop():
                raise BatchSubmissionCancelled("使用者已於上傳階段取消送出（已自動清理遠端暫存檔，零雲端計費）。")
            p_path = clean_user_path(str(proxy_p)).resolve()
            o_path = clean_user_path(str(orig_p)).resolve()
            if not p_path.is_file():
                raise FileNotFoundError(f"找不到代理影片：{p_path}")

            dur_sec = probe_media(p_path).duration_sec
            tr_txt = _read_transcript_compact(srt_p)

            def _up_cb(ratio: float, msg: str, _i: int = idx, _nm: str = p_path.name) -> None:
                if progress_callback:
                    overall = ((_i + ratio) / total) * 0.85
                    progress_callback(overall, f"[上傳 {_i + 1}/{total}] {_nm} — {msg}")

            file_ref = upload_video_to_gemini(client, p_path, progress_callback=_up_cb)
            uploaded_refs.append(file_ref)

            prompt_text = _build_analysis_prompt(
                instruction=instruction_text,
                duration_sec=dur_sec,
                transcript_text=tr_txt,
                mode=mode,
                criteria=criteria,
            )

            video_part, extra_cfg = _build_video_part(file_ref, mode)
            cfg_dict: dict[str, object] = {
                "response_mime_type": "application/json",
                "response_schema": AnalysisOutput,
                "temperature": 0.2,
            }
            cfg_dict.update(extra_cfg)

            inlined_requests.append(
                types.InlinedRequest(
                    contents=[
                        types.Content(
                            role="user",
                            parts=[video_part, types.Part.from_text(text=prompt_text)],
                        )
                    ],
                    config=types.GenerateContentConfig(**cfg_dict),
                    metadata={"idx": str(idx)},
                )
            )

            fb_part = types.Part(
                file_data=types.FileData(
                    file_uri=file_ref.uri,
                    mime_type=file_ref.mime_type or "video/mp4",
                ),
                video_metadata=types.VideoMetadata(fps=1.0),
            )
            fallback_requests.append(
                types.InlinedRequest(
                    contents=[
                        types.Content(
                            role="user",
                            parts=[fb_part, types.Part.from_text(text=prompt_text)],
                        )
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=AnalysisOutput,
                        temperature=0.2,
                    ),
                    metadata={"idx": str(idx)},
                )
            )

            batch_items.append(
                CloudBatchItem(
                    idx=idx,
                    proxy_path=str(p_path),
                    original_path=str(o_path),
                    transcript_path=str(srt_p.resolve()) if (srt_p and srt_p.is_file()) else "",
                    video_name=p_path.name,
                    duration_sec=round(dur_sec, 3),
                    uploaded_file_name=str(file_ref.name or ""),
                    status="queued",
                )
            )

        if should_stop and should_stop():
            raise BatchSubmissionCancelled("使用者已於建立 Batch 前取消送出（已自動清理遠端暫存檔，零雲端計費）。")

        if progress_callback:
            progress_callback(0.90, f"全部 {total} 支上傳完成，正在建立 Gemini 雲端 Batch 任務...")

        now_iso = datetime.now().isoformat(timespec="seconds")
        d_name = display_name.strip() or f"vc_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        b_cfg = types.CreateBatchJobConfig(display_name=d_name)

        try:
            job = client.batches.create(model=model, src=inlined_requests, config=b_cfg)
        except Exception as first_exc:
            err_l = str(first_exc).lower()
            if any(k in err_l for k in ("media_processing", "agentic", "media_resolution")):
                job = client.batches.create(model=model, src=fallback_requests, config=b_cfg)
            else:
                raise

        record = CloudBatchJobRecord(
            job_name=str(job.name),
            display_name=d_name,
            created_at=now_iso,
            updated_at=now_iso,
            model=model,
            mode=mode,
            state=_state_str(getattr(job, "state", None)),
            prompt_instruction=instruction_text,
            auto_export_xml=auto_export_xml,
            auto_cut_mode=auto_cut_mode,
            normalize_audio=normalize_audio,
            items=batch_items,
        )
        upsert_cloud_batch_record(record)
        if progress_callback:
            progress_callback(1.0, "雲端 Batch 任務已送出，現可安全關閉網頁或電腦！")
        return record
    except Exception as exc:
        # Clean up uploaded files if batch creation failed before submission
        for ref in uploaded_refs:
            try:
                if getattr(ref, "name", None):
                    client.files.delete(name=ref.name)
            except Exception:
                pass
        if isinstance(exc, GeminiAnalyzerError):
            raise
        raise GeminiAnalyzerError(f"送出 Gemini 雲端 Batch 失敗：{exc}") from exc


def _cleanup_remote_files(client, record: CloudBatchJobRecord) -> None:
    if record.remote_files_cleaned:
        return
    for it in record.items:
        if it.uploaded_file_name:
            try:
                client.files.delete(name=it.uploaded_file_name)
            except Exception:
                pass
    record.remote_files_cleaned = True


def _parse_inlined_response_to_output(resp_obj) -> AnalysisOutput:
    parsed = getattr(resp_obj, "parsed", None)
    if isinstance(parsed, AnalysisOutput):
        return parsed
    raw_text = (getattr(resp_obj, "text", None) or "").strip()
    if not raw_text:
        # Fallback: extract concatenated text parts manually
        cands = getattr(resp_obj, "candidates", None) or []
        chunks: list[str] = []
        for cand in cands:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                t = getattr(part, "text", None)
                if isinstance(t, str) and t.strip():
                    chunks.append(t.strip())
        raw_text = "\n".join(chunks).strip()
    if not raw_text:
        raise GeminiAnalyzerError("Batch 回應中無文字 JSON 內容。")
    return AnalysisOutput.model_validate_json(raw_text)


def refresh_and_collect_cloud_batch_job(
    job_name: str,
    api_key: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> CloudBatchJobRecord:
    """Poll Gemini Cloud Batch status via API key; when succeeded, download JSONs, export XMLs & cleanup."""
    store = load_cloud_batch_store()
    record = next((j for j in store.jobs if j.job_name == job_name), None)
    if record is None:
        raise GeminiAnalyzerError(f"找不到本機紀錄之 Batch 任務：{job_name}")

    client = _get_client(api_key=api_key)
    try:
        job = client.batches.get(name=job_name)
    except Exception as exc:
        raise GeminiAnalyzerError(f"查詢雲端 Batch 狀態失敗：{exc}") from exc

    new_state = _state_str(getattr(job, "state", None))
    record.state = new_state
    record.updated_at = datetime.now().isoformat(timespec="seconds")

    job_err = getattr(job, "error", None)
    if job_err:
        record.error_message = str(getattr(job_err, "message", None) or job_err)

    if new_state in TERMINAL_FAIL_STATES:
        _cleanup_remote_files(client, record)
        upsert_cloud_batch_record(record)
        return record

    if new_state in DONE_SUCCESS_STATES and not record.results_downloaded:
        dest = getattr(job, "dest", None)
        responses = list(getattr(dest, "inlined_responses", None) or [])
        item_by_idx = {it.idx: it for it in record.items}
        total = max(1, len(record.items))

        for pos, inl_resp in enumerate(responses):
            meta = getattr(inl_resp, "metadata", None) or {}
            try:
                target_idx = int(meta.get("idx", pos))
            except (TypeError, ValueError):
                target_idx = pos
            item = item_by_idx.get(target_idx)
            if item is None:
                continue

            if progress_callback:
                progress_callback((pos + 0.5) / total, f"領取並匯出 [{pos + 1}/{total}] {item.video_name}...")

            resp_err = getattr(inl_resp, "error", None)
            if resp_err:
                item.status = "error"
                item.error_msg = str(getattr(resp_err, "message", None) or resp_err)
                continue

            resp_obj = getattr(inl_resp, "response", None)
            if resp_obj is None:
                item.status = "error"
                item.error_msg = "雲端未回傳有效結果。"
                continue

            try:
                out = _parse_inlined_response_to_output(resp_obj)
                segments = _normalize_segments(out.segments, item.duration_sec)
                usage = _extract_token_usage(resp_obj)
                out_tok = usage.get("candidates_token_count", 0) + usage.get("thoughts_token_count", 0)
                prompt_tok = usage.get("prompt_token_count", 0)
                total_tok = usage.get("total_token_count", 0)
                in_tok = max(prompt_tok, total_tok - out_tok) if total_tok > 0 else prompt_tok
                # Cloud Batch shares the exact 50% discount tier with Flex
                actual_usd = estimate_cost_from_tokens(record.model, in_tok, out_tok, "flex")

                run_id = (
                    datetime.now().strftime("%Y%m%d_%H%M%S")
                    + f"_{item.idx:02d}_{record.model.replace('.', '_')}_{record.mode}_batch"
                )
                run = AnalysisRun(
                    run_id=run_id,
                    created_at=datetime.now().isoformat(timespec="seconds"),
                    model=record.model,
                    mode=record.mode,
                    service_tier="flex",
                    original_video_path=item.original_path,
                    proxy_video_path=item.proxy_path,
                    video_duration_sec=item.duration_sec,
                    prompt_instruction=record.prompt_instruction,
                    used_transcript=bool(item.transcript_path),
                    summary=out.summary.strip(),
                    segments=segments,
                    elapsed_sec=0.0,
                    token_usage=usage,
                    estimated_cost_usd=actual_usd,
                )
                bdirs = resolve_batch_subdirs(item.original_path or item.proxy_path, create=False, register=True)
                bdirs.xml.mkdir(parents=True, exist_ok=True)
                saved_json = save_analysis_run(run, output_dir=bdirs.xml)
                xml_name = "—"
                if record.auto_export_xml:
                    orig_p = Path(item.original_path)
                    target_vid = orig_p if orig_p.is_file() else Path(item.proxy_path)
                    out_xml = bdirs.xml / f"{target_vid.stem}_{run.run_id}.xml"
                    export_premiere_xml(
                        original_video_path=target_vid,
                        segments=run.segments,
                        output_path=out_xml,
                        auto_cut_mode=record.auto_cut_mode,
                        model_name=run.model,
                        normalize_audio=record.normalize_audio,
                    )
                    xml_name = f"{bdirs.batch_key}/xml/{out_xml.name}" if bdirs.batch_key else out_xml.name

                item.status = "done"
                item.segments_count = len(segments)
                item.tokens = total_tok
                item.cost_twd = round(compute_run_cost_usd(run) * USD_TO_TWD, 2)
                item.json_name = saved_json.name
                item.xml_name = xml_name
                item.error_msg = ""
            except Exception as parse_exc:
                item.status = "error"
                item.error_msg = str(parse_exc)

        record.results_downloaded = True
        _cleanup_remote_files(client, record)
        if progress_callback:
            progress_callback(1.0, "雲端 Batch 結果領取與 XML 匯出完成！")

    upsert_cloud_batch_record(record)
    return record


def cancel_cloud_batch_job(job_name: str, api_key: Optional[str] = None) -> CloudBatchJobRecord:
    """Cancel an active cloud batch job and clean up its remote uploaded proxy files."""
    store = load_cloud_batch_store()
    record = next((j for j in store.jobs if j.job_name == job_name), None)
    if record is None:
        raise GeminiAnalyzerError(f"找不到本機紀錄之 Batch 任務：{job_name}")

    client = _get_client(api_key=api_key)
    try:
        client.batches.cancel(name=job_name)
    except Exception:
        pass
    record.state = "JOB_STATE_CANCELLED"
    record.updated_at = datetime.now().isoformat(timespec="seconds")
    _cleanup_remote_files(client, record)
    upsert_cloud_batch_record(record)
    return record
