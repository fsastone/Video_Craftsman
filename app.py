"""Video_Craftsman — Local Streamlit Web UI for video post-production workflows."""

from __future__ import annotations

from datetime import datetime
from difflib import SequenceMatcher
import html
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

import pandas as pd
import streamlit as st

from core.batch_runner import (
    clear_batch_state,
    get_batch_state,
    is_batch_running,
    request_stop_batch,
    should_use_background_batch,
    start_gemini_batch_job,
)
from core.config import (
    AUDIO_DIR,
    BATCHES_DIR,
    DEFAULT_PROXY_BITRATE_MBPS,
    DEFAULT_PROXY_RESOLUTION,
    GLOSSARY_FILE,
    OUTPUTS_DIR,
    PROXIES_DIR,
    SAMPLES_DIR,
    VIDEO_EXTENSIONS,
    WORKSPACE_DIR,
    check_ffmpeg_status,
    check_gemini_status,
    check_ollama_status,
    check_sensevoice_status,
    check_whisper_status,
    clean_user_path,
    ensure_workspace_dirs,
    list_video_files,
    list_video_files_recursive,
    load_env,
    load_glossary_store,
    load_local_glossary,
    lookup_original_for_proxy,
    register_folder_originals,
    resolve_batch_subdirs,
    save_glossary_store,
    save_local_glossary,
)
from core.gemini_batch_api import (
    ACTIVE_BATCH_STATES,
    DONE_SUCCESS_STATES,
    cancel_cloud_batch_job,
    delete_cloud_batch_record,
    load_cloud_batch_store,
    refresh_and_collect_cloud_batch_job,
    submit_cloud_batch_job,
)
from core.pipeline_runner import (
    clear_pipeline_state,
    find_exact_srt_for_original,
    find_existing_proxy_for_original,
    find_existing_srt_for_original,
    find_existing_wav_for_original,
    get_pipeline_state,
    is_pipeline_running,
    request_stop_pipeline,
    start_full_pipeline_job,
)
from core.ffmpeg_tools import (
    CODEC_RECOMMENDED_CRF,
    FFmpegError,
    MediaInfo,
    create_proxy,
    create_proxy_and_audio,
    custom_transcode,
    extract_whisper_audio,
    probe_media,
)
from core.gemini_analyzer import (
    DEFAULT_CRITERIA_TEMPLATES,
    DEFAULT_PROMPT_TEMPLATES,
    GEMINI_MODEL_OPTIONS,
    USD_TO_TWD,
    AnalysisRun,
    EditingCriteria,
    GeminiAnalyzerError,
    analyze_video,
    compute_run_cost_usd,
    estimate_analysis_cost,
    list_analysis_run_files,
    load_analysis_run,
    run_ab_analysis,
    save_analysis_run,
)
from core.style_distiller import (
    StyleProfile,
    StyleSampleRecord,
    delete_style_profile,
    delete_style_sample,
    extract_style_from_pair,
    load_style_store,
    merge_style_samples,
    upsert_style_profile,
)
from core.whisper_engine import (
    WHISPER_MODEL_OPTIONS,
    TranscriptResult,
    WhisperEngineError,
    align_subtitle_variants,
    build_initial_prompt,
    delete_proofread_variant,
    export_transcript_outputs,
    get_cuda_info,
    proofread_with_ollama,
    sanitize_model_tag,
    segments_to_srt,
    split_segments_by_max_chars,
    srt_to_compact_text,
    transcribe_media,
)
from core.xml_exporter import (
    AutoCutMode,
    EditSegment,
    analyze_audio_normalization,
    export_premiere_xml,
    short_model_tag,
)

ensure_workspace_dirs()

_AUTO_EXIT_LOCK = threading.Lock()
_AUTO_EXIT_STARTED = False


def _start_auto_exit_watchdog(grace_seconds: float = 6.0) -> None:
    """When launched via .vbs (VC_AUTO_EXIT=1), exit server automatically after all tabs close."""
    global _AUTO_EXIT_STARTED
    if os.getenv("VC_AUTO_EXIT") != "1":
        return
    with _AUTO_EXIT_LOCK:
        if _AUTO_EXIT_STARTED:
            return
        _AUTO_EXIT_STARTED = True

    def _watch() -> None:
        try:
            from streamlit.runtime import Runtime
        except Exception:
            return
        ever_connected = False
        zero_since: Optional[float] = None
        while True:
            time.sleep(1.0)
            try:
                rt = Runtime.instance()
                active = rt._session_mgr.num_active_sessions()
            except Exception:
                continue
            if active > 0 or is_batch_running() or is_pipeline_running():
                if active > 0:
                    ever_connected = True
                zero_since = None
            elif ever_connected:
                if zero_since is None:
                    zero_since = time.monotonic()
                elif time.monotonic() - zero_since >= grace_seconds:
                    os._exit(0)

    threading.Thread(target=_watch, daemon=True, name="vc-auto-exit").start()


_start_auto_exit_watchdog()

st.set_page_config(
    page_title="Video_Craftsman",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_ui_css() -> None:
    """Apply subtle global CSS for crisp vertical alignment and compact checkbox stacking."""
    st.markdown(
        """
        <style>
        /* Keep stacked checkboxes tight so 2 checkboxes match a 40px selectbox/button height */
        div[data-testid="stCheckbox"] {
            margin-top: 0px !important;
            margin-bottom: 2px !important;
            min-height: 20px !important;
        }
        div[data-testid="stCheckbox"] label {
            min-height: 20px !important;
            padding-top: 0px !important;
            padding-bottom: 0px !important;
        }
        /* Sidebar section header alignment with icon buttons */
        .vc-side-hdr {
            margin: 0;
            padding: 0;
            font-size: 1.15rem;
            font-weight: 600;
            line-height: 38px;
        }
        .vc-info-hdr {
            margin: 0 0 0.5rem 0;
            padding: 0;
            font-size: 1.35rem;
            font-weight: 600;
            line-height: 1.3;
        }
        .vc-help-dot {
            cursor: help;
            opacity: 0.72;
            font-size: 0.95rem;
            margin-left: 4px;
        }
        /* Vertical divider separating Standard Workflow tabs (1-3) from Batch & Tuning tabs (4-5) */
        div[data-testid="stTabs"] button[data-baseweb="tab"]:nth-of-type(4) {
            position: relative;
            margin-left: 18px;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"]:nth-of-type(4)::before {
            content: "";
            position: absolute;
            left: -10px;
            top: 22%;
            height: 56%;
            width: 1px;
            background: rgba(148, 163, 184, 0.45);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _save_uploaded_file(uploaded_file: object, target_dir: Path) -> Path:
    """Persist a drag-and-drop uploaded file locally without re-writing identical files on rerun."""
    ensure_workspace_dirs()
    target_dir.mkdir(parents=True, exist_ok=True)
    name = Path(str(getattr(uploaded_file, "name", "uploaded.bin"))).name
    size = int(getattr(uploaded_file, "size", 0) or 0)
    dst = (target_dir / name).resolve()
    if not (dst.is_file() and size > 0 and dst.stat().st_size == size):
        dst.write_bytes(uploaded_file.getbuffer())  # type: ignore[attr-defined]
    return dst


def _is_valid_subtitle_file(text: str) -> bool:
    """Validate that a subtitle/transcript file contains valid SRT cues or compact timestamps."""
    if not text.strip():
        return False
    if "-->" in text and bool(srt_to_compact_text(text).strip()):
        return True
    pattern = re.compile(r"^\[\d{2}:\d{2}(?::\d{2})?\.\d\s*-\s*\d{2}:\d{2}(?::\d{2})?\.\d\]\s*.+")
    return any(pattern.match(line.strip()) for line in text.splitlines() if line.strip())


def _load_transcript_for_gemini(path: Path) -> str:
    """Read an .srt (or legacy compact .txt) file and convert in-memory to compact timestamp lines."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".srt" or "-->" in raw:
        return srt_to_compact_text(raw)
    return raw


def _browse_folder_dialog(initial_dir: str = "") -> Optional[str]:
    """Open a native OS folder picker dialog in an isolated subprocess so it stays topmost."""
    init_path = clean_user_path(initial_dir) if initial_dir.strip() else WORKSPACE_DIR
    if not init_path.is_dir():
        init_path = WORKSPACE_DIR

    script = (
        "import sys, tkinter as tk; from tkinter import filedialog as fd; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        "d = fd.askdirectory(initialdir=sys.argv[1], title='選擇資料夾'); "
        "r.destroy(); print(d or '', end='')"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, str(init_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1"},
            creationflags=creationflags,
            timeout=180,
            check=False,
        )
        chosen = (proc.stdout or "").strip()
        return chosen if chosen else None
    except Exception:
        return None


def _browse_files_dialog(initial_dir: str = "") -> list[str]:
    """Open a native OS multi-file picker dialog for selecting scattered video files."""
    init_path = clean_user_path(initial_dir) if initial_dir.strip() else WORKSPACE_DIR
    if not init_path.is_dir():
        init_path = WORKSPACE_DIR

    script = (
        "import json, sys, tkinter as tk; from tkinter import filedialog as fd; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        "fs = fd.askopenfilenames(initialdir=sys.argv[1], title='選取影片檔案（可多選）', "
        "filetypes=[('影片檔案', '*.mp4 *.mov *.mkv *.avi *.m4v *.mts *.m2ts *.webm'), ('所有檔案', '*.*')]); "
        "r.destroy(); print(json.dumps(list(fs), ensure_ascii=False), end='')"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        import json

        proc = subprocess.run(
            [sys.executable, "-c", script, str(init_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1"},
            creationflags=creationflags,
            timeout=180,
            check=False,
        )
        raw = (proc.stdout or "").strip()
        if not raw:
            return []
        parsed = json.loads(raw)
        return [str(x) for x in parsed if str(x).strip()] if isinstance(parsed, list) else []
    except Exception:
        return []


def _render_folder_picker_row(
    label: str,
    input_key: str,
    default_value: str = "",
    placeholder: str = "",
    show_rescan: bool = True,
) -> str:
    """Render a folder path input paired with a native OS '📂 瀏覽' button (+ optional Rescan)."""
    pending_key = f"_pending_dir_{input_key}"
    if pending_key in st.session_state:
        st.session_state[input_key] = st.session_state.pop(pending_key)
    elif input_key not in st.session_state:
        st.session_state[input_key] = default_value

    if show_rescan:
        c_in, c_br, c_rs = st.columns([4.2, 1.0, 0.9], vertical_alignment="bottom")
    else:
        c_in, c_br = st.columns([4.8, 1.0], vertical_alignment="bottom")
        c_rs = None

    with c_in:
        folder_val = st.text_input(
            label,
            placeholder=placeholder,
            key=input_key,
        )
    with c_br:
        if st.button("📂 瀏覽", key=f"{input_key}_browse_btn", use_container_width=True):
            picked = _browse_folder_dialog(folder_val or default_value)
            if picked:
                st.session_state[pending_key] = picked
                st.rerun()
    if c_rs is not None:
        with c_rs:
            st.button("🔄 掃描", key=f"{input_key}_rescan_btn", use_container_width=True)
    return folder_val


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024 * 1024:
        kb = num_bytes / 1024
        return f"{kb:.1f} KB" if kb >= 1 else f"{max(num_bytes, 0)} B"
    mb = num_bytes / (1024 * 1024)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.2f} MB"


def _open_local_file(path: Path) -> None:
    """Open a local file directly in the OS default application (no duplicate download)."""
    target = path.resolve()
    if not target.exists():
        st.toast(f"找不到檔案：{target.name}", icon="⚠️")
        return
    try:
        if os.name == "nt":
            os.startfile(str(target))
        else:
            subprocess.Popen(["xdg-open", str(target)])
    except Exception as exc:
        st.toast(f"無法開啟檔案：{exc}", icon="❌")


def _reveal_in_explorer(path: Path) -> None:
    """Open File Explorer highlighting the exact output file."""
    target = path.resolve()
    if not target.exists():
        st.toast(f"找不到路徑：{target.name}", icon="⚠️")
        return
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target.parent)])
    except Exception as exc:
        st.toast(f"無法開啟資料夾：{exc}", icon="❌")


def _canonical_stem(path: Path) -> str:
    """Normalize proxy/audio filename stem back to original video stem."""
    stem = path.stem
    stem = re.sub(r"_proxy(?:_\d+p)?$", "", stem, flags=re.IGNORECASE)
    if stem.endswith("_16k_mono"):
        stem = stem[: -len("_16k_mono")]
    return stem


def _list_batch_folder_keys() -> list[str]:
    """Return sorted list of batch project subfolder names under workspace/batches/."""
    if not BATCHES_DIR.is_dir():
        return []
    return sorted(
        (d.name for d in BATCHES_DIR.iterdir() if d.is_dir() and not d.name.startswith("_")),
        key=str.lower,
    )


def _count_batch_processed_videos() -> int:
    """Count unique original videos that have any processed artifact under workspace/batches/."""
    if not BATCHES_DIR.is_dir():
        return 0
    total = 0
    for bdir in BATCHES_DIR.iterdir():
        if not bdir.is_dir() or bdir.name.startswith("_"):
            continue
        stems: set[str] = set()

        pdir = bdir / "proxies"
        if pdir.is_dir():
            for f in pdir.iterdir():
                if f.is_file() and (f.suffix.lower() in VIDEO_EXTENSIONS or f.suffix.lower() == ".wav"):
                    stems.add(_canonical_stem(f).lower())

        tdir = bdir / "transcripts"
        srt_stems: list[str] = []
        if tdir.is_dir():
            for f in tdir.iterdir():
                if not f.is_file():
                    continue
                if f.name.endswith("_transcript.json"):
                    stems.add(f.stem[: -len("_transcript")].lower())
                elif f.suffix.lower() == ".srt":
                    srt_stems.append(f.stem.lower())

        xdir = bdir / "xml"
        if xdir.is_dir():
            for f in xdir.iterdir():
                if not f.is_file():
                    continue
                if "_analysis_" in f.name and f.suffix.lower() == ".json":
                    stems.add(f.name.split("_analysis_", 1)[0].lower())
                elif f.suffix.lower() == ".xml":
                    cleaned = re.sub(r"_\d{8}_\d{6}_.*$", "", f.stem)
                    cleaned = re.sub(r"_premiere$", "", cleaned, flags=re.IGNORECASE)
                    stems.add(cleaned.lower())

        # Any standalone .srt whose base stem isn't already represented
        for ss in sorted(srt_stems, key=len):
            if ss in stems or any(ss.startswith(f"{k}_") for k in stems):
                continue
            base = re.sub(r"_proofread$", "", ss)
            stems.add(base)

        total += len(stems)
    return total


def _batch_tag_for_path(p: Path) -> str:
    """Return batch folder key (e.g. 'Session_01') if p resides inside workspace/batches/<key>/... else ''."""
    try:
        rel = p.resolve().relative_to(BATCHES_DIR.resolve())
        if rel.parts and not rel.parts[0].startswith("_"):
            return rel.parts[0]
    except ValueError:
        pass
    return ""


def _format_media_with_batch(p: Path, include_size: bool = True) -> str:
    tag = _batch_tag_for_path(p)
    prefix = f"[{tag}] " if tag else ""
    if include_size and p.is_file():
        return f"{prefix}{p.name} ({_format_size(p.stat().st_size)})"
    return f"{prefix}{p.name}"


def _list_all_proxies() -> list[Path]:
    """List proxy videos across workspace/proxies/ and workspace/batches/*/proxies/, newest first."""
    found: list[Path] = list(list_video_files(PROXIES_DIR))
    if BATCHES_DIR.is_dir():
        for bdir in BATCHES_DIR.iterdir():
            pdir = bdir / "proxies"
            if bdir.is_dir() and not bdir.name.startswith("_") and pdir.is_dir():
                found.extend(list_video_files(pdir))
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def _list_all_wavs() -> list[Path]:
    """List Whisper WAV files across workspace/audio/ and workspace/batches/*/proxies/, newest first."""
    found: list[Path] = list(AUDIO_DIR.glob("*.wav")) if AUDIO_DIR.is_dir() else []
    if BATCHES_DIR.is_dir():
        for bdir in BATCHES_DIR.iterdir():
            pdir = bdir / "proxies"
            if bdir.is_dir() and not bdir.name.startswith("_") and pdir.is_dir():
                found.extend(pdir.glob("*.wav"))
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def _list_all_srts() -> list[Path]:
    """List subtitle .srt files across workspace/outputs/ and workspace/batches/*/transcripts/, newest first."""
    found: list[Path] = list(OUTPUTS_DIR.glob("*.srt")) if OUTPUTS_DIR.is_dir() else []
    if BATCHES_DIR.is_dir():
        for bdir in BATCHES_DIR.iterdir():
            tdir = bdir / "transcripts"
            if bdir.is_dir() and not bdir.name.startswith("_") and tdir.is_dir():
                found.extend(tdir.glob("*.srt"))
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def _find_existing_ffmpeg_outputs(src_path: Path, orig_size_bytes: int) -> list[tuple[str, Path, str]]:
    """Detect existing proxy MP4 and Whisper WAV on disk across batch subfolder and default workspace."""
    stem = _canonical_stem(src_path)
    bdirs = resolve_batch_subdirs(src_path, create=False, register=False)
    proxy_dirs = [bdirs.proxies] + ([PROXIES_DIR] if bdirs.proxies != PROXIES_DIR else [])
    audio_dirs = [bdirs.audio] + ([AUDIO_DIR] if bdirs.audio != AUDIO_DIR else [])

    found: list[tuple[str, Path, str]] = []
    seen_p: set[str] = set()
    for pd_dir in proxy_dirs:
        if not pd_dir.is_dir():
            continue
        for p in sorted(pd_dir.glob(f"{stem}_proxy_*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
            rp = str(p.resolve())
            if rp in seen_p:
                continue
            seen_p.add(rp)
            sz = p.stat().st_size
            saved = (1 - sz / orig_size_bytes) * 100 if orig_size_bytes > 0 else 0.0
            found.append(("既有 Proxy", p, f"{_format_size(sz)}（省 {saved:.1f}%）"))

    for ad_dir in audio_dirs:
        wav = ad_dir / f"{stem}_16k_mono.wav"
        if wav.is_file():
            found.append(("既有 WAV", wav, _format_size(wav.stat().st_size)))
            break
    return found


def _load_persisted_transcript(
    selected_input: Optional[Path],
) -> tuple[Optional[TranscriptResult], dict[str, Path], Optional[Path]]:
    """Auto-load existing transcript JSON from batch transcripts/ or workspace/outputs/."""
    target_json: Optional[Path] = None
    if selected_input is not None:
        c_stem = _canonical_stem(selected_input)
        bdirs = resolve_batch_subdirs(selected_input, create=False, register=False)
        search_dirs = [bdirs.transcripts]
        if bdirs.transcripts != OUTPUTS_DIR:
            search_dirs.append(OUTPUTS_DIR)
        for d in search_dirs:
            cand = d / f"{c_stem}_transcript.json"
            if cand.is_file():
                target_json = cand
                break
        if target_json is None and BATCHES_DIR.is_dir():
            for cand in sorted(BATCHES_DIR.glob(f"*/transcripts/{c_stem}_transcript.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                if cand.is_file():
                    target_json = cand
                    break

    if target_json is None:
        all_tr: list[Path] = list(OUTPUTS_DIR.glob("*_transcript.json")) if OUTPUTS_DIR.is_dir() else []
        if BATCHES_DIR.is_dir():
            all_tr.extend(BATCHES_DIR.glob("*/transcripts/*_transcript.json"))
        all_tr.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        if all_tr:
            target_json = all_tr[0]
    if target_json is None:
        return None, {}, None

    try:
        res = TranscriptResult.model_validate_json(target_json.read_text(encoding="utf-8"))
    except Exception:
        return None, {}, None

    # Migrate legacy single proofread_model into proofread_variants cleanly
    if res.proofread_model and res.proofread_segments and res.proofread_model not in res.proofread_variants:
        res.proofread_variants[res.proofread_model] = res.proofread_segments

    tr_dir = target_json.parent
    stem = target_json.stem[: -len("_transcript")]
    files: dict[str, Path] = {"json": target_json}
    raw_srt = tr_dir / f"{stem}.srt"
    if raw_srt.is_file():
        files["srt"] = raw_srt

    # Map each saved local-model proofread SRT (<stem>_<model_tag>.srt) + legacy fallback
    for model_key in res.proofread_variants:
        tag = sanitize_model_tag(model_key)
        p_new = tr_dir / f"{stem}_{tag}.srt"
        p_legacy = tr_dir / f"{stem}_proofread.srt"
        if p_new.is_file():
            files[f"model_srt::{model_key}"] = p_new
        elif p_legacy.is_file():
            files[f"model_srt::{model_key}"] = p_legacy
    return res, files, target_json


def _list_persisted_analyses_for_proxy(
    selected_proxy: Optional[Path],
) -> tuple[list[tuple[Path, AnalysisRun]], bool]:
    """Return (saved AnalysisRuns, matched_current_proxy) newest first; fallback to all runs if none match."""
    all_files = list_analysis_run_files()
    if not all_files:
        return [], False

    matched_files: list[Path] = []
    if selected_proxy is not None:
        stem = _canonical_stem(selected_proxy)
        matched_files = [p for p in all_files if p.name.startswith(f"{stem}_analysis_")]

    is_exact = bool(matched_files)
    pool = matched_files if is_exact else all_files
    records: list[tuple[Path, AnalysisRun]] = []
    for fpath in pool:
        try:
            records.append((fpath, load_analysis_run(fpath)))
        except Exception:
            continue
    return records, is_exact


def _render_file_action_row(
    label: str,
    path: Path,
    meta: str,
    key: str,
    allow_delete: bool = False,
    on_delete: Optional[Callable[[], None]] = None,
) -> None:
    """Render a compact single-line result row with inline Open, Folder, and optional Delete popover."""
    if allow_delete:
        c_info, c_open, c_dir, c_del = st.columns([4.1, 0.85, 0.85, 0.55], vertical_alignment="center")
    else:
        c_info, c_open, c_dir = st.columns([4.4, 0.9, 0.9], vertical_alignment="center")
        c_del = None

    c_info.markdown(f"**{label}**：`{path.name}`　{meta}")
    if c_open.button("📂 開啟", key=f"{key}_open", use_container_width=True):
        _open_local_file(path)
    if c_dir.button("📁 位置", key=f"{key}_dir", use_container_width=True):
        _reveal_in_explorer(path)
    if c_del is not None:
        with c_del.popover("🗑️", use_container_width=True):
            st.caption(f"確定永久刪除 `{path.name}`？")
            if st.button("確認刪除", type="primary", key=f"{key}_del_confirm", use_container_width=True):
                try:
                    if on_delete is not None:
                        on_delete()
                    elif path.is_file():
                        path.unlink(missing_ok=True)
                    st.toast(f"已刪除 {path.name}", icon="🗑️")
                    st.rerun()
                except Exception as exc:
                    st.error(f"刪除失敗：{exc}")


def _get_env_status(force_refresh: bool = False) -> dict[str, dict[str, object]]:
    if force_refresh or "env_status" not in st.session_state:
        load_env(override=True)
        st.session_state["env_status"] = {
            "ffmpeg": check_ffmpeg_status(),
            "whisper": check_whisper_status(),
            "sensevoice": check_sensevoice_status(),
            "ollama": check_ollama_status(),
            "gemini": check_gemini_status(),
        }
    return st.session_state["env_status"]


@st.cache_data(show_spinner=False)
def _cached_probe_duration(path_str: str, mtime: float) -> float:
    """Cache ffprobe duration per (file path, mtime) for instant cost estimation in UI."""
    try:
        return probe_media(path_str).duration_sec
    except Exception:
        return 0.0


def _render_sidebar_status_box(rows: list[tuple[str, str]], tone: str = "success") -> None:
    """Render a pixel-aligned status box (avoids Streamlit's leading-emoji auto-icon misalignment)."""
    palettes = {
        "success": ("rgba(33, 195, 84, 0.14)", "#6ee7b7"),
        "info": ("rgba(59, 130, 246, 0.14)", "#93c5fd"),
        "warning": ("rgba(234, 179, 8, 0.16)", "#fde047"),
        "error": ("rgba(239, 68, 68, 0.16)", "#fca5a5"),
    }
    bg, fg = palettes.get(tone, palettes["info"])
    items_html = "".join(
        f'<div style="display:flex;align-items:center;gap:8px;line-height:1.55;">'
        f'<span style="font-size:14px;line-height:1;flex:0 0 18px;text-align:center;">{dot}</span>'
        f'<span style="font-size:14px;color:{fg};">{label_html}</span>'
        f"</div>"
        for dot, label_html in rows
    )
    st.markdown(
        f'<div style="background:{bg};border-radius:0.5rem;padding:10px 14px;margin-bottom:10px;">'
        f"{items_html}</div>",
        unsafe_allow_html=True,
    )


def _render_sidebar() -> dict[str, dict[str, object]]:
    with st.sidebar:
        st.title("🎬 Video_Craftsman")
        st.caption("本機影音前製與 AI 剪輯輔助")

        h_col, r_col = st.columns([3.8, 1.0], vertical_alignment="center")
        h_col.markdown('<div class="vc-side-hdr">服務狀態</div>', unsafe_allow_html=True)
        refresh = r_col.button("🔄", help="重新檢測環境狀態", key="sidebar_refresh", use_container_width=True)
        status = _get_env_status(force_refresh=refresh)

        ff = status["ffmpeg"]
        _render_sidebar_status_box(
            [("🟢", "<strong>FFmpeg</strong>")] if ff["ready"] else [("🔴", "<strong>FFmpeg</strong>")],
            tone="success" if ff["ready"] else "error",
        )

        wh = status.get("whisper", {"ready": True, "message": "faster-whisper"})
        _render_sidebar_status_box(
            [("🟢", "<strong>Whisper</strong>")] if wh.get("ready") else [("🔴", "<strong>Whisper</strong>")],
            tone="success" if wh.get("ready") else "error",
        )

        oll = status["ollama"]
        sv = status.get("sensevoice", {"ready": False, "message": "未安裝"})
        oll_rows: list[tuple[str, str]] = [
            ("🟢", "<strong>Ollama</strong>") if oll["ready"] else ("⚪", "<strong>Ollama</strong>（未連線）")
        ]
        if sv.get("ready"):
            oll_rows.append(("🟢", "<strong>SenseVoice</strong>"))
        _render_sidebar_status_box(oll_rows, tone="success" if oll["ready"] else "info")

        gem = status["gemini"]
        _render_sidebar_status_box(
            [("🟢", "<strong>Gemini API</strong>")] if gem["ready"] else [("🟡", "<strong>Gemini API</strong>（未設定）")],
            tone="success" if gem["ready"] else "warning",
        )
        if is_batch_running():
            bg_st = get_batch_state()
            done_n = bg_st.completed_count if bg_st else 0
            tot_n = bg_st.total if bg_st else 0
            _render_sidebar_status_box(
                [("🔄", f"<strong>背景批次中</strong>（{done_n}/{tot_n}｜關頁不中斷）")],
                tone="info",
            )
        if is_pipeline_running():
            p_st = get_pipeline_state()
            pct = int(round((p_st.overall_progress if p_st else 0.0) * 100))
            _render_sidebar_status_box(
                [("🚀", f"<strong>一鍵管線中</strong>（{pct}%｜關頁不中斷）")],
                tone="info",
            )
        cloud_store = load_cloud_batch_store()
        pending_cloud = [
            j for j in cloud_store.jobs if (j.state in ACTIVE_BATCH_STATES or (j.state in DONE_SUCCESS_STATES and not j.results_downloaded))
        ]
        if pending_cloud:
            _render_sidebar_status_box(
                [("📦", f"<strong>雲端 Batch</strong>（{len(pending_cloud)} 批待檢視／領取）")],
                tone="info",
            )

        with st.expander("環境詳情", expanded=False):
            st.caption(f"FFmpeg：{ff.get('version') or '未偵測'}")
            st.caption(f"Whisper：{wh.get('message')}")
            oll_models = list(oll.get("models", []))
            if oll_models:
                shown = ", ".join(oll_models[:5])
                suffix = f" …等共 {len(oll_models)} 個" if len(oll_models) > 5 else ""
                st.caption(f"Ollama 模型：{shown}{suffix}")
            else:
                st.caption(f"Ollama：{oll.get('message')}")
            st.caption(f"SenseVoice：{sv.get('message')}")
            st.caption(f"Gemini：{gem.get('message')}")

        st.divider()
        ws_escaped = html.escape(str(WORKSPACE_DIR), quote=True)
        w_col, o_col = st.columns([3.8, 1.0], vertical_alignment="center")
        w_col.markdown(
            f'<div class="vc-side-hdr" style="cursor:help;" title="{ws_escaped}">工作資料夾 <span class="vc-help-dot">ⓘ</span></div>',
            unsafe_allow_html=True,
        )
        if o_col.button("📂", help=f"開啟工作資料夾：{WORKSPACE_DIR}", key="sidebar_open_ws", use_container_width=True):
            _open_local_file(WORKSPACE_DIR)

        sample_count = len(list_video_files(SAMPLES_DIR))
        proxy_count = len(list_video_files(PROXIES_DIR))
        audio_count = len(list(AUDIO_DIR.glob("*.wav"))) if AUDIO_DIR.exists() else 0
        output_count = (
            len([p for p in OUTPUTS_DIR.iterdir() if p.is_file() and not p.name.startswith("_")])
            if OUTPUTS_DIR.exists()
            else 0
        )
        batch_video_count = _count_batch_processed_videos()

        st.markdown(
            f"- `samples/`（原片）：**{sample_count}**\n"
            f"- `proxies/`（代理）：**{proxy_count}**\n"
            f"- `audio/`（WAV）：**{audio_count}**\n"
            f"- `outputs/`（輸出）：**{output_count}**\n"
            f"- `batches/`（批次）：**{batch_video_count}**"
        )

    return status


def _render_media_info(info: MediaInfo) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("時長", info.duration_formatted)
    fps_text = f" @ {info.fps:.2f} fps" if info.fps else ""
    c2.metric("解析度", f"{info.resolution_label}{fps_text}")
    c3.metric("位元率", f"{info.bitrate_mbps:.2f} Mbps")
    c4.metric("檔案大小", _format_size(info.file_size_bytes))

    audio_desc = (
        f"{info.audio_codec} / {info.audio_sample_rate or '?'} Hz / {info.audio_channels or '?'} ch"
        if info.audio_codec
        else "無音訊軌"
    )
    st.caption(
        f"**視訊編碼**：`{info.video_codec or '無'}` ｜ **音訊軌**：`{audio_desc}` ｜ **絕對路徑**：`{info.path}`"
    )


def _list_audio_and_video_files(directory: Path) -> list[Path]:
    """List supported WAV and video files inside any local directory, newest first."""
    if not directory.exists() or not directory.is_dir():
        return []
    allowed = {".wav", *VIDEO_EXTENSIONS}
    items = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in allowed]
    return sorted(items, key=lambda p: p.stat().st_mtime, reverse=True)


def _is_outside_workspace(path: Optional[Path]) -> bool:
    if path is None:
        return False
    try:
        path.resolve().relative_to(WORKSPACE_DIR.resolve())
        return False
    except ValueError:
        return True


def _detect_whisper_config_diffs(
    existing: TranscriptResult,
    model_name: str,
    device: str,
    compute_type: str,
    language: str,
    vad_filter: bool,
    initial_prompt: str,
) -> list[str]:
    """Compare current UI Whisper parameters against metadata saved in *_transcript.json."""
    diffs: list[str] = []
    if existing.model_name != model_name:
        diffs.append(f"模型 ({existing.model_name} → {model_name})")
    if existing.device != device:
        diffs.append(f"裝置 ({existing.device} → {device})")
    effective_compute = "int8" if (device == "cpu" and compute_type == "float16") else compute_type
    if existing.compute_type != effective_compute:
        diffs.append(f"精度 ({existing.compute_type} → {effective_compute})")
    if language != "auto" and existing.language != language:
        diffs.append(f"語言 ({existing.language} → {language})")
    if existing.vad_filter != vad_filter:
        diffs.append(f"VAD ({'開' if existing.vad_filter else '關'} → {'開' if vad_filter else '關'})")
    if existing.initial_prompt.strip() != initial_prompt.strip():
        diffs.append("專有名詞辭庫")
    return diffs


def _select_video_source() -> Optional[Path]:
    st.subheader("1. 選取來源影片")
    pick_mode = st.radio(
        "選取方式",
        options=["從資料夾選取", "拖曳上傳／貼上路徑"],
        horizontal=True,
        label_visibility="collapsed",
        key="tab1_pick_mode",
    )

    selected_path: Optional[Path] = None

    if pick_mode == "從資料夾選取":
        folder_input = _render_folder_picker_row(
            label="掃描資料夾路徑（可點右側瀏覽任意本機資料夾）",
            input_key="tab1_scan_folder",
            default_value=str(SAMPLES_DIR),
            show_rescan=True,
        )

        scan_dir = clean_user_path(folder_input)
        videos = list_video_files(scan_dir)
        if not scan_dir.exists():
            st.warning(f"資料夾不存在：`{scan_dir}`")
        elif not videos:
            st.info("目前資料夾內尚無影片檔案，可放入檔案後重新掃描，或切換「拖曳上傳／貼上路徑」。")
        else:
            selected_path = st.selectbox(
                f"找到 {len(videos)} 支影片：",
                options=videos,
                format_func=lambda p: f"{p.name}  ({_format_size(p.stat().st_size)})",
                key="tab1_selected_video",
            )
    else:
        uploaded = st.file_uploader(
            "拖曳或點選影片檔（將存入 samples/）",
            type=[ext.lstrip(".") for ext in VIDEO_EXTENSIONS],
            key="tab1_file_uploader",
        )
        raw_input = st.text_input(
            "或直接貼上本機影片絕對路徑",
            placeholder=r'或直接貼上本機影片絕對路徑（保留原檔位置，如 D:\Videos\lesson_01.mp4）',
            label_visibility="collapsed",
            key="tab1_manual_video_path",
        )
        if raw_input.strip():
            candidate = clean_user_path(raw_input)
            if candidate.is_file():
                selected_path = candidate.resolve()
            else:
                st.error(f"找不到檔案：`{candidate}`")
        elif uploaded is not None:
            selected_path = _save_uploaded_file(uploaded, SAMPLES_DIR)
            st.caption(f"已存入工作資料夾：`samples/{selected_path.name}`")

    return selected_path


def _render_workspace_inventory() -> None:
    with st.expander("📂 最近產出的 Proxy 與 WAV（最多顯示 10 筆）", expanded=False):
        col_p, col_a = st.columns(2)
        with col_p:
            p_h, p_b = st.columns([3.2, 1.2], vertical_alignment="center")
            p_h.markdown("**Proxies (`proxies/`)**")
            if p_b.button("📂 開啟", key="inv_open_proxies", use_container_width=True):
                _open_local_file(PROXIES_DIR)
            proxy_files = _list_all_proxies()
            if not proxy_files:
                st.caption("尚無檔案")
            else:
                for pf in proxy_files[:10]:
                    stat = pf.stat()
                    ts = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                    st.markdown(f"- `{_format_media_with_batch(pf, include_size=False)}` — {_format_size(stat.st_size)}（{ts}）")
                if len(proxy_files) > 10:
                    st.caption(f"…另有 {len(proxy_files) - 10} 檔")
        with col_a:
            a_h, a_b = st.columns([3.2, 1.2], vertical_alignment="center")
            a_h.markdown("**Whisper WAV (`audio/` ＋ 批次)**")
            if a_b.button("📂 開啟", key="inv_open_audio", use_container_width=True):
                _open_local_file(AUDIO_DIR)
            wav_files = _list_all_wavs()
            if not wav_files:
                st.caption("尚無檔案")
            else:
                for wf in wav_files[:10]:
                    stat = wf.stat()
                    ts = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                    st.markdown(f"- `{_format_media_with_batch(wf, include_size=False)}` — {_format_size(stat.st_size)}（{ts}）")
                if len(wav_files) > 10:
                    st.caption(f"…另有 {len(wav_files) - 10} 檔")


def _render_tab1_ffmpeg(env_status: dict[str, dict[str, object]]) -> None:
    ff_ready = bool(env_status["ffmpeg"]["ready"])
    nvenc_ok = bool(env_status["ffmpeg"]["nvenc_available"])
    hevc_nvenc_ok = bool(env_status["ffmpeg"].get("hevc_nvenc_available", False))
    av1_nvenc_ok = bool(env_status["ffmpeg"].get("av1_nvenc_available", False))
    svtav1_ok = bool(env_status["ffmpeg"].get("svtav1_available", False))
    vp9_ok = bool(env_status["ffmpeg"].get("vp9_available", False))

    if not ff_ready:
        st.error(
            "無法執行轉檔：系統尚未偵測到 `ffmpeg` / `ffprobe`。請確認已加入 PATH 或放置於 `C:\\ffmpeg\\bin`。"
        )
        return

    tab1_workflow = st.radio(
        "作業模式",
        options=["單一檔案", "多檔批次"],
        horizontal=True,
        key="tab1_workflow_mode",
    )

    if tab1_workflow == "多檔批次":
        st.subheader("1. 批次選取影片")
        batch_folder = _render_folder_picker_row(
            label="掃描資料夾路徑",
            input_key="tab1_batch_folder",
            default_value=str(SAMPLES_DIR),
            show_rescan=True,
        )

        videos = list_video_files(clean_user_path(batch_folder))
        if not videos:
            st.info(f"`{batch_folder}` 內尚無影片檔案。")
        else:
            selected_batch = st.multiselect(
                f"選擇要批次轉檔的影片（共 {len(videos)} 支，預設全選，可點 × 移除）：",
                options=videos,
                default=videos,
                format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                key="tab1_batch_files",
            )

            st.subheader("2. 批次轉檔參數")
            b1, b2, b3, b4 = st.columns(4)
            with b1:
                b_res = st.selectbox("Proxy 解析度", ["480p", "720p"], index=0, key="tab1_b_res")
            with b2:
                b_br = st.slider("Proxy 碼率 (Mbps)", 0.5, 3.0, float(DEFAULT_PROXY_BITRATE_MBPS), 0.1, key="tab1_b_br")
            with b3:
                b_nvenc = st.checkbox("啟用 CUDA 全 GPU 加速", value=nvenc_ok, disabled=not nvenc_ok, key="tab1_b_nvenc")
            with b4:
                b_action = st.selectbox("批次項目", ["Proxy + WAV", "僅 Proxy", "僅 WAV"], key="tab1_b_action")

            if st.button(
                f"🚀 開始批次處理（{len(selected_batch)} 支影片）",
                type="primary",
                use_container_width=True,
                disabled=len(selected_batch) == 0,
                key="tab1_batch_run",
            ):
                overall_bar = st.progress(0.0)
                status_box = st.empty()
                rows: list[dict[str, str]] = []
                total = len(selected_batch)

                for idx, vpath in enumerate(selected_batch):
                    def _b_cb(ratio: float, msg: str, _i: int = idx) -> None:
                        overall_bar.progress(min(max((_i + ratio) / total, 0.0), 1.0))
                        status_box.info(f"[{_i + 1}/{total}] {vpath.name} — {msg}")

                    t0 = time.perf_counter()
                    try:
                        orig_sz = vpath.stat().st_size
                        bdirs = resolve_batch_subdirs(vpath, create=False, register=True)
                        b_out_dir = bdirs.proxies if bdirs.batch_key else None
                        if b_out_dir is not None:
                            b_out_dir.mkdir(parents=True, exist_ok=True)
                        if b_action == "Proxy + WAV":
                            res_map = create_proxy_and_audio(
                                vpath,
                                resolution=b_res,
                                video_bitrate_mbps=b_br,
                                use_nvenc=b_nvenc,
                                output_dir=b_out_dir,
                                progress_callback=_b_cb,
                            )
                            out_desc = f"Proxy {_format_size(res_map['proxy'].stat().st_size)} + WAV {_format_size(res_map['audio'].stat().st_size)}"
                        elif b_action == "僅 Proxy":
                            p_target = (b_out_dir / f"{vpath.stem}_proxy_{b_res}.mp4") if b_out_dir else None
                            p_out = create_proxy(vpath, output_path=p_target, resolution=b_res, video_bitrate_mbps=b_br, use_nvenc=b_nvenc, progress_callback=_b_cb)
                            out_desc = f"Proxy {_format_size(p_out.stat().st_size)}"
                        else:
                            w_target = (b_out_dir / f"{vpath.stem}_16k_mono.wav") if b_out_dir else None
                            w_out = extract_whisper_audio(vpath, output_path=w_target, progress_callback=_b_cb)
                            out_desc = f"WAV {_format_size(w_out.stat().st_size)}"
                        if bdirs.batch_key:
                            out_desc = f"[{bdirs.batch_key}/proxies] {out_desc}"
                        rows.append({
                            "影片": vpath.name,
                            "原大小": _format_size(orig_sz),
                            "產出結果": out_desc,
                            "耗時": f"{time.perf_counter() - t0:.1f}s",
                            "狀態": "✅ 完成",
                        })
                    except Exception as exc:
                        rows.append({
                            "影片": vpath.name,
                            "原大小": "-",
                            "產出結果": str(exc),
                            "耗時": f"{time.perf_counter() - t0:.1f}s",
                            "狀態": "❌ 失敗",
                        })

                overall_bar.progress(1.0)
                status_box.success(f"批次處理完成（共 {total} 支）！")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.divider()
        _render_workspace_inventory()
        return

    selected_path = _select_video_source()

    media_info: Optional[MediaInfo] = None
    if selected_path:
        try:
            media_info = probe_media(selected_path)
            st.divider()
            st.subheader("2. 檔案資訊")
            _render_media_info(media_info)
        except Exception as exc:
            st.error(f"讀取媒體資訊失敗：{exc}")
            return

    st.divider()
    st.subheader("3. 轉檔與抽音訊作業")

    mode_tab_preset, mode_tab_custom = st.tabs(
        ["⚡ 一鍵產生 Proxy + WAV（標準工作流）", "🛠️ 通用簡易轉檔（自訂參數）"]
    )

    with mode_tab_preset:
        col1, col2, col3 = st.columns(3)
        with col1:
            proxy_res = st.selectbox(
                "Proxy 解析度",
                options=["480p", "720p"],
                index=0 if DEFAULT_PROXY_RESOLUTION == "480p" else 1,
                help="480p 體積最小、上傳 Gemini 最快；若需保留更多畫面細節可選 720p。",
            )
        with col2:
            proxy_bitrate = st.slider(
                "Proxy 目標碼率 (Mbps)",
                min_value=0.5,
                max_value=3.0,
                value=float(DEFAULT_PROXY_BITRATE_MBPS),
                step=0.1,
            )
        with col3:
            use_nvenc = st.checkbox(
                "啟用 NVIDIA CUDA 全 GPU 加速 (NVENC)",
                value=False,
                disabled=not nvenc_ok,
                help="勾選啟用 -hwaccel cuda + scale_cuda + h264_nvenc 極速轉檔（不佔 CPU）；未勾選則使用 CPU 軟體 libx264。",
            )

        btn_col1, btn_col2, btn_col3 = st.columns(3)
        run_both = btn_col1.button(
            "🚀 一鍵產生 Proxy + WAV",
            type="primary",
            use_container_width=True,
            disabled=media_info is None,
        )
        run_proxy = btn_col2.button(
            "🎞️ 僅產生 Proxy (MP4)",
            use_container_width=True,
            disabled=media_info is None,
        )
        run_audio = btn_col3.button(
            "🎙️ 僅抽取 Whisper WAV",
            use_container_width=True,
            disabled=media_info is None,
        )

        if media_info and (run_both or run_proxy or run_audio):
            progress_bar = st.progress(0.0)
            status_box = st.empty()

            def _ui_progress(ratio: float, msg: str) -> None:
                progress_bar.progress(min(max(ratio, 0.0), 1.0))
                status_box.info(msg)

            try:
                if run_both:
                    result = create_proxy_and_audio(
                        input_path=media_info.path,
                        resolution=proxy_res,
                        video_bitrate_mbps=proxy_bitrate,
                        use_nvenc=use_nvenc,
                        progress_callback=_ui_progress,
                    )
                    proxy_out = result["proxy"]
                    audio_out = result["audio"]
                    ratio_saved = (
                        (1 - proxy_out.stat().st_size / media_info.file_size_bytes) * 100
                        if media_info.file_size_bytes > 0
                        else 0.0
                    )
                    st.session_state["last_ffmpeg_results"] = [
                        ("Proxy 影片", proxy_out, f"{_format_size(proxy_out.stat().st_size)}（省 {ratio_saved:.1f}%）"),
                        ("Whisper WAV", audio_out, _format_size(audio_out.stat().st_size)),
                    ]
                    status_box.success("Proxy 與 WAV 轉檔完成！")
                elif run_proxy:
                    proxy_out = create_proxy(
                        input_path=media_info.path,
                        resolution=proxy_res,
                        video_bitrate_mbps=proxy_bitrate,
                        use_nvenc=use_nvenc,
                        progress_callback=_ui_progress,
                    )
                    ratio_saved = (
                        (1 - proxy_out.stat().st_size / media_info.file_size_bytes) * 100
                        if media_info.file_size_bytes > 0
                        else 0.0
                    )
                    st.session_state["last_ffmpeg_results"] = [
                        ("Proxy 影片", proxy_out, f"{_format_size(proxy_out.stat().st_size)}（省 {ratio_saved:.1f}%）"),
                    ]
                    status_box.success("Proxy 產生完成！")
                elif run_audio:
                    audio_out = extract_whisper_audio(
                        input_path=media_info.path,
                        progress_callback=_ui_progress,
                    )
                    st.session_state["last_ffmpeg_results"] = [
                        ("Whisper WAV", audio_out, _format_size(audio_out.stat().st_size)),
                    ]
                    status_box.success("16kHz 單聲道 WAV 抽取完成！")
            except (FFmpegError, FileNotFoundError, ValueError) as exc:
                status_box.error(f"轉檔失敗：{exc}")

        ff_display = st.session_state.get("last_ffmpeg_results")
        if not ff_display and media_info is not None:
            ff_display = _find_existing_ffmpeg_outputs(Path(media_info.path), media_info.file_size_bytes)
            if ff_display:
                st.caption("📌 偵測到此影片已有既有轉檔產出（無需重複轉檔）：")
        for idx, (lbl, fpath, meta) in enumerate(ff_display or []):
            if fpath.exists():
                _render_file_action_row(lbl, fpath, meta, key=f"ff_res_{idx}")

    with mode_tab_custom:
        c_col1, c_col2, c_col3 = st.columns(3)
        with c_col1:
            custom_res = st.selectbox(
                "輸出解析度",
                options=["original", "1080p", "720p", "480p"],
                index=2,
                format_func=lambda x: "原解析度" if x == "original" else x,
            )
        with c_col2:
            codec_options = ["libx264", "libx265"]
            if svtav1_ok:
                codec_options.append("libsvtav1")
            if nvenc_ok:
                codec_options.append("h264_nvenc")
            if hevc_nvenc_ok:
                codec_options.append("hevc_nvenc")
            if av1_nvenc_ok:
                codec_options.append("av1_nvenc")
            if vp9_ok:
                codec_options.append("libvpx-vp9")

            codec_labels = {
                "libx264": "H.264 CPU (libx264｜相容性最高)",
                "libx265": "H.265 CPU (libx265｜高壓縮率)",
                "libsvtav1": "AV1 CPU (libsvtav1｜極致壓縮率)",
                "h264_nvenc": "H.264 GPU (h264_nvenc｜極速)",
                "hevc_nvenc": "H.265 GPU (hevc_nvenc｜極速高壓縮)",
                "av1_nvenc": "AV1 GPU (av1_nvenc｜極速＋最小體積)",
                "libvpx-vp9": "VP9 CPU (libvpx-vp9｜WebM + Opus)",
            }
            custom_codec = st.selectbox(
                "視訊編碼器",
                options=codec_options,
                format_func=lambda c: codec_labels[c],
            )
        with c_col3:
            rate_mode = st.radio(
                "碼率控制模式",
                options=["crf", "bitrate"],
                horizontal=True,
                format_func=lambda m: "CRF / CQ 畫質優先" if m == "crf" else "目標碼率 (Mbps)",
            )

        min_crf, def_crf, max_crf = CODEC_RECOMMENDED_CRF[custom_codec]
        vp9_deadline = "good"
        vp9_row_mt = True

        r_col1, r_col2, r_col3 = st.columns(3)
        with r_col1:
            if rate_mode == "crf":
                crf_label = (
                    "CQ 品質值（越小畫質越好）"
                    if "nvenc" in custom_codec
                    else "CRF 品質值（越小畫質越好、檔案越大）"
                )
                crf_val = st.slider(
                    crf_label,
                    min_value=min_crf,
                    max_value=max_crf,
                    value=def_crf,
                    help="數字越小畫質越高、體積越大（約每差 6 檔案差一倍）。",
                    key=f"tab1_crf_{custom_codec}",
                )
                crf_hints = {
                    "libx264": "18 無損｜23 預設｜28 高壓縮",
                    "libx265": "22 高質｜26 預設｜30 高壓縮",
                    "libsvtav1": "24 高質｜32 預設｜38 高壓縮",
                    "h264_nvenc": "CQ 19 高質｜24 預設｜28 高壓縮",
                    "hevc_nvenc": "CQ 22 高質｜26 預設｜30 高壓縮",
                    "av1_nvenc": "CQ 24 高質｜28 預設｜34 輕量成片",
                    "libvpx-vp9": "24 高質｜31 預設｜36 高壓縮",
                }
                st.caption(crf_hints[custom_codec])
                custom_bitrate = 2.0
            else:
                crf_val = def_crf
                custom_bitrate = st.slider(
                    "目標碼率 (Mbps)",
                    min_value=0.5,
                    max_value=20.0,
                    value=2.0,
                    step=0.5,
                )
        with r_col2:
            if "nvenc" in custom_codec:
                speed_preset = st.selectbox(
                    "NVENC 速度檔位（p1 最快 ～ p6 畫質最細）",
                    options=["p1", "p2", "p3", "p4", "p5", "p6"],
                    index=3,
                    format_func=lambda p: {
                        "p1": "p1（最快／壓縮率較低）",
                        "p2": "p2（極快）",
                        "p3": "p3（偏快）",
                        "p4": "p4（均衡預設）",
                        "p5": "p5（偏重畫質）",
                        "p6": "p6（高畫質／較慢）",
                    }[p],
                )
                use_cuda_hwaccel = st.checkbox(
                    "啟用 CUDA 全 GPU 解碼＋縮放",
                    value=True,
                    help="全程於 GPU 記憶體解碼與縮放；若來源格式不支援將自動回退 CPU 解碼。",
                )
            elif custom_codec == "libvpx-vp9":
                speed_preset = st.selectbox(
                    "VP9 速度（cpu-used，越大越快、越小越省體積）",
                    options=["1", "2", "3", "4"],
                    index=1,
                    format_func=lambda u: {
                        "1": "1（高畫質／較慢）",
                        "2": "2（均衡預設）",
                        "3": "3（快速）",
                        "4": "4（極快）",
                    }[u],
                )
                vp9_deadline = st.selectbox(
                    "VP9 編碼策略（deadline）",
                    options=["good", "realtime", "best"],
                    index=0,
                    format_func=lambda d: {
                        "good": "good（日常推薦）",
                        "realtime": "realtime（極速）",
                        "best": "best（極致壓縮／最慢）",
                    }[d],
                )
                vp9_row_mt = st.checkbox(
                    "啟用多核列平行（-row-mt 1）",
                    value=True,
                    help="讓多核心 CPU 同時壓縮多列畫面，顯著加速 VP9 轉檔。",
                )
                use_cuda_hwaccel = False
            elif custom_codec == "libsvtav1":
                speed_preset = st.selectbox(
                    "SVT-AV1 速度預設（越小壓縮率越高但越慢）",
                    options=["4", "6", "8", "10"],
                    index=1,
                    format_func=lambda s: {
                        "4": "4（高畫質／慢）",
                        "6": "6（均衡預設）",
                        "8": "8（快速）",
                        "10": "10（極快）",
                    }[s],
                )
                use_cuda_hwaccel = False
            else:
                speed_preset = st.selectbox(
                    "CPU 編碼速度（preset，越慢同畫質體積越小）",
                    options=["veryfast", "fast", "medium", "slow"],
                    index=1 if custom_codec == "libx264" else 2,
                )
                use_cuda_hwaccel = False
        with r_col3:
            audio_codec_label = "Opus" if custom_codec == "libvpx-vp9" else "AAC"
            audio_bitrate = st.selectbox(
                f"音訊 {audio_codec_label} 碼率 (kbps)",
                options=[64, 96, 128, 192],
                index=2,
            )
            audio_mono = st.checkbox("音訊轉單聲道 (-ac 1)", value=False)

        with st.expander("📖 編碼器與參數速查指南（CRF / NVENC / VP9 / AV1）", expanded=False):
            st.markdown(
                "- **CRF / CQ（恆定畫質）**：固定人眼主觀畫質而非固定碼率，靜態畫面自動降碼率、動態畫面自動補碼率；**數值越小畫質越高**（約每差 6 體積差一倍）。\n"
                "- **NVENC `p1～p6`**：GPU 編碼的速度／畫質檔位（`p1` 最快、`p4` 均衡、`p6` 同畫質更省空間）。\n"
                "- **VP9 關鍵參數**：`-b:v 0` 解除碼率天花板以啟用純 CRF；`-row-mt 1` 開啟多核平行加速；輸出 `.webm` 搭配高效率 `Opus` 音訊。\n"
                "- **AV1（`av1_nvenc` / `libsvtav1`）**：新世代免授權高壓縮編碼，同畫質可比 H.264 省約 45～60% 空間，極適合雲端儲存與線上教學成片。"
            )

        expected_ext = ".webm" if custom_codec == "libvpx-vp9" else ".mp4"
        custom_name = st.text_input(
            f"自訂輸出檔名（選填，留空則自動命名並存於 workspace/proxies/，預設副檔名 {expected_ext}）",
            placeholder=f"例如：my_clip_720p{expected_ext}",
        )

        run_custom = st.button(
            "▶️ 開始自訂轉檔",
            type="primary",
            disabled=media_info is None,
        )

        if media_info and run_custom:
            progress_bar = st.progress(0.0)
            status_box = st.empty()

            def _custom_progress(ratio: float, msg: str) -> None:
                progress_bar.progress(min(max(ratio, 0.0), 1.0))
                status_box.info(msg)

            out_path: Optional[Path] = None
            if custom_name.strip():
                filename = custom_name.strip()
                if not filename.lower().endswith(expected_ext):
                    filename += expected_ext
                out_path = PROXIES_DIR / filename

            try:
                out_file = custom_transcode(
                    input_path=media_info.path,
                    output_path=out_path,
                    resolution=custom_res,
                    video_codec=custom_codec,
                    rate_mode=rate_mode,
                    crf=crf_val,
                    video_bitrate_mbps=custom_bitrate,
                    speed_preset=speed_preset,
                    use_cuda_hwaccel=use_cuda_hwaccel,
                    vp9_deadline=vp9_deadline,
                    vp9_row_mt=vp9_row_mt,
                    audio_mono=audio_mono,
                    audio_bitrate_kbps=audio_bitrate,
                    progress_callback=_custom_progress,
                )
                st.session_state["last_custom_transcode_file"] = out_file
                status_box.success("自訂轉檔完成！")
            except (FFmpegError, FileNotFoundError, ValueError) as exc:
                status_box.error(f"自訂轉檔失敗：{exc}")

        last_custom: Optional[Path] = st.session_state.get("last_custom_transcode_file")
        if last_custom and last_custom.exists():
            _render_file_action_row(
                "自訂轉檔結果",
                last_custom,
                _format_size(last_custom.stat().st_size),
                key="ff_custom_res",
            )

    st.divider()
    _render_workspace_inventory()


def _parse_glossary_input(raw_text: str) -> list[str]:
    normalized = raw_text.replace("、", ",").replace("，", ",").replace("\n", ",")
    return list(dict.fromkeys(t.strip() for t in normalized.split(",") if t.strip()))


def _render_glossary_manager() -> list[str]:
    """Render Scheme-1 categorized glossary manager: category switch, Enter quick-add, and tag chips."""
    store = load_glossary_store()
    categories: dict[str, list[str]] = dict(store["categories"])  # type: ignore[arg-type]
    cat_names = list(categories.keys())
    active_cat = str(store["active_category"])
    if active_cat not in categories:
        active_cat = cat_names[0]

    # Header row: category selector + add/delete category popovers
    c_cat, c_new, c_del = st.columns([3.4, 1.0, 0.6], vertical_alignment="bottom")
    with c_cat:
        chosen_cat = st.selectbox(
            "辭庫分類（本地儲存）",
            options=cat_names,
            index=cat_names.index(active_cat),
            key="tab2_glossary_cat_select",
        )
        if chosen_cat != active_cat:
            save_glossary_store(chosen_cat, categories)
            active_cat = chosen_cat
            st.rerun()

    with c_new:
        with st.popover("➕ 新分類", use_container_width=True):
            new_cat_name = st.text_input(
                "分類名稱",
                placeholder="例如：料理名詞",
                key="tab2_new_cat_name",
            )
            if st.button("建立分類", type="primary", key="tab2_create_cat_btn", use_container_width=True):
                cn = new_cat_name.strip()
                if not cn:
                    st.warning("請輸入分類名稱。")
                elif cn in categories:
                    st.warning("此分類已存在。")
                else:
                    categories[cn] = []
                    save_glossary_store(cn, categories)
                    st.toast(f"已建立辭庫分類「{cn}」", icon="📂")
                    st.rerun()

    with c_del:
        with st.popover("🗑️", use_container_width=True, disabled=len(cat_names) <= 1):
            st.caption(f"確定刪除分類「{active_cat}」及其全部詞彙？")
            if st.button("確認刪除", type="primary", key="tab2_del_cat_btn", use_container_width=True):
                categories.pop(active_cat, None)
                next_cat = next(iter(categories))
                save_glossary_store(next_cat, categories)
                st.toast(f"已刪除分類「{active_cat}」", icon="🗑️")
                st.rerun()

    current_terms = list(categories.get(active_cat, []))

    # Quick-add single-line form (Enter immediately appends & clears; supports batch paste)
    with st.form("tab2_glossary_add_form", clear_on_submit=True, border=False):
        f_in, f_btn = st.columns([4.6, 1.0], vertical_alignment="bottom")
        new_raw = f_in.text_input(
            "新增專有名詞",
            placeholder="輸入單一詞彙按 Enter 新增（也支援直接貼上逗號／頓號／換行分隔清單批次匯入）",
            label_visibility="collapsed",
        )
        submitted = f_btn.form_submit_button("➕ 加入", use_container_width=True)
        if submitted and new_raw.strip():
            incoming = _parse_glossary_input(new_raw)
            existing_set = set(current_terms)
            added = [t for t in incoming if t not in existing_set]
            skipped = len(incoming) - len(added)
            if added:
                updated_terms = current_terms + added
                save_local_glossary(updated_terms, category=active_cat)
                st.session_state["tab2_glossary_rev"] = st.session_state.get("tab2_glossary_rev", 0) + 1
                msg = f"已加入 {len(added)} 筆至「{active_cat}」"
                if skipped:
                    msg += f"（略過重複 {skipped} 筆）"
                st.toast(msg, icon="✅")
                st.rerun()
            else:
                st.toast("輸入的詞彙皆已存在於此辭庫中", icon="ℹ️")

    # Scrollable removable tag-pills panel (never triggers multiselect "No results" and always scrolls cleanly)
    rev = st.session_state.get("tab2_glossary_rev", 0)
    if not current_terms:
        st.caption("目前此分類尚無專有名詞，請於上方輸入框新增。")
        return []

    st.caption(
        f"📚 已收錄 **{len(current_terms)} 筆**（Whisper 逐批動態篩選 Top 15 相關詞）"
    )
    with st.expander(f"🏷️ 檢視／搜尋／移除詞彙（共 {len(current_terms)} 筆）", expanded=(len(current_terms) <= 25)):
        s_col, d_col = st.columns([3.8, 1.3], vertical_alignment="bottom")
        q = s_col.text_input(
            "搜尋詞彙",
            placeholder="輸入關鍵字篩選（留空顯示全部，可上下滾動）",
            label_visibility="collapsed",
            key=f"tab2_gl_search_{active_cat}",
        ).strip()
        visible_terms = [t for t in current_terms if q.lower() in t.lower()] if q else current_terms

        marked_to_remove: list[str] = []
        if not visible_terms:
            st.caption(f"找不到包含「{q}」的詞彙。")
        else:
            box_h = min(240, max(96, ((len(visible_terms) + 4) // 5) * 42))
            with st.container(height=box_h, border=True):
                picked = st.pills(
                    "點選欲移除的詞彙",
                    options=visible_terms,
                    selection_mode="multi",
                    label_visibility="collapsed",
                    key=f"tab2_gl_pills_{active_cat}_{rev}_{q}",
                )
                marked_to_remove = list(picked) if picked else []

        if d_col.button(
            f"🗑️ 移除所選（{len(marked_to_remove)}）",
            type="secondary",
            disabled=len(marked_to_remove) == 0,
            use_container_width=True,
            key=f"tab2_gl_del_btn_{active_cat}_{rev}",
        ):
            removed_set = set(marked_to_remove)
            remaining_all = [t for t in current_terms if t not in removed_set]
            save_local_glossary(remaining_all, category=active_cat)
            st.session_state["tab2_glossary_rev"] = rev + 1
            st.toast(f"已移除 {len(removed_set)} 筆詞彙", icon="🗑️")
            st.rerun()
    return current_terms


@st.dialog("已有部分校對紀錄")
def _batch_proofread_confirm_dialog(model_name: str, existing_count: int, total_count: int) -> None:
    st.write(
        f"所選 **{total_count}** 檔中，已有 **{existing_count}** 檔使用 `{model_name}` 校對過，請選擇處理方式："
    )
    new_count = total_count - existing_count
    c1, c2, c3 = st.columns(3)
    if c1.button(
        "僅校對新檔案",
        type="primary",
        use_container_width=True,
        disabled=new_count == 0,
        key="dlg_bpo_new_only",
    ):
        st.session_state["_batch_po_action"] = "new_only"
        st.rerun()
    if c2.button("全部校對", use_container_width=True, key="dlg_bpo_all"):
        st.session_state["_batch_po_action"] = "all"
        st.rerun()
    if c3.button("取消", use_container_width=True, key="dlg_bpo_cancel"):
        st.rerun()


def _render_tab2_whisper(env_status: dict[str, dict[str, object]]) -> None:
    tab2_workflow = st.radio(
        "作業模式",
        options=["單一檔案（含預覽）", "多檔批次轉錄"],
        horizontal=True,
        key="tab2_workflow_mode",
    )

    st.subheader("1. 選取音訊或影片來源")

    cuda_info = st.session_state.get("cuda_info")
    if cuda_info is None:
        cuda_info = get_cuda_info()
        st.session_state["cuda_info"] = cuda_info

    selected_input: Optional[Path] = None
    selected_batch_inputs: list[Path] = []

    batch_keys = _list_batch_folder_keys()
    if tab2_workflow == "多檔批次轉錄":
        b_opts = ["工作區 audio/（WAV）", "工作區 samples/（原片）"]
        if batch_keys:
            b_opts.append("批次資料夾（batches/）")
        b_opts.append("自訂資料夾（剪輯成片）")
        b_preset = st.radio(
            "批次資料夾來源",
            options=b_opts,
            horizontal=True,
            key="tab2_batch_src_type",
        )
        if b_preset.startswith("工作區 audio"):
            batch_dir = AUDIO_DIR
        elif b_preset.startswith("工作區 samples"):
            batch_dir = SAMPLES_DIR
        elif b_preset.startswith("批次資料夾"):
            picked_bk = st.selectbox("選擇批次專案資料夾", options=batch_keys, key="tab2_batch_bk")
            batch_dir = BATCHES_DIR / picked_bk / "proxies"
        else:
            custom_b_dir = _render_folder_picker_row(
                label="成片資料夾路徑",
                input_key="tab2_batch_ext_dir",
                default_value="",
                placeholder=r"點右側「📂 瀏覽」選擇資料夾，或貼上路徑",
                show_rescan=False,
            )
            batch_dir = clean_user_path(custom_b_dir) if custom_b_dir.strip() else SAMPLES_DIR

        candidates = _list_audio_and_video_files(batch_dir)
        if not candidates:
            st.info(f"`{batch_dir}` 內尚無支援的音訊或影片檔。")
        else:
            selected_batch_inputs = st.multiselect(
                f"選擇要批次轉錄的檔案（共 {len(candidates)} 檔，預設全選，可點 × 移除）：",
                options=candidates,
                default=candidates,
                format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                key="tab2_batch_files",
            )
    else:
        source_mode = st.radio(
            "輸入類型",
            options=["從資料夾選取", "拖曳上傳／貼上路徑"],
            horizontal=True,
            label_visibility="collapsed",
            key="tab2_source_mode",
        )

        if source_mode == "從資料夾選取":
            s_opts = ["audio/（WAV）", "samples/（原片）"]
            if batch_keys:
                s_opts.append("batches/（批次專案）")
            s_opts.append("自訂資料夾（成片用）")
            dir_preset = st.radio(
                "資料夾快速切換",
                options=s_opts,
                horizontal=True,
                label_visibility="collapsed",
                key="tab2_dir_preset",
            )
            if dir_preset.startswith("audio"):
                scan_dir = AUDIO_DIR
            elif dir_preset.startswith("samples"):
                scan_dir = SAMPLES_DIR
            elif dir_preset.startswith("batches"):
                picked_bk = st.selectbox("選擇批次專案資料夾", options=batch_keys, key="tab2_single_bk")
                scan_dir = BATCHES_DIR / picked_bk / "proxies"
            else:
                ext_dir_str = _render_folder_picker_row(
                    label="外部成片資料夾路徑（支援任意本機資料夾）",
                    input_key="tab2_ext_folder",
                    default_value="",
                    placeholder=r"點右側「📂 瀏覽」選擇成片資料夾，或貼上路徑",
                    show_rescan=True,
                )
                scan_dir = clean_user_path(ext_dir_str) if ext_dir_str.strip() else Path("")

            if str(scan_dir) and scan_dir.is_dir():
                media_files = _list_audio_and_video_files(scan_dir)
                if not media_files:
                    st.info("此資料夾內尚無 `.wav` 或影片檔案。")
                else:
                    selected_input = st.selectbox(
                        f"選取音訊／影片檔（共 {len(media_files)} 檔）：",
                        options=media_files,
                        format_func=lambda p: f"{p.name}  ({_format_size(p.stat().st_size)})",
                        key="tab2_dir_file_select",
                    )
            elif dir_preset.startswith("自訂") and str(scan_dir):
                st.warning(f"資料夾不存在：`{scan_dir}`")
        else:
            allowed_exts = ["wav"] + [ext.lstrip(".") for ext in VIDEO_EXTENSIONS]
            up_media = st.file_uploader(
                "拖曳或點選 WAV 音訊檔／影片檔",
                type=allowed_exts,
                key="tab2_file_uploader",
            )
            raw_in = st.text_input(
                "或直接貼上檔案絕對路徑",
                placeholder=r"或直接貼上本機成片／WAV 絕對路徑（如 D:\Exports\final_01.mp4）",
                label_visibility="collapsed",
                key="tab2_manual_path",
            )
            if raw_in.strip():
                cand = clean_user_path(raw_in)
                if cand.is_file():
                    selected_input = cand.resolve()
                else:
                    st.error(f"找不到檔案：`{cand}`")
            elif up_media is not None:
                dest_dir = AUDIO_DIR if str(up_media.name).lower().endswith(".wav") else SAMPLES_DIR
                selected_input = _save_uploaded_file(up_media, dest_dir)
                st.caption(f"已存入工作資料夾：`{dest_dir.name}/{selected_input.name}`")

    # For finished videos stored outside workspace/, allow saving .srt right beside the source video
    is_external_source = (
        _is_outside_workspace(selected_input)
        if tab2_workflow != "多檔批次轉錄"
        else any(_is_outside_workspace(p) for p in selected_batch_inputs)
    )
    save_beside_source = False
    if is_external_source:
        save_beside_source = st.checkbox(
            "同步將 .srt 字幕輸出至來源成片同資料夾（方便剪輯軟體／播放器自動載入）",
            value=True,
            key="tab2_save_beside_src",
        )

    st.divider()
    st.subheader("2. 專有名詞辭庫（Whisper 與本地校對共用）")
    glossary_terms = _render_glossary_manager()

    st.divider()
    whisper_guide_tip = html.escape(
        "• 模型：繁中教學首選 large-v3-turbo（準度近 large-v3、快 4 倍）；small/base/tiny 僅適英文或粗測\n"
        "• 裝置：cuda（NVIDIA GPU 加速，2 分鐘音訊約 9 秒）；cpu（免顯存，約 40～90 秒）\n"
        "• 精度：float16 為 GPU 最佳預設；int8 省顯存（CPU 必選）；float32 僅除錯用",
        quote=True,
    )
    st.markdown(
        f'<div class="vc-info-hdr">3. Whisper 轉錄參數'
        f'<span class="vc-help-dot" title="{whisper_guide_tip}">ⓘ</span></div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    whisper_model_hints = {
        "large-v3-turbo": "預設：較 large-v3 快 4 倍（~1.6GB 顯存）",
        "large-v3": "最高精度、速度較慢（~3.0GB 顯存）",
        "medium": "中量均衡（~1.5GB 顯存）",
        "small": "輕量快速，繁中術語較弱",
        "base": "極輕量，僅適標準語音",
        "tiny": "最輕最快，僅供除錯測試",
    }
    compute_hints = {
        "float16": "GPU 預設：最快且近無損",
        "int8_float16": "混合量化：省顯存",
        "int8": "8-bit 省顯存／CPU 必選",
        "float32": "全精度，僅除錯用",
    }
    with col1:
        model_name = st.selectbox(
            "Whisper 模型",
            options=WHISPER_MODEL_OPTIONS,
            index=0,
            key="tab2_model",
        )
        st.caption(whisper_model_hints.get(model_name, ""))
    with col2:
        default_dev_idx = 0 if cuda_info.get("available") else 1
        device = st.selectbox(
            "運算裝置",
            options=["cuda", "cpu"],
            index=default_dev_idx,
            key="tab2_device",
        )
        st.caption("GPU 加速（快 5～10 倍）" if device == "cuda" else "CPU 運算（免顯存）")
    with col3:
        compute_options = ["float16", "int8_float16", "int8", "float32"] if device == "cuda" else ["int8", "float32"]
        compute_type = st.selectbox(
            "計算精度",
            options=compute_options,
            index=0,
            key="tab2_compute_type",
        )
        st.caption(compute_hints.get(compute_type, ""))
    with col4:
        language = st.selectbox(
            "語言",
            options=["zh", "auto", "en"],
            index=0,
            format_func=lambda x: {"zh": "中文 (zh)", "auto": "自動偵測", "en": "英文 (en)"}[x],
            key="tab2_lang",
        )
        st.caption("指定 zh 避免誤判日／粵語")

    opt_col1, opt_col2 = st.columns([1.6, 1.4], vertical_alignment="center")
    with opt_col1:
        max_chars = st.slider(
            "SRT 每行字數上限",
            min_value=10,
            max_value=30,
            value=15,
            key="tab2_max_chars",
        )
    with opt_col2:
        vad_filter = st.checkbox(
            "啟用 Silero VAD 靜音過濾",
            value=True,
            help="過濾空白停頓以減少 Whisper 幻覺重複字。",
            key="tab2_vad",
        )

    st.divider()
    sv_ready = bool(env_status.get("sensevoice", {}).get("ready", False))
    use_dual_ear = sv_ready
    sv_badge = "🎧 SenseVoice 雙耳輔助已啟用" if sv_ready else "⚪ SenseVoice 雙耳輔助未啟用"
    st.markdown(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:baseline;
                    flex-wrap:wrap;gap:8px;margin:0 0 0.5rem 0;">
          <div class="vc-info-hdr" style="margin:0;">4. 本地模型字幕校對與執行</div>
          <div style="font-size:0.84rem;opacity:0.78;white-space:nowrap;">{sv_badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    oll_status = env_status["ollama"]
    oll_ready = bool(oll_status["ready"])
    detected_models = list(oll_status.get("models", []))
    has_local_models = len(detected_models) > 0

    persisted_tr, persisted_files, persisted_json = _load_persisted_transcript(selected_input)
    current_prompt_preview = build_initial_prompt(glossary_terms)
    config_diffs: list[str] = []
    if persisted_tr is not None and selected_input is not None and _canonical_stem(Path(persisted_tr.source_path)) == _canonical_stem(selected_input):
        config_diffs = _detect_whisper_config_diffs(
            existing=persisted_tr,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            language=language,
            vad_filter=vad_filter,
            initial_prompt=current_prompt_preview,
        )
        if config_diffs:
            st.caption("⚡ 偵測到 Whisper 設定變更：" + "、".join(config_diffs) + "（可直接重跑更新原始字幕）")
        else:
            st.caption("✅ 目前 Whisper 設定與既有原始字幕相同（仍可隨時重跑）")

    oll_col1, oll_col2, oll_col3 = st.columns([1.2, 1.25, 1.55], vertical_alignment="bottom")
    with oll_col1:
        if has_local_models:
            ollama_model = st.selectbox(
                "本地模型",
                options=detected_models,
                index=0,
                key="tab2_ollama_model",
            )
        else:
            ollama_model = ""
            st.selectbox(
                "本地模型",
                options=["（尚未偵測到本機模型）"],
                disabled=True,
                key="tab2_ollama_model_empty",
            )
    with oll_col2:
        enable_ollama = st.checkbox(
            "轉錄後自動執行字幕校對",
            value=bool(oll_ready and has_local_models),
            disabled=not (oll_ready and has_local_models),
            key="tab2_enable_ollama",
        )
        remove_stutter = st.checkbox(
            "校對時自動刪除口吃／贅詞",
            value=True,
            disabled=not (oll_ready and has_local_models),
            key="tab2_remove_stutter",
        )

    run_stt = False
    run_proofread_only = False
    run_batch_stt = False
    run_batch_proofread_only = False

    with oll_col3:
        if tab2_workflow == "多檔批次轉錄":
            def _find_batch_tr_json(src_p: Path) -> Optional[Path]:
                bd = resolve_batch_subdirs(src_p, create=False, register=False)
                c_stem = _canonical_stem(src_p)
                for cand_d in ([bd.transcripts, OUTPUTS_DIR] if bd.transcripts != OUTPUTS_DIR else [OUTPUTS_DIR]):
                    cand = cand_d / f"{c_stem}_transcript.json"
                    if cand.is_file():
                        return cand
                return None

            batch_ready_tr = [p for p in selected_batch_inputs if _find_batch_tr_json(p) is not None]
            can_batch_po = bool(batch_ready_tr and oll_ready and has_local_models)
            b_act1, b_act2 = st.columns(2)
            run_batch_stt = b_act1.button(
                f"🎙️ 批次 Whisper（{len(selected_batch_inputs)}）",
                type="primary",
                use_container_width=True,
                disabled=len(selected_batch_inputs) == 0,
                key="tab2_batch_run_btn",
            )
            run_batch_proofread_only = b_act2.button(
                f"✨ 批次本地校對（{len(batch_ready_tr)}）",
                use_container_width=True,
                disabled=not can_batch_po,
                help="針對所選檔案中已有原始逐字稿的項目，直接執行本地模型校對（免重跑 Whisper）。",
                key="tab2_batch_po_btn",
            )
        else:
            can_po = bool(persisted_tr and oll_ready and has_local_models)
            act1, act2 = st.columns(2)
            run_stt = act1.button(
                "🎙️ 執行 Whisper",
                type="primary",
                use_container_width=True,
                disabled=selected_input is None,
                key="tab2_run_btn",
            )
            run_proofread_only = act2.button(
                "✨ 執行本地校對",
                use_container_width=True,
                disabled=not can_po,
                help="直接用所選本地模型校對目前既有轉錄成果（免重跑 Whisper）。",
                key="tab2_proofread_only_btn",
            )

    if not oll_ready:
        st.caption(
            f"Ollama 尚未連線（`{oll_status['base_url']}`）。啟動 Ollama 後點擊側邊欄 🔄 即可啟用。"
        )
    elif not has_local_models:
        st.warning("已連線 Ollama，但尚未下載任何本機模型（可執行 `ollama pull gemma4:e4b`）。")

    if tab2_workflow == "多檔批次轉錄":
        if run_batch_stt and selected_batch_inputs:
            progress_bar = st.progress(0.0)
            status_box = st.empty()
            init_prompt = build_initial_prompt(glossary_terms)
            rows: list[dict[str, str]] = []
            total = len(selected_batch_inputs)

            for idx, item_path in enumerate(selected_batch_inputs):
                t0 = time.perf_counter()
                stt_share = 0.65 if enable_ollama else 0.98

                def _b_stt_cb(ratio: float, msg: str, _i: int = idx, _name: str = item_path.name, _sh: float = stt_share) -> None:
                    overall = (_i + ratio * _sh) / total
                    progress_bar.progress(min(max(overall, 0.0), 1.0))
                    status_box.info(f"[{_i + 1}/{total}] {_name} — {msg}（總進度 {overall * 100:.0f}%）")

                def _b_oll_cb(ratio: float, msg: str, _i: int = idx, _name: str = item_path.name) -> None:
                    overall = (_i + 0.65 + ratio * 0.33) / total
                    progress_bar.progress(min(max(overall, 0.0), 1.0))
                    status_box.info(f"[{_i + 1}/{total}] {_name} — {msg}（總進度 {overall * 100:.0f}%）")

                try:
                    result = transcribe_media(
                        input_path=item_path,
                        model_name=model_name,
                        device=device,
                        compute_type=compute_type,
                        language=language,
                        initial_prompt=init_prompt,
                        vad_filter=vad_filter,
                        progress_callback=_b_stt_cb,
                    )
                    if enable_ollama and ollama_model:
                        result.proofread_model = ollama_model
                        result.proofread_segments = proofread_with_ollama(
                            result.segments,
                            model=ollama_model,
                            glossary_terms=glossary_terms,
                            max_chars_per_line=max_chars,
                            remove_stutter=remove_stutter,
                            audio_path=result.audio_path,
                            use_dual_ear=use_dual_ear,
                            progress_callback=_b_oll_cb,
                        )
                    bdirs = resolve_batch_subdirs(item_path, create=False, register=True)
                    exported = export_transcript_outputs(
                        result,
                        output_dir=bdirs.transcripts,
                        max_chars_per_line=max_chars,
                        also_save_beside_source=save_beside_source,
                    )
                    srt_disp = (
                        f"{bdirs.batch_key}/transcripts/{exported['srt'].name}"
                        if bdirs.batch_key
                        else exported["srt"].name
                    )
                    rows.append({
                        "檔案": item_path.name,
                        "時長": f"{result.duration_sec:.1f}s",
                        "輸出 SRT": srt_disp,
                        "耗時": f"{time.perf_counter() - t0:.1f}s",
                        "狀態": "✅ 完成",
                    })
                except Exception as exc:
                    rows.append({
                        "檔案": item_path.name,
                        "時長": "-",
                        "輸出 SRT": str(exc),
                        "耗時": f"{time.perf_counter() - t0:.1f}s",
                        "狀態": "❌ 失敗",
                    })

            progress_bar.progress(1.0)
            status_box.success(f"批次轉錄完成（共 {total} 檔）！")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Gather persisted records for currently selected batch items
        batch_records: list[tuple[Path, Path, TranscriptResult]] = []
        for item_path in selected_batch_inputs:
            bd = resolve_batch_subdirs(item_path, create=False, register=False)
            c_stem = _canonical_stem(item_path)
            tr_json: Optional[Path] = None
            for cand_d in ([bd.transcripts, OUTPUTS_DIR] if bd.transcripts != OUTPUTS_DIR else [OUTPUTS_DIR]):
                cand = cand_d / f"{c_stem}_transcript.json"
                if cand.is_file():
                    tr_json = cand
                    break
            if tr_json is not None:
                try:
                    tr_obj = TranscriptResult.model_validate_json(tr_json.read_text(encoding="utf-8"))
                    if tr_obj.proofread_model and tr_obj.proofread_segments and tr_obj.proofread_model not in tr_obj.proofread_variants:
                        tr_obj.proofread_variants[tr_obj.proofread_model] = tr_obj.proofread_segments
                    batch_records.append((item_path, tr_json, tr_obj))
                except Exception:
                    pass

        po_action = st.session_state.pop("_batch_po_action", None)
        if run_batch_proofread_only and batch_records and ollama_model:
            existing_cnt = sum(1 for _, _, tr_o in batch_records if ollama_model in tr_o.proofread_variants)
            if existing_cnt > 0:
                _batch_proofread_confirm_dialog(ollama_model, existing_cnt, len(batch_records))
            else:
                po_action = "all"

        if po_action in ("new_only", "all") and batch_records and ollama_model:
            targets = [
                (ip, tj, tr_o)
                for ip, tj, tr_o in batch_records
                if (po_action == "all" or ollama_model not in tr_o.proofread_variants)
            ]
            if targets:
                progress_bar = st.progress(0.0)
                status_box = st.empty()
                rows = []
                total = len(targets)
                for idx, (item_path, _tr_json, tr_obj) in enumerate(targets):
                    t0 = time.perf_counter()

                    def _bpo_cb(ratio: float, msg: str, _i: int = idx, _name: str = item_path.name) -> None:
                        overall = (_i + ratio * 0.98) / total
                        progress_bar.progress(min(max(overall, 0.0), 1.0))
                        status_box.info(f"[{_i + 1}/{total}] {_name} — {msg}（總進度 {overall * 100:.0f}%）")

                    try:
                        tr_obj.proofread_model = ollama_model
                        tr_obj.proofread_segments = proofread_with_ollama(
                            tr_obj.segments,
                            model=ollama_model,
                            glossary_terms=glossary_terms,
                            max_chars_per_line=max_chars,
                            remove_stutter=remove_stutter,
                            audio_path=tr_obj.audio_path,
                            use_dual_ear=use_dual_ear,
                            progress_callback=_bpo_cb,
                        )
                        exported = export_transcript_outputs(
                            tr_obj,
                            output_dir=_tr_json.parent,
                            max_chars_per_line=max_chars,
                            also_save_beside_source=save_beside_source,
                        )
                        pr_out = exported.get(f"model_srt::{ollama_model}") or exported["srt"]
                        rows.append({
                            "檔案": item_path.name,
                            "校對模型": ollama_model,
                            "輸出字幕": pr_out.name,
                            "耗時": f"{time.perf_counter() - t0:.1f}s",
                            "狀態": "✅ 完成",
                        })
                    except Exception as exc:
                        rows.append({
                            "檔案": item_path.name,
                            "校對模型": ollama_model,
                            "輸出字幕": str(exc),
                            "耗時": f"{time.perf_counter() - t0:.1f}s",
                            "狀態": "❌ 失敗",
                        })

                progress_bar.progress(1.0)
                status_box.success(f"批次本地校對完成（共 {total} 檔）！")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Persistent batch history & quick multi-model comparison view
        refreshed_records: list[tuple[Path, Path, TranscriptResult]] = []
        for item_path in selected_batch_inputs:
            tr_json = OUTPUTS_DIR / f"{_canonical_stem(item_path)}_transcript.json"
            if tr_json.is_file():
                try:
                    tr_obj = TranscriptResult.model_validate_json(tr_json.read_text(encoding="utf-8"))
                    if tr_obj.proofread_model and tr_obj.proofread_segments and tr_obj.proofread_model not in tr_obj.proofread_variants:
                        tr_obj.proofread_variants[tr_obj.proofread_model] = tr_obj.proofread_segments
                    refreshed_records.append((item_path, tr_json, tr_obj))
                except Exception:
                    pass

        if refreshed_records:
            st.divider()
            st.subheader(f"5. 批次執行紀錄（{len(refreshed_records)} / {len(selected_batch_inputs)} 檔已有紀錄）")
            hist_rows = []
            for ip, tj, tr_o in refreshed_records:
                ts = datetime.fromtimestamp(tj.stat().st_mtime).strftime("%m-%d %H:%M")
                models_done = "、".join(tr_o.proofread_variants.keys()) if tr_o.proofread_variants else "（尚未校對）"
                hist_rows.append({
                    "檔案": ip.name,
                    "時長": f"{tr_o.duration_sec:.1f}s",
                    "Whisper 模型": tr_o.model_name,
                    "已校對模型": models_done,
                    "更新時間": ts,
                })
            st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)

            rec_map = {ip.name: (ip, tj, tr_o) for ip, tj, tr_o in refreshed_records}
            picked_name = st.selectbox(
                "選擇檔案檢視多模型字幕對照：",
                options=list(rec_map.keys()),
                key="tab2_batch_preview_file",
            )
            p_ip, _p_tj, p_tr = rec_map[picked_name]
            p_variants = dict(p_tr.proofread_variants)
            if p_variants:
                cmp_models = list(p_variants.keys())[:2]
                aligned_rows = align_subtitle_variants(
                    p_tr.segments,
                    {m: p_variants[m] for m in cmp_models},
                    max_chars=max_chars,
                )
                if aligned_rows:
                    col_cfg: dict[str, object] = {
                        "時間": st.column_config.TextColumn("時間軸", width=118),
                        "原始字幕 (Whisper)": st.column_config.TextColumn("原始字幕 (Whisper)", width="medium"),
                    }
                    for m in cmp_models:
                        col_cfg[m] = st.column_config.TextColumn(f"校對版 ({m})", width="medium")
                    st.dataframe(
                        pd.DataFrame(aligned_rows),
                        use_container_width=True,
                        hide_index=True,
                        height=320,
                        column_config=col_cfg,
                    )
            else:
                st.caption("此檔案尚未執行本地模型校對，顯示原始 Whisper 字幕：")
                raw_wr = split_segments_by_max_chars(p_tr.segments, max_chars=max_chars)
                st.text_area("batch_raw_srt", value=segments_to_srt(raw_wr), height=240, label_visibility="collapsed")
        return

    if run_proofread_only and persisted_tr and ollama_model:
        progress_bar = st.progress(0.0)
        status_box = st.empty()

        def _po_cb(ratio: float, msg: str) -> None:
            pct = min(max(ratio * 0.96, 0.0), 0.96)
            progress_bar.progress(pct)
            status_box.info(f"[階段 1/1 本地校對] {msg}（{pct * 100:.0f}%）")

        t0 = time.perf_counter()
        try:
            persisted_tr.proofread_model = ollama_model
            persisted_tr.proofread_segments = proofread_with_ollama(
                persisted_tr.segments,
                model=ollama_model,
                glossary_terms=glossary_terms,
                max_chars_per_line=max_chars,
                remove_stutter=remove_stutter,
                audio_path=persisted_tr.audio_path,
                use_dual_ear=use_dual_ear,
                progress_callback=_po_cb,
            )
            progress_bar.progress(0.98)
            status_box.info("匯出校對版字幕檔（98%）...")
            exported = export_transcript_outputs(
                persisted_tr,
                max_chars_per_line=max_chars,
                also_save_beside_source=save_beside_source,
            )
            elapsed = time.perf_counter() - t0
            st.session_state["last_transcript"] = persisted_tr
            st.session_state["last_transcript_files"] = exported
            st.session_state["last_transcript_max_chars"] = max_chars
            st.session_state["last_transcript_elapsed"] = elapsed
            progress_bar.progress(1.0)
            status_box.success(f"本地模型（{ollama_model}）校對完成！（耗時 {elapsed:.1f} 秒）")
        except WhisperEngineError as exc:
            status_box.error(f"校對失敗：{exc}")

    if selected_input and run_stt:
        progress_bar = st.progress(0.0)
        status_box = st.empty()
        init_prompt = build_initial_prompt(glossary_terms)

        needs_extract = selected_input.suffix.lower() in VIDEO_EXTENSIONS
        run_oll_step = bool(enable_ollama and ollama_model)
        total_stages = (1 if needs_extract else 0) + 1 + (1 if run_oll_step else 0)
        stt_stage_no = 2 if needs_extract else 1
        oll_stage_no = stt_stage_no + 1

        # Stage weight distribution across 0% -> 100%
        stt_end = 0.65 if run_oll_step else 0.97

        def _stt_progress(ratio: float, msg: str) -> None:
            mapped = min(max(ratio * stt_end, 0.0), stt_end)
            stage_tag = (
                f"[階段 1/{total_stages} 抽音訊]"
                if (needs_extract and ratio < 0.15)
                else f"[階段 {stt_stage_no}/{total_stages} Whisper 辨識]"
            )
            progress_bar.progress(mapped)
            status_box.info(f"{stage_tag} {msg}（{mapped * 100:.0f}%）")

        t0 = time.perf_counter()
        try:
            result = transcribe_media(
                input_path=selected_input,
                model_name=model_name,
                device=device,
                compute_type=compute_type,
                language=language,
                initial_prompt=init_prompt,
                vad_filter=vad_filter,
                progress_callback=_stt_progress,
            )

            if run_oll_step:
                def _oll_progress(ratio: float, msg: str) -> None:
                    mapped = min(max(stt_end + ratio * (0.97 - stt_end), stt_end), 0.97)
                    progress_bar.progress(mapped)
                    status_box.info(
                        f"[階段 {oll_stage_no}/{total_stages} 本地校對] {msg}（{mapped * 100:.0f}%）"
                    )

                result.proofread_model = ollama_model
                result.proofread_segments = proofread_with_ollama(
                    result.segments,
                    model=ollama_model,
                    glossary_terms=glossary_terms,
                    max_chars_per_line=max_chars,
                    remove_stutter=remove_stutter,
                    audio_path=result.audio_path,
                    use_dual_ear=use_dual_ear,
                    progress_callback=_oll_progress,
                )

            progress_bar.progress(0.98)
            status_box.info("匯出字幕檔（98%）...")
            exported = export_transcript_outputs(
                result,
                max_chars_per_line=max_chars,
                also_save_beside_source=save_beside_source,
            )
            elapsed = time.perf_counter() - t0
            st.session_state["last_transcript"] = result
            st.session_state["last_transcript_files"] = exported
            st.session_state["last_transcript_max_chars"] = max_chars
            st.session_state["last_transcript_elapsed"] = elapsed
            progress_bar.progress(1.0)
            status_box.success(f"完成！（總耗時 {elapsed:.1f} 秒）")
        except (WhisperEngineError, FFmpegError, FileNotFoundError) as exc:
            status_box.error(f"執行失敗：{exc}")

    # Prefer in-session fresh result; otherwise auto-restore persisted result from disk
    last_result: Optional[TranscriptResult] = st.session_state.get("last_transcript")
    last_files: dict[str, Path] = st.session_state.get("last_transcript_files", {})
    last_max_chars: int = st.session_state.get("last_transcript_max_chars", max_chars)
    last_elapsed: float = st.session_state.get("last_transcript_elapsed", 0.0)
    restored_caption: Optional[str] = None

    if last_result is None and persisted_tr is not None and persisted_json is not None:
        last_result = persisted_tr
        last_files = persisted_files
        last_max_chars = max_chars
        ts = datetime.fromtimestamp(persisted_json.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        restored_caption = f"📌 已載入上次轉錄成果（{ts}）"

    if last_result:
        st.divider()
        st.subheader("5. 轉錄結果")
        if restored_caption:
            st.caption(restored_caption)

        raw_wrapped = split_segments_by_max_chars(last_result.segments, max_chars=last_max_chars)
        srt_text = segments_to_srt(raw_wrapped)

        elapsed_part = f" ｜ 耗時：**{last_elapsed:.1f}s**" if last_elapsed > 0 else ""
        st.caption(
            f"模型：**{last_result.model_name}** ｜ 語言：**{last_result.language}** ({last_result.language_probability * 100:.0f}%) ｜ "
            f"時長：**{last_result.duration_sec:.1f}s** ｜ 字幕：**{len(raw_wrapped)} 條**{elapsed_part}"
        )

        # Workflow order: Original SRT first, then each local-model proofread SRT (<stem>_<model>.srt)
        raw_srt_path = last_files.get("srt")
        if raw_srt_path and raw_srt_path.exists():
            def _del_raw(_p: Path = raw_srt_path, _j: Optional[Path] = last_files.get("json")) -> None:
                _p.unlink(missing_ok=True)
                if _j and _j.is_file():
                    _j.unlink(missing_ok=True)
                st.session_state.pop("last_transcript", None)
                st.session_state.pop("last_transcript_files", None)

            _render_file_action_row(
                "原始版字幕",
                raw_srt_path,
                _format_size(raw_srt_path.stat().st_size),
                key="tab2_out_srt",
                allow_delete=True,
                on_delete=_del_raw,
            )

        # Gather all proofread variants keyed by model name
        variants: dict[str, list] = dict(last_result.proofread_variants)
        if last_result.proofread_model and last_result.proofread_segments and last_result.proofread_model not in variants:
            variants[last_result.proofread_model] = last_result.proofread_segments

        tr_json_path = last_files.get("json")
        for m_key in variants:
            m_path = last_files.get(f"model_srt::{m_key}")
            if m_path and m_path.exists():
                def _del_variant(_mk: str = m_key, _jp: Optional[Path] = tr_json_path) -> None:
                    if _jp and _jp.is_file():
                        delete_proofread_variant(_jp, _mk)
                    st.session_state.pop("last_transcript", None)
                    st.session_state.pop("last_transcript_files", None)

                _render_file_action_row(
                    f"校對版字幕（{m_key}）",
                    m_path,
                    _format_size(m_path.stat().st_size),
                    key=f"tab2_out_pr_{sanitize_model_tag(m_key)}",
                    allow_delete=True,
                    on_delete=_del_variant,
                )

        # Auto 1 / 2 / 3-column comparison with unified time-aligned scrolling (handles split/deleted lines cleanly)
        variant_keys = list(variants.keys())
        if len(variant_keys) >= 1:
            view_mode = st.radio(
                "檢視模式",
                options=["📊 時間軸同步對照", "📄 純文字 SRT"],
                horizontal=True,
                label_visibility="collapsed",
                key="tab2_preview_view_mode",
            )

            compare_models = variant_keys
            if len(variant_keys) > 2:
                pick_a, pick_b = st.columns(2)
                m_a = pick_a.selectbox("對照模型 A", variant_keys, index=0, key="tab2_ab_m_a")
                m_b = pick_b.selectbox("對照模型 B", variant_keys, index=1, key="tab2_ab_m_b")
                compare_models = [m_a, m_b] if m_a != m_b else [m_a]

            if view_mode.startswith("📊"):
                aligned_rows = align_subtitle_variants(
                    last_result.segments,
                    {m: variants[m] for m in compare_models},
                    max_chars=last_max_chars,
                )
                if aligned_rows:
                    col_cfg: dict[str, object] = {
                        "時間": st.column_config.TextColumn("時間軸", width=118),
                        "原始字幕 (Whisper)": st.column_config.TextColumn("原始字幕 (Whisper)", width="medium"),
                    }
                    for m in compare_models:
                        col_cfg[m] = st.column_config.TextColumn(f"校對版 ({m})", width="medium")
                    st.dataframe(
                        pd.DataFrame(aligned_rows),
                        use_container_width=True,
                        hide_index=True,
                        height=360,
                        column_config=col_cfg,
                    )
            else:
                if len(compare_models) >= 2:
                    m_a, m_b = compare_models[0], compare_models[1]
                    c_raw, c_ma, c_mb = st.columns(3)
                    with c_raw:
                        st.caption("原始版字幕 (Whisper)")
                        st.text_area("raw_srt_3", value=srt_text, height=320, label_visibility="collapsed")
                    with c_ma:
                        st.caption(f"校對版 A ({m_a})")
                        wr_a = split_segments_by_max_chars(variants[m_a], max_chars=last_max_chars)
                        st.text_area("pr_srt_a", value=segments_to_srt(wr_a), height=320, label_visibility="collapsed")
                    with c_mb:
                        st.caption(f"校對版 B ({m_b})")
                        wr_b = split_segments_by_max_chars(variants[m_b], max_chars=last_max_chars)
                        st.text_area("pr_srt_b", value=segments_to_srt(wr_b), height=320, label_visibility="collapsed")
                else:
                    m_only = compare_models[0]
                    pr_wrapped = split_segments_by_max_chars(variants[m_only], max_chars=last_max_chars)
                    c_raw, c_pr = st.columns(2)
                    with c_raw:
                        st.caption("原始版字幕 (Whisper)")
                        st.text_area("raw_srt", value=srt_text, height=300, label_visibility="collapsed")
                    with c_pr:
                        st.caption(f"校對版字幕 ({m_only})")
                        st.text_area(
                            "pr_srt",
                            value=segments_to_srt(pr_wrapped),
                            height=300,
                            label_visibility="collapsed",
                        )
        else:
            st.caption("原始版字幕預覽")
            st.text_area("srt_preview", value=srt_text, height=300, label_visibility="collapsed")


def _guess_original_video_for_proxy(proxy_path: Path, extra_root_dir: str = "") -> str:
    """Match a proxy file back to its original high-res video across manifest, custom root & samples/."""
    # 1. Instant lookup from persistent multi-folder manifest (`workspace/media_manifest.json`)
    from_manifest = lookup_original_for_proxy(proxy_path)
    if from_manifest:
        return from_manifest

    target_stem = _canonical_stem(proxy_path).lower()
    proxy_resolved = proxy_path.resolve()

    # 2. Check optional custom original root folder recursively (covers course/date subfolders)
    if extra_root_dir.strip():
        ext_root = clean_user_path(extra_root_dir)
        if ext_root.is_dir():
            for cand in ext_root.rglob("*"):
                if (
                    cand.is_file()
                    and cand.suffix.lower() in VIDEO_EXTENSIONS
                    and cand.resolve() != proxy_resolved
                    and cand.stem.lower() == target_stem
                ):
                    return str(cand.resolve())

    # 3. Search workspace/samples recursively
    if SAMPLES_DIR.is_dir():
        for cand in SAMPLES_DIR.rglob("*"):
            if (
                cand.is_file()
                and cand.suffix.lower() in VIDEO_EXTENSIONS
                and cand.stem.lower() == target_stem
            ):
                return str(cand.resolve())

    # 4. Fallback: check any external source folders referenced in current session
    extra_dirs: list[Path] = []
    for key in ("tab3_batch_orig_dir", "tab1_batch_dir", "tab2_batch_dir", "style_raw_ext_dir", "style_batch_raw_dir"):
        val = str(st.session_state.get(key, "") or "").strip()
        if val:
            d = clean_user_path(val)
            if d.is_dir():
                extra_dirs.append(d)
    prev_orig = str(st.session_state.get("tab3_orig_video_path", "") or "").strip()
    if prev_orig:
        p_parent = clean_user_path(prev_orig).parent
        if p_parent.is_dir():
            extra_dirs.append(p_parent)

    seen_dirs: set[str] = set()
    for folder in extra_dirs:
        f_key = str(folder.resolve())
        if f_key in seen_dirs:
            continue
        seen_dirs.add(f_key)
        for cand in list_video_files_recursive(folder):
            if cand.resolve() != proxy_resolved and cand.stem.lower() == target_stem:
                return str(cand.resolve())
    return ""


def _render_segments_html_table(segments: list[EditSegment], compact_ab: bool = False) -> None:
    """Render analysis segments as a fixed-width HTML table so '判斷說明' gets full width and wraps cleanly."""
    label_display = {
        "keep_key_technique": "🟢 保留",
        "cut_stutter_repeat": "🔴 可刪",
        "review_uncertain": "🟡 確認",
    }
    w_idx, w_t, w_len, w_lbl = ("28px", "50px", "48px", "68px") if compact_ab else ("36px", "58px", "54px", "74px")
    font_sz = "12.5px" if compact_ab else "13px"
    pad = "6px 6px" if compact_ab else "7px 8px"

    rows_html: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        dur = max(0.0, seg.end_sec - seg.start_sec)
        lbl = html.escape(label_display.get(seg.label, seg.label))
        reason = html.escape(seg.reason)
        bg = "background:rgba(128,128,128,0.05);" if idx % 2 == 0 else ""
        rows_html.append(
            f'<tr style="{bg}border-top:1px solid rgba(128,128,128,0.18);">'
            f'<td style="padding:{pad};text-align:right;font-variant-numeric:tabular-nums;opacity:0.75;">{idx}</td>'
            f'<td style="padding:{pad};text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;">{seg.start_sec:.1f}s</td>'
            f'<td style="padding:{pad};text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;">{seg.end_sec:.1f}s</td>'
            f'<td style="padding:{pad};text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;">{dur:.1f}s</td>'
            f'<td style="padding:{pad};white-space:nowrap;">{lbl}</td>'
            f'<td style="padding:{pad};white-space:normal;word-break:break-word;line-height:1.45;">{reason}</td>'
            f"</tr>"
        )

    table_html = f"""
    <div style="border:1px solid rgba(128,128,128,0.25);border-radius:8px;overflow:hidden;margin-bottom:12px;">
      <table style="width:100%;table-layout:fixed;border-collapse:collapse;font-size:{font_sz};">
        <colgroup>
          <col style="width:{w_idx};">
          <col style="width:{w_t};">
          <col style="width:{w_t};">
          <col style="width:{w_len};">
          <col style="width:{w_lbl};">
          <col style="width:auto;">
        </colgroup>
        <thead>
          <tr style="background:rgba(128,128,128,0.10);text-align:left;">
            <th style="padding:{pad};text-align:right;font-weight:600;">#</th>
            <th style="padding:{pad};text-align:right;font-weight:600;">開始</th>
            <th style="padding:{pad};text-align:right;font-weight:600;">結束</th>
            <th style="padding:{pad};text-align:right;font-weight:600;">長度</th>
            <th style="padding:{pad};font-weight:600;">標籤</th>
            <th style="padding:{pad};font-weight:600;">判斷說明</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)


def _segment_stats(segments: list[EditSegment]) -> dict[str, tuple[int, float]]:
    stats: dict[str, list[float]] = {
        "keep_key_technique": [0, 0.0],
        "cut_stutter_repeat": [0, 0.0],
        "review_uncertain": [0, 0.0],
    }
    for s in segments:
        bucket = stats.setdefault(s.label, [0, 0.0])
        bucket[0] += 1
        bucket[1] += max(0.0, s.end_sec - s.start_sec)
    return {k: (int(v[0]), round(v[1], 1)) for k, v in stats.items()}


_FINAL_SUFFIX_MARKERS: tuple[str, ...] = (
    "f",
    "final",
    "edit",
    "edited",
    "cut",
    "master",
    "out",
    "export",
    "成片",
    "完成",
)


def _guess_subtitle_for_proxy(
    proxy_path: Path,
    extra_dirs: Optional[list[Path]] = None,
) -> Optional[Path]:
    """Match a video file to its exact-stem Module 2 .srt subtitle (preferring newest proofread variant).

    Carefully avoids confusing a raw video `clip.mp4` with its final-edited `clip_F.srt`.
    """
    stem = _canonical_stem(proxy_path)
    stem_l = stem.lower()
    stem_is_final = any(stem_l.endswith(f"_{m}") or stem_l.endswith(f"-{m}") for m in _FINAL_SUFFIX_MARKERS)

    bdirs = resolve_batch_subdirs(proxy_path, create=False, register=False)
    search_dirs: list[Path] = [bdirs.transcripts]
    if OUTPUTS_DIR not in search_dirs:
        search_dirs.append(OUTPUTS_DIR)
    if proxy_path.parent.is_dir() and proxy_path.parent not in search_dirs:
        search_dirs.append(proxy_path.parent)
    for d in extra_dirs or []:
        if d.is_dir() and d not in search_dirs:
            search_dirs.append(d)

    seen_paths: set[str] = set()
    matched: list[Path] = []
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for p in folder.glob("*.srt"):
            rp = str(p.resolve())
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            ps = p.stem
            if ps == stem:
                matched.append(p)
                continue
            if ps.startswith(f"{stem}_"):
                rem = ps[len(stem) + 1 :]
                rem_head = rem.split("_", 1)[0].lower()
                # If this is a raw video (not *_F), do NOT mistakenly grab clip_F.srt or clip_F_gemma4.srt
                if not stem_is_final and rem_head in _FINAL_SUFFIX_MARKERS:
                    continue
                matched.append(p)

    if not matched:
        return None
    matched.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    proofread = [p for p in matched if p.stem != stem]
    return proofread[0] if proofread else matched[0]


def _is_final_video_stem(path: Path) -> bool:
    """Return True if a video's canonical stem carries a conventional final-edit marker (e.g. `_F`, `_final`)."""
    stem_l = _canonical_stem(path).lower()
    return any(
        stem_l.endswith(f"_{m}") or stem_l.endswith(f"-{m}")
        for m in _FINAL_SUFFIX_MARKERS
    )


def _auto_pair_raw_and_final_videos(
    raw_cands: list[Path],
    fin_cands: list[Path],
    same_folder: bool,
) -> list[dict[str, object]]:
    """Auto-pair Raw and Final videos for batch Style Distillation without duplicate/reverse matches."""
    if same_folder:
        raw_pool = sorted([p for p in raw_cands if not _is_final_video_stem(p)], key=lambda p: p.name.lower())
        remaining_finals = sorted([p for p in fin_cands if _is_final_video_stem(p)], key=lambda p: p.name.lower())
    else:
        raw_pool = sorted(list(raw_cands), key=lambda p: p.name.lower())
        remaining_finals = sorted(list(fin_cands), key=lambda p: p.name.lower())

    pairs: list[dict[str, object]] = []
    for raw_p in raw_pool:
        if not remaining_finals:
            break
        matched_fin = _guess_final_video_for_raw(raw_p, remaining_finals)
        if matched_fin is None:
            continue
        remaining_finals = [p for p in remaining_finals if p != matched_fin]
        raw_srt = _guess_subtitle_for_proxy(raw_p)
        fin_srt = _guess_subtitle_for_proxy(matched_fin)
        pairs.append(
            {
                "raw_video": raw_p,
                "final_video": matched_fin,
                "raw_srt": raw_srt,
                "final_srt": fin_srt,
            }
        )
    return pairs


def _pair_has_existing_sample(
    raw_p: Path,
    fin_p: Path,
    samples: list[StyleSampleRecord],
) -> bool:
    """Check whether a (Raw, Final) pair already exists in persisted Stage-A style samples."""
    r_name, f_name = raw_p.name, fin_p.name
    r_stem, f_stem = _canonical_stem(raw_p), _canonical_stem(fin_p)
    for s in samples:
        if s.raw_video_name == r_name and s.final_video_name == f_name:
            return True
        if _canonical_stem(Path(s.raw_video_name)) == r_stem and _canonical_stem(Path(s.final_video_name)) == f_stem:
            return True
    return False


@st.dialog("已有部分風格萃取紀錄")
def _batch_style_confirm_dialog(existing_count: int, total_count: int) -> None:
    st.write(
        f"配對到的 **{total_count}** 組影片中，已有 **{existing_count}** 組完成過風格萃取，請選擇處理方式："
    )
    new_count = total_count - existing_count
    c1, c2, c3 = st.columns(3)
    if c1.button(
        "僅萃取新配對",
        type="primary",
        use_container_width=True,
        disabled=new_count == 0,
        key="dlg_bstyle_new_only",
    ):
        st.session_state["_batch_style_action"] = "new_only"
        st.rerun()
    if c2.button("全部萃取", use_container_width=True, key="dlg_bstyle_all"):
        st.session_state["_batch_style_action"] = "all"
        st.rerun()
    if c3.button("取消", use_container_width=True, key="dlg_bstyle_cancel"):
        st.rerun()


def _guess_final_video_for_raw(raw_video: Path, candidates: list[Path]) -> Optional[Path]:
    """Smartly match a raw video to its corresponding edited final video (supports `_F`, `_final`, prefix & fuzzy)."""
    raw_resolved = raw_video.resolve()
    raw_stem = _canonical_stem(raw_video)
    raw_l = raw_stem.lower()
    # Also strip trailing _raw/_orig if user named raw clips that way
    base_l = re.sub(r"(?:[_-](?:raw|orig|original|src|原片))$", "", raw_l)

    scored: list[tuple[float, float, Path]] = []
    for cand in candidates:
        try:
            if cand.resolve() == raw_resolved:
                continue
        except OSError:
            continue
        c_stem = _canonical_stem(cand)
        c_l = c_stem.lower()
        score = 0.0

        # Priority 1: Exact conventional suffix like `<stem>_F`, `<stem>_final`, `<stem>_成片`
        for marker in _FINAL_SUFFIX_MARKERS:
            if c_l in (f"{raw_l}_{marker}", f"{raw_l}-{marker}", f"{base_l}_{marker}", f"{base_l}-{marker}"):
                score = 100.0
                break
            if c_l.startswith(f"{raw_l}_{marker}_") or c_l.startswith(f"{raw_l}-{marker}-"):
                score = max(score, 95.0)

        # Priority 2: Same prefix (`<stem>_...`)
        if score == 0.0 and (c_l.startswith(f"{raw_l}_") or c_l.startswith(f"{raw_l}-")):
            score = 80.0
        elif score == 0.0 and base_l != raw_l and (c_l.startswith(f"{base_l}_") or c_l.startswith(f"{base_l}-")):
            score = 78.0
        # Priority 3: Substring containment (for names like `2026_lesson01_raw` vs `lesson01_F`)
        elif score == 0.0 and len(base_l) >= 4 and (base_l in c_l or (len(c_l) >= 4 and c_l in base_l)):
            score = 65.0
        # Priority 4: High filename similarity
        elif score == 0.0:
            ratio = SequenceMatcher(None, base_l, c_l).ratio()
            if ratio >= 0.72:
                score = 40.0 + ratio * 20.0

        if score > 0.0:
            try:
                mtime = cand.stat().st_mtime
            except OSError:
                mtime = 0.0
            scored.append((score, mtime, cand))

    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return scored[0][2]


def _render_cost_estimate_box(
    durations_sec: list[float],
    configs: list[tuple[str, str]],
    service_tier: str,
    transcript_chars: int = 0,
    thinking_level: str = "default",
) -> None:
    """Display pre-call token and USD/TWD cost estimation card right above the API execute button."""
    if not durations_sec or not configs:
        return

    total_in_low = 0
    total_in_high = 0
    total_out_low = 0
    total_out_high = 0
    total_std_mid = 0.0
    total_eff_low = 0.0
    total_eff_high = 0.0
    total_eff_mid = 0.0
    notes: list[str] = []

    for model_name, mode_name in configs:
        est = estimate_analysis_cost(
            durations_sec=durations_sec,
            model=model_name,
            mode=mode_name,  # type: ignore[arg-type]
            service_tier=service_tier,  # type: ignore[arg-type]
            transcript_chars=transcript_chars,
            thinking_level=thinking_level,  # type: ignore[arg-type]
        )
        total_in_low += int(est["input_tokens_low"])
        total_in_high += int(est["input_tokens_high"])
        total_out_low += int(est.get("output_tokens_low", est["output_tokens_est"]))
        total_out_high += int(est.get("output_tokens_high", est["output_tokens_est"]))
        total_std_mid += float(est["standard_usd_mid"])
        total_eff_low += float(est["effective_usd_low"])
        total_eff_high += float(est["effective_usd_high"])
        total_eff_mid += float(est["effective_usd_mid"])
        note = str(est["pricing_note"])
        if note:
            notes.append(f"`{model_name}`：{note}")

    total_min = sum(durations_sec) / 60.0
    tier_badge = "Flex 半價模式（-50%）" if service_tier == "flex" else "Standard 即時模式"
    twd_low = total_eff_low * USD_TO_TWD
    twd_high = total_eff_high * USD_TO_TWD
    twd_mid = total_eff_mid * USD_TO_TWD
    twd_saved = (total_std_mid - total_eff_mid) * USD_TO_TWD

    with st.container(border=True):
        st.markdown(
            f"**💰 呼叫前 Token 與花費預估**（共 **{len(durations_sec)}** 支影片、總長 **{total_min:.1f} 分鐘**｜{tier_badge}）"
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("預估輸入 Tokens", f"{total_in_low:,} ~ {total_in_high:,}")
        c2.metric("預估輸出（含思考）", f"{total_out_low:,} ~ {total_out_high:,}")
        c3.metric(
            "預估花費 (NT$)",
            f"NT${twd_mid:.2f}",
            delta=f"省 NT${twd_saved:.2f}" if service_tier == "flex" else f"區間 NT${twd_low:.2f} ~ {twd_high:.2f}",
            delta_color="normal" if service_tier == "flex" else "off",
            help=f"約 ${total_eff_mid:.4f} USD（匯率 {USD_TO_TWD}；實際用量會依影片動作密度與思考輪數浮動）",
        )
        if notes:
            st.caption("計費說明：" + " ｜ ".join(dict.fromkeys(notes)) + "（若在免費額度內則實際為 NT$0）")


def _render_analysis_run_card(
    run: AnalysisRun,
    key_prefix: str,
    title: str = "",
    compact_ab: bool = False,
) -> None:
    stats = _segment_stats(run.segments)
    keep_n, keep_s = stats["keep_key_technique"]
    cut_n, cut_s = stats["cut_stutter_repeat"]
    rev_n, rev_s = stats["review_uncertain"]
    total_tok = run.token_usage.get("total_token_count", 0)
    est_cost = compute_run_cost_usd(run)
    cost_str = f"NT${est_cost * USD_TO_TWD:.2f}" if est_cost else "NT$0.00"

    if compact_ab:
        perf_html = (
            f"{run.elapsed_sec:.2f}s / {total_tok:,} tok / {cost_str}"
            if total_tok
            else f"{run.elapsed_sec:.2f}s"
        )
    else:
        perf_html = (
            f"耗時：{run.elapsed_sec:.2f}s ｜ 用量：{total_tok:,} tok / {cost_str}"
            if total_tok
            else f"耗時：{run.elapsed_sec:.2f}s"
        )

    # Header bar with performance & token/cost aligned neatly on the right
    if title:
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:baseline;
                        flex-wrap:wrap;gap:8px;margin:4px 0 8px 0;">
              <div style="font-size:1.05rem;font-weight:600;">{title}</div>
              <div style="font-size:0.84rem;opacity:0.78;white-space:nowrap;">{html.escape(perf_html)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Single-row 3-column stats bar (Keep / Cut / Review)
    st.markdown(
        f"""
        <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-bottom:10px;">
          <div style="padding:7px 10px;border:1px solid rgba(34,197,94,0.35);border-radius:8px;">
            <div style="opacity:0.75;font-size:12px;">🟢 保留重點</div>
            <div style="font-weight:600;font-size:14px;">{keep_n} 段（{keep_s}s）</div>
          </div>
          <div style="padding:7px 10px;border:1px solid rgba(239,68,68,0.35);border-radius:8px;">
            <div style="opacity:0.75;font-size:12px;">🔴 口吃可刪</div>
            <div style="font-weight:600;font-size:14px;">{cut_n} 段（{cut_s}s）</div>
          </div>
          <div style="padding:7px 10px;border:1px solid rgba(234,179,8,0.40);border-radius:8px;">
            <div style="opacity:0.75;font-size:12px;">🟡 待確認</div>
            <div style="font-weight:600;font-size:14px;">{rev_n} 段（{rev_s}s）</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Fixed-height summary box in A/B mode so left & right tables stay horizontally aligned
    summary_text = html.escape(run.summary) if run.summary else "（無摘要）"
    box_height = "height:108px;overflow-y:auto;" if compact_ab else ""
    st.markdown(
        f"""
        <div style="padding:10px 12px;border-radius:8px;background:rgba(59,130,246,0.10);
                    border-left:3px solid #3b82f6;font-size:13.5px;line-height:1.5;
                    margin-bottom:10px;{box_height}">
          <strong>AI 總結：</strong>{summary_text}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if run.segments:
        _render_segments_html_table(run.segments, compact_ab=compact_ab)
    else:
        st.warning("此分析結果未回傳任何片段。")

    # Direct Premiere Pro XML export section
    cut_option_map: dict[str, AutoCutMode] = {
        "無": "none",
        "🟢 僅保留": "green",
        "🟢+🟡": "green_yellow",
    }
    ex_col1, ex_col2 = st.columns([1.7, 1.1], vertical_alignment="bottom")
    with ex_col1:
        cut_choice = st.segmented_control(
            "粗剪軌",
            options=["無", "🟢 僅保留", "🟢+🟡"],
            default="無",
            help="無：僅匯出原片標記軌｜🟢 僅保留：串接綠色重點｜🟢+🟡：串接綠色＋黃色待確認",
            key=f"{key_prefix}_cut_mode",
        )
        auto_cut_mode: AutoCutMode = cut_option_map.get(str(cut_choice or "無"), "none")
    with ex_col2:
        do_export = st.button(
            "🎬 匯出 Premiere XML",
            type="primary",
            use_container_width=True,
            key=f"{key_prefix}_export_xml",
        )
    norm_audio = st.checkbox(
        "🔊 自動音量正規化（-16 LUFS＋防爆音壓峰）",
        value=True,
        help="以 EBU R128 計算人聲增益，並針對零星爆音自動加入壓峰關鍵幀（-1.5 dBFS 上限），避免單點爆音限制整體音量。",
        key=f"{key_prefix}_norm_audio",
    )

    xml_state_key = f"exported_xml_{key_prefix}"
    xml_meta_key = f"exported_xml_meta_{key_prefix}"
    if do_export:
        try:
            with st.spinner("正在計算音量正規化並產生 XML..." if norm_audio else "正在產生 XML..."):
                norm_plan = (
                    analyze_audio_normalization(run.original_video_path)
                    if norm_audio
                    else None
                )
                stem = Path(run.original_video_path).stem
                bdirs = resolve_batch_subdirs(run.original_video_path or run.proxy_video_path, create=False, register=True)
                bdirs.xml.mkdir(parents=True, exist_ok=True)
                out_xml = bdirs.xml / f"{stem}_{run.run_id}.xml"
                xml_path = export_premiere_xml(
                    original_video_path=run.original_video_path,
                    segments=run.segments,
                    output_path=out_xml,
                    auto_cut_mode=auto_cut_mode,
                    model_name=run.model,
                    audio_norm_plan=norm_plan,
                )
            st.session_state[xml_state_key] = xml_path
            st.session_state[xml_meta_key] = norm_plan.summary_text if norm_plan else ""
            if norm_plan:
                st.toast(f"XML 匯出完成｜音量 {norm_plan.summary_text}", icon="🎬")
        except Exception as exc:
            st.error(f"XML 匯出失敗：{exc}")

    exported_xml: Optional[Path] = st.session_state.get(xml_state_key)
    if exported_xml is None:
        stem = Path(run.original_video_path).stem
        bdirs = resolve_batch_subdirs(run.original_video_path or run.proxy_video_path, create=False, register=False)
        xml_search = [bdirs.xml] + ([OUTPUTS_DIR] if bdirs.xml != OUTPUTS_DIR else [])
        for xdir in xml_search:
            for cand_xml in (
                xdir / f"{stem}_{run.run_id}.xml",
                xdir / f"{stem}_premiere.xml",
            ):
                if cand_xml.is_file():
                    exported_xml = cand_xml
                    break
            if exported_xml is not None:
                break
    if exported_xml and exported_xml.exists():
        norm_meta = str(st.session_state.get(xml_meta_key, "") or "")
        size_str = _format_size(exported_xml.stat().st_size)
        row_meta = f"{size_str}｜🔊 {norm_meta}" if norm_meta else size_str
        _render_file_action_row(
            "Premiere XML",
            exported_xml,
            row_meta,
            key=f"{key_prefix}_xml_open",
        )


def _get_existing_analysis_models_for_video(
    orig_or_proxy_path: str | Path,
) -> list[tuple[str, str]]:
    """Return distinct (model, mode) pairs that already have saved analysis JSON for this video."""
    stem = _canonical_stem(Path(orig_or_proxy_path))
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for fpath in list_analysis_run_files():
        if not fpath.name.startswith(f"{stem}_analysis_"):
            continue
        try:
            r = load_analysis_run(fpath)
            pair = (r.model, r.mode)
            if pair not in seen:
                seen.add(pair)
                found.append(pair)
        except Exception:
            continue
    return found


def _has_existing_analysis_for_item(orig_path: str, model: str, mode: str) -> bool:
    """Return True if workspace/outputs already has an analysis JSON for (stem, model, mode)."""
    return (model, mode) in _get_existing_analysis_models_for_video(orig_path)


@st.dialog("⚠️ 確認啟動批次分析")
def _batch_gemini_confirm_dialog(
    model_name: str,
    mode_name: str,
    service_tier: str,
    use_background: bool,
    existing_count: int,
    total_count: int,
    total_min: float,
    all_twd_mid: float,
    all_twd_low: float,
    all_twd_high: float,
    new_twd_mid: float,
    max_concurrency: int = 1,
    exec_mode_override: str = "",
) -> None:
    del all_twd_low, all_twd_high
    is_cloud_batch = exec_mode_override == "cloud_batch"
    tier_lbl = "Batch" if is_cloud_batch else ("Flex" if service_tier == "flex" else "Standard")
    eff_conc = max(1, min(int(max_concurrency), total_count))
    if is_cloud_batch:
        exec_lbl = "雲端 Batch（送出後可關機）"
    elif use_background and eff_conc > 1:
        exec_lbl = f"背景執行（{eff_conc} 路並行）"
    elif use_background:
        exec_lbl = "背景執行"
    else:
        exec_lbl = "前台執行"
    new_count = total_count - existing_count

    st.warning("此操作將呼叫付費 Gemini API，送出後即開始計費，請確認以下資訊：")
    st.markdown(
        f"- **執行方式**：{exec_lbl}\n"
        f"- **模型與計費**：`{model_name}` ｜ `{mode_name}` ｜ **{tier_lbl}**\n"
        f"- **影片數量**：共 **{total_count}** 支（{total_min:.1f} 分）"
        + (f"｜新 {new_count}／舊 {existing_count}" if existing_count > 0 else "")
        + f"\n- **預估花費**：約 **NT${all_twd_mid:.2f}**"
        + (f"（僅新影片約 **NT${new_twd_mid:.2f}**）" if (existing_count > 0 and new_count > 0) else "")
    )

    if existing_count > 0:
        c1, c2, c3 = st.columns(3)
        if c1.button(
            "僅分析新影片",
            type="primary",
            use_container_width=True,
            disabled=new_count == 0,
            key="dlg_bgem_new_only",
        ):
            st.session_state["_batch_gem_action"] = "new_only"
            st.rerun()
        if c2.button("全部重跑", use_container_width=True, key="dlg_bgem_all"):
            st.session_state["_batch_gem_action"] = "all"
            st.rerun()
        if c3.button("取消", use_container_width=True, key="dlg_bgem_cancel"):
            st.rerun()
    else:
        c1, c2 = st.columns(2)
        if c1.button("確認", type="primary", use_container_width=True, key="dlg_bgem_confirm_bg"):
            st.session_state["_batch_gem_action"] = "all"
            st.rerun()
        if c2.button("取消", use_container_width=True, key="dlg_bgem_cancel"):
            st.rerun()


def _render_batch_job_table(state) -> None:
    status_icons = {
        "pending": "⏳ 等待",
        "running": "🔄 分析中",
        "done": "✅ 完成",
        "error": "❌ 失敗",
        "skipped": "⏭️ 略過",
    }
    now_dt = datetime.now()
    rows = []
    for it in state.items:
        st_lbl = status_icons.get(it.status, it.status)
        if it.status == "running" and getattr(it, "started_at", ""):
            try:
                el_s = max(0, int((now_dt - datetime.fromisoformat(it.started_at)).total_seconds()))
                em, es = divmod(el_s, 60)
                st_lbl = f"🔄 {em:02d}:{es:02d}"
            except Exception:
                pass
        rows.append(
            {
                "影片": it.video_name,
                "狀態": st_lbl,
                "說明": it.message,
                "標記數": str(it.segments_count) if it.status == "done" else "-",
                "Tokens": f"{it.tokens:,}" if it.tokens else "-",
                "花費": f"NT${it.cost_twd:.2f}" if it.status == "done" else "-",
                "輸出 XML": it.xml_name,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


@st.fragment(run_every="2s")
def _render_live_batch_monitor() -> None:
    state = get_batch_state()
    if state is None:
        return
    if state.status != "running":
        st.rerun(scope="app")
        return

    tier_lbl = "Flex" if state.service_tier == "flex" else "Standard"
    conc_lbl = f"｜{state.max_concurrency} 路並行" if state.max_concurrency > 1 else ""
    with st.container(border=True):
        hc1, hc2 = st.columns([3.2, 1.1], vertical_alignment="center")
        hc1.markdown(
            f"**🔄 背景批次分析執行中**（`{state.model}`｜`{state.mode}`｜{tier_lbl}{conc_lbl}｜"
            f"已完成 **{state.completed_count}/{state.total}** 支）"
        )
        if hc2.button(
            "⏹️ 停止剩餘排程",
            disabled=state.stop_requested,
            use_container_width=True,
            help="等待目前進行中的影片完成存檔後即停止，未開始的自動略過。",
            key="tab3_bg_stop_btn",
        ):
            request_stop_batch()
            st.rerun()
        st.caption("🛡️ 伺服器背景執行中（已鎖定自動關機與系統休眠），可安心切換分頁、重整或關閉視窗後再回來查看。")
        st.progress(min(max(state.overall_progress, 0.0), 1.0))
        elapsed_suffix = ""
        if state.started_at:
            try:
                el_s = max(0, int((datetime.now() - datetime.fromisoformat(state.started_at)).total_seconds()))
                em, es = divmod(el_s, 60)
                flex_hint = "｜Flex 雲端排程期間無即時百分比" if state.service_tier == "flex" else ""
                elapsed_suffix = f"（總耗時 {em:02d}:{es:02d}{flex_hint}）"
            except Exception:
                pass
        st.info((state.current_message or "執行中...") + elapsed_suffix)
        _render_batch_job_table(state)


def _render_cloud_batch_inbox(key_prefix: str, gem_ready: bool) -> None:
    """Reusable Cloud Batch receiver panel showing all submitted `batches/...` jobs and 1-click collection."""
    store = load_cloud_batch_store()
    st.subheader("📬 Gemini 雲端 Batch 接收視窗")
    if not store.jobs:
        st.caption("目前尚無已送出的雲端 Batch 任務。送出任務後可關閉網頁或關機，稍後回到此視窗點「檢查並領取結果」。")
        return

    uncollected = [
        j for j in store.jobs
        if (j.state in ACTIVE_BATCH_STATES or (j.state in DONE_SUCCESS_STATES and not j.results_downloaded))
    ]
    top_c1, top_c2 = st.columns([2.6, 1.4], vertical_alignment="center")
    top_c1.caption(
        f"共 **{len(store.jobs)}** 筆雲端任務（待檢視／領取 **{len(uncollected)}** 筆）"
    )
    if top_c2.button(
        "🔄 全部檢查進度並領取",
        type="primary" if uncollected else "secondary",
        use_container_width=True,
        disabled=not (gem_ready and uncollected),
        key=f"{key_prefix}_cb_refresh_all",
    ):
        with st.spinner("正在查詢雲端 Batch 進度並領取已完成結果..."):
            ok_collect = 0
            for j in uncollected:
                try:
                    updated = refresh_and_collect_cloud_batch_job(j.job_name)
                    if updated.results_downloaded:
                        ok_collect += 1
                except Exception as exc:
                    st.error(f"查詢 {j.display_name} 失敗：{exc}")
            if ok_collect:
                st.toast(f"已領取 {ok_collect} 批雲端結果並匯出 XML！", icon="📦")
            else:
                st.toast("已更新雲端排程狀態（尚在運算中，請稍後再檢查）。", icon="⏳")
        st.rerun()

    state_labels = {
        "JOB_STATE_QUEUED": "⏳ 雲端排隊中",
        "JOB_STATE_PENDING": "⏳ 雲端排隊中",
        "JOB_STATE_RUNNING": "🔄 雲端運算中",
        "JOB_STATE_SUCCEEDED": "✅ 雲端已完成",
        "JOB_STATE_PARTIALLY_SUCCEEDED": "⚠️ 部分完成",
        "JOB_STATE_FAILED": "❌ 失敗",
        "JOB_STATE_CANCELLED": "🛑 已取消",
        "JOB_STATE_EXPIRED": "⌛ 已過期",
    }

    for idx, job in enumerate(store.jobs):
        st_txt = (
            "📦 已領取完畢"
            if job.results_downloaded
            else state_labels.get(job.state, job.state)
        )
        hdr = (
            f"{st_txt}｜{job.display_name}（`{short_model_tag(job.model)}`｜{len(job.items)} 支｜"
            f"送出：{job.created_at[:16]}）"
        )
        with st.expander(hdr, expanded=(idx == 0 and not job.results_downloaded)):
            st.caption(
                f"模式：`{job.mode}` ｜ 最後更新：{job.updated_at[:16]}"
                + (" ｜ 遠端暫存檔已清理" if job.remote_files_cleaned else "")
            )
            if job.error_message:
                st.error(f"雲端訊息：{job.error_message}")

            ac1, ac2, ac3, ac4 = st.columns([1.5, 1.1, 1.0, 0.9])
            if not job.results_downloaded and job.state not in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
                if ac1.button(
                    "🔄 檢查進度／領取結果",
                    type="primary",
                    use_container_width=True,
                    disabled=not gem_ready,
                    key=f"{key_prefix}_cb_poll_{job.job_name}",
                ):
                    pbar = st.progress(0.0)
                    sbox = st.empty()

                    def _cb_poll(r: float, m: str) -> None:
                        pbar.progress(min(max(r, 0.0), 1.0))
                        sbox.info(m)

                    try:
                        updated = refresh_and_collect_cloud_batch_job(job.job_name, progress_callback=_cb_poll)
                        if updated.results_downloaded:
                            st.toast(f"已領取 {updated.display_name} 全部結果並匯出 XML！", icon="📦")
                        else:
                            st.toast(f"目前狀態：{state_labels.get(updated.state, updated.state)}", icon="⏳")
                        st.rerun()
                    except Exception as exc:
                        sbox.error(f"領取失敗：{exc}")
            else:
                ac1.button("📦 已領取", disabled=True, use_container_width=True, key=f"{key_prefix}_cb_done_{job.job_name}")

            batch_xml_dirs = {
                resolve_batch_subdirs(it.original_path or it.proxy_path, create=False, register=False).xml
                for it in job.items
            }
            existing_xml_dirs = [d for d in batch_xml_dirs if d.is_dir()]
            if len(existing_xml_dirs) == 1:
                open_target_dir = existing_xml_dirs[0]
                dir_btn_label = f"📁 {open_target_dir.parent.name}/xml" if open_target_dir != OUTPUTS_DIR else "📁 outputs 資料夾"
            elif len(existing_xml_dirs) > 1:
                open_target_dir = BATCHES_DIR
                dir_btn_label = "📁 batches 資料夾"
            else:
                open_target_dir = OUTPUTS_DIR
                dir_btn_label = "📁 outputs 資料夾"
            if ac2.button(dir_btn_label, use_container_width=True, key=f"{key_prefix}_cb_dir_{job.job_name}"):
                _open_local_file(open_target_dir)

            if job.state in ACTIVE_BATCH_STATES:
                if ac3.button("🛑 取消任務", use_container_width=True, disabled=not gem_ready, key=f"{key_prefix}_cb_cancel_{job.job_name}"):
                    try:
                        cancel_cloud_batch_job(job.job_name)
                        st.toast("已取消雲端任務並清理遠端暫存檔", icon="🛑")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"取消失敗：{exc}")

            with ac4.popover("🗑️ 移除", use_container_width=True):
                if st.button("確認移除紀錄", type="primary", use_container_width=True, key=f"{key_prefix}_cb_del_{job.job_name}"):
                    delete_cloud_batch_record(job.job_name)
                    st.rerun()

            rows = []
            for it in job.items:
                it_st = {"queued": "⏳ 雲端排程中", "done": "✅ 已領取", "error": "❌ 失敗"}.get(it.status, it.status)
                rows.append(
                    {
                        "代理影片": it.video_name,
                        "配對原片": Path(it.original_path).name,
                        "狀態": it_st if not it.error_msg else f"❌ {it.error_msg[:40]}",
                        "標記數": str(it.segments_count) if it.status == "done" else "-",
                        "Tokens": f"{it.tokens:,}" if it.tokens else "-",
                        "花費": f"NT${it.cost_twd:.2f}" if it.status == "done" else "-",
                        "輸出 XML": it.xml_name,
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_tab3_gemini(env_status: dict[str, dict[str, object]]) -> None:
    gem_ready = bool(env_status["gemini"]["ready"])
    if not gem_ready:
        st.warning(
            "尚未偵測到有效的 `GEMINI_API_KEY`。請將 `.env.example` 複製為 `.env` 並填入你的 API Key，"
            "再點擊側邊欄「重新檢測狀態」即可執行分析。"
        )

    mode_labels = {
        "agentic": "Agentic 原生動態讀取（按需細看，長片最省 Token）",
        "static_1fps": "Static 1 FPS（均勻掃描，費用穩定可預期）",
        "static_2fps_reasoning": "Static 2 FPS＋深度推理（高細節，耗較多 Token）",
    }

    tab3_workflow = st.radio(
        "作業模式",
        options=["單一影片", "多檔批次"],
        horizontal=True,
        key="tab3_workflow_mode",
    )

    proxies = _list_all_proxies()

    selected_proxy: Optional[Path] = None
    orig_path_str = ""
    transcript_text = ""
    batch_items: list[tuple[Path, str, Optional[Path]]] = []

    if tab3_workflow == "單一影片":
        st.subheader("1. 選取代理影片與原片絕對路徑")
        col_proxy, col_orig = st.columns(2)
        with col_proxy:
            if proxies:
                selected_proxy = st.selectbox(
                    f"選擇代理影片（共 {len(proxies)} 檔）",
                    options=proxies,
                    format_func=_format_media_with_batch,
                    key="tab3_proxy_select",
                )
            else:
                st.info(f"`{PROXIES_DIR}` 內尚無代理影片，請先於「FFmpeg 轉檔器」產生 Proxy。")
                manual_proxy = st.text_input("或直接貼上代理影片絕對路徑", key="tab3_manual_proxy")
                if manual_proxy.strip():
                    cand = clean_user_path(manual_proxy)
                    if cand.is_file():
                        selected_proxy = cand.resolve()

        srt_files = _list_all_srts()
        tr_options = ["（不附加逐字稿）"] + [str(p) for p in srt_files]

        proxy_sig = str(selected_proxy.resolve()) if selected_proxy else ""
        guessed_orig = _guess_original_video_for_proxy(selected_proxy) if selected_proxy else ""
        default_tr = _guess_subtitle_for_proxy(selected_proxy) if selected_proxy else None
        if st.session_state.get("_tab3_last_proxy_sig") != proxy_sig:
            st.session_state["_tab3_last_proxy_sig"] = proxy_sig
            st.session_state["tab3_orig_video_path"] = guessed_orig
            st.session_state["tab3_transcript_select"] = (
                str(default_tr) if (default_tr and str(default_tr) in tr_options) else tr_options[0]
            )
        elif st.session_state.get("tab3_transcript_select") not in tr_options:
            st.session_state["tab3_transcript_select"] = (
                str(default_tr) if (default_tr and str(default_tr) in tr_options) else tr_options[0]
            )

        is_auto_orig = bool(
            guessed_orig
            and str(st.session_state.get("tab3_orig_video_path", "")).strip() == guessed_orig
        )
        orig_label = (
            "對應的本機原始高畫質影片絕對路徑　✨ 已自動配對"
            if is_auto_orig
            else "對應的本機原始高畫質影片絕對路徑（寫入 Premiere XML 用）"
        )
        with col_orig:
            orig_path_str = st.text_input(
                orig_label,
                placeholder=r"例如：D:\Video_Craftsman\workspace\samples\lesson.mp4",
                key="tab3_orig_video_path",
            )
            if orig_path_str.strip() and not clean_user_path(orig_path_str).is_file():
                st.warning("提醒：此原片路徑目前在本機找不到，匯出 XML 前請確認路徑正確。")

        st.divider()
        criteria_tip = html.escape(
            "• 系統固定產出：Gemini 會依時間軸輸出「整片摘要」與每個區段的「三色標籤（綠保留／紅可刪／黃確認）＋中文判斷理由」，供匯出 Premiere XML。\n"
            "• 下方欄位作用：只需用自然語言定義你希望如何分類（不需寫英文欄位名或格式語法），後端會自動隔離成純判斷條件並與風格萃取器無縫對接。",
            quote=True,
        )
        st.markdown(
            f'<div class="vc-info-hdr">2. 附加逐字稿與剪輯規則'
            f'<span class="vc-help-dot" title="{criteria_tip}">ⓘ</span></div>',
            unsafe_allow_html=True,
        )

        # Pre-check format of currently selected subtitle so any error badge renders right beside title
        cur_tr_key = st.session_state.get("tab3_transcript_select", tr_options[0])
        tr_format_error = False
        if isinstance(cur_tr_key, str) and not cur_tr_key.startswith("（") and Path(cur_tr_key).is_file():
            preview_txt = Path(cur_tr_key).read_text(encoding="utf-8", errors="replace")
            tr_format_error = not _is_valid_subtitle_file(preview_txt)

        tr_label = "附加逐字稿" + ("　⚠️ 格式不符（缺少有效時間戳）" if tr_format_error else "")
        transcript_choice = st.selectbox(
            tr_label,
            options=tr_options,
            format_func=lambda x: x if x.startswith("（") else _format_media_with_batch(Path(x), include_size=False),
            key="tab3_transcript_select",
        )
        if not transcript_choice.startswith("（") and Path(transcript_choice).is_file():
            transcript_text = _load_transcript_for_gemini(Path(transcript_choice))

        editing_criteria = _render_criteria_slots("tab3_single")
    else:
        st.subheader("1. 批次選取代理影片（自動配對原片與逐字稿）")
        if not proxies:
            st.info(f"`{PROXIES_DIR}` 內尚無代理影片，請先於「FFmpeg 轉檔器」批次產生 Proxy。")
        else:
            orig_root_dir = _render_folder_picker_row(
                label="高畫質原片根資料夾（選填，遞迴掃描所有課程／日期子資料夾配對 Premiere XML）",
                input_key="tab3_batch_orig_dir",
                default_value="",
                placeholder="若原片不在 workspace/samples/，點右側「📂 瀏覽」選取母資料夾自動配對",
                show_rescan=False,
            )
            if orig_root_dir.strip():
                idx_sig = f"indexed::{orig_root_dir.strip()}"
                if st.session_state.get("_tab3_orig_dir_indexed") != idx_sig:
                    n_added = register_folder_originals(orig_root_dir, recursive=True)
                    st.session_state["_tab3_orig_dir_indexed"] = idx_sig
                    if n_added > 0:
                        st.toast(f"已索引 {n_added} 支原片路徑供 XML 配對", icon="📂")

            chosen_proxies = st.multiselect(
                f"選擇要批次分析的代理影片（共 {len(proxies)} 檔，預設全選，可點 × 移除）：",
                options=proxies,
                default=proxies,
                format_func=_format_media_with_batch,
                key="tab3_batch_proxies",
            )
            auto_attach_tr = st.checkbox("自動附加對應字幕 .srt", value=True, key="tab3_batch_tr")
            cur_sel_model = str(st.session_state.get("tab3_model_a", GEMINI_MODEL_OPTIONS[0]))
            cur_sel_mode = str(st.session_state.get("tab3_mode_a", "agentic"))
            preview_rows = []
            unmatched_orig_cnt = 0
            for pp in chosen_proxies:
                matched_orig = _guess_original_video_for_proxy(pp, extra_root_dir=orig_root_dir)
                if not matched_orig:
                    unmatched_orig_cnt += 1
                orig_match = matched_orig or str(pp)
                tr_match = _guess_subtitle_for_proxy(pp) if auto_attach_tr else None
                batch_items.append((pp, orig_match, tr_match))

                prev_models = _get_existing_analysis_models_for_video(orig_match)
                if not prev_models:
                    exec_status = "🆕 尚未分析"
                else:
                    tags = list(dict.fromkeys(short_model_tag(m) for m, _ in prev_models))
                    tag_str = "、".join(tags)
                    if (cur_sel_model, cur_sel_mode) in prev_models:
                        exec_status = f"✅ 已分析（{tag_str}）"
                    else:
                        exec_status = f"📝 其他（{tag_str}）"

                orig_disp = (
                    f"{Path(matched_orig).parent.name}/{Path(matched_orig).name}"
                    if matched_orig
                    else "⚠️ 未找到原片（暫用 Proxy）"
                )
                preview_rows.append({
                    "代理影片": pp.name,
                    "配對原片": orig_disp,
                    "配對字幕": tr_match.name if tr_match else "（無）",
                    "執行狀況": exec_status,
                })
            if preview_rows:
                st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)
            if unmatched_orig_cnt > 0:
                st.caption(
                    f"💡 有 {unmatched_orig_cnt} 支尚未配對到高畫質原片；請於上方「高畫質原片根資料夾」點「📂 瀏覽」選取存放原片的母資料夾即可自動配對。"
                )

        criteria_tip = html.escape(
            "• 系統固定產出：每支影片皆依時間軸輸出「三色標籤（綠保留／紅可刪／黃確認）＋中文判斷理由」。\n"
            "• 下方欄位僅定義分類準則，與風格萃取器 1 對 1 對應，確保批次風格一致。",
            quote=True,
        )
        st.markdown(
            f'<div class="vc-info-hdr">2. 批次共用剪輯規則'
            f'<span class="vc-help-dot" title="{criteria_tip}">ⓘ</span></div>',
            unsafe_allow_html=True,
        )
        editing_criteria = _render_criteria_slots("tab3_batch")

    st.divider()
    st.subheader("3. AI 分析設定")

    enable_ab = False
    model_b = GEMINI_MODEL_OPTIONS[1]
    mode_b = "static_1fps"
    auto_export_xml = True
    batch_cut_mode: AutoCutMode = "none"
    batch_norm_audio = True
    batch_concurrency = 3

    a_col1, a_col2, a_col3 = st.columns([1.3, 1.5, 1.2], vertical_alignment="bottom")
    with a_col1:
        model_a = st.selectbox(
            "主要模型" + ("（方案 A）" if tab3_workflow.startswith("單一") else ""),
            options=GEMINI_MODEL_OPTIONS,
            index=0,
            help="預設 gemini-3.8-flash（目前特價）；小任務可改選 gemini-3.5-flash-lite。",
            key="tab3_model_a",
        )
    with a_col2:
        mode_a = st.selectbox(
            "影片處理模式" + ("（方案 A）" if tab3_workflow.startswith("單一") else ""),
            options=["agentic", "static_1fps", "static_2fps_reasoning"],
            index=0,
            format_func=lambda m: mode_labels[m],
            key="tab3_mode_a",
        )
    with a_col3:
        use_flex = st.checkbox(
            "⚡ Flex 省錢模式（50% off）",
            value=(not tab3_workflow.startswith("單一")),
            help="使用 Gemini Flex 計費層（直接半價，延遲約 1～15 分鐘）。",
            key="tab3_use_flex",
        )
        service_tier = "flex" if use_flex else "standard"
        if tab3_workflow.startswith("單一"):
            enable_ab = st.checkbox(
                "啟用 A/B 雙組對照測試",
                value=False,
                help="共用單次影片上傳，同時執行方案 A 與 B。",
                key="tab3_enable_ab",
            )
        else:
            auto_export_xml = st.checkbox("完成後自動匯出 Premiere XML", value=True, key="tab3_batch_xml")

    if tab3_workflow.startswith("單一"):
        if enable_ab:
            b_col1, b_col2 = st.columns(2)
            with b_col1:
                model_b = st.selectbox(
                    "模型（方案 B）",
                    options=GEMINI_MODEL_OPTIONS,
                    index=1,
                    key="tab3_model_b",
                )
            with b_col2:
                mode_b = st.selectbox(
                    "影片處理模式（方案 B）",
                    options=["agentic", "static_1fps", "static_2fps_reasoning"],
                    index=1,
                    format_func=lambda m: mode_labels[m],
                    key="tab3_mode_b",
                )
    else:
        bx1, bx2, bx3 = st.columns([1.3, 0.9, 1.5], vertical_alignment="bottom")
        with bx1:
            b_cut_choice = st.segmented_control(
                "粗剪軌",
                options=["無", "🟢 僅保留", "🟢+🟡"],
                default="無",
                disabled=not auto_export_xml,
                key="tab3_batch_cut_mode",
            )
            batch_cut_mode = {
                "無": "none",
                "🟢 僅保留": "green",
                "🟢+🟡": "green_yellow",
            }.get(str(b_cut_choice or "無"), "none")  # type: ignore[assignment]
        with bx2:
            batch_concurrency = st.slider(
                "背景並行數（支）",
                min_value=1,
                max_value=5,
                value=3,
                step=1,
                help="多支同時排隊可縮短總等待時間且不增加 Token 費用。",
                key="tab3_batch_concurrency",
            )
        with bx3:
            batch_norm_audio = st.checkbox(
                "音量正規化",
                value=True,
                disabled=not auto_export_xml,
                help="以 EBU R128 (-16 LUFS) 計算增益並加入防爆音壓峰關鍵幀（-1.5 dBFS 上限）。",
                key="tab3_batch_norm_audio",
            )

    # Live pre-call Token & Cost estimation card
    if tab3_workflow.startswith("單一") and selected_proxy:
        dur = _cached_probe_duration(str(selected_proxy), selected_proxy.stat().st_mtime)
        cfgs = [(model_a, mode_a), (model_b, mode_b)] if enable_ab else [(model_a, mode_a)]
        _render_cost_estimate_box([dur], cfgs, service_tier, transcript_chars=len(transcript_text))
    elif not tab3_workflow.startswith("單一") and batch_items:
        durs = [_cached_probe_duration(str(pp), pp.stat().st_mtime) for pp, _, _ in batch_items]
        tr_chars = sum(len(_load_transcript_for_gemini(tr)) for _, _, tr in batch_items if tr and tr.is_file())
        _render_cost_estimate_box(durs, [(model_a, mode_a)], service_tier, transcript_chars=tr_chars)

    if tab3_workflow.startswith("單一"):
        can_run = bool(gem_ready and selected_proxy and orig_path_str.strip())
        run_btn = st.button(
            "🤖 開始 Gemini 影音剪輯分析" + ("（A/B 雙組）" if enable_ab else "") + ("｜Flex 半價" if use_flex else ""),
            type="primary",
            use_container_width=True,
            disabled=not can_run,
            key="tab3_run_btn",
        )

        if run_btn and selected_proxy:
            progress_bar = st.progress(0.0)
            status_box = st.empty()

            def _gem_progress(ratio: float, msg: str) -> None:
                progress_bar.progress(min(max(ratio, 0.0), 1.0))
                status_box.info(msg)

            try:
                if enable_ab:
                    runs = run_ab_analysis(
                        proxy_video_path=selected_proxy,
                        original_video_path=orig_path_str,
                        configs=[(model_a, mode_a), (model_b, mode_b)],
                        service_tier=service_tier,
                        criteria=editing_criteria,
                        transcript_text=transcript_text,
                        progress_callback=_gem_progress,
                    )
                    st.session_state["tab3_ab_just_ran"] = runs
                    st.session_state["tab3_ab_just_ran_sig"] = f"{proxy_sig}::{model_a}"
                    status_box.success("A/B 雙組分析完成並已儲存 JSON！可於下方檢視或切換至「A/B 分析與風格萃取」並列比對。")
                else:
                    run = analyze_video(
                        proxy_video_path=selected_proxy,
                        original_video_path=orig_path_str,
                        model=model_a,
                        mode=mode_a,
                        service_tier=service_tier,
                        criteria=editing_criteria,
                        transcript_text=transcript_text,
                        progress_callback=_gem_progress,
                    )
                    saved_json = save_analysis_run(run)
                    st.session_state.pop("tab3_ab_just_ran", None)
                    st.session_state["tab3_history_select"] = str(saved_json)
                    st.session_state["_tab3_result_sync_sig"] = f"{proxy_sig}::{model_a}"
                    status_box.success(f"分析完成！結果已儲存至 `{saved_json.name}`")
            except (GeminiAnalyzerError, FileNotFoundError, Exception) as exc:
                status_box.error(f"分析失敗：{exc}")

        result_sync_sig = f"{proxy_sig}::{model_a}"
        ab_runs: Optional[list[AnalysisRun]] = None
        if st.session_state.get("tab3_ab_just_ran") and st.session_state.get("tab3_ab_just_ran_sig") == result_sync_sig:
            ab_runs = st.session_state["tab3_ab_just_ran"]
        else:
            st.session_state.pop("tab3_ab_just_ran", None)

        persisted_items, matched_this_proxy = _list_persisted_analyses_for_proxy(selected_proxy)
        if ab_runs:
            st.divider()
            st.subheader("4. 最新分析結果")
            for idx, run in enumerate(ab_runs):
                run_title = f"方案 {chr(65 + idx)}：<code>{html.escape(run.model)}</code>｜<code>{html.escape(run.mode)}</code>"
                _render_analysis_run_card(run, key_prefix=f"tab3_run_{run.run_id}", title=run_title, compact_ab=False)
        elif persisted_items:
            st.divider()
            path_to_run = {str(p): r for p, r in persisted_items}
            opt_paths = [str(p) for p, _ in persisted_items]

            # Auto-switch displayed history record whenever proxy or selected model changes
            model_matched = [str(p) for p, r in persisted_items if r.model == model_a]
            if st.session_state.get("_tab3_result_sync_sig") != result_sync_sig:
                st.session_state["_tab3_result_sync_sig"] = result_sync_sig
                st.session_state["tab3_history_select"] = model_matched[0] if model_matched else opt_paths[0]
            elif st.session_state.get("tab3_history_select") not in path_to_run:
                st.session_state["tab3_history_select"] = model_matched[0] if model_matched else opt_paths[0]

            hdr_col1, hdr_col2 = st.columns([1.4, 2.2], vertical_alignment="center")
            with hdr_col1:
                st.subheader("4. 最新分析結果")
            with hdr_col2:
                if len(opt_paths) > 1:
                    def _fmt_hist(p_str: str) -> str:
                        p_obj = Path(p_str)
                        r_obj = path_to_run[p_str]
                        ts_s = datetime.fromtimestamp(p_obj.stat().st_mtime).strftime("%m-%d %H:%M")
                        prefix = "" if matched_this_proxy else f"{Path(r_obj.original_video_path).stem}｜"
                        return f"{prefix}{short_model_tag(r_obj.model)}｜{r_obj.mode}｜{ts_s}（{len(r_obj.segments)} 段）"

                    chosen_hist_path = st.selectbox(
                        "切換歷史紀錄",
                        options=opt_paths,
                        format_func=_fmt_hist,
                        label_visibility="collapsed",
                        key="tab3_history_select",
                    )
                else:
                    chosen_hist_path = opt_paths[0]

            active_run = path_to_run[chosen_hist_path]
            active_path = Path(chosen_hist_path)
            ts = datetime.fromtimestamp(active_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            if not matched_this_proxy:
                st.caption(
                    f"📌 目前所選影片尚無分析紀錄，下方顯示 `{Path(active_run.original_video_path).name}` 的歷史紀錄（{ts}）"
                )
            elif not model_matched and active_run.model != model_a:
                st.caption(
                    f"📌 此影片尚無 `{model_a}` 的分析紀錄，目前顯示 `{active_run.model}`（{ts}｜共 {len(opt_paths)} 份）"
                )
            else:
                st.caption(f"📌 分析紀錄：{ts}（共 {len(opt_paths)} 份，切換上方模型或右側選單可即時對照）")

            run_title = f"<code>{html.escape(active_run.model)}</code>｜<code>{html.escape(active_run.mode)}</code>"
            _render_analysis_run_card(
                active_run,
                key_prefix=f"tab3_run_{active_run.run_id}",
                title=run_title,
                compact_ab=False,
            )
    else:
        bg_running = is_batch_running()
        total_batch_sec = sum(durs) if batch_items else 0.0
        will_use_bg = should_use_background_batch(service_tier, len(batch_items), total_batch_sec)
        if batch_items and will_use_bg:
            reason_txt = (
                "Flex 模式一律背景執行"
                if service_tier == "flex"
                else f"超過 3 支或總長超過 10 分鐘（目前 {len(batch_items)} 支／{total_batch_sec / 60:.1f} 分）"
            )
            st.caption(
                f"🛡️ 本次將自動啟用**背景執行模式**（{reason_txt}｜防重整／切頁／誤關中斷、防系統休眠、斷網自動重試）"
            )

        can_batch = bool(gem_ready and len(batch_items) > 0 and not bg_running)
        btn_suffix = ("｜Flex 半價" if use_flex else "") + ("｜背景執行" if will_use_bg else "")
        run_batch_gem = st.button(
            f"🤖 開始批次 Gemini 分析（{len(batch_items)} 支影片{btn_suffix}）",
            type="primary",
            use_container_width=True,
            disabled=not can_batch,
            key="tab3_batch_run_btn",
        )

        gem_batch_action = st.session_state.pop("_batch_gem_action", None)
        if run_batch_gem and batch_items and not bg_running:
            existing_flags = [
                _has_existing_analysis_for_item(orig_p, model_a, mode_a)
                for _, orig_p, _ in batch_items
            ]
            existing_cnt = sum(1 for f in existing_flags if f)
            if will_use_bg or existing_cnt > 0:
                est_all = estimate_analysis_cost(
                    durations_sec=durs,
                    model=model_a,
                    mode=mode_a,  # type: ignore[arg-type]
                    service_tier=service_tier,  # type: ignore[arg-type]
                    transcript_chars=tr_chars,
                )
                new_durs = [d for d, ex in zip(durs, existing_flags) if not ex]
                new_tr_chars = sum(
                    len(_load_transcript_for_gemini(tr))
                    for (_, _, tr), ex in zip(batch_items, existing_flags)
                    if (not ex and tr and tr.is_file())
                )
                est_new_twd = (
                    float(
                        estimate_analysis_cost(
                            durations_sec=new_durs,
                            model=model_a,
                            mode=mode_a,  # type: ignore[arg-type]
                            service_tier=service_tier,  # type: ignore[arg-type]
                            transcript_chars=new_tr_chars,
                        )["effective_twd_mid"]
                    )
                    if new_durs
                    else 0.0
                )
                _batch_gemini_confirm_dialog(
                    model_name=model_a,
                    mode_name=mode_a,
                    service_tier=service_tier,
                    use_background=will_use_bg,
                    existing_count=existing_cnt,
                    total_count=len(batch_items),
                    total_min=total_batch_sec / 60.0,
                    all_twd_mid=float(est_all["effective_twd_mid"]),
                    all_twd_low=float(est_all["effective_twd_low"]),
                    all_twd_high=float(est_all["effective_twd_high"]),
                    new_twd_mid=est_new_twd,
                    max_concurrency=int(batch_concurrency),
                )
            else:
                gem_batch_action = "all"

        if gem_batch_action in ("new_only", "all") and batch_items and not bg_running:
            target_items = [
                item
                for item in batch_items
                if (gem_batch_action == "all" or not _has_existing_analysis_for_item(item[1], model_a, mode_a))
            ]
            if target_items:
                target_durs = [_cached_probe_duration(str(pp), pp.stat().st_mtime) for pp, _, _ in target_items]
                use_bg_now = should_use_background_batch(service_tier, len(target_items), sum(target_durs))
                if use_bg_now:
                    try:
                        start_gemini_batch_job(
                            items=target_items,
                            model=model_a,
                            mode=mode_a,  # type: ignore[arg-type]
                            service_tier=service_tier,  # type: ignore[arg-type]
                            criteria=editing_criteria,
                            max_concurrency=int(batch_concurrency),
                            auto_export_xml=auto_export_xml,
                            auto_cut_mode=batch_cut_mode,
                            normalize_audio=batch_norm_audio,
                        )
                        st.toast("已啟動背景批次分析，可安心切換分頁或稍後回來查看！", icon="🛡️")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"無法啟動背景批次任務：{exc}")
                else:
                    progress_bar = st.progress(0.0)
                    status_box = st.empty()
                    total = len(target_items)
                    rows: list[dict[str, str]] = []

                    for idx, (pp, orig_p, tr_p) in enumerate(target_items):
                        def _bg_cb(ratio: float, msg: str, _i: int = idx, _name: str = pp.name) -> None:
                            progress_bar.progress(min(max((_i + ratio) / total, 0.0), 1.0))
                            status_box.info(f"[{_i + 1}/{total}] {_name} — {msg}")

                        try:
                            tr_txt = _load_transcript_for_gemini(tr_p) if (tr_p and tr_p.is_file()) else ""
                            run = analyze_video(
                                proxy_video_path=pp,
                                original_video_path=orig_p,
                                model=model_a,
                                mode=mode_a,
                                service_tier=service_tier,
                                criteria=editing_criteria,
                                transcript_text=tr_txt,
                                progress_callback=_bg_cb,
                            )
                            bdirs = resolve_batch_subdirs(orig_p or pp, create=False, register=True)
                            bdirs.xml.mkdir(parents=True, exist_ok=True)
                            save_analysis_run(run, output_dir=bdirs.xml)
                            xml_name = "—"
                            if auto_export_xml:
                                out_xml = bdirs.xml / f"{Path(orig_p).stem}_{run.run_id}.xml"
                                export_premiere_xml(
                                    original_video_path=orig_p,
                                    segments=run.segments,
                                    output_path=out_xml,
                                    auto_cut_mode=batch_cut_mode,
                                    model_name=run.model,
                                    normalize_audio=batch_norm_audio,
                                )
                                xml_name = f"{bdirs.batch_key}/xml/{out_xml.name}" if bdirs.batch_key else out_xml.name
                            rows.append({
                                "影片": pp.name,
                                "標記數": str(len(run.segments)),
                                "Tokens": f"{run.token_usage.get('total_token_count', 0):,}",
                                "估算花費": f"NT${compute_run_cost_usd(run) * USD_TO_TWD:.2f}",
                                "輸出 XML": xml_name,
                                "狀態": "✅ 完成",
                            })
                        except Exception as exc:
                            rows.append({
                                "影片": pp.name,
                                "標記數": "-",
                                "Tokens": "-",
                                "估算花費": "-",
                                "輸出 XML": str(exc),
                                "狀態": "❌ 失敗",
                            })

                    progress_bar.progress(1.0)
                    status_box.success(f"批次分析完成（共 {total} 支）！所有檔案皆已存入 `workspace/outputs/`。")
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Persistent background batch job status panel (Flex / Standard)
        bg_state = get_batch_state()
        if bg_state is not None:
            if bg_state.status == "running":
                _render_live_batch_monitor()
            else:
                with st.container(border=True):
                    sc1, sc2 = st.columns([3.5, 0.9], vertical_alignment="center")
                    badge = {"completed": "✅", "stopped": "⏹️", "failed": "❌"}.get(bg_state.status, "📌")
                    sc1.markdown(
                        f"**{badge} 最近一次背景批次結果**（`{bg_state.model}`｜`{bg_state.mode}`｜{bg_state.started_at[:16]}）"
                    )
                    if sc2.button("清除紀錄", use_container_width=True, key="tab3_bg_clear_btn"):
                        clear_batch_state()
                        st.rerun()
                    if bg_state.status == "completed":
                        st.success(bg_state.current_message)
                    elif bg_state.status == "stopped":
                        st.warning(bg_state.current_message)
                    else:
                        st.error(bg_state.current_message)
                    _render_batch_job_table(bg_state)


def _build_all_criteria_templates() -> dict[str, EditingCriteria]:
    """Merge local distilled StyleProfiles (shown first) with built-in structured templates."""
    combined: dict[str, EditingCriteria] = {}
    store = load_style_store()
    for prof in store.profiles:
        combined[f"🎨 [個人風格] {prof.name}"] = prof.to_criteria()
    combined.update(DEFAULT_CRITERIA_TEMPLATES)
    return combined


def _render_criteria_slots(prefix: str) -> EditingCriteria:
    """Render 1-to-1 structured natural-language editing rule slots synced with style templates."""
    templates = _build_all_criteria_templates()
    tpl_keys = list(templates.keys())
    k_tpl = f"{prefix}_tpl"
    k_keep = f"{prefix}_keep"
    k_cut = f"{prefix}_cut"
    k_rev = f"{prefix}_review"
    k_pace = f"{prefix}_pacing"
    k_ex = f"{prefix}_few_shot"

    if k_keep not in st.session_state:
        first = templates[tpl_keys[0]]
        st.session_state[k_keep] = first.keep_criteria
        st.session_state[k_cut] = first.cut_criteria
        st.session_state[k_rev] = first.review_criteria
        st.session_state[k_pace] = first.pacing_notes
        st.session_state[k_ex] = first.few_shot_examples
    elif k_ex not in st.session_state:
        chosen = st.session_state.get(k_tpl, tpl_keys[0])
        crit0 = templates.get(chosen) or templates[tpl_keys[0]]
        st.session_state[k_ex] = crit0.few_shot_examples

    def _sync_slots() -> None:
        all_t = _build_all_criteria_templates()
        chosen = st.session_state.get(k_tpl, tpl_keys[0])
        crit = all_t.get(chosen)
        if crit is not None:
            st.session_state[k_keep] = crit.keep_criteria
            st.session_state[k_cut] = crit.cut_criteria
            st.session_state[k_rev] = crit.review_criteria
            st.session_state[k_pace] = crit.pacing_notes
            st.session_state[k_ex] = crit.few_shot_examples

    st.selectbox(
        "剪輯風格範本（自動帶入規則與切分示範，仍可微調）",
        options=tpl_keys,
        on_change=_sync_slots,
        key=k_tpl,
    )
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        keep_val = st.text_area(
            "🟢 綠色保留標準（什麼片段要留？）",
            height=78,
            key=k_keep,
        )
    with r1c2:
        cut_val = st.text_area(
            "🔴 紅色可刪標準（什麼片段要砍？）",
            height=78,
            key=k_cut,
        )
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        rev_val = st.text_area(
            "🟡 黃色待確認標準（什麼情況交給你複查？）",
            height=78,
            key=k_rev,
        )
    with r2c2:
        pace_val = st.text_area(
            "⏱️ 節奏與量化粒度規則（選填）",
            height=78,
            placeholder="例如：高密度跳剪（平均 4～12 秒/段）、精華壓在 60 秒內",
            key=k_pace,
        )
    with st.expander("📋 風格切分示範（Few-Shot，隨風格檔自動連動）", expanded=False):
        ex_val = st.text_area(
            "切分結構示範",
            height=115,
            label_visibility="collapsed",
            placeholder="每行一則示範，例如：- 0.0 ~ 2.0s → cut_stutter_repeat：開場準備空檔",
            key=k_ex,
        )
    return EditingCriteria(
        keep_criteria=keep_val,
        cut_criteria=cut_val,
        review_criteria=rev_val,
        pacing_notes=pace_val,
        few_shot_examples=ex_val,
    )


def _render_style_distiller_section(env_status: dict[str, dict[str, object]]) -> None:
    """Render Stage-A (pair comparison) & Stage-B (multi-sample distillation) Style Distiller."""
    st.subheader("2. 🎨 個人剪輯風格萃取器（原片 vs. 成片）")
    st.caption(
        "上傳或選取「未剪輯原片」與「你已剪好的成片」，由 Gemini 反推你的保留／刪除原則並存為個人風格檔，"
        "自動同步至「Gemini 剪輯助手 → 剪輯指示」。"
    )

    gem_ready = bool(env_status["gemini"]["ready"])
    if not gem_ready:
        st.warning("尚未設定有效的 `GEMINI_API_KEY`，請於 `.env` 設定後點擊側邊欄 🔄 即可啟用風格萃取。")

    proxies = _list_all_proxies()
    all_output_srts = _list_all_srts()
    store = load_style_store()

    style_workflow = st.radio(
        "風格萃取模式",
        options=["單組精細配對", "多組批次萃取"],
        horizontal=True,
        label_visibility="collapsed",
        key="style_workflow_mode",
    )

    mode_labels = {
        "agentic": "Agentic 動態讀取（省 Token）",
        "static_1fps": "Static 1 FPS（穩定均勻）",
        "static_2fps_reasoning": "Static 2 FPS＋深度推理",
    }

    if style_workflow == "單組精細配對":
        col_raw, col_fin = st.columns(2)
        raw_video: Optional[Path] = None
        final_video: Optional[Path] = None
        raw_srt_path: Optional[Path] = None
        final_srt_path: Optional[Path] = None

        with col_raw:
            st.markdown("**① 未剪輯原片（建議用 Proxy）**")
            raw_src_mode = st.radio(
                "原片來源",
                options=["工作區 proxies/", "自訂資料夾"],
                horizontal=True,
                label_visibility="collapsed",
                key="style_raw_src_mode",
            )
            if raw_src_mode == "工作區 proxies/":
                if proxies:
                    raw_video = st.selectbox(
                        "選取原片 Proxy",
                        options=proxies,
                        format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                        key="style_raw_proxy_sel",
                    )
                else:
                    st.info("`proxies/` 尚無代理影片，可切換「自訂資料夾」選取。")
            else:
                raw_dir_str = _render_folder_picker_row(
                    label="原片資料夾",
                    input_key="style_raw_ext_dir",
                    default_value=str(PROXIES_DIR),
                    show_rescan=False,
                )
                raw_cands = list_video_files(clean_user_path(raw_dir_str)) if raw_dir_str.strip() else []
                if raw_cands:
                    raw_video = st.selectbox(
                        "選取原片檔案",
                        options=raw_cands,
                        format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                        key="style_raw_ext_sel",
                    )
                elif raw_dir_str.strip():
                    st.caption("此資料夾內尚無影片檔。")

            raw_srt_pool = list(all_output_srts)
            if raw_video and raw_video.parent.is_dir():
                seen_r = {str(p.resolve()) for p in raw_srt_pool}
                for rs in sorted(raw_video.parent.glob("*.srt"), key=lambda p: p.stat().st_mtime, reverse=True):
                    if str(rs.resolve()) not in seen_r:
                        raw_srt_pool.insert(0, rs)
                        seen_r.add(str(rs.resolve()))

            guessed_raw_srt = _guess_subtitle_for_proxy(raw_video) if raw_video else None
            raw_srt_opts = ["（不附原片字幕）"] + [str(p) for p in raw_srt_pool]
            raw_sig = str(raw_video.resolve()) if raw_video else ""
            if st.session_state.get("_style_last_raw_for_srt") != raw_sig:
                st.session_state["_style_last_raw_for_srt"] = raw_sig
                st.session_state["style_raw_srt_sel"] = (
                    str(guessed_raw_srt) if (guessed_raw_srt and str(guessed_raw_srt) in raw_srt_opts) else raw_srt_opts[0]
                )
            elif st.session_state.get("style_raw_srt_sel") not in raw_srt_opts:
                st.session_state["style_raw_srt_sel"] = raw_srt_opts[0]

            raw_srt_choice = st.selectbox(
                "原片字幕 .srt（自動對應，可手動更改）",
                options=raw_srt_opts,
                format_func=lambda x: x if x.startswith("（") else Path(x).name,
                key="style_raw_srt_sel",
            )
            if not raw_srt_choice.startswith("（") and Path(raw_srt_choice).is_file():
                raw_srt_path = Path(raw_srt_choice)

        with col_fin:
            st.markdown("**② 剪輯完成成片（你的參考範本）**")
            fin_src_mode = st.radio(
                "成片來源",
                options=["自訂資料夾（成片）", "工作區 proxies/"],
                horizontal=True,
                label_visibility="collapsed",
                key="style_fin_src_mode",
            )
            if fin_src_mode == "工作區 proxies/":
                if proxies:
                    guessed_fin = _guess_final_video_for_raw(raw_video, proxies) if raw_video else None
                    fin_sync_sig = f"proxy::{raw_sig}::{len(proxies)}"
                    if st.session_state.get("_style_last_fin_proxy_sig") != fin_sync_sig:
                        st.session_state["_style_last_fin_proxy_sig"] = fin_sync_sig
                        if guessed_fin and guessed_fin in proxies:
                            st.session_state["style_fin_proxy_sel"] = guessed_fin
                    elif st.session_state.get("style_fin_proxy_sel") not in proxies:
                        st.session_state["style_fin_proxy_sel"] = proxies[0]
                    is_auto_fin = bool(guessed_fin and st.session_state.get("style_fin_proxy_sel") == guessed_fin)
                    fin_label = "選取成片 Proxy　✨ 已自動配對" if is_auto_fin else "選取成片 Proxy"
                    final_video = st.selectbox(
                        fin_label,
                        options=proxies,
                        format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                        key="style_fin_proxy_sel",
                    )
                else:
                    st.info("`proxies/` 尚無代理影片。")
            else:
                fin_dir_str = _render_folder_picker_row(
                    label="成片資料夾",
                    input_key="style_fin_ext_dir",
                    default_value="",
                    placeholder="點右側「📂 瀏覽」選擇剪輯成片資料夾",
                    show_rescan=False,
                )
                fin_cands = list_video_files(clean_user_path(fin_dir_str)) if fin_dir_str.strip() else []
                if fin_cands:
                    guessed_fin = _guess_final_video_for_raw(raw_video, fin_cands) if raw_video else None
                    fin_sync_sig = f"ext::{raw_sig}::{fin_dir_str}::{len(fin_cands)}"
                    if st.session_state.get("_style_last_fin_ext_sig") != fin_sync_sig:
                        st.session_state["_style_last_fin_ext_sig"] = fin_sync_sig
                        if guessed_fin and guessed_fin in fin_cands:
                            st.session_state["style_fin_ext_sel"] = guessed_fin
                    elif st.session_state.get("style_fin_ext_sel") not in fin_cands:
                        st.session_state["style_fin_ext_sel"] = fin_cands[0]
                    is_auto_fin = bool(guessed_fin and st.session_state.get("style_fin_ext_sel") == guessed_fin)
                    fin_label = "選取成片檔案　✨ 已自動配對" if is_auto_fin else "選取成片檔案"
                    final_video = st.selectbox(
                        fin_label,
                        options=fin_cands,
                        format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                        key="style_fin_ext_sel",
                    )
                elif fin_dir_str.strip():
                    st.caption("此資料夾內尚無影片檔。")

            fin_srt_pool = list(all_output_srts)
            if final_video and final_video.parent.is_dir():
                beside_srts = sorted(final_video.parent.glob("*.srt"), key=lambda p: p.stat().st_mtime, reverse=True)
                seen = {str(p.resolve()) for p in fin_srt_pool}
                for bs in beside_srts:
                    if str(bs.resolve()) not in seen:
                        fin_srt_pool.insert(0, bs)
                        seen.add(str(bs.resolve()))

            guessed_fin_srt = _guess_subtitle_for_proxy(final_video) if final_video else None
            fin_srt_opts = ["（不附成片字幕）"] + [str(p) for p in fin_srt_pool]
            fin_sig = str(final_video.resolve()) if final_video else ""
            if st.session_state.get("_style_last_fin_for_srt") != fin_sig:
                st.session_state["_style_last_fin_for_srt"] = fin_sig
                st.session_state["style_fin_srt_sel"] = (
                    str(guessed_fin_srt) if (guessed_fin_srt and str(guessed_fin_srt) in fin_srt_opts) else fin_srt_opts[0]
                )
            elif st.session_state.get("style_fin_srt_sel") not in fin_srt_opts:
                st.session_state["style_fin_srt_sel"] = fin_srt_opts[0]

            fin_srt_choice = st.selectbox(
                "成片字幕 .srt（自動對應，可手動更改）",
                options=fin_srt_opts,
                format_func=lambda x: x if x.startswith("（") else Path(x).name,
                key="style_fin_srt_sel",
            )
            if not fin_srt_choice.startswith("（") and Path(fin_srt_choice).is_file():
                final_srt_path = Path(fin_srt_choice)
            if final_video and final_video.stat().st_size > 60 * 1024 * 1024:
                st.caption("💡 成片大於 60 MB，建議先在「FFmpeg 轉檔器」壓成 480p Proxy 上傳更快。")

        s_col1, s_col2, s_col3 = st.columns([1.3, 1.5, 1.2], vertical_alignment="bottom")
        with s_col1:
            st_model = st.selectbox("分析模型", options=GEMINI_MODEL_OPTIONS, index=0, key="style_model")
        with s_col2:
            st_mode = st.selectbox(
                "影片處理模式",
                options=["agentic", "static_1fps", "static_2fps_reasoning"],
                index=0,
                format_func=lambda m: mode_labels[m],
                key="style_mode",
            )
        with s_col3:
            st_flex = st.checkbox("⚡ Flex 省錢模式（50% off）", value=False, key="style_flex")
        st_tier = "flex" if st_flex else "standard"

        raw_tr_txt = _load_transcript_for_gemini(raw_srt_path) if raw_srt_path else ""
        fin_tr_txt = _load_transcript_for_gemini(final_srt_path) if final_srt_path else ""

        if raw_video and final_video:
            raw_d = _cached_probe_duration(str(raw_video), raw_video.stat().st_mtime)
            fin_d = _cached_probe_duration(str(final_video), final_video.stat().st_mtime)
            _render_cost_estimate_box(
                [raw_d, fin_d],
                [(st_model, st_mode)],
                st_tier,
                transcript_chars=len(raw_tr_txt) + len(fin_tr_txt),
            )

        same_file_warn = bool(raw_video and final_video and raw_video.resolve() == final_video.resolve())
        if same_file_warn:
            st.warning("原片與成片目前選到同一個檔案，請分別選擇未剪輯原片與剪輯成片。")

        can_extract = bool(gem_ready and raw_video and final_video and not same_file_warn)
        if st.button(
            "🎨 開始比對並萃取剪輯風格（階段 A）" + ("｜Flex 半價" if st_flex else ""),
            type="primary",
            use_container_width=True,
            disabled=not can_extract,
            key="style_extract_btn",
        ):
            pbar = st.progress(0.0)
            sbox = st.empty()

            def _st_cb(ratio: float, msg: str) -> None:
                pbar.progress(min(max(ratio, 0.0), 1.0))
                sbox.info(msg)

            try:
                rec = extract_style_from_pair(
                    raw_video_path=raw_video,  # type: ignore[arg-type]
                    final_video_path=final_video,  # type: ignore[arg-type]
                    raw_transcript_text=raw_tr_txt,
                    final_transcript_text=fin_tr_txt,
                    model=st_model,
                    mode=st_mode,  # type: ignore[arg-type]
                    service_tier=st_tier,  # type: ignore[arg-type]
                    progress_callback=_st_cb,
                )
                pbar.progress(1.0)
                sbox.success(
                    f"風格樣本萃取完成（耗時 {rec.elapsed_sec:.1f}s｜約 NT${rec.estimated_cost_usd * USD_TO_TWD:.2f}）！"
                )
                st.rerun()
            except Exception as exc:
                sbox.error(f"風格萃取失敗：{exc}")
    else:
        # Batch Style Extraction mode: hide individual dropdowns, auto-pair by folder
        b_col_raw, b_col_fin = st.columns(2)
        with b_col_raw:
            st.markdown("**① 原片資料夾**")
            b_raw_mode = st.radio(
                "批次原片來源",
                options=["工作區 proxies/", "自訂資料夾"],
                horizontal=True,
                label_visibility="collapsed",
                key="style_batch_raw_mode",
            )
            if b_raw_mode == "工作區 proxies/":
                b_raw_dir = PROXIES_DIR
                b_raw_cands = list(proxies)
            else:
                b_raw_dir_str = _render_folder_picker_row(
                    label="原片資料夾",
                    input_key="style_batch_raw_dir",
                    default_value=str(PROXIES_DIR),
                    show_rescan=False,
                )
                b_raw_dir = clean_user_path(b_raw_dir_str) if b_raw_dir_str.strip() else Path("")
                b_raw_cands = list_video_files(b_raw_dir) if b_raw_dir_str.strip() else []

        with b_col_fin:
            st.markdown("**② 成片資料夾**")
            b_fin_mode = st.radio(
                "批次成片來源",
                options=["工作區 proxies/", "自訂資料夾"],
                horizontal=True,
                label_visibility="collapsed",
                key="style_batch_fin_mode",
            )
            if b_fin_mode == "工作區 proxies/":
                b_fin_dir = PROXIES_DIR
                b_fin_cands = list(proxies)
            else:
                b_fin_dir_str = _render_folder_picker_row(
                    label="成片資料夾",
                    input_key="style_batch_fin_dir",
                    default_value="",
                    placeholder="點右側「📂 瀏覽」選擇剪輯成片資料夾",
                    show_rescan=False,
                )
                b_fin_dir = clean_user_path(b_fin_dir_str) if b_fin_dir_str.strip() else Path("")
                b_fin_cands = list_video_files(b_fin_dir) if b_fin_dir_str.strip() else []

        same_batch_folder = bool(
            b_raw_dir
            and b_fin_dir
            and str(b_raw_dir)
            and str(b_fin_dir)
            and b_raw_dir.resolve() == b_fin_dir.resolve()
        )
        matched_pairs = _auto_pair_raw_and_final_videos(b_raw_cands, b_fin_cands, same_folder=same_batch_folder)

        s_col1, s_col2, s_col3 = st.columns([1.3, 1.5, 1.2], vertical_alignment="bottom")
        with s_col1:
            st_model = st.selectbox("分析模型", options=GEMINI_MODEL_OPTIONS, index=0, key="style_model")
        with s_col2:
            st_mode = st.selectbox(
                "影片處理模式",
                options=["agentic", "static_1fps", "static_2fps_reasoning"],
                index=0,
                format_func=lambda m: mode_labels[m],
                key="style_mode",
            )
        with s_col3:
            st_flex = st.checkbox("⚡ Flex 省錢模式（50% off）", value=False, key="style_flex")
        st_tier = "flex" if st_flex else "standard"

        if not matched_pairs:
            st.info("沒有可以配對的影片。")
        else:
            existing_flags = [
                _pair_has_existing_sample(item["raw_video"], item["final_video"], store.samples)  # type: ignore[arg-type]
                for item in matched_pairs
            ]
            existing_cnt = sum(1 for f in existing_flags if f)
            new_cnt = len(matched_pairs) - existing_cnt
            summary_note = f"｜其中 **{existing_cnt}** 組已有紀錄、**{new_cnt}** 組為新配對" if existing_cnt else ""
            st.markdown(f"✨ 已自動配對出 **{len(matched_pairs)} 組**影片{summary_note}")

            preview_rows = []
            est_durations: list[float] = []
            est_tr_chars = 0
            for item, has_rec in zip(matched_pairs, existing_flags):
                rp: Path = item["raw_video"]  # type: ignore[assignment]
                fp: Path = item["final_video"]  # type: ignore[assignment]
                rs: Optional[Path] = item["raw_srt"]  # type: ignore[assignment]
                fs: Optional[Path] = item["final_srt"]  # type: ignore[assignment]
                est_durations.append(_cached_probe_duration(str(rp), rp.stat().st_mtime))
                est_durations.append(_cached_probe_duration(str(fp), fp.stat().st_mtime))
                if rs and rs.is_file():
                    est_tr_chars += len(_load_transcript_for_gemini(rs))
                if fs and fs.is_file():
                    est_tr_chars += len(_load_transcript_for_gemini(fs))
                preview_rows.append(
                    {
                        "原片": rp.name,
                        "成片": fp.name,
                        "原片字幕": rs.name if rs else "（無）",
                        "成片字幕": fs.name if fs else "（無）",
                        "狀態": "✅ 已萃取" if has_rec else "🆕 新配對",
                    }
                )

            st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

            _render_cost_estimate_box(
                est_durations,
                [(st_model, st_mode)],
                st_tier,
                transcript_chars=est_tr_chars,
            )

            run_batch_style_btn = st.button(
                f"🎨 批次萃取全部 {len(matched_pairs)} 組（階段 A）" + ("｜Flex 半價" if st_flex else ""),
                type="primary",
                use_container_width=True,
                disabled=not gem_ready,
                key="style_batch_extract_btn",
            )

            batch_style_action = st.session_state.pop("_batch_style_action", None)
            if run_batch_style_btn:
                if existing_cnt > 0:
                    _batch_style_confirm_dialog(existing_cnt, len(matched_pairs))
                else:
                    batch_style_action = "all"

            if batch_style_action in ("new_only", "all"):
                target_pairs = [
                    item
                    for item, has_rec in zip(matched_pairs, existing_flags)
                    if (batch_style_action == "all" or not has_rec)
                ]
                if target_pairs:
                    pbar = st.progress(0.0)
                    sbox = st.empty()
                    done_rows = []
                    total_p = len(target_pairs)
                    for idx, item in enumerate(target_pairs):
                        rp = item["raw_video"]  # type: ignore[assignment]
                        fp = item["final_video"]  # type: ignore[assignment]
                        rs = item["raw_srt"]  # type: ignore[assignment]
                        fs = item["final_srt"]  # type: ignore[assignment]
                        r_txt = _load_transcript_for_gemini(rs) if rs else ""
                        f_txt = _load_transcript_for_gemini(fs) if fs else ""

                        def _bst_cb(ratio: float, msg: str, _i: int = idx, _name: str = fp.name) -> None:
                            overall = (_i + ratio * 0.98) / total_p
                            pbar.progress(min(max(overall, 0.0), 1.0))
                            sbox.info(f"[{_i + 1}/{total_p}] {_name} — {msg}（總進度 {overall * 100:.0f}%）")

                        try:
                            rec = extract_style_from_pair(
                                raw_video_path=rp,
                                final_video_path=fp,
                                raw_transcript_text=r_txt,
                                final_transcript_text=f_txt,
                                model=st_model,
                                mode=st_mode,  # type: ignore[arg-type]
                                service_tier=st_tier,  # type: ignore[arg-type]
                                progress_callback=_bst_cb,
                            )
                            done_rows.append(
                                {
                                    "配對": f"{rp.name} → {fp.name}",
                                    "耗時": f"{rec.elapsed_sec:.1f}s",
                                    "估算費用": f"NT${rec.estimated_cost_usd * USD_TO_TWD:.2f}",
                                    "狀態": "✅ 完成",
                                }
                            )
                        except Exception as exc:
                            done_rows.append(
                                {
                                    "配對": f"{rp.name} → {fp.name}",
                                    "耗時": "-",
                                    "估算費用": "-",
                                    "狀態": f"❌ {exc}",
                                }
                            )
                    pbar.progress(1.0)
                    st.session_state["_batch_style_last_rows"] = done_rows
                    st.toast(f"批次風格萃取完成（共 {total_p} 組）！", icon="🎨")
                    st.rerun()

            last_bstyle_rows = st.session_state.get("_batch_style_last_rows")
            if last_bstyle_rows:
                st.caption("最近一次批次萃取結果")
                st.dataframe(pd.DataFrame(last_bstyle_rows), use_container_width=True, hide_index=True)

    # Stage B: Saved samples & distilled profiles
    store = load_style_store()

    if store.samples:
        st.markdown(f"**已萃取樣本（共 {len(store.samples)} 組｜本機儲存於 `workspace/style_profiles.json`）**")
        sample_map = {s.sample_id: s for s in store.samples}
        all_sample_ids = [s.sample_id for s in store.samples]
        idx_map = {s.sample_id: i + 1 for i, s in enumerate(store.samples)}

        # Auto-include newly extracted samples into selection while preserving manual unselections
        known_ids: set[str] = set(st.session_state.get("_style_known_sample_ids", []))
        if "style_merge_select" not in st.session_state:
            st.session_state["style_merge_select"] = list(all_sample_ids)
        else:
            cur_sel = [sid for sid in st.session_state["style_merge_select"] if sid in sample_map]
            new_ids = [sid for sid in all_sample_ids if sid not in known_ids]
            st.session_state["style_merge_select"] = new_ids + [sid for sid in cur_sel if sid not in new_ids]
        st.session_state["_style_known_sample_ids"] = list(all_sample_ids)

        def _format_sample_chip(sid: str) -> str:
            s = sample_map[sid]
            r_clean = _canonical_stem(Path(s.raw_video_name))
            f_clean = _canonical_stem(Path(s.final_video_name))
            return f"#{idx_map[sid]} {r_clean} → {f_clean}"

        chosen_ids = st.multiselect(
            "選擇要整合平均化的樣本（階段 B）",
            options=all_sample_ids,
            format_func=_format_sample_chip,
            key="style_merge_select",
        )
        m_col1, m_col2 = st.columns([2.2, 1.4], vertical_alignment="bottom")
        new_prof_name = m_col1.text_input(
            "風格檔名稱（選填）",
            placeholder="例如：實作課標準剪輯風格",
            key="style_merge_name",
        )
        merge_label = (
            f"✨ 整合蒸餾風格檔（平均化 {len(chosen_ids)} 組）"
            if len(chosen_ids) >= 2
            else "💾 存為個人風格檔"
        )
        if m_col2.button(
            merge_label,
            type="primary",
            use_container_width=True,
            disabled=(len(chosen_ids) == 0 or (len(chosen_ids) >= 2 and not gem_ready)),
            help="選取 2 組以上樣本時，將呼叫 Gemini 自動整合去重並平均化共通剪輯規則；僅選 1 組則直接存為個人風格檔。",
            key="style_merge_btn",
        ):
            try:
                with st.spinner("正在整合蒸餾風格指南..."):
                    prof = merge_style_samples(
                        samples=[sample_map[sid] for sid in chosen_ids],
                        model=st_model,
                        profile_name=new_prof_name,
                    )
                st.toast(f"已儲存風格檔「{prof.name}」，可於 Gemini 剪輯助手套用！", icon="🎨")
                st.rerun()
            except Exception as exc:
                st.error(f"整合失敗：{exc}")

        for idx, smp in enumerate(store.samples):
            hdr = (
                f"樣本 {idx + 1}：{smp.raw_video_name} ({smp.raw_duration_sec:.0f}s) → "
                f"{smp.final_video_name} ({smp.final_duration_sec:.0f}s)｜{smp.created_at[:16]}"
            )
            with st.expander(hdr, expanded=(idx == 0)):
                st.markdown(f"**摘要**：{smp.summary}")
                r1, r2 = st.columns(2)
                with r1:
                    st.markdown(f"**🟢 綠色保留標準**\n\n{smp.keep_criteria or '（無）'}")
                    st.markdown(f"**🟡 黃色待確認標準**\n\n{smp.review_criteria or '（無）'}")
                with r2:
                    st.markdown(f"**🔴 紅色可刪標準**\n\n{smp.cut_criteria or '（無）'}")
                    st.markdown(f"**⏱️ 節奏與量化規則**\n\n{smp.pacing_notes or '（無）'}")
                if smp.few_shot_examples.strip():
                    st.markdown(f"**📋 風格切分示範**\n\n{smp.few_shot_examples}")
                b_save, b_del = st.columns([1.4, 0.7])
                if b_save.button("💾 直接存為風格檔", key=f"style_smp_save_{smp.sample_id}", use_container_width=True):
                    prof = upsert_style_profile(
                        name=f"風格（{Path(smp.final_video_name).stem}）",
                        criteria=smp.to_criteria(),
                        source_sample_ids=[smp.sample_id],
                    )
                    st.toast(f"已建立風格檔「{prof.name}」", icon="🎨")
                    st.rerun()
                with b_del.popover("🗑️ 刪除樣本", use_container_width=True):
                    if st.button("確認刪除", type="primary", key=f"style_smp_del_{smp.sample_id}", use_container_width=True):
                        delete_style_sample(smp.sample_id)
                        st.rerun()

    if store.profiles:
        st.markdown(f"**🎨 已儲存的個人剪輯風格檔（共 {len(store.profiles)} 套｜已同步至 Gemini 剪輯助手）**")
        for prof in store.profiles:
            with st.expander(f"🎨 {prof.name}（更新：{prof.updated_at[:16]}）", expanded=False):
                ed_name = st.text_input("風格檔名稱", value=prof.name, key=f"prof_name_{prof.profile_id}")
                pc1, pc2 = st.columns(2)
                ed_keep = pc1.text_area("🟢 綠色保留標準", value=prof.keep_criteria, height=78, key=f"prof_keep_{prof.profile_id}")
                ed_cut = pc2.text_area("🔴 紅色可刪標準", value=prof.cut_criteria, height=78, key=f"prof_cut_{prof.profile_id}")
                pc3, pc4 = st.columns(2)
                ed_rev = pc3.text_area("🟡 黃色待確認標準", value=prof.review_criteria, height=78, key=f"prof_rev_{prof.profile_id}")
                ed_pace = pc4.text_area("⏱️ 節奏與量化規則", value=prof.pacing_notes, height=78, key=f"prof_pace_{prof.profile_id}")
                ed_ex = st.text_area(
                    "📋 風格切分示範（Few-Shot，控制切分細度）",
                    value=prof.few_shot_examples,
                    height=110,
                    key=f"prof_ex_{prof.profile_id}",
                )
                p_save, p_del = st.columns([1.4, 0.7])
                if p_save.button("💾 儲存修改", key=f"prof_save_{prof.profile_id}", use_container_width=True):
                    upsert_style_profile(
                        name=ed_name,
                        criteria=EditingCriteria(
                            keep_criteria=ed_keep,
                            cut_criteria=ed_cut,
                            review_criteria=ed_rev,
                            pacing_notes=ed_pace,
                            few_shot_examples=ed_ex,
                        ),
                        source_sample_ids=prof.source_sample_ids,
                        profile_id=prof.profile_id,
                    )
                    st.toast(f"已更新風格檔「{ed_name}」", icon="💾")
                    st.rerun()
                with p_del.popover("🗑️ 刪除風格檔", use_container_width=True):
                    if st.button("確認刪除", type="primary", key=f"prof_del_{prof.profile_id}", use_container_width=True):
                        delete_style_profile(prof.profile_id)
                        st.rerun()


def _render_tab4_ab_and_style(env_status: dict[str, dict[str, object]]) -> None:
    st.subheader("1. A/B 分析結果並列比對")

    run_files = list_analysis_run_files()
    if not run_files:
        st.info(
            f"`{OUTPUTS_DIR}` 內尚無 Gemini 分析 JSON（`*_analysis_*.json`）。"
            "請先於「Gemini 剪輯助手」執行分析後再回來比對與匯出。"
        )
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            file_a = st.selectbox(
                "選擇方案 A 分析檔",
                options=run_files,
                index=0,
                format_func=lambda p: _format_media_with_batch(p, include_size=False),
                key="tab4_select_a",
            )
        with col_b:
            default_b_idx = 1 if len(run_files) > 1 else 0
            file_b = st.selectbox(
                "選擇方案 B 分析檔（可選不同模型／模式對照）",
                options=run_files,
                index=default_b_idx,
                format_func=lambda p: _format_media_with_batch(p, include_size=False),
                key="tab4_select_b",
            )

        try:
            run_a = load_analysis_run(file_a)
            run_b = load_analysis_run(file_b)

            if file_a == file_b:
                st.caption("目前左右選擇相同檔案；累積兩組以上分析 JSON 後即可並列對照差異。")
                _render_analysis_run_card(
                    run_a,
                    key_prefix="tab4_single",
                    title=f"方案 A：<code>{html.escape(run_a.model)}</code> / <code>{html.escape(run_a.mode)}</code>",
                    compact_ab=False,
                )
            else:
                left, right = st.columns(2)
                with left:
                    _render_analysis_run_card(
                        run_a,
                        key_prefix="tab4_a",
                        title=f"方案 A：<code>{html.escape(run_a.model)}</code> / <code>{html.escape(run_a.mode)}</code>",
                        compact_ab=True,
                    )
                with right:
                    _render_analysis_run_card(
                        run_b,
                        key_prefix="tab4_b",
                        title=f"方案 B：<code>{html.escape(run_b.model)}</code> / <code>{html.escape(run_b.mode)}</code>",
                        compact_ab=True,
                    )
        except Exception as exc:
            st.error(f"讀取分析 JSON 失敗：{exc}")

    st.divider()
    _render_style_distiller_section(env_status)


@st.dialog("⚠️ 確認啟動背景批次分析")
def _pipeline_confirm_dialog(
    total_count: int,
    proxy_todo: int,
    stt_todo: int,
    total_min: float,
    gemini_model: str,
    gemini_mode: str,
    est_twd_mid: float,
) -> None:
    st.warning("此操作將執行本機前製並送出付費 Gemini 雲端 Batch，送出後即開始計費，請確認以下資訊：")
    st.markdown(
        f"- **影片數量**：共 **{total_count}** 支（{total_min:.1f} 分）\n"
        f"- **本機前製**：轉 Proxy {proxy_todo} 支｜轉錄校對 {stt_todo} 支\n"
        f"- **雲端排程**：`{gemini_model}` ｜ `{gemini_mode}` ｜ **Batch**\n"
        f"- **預估花費**：約 **NT${est_twd_mid:.2f}**"
    )
    c1, c2 = st.columns(2)
    if c1.button("確認", type="primary", use_container_width=True, key="dlg_pipe_confirm"):
        st.session_state["_pipe_confirmed"] = True
        st.rerun()
    if c2.button("取消", use_container_width=True, key="dlg_pipe_cancel"):
        st.rerun()


def _render_pipeline_table(state) -> None:
    st_map = {
        "pending": "⏳",
        "running": "🔄",
        "done": "✅",
        "skipped": "⏭️ 已有",
        "error": "❌",
    }
    rows = []
    for it in state.items:
        rows.append(
            {
                "來源資料夾": it.folder_label,
                "原片檔名": it.video_name,
                "1. Proxy": st_map.get(it.stage_proxy, it.stage_proxy),
                "2. 轉錄校對": st_map.get(it.stage_stt, it.stage_stt),
                "3. 雲端 Batch": st_map.get(it.stage_batch, it.stage_batch),
                "說明": it.message,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


@st.fragment(run_every="2s")
def _render_live_pipeline_monitor() -> None:
    state = get_pipeline_state()
    if state is None:
        return
    if state.status != "running":
        st.rerun(scope="app")
        return

    with st.container(border=True):
        hc1, hc2 = st.columns([3.2, 1.1], vertical_alignment="center")
        hc1.markdown(
            f"**🚀 一鍵批次管線執行中**（共 **{state.total}** 支｜進度 **{state.overall_progress * 100:.0f}%**）"
        )
        if hc2.button(
            "⏹️ 停止管線",
            disabled=state.stop_requested,
            use_container_width=True,
            key="tab5_pipe_stop_btn",
        ):
            request_stop_pipeline()
            st.rerun()
        st.caption("🛡️ 伺服器背景執行中（已鎖定防休眠與防誤關）；送出雲端 Batch 後即可關機。")
        st.progress(min(max(state.overall_progress, 0.0), 1.0))
        st.info(state.current_message or "執行中...")
        _render_pipeline_table(state)


def _render_tab5_full_pipeline(env_status: dict[str, dict[str, object]]) -> None:
    ff_ready = bool(env_status["ffmpeg"]["ready"])
    nvenc_ok = bool(env_status["ffmpeg"].get("nvenc_available"))
    oll_status = env_status["ollama"]
    oll_ready = bool(oll_status["ready"])
    oll_models = list(oll_status.get("models", []))
    sv_ready = bool(env_status.get("sensevoice", {}).get("ready"))
    gem_ready = bool(env_status["gemini"]["ready"])

    st.subheader("1. 跨資料夾選取原始影片（支援不同課程／日期子資料夾）")
    if "pipe_queue_paths" not in st.session_state:
        st.session_state["pipe_queue_paths"] = []

    q_paths: list[str] = [p for p in st.session_state["pipe_queue_paths"] if Path(p).is_file()]
    st.session_state["pipe_queue_paths"] = q_paths
    if "pipe_q_ms" not in st.session_state:
        st.session_state["pipe_q_ms"] = list(q_paths)
    else:
        valid_set = set(q_paths)
        st.session_state["pipe_q_ms"] = [p for p in st.session_state["pipe_q_ms"] if p in valid_set]

    b1, b2, b3, b4 = st.columns([1.4, 1.2, 1.1, 0.9], vertical_alignment="center")
    include_sub = b3.checkbox("遞迴含子資料夾", value=True, key="pipe_include_sub")
    if b1.button("📂 加入資料夾（可重複累加）", use_container_width=True, key="pipe_add_folder_btn"):
        picked_dir = _browse_folder_dialog(st.session_state.get("_pipe_last_dir", ""))
        if picked_dir:
            st.session_state["_pipe_last_dir"] = picked_dir
            d_path = clean_user_path(picked_dir)
            found = list_video_files_recursive(d_path) if include_sub else list_video_files(d_path)
            found = [p for p in found if "_proxy_" not in p.stem.lower()]
            existing_set = {str(Path(x).resolve()) for x in q_paths}
            added_list: list[str] = []
            for fp in found:
                rp = str(fp.resolve())
                if rp not in existing_set:
                    q_paths.append(rp)
                    existing_set.add(rp)
                    added_list.append(rp)
            st.session_state["pipe_queue_paths"] = q_paths
            st.session_state["pipe_q_ms"] = list(st.session_state.get("pipe_q_ms", [])) + added_list
            st.toast(f"已從「{d_path.name}」加入 {len(added_list)} 支原片（總計 {len(st.session_state['pipe_q_ms'])} 支）", icon="📂")
            st.rerun()

    if b2.button("📄 加入個別檔案（多選）", use_container_width=True, key="pipe_add_files_btn"):
        picked_files = _browse_files_dialog(st.session_state.get("_pipe_last_dir", ""))
        if picked_files:
            st.session_state["_pipe_last_dir"] = str(Path(picked_files[0]).parent)
            existing_set = {str(Path(x).resolve()) for x in q_paths}
            added_list = []
            for fp_s in picked_files:
                fp = Path(fp_s)
                if fp.is_file() and fp.suffix.lower() in VIDEO_EXTENSIONS:
                    rp = str(fp.resolve())
                    if rp not in existing_set:
                        q_paths.append(rp)
                        existing_set.add(rp)
                        added_list.append(rp)
            st.session_state["pipe_queue_paths"] = q_paths
            st.session_state["pipe_q_ms"] = list(st.session_state.get("pipe_q_ms", [])) + added_list
            st.toast(f"已加入 {len(added_list)} 支原片（總計 {len(st.session_state['pipe_q_ms'])} 支）", icon="📄")
            st.rerun()

    if b4.button("🗑️ 清空佇列", use_container_width=True, disabled=len(q_paths) == 0, key="pipe_clear_q_btn"):
        st.session_state["pipe_queue_paths"] = []
        st.session_state["pipe_q_ms"] = []
        st.rerun()

    active_q_paths: list[str] = []
    if q_paths:
        # Stable widget key (never changes on item removal) so rapid × clicks never flash or drop removals
        active_q_paths = st.multiselect(
            f"已排入佇列的原片（已選 {len(st.session_state.get('pipe_q_ms', []))} / 共 {len(q_paths)} 支，可連續點 × 移除）：",
            options=q_paths,
            format_func=lambda s: f"{Path(s).parent.name}/{Path(s).name}",
            key="pipe_q_ms",
        )
        batch_preview_keys = sorted(
            {
                k
                for k in (resolve_batch_subdirs(p, create=False, register=False).batch_key for p in active_q_paths)
                if k
            }
        )
        if batch_preview_keys:
            folders_str = "、".join(f"`workspace/batches/{k}/`" for k in batch_preview_keys[:4])
            if len(batch_preview_keys) > 4:
                folders_str += f" 等共 {len(batch_preview_keys)} 組"
            st.caption(f"📁 外部來源將自動分類存至 {folders_str}（內含 `proxies` / `transcripts` / `xml` 子資料夾）。")

    st.divider()
    st.subheader("2. 批次管線參數（自動跳過已完成階段）")

    # Balanced 2-band horizontal stage cards (avoids lopsided 3-column empty whitespace)
    sv_txt = "✨ SenseVoice 已啟用" if sv_ready else "Whisper 單軌"
    with st.container(border=True):
        st.markdown(f"**① 本機前製（FFmpeg ＋ Whisper 轉錄與本地校對｜{sv_txt}）**")
        l1, l2, l3, l4, l5 = st.columns([0.85, 0.95, 1.15, 1.15, 1.15], vertical_alignment="bottom")
        with l1:
            p_res = st.selectbox("Proxy 解析度", options=["480p", "720p"], index=0, key="pipe_proxy_res")
        with l2:
            p_nvenc = st.checkbox("NVENC GPU 加速", value=nvenc_ok, disabled=not nvenc_ok, key="pipe_nvenc")
        with l3:
            p_wh_model = st.selectbox("Whisper 模型", options=WHISPER_MODEL_OPTIONS, index=0, key="pipe_wh_model")
        with l4:
            if oll_ready and oll_models:
                p_oll_model = st.selectbox("本地校對模型", options=oll_models, index=0, key="pipe_oll_model")
                p_enable_oll = True
            else:
                p_oll_model = ""
                p_enable_oll = False
                st.selectbox("本地校對模型", options=["（Ollama 未連線）"], disabled=True, key="pipe_oll_empty")
        with l5:
            gl_store = load_glossary_store()
            gl_cats = list(gl_store["categories"].keys())  # type: ignore[union-attr]
            gl_active = str(gl_store["active_category"])
            p_gl_cat = st.selectbox(
                "專有名詞辭庫",
                options=gl_cats,
                index=gl_cats.index(gl_active) if gl_active in gl_cats else 0,
                key="pipe_gl_cat",
            )
            p_gl_terms = load_local_glossary(p_gl_cat)

    with st.container(border=True):
        st.markdown("**② 雲端 Batch 分析 ＋ Premiere XML（50% 半價｜抗 503｜送出可關機）**")
        g1, g2, g3 = st.columns([1.0, 1.1, 1.4], vertical_alignment="bottom")
        with g1:
            p_gem_model = st.selectbox("Gemini 模型", options=GEMINI_MODEL_OPTIONS, index=0, key="pipe_gem_model")
        with g2:
            p_gem_mode = st.selectbox(
                "影片處理模式",
                options=["agentic", "static_1fps", "static_2fps_reasoning"],
                index=0,
                format_func=lambda m: {
                    "agentic": "Agentic 動態讀取",
                    "static_1fps": "Static 1 FPS",
                    "static_2fps_reasoning": "Static 2 FPS＋推理",
                }[m],
                key="pipe_gem_mode",
            )
        with g3:
            all_tpls = _build_all_criteria_templates()
            p_tpl_name = st.selectbox("套用剪輯風格", options=list(all_tpls.keys()), index=0, key="pipe_style_tpl")
            p_criteria = all_tpls[p_tpl_name]

        x1, x2, _ = st.columns([1.15, 0.85, 1.5], vertical_alignment="bottom")
        with x1:
            p_cut_choice = st.segmented_control(
                "粗剪軌",
                options=["無", "🟢 僅保留", "🟢+🟡"],
                default="🟢+🟡",
                key="pipe_cut_mode",
            )
            p_cut_mode: AutoCutMode = {
                "無": "none",
                "🟢 僅保留": "green",
                "🟢+🟡": "green_yellow",
            }.get(str(p_cut_choice or "🟢+🟡"), "green_yellow")  # type: ignore[assignment]
        with x2:
            p_norm_audio = st.checkbox(
                "音量正規化",
                value=True,
                help="以 EBU R128 (-16 LUFS) 計算增益並加入防爆音壓峰關鍵幀（-1.5 dBFS 上限）。",
                key="pipe_norm_audio",
            )

    # Show cross-folder status preview table + Batch 50% cost estimate
    queued_videos = [Path(p) for p in active_q_paths]
    proxy_todo = 0
    stt_todo = 0
    durs: list[float] = []
    if queued_videos:
        prev_rows = []
        for orig_p in queued_videos:
            durs.append(_cached_probe_duration(str(orig_p), orig_p.stat().st_mtime))
            has_px = bool(
                find_existing_proxy_for_original(orig_p, p_res)
                and find_existing_wav_for_original(orig_p)
            )
            if not has_px:
                proxy_todo += 1
            has_stt = bool(
                find_exact_srt_for_original(orig_p, p_oll_model, enable_proofread=p_enable_oll)
            )
            if not has_stt:
                stt_todo += 1
            prev_models = _get_existing_analysis_models_for_video(orig_p)
            if not prev_models:
                gem_st = "🆕 尚未分析"
            else:
                tags = "、".join(dict.fromkeys(short_model_tag(m) for m, _ in prev_models))
                gem_st = f"✅ 已分析（{tags}）" if (p_gem_model, p_gem_mode) in prev_models else f"📝 其他（{tags}）"
            prev_rows.append(
                {
                    "來源資料夾": orig_p.parent.name,
                    "原片檔名": orig_p.name,
                    "Proxy＋WAV": "⏭️ 已有" if has_px else "⏳ 待轉檔",
                    "轉錄校對": "⏭️ 已有" if has_stt else "⏳ 待執行",
                    "Gemini 紀錄": gem_st,
                }
            )
        st.dataframe(pd.DataFrame(prev_rows), use_container_width=True, hide_index=True)

        _render_cost_estimate_box(
            durs,
            [(p_gem_model, p_gem_mode)],
            "flex",  # Cloud Batch uses the exact same 50% discount rate as Flex
            transcript_chars=int(sum(durs) * 7),
        )

    pipe_running = is_pipeline_running()
    can_pipe = bool(ff_ready and gem_ready and queued_videos and not pipe_running)
    if st.button(
        f"📦 啟動背景批次分析（{len(queued_videos)} 支｜轉檔 → 轉錄校對 → 送出雲端 Batch 半價）",
        type="primary",
        use_container_width=True,
        disabled=not can_pipe,
        key="tab5_run_pipeline_btn",
    ):
        est_pipe = estimate_analysis_cost(
            durations_sec=durs,
            model=p_gem_model,
            mode=p_gem_mode,  # type: ignore[arg-type]
            service_tier="flex",
            transcript_chars=int(sum(durs) * 7),
        )
        _pipeline_confirm_dialog(
            total_count=len(queued_videos),
            proxy_todo=proxy_todo,
            stt_todo=stt_todo,
            total_min=sum(durs) / 60.0,
            gemini_model=p_gem_model,
            gemini_mode=p_gem_mode,
            est_twd_mid=float(est_pipe["effective_twd_mid"]),
        )

    if st.session_state.pop("_pipe_confirmed", False) and queued_videos and not pipe_running:
        cuda_ok = bool(get_cuda_info().get("cuda_available"))
        try:
            start_full_pipeline_job(
                original_videos=queued_videos,
                proxy_resolution=p_res,  # type: ignore[arg-type]
                use_nvenc=p_nvenc,
                whisper_model=p_wh_model,
                whisper_device="cuda" if cuda_ok else "cpu",
                whisper_compute="float16" if cuda_ok else "int8",
                glossary_terms=p_gl_terms,
                ollama_model=p_oll_model,
                enable_proofread=p_enable_oll,
                gemini_model=p_gem_model,
                gemini_mode=p_gem_mode,  # type: ignore[arg-type]
                criteria=p_criteria,
                auto_export_xml=True,
                auto_cut_mode=p_cut_mode,
                normalize_audio=p_norm_audio,
            )
            st.toast("一鍵批次管線已於背景啟動！", icon="🚀")
            st.rerun()
        except Exception as exc:
            st.error(f"啟動管線失敗：{exc}")

    p_state = get_pipeline_state()
    if p_state is not None:
        if p_state.status == "running":
            _render_live_pipeline_monitor()
        else:
            with st.container(border=True):
                pc1, pc2 = st.columns([3.5, 0.9], vertical_alignment="center")
                p_badge = {"completed": "✅", "stopped": "⏹️", "failed": "❌"}.get(p_state.status, "📌")
                pc1.markdown(f"**{p_badge} 最近一次一鍵管線紀錄**（{p_state.started_at[:16]}）")
                if pc2.button("清除紀錄", use_container_width=True, key="tab5_pipe_clear_btn"):
                    clear_pipeline_state()
                    st.rerun()
                if p_state.status == "completed":
                    st.success(p_state.current_message)
                elif p_state.status == "stopped":
                    st.warning(p_state.current_message)
                else:
                    st.error(p_state.current_message)
                _render_pipeline_table(p_state)

    st.divider()
    _render_cloud_batch_inbox("tab5", gem_ready)


def main() -> None:
    _inject_ui_css()
    env_status = _render_sidebar()

    tab1, tab2, tab3, tab4_batch, tab5_ab = st.tabs(
        [
            "🎬 FFmpeg 轉檔器",
            "📝 Whisper 轉錄器",
            "🤖 Gemini 剪輯助手",
            "📦 背景批次分析",
            "⚖️ A/B 分析與風格萃取",
        ]
    )

    with tab1:
        _render_tab1_ffmpeg(env_status)

    with tab2:
        _render_tab2_whisper(env_status)

    with tab3:
        _render_tab3_gemini(env_status)

    with tab4_batch:
        _render_tab5_full_pipeline(env_status)

    with tab5_ab:
        _render_tab4_ab_and_style(env_status)


if __name__ == "__main__":
    main()
