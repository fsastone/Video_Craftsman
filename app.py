"""Video_Craftsman — Local Streamlit Web UI for video post-production workflows."""

from __future__ import annotations

from datetime import datetime
import html
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Optional

import pandas as pd
import streamlit as st

from core.config import (
    AUDIO_DIR,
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
    clean_user_path,
    ensure_workspace_dirs,
    list_video_files,
    load_env,
    load_local_glossary,
    save_local_glossary,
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
    DEFAULT_PROMPT_TEMPLATES,
    GEMINI_MODEL_OPTIONS,
    USD_TO_TWD,
    AnalysisRun,
    GeminiAnalyzerError,
    analyze_video,
    estimate_analysis_cost,
    list_analysis_run_files,
    load_analysis_run,
    run_ab_analysis,
    save_analysis_run,
)
from core.whisper_engine import (
    WHISPER_MODEL_OPTIONS,
    TranscriptResult,
    WhisperEngineError,
    build_initial_prompt,
    export_transcript_outputs,
    get_cuda_info,
    proofread_with_ollama,
    segments_to_compact_text,
    segments_to_srt,
    split_segments_by_max_chars,
    transcribe_media,
)
from core.xml_exporter import EditSegment, export_premiere_xml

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
    for suffix in ("_proxy_480p", "_proxy_720p", "_16k_mono"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _find_existing_ffmpeg_outputs(src_path: Path, orig_size_bytes: int) -> list[tuple[str, Path, str]]:
    """Detect existing proxy MP4 and Whisper WAV on disk for a source video."""
    stem = _canonical_stem(src_path)
    found: list[tuple[str, Path, str]] = []
    for p in sorted(PROXIES_DIR.glob(f"{stem}_proxy_*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
        sz = p.stat().st_size
        saved = (1 - sz / orig_size_bytes) * 100 if orig_size_bytes > 0 else 0.0
        found.append(("既有 Proxy", p, f"{_format_size(sz)}（省 {saved:.1f}%）"))
    wav = AUDIO_DIR / f"{stem}_16k_mono.wav"
    if wav.is_file():
        found.append(("既有 WAV", wav, _format_size(wav.stat().st_size)))
    return found


def _load_persisted_transcript(
    selected_input: Optional[Path],
) -> tuple[Optional[TranscriptResult], dict[str, Path], Optional[Path]]:
    """Auto-load existing transcript JSON from workspace/outputs (matches selected file or newest)."""
    target_json: Optional[Path] = None
    if selected_input is not None:
        cand = OUTPUTS_DIR / f"{_canonical_stem(selected_input)}_transcript.json"
        if cand.is_file():
            target_json = cand
    if target_json is None:
        all_tr = sorted(
            OUTPUTS_DIR.glob("*_transcript.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if all_tr:
            target_json = all_tr[0]
    if target_json is None:
        return None, {}, None

    try:
        res = TranscriptResult.model_validate_json(target_json.read_text(encoding="utf-8"))
    except Exception:
        return None, {}, None

    stem = target_json.stem[: -len("_transcript")]
    files: dict[str, Path] = {"json": target_json}
    for key, fname in (
        ("srt", f"{stem}.srt"),
        ("compact", f"{stem}_compact.txt"),
        ("proofread_srt", f"{stem}_proofread.srt"),
        ("proofread_compact", f"{stem}_proofread_compact.txt"),
    ):
        p = OUTPUTS_DIR / fname
        if p.is_file():
            files[key] = p
    return res, files, target_json


def _load_persisted_analysis(
    selected_proxy: Optional[Path],
) -> tuple[list[AnalysisRun], int, Optional[Path]]:
    """Auto-load latest saved Gemini AnalysisRun from workspace/outputs (matches selected proxy or newest)."""
    all_runs = list_analysis_run_files(OUTPUTS_DIR)
    if not all_runs:
        return [], 0, None

    matched: list[Path] = []
    if selected_proxy is not None:
        stem = _canonical_stem(selected_proxy)
        matched = [p for p in all_runs if p.name.startswith(f"{stem}_analysis_")]

    pool = matched if matched else all_runs
    newest = pool[0]
    try:
        run = load_analysis_run(newest)
        return [run], len(pool), newest
    except Exception:
        return [], 0, None


def _render_file_action_row(label: str, path: Path, meta: str, key: str) -> None:
    """Render a compact single-line result row with inline Open File & Open Folder buttons."""
    c_info, c_open, c_dir = st.columns([4.4, 0.9, 0.9], vertical_alignment="center")
    c_info.markdown(f"**{label}**：`{path.name}`　{meta}")
    if c_open.button("📂 開啟", key=f"{key}_open", use_container_width=True):
        _open_local_file(path)
    if c_dir.button("📁 位置", key=f"{key}_dir", use_container_width=True):
        _reveal_in_explorer(path)


def _get_env_status(force_refresh: bool = False) -> dict[str, dict[str, object]]:
    if force_refresh or "env_status" not in st.session_state:
        load_env(override=True)
        st.session_state["env_status"] = {
            "gemini": check_gemini_status(),
            "ffmpeg": check_ffmpeg_status(),
            "ollama": check_ollama_status(),
        }
    return st.session_state["env_status"]


@st.cache_data(show_spinner=False)
def _cached_probe_duration(path_str: str, mtime: float) -> float:
    """Cache ffprobe duration per (file path, mtime) for instant cost estimation in UI."""
    try:
        return probe_media(path_str).duration_sec
    except Exception:
        return 0.0


def _render_sidebar() -> dict[str, dict[str, object]]:
    with st.sidebar:
        st.title("🎬 Video_Craftsman")
        st.caption("本機影音前製與 AI 剪輯輔助")

        h_col, r_col = st.columns([3.6, 1.0], vertical_alignment="center")
        h_col.subheader("服務狀態")
        refresh = r_col.button("🔄", help="重新檢測環境狀態", key="sidebar_refresh", use_container_width=True)
        status = _get_env_status(force_refresh=refresh)

        ff = status["ffmpeg"]
        if ff["ready"]:
            st.success("🟢 **FFmpeg**")
        else:
            st.error("🔴 **FFmpeg**")

        gem = status["gemini"]
        if gem["ready"]:
            st.success("🟢 **Gemini API**")
        else:
            st.warning("🟡 **Gemini API**（未設定）")

        oll = status["ollama"]
        if oll["ready"]:
            st.success("🟢 **Ollama**")
        else:
            st.info("⚪ **Ollama**（未連線）")

        with st.expander("環境詳情", expanded=False):
            st.caption(f"FFmpeg：{ff.get('version') or '未偵測'}")
            st.caption(f"Gemini：{gem.get('message')}")
            oll_models = list(oll.get("models", []))
            if oll_models:
                shown = ", ".join(oll_models[:5])
                suffix = f" …等共 {len(oll_models)} 個" if len(oll_models) > 5 else ""
                st.caption(f"Ollama 模型：{shown}{suffix}")
            else:
                st.caption(f"Ollama：{oll.get('message')}")

        st.divider()
        ws_escaped = html.escape(str(WORKSPACE_DIR), quote=True)
        w_col, o_col = st.columns([3.6, 1.0], vertical_alignment="center")
        w_col.markdown(
            f'<h3 style="margin:0;padding:0;cursor:help;" title="{ws_escaped}">工作資料夾 ⓘ</h3>',
            unsafe_allow_html=True,
        )
        if o_col.button("📂", help=f"開啟工作資料夾：{WORKSPACE_DIR}", key="sidebar_open_ws", use_container_width=True):
            _open_local_file(WORKSPACE_DIR)

        sample_count = len(list_video_files(SAMPLES_DIR))
        proxy_count = len(list_video_files(PROXIES_DIR))
        audio_count = len(list(AUDIO_DIR.glob("*.wav"))) if AUDIO_DIR.exists() else 0
        output_count = (
            len([p for p in OUTPUTS_DIR.iterdir() if p.is_file()])
            if OUTPUTS_DIR.exists()
            else 0
        )

        st.markdown(
            f"- `samples/`（原片）：**{sample_count}**\n"
            f"- `proxies/`（代理）：**{proxy_count}**\n"
            f"- `audio/`（WAV）：**{audio_count}**\n"
            f"- `outputs/`（輸出）：**{output_count}**"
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


def _select_video_source() -> Optional[Path]:
    st.subheader("1. 選取來源影片（保留本機真實絕對路徑）")
    pick_mode = st.radio(
        "選取方式",
        options=["從資料夾選取", "直接貼上檔案絕對路徑"],
        horizontal=True,
        label_visibility="collapsed",
    )

    selected_path: Optional[Path] = None

    if pick_mode == "從資料夾選取":
        col_dir, col_refresh = st.columns([5, 1])
        with col_dir:
            folder_input = st.text_input(
                "掃描資料夾路徑（預設為 workspace/samples）",
                value=str(SAMPLES_DIR),
                key="tab1_scan_folder",
            )
        with col_refresh:
            st.write("")
            st.write("")
            st.button("重新掃描", key="tab1_rescan_btn", use_container_width=True)

        scan_dir = clean_user_path(folder_input)
        videos = list_video_files(scan_dir)
        if not scan_dir.exists():
            st.warning(f"資料夾不存在：`{scan_dir}`")
        elif not videos:
            st.info(
                f"目前資料夾內尚無影片檔案。請將測試影片放入 `{scan_dir}` 後點擊「重新掃描」，"
                "或切換為「直接貼上檔案絕對路徑」。"
            )
        else:
            selected_path = st.selectbox(
                f"找到 {len(videos)} 支影片，請選擇：",
                options=videos,
                format_func=lambda p: f"{p.name}  ({_format_size(p.stat().st_size)})",
                key="tab1_selected_video",
            )
    else:
        raw_input = st.text_input(
            "本機影片絕對路徑（支援 Windows「複製路徑」直接貼上）",
            placeholder=r'例如：D:\Videos\lesson_01.mp4',
            key="tab1_manual_video_path",
        )
        if raw_input.strip():
            candidate = clean_user_path(raw_input)
            if candidate.is_file():
                selected_path = candidate.resolve()
            else:
                st.error(f"找不到檔案：`{candidate}`")

    return selected_path


def _render_workspace_inventory() -> None:
    with st.expander("📂 最近產出的 Proxy 與 WAV（最多顯示 10 筆）", expanded=False):
        col_p, col_a = st.columns(2)
        with col_p:
            p_h, p_b = st.columns([3.2, 1.2], vertical_alignment="center")
            p_h.markdown("**Proxies (`proxies/`)**")
            if p_b.button("📂 開啟", key="inv_open_proxies", use_container_width=True):
                _open_local_file(PROXIES_DIR)
            proxy_files = sorted(
                list_video_files(PROXIES_DIR),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not proxy_files:
                st.caption("尚無檔案")
            else:
                for pf in proxy_files[:10]:
                    stat = pf.stat()
                    ts = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                    st.markdown(f"- `{pf.name}` — {_format_size(stat.st_size)}（{ts}）")
                if len(proxy_files) > 10:
                    st.caption(f"…另有 {len(proxy_files) - 10} 檔")
        with col_a:
            a_h, a_b = st.columns([3.2, 1.2], vertical_alignment="center")
            a_h.markdown("**Whisper WAV (`audio/`)**")
            if a_b.button("📂 開啟", key="inv_open_audio", use_container_width=True):
                _open_local_file(AUDIO_DIR)
            wav_files = sorted(
                AUDIO_DIR.glob("*.wav"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not wav_files:
                st.caption("尚無檔案")
            else:
                for wf in wav_files[:10]:
                    stat = wf.stat()
                    ts = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                    st.markdown(f"- `{wf.name}` — {_format_size(stat.st_size)}（{ts}）")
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
        options=["單一檔案（完整檢測＋自訂轉檔）", "多檔批次（一鍵壓 Proxy + WAV）"],
        horizontal=True,
        key="tab1_workflow_mode",
    )

    if tab1_workflow == "多檔批次（一鍵壓 Proxy + WAV）":
        st.subheader("1. 批次選取影片")
        col_dir, col_ref = st.columns([5, 1])
        with col_dir:
            batch_folder = st.text_input(
                "掃描資料夾路徑",
                value=str(SAMPLES_DIR),
                key="tab1_batch_folder",
            )
        with col_ref:
            st.write("")
            st.write("")
            st.button("重新掃描", key="tab1_batch_rescan", use_container_width=True)

        videos = list_video_files(clean_user_path(batch_folder))
        if not videos:
            st.info(f"`{batch_folder}` 內尚無影片檔案。")
        else:
            select_all = st.checkbox(f"全選所有影片（共 {len(videos)} 支）", value=True, key="tab1_batch_all")
            selected_batch = st.multiselect(
                "選擇要批次轉檔的影片：",
                options=videos,
                default=videos if select_all else [],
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
                        if b_action == "Proxy + WAV":
                            res_map = create_proxy_and_audio(vpath, resolution=b_res, video_bitrate_mbps=b_br, use_nvenc=b_nvenc, progress_callback=_b_cb)
                            out_desc = f"Proxy {_format_size(res_map['proxy'].stat().st_size)} + WAV {_format_size(res_map['audio'].stat().st_size)}"
                        elif b_action == "僅 Proxy":
                            p_out = create_proxy(vpath, resolution=b_res, video_bitrate_mbps=b_br, use_nvenc=b_nvenc, progress_callback=_b_cb)
                            out_desc = f"Proxy {_format_size(p_out.stat().st_size)}"
                        else:
                            w_out = extract_whisper_audio(vpath, progress_callback=_b_cb)
                            out_desc = f"WAV {_format_size(w_out.stat().st_size)}"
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
                help="480p 體積最小、上傳 Gemini 最快；若需更細緻的手部特寫可選 720p。",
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
    return [t.strip() for t in normalized.split(",") if t.strip()]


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

    if tab2_workflow == "多檔批次轉錄":
        batch_src_type = st.radio(
            "批次來源",
            options=["workspace/audio 內的 WAV", "workspace/samples 內的影片（自動抽 WAV）"],
            horizontal=True,
            key="tab2_batch_src_type",
        )
        candidates = (
            sorted(AUDIO_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
            if batch_src_type.startswith("workspace/audio")
            else list_video_files(SAMPLES_DIR)
        )
        if not candidates:
            st.info("目前來源資料夾尚無檔案。")
        else:
            sel_all = st.checkbox(f"全選全部檔案（共 {len(candidates)} 檔）", value=True, key="tab2_batch_all")
            selected_batch_inputs = st.multiselect(
                "選擇要批次轉錄的檔案：",
                options=candidates,
                default=candidates if sel_all else [],
                format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                key="tab2_batch_files",
            )
    else:
        source_mode = st.radio(
            "輸入類型",
            options=["從 workspace/audio 選取 WAV", "從 workspace/samples 選取影片（自動抽音訊）", "直接貼上音訊／影片絕對路徑"],
            horizontal=True,
            key="tab2_source_mode",
        )

        if source_mode == "從 workspace/audio 選取 WAV":
            wavs = sorted(AUDIO_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not wavs:
                st.info(
                    f"`{AUDIO_DIR}` 內尚無 `.wav` 檔案。請先在「FFmpeg 轉檔器」抽取音訊，或切換為直接選取影片。"
                )
            else:
                selected_input = st.selectbox(
                    f"選擇 16kHz WAV 音訊檔（共 {len(wavs)} 檔）：",
                    options=wavs,
                    format_func=lambda p: f"{p.name}  ({_format_size(p.stat().st_size)})",
                    key="tab2_wav_select",
                )
        elif source_mode == "從 workspace/samples 選取影片（自動抽音訊）":
            videos = list_video_files(SAMPLES_DIR)
            if not videos:
                st.info(f"`{SAMPLES_DIR}` 內尚無影片檔案。")
            else:
                selected_input = st.selectbox(
                    f"選擇影片檔（將自動呼叫模組 1 抽取 WAV，共 {len(videos)} 檔）：",
                    options=videos,
                    format_func=lambda p: f"{p.name}  ({_format_size(p.stat().st_size)})",
                    key="tab2_video_select",
                )
        else:
            raw_in = st.text_input(
                "本機 `.wav` 或影片絕對路徑",
                placeholder=r"例如：D:\Video_Craftsman\workspace\audio\lesson_16k_mono.wav",
                key="tab2_manual_path",
            )
            if raw_in.strip():
                cand = clean_user_path(raw_in)
                if cand.is_file():
                    selected_input = cand.resolve()
                else:
                    st.error(f"找不到檔案：`{cand}`")

    st.divider()
    st.subheader("2. Whisper 轉錄參數與專有名詞提示")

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

    with st.expander("📖 Whisper 模型、裝置與精度速查指南", expanded=False):
        st.markdown(
            "- **模型選擇**：繁中專業教學首選 **`large-v3-turbo`**（準度近 `large-v3` 但快 4 倍）；`small`/`base`/`tiny` 雖快但對解剖詞彙容錯低。\n"
            "- **運算裝置**：`cuda` 透過 NVIDIA GPU 數千核心平行運算，2 分鐘音訊僅約 9 秒；`cpu` 則需約 40～90 秒。\n"
            "- **計算精度**：`float16` 為 RTX GPU 最佳預設；`int8` 透過量化把權重壓小省顯存（CPU 模式建議用 `int8`）；`float32` 僅在舊硬體不支援半精度時使用。"
        )

    opt_col1, opt_col2 = st.columns([2.2, 1.0])
    local_glossary = load_local_glossary()
    with opt_col1:
        g_hdr, g_save_col = st.columns([3.5, 1.0], vertical_alignment="center")
        g_hdr.caption("專有名詞辭庫（僅存於本機 `workspace/glossary.json`，不上傳 Git）")
        save_glossary_btn = g_save_col.button("💾 儲存辭庫", key="tab2_save_glossary", use_container_width=True)
        glossary_text = st.text_area(
            "專有名詞提示清單",
            value="、".join(local_glossary),
            height=80,
            label_visibility="collapsed",
            placeholder="以頓號或逗號分隔輸入領域專有名詞（將同步用於 Whisper 與本地模型校對）",
            key="tab2_glossary",
        )
        if save_glossary_btn:
            saved_terms = _parse_glossary_input(glossary_text)
            save_local_glossary(saved_terms)
            st.toast(f"已儲存 {len(saved_terms)} 筆專有名詞至本機辭庫", icon="💾")
    with opt_col2:
        max_chars = st.slider(
            "SRT 每行字數上限",
            min_value=10,
            max_value=30,
            value=15,
            key="tab2_max_chars",
        )
        vad_filter = st.checkbox(
            "啟用 Silero VAD 靜音過濾",
            value=True,
            help="過濾空白停頓以減少 Whisper 幻覺重複字。",
            key="tab2_vad",
        )

    st.divider()
    st.subheader("3. 本地模型字幕校對")

    oll_status = env_status["ollama"]
    oll_ready = bool(oll_status["ready"])
    detected_models = list(oll_status.get("models", []))
    has_local_models = len(detected_models) > 0

    persisted_tr, persisted_files, persisted_json = _load_persisted_transcript(selected_input)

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
            value=False,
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

    with oll_col3:
        if tab2_workflow == "多檔批次轉錄":
            run_batch_stt = st.button(
                f"🎙️ 批次轉錄（{len(selected_batch_inputs)} 檔）",
                type="primary",
                use_container_width=True,
                disabled=len(selected_batch_inputs) == 0,
                key="tab2_batch_run_btn",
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
            glossary_terms = _parse_glossary_input(glossary_text)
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
                            progress_callback=_b_oll_cb,
                        )
                    exported = export_transcript_outputs(result, max_chars_per_line=max_chars)
                    rows.append({
                        "檔案": item_path.name,
                        "時長": f"{result.duration_sec:.1f}s",
                        "輸出 SRT": exported["srt"].name,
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
        return

    if run_proofread_only and persisted_tr and ollama_model:
        progress_bar = st.progress(0.0)
        status_box = st.empty()
        glossary_terms = _parse_glossary_input(glossary_text)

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
                progress_callback=_po_cb,
            )
            progress_bar.progress(0.98)
            status_box.info("匯出校對版字幕檔（98%）...")
            exported = export_transcript_outputs(persisted_tr, max_chars_per_line=max_chars)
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
        glossary_terms = _parse_glossary_input(glossary_text)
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
                    progress_callback=_oll_progress,
                )

            progress_bar.progress(0.98)
            status_box.info("匯出字幕檔（98%）...")
            exported = export_transcript_outputs(result, max_chars_per_line=max_chars)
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
        st.subheader("4. 轉錄結果")
        if restored_caption:
            st.caption(restored_caption)

        raw_wrapped = split_segments_by_max_chars(last_result.segments, max_chars=last_max_chars)
        srt_text = segments_to_srt(raw_wrapped)

        elapsed_part = f" ｜ 耗時：**{last_elapsed:.1f}s**" if last_elapsed > 0 else ""
        st.caption(
            f"模型：**{last_result.model_name}** ｜ 語言：**{last_result.language}** ({last_result.language_probability * 100:.0f}%) ｜ "
            f"時長：**{last_result.duration_sec:.1f}s** ｜ 字幕：**{len(raw_wrapped)} 條**{elapsed_part}"
        )

        # Workflow order: Original SRT first, then Proofread SRT (hide internal JSON & compact intermediates)
        for fkey, flbl in (("srt", "原始版字幕"), ("proofread_srt", "校對版字幕")):
            fpath = last_files.get(fkey)
            if fpath and fpath.exists():
                _render_file_action_row(
                    flbl,
                    fpath,
                    _format_size(fpath.stat().st_size),
                    key=f"tab2_out_{fkey}",
                )

        if last_result.proofread_segments:
            pr_wrapped = split_segments_by_max_chars(
                last_result.proofread_segments, max_chars=last_max_chars
            )
            c_raw, c_pr = st.columns(2)
            with c_raw:
                st.caption("原始版字幕 (Whisper)")
                st.text_area("raw_srt", value=srt_text, height=300, label_visibility="collapsed")
            with c_pr:
                st.caption(f"校對版字幕 ({last_result.proofread_model})")
                st.text_area(
                    "pr_srt",
                    value=segments_to_srt(pr_wrapped),
                    height=300,
                    label_visibility="collapsed",
                )
        else:
            st.caption("原始版字幕預覽")
            st.text_area("srt_preview", value=srt_text, height=300, label_visibility="collapsed")


def _guess_original_video_for_proxy(proxy_path: Path) -> str:
    """Try to match a proxy file back to its original high-res video in workspace/samples."""
    stem = proxy_path.stem
    for suffix in ("_proxy_480p", "_proxy_720p"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for sample in list_video_files(SAMPLES_DIR):
        if sample.stem == stem:
            return str(sample.resolve())
    return ""


def _segments_to_dataframe(segments: list[EditSegment]) -> pd.DataFrame:
    label_display = {
        "keep_key_technique": "🟢 保留重點 (keep)",
        "cut_stutter_repeat": "🔴 口吃可刪 (cut)",
        "review_uncertain": "🟡 待確認 (review)",
    }
    rows = []
    for idx, seg in enumerate(segments, start=1):
        rows.append(
            {
                "#": idx,
                "開始 (s)": round(seg.start_sec, 2),
                "結束 (s)": round(seg.end_sec, 2),
                "長度 (s)": round(max(0.0, seg.end_sec - seg.start_sec), 2),
                "標籤": label_display.get(seg.label, seg.label),
                "判斷說明": seg.reason,
            }
        )
    return pd.DataFrame(rows)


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


def _guess_compact_transcript_for_proxy(proxy_path: Path) -> Optional[Path]:
    """Try to match a proxy file to its Module 2 *_compact.txt transcript in workspace/outputs."""
    stem = proxy_path.stem
    for suffix in ("_proxy_480p", "_proxy_720p"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for cand_name in (f"{stem}_proofread_compact.txt", f"{stem}_compact.txt"):
        cand = OUTPUTS_DIR / cand_name
        if cand.is_file():
            return cand
    return None


def _render_cost_estimate_box(
    durations_sec: list[float],
    configs: list[tuple[str, str]],
    service_tier: str,
    transcript_chars: int = 0,
) -> None:
    """Display pre-call token and USD/TWD cost estimation card right above the API execute button."""
    if not durations_sec or not configs:
        return

    total_in_low = 0
    total_in_high = 0
    total_out = 0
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
        )
        total_in_low += int(est["input_tokens_low"])
        total_in_high += int(est["input_tokens_high"])
        total_out += int(est["output_tokens_est"])
        total_std_mid += float(est["standard_usd_mid"])
        total_eff_low += float(est["effective_usd_low"])
        total_eff_high += float(est["effective_usd_high"])
        total_eff_mid += float(est["effective_usd_mid"])
        note = str(est["pricing_note"])
        if note:
            notes.append(f"`{model_name}`：{note}")

    total_min = sum(durations_sec) / 60.0
    tier_badge = "Flex 半價模式（-50%）" if service_tier == "flex" else "Standard 即時模式"

    with st.container(border=True):
        st.markdown(
            f"**💰 呼叫前 Token 與花費預估**（共 **{len(durations_sec)}** 支影片、總長 **{total_min:.1f} 分鐘**｜{tier_badge}）"
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("預估輸入 Tokens", f"{total_in_low:,} ~ {total_in_high:,}")
        c2.metric("預估輸出 Tokens", f"~{total_out:,}")
        c3.metric(
            "預估花費 (USD)",
            f"${total_eff_mid:.4f}",
            delta=f"省 ${total_std_mid - total_eff_mid:.4f}" if service_tier == "flex" else None,
            delta_color="normal",
        )
        c4.metric(
            "約合台幣 (TWD)",
            f"NT${total_eff_mid * USD_TO_TWD:.2f}",
            help=f"區間約 NT${total_eff_low * USD_TO_TWD:.2f} ~ NT${total_eff_high * USD_TO_TWD:.2f}（匯率 {USD_TO_TWD}）",
        )
        if notes:
            st.caption("計費說明：" + " ｜ ".join(dict.fromkeys(notes)) + "（若在免費額度內則實際為 $0）")


def _render_analysis_run_card(run: AnalysisRun, key_prefix: str, compact_ab: bool = False) -> None:
    stats = _segment_stats(run.segments)
    keep_n, keep_s = stats["keep_key_technique"]
    cut_n, cut_s = stats["cut_stutter_repeat"]
    rev_n, rev_s = stats["review_uncertain"]
    total_tok = run.token_usage.get("total_token_count", 0)
    cost_part = f" · ${run.estimated_cost_usd:.4f}" if run.estimated_cost_usd else ""
    perf_text = f"{run.elapsed_sec}s · {total_tok:,} tok{cost_part}" if total_tok else f"{run.elapsed_sec}s"

    # Compact stats grid that never truncates with "..." even in 2-column A/B view
    st.markdown(
        f"""
        <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-bottom:10px;">
          <div style="padding:8px 10px;border:1px solid rgba(128,128,128,0.25);border-radius:8px;font-size:13px;">
            <div style="opacity:0.75;font-size:12px;">🟢 保留重點</div>
            <div style="font-weight:600;font-size:15px;">{keep_n} 段（{keep_s}s）</div>
          </div>
          <div style="padding:8px 10px;border:1px solid rgba(128,128,128,0.25);border-radius:8px;font-size:13px;">
            <div style="opacity:0.75;font-size:12px;">🔴 口吃可刪</div>
            <div style="font-weight:600;font-size:15px;">{cut_n} 段（{cut_s}s）</div>
          </div>
          <div style="padding:8px 10px;border:1px solid rgba(128,128,128,0.25);border-radius:8px;font-size:13px;">
            <div style="opacity:0.75;font-size:12px;">🟡 待確認</div>
            <div style="font-weight:600;font-size:15px;">{rev_n} 段（{rev_s}s）</div>
          </div>
          <div style="padding:8px 10px;border:1px solid rgba(128,128,128,0.25);border-radius:8px;font-size:13px;">
            <div style="opacity:0.75;font-size:12px;">⏱️ 耗時 / 用量</div>
            <div style="font-weight:600;font-size:14px;">{html.escape(perf_text)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Fixed-height summary box in A/B mode so left & right tables always stay horizontally aligned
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
        st.dataframe(
            _segments_to_dataframe(run.segments),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("此分析結果未回傳任何片段。")

    # Direct Premiere Pro XML export section
    ex_col1, ex_col2 = st.columns([1.6, 1.2], vertical_alignment="center")
    with ex_col1:
        include_auto_cut = st.checkbox(
            "附帶綠色保留片段粗剪軌",
            value=False,
            help="額外建立第二條粗剪 Sequence，僅串接綠色核心保留片段供快速對照。",
            key=f"{key_prefix}_auto_cut",
        )
    with ex_col2:
        do_export = st.button(
            "🎬 匯出 Premiere XML",
            type="primary",
            use_container_width=True,
            key=f"{key_prefix}_export_xml",
        )

    xml_state_key = f"exported_xml_{key_prefix}"
    if do_export:
        try:
            stem = Path(run.original_video_path).stem
            out_xml = OUTPUTS_DIR / f"{stem}_{run.run_id}.xml"
            xml_path = export_premiere_xml(
                original_video_path=run.original_video_path,
                segments=run.segments,
                output_path=out_xml,
                include_auto_cut_sequence=include_auto_cut,
            )
            st.session_state[xml_state_key] = xml_path
        except Exception as exc:
            st.error(f"XML 匯出失敗：{exc}")

    exported_xml: Optional[Path] = st.session_state.get(xml_state_key)
    if exported_xml is None:
        stem = Path(run.original_video_path).stem
        for cand_xml in (
            OUTPUTS_DIR / f"{stem}_{run.run_id}.xml",
            OUTPUTS_DIR / f"{stem}_premiere.xml",
        ):
            if cand_xml.is_file():
                exported_xml = cand_xml
                break
    if exported_xml and exported_xml.exists():
        _render_file_action_row(
            "Premiere XML",
            exported_xml,
            _format_size(exported_xml.stat().st_size),
            key=f"{key_prefix}_xml_open",
        )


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
        options=["單一影片（支援 A/B 對照）", "多檔批次分析（適合搭 Flex 半價模式）"],
        horizontal=True,
        key="tab3_workflow_mode",
    )

    proxies = sorted(list_video_files(PROXIES_DIR), key=lambda p: p.stat().st_mtime, reverse=True)

    selected_proxy: Optional[Path] = None
    orig_path_str = ""
    transcript_text = ""
    batch_items: list[tuple[Path, str, Optional[Path]]] = []

    if tab3_workflow == "單一影片（支援 A/B 對照）":
        st.subheader("1. 選取代理影片與原片絕對路徑")
        col_proxy, col_orig = st.columns(2)
        with col_proxy:
            if proxies:
                selected_proxy = st.selectbox(
                    f"選擇代理影片（共 {len(proxies)} 檔）",
                    options=proxies,
                    format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                    key="tab3_proxy_select",
                )
            else:
                st.info(f"`{PROXIES_DIR}` 內尚無代理影片，請先於「FFmpeg 轉檔器」產生 Proxy。")
                manual_proxy = st.text_input("或直接貼上代理影片絕對路徑", key="tab3_manual_proxy")
                if manual_proxy.strip():
                    cand = clean_user_path(manual_proxy)
                    if cand.is_file():
                        selected_proxy = cand.resolve()

        guessed_orig = _guess_original_video_for_proxy(selected_proxy) if selected_proxy else ""
        with col_orig:
            orig_path_str = st.text_input(
                "對應的本機原始高畫質影片絕對路徑（寫入 Premiere XML 用）",
                value=guessed_orig,
                placeholder=r"例如：D:\Video_Craftsman\workspace\samples\lesson.mp4",
                key="tab3_orig_video_path",
            )
            if orig_path_str.strip() and not clean_user_path(orig_path_str).is_file():
                st.warning("提醒：此原片路徑目前在本機找不到，匯出 XML 前請確認路徑正確。")

        st.divider()
        st.subheader("2. 附加逐字稿與剪輯重點 Prompt（選填）")
        compact_files = sorted(
            OUTPUTS_DIR.glob("*_compact.txt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        t_col1, t_col2 = st.columns([1.2, 1.8])
        with t_col1:
            default_tr = _guess_compact_transcript_for_proxy(selected_proxy) if selected_proxy else None
            tr_options = ["（不附加逐字稿）"] + [str(p) for p in compact_files]
            default_tr_idx = tr_options.index(str(default_tr)) if (default_tr and str(default_tr) in tr_options) else 0
            transcript_choice = st.selectbox(
                "附加模組 2 精簡時間戳逐字稿（已自動配對）",
                options=tr_options,
                index=default_tr_idx,
                format_func=lambda x: x if x.startswith("（") else Path(x).name,
                key="tab3_transcript_select",
            )
            if not transcript_choice.startswith("（"):
                transcript_text = Path(transcript_choice).read_text(encoding="utf-8")
                st.caption(f"已載入逐字稿（{len(transcript_text.splitlines())} 行）")
        with t_col2:
            tpl_name = st.selectbox(
                "剪輯重點 Prompt 範本",
                options=list(DEFAULT_PROMPT_TEMPLATES.keys()),
                key="tab3_prompt_tpl",
            )
            prompt_instruction = st.text_area(
                "剪輯分析指示（可自由微調）",
                value=DEFAULT_PROMPT_TEMPLATES[tpl_name],
                height=105,
                key="tab3_prompt_text",
            )
    else:
        st.subheader("1. 批次選取代理影片（自動配對原片與逐字稿）")
        if not proxies:
            st.info(f"`{PROXIES_DIR}` 內尚無代理影片，請先於「FFmpeg 轉檔器」批次產生 Proxy。")
        else:
            sel_all = st.checkbox(f"全選所有代理影片（共 {len(proxies)} 檔）", value=True, key="tab3_batch_all")
            chosen_proxies = st.multiselect(
                "選擇要批次分析的代理影片：",
                options=proxies,
                default=proxies if sel_all else [],
                format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                key="tab3_batch_proxies",
            )
            auto_attach_tr = st.checkbox("自動附加同前綴的模組 2 精簡逐字稿（若有）", value=True, key="tab3_batch_tr")
            preview_rows = []
            for pp in chosen_proxies:
                orig_match = _guess_original_video_for_proxy(pp) or str(pp)
                tr_match = _guess_compact_transcript_for_proxy(pp) if auto_attach_tr else None
                batch_items.append((pp, orig_match, tr_match))
                preview_rows.append({
                    "代理影片": pp.name,
                    "配對原片": Path(orig_match).name,
                    "配對逐字稿": tr_match.name if tr_match else "（無）",
                })
            if preview_rows:
                st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

        st.subheader("2. 批次共用剪輯重點 Prompt")
        tpl_name = st.selectbox(
            "剪輯重點 Prompt 範本",
            options=list(DEFAULT_PROMPT_TEMPLATES.keys()),
            key="tab3_batch_prompt_tpl",
        )
        prompt_instruction = st.text_area(
            "剪輯分析指示",
            value=DEFAULT_PROMPT_TEMPLATES[tpl_name],
            height=95,
            key="tab3_batch_prompt_text",
        )

    st.divider()
    st.subheader("3. 模型、分析模式與 Flex 計費設定")

    a_col1, a_col2, a_col3 = st.columns([1.4, 1.5, 1.1])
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
            help="使用 Gemini Flex 計費層（直接半價，同步回傳但延遲約 1～15 分鐘，非常適合批次長片）。",
            key="tab3_use_flex",
        )
        service_tier = "flex" if use_flex else "standard"

    enable_ab = False
    model_b = GEMINI_MODEL_OPTIONS[1]
    mode_b = "static_1fps"
    auto_export_xml = True
    batch_auto_cut = False

    if tab3_workflow.startswith("單一"):
        enable_ab = st.checkbox(
            "啟用 A/B 雙組對照測試（共用單次影片上傳，比較兩個模型或模式）",
            value=False,
            key="tab3_enable_ab",
        )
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
        bx1, bx2 = st.columns(2)
        with bx1:
            auto_export_xml = st.checkbox("每支分析完成自動匯出 Premiere Pro XML", value=True, key="tab3_batch_xml")
        with bx2:
            batch_auto_cut = st.checkbox(
                "附帶綠色保留片段粗剪軌",
                value=False,
                disabled=not auto_export_xml,
                key="tab3_batch_autocut",
            )

    # Live pre-call Token & Cost estimation card
    if tab3_workflow.startswith("單一") and selected_proxy:
        dur = _cached_probe_duration(str(selected_proxy), selected_proxy.stat().st_mtime)
        cfgs = [(model_a, mode_a), (model_b, mode_b)] if enable_ab else [(model_a, mode_a)]
        _render_cost_estimate_box([dur], cfgs, service_tier, transcript_chars=len(transcript_text))
    elif not tab3_workflow.startswith("單一") and batch_items:
        durs = [_cached_probe_duration(str(pp), pp.stat().st_mtime) for pp, _, _ in batch_items]
        tr_chars = sum(len(tr.read_text(encoding="utf-8")) for _, _, tr in batch_items if tr and tr.is_file())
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
                        prompt_instruction=prompt_instruction,
                        transcript_text=transcript_text,
                        progress_callback=_gem_progress,
                    )
                    st.session_state["last_analysis_runs"] = runs
                    status_box.success("A/B 雙組分析完成並已儲存 JSON！可於下方檢視或切換至「A/B 比對與匯出」並列比對。")
                else:
                    run = analyze_video(
                        proxy_video_path=selected_proxy,
                        original_video_path=orig_path_str,
                        model=model_a,
                        mode=mode_a,
                        service_tier=service_tier,
                        prompt_instruction=prompt_instruction,
                        transcript_text=transcript_text,
                        progress_callback=_gem_progress,
                    )
                    saved_json = save_analysis_run(run)
                    st.session_state["last_analysis_runs"] = [run]
                    status_box.success(f"分析完成！結果已儲存至 `{saved_json.name}`")
            except (GeminiAnalyzerError, FileNotFoundError, Exception) as exc:
                status_box.error(f"分析失敗：{exc}")

        last_runs: list[AnalysisRun] = st.session_state.get("last_analysis_runs", [])
        restored_gem_caption: Optional[str] = None
        if not last_runs:
            persisted_runs, total_hist, newest_path = _load_persisted_analysis(selected_proxy)
            if persisted_runs and newest_path is not None:
                last_runs = persisted_runs
                ts = datetime.fromtimestamp(newest_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                restored_gem_caption = f"📌 已載入上次分析紀錄（{ts}｜共 {total_hist} 份）"

        if last_runs:
            st.divider()
            st.subheader("4. 最新分析結果")
            if restored_gem_caption:
                st.caption(restored_gem_caption)
            for idx, run in enumerate(last_runs):
                st.markdown(f"#### 方案 {chr(65 + idx)}：`{run.model}`｜`{run.mode}`｜`{run.service_tier}`")
                _render_analysis_run_card(run, key_prefix=f"tab3_run_{idx}", compact_ab=False)
    else:
        can_batch = bool(gem_ready and len(batch_items) > 0)
        run_batch_gem = st.button(
            f"🤖 開始批次 Gemini 分析（{len(batch_items)} 支影片" + ("｜Flex 半價" if use_flex else "") + "）",
            type="primary",
            use_container_width=True,
            disabled=not can_batch,
            key="tab3_batch_run_btn",
        )
        if run_batch_gem and batch_items:
            progress_bar = st.progress(0.0)
            status_box = st.empty()
            total = len(batch_items)
            rows: list[dict[str, str]] = []

            for idx, (pp, orig_p, tr_p) in enumerate(batch_items):
                def _bg_cb(ratio: float, msg: str, _i: int = idx, _name: str = pp.name) -> None:
                    progress_bar.progress(min(max((_i + ratio) / total, 0.0), 1.0))
                    status_box.info(f"[{_i + 1}/{total}] {_name} — {msg}")

                try:
                    tr_txt = tr_p.read_text(encoding="utf-8") if (tr_p and tr_p.is_file()) else ""
                    run = analyze_video(
                        proxy_video_path=pp,
                        original_video_path=orig_p,
                        model=model_a,
                        mode=mode_a,
                        service_tier=service_tier,
                        prompt_instruction=prompt_instruction,
                        transcript_text=tr_txt,
                        progress_callback=_bg_cb,
                    )
                    save_analysis_run(run)
                    xml_name = "—"
                    if auto_export_xml:
                        out_xml = OUTPUTS_DIR / f"{Path(orig_p).stem}_{run.run_id}.xml"
                        export_premiere_xml(
                            original_video_path=orig_p,
                            segments=run.segments,
                            output_path=out_xml,
                            include_auto_cut_sequence=batch_auto_cut,
                        )
                        xml_name = out_xml.name
                    rows.append({
                        "影片": pp.name,
                        "標記數": str(len(run.segments)),
                        "Tokens": f"{run.token_usage.get('total_token_count', 0):,}",
                        "估算花費": f"${run.estimated_cost_usd:.4f}",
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


def _render_tab4_ab_and_exports() -> None:
    st.subheader("1. A/B 分析結果並列比對")

    run_files = list_analysis_run_files(OUTPUTS_DIR)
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
                format_func=lambda p: p.name,
                key="tab4_select_a",
            )
        with col_b:
            default_b_idx = 1 if len(run_files) > 1 else 0
            file_b = st.selectbox(
                "選擇方案 B 分析檔（可選不同模型／模式對照）",
                options=run_files,
                index=default_b_idx,
                format_func=lambda p: p.name,
                key="tab4_select_b",
            )

        try:
            run_a = load_analysis_run(file_a)
            run_b = load_analysis_run(file_b)

            if file_a == file_b:
                st.caption("目前左右選擇相同檔案；累積兩組以上分析 JSON 後即可並列對照差異。")
                _render_analysis_run_card(run_a, key_prefix="tab4_single")
            else:
                left, right = st.columns(2)
                with left:
                    st.markdown(f"#### 方案 A：`{run_a.model}` / `{run_a.mode}`")
                    _render_analysis_run_card(run_a, key_prefix="tab4_a", compact_ab=True)
                with right:
                    st.markdown(f"#### 方案 B：`{run_b.model}` / `{run_b.mode}`")
                    _render_analysis_run_card(run_b, key_prefix="tab4_b", compact_ab=True)
        except Exception as exc:
            st.error(f"讀取分析 JSON 失敗：{exc}")

    st.divider()
    out_hdr, out_btn = st.columns([4.5, 1.2], vertical_alignment="center")
    out_hdr.subheader("2. 最近產出檔案")
    if out_btn.button("📂 開啟輸出資料夾", key="tab4_open_outputs_dir", use_container_width=True):
        _open_local_file(OUTPUTS_DIR)

    all_outputs = sorted(
        [p for p in OUTPUTS_DIR.iterdir() if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not all_outputs:
        st.caption("目前尚無輸出檔案。")
    else:
        if len(all_outputs) > 20:
            st.caption(f"僅顯示最近 20 筆（共 {len(all_outputs)} 檔，請點擊右上方開啟資料夾檢視全部）")
        for idx, fpath in enumerate(all_outputs[:20]):
            stat = fpath.stat()
            ts = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
            c_name, c_meta, c_open, c_dir = st.columns([3.6, 1.5, 0.85, 0.85], vertical_alignment="center")
            c_name.markdown(f"`{fpath.name}`")
            c_meta.caption(f"{_format_size(stat.st_size)}｜{ts}")
            if c_open.button("📂 開啟", key=f"tab4_open_{idx}_{fpath.name}", use_container_width=True):
                _open_local_file(fpath)
            if c_dir.button("📁 位置", key=f"tab4_dir_{idx}_{fpath.name}", use_container_width=True):
                _reveal_in_explorer(fpath)


def main() -> None:
    env_status = _render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎬 FFmpeg 轉檔器",
            "📝 Whisper 轉錄器",
            "🤖 Gemini 剪輯助手",
            "⚖️ A/B 比對與匯出",
        ]
    )

    with tab1:
        _render_tab1_ffmpeg(env_status)

    with tab2:
        _render_tab2_whisper(env_status)

    with tab3:
        _render_tab3_gemini(env_status)

    with tab4:
        _render_tab4_ab_and_exports()


if __name__ == "__main__":
    main()
