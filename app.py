"""Video_Craftsman — Local Streamlit Web UI for video post-production workflows."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Optional

import pandas as pd
import streamlit as st

from core.config import (
    AUDIO_DIR,
    DEFAULT_GLOSSARY_TERMS,
    DEFAULT_OLLAMA_MODELS,
    DEFAULT_PROXY_BITRATE_MBPS,
    DEFAULT_PROXY_RESOLUTION,
    OUTPUTS_DIR,
    PROXIES_DIR,
    SAMPLES_DIR,
    WORKSPACE_DIR,
    check_ffmpeg_status,
    check_gemini_status,
    check_ollama_status,
    clean_user_path,
    ensure_workspace_dirs,
    list_video_files,
    load_env,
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
    AnalysisRun,
    GeminiAnalyzerError,
    analyze_video,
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

st.set_page_config(
    page_title="Video_Craftsman",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _format_size(num_bytes: int) -> str:
    mb = num_bytes / (1024 * 1024)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.2f} MB"


def _get_env_status(force_refresh: bool = False) -> dict[str, dict[str, object]]:
    if force_refresh or "env_status" not in st.session_state:
        load_env(override=True)
        st.session_state["env_status"] = {
            "gemini": check_gemini_status(),
            "ffmpeg": check_ffmpeg_status(),
            "ollama": check_ollama_status(),
        }
    return st.session_state["env_status"]


def _render_sidebar() -> dict[str, dict[str, object]]:
    with st.sidebar:
        st.title("🎬 Video_Craftsman")
        st.caption("本機影音輔助工具｜全模組就緒")

        refresh = st.button("🔄 重新檢測環境狀態", use_container_width=True)
        status = _get_env_status(force_refresh=refresh)

        st.subheader("環境狀態燈號")

        ff = status["ffmpeg"]
        if ff["ready"]:
            nvenc_tag = "｜NVENC 可用" if ff["nvenc_available"] else ""
            st.success(f"🟢 **FFmpeg**：{ff['version']}{nvenc_tag}")
        else:
            st.error("🔴 **FFmpeg**：未找到 ffmpeg / ffprobe")

        gem = status["gemini"]
        if gem["ready"]:
            st.success(f"🟢 **Gemini API**：{gem['message']}")
        else:
            st.warning(f"🟡 **Gemini API**：{gem['message']}")

        oll = status["ollama"]
        if oll["ready"]:
            st.success(f"🟢 **Ollama**：{oll['message']}")
        else:
            st.info(f"⚪ **Ollama**：{oll['message']}")

        st.divider()
        st.subheader("Workspace 路徑")
        st.code(str(WORKSPACE_DIR), language="text")

        sample_count = len(list_video_files(SAMPLES_DIR))
        proxy_count = len(list_video_files(PROXIES_DIR))
        audio_count = len(list(AUDIO_DIR.glob("*.wav"))) if AUDIO_DIR.exists() else 0
        output_count = (
            len([p for p in OUTPUTS_DIR.iterdir() if p.is_file()])
            if OUTPUTS_DIR.exists()
            else 0
        )

        st.markdown(
            f"- `samples/`（測試素材）：**{sample_count}** 檔\n"
            f"- `proxies/`（代理影片）：**{proxy_count}** 檔\n"
            f"- `audio/`（Whisper WAV）：**{audio_count}** 檔\n"
            f"- `outputs/`（輸出檔案）：**{output_count}** 檔"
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
    with st.expander("📂 檢視目前 workspace 已產出的 Proxy 與 WAV 檔案", expanded=False):
        col_p, col_a = st.columns(2)
        with col_p:
            st.markdown(f"**Proxies (`{PROXIES_DIR}`)**")
            proxy_files = sorted(
                list_video_files(PROXIES_DIR),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not proxy_files:
                st.caption("尚無檔案")
            else:
                for pf in proxy_files:
                    stat = pf.stat()
                    ts = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                    st.markdown(f"- `{pf.name}` — {_format_size(stat.st_size)}（{ts}）")
        with col_a:
            st.markdown(f"**Whisper WAV (`{AUDIO_DIR}`)**")
            wav_files = sorted(
                AUDIO_DIR.glob("*.wav"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not wav_files:
                st.caption("尚無檔案")
            else:
                for wf in wav_files:
                    stat = wf.stat()
                    ts = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                    st.markdown(f"- `{wf.name}` — {_format_size(stat.st_size)}（{ts}）")


def _render_tab1_ffmpeg(env_status: dict[str, dict[str, object]]) -> None:
    ff_ready = bool(env_status["ffmpeg"]["ready"])
    nvenc_ok = bool(env_status["ffmpeg"]["nvenc_available"])
    hevc_nvenc_ok = bool(env_status["ffmpeg"].get("hevc_nvenc_available", False))
    vp9_ok = bool(env_status["ffmpeg"].get("vp9_available", False))

    if not ff_ready:
        st.error(
            "無法執行轉檔：系統尚未偵測到 `ffmpeg` / `ffprobe`。請確認已加入 PATH 或放置於 `C:\\ffmpeg\\bin`。"
        )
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
                    status_box.success("Proxy 與 WAV 全部轉檔完成！")
                    ratio_saved = (
                        (1 - proxy_out.stat().st_size / media_info.file_size_bytes) * 100
                        if media_info.file_size_bytes > 0
                        else 0.0
                    )
                    st.markdown(
                        f"**Proxy 檔案**：{_format_size(proxy_out.stat().st_size)}"
                        f"（相較原檔節省 **{ratio_saved:.1f}%**）"
                    )
                    st.code(str(proxy_out), language="text")
                    st.markdown(f"**Whisper WAV**：{_format_size(audio_out.stat().st_size)}")
                    st.code(str(audio_out), language="text")
                elif run_proxy:
                    proxy_out = create_proxy(
                        input_path=media_info.path,
                        resolution=proxy_res,
                        video_bitrate_mbps=proxy_bitrate,
                        use_nvenc=use_nvenc,
                        progress_callback=_ui_progress,
                    )
                    status_box.success("Proxy 產生完成！")
                    ratio_saved = (
                        (1 - proxy_out.stat().st_size / media_info.file_size_bytes) * 100
                        if media_info.file_size_bytes > 0
                        else 0.0
                    )
                    st.markdown(
                        f"**Proxy 檔案**：{_format_size(proxy_out.stat().st_size)}"
                        f"（相較原檔節省 **{ratio_saved:.1f}%**）"
                    )
                    st.code(str(proxy_out), language="text")
                elif run_audio:
                    audio_out = extract_whisper_audio(
                        input_path=media_info.path,
                        progress_callback=_ui_progress,
                    )
                    status_box.success("16kHz 單聲道 WAV 抽取完成！")
                    st.markdown(f"**Whisper WAV**：{_format_size(audio_out.stat().st_size)}")
                    st.code(str(audio_out), language="text")
            except (FFmpegError, FileNotFoundError, ValueError) as exc:
                status_box.error(f"轉檔失敗：{exc}")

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
            if nvenc_ok:
                codec_options.append("h264_nvenc")
            if hevc_nvenc_ok:
                codec_options.append("hevc_nvenc")
            if vp9_ok:
                codec_options.append("libvpx-vp9")

            codec_labels = {
                "libx264": "H.264 CPU (libx264｜相容性最高)",
                "libx265": "H.265 CPU (libx265｜高壓縮率)",
                "h264_nvenc": "H.264 GPU (h264_nvenc｜極速)",
                "hevc_nvenc": "H.265 GPU (hevc_nvenc｜極速高壓縮)",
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
                    help=(
                        "建議參考：x264(18~23)、x265(22~26)、NVENC CQ(20~26)、VP9(24~33，自動帶 -b:v 0)。"
                    ),
                    key=f"tab1_crf_{custom_codec}",
                )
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
                    "NVENC 速度預設",
                    options=["p1", "p2", "p3", "p4", "p5", "p6"],
                    index=3,
                    format_func=lambda p: {
                        "p1": "p1（最快）",
                        "p2": "p2（極快）",
                        "p3": "p3（快）",
                        "p4": "p4（均衡預設）",
                        "p5": "p5（偏重畫質）",
                        "p6": "p6（高畫質）",
                    }[p],
                )
                use_cuda_hwaccel = st.checkbox(
                    "啟用 CUDA 全 GPU 解碼＋縮放",
                    value=True,
                    help="若來源影片格式特殊導致 GPU 解碼失敗，程式會自動回退 CPU 解碼＋NVENC 編碼。",
                )
            elif custom_codec == "libvpx-vp9":
                speed_preset = st.selectbox(
                    "VP9 速度（cpu-used，已開 row-mt 多核）",
                    options=["1", "2", "3", "4"],
                    index=1,
                    format_func=lambda u: {
                        "1": "1（高畫質／較慢）",
                        "2": "2（均衡預設）",
                        "3": "3（快速）",
                        "4": "4（極快）",
                    }[u],
                )
                use_cuda_hwaccel = False
            else:
                speed_preset = st.selectbox(
                    "CPU 編碼速度預設（preset）",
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
                    audio_mono=audio_mono,
                    audio_bitrate_kbps=audio_bitrate,
                    progress_callback=_custom_progress,
                )
                status_box.success("自訂轉檔完成！")
                st.markdown(f"**輸出檔案**：{_format_size(out_file.stat().st_size)}")
                st.code(str(out_file), language="text")
            except (FFmpegError, FileNotFoundError, ValueError) as exc:
                status_box.error(f"自訂轉檔失敗：{exc}")

    st.divider()
    _render_workspace_inventory()


def _parse_glossary_input(raw_text: str) -> list[str]:
    normalized = raw_text.replace("、", ",").replace("，", ",").replace("\n", ",")
    return [t.strip() for t in normalized.split(",") if t.strip()]


def _render_tab2_whisper(env_status: dict[str, dict[str, object]]) -> None:
    st.subheader("1. 選取音訊或影片來源")

    cuda_info = st.session_state.get("cuda_info")
    if cuda_info is None:
        cuda_info = get_cuda_info()
        st.session_state["cuda_info"] = cuda_info

    source_mode = st.radio(
        "輸入類型",
        options=["從 workspace/audio 選取 WAV", "從 workspace/samples 選取影片（自動抽音訊）", "直接貼上音訊／影片絕對路徑"],
        horizontal=True,
        key="tab2_source_mode",
    )

    selected_input: Optional[Path] = None
    if source_mode == "從 workspace/audio 選取 WAV":
        wavs = sorted(AUDIO_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not wavs:
            st.info(
                f"`{AUDIO_DIR}` 內尚無 `.wav` 檔案。請先在 Tab 1 抽取音訊，或切換為直接選取影片。"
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
    with col1:
        model_name = st.selectbox(
            "Whisper 模型",
            options=WHISPER_MODEL_OPTIONS,
            index=0,
            help="預設 large-v3-turbo，兼顧繁中精準度與 GPU 推論速度（首次使用會自動下載模型）。",
            key="tab2_model",
        )
    with col2:
        default_dev_idx = 0 if cuda_info.get("available") else 1
        device = st.selectbox(
            "運算裝置",
            options=["cuda", "cpu"],
            index=default_dev_idx,
            help=f"CUDA 偵測狀態：{'可用' if cuda_info.get('available') else '不可用'}",
            key="tab2_device",
        )
    with col3:
        compute_options = ["float16", "int8_float16", "int8", "float32"] if device == "cuda" else ["int8", "float32"]
        compute_type = st.selectbox(
            "計算精度",
            options=compute_options,
            index=0,
            key="tab2_compute_type",
        )
    with col4:
        language = st.selectbox(
            "語言",
            options=["zh", "auto", "en"],
            index=0,
            format_func=lambda x: {"zh": "中文 (zh)", "auto": "自動偵測", "en": "英文 (en)"}[x],
            key="tab2_lang",
        )

    opt_col1, opt_col2 = st.columns([2, 1])
    with opt_col1:
        glossary_text = st.text_area(
            "專有名詞提示清單（供 Whisper initial_prompt 與 Ollama 校對使用，以頓號／逗號分隔）",
            value="、".join(DEFAULT_GLOSSARY_TERMS),
            height=80,
            key="tab2_glossary",
        )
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
    st.subheader("3. 選擇性校對層（地端 Ollama）")

    oll_status = env_status["ollama"]
    oll_ready = bool(oll_status["ready"])
    detected_models = list(oll_status.get("models", []))
    model_choices = list(dict.fromkeys(detected_models + DEFAULT_OLLAMA_MODELS))

    oll_col1, oll_col2, oll_col3 = st.columns([1.2, 1.5, 1.3])
    with oll_col1:
        enable_ollama = st.checkbox(
            "轉錄後接續執行 Ollama 字幕校對",
            value=False,
            help="需先啟動本機 Ollama 服務（http://localhost:11434）。未開啟時會直接輸出 Whisper 原生 SRT。",
            key="tab2_enable_ollama",
        )
    with oll_col2:
        ollama_model = st.selectbox(
            "Ollama 校對模型（預留 Qwen / Gemma 4）",
            options=model_choices,
            index=0,
            disabled=not enable_ollama,
            key="tab2_ollama_model",
        )
    with oll_col3:
        remove_stutter = st.checkbox(
            "校對時自動刪除口吃／贅詞",
            value=True,
            disabled=not enable_ollama,
            key="tab2_remove_stutter",
        )

    if enable_ollama and not oll_ready:
        st.warning(
            f"目前無法連線本機 Ollama（`{oll_status['base_url']}`）。"
            "請先安裝並啟動 Ollama 後點擊側邊欄「重新檢測環境狀態」，或先取消勾選以執行純 Whisper 轉錄。"
        )

    run_stt = st.button(
        "🎙️ 開始 Whisper 轉錄並產出字幕",
        type="primary",
        use_container_width=True,
        disabled=selected_input is None,
        key="tab2_run_btn",
    )

    if selected_input and run_stt:
        progress_bar = st.progress(0.0)
        status_box = st.empty()
        glossary_terms = _parse_glossary_input(glossary_text)
        init_prompt = build_initial_prompt(glossary_terms)

        def _stt_progress(ratio: float, msg: str) -> None:
            progress_bar.progress(min(max(ratio, 0.0), 1.0))
            status_box.info(msg)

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

            if enable_ollama:
                def _oll_progress(ratio: float, msg: str) -> None:
                    progress_bar.progress(min(max(ratio, 0.0), 1.0))
                    status_box.info(msg)

                result.proofread_model = ollama_model
                result.proofread_segments = proofread_with_ollama(
                    result.segments,
                    model=ollama_model,
                    glossary_terms=glossary_terms,
                    max_chars_per_line=max_chars,
                    remove_stutter=remove_stutter,
                    progress_callback=_oll_progress,
                )

            exported = export_transcript_outputs(result, max_chars_per_line=max_chars)
            elapsed = time.perf_counter() - t0
            st.session_state["last_transcript"] = result
            st.session_state["last_transcript_files"] = exported
            st.session_state["last_transcript_max_chars"] = max_chars
            st.session_state["last_transcript_elapsed"] = elapsed
            status_box.success(f"字幕轉錄與匯出完成！（總耗時 {elapsed:.1f} 秒）")
        except (WhisperEngineError, FFmpegError, FileNotFoundError) as exc:
            status_box.error(f"執行失敗：{exc}")

    # Display latest transcription result & downloads
    last_result: Optional[TranscriptResult] = st.session_state.get("last_transcript")
    last_files: dict[str, Path] = st.session_state.get("last_transcript_files", {})
    last_max_chars: int = st.session_state.get("last_transcript_max_chars", 15)
    last_elapsed: float = st.session_state.get("last_transcript_elapsed", 0.0)

    if last_result:
        st.divider()
        st.subheader("4. 轉錄結果預覽與下載")

        raw_wrapped = split_segments_by_max_chars(last_result.segments, max_chars=last_max_chars)
        srt_text = segments_to_srt(raw_wrapped)
        compact_text = segments_to_compact_text(raw_wrapped)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("偵測語言", f"{last_result.language} ({last_result.language_probability * 100:.0f}%)")
        m2.metric("音訊時長", f"{last_result.duration_sec:.1f} s")
        m3.metric("字幕條數", f"{len(raw_wrapped)} 條")
        m4.metric("處理耗時", f"{last_elapsed:.1f} s")

        dl_cols = st.columns(4)
        if "srt" in last_files and last_files["srt"].exists():
            dl_cols[0].download_button(
                "⬇️ 下載標準 .srt",
                data=last_files["srt"].read_bytes(),
                file_name=last_files["srt"].name,
                mime="text/plain",
                use_container_width=True,
            )
        if "compact" in last_files and last_files["compact"].exists():
            dl_cols[1].download_button(
                "⬇️ 下載精簡逐字稿 .txt",
                data=last_files["compact"].read_bytes(),
                file_name=last_files["compact"].name,
                mime="text/plain",
                use_container_width=True,
            )
        if "json" in last_files and last_files["json"].exists():
            dl_cols[2].download_button(
                "⬇️ 下載字詞時間戳 .json",
                data=last_files["json"].read_bytes(),
                file_name=last_files["json"].name,
                mime="application/json",
                use_container_width=True,
            )
        if "proofread_srt" in last_files and last_files["proofread_srt"].exists():
            dl_cols[3].download_button(
                "⬇️ 下載 Ollama 校對版 .srt",
                data=last_files["proofread_srt"].read_bytes(),
                file_name=last_files["proofread_srt"].name,
                mime="text/plain",
                use_container_width=True,
            )

        pv_tab1, pv_tab2, pv_tab3 = st.tabs(
            ["📄 標準 SRT 預覽", "⏱️ 精簡時間戳逐字稿（模組 3 用）", "📁 輸出檔案路徑"]
        )
        with pv_tab1:
            if last_result.proofread_segments:
                pr_wrapped = split_segments_by_max_chars(
                    last_result.proofread_segments, max_chars=last_max_chars
                )
                c_raw, c_pr = st.columns(2)
                with c_raw:
                    st.caption("Whisper 原生 SRT")
                    st.text_area("raw_srt", value=srt_text, height=320, label_visibility="collapsed")
                with c_pr:
                    st.caption(f"Ollama 校對版 SRT（{last_result.proofread_model}）")
                    st.text_area(
                        "pr_srt",
                        value=segments_to_srt(pr_wrapped),
                        height=320,
                        label_visibility="collapsed",
                    )
            else:
                st.text_area("srt_preview", value=srt_text, height=320, label_visibility="collapsed")
        with pv_tab2:
            st.text_area("compact_preview", value=compact_text, height=320, label_visibility="collapsed")
        with pv_tab3:
            for key, fpath in last_files.items():
                st.markdown(f"- **{key}**：`{fpath}`")

    with st.expander("📂 檢視 workspace/outputs 既有字幕與逐字稿檔案", expanded=False):
        out_files = sorted(
            [p for p in OUTPUTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".srt", ".txt", ".json"}],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not out_files:
            st.caption("尚無輸出檔案")
        else:
            for of in out_files:
                ts = datetime.fromtimestamp(of.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                st.markdown(f"- `{of.name}` — {_format_size(of.stat().st_size)}（{ts}）")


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


def _render_analysis_run_card(run: AnalysisRun, key_prefix: str) -> None:
    stats = _segment_stats(run.segments)
    keep_n, keep_s = stats["keep_key_technique"]
    cut_n, cut_s = stats["cut_stutter_repeat"]
    rev_n, rev_s = stats["review_uncertain"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🟢 保留重點", f"{keep_n} 段 ({keep_s}s)")
    m2.metric("🔴 口吃可刪", f"{cut_n} 段 ({cut_s}s)")
    m3.metric("🟡 待確認", f"{rev_n} 段 ({rev_s}s)")
    total_tok = run.token_usage.get("total_token_count", 0)
    m4.metric("耗時 / Tokens", f"{run.elapsed_sec}s / {total_tok:,}" if total_tok else f"{run.elapsed_sec}s")

    if run.summary:
        st.info(f"**AI 總結**：{run.summary}")

    if run.segments:
        st.dataframe(
            _segments_to_dataframe(run.segments),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("此分析結果未回傳任何片段。")

    # Direct Premiere Pro XML export section
    ex_col1, ex_col2 = st.columns([2, 1])
    with ex_col1:
        include_auto_cut = st.checkbox(
            "同時生成第二條粗剪 Sequence（AI_Auto_Cut_Preview，僅串接綠色保留片段）",
            value=False,
            key=f"{key_prefix}_auto_cut",
        )
    with ex_col2:
        do_export = st.button(
            "🎬 匯出 Premiere Pro XML",
            type="primary",
            use_container_width=True,
            key=f"{key_prefix}_export_xml",
        )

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
            st.success(f"Premiere Pro XML 匯出完成：`{xml_path}`")
            st.download_button(
                "⬇️ 下載 Premiere .xml",
                data=xml_path.read_bytes(),
                file_name=xml_path.name,
                mime="application/xml",
                key=f"{key_prefix}_dl_xml",
            )
        except Exception as exc:
            st.error(f"XML 匯出失敗：{exc}")


def _render_tab3_gemini(env_status: dict[str, dict[str, object]]) -> None:
    gem_ready = bool(env_status["gemini"]["ready"])
    if not gem_ready:
        st.warning(
            "尚未偵測到有效的 `GEMINI_API_KEY`。請將 `.env.example` 複製為 `.env` 並填入你的 API Key，"
            "再點擊側邊欄「重新檢測環境狀態」即可執行分析。"
        )

    st.subheader("1. 選取代理影片與原片絕對路徑")
    proxies = sorted(list_video_files(PROXIES_DIR), key=lambda p: p.stat().st_mtime, reverse=True)

    col_proxy, col_orig = st.columns(2)
    selected_proxy: Optional[Path] = None
    with col_proxy:
        if proxies:
            selected_proxy = st.selectbox(
                f"選擇代理影片（來自 workspace/proxies，共 {len(proxies)} 檔）",
                options=proxies,
                format_func=lambda p: f"{p.name} ({_format_size(p.stat().st_size)})",
                key="tab3_proxy_select",
            )
        else:
            st.info(f"`{PROXIES_DIR}` 內尚無代理影片，請先於 Tab 1 產生 480p/720p Proxy。")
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
    transcript_text = ""
    with t_col1:
        transcript_choice = st.selectbox(
            "附加模組 2 精簡時間戳逐字稿",
            options=["（不附加逐字稿）"] + [str(p) for p in compact_files],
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

    st.divider()
    st.subheader("3. 模型、分析模式與 A/B 測試設定")

    a_col1, a_col2, a_col3 = st.columns([1.5, 1.2, 1.3])
    with a_col1:
        model_a = st.selectbox(
            "模型（方案 A）",
            options=GEMINI_MODEL_OPTIONS,
            index=0,
            key="tab3_model_a",
        )
    with a_col2:
        mode_a = st.selectbox(
            "影片處理模式（方案 A）",
            options=["static_1fps", "agentic"],
            format_func=lambda m: "Static 1 FPS（快速省 Token）" if m == "static_1fps" else "Agentic（高細節＋推理）",
            key="tab3_mode_a",
        )
    with a_col3:
        st.write("")
        st.write("")
        enable_ab = st.checkbox(
            "啟用 A/B 雙組對照測試",
            value=False,
            help="共用單次 File API 上傳，同時執行方案 A 與方案 B 供 Tab 4 並列比對。",
            key="tab3_enable_ab",
        )

    model_b = GEMINI_MODEL_OPTIONS[1]
    mode_b = "agentic"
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
                options=["static_1fps", "agentic"],
                index=1,
                format_func=lambda m: "Static 1 FPS（快速省 Token）" if m == "static_1fps" else "Agentic（高細節＋推理）",
                key="tab3_mode_b",
            )

    can_run = bool(gem_ready and selected_proxy and orig_path_str.strip())
    run_btn = st.button(
        "🤖 開始 Gemini 影音剪輯分析" + ("（A/B 雙組）" if enable_ab else ""),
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
                    prompt_instruction=prompt_instruction,
                    transcript_text=transcript_text,
                    progress_callback=_gem_progress,
                )
                st.session_state["last_analysis_runs"] = runs
                status_box.success("A/B 雙組分析完成並已儲存 JSON！可於下方檢視或切換至 Tab 4 並列比對。")
            else:
                run = analyze_video(
                    proxy_video_path=selected_proxy,
                    original_video_path=orig_path_str,
                    model=model_a,
                    mode=mode_a,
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
    if last_runs:
        st.divider()
        st.subheader("4. 最新分析結果")
        for idx, run in enumerate(last_runs):
            st.markdown(f"#### 方案 {chr(65 + idx)}：`{run.model}`｜`{run.mode}`")
            _render_analysis_run_card(run, key_prefix=f"tab3_run_{idx}")


def _render_tab4_ab_and_exports() -> None:
    st.subheader("1. A/B 分析結果並列比對")

    run_files = list_analysis_run_files(OUTPUTS_DIR)
    if not run_files:
        st.info(
            f"`{OUTPUTS_DIR}` 內尚無 Gemini 分析 JSON（`*_analysis_*.json`）。"
            "請先於 Tab 3 執行分析後再回來比對與匯出。"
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
                    _render_analysis_run_card(run_a, key_prefix="tab4_a")
                with right:
                    st.markdown(f"#### 方案 B：`{run_b.model}` / `{run_b.mode}`")
                    _render_analysis_run_card(run_b, key_prefix="tab4_b")
        except Exception as exc:
            st.error(f"讀取分析 JSON 失敗：{exc}")

    st.divider()
    st.subheader(f"2. `workspace/outputs/` 產出檔案管理")

    all_outputs = sorted(
        [p for p in OUTPUTS_DIR.iterdir() if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not all_outputs:
        st.caption("目前尚無輸出檔案。")
    else:
        for idx, fpath in enumerate(all_outputs):
            stat = fpath.stat()
            ts = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            c_name, c_meta, c_dl = st.columns([3.5, 2.0, 1.2])
            c_name.markdown(f"`{fpath.name}`")
            c_meta.caption(f"{_format_size(stat.st_size)} ｜ {ts}")
            c_dl.download_button(
                "⬇️ 下載",
                data=fpath.read_bytes(),
                file_name=fpath.name,
                key=f"tab4_dl_output_{idx}_{fpath.name}",
                use_container_width=True,
            )


def main() -> None:
    env_status = _render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎬 Tab 1：FFmpeg 轉檔工具",
            "📝 Tab 2：Whisper 地端字幕",
            "🤖 Tab 3：Gemini 剪輯分析",
            "⚖️ Tab 4：A/B 比對與匯出管理",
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
