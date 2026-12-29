"""Module 1: FFmpeg transcoding, Proxy generation, Whisper WAV extraction, and media probing.

Can be imported by Streamlit UI or run independently via CLI:
    python -m core.ffmpeg_tools probe <video_path>
    python -m core.ffmpeg_tools proxy <video_path> --resolution 480p --bitrate 1.0
    python -m core.ffmpeg_tools audio <video_path>
    python -m core.ffmpeg_tools both  <video_path>
    python -m core.ffmpeg_tools transcode <video_path> --codec libx265 --resolution 720p --crf 24
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Literal, Optional

from pydantic import BaseModel

from core.config import (
    AUDIO_DIR,
    DEFAULT_PROXY_BITRATE_MBPS,
    DEFAULT_PROXY_RESOLUTION,
    DEFAULT_WHISPER_SAMPLE_RATE,
    PROXIES_DIR,
    clean_user_path,
    ensure_workspace_dirs,
    get_ffmpeg_path,
    get_ffprobe_path,
    register_proxy_source,
)

ProgressCallback = Callable[[float, str], None]

VideoCodecOption = Literal[
    "libx264",
    "libx265",
    "h264_nvenc",
    "hevc_nvenc",
    "av1_nvenc",
    "libsvtav1",
    "libvpx-vp9",
]

RESOLUTION_HEIGHT_MAP: dict[str, Optional[int]] = {
    "original": None,
    "1080p": 1080,
    "720p": 720,
    "480p": 480,
}

CODEC_RECOMMENDED_CRF: dict[str, tuple[int, int, int]] = {
    # codec: (min_crf, default_crf, max_crf)
    "libx264": (16, 23, 32),
    "libx265": (18, 26, 34),
    "h264_nvenc": (16, 24, 34),
    "hevc_nvenc": (18, 26, 36),
    "av1_nvenc": (20, 28, 40),
    "libsvtav1": (20, 32, 44),
    "libvpx-vp9": (18, 31, 42),
}


class FFmpegError(RuntimeError):
    """Raised when FFmpeg / FFprobe is missing or exits with an error."""


class MediaInfo(BaseModel):
    """Metadata extracted from a media file via ffprobe."""

    path: str
    filename: str
    file_size_bytes: int
    duration_sec: float
    width: int = 0
    height: int = 0
    rotation: int = 0
    fps: float = 0.0
    video_codec: str = ""
    audio_codec: Optional[str] = None
    audio_sample_rate: Optional[int] = None
    audio_channels: Optional[int] = None
    bitrate_bps: int = 0

    @property
    def file_size_mb(self) -> float:
        return self.file_size_bytes / (1024 * 1024)

    @property
    def bitrate_mbps(self) -> float:
        return self.bitrate_bps / 1_000_000

    @property
    def resolution_label(self) -> str:
        if self.width and self.height:
            return f"{self.width}x{self.height}"
        return "無視訊軌"

    @property
    def duration_formatted(self) -> str:
        total = max(self.duration_sec, 0.0)
        hours = int(total // 3600)
        minutes = int((total % 3600) // 60)
        seconds = total % 60
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{seconds:04.1f}"
        return f"{minutes:02d}:{seconds:04.1f}"


def _require_ffmpeg() -> Path:
    path = get_ffmpeg_path()
    if not path:
        raise FFmpegError(
            "找不到 ffmpeg 執行檔。請確認已安裝並加入系統 PATH，或放置於 C:\\ffmpeg\\bin\\ffmpeg.exe。"
        )
    return path


def _require_ffprobe() -> Path:
    path = get_ffprobe_path()
    if not path:
        raise FFmpegError(
            "找不到 ffprobe 執行檔。請確認與 ffmpeg 一併安裝於系統 PATH 或 C:\\ffmpeg\\bin\\ffprobe.exe。"
        )
    return path


def _validate_input_file(input_path: str | Path) -> Path:
    src = clean_user_path(str(input_path)).resolve()
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"找不到輸入檔案：{src}")
    return src


def _parse_fps(rate_str: Optional[str]) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return round(num / den, 3) if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 0.0


def probe_media(input_path: str | Path) -> MediaInfo:
    """Inspect a video/audio file using ffprobe and return structured MediaInfo."""
    ffprobe = _require_ffprobe()
    src = _validate_input_file(input_path)

    cmd = [
        str(ffprobe),
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(src),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if res.returncode != 0:
        raise FFmpegError(f"ffprobe 讀取失敗（exit {res.returncode}）：{res.stderr.strip()}")

    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"ffprobe 輸出解析失敗：{exc}") from exc

    fmt = data.get("format", {}) or {}
    streams = data.get("streams", []) or []

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    file_size = src.stat().st_size
    duration_sec = 0.0
    for candidate in (
        fmt.get("duration"),
        video_stream.get("duration") if video_stream else None,
        audio_stream.get("duration") if audio_stream else None,
    ):
        if candidate is not None:
            try:
                duration_sec = float(candidate)
                if duration_sec > 0:
                    break
            except (TypeError, ValueError):
                pass

    bitrate_bps = 0
    if fmt.get("bit_rate"):
        try:
            bitrate_bps = int(float(fmt["bit_rate"]))
        except (TypeError, ValueError):
            bitrate_bps = 0
    if bitrate_bps == 0 and duration_sec > 0:
        bitrate_bps = int((file_size * 8) / duration_sec)

    width = int(video_stream.get("width", 0)) if video_stream else 0
    height = int(video_stream.get("height", 0)) if video_stream else 0
    rotation = 0
    if video_stream:
        # Detect portrait phone video rotation from Display Matrix side_data or legacy tags.rotate
        raw_rot = None
        for sd in video_stream.get("side_data_list") or []:
            if isinstance(sd, dict) and sd.get("rotation") is not None:
                raw_rot = sd.get("rotation")
                break
        if raw_rot is None:
            tags = video_stream.get("tags") or {}
            if isinstance(tags, dict) and tags.get("rotate") is not None:
                raw_rot = tags.get("rotate")
        if raw_rot is not None:
            try:
                rotation = int(round(float(raw_rot)))
            except (TypeError, ValueError):
                rotation = 0
        if abs(rotation) % 180 == 90 and width > 0 and height > 0:
            width, height = height, width
    fps = 0.0
    if video_stream:
        fps = _parse_fps(video_stream.get("avg_frame_rate")) or _parse_fps(
            video_stream.get("r_frame_rate")
        )

    audio_sr = None
    audio_ch = None
    if audio_stream:
        if audio_stream.get("sample_rate"):
            try:
                audio_sr = int(audio_stream["sample_rate"])
            except (TypeError, ValueError):
                audio_sr = None
        if audio_stream.get("channels"):
            try:
                audio_ch = int(audio_stream["channels"])
            except (TypeError, ValueError):
                audio_ch = None

    return MediaInfo(
        path=str(src),
        filename=src.name,
        file_size_bytes=file_size,
        duration_sec=duration_sec,
        width=width,
        height=height,
        rotation=rotation,
        fps=fps,
        video_codec=str(video_stream.get("codec_name", "")) if video_stream else "",
        audio_codec=str(audio_stream.get("codec_name")) if audio_stream else None,
        audio_sample_rate=audio_sr,
        audio_channels=audio_ch,
        bitrate_bps=bitrate_bps,
    )


def _compute_target_even_height(target_height: Optional[int], source_height: int) -> Optional[int]:
    """Compute an even target height that never upscales above source_height."""
    if not target_height:
        return None
    effective = min(target_height, source_height) if source_height > 0 else target_height
    return max(2, (effective // 2) * 2)


def _scale_filter_for_height(target_height: Optional[int]) -> Optional[str]:
    """Build a CPU FFmpeg scale filter that never upscales and keeps even dimensions."""
    if not target_height:
        return None
    return f"scale=-2:'trunc(min({target_height},ih)/2)*2'"


def _build_nvenc_args(
    src: Path,
    info: MediaInfo,
    target_height: Optional[int],
    video_codec: Literal["h264_nvenc", "hevc_nvenc", "av1_nvenc"],
    rate_args: list[str],
    audio_args: list[str],
    dst: Path,
    full_gpu_pipeline: bool = True,
    nvenc_preset: str = "p4",
) -> list[str]:
    """Build NVENC args with optional full CUDA decode + scale_cuda GPU pipeline."""
    args: list[str] = []
    even_h = _compute_target_even_height(target_height, info.height)

    if full_gpu_pipeline:
        args.extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", str(src)])
        if even_h and even_h < info.height:
            args.extend(["-vf", f"scale_cuda=-2:{even_h}:format=nv12"])
    else:
        args.extend(["-i", str(src)])
        scale_vf = _scale_filter_for_height(target_height)
        if scale_vf:
            args.extend(["-vf", scale_vf])

    args.extend(["-c:v", video_codec, "-preset", nvenc_preset, *rate_args])
    if not full_gpu_pipeline:
        args.extend(["-pix_fmt", "yuv420p"])
    if video_codec == "hevc_nvenc":
        args.extend(["-tag:v", "hvc1"])

    args.extend(audio_args)
    args.extend(["-movflags", "+faststart", str(dst)])
    return args


def _run_ffmpeg_with_progress(
    args_after_binary: list[str],
    duration_sec: float,
    progress_callback: Optional[ProgressCallback] = None,
    stage_label: str = "處理中",
) -> None:
    """Execute FFmpeg with -progress pipe:1 and report progress safely."""
    ffmpeg = _require_ffmpeg()
    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        *args_after_binary,
    ]

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )

    stderr_chunks: list[str] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        stderr_chunks.append(proc.stderr.read())

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    if progress_callback:
        progress_callback(0.0, f"{stage_label}：啟動 FFmpeg...")

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in {"out_time_us", "out_time_ms"} and duration_sec > 0:
            try:
                us = int(value)
                if us >= 0:
                    current_sec = us / 1_000_000.0
                    ratio = min(max(current_sec / duration_sec, 0.0), 0.99)
                    if progress_callback:
                        progress_callback(
                            ratio,
                            f"{stage_label}：{current_sec:.1f}s / {duration_sec:.1f}s ({ratio * 100:.0f}%)",
                        )
            except ValueError:
                pass
        elif key == "progress" and value == "end":
            if progress_callback:
                progress_callback(1.0, f"{stage_label}：完成")

    proc.wait()
    stderr_thread.join(timeout=5)

    if proc.returncode != 0:
        err_msg = "".join(stderr_chunks).strip()
        raise FFmpegError(
            f"FFmpeg 執行失敗（exit {proc.returncode}）：{err_msg or '未知錯誤'}"
        )


def create_proxy(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    resolution: Literal["480p", "720p"] = DEFAULT_PROXY_RESOLUTION,
    video_bitrate_mbps: float = DEFAULT_PROXY_BITRATE_MBPS,
    use_nvenc: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """Create a low-bitrate MP4 proxy (H.264 + AAC mono) for Gemini analysis."""
    ensure_workspace_dirs()
    src = _validate_input_file(input_path)
    info = probe_media(src)

    if resolution not in {"480p", "720p"}:
        raise ValueError(f"不支援的 Proxy 解析度：{resolution}（僅支援 480p / 720p）")

    bitrate_mbps = max(0.3, min(float(video_bitrate_mbps), 10.0))
    bitrate_k = int(round(bitrate_mbps * 1000))

    dst = (
        clean_user_path(str(output_path)).resolve()
        if output_path
        else (PROXIES_DIR / f"{src.stem}_proxy_{resolution}.mp4").resolve()
    )
    dst.parent.mkdir(parents=True, exist_ok=True)

    target_h = RESOLUTION_HEIGHT_MAP[resolution]
    audio_args = ["-c:a", "aac", "-ac", "1", "-b:a", "96k"] if info.audio_codec else ["-an"]

    if use_nvenc:
        rate_args = [
            "-b:v",
            f"{bitrate_k}k",
            "-maxrate",
            f"{int(bitrate_k * 1.5)}k",
            "-bufsize",
            f"{bitrate_k * 2}k",
        ]
        gpu_args = _build_nvenc_args(
            src=src,
            info=info,
            target_height=target_h,
            video_codec="h264_nvenc",
            rate_args=rate_args,
            audio_args=audio_args,
            dst=dst,
            full_gpu_pipeline=True,
            nvenc_preset="p4",
        )
        try:
            _run_ffmpeg_with_progress(
                gpu_args,
                duration_sec=info.duration_sec,
                progress_callback=progress_callback,
                stage_label=f"產生 {resolution} Proxy (CUDA 全 GPU 加速)",
            )
            register_proxy_source(dst, src)
            return dst
        except FFmpegError:
            # Fallback to CPU decode + NVENC encode for exotic pixel formats unsupported by NVDEC
            fallback_args = _build_nvenc_args(
                src=src,
                info=info,
                target_height=target_h,
                video_codec="h264_nvenc",
                rate_args=rate_args,
                audio_args=audio_args,
                dst=dst,
                full_gpu_pipeline=False,
                nvenc_preset="p4",
            )
            _run_ffmpeg_with_progress(
                fallback_args,
                duration_sec=info.duration_sec,
                progress_callback=progress_callback,
                stage_label=f"產生 {resolution} Proxy (NVENC 相容模式)",
            )
            register_proxy_source(dst, src)
            return dst

    scale_vf = _scale_filter_for_height(target_h)
    args: list[str] = ["-i", str(src)]
    if scale_vf:
        args.extend(["-vf", scale_vf])
    args.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-b:v",
            f"{bitrate_k}k",
            "-maxrate",
            f"{int(bitrate_k * 1.5)}k",
            "-bufsize",
            f"{bitrate_k * 2}k",
            "-pix_fmt",
            "yuv420p",
            *audio_args,
            "-movflags",
            "+faststart",
            str(dst),
        ]
    )

    _run_ffmpeg_with_progress(
        args,
        duration_sec=info.duration_sec,
        progress_callback=progress_callback,
        stage_label=f"產生 {resolution} Proxy (CPU libx264)",
    )
    register_proxy_source(dst, src)
    return dst


def extract_whisper_audio(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    sample_rate: int = DEFAULT_WHISPER_SAMPLE_RATE,
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """Extract 16kHz mono pcm_s16le WAV audio optimized for faster-whisper."""
    ensure_workspace_dirs()
    src = _validate_input_file(input_path)
    info = probe_media(src)

    if not info.audio_codec:
        raise FFmpegError(f"輸入檔案不包含音訊軌，無法抽取 WAV：{src.name}")

    dst = (
        clean_user_path(str(output_path)).resolve()
        if output_path
        else (AUDIO_DIR / f"{src.stem}_16k_mono.wav").resolve()
    )
    dst.parent.mkdir(parents=True, exist_ok=True)

    args = [
        "-i",
        str(src),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(dst),
    ]
    _run_ffmpeg_with_progress(
        args,
        duration_sec=info.duration_sec,
        progress_callback=progress_callback,
        stage_label="抽取 16kHz 單聲道 WAV",
    )
    return dst


def create_proxy_and_audio(
    input_path: str | Path,
    resolution: Literal["480p", "720p"] = DEFAULT_PROXY_RESOLUTION,
    video_bitrate_mbps: float = DEFAULT_PROXY_BITRATE_MBPS,
    use_nvenc: bool = False,
    output_dir: Optional[str | Path] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> dict[str, Path]:
    """One-click workflow: generate both Gemini Proxy MP4 and Whisper 16kHz WAV."""
    src = _validate_input_file(input_path)
    out_base = clean_user_path(str(output_dir)).resolve() if output_dir else None
    proxy_out = (out_base / f"{src.stem}_proxy_{resolution}.mp4") if out_base else None
    audio_out = (out_base / f"{src.stem}_16k_mono.wav") if out_base else None

    def _proxy_cb(ratio: float, msg: str) -> None:
        if progress_callback:
            progress_callback(ratio * 0.8, f"[1/2] {msg}")

    def _audio_cb(ratio: float, msg: str) -> None:
        if progress_callback:
            progress_callback(0.8 + ratio * 0.2, f"[2/2] {msg}")

    proxy_path = create_proxy(
        input_path=src,
        output_path=proxy_out,
        resolution=resolution,
        video_bitrate_mbps=video_bitrate_mbps,
        use_nvenc=use_nvenc,
        progress_callback=_proxy_cb,
    )
    audio_path = extract_whisper_audio(
        input_path=src,
        output_path=audio_out,
        progress_callback=_audio_cb,
    )
    if progress_callback:
        progress_callback(1.0, "Proxy 與 WAV 全部完成")
    return {"proxy": proxy_path, "audio": audio_path}


def custom_transcode(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    resolution: Literal["original", "1080p", "720p", "480p"] = "720p",
    video_codec: VideoCodecOption = "libx264",
    rate_mode: Literal["crf", "bitrate"] = "crf",
    crf: int = 23,
    video_bitrate_mbps: float = 2.0,
    speed_preset: str = "fast",
    use_cuda_hwaccel: bool = True,
    vp9_deadline: Literal["good", "realtime", "best"] = "good",
    vp9_row_mt: bool = True,
    audio_mono: bool = False,
    audio_bitrate_kbps: int = 128,
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """General-purpose FFmpeg transcoding supporting H.264, H.265, AV1 (GPU/CPU), NVENC, and VP9."""
    ensure_workspace_dirs()
    src = _validate_input_file(input_path)
    info = probe_media(src)

    if resolution not in RESOLUTION_HEIGHT_MAP:
        raise ValueError(f"不支援的解析度選項：{resolution}")
    valid_codecs = {
        "libx264",
        "libx265",
        "h264_nvenc",
        "hevc_nvenc",
        "av1_nvenc",
        "libsvtav1",
        "libvpx-vp9",
    }
    if video_codec not in valid_codecs:
        raise ValueError(f"不支援的編碼器：{video_codec}")

    codec_tag = {
        "libx264": "h264",
        "libx265": "h265",
        "h264_nvenc": "h264_nvenc",
        "hevc_nvenc": "h265_nvenc",
        "av1_nvenc": "av1_nvenc",
        "libsvtav1": "av1_cpu",
        "libvpx-vp9": "vp9",
    }[video_codec]
    ext = ".webm" if video_codec == "libvpx-vp9" else ".mp4"

    dst = (
        clean_user_path(str(output_path)).resolve()
        if output_path
        else (PROXIES_DIR / f"{src.stem}_transcode_{resolution}_{codec_tag}{ext}").resolve()
    )
    dst.parent.mkdir(parents=True, exist_ok=True)

    target_h = RESOLUTION_HEIGHT_MAP[resolution]

    # Audio encoding: Opus for WebM/VP9, AAC for MP4
    if info.audio_codec:
        if video_codec == "libvpx-vp9":
            audio_args = ["-c:a", "libopus", "-b:a", f"{audio_bitrate_kbps}k"]
        else:
            audio_args = ["-c:a", "aac", "-b:a", f"{audio_bitrate_kbps}k"]
        if audio_mono:
            audio_args.extend(["-ac", "1"])
    else:
        audio_args = ["-an"]

    # Branch 1: NVIDIA NVENC (H.264 / HEVC / AV1) with optional full CUDA GPU decode + scale_cuda
    if video_codec in {"h264_nvenc", "hevc_nvenc", "av1_nvenc"}:
        nvenc_preset = speed_preset if speed_preset in {"p1", "p2", "p3", "p4", "p5", "p6", "p7"} else "p4"
        if rate_mode == "crf":
            rate_args = ["-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
        else:
            bitrate_k = int(round(max(0.3, video_bitrate_mbps) * 1000))
            rate_args = [
                "-b:v",
                f"{bitrate_k}k",
                "-maxrate",
                f"{int(bitrate_k * 1.5)}k",
                "-bufsize",
                f"{bitrate_k * 2}k",
            ]

        gpu_args = _build_nvenc_args(
            src=src,
            info=info,
            target_height=target_h,
            video_codec=video_codec,  # type: ignore[arg-type]
            rate_args=rate_args,
            audio_args=audio_args,
            dst=dst,
            full_gpu_pipeline=use_cuda_hwaccel,
            nvenc_preset=nvenc_preset,
        )
        try:
            _run_ffmpeg_with_progress(
                gpu_args,
                duration_sec=info.duration_sec,
                progress_callback=progress_callback,
                stage_label=f"自訂轉檔 ({codec_tag.upper()} / {resolution})",
            )
            return dst
        except FFmpegError:
            if not use_cuda_hwaccel:
                raise
            fallback_args = _build_nvenc_args(
                src=src,
                info=info,
                target_height=target_h,
                video_codec=video_codec,  # type: ignore[arg-type]
                rate_args=rate_args,
                audio_args=audio_args,
                dst=dst,
                full_gpu_pipeline=False,
                nvenc_preset=nvenc_preset,
            )
            _run_ffmpeg_with_progress(
                fallback_args,
                duration_sec=info.duration_sec,
                progress_callback=progress_callback,
                stage_label=f"自訂轉檔 ({codec_tag.upper()} 相容模式 / {resolution})",
            )
            return dst

    # Branch 2: CPU software encoders (libx264, libx265, libsvtav1, libvpx-vp9)
    args: list[str] = ["-i", str(src)]
    scale_vf = _scale_filter_for_height(target_h)
    if scale_vf:
        args.extend(["-vf", scale_vf])

    args.extend(["-c:v", video_codec])

    if video_codec == "libvpx-vp9":
        # VP9 CRF requires -b:v 0; -row-mt 1 unlocks multi-core CPU scaling
        cpu_used = speed_preset if speed_preset in {"0", "1", "2", "3", "4", "5"} else "2"
        deadline = vp9_deadline if vp9_deadline in {"good", "realtime", "best"} else "good"
        args.extend(
            [
                "-row-mt",
                "1" if vp9_row_mt else "0",
                "-deadline",
                deadline,
                "-cpu-used",
                cpu_used,
            ]
        )
        if rate_mode == "crf":
            args.extend(["-crf", str(crf), "-b:v", "0"])
        else:
            bitrate_k = int(round(max(0.3, video_bitrate_mbps) * 1000))
            args.extend(["-b:v", f"{bitrate_k}k"])
        args.extend(["-pix_fmt", "yuv420p", *audio_args, str(dst)])
    elif video_codec == "libsvtav1":
        svt_preset = speed_preset if speed_preset in {str(i) for i in range(2, 13)} else "6"
        args.extend(["-preset", svt_preset])
        if rate_mode == "crf":
            args.extend(["-crf", str(crf)])
        else:
            bitrate_k = int(round(max(0.3, video_bitrate_mbps) * 1000))
            args.extend(["-b:v", f"{bitrate_k}k"])
        args.extend(["-pix_fmt", "yuv420p", *audio_args, "-movflags", "+faststart", str(dst)])
    else:
        valid_x_presets = {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower"}
        x_preset = speed_preset if speed_preset in valid_x_presets else ("medium" if video_codec == "libx265" else "fast")
        args.extend(["-preset", x_preset])
        if rate_mode == "crf":
            args.extend(["-crf", str(crf)])
        else:
            bitrate_k = int(round(max(0.3, video_bitrate_mbps) * 1000))
            args.extend(["-b:v", f"{bitrate_k}k"])
        if video_codec == "libx265":
            args.extend(["-tag:v", "hvc1"])
        args.extend(["-pix_fmt", "yuv420p", *audio_args, "-movflags", "+faststart", str(dst)])

    _run_ffmpeg_with_progress(
        args,
        duration_sec=info.duration_sec,
        progress_callback=progress_callback,
        stage_label=f"自訂轉檔 ({codec_tag.upper()} / {resolution})",
    )
    return dst


def _cli_progress(ratio: float, message: str) -> None:
    bar_len = 24
    filled = int(round(ratio * bar_len))
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(f"\r[{bar}] {message:<45}")
    sys.stdout.flush()
    if ratio >= 1.0:
        sys.stdout.write("\n")


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m core.ffmpeg_tools",
        description="Video_Craftsman Module 1: FFmpeg 媒體資訊檢測、Proxy 壓縮、WAV 抽取與通用轉檔 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="檢視影片檔案資訊（ffprobe JSON）")
    p_probe.add_argument("input", help="輸入影片路徑")

    p_proxy = sub.add_parser("proxy", help="產生 Gemini 低碼率代理影片 (MP4)")
    p_proxy.add_argument("input", help="輸入影片路徑")
    p_proxy.add_argument("-o", "--output", help="輸出路徑（預設存至 workspace/proxies/）")
    p_proxy.add_argument("--resolution", choices=["480p", "720p"], default=DEFAULT_PROXY_RESOLUTION)
    p_proxy.add_argument("--bitrate", type=float, default=DEFAULT_PROXY_BITRATE_MBPS, help="目標碼率 Mbps")
    p_proxy.add_argument("--nvenc", action="store_true", help="使用 NVIDIA h264_nvenc 硬體加速")

    p_audio = sub.add_parser("audio", help="抽取 Whisper 用 16kHz 單聲道 WAV")
    p_audio.add_argument("input", help="輸入影片路徑")
    p_audio.add_argument("-o", "--output", help="輸出路徑（預設存至 workspace/audio/）")

    p_both = sub.add_parser("both", help="一鍵產生 Proxy MP4 + Whisper WAV")
    p_both.add_argument("input", help="輸入影片路徑")
    p_both.add_argument("--resolution", choices=["480p", "720p"], default=DEFAULT_PROXY_RESOLUTION)
    p_both.add_argument("--bitrate", type=float, default=DEFAULT_PROXY_BITRATE_MBPS, help="Proxy 目標碼率 Mbps")
    p_both.add_argument("--nvenc", action="store_true", help="使用 NVIDIA h264_nvenc 硬體加速")

    p_trans = sub.add_parser("transcode", help="通用自訂轉檔")
    p_trans.add_argument("input", help="輸入影片路徑")
    p_trans.add_argument("-o", "--output", help="輸出路徑")
    p_trans.add_argument("--resolution", choices=["original", "1080p", "720p", "480p"], default="720p")
    p_trans.add_argument(
        "--codec",
        choices=["libx264", "libx265", "h264_nvenc", "hevc_nvenc", "av1_nvenc", "libsvtav1", "libvpx-vp9"],
        default="libx264",
    )
    p_trans.add_argument("--rate-mode", choices=["crf", "bitrate"], default="crf")
    p_trans.add_argument("--crf", type=int, default=23)
    p_trans.add_argument(
        "--preset",
        default="fast",
        help="編碼速度預設（x264/x265: fast/medium/slow；NVENC: p1~p7；SVT-AV1: 4~10；VP9: 0~5）",
    )
    p_trans.add_argument("--bitrate", type=float, default=2.0, help="目標碼率 Mbps（rate-mode=bitrate 時使用）")
    p_trans.add_argument("--mono", action="store_true", help="音訊轉單聲道")
    p_trans.add_argument("--audio-bitrate", type=int, default=128, help="音訊碼率 kbps")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "probe":
            info = probe_media(args.input)
            print(info.model_dump_json(indent=2))
        elif args.command == "proxy":
            out = create_proxy(
                args.input,
                output_path=args.output,
                resolution=args.resolution,
                video_bitrate_mbps=args.bitrate,
                use_nvenc=args.nvenc,
                progress_callback=_cli_progress,
            )
            print(f"Proxy 輸出完成：{out}")
        elif args.command == "audio":
            out = extract_whisper_audio(
                args.input,
                output_path=args.output,
                progress_callback=_cli_progress,
            )
            print(f"WAV 輸出完成：{out}")
        elif args.command == "both":
            result = create_proxy_and_audio(
                args.input,
                resolution=args.resolution,
                video_bitrate_mbps=args.bitrate,
                use_nvenc=args.nvenc,
                progress_callback=_cli_progress,
            )
            print(f"Proxy 輸出完成：{result['proxy']}")
            print(f"WAV   輸出完成：{result['audio']}")
        elif args.command == "transcode":
            out = custom_transcode(
                args.input,
                output_path=args.output,
                resolution=args.resolution,
                video_codec=args.codec,
                rate_mode=args.rate_mode,
                crf=args.crf,
                speed_preset=args.preset,
                video_bitrate_mbps=args.bitrate,
                audio_mono=args.mono,
                audio_bitrate_kbps=args.audio_bitrate,
                progress_callback=_cli_progress,
            )
            print(f"自訂轉檔完成：{out}")
        return 0
    except Exception as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
