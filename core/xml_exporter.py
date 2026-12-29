"""Module 3 (Part B): Export Gemini EditSegments to Adobe Premiere Pro Final Cut Pro XML (xmeml v4).

Features:
- Retains 100% of the original high-res video on Sequence 1 (`{stem}_{model}_Markers`) with Green / Red / Yellow markers.
- Optional Sequence 2 (`{stem}_{model}_Cut` or `{stem}_{model}_Cut_GY`) concatenating Green-only or Green+Yellow segments.
- Automatically respects phone portrait Display Matrix rotation (via MediaInfo display width/height).
- Optional EBU R128 LUFS loudness normalization (-16 LUFS) + look-ahead spike-ducking keyframes (-1.5 dBFS ceiling).
- Can be run standalone via CLI:
    python -m core.xml_exporter <analysis_json> --auto-cut-mode green_yellow
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import quote
from xml.dom import minidom

import numpy as np
from pydantic import BaseModel, Field

from core.config import OUTPUTS_DIR, clean_user_path, ensure_workspace_dirs, get_ffmpeg_path
from core.ffmpeg_tools import MediaInfo, probe_media

SegmentLabel = Literal[
    "keep_key_technique",
    "cut_stutter_repeat",
    "review_uncertain",
]

AutoCutMode = Literal["none", "green", "green_yellow"]

XML_AUDIO_LEVEL_MAX_DB = 12.0
XML_AUDIO_LEVEL_MAX_LINEAR = round(10.0 ** (XML_AUDIO_LEVEL_MAX_DB / 20.0), 5)  # 3.98107


class AudioNormPlan(BaseModel):
    """Pre-computed EBU R128 LUFS loudness gain + look-ahead spike-ducking envelope for Premiere XML."""

    measured_lufs: float
    measured_true_peak: float
    target_lufs: float = -16.0
    ceiling_db: float = -1.5
    base_gain_db: float = 0.0
    spike_events_count: int = 0
    keyframes_sec_db: list[tuple[float, float]] = Field(default_factory=list)

    @property
    def summary_text(self) -> str:
        spike_part = f"，自動壓峰 {self.spike_events_count} 處" if self.spike_events_count > 0 else "，無爆音壓峰"
        return (
            f"{self.base_gain_db:+.1f} dB"
            f"（{self.measured_lufs:.1f} → {self.target_lufs:.0f} LUFS{spike_part}）"
        )


def short_model_tag(model: Optional[str]) -> str:
    """Shorten Gemini model IDs for compact Premiere Sequence names (e.g. gemini-3.8, gemini-helium)."""
    raw = (model or "").strip().lower()
    if not raw:
        return "AI"
    raw = re.sub(r"-(?:preview|exp|latest)(?:-[\w.-]+)?$", "", raw)
    m_named = re.match(r"^gemini-\d+(?:\.\d+)?-([a-z]+)$", raw)
    if m_named and m_named.group(1) not in ("flash", "pro", "ultra", "nano"):
        return f"gemini-{m_named.group(1)}"
    raw = re.sub(r"-flash-lite$", "-lite", raw)
    raw = re.sub(r"-flash$", "", raw)
    return raw or "AI"


def _db_to_linear(db: float) -> float:
    lin = 10.0 ** (db / 20.0)
    return min(max(lin, 0.0), XML_AUDIO_LEVEL_MAX_LINEAR)


def analyze_audio_normalization(
    video_path: str | Path,
    target_lufs: float = -16.0,
    ceiling_db: float = -1.5,
    max_gain_db: float = XML_AUDIO_LEVEL_MAX_DB,
    min_gain_db: float = -6.0,
) -> Optional[AudioNormPlan]:
    """Measure EBU R128 integrated LUFS and detect isolated peaks to build a look-ahead XML gain curve."""
    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        return None
    src = clean_user_path(str(video_path)).resolve()
    if not src.is_file():
        return None

    cmd_ln = [
        str(ffmpeg),
        "-hide_banner",
        "-i",
        str(src),
        "-vn",
        "-af",
        f"loudnorm=I={target_lufs}:TP={ceiling_db}:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(
        cmd_ln,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, re.DOTALL)
    if not m:
        return None
    try:
        ln_data = json.loads(m.group(0))
        input_i = float(ln_data.get("input_i", target_lufs))
        input_tp = float(ln_data.get("input_tp", ceiling_db))
    except (ValueError, TypeError, json.JSONDecodeError):
        return None

    if not math.isfinite(input_i) or input_i <= -65.0:
        return None
    if not math.isfinite(input_tp):
        input_tp = ceiling_db

    base_gain_db = round(min(max(target_lufs - input_i, min_gain_db), max_gain_db), 2)

    keyframes_sec_db: list[tuple[float, float]] = []
    spike_events_count = 0
    if input_tp + base_gain_db > ceiling_db + 0.15:
        cmd_pcm = [
            str(ffmpeg),
            "-v",
            "error",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ]
        pcm_res = subprocess.run(cmd_pcm, capture_output=True, timeout=90, check=False)
        if pcm_res.returncode == 0 and pcm_res.stdout:
            wav = np.frombuffer(pcm_res.stdout, dtype=np.float32)
            win = 800  # 50ms at 16kHz
            n_win = len(wav) // win
            if n_win > 0:
                dur_sec = len(wav) / 16000.0
                peaks = np.max(np.abs(wav[: n_win * win].reshape(n_win, win)), axis=1)
                peak_db = 20.0 * np.log10(np.maximum(peaks, 1e-7))
                proj_db = peak_db + base_gain_db
                over_idx = np.where(proj_db > ceiling_db)[0]

                events: list[list[float]] = []
                for idx_w in over_idx:
                    w_i = int(idx_w)
                    w_pk = float(peak_db[w_i])
                    if not events or w_i > int(events[-1][1]) + 7:
                        events.append([float(w_i), float(w_i), w_pk])
                    else:
                        events[-1][1] = float(w_i)
                        events[-1][2] = max(events[-1][2], w_pk)

                spike_events_count = len(events)
                for s_w, e_w, max_pk_db in events:
                    duck_db = round(
                        min(base_gain_db, max(min_gain_db, ceiling_db - max_pk_db)),
                        2,
                    )
                    if base_gain_db - duck_db < 0.25:
                        continue
                    t_pre = max(0.0, (s_w - 2.0) * 0.05)
                    t_in = s_w * 0.05
                    t_out = (e_w + 1.0) * 0.05
                    t_post = min(dur_sec, (e_w + 5.0) * 0.05)
                    if t_pre < t_in:
                        keyframes_sec_db.append((round(t_pre, 3), base_gain_db))
                    keyframes_sec_db.append((round(t_in, 3), duck_db))
                    if t_out > t_in:
                        keyframes_sec_db.append((round(t_out, 3), duck_db))
                    if t_post > t_out:
                        keyframes_sec_db.append((round(t_post, 3), base_gain_db))

    return AudioNormPlan(
        measured_lufs=round(input_i, 2),
        measured_true_peak=round(input_tp, 2),
        target_lufs=target_lufs,
        ceiling_db=ceiling_db,
        base_gain_db=base_gain_db,
        spike_events_count=spike_events_count,
        keyframes_sec_db=keyframes_sec_db,
    )


def _eval_gain_db_at_frame(
    frame: int,
    frame_points: list[tuple[int, float]],
    base_gain_db: float,
) -> float:
    """Piecewise-linear evaluation of gain_db at an arbitrary source frame."""
    if not frame_points:
        return base_gain_db
    if frame <= frame_points[0][0]:
        return frame_points[0][1]
    if frame >= frame_points[-1][0]:
        return frame_points[-1][1]
    for i in range(len(frame_points) - 1):
        f0, g0 = frame_points[i]
        f1, g1 = frame_points[i + 1]
        if f0 <= frame <= f1:
            if f1 == f0:
                return min(g0, g1)
            ratio = (frame - f0) / (f1 - f0)
            return g0 + (g1 - g0) * ratio
    return base_gain_db


def _add_audio_levels_filter(
    audio_clip: ET.Element,
    audio_norm: Optional[AudioNormPlan],
    effective_fps: float,
    src_in: int,
    src_out: int,
) -> None:
    """Attach standard FCP7 XML `audiolevels` filter with baseline LUFS gain and look-ahead spike keyframes."""
    if audio_norm is None:
        return
    if abs(audio_norm.base_gain_db) < 0.15 and not audio_norm.keyframes_sec_db:
        return

    by_frame: dict[int, float] = {}
    for t_sec, g_db in audio_norm.keyframes_sec_db:
        f_idx = max(0, int(round(t_sec * effective_fps)))
        if f_idx in by_frame:
            by_frame[f_idx] = min(by_frame[f_idx], g_db)
        else:
            by_frame[f_idx] = g_db
    sorted_pts = sorted(by_frame.items(), key=lambda x: x[0])

    interior = [(f, g) for f, g in sorted_pts if src_in < f < src_out]
    clip_kfs: list[tuple[int, float]] = []
    if interior:
        g_start = _eval_gain_db_at_frame(src_in, sorted_pts, audio_norm.base_gain_db)
        g_end = _eval_gain_db_at_frame(src_out, sorted_pts, audio_norm.base_gain_db)
        clip_kfs = [(src_in, g_start)] + interior + [(src_out, g_end)]

    flt = ET.SubElement(audio_clip, "filter")
    eff = ET.SubElement(flt, "effect")
    ET.SubElement(eff, "name").text = "Audio Levels"
    ET.SubElement(eff, "effectid").text = "audiolevels"
    ET.SubElement(eff, "effectcategory").text = "audiolevels"
    ET.SubElement(eff, "effecttype").text = "audiolevels"
    ET.SubElement(eff, "mediatype").text = "audio"

    param = ET.SubElement(eff, "parameter")
    ET.SubElement(param, "name").text = "Level"
    ET.SubElement(param, "parameterid").text = "level"
    ET.SubElement(param, "valuemin").text = "0"
    ET.SubElement(param, "valuemax").text = f"{XML_AUDIO_LEVEL_MAX_LINEAR:.5f}"
    ET.SubElement(param, "value").text = f"{_db_to_linear(audio_norm.base_gain_db):.5f}"

    for f_when, g_db in clip_kfs:
        kf = ET.SubElement(param, "keyframe")
        ET.SubElement(kf, "when").text = str(f_when)
        ET.SubElement(kf, "value").text = f"{_db_to_linear(g_db):.5f}"


class EditSegment(BaseModel):
    """Structured editing decision segment (per SPEC.md Section 4)."""

    start_sec: float = Field(..., ge=0.0, description="區間起始秒數")
    end_sec: float = Field(..., ge=0.0, description="區間結束秒數")
    label: SegmentLabel = Field(..., description="剪輯決策標籤")
    reason: str = Field(..., description="簡短說明為何保留、刪除或待人工確認")


# Premiere Pro <pproColor> uses 32-bit unsigned ABGR integer: (A<<24 | B<<16 | G<<8 | R)
# Plus FCP7 <color> (alpha, red, green, blue) for broad NLE compatibility.
LABEL_STYLE_MAP: dict[str, dict[str, object]] = {
    "keep_key_technique": {
        "title_prefix": "[保留重點]",
        "color_name": "Green",
        "ppro_label": "Forest",
        "rgba": (255, 70, 180, 80),       # A, R, G, B
        "ppro_color": (255 << 24) | (80 << 16) | (180 << 8) | 70,
    },
    "cut_stutter_repeat": {
        "title_prefix": "[口吃可刪]",
        "color_name": "Red",
        "ppro_label": "Rose",
        "rgba": (255, 210, 44, 54),       # A, R, G, B
        "ppro_color": (255 << 24) | (54 << 16) | (44 << 8) | 210,
    },
    "review_uncertain": {
        "title_prefix": "[待確認]",
        "color_name": "Yellow",
        "ppro_label": "Yellow",
        "rgba": (255, 208, 161, 43),      # A, R, G, B
        "ppro_color": (255 << 24) | (43 << 16) | (161 << 8) | 208,
    },
}


def _resolve_timebase(fps: float) -> tuple[int, bool, float]:
    """Map real video FPS to Premiere FCP7 XML (timebase, is_ntsc, effective_fps)."""
    if fps <= 0:
        return 30, False, 30.0
    # Common NTSC drop/non-drop rates (including variable-frame-rate phone footage ~29.9x / ~59.9x)
    if 23.5 <= fps <= 23.99:
        return 24, True, 24000 / 1001
    if 29.0 <= fps <= 29.99:
        return 30, True, 30000 / 1001
    if 59.0 <= fps <= 59.99:
        return 60, True, 60000 / 1001
    rounded = max(1, int(round(fps)))
    return rounded, False, float(rounded)


def _sec_to_frame(sec: float, effective_fps: float, max_frame: int) -> int:
    frame = int(round(max(0.0, sec) * effective_fps))
    return min(max(0, frame), max_frame)


def _format_mmss(sec: float) -> str:
    s = max(0.0, float(sec))
    m = int(s // 60)
    rem = s % 60
    return f"{m:02d}:{rem:04.1f}"


def _to_premiere_pathurl(file_path: Path) -> str:
    """Convert local Windows/POSIX absolute path into Premiere Pro FCP7 XML pathurl."""
    resolved = file_path.resolve()
    posix = resolved.as_posix()
    if len(posix) >= 2 and posix[1] == ":":
        # Windows path e.g. D:/Videos/sample.mp4 -> file://localhost/D%3a/Videos/sample.mp4
        drive = posix[0]
        rest = quote(posix[2:], safe="/")
        return f"file://localhost/{drive}%3a{rest}"
    return "file://localhost" + quote(posix, safe="/")


def _add_rate(parent: ET.Element, timebase: int, is_ntsc: bool) -> ET.Element:
    rate = ET.SubElement(parent, "rate")
    ET.SubElement(rate, "timebase").text = str(timebase)
    ET.SubElement(rate, "ntsc").text = "TRUE" if is_ntsc else "FALSE"
    return rate


def _add_marker(
    parent: ET.Element,
    seg: EditSegment,
    in_frame: int,
    out_frame: int,
) -> None:
    style = LABEL_STYLE_MAP.get(seg.label, LABEL_STYLE_MAP["review_uncertain"])
    prefix = str(style["title_prefix"])
    alpha, red, green, blue = style["rgba"]  # type: ignore[misc]
    ppro_color = int(style["ppro_color"])    # type: ignore[arg-type]

    short_reason = seg.reason.strip().replace("\n", " ")
    if len(short_reason) > 28:
        short_reason = short_reason[:28] + "..."

    marker = ET.SubElement(parent, "marker")
    ET.SubElement(marker, "comment").text = (
        f"[{_format_mmss(seg.start_sec)} - {_format_mmss(seg.end_sec)}] "
        f"{seg.label} | {seg.reason.strip()}"
    )
    ET.SubElement(marker, "name").text = f"{prefix} {short_reason}".strip()
    ET.SubElement(marker, "in").text = str(in_frame)
    ET.SubElement(marker, "out").text = str(max(in_frame + 1, out_frame))
    ET.SubElement(marker, "pproColor").text = str(ppro_color)

    color_el = ET.SubElement(marker, "color")
    ET.SubElement(color_el, "alpha").text = str(alpha)
    ET.SubElement(color_el, "red").text = str(red)
    ET.SubElement(color_el, "green").text = str(green)
    ET.SubElement(color_el, "blue").text = str(blue)


def _add_file_definition(
    parent: ET.Element,
    file_id: str,
    info: MediaInfo,
    timebase: int,
    is_ntsc: bool,
    total_frames: int,
) -> None:
    file_el = ET.SubElement(parent, "file", id=file_id)
    ET.SubElement(file_el, "name").text = info.filename
    ET.SubElement(file_el, "pathurl").text = _to_premiere_pathurl(Path(info.path))
    _add_rate(file_el, timebase, is_ntsc)
    ET.SubElement(file_el, "duration").text = str(total_frames)

    tc = ET.SubElement(file_el, "timecode")
    _add_rate(tc, timebase, is_ntsc)
    ET.SubElement(tc, "string").text = "00:00:00:00"
    ET.SubElement(tc, "frame").text = "0"
    ET.SubElement(tc, "displayformat").text = "NDF"

    media_el = ET.SubElement(file_el, "media")
    vid_el = ET.SubElement(media_el, "video")
    sc_v = ET.SubElement(vid_el, "samplecharacteristics")
    _add_rate(sc_v, timebase, is_ntsc)
    # Write raw coded dimensions on <file> (Premiere FCP7 XML ignores MP4 Display Matrix rotation;
    # upright orientation is applied explicitly via Basic Motion rotation filter on <clipitem>).
    if abs(int(getattr(info, "rotation", 0) or 0)) % 180 == 90 and info.width and info.height:
        file_w, file_h = info.height, info.width
    else:
        file_w, file_h = info.width or 1920, info.height or 1080
    ET.SubElement(sc_v, "width").text = str(file_w)
    ET.SubElement(sc_v, "height").text = str(file_h)
    ET.SubElement(sc_v, "anamorphic").text = "FALSE"
    ET.SubElement(sc_v, "pixelaspectratio").text = "square"
    ET.SubElement(sc_v, "fielddominance").text = "none"

    if info.audio_codec:
        aud_el = ET.SubElement(media_el, "audio")
        sc_a = ET.SubElement(aud_el, "samplecharacteristics")
        ET.SubElement(sc_a, "depth").text = "16"
        ET.SubElement(sc_a, "samplerate").text = str(info.audio_sample_rate or 48000)
        ET.SubElement(aud_el, "channelcount").text = str(info.audio_channels or 2)


def _add_video_rotation_filter(v_clip: ET.Element, info: MediaInfo) -> None:
    """Attach FCP7 Basic Motion rotation so Premiere Pro displays Display-Matrix-rotated phone clips upright."""
    rot = int(getattr(info, "rotation", 0) or 0) % 360
    if rot == 0:
        return
    # MP4 Display Matrix rotation is CCW (e.g. -90 == 270 -> rotate +90 CW).
    # Premiere Pro Motion > Rotation is CW positive.
    premiere_rot = (-rot) % 360
    if premiere_rot > 180:
        premiere_rot -= 360

    flt = ET.SubElement(v_clip, "filter")
    eff = ET.SubElement(flt, "effect")
    ET.SubElement(eff, "name").text = "Basic Motion"
    ET.SubElement(eff, "effectid").text = "basic"
    ET.SubElement(eff, "effectcategory").text = "motion"
    ET.SubElement(eff, "effecttype").text = "motion"
    ET.SubElement(eff, "mediatype").text = "video"

    p_scale = ET.SubElement(eff, "parameter")
    ET.SubElement(p_scale, "name").text = "Scale"
    ET.SubElement(p_scale, "parameterid").text = "scale"
    ET.SubElement(p_scale, "valuemin").text = "0"
    ET.SubElement(p_scale, "valuemax").text = "1000"
    ET.SubElement(p_scale, "value").text = "100"

    p_rot = ET.SubElement(eff, "parameter")
    ET.SubElement(p_rot, "name").text = "Rotation"
    ET.SubElement(p_rot, "parameterid").text = "rotation"
    ET.SubElement(p_rot, "valuemin").text = "-8640"
    ET.SubElement(p_rot, "valuemax").text = "8640"
    ET.SubElement(p_rot, "value").text = str(premiere_rot)


def _add_clip_label(clipitem: ET.Element, segment_label: Optional[str]) -> None:
    """Attach Premiere Pro English clip color label (`<labels><label2>`) to a clipitem."""
    if not segment_label:
        return
    style = LABEL_STYLE_MAP.get(segment_label)
    if not style:
        return
    ppro_label = str(style.get("ppro_label", "")).strip()
    if not ppro_label:
        return
    labels_el = ET.SubElement(clipitem, "labels")
    ET.SubElement(labels_el, "label2").text = ppro_label


def _build_precut_full_plan(
    segments: list[EditSegment],
    effective_fps: float,
    total_frames: int,
) -> list[tuple[Optional[EditSegment], int, int]]:
    """Build a 100% contiguous, gap-free, overlap-free frame partition covering [0, total_frames].

    Each tuple is `(segment_or_none, start_frame, end_frame)` where every frame of the source video
    is preserved seamlessly as pre-cut through-edits.
    """
    if total_frames <= 0:
        return []
    ordered = sorted(
        [s for s in segments if s.end_sec > s.start_sec],
        key=lambda s: (s.start_sec, s.end_sec),
    )
    if not ordered:
        return [(None, 0, total_frames)]

    plan: list[tuple[Optional[EditSegment], int, int]] = []
    cursor = 0
    for seg in ordered:
        f_in = _sec_to_frame(seg.start_sec, effective_fps, total_frames)
        f_out = _sec_to_frame(seg.end_sec, effective_fps, total_frames)
        if f_in < cursor:
            f_in = cursor
        if f_out <= f_in:
            continue
        # Absorb tiny rounding slivers (<= 2 frames) into the upcoming segment to avoid micro-clips
        if f_in > cursor:
            if f_in - cursor <= 2:
                f_in = cursor
            else:
                plan.append((None, cursor, f_in))
        plan.append((seg, f_in, f_out))
        cursor = f_out

    if cursor < total_frames:
        if plan and (total_frames - cursor) <= 2:
            last_seg, last_in, _ = plan[-1]
            plan[-1] = (last_seg, last_in, total_frames)
        else:
            plan.append((None, cursor, total_frames))

    return plan or [(None, 0, total_frames)]


def _add_links(clipitem: ET.Element, group_ids: list[tuple[str, str, int, int]]) -> None:
    """Attach <link> tags so Premiere keeps video and audio clipitems linked together."""
    for ref_id, mediatype, track_idx, clip_idx in group_ids:
        link = ET.SubElement(clipitem, "link")
        ET.SubElement(link, "linkclipref").text = ref_id
        ET.SubElement(link, "mediatype").text = mediatype
        ET.SubElement(link, "trackindex").text = str(track_idx)
        ET.SubElement(link, "clipindex").text = str(clip_idx)


def _build_full_marker_sequence(
    parent_children: ET.Element,
    seq_id: str,
    seq_name: str,
    file_id: str,
    info: MediaInfo,
    timebase: int,
    is_ntsc: bool,
    effective_fps: float,
    total_frames: int,
    segments: list[EditSegment],
    audio_norm: Optional[AudioNormPlan] = None,
) -> None:
    """Build full-duration pre-cut sequence with Clip Color Labels and locked Clip Markers.

    Every frame [0, total_frames] is preserved seamlessly, pre-cut at AI boundaries so editors can
    ripple-delete Red blocks or rolling-edit cuts without markers ever drifting out of sync.
    """
    seq = ET.SubElement(parent_children, "sequence", id=seq_id)
    ET.SubElement(seq, "name").text = seq_name
    ET.SubElement(seq, "duration").text = str(total_frames)
    _add_rate(seq, timebase, is_ntsc)

    tc = ET.SubElement(seq, "timecode")
    _add_rate(tc, timebase, is_ntsc)
    ET.SubElement(tc, "string").text = "00:00:00:00"
    ET.SubElement(tc, "frame").text = "0"
    ET.SubElement(tc, "displayformat").text = "NDF"

    media = ET.SubElement(seq, "media")
    has_audio = bool(info.audio_codec)
    audio_channels = min(max(info.audio_channels or 2, 1), 2) if has_audio else 0

    precut_plan = _build_precut_full_plan(segments, effective_fps, total_frames)

    # Video track
    video = ET.SubElement(media, "video")
    v_fmt = ET.SubElement(video, "format")
    v_sc = ET.SubElement(v_fmt, "samplecharacteristics")
    _add_rate(v_sc, timebase, is_ntsc)
    ET.SubElement(v_sc, "width").text = str(info.width or 1920)
    ET.SubElement(v_sc, "height").text = str(info.height or 1080)
    ET.SubElement(v_sc, "anamorphic").text = "FALSE"
    ET.SubElement(v_sc, "pixelaspectratio").text = "square"
    ET.SubElement(v_sc, "fielddominance").text = "none"
    v_track = ET.SubElement(video, "track")

    audio_tracks: list[ET.Element] = []
    if has_audio:
        audio = ET.SubElement(media, "audio")
        ET.SubElement(audio, "numOutputChannels").text = str(audio_channels)
        a_fmt = ET.SubElement(audio, "format")
        a_sc = ET.SubElement(a_fmt, "samplecharacteristics")
        ET.SubElement(a_sc, "depth").text = "16"
        ET.SubElement(a_sc, "samplerate").text = str(info.audio_sample_rate or 48000)
        for _ in range(audio_channels):
            audio_tracks.append(ET.SubElement(audio, "track"))

    for idx, (seg, f_in, f_out) in enumerate(precut_plan, start=1):
        v_clip_id = f"{seq_id}-clip-v1-{idx}"
        link_group: list[tuple[str, str, int, int]] = [(v_clip_id, "video", 1, idx)]
        for ch in range(1, audio_channels + 1):
            link_group.append((f"{seq_id}-clip-a{ch}-{idx}", "audio", ch, idx))

        v_clip = ET.SubElement(v_track, "clipitem", id=v_clip_id)
        ET.SubElement(v_clip, "name").text = info.filename
        ET.SubElement(v_clip, "enabled").text = "TRUE"
        ET.SubElement(v_clip, "duration").text = str(total_frames)
        _add_rate(v_clip, timebase, is_ntsc)
        ET.SubElement(v_clip, "start").text = str(f_in)
        ET.SubElement(v_clip, "end").text = str(f_out)
        ET.SubElement(v_clip, "in").text = str(f_in)
        ET.SubElement(v_clip, "out").text = str(f_out)
        if idx == 1:
            _add_file_definition(v_clip, file_id, info, timebase, is_ntsc, total_frames)
        else:
            ET.SubElement(v_clip, "file", id=file_id)
        _add_video_rotation_filter(v_clip, info)
        if seg is not None:
            _add_marker(v_clip, seg, f_in, f_out)
            _add_clip_label(v_clip, seg.label)
        if len(link_group) > 1:
            _add_links(v_clip, link_group)

        for ch, a_track in enumerate(audio_tracks, start=1):
            a_clip = ET.SubElement(a_track, "clipitem", id=f"{seq_id}-clip-a{ch}-{idx}")
            ET.SubElement(a_clip, "name").text = info.filename
            ET.SubElement(a_clip, "enabled").text = "TRUE"
            ET.SubElement(a_clip, "duration").text = str(total_frames)
            _add_rate(a_clip, timebase, is_ntsc)
            ET.SubElement(a_clip, "start").text = str(f_in)
            ET.SubElement(a_clip, "end").text = str(f_out)
            ET.SubElement(a_clip, "in").text = str(f_in)
            ET.SubElement(a_clip, "out").text = str(f_out)
            ET.SubElement(a_clip, "file", id=file_id)
            st_el = ET.SubElement(a_clip, "sourcetrack")
            ET.SubElement(st_el, "mediatype").text = "audio"
            ET.SubElement(st_el, "trackindex").text = str(ch)
            _add_audio_levels_filter(a_clip, audio_norm, effective_fps, f_in, f_out)
            if seg is not None:
                _add_clip_label(a_clip, seg.label)
            _add_links(a_clip, link_group)


def _merge_keep_segments(
    segments: list[EditSegment],
    allowed_labels: tuple[str, ...] = ("keep_key_technique",),
) -> list[EditSegment]:
    """Select target segments, merging only adjacent same-label segments so Green/Yellow cues stay clear."""
    kept = sorted(
        [s for s in segments if s.label in allowed_labels and s.end_sec > s.start_sec],
        key=lambda s: (s.start_sec, s.end_sec),
    )
    if not kept:
        return []
    merged: list[EditSegment] = [kept[0].model_copy()]
    for seg in kept[1:]:
        prev = merged[-1]
        if seg.label == prev.label and seg.start_sec <= prev.end_sec + 0.05:
            prev.end_sec = max(prev.end_sec, seg.end_sec)
            if seg.reason not in prev.reason:
                prev.reason = f"{prev.reason}；{seg.reason}"
        else:
            next_seg = seg.model_copy()
            if next_seg.start_sec < prev.end_sec:
                next_seg.start_sec = prev.end_sec
            if next_seg.end_sec > next_seg.start_sec:
                merged.append(next_seg)
    return merged


def _build_auto_cut_sequence(
    parent_children: ET.Element,
    seq_id: str,
    seq_name: str,
    file_id: str,
    info: MediaInfo,
    timebase: int,
    is_ntsc: bool,
    effective_fps: float,
    total_source_frames: int,
    segments: list[EditSegment],
    allowed_labels: tuple[str, ...] = ("keep_key_technique",),
    audio_norm: Optional[AudioNormPlan] = None,
) -> None:
    kept_segments = _merge_keep_segments(segments, allowed_labels=allowed_labels)
    if not kept_segments:
        return

    # Compute timeline frame ranges for each kept clip
    clip_specs: list[tuple[EditSegment, int, int, int, int]] = []
    cursor = 0
    for seg in kept_segments:
        src_in = _sec_to_frame(seg.start_sec, effective_fps, max(0, total_source_frames - 1))
        src_out = _sec_to_frame(seg.end_sec, effective_fps, total_source_frames)
        if src_out <= src_in:
            continue
        clip_len = src_out - src_in
        clip_specs.append((seg, src_in, src_out, cursor, cursor + clip_len))
        cursor += clip_len

    if not clip_specs:
        return

    seq = ET.SubElement(parent_children, "sequence", id=seq_id)
    ET.SubElement(seq, "name").text = seq_name
    ET.SubElement(seq, "duration").text = str(cursor)
    _add_rate(seq, timebase, is_ntsc)

    tc = ET.SubElement(seq, "timecode")
    _add_rate(tc, timebase, is_ntsc)
    ET.SubElement(tc, "string").text = "00:00:00:00"
    ET.SubElement(tc, "frame").text = "0"
    ET.SubElement(tc, "displayformat").text = "NDF"

    media = ET.SubElement(seq, "media")
    has_audio = bool(info.audio_codec)
    audio_channels = min(max(info.audio_channels or 2, 1), 2) if has_audio else 0

    video = ET.SubElement(media, "video")
    v_fmt = ET.SubElement(video, "format")
    v_sc = ET.SubElement(v_fmt, "samplecharacteristics")
    _add_rate(v_sc, timebase, is_ntsc)
    ET.SubElement(v_sc, "width").text = str(info.width or 1920)
    ET.SubElement(v_sc, "height").text = str(info.height or 1080)
    ET.SubElement(v_sc, "anamorphic").text = "FALSE"
    ET.SubElement(v_sc, "pixelaspectratio").text = "square"
    ET.SubElement(v_sc, "fielddominance").text = "none"
    v_track = ET.SubElement(video, "track")

    audio_tracks: list[ET.Element] = []
    if has_audio:
        audio = ET.SubElement(media, "audio")
        ET.SubElement(audio, "numOutputChannels").text = str(audio_channels)
        a_fmt = ET.SubElement(audio, "format")
        a_sc = ET.SubElement(a_fmt, "samplecharacteristics")
        ET.SubElement(a_sc, "depth").text = "16"
        ET.SubElement(a_sc, "samplerate").text = str(info.audio_sample_rate or 48000)
        for _ in range(audio_channels):
            audio_tracks.append(ET.SubElement(audio, "track"))

    for idx, (seg, src_in, src_out, tl_start, tl_end) in enumerate(clip_specs, start=1):
        v_id = f"{seq_id}-v-{idx}"
        link_group: list[tuple[str, str, int, int]] = [(v_id, "video", 1, idx)]
        for ch in range(1, audio_channels + 1):
            link_group.append((f"{seq_id}-a{ch}-{idx}", "audio", ch, idx))

        v_clip = ET.SubElement(v_track, "clipitem", id=v_id)
        ET.SubElement(v_clip, "name").text = info.filename
        ET.SubElement(v_clip, "enabled").text = "TRUE"
        ET.SubElement(v_clip, "duration").text = str(total_source_frames)
        _add_rate(v_clip, timebase, is_ntsc)
        ET.SubElement(v_clip, "start").text = str(tl_start)
        ET.SubElement(v_clip, "end").text = str(tl_end)
        ET.SubElement(v_clip, "in").text = str(src_in)
        ET.SubElement(v_clip, "out").text = str(src_out)
        ET.SubElement(v_clip, "file", id=file_id)
        _add_video_rotation_filter(v_clip, info)
        _add_marker(v_clip, seg, src_in, src_out)
        _add_clip_label(v_clip, seg.label)
        if len(link_group) > 1:
            _add_links(v_clip, link_group)

        for ch, a_track in enumerate(audio_tracks, start=1):
            a_clip = ET.SubElement(a_track, "clipitem", id=f"{seq_id}-a{ch}-{idx}")
            ET.SubElement(a_clip, "name").text = info.filename
            ET.SubElement(a_clip, "enabled").text = "TRUE"
            ET.SubElement(a_clip, "duration").text = str(total_source_frames)
            _add_rate(a_clip, timebase, is_ntsc)
            ET.SubElement(a_clip, "start").text = str(tl_start)
            ET.SubElement(a_clip, "end").text = str(tl_end)
            ET.SubElement(a_clip, "in").text = str(src_in)
            ET.SubElement(a_clip, "out").text = str(src_out)
            ET.SubElement(a_clip, "file", id=file_id)
            st_el = ET.SubElement(a_clip, "sourcetrack")
            ET.SubElement(st_el, "mediatype").text = "audio"
            ET.SubElement(st_el, "trackindex").text = str(ch)
            _add_audio_levels_filter(a_clip, audio_norm, effective_fps, src_in, src_out)
            _add_clip_label(a_clip, seg.label)
            _add_links(a_clip, link_group)


def export_premiere_xml(
    original_video_path: str | Path,
    segments: list[EditSegment],
    output_path: Optional[str | Path] = None,
    include_auto_cut_sequence: bool = False,
    auto_cut_mode: Optional[AutoCutMode] = None,
    model_name: Optional[str] = None,
    sequence_name: Optional[str] = None,
    media_info: Optional[MediaInfo] = None,
    normalize_audio: bool = False,
    audio_norm_plan: Optional[AudioNormPlan] = None,
) -> Path:
    """Export Adobe Premiere Pro compatible Final Cut Pro XML (xmeml v4)."""
    ensure_workspace_dirs()
    src = clean_user_path(str(original_video_path)).resolve()
    info = media_info or probe_media(src)

    timebase, is_ntsc, effective_fps = _resolve_timebase(info.fps)
    total_frames = max(1, int(round(info.duration_sec * effective_fps)))

    stem = src.stem
    m_tag = short_model_tag(model_name)
    resolved_cut_mode: AutoCutMode = (
        auto_cut_mode
        if auto_cut_mode is not None
        else ("green" if include_auto_cut_sequence else "none")
    )

    resolved_audio_norm: Optional[AudioNormPlan] = audio_norm_plan
    if resolved_audio_norm is None and normalize_audio and info.audio_codec:
        resolved_audio_norm = analyze_audio_normalization(src)

    dst = (
        clean_user_path(str(output_path)).resolve()
        if output_path
        else (OUTPUTS_DIR / f"{stem}_{m_tag}.xml").resolve()
    )
    dst.parent.mkdir(parents=True, exist_ok=True)

    root = ET.Element("xmeml", version="4")
    project = ET.SubElement(root, "project")
    ET.SubElement(project, "name").text = f"Video_Craftsman_{stem}"
    children = ET.SubElement(project, "children")

    file_id = "file-source-1"
    _build_full_marker_sequence(
        parent_children=children,
        seq_id="sequence-1",
        seq_name=sequence_name or f"{stem}_{m_tag}_Markers",
        file_id=file_id,
        info=info,
        timebase=timebase,
        is_ntsc=is_ntsc,
        effective_fps=effective_fps,
        total_frames=total_frames,
        segments=segments,
        audio_norm=resolved_audio_norm,
    )

    if resolved_cut_mode != "none":
        allowed: tuple[str, ...] = (
            ("keep_key_technique", "review_uncertain")
            if resolved_cut_mode == "green_yellow"
            else ("keep_key_technique",)
        )
        cut_suffix = "Cut_GY" if resolved_cut_mode == "green_yellow" else "Cut"
        _build_auto_cut_sequence(
            parent_children=children,
            seq_id="sequence-2",
            seq_name=f"{stem}_{m_tag}_{cut_suffix}",
            file_id=file_id,
            info=info,
            timebase=timebase,
            is_ntsc=is_ntsc,
            effective_fps=effective_fps,
            total_source_frames=total_frames,
            segments=segments,
            allowed_labels=allowed,
            audio_norm=resolved_audio_norm,
        )

    rough = ET.tostring(root, encoding="utf-8")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    # Insert <!DOCTYPE xmeml> right after XML declaration for strict Premiere Pro parsing
    lines = pretty.splitlines()
    if lines and lines[0].startswith("<?xml"):
        lines.insert(1, "<!DOCTYPE xmeml>")
    xml_text = "\n".join(lines) + "\n"

    dst.write_text(xml_text, encoding="utf-8")
    return dst


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m core.xml_exporter",
        description="Video_Craftsman: 將 Gemini 分析結果 JSON 匯出為 Adobe Premiere Pro FCP XML",
    )
    parser.add_argument("analysis_json", help="Gemini 分析產出的 JSON 檔案路徑")
    parser.add_argument("--video", default="", help="覆寫原始高畫質影片絕對路徑")
    parser.add_argument("-o", "--output", default="", help="輸出 .xml 路徑")
    parser.add_argument(
        "--auto-cut",
        action="store_true",
        help="同時生成僅保留綠色片段的第二條粗剪 Sequence",
    )
    parser.add_argument(
        "--auto-cut-mode",
        choices=["none", "green", "green_yellow"],
        default="",
        help="粗剪軌模式（none / green / green_yellow）",
    )
    parser.add_argument(
        "--normalize-audio",
        action="store_true",
        help="以 EBU R128 (-16 LUFS)＋防爆音關鍵幀套用音量正規化",
    )
    args = parser.parse_args(argv)

    try:
        jpath = clean_user_path(args.analysis_json).resolve()
        payload = json.loads(jpath.read_text(encoding="utf-8"))
        video_path = args.video or payload.get("original_video_path", "")
        if not video_path:
            raise ValueError("JSON 中缺少 original_video_path，請透過 --video 指定原片絕對路徑。")
        raw_segments = payload.get("segments", [])
        segments = [EditSegment.model_validate(s) for s in raw_segments]
        cut_mode: Optional[AutoCutMode] = args.auto_cut_mode or None  # type: ignore[assignment]
        out = export_premiere_xml(
            original_video_path=video_path,
            segments=segments,
            output_path=args.output or None,
            include_auto_cut_sequence=args.auto_cut,
            auto_cut_mode=cut_mode,
            model_name=payload.get("model"),
            normalize_audio=args.normalize_audio,
        )
        print(f"Premiere Pro XML 匯出完成：{out}")
        return 0
    except Exception as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
