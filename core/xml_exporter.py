"""Module 3 (Part B): Export Gemini EditSegments to Adobe Premiere Pro Final Cut Pro XML (xmeml v4).

Features:
- Retains 100% of the original high-res video on Sequence 1 with Green / Red / Yellow range markers.
- Optional Sequence 2 (`AI_Auto_Cut_Preview`) concatenating only `keep_key_technique` segments.
- Can be run standalone via CLI:
    python -m core.xml_exporter <analysis_json> --auto-cut
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import quote
from xml.dom import minidom

from pydantic import BaseModel, Field

from core.config import OUTPUTS_DIR, clean_user_path, ensure_workspace_dirs
from core.ffmpeg_tools import MediaInfo, probe_media

SegmentLabel = Literal[
    "keep_key_technique",
    "cut_stutter_repeat",
    "review_uncertain",
]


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
        "rgba": (255, 70, 180, 80),       # A, R, G, B
        "ppro_color": (255 << 24) | (80 << 16) | (180 << 8) | 70,
    },
    "cut_stutter_repeat": {
        "title_prefix": "[口吃可刪]",
        "color_name": "Red",
        "rgba": (255, 210, 44, 54),       # A, R, G, B
        "ppro_color": (255 << 24) | (54 << 16) | (44 << 8) | 210,
    },
    "review_uncertain": {
        "title_prefix": "[待確認]",
        "color_name": "Yellow",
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
    ET.SubElement(sc_v, "width").text = str(info.width or 1920)
    ET.SubElement(sc_v, "height").text = str(info.height or 1080)
    ET.SubElement(sc_v, "anamorphic").text = "FALSE"
    ET.SubElement(sc_v, "pixelaspectratio").text = "square"
    ET.SubElement(sc_v, "fielddominance").text = "none"

    if info.audio_codec:
        aud_el = ET.SubElement(media_el, "audio")
        sc_a = ET.SubElement(aud_el, "samplecharacteristics")
        ET.SubElement(sc_a, "depth").text = "16"
        ET.SubElement(sc_a, "samplerate").text = str(info.audio_sample_rate or 48000)
        ET.SubElement(aud_el, "channelcount").text = str(info.audio_channels or 2)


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
) -> None:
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

    v_clip_id = f"{seq_id}-clip-v1"
    link_group: list[tuple[str, str, int, int]] = [(v_clip_id, "video", 1, 1)]
    for ch in range(1, audio_channels + 1):
        link_group.append((f"{seq_id}-clip-a{ch}", "audio", ch, 1))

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
    v_clip = ET.SubElement(v_track, "clipitem", id=v_clip_id)
    ET.SubElement(v_clip, "name").text = info.filename
    ET.SubElement(v_clip, "enabled").text = "TRUE"
    ET.SubElement(v_clip, "duration").text = str(total_frames)
    _add_rate(v_clip, timebase, is_ntsc)
    ET.SubElement(v_clip, "start").text = "0"
    ET.SubElement(v_clip, "end").text = str(total_frames)
    ET.SubElement(v_clip, "in").text = "0"
    ET.SubElement(v_clip, "out").text = str(total_frames)
    _add_file_definition(v_clip, file_id, info, timebase, is_ntsc, total_frames)
    if len(link_group) > 1:
        _add_links(v_clip, link_group)

    # Audio tracks
    if has_audio:
        audio = ET.SubElement(media, "audio")
        ET.SubElement(audio, "numOutputChannels").text = str(audio_channels)
        a_fmt = ET.SubElement(audio, "format")
        a_sc = ET.SubElement(a_fmt, "samplecharacteristics")
        ET.SubElement(a_sc, "depth").text = "16"
        ET.SubElement(a_sc, "samplerate").text = str(info.audio_sample_rate or 48000)

        for ch in range(1, audio_channels + 1):
            a_track = ET.SubElement(audio, "track")
            a_clip = ET.SubElement(a_track, "clipitem", id=f"{seq_id}-clip-a{ch}")
            ET.SubElement(a_clip, "name").text = info.filename
            ET.SubElement(a_clip, "enabled").text = "TRUE"
            ET.SubElement(a_clip, "duration").text = str(total_frames)
            _add_rate(a_clip, timebase, is_ntsc)
            ET.SubElement(a_clip, "start").text = "0"
            ET.SubElement(a_clip, "end").text = str(total_frames)
            ET.SubElement(a_clip, "in").text = "0"
            ET.SubElement(a_clip, "out").text = str(total_frames)
            ET.SubElement(a_clip, "file", id=file_id)
            st_el = ET.SubElement(a_clip, "sourcetrack")
            ET.SubElement(st_el, "mediatype").text = "audio"
            ET.SubElement(st_el, "trackindex").text = str(ch)
            _add_links(a_clip, link_group)

    # Add colored timeline markers on the sequence
    for seg in sorted(segments, key=lambda s: (s.start_sec, s.end_sec)):
        in_f = _sec_to_frame(seg.start_sec, effective_fps, max(0, total_frames - 1))
        out_f = _sec_to_frame(seg.end_sec, effective_fps, total_frames)
        if out_f <= in_f:
            out_f = min(total_frames, in_f + max(1, timebase // 2))
        _add_marker(seq, seg, in_f, out_f)


def _merge_keep_segments(segments: list[EditSegment]) -> list[EditSegment]:
    """Select keep_key_technique segments, sorted and non-overlapping for clean auto-cut."""
    kept = sorted(
        [s for s in segments if s.label == "keep_key_technique" and s.end_sec > s.start_sec],
        key=lambda s: (s.start_sec, s.end_sec),
    )
    if not kept:
        return []
    merged: list[EditSegment] = [kept[0].model_copy()]
    for seg in kept[1:]:
        prev = merged[-1]
        if seg.start_sec <= prev.end_sec + 0.05:
            prev.end_sec = max(prev.end_sec, seg.end_sec)
            if seg.reason not in prev.reason:
                prev.reason = f"{prev.reason}；{seg.reason}"
        else:
            merged.append(seg.model_copy())
    return merged


def _build_auto_cut_sequence(
    parent_children: ET.Element,
    seq_id: str,
    file_id: str,
    info: MediaInfo,
    timebase: int,
    is_ntsc: bool,
    effective_fps: float,
    total_source_frames: int,
    segments: list[EditSegment],
) -> None:
    kept_segments = _merge_keep_segments(segments)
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
    ET.SubElement(seq, "name").text = "AI_Auto_Cut_Preview"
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
            _add_links(a_clip, link_group)

        _add_marker(seq, seg, tl_start, tl_end)


def export_premiere_xml(
    original_video_path: str | Path,
    segments: list[EditSegment],
    output_path: Optional[str | Path] = None,
    include_auto_cut_sequence: bool = False,
    sequence_name: Optional[str] = None,
    media_info: Optional[MediaInfo] = None,
) -> Path:
    """Export Adobe Premiere Pro compatible Final Cut Pro XML (xmeml v4)."""
    ensure_workspace_dirs()
    src = clean_user_path(str(original_video_path)).resolve()
    info = media_info or probe_media(src)

    timebase, is_ntsc, effective_fps = _resolve_timebase(info.fps)
    total_frames = max(1, int(round(info.duration_sec * effective_fps)))

    stem = src.stem
    dst = (
        clean_user_path(str(output_path)).resolve()
        if output_path
        else (OUTPUTS_DIR / f"{stem}_premiere.xml").resolve()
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
        seq_name=sequence_name or f"{stem}_AI_Markers",
        file_id=file_id,
        info=info,
        timebase=timebase,
        is_ntsc=is_ntsc,
        effective_fps=effective_fps,
        total_frames=total_frames,
        segments=segments,
    )

    if include_auto_cut_sequence:
        _build_auto_cut_sequence(
            parent_children=children,
            seq_id="sequence-2",
            file_id=file_id,
            info=info,
            timebase=timebase,
            is_ntsc=is_ntsc,
            effective_fps=effective_fps,
            total_source_frames=total_frames,
            segments=segments,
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
        help="同時生成 AI_Auto_Cut_Preview 第二條粗剪 Sequence",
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
        out = export_premiere_xml(
            original_video_path=video_path,
            segments=segments,
            output_path=args.output or None,
            include_auto_cut_sequence=args.auto_cut,
        )
        print(f"Premiere Pro XML 匯出完成：{out}")
        return 0
    except Exception as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
