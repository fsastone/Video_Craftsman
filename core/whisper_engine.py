"""Module 2: Local faster-whisper STT (word timestamps), SRT/compact export, and optional Ollama proofreading.

Can be imported by Streamlit UI or run independently via CLI:
    python -m core.whisper_engine transcribe <audio_or_video_path> --model large-v3-turbo --device cuda
    python -m core.whisper_engine proofread <transcript_json_path> --ollama-model qwen2.5:7b
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import wave
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import requests
from pydantic import BaseModel, Field

from core.config import (
    DEFAULT_OLLAMA_MODELS,
    OUTPUTS_DIR,
    VIDEO_EXTENSIONS,
    clean_user_path,
    ensure_workspace_dirs,
    get_ffmpeg_path,
    get_ollama_base_url,
    load_local_glossary,
)
from core.ffmpeg_tools import extract_whisper_audio

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ProgressCallback = Callable[[float, str], None]

WHISPER_MODEL_OPTIONS: list[str] = [
    "large-v3-turbo",
    "large-v3",
    "medium",
    "small",
    "base",
    "tiny",
]

_DLL_HANDLES: list[object] = []


class WhisperEngineError(RuntimeError):
    """Raised when Whisper transcription or Ollama proofreading fails."""


class WordStamp(BaseModel):
    """Single word/token timestamp emitted by faster-whisper."""

    word: str
    start: float
    end: float
    probability: float = 1.0


class TranscriptSegment(BaseModel):
    """Subtitle/transcript segment with optional word-level timestamps."""

    index: int
    start: float
    end: float
    text: str
    words: list[WordStamp] = Field(default_factory=list)


class TranscriptResult(BaseModel):
    """Complete transcription result persisted as intermediate JSON."""

    source_path: str
    audio_path: str
    model_name: str
    device: str
    compute_type: str
    language: str
    language_probability: float = 0.0
    duration_sec: float = 0.0
    vad_filter: bool = True
    initial_prompt: str = ""
    segments: list[TranscriptSegment] = Field(default_factory=list)
    proofread_model: Optional[str] = None
    proofread_segments: Optional[list[TranscriptSegment]] = None
    # Stores multiple local-model proofread outputs keyed by model name (e.g. "gemma4:e4b", "qwen3.5:9b")
    proofread_variants: dict[str, list[TranscriptSegment]] = Field(default_factory=dict)


def sanitize_model_tag(model_name: str) -> str:
    """Convert Ollama model name (e.g. 'gemma4:e4b', 'qwen3.5:9b') into a clean filename suffix."""
    tag = re.sub(r"[:/\\\s]+", "_", model_name.strip())
    tag = re.sub(r"[^0-9A-Za-z._-]+", "", tag)
    return tag or "local"


def register_nvidia_dll_dirs() -> list[str]:
    """Register pip-installed NVIDIA CUDA/cuDNN DLL directories on Windows."""
    if os.name != "nt":
        return []

    added: list[str] = []
    candidate_roots: list[Path] = []
    for sp in sys.path:
        if sp:
            nv_dir = Path(sp) / "nvidia"
            if nv_dir.is_dir():
                candidate_roots.append(nv_dir)

    seen: set[str] = set()
    current_path = os.environ.get("PATH", "")
    for nv_root in candidate_roots:
        for bin_dir in nv_root.glob("*/bin"):
            if bin_dir.is_dir():
                dir_str = str(bin_dir.resolve())
                if dir_str in seen:
                    continue
                seen.add(dir_str)
                try:
                    if hasattr(os, "add_dll_directory"):
                        _DLL_HANDLES.append(os.add_dll_directory(dir_str))
                    if dir_str not in current_path:
                        current_path = f"{dir_str};{current_path}"
                    added.append(dir_str)
                except OSError:
                    pass

    if added:
        os.environ["PATH"] = current_path
    return added


def get_cuda_info() -> dict[str, object]:
    """Detect whether ctranslate2 sees CUDA devices and supported compute types."""
    register_nvidia_dll_dirs()
    try:
        import ctranslate2

        count = int(ctranslate2.get_cuda_device_count())
        compute_types = (
            sorted(ctranslate2.get_supported_compute_types("cuda")) if count > 0 else []
        )
        return {
            "available": count > 0,
            "device_count": count,
            "compute_types": compute_types,
            "ctranslate2_version": ctranslate2.__version__,
        }
    except Exception as exc:
        return {
            "available": False,
            "device_count": 0,
            "compute_types": [],
            "error": str(exc),
        }


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into SRT timestamp HH:MM:SS,mmm."""
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_compact_timestamp(seconds: float) -> str:
    """Format seconds into compact MM:SS.d (or HH:MM:SS.d if >= 1 hour)."""
    sec = max(0.0, float(seconds))
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    rem_sec = sec % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{rem_sec:04.1f}"
    return f"{minutes:02d}:{rem_sec:04.1f}"


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _text_visual_length(text: str) -> int:
    return len(text.strip())


_TRAILING_MODAL_RE = re.compile(r"([啊嘛呢喔啦欸耶]+)(?=[，。！？、；：,.!?;:\s]|$)")


def _strip_modal_particles(text: str) -> str:
    """Always strip trailing/clause-end spoken modal particles (啊/嘛/呢/喔/啦/欸/耶) for clean subtitles."""
    cleaned = _TRAILING_MODAL_RE.sub("", text)
    cleaned = re.sub(r"([，、；：,;:])\1+", r"\1", cleaned)
    return _clean_text(cleaned)


def split_segments_by_max_chars(
    segments: list[TranscriptSegment],
    max_chars: int = 15,
) -> list[TranscriptSegment]:
    """Split long subtitle segments to respect max_chars using word timestamps when available."""
    if max_chars <= 0:
        return [
            TranscriptSegment(
                index=i + 1,
                start=s.start,
                end=s.end,
                text=_clean_text(s.text),
                words=s.words,
            )
            for i, s in enumerate(segments)
            if _clean_text(s.text)
        ]

    output: list[TranscriptSegment] = []
    punct_breaks = set("，。！？、；：,.!?;:")

    for seg in segments:
        cleaned = _clean_text(seg.text)
        if not cleaned:
            continue

        if _text_visual_length(cleaned) <= max_chars:
            output.append(
                TranscriptSegment(
                    index=len(output) + 1,
                    start=seg.start,
                    end=seg.end,
                    text=cleaned,
                    words=seg.words,
                )
            )
            continue

        # Prefer word-level timestamps for accurate splitting
        if seg.words:
            buf_words: list[WordStamp] = []
            buf_text = ""

            def _flush() -> None:
                nonlocal buf_words, buf_text
                text_out = _clean_text(buf_text)
                if text_out and buf_words:
                    output.append(
                        TranscriptSegment(
                            index=len(output) + 1,
                            start=buf_words[0].start,
                            end=max(buf_words[-1].end, buf_words[0].start + 0.05),
                            text=text_out,
                            words=list(buf_words),
                        )
                    )
                buf_words = []
                buf_text = ""

            for w in seg.words:
                piece = w.word
                candidate = _clean_text(buf_text + piece)
                if buf_words and _text_visual_length(candidate) > max_chars:
                    _flush()
                buf_words.append(w)
                buf_text += piece
                if (
                    buf_text.rstrip()
                    and buf_text.rstrip()[-1] in punct_breaks
                    and _text_visual_length(buf_text) >= max(4, max_chars // 2)
                ):
                    _flush()

            _flush()
        else:
            # Fallback: split by punctuation or fixed length with proportional timing
            chunks = _split_text_chunks(cleaned, max_chars)
            total_len = sum(len(c) for c in chunks) or 1
            duration = max(seg.end - seg.start, 0.1)
            cursor = seg.start
            for chunk in chunks:
                part_dur = duration * (len(chunk) / total_len)
                end_t = min(seg.end, cursor + part_dur)
                output.append(
                    TranscriptSegment(
                        index=len(output) + 1,
                        start=round(cursor, 3),
                        end=round(max(end_t, cursor + 0.05), 3),
                        text=chunk,
                        words=[],
                    )
                )
                cursor = end_t

    for i, item in enumerate(output, start=1):
        item.index = i
    return output


def _split_text_chunks(text: str, max_chars: int) -> list[str]:
    """Split text cleanly along punctuation, or near balanced semantic boundaries (avoiding tiny orphans)."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars + 2:
        return [cleaned]

    parts = [p.strip() for p in re.split(r"(?<=[，。！？、；：,.!?;:])", cleaned) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for part in parts:
        if len(part) > max_chars + 2:
            if cur:
                chunks.append(cur)
                cur = ""
            # Split long unpunctuated clause into balanced halves near natural Chinese break chars
            rem = part
            while len(rem) > max_chars + 2:
                target_mid = max(len(rem) // 2, len(rem) - max_chars)
                lo = max(4, min(target_mid - 3, max_chars - 5))
                hi = min(len(rem) - 4, max_chars)
                split_at = hi
                # Prefer breaking right BEFORE a preposition/verb/conjunction or right AFTER 的/了/過
                best_pos = -1
                best_dist = 999
                mid = len(rem) // 2
                for pos in range(lo, hi + 1):
                    ch_prev = rem[pos - 1]
                    ch_curr = rem[pos]
                    if ch_prev in "了過著地" or ch_curr in "在把跟和就也會要是到從往再把這那":
                        dist = abs(pos - mid)
                        if dist < best_dist:
                            best_dist = dist
                            best_pos = pos
                if best_pos > 0:
                    split_at = best_pos
                else:
                    # Balanced cut so we never emit an ugly 2-3 char orphan tail
                    split_at = min(max_chars, max(len(rem) // 2, len(rem) - max_chars))
                chunks.append(rem[:split_at].strip())
                rem = rem[split_at:].strip()
            if rem:
                chunks.append(rem)
        elif len(cur) + len(part) <= max_chars + 1:
            cur += part
        else:
            if cur:
                chunks.append(cur)
            cur = part
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


def _merge_short_fragments(
    segments: list[TranscriptSegment],
    max_chars: int = 18,
    max_gap_sec: float = 0.55,
) -> list[TranscriptSegment]:
    """Merge consecutive short/incomplete Whisper fragments into complete readable sentences."""
    if not segments:
        return []
    merged: list[TranscriptSegment] = []
    for seg in segments:
        text = _clean_text(seg.text)
        if not text:
            continue
        if merged:
            prev = merged[-1]
            gap = seg.start - prev.end
            prev_ends_sentence = bool(prev.text and prev.text[-1] in "。！？?!")
            combined = _clean_text(prev.text + ("，" if prev.text[-1] not in "，、；：,;" else "") + text)
            # Merge if closely spoken, previous line wasn't a finished sentence, and combined fits neatly
            should_merge = (
                gap <= max_gap_sec
                and not prev_ends_sentence
                and _text_visual_length(combined) <= max_chars + 2
                and (
                    _text_visual_length(prev.text) <= 8
                    or _text_visual_length(text) <= 7
                    or prev.text[-1] not in "，、；：,;"
                )
            )
            if should_merge:
                # If previous ended without punctuation and gap is tiny (<0.18s), join directly without comma
                joiner = "" if (gap < 0.18 and prev.text[-1] not in "，、；：,;") else (
                    "" if prev.text[-1] in "，、；：,;" else "，"
                )
                prev.text = _clean_text(prev.text + joiner + text)
                prev.end = max(prev.end, seg.end)
                if prev.words and seg.words:
                    prev.words = list(prev.words) + list(seg.words)
                else:
                    prev.words = []
                continue
        merged.append(
            TranscriptSegment(
                index=len(merged) + 1,
                start=seg.start,
                end=seg.end,
                text=text,
                words=list(seg.words),
            )
        )
    for i, item in enumerate(merged, start=1):
        item.index = i
    return merged


def segments_to_srt(segments: list[TranscriptSegment]) -> str:
    """Render transcript segments into standard .srt subtitle text."""
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        text = _clean_text(seg.text)
        if not text:
            continue
        start_ts = format_srt_timestamp(seg.start)
        end_ts = format_srt_timestamp(max(seg.end, seg.start + 0.05))
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def segments_to_compact_text(segments: list[TranscriptSegment]) -> str:
    """Render compact timestamp transcript `[MM:SS.d - MM:SS.d] 文字` for Module 3."""
    lines: list[str] = []
    for seg in segments:
        text = _clean_text(seg.text)
        if not text:
            continue
        lines.append(
            f"[{format_compact_timestamp(seg.start)} - {format_compact_timestamp(seg.end)}] {text}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def _parse_srt_timestamp(ts: str) -> float:
    m = re.match(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})", ts.strip())
    if not m:
        return 0.0
    h, mn, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return h * 3600 + mn * 60 + s + ms / 1000.0


def srt_to_compact_text(srt_text: str) -> str:
    """Convert standard .srt content in-memory into compact `[MM:SS.d - MM:SS.d] 文字` for Gemini."""
    lines: list[str] = []
    blocks = re.split(r"\r?\n\s*\r?\n", srt_text.strip())
    ts_re = re.compile(r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})")
    for block in blocks:
        b_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(b_lines) < 2:
            continue
        ts_idx = next((i for i, ln in enumerate(b_lines) if ts_re.search(ln)), -1)
        if ts_idx < 0 or ts_idx + 1 >= len(b_lines):
            continue
        m = ts_re.search(b_lines[ts_idx])
        assert m is not None
        start_s = _parse_srt_timestamp(m.group(1))
        end_s = _parse_srt_timestamp(m.group(2))
        text = _clean_text(" ".join(b_lines[ts_idx + 1 :]))
        if text:
            lines.append(
                f"[{format_compact_timestamp(start_s)} - {format_compact_timestamp(end_s)}] {text}"
            )
    return "\n".join(lines) + ("\n" if lines else "")


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def select_whisper_prompt_terms(
    glossary_terms: Optional[list[str]],
    max_chars: int = 115,
) -> list[str]:
    """Select concise high-coverage representative terms fitting Whisper's 224-token prompt limit.

    Whisper's initial_prompt is hard-capped at 224 tokens (~115–135 Traditional Chinese chars plus
    prefix). When a glossary is large (e.g. 500–3,000 terms), greedy rare-character set cover
    automatically picks ~30–40 compact terms maximizing distinct specialized CJK characters.
    """
    terms = list(dict.fromkeys(t.strip() for t in (glossary_terms or []) if t.strip()))
    if not terms:
        return []
    if len("、".join(terms)) <= max_chars:
        return terms

    # Count character frequency across the whole glossary: lower-frequency chars are rarer & harder for STT
    char_freq: dict[str, int] = {}
    term_cjk: dict[str, set[str]] = {}
    for t in terms:
        chars = set(_CJK_RE.findall(t))
        term_cjk[t] = chars
        for ch in chars:
            char_freq[ch] = char_freq.get(ch, 0) + 1

    covered: set[str] = set()
    selected: list[str] = []
    used_chars = 0
    remaining = list(terms)

    while remaining:
        best_term: Optional[str] = None
        best_score = 0.0
        for t in remaining:
            add_len = len(t) + (1 if selected else 0)
            if used_chars + add_len > max_chars:
                continue
            new_chars = term_cjk[t] - covered
            if not new_chars:
                continue
            rarity_gain = sum(1.0 / (1.0 + char_freq[c] * 0.25) for c in new_chars)
            # Favor compact 2-4 char terms so more distinct rare characters fit in 115 chars
            score = rarity_gain / (max(len(t), 1) ** 0.72)
            if score > best_score:
                best_score = score
                best_term = t

        if best_term is None:
            break
        selected.append(best_term)
        used_chars += len(best_term) + (1 if len(selected) > 1 else 0)
        covered.update(term_cjk[best_term])
        remaining.remove(best_term)

    return selected


def _normalize_taiwan_pinyin(syllable: str) -> str:
    """Fold common Taiwan Mandarin STT phonetic confusions for fuzzy matching only."""
    s = re.sub(r"[^a-z]", "", syllable.lower())
    if not s:
        return ""
    # Retroflex <-> flat sibilants
    if s.startswith(("zh", "ch", "sh")):
        s = s[0] + s[2:]
    # Common aspirated/unaspirated, n/l, f/h, and palatal confusions
    if s.startswith("p"):
        s = "b" + s[1:]
    elif s.startswith("t"):
        s = "d" + s[1:]
    elif s.startswith("k"):
        s = "g" + s[1:]
    elif s.startswith("q"):
        s = "j" + s[1:]
    elif s.startswith("n"):
        s = "l" + s[1:]
    elif s.startswith("r"):
        s = "l" + s[1:]
    elif s.startswith("f"):
        s = "h" + s[1:]
    # Front/back nasal merger (an/ang, en/eng, in/ing) and Taiwan en<->un slip (e.g. 韌 ren <-> 輪 lun)
    if s.endswith(("ang", "eng", "ing")):
        s = s[:-1]
    if s == "lun":
        s = "len"
    return s


def _cjk_to_norm_syllables(text: str) -> tuple[list[str], list[str]]:
    """Extract CJK characters and their normalized Taiwan-fuzzy pinyin syllables."""
    cjk_chars = _CJK_RE.findall(text)
    if not cjk_chars:
        return [], []
    try:
        from pypinyin import Style, lazy_pinyin

        raw_syls = lazy_pinyin("".join(cjk_chars), style=Style.NORMAL, errors="ignore")
    except Exception:
        return cjk_chars, cjk_chars
    norm = [_normalize_taiwan_pinyin(s) for s in raw_syls]
    if len(norm) != len(cjk_chars):
        norm = [_normalize_taiwan_pinyin(lazy_pinyin(ch, style=Style.NORMAL)[0]) for ch in cjk_chars]
    return cjk_chars, norm


def _query_free_vram_mb() -> Optional[int]:
    """Query free NVIDIA GPU VRAM in MiB via nvidia-smi (<30ms), returning None if unavailable."""
    try:
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            creationflags=creationflags,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            first = res.stdout.strip().splitlines()[0].strip()
            return int(float(first))
    except Exception:
        pass
    return None


def select_dynamic_num_ctx(estimated_tokens: int = 1200) -> int:
    """Pick the tightest safe Ollama num_ctx based on live free GPU VRAM to prevent RAM spillover.

    Empirical RTX 4060 8GB sweep on qwen3.5:9b showed identical output across 2048–8192,
    while 2048–6144 stay 100% GPU (5.18–5.31 GB) and 8192 spills to CPU RAM (87% GPU).
    """
    min_needed = 2048 if estimated_tokens <= 1700 else 3072
    free_mb = _query_free_vram_mb()
    if free_mb is None:
        return min_needed
    if free_mb >= 7000:
        return max(min_needed, 4096)
    if free_mb >= 6000:
        return max(min_needed, 3072)
    return min_needed


def filter_glossary_by_phonetics(
    glossary_terms: list[str],
    transcript_text: str,
    max_terms: int = 15,
) -> list[str]:
    """Retrieve the most phonetically relevant glossary terms using IDF-weighted fuzzy pinyin (<10ms).

    Uses Inverse Document Frequency (IDF) across glossary syllables so high-frequency generic
    suffixes cannot trigger false-positive compound explosions; distinctive root syllables dominate.
    """
    terms = list(dict.fromkeys(t.strip() for t in glossary_terms if t.strip()))
    if not terms or not transcript_text.strip():
        return terms[:max_terms]

    tr_chars, tr_syls = _cjk_to_norm_syllables(transcript_text)
    if not tr_syls:
        return terms[:max_terms]

    # Build a filler-stripped copy (skipping spoken '的') so inserted particles don't break alignment
    paired_no_de = [(ch, sy) for ch, sy in zip(tr_chars, tr_syls) if ch != "的"]
    if paired_no_de:
        tr_chars = [p[0] for p in paired_no_de]
        tr_syls = [p[1] for p in paired_no_de]

    # Pre-compute normalized syllables & IDF weights across all glossary terms
    parsed_terms: list[tuple[int, str, list[str], list[str]]] = []
    syl_doc_freq: dict[str, int] = {}
    for orig_idx, term in enumerate(terms):
        t_chars, t_syls = _cjk_to_norm_syllables(term)
        parsed_terms.append((orig_idx, term, t_chars, t_syls))
        for unique_syl in set(t_syls):
            syl_doc_freq[unique_syl] = syl_doc_freq.get(unique_syl, 0) + 1

    total_terms = max(len(terms), 1)
    idf: dict[str, float] = {
        syl: math.log((total_terms + 1.0) / (df + 1.0)) + 0.35
        for syl, df in syl_doc_freq.items()
    }

    tr_len = len(tr_syls)
    syl_positions: dict[str, list[int]] = {}
    bigrams: set[tuple[str, str]] = set()
    for i, syl in enumerate(tr_syls):
        syl_positions.setdefault(syl, []).append(i)
        if i + 1 < tr_len:
            bigrams.add((syl, tr_syls[i + 1]))

    tr_joined = "".join(tr_chars)
    scored: list[tuple[float, int, str]] = []

    for orig_idx, term, t_chars, t_syls in parsed_terms:
        L = len(t_syls)
        if L == 0:
            if term.lower() in transcript_text.lower():
                scored.append((2.5, orig_idx, term))
            continue

        t_joined = "".join(t_chars)
        if t_joined in tr_joined:
            scored.append((3.0 + min(L, 5) * 0.05, orig_idx, term))
            continue

        if L == 1:
            continue

        total_idf = sum(idf.get(s, 1.0) for s in t_syls)
        if total_idf <= 0:
            continue

        if L == 2:
            if (t_syls[0], t_syls[1]) in bigrams:
                exact_bonus = 0.0
                for pos in syl_positions.get(t_syls[0], ()):
                    if pos + 1 < tr_len and tr_syls[pos + 1] == t_syls[1]:
                        if tr_chars[pos] == t_chars[0] or tr_chars[pos + 1] == t_chars[1]:
                            exact_bonus = 0.35
                            break
                scored.append((1.8 + exact_bonus, orig_idx, term))
            continue

        # L >= 3: anchor candidate windows from distinctive syllables (top 2 highest-IDF syllables)
        anchor_offsets = sorted(range(L), key=lambda k: -idf.get(t_syls[k], 1.0))[:2]
        cand_starts: set[int] = set()
        for offset in anchor_offsets:
            for pos in syl_positions.get(t_syls[offset], ()):
                st = pos - offset
                if 0 <= st <= tr_len - L:
                    cand_starts.add(st)

        best_idf_ratio = 0.0
        best_syl_ratio = 0.0
        best_char_hits = 0
        for st in cand_starts:
            matched_idf = 0.0
            syl_hits = 0
            char_hits = 0
            for k in range(L):
                if tr_syls[st + k] == t_syls[k]:
                    syl_hits += 1
                    matched_idf += idf.get(t_syls[k], 1.0)
                    if tr_chars[st + k] == t_chars[k]:
                        char_hits += 1
                elif (
                    (tr_syls[st + k][:1] == t_syls[k][:1] and len(t_syls[k]) >= 2)
                    or {tr_syls[st + k], t_syls[k]} in ({"yuan", "yun"}, {"juan", "jun"}, {"xuan", "xun"}, {"quan", "qun"})
                ):
                    # Partial credit for close initial/vowel glide (e.g. yuan<->yun, ji<->jin)
                    is_glide = {tr_syls[st + k], t_syls[k]} in ({"yuan", "yun"}, {"juan", "jun"}, {"xuan", "xun"}, {"quan", "qun"})
                    matched_idf += idf.get(t_syls[k], 1.0) * (0.70 if is_glide else 0.25)

            idf_ratio = matched_idf / total_idf
            if idf_ratio > best_idf_ratio:
                best_idf_ratio = idf_ratio
                best_syl_ratio = syl_hits / L
                best_char_hits = char_hits

        # Require strong IDF-weighted root match (prevents generic suffixes alone from triggering!)
        if L == 3 and (best_syl_ratio >= 0.99 or (best_syl_ratio >= 0.66 and best_idf_ratio >= 0.64)):
            scored.append((1.4 + best_idf_ratio * 0.9 + best_char_hits * 0.12, orig_idx, term))
        elif L >= 4 and (best_idf_ratio >= 0.68 and best_syl_ratio >= 0.50):
            scored.append((1.3 + best_idf_ratio * 1.0 + best_char_hits * 0.10, orig_idx, term))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [term for _, _, term in scored[:max_terms]]


def build_initial_prompt(
    glossary_terms: Optional[list[str]] = None,
    custom_prompt: str = "",
) -> str:
    """Build Whisper initial_prompt safely within the 224-token hard limit."""
    parts: list[str] = ["以下是繁體中文教學影片的逐字稿。"]
    selected = select_whisper_prompt_terms(glossary_terms, max_chars=115)
    if selected:
        parts.append("常用專有名詞：" + "、".join(selected) + "。")
    if custom_prompt.strip():
        parts.append(custom_prompt.strip())
    return " ".join(parts)


def _normalize_quiet_audio(audio: np.ndarray, target_rms_db: float = -22.0, max_peak: float = 0.90) -> np.ndarray:
    """Gently boost quiet speech recordings without clipping, improving VAD & Whisper stability."""
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    peak = float(np.max(np.abs(audio)))
    if rms < 1e-6 or peak < 1e-6:
        return audio
    target_rms = 10.0 ** (target_rms_db / 20.0)
    if rms >= target_rms:
        return audio
    gain = min(target_rms / rms, max_peak / peak, 10.0)
    if gain > 1.05:
        return (audio * gain).astype(np.float32)
    return audio


def _load_audio_float32_16k(audio_path: Path, normalize: bool = True) -> np.ndarray:
    """Load audio as 16kHz mono float32 numpy array (bypasses PyAV compatibility issues)."""
    audio_arr: Optional[np.ndarray] = None
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                if (
                    wf.getnchannels() == 1
                    and wf.getframerate() == 16000
                    and wf.getsampwidth() == 2
                ):
                    raw = wf.readframes(wf.getnframes())
                    audio_arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except wave.Error:
            pass

    if audio_arr is None:
        ffmpeg = get_ffmpeg_path()
        if not ffmpeg:
            raise WhisperEngineError("找不到 ffmpeg，無法解碼非 16kHz 單聲道 WAV 的音訊檔。")

        cmd = [
            str(ffmpeg),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        res = subprocess.run(cmd, capture_output=True, creationflags=creationflags, check=False)
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise WhisperEngineError(f"FFmpeg 音訊解碼失敗：{err}")
        audio_arr = np.frombuffer(res.stdout, dtype=np.float32).copy()

    return _normalize_quiet_audio(audio_arr) if normalize else audio_arr


def transcribe_media(
    input_path: str | Path,
    model_name: str = "large-v3-turbo",
    device: str = "cuda",
    compute_type: str = "float16",
    language: Optional[str] = "zh",
    initial_prompt: str = "",
    vad_filter: bool = True,
    beam_size: int = 5,
    condition_on_previous_text: bool = False,
    repetition_penalty: float = 1.08,
    hallucination_silence_threshold: Optional[float] = 1.5,
    progress_callback: Optional[ProgressCallback] = None,
) -> TranscriptResult:
    """Transcribe an audio (.wav) or video file using faster-whisper with word_timestamps=True."""
    ensure_workspace_dirs()
    register_nvidia_dll_dirs()

    src = clean_user_path(str(input_path)).resolve()
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"找不到輸入音訊／影片檔案：{src}")

    # Auto-extract 16kHz mono WAV if user passes a video file directly
    if src.suffix.lower() in VIDEO_EXTENSIONS:
        if progress_callback:
            progress_callback(0.02, "偵測到影片檔，先呼叫模組 1 抽取 16kHz 單聲道 WAV...")

        def _extract_cb(r: float, msg: str) -> None:
            if progress_callback:
                progress_callback(0.02 + r * 0.13, msg)

        audio_path = extract_whisper_audio(src, progress_callback=_extract_cb)
        base_progress = 0.15
    else:
        audio_path = src
        base_progress = 0.0

    effective_device = device
    effective_compute = compute_type
    if effective_device == "cpu" and effective_compute == "float16":
        effective_compute = "int8"

    if progress_callback:
        progress_callback(
            base_progress + 0.05,
            f"載入 faster-whisper 模型：{model_name}（{effective_device} / {effective_compute}）...",
        )

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise WhisperEngineError("未安裝 faster-whisper，請先執行 pip install -r requirements.txt") from exc

    try:
        model = WhisperModel(
            model_name,
            device=effective_device,
            compute_type=effective_compute,
        )
    except Exception as exc:
        hint = ""
        if effective_device == "cuda":
            hint = "（若為 CUDA / cuDNN DLL 缺失，請確認已安裝 nvidia-cublas / nvidia-cudnn 或改用 CPU 模式測試）"
        raise WhisperEngineError(f"載入 Whisper 模型失敗：{exc} {hint}") from exc

    if progress_callback:
        progress_callback(base_progress + 0.12, "開始執行語音辨識（word_timestamps=True）...")

    lang_arg = None if (not language or language == "auto") else language
    prompt_arg = initial_prompt.strip() or None

    try:
        audio_array = _load_audio_float32_16k(audio_path, normalize=True)
        seg_iter, info = model.transcribe(
            audio_array,
            language=lang_arg,
            initial_prompt=prompt_arg,
            word_timestamps=True,
            vad_filter=vad_filter,
            beam_size=beam_size,
            condition_on_previous_text=condition_on_previous_text,
            repetition_penalty=repetition_penalty,
            hallucination_silence_threshold=hallucination_silence_threshold,
        )
        total_duration = float(getattr(info, "duration", 0.0) or 0.0)
        detected_lang = str(getattr(info, "language", lang_arg or "unknown"))
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

        segments: list[TranscriptSegment] = []
        for idx, raw_seg in enumerate(seg_iter, start=1):
            words: list[WordStamp] = []
            if getattr(raw_seg, "words", None):
                for w in raw_seg.words:
                    words.append(
                        WordStamp(
                            word=str(w.word),
                            start=round(float(w.start), 3),
                            end=round(float(w.end), 3),
                            probability=round(float(getattr(w, "probability", 1.0)), 4),
                        )
                    )
            seg_obj = TranscriptSegment(
                index=idx,
                start=round(float(raw_seg.start), 3),
                end=round(float(raw_seg.end), 3),
                text=_clean_text(str(raw_seg.text)),
                words=words,
            )
            if seg_obj.text:
                segments.append(seg_obj)

            if progress_callback and total_duration > 0:
                ratio = min(max(seg_obj.end / total_duration, 0.0), 0.99)
                mapped = base_progress + 0.12 + ratio * (0.88 - base_progress)
                progress_callback(
                    min(mapped, 0.99),
                    f"轉錄中：{format_compact_timestamp(seg_obj.end)} / {format_compact_timestamp(total_duration)}（已辨識 {len(segments)} 段）",
                )
    except Exception as exc:
        raise WhisperEngineError(f"Whisper 轉錄過程發生錯誤：{exc}") from exc
    finally:
        # Release GPU VRAM immediately so local Ollama models (e.g. Qwen/Gemma) have full VRAM
        try:
            del model
        except UnboundLocalError:
            pass
        gc.collect()

    if progress_callback:
        progress_callback(1.0, f"轉錄完成！共 {len(segments)} 段逐字稿。")

    return TranscriptResult(
        source_path=str(src),
        audio_path=str(audio_path),
        model_name=model_name,
        device=effective_device,
        compute_type=effective_compute,
        language=detected_lang,
        language_probability=round(lang_prob, 4),
        duration_sec=round(total_duration, 3),
        vad_filter=vad_filter,
        initial_prompt=initial_prompt.strip(),
        segments=segments,
    )


def is_sensevoice_available() -> bool:
    """Fast non-importing check for optional SenseVoiceSmall dual-ear assist packages."""
    return (
        importlib.util.find_spec("funasr") is not None
        and importlib.util.find_spec("opencc") is not None
    )


def _run_sensevoice_reference_for_batches(
    audio_path: Path,
    batches: list[list[TranscriptSegment]],
    device: str = "cuda",
    progress_callback: Optional[ProgressCallback] = None,
) -> list[str]:
    """Generate time-aligned Chinese reference transcripts per batch via SenseVoiceSmall (HF-only, offline-safe).

    Loads FunAudioLLM/SenseVoiceSmall strictly from Hugging Face (`hub="hf", disable_update=True`),
    runs ~0.1s per batch on GPU, and immediately releases VRAM before Ollama loads its LLM.
    """
    if not batches or not audio_path.is_file() or not is_sensevoice_available():
        return [""] * len(batches)

    sv_model = None
    try:
        import torch
        from funasr import AutoModel
        from funasr.utils.postprocess_utils import rich_transcription_postprocess
        from opencc import OpenCC

        if progress_callback:
            progress_callback(0.03, "SenseVoice 雙耳輔助：載入中文參考聲學模型（Hugging Face）...")

        dev = "cuda:0" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        sv_model = AutoModel(
            model="FunAudioLLM/SenseVoiceSmall",
            hub="hf",
            disable_update=True,
            device=dev,
        )
        cc_s2tw = OpenCC("s2tw")
        audio = _load_audio_float32_16k(audio_path, normalize=True)

        refs: list[str] = []
        for idx, batch in enumerate(batches):
            if progress_callback:
                progress_callback(
                    0.05 + (idx / max(len(batches), 1)) * 0.10,
                    f"SenseVoice 雙耳輔助：聽寫第 {idx + 1}/{len(batches)} 段參考中文...",
                )
            s_idx = max(0, int((batch[0].start - 0.25) * 16000))
            e_idx = min(len(audio), int((batch[-1].end + 0.35) * 16000))
            chunk = audio[s_idx:e_idx]
            if chunk.size < 1600:
                refs.append("")
                continue
            res = sv_model.generate(input=chunk, language="zh", use_itn=True)
            raw = rich_transcription_postprocess(res[0].get("text", "")) if res else ""
            refs.append(cc_s2tw.convert(raw).strip())
        return refs
    except Exception:
        return [""] * len(batches)
    finally:
        if sv_model is not None:
            del sv_model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def proofread_with_ollama(
    segments: list[TranscriptSegment],
    model: str,
    glossary_terms: Optional[list[str]] = None,
    max_chars_per_line: int = 15,
    remove_stutter: bool = True,
    audio_path: Optional[str | Path] = None,
    use_dual_ear: Optional[bool] = None,
    base_url: Optional[str] = None,
    batch_size: int = 10,
    timeout_sec: int = 180,
    progress_callback: Optional[ProgressCallback] = None,
) -> list[TranscriptSegment]:
    """Proofread segments via local Ollama /api/chat using strict JSON Schema.

    Pre-splits long Whisper segments using word timestamps first, then asks Ollama to
    proofread each numbered sentence 1-to-1 (preserving exact original timestamps and
    preventing 4B/9B models from summarizing away content or breaking JSON syntax).
    """
    if not segments:
        return []

    # Pre-split overly long Whisper paragraphs, then merge tiny broken fragments into whole clauses
    raw_units = split_segments_by_max_chars(
        segments,
        max_chars=max(max_chars_per_line + 6, 20),
    )
    unit_segments = _merge_short_fragments(
        raw_units,
        max_chars=max(max_chars_per_line + 4, 19),
    )
    if not unit_segments:
        return []

    url = f"{(base_url or get_ollama_base_url()).rstrip('/')}/api/chat"
    all_terms = [t.strip() for t in (glossary_terms if glossary_terms is not None else load_local_glossary()) if t.strip()]

    stutter_rule = (
        "2. 口語淨化：一律移除不適合書面字幕的句尾／句中語助詞（啊、嘛、呢、喔、啦、欸、耶），並刪除無實質語意的口吃卡詞（那個、呃、就是就是），但**保留講者完整說出的主詞、動詞、受詞與動作細節**。"
        if remove_stutter
        else "2. 語助詞清理：一律移除句尾／句中語助詞（啊、嘛、呢、喔、啦、欸、耶），其餘保持原口語結構並修正錯別字與專業術語。"
    )

    response_schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer"},
                        "text": {"type": "string"},
                    },
                    "required": ["index", "text"],
                },
            }
        },
        "required": ["items"],
    }

    dynamic_ctx = select_dynamic_num_ctx(estimated_tokens=1500)
    batches = [
        unit_segments[i : i + batch_size]
        for i in range(0, len(unit_segments), batch_size)
    ]
    total_batches = len(batches)

    # Optional SenseVoiceSmall dual-ear assist: enabled by default when installed & audio_path exists
    resolved_audio: Optional[Path] = None
    if audio_path:
        cand_a = clean_user_path(str(audio_path))
        if cand_a.is_file():
            resolved_audio = cand_a
    dual_ear_active = (
        (use_dual_ear if use_dual_ear is not None else is_sensevoice_available())
        and is_sensevoice_available()
        and resolved_audio is not None
    )
    sv_refs = (
        _run_sensevoice_reference_for_batches(
            resolved_audio,  # type: ignore[arg-type]
            batches,
            progress_callback=progress_callback,
        )
        if dual_ear_active
        else [""] * total_batches
    )
    has_any_sv = any(bool(r.strip()) for r in sv_refs)

    # Full-video IDF core terms scan BOTH Whisper draft & SenseVoice reference when available
    full_draft_text = "\n".join(s.text for s in unit_segments)
    if has_any_sv:
        full_draft_text = full_draft_text + "\n" + "\n".join(sv_refs)
    global_core_terms = filter_glossary_by_phonetics(all_terms, full_draft_text, max_terms=18)

    corrected_all: list[TranscriptSegment] = []

    for batch_idx, batch in enumerate(batches):
        sv_ref = sv_refs[batch_idx] if batch_idx < len(sv_refs) else ""
        if progress_callback:
            base_r = 0.16 if has_any_sv else 0.0
            span_r = 1.0 - base_r
            mode_tag = "雙耳交叉校對" if sv_ref else "校對"
            progress_callback(
                base_r + (batch_idx / total_batches) * span_r,
                f"Ollama ({model}) {mode_tag}第 {batch_idx + 1}/{total_batches} 批字幕...",
            )

        # Union of clean full-video IDF core terms + current batch's local phonetic hits (<= 24 terms)
        batch_text = "\n".join(s.text for s in batch) + (f"\n{sv_ref}" if sv_ref else "")
        local_terms = filter_glossary_by_phonetics(all_terms, batch_text, max_terms=8)
        merged_terms = list(dict.fromkeys(local_terms + global_core_terms))[:24]
        terms_str = "、".join(merged_terms) if merged_terms else "（無特別指定）"

        if sv_ref:
            system_prompt = (
                "你是台灣繁體中文教學影片的「專業字幕校對員」。你會同時收到兩套語音辨識結果：\n"
                "• 【Whisper 字幕】（主軸）：時間軸精準、台灣口語自然，但偶爾把專有名詞或動詞聽成不合語意的字。\n"
                "• 【中文輔助聽寫】（參照）：中文專有名詞與發音辨識較強，但偶爾有口語誤字。\n"
                "請以 Whisper 的句子結構與台灣用語為主，交叉比對【中文輔助聽寫】與【本段參考專有名詞】進行精準校對：\n"
                f"1. 專有名詞與聽錯詞修正（最高優先）：若 Whisper 某詞不通順或誤認，請結合中文輔助聽寫與辭庫果斷修正，命中辭庫時字形須與辭庫完全一致，嚴禁任何簡體字。本段參考專有名詞：{terms_str}\n"
                f"{stutter_rule}\n"
                "3. 保持完整口語句意：禁止「信雅達」式書面改寫或過度濃縮成電報短句（例：「這時候會用手抵住它，因為要給它阻力」應保留完整語意，不可壓成「用手抵住給阻力」）。\n"
                f"4. 完整句合併與對齊：輸入有幾條就輸出幾條且 index 完全一致；若相鄰兩條明顯是同一短句被硬切開，且合併後在約 {max_chars_per_line + 2} 字以內，請把完整句子放進前一條，並將後一條設為空字串 \"\"。\n"
                f"5. 每條字幕盡量維持完整通順的短句（參考上限 {max_chars_per_line} 字，禁止留下 2～3 字殘碎尾巴）。"
            )
            user_content = (
                f"【中文輔助聽寫（同時間區段參照）】\n{sv_ref}\n\n"
                "【待校對的 Whisper 字幕（請逐條校對並依 schema 輸出 JSON）】\n"
                + json.dumps([{"index": s.index, "text": s.text} for s in batch], ensure_ascii=False)
            )
        else:
            system_prompt = (
                "你是台灣繁體中文教學影片的「專業字幕校對員」。請嚴格遵守以下規則：\n"
                f"1. 專業術語修正（最高優先）：請仔細對照下方【本段參考專有名詞】，只要字幕中出現「同音錯字」或「發音相近、在教學語境下明顯不通順的殘缺詞」，請果斷修正為正確專有名詞，字形必須與辭庫完全一致，嚴禁輸出任何簡體字。本段參考專有名詞：{terms_str}\n"
                f"{stutter_rule}\n"
                "3. 保持完整口語句意：禁止「信雅達」式書面改寫或過度濃縮成電報短句（例：「這時候會用手抵住它，因為要給它阻力」應保留完整語意，不可壓成「用手抵住給阻力」）。\n"
                f"4. 完整句合併與對齊：輸入有幾條就輸出幾條且 index 完全一致；若相鄰兩條（如 index k 與 k+1）明顯是同一句話被硬切開的半句碎片，且合併後在約 {max_chars_per_line + 2} 字以內，請把完整句子放進前一條，並將後一條的 text 設為空字串 \"\"（系統會自動合併時間軸）。\n"
                f"5. 每條字幕盡量維持完整通順的短句（參考上限 {max_chars_per_line} 字，禁止留下 2～3 字殘碎尾巴）。"
            )
            user_content = (
                "請逐條校對以下字幕並依 schema 輸出 JSON：\n"
                + json.dumps([{"index": s.index, "text": s.text} for s in batch], ensure_ascii=False)
            )

        body = {
            "model": model,
            "stream": False,
            "think": False,
            "format": response_schema,
            "options": {"temperature": 0.0, "num_ctx": dynamic_ctx},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }

        try:
            resp = requests.post(url, json=body, timeout=timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            content = str(data.get("message", {}).get("content", "")).strip()
            parsed = json.loads(content)
            raw_items = parsed.get("items", []) if isinstance(parsed, dict) else []
            if not isinstance(raw_items, list):
                raise ValueError("Ollama 回傳 JSON 未包含有效 items 陣列")

            by_idx: dict[int, str] = {}
            for item in raw_items:
                if isinstance(item, dict) and "index" in item:
                    by_idx[int(item["index"])] = _clean_text(str(item.get("text", "")))

            for orig in batch:
                new_text = _strip_modal_particles(by_idx.get(orig.index, orig.text))
                if not new_text:
                    # If Ollama merged this fragment into the previous line (and gap is small), extend prev.end
                    if corrected_all and (orig.start - corrected_all[-1].end) <= 0.8:
                        corrected_all[-1].end = max(corrected_all[-1].end, orig.end)
                    continue
                corrected_all.append(
                    TranscriptSegment(
                        index=len(corrected_all) + 1,
                        start=orig.start,
                        end=orig.end,
                        text=new_text,
                        words=[],
                    )
                )
        except requests.RequestException as exc:
            raise WhisperEngineError(
                f"連線本地 Ollama 失敗（{url}）：{exc}。請確認 Ollama 已啟動且已下載模型 `{model}`。"
            ) from exc
        except (ValueError, json.JSONDecodeError) as exc:
            raise WhisperEngineError(
                f"解析 Ollama（{model}）校對結果失敗（第 {batch_idx + 1} 批）：{exc}"
            ) from exc

    # Gently wrap overly long lines without chopping normal short sentences
    final_segments = split_segments_by_max_chars(
        corrected_all,
        max_chars=max_chars_per_line + 3,
    )
    if progress_callback:
        progress_callback(1.0, f"Ollama 校對完成！共 {len(final_segments)} 條字幕。")
    return final_segments


def align_subtitle_variants(
    raw_segments: list[TranscriptSegment],
    variants: dict[str, list[TranscriptSegment]],
    max_chars: int = 15,
) -> list[dict[str, str]]:
    """Align raw Whisper segments and 1..N proofread variants by timestamp overlap.

    Returns rows anchored to chronological time slots so all columns scroll as one unified table
    and deleted/split segments in any model never cause downstream row drift.
    """
    raw_wrapped = split_segments_by_max_chars(raw_segments, max_chars=max_chars)
    wrapped_variants: dict[str, list[TranscriptSegment]] = {
        m_key: split_segments_by_max_chars(segs, max_chars=max_chars)
        for m_key, segs in variants.items()
        if segs
    }

    if not raw_wrapped:
        return []

    # Assign each variant segment to the single raw segment with highest overlap (or nearest midpoint)
    assigned: dict[str, dict[int, list[str]]] = {m_key: {} for m_key in wrapped_variants}
    for m_key, v_segs in wrapped_variants.items():
        for vs in v_segs:
            v_mid = (vs.start + vs.end) / 2.0
            best_idx = -1
            best_overlap = -1.0
            for idx, rs in enumerate(raw_wrapped):
                overlap = min(rs.end, vs.end) - max(rs.start, vs.start)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_idx = idx
            if best_overlap <= 0.0:
                # Fallback to nearest time window within 1.5s
                best_idx = min(
                    range(len(raw_wrapped)),
                    key=lambda i: abs(((raw_wrapped[i].start + raw_wrapped[i].end) / 2.0) - v_mid),
                )
            assigned[m_key].setdefault(best_idx, []).append(vs.text)

    rows: list[dict[str, str]] = []
    for idx, rs in enumerate(raw_wrapped):
        row: dict[str, str] = {
            "時間": f"{format_compact_timestamp(rs.start)} - {format_compact_timestamp(rs.end)}",
            "原始字幕 (Whisper)": rs.text,
        }
        for m_key in wrapped_variants:
            pieces = assigned[m_key].get(idx, [])
            row[m_key] = " / ".join(pieces) if pieces else "—"
        rows.append(row)
    return rows


def export_transcript_outputs(
    result: TranscriptResult,
    max_chars_per_line: int = 15,
    output_dir: Optional[Path] = None,
    stem_override: Optional[str] = None,
    also_save_beside_source: bool = False,
) -> dict[str, Path]:
    """Export intermediate word-level JSON, compact timestamp TXT, and SRT subtitle files.

    Proofread files are suffixed directly with the sanitized local model name
    (e.g. `<stem>_gemma4_e4b.srt`, `<stem>_qwen3.5_9b.srt`) to support multi-model A/B comparison.
    """
    ensure_workspace_dirs()
    out_dir = (output_dir or OUTPUTS_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(result.source_path)
    stem = stem_override or src_path.stem
    if stem.endswith("_16k_mono"):
        stem = stem[: -len("_16k_mono")]

    # Keep proofread_variants synchronized with latest proofread_model / proofread_segments
    if result.proofread_model and result.proofread_segments:
        result.proofread_variants[result.proofread_model] = result.proofread_segments

    json_path = out_dir / f"{stem}_transcript.json"
    json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    # Export raw wrapped SRT (compact format for Gemini is generated in-memory directly from .srt)
    raw_wrapped = split_segments_by_max_chars(result.segments, max_chars=max_chars_per_line)
    raw_srt_text = segments_to_srt(raw_wrapped)
    srt_path = out_dir / f"{stem}.srt"
    srt_path.write_text(raw_srt_text, encoding="utf-8")

    exported: dict[str, Path] = {
        "json": json_path,
        "srt": srt_path,
    }

    side_dir = src_path.parent if (also_save_beside_source and src_path.parent.is_dir() and src_path.parent.resolve() != out_dir) else None
    if side_dir is not None:
        (side_dir / f"{stem}.srt").write_text(raw_srt_text, encoding="utf-8")

    for model_key, segs in result.proofread_variants.items():
        if not segs:
            continue
        model_tag = sanitize_model_tag(model_key)
        pr_wrapped = split_segments_by_max_chars(segs, max_chars=max_chars_per_line)
        pr_srt_text = segments_to_srt(pr_wrapped)
        pr_srt_path = out_dir / f"{stem}_{model_tag}.srt"
        pr_srt_path.write_text(pr_srt_text, encoding="utf-8")
        exported[f"model_srt::{model_key}"] = pr_srt_path
        if side_dir is not None:
            (side_dir / f"{stem}_{model_tag}.srt").write_text(pr_srt_text, encoding="utf-8")

    return exported


def delete_proofread_variant(
    transcript_json_path: Path,
    model_key: str,
) -> None:
    """Remove a specific local-model proofread variant from JSON and delete its SRT/compact files."""
    if not transcript_json_path.is_file():
        return
    res = TranscriptResult.model_validate_json(transcript_json_path.read_text(encoding="utf-8"))
    res.proofread_variants.pop(model_key, None)
    if res.proofread_model == model_key:
        remaining = list(res.proofread_variants.keys())
        res.proofread_model = remaining[-1] if remaining else None
        res.proofread_segments = res.proofread_variants[res.proofread_model] if res.proofread_model else None
    transcript_json_path.write_text(res.model_dump_json(indent=2), encoding="utf-8")

    stem = transcript_json_path.stem[: -len("_transcript")]
    tag = sanitize_model_tag(model_key)
    for fname in (f"{stem}_{tag}.srt", f"{stem}_{tag}_compact.txt"):
        target = transcript_json_path.parent / fname
        if target.is_file():
            target.unlink(missing_ok=True)


def _cli_progress(ratio: float, message: str) -> None:
    bar_len = 24
    filled = int(round(max(0.0, min(ratio, 1.0)) * bar_len))
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(f"\r[{bar}] {message:<55}")
    sys.stdout.flush()
    if ratio >= 1.0:
        sys.stdout.write("\n")


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m core.whisper_engine",
        description="Video_Craftsman Module 2: faster-whisper 地端轉錄與 Ollama 字幕校對 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("transcribe", help="執行 faster-whisper 轉錄並輸出 JSON/SRT/精簡逐字稿")
    p_tr.add_argument("input", help="輸入 WAV 音訊檔或影片檔路徑")
    p_tr.add_argument("--model", default="large-v3-turbo", help="Whisper 模型名稱")
    p_tr.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p_tr.add_argument(
        "--compute-type",
        choices=["float16", "int8", "int8_float16", "float32"],
        default="float16",
    )
    p_tr.add_argument("--language", default="zh", help="語言代碼（如 zh、en，或 auto）")
    p_tr.add_argument("--prompt", default="", help="額外 initial_prompt 提示文字")
    p_tr.add_argument("--no-vad", action="store_true", help="關閉 Silero VAD 過濾")
    p_tr.add_argument("--max-chars", type=int, default=15, help="SRT 單行字數上限")
    p_tr.add_argument("--ollama-model", default="", help="若指定模型名稱則接續執行 Ollama 校對")

    p_pr = sub.add_parser("proofread", help="對既有 transcript.json 執行本地 Ollama 校對")
    p_pr.add_argument("transcript_json", help="轉錄輸出的 *_transcript.json 路徑")
    p_pr.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODELS[0], help="Ollama 模型名稱")
    p_pr.add_argument("--max-chars", type=int, default=15, help="單行字數上限")
    p_pr.add_argument("--keep-stutter", action="store_true", help="保留口吃（僅標記不刪除）")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "transcribe":
            local_terms = load_local_glossary()
            prompt = build_initial_prompt(local_terms, args.prompt)
            result = transcribe_media(
                input_path=args.input,
                model_name=args.model,
                device=args.device,
                compute_type=args.compute_type,
                language=args.language,
                initial_prompt=prompt,
                vad_filter=not args.no_vad,
                progress_callback=_cli_progress,
            )
            if args.ollama_model:
                result.proofread_model = args.ollama_model
                result.proofread_segments = proofread_with_ollama(
                    result.segments,
                    model=args.ollama_model,
                    glossary_terms=local_terms,
                    max_chars_per_line=args.max_chars,
                    progress_callback=_cli_progress,
                )
            files = export_transcript_outputs(result, max_chars_per_line=args.max_chars)
            print("\n輸出檔案：")
            for k, path in files.items():
                print(f"  - {k}: {path}")
        elif args.command == "proofread":
            jpath = clean_user_path(args.transcript_json).resolve()
            result = TranscriptResult.model_validate_json(jpath.read_text(encoding="utf-8"))
            result.proofread_model = args.ollama_model
            result.proofread_segments = proofread_with_ollama(
                result.segments,
                model=args.ollama_model,
                glossary_terms=load_local_glossary(),
                max_chars_per_line=args.max_chars,
                remove_stutter=not args.keep_stutter,
                progress_callback=_cli_progress,
            )
            files = export_transcript_outputs(result, max_chars_per_line=args.max_chars)
            print("\n校對完成，輸出檔案：")
            for k, path in files.items():
                print(f"  - {k}: {path}")
        return 0
    except Exception as exc:
        print(f"\n[錯誤] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
