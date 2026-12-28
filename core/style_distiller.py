"""Style Distiller: compare Raw vs. Final edited videos to extract reusable editing prompts.

Two-stage workflow:
- Stage A (Pair Extraction): Upload 1 Raw Proxy + 1 Final Edited Proxy (+ optional .srt transcripts)
  to Gemini so it reverse-engineers what the editor kept, cut, sped up, or flagged for review.
- Stage B (Multi-Sample Distillation): Synthesize 2+ extracted sample records into one clean,
  human-readable StyleProfile saved locally in workspace/style_profiles.json (gitignored).
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time
from typing import Callable, Optional

from google.genai import types
from pydantic import BaseModel, Field

from core.config import STYLE_PROFILES_FILE, clean_user_path, ensure_workspace_dirs
from core.ffmpeg_tools import probe_media
from core.gemini_analyzer import (
    GEMINI_MODEL_OPTIONS,
    AnalysisMode,
    EditingCriteria,
    GeminiAnalyzerError,
    ServiceTierOption,
    _extract_token_usage,
    _get_client,
    estimate_cost_from_tokens,
    upload_video_to_gemini,
)

ProgressCallback = Callable[[float, str], None]


class StyleExtractionOutput(BaseModel):
    """Structured output returned by Gemini when comparing a Raw vs. Final video pair."""

    summary: str = Field(..., description="這組原片與成片剪輯策略的簡短總結（2～3 句繁體中文）")
    keep_criteria: str = Field(
        ...,
        description="【綠色保留標準】簡明繁體中文（1～3 句），描述剪輯師保留片段的具體原則（畫面角度、關鍵示範、口語重點等），嚴禁出現英文程式欄位名",
    )
    cut_criteria: str = Field(
        ...,
        description="【紅色可刪標準】簡明繁體中文（1～3 句），描述剪輯師果斷刪除的條件（口吃、幾秒以上停頓、無效重複、遮擋等），嚴禁出現英文程式欄位名",
    )
    review_criteria: str = Field(
        ...,
        description="【黃色待確認標準】簡明繁體中文（1～2 句），描述建議留待人工確認或特殊處理（如過渡段、重複示範調整節奏等）的情況，嚴禁出現英文程式欄位名",
    )
    pacing_notes: str = Field(
        default="",
        description="【節奏與量化粒度規則】簡明繁體中文（1～3 句），務必包含量化指標：平均單段長度（秒）、最小需切除的停頓／口吃秒數、壓縮比或成片長度目標",
    )
    few_shot_examples: str = Field(
        default="",
        description="【風格切分結構示範（Few-Shot）】3～5 行以 `- 起始 ~ 結束s → 標籤：理由` 格式呈現的通用結構範例（依原片與成片的實際切分節奏抽象化，不得含單片專屬名詞）",
    )


class StyleMergeOutput(BaseModel):
    """Structured output returned by Gemini when merging multiple sample records into one profile."""

    suggested_name: str = Field(..., description="建議的風格檔名稱（簡短繁體中文）")
    keep_criteria: str = Field(..., description="整合去重後的【綠色保留標準】（繁體中文自然語言，不含英文欄位名）")
    cut_criteria: str = Field(..., description="整合去重後的【紅色可刪標準】（繁體中文自然語言，不含英文欄位名）")
    review_criteria: str = Field(..., description="整合去重後的【黃色待確認標準】（繁體中文自然語言，不含英文欄位名）")
    pacing_notes: str = Field(default="", description="整合去重後的【節奏與量化粒度規則】（含平均段長、最小切除停頓秒數等量化準則）")
    few_shot_examples: str = Field(
        default="",
        description="整合歸納後的 4～5 行【風格切分結構示範（Few-Shot）】，具體展現此風格的切分粒度與跳剪節奏",
    )


class StyleSampleRecord(BaseModel):
    """Persisted Stage-A extraction result for a single (Raw, Final) video pair."""

    sample_id: str
    created_at: str
    raw_video_name: str
    final_video_name: str
    raw_duration_sec: float = 0.0
    final_duration_sec: float = 0.0
    model: str
    mode: AnalysisMode = "agentic"
    service_tier: ServiceTierOption = "standard"
    summary: str = ""
    keep_criteria: str = ""
    cut_criteria: str = ""
    review_criteria: str = ""
    pacing_notes: str = ""
    few_shot_examples: str = ""
    elapsed_sec: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: float = 0.0

    def to_criteria(self) -> EditingCriteria:
        return EditingCriteria(
            keep_criteria=self.keep_criteria,
            cut_criteria=self.cut_criteria,
            review_criteria=self.review_criteria,
            pacing_notes=self.pacing_notes,
            few_shot_examples=self.few_shot_examples,
        )


class StyleProfile(BaseModel):
    """Reusable structured editing criteria profile shown in Tab 3 dropdown (1-to-1 slot match)."""

    profile_id: str
    name: str
    created_at: str
    updated_at: str
    keep_criteria: str = ""
    cut_criteria: str = ""
    review_criteria: str = ""
    pacing_notes: str = ""
    few_shot_examples: str = ""
    source_sample_ids: list[str] = Field(default_factory=list)

    def to_criteria(self) -> EditingCriteria:
        return EditingCriteria(
            keep_criteria=self.keep_criteria,
            cut_criteria=self.cut_criteria,
            review_criteria=self.review_criteria,
            pacing_notes=self.pacing_notes,
            few_shot_examples=self.few_shot_examples,
        )


class StyleStore(BaseModel):
    """Local-only store persisted in gitignored workspace/style_profiles.json."""

    samples: list[StyleSampleRecord] = Field(default_factory=list)
    profiles: list[StyleProfile] = Field(default_factory=list)


def load_style_store() -> StyleStore:
    if not STYLE_PROFILES_FILE.is_file():
        return StyleStore()
    try:
        return StyleStore.model_validate_json(STYLE_PROFILES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return StyleStore()


def save_style_store(store: StyleStore) -> Path:
    ensure_workspace_dirs()
    STYLE_PROFILES_FILE.write_text(
        json.dumps(store.model_dump(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return STYLE_PROFILES_FILE


def add_style_sample(sample: StyleSampleRecord) -> StyleStore:
    store = load_style_store()
    store.samples.insert(0, sample)
    save_style_store(store)
    return store


def delete_style_sample(sample_id: str) -> StyleStore:
    store = load_style_store()
    store.samples = [s for s in store.samples if s.sample_id != sample_id]
    save_style_store(store)
    return store


def upsert_style_profile(
    name: str,
    criteria: EditingCriteria,
    source_sample_ids: Optional[list[str]] = None,
    profile_id: Optional[str] = None,
) -> StyleProfile:
    store = load_style_store()
    now = datetime.now().isoformat(timespec="seconds")
    clean_name = name.strip() or f"個人風格_{datetime.now().strftime('%m%d_%H%M')}"

    if profile_id:
        for prof in store.profiles:
            if prof.profile_id == profile_id:
                prof.name = clean_name
                prof.keep_criteria = criteria.keep_criteria.strip()
                prof.cut_criteria = criteria.cut_criteria.strip()
                prof.review_criteria = criteria.review_criteria.strip()
                prof.pacing_notes = criteria.pacing_notes.strip()
                prof.few_shot_examples = criteria.few_shot_examples.strip()
                prof.updated_at = now
                if source_sample_ids is not None:
                    prof.source_sample_ids = list(source_sample_ids)
                save_style_store(store)
                return prof

    pid = profile_id or f"style_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    profile = StyleProfile(
        profile_id=pid,
        name=clean_name,
        created_at=now,
        updated_at=now,
        keep_criteria=criteria.keep_criteria.strip(),
        cut_criteria=criteria.cut_criteria.strip(),
        review_criteria=criteria.review_criteria.strip(),
        pacing_notes=criteria.pacing_notes.strip(),
        few_shot_examples=criteria.few_shot_examples.strip(),
        source_sample_ids=list(source_sample_ids or []),
    )
    store.profiles.insert(0, profile)
    save_style_store(store)
    return profile


def delete_style_profile(profile_id: str) -> StyleStore:
    store = load_style_store()
    store.profiles = [p for p in store.profiles if p.profile_id != profile_id]
    save_style_store(store)
    return store


def _make_video_part(file_ref: types.File, mode: AnalysisMode) -> types.Part:
    file_data = types.FileData(
        file_uri=file_ref.uri,
        mime_type=file_ref.mime_type or "video/mp4",
    )
    if mode == "static_1fps":
        return types.Part(
            file_data=file_data,
            media_processing=types.MediaProcessing.STATIC,
            video_metadata=types.VideoMetadata(fps=1.0),
            media_resolution=types.PartMediaResolution(
                level=types.PartMediaResolutionLevel.MEDIA_RESOLUTION_LOW
            ),
        )
    if mode == "static_2fps_reasoning":
        return types.Part(
            file_data=file_data,
            media_processing=types.MediaProcessing.STATIC,
            video_metadata=types.VideoMetadata(fps=2.0),
            media_resolution=types.PartMediaResolution(
                level=types.PartMediaResolutionLevel.MEDIA_RESOLUTION_MEDIUM
            ),
        )
    return types.Part(
        file_data=file_data,
        media_processing=types.MediaProcessing.AGENTIC,
    )


def extract_style_from_pair(
    raw_video_path: str | Path,
    final_video_path: str | Path,
    raw_transcript_text: str = "",
    final_transcript_text: str = "",
    user_notes: str = "",
    model: str = GEMINI_MODEL_OPTIONS[0],
    mode: AnalysisMode = "agentic",
    service_tier: ServiceTierOption = "standard",
    api_key: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> StyleSampleRecord:
    """Stage A: Upload (Raw, Final) videos to Gemini and extract the editor's concrete cutting style."""
    raw_p = clean_user_path(str(raw_video_path)).resolve()
    final_p = clean_user_path(str(final_video_path)).resolve()
    if not raw_p.is_file():
        raise FileNotFoundError(f"找不到原片檔案：{raw_p}")
    if not final_p.is_file():
        raise FileNotFoundError(f"找不到成片檔案：{final_p}")

    raw_dur = probe_media(raw_p).duration_sec
    final_dur = probe_media(final_p).duration_sec
    client = _get_client(api_key=api_key)

    t0 = time.perf_counter()
    raw_ref: Optional[types.File] = None
    final_ref: Optional[types.File] = None
    try:
        def _cb1(r: float, m: str) -> None:
            if progress_callback:
                progress_callback(r * 0.25, f"[原片上傳] {m}")

        def _cb2(r: float, m: str) -> None:
            if progress_callback:
                progress_callback(0.25 + r * 0.25, f"[成片上傳] {m}")

        raw_ref = upload_video_to_gemini(client, raw_p, progress_callback=_cb1)
        final_ref = upload_video_to_gemini(client, final_p, progress_callback=_cb2)

        if progress_callback:
            progress_callback(0.58, f"呼叫 {model} 比對原片 vs. 成片剪輯習慣...")

        prompt_lines = [
            "你是一位資深的教學影片剪輯分析師。請仔細對照下方兩支影片：",
            f"- 【影片 1：未剪輯原片】（時長約 {raw_dur:.1f} 秒）",
            f"- 【影片 2：剪輯師完成的成片】（時長約 {final_dur:.1f} 秒，壓縮保留比約 {(final_dur / max(raw_dur, 1.0)) * 100:.0f}%）",
            "",
            "你的任務是「精準反推這位剪輯師的個人剪輯標準與切分粒度」，並填寫為 5 個可套用於剪輯助手的結構化欄位：",
            "1. `keep_criteria`（綠色保留標準）：比較原片中哪些片段被完整保留在成片裡（畫面構圖、關鍵特寫、核心示範、講解重點）。",
            "2. `cut_criteria`（紅色可刪標準）：比較原片中哪些片段被果斷刪除（口吃、重複講解、幾秒以上的停頓、準備空檔、鏡頭遮擋等）。",
            "3. `review_criteria`（黃色待確認標準）：觀察哪些過渡或存疑區間（例如重複動作需人工調整節奏、角度欠佳等）適合留給剪輯師複查。",
            "4. `pacing_notes`（節奏與量化粒度規則）：務必寫出具體量化指標——例如平均單段長度（如 4～10 秒或 20～40 秒）、最小需切除的口吃／停頓門檻（如 ≥1.5 秒）、禁止將內部含口吃的長段籠統合併，以及成片時長目標。",
            "5. `few_shot_examples`（風格切分示範，3～5 行）：依原片 vs. 成片的實際切分密度，寫出 4～5 行通用結構範例（格式：`- 0.0 ~ 2.0s → cut_stutter_repeat：...`），讓下游輕量模型能直接模仿相同切點粒度；範例須抽象化，不可寫死本片獨有的專題名稱。",
            "規範：全部使用簡明具體的台灣繁體中文；前 4 個欄位嚴禁出現任何英文程式欄位名，僅 `few_shot_examples` 可使用標準標籤代碼（keep_key_technique / cut_stutter_repeat / review_uncertain）。",
        ]
        if user_notes.strip():
            prompt_lines.append(f"\n【剪輯師補充說明】\n{user_notes.strip()}")
        if raw_transcript_text.strip():
            prompt_lines.append(f"\n【影片 1 原片時間軸逐字稿】\n{raw_transcript_text.strip()}")
        if final_transcript_text.strip():
            prompt_lines.append(f"\n【影片 2 成片時間軸逐字稿】\n{final_transcript_text.strip()}")

        prompt_text = "\n".join(prompt_lines)
        raw_part = _make_video_part(raw_ref, mode)
        final_part = _make_video_part(final_ref, mode)

        config_kwargs: dict[str, object] = {
            "response_mime_type": "application/json",
            "response_schema": StyleExtractionOutput,
            "temperature": 0.25,
        }
        if mode == "static_2fps_reasoning":
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=2048)
        if service_tier == "flex":
            config_kwargs["service_tier"] = types.ServiceTier.FLEX

        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    "【影片 1：未剪輯原片】",
                    raw_part,
                    "【影片 2：剪輯完成成片】",
                    final_part,
                    prompt_text,
                ],
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as first_exc:
            err_l = str(first_exc).lower()
            if any(k in err_l for k in ("media_processing", "agentic", "thinking", "media_resolution")):
                fb_cfg: dict[str, object] = {
                    "response_mime_type": "application/json",
                    "response_schema": StyleExtractionOutput,
                    "temperature": 0.25,
                }
                if service_tier == "flex":
                    fb_cfg["service_tier"] = types.ServiceTier.FLEX
                response = client.models.generate_content(
                    model=model,
                    contents=[
                        "【影片 1：未剪輯原片】",
                        types.Part(
                            file_data=types.FileData(file_uri=raw_ref.uri, mime_type=raw_ref.mime_type or "video/mp4"),
                            video_metadata=types.VideoMetadata(fps=1.0),
                        ),
                        "【影片 2：剪輯完成成片】",
                        types.Part(
                            file_data=types.FileData(file_uri=final_ref.uri, mime_type=final_ref.mime_type or "video/mp4"),
                            video_metadata=types.VideoMetadata(fps=1.0),
                        ),
                        prompt_text,
                    ],
                    config=types.GenerateContentConfig(**fb_cfg),
                )
            else:
                raise

        if progress_callback:
            progress_callback(0.9, "解析風格萃取結果...")

        parsed_obj = getattr(response, "parsed", None)
        if isinstance(parsed_obj, StyleExtractionOutput):
            out = parsed_obj
        else:
            raw_text = (getattr(response, "text", None) or "").strip()
            if not raw_text:
                raise GeminiAnalyzerError("Gemini 未回傳任何風格萃取內容。")
            out = StyleExtractionOutput.model_validate_json(raw_text)

        elapsed = round(time.perf_counter() - t0, 2)
        usage = _extract_token_usage(response)
        out_tok = usage.get("candidates_token_count", 0) + usage.get("thoughts_token_count", 0)
        prompt_tok = usage.get("prompt_token_count", 0)
        total_tok = usage.get("total_token_count", 0)
        in_tok = max(prompt_tok, total_tok - out_tok) if total_tok > 0 else prompt_tok
        cost_usd = estimate_cost_from_tokens(model, in_tok, out_tok, service_tier)

        record = StyleSampleRecord(
            sample_id=f"sample_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}",
            created_at=datetime.now().isoformat(timespec="seconds"),
            raw_video_name=raw_p.name,
            final_video_name=final_p.name,
            raw_duration_sec=round(raw_dur, 1),
            final_duration_sec=round(final_dur, 1),
            model=model,
            mode=mode,
            service_tier=service_tier,
            summary=out.summary.strip(),
            keep_criteria=out.keep_criteria.strip(),
            cut_criteria=out.cut_criteria.strip(),
            review_criteria=out.review_criteria.strip(),
            pacing_notes=out.pacing_notes.strip(),
            few_shot_examples=out.few_shot_examples.strip(),
            elapsed_sec=elapsed,
            token_usage=usage,
            estimated_cost_usd=cost_usd,
        )
        add_style_sample(record)
        if progress_callback:
            progress_callback(1.0, "風格萃取完成並已儲存樣本！")
        return record
    except GeminiAnalyzerError:
        raise
    except Exception as exc:
        raise GeminiAnalyzerError(f"風格萃取失敗：{exc}") from exc
    finally:
        for ref in (raw_ref, final_ref):
            if ref is not None:
                try:
                    client.files.delete(name=ref.name)
                except Exception:
                    pass


def merge_style_samples(
    samples: list[StyleSampleRecord],
    model: str = GEMINI_MODEL_OPTIONS[0],
    profile_name: str = "",
    api_key: Optional[str] = None,
) -> StyleProfile:
    """Stage B: Synthesize multiple Stage-A sample records into one unified StyleProfile."""
    if not samples:
        raise GeminiAnalyzerError("請至少選擇一組已萃取的風格樣本。")
    if len(samples) == 1:
        s = samples[0]
        return upsert_style_profile(
            name=profile_name or f"個人剪輯風格（{Path(s.final_video_name).stem}）",
            criteria=s.to_criteria(),
            source_sample_ids=[s.sample_id],
        )

    client = _get_client(api_key=api_key)
    blocks: list[str] = []
    for idx, s in enumerate(samples, start=1):
        blocks.append(
            f"### 樣本 {idx}（{s.raw_video_name} → {s.final_video_name}）\n"
            f"- 總結：{s.summary}\n"
            f"- 綠色保留標準：{s.keep_criteria}\n"
            f"- 紅色可刪標準：{s.cut_criteria}\n"
            f"- 黃色待確認標準：{s.review_criteria}\n"
            f"- 節奏與量化規則：{s.pacing_notes}"
            + (f"\n- 切分結構示範：\n{s.few_shot_examples}" if s.few_shot_examples.strip() else "")
        )

    merge_prompt = (
        "你是一位資深的剪輯風格指導。下方是從同一位剪輯師的多組「原片 vs. 成片」所萃取出的風格樣本。\n"
        "請將多組樣本的共通規則合併去重、保留精準且可執行的量化判斷標準，分別產出 5 個結構化欄位：\n"
        "- `keep_criteria`（綠色保留標準）\n"
        "- `cut_criteria`（紅色可刪標準）\n"
        "- `review_criteria`（黃色待確認標準）\n"
        "- `pacing_notes`（節奏與量化粒度規則：保留平均段長、最小切除停頓秒數等具體數字）\n"
        "- `few_shot_examples`（4～5 行通用風格切分示範，格式 `- 起始 ~ 結束s → 標籤：理由`，具體展現此風格的切分細度）\n"
        "規範：使用台灣繁體中文，前 4 欄精簡扼要（1～3 句）且嚴禁出現英文程式欄位名，僅 `few_shot_examples` 使用標準標籤代碼，且適用於未來同系列新影片。\n\n"
        + "\n\n".join(blocks)
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=merge_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=StyleMergeOutput,
                temperature=0.2,
            ),
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, StyleMergeOutput):
            out = parsed
        else:
            raw_text = (getattr(response, "text", None) or "").strip()
            out = StyleMergeOutput.model_validate_json(raw_text)
        final_name = profile_name.strip() or out.suggested_name.strip() or "個人整合剪輯風格"
        return upsert_style_profile(
            name=final_name,
            criteria=EditingCriteria(
                keep_criteria=out.keep_criteria.strip(),
                cut_criteria=out.cut_criteria.strip(),
                review_criteria=out.review_criteria.strip(),
                pacing_notes=out.pacing_notes.strip(),
                few_shot_examples=out.few_shot_examples.strip(),
            ),
            source_sample_ids=[s.sample_id for s in samples],
        )
    except Exception as exc:
        raise GeminiAnalyzerError(f"整合風格樣本失敗：{exc}") from exc
