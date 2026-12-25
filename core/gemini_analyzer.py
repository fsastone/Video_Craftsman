"""Module 3 (Part A): Gemini File API video analysis with Structured Output (EditSegment).

Supports:
- Static 1 FPS mode & Agentic (higher FPS + reasoning) mode
- Optional compact timestamp transcript from Module 2
- A/B multi-configuration batch analysis reusing a single uploaded Gemini file
- Standalone CLI:
    python -m core.gemini_analyzer analyze <proxy.mp4> --original <orig.mp4> --mode static_1fps --export-xml
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from core.config import (
    OUTPUTS_DIR,
    clean_user_path,
    ensure_workspace_dirs,
    get_gemini_api_key,
    load_env,
)
from core.ffmpeg_tools import probe_media
from core.xml_exporter import EditSegment, export_premiere_xml

AnalysisMode = Literal["static_1fps", "agentic"]
ProgressCallback = Callable[[float, str], None]

GEMINI_MODEL_OPTIONS: list[str] = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
]

DEFAULT_PROMPT_TEMPLATES: dict[str, str] = {
    "徒手整復精華（1 分鐘內、手部特寫為主）": (
        "請針對這支徒手整復教學影片進行剪輯標記：\n"
        "1. 優先挑選最精華的「手部特寫與關鍵施力手法」標記為 keep_key_technique（目標精華總長控制在 60 秒內）。\n"
        "2. 將講者明顯口吃、重複語句、換手空檔、過長停頓或鏡頭遮擋處標記為 cut_stutter_repeat。\n"
        "3. 若畫面重要但口語模糊，或口語正確但手部角度偏暗不確定是否保留，標記為 review_uncertain。"
    ),
    "完整教學去蕪存菁（保留全步驟、僅刪口吃）": (
        "請保留所有完整的教學步驟與重要示範（keep_key_technique），\n"
        "僅將明顯口吃重複、無聲空拍、調整機位或無關閒聊區間標記為 cut_stutter_repeat，\n"
        "有疑慮的過渡片段標記為 review_uncertain。"
    ),
    "動作細節審查（細粒度標記）": (
        "請以細粒度時間軸檢視影片：清楚呈現解剖位置與施力方向的手部示範標記為 keep_key_technique；\n"
        "口語結巴、重複詞彙、失焦或停頓超過 2 秒處標記為 cut_stutter_repeat；\n"
        "需要剪輯師再次確認畫面或字幕對齊的區間標記為 review_uncertain。"
    ),
}


class GeminiAnalyzerError(RuntimeError):
    """Raised when Gemini API upload, polling, or structured analysis fails."""


class AnalysisOutput(BaseModel):
    """Structured JSON schema enforced on Gemini response."""

    summary: str = Field(..., description="整支影片內容與剪輯策略的簡短中文總結（2~3 句）")
    segments: list[EditSegment] = Field(
        default_factory=list,
        description="按時間先後排序的剪輯標記區間清單",
    )


class AnalysisRun(BaseModel):
    """Persisted metadata and output of one Gemini analysis run (supports A/B comparison)."""

    run_id: str
    created_at: str
    model: str
    mode: AnalysisMode
    original_video_path: str
    proxy_video_path: str
    video_duration_sec: float = 0.0
    prompt_instruction: str = ""
    used_transcript: bool = False
    summary: str = ""
    segments: list[EditSegment] = Field(default_factory=list)
    elapsed_sec: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)


def _get_client(api_key: Optional[str] = None) -> genai.Client:
    load_env(override=False)
    key = (api_key or get_gemini_api_key()).strip()
    if not key or key.lower() in {"your_gemini_api_key_here", "changeme"}:
        raise GeminiAnalyzerError(
            "尚未設定有效的 GEMINI_API_KEY。請複製 `.env.example` 為 `.env` 並填入你的 Gemini API Key。"
        )
    return genai.Client(api_key=key)


def upload_video_to_gemini(
    client: genai.Client,
    proxy_video_path: Path,
    poll_interval_sec: float = 2.0,
    timeout_sec: float = 300.0,
    progress_callback: Optional[ProgressCallback] = None,
) -> types.File:
    """Upload a proxy video via Gemini File API and wait until its state is ACTIVE."""
    if progress_callback:
        progress_callback(0.05, f"上傳代理影片至 Gemini File API：{proxy_video_path.name}...")

    try:
        uploaded = client.files.upload(file=str(proxy_video_path))
    except Exception as exc:
        raise GeminiAnalyzerError(f"Gemini File API 上傳失敗：{exc}") from exc

    start_t = time.monotonic()
    file_name = uploaded.name
    while True:
        state_obj = getattr(uploaded, "state", None)
        state_name = getattr(state_obj, "name", str(state_obj or "")).upper()
        if state_name == "ACTIVE":
            if progress_callback:
                progress_callback(0.35, "Gemini 遠端影片處理完成（ACTIVE），準備執行分析...")
            return uploaded
        if state_name == "FAILED":
            raise GeminiAnalyzerError(f"Gemini 影片轉碼處理失敗（file={file_name}）。")
        if time.monotonic() - start_t > timeout_sec:
            raise GeminiAnalyzerError(f"等待 Gemini 影片處理逾時（>{timeout_sec:.0f} 秒）。")

        if progress_callback:
            waited = time.monotonic() - start_t
            progress_callback(
                min(0.33, 0.1 + waited / 120.0),
                f"等待 Gemini 遠端解析影片中（狀態：{state_name}，已等待 {waited:.0f}s）...",
            )
        time.sleep(poll_interval_sec)
        uploaded = client.files.get(name=file_name)


def _build_analysis_prompt(
    instruction: str,
    duration_sec: float,
    transcript_text: str,
    mode: AnalysisMode,
) -> str:
    mode_note = (
        "分析模式：Agentic 精細視聽交叉審查。請特別留意手部動作起迄、鏡頭特寫清晰度，並與逐字稿時間軸交叉驗證口吃與停頓。"
        if mode == "agentic"
        else "分析模式：Static 1 FPS 快速結構掃描。請穩定標記主要手法段落、明顯口吃與停頓區間。"
    )

    parts = [
        "你是一位資深的台灣教學影片剪輯指導（專精徒手整復與實作課程）。",
        f"影片總長度約為 {duration_sec:.1f} 秒（所有 start_sec 與 end_sec 必須落在 0.0 到 {duration_sec:.1f} 之間，且 start_sec < end_sec）。",
        mode_note,
        "標籤定義（label 僅限以下三種）：",
        '- "keep_key_technique"：核心手法重點、關鍵手部特寫或重要操作步驟（Premiere 綠色標記）',
        '- "cut_stutter_repeat"：口吃、重複詞句、無意義停頓、鏡頭遮擋或可刪除區間（Premiere 紅色標記）',
        '- "review_uncertain"：畫面或口語存疑、建議剪輯師人工複查的區間（Premiere 黃色標記）',
        "所有 reason 與 summary 請使用簡明清楚的台灣繁體中文。",
        f"\n【剪輯任務要求】\n{instruction.strip()}",
    ]

    if transcript_text.strip():
        parts.append(
            "\n【輔助時間軸逐字稿（來自地端 Whisper，請結合畫面一起判斷）】\n"
            + transcript_text.strip()
        )

    return "\n".join(parts)


def _normalize_segments(
    segments: list[EditSegment],
    duration_sec: float,
) -> list[EditSegment]:
    cleaned: list[EditSegment] = []
    max_t = duration_sec if duration_sec > 0 else 1e9
    for seg in segments:
        start = round(max(0.0, min(float(seg.start_sec), max_t)), 2)
        end = round(max(0.0, min(float(seg.end_sec), max_t)), 2)
        if end <= start:
            end = round(min(max_t, start + 0.5), 2)
        if end > start:
            cleaned.append(
                EditSegment(
                    start_sec=start,
                    end_sec=end,
                    label=seg.label,
                    reason=seg.reason.strip() or seg.label,
                )
            )
    return sorted(cleaned, key=lambda s: (s.start_sec, s.end_sec))


def _extract_token_usage(response: object) -> dict[str, int]:
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return {}
    result: dict[str, int] = {}
    for field_name in (
        "prompt_token_count",
        "candidates_token_count",
        "thoughts_token_count",
        "total_token_count",
    ):
        val = getattr(usage, field_name, None)
        if isinstance(val, int):
            result[field_name] = val
    return result


def analyze_video(
    proxy_video_path: str | Path,
    original_video_path: str | Path,
    model: str = GEMINI_MODEL_OPTIONS[0],
    mode: AnalysisMode = "static_1fps",
    prompt_instruction: str = "",
    transcript_text: str = "",
    api_key: Optional[str] = None,
    uploaded_file: Optional[types.File] = None,
    delete_remote_file: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
) -> AnalysisRun:
    """Analyze a proxy video with Gemini API and return a structured AnalysisRun."""
    ensure_workspace_dirs()
    proxy_p = clean_user_path(str(proxy_video_path)).resolve()
    orig_p = clean_user_path(str(original_video_path)).resolve()
    if not proxy_p.is_file():
        raise FileNotFoundError(f"找不到代理影片檔：{proxy_p}")

    proxy_info = probe_media(proxy_p)
    duration_sec = proxy_info.duration_sec

    instruction = (
        prompt_instruction.strip()
        or next(iter(DEFAULT_PROMPT_TEMPLATES.values()))
    )

    client = _get_client(api_key=api_key)
    owns_upload = uploaded_file is None
    t0 = time.perf_counter()

    try:
        file_ref = (
            uploaded_file
            if uploaded_file is not None
            else upload_video_to_gemini(
                client,
                proxy_p,
                progress_callback=progress_callback,
            )
        )

        if progress_callback:
            progress_callback(0.45, f"呼叫 {model}（{mode}）分析影片中...")

        fps_val = 2.0 if mode == "agentic" else 1.0
        media_res = (
            types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
            if mode == "agentic"
            else types.MediaResolution.MEDIA_RESOLUTION_LOW
        )

        video_part = types.Part(
            file_data=types.FileData(
                file_uri=file_ref.uri,
                mime_type=file_ref.mime_type or "video/mp4",
            ),
            video_metadata=types.VideoMetadata(fps=fps_val),
        )
        prompt_text = _build_analysis_prompt(
            instruction=instruction,
            duration_sec=duration_sec,
            transcript_text=transcript_text,
            mode=mode,
        )

        config_kwargs: dict[str, object] = {
            "response_mime_type": "application/json",
            "response_schema": AnalysisOutput,
            "media_resolution": media_res,
            "temperature": 0.2,
        }
        if mode == "agentic" and "lite" not in model.lower():
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=2048)

        try:
            response = client.models.generate_content(
                model=model,
                contents=[video_part, prompt_text],
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as first_exc:
            # Graceful fallback if selected model rejects thinking_config or media_resolution
            if "thinking" in str(first_exc).lower() or "media_resolution" in str(first_exc).lower():
                fallback_kwargs = {
                    "response_mime_type": "application/json",
                    "response_schema": AnalysisOutput,
                    "temperature": 0.2,
                }
                response = client.models.generate_content(
                    model=model,
                    contents=[video_part, prompt_text],
                    config=types.GenerateContentConfig(**fallback_kwargs),
                )
            else:
                raise

        if progress_callback:
            progress_callback(0.85, "解析結構化 JSON 剪輯決策...")

        parsed_obj = getattr(response, "parsed", None)
        if isinstance(parsed_obj, AnalysisOutput):
            output = parsed_obj
        else:
            raw_text = (getattr(response, "text", None) or "").strip()
            if not raw_text:
                raise GeminiAnalyzerError("Gemini 未回傳任何內容。")
            output = AnalysisOutput.model_validate_json(raw_text)

        segments = _normalize_segments(output.segments, duration_sec)
        elapsed = round(time.perf_counter() - t0, 2)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{model.replace('.', '_')}_{mode}"

        run = AnalysisRun(
            run_id=run_id,
            created_at=datetime.now().isoformat(timespec="seconds"),
            model=model,
            mode=mode,
            original_video_path=str(orig_p),
            proxy_video_path=str(proxy_p),
            video_duration_sec=round(duration_sec, 3),
            prompt_instruction=instruction,
            used_transcript=bool(transcript_text.strip()),
            summary=output.summary.strip(),
            segments=segments,
            elapsed_sec=elapsed,
            token_usage=_extract_token_usage(response),
        )

        if progress_callback:
            progress_callback(1.0, f"分析完成！共產出 {len(segments)} 個剪輯標記區間。")
        return run
    except GeminiAnalyzerError:
        raise
    except Exception as exc:
        raise GeminiAnalyzerError(f"Gemini 分析過程發生錯誤：{exc}") from exc
    finally:
        if owns_upload and delete_remote_file and "file_ref" in locals():
            try:
                client.files.delete(name=file_ref.name)
            except Exception:
                pass


def run_ab_analysis(
    proxy_video_path: str | Path,
    original_video_path: str | Path,
    configs: list[tuple[str, AnalysisMode]],
    prompt_instruction: str = "",
    transcript_text: str = "",
    api_key: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> list[AnalysisRun]:
    """Run multiple (model, mode) configurations reusing a single File API upload."""
    if not configs:
        return []
    proxy_p = clean_user_path(str(proxy_video_path)).resolve()
    client = _get_client(api_key=api_key)

    def _upload_cb(ratio: float, msg: str) -> None:
        if progress_callback:
            progress_callback(ratio * 0.25, f"[上傳] {msg}")

    uploaded = upload_video_to_gemini(client, proxy_p, progress_callback=_upload_cb)
    runs: list[AnalysisRun] = []
    try:
        total = len(configs)
        for idx, (model_name, mode_name) in enumerate(configs):
            base = 0.25 + (idx / total) * 0.75
            span = 0.75 / total

            def _run_cb(ratio: float, msg: str) -> None:
                if progress_callback:
                    progress_callback(
                        min(0.99, base + ratio * span),
                        f"[組別 {idx + 1}/{total}：{model_name} / {mode_name}] {msg}",
                    )

            run = analyze_video(
                proxy_video_path=proxy_p,
                original_video_path=original_video_path,
                model=model_name,
                mode=mode_name,
                prompt_instruction=prompt_instruction,
                transcript_text=transcript_text,
                api_key=api_key,
                uploaded_file=uploaded,
                delete_remote_file=False,
                progress_callback=_run_cb,
            )
            save_analysis_run(run)
            runs.append(run)
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass

    if progress_callback:
        progress_callback(1.0, f"A/B 對照分析全部完成（共 {len(runs)} 組）！")
    return runs


def save_analysis_run(run: AnalysisRun, output_dir: Optional[Path] = None) -> Path:
    """Persist an AnalysisRun JSON into workspace/outputs/."""
    ensure_workspace_dirs()
    out_dir = (output_dir or OUTPUTS_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(run.original_video_path).stem
    path = out_dir / f"{stem}_analysis_{run.run_id}.json"
    path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return path


def list_analysis_run_files(output_dir: Optional[Path] = None) -> list[Path]:
    """List saved *_analysis_*.json files sorted newest first."""
    out_dir = (output_dir or OUTPUTS_DIR).resolve()
    if not out_dir.exists():
        return []
    return sorted(
        out_dir.glob("*_analysis_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def load_analysis_run(json_path: str | Path) -> AnalysisRun:
    path = clean_user_path(str(json_path)).resolve()
    return AnalysisRun.model_validate_json(path.read_text(encoding="utf-8"))


def _cli_progress(ratio: float, message: str) -> None:
    bar_len = 24
    filled = int(round(max(0.0, min(ratio, 1.0)) * bar_len))
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(f"\r[{bar}] {message:<60}")
    sys.stdout.flush()
    if ratio >= 1.0:
        sys.stdout.write("\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m core.gemini_analyzer",
        description="Video_Craftsman Module 3: Gemini API 影音辨識剪輯輔助 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="上傳代理影片至 Gemini 並輸出結構化剪輯分析 JSON")
    p_an.add_argument("proxy_video", help="代理影片路徑（480p/720p MP4）")
    p_an.add_argument("--original", required=True, help="本機原始高畫質影片絕對路徑（寫入 XML 用）")
    p_an.add_argument("--transcript", default="", help="選填：模組 2 精簡時間戳逐字稿 .txt 路徑")
    p_an.add_argument("--model", default=GEMINI_MODEL_OPTIONS[0], help="Gemini 模型名稱")
    p_an.add_argument("--mode", choices=["static_1fps", "agentic"], default="static_1fps")
    p_an.add_argument("--prompt", default="", help="自訂剪輯 Prompt 指示")
    p_an.add_argument("--export-xml", action="store_true", help="分析完成後直接匯出 Premiere Pro XML")
    p_an.add_argument("--auto-cut", action="store_true", help="匯出 XML 時同時生成 AI_Auto_Cut_Preview")

    args = parser.parse_args(argv)

    try:
        if args.command == "analyze":
            transcript_text = ""
            if args.transcript:
                tpath = clean_user_path(args.transcript).resolve()
                transcript_text = tpath.read_text(encoding="utf-8")

            run = analyze_video(
                proxy_video_path=args.proxy_video,
                original_video_path=args.original,
                model=args.model,
                mode=args.mode,
                prompt_instruction=args.prompt,
                transcript_text=transcript_text,
                progress_callback=_cli_progress,
            )
            json_out = save_analysis_run(run)
            print(f"\n分析 JSON 已儲存：{json_out}")
            print(f"總結：{run.summary}")
            print(f"標記區間數：{len(run.segments)}（耗時 {run.elapsed_sec}s）")

            if args.export_xml:
                xml_out = export_premiere_xml(
                    original_video_path=run.original_video_path,
                    segments=run.segments,
                    include_auto_cut_sequence=args.auto_cut,
                )
                print(f"Premiere Pro XML 已匯出：{xml_out}")
        return 0
    except Exception as exc:
        print(f"\n[錯誤] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
