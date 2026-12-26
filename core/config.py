"""Configuration, path management, environment checks, and domain defaults."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

WORKSPACE_DIR = PROJECT_ROOT / "workspace"
SAMPLES_DIR = WORKSPACE_DIR / "samples"
PROXIES_DIR = WORKSPACE_DIR / "proxies"
AUDIO_DIR = WORKSPACE_DIR / "audio"
OUTPUTS_DIR = WORKSPACE_DIR / "outputs"
GLOSSARY_FILE = WORKSPACE_DIR / "glossary.json"

VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".m4v",
    ".mts",
    ".m2ts",
    ".webm",
)

# 專案內僅保留通用空範本；個人領域專有名詞請存於本機 workspace/glossary.json（已列入 .gitignore，不上傳 Git）
DEFAULT_GLOSSARY_TERMS: list[str] = []


def load_local_glossary() -> list[str]:
    """Load private domain glossary terms from gitignored workspace/glossary.json."""
    if not GLOSSARY_FILE.is_file():
        return list(DEFAULT_GLOSSARY_TERMS)
    try:
        import json

        data = json.loads(GLOSSARY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("terms"), list):
            return [str(t).strip() for t in data["terms"] if str(t).strip()]
        if isinstance(data, list):
            return [str(t).strip() for t in data if str(t).strip()]
    except Exception:
        pass
    return list(DEFAULT_GLOSSARY_TERMS)


def save_local_glossary(terms: list[str]) -> Path:
    """Persist private domain glossary terms into gitignored workspace/glossary.json."""
    import json

    ensure_workspace_dirs()
    cleaned = list(dict.fromkeys(t.strip() for t in terms if t.strip()))
    payload = {"terms": cleaned}
    GLOSSARY_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return GLOSSARY_FILE

DEFAULT_PROXY_RESOLUTION = "480p"
DEFAULT_PROXY_BITRATE_MBPS = 1.0
DEFAULT_WHISPER_SAMPLE_RATE = 16000
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODELS: list[str] = ["qwen2.5:7b", "gemma4:e4b"]


def load_env(override: bool = True) -> bool:
    """Load environment variables from project .env file if it exists."""
    if ENV_FILE.exists():
        load_dotenv(dotenv_path=ENV_FILE, override=override)
        return True
    return False


def ensure_workspace_dirs() -> dict[str, Path]:
    """Ensure all runtime workspace directories exist and return their paths."""
    dirs = {
        "workspace": WORKSPACE_DIR,
        "samples": SAMPLES_DIR,
        "proxies": PROXIES_DIR,
        "audio": AUDIO_DIR,
        "outputs": OUTPUTS_DIR,
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def clean_user_path(raw_path: str) -> Path:
    """Clean a user-pasted Windows/POSIX path (strips surrounding quotes and whitespace)."""
    cleaned = raw_path.strip().strip('"').strip("'").strip()
    return Path(cleaned).expanduser()


def list_video_files(directory: str | Path) -> list[Path]:
    """Return sorted list of supported video files inside a directory."""
    folder = Path(directory)
    if not folder.exists() or not folder.is_dir():
        return []
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def resolve_binary(name: str, env_var: str) -> Optional[Path]:
    """Locate ffmpeg/ffprobe via env override -> PATH -> C:\\ffmpeg\\bin."""
    override_val = os.getenv(env_var, "").strip()
    if override_val:
        candidate = clean_user_path(override_val)
        if candidate.is_file():
            return candidate
        if candidate.is_dir():
            exe = candidate / (f"{name}.exe" if os.name == "nt" else name)
            if exe.is_file():
                return exe

    which_hit = shutil.which(name)
    if which_hit:
        return Path(which_hit)

    if os.name == "nt":
        fallback = Path(r"C:\ffmpeg\bin") / f"{name}.exe"
        if fallback.is_file():
            return fallback

    return None


def get_ffmpeg_path() -> Optional[Path]:
    return resolve_binary("ffmpeg", "FFMPEG_PATH")


def get_ffprobe_path() -> Optional[Path]:
    return resolve_binary("ffprobe", "FFPROBE_PATH")


def get_gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")


def check_gemini_status() -> dict[str, object]:
    """Check whether GEMINI_API_KEY is configured in environment / .env."""
    key = get_gemini_api_key()
    is_placeholder = key.lower() in {"", "your_gemini_api_key_here", "changeme"}
    ready = bool(key) and not is_placeholder
    if ready:
        masked = f"{key[:4]}...{key[-4:]}" if len(key) >= 10 else "***"
        message = f"已載入 ({masked})"
    elif not ENV_FILE.exists():
        message = "尚未建立 .env（Phase 3 使用 Gemini 時設定即可）"
    else:
        message = "未設定有效 GEMINI_API_KEY"
    return {
        "ready": ready,
        "env_file_exists": ENV_FILE.exists(),
        "message": message,
    }


def check_ffmpeg_status() -> dict[str, object]:
    """Check FFmpeg / FFprobe availability, version, and hardware/codec support."""
    ffmpeg_path = get_ffmpeg_path()
    ffprobe_path = get_ffprobe_path()
    version = ""
    nvenc_available = False
    hevc_nvenc_available = False
    av1_nvenc_available = False
    svtav1_available = False
    vp9_available = False

    if ffmpeg_path:
        try:
            ver_res = subprocess.run(
                [str(ffmpeg_path), "-version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
            if ver_res.returncode == 0 and ver_res.stdout:
                first_line = ver_res.stdout.splitlines()[0].strip()
                parts = first_line.split()
                raw_ver = parts[2] if len(parts) >= 3 else first_line
                # Keep concise semver only (e.g. "8.1.1-full_build-www.gyan.dev" -> "8.1.1")
                version = raw_ver.split("-")[0]

            enc_res = subprocess.run(
                [str(ffmpeg_path), "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
            if enc_res.returncode == 0:
                nvenc_available = "h264_nvenc" in enc_res.stdout
                hevc_nvenc_available = "hevc_nvenc" in enc_res.stdout
                av1_nvenc_available = "av1_nvenc" in enc_res.stdout
                svtav1_available = "libsvtav1" in enc_res.stdout
                vp9_available = "libvpx-vp9" in enc_res.stdout
        except Exception:
            version = "偵測失敗"

    ready = bool(ffmpeg_path and ffprobe_path)
    return {
        "ready": ready,
        "ffmpeg_path": str(ffmpeg_path) if ffmpeg_path else None,
        "ffprobe_path": str(ffprobe_path) if ffprobe_path else None,
        "version": version,
        "nvenc_available": nvenc_available,
        "hevc_nvenc_available": hevc_nvenc_available,
        "av1_nvenc_available": av1_nvenc_available,
        "svtav1_available": svtav1_available,
        "vp9_available": vp9_available,
    }


def check_ollama_status(
    base_url: Optional[str] = None,
    timeout: float = 1.5,
) -> dict[str, object]:
    """Check whether local Ollama HTTP API is reachable and list installed models."""
    url = (base_url or get_ollama_base_url()).rstrip("/")
    try:
        resp = requests.get(f"{url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        models = [
            m.get("name", "")
            for m in payload.get("models", [])
            if isinstance(m, dict) and m.get("name")
        ]
        return {
            "ready": True,
            "base_url": url,
            "models": models,
            "message": f"已連線（{len(models)} 個模型）",
        }
    except Exception:
        return {
            "ready": False,
            "base_url": url,
            "models": [],
            "message": "未連線（Phase 2 校對功能選用）",
        }


# Load .env and ensure workspace directories on module import
load_env(override=False)
ensure_workspace_dirs()
