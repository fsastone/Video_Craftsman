"""Configuration, path management, environment checks, and domain defaults."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import NamedTuple, Optional

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

WORKSPACE_DIR = PROJECT_ROOT / "workspace"
SAMPLES_DIR = WORKSPACE_DIR / "samples"
PROXIES_DIR = WORKSPACE_DIR / "proxies"
AUDIO_DIR = WORKSPACE_DIR / "audio"
OUTPUTS_DIR = WORKSPACE_DIR / "outputs"
BATCHES_DIR = WORKSPACE_DIR / "batches"
GLOSSARY_FILE = WORKSPACE_DIR / "glossary.json"
STYLE_PROFILES_FILE = WORKSPACE_DIR / "style_profiles.json"
MEDIA_MANIFEST_FILE = WORKSPACE_DIR / "media_manifest.json"
BATCH_FOLDERS_REGISTRY_FILE = BATCHES_DIR / "_folder_registry.json"
DEFAULT_GLOSSARY_CATEGORY = "預設辭庫"

_BATCH_REG_LOCK = threading.Lock()


class BatchOutputDirs(NamedTuple):
    batch_key: Optional[str]
    root: Path
    proxies: Path
    audio: Path
    transcripts: Path
    xml: Path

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


def load_glossary_store() -> dict[str, object]:
    """Load categorized glossary from gitignored workspace/glossary.json (auto-migrates legacy format)."""
    if not GLOSSARY_FILE.is_file():
        return {"active_category": DEFAULT_GLOSSARY_CATEGORY, "categories": {DEFAULT_GLOSSARY_CATEGORY: []}}
    try:
        import json

        data = json.loads(GLOSSARY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("categories"), dict):
            cleaned_cats: dict[str, list[str]] = {}
            for cat, raw_terms in data["categories"].items():
                cat_name = str(cat).strip()
                if not cat_name:
                    continue
                if isinstance(raw_terms, list):
                    cleaned_cats[cat_name] = list(
                        dict.fromkeys(str(t).strip() for t in raw_terms if str(t).strip())
                    )
            if not cleaned_cats:
                cleaned_cats = {DEFAULT_GLOSSARY_CATEGORY: []}
            active = str(data.get("active_category", "")).strip()
            if active not in cleaned_cats:
                active = next(iter(cleaned_cats))
            return {"active_category": active, "categories": cleaned_cats}

        # Legacy flat format: {"terms": [...]} or [...]
        legacy_terms: list[str] = []
        if isinstance(data, dict) and isinstance(data.get("terms"), list):
            legacy_terms = list(dict.fromkeys(str(t).strip() for t in data["terms"] if str(t).strip()))
        elif isinstance(data, list):
            legacy_terms = list(dict.fromkeys(str(t).strip() for t in data if str(t).strip()))
        return {
            "active_category": DEFAULT_GLOSSARY_CATEGORY,
            "categories": {DEFAULT_GLOSSARY_CATEGORY: legacy_terms},
        }
    except Exception:
        return {"active_category": DEFAULT_GLOSSARY_CATEGORY, "categories": {DEFAULT_GLOSSARY_CATEGORY: []}}


def save_glossary_store(active_category: str, categories: dict[str, list[str]]) -> Path:
    """Persist categorized glossary store into gitignored workspace/glossary.json."""
    import json

    ensure_workspace_dirs()
    cleaned_cats: dict[str, list[str]] = {}
    for cat, raw_terms in categories.items():
        cat_name = str(cat).strip()
        if not cat_name:
            continue
        cleaned_cats[cat_name] = list(dict.fromkeys(str(t).strip() for t in raw_terms if str(t).strip()))
    if not cleaned_cats:
        cleaned_cats = {DEFAULT_GLOSSARY_CATEGORY: []}
    active = active_category.strip() if active_category.strip() in cleaned_cats else next(iter(cleaned_cats))
    payload = {"active_category": active, "categories": cleaned_cats}
    GLOSSARY_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return GLOSSARY_FILE


def load_local_glossary(category: Optional[str] = None) -> list[str]:
    """Load terms for the specified (or currently active) glossary category."""
    store = load_glossary_store()
    cats: dict[str, list[str]] = store["categories"]  # type: ignore[assignment]
    target = category if (category and category in cats) else str(store["active_category"])
    return list(cats.get(target, []))


def save_local_glossary(terms: list[str], category: Optional[str] = None) -> Path:
    """Save terms into the specified (or currently active) glossary category."""
    store = load_glossary_store()
    cats: dict[str, list[str]] = dict(store["categories"])  # type: ignore[arg-type]
    target = (category or str(store["active_category"])).strip() or DEFAULT_GLOSSARY_CATEGORY
    cats[target] = list(dict.fromkeys(t.strip() for t in terms if t.strip()))
    return save_glossary_store(target, cats)


def load_media_manifest() -> dict[str, str]:
    """Load persistent proxy-name/stem -> original high-res absolute path mapping (gitignored)."""
    if not MEDIA_MANIFEST_FILE.is_file():
        return {}
    try:
        import json

        data = json.loads(MEDIA_MANIFEST_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if k and v}
    except Exception:
        pass
    return {}


def register_proxy_source(proxy_path: str | Path, original_path: str | Path) -> None:
    """Record the original high-res video path for a generated proxy so Premiere XML always links back."""
    import json
    import re

    orig = clean_user_path(str(original_path)).resolve()
    prox = clean_user_path(str(proxy_path)).resolve()
    if not orig.is_file() or orig == prox:
        return
    ensure_workspace_dirs()
    manifest = load_media_manifest()
    stem = re.sub(r"_proxy(?:_\d+p)?$", "", prox.stem, flags=re.IGNORECASE).lower()
    manifest[prox.name.lower()] = str(orig)
    manifest[stem] = str(orig)
    try:
        tmp = MEDIA_MANIFEST_FILE.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(MEDIA_MANIFEST_FILE)
    except Exception:
        pass


def register_folder_originals(folder_path: str | Path, recursive: bool = True) -> int:
    """Index all original videos in a folder (optionally recursively) into the local manifest."""
    import json

    root = clean_user_path(str(folder_path))
    if not root.is_dir():
        return 0
    ensure_workspace_dirs()
    manifest = load_media_manifest()
    added = 0
    iterator = root.rglob("*") if recursive else root.iterdir()
    for cand in iterator:
        if not cand.is_file() or cand.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if "_proxy_" in cand.stem.lower():
            continue
        resolved = str(cand.resolve())
        key = cand.stem.lower()
        if manifest.get(key) != resolved:
            manifest[key] = resolved
            added += 1
    if added > 0:
        try:
            tmp = MEDIA_MANIFEST_FILE.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp.replace(MEDIA_MANIFEST_FILE)
        except Exception:
            pass
    return added


def lookup_original_for_proxy(proxy_path: str | Path) -> str:
    """Look up the registered original high-res video path for a proxy if it still exists on disk."""
    import re

    prox = clean_user_path(str(proxy_path))
    manifest = load_media_manifest()
    stem = re.sub(r"_proxy(?:_\d+p)?$", "", prox.stem, flags=re.IGNORECASE).lower()
    for key in (prox.name.lower(), stem):
        cand = manifest.get(key, "")
        if cand and Path(cand).is_file():
            return cand
    return ""


def list_video_files_recursive(directory: Path) -> list[Path]:
    """Return sorted list of video files across a directory and all its subdirectories."""
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        (
            p
            for p in directory.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ),
        key=lambda p: (str(p.parent).lower(), p.name.lower()),
    )


def _is_relative_to(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def is_inside_workspace(path: str | Path) -> bool:
    """Return True if path resides inside the default local workspace directory."""
    p = clean_user_path(str(path))
    return _is_relative_to(p, WORKSPACE_DIR)


def _sanitize_batch_folder_name(raw_name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw_name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" .")
    return cleaned or "batch"


def _load_batch_registry_unlocked() -> dict[str, dict[str, str]]:
    import json

    if not BATCH_FOLDERS_REGISTRY_FILE.is_file():
        return {"by_source": {}, "by_key": {}}
    try:
        data = json.loads(BATCH_FOLDERS_REGISTRY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            by_source = data.get("by_source", {})
            by_key = data.get("by_key", {})
            if isinstance(by_source, dict) and isinstance(by_key, dict):
                return {
                    "by_source": {str(k): str(v) for k, v in by_source.items()},
                    "by_key": {str(k): str(v) for k, v in by_key.items()},
                }
    except Exception:
        pass
    return {"by_source": {}, "by_key": {}}


def _save_batch_registry_unlocked(reg: dict[str, dict[str, str]]) -> None:
    import json

    try:
        BATCHES_DIR.mkdir(parents=True, exist_ok=True)
        tmp = BATCH_FOLDERS_REGISTRY_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(BATCH_FOLDERS_REGISTRY_FILE)
    except Exception:
        pass


def resolve_batch_folder_key(
    source_path: str | Path,
    *,
    register: bool = True,
) -> Optional[str]:
    """Resolve an isolated batch subfolder key for external folders (with collision guard).

    - Files inside `workspace/batches/<key>/...` reuse `<key>`.
    - Files inside standard `workspace/` (samples/proxies/audio/outputs) return None.
    - Files outside `workspace/` map their parent folder name (e.g. `Session_01`) to a unique key;
      if another external directory already owns the same leaf name, prepends parent name
      (e.g. `Parent__Session_01`) or numeric suffix to prevent collisions.
    """
    resolved = clean_user_path(str(source_path)).resolve()

    if _is_relative_to(resolved, BATCHES_DIR):
        rel = resolved.relative_to(BATCHES_DIR.resolve())
        if rel.parts and not rel.parts[0].startswith("_"):
            return rel.parts[0]
        return None

    if _is_relative_to(resolved, WORKSPACE_DIR):
        return None

    src_dir = resolved if resolved.is_dir() else resolved.parent
    norm_src = str(src_dir).lower()

    with _BATCH_REG_LOCK:
        reg = _load_batch_registry_unlocked()
        by_source = reg["by_source"]
        by_key = reg["by_key"]

        existing = by_source.get(norm_src)
        if existing:
            return existing

        leaf = _sanitize_batch_folder_name(src_dir.name)
        parent_name = _sanitize_batch_folder_name(src_dir.parent.name) if src_dir.parent != src_dir else ""
        candidates = [leaf]
        if parent_name and parent_name.lower() != leaf.lower():
            candidates.append(f"{parent_name}__{leaf}")

        chosen = ""
        for cand in candidates:
            owner = by_key.get(cand)
            if not owner or owner == norm_src:
                chosen = cand
                break
        if not chosen:
            base = candidates[-1]
            suffix = 2
            while True:
                cand = f"{base}_{suffix}"
                owner = by_key.get(cand)
                if not owner or owner == norm_src:
                    chosen = cand
                    break
                suffix += 1

        if register:
            by_source[norm_src] = chosen
            by_key[chosen] = norm_src
            _save_batch_registry_unlocked(reg)
        return chosen


def resolve_batch_subdirs(
    source_path: str | Path,
    *,
    create: bool = False,
    register: bool = True,
) -> BatchOutputDirs:
    """Return isolated `workspace/batches/<key>/{proxies,transcripts,xml}` for external sources,
    or default workspace dirs for single-file/in-workspace media.
    """
    key = resolve_batch_folder_key(source_path, register=register)
    if not key:
        if create:
            ensure_workspace_dirs()
        return BatchOutputDirs(
            batch_key=None,
            root=WORKSPACE_DIR,
            proxies=PROXIES_DIR,
            audio=AUDIO_DIR,
            transcripts=OUTPUTS_DIR,
            xml=OUTPUTS_DIR,
        )
    root = BATCHES_DIR / key
    dirs = BatchOutputDirs(
        batch_key=key,
        root=root,
        proxies=root / "proxies",
        audio=root / "proxies",
        transcripts=root / "transcripts",
        xml=root / "xml",
    )
    if create:
        for d in (dirs.proxies, dirs.transcripts, dirs.xml):
            d.mkdir(parents=True, exist_ok=True)
    return dirs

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


def check_whisper_status() -> dict[str, object]:
    """Check whether faster-whisper is installed and report its version concisely."""
    ready = importlib.util.find_spec("faster_whisper") is not None
    ver = ""
    if ready:
        try:
            ver = importlib.metadata.version("faster-whisper")
        except Exception:
            ver = "已安裝"
    return {
        "ready": ready,
        "version": ver,
        "message": f"faster-whisper {ver}".strip() if ready else "未安裝",
    }


def check_sensevoice_status() -> dict[str, object]:
    """Check whether optional SenseVoiceSmall dual-ear dependencies (funasr + opencc) are installed."""
    has_funasr = importlib.util.find_spec("funasr") is not None
    has_opencc = importlib.util.find_spec("opencc") is not None
    ready = has_funasr and has_opencc
    return {
        "ready": ready,
        "installed": ready,
        "message": "SenseVoiceSmall" if ready else "未安裝",
    }


# Load .env and ensure workspace directories on module import
load_env(override=False)
ensure_workspace_dirs()
