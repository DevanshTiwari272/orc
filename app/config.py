"""Configuration loader for SpareLink (.env, Tesseract, NVIDIA NIM, Gemini AI, and Cloud Vision)."""

import os
import re
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from .env without overriding existing env vars."""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


load_dotenv()


def _parse_bool(val: str, default: bool = False) -> bool:
    clean = (val or "").strip().lower()
    if not clean:
        return default
    return clean not in {"0", "false", "no", "off"}


def find_tesseract_cmd() -> str | None:
    """Locate Tesseract executable from TESSERACT_CMD, PATH, or common Windows paths."""
    configured = os.getenv("TESSERACT_CMD", "").strip()
    if configured and Path(configured).is_file():
        return configured

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    windows_candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
    ]
    for candidate in windows_candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def get_ai_settings() -> dict:
    """Return runtime settings for NVIDIA NIM, Gemini, or OpenAI-compatible provider."""
    load_dotenv()
    enabled_flag = _parse_bool(os.getenv("AI_VERIFICATION_ENABLED", "true"), default=True)
    provider = os.getenv("AI_PROVIDER", "auto").strip().lower()

    nvidia_key = os.getenv("NVIDIA_API_KEY", "").strip()
    nvidia_base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").strip().rstrip("/")
    # tolerate a pasted full endpoint: ".../v1/chat/completions" -> ".../v1"
    nvidia_base_url = re.sub(r"/chat/completions$", "", nvidia_base_url).rstrip("/")
    nvidia_model = os.getenv("NVIDIA_MODEL", "").strip()
    # Reasoning models (e.g. nvidia/nemotron-3.5-super-vl-120b-a12b) think before answering.
    # Off by default: extracting parts from a photo is faster and cheaper without it.
    nvidia_thinking = _parse_bool(os.getenv("NVIDIA_THINKING", "false"), default=False)
    # Optional second vision model, tried only when the main one keeps returning 5xx (overloaded/unavailable).
    nvidia_fallback_model = os.getenv("NVIDIA_FALLBACK_MODEL", "").strip()
    # NVIDIA's hosted vision endpoints can reject large inline (base64) images, so the photo is shrunk to
    # fit. Value is in KB of base64 text; 0 turns the limit off.
    try:
        nvidia_max_image_kb = max(0, int(os.getenv("NVIDIA_MAX_IMAGE_KB", "180")))
    except ValueError:
        nvidia_max_image_kb = 180

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = (os.getenv("GEMINI_MODEL") or os.getenv("AI_MODEL") or "gemini-2.5-flash").strip()

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    generic_key = os.getenv("AI_API_KEY", "").strip()

    if provider == "auto":
        if nvidia_key:
            provider = "nvidia"
        elif gemini_key:
            provider = "gemini"
        elif openai_key or generic_key:
            provider = "openai"
        else:
            provider = "none"

    api_key = ""
    model = ""
    api_url = ""
    model_explicit = False

    if provider == "nvidia":
        api_key = nvidia_key
        model = nvidia_model
        model_explicit = bool(nvidia_model)
        api_url = f"{nvidia_base_url}/chat/completions"
    elif provider == "gemini":
        api_key = gemini_key or generic_key
        model = gemini_model if gemini_model.lower() != "auto" else "gemini-2.5-flash"
        model_explicit = bool(os.getenv("GEMINI_MODEL", "").strip() or os.getenv("AI_MODEL", "").strip())
        api_url = os.getenv("AI_API_URL", "").strip()
    elif provider == "openai":
        api_key = openai_key or generic_key
        model = os.getenv("AI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        model_explicit = bool(os.getenv("AI_MODEL", "").strip())
        api_url = os.getenv("AI_API_URL", "").strip() or "https://api.openai.com/v1/chat/completions"

    try:
        timeout = max(5.0, min(120.0, float(os.getenv("AI_TIMEOUT_SECONDS", "60"))))
    except ValueError:
        timeout = 60.0

    return {
        "enabled": enabled_flag and provider != "none" and bool(api_key),
        "provider": provider,
        "api_key": api_key,
        "model": model,
        "model_explicit": model_explicit,
        "api_url": api_url,
        "timeout": timeout,
        "nvidia_thinking": nvidia_thinking,
        "nvidia_fallback_model": nvidia_fallback_model,
        "nvidia_max_image_kb": nvidia_max_image_kb,
    }


def get_cloud_vision_settings() -> dict:
    """Return settings for optional Google Cloud Vision DOCUMENT_TEXT_DETECTION."""
    load_dotenv()
    enabled = _parse_bool(os.getenv("GOOGLE_CLOUD_VISION_ENABLED", "false"), default=False)
    api_key = os.getenv("GOOGLE_CLOUD_VISION_API_KEY", "").strip()
    try:
        max_calls = max(0, min(1000, int(os.getenv("GOOGLE_CLOUD_VISION_MAX_CALLS", "20"))))
    except ValueError:
        max_calls = 20

    return {
        "enabled": enabled and bool(api_key) and max_calls > 0,
        "api_key": api_key,
        "max_calls": max_calls,
        "timeout": 15.0,
    }
