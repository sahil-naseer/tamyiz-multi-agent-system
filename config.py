"""Configuration, model tiers, and safety settings for the Tamyiz Multi-Agent System."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_FAST_MODEL = "gemini-3.5-flash-lite"
DEFAULT_ROUTINE_MODEL = "gemini-3.8-flash"
DEFAULT_PRO_MODEL = "gemini-3-pro-preview"
DEFAULT_FALLBACK_CHAIN = ("gemini-3.8-flash", "gemini-2.5-flash")

DEFAULT_CORS_ORIGINS = ("http://localhost:8000", "http://127.0.0.1:8000")
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "storage" / "tamyiz_platform.db"
LOCAL_ENVIRONMENTS = frozenset({"development", "test"})

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_google_api_key_here",
    "replace_me",
}


class ConfigurationError(RuntimeError):
    """Raised when required environment configuration or credentials are missing."""


@dataclass(frozen=True)
class TamyizSettings:
    """Runtime settings for the Tamyiz Multi-Agent Intelligence System."""

    app_name: str = "tamyiz_multi_agent_system"
    default_user_id: str = "terminal_user"
    coordinator_model: Any = DEFAULT_GEMINI_MODEL
    research_model: Any = DEFAULT_GEMINI_MODEL
    analysis_model: Any = DEFAULT_GEMINI_MODEL
    report_model: Any = DEFAULT_GEMINI_MODEL
    fast_model: Any = DEFAULT_FAST_MODEL
    routine_model: Any = DEFAULT_ROUTINE_MODEL
    pro_model: Any = DEFAULT_PRO_MODEL
    coding_model: Any = DEFAULT_PRO_MODEL
    review_model: Any = DEFAULT_PRO_MODEL
    fallback_models: tuple[Any, ...] = DEFAULT_FALLBACK_CHAIN
    use_vertexai: bool = False
    tool_timeout_seconds: float = 10.0
    max_file_bytes: int = 262_144
    max_task_tokens: int = 250_000
    usd_to_inr_rate: float = 84.50
    environment: str = "development"
    storage_root: Path = PROJECT_ROOT / "storage"
    database_path: Path = DEFAULT_DATABASE_PATH
    uploads_dir: Path = PROJECT_ROOT / "storage" / "uploads"
    google_api_key: str = ""
    jwt_secret_key: str = ""
    access_token_ttl_minutes: int = 480
    rate_limit_requests_per_minute: int = 120
    max_task_budget_usd: float = 25.0
    cors_allowed_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    authorized_dirs: tuple[Path, ...] = field(default_factory=lambda: (PROJECT_ROOT,))

    @property
    def is_local(self) -> bool:
        """True only for an explicit local environment; anything unrecognised is treated as production."""
        return self.environment.strip().lower() in LOCAL_ENVIRONMENTS

    @property
    def active_api_key(self) -> str:
        if self.google_api_key and self.google_api_key not in _PLACEHOLDER_KEYS:
            return self.google_api_key
        env_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        return "" if env_key in _PLACEHOLDER_KEYS else env_key

    @property
    def use_vertex_ai(self) -> bool:
        return self.use_vertexai


def load_environment(env_file: Path | None = None) -> None:
    """Loads environment variables from the project-local .env file if present."""
    target_env = env_file or (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)


def validate_credentials() -> None:
    """Validates that Gemini API or Vertex AI credentials are configured.

    Raises:
        ConfigurationError: If neither API key nor Vertex AI mode is configured.
    """
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "FALSE").strip().upper() in {
        "1",
        "TRUE",
        "YES",
    }
    if use_vertex:
        return

    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    has_google_key = bool(google_key) and google_key not in _PLACEHOLDER_KEYS
    has_gemini_key = bool(gemini_key) and gemini_key not in _PLACEHOLDER_KEYS

    if not (has_google_key or has_gemini_key):
        raise ConfigurationError(
            "Missing Gemini API credentials. Set GOOGLE_API_KEY (or GEMINI_API_KEY) "
            f"in '{PROJECT_ROOT / '.env'}' or export it in your shell environment.\n"
            "Example:\n"
            f"  cp {PROJECT_ROOT / '.env.example'} {PROJECT_ROOT / '.env'}\n"
            "  # Add your Google AI Studio key to .env"
        )


def parse_database_path(url: str) -> Path:
    """Turns TAMYIZ_DATABASE_URL into a file path. Only SQLite is supported."""
    if not url:
        return DEFAULT_DATABASE_PATH
    if not url.startswith("sqlite:///") or not url.removeprefix("sqlite:///"):
        raise ConfigurationError("TAMYIZ_DATABASE_URL must look like sqlite:///path/to/file.db.")
    return (PROJECT_ROOT / url.removeprefix("sqlite:///")).resolve()


def parse_cors_origins(raw: str) -> tuple[str, ...]:
    """Turns TAMYIZ_CORS_ORIGINS into exact origins. Wildcards are refused: credentials are allowed."""
    origins = tuple(o.strip().rstrip("/") for o in raw.split(",") if o.strip())
    for origin in origins:
        if not re.fullmatch(r"https?://[A-Za-z0-9.-]+(:\d+)?", origin):
            raise ConfigurationError(f"TAMYIZ_CORS_ORIGINS has an invalid origin: '{origin}'.")
    return origins or DEFAULT_CORS_ORIGINS


def load_settings(*, require_credentials: bool = True) -> TamyizSettings:
    """Loads and validates Tamyiz settings from environment variables."""
    load_environment()
    if require_credentials:
        validate_credentials()

    base_model = os.getenv("TAMYIZ_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    fast_model = os.getenv("TAMYIZ_MODEL_FAST", DEFAULT_FAST_MODEL).strip() or DEFAULT_FAST_MODEL
    routine_model = os.getenv("TAMYIZ_MODEL_ROUTINE", base_model).strip() or base_model
    pro_model = os.getenv("TAMYIZ_MODEL_PRO", DEFAULT_PRO_MODEL).strip() or DEFAULT_PRO_MODEL
    coding_model = os.getenv("TAMYIZ_MODEL_CODING", pro_model).strip() or pro_model
    review_model = os.getenv("TAMYIZ_MODEL_REVIEW", pro_model).strip() or pro_model

    fallback_raw = os.getenv(
        "TAMYIZ_FALLBACK_MODELS",
        ",".join(DEFAULT_FALLBACK_CHAIN),
    )
    fallback_models = tuple(
        m.strip() for m in fallback_raw.split(",") if m.strip()
    ) or DEFAULT_FALLBACK_CHAIN

    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "FALSE").strip().upper() in {
        "1",
        "TRUE",
        "YES",
    }

    try:
        timeout_sec = float(os.getenv("TAMYIZ_TOOL_TIMEOUT_SECONDS", "10"))
    except ValueError:
        timeout_sec = 10.0

    try:
        max_bytes = int(os.getenv("TAMYIZ_MAX_FILE_BYTES", "262144"))
    except ValueError:
        max_bytes = 262_144

    try:
        max_tokens = int(os.getenv("TAMYIZ_MAX_TASK_TOKENS", "250000"))
    except ValueError:
        max_tokens = 250_000

    try:
        usd_to_inr = float(os.getenv("TAMYIZ_USD_TO_INR_RATE", "84.50"))
    except ValueError:
        usd_to_inr = 84.50

    env_name = os.getenv("TAMYIZ_ENV", "development").strip().lower() or "development"

    return TamyizSettings(
        coordinator_model=os.getenv("TAMYIZ_COORDINATOR_MODEL", routine_model).strip() or routine_model,
        research_model=os.getenv("TAMYIZ_RESEARCH_MODEL", routine_model).strip() or routine_model,
        analysis_model=os.getenv("TAMYIZ_ANALYSIS_MODEL", routine_model).strip() or routine_model,
        report_model=os.getenv("TAMYIZ_REPORT_MODEL", routine_model).strip() or routine_model,
        fast_model=fast_model,
        routine_model=routine_model,
        pro_model=pro_model,
        coding_model=coding_model,
        review_model=review_model,
        fallback_models=fallback_models,
        use_vertexai=use_vertex,
        tool_timeout_seconds=max(1.0, timeout_sec),
        max_file_bytes=max(1024, max_bytes),
        max_task_tokens=max(1000, max_tokens),
        usd_to_inr_rate=max(1.0, usd_to_inr),
        environment=env_name,
        jwt_secret_key=os.getenv("TAMYIZ_AUTH_SECRET_KEY", "").strip(),
        database_path=parse_database_path(os.getenv("TAMYIZ_DATABASE_URL", "").strip()),
        cors_allowed_origins=parse_cors_origins(os.getenv("TAMYIZ_CORS_ORIGINS", "")),
        storage_root=PROJECT_ROOT / "storage",
        authorized_dirs=(PROJECT_ROOT,),
    )
