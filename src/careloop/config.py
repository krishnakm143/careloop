"""Runtime settings, read once from the environment.

Kept dependency-free (no pydantic-settings) and immutable: every component receives a `Settings`
instance explicitly, which keeps tests hermetic (`Settings.from_env({...})`) and avoids hidden
global state. `get_settings()` is the cached process-wide instance for the CLI / API entry points.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

Role = str  # "clinician" | "patient" | "admin"
ROLES: tuple[str, ...] = ("clinician", "patient", "admin")

_DEV_TOKENS = {"dev-clinician": "clinician", "dev-patient": "patient", "dev-admin": "admin"}


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _csv(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


@dataclass(frozen=True)
class TokenGrant:
    """What a bearer token is allowed to act as. Patient tokens may be bound to one patient id."""

    role: Role
    patient_id: str | None = None


@dataclass(frozen=True)
class Settings:
    env: str = "dev"
    database_url: str | None = None
    fhir_base_url: str | None = None
    anthropic_api_key: str | None = field(default=None, repr=False)
    groq_api_key: str | None = field(default=None, repr=False)
    llm_offline: bool = True
    tokens: Mapping[str, TokenGrant] = field(default_factory=dict, repr=False)
    cors_origins: tuple[str, ...] = ("http://localhost:8000",)
    timezone: str = "Asia/Kolkata"
    heartbeat_minutes: int = 60
    consolidation_cron: str = "0 2 * * *"
    skills_dir: Path = Path("skills")
    sqlite_path: str | None = None
    log_level: str = "INFO"
    embed_dims: int = 256
    agent_timeout_s: float = 60.0

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        if environ is None:
            from .llm import load_dotenv

            load_dotenv()  # local .env with GROQ_API_KEY / ANTHROPIC_API_KEY (never committed)
        env = dict(os.environ if environ is None else environ)
        api_key = env.get("ANTHROPIC_API_KEY") or None
        groq_key = env.get("GROQ_API_KEY") or None
        tokens = _parse_tokens(env)
        run_env = env.get("CARELOOP_ENV", "dev").strip().lower()
        if not tokens:
            if run_env == "prod":
                raise ValueError("CARELOOP_ENV=prod requires CARELOOP_*_TOKEN(S) to be configured")
            tokens = {tok: TokenGrant(role) for tok, role in _DEV_TOKENS.items()}
        return cls(
            env=run_env,
            database_url=env.get("DATABASE_URL") or None,
            fhir_base_url=env.get("FHIR_BASE_URL") or None,
            anthropic_api_key=api_key,
            groq_api_key=groq_key,
            llm_offline=_truthy(env.get("LLM_OFFLINE")) or not (groq_key or api_key),
            tokens=tokens,
            cors_origins=tuple(_csv(env.get("CARELOOP_CORS_ORIGINS")) or ["http://localhost:8000"]),
            timezone=env.get("CARELOOP_TZ", "Asia/Kolkata"),
            heartbeat_minutes=int(env.get("CARELOOP_HEARTBEAT_MINUTES", "60")),
            consolidation_cron=env.get("CARELOOP_CONSOLIDATION_CRON", "0 2 * * *"),
            skills_dir=Path(env.get("CARELOOP_SKILLS_DIR") or _default_skills_dir()),
            sqlite_path=env.get("CARELOOP_SQLITE_PATH") or None,
            log_level=env.get("CARELOOP_LOG_LEVEL", "INFO").upper(),
            embed_dims=int(env.get("CARELOOP_EMBED_DIMS", "256")),
            agent_timeout_s=float(env.get("CARELOOP_AGENT_TIMEOUT_S", "60")),
        )

    # ------------------------------------------------------------------ helpers
    @property
    def uses_dev_tokens(self) -> bool:
        return any(tok in _DEV_TOKENS for tok in self.tokens)

    def grant_for(self, token: str) -> TokenGrant | None:
        """Constant-time lookup so token comparison does not leak timing information."""
        import hmac

        found: TokenGrant | None = None
        for candidate, grant in self.tokens.items():
            if hmac.compare_digest(candidate.encode(), token.encode()):
                found = grant
        return found


def _parse_tokens(env: Mapping[str, str]) -> dict[str, TokenGrant]:
    """Tokens: CARELOOP_CLINICIAN_TOKEN / CARELOOP_ADMIN_TOKEN (comma-separated allowed) and
    CARELOOP_PATIENT_TOKENS as `token:patient_id` pairs. A patient token without `:patient_id` is an
    unbound demo token that may act for any patient; bound tokens are the production setting."""
    tokens: dict[str, TokenGrant] = {}
    for role in ("clinician", "admin"):
        for tok in _csv(env.get(f"CARELOOP_{role.upper()}_TOKEN")):
            tokens[tok] = TokenGrant(role)
    for entry in _csv(env.get("CARELOOP_PATIENT_TOKENS")) + _csv(env.get("CARELOOP_PATIENT_TOKEN")):
        tok, _, pid = entry.partition(":")
        tokens[tok] = TokenGrant("patient", pid or None)
    return tokens


def _default_skills_dir() -> Path:
    # repo checkout: <repo>/src/careloop/config.py -> <repo>/skills
    return Path(__file__).resolve().parents[2] / "skills"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings.from_env()
    if settings.uses_dev_tokens:
        log.warning("No CARELOOP_*_TOKEN configured: using built-in dev tokens (never use in production)")
    return settings
