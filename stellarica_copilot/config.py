"""Configuration constants, paths, and hallucination filters for the copilot."""

from __future__ import annotations

import os
import re
from pathlib import Path

DEFAULT_CAMPAIGN_DIR = Path.home() / "TTRPG"
DEFAULT_WHISPER_MODEL = (
    Path.home() / ".local/share/ttrpg-copilot/models/ggml-large-v3-turbo-q5_0.bin"
)
DEFAULT_AGY_BIN = Path.home() / ".local/bin/agy"
# Fallback LLM CLI used when agy fails (quota/RESOURCE_EXHAUSTED, crash, timeout, bad output).
# Disable with COPILOT_LLM_FALLBACK=none; override binary/model with COPILOT_CLAUDE_BIN /
# COPILOT_CLAUDE_MODEL.
DEFAULT_CLAUDE_BIN = Path.home() / ".local/bin/claude"
# After a quota/rate-limit style agy failure, skip agy for this long (seconds) and go straight to
# the fallback. Override with COPILOT_AGY_QUOTA_COOLDOWN_S.
DEFAULT_AGY_QUOTA_COOLDOWN_S = 900.0
DEFAULT_MODEL = "gemini-4-hydrogen-medium"
DEFAULT_RECAP_MODEL = "gemini-4-neon-medium"
DEFAULT_APP_PATTERNS = ["WEBRTC VoiceEngine", "Discord", "vesktop"]

DEFAULT_DAEMON_HOST = "127.0.0.1"
DEFAULT_DAEMON_PORT = 8765
DEFAULT_VAD_THRESHOLD = 300.0
QUEUE_MAXSIZE = 32

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # s16le
FRAME_MS = 100
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * SAMPLE_WIDTH

DISCORD_NODE_NAME = "ttrpg-copilot-discord"

HALLUCINATION_EXACT: frozenset[str] = frozenset(
    {
        "",
        "you",
        "you.",
        "thank you.",
        "thanks for watching.",
        "thanks for watching!",
        "bye.",
        "bye!",
        "...",
        ".",
    }
)

HALLUCINATION_RE = re.compile(
    r"^\s*(\[.*?\]|\(.*?\)|♪+|\.+|[?!.,\-\s]+)\s*$", re.IGNORECASE
)


def env(name: str) -> str | None:
    """COPILOT_<name>, or the names adstratica's units and scripts already set."""
    for key in (f"COPILOT_{name}", f"ADSTRATICA_COPILOT_{name}", f"ADSTRATICA_{name}"):
        if key in os.environ:
            return os.environ[key]
    return None


def default_token_path() -> Path:
    env_tok = (env("TOKEN_PATH") or "").strip()
    if env_tok:
        return Path(env_tok).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "ttrpg-copilot" / "token"
    return Path.home() / ".config" / "ttrpg-copilot" / "token"


DEFAULT_TOKEN_PATH = Path.home() / ".config" / "ttrpg-copilot" / "token"


def resolve_whisper_url(override: str | None = None) -> str | None:
    raw = (
        override
        or env("WHISPER_URL")
        or os.environ.get("WHISPER_SERVER_URL")
        or ""
    ).strip()
    return raw.rstrip("/") if raw else None


def resolve_daemon_host(override: str | None = None) -> str:
    raw = (override or env("HOST") or DEFAULT_DAEMON_HOST).strip()
    return raw or DEFAULT_DAEMON_HOST


def resolve_daemon_port(override: int | None = None) -> int:
    if override is not None:
        return int(override)
    raw = (env("PORT") or "").strip()
    if raw:
        return int(raw)
    return DEFAULT_DAEMON_PORT


def is_hallucination(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    if cleaned.lower() in HALLUCINATION_EXACT:
        return True
    if HALLUCINATION_RE.match(cleaned):
        return True
    return False
