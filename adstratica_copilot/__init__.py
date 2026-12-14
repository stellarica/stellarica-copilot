"""Modular stdlib-only Python 3.14 Live Audio Copilot package for Adstratica."""

from __future__ import annotations

__version__ = "0.1.0"

from .audio import (
    AudioCaptureWorker,
    PipeWireLinker,
    extract_pcm_payload,
    list_audio_apps,
    mix_wavs_to_mp3,
    pcm_to_wav_bytes,
    rms_s16le,
    wav_to_pcm_bytes,
)
from .config import (
    CHANNELS,
    DEFAULT_AGY_BIN,
    DEFAULT_APP_PATTERNS,
    DEFAULT_CAMPAIGN_DIR,
    DEFAULT_DAEMON_HOST,
    DEFAULT_DAEMON_PORT,
    DEFAULT_MODEL,
    DEFAULT_RECAP_MODEL,
    DEFAULT_TOKEN_PATH,
    DEFAULT_VAD_THRESHOLD,
    DEFAULT_WHISPER_MODEL,
    DISCORD_NODE_NAME,
    FRAME_BYTES,
    FRAME_MS,
    FRAME_SAMPLES,
    HALLUCINATION_EXACT,
    HALLUCINATION_RE,
    QUEUE_MAXSIZE,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    is_hallucination,
)
from .llm_agy import AgyClient, AgyUpstreamError
from .profiles import BUILTIN_PROFILES, ProfileStore
from .token_auth import ensure_token, verify_bearer_header
from .whisper_client import WhisperServerManager, WhisperUpstreamError

__all__ = [
    "__version__",
    "AgyClient",
    "AgyUpstreamError",
    "AudioCaptureWorker",
    "BUILTIN_PROFILES",
    "CHANNELS",
    "DEFAULT_AGY_BIN",
    "DEFAULT_APP_PATTERNS",
    "DEFAULT_CAMPAIGN_DIR",
    "DEFAULT_DAEMON_HOST",
    "DEFAULT_DAEMON_PORT",
    "DEFAULT_MODEL",
    "DEFAULT_RECAP_MODEL",
    "DEFAULT_TOKEN_PATH",
    "DEFAULT_VAD_THRESHOLD",
    "DEFAULT_WHISPER_MODEL",
    "DISCORD_NODE_NAME",
    "FRAME_BYTES",
    "FRAME_MS",
    "FRAME_SAMPLES",
    "HALLUCINATION_EXACT",
    "HALLUCINATION_RE",
    "PipeWireLinker",
    "ProfileStore",
    "QUEUE_MAXSIZE",
    "SAMPLE_RATE",
    "SAMPLE_WIDTH",
    "WhisperServerManager",
    "WhisperUpstreamError",
    "ensure_token",
    "extract_pcm_payload",
    "is_hallucination",
    "list_audio_apps",
    "mix_wavs_to_mp3",
    "pcm_to_wav_bytes",
    "rms_s16le",
    "verify_bearer_header",
    "wav_to_pcm_bytes",
]
