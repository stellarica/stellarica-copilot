"""Live audio copilot: whisper transcription plus notes and answers from the agy/claude CLIs."""

from __future__ import annotations

__version__ = "0.3.0"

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
from .batch_audio import BatchAudioJob, execute_batch_audio_job, group_transcript_batches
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
from .events import EventHub, sse_frame
from .llm_agy import AgyClient, AgyUpstreamError
from .llm_cli import Cancelled, Cooldown, LLMError, Run, StreamingClient
from .media import (
    MAX_CHUNK_SECONDS,
    AudioChunkSpan,
    AudioProbeInfo,
    AudioValidationError,
    format_hms,
    plan_silence_aware_chunks,
    probe_audio_file,
)
from .profiles import BUILTIN_PROFILES, ProfileStore
from .token_auth import ensure_token, verify_bearer_header
from .transcribe import Segment, Transcript, TranscriptionCancelled, transcode_to_wav, transcribe_file
from .whisper_client import WhisperServerManager, WhisperUpstreamError

__all__ = [
    "__version__",
    "AgyClient",
    "AgyUpstreamError",
    "AudioCaptureWorker",
    "AudioChunkSpan",
    "AudioProbeInfo",
    "AudioValidationError",
    "BUILTIN_PROFILES",
    "BatchAudioJob",
    "CHANNELS",
    "Cancelled",
    "Cooldown",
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
    "EventHub",
    "FRAME_BYTES",
    "FRAME_MS",
    "FRAME_SAMPLES",
    "HALLUCINATION_EXACT",
    "HALLUCINATION_RE",
    "LLMError",
    "MAX_CHUNK_SECONDS",
    "PipeWireLinker",
    "ProfileStore",
    "QUEUE_MAXSIZE",
    "Run",
    "SAMPLE_RATE",
    "SAMPLE_WIDTH",
    "Segment",
    "StreamingClient",
    "Transcript",
    "TranscriptionCancelled",
    "WhisperServerManager",
    "WhisperUpstreamError",
    "ensure_token",
    "execute_batch_audio_job",
    "extract_pcm_payload",
    "format_hms",
    "group_transcript_batches",
    "is_hallucination",
    "list_audio_apps",
    "mix_wavs_to_mp3",
    "pcm_to_wav_bytes",
    "plan_silence_aware_chunks",
    "probe_audio_file",
    "rms_s16le",
    "sse_frame",
    "transcode_to_wav",
    "transcribe_file",
    "verify_bearer_header",
    "wav_to_pcm_bytes",
]
