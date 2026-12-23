"""Checking an audio file and splitting it at silences, before any of it reaches whisper."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

from .audio import rms_s16le
from .config import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH

MAX_CHUNK_SECONDS = 90.0
DEFAULT_SILENCE_RMS_THRESHOLD = 250.0

ALLOWED_FORMAT_TOKENS: frozenset[str] = frozenset(
    {
        "mp3",
        "wav",
        "mov",
        "mp4",
        "m4a",
        "aac",
        "ogg",
        "opus",
        "flac",
        "webm",
        "matroska",
    }
)

ALLOWED_EXACT_AUDIO_CODECS: frozenset[str] = frozenset(
    {
        "mp3",
        "mp3float",
        "mp2",
        "aac",
        "alac",
        "vorbis",
        "opus",
        "flac",
    }
)

ALLOWED_PREFIX_AUDIO_CODECS: tuple[str, ...] = ("pcm_", "adpcm_")


class AudioValidationError(ValueError):
    """Raised when an uploaded file is missing, corrupted, or not a supported audio format."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclasses.dataclass(frozen=True)
class AudioProbeInfo:
    format_name: str
    codec_name: str
    duration_sec: float
    sample_rate: int
    channels: int


@dataclasses.dataclass(frozen=True)
class AudioChunkSpan:
    index: int
    start_frame: int
    num_frames: int
    start_sec: float
    duration_sec: float


def resolve_ffmpeg_bin() -> str:
    default_bin = Path("/usr/bin/ffmpeg")
    if default_bin.is_file() and os.access(default_bin, os.X_OK):
        return str(default_bin)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError("ffmpeg binary not found at /usr/bin/ffmpeg or in PATH")


def resolve_ffprobe_bin() -> str:
    default_bin = Path("/usr/bin/ffprobe")
    if default_bin.is_file() and os.access(default_bin, os.X_OK):
        return str(default_bin)
    found = shutil.which("ffprobe")
    if found:
        return found
    raise RuntimeError("ffprobe binary not found at /usr/bin/ffprobe or in PATH")


def format_hms(seconds: float) -> str:
    """Format a non-negative offset in seconds as HH:MM:SS."""
    total = max(0, int(seconds))
    hh = total // 3600
    mm = (total % 3600) // 60
    ss = total % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def _is_supported_audio_codec(codec_name: str) -> bool:
    c = codec_name.strip().lower()
    if not c:
        return False
    if c in ALLOWED_EXACT_AUDIO_CODECS:
        return True
    return any(c.startswith(prefix) for prefix in ALLOWED_PREFIX_AUDIO_CODECS)


def probe_audio_file(path: Path, *, timeout_s: float = 15.0) -> AudioProbeInfo:
    """Validate an uploaded audio file via ffprobe + initial sample decode check."""
    if not path.is_file():
        raise AudioValidationError("Uploaded audio file does not exist")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise AudioValidationError(f"Unable to inspect uploaded file: {exc}") from exc
    if size <= 0:
        raise AudioValidationError("Uploaded audio file is empty")

    ffprobe_bin = resolve_ffprobe_bin()
    ffmpeg_bin = resolve_ffmpeg_bin()

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=format_name,duration",
        "-show_entries",
        "stream=index,codec_type,codec_name,sample_rate,channels,duration:stream_disposition=attached_pic",
        "-of",
        "json",
        str(path),
    ]
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioValidationError("ffprobe timed out validating uploaded file") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to execute ffprobe: {exc}") from exc

    if res.returncode != 0 or not res.stdout.strip():
        detail = res.stderr.strip().splitlines()[0] if res.stderr.strip() else "invalid media container"
        raise AudioValidationError(f"Invalid or corrupted audio file: {detail}")

    try:
        payload = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise AudioValidationError("ffprobe returned malformed metadata") from exc

    if not isinstance(payload, dict):
        raise AudioValidationError("Invalid ffprobe metadata structure")

    fmt = payload.get("format") if isinstance(payload.get("format"), dict) else {}
    streams = payload.get("streams") if isinstance(payload.get("streams"), list) else []

    format_name = str(fmt.get("format_name") or "").strip().lower()
    format_tokens = {tok.strip() for tok in format_name.split(",") if tok.strip()}
    if not (format_tokens & ALLOWED_FORMAT_TOKENS):
        raise AudioValidationError(
            f"Unsupported container format '{format_name or 'unknown'}'. "
            "Accepted formats: MP3, WAV, M4A, AAC, OGG, OPUS, FLAC, WebM."
        )

    audio_streams: list[dict[str, Any]] = []
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        ctype = str(stream.get("codec_type") or "").strip().lower()
        if ctype == "video":
            disp = stream.get("disposition") if isinstance(stream.get("disposition"), dict) else {}
            if int(disp.get("attached_pic") or 0) != 1:
                raise AudioValidationError(
                    "Video streams are not accepted; please upload an audio-only file."
                )
        elif ctype == "audio":
            audio_streams.append(stream)

    if not audio_streams:
        raise AudioValidationError("File does not contain a valid audio stream")

    primary = audio_streams[0]
    codec_name = str(primary.get("codec_name") or "").strip().lower()
    if not _is_supported_audio_codec(codec_name):
        raise AudioValidationError(
            f"Unsupported audio codec '{codec_name or 'unknown'}'. "
            "Accepted codecs: MP3, PCM/WAV, AAC/ALAC, Vorbis, Opus, FLAC."
        )

    try:
        sample_rate = int(primary.get("sample_rate") or 0)
    except (TypeError, ValueError):
        sample_rate = 0
    try:
        channels = int(primary.get("channels") or 0)
    except (TypeError, ValueError):
        channels = 0
    if sample_rate <= 0 or channels <= 0:
        raise AudioValidationError("Invalid audio stream parameters (sample_rate/channels)")

    duration_sec = 0.0
    for raw_dur in (primary.get("duration"), fmt.get("duration")):
        if raw_dur is None:
            continue
        try:
            parsed_dur = float(raw_dur)
            if math.isfinite(parsed_dur) and parsed_dur > 0:
                duration_sec = parsed_dur
                break
        except (TypeError, ValueError):
            continue

    # Verify decodability of initial audio frames so corrupted/header-only files fail with 400
    decode_cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-xerror",
        "-nostdin",
        "-i",
        str(path),
        "-vn",
        "-t",
        "1",
        "-f",
        "s16le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-",
    ]
    try:
        dec_res = subprocess.run(
            decode_cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioValidationError("Audio decode verification timed out") from exc

    if dec_res.returncode != 0 or len(dec_res.stdout) < SAMPLE_WIDTH:
        err_line = (
            dec_res.stderr.decode("utf-8", errors="replace").strip().splitlines()[0]
            if dec_res.stderr.strip()
            else "no decodable audio samples"
        )
        raise AudioValidationError(f"Corrupted or undecodable audio stream: {err_line}")

    return AudioProbeInfo(
        format_name=format_name,
        codec_name=codec_name,
        duration_sec=round(duration_sec, 3),
        sample_rate=sample_rate,
        channels=channels,
    )


def plan_silence_aware_chunks(
    wav_path: Path,
    *,
    max_chunk_sec: float = MAX_CHUNK_SECONDS,
    silence_rms: float = DEFAULT_SILENCE_RMS_THRESHOLD,
    min_silence_sec: float = 0.3,
) -> tuple[float, list[AudioChunkSpan]]:
    """
    Scan a 16 kHz mono s16le WAV file in 100ms windows and plan silence-aware chunks
    strictly bounded to <= max_chunk_sec (capped at 90s).
    """
    bounded_max_sec = min(MAX_CHUNK_SECONDS, max(0.5, float(max_chunk_sec)))
    win_frames = SAMPLE_RATE // 10  # 100ms = 1600 frames

    window_rms: list[float] = []
    window_lengths: list[int] = []

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != CHANNELS or wf.getsampwidth() != SAMPLE_WIDTH or wf.getframerate() != SAMPLE_RATE:
            raise AudioValidationError("Transcoded WAV must be 16 kHz mono 16-bit PCM")
        total_frames = wf.getnframes()
        if total_frames <= 0:
            raise AudioValidationError("Transcoded audio contains zero samples")

        remaining = total_frames
        while remaining > 0:
            to_read = min(win_frames, remaining)
            raw = wf.readframes(to_read)
            if not raw:
                break
            got_frames = len(raw) // SAMPLE_WIDTH
            if got_frames <= 0:
                break
            window_rms.append(rms_s16le(raw[: got_frames * SAMPLE_WIDTH]))
            window_lengths.append(got_frames)
            remaining -= got_frames

    total_duration_sec = total_frames / float(SAMPLE_RATE)
    num_wins = len(window_rms)
    if num_wins == 0:
        return total_duration_sec, []

    peak_rms = max(window_rms)
    if peak_rms < 8.0:
        # Pure digital silence across entire recording
        return total_duration_sec, []

    sorted_rms = sorted(window_rms)
    p75_rms = sorted_rms[min(num_wins - 1, int(num_wins * 0.75))]
    effective_silence = min(float(silence_rms), max(15.0, p75_rms * 0.25))

    max_frames_per_chunk = max(win_frames, int(math.floor(bounded_max_sec * SAMPLE_RATE + 1e-6)))
    max_wins = max(1, max_frames_per_chunk // win_frames)
    min_target_wins = max(1, min(300, max_wins // 2))
    min_silence_wins = max(1, int(round(min_silence_sec * 10)))

    win_start_frame: list[int] = []
    acc_frames = 0
    for length in window_lengths:
        win_start_frame.append(acc_frames)
        acc_frames += length
    win_end_frame: list[int] = [win_start_frame[i] + window_lengths[i] for i in range(num_wins)]

    spans: list[AudioChunkSpan] = []
    cur_win = 0

    while cur_win < num_wins:
        # Advance past leading silence to anchor chunk timestamp to actual speech onset
        while cur_win < num_wins and window_rms[cur_win] < effective_silence:
            cur_win += 1
        if cur_win >= num_wins:
            break

        # Keep 1 window (100ms) pre-roll if available without overlapping previous chunk
        prev_end_frame = spans[-1].start_frame + spans[-1].num_frames if spans else 0
        start_win = cur_win
        if start_win > 0 and win_start_frame[start_win - 1] >= prev_end_frame:
            start_win -= 1

        start_frame = win_start_frame[start_win]
        hard_limit_frame = min(total_frames, start_frame + max_frames_per_chunk)

        # Find farthest window index that fits within hard_limit_frame
        limit_win = start_win
        while limit_win + 1 < num_wins and win_end_frame[limit_win + 1] <= hard_limit_frame:
            limit_win += 1

        if limit_win >= num_wins - 1 and (total_frames - start_frame) <= max_frames_per_chunk:
            # Remaining audio fits inside a single chunk; trim trailing silence (keeping 1 post-roll window)
            end_win = num_wins - 1
            while end_win > start_win and window_rms[end_win] < effective_silence:
                end_win -= 1
            end_win = min(num_wins - 1, end_win + 1)
            end_frame = min(hard_limit_frame, win_end_frame[end_win])
            next_win = num_wins
        else:
            search_lo = min(limit_win, start_win + min_target_wins)
            best_silence_run: tuple[int, int] | None = None

            # Prefer a silence run >= min_silence_wins inside [search_lo, limit_win]
            run_start: int | None = None
            for w in range(search_lo, limit_win + 1):
                if window_rms[w] < effective_silence:
                    if run_start is None:
                        run_start = w
                else:
                    if run_start is not None:
                        if (w - run_start) >= min_silence_wins:
                            best_silence_run = (run_start, w - 1)
                        run_start = None
            if run_start is not None and (limit_win + 1 - run_start) >= min_silence_wins:
                best_silence_run = (run_start, limit_win)

            if best_silence_run is not None:
                sil_start, sil_end = best_silence_run
                # End current chunk 1 window into silence; resume after silence run
                end_win = min(limit_win, sil_start)
                end_frame = min(hard_limit_frame, win_end_frame[end_win])
                next_win = sil_end + 1
            else:
                # No full silence gap: find lowest-energy valley near the upper bound
                valley_lo = max(search_lo, limit_win - max(2, max_wins // 5))
                best_w = limit_win
                best_score = float("inf")
                for w in range(valley_lo, limit_win + 1):
                    lo_idx = max(start_win, w - 1)
                    hi_idx = min(limit_win, w + 1)
                    avg_e = sum(window_rms[lo_idx : hi_idx + 1]) / float(hi_idx - lo_idx + 1)
                    if avg_e <= best_score:
                        best_score = avg_e
                        best_w = w
                end_frame = min(hard_limit_frame, win_end_frame[best_w])
                next_win = best_w + 1

        num_frames = end_frame - start_frame
        if num_frames > 0:
            spans.append(
                AudioChunkSpan(
                    index=len(spans),
                    start_frame=start_frame,
                    num_frames=num_frames,
                    start_sec=start_frame / float(SAMPLE_RATE),
                    duration_sec=num_frames / float(SAMPLE_RATE),
                )
            )
        cur_win = max(cur_win + 1, next_win)

    return total_duration_sec, spans
