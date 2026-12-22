"""Chunked batch audio validation, ffmpeg transcoding, silence-aware splitting, and agy analysis."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

from .audio import pcm_to_wav_bytes, rms_s16le
from .config import (
    CHANNELS,
    DEFAULT_MODEL,
    DEFAULT_RECAP_MODEL,
    DEFAULT_WHISPER_MODEL,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    is_hallucination,
    resolve_whisper_url,
)
from .llm_agy import AgyClient, AgyUpstreamError, resolve_agy_bin
from .whisper_client import WhisperServerManager, WhisperUpstreamError

MAX_CHUNK_SECONDS = 90.0
DEFAULT_SILENCE_RMS_THRESHOLD = 250.0
DEFAULT_ANALYSIS_BATCH_LINES = 6
DEFAULT_ANALYSIS_BATCH_CHARS = 8000
MAX_ROLLING_SUMMARY_CHARS = 4000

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


class BatchJobCancelledError(RuntimeError):
    """Raised internally when a batch audio job is cancelled."""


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


def group_transcript_batches(
    lines: list[str],
    *,
    max_lines: int = DEFAULT_ANALYSIS_BATCH_LINES,
    max_chars: int = DEFAULT_ANALYSIS_BATCH_CHARS,
) -> list[list[str]]:
    """Group timestamped transcript lines into bounded batches for LLM analysis."""
    batches: list[list[str]] = []
    current: list[str] = []
    current_chars = 0

    for line in lines:
        trimmed = line.strip()
        if not trimmed:
            continue
        add_len = len(trimmed) + (1 if current else 0)
        if current and (len(current) >= max_lines or (current_chars + add_len) > max_chars):
            batches.append(current)
            current = [trimmed]
            current_chars = len(trimmed)
        else:
            current.append(trimmed)
            current_chars += add_len

    if current:
        batches.append(current)
    return batches


def merge_analysis_into_lists(
    notes_list: list[str],
    cues_list: list[dict[str, Any]],
    entities_list: list[dict[str, Any]],
    profile: dict[str, Any],
    analysis: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge structured {notes, cues, entities} into session lists with case-insensitive deduplication."""
    if analysis.get("notes"):
        for ln in str(analysis["notes"]).splitlines():
            if ln.strip() and ln not in notes_list:
                notes_list.append(ln)

    default_cue_title = f"{profile.get('name', 'Copilot')} Cue"
    for raw_cue in analysis.get("cues") or []:
        if not isinstance(raw_cue, dict):
            continue
        text = str(raw_cue.get("text") or "").strip()
        if not text:
            continue
        title = str(raw_cue.get("title") or default_cue_title).strip() or default_cue_title
        category = str(raw_cue.get("category") or "cue").strip() or "cue"
        if any(
            ex["title"].strip().lower() == title.lower()
            and ex["text"].strip().lower() == text.lower()
            for ex in cues_list
        ):
            continue
        cues_list.append(
            {
                "id": f"cue_{len(cues_list) + 1}",
                "category": category,
                "title": title,
                "text": text,
                "pinned": False,
            }
        )

    default_etype = (profile.get("entityTypes") or ["Concept"])[0]
    for raw_ent in analysis.get("entities") or []:
        if not isinstance(raw_ent, dict):
            continue
        name = str(raw_ent.get("name") or "").strip()
        if not name:
            continue
        etype = str(raw_ent.get("type") or default_etype).strip() or default_etype
        aliases = [
            str(a).strip()
            for a in (raw_ent.get("aliases") or [])
            if str(a).strip()
        ]
        summary = str(raw_ent.get("summary") or "").strip()
        incoming_keys = {name.lower()} | {a.lower() for a in aliases}
        matched_ent: dict[str, Any] | None = None
        for ex in entities_list:
            ex_keys = {ex["name"].strip().lower()} | {
                str(a).strip().lower() for a in ex.get("aliases", [])
            }
            if incoming_keys & ex_keys:
                matched_ent = ex
                break
        if matched_ent is not None:
            existing_aliases = list(matched_ent.get("aliases") or [])
            existing_keys = {matched_ent["name"].strip().lower()} | {
                a.strip().lower() for a in existing_aliases
            }
            for candidate_alias in [name, *aliases]:
                if candidate_alias.lower() not in existing_keys:
                    existing_aliases.append(candidate_alias)
                    existing_keys.add(candidate_alias.lower())
            matched_ent["aliases"] = existing_aliases
            if not matched_ent.get("summary") and summary:
                matched_ent["summary"] = summary
        else:
            entities_list.append(
                {
                    "id": f"ent_{len(entities_list) + 1}",
                    "name": name,
                    "type": etype,
                    "aliases": aliases,
                    "summary": summary,
                }
            )

    md = "\n".join(notes_list) or "- (no transcript yet)"
    return md, list(cues_list), list(entities_list)


def update_rolling_summary(previous: str, analysis: dict[str, Any]) -> str:
    candidate = str(analysis.get("rollingSummary") or "").strip()
    if candidate:
        return candidate[-MAX_ROLLING_SUMMARY_CHARS:]
    notes = str(analysis.get("notes") or "").strip()
    if not notes:
        return previous
    combined = f"{previous}\n{notes}".strip() if previous else notes
    return combined[-MAX_ROLLING_SUMMARY_CHARS:]


class BatchAudioJob:
    """Lifecycle and progress tracker for an asynchronous chunked batch audio job."""

    def __init__(
        self,
        *,
        job_id: str,
        session_id: str,
        filename: str = "audio",
        duration_sec: float = 0.0,
    ) -> None:
        self.job_id = job_id
        self.session_id = session_id
        self.filename = filename
        self.status = "running"
        self.stage = "decoding"
        self.percent = 0
        self.chunk_index = 0
        self.total_chunks = 0
        self.duration_sec = duration_sec
        self.error: str | None = None
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()
        self._lock = threading.RLock()
        self._active_proc: subprocess.Popen[Any] | None = None

    def set_active_proc(self, proc: subprocess.Popen[Any] | None) -> None:
        with self._lock:
            self._active_proc = proc

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def update_progress(
        self,
        *,
        stage: str,
        percent: int,
        chunk_index: int,
        total_chunks: int,
        status: str | None = None,
        duration_sec: float | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.stage = stage
            self.percent = max(0, min(100, int(percent)))
            self.chunk_index = max(0, int(chunk_index))
            self.total_chunks = max(0, int(total_chunks))
            if status is not None:
                self.status = status
            if duration_sec is not None:
                self.duration_sec = round(float(duration_sec), 3)
            if error is not None:
                self.error = error
            return self.to_dict()

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            payload: dict[str, Any] = {
                "jobId": self.job_id,
                "sessionId": self.session_id,
                "stage": self.stage,
                "status": self.status,
                "percent": self.percent,
                "chunkIndex": self.chunk_index,
                "totalChunks": self.total_chunks,
                "filename": self.filename,
                "durationSec": self.duration_sec,
            }
            if self.error:
                payload["error"] = self.error
            return payload


def execute_batch_audio_job(
    *,
    job: BatchAudioJob,
    source_path: Path,
    whisper_client: WhisperServerManager,
    agy_client: AgyClient,
    profile: dict[str, Any],
    language: str = "auto",
    context_text: str = "",
    max_chunk_sec: float = MAX_CHUNK_SECONDS,
    delete_source: bool = True,
    on_progress: Callable[[dict[str, Any]], None],
    on_transcript: Callable[[dict[str, Any]], None],
    on_analysis: Callable[[dict[str, Any]], list[str]],
    on_recap: Callable[[str], None],
    on_error: Callable[[dict[str, Any]], None],
) -> None:
    """
    Transcode audio to 16 kHz mono WAV, split into <=90s silence-aware chunks,
    transcribe sequentially with [HH:MM:SS] offsets, batch-analyze with rolling summary,
    generate final recap with recapModel, and guarantee temp cleanup in finally:.
    """
    work_dir = Path(tempfile.mkdtemp(prefix="adstratica-copilot-batch-"))
    transcoded_wav = work_dir / "transcoded_16k_mono.wav"

    def check_cancelled() -> None:
        if job.cancel_event.is_set():
            raise BatchJobCancelledError("Audio analysis job cancelled")

    try:
        os.chmod(work_dir, 0o700)
        on_progress(
            job.update_progress(
                stage="decoding",
                percent=2,
                chunk_index=0,
                total_chunks=0,
                status="running",
            )
        )
        check_cancelled()

        ffmpeg_bin = resolve_ffmpeg_bin()
        transcode_cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(source_path),
            "-vn",
            "-ac",
            str(CHANNELS),
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(transcoded_wav),
        ]
        proc = subprocess.Popen(
            transcode_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        job.set_active_proc(proc)
        stderr_out = ""
        try:
            while True:
                if job.cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    raise BatchJobCancelledError("Audio analysis job cancelled")
                try:
                    _, stderr_out = proc.communicate(timeout=0.08)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            job.set_active_proc(None)
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=1.0)

        if proc.returncode != 0 or not transcoded_wav.is_file():
            detail = stderr_out.strip() or f"ffmpeg exited with code {proc.returncode}"
            raise AudioValidationError(f"Audio transcoding failed: {detail}")

        # Delete raw uploaded input immediately once transcoded WAV is ready
        if delete_source and source_path.exists():
            source_path.unlink(missing_ok=True)

        check_cancelled()
        duration_sec, chunks = plan_silence_aware_chunks(
            transcoded_wav,
            max_chunk_sec=max_chunk_sec,
        )
        total_chunks = len(chunks)
        on_progress(
            job.update_progress(
                stage="decoding",
                percent=10,
                chunk_index=0,
                total_chunks=total_chunks,
                duration_sec=duration_sec,
            )
        )

        transcript_lines: list[str] = []
        if total_chunks > 0:
            with wave.open(str(transcoded_wav), "rb") as wf:
                for idx, span in enumerate(chunks, start=1):
                    check_cancelled()
                    on_progress(
                        job.update_progress(
                            stage="transcribing",
                            percent=10 + int(55 * (idx - 1) / total_chunks),
                            chunk_index=idx,
                            total_chunks=total_chunks,
                        )
                    )
                    wf.setpos(span.start_frame)
                    pcm = wf.readframes(span.num_frames)
                    wav_bytes = pcm_to_wav_bytes(pcm)
                    raw_text = whisper_client.transcribe_wav(wav_bytes, language=language)
                    check_cancelled()

                    if raw_text and not is_hallucination(raw_text):
                        hms = format_hms(span.start_sec)
                        line = f"[{hms}] {raw_text.strip()}"
                        transcript_lines.append(line)
                        on_transcript(
                            {
                                "text": line,
                                "timestamp": hms,
                                "offsetSec": round(span.start_sec, 2),
                                "durationSec": round(span.duration_sec, 2),
                                "chunkIndex": idx,
                                "totalChunks": total_chunks,
                                "jobId": job.job_id,
                            }
                        )

                    on_progress(
                        job.update_progress(
                            stage="transcribing",
                            percent=10 + int(55 * idx / total_chunks),
                            chunk_index=idx,
                            total_chunks=total_chunks,
                        )
                    )
        else:
            on_progress(
                job.update_progress(
                    stage="transcribing",
                    percent=65,
                    chunk_index=0,
                    total_chunks=0,
                )
            )

        # Transcoding & chunk transcription finished: remove transcoded WAV & work_dir right away
        transcoded_wav.unlink(missing_ok=True)
        shutil.rmtree(work_dir, ignore_errors=True)
        check_cancelled()

        rolling_summary = ""
        accumulated_notes: list[str] = []
        batches = group_transcript_batches(transcript_lines)

        if batches:
            num_batches = len(batches)
            for b_idx, batch_lines in enumerate(batches, start=1):
                check_cancelled()
                on_progress(
                    job.update_progress(
                        stage="analyzing",
                        percent=65 + int(23 * (b_idx - 1) / num_batches),
                        chunk_index=total_chunks,
                        total_chunks=total_chunks,
                    )
                )
                analysis = agy_client.analyze_batch(
                    profile=profile,
                    lines=batch_lines,
                    context_text=context_text,
                    rolling_summary=rolling_summary,
                    resume=False,
                    cancel_event=job.cancel_event,
                )
                check_cancelled()
                rolling_summary = update_rolling_summary(rolling_summary, analysis)
                accumulated_notes = on_analysis(analysis)
                on_progress(
                    job.update_progress(
                        stage="analyzing",
                        percent=65 + int(23 * b_idx / num_batches),
                        chunk_index=total_chunks,
                        total_chunks=total_chunks,
                    )
                )
        else:
            on_progress(
                job.update_progress(
                    stage="analyzing",
                    percent=88,
                    chunk_index=total_chunks,
                    total_chunks=total_chunks,
                )
            )

        check_cancelled()
        on_progress(
            job.update_progress(
                stage="recapping",
                percent=90,
                chunk_index=total_chunks,
                total_chunks=total_chunks,
            )
        )

        if transcript_lines:
            recap_md = agy_client.generate_recap(
                profile=profile,
                transcript_lines=transcript_lines,
                notes_lines=accumulated_notes,
                context_text=context_text,
                rolling_summary=rolling_summary,
                resume=False,
                cancel_event=job.cancel_event,
            )
            check_cancelled()
            on_recap(recap_md)

        on_progress(
            job.update_progress(
                stage="done",
                status="done",
                percent=100,
                chunk_index=total_chunks,
                total_chunks=total_chunks,
            )
        )
    except BatchJobCancelledError:
        on_progress(
            job.update_progress(
                stage=job.stage,
                status="cancelled",
                percent=job.percent,
                chunk_index=job.chunk_index,
                total_chunks=job.total_chunks,
            )
        )
    except AgyUpstreamError as exc:
        if job.cancel_event.is_set() or exc.status_code == 499:
            on_progress(
                job.update_progress(
                    stage=job.stage,
                    status="cancelled",
                    percent=job.percent,
                    chunk_index=job.chunk_index,
                    total_chunks=job.total_chunks,
                )
            )
        else:
            job.update_progress(
                stage=job.stage,
                status="failed",
                percent=job.percent,
                chunk_index=job.chunk_index,
                total_chunks=job.total_chunks,
                error=exc.message,
            )
            on_error(
                {
                    "message": exc.message,
                    "statusCode": exc.status_code,
                    "stage": job.stage,
                    "jobId": job.job_id,
                }
            )
    except WhisperUpstreamError as exc:
        if job.cancel_event.is_set():
            on_progress(
                job.update_progress(
                    stage=job.stage,
                    status="cancelled",
                    percent=job.percent,
                    chunk_index=job.chunk_index,
                    total_chunks=job.total_chunks,
                )
            )
        else:
            job.update_progress(
                stage=job.stage,
                status="failed",
                percent=job.percent,
                chunk_index=job.chunk_index,
                total_chunks=job.total_chunks,
                error=exc.message,
            )
            on_error(
                {
                    "message": exc.message,
                    "statusCode": exc.status_code,
                    "stage": job.stage,
                    "jobId": job.job_id,
                }
            )
    except AudioValidationError as exc:
        job.update_progress(
            stage=job.stage,
            status="failed",
            percent=job.percent,
            chunk_index=job.chunk_index,
            total_chunks=job.total_chunks,
            error=exc.message,
        )
        on_error(
            {
                "message": exc.message,
                "statusCode": exc.status_code,
                "stage": job.stage,
                "jobId": job.job_id,
            }
        )
    except Exception as exc:
        msg = str(exc) or "Unexpected batch audio processing error"
        job.update_progress(
            stage=job.stage,
            status="failed",
            percent=job.percent,
            chunk_index=job.chunk_index,
            total_chunks=job.total_chunks,
            error=msg,
        )
        on_error(
            {
                "message": msg,
                "statusCode": 500,
                "stage": job.stage,
                "jobId": job.job_id,
            }
        )
    finally:
        job.set_active_proc(None)
        shutil.rmtree(work_dir, ignore_errors=True)
        if delete_source:
            try:
                source_path.unlink(missing_ok=True)
            except OSError:
                pass
        job.done_event.set()


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Streaming JSONL batch audio runner for Adstratica Copilot."
    )
    parser.add_argument("--input", required=True, help="Path to temporary audio file")
    parser.add_argument("--job-id", default="", help="Job ID")
    parser.add_argument("--session-id", default="", help="Session ID")
    parser.add_argument("--filename", default="audio", help="Original filename")
    parser.add_argument("--language", default="auto", help="Whisper language")
    parser.add_argument("--profile-json", required=True, help="Serialized profile JSON")
    parser.add_argument("--context-file", default="", help="Optional path to temporary context text file")
    parser.add_argument("--delete-context-file", action="store_true")
    parser.add_argument("--delete-input", action="store_true")
    parser.add_argument("--max-chunk-sec", type=float, default=MAX_CHUNK_SECONDS)
    parser.add_argument("--whisper-url", default="")
    parser.add_argument("--whisper-model", default=str(DEFAULT_WHISPER_MODEL))
    parser.add_argument("--agy-bin", default="")
    args = parser.parse_args(argv)

    source_path = Path(args.input)
    ctx_path = Path(args.context_file) if args.context_file else None
    context_text = ""
    if ctx_path and ctx_path.is_file():
        context_text = ctx_path.read_text(encoding="utf-8", errors="replace")
        if args.delete_context_file:
            ctx_path.unlink(missing_ok=True)

    profile = json.loads(args.profile_json)
    job_id = args.job_id or f"job_{secrets.token_hex(6)}"
    session_id = args.session_id or f"sess_{secrets.token_hex(6)}"

    out_lock = threading.Lock()

    def emit_jsonl(event_name: str, data: dict[str, Any]) -> None:
        line = json.dumps({"event": event_name, "data": data}, ensure_ascii=False)
        with out_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    job = BatchAudioJob(
        job_id=job_id,
        session_id=session_id,
        filename=args.filename,
    )

    def handle_stop(_signum: int, _frame: Any) -> None:
        job.cancel()

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    whisper_mgr = WhisperServerManager(
        model_path=Path(args.whisper_model).expanduser(),
        language=args.language,
        external_url=resolve_whisper_url(args.whisper_url or None),
    )
    agy_bin = resolve_agy_bin(args.agy_bin if args.agy_bin else None)
    agy_client = AgyClient(
        agy_bin=agy_bin,
        model=str(profile.get("defaultModel") or DEFAULT_MODEL),
        recap_model=str(profile.get("recapModel") or DEFAULT_RECAP_MODEL),
    )

    notes_acc: list[str] = []
    cues_acc: list[dict[str, Any]] = []
    entities_acc: list[dict[str, Any]] = []

    def handle_analysis(analysis: dict[str, Any]) -> list[str]:
        md, cues_out, ents_out = merge_analysis_into_lists(
            notes_acc, cues_acc, entities_acc, profile, analysis
        )
        emit_jsonl("notes", {"markdown": md, "flushed": True, "jobId": job.job_id})
        if cues_out:
            emit_jsonl("cues", {"cues": cues_out, "jobId": job.job_id})
        if ents_out:
            emit_jsonl("entities", {"entities": ents_out, "jobId": job.job_id})
        return list(notes_acc)

    try:
        execute_batch_audio_job(
            job=job,
            source_path=source_path,
            whisper_client=whisper_mgr,
            agy_client=agy_client,
            profile=profile,
            language=args.language,
            context_text=context_text,
            max_chunk_sec=args.max_chunk_sec,
            delete_source=bool(args.delete_input),
            on_progress=lambda p: emit_jsonl("progress", p),
            on_transcript=lambda t: emit_jsonl("transcript", t),
            on_analysis=handle_analysis,
            on_recap=lambda r: emit_jsonl("recap", {"markdown": r, "jobId": job.job_id}),
            on_error=lambda e: emit_jsonl("error", e),
        )
    finally:
        whisper_mgr.stop()
        if args.delete_context_file and ctx_path is not None:
            ctx_path.unlink(missing_ok=True)
        if args.delete_input:
            source_path.unlink(missing_ok=True)

    return 0 if job.status in ("done", "cancelled") else 1


if __name__ == "__main__":
    sys.exit(_cli_main())
