"""Audio file in, timestamped segments out. No LLM involved.

`batch_audio` builds notes and recaps on the same decoding and chunking; copilot-companion uses
`transcribe_file` as it is.
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from pathlib import Path

from .audio import pcm_to_wav_bytes
from .config import CHANNELS, SAMPLE_RATE, is_hallucination
from .media import (
    MAX_CHUNK_SECONDS,
    AudioValidationError,
    plan_silence_aware_chunks,
    probe_audio_file,
    resolve_ffmpeg_bin,
)
from .whisper_client import WhisperServerManager


class TranscriptionCancelled(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclasses.dataclass(frozen=True)
class Transcript:
    duration_sec: float
    language: str
    segments: list[Segment]


def transcode_to_wav(source: Path, dest: Path, cancel: threading.Event | None = None) -> None:
    """Decode any accepted audio file to the 16 kHz mono WAV that whisper wants."""
    cmd = [
        resolve_ffmpeg_bin(), "-v", "error", "-nostdin", "-y", "-i", str(source), "-vn",
        "-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dest),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace"
    )
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise TranscriptionCancelled("cancelled")
            try:
                _, stderr = proc.communicate(timeout=0.08)
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    if proc.returncode != 0 or not dest.is_file():
        raise AudioValidationError(
            f"Audio transcoding failed: {stderr.strip() or f'ffmpeg exited with code {proc.returncode}'}"
        )


def transcribe_file(
    source: Path,
    whisper: WhisperServerManager,
    *,
    language: str = "auto",
    cancel: threading.Event | None = None,
    on_progress: Callable[[float, float, list[Segment]], None] | None = None,
    max_chunk_sec: float = MAX_CHUNK_SECONDS,
) -> Transcript:
    """Transcribe one file. `source` is left alone; the decoded copy is always deleted.

    `on_progress(done_sec, duration_sec, new_segments)` runs once after decoding and once per chunk.
    """
    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise TranscriptionCancelled("cancelled")

    probe_audio_file(source)
    segments: list[Segment] = []
    detected = ""
    work = Path(tempfile.mkdtemp(prefix="stellarica-copilot-"))  # mkdtemp is private (0700)
    try:
        wav = work / "audio.wav"
        transcode_to_wav(source, wav, cancel)
        duration, chunks = plan_silence_aware_chunks(wav, max_chunk_sec=max_chunk_sec)
        if on_progress:
            on_progress(0.0, duration, [])
        with wave.open(str(wav), "rb") as reader:
            for span in chunks:
                check()
                reader.setpos(span.start_frame)
                chunk = pcm_to_wav_bytes(reader.readframes(span.num_frames))
                found, chunk_language = whisper.transcribe_segments(chunk, language=language)
                check()
                detected = detected or chunk_language
                end = span.start_sec + span.duration_sec
                new = [
                    Segment(round(min(span.start_sec + start, end), 2), round(min(span.start_sec + stop, end), 2), text)
                    for start, stop, text in found
                    if not is_hallucination(text)
                ]
                segments += new
                if on_progress:
                    on_progress(end, duration, new)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return Transcript(round(duration, 2), detected or ("" if language == "auto" else language), segments)
