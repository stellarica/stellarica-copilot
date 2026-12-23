"""Batch jobs: transcribe an uploaded recording, then write notes, cues, entities and a recap."""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
import signal
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Callable

from .audio import pcm_to_wav_bytes
from .config import (
    DEFAULT_MODEL,
    DEFAULT_RECAP_MODEL,
    DEFAULT_WHISPER_MODEL,
    is_hallucination,
    resolve_whisper_url,
)
from .llm_agy import AgyClient, AgyUpstreamError, resolve_agy_bin
from .media import (
    MAX_CHUNK_SECONDS,
    AudioValidationError,
    format_hms,
    plan_silence_aware_chunks,
)
from .transcribe import TranscriptionCancelled, transcode_to_wav
from .whisper_client import WhisperServerManager, WhisperUpstreamError

DEFAULT_ANALYSIS_BATCH_LINES = 6
DEFAULT_ANALYSIS_BATCH_CHARS = 8000
MAX_ROLLING_SUMMARY_CHARS = 4000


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

    def cancel(self) -> None:
        self.cancel_event.set()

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
    work_dir = Path(tempfile.mkdtemp(prefix="stellarica-copilot-batch-"))
    transcoded_wav = work_dir / "transcoded_16k_mono.wav"

    def check_cancelled() -> None:
        if job.cancel_event.is_set():
            raise TranscriptionCancelled("Audio analysis job cancelled")

    try:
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

        transcode_to_wav(source_path, transcoded_wav, job.cancel_event)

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
    except TranscriptionCancelled:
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
        shutil.rmtree(work_dir, ignore_errors=True)
        if delete_source:
            try:
                source_path.unlink(missing_ok=True)
            except OSError:
                pass
        job.done_event.set()


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Streaming JSONL batch audio runner for the copilot."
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
