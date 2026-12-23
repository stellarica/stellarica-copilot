"""Authenticated 127.0.0.1 REST/SSE HTTP daemon for the live audio copilot."""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
import queue
import secrets
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__
from .audio import (
    AudioCaptureWorker,
    PipeWireLinker,
    extract_pcm_payload,
    pcm_to_wav_bytes,
    rms_s16le,
)
from .batch_audio import (
    BatchAudioJob,
    execute_batch_audio_job,
    merge_analysis_into_lists,
)
from .config import (
    CHANNELS,
    DEFAULT_APP_PATTERNS,
    DEFAULT_DAEMON_HOST,
    DEFAULT_DAEMON_PORT,
    DEFAULT_VAD_THRESHOLD,
    DEFAULT_WHISPER_MODEL,
    DISCORD_NODE_NAME,
    QUEUE_MAXSIZE,
    SAMPLE_RATE,
    env,
    is_hallucination,
    resolve_daemon_host,
    resolve_daemon_port,
    resolve_whisper_url,
)
from .events import EventHub, sse_frame
from .llm_agy import AgyClient, AgyUpstreamError, resolve_claude_bin
from .llm_cli import Cancelled, LLMError, StreamingClient
from .media import MAX_CHUNK_SECONDS, AudioProbeInfo, AudioValidationError, probe_audio_file
from .profiles import ProfileError, ProfileStore
from .token_auth import ensure_token, verify_bearer_header
from .whisper_client import WhisperServerManager, WhisperUpstreamError

MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024
MAX_BATCH_AUDIO_UPLOAD_BYTES = 500 * 1024 * 1024


def streaming_client() -> StreamingClient:
    claude_model = (env("CLAUDE_MODEL") or "").strip()
    return StreamingClient(
        ("agy", "claude") if resolve_claude_bin() else ("agy",),
        {"claude": claude_model} if claude_model else {},
    )


class BadRequestError(ValueError):
    """Raised on malformed HTTP framing, headers, or request parameters."""


class _DaemonCapturePrinter:
    def __init__(self, state: "CopilotDaemonState", sess: "DaemonSession") -> None:
        self._state = state
        self._sess = sess

    def print_line(self, msg: str) -> None:
        if "Error:" in msg:
            self._state.emit(self._sess, "error", {"message": msg, "statusCode": 502})


@dataclasses.dataclass
class _AudioQueueItem:
    wav_bytes: bytes
    rms: float
    language: str
    done: threading.Event = dataclasses.field(default_factory=threading.Event)
    status_code: int = 200
    payload: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class DaemonSession:
    session_id: str
    profile_id: str
    language: str = "auto"
    title: str = ""
    status: str = "active"
    audio_source: str = "client_stream"
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    context_text: str = ""
    transcripts: list[str] = dataclasses.field(default_factory=list)
    pending_lines: list[str] = dataclasses.field(default_factory=list)
    notes: list[str] = dataclasses.field(default_factory=list)
    recap_markdown: str = ""
    cues: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    entities: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    jobs: dict[str, BatchAudioJob] = dataclasses.field(default_factory=dict)
    hub: EventHub = dataclasses.field(default_factory=EventHub)
    agy_client: AgyClient = dataclasses.field(default_factory=AgyClient)
    live_client: StreamingClient = dataclasses.field(default_factory=streaming_client)
    audio_deque: collections.deque[_AudioQueueItem] = dataclasses.field(
        default_factory=lambda: collections.deque(maxlen=QUEUE_MAXSIZE)
    )
    audio_cond: threading.Condition = dataclasses.field(default_factory=threading.Condition)
    worker_started: bool = False
    capture_stop_event: threading.Event | None = None
    capture_workers: list[AudioCaptureWorker] = dataclasses.field(default_factory=list)
    capture_linker: PipeWireLinker | None = None
    stop_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)


class CopilotDaemonState:
    def __init__(
        self,
        *,
        token: str,
        token_path: Path,
        whisper_client: WhisperServerManager,
        profile_store: ProfileStore,
    ) -> None:
        self.lock = threading.RLock()
        self.token = token
        self.token_path = token_path
        self.whisper_client = whisper_client
        self.profile_store = profile_store
        self.sessions: dict[str, DaemonSession] = {}
        self.audio_files_written = 0  # Strict invariant: 0 in daemon/streaming mode

    def emit(self, sess: DaemonSession, event_name: str, data: Any) -> None:
        sess.hub.emit(event_name, data)

    def ensure_worker(self, sess: DaemonSession) -> None:
        with self.lock:
            if sess.worker_started:
                return
            sess.worker_started = True
        t = threading.Thread(target=self._session_audio_worker, args=(sess,), daemon=True)
        t.start()

    def _session_audio_worker(self, sess: DaemonSession) -> None:
        while True:
            with sess.audio_cond:
                while not sess.audio_deque and sess.status == "active":
                    sess.audio_cond.wait(timeout=0.5)
                if not sess.audio_deque and sess.status != "active":
                    break
                item = sess.audio_deque.popleft()

            try:
                transcript_text = self.whisper_client.transcribe_wav(
                    item.wav_bytes, language=item.language
                )
            except WhisperUpstreamError as exc:
                self.emit(sess, "error", {"message": exc.message, "statusCode": exc.status_code})
                item.status_code = 502
                item.payload = {"error": exc.message}
                item.done.set()
                continue
            except Exception as exc:
                self.emit(sess, "error", {"message": str(exc)})
                item.status_code = 502
                item.payload = {"error": str(exc)}
                item.done.set()
                continue

            if is_hallucination(transcript_text):
                item.status_code = 202
                item.payload = {
                    "accepted": True,
                    "vadTriggered": True,
                    "hallucinationDropped": True,
                    "rms": round(item.rms, 2),
                    "audioFilesWritten": self.audio_files_written,
                }
                item.done.set()
                continue

            with self.lock:
                sess.transcripts.append(transcript_text)
                sess.pending_lines.append(transcript_text)

            self.emit(sess, "transcript", {"text": transcript_text, "rms": round(item.rms, 2)})

            item.status_code = 200
            item.payload = {
                "accepted": True,
                "vadTriggered": True,
                "transcript": transcript_text,
                "rms": round(item.rms, 2),
                "audioFilesWritten": self.audio_files_written,
            }
            item.done.set()

    def enqueue_audio(self, sess: DaemonSession, wav_bytes: bytes, rms: float) -> _AudioQueueItem:
        item = _AudioQueueItem(wav_bytes=wav_bytes, rms=rms, language=sess.language)
        dropped: _AudioQueueItem | None = None
        with sess.audio_cond:
            if sess.status != "active":
                item.status_code = 409
                item.payload = {"error": "Session is not active"}
                item.done.set()
                return item
            self.ensure_worker(sess)
            if len(sess.audio_deque) >= QUEUE_MAXSIZE:
                dropped = sess.audio_deque.popleft()
            sess.audio_deque.append(item)
            sess.audio_cond.notify()
        if dropped is not None:
            dropped.status_code = 202
            dropped.payload = {
                "accepted": True,
                "vadTriggered": True,
                "dropped": True,
                "audioFilesWritten": self.audio_files_written,
            }
            dropped.done.set()
        return item

    def start_batch_audio_job(
        self,
        sess: DaemonSession,
        *,
        source_path: Path,
        filename: str = "audio",
        delete_source: bool = True,
        max_chunk_sec: float = MAX_CHUNK_SECONDS,
        job_id: str | None = None,
    ) -> tuple[BatchAudioJob, AudioProbeInfo]:
        with self.lock:
            if sess.status != "active":
                if delete_source:
                    source_path.unlink(missing_ok=True)
                raise BadRequestError("Session is not active")
            profile = self.profile_store.get_profile(sess.profile_id) or {}
            ctx_text = sess.context_text
            lang = sess.language

        try:
            probe = probe_audio_file(source_path)
        except Exception:
            if delete_source:
                source_path.unlink(missing_ok=True)
            raise

        jid = (job_id or "").strip() or f"job_{secrets.token_hex(6)}"
        job = BatchAudioJob(
            job_id=jid,
            session_id=sess.session_id,
            filename=filename,
            duration_sec=probe.duration_sec,
        )
        with self.lock:
            sess.jobs[jid] = job

        def handle_transcript(t_payload: dict[str, Any]) -> None:
            line = str(t_payload.get("text") or "").strip()
            if line:
                with self.lock:
                    sess.transcripts.append(line)
            self.emit(sess, "transcript", t_payload)

        def handle_analysis(analysis: dict[str, Any]) -> list[str]:
            with self.lock:
                md, cues_out, ents_out = merge_analysis_into_lists(
                    sess.notes, sess.cues, sess.entities, profile, analysis
                )
                notes_copy = list(sess.notes)
            self.emit(sess, "notes", {"markdown": md, "flushed": True, "jobId": jid})
            if cues_out:
                self.emit(sess, "cues", {"cues": cues_out, "jobId": jid})
            if ents_out:
                self.emit(sess, "entities", {"entities": ents_out, "jobId": jid})
            return notes_copy

        def handle_recap(recap_md: str) -> None:
            with self.lock:
                sess.recap_markdown = recap_md
            self.emit(sess, "recap", {"markdown": recap_md, "jobId": jid})

        worker = threading.Thread(
            target=execute_batch_audio_job,
            kwargs={
                "job": job,
                "source_path": source_path,
                "whisper_client": self.whisper_client,
                "agy_client": sess.agy_client,
                "profile": profile,
                "language": lang,
                "context_text": ctx_text,
                "max_chunk_sec": max_chunk_sec,
                "delete_source": delete_source,
                "on_progress": lambda p: self.emit(sess, "progress", p),
                "on_transcript": handle_transcript,
                "on_analysis": handle_analysis,
                "on_recap": handle_recap,
                "on_error": lambda e: self.emit(sess, "error", e),
            },
            daemon=True,
        )
        worker.start()
        return job, probe

    def start_streaming_ask(
        self, sess: DaemonSession, question: str, profile: dict[str, Any], context_text: str, transcripts: list[str]
    ) -> str:
        """Answer over SSE: `ask_delta` events, then the usual `ask`. A newer question replaces this one."""
        ask_id = f"ask_{secrets.token_hex(6)}"
        system = (
            f"You are a concise live copilot ({profile.get('name')}). Do not invoke tools. "
            f"{profile.get('promptInstructions') or ''}"
        ).strip()
        recent = "\n".join(transcripts[-12:])
        message = "\n\n".join(filter(None, (
            f"Context:\n{context_text}" if context_text else "",
            f"Recent transcript:\n{recent}" if recent else "",
            f"Question: {question}",
        )))
        sess.live_client.models["agy"] = str(profile.get("defaultModel") or "")
        stream = sess.live_client.stream(message, system=system)

        def run() -> None:
            text = ""
            try:
                for kind, chunk in stream:
                    if kind == "delta":
                        text += chunk
                        self.emit(sess, "ask_delta", {"askId": ask_id, "delta": chunk})
                    elif kind == "reset":
                        text = ""
                        self.emit(sess, "ask_delta", {"askId": ask_id, "reset": True})
                    elif kind == "done":
                        text = text or chunk
                self.emit(sess, "ask", {"askId": ask_id, "question": question, "answer": text.strip()})
            except Cancelled:
                self.emit(sess, "ask", {"askId": ask_id, "question": question, "cancelled": True})
            except LLMError as exc:
                self.emit(sess, "error", {"askId": ask_id, "message": str(exc), "statusCode": 502})

        threading.Thread(target=run, name=ask_id, daemon=True).start()
        return ask_id

    def cancel_batch_job(self, sess: DaemonSession, job_id: str) -> BatchAudioJob | None:
        with self.lock:
            job = sess.jobs.get(job_id)
        if job is None:
            return None
        job.cancel()
        job.done_event.wait(timeout=2.5)
        return job

    def stop_session(self, sess: DaemonSession) -> None:
        with sess.stop_lock:
            already_stopped = sess.status == "stopped"
            with self.lock:
                active_jobs = list(sess.jobs.values())
            for job in active_jobs:
                job.cancel()
            sess.live_client.cancel()
            if sess.capture_stop_event is not None:
                sess.capture_stop_event.set()
            queued_items: list[_AudioQueueItem] = []
            with sess.audio_cond:
                sess.status = "stopped"
                while sess.audio_deque:
                    queued_items.append(sess.audio_deque.popleft())
                sess.audio_cond.notify_all()
            for q_item in queued_items:
                q_item.status_code = 409
                q_item.payload = {"error": "Session is not active"}
                q_item.done.set()
            for job in active_jobs:
                job.done_event.wait(timeout=2.5)
            for w in sess.capture_workers:
                w.stop_proc()
                w.join(timeout=2.0)
            if sess.capture_linker is not None:
                sess.capture_linker.join(timeout=2.0)
            if not already_stopped:
                self.emit(sess, "status", {"sessionId": sess.session_id, "status": "stopped"})
            sess.hub.close()

    def stop_all_sessions(self) -> None:
        with self.lock:
            sessions = list(self.sessions.values())
        for sess in sessions:
            self.stop_session(sess)


class _CopilotHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, addr: tuple[str, int], state: CopilotDaemonState) -> None:
        self.state = state
        super().__init__(addr, _CopilotHandler)


class _CopilotHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _authorized(self) -> bool:
        state: CopilotDaemonState = self.server.state  # type: ignore[attr-defined]
        return verify_bearer_header(self.headers.get("Authorization"), state.token)

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _read_body(self) -> bytes:
        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None or not raw_cl.strip():
            return b""
        try:
            cl = int(raw_cl.strip())
        except ValueError as exc:
            raise BadRequestError("Invalid Content-Length header") from exc
        if cl < 0:
            raise BadRequestError("Negative Content-Length header")
        if cl > MAX_REQUEST_BODY_BYTES:
            raise BadRequestError("Request body exceeds 64 MiB limit")
        return self.rfile.read(cl) if cl > 0 else b""

    def _stream_body_to_tempfile(self, suffix: str = ".upload") -> Path:
        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None or not raw_cl.strip():
            raise BadRequestError("Content-Length header is required for audio upload")
        try:
            cl = int(raw_cl.strip())
        except ValueError as exc:
            raise BadRequestError("Invalid Content-Length header") from exc
        if cl <= 0:
            raise BadRequestError("Empty audio upload payload")
        if cl > MAX_BATCH_AUDIO_UPLOAD_BYTES:
            raise ProfileError(413, "Audio upload exceeds 500 MiB limit")

        fd, raw_tmp = tempfile.mkstemp(prefix="stellarica-copilot-upload-", suffix=suffix)
        tmp_path = Path(raw_tmp)
        try:
            os.chmod(tmp_path, 0o600)
            remaining = cl
            with os.fdopen(fd, "wb") as out_f:
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        raise BadRequestError("Unexpected EOF while reading audio upload body")
                    out_f.write(chunk)
                    remaining -= len(chunk)
            return tmp_path
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _read_json(self) -> Any:
        raw = self._read_body()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        state: CopilotDaemonState = self.server.state  # type: ignore[attr-defined]
        path = urlparse(self.path).path.rstrip("/") or "/"

        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return

        try:
            if path == "/health" and method == "GET":
                with state.lock:
                    active_count = len([s for s in state.sessions.values() if s.status == "active"])
                self._send_json(
                    200,
                    {
                        "status": "OK",
                        "service": "stellarica-copilot",
                        "version": __version__,
                        "audioFilesWritten": state.audio_files_written,
                        "activeSessions": active_count,
                    },
                )
                return

            if path == "/profiles":
                if method == "GET":
                    self._send_json(200, {"profiles": state.profile_store.list_profiles()})
                    return
                if method == "POST":
                    body = self._read_json()
                    prof = state.profile_store.create_profile(body)
                    self._send_json(201, prof)
                    return

            segments = [unquote(s) for s in path.split("/") if s]
            if len(segments) == 2 and segments[0] == "profiles":
                pid = segments[1]
                if method == "PUT":
                    body = self._read_json()
                    prof = state.profile_store.update_profile(pid, body)
                    self._send_json(200, prof)
                    return
                if method == "DELETE":
                    state.profile_store.delete_profile(pid)
                    self._send_json(200, {"status": "deleted", "id": pid})
                    return

            if path == "/sessions":
                if method == "GET":
                    with state.lock:
                        sessions = [
                            {
                                "sessionId": s.session_id,
                                "profileId": s.profile_id,
                                "language": s.language,
                                "status": s.status,
                            }
                            for s in state.sessions.values()
                        ]
                    self._send_json(200, {"sessions": sessions})
                    return
                if method == "POST":
                    body = self._read_json()
                    if not isinstance(body, dict):
                        self._send_json(400, {"error": "Session payload must be JSON object"})
                        return
                    profile_id = str(body.get("profileId") or "ttrpg-session").strip()
                    if not state.profile_store.get_profile(profile_id):
                        self._send_json(404, {"error": f"Unknown profile '{profile_id}'"})
                        return
                    raw_vad = body.get("vadThreshold", DEFAULT_VAD_THRESHOLD)
                    if isinstance(raw_vad, bool):
                        raise BadRequestError("vadThreshold must be a number >= 0")
                    try:
                        vad_threshold = float(raw_vad)
                    except (TypeError, ValueError) as exc:
                        raise BadRequestError("vadThreshold must be a number >= 0") from exc
                    if not math.isfinite(vad_threshold) or vad_threshold < 0:
                        raise BadRequestError("vadThreshold must be a finite number >= 0")

                    raw_source = body.get("audioSource")
                    audio_source = (
                        str(raw_source).strip()
                        if raw_source is not None and str(raw_source).strip()
                        else "client_stream"
                    )
                    if audio_source not in {"client_stream", "pipewire_host", "file_upload"}:
                        raise BadRequestError(
                            "audioSource must be 'client_stream', 'pipewire_host', or 'file_upload'"
                        )

                    if audio_source == "pipewire_host" and not shutil.which("pw-record"):
                        self._send_json(
                            503,
                            {"error": "pw-record not found in PATH for pipewire_host capture"},
                        )
                        return

                    sid = f"sess_{secrets.token_hex(6)}"
                    sess = DaemonSession(
                        session_id=sid,
                        profile_id=profile_id,
                        language=str(body.get("language") or "auto"),
                        title=str(body.get("title") or ""),
                        audio_source=audio_source,
                        vad_threshold=vad_threshold,
                        context_text=str(body.get("contextText") or ""),
                    )

                    if audio_source == "pipewire_host":
                        stop_ev = threading.Event()
                        printer = _DaemonCapturePrinter(state, sess)

                        def on_pw_transcript(speaker: str, text: str) -> None:
                            line = f"[{speaker}] {text}"
                            with state.lock:
                                sess.transcripts.append(line)
                                sess.pending_lines.append(line)
                            state.emit(sess, "transcript", {"text": line, "speaker": speaker})

                        discord_props = (
                            f'{{ node.name="{DISCORD_NODE_NAME}" '
                            'node.description="Copilot Discord Capture" }'
                        )
                        discord_cmd = [
                            "pw-record",
                            "--target",
                            "0",
                            "--latency",
                            "100ms",
                            "-P",
                            discord_props,
                            "--rate",
                            str(SAMPLE_RATE),
                            "--channels",
                            str(CHANNELS),
                            "--format",
                            "s16",
                            "--raw",
                            "-",
                        ]
                        party_worker = AudioCaptureWorker(
                            speaker_label="Party",
                            pw_cmd=discord_cmd,
                            vad_threshold=vad_threshold,
                            whisper_client=state.whisper_client,
                            on_transcript=on_pw_transcript,
                            printer=printer,
                            stop_event=stop_ev,
                            wav_record_path=None,
                        )
                        workers = [party_worker]
                        if not bool(body.get("noMic")):
                            mic_cmd = [
                                "pw-record",
                                "--latency",
                                "100ms",
                                "--rate",
                                str(SAMPLE_RATE),
                                "--channels",
                                str(CHANNELS),
                                "--format",
                                "s16",
                                "--raw",
                                "-",
                            ]
                            mic_target = str(body.get("mic") or "").strip()
                            if mic_target:
                                mic_cmd = [mic_cmd[0], "--target", mic_target, *mic_cmd[1:]]
                            workers.append(
                                AudioCaptureWorker(
                                    speaker_label="Me",
                                    pw_cmd=mic_cmd,
                                    vad_threshold=vad_threshold,
                                    whisper_client=state.whisper_client,
                                    on_transcript=on_pw_transcript,
                                    printer=printer,
                                    stop_event=stop_ev,
                                    wav_record_path=None,
                                )
                            )
                        app_patterns = body.get("appPatterns")
                        patterns = (
                            [str(p) for p in app_patterns if str(p).strip()]
                            if isinstance(app_patterns, list)
                            else list(DEFAULT_APP_PATTERNS)
                        )
                        linker = PipeWireLinker(
                            patterns=patterns,
                            capture_node_name=DISCORD_NODE_NAME,
                            printer=printer,
                            stop_event=stop_ev,
                        )
                        sess.capture_stop_event = stop_ev
                        sess.capture_workers = workers
                        sess.capture_linker = linker

                    with state.lock:
                        state.sessions[sid] = sess
                    if sess.capture_workers:
                        for w in sess.capture_workers:
                            w.start()
                        if sess.capture_linker is not None:
                            sess.capture_linker.start()
                    state.emit(
                        sess,
                        "status",
                        {
                            "sessionId": sid,
                            "status": "active",
                            "profileId": profile_id,
                            "audioSource": audio_source,
                        },
                    )
                    self._send_json(
                        201,
                        {
                            "sessionId": sid,
                            "profileId": profile_id,
                            "language": sess.language,
                            "audioSource": audio_source,
                            "status": "active",
                        },
                    )
                    return

            if len(segments) == 3 and segments[0] == "sessions":
                sid = segments[1]
                action = segments[2]
                with state.lock:
                    sess = state.sessions.get(sid)
                if not sess:
                    self._send_json(404, {"error": f"Session '{sid}' not found"})
                    return

                if action == "events" and method == "GET":
                    self._handle_sse(sess)
                    return

                if action == "audio" and method == "POST":
                    raw = self._read_body()
                    with state.lock:
                        is_active = sess.status == "active"
                    if not is_active:
                        self._send_json(409, {"error": "Session is not active"})
                        return
                    try:
                        pcm = extract_pcm_payload(raw, self.headers.get("Content-Type") or "")
                    except (ValueError, json.JSONDecodeError) as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    if not pcm:
                        self._send_json(400, {"error": "Empty audio payload"})
                        return
                    rms = rms_s16le(pcm)
                    if rms < sess.vad_threshold:
                        self._send_json(
                            202,
                            {
                                "accepted": True,
                                "vadTriggered": False,
                                "rms": round(rms, 2),
                                "audioFilesWritten": state.audio_files_written,
                            },
                        )
                        return

                    wav_bytes = pcm_to_wav_bytes(pcm)
                    item = state.enqueue_audio(sess, wav_bytes, rms)
                    finished = item.done.wait(timeout=60.0)
                    if not finished:
                        self._send_json(202, {"accepted": True, "queued": True, "audioFilesWritten": 0})
                        return
                    self._send_json(item.status_code, item.payload)
                    return

                if action in {"batch-audio", "upload-audio"} and method == "POST":
                    with state.lock:
                        is_active = sess.status == "active"
                    if not is_active:
                        self._send_json(409, {"error": "Session is not active"})
                        return

                    parsed_url = urlparse(self.path)
                    qs = parse_qs(parsed_url.query)
                    ct = (self.headers.get("Content-Type") or "").lower()
                    temp_root = Path(tempfile.gettempdir()).resolve()

                    if "application/json" in ct:
                        body = self._read_json()
                        if not isinstance(body, dict):
                            raise BadRequestError("batch-audio JSON payload must be an object")
                        raw_fp = str(body.get("filePath") or "").strip()
                        if not raw_fp:
                            raise BadRequestError("filePath is required")
                        source_path = Path(raw_fp).resolve()
                        if not source_path.is_relative_to(temp_root):
                            raise BadRequestError("filePath must reside within system temp directory")
                        filename = str(body.get("filename") or source_path.name)
                        delete_source = bool(body.get("deleteSource", True))
                        raw_max_chunk = body.get("maxChunkSec", MAX_CHUNK_SECONDS)
                        try:
                            max_chunk_sec = float(raw_max_chunk)
                        except (TypeError, ValueError) as exc:
                            raise BadRequestError("maxChunkSec must be a positive number") from exc
                        if not math.isfinite(max_chunk_sec) or max_chunk_sec <= 0:
                            raise BadRequestError("maxChunkSec must be a finite number > 0")
                        req_job_id = str(body.get("jobId") or "").strip() or None
                    else:
                        filename = (qs.get("filename") or ["upload.audio"])[0]
                        raw_max_q = (qs.get("maxChunkSec") or [str(MAX_CHUNK_SECONDS)])[0]
                        try:
                            max_chunk_sec = float(raw_max_q)
                        except (TypeError, ValueError) as exc:
                            raise BadRequestError("maxChunkSec must be a positive number") from exc
                        if not math.isfinite(max_chunk_sec) or max_chunk_sec <= 0:
                            raise BadRequestError("maxChunkSec must be a finite number > 0")
                        req_job_id = (qs.get("jobId") or [""])[0].strip() or None
                        suffix = Path(filename).suffix or ".upload"
                        source_path = self._stream_body_to_tempfile(suffix=suffix)
                        delete_source = True

                    job, probe = state.start_batch_audio_job(
                        sess,
                        source_path=source_path,
                        filename=filename,
                        delete_source=delete_source,
                        max_chunk_sec=max_chunk_sec,
                        job_id=req_job_id,
                    )
                    self._send_json(
                        202,
                        {
                            "jobId": job.job_id,
                            "sessionId": sess.session_id,
                            "status": job.status,
                            "filename": filename,
                            "durationSec": probe.duration_sec,
                            "codecName": probe.codec_name,
                            "formatName": probe.format_name,
                        },
                    )
                    return

                if action == "flush" and method == "POST":
                    self._read_body()
                    with state.lock:
                        pending = list(sess.pending_lines)
                        sess.pending_lines.clear()
                        profile = state.profile_store.get_profile(sess.profile_id) or {}
                        ctx = sess.context_text
                    if pending:
                        try:
                            analysis = sess.agy_client.analyze_batch(
                                profile=profile,
                                lines=pending,
                                context_text=ctx,
                            )
                        except AgyUpstreamError as exc:
                            with state.lock:
                                sess.pending_lines = pending + sess.pending_lines
                            state.emit(
                                sess,
                                "error",
                                {"message": exc.message, "statusCode": exc.status_code},
                            )
                            self._send_json(exc.status_code, {"error": exc.message})
                            return

                        with state.lock:
                            md, cues_out, ents_out = merge_analysis_into_lists(
                                sess.notes, sess.cues, sess.entities, profile, analysis
                            )

                        state.emit(sess, "notes", {"markdown": md, "flushed": True})
                        if cues_out:
                            state.emit(sess, "cues", {"cues": cues_out})
                        if ents_out:
                            state.emit(sess, "entities", {"entities": ents_out})
                    else:
                        with state.lock:
                            md = "\n".join(sess.notes) or "- (no transcript yet)"
                            cues_out = list(sess.cues)
                            ents_out = list(sess.entities)
                        state.emit(sess, "notes", {"markdown": md, "flushed": True})
                    self._send_json(
                        200,
                        {"status": "flushed", "notes": md, "cues": cues_out, "entities": ents_out},
                    )
                    return

                if action == "ask" and method == "POST":
                    body = self._read_json()
                    question = str(body.get("question") or "").strip() if isinstance(body, dict) else ""
                    if not question:
                        self._send_json(400, {"error": "question is required"})
                        return
                    extra_ctx = str(body.get("contextText") or "").strip() if isinstance(body, dict) else ""
                    with state.lock:
                        profile = state.profile_store.get_profile(sess.profile_id) or {}
                        transcripts = list(sess.transcripts)
                        combined_ctx = "\n\n".join([c for c in (sess.context_text, extra_ctx) if c])
                        is_active = sess.status == "active"
                    if isinstance(body, dict) and body.get("stream") is True:
                        if not is_active:
                            self._send_json(409, {"error": "Session is not active"})
                            return
                        ask_id = state.start_streaming_ask(sess, question, profile, combined_ctx, transcripts)
                        self._send_json(202, {"askId": ask_id, "question": question})
                        return
                    try:
                        answer = sess.agy_client.ask(
                            question=question,
                            profile=profile,
                            context_text=combined_ctx,
                            transcript_lines=transcripts,
                        )
                    except AgyUpstreamError as exc:
                        state.emit(
                            sess,
                            "error",
                            {"message": exc.message, "statusCode": exc.status_code},
                        )
                        self._send_json(exc.status_code, {"error": exc.message})
                        return
                    state.emit(sess, "ask", {"question": question, "answer": answer})
                    self._send_json(200, {"question": question, "answer": answer})
                    return

                if action == "recap" and method == "POST":
                    self._read_body()
                    with state.lock:
                        profile = state.profile_store.get_profile(sess.profile_id) or {}
                        transcripts = list(sess.transcripts)
                        notes = list(sess.notes)
                        ctx = sess.context_text
                    try:
                        recap_md = sess.agy_client.generate_recap(
                            profile=profile,
                            transcript_lines=transcripts,
                            notes_lines=notes,
                            context_text=ctx,
                        )
                    except AgyUpstreamError as exc:
                        state.emit(
                            sess,
                            "error",
                            {"message": exc.message, "statusCode": exc.status_code},
                        )
                        self._send_json(exc.status_code, {"error": exc.message})
                        return
                    state.emit(sess, "recap", {"markdown": recap_md})
                    self._send_json(200, {"recap": recap_md, "recapMarkdown": recap_md})
                    return

                if action == "stop" and method == "POST":
                    self._read_body()
                    state.stop_session(sess)
                    self._send_json(200, {"sessionId": sid, "status": "stopped"})
                    return

            if len(segments) in (4, 5) and segments[0] == "sessions" and segments[2] == "jobs":
                sid = segments[1]
                jid = segments[3]
                with state.lock:
                    sess = state.sessions.get(sid)
                if not sess:
                    self._send_json(404, {"error": f"Session '{sid}' not found"})
                    return
                if len(segments) == 4 and method == "GET":
                    with state.lock:
                        job = sess.jobs.get(jid)
                    if not job:
                        self._send_json(404, {"error": f"Job '{jid}' not found"})
                        return
                    self._send_json(200, job.to_dict())
                    return
                if len(segments) == 5 and segments[4] == "cancel" and method == "POST":
                    self._read_body()
                    job = state.cancel_batch_job(sess, jid)
                    if not job:
                        self._send_json(404, {"error": f"Job '{jid}' not found"})
                        return
                    self._send_json(
                        200,
                        {
                            "jobId": job.job_id,
                            "sessionId": sess.session_id,
                            "status": job.status,
                            "cancelled": True,
                        },
                    )
                    return

            self._send_json(404, {"error": "Not found"})
        except AudioValidationError as exc:
            self._send_json(exc.status_code, {"error": exc.message})
        except BadRequestError as exc:
            self._send_json(400, {"error": str(exc)})
        except ProfileError as exc:
            self._send_json(exc.status_code, {"error": exc.message})
        except json.JSONDecodeError as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def _handle_sse(self, sess: DaemonSession) -> None:
        state: CopilotDaemonState = self.server.state  # type: ignore[attr-defined]
        with state.lock:
            q = sess.hub.subscribe()
            snapshot_transcripts = list(sess.transcripts)
            snapshot_notes = "\n".join(sess.notes)
            snapshot_recap = sess.recap_markdown
            snapshot_cues = list(sess.cues)
            snapshot_entities = list(sess.entities)
            latest_job = list(sess.jobs.values())[-1].to_dict() if sess.jobs else None

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            init_frame = f"event: status\ndata: {json.dumps({'sessionId': sess.session_id, 'status': sess.status})}\n\n"
            self.wfile.write(init_frame.encode("utf-8"))
            if latest_job is not None:
                p_frame = f"event: progress\ndata: {json.dumps(latest_job, ensure_ascii=False)}\n\n"
                self.wfile.write(p_frame.encode("utf-8"))
            if snapshot_transcripts:
                t_frame = f"event: transcript\ndata: {json.dumps({'text': snapshot_transcripts[-1]}, ensure_ascii=False)}\n\n"
                self.wfile.write(t_frame.encode("utf-8"))
            if snapshot_notes:
                n_frame = f"event: notes\ndata: {json.dumps({'markdown': snapshot_notes}, ensure_ascii=False)}\n\n"
                self.wfile.write(n_frame.encode("utf-8"))
            if snapshot_recap:
                r_frame = f"event: recap\ndata: {json.dumps({'markdown': snapshot_recap}, ensure_ascii=False)}\n\n"
                self.wfile.write(r_frame.encode("utf-8"))
            if snapshot_cues:
                c_frame = f"event: cues\ndata: {json.dumps({'cues': snapshot_cues}, ensure_ascii=False)}\n\n"
                self.wfile.write(c_frame.encode("utf-8"))
            if snapshot_entities:
                e_frame = f"event: entities\ndata: {json.dumps({'entities': snapshot_entities}, ensure_ascii=False)}\n\n"
                self.wfile.write(e_frame.encode("utf-8"))
            self.wfile.flush()

            while True:
                try:
                    item = q.get(timeout=0.5)
                except queue.Empty:
                    if sess.status == "stopped":
                        break
                    # Keepalive comment to detect disconnected socket cleanly
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                if item is None:
                    break
                self.wfile.write(sse_frame(*item))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            sess.hub.unsubscribe(q)


class CopilotDaemonRunner:
    """Lifecycle controller for the 127.0.0.1 Copilot HTTP/SSE daemon."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_DAEMON_HOST,
        port: int = DEFAULT_DAEMON_PORT,
        token_path: Path,
        whisper_model: Path = DEFAULT_WHISPER_MODEL,
        whisper_url: str | None = None,
        language: str = "auto",
        profiles_path: Path | None = None,
    ) -> None:
        self.host = resolve_daemon_host(host)
        self.port = resolve_daemon_port(port)
        self.token_path = token_path.expanduser()
        self.token = ensure_token(self.token_path)
        self.whisper_client = WhisperServerManager(
            model_path=whisper_model,
            language=language,
            external_url=resolve_whisper_url(whisper_url),
        )
        resolved_profiles = profiles_path or (self.token_path.parent / "profiles.json")
        self.profile_store = ProfileStore(storage_path=resolved_profiles)
        self.state = CopilotDaemonState(
            token=self.token,
            token_path=self.token_path,
            whisper_client=self.whisper_client,
            profile_store=self.profile_store,
        )
        self.server = _CopilotHTTPServer((self.host, self.port), self.state)
        self._thread: threading.Thread | None = None

    @property
    def actual_port(self) -> int:
        return int(self.server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.actual_port}"

    def start_background(self) -> "CopilotDaemonRunner":
        if self._thread is None:
            self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        self.server.serve_forever()

    def stop(self) -> None:
        self.state.stop_all_sessions()
        self.server.shutdown()
        self.server.server_close()
        self.whisper_client.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
