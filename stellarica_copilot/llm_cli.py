"""What every `agy` / `claude` call shares, plus the streaming runners.

Both CLIs are run locked down: no tools, no MCP servers, no user settings, and an empty working
directory, because transcripts and packets are untrusted text. `llm_agy` uses this for blocking
calls that return JSON; `StreamingClient` is for answers shown as they are written.

The streaming half comes from uma-coach-overlay, which had adapted it from adstratica's copilot.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .config import DEFAULT_AGY_QUOTA_COOLDOWN_S, env

BACKENDS = ("agy", "claude")
WORK_DIR = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "stellarica-copilot" / "cwd"

QUOTA_ERROR_RE = re.compile(
    r"RESOURCE[_ ]?EXHAUSTED|RESOURCE[_ ]?FAILURE|quota|rate[ _.-]?limit|too many requests|overloaded|"
    r"\b429\b|out of (?:tokens|credits)|credits? (?:exhausted|depleted)|usage limit|limit (?:reached|exceeded)",
    re.IGNORECASE,
)

# agy has no "no tools" switch, so every permission category is denied. Headless mode also
# auto-denies anything that would prompt.
AGY_SETTINGS = {
    "permissions": {
        "allow": [],
        "deny": ["command(*)", "write_file(*)", "read_file(*)", "read_url(*)", "mcp(*)"],
    },
    "toolPermission": "request-review",
}
AGY_LOCKDOWN = ["--disable-slash-commands", "--sandbox", "--settings", json.dumps(AGY_SETTINGS)]
# Not --bare: that mode never reads the OAuth login, so it only works with an API key.
CLAUDE_LOCKDOWN = [
    "--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "",
]

# (kind, text). From Run: "session", "delta", "done". StreamingClient adds "backend" and "reset".
Event = tuple[str, str]


class LLMError(RuntimeError):
    @property
    def is_quota(self) -> bool:
        return is_quota_error(str(self))


class Cancelled(Exception):
    pass


def is_quota_error(message: str) -> bool:
    return bool(QUOTA_ERROR_RE.search(message or ""))


def find_binary(backend: str) -> str | None:
    """COPILOT_AGY_BIN / COPILOT_CLAUDE_BIN, then ~/.local/bin, then PATH."""
    override = env(f"{backend.upper()}_BIN")
    if override:
        return override
    local = Path.home() / ".local/bin" / backend
    return str(local) if local.is_file() else shutil.which(backend)


def work_dir() -> Path:
    WORK_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    return WORK_DIR


class Cooldown:
    """Skip a backend for a while after it reports a quota or rate limit."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until: dict[str, float] = {}

    def start(self, backend: str, seconds: float | None = None) -> None:
        until = time.monotonic() + (quota_cooldown_s() if seconds is None else max(0.0, seconds))
        with self._lock:
            self._until[backend] = max(self._until.get(backend, 0.0), until)

    def remaining(self, backend: str) -> float:
        with self._lock:
            return max(0.0, self._until.get(backend, 0.0) - time.monotonic())

    def clear(self) -> None:
        with self._lock:
            self._until.clear()


def quota_cooldown_s() -> float:
    try:
        return max(0.0, float(env("AGY_QUOTA_COOLDOWN_S") or DEFAULT_AGY_QUOTA_COOLDOWN_S))
    except ValueError:
        return DEFAULT_AGY_QUOTA_COOLDOWN_S


# Quotas belong to the account, so blocking and streaming calls share one cooldown.
COOLDOWN = Cooldown()


def build_command(
    backend: str, binary: str, system: str, model: str = "", session_id: str | None = None
) -> list[str]:
    if backend == "claude":
        cmd = [
            binary, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--include-partial-messages", *CLAUDE_LOCKDOWN, "--effort", "low", "--system-prompt", system,
        ]
        if session_id:
            cmd += ["--resume", session_id]
    elif backend == "agy":
        # --no-server: self-contained process, so it starts faster and killing it really stops the turn.
        cmd = [
            binary, "--input-format", "stream-json", "--output-format", "stream-json", *AGY_LOCKDOWN, "--no-server",
        ]
        if session_id:
            cmd += ["--conversation", session_id]
    else:
        raise ValueError(f"unknown backend: {backend}")
    return cmd + (["--model", model] if model else [])


def build_stdin(backend: str, message: str, *, system: str | None = None, image: bytes | None = None) -> str:
    """One NDJSON user message.

    agy has no system prompt flag, so pass `system` when opening a session and it leads the first
    message. claude gets it from `build_command` instead.
    """
    if backend == "agy":
        content = f"{system}\n{message}" if system else message
        return json.dumps({"event": "user", "message": {"role": "user", "content": content}}) + "\n"
    blocks: list[dict[str, Any]] = [{"type": "text", "text": message}]
    if image:
        source = {"type": "base64", "media_type": "image/png", "data": base64.b64encode(image).decode()}
        blocks.insert(0, {"type": "image", "source": source})
    return json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}) + "\n"


def parse_line(backend: str, line: str) -> Iterator[Event]:
    """Translate one stdout line. Raises LLMError when the CLI reports a failure."""
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return  # both CLIs may print plain-text warnings
    if not isinstance(data, dict):
        return
    if backend == "agy":
        kind = data.get("event")
        if kind == "init" and data.get("conversation_id"):
            yield "session", data["conversation_id"]
        elif kind == "step_update":
            step = data.get("step_update") or {}
            if step.get("step_type") == "agent_response" and step.get("text_delta"):
                yield "delta", step["text_delta"]
        elif kind == "result":
            result = data.get("result") or {}
            if result.get("status") != "SUCCESS":
                reason = str(result.get("error") or result.get("status") or "failed")
                raise LLMError(f"agy: {reason.splitlines()[0]}")  # the rest can be a long model list
            yield "done", result.get("response") or ""
        return
    kind = data.get("type")
    if kind == "system" and data.get("subtype") == "init" and data.get("session_id"):
        yield "session", data["session_id"]
    elif kind == "stream_event":
        delta = (data.get("event") or {}).get("delta") or {}
        if delta.get("type") == "text_delta" and delta.get("text"):
            yield "delta", delta["text"]
    elif kind == "result":
        if data.get("is_error") or data.get("subtype") not in (None, "success"):
            raise LLMError(f"claude: {data.get('result') or data.get('subtype') or 'failed'}")
        yield "done", data.get("result") or ""


class Run:
    """One CLI invocation. Iterate it on a worker thread; `cancel()` is safe from any thread."""

    def __init__(self, backend: str, command: list[str], stdin: str, timeout_s: float = 90, grace_s: float = 1.0):
        self.backend, self.command, self.stdin = backend, command, stdin
        self.timeout_s, self.grace_s = timeout_s, grace_s
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._cancelled = False
        self._timed_out = False

    def cancel(self) -> None:
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            proc = self._proc
        if proc:
            self._stop(proc)

    def _stop(self, proc: subprocess.Popen[str]) -> None:
        """SIGINT now, SIGKILL after the grace period, without blocking the caller."""
        if proc.poll() is not None:
            return
        proc.send_signal(signal.SIGINT)

        def kill() -> None:
            try:
                proc.wait(self.grace_s)
            except subprocess.TimeoutExpired:
                proc.kill()

        threading.Thread(target=kill, daemon=True).start()

    def _expire(self) -> None:
        self._timed_out = True
        if self._proc:
            self._stop(self._proc)

    def __iter__(self) -> Iterator[Event]:
        cwd = work_dir()
        with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as stderr:
            with self._lock:
                if self._cancelled:
                    raise Cancelled
                try:
                    proc = self._proc = subprocess.Popen(
                        self.command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                        text=True, encoding="utf-8", errors="replace", bufsize=1)
                except OSError as exc:
                    raise LLMError(f"cannot start {self.backend}: {exc}") from exc
            timer = threading.Timer(self.timeout_s, self._expire)
            timer.daemon = True
            timer.start()
            done = False
            try:
                try:
                    proc.stdin.write(self.stdin)
                    proc.stdin.close()
                except BrokenPipeError:
                    pass  # it exited early; the reason is reported below
                for line in proc.stdout:
                    if self._cancelled:
                        break
                    for event in parse_line(self.backend, line):
                        done = done or event[0] == "done"
                        yield event
                    if done:
                        break
            finally:
                timer.cancel()
                self._stop(proc)
                proc.stdout.close()
                proc.wait(self.grace_s + 5)
            if self._cancelled:
                raise Cancelled
            if self._timed_out:
                raise LLMError(f"{self.backend} timed out after {self.timeout_s:g}s")
            if not done:
                stderr.seek(0)
                detail = " ".join(stderr.read()[-400:].split()) or f"exit code {proc.returncode}"
                raise LLMError(f"{self.backend}: {detail}")


class StreamingClient:
    """One conversation, streamed, with fallback to the other CLI.

    A new `stream()` cancels the one in progress. A backend in quota cooldown is tried last, and a
    saved session the CLI no longer knows gets one retry as a new session.
    """

    def __init__(
        self,
        backends: tuple[str, ...] = BACKENDS,
        models: dict[str, str] | None = None,
        timeout_s: float = 90,
        cooldown: Cooldown = COOLDOWN,
        run_factory: Any = Run,
    ) -> None:
        self.backends, self.models, self.timeout_s, self.cooldown = backends, models or {}, timeout_s, cooldown
        self._run_factory = run_factory
        self._lock = threading.Lock()
        self._token = 0
        self._run: Any = None
        self._sessions: dict[str, tuple[str, str]] = {}  # backend: (session id, its system prompt)

    def cancel(self) -> None:
        with self._lock:
            self._token += 1
            run, self._run = self._run, None
        if run:
            run.cancel()

    def stream(self, message: str, *, system: str, image: bytes | None = None) -> Iterator[Event]:
        """Yield events until "done", whose text is the whole answer.

        "reset" means that the text so far came from an attempt that failed: discard it.
        Raises `Cancelled`, or `LLMError` when every backend failed.
        """
        self.cancel()  # here, not in the generator, so the newest call wins whichever thread runs first
        with self._lock:
            token = self._token
        return self._events(token, message, system, image)

    def _events(self, token: int, message: str, system: str, image: bytes | None) -> Iterator[Event]:
        # agy's stream input has no verified image format
        candidates = ["claude"] if image else sorted(self.backends, key=lambda b: self.cooldown.remaining(b) > 0)
        errors: list[str] = []
        for backend in candidates:
            for _ in range(2):
                saved = self._sessions.get(backend)
                session = saved[0] if saved and saved[1] == system else None
                started = False
                try:
                    for kind, text in self._attempt(token, backend, session, message, system, image):
                        if kind == "session":
                            self._sessions[backend] = (text, system)
                        started = started or kind == "delta"
                        yield kind, text
                    return
                except LLMError as exc:
                    errors.append(str(exc))
                    if started:
                        yield "reset", ""
                    if exc.is_quota:
                        self.cooldown.start(backend)
                    if not session or exc.is_quota:
                        break
                    self._sessions.pop(backend, None)
        raise LLMError("; ".join(errors) or "no LLM CLI is enabled")

    def _attempt(self, token: int, backend: str, session: str | None, message: str, system: str,
                 image: bytes | None) -> Iterator[Event]:
        if token != self._token:
            raise Cancelled
        binary = find_binary(backend)
        if not binary:
            raise LLMError(f"{backend} CLI not found")
        run = self._run_factory(
            backend,
            build_command(backend, binary, system, self.models.get(backend, ""), session),
            build_stdin(backend, message, system=None if session else system, image=image),
            self.timeout_s,
        )
        with self._lock:
            if token != self._token:
                raise Cancelled
            self._run = run
        yield "backend", backend
        for event in run:
            if token != self._token:
                run.cancel()
                raise Cancelled
            yield event
