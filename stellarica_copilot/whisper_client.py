"""Whisper transcription client supporting external whisper-server or managed local Vulkan subprocess."""

from __future__ import annotations

import collections
import json
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .config import DEFAULT_WHISPER_MODEL


class WhisperUpstreamError(RuntimeError):
    """Raised when whisper-server returns HTTP >=400 or is unreachable."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def resolve_whisper_server() -> str | None:
    return shutil.which("whisper-server")


def build_multipart_form(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    mime_type: str = "audio/wav",
) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        chunks.append(v.encode("utf-8"))
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}\r\n".encode())
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode()
    )
    chunks.append(f"Content-Type: {mime_type}\r\n\r\n".encode())
    chunks.append(file_bytes)
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class WhisperServerManager:
    """Manages a local whisper-server subprocess OR proxies to an external whisper-server URL."""

    def __init__(
        self,
        model_path: Path = DEFAULT_WHISPER_MODEL,
        language: str = "auto",
        host: str = "127.0.0.1",
        port: int | None = None,
        threads: int = 4,
        external_url: str | None = None,
        request_timeout_s: float = 60.0,
    ) -> None:
        self.request_timeout_s = request_timeout_s  # raise it where whisper runs on a CPU
        self.model_path = model_path
        self.language = language
        self.host = host
        self.port = port or (0 if external_url else find_free_port())
        self.threads = threads
        self.external_url = external_url.rstrip("/") if external_url else None
        self.proc: subprocess.Popen[str] | None = None
        if self.external_url:
            if self.external_url.endswith("/inference"):
                self.url = self.external_url
                self.health_url = self.external_url[: -len("/inference")] + "/"
            else:
                self.url = f"{self.external_url}/inference"
                self.health_url = f"{self.external_url}/"
        else:
            self.url = f"http://{self.host}:{self.port}/inference"
            self.health_url = f"http://{self.host}:{self.port}/"
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._start_lock = threading.Lock()
        self._started = bool(self.external_url)

    def start(self, timeout_s: float = 45.0) -> None:
        with self._start_lock:
            if self.external_url:
                self._started = True
                return
            if self.proc is not None and self.proc.poll() is None:
                self._started = True
                return

            server_bin = resolve_whisper_server()
            if not server_bin:
                raise RuntimeError("whisper-server not found in PATH.")
            if not self.model_path.is_file():
                raise RuntimeError(f"Whisper model not found: {self.model_path}")

            cmd = [
                server_bin,
                "-m",
                str(self.model_path),
                "--host",
                self.host,
                "--port",
                str(self.port),
                "-l",
                self.language,
                "-t",
                str(self.threads),
                "-sns",
            ]
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            threading.Thread(target=self._drain_stderr, daemon=True).start()

            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    rc = self.proc.returncode
                    tail = "\n".join(self.stderr_tail)
                    self.stop()
                    raise RuntimeError(
                        f"whisper-server exited early (code {rc}):\n{tail}"
                    )
                try:
                    with urllib.request.urlopen(self.health_url, timeout=1.0) as resp:
                        if resp.status < 500:
                            self._started = True
                            return
                except urllib.error.HTTPError as exc:
                    if exc.code < 500:
                        self._started = True
                        return
                except Exception:
                    pass
                time.sleep(0.25)

            self.stop()
            raise RuntimeError("Timed out waiting for whisper-server to become ready.")

    def _drain_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_tail.append(line.rstrip())

    def ensure_started(self) -> None:
        crashed = self.proc is not None and self.proc.poll() is not None
        if not self._started or crashed:
            self.start()

    def transcribe_wav(self, wav_bytes: bytes, language: str | None = None) -> str:
        return str(self._infer(wav_bytes, language, "json").get("text", "")).strip()

    def transcribe_segments(
        self, wav_bytes: bytes, language: str | None = None
    ) -> tuple[list[tuple[float, float, str]], str]:
        """Return ([(start_sec, end_sec, text)], detected language)."""
        payload = self._infer(wav_bytes, language, "verbose_json")
        segments = [
            (float(s.get("start") or 0), float(s.get("end") or 0), " ".join(str(s.get("text") or "").split()))
            for s in payload.get("segments") or []
        ]
        return segments, str(payload.get("detected_language") or payload.get("language") or "")

    def _infer(self, wav_bytes: bytes, language: str | None, response_format: str) -> dict[str, Any]:
        self.ensure_started()
        lang = language or self.language
        body, content_type = build_multipart_form(
            fields={
                "temperature": "0.0",
                "response_format": response_format,
                "language": lang,
            },
            file_field="file",
            filename="chunk.wav",
            file_bytes=wav_bytes,
        )
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": content_type},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
                if resp.status >= 400:
                    raise WhisperUpstreamError(
                        resp.status, f"Whisper server returned HTTP {resp.status}"
                    )
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            finally:
                exc.close()
            raise WhisperUpstreamError(
                exc.code, f"Whisper upstream returned {exc.code}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise WhisperUpstreamError(502, f"Whisper request failed: {exc}") from exc

        if not isinstance(payload, dict):
            raise WhisperUpstreamError(502, "Whisper returned an unexpected reply")
        return payload

    def stop(self) -> None:
        if self.proc:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
            if self.proc.stderr is not None:
                try:
                    self.proc.stderr.close()
                except Exception:
                    pass
        self.proc = None
        self._started = False
