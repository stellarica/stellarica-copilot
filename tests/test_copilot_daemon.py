"""Unit and daemon integration tests for adstratica_copilot (Python 3.14 stdlib only)."""

from __future__ import annotations

import ast
import collections
import io
import json
import math
import os
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

COPILOT_ROOT = Path(__file__).resolve().parents[1]

# These suites exercise agy-only behaviour; never reach the real `claude` fallback CLI on the host.
# The fallback itself is covered by tests/test_llm_fallback.py with a mock claude.
os.environ["ADSTRATICA_LLM_FALLBACK"] = "none"
if str(COPILOT_ROOT) not in sys.path:
    sys.path.insert(0, str(COPILOT_ROOT))

from adstratica_copilot.audio import extract_pcm_payload, pcm_to_wav_bytes, rms_s16le
from adstratica_copilot.config import SAMPLE_RATE, is_hallucination
from adstratica_copilot.daemon import CopilotDaemonRunner
from adstratica_copilot.token_auth import ensure_token
from adstratica_copilot.whisper_client import WhisperServerManager


def _gen_silence_pcm(duration_s: float = 0.5) -> bytes:
    return b"\x00\x00" * int(SAMPLE_RATE * duration_s)


def _gen_tone_pcm(duration_s: float = 0.5, amp: int = 8000) -> bytes:
    n = int(SAMPLE_RATE * duration_s)
    buf = bytearray()
    for i in range(n):
        val = int(amp * math.sin(2.0 * math.pi * 440.0 * i / SAMPLE_RATE))
        buf.extend(struct.pack("<h", max(-32768, min(32767, val))))
    return bytes(buf)


class _MockWhisperHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        state = self.server.state  # type: ignore[attr-defined]
        cl = int(self.headers.get("Content-Length") or 0)
        if cl > 0:
            self.rfile.read(cl)
        if state["delay"] > 0:
            time.sleep(state["delay"])
        if state["force_status"] is not None:
            code = state["force_status"]
            body = json.dumps({"error": f"forced {code}"}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        state["calls"] += 1
        text = state["queue"].pop(0) if state["queue"] else "[Me] We enter the Obsidian Gate."
        body = json.dumps({"text": text}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _MockWhisperServer:
    def __init__(self) -> None:
        self.state: dict[str, Any] = {"queue": [], "force_status": None, "delay": 0.0, "calls": 0}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockWhisperHandler)
        self.server.state = self.state  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> "_MockWhisperServer":
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


def _http_req(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    json_body: Any = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
) -> tuple[int, dict[str, Any] | str]:
    headers: dict[str, str] = {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(text)
            except json.JSONDecodeError:
                return resp.status, text
    except urllib.error.HTTPError as exc:
        try:
            text = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(text)
            except json.JSONDecodeError:
                return exc.code, text
        finally:
            exc.close()


def _write_mock_agy_script(directory: Path, *, mode: str = "ok") -> Path:
    script = directory / f"mock-agy-{mode}"
    if mode == "fail":
        script.write_text("#!/usr/bin/env python3\nimport sys\nsys.stderr.write('mock agy failure\\n')\nsys.exit(1)\n", encoding="utf-8")
    else:
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "args = sys.argv[1:]\n"
            "if '--json-schema' in args:\n"
            "    payload = {\n"
            "        'notes': '- Entered the Obsidian Gate and found the Brass Key.',\n"
            "        'cues': [{'category': 'lore', 'title': 'Agy Cue', 'text': 'Inspect the Brass Key sigil.'}],\n"
            "        'entities': [{'name': 'Brass Key', 'type': 'Item', 'aliases': ['Gate Key'], 'summary': 'Opens the Obsidian Gate.'}],\n"
            "    }\n"
            "    print(json.dumps({'conversation_id': 'conv_mock_1', 'usage': {'output_tokens': 24}, 'response': json.dumps(payload)}))\n"
            "elif any('session recap' in a.lower() for a in args):\n"
            "    print(json.dumps({'conversation_id': 'conv_mock_1', 'usage': {'output_tokens': 30}, 'response': '## Summary\\nEntered the Obsidian Gate with the Brass Key.'}))\n"
            "else:\n"
            "    print(json.dumps({'conversation_id': 'conv_mock_1', 'usage': {'output_tokens': 16}, 'response': 'You entered the Obsidian Gate.'}))\n",
            encoding="utf-8",
        )
    os.chmod(script, 0o755)
    return script


class CopilotPackageAndDaemonTests(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_agy_bin = os.environ.get("ADSTRATICA_AGY_BIN")

    def tearDown(self) -> None:
        if self._prev_agy_bin is None:
            os.environ.pop("ADSTRATICA_AGY_BIN", None)
        else:
            os.environ["ADSTRATICA_AGY_BIN"] = self._prev_agy_bin

    def test_stdlib_only_imports_and_isolated_import(self) -> None:
        pkg_dir = COPILOT_ROOT / "adstratica_copilot"
        local_mods = {"adstratica_copilot"} | {p.stem for p in pkg_dir.glob("*.py") if p.name != "__init__.py"}
        stdlib = set(sys.stdlib_module_names)
        for py_file in pkg_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, stdlib | local_mods, f"{py_file}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    self.assertIn(top, stdlib | local_mods, f"{py_file}:{node.lineno} imports {node.module}")

        res = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                f"import sys; sys.path.insert(0, {str(COPILOT_ROOT)!r}); import adstratica_copilot; print('OK')",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("OK", res.stdout)

    def test_token_0600_creation_and_0644_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = Path(tmp) / "sub" / "token"
            tok1 = ensure_token(tok_path)
            self.assertGreaterEqual(len(tok1), 32)
            self.assertEqual(stat.S_IMODE(tok_path.stat().st_mode), 0o600)

            # Overwrite with 0o644 weak token -> must rotate and tighten to 0o600
            tok_path.write_text("weak-token-exposed-0123456789abcdef", encoding="utf-8")
            os.chmod(tok_path, 0o644)
            tok2 = ensure_token(tok_path)
            self.assertEqual(stat.S_IMODE(tok_path.stat().st_mode), 0o600)
            self.assertNotEqual(tok2, "weak-token-exposed-0123456789abcdef")
            self.assertGreaterEqual(len(tok2), 32)

    def test_daemon_auth_profiles_vad_hallucination_whisper_error_and_zero_audio_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _MockWhisperServer() as whisper:
            tmp_path = Path(tmp)
            tok_path = tmp_path / "token"
            mock_agy = _write_mock_agy_script(tmp_path, mode="ok")
            os.environ["ADSTRATICA_AGY_BIN"] = str(mock_agy)
            runner = CopilotDaemonRunner(
                host="127.0.0.1",
                port=0,
                token_path=tok_path,
                whisper_url=whisper.url,
            ).start_background()
            try:
                base = runner.base_url
                tok = runner.token

                # 401 on missing/wrong token for /health and /profiles
                code, _ = _http_req(f"{base}/health")
                self.assertEqual(code, 401)
                code, _ = _http_req(f"{base}/profiles", token="wrong")
                self.assertEqual(code, 401)

                # 200 on valid token
                code, h = _http_req(f"{base}/health", token=tok)
                self.assertEqual(code, 200)
                self.assertEqual(h["audioFilesWritten"], 0)

                # Built-in profiles + CRUD + built-in delete 403
                code, profs = _http_req(f"{base}/profiles", token=tok)
                self.assertEqual(code, 200)
                ids = {p["id"] for p in profs["profiles"]}
                self.assertTrue({"school-lecture", "general-notes", "meeting", "ttrpg-session"}.issubset(ids))

                code, _ = _http_req(f"{base}/profiles/ttrpg-session", method="DELETE", token=tok)
                self.assertEqual(code, 403)

                code, _ = _http_req(
                    f"{base}/profiles",
                    method="POST",
                    token=tok,
                    json_body={"name": "", "promptInstructions": "test"},
                )
                self.assertEqual(code, 400)

                code, created = _http_req(
                    f"{base}/profiles",
                    method="POST",
                    token=tok,
                    json_body={
                        "id": "unit-prof",
                        "name": "Unit Profile",
                        "promptInstructions": "Extract unit details.",
                    },
                )
                self.assertEqual(code, 201)
                self.assertEqual(created["id"], "unit-prof")

                # Start session
                code, sess = _http_req(
                    f"{base}/sessions",
                    method="POST",
                    token=tok,
                    json_body={"profileId": "ttrpg-session", "language": "auto"},
                )
                self.assertEqual(code, 201)
                sid = sess["sessionId"]

                # Silence -> 202 vadTriggered False, Whisper not called
                calls_before = whisper.state["calls"]
                code, sil_res = _http_req(
                    f"{base}/sessions/{sid}/audio",
                    method="POST",
                    token=tok,
                    raw_body=_gen_silence_pcm(0.5),
                    content_type="application/octet-stream",
                )
                self.assertEqual(code, 202)
                self.assertFalse(sil_res["vadTriggered"])
                self.assertEqual(whisper.state["calls"], calls_before)

                # Hallucination -> 202 hallucinationDropped True
                whisper.state["queue"] = ["Thank you.", "[Me] We enter the Obsidian Gate."]
                code, hal_res = _http_req(
                    f"{base}/sessions/{sid}/audio",
                    method="POST",
                    token=tok,
                    raw_body=_gen_tone_pcm(0.5),
                    content_type="application/octet-stream",
                )
                self.assertEqual(code, 202)
                self.assertTrue(hal_res["hallucinationDropped"])

                # Real speech -> 200 transcript
                code, sp_res = _http_req(
                    f"{base}/sessions/{sid}/audio",
                    method="POST",
                    token=tok,
                    raw_body=pcm_to_wav_bytes(_gen_tone_pcm(0.5)),
                    content_type="audio/wav",
                )
                self.assertEqual(code, 200)
                self.assertIn("Obsidian Gate", sp_res["transcript"])

                # Whisper 503 -> 502
                whisper.state["force_status"] = 503
                code, err_res = _http_req(
                    f"{base}/sessions/{sid}/audio",
                    method="POST",
                    token=tok,
                    raw_body=_gen_tone_pcm(0.5),
                    content_type="application/octet-stream",
                )
                self.assertEqual(code, 502)
                self.assertIn("error", err_res)
                whisper.state["force_status"] = None

                # Flush, Ask, Recap, Stop (verifying F13-BUG-1 structured cues/entities from agy)
                code, fl = _http_req(f"{base}/sessions/{sid}/flush", method="POST", token=tok)
                self.assertEqual(code, 200)
                self.assertEqual(fl["status"], "flushed")
                self.assertIn("Brass Key", fl["notes"])
                self.assertTrue(any(c.get("title") == "Agy Cue" for c in fl["cues"]))
                self.assertTrue(any(e.get("name") == "Brass Key" for e in fl["entities"]))

                # Empty pending flush returns existing state without invoking agy again
                code, fl2 = _http_req(f"{base}/sessions/{sid}/flush", method="POST", token=tok)
                self.assertEqual(code, 200)
                self.assertEqual(len(fl2["cues"]), len(fl["cues"]))

                code, ask = _http_req(
                    f"{base}/sessions/{sid}/ask",
                    method="POST",
                    token=tok,
                    json_body={"question": "Where did we enter?"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(ask["answer"], "You entered the Obsidian Gate.")

                code, rec = _http_req(f"{base}/sessions/{sid}/recap", method="POST", token=tok)
                self.assertEqual(code, 200)
                self.assertIn("Brass Key", rec["recap"])

                code, stp = _http_req(f"{base}/sessions/{sid}/stop", method="POST", token=tok)
                self.assertEqual(code, 200)
                self.assertEqual(stp["status"], "stopped")

                # Assert zero audio files written in temp dir
                audio_files = [
                    p for p in tmp_path.rglob("*")
                    if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".ogg", ".flac", ".pcm"}
                ]
                self.assertEqual(audio_files, [])
            finally:
                runner.stop()

    def test_agy_missing_and_failure_emit_sse_error_without_canned_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _MockWhisperServer() as whisper:
            tmp_path = Path(tmp)
            tok_path = tmp_path / "token"
            bad_agy = tmp_path / "missing-agy"
            fail_agy = _write_mock_agy_script(tmp_path, mode="fail")
            os.environ["ADSTRATICA_AGY_BIN"] = str(bad_agy)

            runner = CopilotDaemonRunner(
                host="127.0.0.1",
                port=0,
                token_path=tok_path,
                whisper_url=whisper.url,
            ).start_background()
            try:
                base = runner.base_url
                tok = runner.token
                _, sess = _http_req(
                    f"{base}/sessions",
                    method="POST",
                    token=tok,
                    json_body={"profileId": "ttrpg-session"},
                )
                sid = sess["sessionId"]

                with socket.create_connection(("127.0.0.1", runner.actual_port), timeout=5.0) as sock:
                    sock.sendall(
                        f"GET /sessions/{sid}/events HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{runner.actual_port}\r\n"
                        f"Authorization: Bearer {tok}\r\n\r\n".encode("utf-8")
                    )
                    buf = b""
                    while b"event: status" not in buf:
                        part = sock.recv(4096)
                        if not part:
                            break
                        buf += part

                    # Send speech chunk -> only transcript emitted, no synthetic cues/notes
                    code, _ = _http_req(
                        f"{base}/sessions/{sid}/audio",
                        method="POST",
                        token=tok,
                        raw_body=_gen_tone_pcm(0.5),
                        content_type="application/octet-stream",
                    )
                    self.assertEqual(code, 200)

                    # Missing agy -> /flush returns 503 and emits SSE error (preserving pending lines)
                    code, fl_err = _http_req(f"{base}/sessions/{sid}/flush", method="POST", token=tok)
                    self.assertEqual(code, 503)
                    self.assertIn("error", fl_err)

                    # Ask & Recap with missing agy -> 503
                    code, ask_err = _http_req(
                        f"{base}/sessions/{sid}/ask",
                        method="POST",
                        token=tok,
                        json_body={"question": "Status?"},
                    )
                    self.assertEqual(code, 503)
                    self.assertIn("error", ask_err)

                    code, rec_err = _http_req(f"{base}/sessions/{sid}/recap", method="POST", token=tok)
                    self.assertEqual(code, 503)
                    self.assertIn("error", rec_err)

                    # Swap to failing agy on a new session -> 502
                    os.environ["ADSTRATICA_AGY_BIN"] = str(fail_agy)
                    _, sess2 = _http_req(
                        f"{base}/sessions",
                        method="POST",
                        token=tok,
                        json_body={"profileId": "meeting"},
                    )
                    sid2 = sess2["sessionId"]
                    _http_req(
                        f"{base}/sessions/{sid2}/audio",
                        method="POST",
                        token=tok,
                        raw_body=_gen_tone_pcm(0.5),
                        content_type="application/octet-stream",
                    )
                    code, fl_fail = _http_req(f"{base}/sessions/{sid2}/flush", method="POST", token=tok)
                    self.assertEqual(code, 502)
                    self.assertIn("error", fl_fail)

                    # Read SSE frames from first session
                    sock.settimeout(2.0)
                    for _ in range(10):
                        try:
                            chunk = sock.recv(4096)
                        except TimeoutError:
                            break
                        if not chunk:
                            break
                        buf += chunk
                        if b"event: error" in buf and b"event: transcript" in buf:
                            break
                    text_sse = buf.decode("utf-8", errors="replace")
                    self.assertIn("event: transcript", text_sse)
                    self.assertIn("event: error", text_sse)
                    self.assertNotIn("event: cues", text_sse)
            finally:
                runner.stop()

    def test_bad_content_length_and_builtin_profile_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _MockWhisperServer() as whisper:
            tmp_path = Path(tmp)
            tok_path = tmp_path / "token"
            profiles_path = tmp_path / "profiles.json"

            runner1 = CopilotDaemonRunner(
                host="127.0.0.1",
                port=0,
                token_path=tok_path,
                whisper_url=whisper.url,
                profiles_path=profiles_path,
            ).start_background()
            try:
                # F13-BUG-2: invalid / negative Content-Length -> 400 (never 500)
                for bad_cl in ("abc", "-5"):
                    with socket.create_connection(("127.0.0.1", runner1.actual_port), timeout=5.0) as sock:
                        req = (
                            f"POST /sessions HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{runner1.actual_port}\r\n"
                            f"Authorization: Bearer {runner1.token}\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: {bad_cl}\r\n"
                            f"Connection: close\r\n\r\n"
                        ).encode("utf-8")
                        sock.sendall(req)
                        resp = sock.recv(4096).decode("utf-8", errors="replace")
                        self.assertTrue(resp.startswith("HTTP/1.1 400 "), f"Expected 400 for {bad_cl}, got: {resp}")

                # Invalid vadThreshold & audioSource -> 400
                code, _ = _http_req(
                    f"{runner1.base_url}/sessions",
                    method="POST",
                    token=runner1.token,
                    json_body={"profileId": "meeting", "vadThreshold": "bad"},
                )
                self.assertEqual(code, 400)
                code, _ = _http_req(
                    f"{runner1.base_url}/sessions",
                    method="POST",
                    token=runner1.token,
                    json_body={"profileId": "meeting", "audioSource": "unknown_source"},
                )
                self.assertEqual(code, 400)

                # F13-BUG-4: built-in profile PUT persists across daemon restart while DELETE stays 403
                code, updated = _http_req(
                    f"{runner1.base_url}/profiles/meeting",
                    method="PUT",
                    token=runner1.token,
                    json_body={"promptInstructions": "Persisted meeting prompt."},
                )
                self.assertEqual(code, 200)
                self.assertEqual(updated["promptInstructions"], "Persisted meeting prompt.")
                self.assertTrue(updated["builtIn"])
            finally:
                runner1.stop()

            runner2 = CopilotDaemonRunner(
                host="127.0.0.1",
                port=0,
                token_path=tok_path,
                whisper_url=whisper.url,
                profiles_path=profiles_path,
            ).start_background()
            try:
                code, profs = _http_req(f"{runner2.base_url}/profiles", token=runner2.token)
                self.assertEqual(code, 200)
                meeting = next(p for p in profs["profiles"] if p["id"] == "meeting")
                self.assertEqual(meeting["promptInstructions"], "Persisted meeting prompt.")
                self.assertTrue(meeting["builtIn"])

                code, _ = _http_req(
                    f"{runner2.base_url}/profiles/meeting",
                    method="DELETE",
                    token=runner2.token,
                )
                self.assertEqual(code, 403)
            finally:
                runner2.stop()

    def test_sse_disconnect_and_queue_burst(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _MockWhisperServer() as whisper:
            whisper.state["delay"] = 0.03
            runner = CopilotDaemonRunner(
                host="127.0.0.1",
                port=0,
                token_path=Path(tmp) / "token",
                whisper_url=whisper.url,
            ).start_background()
            try:
                base = runner.base_url
                tok = runner.token
                _, sess = _http_req(
                    f"{base}/sessions",
                    method="POST",
                    token=tok,
                    json_body={"profileId": "meeting"},
                )
                sid = sess["sessionId"]

                # Open raw SSE socket and abruptly close after reading first status frame
                with socket.create_connection(("127.0.0.1", runner.actual_port), timeout=5.0) as sock:
                    sock.sendall(
                        f"GET /sessions/{sid}/events HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{runner.actual_port}\r\n"
                        f"Authorization: Bearer {tok}\r\n\r\n".encode("utf-8")
                    )
                    buf = b""
                    while b"event: status" not in buf:
                        part = sock.recv(4096)
                        if not part:
                            break
                        buf += part
                    self.assertIn(b"event: status", buf)

                # Burst 40 chunks concurrently (> QUEUE_MAXSIZE=32) -> must not crash or deadlock
                pcm = _gen_tone_pcm(0.2)
                results: list[int] = []
                lock = threading.Lock()

                def send_one() -> None:
                    c, _ = _http_req(
                        f"{base}/sessions/{sid}/audio",
                        method="POST",
                        token=tok,
                        raw_body=pcm,
                        content_type="application/octet-stream",
                    )
                    with lock:
                        results.append(c)

                threads = [threading.Thread(target=send_one) for _ in range(40)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=15.0)
                self.assertEqual(len(results), 40)
                self.assertTrue(all(c in (200, 202, 429) for c in results))
            finally:
                runner.stop()

    def test_hallucination_and_extract_helpers(self) -> None:
        self.assertTrue(is_hallucination(""))
        self.assertTrue(is_hallucination("Thank you."))
        self.assertTrue(is_hallucination("[Music]"))
        self.assertFalse(is_hallucination("We approach the gate"))
        self.assertAlmostEqual(rms_s16le(_gen_silence_pcm(0.1)), 0.0)
        self.assertGreater(rms_s16le(_gen_tone_pcm(0.1)), 1000.0)
        wav = pcm_to_wav_bytes(_gen_tone_pcm(0.1))
        pcm_back = extract_pcm_payload(wav, "audio/wav")
        self.assertEqual(len(pcm_back), int(SAMPLE_RATE * 0.1) * 2)

    def test_stopped_session_rejects_audio_immediately_with_409(self) -> None:
        """ADV-03: POST /sessions/<sid>/audio on stopped session returns 409 immediately without 60s wait."""
        with tempfile.TemporaryDirectory() as tmp, _MockWhisperServer() as whisper:
            runner = CopilotDaemonRunner(
                host="127.0.0.1",
                port=0,
                token_path=Path(tmp) / "token",
                whisper_url=whisper.url,
            ).start_background()
            try:
                base = runner.base_url
                tok = runner.token
                code, sess = _http_req(
                    f"{base}/sessions",
                    method="POST",
                    token=tok,
                    json_body={"profileId": "ttrpg-session"},
                )
                self.assertEqual(code, 201)
                sid = sess["sessionId"]

                code, _ = _http_req(f"{base}/sessions/{sid}/stop", method="POST", token=tok)
                self.assertEqual(code, 200)

                calls_before = whisper.state["calls"]
                t0 = time.monotonic()
                code, err_res = _http_req(
                    f"{base}/sessions/{sid}/audio",
                    method="POST",
                    token=tok,
                    raw_body=_gen_tone_pcm(0.5),
                    content_type="application/octet-stream",
                )
                elapsed = time.monotonic() - t0
                self.assertEqual(code, 409)
                self.assertLess(elapsed, 2.0)
                self.assertEqual(whisper.state["calls"], calls_before)
                self.assertIn("error", err_res)
            finally:
                runner.stop()

    def test_whisper_manager_timeout_cleans_up_subprocess(self) -> None:
        """ADV-05: WhisperServerManager.start() terminates spawned subprocess on startup timeout."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pid_file = tmp_path / "stub.pid"
            fake_bin = tmp_path / "whisper-server"
            fake_bin.write_text(
                f"#!/usr/bin/env python3\n"
                f"import os, pathlib, time\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                f"time.sleep(30)\n",
                encoding="utf-8",
            )
            os.chmod(fake_bin, 0o755)
            fake_model = tmp_path / "model.bin"
            fake_model.write_bytes(b"dummy-ggml")

            prev_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{tmp_path}{os.pathsep}{prev_path}"
            mgr = WhisperServerManager(model_path=fake_model, port=59997)
            try:
                with self.assertRaises(RuntimeError):
                    mgr.start(timeout_s=0.35)
                self.assertIsNone(mgr.proc)
                if pid_file.is_file():
                    spawned_pid = int(pid_file.read_text().strip())
                    with self.assertRaises(ProcessLookupError):
                        os.kill(spawned_pid, 0)
            finally:
                os.environ["PATH"] = prev_path
                mgr.stop()

    def test_profile_list_fields_reject_invalid_types_with_400(self) -> None:
        """ADV-06: POST/PUT /profiles reject non-list or non-string/empty elements with HTTP 400."""
        with tempfile.TemporaryDirectory() as tmp, _MockWhisperServer() as whisper:
            runner = CopilotDaemonRunner(
                host="127.0.0.1",
                port=0,
                token_path=Path(tmp) / "token",
                whisper_url=whisper.url,
            ).start_background()
            try:
                base = runner.base_url
                tok = runner.token
                invalid_values: list[Any] = [123, "Person", [], ["valid", 42], ["valid", "   "]]
                for field_name in ("outputSections", "entityTypes", "speakerLabels"):
                    for bad_val in invalid_values:
                        code, body = _http_req(
                            f"{base}/profiles",
                            method="POST",
                            token=tok,
                            json_body={
                                "name": "Bad Profile",
                                "promptInstructions": "Test",
                                field_name: bad_val,
                            },
                        )
                        self.assertEqual(
                            code,
                            400,
                            f"Expected 400 on POST /profiles {field_name}={bad_val!r}, got {code}: {body}",
                        )

                code, ok_prof = _http_req(
                    f"{base}/profiles",
                    method="POST",
                    token=tok,
                    json_body={
                        "id": "valid-custom",
                        "name": "Valid Custom",
                        "promptInstructions": "Extract notes.",
                    },
                )
                self.assertEqual(code, 201)
                pid = ok_prof["id"]

                for field_name in ("outputSections", "entityTypes", "speakerLabels"):
                    for bad_val in invalid_values:
                        code, body = _http_req(
                            f"{base}/profiles/{pid}",
                            method="PUT",
                            token=tok,
                            json_body={field_name: bad_val},
                        )
                        self.assertEqual(
                            code,
                            400,
                            f"Expected 400 on PUT /profiles/{pid} {field_name}={bad_val!r}, got {code}: {body}",
                        )
            finally:
                runner.stop()


if __name__ == "__main__":
    unittest.main()
