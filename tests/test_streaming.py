"""Streaming runner, fallback, sessions, cancellation, SSE fan-out and streamed daemon answers."""

from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stellarica_copilot import llm_cli as llm  # noqa: E402
from stellarica_copilot.daemon import CopilotDaemonRunner  # noqa: E402
from stellarica_copilot.events import EventHub, sse_frame  # noqa: E402

# A suite started as a shell background job inherits an ignored SIGINT, and so would its children.
signal.signal(signal.SIGINT, signal.default_int_handler)

INIT = 'print(\'{"type":"system","subtype":"init","session_id":"s"}\');'


def script(code: str, **kw) -> llm.Run:
    return llm.Run("claude", [sys.executable, "-u", "-c", code], "{}\n", **kw)


def cancel_after_first_event(run: llm.Run) -> int:
    seen, result = threading.Event(), []

    def consume() -> None:
        try:
            for _ in run:
                seen.set()
        except Exception as exc:
            result.append(exc)

    thread = threading.Thread(target=consume)
    thread.start()
    assert seen.wait(5)
    started = time.monotonic()
    run.cancel()
    assert time.monotonic() - started < 0.5, "cancel() must not block the caller"
    thread.join(5)
    assert isinstance(result[0], llm.Cancelled)
    return run._proc.returncode


class CommandTests(unittest.TestCase):
    def test_claude_is_locked_down(self) -> None:
        cmd = llm.build_command("claude", "/bin/claude", "SYSTEM", "sonnet", "sid")
        self.assertEqual(cmd[cmd.index("--system-prompt") + 1], "SYSTEM")
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertEqual(cmd[cmd.index("--setting-sources") + 1], "")
        self.assertLessEqual({"-p", "--strict-mcp-config", "--disable-slash-commands"}, set(cmd))
        self.assertNotIn("--bare", cmd)
        self.assertEqual(cmd[cmd.index("--resume") + 1], "sid")

    def test_agy_is_locked_down(self) -> None:
        cmd = llm.build_command("agy", "/bin/agy", "SYSTEM", "", "cid")
        rules = json.loads(cmd[cmd.index("--settings") + 1])["permissions"]
        self.assertEqual(rules["allow"], [])
        self.assertLessEqual({"command(*)", "write_file(*)", "read_file(*)"}, set(rules["deny"]))
        self.assertNotIn("--dangerously-skip-permissions", cmd)
        self.assertNotIn("--model", cmd)

    def test_stdin(self) -> None:
        first = json.loads(llm.build_stdin("agy", "hi", system="SYSTEM"))
        self.assertEqual(first["message"]["content"], "SYSTEM\nhi")
        blocks = json.loads(llm.build_stdin("claude", "hi", image=b"png"))["message"]["content"]
        self.assertEqual([b["type"] for b in blocks], ["image", "text"])


class RunTests(unittest.TestCase):
    def test_parse_claude(self) -> None:
        lines = [
            {"type": "system", "subtype": "init", "session_id": "s1"},
            {"type": "stream_event", "event": {"delta": {"type": "thinking_delta", "thinking": "h"}}},
            {"type": "stream_event", "event": {"delta": {"type": "text_delta", "text": "Hi"}}},
            {"type": "result", "subtype": "success", "is_error": False, "result": "Hi"},
        ]
        events = [e for line in lines for e in llm.parse_line("claude", json.dumps(line))]
        self.assertEqual(events, [("session", "s1"), ("delta", "Hi"), ("done", "Hi")])
        with self.assertRaises(llm.LLMError):
            list(llm.parse_line("claude", '{"type":"result","is_error":true,"result":"Not logged in"}'))

    def test_parse_agy(self) -> None:
        lines = [
            "warning: x",
            '{"event": "init", "conversation_id": "c1"}',
            '{"event": "step_update", "step_update": {"step_type": "tool", "text_delta": "no"}}',
            '{"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "Hi"}}',
            '{"event": "result", "result": {"status": "SUCCESS", "response": "Hi"}}',
        ]
        events = [e for line in lines for e in llm.parse_line("agy", line)]
        self.assertEqual(events, [("session", "c1"), ("delta", "Hi"), ("done", "Hi")])
        with self.assertRaises(llm.LLMError) as error:
            list(llm.parse_line("agy", '{"event":"result","result":{"status":"ERROR","error":"RESOURCE_EXHAUSTED"}}'))
        self.assertTrue(error.exception.is_quota)

    def test_cancel_interrupts_then_kills(self) -> None:
        polite = f"import time,sys\n{INIT}\ntry:\n time.sleep(30)\nexcept KeyboardInterrupt:\n sys.exit(7)"
        self.assertEqual(cancel_after_first_event(script(polite)), 7)
        stubborn = f"import signal,time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n{INIT}\ntime.sleep(30)"
        self.assertEqual(cancel_after_first_event(script(stubborn, grace_s=0.2)), -9)

    def test_timeout_and_crash_are_reported(self) -> None:
        for run, message in (
            (script("import time; time.sleep(30)", timeout_s=0.3, grace_s=0.2), "timed out"),
            (script("import sys; sys.exit('boom')"), "boom"),
            (llm.Run("agy", ["/nonexistent"], ""), "cannot start"),
        ):
            with self.assertRaisesRegex(llm.LLMError, message):
                list(run)


class FakeRuns:
    """Stands in for Run: each backend plays its next scripted attempt."""

    def __init__(self, **attempts: list) -> None:
        self.attempts, self.commands = attempts, []

    def __call__(self, backend, command, stdin, timeout_s):
        self.commands.append((backend, command, stdin))
        steps = self.attempts[backend].pop(0)

        class Playback:
            def cancel(self) -> None:
                pass

            def __iter__(self):
                for step in steps:
                    if isinstance(step, Exception):
                        raise step
                    yield step

        return Playback()


OK = [("session", "s1"), ("delta", "Hel"), ("delta", "lo"), ("done", "Hello")]


class StreamingClientTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(llm, "find_binary", lambda backend: f"/bin/{backend}")
        patcher.start()
        self.addCleanup(patcher.stop)

    def client(self, runs: FakeRuns) -> llm.StreamingClient:
        return llm.StreamingClient(cooldown=llm.Cooldown(), run_factory=runs)

    def test_partial_answer_is_reset_on_fallback_and_quota_starts_the_cooldown(self) -> None:
        runs = FakeRuns(agy=[[("delta", "Ha"), llm.LLMError("agy: 429 quota")]], claude=[OK, OK])
        client = self.client(runs)
        kinds = [e[0] for e in client.stream("q", system="S")]
        self.assertEqual(kinds, ["backend", "delta", "reset", "backend", "session", "delta", "delta", "done"])
        list(client.stream("q2", system="S"))
        self.assertEqual([c[0] for c in runs.commands], ["agy", "claude", "claude"])
        self.assertIn("--resume", runs.commands[2][1])

    def test_dead_session_is_retried_as_a_new_one(self) -> None:
        runs = FakeRuns(agy=[OK, [llm.LLMError("agy: no such conversation")], OK])
        client = self.client(runs)
        list(client.stream("a", system="S"))
        self.assertEqual(list(client.stream("b", system="S"))[-1], ("done", "Hello"))
        self.assertEqual(["--conversation" in c[1] for c in runs.commands], [False, True, False])
        self.assertIn("S\\nb", runs.commands[2][2], "a new session needs the system prompt again")

    def test_new_system_prompt_starts_a_new_session(self) -> None:
        runs = FakeRuns(agy=[OK, OK])
        client = self.client(runs)
        list(client.stream("a", system="S"))
        list(client.stream("b", system="T"))
        self.assertNotIn("--conversation", runs.commands[1][1])

    def test_newest_question_wins_even_if_the_older_starts_later(self) -> None:
        runs = FakeRuns(agy=[OK])
        client = self.client(runs)
        older, newer = client.stream("a", system="S"), client.stream("b", system="S")
        with self.assertRaises(llm.Cancelled):
            list(older)
        self.assertEqual(list(newer)[-1], ("done", "Hello"))

    def test_every_failure_is_reported(self) -> None:
        runs = FakeRuns(agy=[[llm.LLMError("agy: a")]], claude=[[llm.LLMError("claude: b")]])
        with self.assertRaisesRegex(llm.LLMError, "agy: a; claude: b"):
            list(self.client(runs).stream("q", system="S"))


class EventHubTests(unittest.TestCase):
    def test_slow_subscriber_is_dropped_and_close_ends_streams(self) -> None:
        hub = EventHub(maxsize=2)
        slow, fast = hub.subscribe(), hub.subscribe()
        for i in range(3):
            hub.emit("n", i)
            self.assertEqual(fast.get_nowait(), ("n", i))
        self.assertEqual(slow.qsize(), 2)
        hub.close()
        self.assertIsNone(fast.get_nowait())
        self.assertEqual(sse_frame("a", {"x": "é"}), 'event: a\ndata: {"x": "é"}\n\n'.encode())


AGY_STREAM = f"""#!{sys.executable}
import json, sys, time
sys.stdin.readline()
print(json.dumps({{"event": "init", "conversation_id": "c"}}), flush=True)
for part in ("It is ", "noon."):
    print(json.dumps({{"event": "step_update", "step_update": {{"step_type": "agent_response", "text_delta": part}}}}), flush=True)
print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": "It is noon."}}}}), flush=True)
"""


class StreamedAskTests(unittest.TestCase):
    def test_answer_arrives_as_deltas_then_whole(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agy = Path(tmp) / "agy"
            agy.write_text(AGY_STREAM)
            agy.chmod(0o755)
            env = {"COPILOT_AGY_BIN": str(agy), "COPILOT_LLM_FALLBACK": "none", "COPILOT_PORT": "0"}
            with mock.patch.dict(os.environ, env), mock.patch.object(llm, "WORK_DIR", Path(tmp) / "cwd"):
                runner = CopilotDaemonRunner(port=0, token_path=Path(tmp) / "conf/token", whisper_url="http://127.0.0.1:9")
                runner.start_background()
                try:
                    self._check(runner)
                finally:
                    runner.stop()

    def _check(self, runner: CopilotDaemonRunner) -> None:
        def call(path: str, body: dict | None = None):
            request = urllib.request.Request(
                runner.base_url + path, data=None if body is None else json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {runner.token}", "Content-Type": "application/json"})
            return urllib.request.urlopen(request, timeout=10)

        sid = json.load(call("/sessions", {"profileId": "meeting"}))["sessionId"]
        events = call(f"/sessions/{sid}/events")
        with call(f"/sessions/{sid}/ask", {"question": "Time?", "stream": True}) as reply:
            self.assertEqual(reply.status, 202)
            ask_id = json.load(reply)["askId"]
        got = []
        name = ""
        for raw in events:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: ") and name.startswith(("ask", "error")):
                got.append((name, json.loads(line[6:])))
                if name != "ask_delta":
                    break
        events.close()
        self.assertEqual([d.get("delta") for n, d in got[:-1]], ["It is ", "noon."])
        self.assertEqual(got[-1], ("ask", {"askId": ask_id, "question": "Time?", "answer": "It is noon."}))


if __name__ == "__main__":
    unittest.main()
