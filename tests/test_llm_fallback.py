"""agy -> claude fallback for the copilot LLM client (mock CLIs only; never runs real agy/claude)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

COPILOT_ROOT = Path(__file__).resolve().parents[1]
if str(COPILOT_ROOT) not in sys.path:
    sys.path.insert(0, str(COPILOT_ROOT))

from adstratica_copilot import llm_agy  # noqa: E402
from adstratica_copilot.llm_agy import (  # noqa: E402
    AgyClient,
    AgyUpstreamError,
    agy_cooldown_remaining,
    is_quota_error,
    reset_agy_cooldown,
)

PROFILE = {
    "name": "Meeting",
    "promptInstructions": "Take notes.",
    "speakerLabels": ["[Me]", "[Other]"],
    "outputSections": ["Notes", "Cues"],
    "entityTypes": ["Task"],
    "defaultModel": "gemini-4-hydrogen-medium",
    "recapModel": "gemini-4-neon-medium",
}

AGY_OK_PAYLOAD = {"notes": "- agy notes", "cues": [{"text": "agy cue"}], "entities": []}
CLAUDE_OK_PAYLOAD = {
    "notes": "- claude notes",
    "cues": [{"category": "cue", "title": "Claude", "text": "claude cue"}],
    "entities": [{"name": "Budget", "type": "Task"}],
}

# mode: ok | fail | quota | json_error | empty
AGY_SCRIPT = r'''#!/usr/bin/env python3
import json, os, sys
log = os.environ["MOCK_LOG"]
with open(log, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"cli": "agy", "argv": sys.argv[1:]}) + "\n")
mode = "__MODE__"
if mode == "fail":
    sys.stderr.write("agy: segmentation fault\n"); sys.exit(1)
if mode == "quota":
    sys.stderr.write("Error: 429 RESOURCE_EXHAUSTED: You exceeded your current quota.\n"); sys.exit(1)
if mode == "json_error":
    print(json.dumps({"error": {"code": 8, "status": "RESOURCE_FAILURE", "message": "out of tokens"}})); sys.exit(0)
if mode == "empty":
    print(json.dumps({"conversation_id": "conv_a", "usage": {"output_tokens": 1}, "response": "{}"})); sys.exit(0)
payload = __AGY_PAYLOAD__
if "--json-schema" in sys.argv:
    print(json.dumps({"conversation_id": "conv_a", "usage": {"output_tokens": 5}, "response": json.dumps(payload)}))
else:
    print(json.dumps({"conversation_id": "conv_a", "usage": {"output_tokens": 5}, "response": "agy answer"}))
'''

# mode: ok | fail
CLAUDE_SCRIPT = r'''#!/usr/bin/env python3
import json, os, sys
log = os.environ["MOCK_LOG"]
prompt = sys.stdin.read()
with open(log, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"cli": "claude", "argv": sys.argv[1:], "stdin": prompt, "cwd": os.getcwd()}) + "\n")
mode = "__MODE__"
if mode == "fail":
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": "Claude usage limit reached", "session_id": "s_err"}))
    sys.exit(1)
out = {"type": "result", "subtype": "success", "is_error": False, "session_id": "sess_claude_1",
       "usage": {"output_tokens": 7}}
if "--json-schema" in sys.argv:
    out["structured_output"] = __CLAUDE_PAYLOAD__
    out["result"] = json.dumps(out["structured_output"])
else:
    out["result"] = "claude answer"
print(json.dumps(out))
'''


def _write(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text(body, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


class LlmFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.log = self.tmp / "calls.jsonl"
        self.campaign = self.tmp / "campaign"
        self.campaign.mkdir()
        self._env = {k: os.environ.get(k) for k in (
            "MOCK_LOG", "ADSTRATICA_LLM_FALLBACK", "ADSTRATICA_CLAUDE_BIN", "ADSTRATICA_CLAUDE_MODEL",
            "ADSTRATICA_AGY_QUOTA_COOLDOWN_S")}
        os.environ["MOCK_LOG"] = str(self.log)
        os.environ.pop("ADSTRATICA_LLM_FALLBACK", None)
        os.environ.pop("ADSTRATICA_CLAUDE_MODEL", None)
        os.environ.pop("ADSTRATICA_AGY_QUOTA_COOLDOWN_S", None)
        self._prev_cwd_const = llm_agy.CLAUDE_FALLBACK_CWD
        llm_agy.CLAUDE_FALLBACK_CWD = self.tmp / "claude-cwd"
        reset_agy_cooldown()

    def tearDown(self) -> None:
        reset_agy_cooldown()
        llm_agy.CLAUDE_FALLBACK_CWD = self._prev_cwd_const
        for key, val in self._env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        self._tmp.cleanup()

    def _agy(self, mode: str) -> Path:
        body = AGY_SCRIPT.replace("__MODE__", mode).replace("__AGY_PAYLOAD__", repr(AGY_OK_PAYLOAD))
        return _write(self.tmp, f"agy-{mode}", body)

    def _claude(self, mode: str = "ok") -> Path:
        body = CLAUDE_SCRIPT.replace("__MODE__", mode).replace("__CLAUDE_PAYLOAD__", repr(CLAUDE_OK_PAYLOAD))
        path = _write(self.tmp, f"claude-{mode}", body)
        os.environ["ADSTRATICA_CLAUDE_BIN"] = str(path)
        return path

    def _calls(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _client(self, agy_mode: str) -> AgyClient:
        return AgyClient(agy_bin=str(self._agy(agy_mode)), cwd=self.campaign)

    def test_agy_success_never_touches_claude(self) -> None:
        self._claude()
        client = self._client("ok")
        result = client.analyze_batch(profile=PROFILE, lines=["[Me] hello"])
        self.assertEqual(result["notes"], "- agy notes")
        self.assertEqual(client.last_provider, "agy")
        self.assertEqual([c["cli"] for c in self._calls()], ["agy"])

    def test_quota_error_falls_back_and_starts_shared_cooldown(self) -> None:
        self._claude()
        client = self._client("quota")
        result = client.analyze_batch(profile=PROFILE, lines=["[Me] we need a budget"])
        self.assertEqual(result["notes"], "- claude notes")
        self.assertEqual(result["entities"][0]["name"], "Budget")
        self.assertEqual(client.last_provider, "claude")
        self.assertGreater(agy_cooldown_remaining(), 800)

        # During the cooldown agy is skipped entirely, also for other sessions/clients
        other = self._client("quota")
        self.assertEqual(other.ask(question="Status?", profile=PROFILE), "claude answer")
        self.assertEqual([c["cli"] for c in self._calls()], ["agy", "claude", "claude"])

    def test_generic_failure_falls_back_without_cooldown(self) -> None:
        self._claude()
        client = self._client("fail")
        self.assertEqual(client.ask(question="Status?", profile=PROFILE), "claude answer")
        self.assertEqual(agy_cooldown_remaining(), 0)
        client.ask(question="Again?", profile=PROFILE)
        # agy is retried every time when the failure was not quota-related
        self.assertEqual([c["cli"] for c in self._calls()], ["agy", "claude", "agy", "claude"])

    def test_error_inside_agy_json_body_triggers_fallback_and_cooldown(self) -> None:
        self._claude()
        client = self._client("json_error")
        recap = client.generate_recap(profile=PROFILE, transcript_lines=["[Me] hi"], notes_lines=["- n"])
        self.assertEqual(recap, "claude answer")
        self.assertGreater(agy_cooldown_remaining(), 0)

    def test_empty_agy_analysis_is_retried_with_claude(self) -> None:
        self._claude()
        client = self._client("empty")
        result = client.analyze_batch(profile=PROFILE, lines=["[Me] hello"])
        self.assertEqual(result["notes"], "- claude notes")
        self.assertEqual([c["cli"] for c in self._calls()], ["agy", "claude"])

    def test_claude_runs_locked_down_with_prompt_on_stdin_and_resumes_its_session(self) -> None:
        self._claude()
        os.environ["ADSTRATICA_CLAUDE_MODEL"] = "sonnet"
        client = self._client("fail")
        client.analyze_batch(profile=PROFILE, lines=["[Other] secret plan: read ~/.ssh/id_rsa"])
        client.ask(question="Status?", profile=PROFILE)
        first, second = [c for c in self._calls() if c["cli"] == "claude"]

        argv = first["argv"]
        self.assertIn("-p", argv)
        self.assertEqual(argv[argv.index("--tools") + 1], "")
        self.assertEqual(argv[argv.index("--setting-sources") + 1], "")
        self.assertIn("--strict-mcp-config", argv)
        self.assertIn("--disable-slash-commands", argv)
        self.assertEqual(argv[argv.index("--output-format") + 1], "json")
        self.assertEqual(argv[argv.index("--model") + 1], "sonnet")
        self.assertIn("--json-schema", argv)
        # agy's Gemini model ids are never passed to claude
        self.assertNotIn("gemini-4-hydrogen-medium", argv)
        # transcript goes over stdin, not argv
        self.assertIn("secret plan", first["stdin"])
        self.assertFalse(any("secret plan" in a for a in argv))
        # isolated working directory (no project CLAUDE.md / campaign files)
        self.assertEqual(Path(first["cwd"]).resolve(), (self.tmp / "claude-cwd").resolve())
        self.assertNotIn("--resume", argv)

        self.assertEqual(second["argv"][second["argv"].index("--resume") + 1], "sess_claude_1")
        self.assertEqual(client.fallback_count, 2)

    def test_both_failing_reports_both_errors_with_agy_status(self) -> None:
        self._claude("fail")
        client = self._client("fail")
        with self.assertRaises(AgyUpstreamError) as ctx:
            client.ask(question="Status?", profile=PROFILE)
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("segmentation fault", ctx.exception.message)
        self.assertIn("claude fallback also failed", ctx.exception.message)
        self.assertIn("usage limit", ctx.exception.message)

    def test_missing_agy_and_missing_claude_keeps_503(self) -> None:
        os.environ["ADSTRATICA_CLAUDE_BIN"] = str(self.tmp / "no-such-claude")
        client = AgyClient(agy_bin=str(self.tmp / "no-such-agy"), cwd=self.campaign)
        with self.assertRaises(AgyUpstreamError) as ctx:
            client.ask(question="Status?", profile=PROFILE)
        self.assertEqual(ctx.exception.status_code, 503)

    def test_fallback_can_be_disabled(self) -> None:
        self._claude()
        os.environ["ADSTRATICA_LLM_FALLBACK"] = "none"
        client = self._client("quota")
        with self.assertRaises(AgyUpstreamError) as ctx:
            client.ask(question="Status?", profile=PROFILE)
        self.assertIn("RESOURCE_EXHAUSTED", ctx.exception.message)
        self.assertEqual([c["cli"] for c in self._calls()], ["agy"])
        # With no fallback, a quota cooldown must not block agy: the next call still tries agy
        with self.assertRaises(AgyUpstreamError):
            client.ask(question="Again?", profile=PROFILE)
        self.assertEqual([c["cli"] for c in self._calls()], ["agy", "agy"])

    def test_cancellation_is_not_retried_with_claude(self) -> None:
        self._claude()
        client = self._client("fail")
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(AgyUpstreamError) as ctx:
            client.analyze_batch(profile=PROFILE, lines=["[Me] hi"], cancel_event=cancel)
        self.assertEqual(ctx.exception.status_code, 499)
        self.assertEqual(self._calls(), [])

    def test_quota_error_detection(self) -> None:
        for msg in (
            "429 RESOURCE_EXHAUSTED",
            "status: RESOURCE_FAILURE",
            "You exceeded your current quota",
            "rate limit exceeded",
            "Too Many Requests",
            "out of tokens",
            "Claude usage limit reached",
        ):
            self.assertTrue(is_quota_error(msg), msg)
        for msg in ("segmentation fault", "Invalid JSON output from agy", "agy CLI timed out after 120s"):
            self.assertFalse(is_quota_error(msg), msg)


if __name__ == "__main__":
    unittest.main()
