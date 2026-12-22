"""LLM client integrating /home/prime/.local/bin/agy (Gemini 4 Hydrogen / Neon).

If agy fails for any reason (quota / RESOURCE_EXHAUSTED, crash, timeout, invalid or empty output),
the same prompt is retried through the `claude` CLI (Claude Code, print mode, no tools) and the
result is normalised to agy's output shape, so callers are unaffected. A quota/rate-limit style agy
failure also starts a shared cooldown during which agy is skipped and claude is used directly.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .config import (
    CLAUDE_FALLBACK_CWD,
    DEFAULT_AGY_BIN,
    DEFAULT_AGY_QUOTA_COOLDOWN_S,
    DEFAULT_CLAUDE_BIN,
    DEFAULT_MODEL,
    DEFAULT_RECAP_MODEL,
)

BATCH_JSON_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "notes": {"type": "string"},
            "rollingSummary": {"type": "string"},
            "cues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string"},
                        "title": {"type": "string"},
                        "text": {"type": "string"},
                    },
                    "required": ["text"],
                },
            },
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "type": {"type": "string"},
                        "aliases": {"type": "array", "items": {"type": "string"}},
                        "summary": {"type": "string"},
                    },
                    "required": ["name", "type"],
                },
            },
        },
        "required": ["notes", "cues", "entities"],
    }
)


class AgyUpstreamError(RuntimeError):
    """Raised when /home/prime/.local/bin/agy is missing, fails, times out, or returns invalid JSON."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


_FALLBACK_DISABLED_VALUES = frozenset({"0", "none", "off", "false", "no", "disabled"})

QUOTA_ERROR_RE = re.compile(
    r"RESOURCE[_ ]?EXHAUSTED|RESOURCE[_ ]?FAILURE|quota|rate[ _-]?limit|too many requests|"
    r"\b429\b|out of (?:tokens|credits)|credits? (?:exhausted|depleted)|usage limit|limit (?:reached|exceeded)",
    re.IGNORECASE,
)

# agy quotas are account-wide, so the cooldown is shared by every client/session in the process.
_agy_cooldown_lock = threading.Lock()
_agy_cooldown_until = 0.0


def is_quota_error(message: str) -> bool:
    return bool(QUOTA_ERROR_RE.search(message or ""))


def _agy_quota_cooldown_s() -> float:
    raw = os.environ.get("ADSTRATICA_AGY_QUOTA_COOLDOWN_S", "").strip()
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_AGY_QUOTA_COOLDOWN_S
    except ValueError:
        return DEFAULT_AGY_QUOTA_COOLDOWN_S


def start_agy_cooldown(seconds: float | None = None) -> None:
    global _agy_cooldown_until
    duration = _agy_quota_cooldown_s() if seconds is None else max(0.0, seconds)
    with _agy_cooldown_lock:
        _agy_cooldown_until = max(_agy_cooldown_until, time.monotonic() + duration)


def reset_agy_cooldown() -> None:
    global _agy_cooldown_until
    with _agy_cooldown_lock:
        _agy_cooldown_until = 0.0


def agy_cooldown_remaining() -> float:
    with _agy_cooldown_lock:
        return max(0.0, _agy_cooldown_until - time.monotonic())


def resolve_claude_bin(override: str | None = None) -> str | None:
    """Resolve the fallback `claude` CLI, or None when the fallback is disabled/unavailable."""
    if override is not None:
        trimmed = override.strip()
        return trimmed or None
    mode = os.environ.get("ADSTRATICA_LLM_FALLBACK", "claude").strip().lower()
    if mode in _FALLBACK_DISABLED_VALUES:
        return None
    env_bin = os.environ.get("ADSTRATICA_CLAUDE_BIN")
    if env_bin is not None:
        return env_bin.strip() or None
    if DEFAULT_CLAUDE_BIN.is_file():
        return str(DEFAULT_CLAUDE_BIN)
    return shutil.which("claude")


def _log(message: str) -> None:
    sys.stderr.write(f"[Adstratica Copilot] {message}\n")
    sys.stderr.flush()


def _short(text: str, limit: int = 300) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _run_cli(
    cmd: list[str],
    *,
    name: str,
    cwd: Path,
    timeout_s: float,
    cancel_event: threading.Event | None,
    stdin_text: str | None = None,
) -> tuple[int, str, str]:
    """Run an LLM CLI with timeout + cancellation; returns (returncode, stdout, stderr)."""
    if cancel_event is not None and cancel_event.is_set():
        raise AgyUpstreamError(499, f"{name} invocation cancelled")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as exc:
        raise AgyUpstreamError(502, f"Failed to execute {name} CLI: {exc}") from exc

    deadline = time.monotonic() + timeout_s
    stdout_str = ""
    stderr_str = ""
    pending_input = stdin_text
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
                raise AgyUpstreamError(499, f"{name} invocation cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                proc.wait(timeout=1.0)
                raise AgyUpstreamError(502, f"{name} CLI timed out after {timeout_s}s")
            step = min(0.1, remaining) if cancel_event is not None else remaining
            try:
                # input may only be passed on the first communicate() call
                stdout_str, stderr_str = proc.communicate(input=pending_input, timeout=step)
                break
            except subprocess.TimeoutExpired:
                pending_input = None
                continue
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)
    return proc.returncode, stdout_str, stderr_str


def resolve_agy_bin(override: str | None = None) -> str | None:
    if override is not None:
        trimmed = override.strip()
        return trimmed or None
    env_agy = os.environ.get("ADSTRATICA_AGY_BIN")
    if env_agy is not None and env_agy.strip():
        return env_agy.strip()
    if DEFAULT_AGY_BIN.is_file():
        return str(DEFAULT_AGY_BIN)
    host_agy = Path("/home/prime/.local/bin/agy")
    if host_agy.is_file():
        return str(host_agy)
    return shutil.which("agy")


def parse_copilot_response(text: str) -> tuple[str, str]:
    """Split markdown Gemini response into (notes, recommendations) sections."""
    notes_match = re.search(
        r"###\s*Notes\s*(.*?)(?=###\s*Recommendations|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    recs_match = re.search(
        r"###\s*Recommendations\s*(.*)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if not notes_match and not recs_match:
        return "", text.strip()
    notes = notes_match.group(1).strip() if notes_match else ""
    recs = recs_match.group(1).strip() if recs_match else ""
    return notes, recs


def extract_structured_payload(raw_output: Any) -> dict[str, Any]:
    """Extract {notes, cues, entities, rollingSummary} from dict, JSON string, or Markdown output safely."""
    if isinstance(raw_output, dict):
        notes = str(raw_output.get("notes", "")).strip()
        rolling_summary = str(raw_output.get("rollingSummary", "")).strip()
        cues = raw_output.get("cues") if isinstance(raw_output.get("cues"), list) else []
        entities = raw_output.get("entities") if isinstance(raw_output.get("entities"), list) else []
        return {
            "notes": notes,
            "cues": cues,
            "entities": entities,
            "rollingSummary": rolling_summary,
        }

    text = str(raw_output or "").strip()
    if not text:
        return {"notes": "", "cues": [], "entities": [], "rollingSummary": ""}

    # Try direct or embedded JSON parse
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    json_candidate = fenced.group(1) if fenced else text
    start = json_candidate.find("{")
    if start != -1:
        try:
            obj = json.loads(json_candidate[start:])
            if isinstance(obj, dict) and ("notes" in obj or "cues" in obj or "entities" in obj):
                notes = str(obj.get("notes", "")).strip()
                rolling_summary = str(obj.get("rollingSummary", "")).strip()
                cues = obj.get("cues") if isinstance(obj.get("cues"), list) else []
                entities = obj.get("entities") if isinstance(obj.get("entities"), list) else []
                return {
                    "notes": notes,
                    "cues": cues,
                    "entities": entities,
                    "rollingSummary": rolling_summary,
                }
            if isinstance(obj, dict) and json_candidate.strip().startswith("{"):
                # A bare JSON object without any expected field (e.g. "{}") is an empty analysis,
                # not Markdown: never turn its braces into a junk "cue".
                return {"notes": "", "cues": [], "entities": [], "rollingSummary": ""}
        except json.JSONDecodeError:
            pass

    notes, recs = parse_copilot_response(text)
    if not notes and not recs:
        notes = text
    cues: list[dict[str, Any]] = []
    if recs and recs.lower() != "none":
        for line in recs.splitlines():
            clean = line.strip().lstrip("-*•").strip()
            if clean and clean.lower() != "none":
                cues.append({"category": "cue", "title": "Copilot Cue", "text": clean})
    return {"notes": notes, "cues": cues, "entities": [], "rollingSummary": ""}


class AgyClient:
    """Invokes /home/prime/.local/bin/agy with --output-format json and --resume support."""

    def __init__(
        self,
        agy_bin: str | None = None,
        model: str = DEFAULT_MODEL,
        recap_model: str = DEFAULT_RECAP_MODEL,
        effort: str | None = None,
        cwd: Path | None = None,
        claude_bin: str | None = None,
        claude_model: str | None = None,
    ) -> None:
        self.agy_bin = agy_bin if agy_bin is not None else resolve_agy_bin()
        self.model = model
        self.recap_model = recap_model
        self.effort = effort
        self.cwd = cwd or Path.cwd()
        # None -> resolved at call time from ADSTRATICA_LLM_FALLBACK / ADSTRATICA_CLAUDE_BIN / PATH
        self._claude_bin_override = claude_bin
        self.claude_model = claude_model or (os.environ.get("ADSTRATICA_CLAUDE_MODEL") or "").strip() or None
        self.conversation_id: str | None = None
        self.claude_session_id: str | None = None
        self.last_provider: str | None = None
        self.fallback_count = 0
        self.total_tokens = 0
        self.turns = 0
        self._lock = threading.Lock()

    @property
    def claude_bin(self) -> str | None:
        return resolve_claude_bin(self._claude_bin_override)

    def invoke(
        self,
        prompt: str,
        *,
        model: str | None = None,
        timeout_s: float = 120.0,
        json_schema: str | None = None,
        resume: bool = True,
        cancel_event: threading.Event | None = None,
        skip_agy: bool = False,
    ) -> dict[str, Any]:
        """Run the prompt through agy, falling back to claude on any non-cancellation failure.

        Returns an agy-shaped dict ({response, structured_output?, conversation_id?, usage}) plus a
        "provider" key ("agy" or "claude").
        """
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise AgyUpstreamError(499, "agy invocation cancelled")

            agy_error: AgyUpstreamError | None = None
            cooldown = agy_cooldown_remaining()
            if skip_agy:
                agy_error = AgyUpstreamError(502, "agy result was unusable")
            elif cooldown > 0 and self.claude_bin:
                agy_error = AgyUpstreamError(
                    503, f"agy skipped: quota cooldown active for another {int(cooldown)}s"
                )
            else:
                try:
                    data = self._invoke_agy(
                        prompt,
                        model=model,
                        timeout_s=timeout_s,
                        json_schema=json_schema,
                        resume=resume,
                        cancel_event=cancel_event,
                    )
                    self.last_provider = "agy"
                    data["provider"] = "agy"
                    return data
                except AgyUpstreamError as exc:
                    if exc.status_code == 499:
                        raise
                    agy_error = exc
                    if is_quota_error(exc.message):
                        start_agy_cooldown()
                        _log(
                            f"agy quota/rate-limit error; skipping agy for {int(_agy_quota_cooldown_s())}s: "
                            f"{_short(exc.message)}"
                        )

            claude_bin = self.claude_bin
            if not claude_bin:
                raise agy_error
            _log(f"agy unavailable ({_short(agy_error.message, 160)}); falling back to claude")
            try:
                data = self._invoke_claude(
                    claude_bin,
                    prompt,
                    timeout_s=timeout_s,
                    json_schema=json_schema,
                    resume=resume,
                    cancel_event=cancel_event,
                )
            except AgyUpstreamError as claude_exc:
                if claude_exc.status_code == 499:
                    raise
                raise AgyUpstreamError(
                    agy_error.status_code,
                    f"{agy_error.message}; claude fallback also failed: {claude_exc.message}",
                ) from claude_exc
            self.last_provider = "claude"
            self.fallback_count += 1
            data["provider"] = "claude"
            return data

    def _invoke_agy(
        self,
        prompt: str,
        *,
        model: str | None,
        timeout_s: float,
        json_schema: str | None,
        resume: bool,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        if not self.agy_bin:
            raise AgyUpstreamError(503, "agy CLI is not configured or not found.")
        agy_path = Path(self.agy_bin)
        if not agy_path.is_file() or not os.access(agy_path, os.X_OK):
            raise AgyUpstreamError(503, f"agy CLI not found or not executable: {self.agy_bin}")

        cmd = [
            self.agy_bin,
            "--model",
            model or self.model,
            "--output-format",
            "json",
            "--disable-slash-commands",
        ]
        if self.effort:
            cmd.extend(["--effort", self.effort])
        if resume and self.conversation_id:
            cmd.extend(["--resume", self.conversation_id])
        if json_schema:
            cmd.extend(["--json-schema", json_schema])
        cmd.extend(["-p", prompt])

        returncode, stdout_str, stderr_str = _run_cli(
            cmd, name="agy", cwd=self.cwd, timeout_s=timeout_s, cancel_event=cancel_event
        )
        if returncode != 0:
            err = stderr_str.strip() or stdout_str.strip() or f"exit code {returncode}"
            raise AgyUpstreamError(502, f"agy exited with code {returncode}: {err}")

        raw = stdout_str.strip()
        start = raw.find("{")
        if start == -1:
            raise AgyUpstreamError(502, f"Unexpected non-JSON output from agy: {raw[:300]}")
        try:
            data = json.loads(raw[start:])
        except json.JSONDecodeError as exc:
            raise AgyUpstreamError(502, f"Invalid JSON output from agy: {exc}") from exc
        if not isinstance(data, dict):
            raise AgyUpstreamError(502, "agy JSON output must be a JSON object")
        # Some failures (e.g. RESOURCE_EXHAUSTED) are reported inside a JSON body with exit code 0
        err_field = data.get("error")
        if err_field and data.get("response") in (None, "") and data.get("structured_output") is None:
            detail = err_field if isinstance(err_field, str) else json.dumps(err_field)
            raise AgyUpstreamError(502, f"agy returned an error: {detail[:500]}")

        if resume and data.get("conversation_id"):
            self.conversation_id = str(data["conversation_id"])
        usage = data.get("usage") or {}
        self.total_tokens += int(usage.get("output_tokens", 0) or 0)
        self.turns += 1
        return data

    def _invoke_claude(
        self,
        claude_bin: str,
        prompt: str,
        *,
        timeout_s: float,
        json_schema: str | None,
        resume: bool,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        claude_path = Path(claude_bin)
        if not claude_path.is_file() or not os.access(claude_path, os.X_OK):
            raise AgyUpstreamError(503, f"claude CLI not found or not executable: {claude_bin}")

        # Locked-down print mode: no tools, no MCP servers, no skills/slash commands, no settings
        # (hooks/plugins), run from an empty directory so no project CLAUDE.md is loaded. The prompt
        # is sent on stdin so long recaps cannot hit the argv length limit.
        cmd = [
            claude_bin,
            "-p",
            "--output-format",
            "json",
            "--tools",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--setting-sources",
            "",
        ]
        if self.claude_model:
            cmd.extend(["--model", self.claude_model])
        if resume and self.claude_session_id:
            cmd.extend(["--resume", self.claude_session_id])
        if json_schema:
            cmd.extend(["--json-schema", json_schema])

        try:
            CLAUDE_FALLBACK_CWD.mkdir(parents=True, exist_ok=True, mode=0o700)
            claude_cwd = CLAUDE_FALLBACK_CWD
        except OSError:
            claude_cwd = self.cwd

        returncode, stdout_str, stderr_str = _run_cli(
            cmd,
            name="claude",
            cwd=claude_cwd,
            timeout_s=timeout_s,
            cancel_event=cancel_event,
            stdin_text=prompt,
        )

        raw = stdout_str.strip()
        data: Any = None
        start = raw.find("{")
        if start != -1:
            try:
                data = json.loads(raw[start:])
            except json.JSONDecodeError:
                data = None
        if not isinstance(data, dict):
            err = stderr_str.strip() or raw or f"exit code {returncode}"
            raise AgyUpstreamError(502, f"claude exited with code {returncode}: {_short(err, 500)}")
        if returncode != 0 or data.get("is_error") or data.get("subtype") not in (None, "success"):
            detail = data.get("result") or data.get("api_error_status") or data.get("subtype") or stderr_str
            raise AgyUpstreamError(502, f"claude returned an error: {_short(str(detail), 500)}")

        if resume and data.get("session_id"):
            self.claude_session_id = str(data["session_id"])
        usage = data.get("usage") or {}
        self.total_tokens += int(usage.get("output_tokens", 0) or 0)
        self.turns += 1
        normalized: dict[str, Any] = {
            "response": str(data.get("result") or ""),
            "usage": {"output_tokens": int(usage.get("output_tokens", 0) or 0)},
        }
        if data.get("structured_output") is not None:
            normalized["structured_output"] = data["structured_output"]
        return normalized

    def analyze_batch(
        self,
        *,
        profile: dict[str, Any],
        lines: list[str],
        context_text: str = "",
        rolling_summary: str = "",
        resume: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        chunk = "\n".join(lines).strip()
        if not chunk:
            return {"notes": "", "cues": [], "entities": [], "rollingSummary": rolling_summary}

        speakers = ", ".join(profile.get("speakerLabels") or ["[Me]", "[Other]"])
        sections = ", ".join(profile.get("outputSections") or ["Notes", "Cues"])
        entity_types = list(profile.get("entityTypes") or ["Concept"])
        ctx_block = f"\n=== CONTEXT ===\n{context_text}\n=== END CONTEXT ===\n" if context_text else ""
        summary_block = (
            f"\n=== ROLLING SUMMARY SO FAR ===\n{rolling_summary}\n=== END ROLLING SUMMARY ===\n"
            if rolling_summary
            else ""
        )

        prompt = (
            f"You are an Adstratica live audio copilot using profile '{profile.get('name')}'.\n"
            f"Instructions: {profile.get('promptInstructions')}\n"
            f"Speaker labels: {speakers}. Output sections: {sections}. Entity types: {', '.join(entity_types)}.\n"
            "Do NOT invoke any tools or inspect files. Respond in the same language as the transcript.\n"
            "Return valid JSON matching the schema with 'notes' (concise markdown capturing NEW developments), "
            "'cues' (1-3 actionable recommendations), 'entities' (named concepts/NPCs/locations/items/tasks detected), "
            "and 'rollingSummary' (updated cumulative 3-6 sentence summary of the recording so far).\n"
            f"{ctx_block}{summary_block}\n=== TRANSCRIPT BATCH ===\n{chunk}"
        )

        data = self.invoke(
            prompt,
            model=str(profile.get("defaultModel") or self.model),
            json_schema=BATCH_JSON_SCHEMA,
            resume=resume,
            cancel_event=cancel_event,
        )
        payload_source = (
            data.get("structured_output")
            if data.get("structured_output") is not None
            else data.get("response", "")
        )
        parsed = extract_structured_payload(payload_source)
        if (
            not parsed["notes"]
            and not parsed["cues"]
            and not parsed["entities"]
            and data.get("provider") == "agy"
            and self.claude_bin
        ):
            data = self.invoke(
                prompt,
                json_schema=BATCH_JSON_SCHEMA,
                resume=resume,
                cancel_event=cancel_event,
                skip_agy=True,
            )
            payload_source = (
                data.get("structured_output")
                if data.get("structured_output") is not None
                else data.get("response", "")
            )
            parsed = extract_structured_payload(payload_source)
        if not parsed["notes"] and not parsed["cues"] and not parsed["entities"]:
            raise AgyUpstreamError(502, f"{data.get('provider', 'agy')} returned empty structured analysis")
        return parsed

    def ask(
        self,
        *,
        question: str,
        profile: dict[str, Any],
        context_text: str = "",
        transcript_lines: list[str] | None = None,
    ) -> str:
        ctx_block = f"Context:\n{context_text}\n\n" if context_text else ""
        recent = "\n".join((transcript_lines or [])[-12:])
        tr_block = f"Recent transcript:\n{recent}\n\n" if recent else ""
        prompt = (
            f"You are a concise live copilot ({profile.get('name')}). Do not invoke tools.\n"
            f"{ctx_block}{tr_block}Question: {question}"
        )
        data = self.invoke(prompt, model=str(profile.get("defaultModel") or self.model))
        reply = str(data.get("response", "")).strip()
        if not reply:
            raise AgyUpstreamError(502, f"{data.get('provider', 'agy')} returned an empty answer")
        return reply

    def generate_recap(
        self,
        *,
        profile: dict[str, Any],
        transcript_lines: list[str],
        notes_lines: list[str],
        context_text: str = "",
        rolling_summary: str = "",
        resume: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> str:
        sections = ", ".join(profile.get("outputSections") or ["Summary", "Key Points", "Next Steps"])
        transcript = "\n".join(transcript_lines)
        if len(transcript) > 48000:
            transcript = (
                transcript[:24000]
                + "\n\n[... middle transcript condensed into Notes & Rolling Summary ...]\n\n"
                + transcript[-24000:]
            )
        notes = "\n".join(notes_lines)
        ctx_block = f"Context:\n{context_text}\n\n" if context_text else ""
        summary_block = f"Rolling Summary:\n{rolling_summary}\n\n" if rolling_summary else ""
        prompt = (
            f"Write a structured Markdown session recap for profile '{profile.get('name')}' "
            f"with sections ({sections}). Do not invoke tools.\n\n"
            f"{ctx_block}{summary_block}Notes:\n{notes}\n\nTranscript:\n{transcript}\n"
        )
        data = self.invoke(
            prompt,
            model=str(profile.get("recapModel") or self.recap_model),
            timeout_s=180.0,
            resume=resume,
            cancel_event=cancel_event,
        )
        reply = str(data.get("response", "")).strip()
        if not reply:
            raise AgyUpstreamError(502, f"{data.get('provider', 'agy')} returned an empty recap")
        return reply
