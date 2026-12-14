"""LLM client integrating /home/prime/.local/bin/agy (Gemini 4 Hydrogen / Neon)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from .config import DEFAULT_AGY_BIN, DEFAULT_MODEL, DEFAULT_RECAP_MODEL

BATCH_JSON_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "notes": {"type": "string"},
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
    """Extract {notes, cues, entities} from dict, JSON string, or Markdown output safely."""
    if isinstance(raw_output, dict):
        notes = str(raw_output.get("notes", "")).strip()
        cues = raw_output.get("cues") if isinstance(raw_output.get("cues"), list) else []
        entities = raw_output.get("entities") if isinstance(raw_output.get("entities"), list) else []
        return {"notes": notes, "cues": cues, "entities": entities}

    text = str(raw_output or "").strip()
    if not text:
        return {"notes": "", "cues": [], "entities": []}

    # Try direct or embedded JSON parse
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    json_candidate = fenced.group(1) if fenced else text
    start = json_candidate.find("{")
    if start != -1:
        try:
            obj = json.loads(json_candidate[start:])
            if isinstance(obj, dict) and ("notes" in obj or "cues" in obj or "entities" in obj):
                notes = str(obj.get("notes", "")).strip()
                cues = obj.get("cues") if isinstance(obj.get("cues"), list) else []
                entities = obj.get("entities") if isinstance(obj.get("entities"), list) else []
                return {"notes": notes, "cues": cues, "entities": entities}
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
    return {"notes": notes, "cues": cues, "entities": []}


class AgyClient:
    """Invokes /home/prime/.local/bin/agy with --output-format json and --resume support."""

    def __init__(
        self,
        agy_bin: str | None = None,
        model: str = DEFAULT_MODEL,
        recap_model: str = DEFAULT_RECAP_MODEL,
        effort: str | None = None,
        cwd: Path | None = None,
    ) -> None:
        self.agy_bin = agy_bin if agy_bin is not None else resolve_agy_bin()
        self.model = model
        self.recap_model = recap_model
        self.effort = effort
        self.cwd = cwd or Path.cwd()
        self.conversation_id: str | None = None
        self.total_tokens = 0
        self.turns = 0
        self._lock = threading.Lock()

    def invoke(
        self,
        prompt: str,
        *,
        model: str | None = None,
        timeout_s: float = 120.0,
        json_schema: str | None = None,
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
        if self.conversation_id:
            cmd.extend(["--resume", self.conversation_id])
        if json_schema:
            cmd.extend(["--json-schema", json_schema])
        cmd.extend(["-p", prompt])

        with self._lock:
            try:
                res = subprocess.run(
                    cmd,
                    cwd=str(self.cwd),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise AgyUpstreamError(502, f"agy CLI timed out after {timeout_s}s") from exc
            except OSError as exc:
                raise AgyUpstreamError(502, f"Failed to execute agy CLI: {exc}") from exc

            if res.returncode != 0:
                err = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
                raise AgyUpstreamError(502, f"agy exited with code {res.returncode}: {err}")

            raw = res.stdout.strip()
            start = raw.find("{")
            if start == -1:
                raise AgyUpstreamError(502, f"Unexpected non-JSON output from agy: {raw[:300]}")
            try:
                data = json.loads(raw[start:])
            except json.JSONDecodeError as exc:
                raise AgyUpstreamError(502, f"Invalid JSON output from agy: {exc}") from exc
            if not isinstance(data, dict):
                raise AgyUpstreamError(502, "agy JSON output must be a JSON object")

            if data.get("conversation_id"):
                self.conversation_id = str(data["conversation_id"])
            usage = data.get("usage") or {}
            self.total_tokens += int(usage.get("output_tokens", 0))
            self.turns += 1
            return data

    def analyze_batch(
        self,
        *,
        profile: dict[str, Any],
        lines: list[str],
        context_text: str = "",
    ) -> dict[str, Any]:
        chunk = "\n".join(lines).strip()
        if not chunk:
            return {"notes": "", "cues": [], "entities": []}

        speakers = ", ".join(profile.get("speakerLabels") or ["[Me]", "[Other]"])
        sections = ", ".join(profile.get("outputSections") or ["Notes", "Cues"])
        entity_types = list(profile.get("entityTypes") or ["Concept"])
        ctx_block = f"\n=== CONTEXT ===\n{context_text}\n=== END CONTEXT ===\n" if context_text else ""

        prompt = (
            f"You are an Adstratica live audio copilot using profile '{profile.get('name')}'.\n"
            f"Instructions: {profile.get('promptInstructions')}\n"
            f"Speaker labels: {speakers}. Output sections: {sections}. Entity types: {', '.join(entity_types)}.\n"
            "Do NOT invoke any tools or inspect files. Respond in the same language as the transcript.\n"
            "Return valid JSON matching the schema with 'notes' (concise markdown), 'cues' (1-3 actionable recommendations), "
            "and 'entities' (named concepts/NPCs/locations/items/tasks detected).\n"
            f"{ctx_block}\n=== TRANSCRIPT BATCH ===\n{chunk}"
        )

        data = self.invoke(
            prompt,
            model=str(profile.get("defaultModel") or self.model),
            json_schema=BATCH_JSON_SCHEMA,
        )
        payload_source = (
            data.get("structured_output")
            if data.get("structured_output") is not None
            else data.get("response", "")
        )
        parsed = extract_structured_payload(payload_source)
        if not parsed["notes"] and not parsed["cues"] and not parsed["entities"]:
            raise AgyUpstreamError(502, "agy returned empty structured analysis")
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
            raise AgyUpstreamError(502, "agy returned an empty answer")
        return reply

    def generate_recap(
        self,
        *,
        profile: dict[str, Any],
        transcript_lines: list[str],
        notes_lines: list[str],
        context_text: str = "",
    ) -> str:
        sections = ", ".join(profile.get("outputSections") or ["Summary", "Key Points", "Next Steps"])
        transcript = "\n".join(transcript_lines)
        notes = "\n".join(notes_lines)
        ctx_block = f"Context:\n{context_text}\n\n" if context_text else ""
        prompt = (
            f"Write a structured Markdown session recap for profile '{profile.get('name')}' "
            f"with sections ({sections}). Do not invoke tools.\n\n"
            f"{ctx_block}Notes:\n{notes}\n\nTranscript:\n{transcript}\n"
        )
        data = self.invoke(
            prompt,
            model=str(profile.get("recapModel") or self.recap_model),
            timeout_s=180.0,
        )
        reply = str(data.get("response", "")).strip()
        if not reply:
            raise AgyUpstreamError(502, "agy returned an empty recap")
        return reply
