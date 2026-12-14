"""Built-in and user-editable Copilot use-case profiles."""

from __future__ import annotations

import copy
import json
import secrets
import threading
from pathlib import Path
from typing import Any

from .config import DEFAULT_MODEL, DEFAULT_RECAP_MODEL

BUILTIN_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "id": "school-lecture",
        "name": "School Class / Lecture",
        "builtIn": True,
        "description": "Structured lecture notes, theorems, formulas, deadlines, and study cues.",
        "promptInstructions": "Extract definitions, theorems/formulas, assignments/deadlines, and study cues.",
        "outputSections": ["Definitions", "Formulas", "Deadlines", "Study Cues"],
        "entityTypes": ["Concept", "Formula", "Theorem", "Assignment"],
        "noteTemplate": "## Lecture Notes\n{notes}\n",
        "speakerLabels": ["[Lecturer]", "[Student]"],
        "defaultModel": DEFAULT_MODEL,
        "recapModel": DEFAULT_RECAP_MODEL,
    },
    {
        "id": "general-notes",
        "name": "General Note-Taking",
        "builtIn": True,
        "description": "Key takeaways, action items, topics/entities, and follow-up cues.",
        "promptInstructions": "Summarize key takeaways, action items, and relevant entities.",
        "outputSections": ["Key Takeaways", "Action Items", "Follow-Up Cues"],
        "entityTypes": ["Topic", "Person", "Task", "Concept"],
        "noteTemplate": "## Notes\n{notes}\n",
        "speakerLabels": ["[Me]", "[Other]"],
        "defaultModel": DEFAULT_MODEL,
        "recapModel": DEFAULT_RECAP_MODEL,
    },
    {
        "id": "meeting",
        "name": "Meeting",
        "builtIn": True,
        "description": "Decisions, action items with owners/dates, open questions, and blockers.",
        "promptInstructions": "Capture decisions, action items with owners, blockers, and open questions.",
        "outputSections": ["Decisions", "Action Items", "Blockers", "Open Questions"],
        "entityTypes": ["Person", "Project", "Decision", "Blocker"],
        "noteTemplate": "## Meeting Notes\n{notes}\n",
        "speakerLabels": ["[Me]", "[Participant]"],
        "defaultModel": DEFAULT_MODEL,
        "recapModel": DEFAULT_RECAP_MODEL,
    },
    {
        "id": "ttrpg-session",
        "name": "TTRPG Session",
        "builtIn": True,
        "description": "First-class TTRPG copilot with [Me]/[Party] framing, NPCs, quests, lore & tactical cues.",
        "promptInstructions": "Track plot developments, NPCs, locations, clues, loot, quests, and tactical cues.",
        "outputSections": ["Session Notes", "Quests & Clues", "Tactical & Lore Cues"],
        "entityTypes": ["NPC", "Location", "Quest", "Item", "Faction"],
        "noteTemplate": "## TTRPG Session Notes\n{notes}\n",
        "speakerLabels": ["[Me]", "[Party]"],
        "defaultModel": DEFAULT_MODEL,
        "recapModel": DEFAULT_RECAP_MODEL,
    },
)


BUILTIN_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in BUILTIN_PROFILES}


class ProfileError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _validate_string_list(
    raw: Any,
    field_name: str,
    default: list[str] | None = None,
) -> list[str]:
    if raw is None and default is not None:
        return list(default)
    if not isinstance(raw, list):
        raise ProfileError(400, f"{field_name} must be an array of non-empty strings")
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ProfileError(400, f"{field_name} entries must be non-empty strings")
        cleaned.append(item.strip())
    if not cleaned:
        raise ProfileError(400, f"{field_name} must contain at least one entry")
    return cleaned


class ProfileStore:
    """Thread-safe profile registry seeding the 4 built-in profiles and persisting custom profiles."""

    def __init__(self, storage_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._storage_path = storage_path
        self._profiles: dict[str, dict[str, Any]] = {
            p["id"]: copy.deepcopy(p) for p in BUILTIN_PROFILES
        }
        if storage_path is not None and storage_path.is_file():
            self._load_custom(storage_path)

    def _load_custom(self, path: Path) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, list):
            return
        for item in raw:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id", "")).strip()
            if not pid:
                continue
            is_builtin = pid in BUILTIN_BY_ID
            base = BUILTIN_BY_ID[pid] if is_builtin else {}
            self._profiles[pid] = {
                "id": pid,
                "name": str(item.get("name", base.get("name", pid))),
                "builtIn": is_builtin,
                "description": str(item.get("description", base.get("description", ""))),
                "promptInstructions": str(
                    item.get("promptInstructions", base.get("promptInstructions", ""))
                ),
                "outputSections": list(
                    item.get("outputSections") or base.get("outputSections") or ["Notes", "Cues"]
                ),
                "entityTypes": list(
                    item.get("entityTypes") or base.get("entityTypes") or ["Concept"]
                ),
                "noteTemplate": str(
                    item.get("noteTemplate") or base.get("noteTemplate") or "## Notes\n{notes}\n"
                ),
                "speakerLabels": list(
                    item.get("speakerLabels") or base.get("speakerLabels") or ["[Me]", "[Other]"]
                ),
                "defaultModel": str(
                    item.get("defaultModel") or base.get("defaultModel") or DEFAULT_MODEL
                ),
                "recapModel": str(
                    item.get("recapModel") or base.get("recapModel") or DEFAULT_RECAP_MODEL
                ),
            }

    def _save_custom(self) -> None:
        if self._storage_path is None:
            return
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        persisted = [
            p
            for p in self._profiles.values()
            if (not p.get("builtIn")) or (p != BUILTIN_BY_ID.get(p["id"]))
        ]
        tmp = self._storage_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(persisted, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._storage_path)

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(p) for p in self._profiles.values()]

    def get_profile(self, profile_id: str) -> dict[str, Any] | None:
        with self._lock:
            prof = self._profiles.get(profile_id)
            return copy.deepcopy(prof) if prof else None

    def create_profile(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ProfileError(400, "Profile payload must be a JSON object")
        pid = str(body.get("id") or "").strip() or f"custom-{secrets.token_hex(4)}"
        name = str(body.get("name") or "").strip()
        instructions = str(
            body.get("promptInstructions")
            or body.get("systemPrompt")
            or ""
        ).strip()
        if not name or not instructions:
            raise ProfileError(400, "name and promptInstructions are required")

        output_sections = _validate_string_list(
            body.get("outputSections"), "outputSections", ["Notes", "Cues"]
        )
        entity_types = _validate_string_list(
            body.get("entityTypes"), "entityTypes", ["Concept"]
        )
        speaker_labels = _validate_string_list(
            body.get("speakerLabels"), "speakerLabels", ["[Me]", "[Other]"]
        )

        with self._lock:
            if pid in self._profiles:
                raise ProfileError(409, f"Profile '{pid}' already exists")
            profile = {
                "id": pid,
                "name": name,
                "builtIn": False,
                "description": str(body.get("description") or ""),
                "promptInstructions": instructions,
                "outputSections": output_sections,
                "entityTypes": entity_types,
                "noteTemplate": str(body.get("noteTemplate") or "## Notes\n{notes}\n"),
                "speakerLabels": speaker_labels,
                "defaultModel": str(body.get("defaultModel") or body.get("llmModel") or DEFAULT_MODEL),
                "recapModel": str(body.get("recapModel") or DEFAULT_RECAP_MODEL),
            }
            self._profiles[pid] = profile
            self._save_custom()
            return copy.deepcopy(profile)

    def update_profile(self, profile_id: str, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ProfileError(400, "Profile payload must be a JSON object")
        with self._lock:
            existing = self._profiles.get(profile_id)
            if not existing:
                raise ProfileError(404, f"Profile '{profile_id}' not found")
            updated = copy.deepcopy(existing)
            if "systemPrompt" in body and "promptInstructions" not in body:
                body = {**body, "promptInstructions": body["systemPrompt"]}
            if "llmModel" in body and "defaultModel" not in body:
                body = {**body, "defaultModel": body["llmModel"]}
            for field_name in (
                "name",
                "description",
                "promptInstructions",
                "outputSections",
                "entityTypes",
                "noteTemplate",
                "speakerLabels",
                "defaultModel",
                "recapModel",
            ):
                if field_name in body and body[field_name] is not None:
                    val = body[field_name]
                    if field_name in ("name", "promptInstructions") and not str(val).strip():
                        raise ProfileError(400, f"{field_name} cannot be blank")
                    if field_name in ("outputSections", "entityTypes", "speakerLabels"):
                        val = _validate_string_list(val, field_name)
                    updated[field_name] = val
            self._profiles[profile_id] = updated
            self._save_custom()
            return copy.deepcopy(updated)

    def delete_profile(self, profile_id: str) -> None:
        with self._lock:
            existing = self._profiles.get(profile_id)
            if not existing:
                raise ProfileError(404, f"Profile '{profile_id}' not found")
            if existing.get("builtIn"):
                raise ProfileError(403, f"Built-in profile '{profile_id}' cannot be deleted")
            self._profiles.pop(profile_id, None)
            self._save_custom()
