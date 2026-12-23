"""0600 bearer token management and constant-time request authorization."""

from __future__ import annotations

import hmac
import os
import secrets
import stat
from pathlib import Path


def _write_token_0600(token_path: Path, token: str) -> None:
    token_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(token_path.parent, 0o700)
    except OSError:
        pass

    fd = os.open(
        str(token_path),
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o600,
    )
    try:
        os.write(fd, (token + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(token_path, 0o600)


def ensure_token(token_path: Path) -> str:
    """Load or create a >=32-char CSPRNG bearer token with strict 0o600 permissions.

    If a pre-existing token file has overly permissive group/other bits (e.g. 0o644),
    rotate to a fresh CSPRNG token and tighten permissions to 0o600.
    """
    token_path = token_path.expanduser()
    if token_path.exists():
        st = token_path.stat()
        mode = stat.S_IMODE(st.st_mode)
        if (mode & 0o077) != 0:
            # Tighten and rotate compromised/world-readable token
            new_tok = secrets.token_hex(32)
            _write_token_0600(token_path, new_tok)
            return new_tok

        existing = token_path.read_text(encoding="utf-8", errors="replace").strip()
        if len(existing) >= 32:
            if mode != 0o600:
                os.chmod(token_path, 0o600)
            return existing

    new_tok = secrets.token_hex(32)
    _write_token_0600(token_path, new_tok)
    return new_tok


def verify_bearer_header(auth_header: str | None, expected_token: str) -> bool:
    if not auth_header or not expected_token:
        return False
    stripped = auth_header.strip()
    if not stripped.lower().startswith("bearer "):
        return False
    candidate = stripped[7:].strip()
    if not candidate:
        return False
    return hmac.compare_digest(
        candidate.encode("utf-8"),
        expected_token.encode("utf-8"),
    )
