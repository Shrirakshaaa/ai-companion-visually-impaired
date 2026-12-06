"""Privacy-by-design utilities: ephemeral frame processing and local biometric consent."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ai_companion.config import PrivacyConfig


def sanitize_filename(name: str) -> str:
    """Sanitize a label into a safe filesystem stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned.lower() or "unnamed"


class PrivacyGuard:
    """Enforces ephemeral frame handling and offline-first data boundaries."""

    def __init__(self, config: PrivacyConfig | None = None) -> None:
        self.config = config or PrivacyConfig()

    def should_persist_frame(self) -> bool:
        """Return True only when ephemeral frame mode is explicitly disabled."""
        return not self.config.ephemeral_frames

    def cleanup_temp_file(self, path: str | Path) -> bool:
        """Delete temporary captured image files when ephemeral mode is active."""
        if not self.config.ephemeral_frames:
            return False
        target = Path(path)
        if target.exists() and target.is_file():
            target.unlink()
            return True
        return False

    @staticmethod
    def anonymize_identifier(raw_id: str, salt: str = "ai-companion-local") -> str:
        """Create a deterministic SHA-256 pseudonym for local audit logs."""
        digest = hashlib.sha256(f"{salt}:{raw_id}".encode("utf-8")).hexdigest()
        return digest[:16]
