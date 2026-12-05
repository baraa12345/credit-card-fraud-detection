"""SHA-256 utilities and the artifact manifest."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class HashMismatchError(RuntimeError):
    pass


def verify_hash(path: str | Path, expected: str) -> str:
    """Byte-level check. Reads raw bytes only; never parses the file."""
    actual = sha256_file(path)
    if actual != expected:
        raise HashMismatchError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


class Manifest:
    """JSON manifest of output artifacts and their SHA-256 hashes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.entries = json.loads(self.path.read_text()) if self.path.exists() else {}

    def add(self, file: str | Path, note: str = "") -> str:
        file = Path(file)
        digest = sha256_file(file)
        self.entries[str(file.relative_to(self.path.parent)) if file.is_relative_to(self.path.parent) else str(file)] = {
            "sha256": digest, "bytes": file.stat().st_size,
            "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note}
        self.save()
        return digest

    def verify(self) -> dict:
        bad = {}
        for rel, e in self.entries.items():
            p = self.path.parent / rel if not Path(rel).is_absolute() else Path(rel)
            if not p.exists() or sha256_file(p) != e["sha256"]:
                bad[rel] = "missing" if not p.exists() else "changed"
        return bad

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.entries, indent=1, sort_keys=True))
        tmp.replace(self.path)
