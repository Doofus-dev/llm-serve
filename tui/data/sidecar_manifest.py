"""Content-hash dedup for sidecar GGUFs (projectors and MTP drafts).

Sidecar files (mmproj-*.gguf, mtp-*.gguf) are stored under
``models_dir/_mmproj/<sha256>.gguf`` and ``models_dir/_mtp/<sha256>.gguf``
keyed by content hash, not filename. This module manages the
``sidecar_manifest.json`` that maps model slugs to the sha256 of their
sidecars.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

MANIFEST_NAME = "sidecar_manifest.json"


def manifest_path(models_dir: Path) -> Path:
    return models_dir / MANIFEST_NAME


def load_manifest(models_dir: Path) -> dict[str, dict[str, str]]:
    """Load the sidecar manifest. Returns {slug: {kind: sha256}}."""
    path = manifest_path(models_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, dict[str, str]] = {}
    for slug, entry in data.items():
        if not isinstance(entry, dict):
            continue
        sidecars: dict[str, str] = {}
        for kind, sha in entry.items():
            if isinstance(sha, str) and sha:
                sidecars[str(kind)] = sha
        if sidecars:
            out[str(slug)] = sidecars
    return out


def save_manifest(models_dir: Path, manifest: dict[str, dict[str, str]]) -> None:
    path = manifest_path(models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def record_sidecar(
    models_dir: Path,
    slug: str,
    kind: str,
    sha256: str,
) -> None:
    """Record a sidecar sha256 for a model slug."""
    manifest = load_manifest(models_dir)
    entry = manifest.setdefault(slug, {})
    entry[kind] = sha256
    save_manifest(models_dir, manifest)


def remove_sidecar(models_dir: Path, slug: str, kind: str) -> None:
    """Remove a sidecar sha256 for a model slug."""
    manifest = load_manifest(models_dir)
    entry = manifest.get(slug)
    if not entry:
        return
    entry.pop(kind, None)
    if not entry:
        manifest.pop(slug, None)
    else:
        manifest[slug] = entry
    save_manifest(models_dir, manifest)


def get_sidecar_sha(models_dir: Path, slug: str, kind: str) -> str:
    """Return the recorded sha256 for a model's sidecar, or empty string."""
    manifest = load_manifest(models_dir)
    entry = manifest.get(slug)
    if not entry:
        return ""
    return entry.get(kind, "")


def dedup_dir(models_dir: Path, kind: str) -> Path:
    """Return the dedup directory for a sidecar kind."""
    if kind == "mmproj":
        return models_dir / "_mmproj"
    if kind == "mtp":
        return models_dir / "_mtp"
    return models_dir / f"_{kind}"


def dedup_path(models_dir: Path, kind: str, sha256: str) -> Path:
    """Return the content-hash path for a sidecar."""
    return dedup_dir(models_dir, kind) / f"{sha256}.gguf"


def ensure_dedup_file(
    models_dir: Path,
    kind: str,
    sha256: str,
    source_path: Path,
) -> Path:
    """Copy a sidecar to the content-hash dedup location.

    Returns the dedup path. If the dedup file already exists, the source is
    not copied (content is identical by definition). If the source does not
    exist, returns the dedup path anyway (it may already exist).
    """
    dest = dedup_path(models_dir, kind, sha256)
    if dest.is_file():
        return dest
    if not source_path.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    import shutil

    shutil.copy2(source_path, dest)
    return dest


def sidecar_path_for(
    models_dir: Path,
    slug: str,
    kind: str,
) -> Path | None:
    """Resolve a sidecar path from the manifest. Returns None if not found."""
    sha = get_sidecar_sha(models_dir, slug, kind)
    if not sha:
        return None
    path = dedup_path(models_dir, kind, sha)
    if path.is_file():
        return path
    return None
