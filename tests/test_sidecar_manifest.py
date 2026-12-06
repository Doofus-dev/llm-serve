"""Tests for content-hash sidecar dedup (sidecar_manifest.py)."""

import json
import tempfile
import unittest
from pathlib import Path

from tui.data.sidecar_manifest import (
    MANIFEST_NAME,
    dedup_path,
    ensure_dedup_file,
    get_sidecar_sha,
    load_manifest,
    manifest_path,
    record_sidecar,
    remove_sidecar,
    save_manifest,
    sidecar_path_for,
)


class ManifestPathTests(unittest.TestCase):
    def test_manifest_path_is_sidecar_manifest_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            self.assertEqual(manifest_path(models_dir), models_dir / MANIFEST_NAME)


class LoadManifestTests(unittest.TestCase):
    def test_missing_file_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_manifest(Path(tmp)), {})

    def test_corrupt_json_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            (models_dir / MANIFEST_NAME).write_text("not json {")
            self.assertEqual(load_manifest(models_dir), {})

    def test_non_dict_root_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            (models_dir / MANIFEST_NAME).write_text(json.dumps(["a", "b"]))
            self.assertEqual(load_manifest(models_dir), {})

    def test_skips_non_dict_entries_and_bad_sha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            (models_dir / MANIFEST_NAME).write_text(json.dumps({
                "good": {"mmproj": "a" * 64, "mtp": "b" * 64},
                "bad-entry": "not-a-dict",
                "bad-sha": {"mmproj": ""},
                "bad-sha2": {"mmproj": 123},
            }))
            manifest = load_manifest(models_dir)
            self.assertEqual(manifest, {"good": {"mmproj": "a" * 64, "mtp": "b" * 64}})


class DedupPathTests(unittest.TestCase):
    def test_dedup_path_uses_kind_dir_and_sha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            sha = "c" * 64
            self.assertEqual(
                dedup_path(models_dir, "mmproj", sha),
                models_dir / "_mmproj" / f"{sha}.gguf",
            )
            self.assertEqual(
                dedup_path(models_dir, "mtp", sha),
                models_dir / "_mtp" / f"{sha}.gguf",
            )


class EnsureDedupFileTests(unittest.TestCase):
    def test_copies_source_to_dedup_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            source = models_dir / "unsloth" / "mmproj-BF16.gguf"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"payload")
            sha = "d" * 64
            dest = ensure_dedup_file(models_dir, "mmproj", sha, source)
            self.assertEqual(dest, dedup_path(models_dir, "mmproj", sha))
            self.assertEqual(dest.read_bytes(), b"payload")

    def test_existing_dedup_file_is_not_recopied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            sha = "e" * 64
            dest = dedup_path(models_dir, "mmproj", sha)
            dest.parent.mkdir(parents=True)
            dest.write_bytes(b"existing")
            source = models_dir / "unsloth" / "mmproj-BF16.gguf"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"new-source")
            result = ensure_dedup_file(models_dir, "mmproj", sha, source)
            self.assertEqual(result, dest)
            self.assertEqual(dest.read_bytes(), b"existing")

    def test_missing_source_returns_dest_without_copying(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            sha = "f" * 64
            source = models_dir / "unsloth" / "mmproj-BF16.gguf"
            dest = ensure_dedup_file(models_dir, "mmproj", sha, source)
            self.assertEqual(dest, dedup_path(models_dir, "mmproj", sha))
            self.assertFalse(dest.is_file())


class RecordSidecarTests(unittest.TestCase):
    def test_record_and_get_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            sha = "1" * 64
            record_sidecar(models_dir, "slug-a", "mmproj", sha)
            self.assertEqual(get_sidecar_sha(models_dir, "slug-a", "mmproj"), sha)
            self.assertEqual(get_sidecar_sha(models_dir, "slug-a", "mtp"), "")
            self.assertEqual(get_sidecar_sha(models_dir, "slug-b", "mmproj"), "")

    def test_record_overwrites_existing_kind(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            record_sidecar(models_dir, "slug-a", "mmproj", "1" * 64)
            record_sidecar(models_dir, "slug-a", "mmproj", "2" * 64)
            self.assertEqual(get_sidecar_sha(models_dir, "slug-a", "mmproj"), "2" * 64)

    def test_remove_sidecar_drops_kind_and_empty_slug(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            record_sidecar(models_dir, "slug-a", "mmproj", "1" * 64)
            record_sidecar(models_dir, "slug-a", "mtp", "2" * 64)
            remove_sidecar(models_dir, "slug-a", "mmproj")
            manifest = load_manifest(models_dir)
            self.assertEqual(manifest, {"slug-a": {"mtp": "2" * 64}})
            remove_sidecar(models_dir, "slug-a", "mtp")
            self.assertEqual(load_manifest(models_dir), {})


class SidecarPathForTests(unittest.TestCase):
    def test_returns_path_when_manifest_and_file_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            sha = "3" * 64
            dest = dedup_path(models_dir, "mmproj", sha)
            dest.parent.mkdir(parents=True)
            dest.write_bytes(b"payload")
            record_sidecar(models_dir, "slug-a", "mmproj", sha)
            self.assertEqual(sidecar_path_for(models_dir, "slug-a", "mmproj"), dest)

    def test_returns_none_when_manifest_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(sidecar_path_for(Path(tmp), "slug-a", "mmproj"))

    def test_returns_none_when_dedup_file_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            record_sidecar(models_dir, "slug-a", "mmproj", "4" * 64)
            self.assertIsNone(sidecar_path_for(models_dir, "slug-a", "mmproj"))


class SaveManifestTests(unittest.TestCase):
    def test_save_manifest_writes_json_with_newline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            save_manifest(models_dir, {"slug-a": {"mmproj": "5" * 64}})
            path = manifest_path(models_dir)
            self.assertTrue(path.is_file())
            self.assertTrue(path.read_text().endswith("\n"))
            self.assertEqual(json.loads(path.read_text()), {"slug-a": {"mmproj": "5" * 64}})


if __name__ == "__main__":
    unittest.main()
