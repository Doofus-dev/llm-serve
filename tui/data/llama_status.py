"""See whether this checkout's llama.cpp can serve the local models.

llama.cpp stays a separate git checkout. This module only reads it: the
build stamp, the architecture names in ``src/llama-arch.cpp``, and the
GGUF architectures registered in llm-serve. Nothing here edits that tree.
``llm-serve update`` is what pulls and rebuilds it.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from tui.data.gguf import read_gguf_architecture
from tui.data.models_json import load_registry, quant_rel_paths
from tui.data.quant import is_runtime_addon
from tui.paths import AppPaths, default_paths

FETCH_MAX_AGE_SECONDS = 3600
_ARCH_NAME = re.compile(r'\{\s*LLM_ARCH_[A-Z0-9_]+,\s*"([^"]+)"\s*\}')


@dataclass(frozen=True)
class ArchGap:
    """A GGUF architecture this checkout cannot load."""

    architecture: str
    models: tuple[str, ...]
    upstream_has: bool | None


@dataclass(frozen=True)
class LlamaCurrency:
    checkout: bool
    local_commit: str = ""
    upstream_commit: str = ""
    commits_behind: int = 0
    built_commit: str = ""
    server_present: bool = False
    missing: tuple[ArchGap, ...] = ()
    patch_applies: bool | None = None

    def banner_lines(self, *, include_action: bool = True) -> tuple[str, ...]:
        return describe_currency(self, include_action=include_action)


def parse_arch_names(source: str) -> set[str]:
    """Architecture strings from a ``llama-arch.cpp`` ``LLM_ARCH_NAMES`` table."""
    return set(_ARCH_NAME.findall(source))


def describe_currency(report: LlamaCurrency, *, include_action: bool = True) -> tuple[str, ...]:
    """Lines for the TUI banner. Empty when there is nothing to do."""
    if not report.checkout:
        return ()

    lines: list[str] = []
    local = report.local_commit[:7]
    upstream = report.upstream_commit[:7]
    binary_stale = False
    if report.commits_behind > 0 and local and upstream:
        lines.append(
            f"llama.cpp is {report.commits_behind} commits behind upstream ({local} → {upstream})."
        )
    if report.local_commit and report.built_commit and report.built_commit != report.local_commit:
        lines.append(
            f"llama-server was built at {report.built_commit[:7]}, but this checkout is {local}."
        )
        binary_stale = True
    elif report.server_present and report.local_commit and not report.built_commit:
        lines.append("llama-server has no build stamp, so its version cannot be verified.")
        binary_stale = True
    elif not report.server_present:
        lines.append("llama-server is not built.")
        binary_stale = True

    upstream_has_fix = False
    upstream_missing = False
    for gap in report.missing:
        names = ", ".join(gap.models)
        if gap.upstream_has is True:
            where = "Upstream llama.cpp includes it."
            upstream_has_fix = True
        elif gap.upstream_has is False:
            where = "The latest upstream llama.cpp does not include it yet."
            upstream_missing = True
        else:
            where = "Upstream could not be checked."
        lines.append(
            f"{names} needs architecture {gap.architecture}, which this build does not include. {where}"
        )

    if report.patch_applies is False:
        lines.append(
            "The llm-serve patch in patches/llama.cpp/ does not apply to upstream. "
            "llm-serve update will stop before replacing this binary."
        )

    if not lines:
        return ()

    if not include_action:
        return tuple(lines)

    update_helps = report.commits_behind > 0 or binary_stale or upstream_has_fix
    if report.patch_applies is False and report.commits_behind > 0:
        lines.append("Refresh patches/llama.cpp/ in llm-serve before running llm-serve update.")
    elif update_helps:
        lines.append("Quit (q), then run:  llm-serve update")
    elif upstream_missing:
        lines.append(
            "llm-serve update will not make this model load until llama.cpp adds that architecture."
        )
    return tuple(lines)


def inspect_llama(paths: AppPaths, *, fetch: bool = True) -> LlamaCurrency:
    """Read the llama.cpp checkout and the local GGUFs. Does not modify either."""
    llama_dir = paths.llama_dir
    arch_file = llama_dir / "src" / "llama-arch.cpp"
    checkout = (llama_dir / ".git").exists() and arch_file.is_file()
    if not checkout:
        return LlamaCurrency(checkout=False)

    local = _rev_parse(llama_dir, "HEAD")
    built_type, built_commit = _read_stamp(llama_dir)
    del built_type
    supported = parse_arch_names(arch_file.read_text(encoding="utf-8", errors="replace"))
    catalog = _catalog_architectures(paths)

    upstream = ""
    behind = 0
    upstream_names: set[str] | None = None
    if fetch:
        upstream, behind = _upstream_state(llama_dir, local)
        if upstream:
            shown = _git_show(llama_dir, f"{upstream}:src/llama-arch.cpp")
            if shown is not None:
                upstream_names = parse_arch_names(shown)

    missing: list[ArchGap] = []
    for architecture in sorted(catalog):
        if architecture in supported:
            continue
        upstream_has: bool | None
        if upstream_names is None:
            upstream_has = None
        else:
            upstream_has = architecture in upstream_names
        missing.append(
            ArchGap(
                architecture=architecture,
                models=tuple(catalog[architecture]),
                upstream_has=upstream_has,
            )
        )

    patch_applies: bool | None = None
    if upstream and behind > 0:
        patch_applies = _patches_apply(paths.root, llama_dir, upstream)

    return LlamaCurrency(
        checkout=True,
        local_commit=local,
        upstream_commit=upstream,
        commits_behind=behind,
        built_commit=built_commit,
        server_present=paths.llama_server.is_file(),
        missing=tuple(missing),
        patch_applies=patch_applies,
    )


def _catalog_architectures(paths: AppPaths) -> dict[str, list[str]]:
    """Map GGUF architecture → model display names, for weight files on disk."""
    if not paths.models_json.is_file():
        return {}
    registry = load_registry(paths.models_json, models_dir=paths.models_dir, migrate=False)
    found: dict[str, list[str]] = {}
    for cfg in registry.models.values():
        quants = cfg.params.get("quants")
        quant_names = list(quants) if isinstance(quants, dict) and quants else []
        rels: list[str] = []
        if quant_names:
            for quant in quant_names:
                paths_for_quant = quant_rel_paths(cfg, str(quant))
                if paths_for_quant:
                    rels.append(paths_for_quant[0])
        elif cfg.file:
            rels.append(cfg.file)
        seen: set[str] = set()
        for rel in rels:
            if rel in seen or is_runtime_addon(rel):
                continue
            seen.add(rel)
            info = read_gguf_architecture(paths.models_dir / rel)
            if not info.architecture:
                continue
            names = found.setdefault(info.architecture, [])
            if cfg.display not in names:
                names.append(cfg.display)
    return found


def _read_stamp(llama_dir: Path) -> tuple[str, str]:
    stamp = llama_dir / "build" / ".llm-serve-build"
    if not stamp.is_file():
        return "", ""
    build_type = ""
    commit = ""
    for line in stamp.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("type="):
            build_type = line.split("=", 1)[1].strip()
        elif line.startswith("commit="):
            commit = line.split("=", 1)[1].strip()
    return build_type, commit


def _upstream_state(llama_dir: Path, local: str) -> tuple[str, int]:
    """Return ``(upstream_commit, commits_behind)``. Fetch at most once an hour."""
    marker = llama_dir / "build" / ".last-fetch"
    fresh = False
    if marker.is_file():
        try:
            fresh = time.time() - float(marker.read_text().strip()) < FETCH_MAX_AGE_SECONDS
        except ValueError:
            fresh = False
    if not fresh:
        fetched = _run(["git", "-C", str(llama_dir), "fetch", "--quiet", "origin", "HEAD"], timeout=25)
        if fetched is not None and fetched.returncode == 0:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(str(int(time.time())))
    upstream = _rev_parse(llama_dir, "FETCH_HEAD")
    if not local or not upstream:
        return upstream, 0
    count = _run(
        ["git", "-C", str(llama_dir), "rev-list", "--count", f"{local}..{upstream}"],
        timeout=20,
    )
    if count is None or count.returncode != 0:
        return upstream, 0
    try:
        behind = int(count.stdout.strip() or "0")
    except ValueError:
        behind = 0
    return upstream, behind


def _patches_apply(root: Path, llama_dir: Path, rev: str) -> bool | None:
    patch_dir = root / "patches" / "llama.cpp"
    if not patch_dir.is_dir():
        return None
    patches = sorted(patch_dir.glob("*.patch"))
    if not patches:
        return None
    for patch in patches:
        if not _patch_applies_at(llama_dir, rev, patch):
            return False
    return True


def _patch_applies_at(llama_dir: Path, rev: str, patch: Path) -> bool:
    """Check a patch against ``rev`` without touching the worktree or its index."""
    handle = tempfile.NamedTemporaryFile(prefix="llm-serve-index-", delete=False)
    handle.close()
    index = handle.name
    env = os.environ.copy()
    env["GIT_INDEX_FILE"] = index
    try:
        read = _run(["git", "-C", str(llama_dir), "read-tree", rev], timeout=30, env=env)
        if read is None or read.returncode != 0:
            return False
        applied = _run(
            ["git", "-C", str(llama_dir), "apply", "--cached", "--check", str(patch)],
            timeout=30,
            env=env,
        )
        return applied is not None and applied.returncode == 0
    finally:
        Path(index).unlink(missing_ok=True)


def _rev_parse(llama_dir: Path, rev: str) -> str:
    result = _run(["git", "-C", str(llama_dir), "rev-parse", rev], timeout=15)
    if result is None or result.returncode != 0:
        return ""
    return result.stdout.strip()


def _git_show(llama_dir: Path, spec: str) -> str | None:
    result = _run(["git", "-C", str(llama_dir), "show", spec], timeout=30)
    if result is None or result.returncode != 0:
        return None
    return result.stdout


def _run(
    argv: list[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tui.data.llama_status")
    parser.add_argument(
        "--warn",
        action="store_true",
        help="print to stderr only when llama.cpp needs attention",
    )
    args = parser.parse_args(argv)
    report = inspect_llama(default_paths())
    lines = report.banner_lines(include_action=args.warn)
    if args.warn:
        if lines:
            print("\n".join(lines), file=sys.stderr)
        return 0
    if lines:
        print("\n".join(lines))
    elif report.checkout and report.local_commit:
        print(f"llama.cpp is current @ {report.local_commit[:7]}")
    else:
        print("llama.cpp checkout not found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
