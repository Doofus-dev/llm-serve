"""Hugging Face Hub CLI wrapper for model browse and download."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable

HF_INSTALL_HINT = "Install: curl -LsSf https://hf.co/cli/install.sh | bash -s"
HUB_REPO_EXPAND = "downloads,likes,gguf,tags,pipeline_tag,siblings"
HUB_INFO_EXPAND = "tags,pipeline_tag,cardData,gguf,siblings"
HUB_LIST_LIMIT = 50
HUB_FILTER_FETCH_LIMIT = 150

SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<part>\d+)-of-(?P<total>\d+)\.gguf$", re.IGNORECASE)


def _tuple_tags(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str) and raw.strip():
        return (raw.strip(),)
    if isinstance(raw, (list, tuple)):
        return tuple(str(tag).strip() for tag in raw if str(tag).strip())
    return ()


def sibling_filenames(raw: Any) -> tuple[str, ...]:
    """GGUF paths from Hub ``siblings`` (rfilename) or a plain name list."""
    if not isinstance(raw, (list, tuple)):
        return ()
    names: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            name = str(item.get("rfilename") or item.get("path") or "")
        else:
            continue
        if not name.lower().endswith(".gguf") or name in seen:
            continue
        seen.add(name)
        names.append(name)
    return tuple(names)


@dataclass(frozen=True)
class HubRepo:
    id: str
    author: str
    downloads: int
    likes: int
    trending_score: int | None = None
    size: int = 0
    context_length: int | None = None
    tags: tuple[str, ...] = ()
    pipeline_tag: str | None = None
    filenames: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> HubRepo:
        repo_id = str(data.get("id", ""))
        author = repo_id.split("/", 1)[0] if "/" in repo_id else repo_id
        pipeline = data.get("pipeline_tag")
        return cls(
            id=repo_id,
            author=author,
            downloads=int(data.get("downloads") or 0),
            likes=int(data.get("likes") or 0),
            size=int(
                (data.get("gguf") or {}).get("total")
                or data.get("total_file_size")
                or 0
            ),
            trending_score=int(data["trending_score"]) if data.get("trending_score") is not None else None,
            context_length=(
                int((data.get("gguf") or {}).get("context_length"))
                if (data.get("gguf") or {}).get("context_length") is not None
                else None
            ),
            tags=_tuple_tags(data.get("tags")),
            pipeline_tag=str(pipeline).strip() if pipeline else None,
            filenames=sibling_filenames(
                data.get("siblings") or data.get("files") or data.get("filenames")
            ),
        )


@dataclass(frozen=True)
class HubFile:
    path: str
    size: int
    sha256: str = ""

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> HubFile | None:
        path = str(data.get("path", ""))
        if not path.lower().endswith(".gguf"):
            return None
        size = int(data.get("size") or data.get("lfs", {}).get("size") or 0)
        sha256 = str(data.get("lfs", {}).get("oid") or data.get("sha256") or "")
        return cls(path=path, size=size, sha256=sha256)


@dataclass(frozen=True)
class AuthStatus:
    logged_in: bool
    name: str | None = None
    orgs: list[str] | None = None


@dataclass(frozen=True)
class DownloadPlan:
    repo_id: str
    author: str
    filenames: list[str]
    local_dir: Path
    relative_file: str
    revision: str = "main"


def local_file_bytes(path: Path) -> int:
    """On-disk size, or 0 if missing/unreadable."""
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def sha256_file(path: Path) -> str:
    """Return the hex sha256 of a file, or empty string on failure."""
    import hashlib

    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return ""


def hub_blob_on_disk(
    path: Path,
    expected_size: int = 0,
    expected_sha256: str = "",
) -> bool:
    """True when ``path`` exists and matches the Hub listing.

    Same-named GGUFs from different repos of one author share a directory
    (``models/<author>/mmproj-BF16.gguf``). Filename presence is not identity.
    When ``expected_sha256`` is provided, the file must match that hash —
    a size match alone is not enough. When it is not provided, fall back to
    the size check (existing callers pass only size).
    """
    size = local_file_bytes(path)
    if size <= 0:
        return False
    if expected_sha256:
        return sha256_file(path) == expected_sha256
    if expected_size <= 0:
        return False
    return size == expected_size


def discard_mismatched_local_file(
    local_dir: Path,
    filename: str,
    expected_size: int,
    expected_sha256: str = "",
) -> bool:
    """Remove a same-named local file that is not the Hub blob.

    Also drops the huggingface_hub metadata/lock for that name so the CLI
    does not treat the old blob as already complete.
    """
    path = local_dir / filename
    size = local_file_bytes(path)
    if size <= 0:
        return False
    if expected_sha256:
        if sha256_file(path) == expected_sha256:
            return False
    elif expected_size > 0 and size == expected_size:
        return False
    try:
        path.unlink()
    except OSError:
        return False
    cache = local_dir / ".cache" / "huggingface" / "download"
    for extra in (cache / f"{filename}.metadata", cache / f"{filename}.lock"):
        try:
            extra.unlink(missing_ok=True)
        except OSError:
            pass
    return True


def hf_available() -> bool:
    return shutil.which("hf") is not None


def repo_author(repo_id: str) -> str:
    return repo_id.split("/", 1)[0] if "/" in repo_id else repo_id


def build_download_plan(
    repo_id: str,
    filename: str,
    models_dir: Path,
    *,
    all_ggufs: list[str] | None = None,
    extra_files: list[str] | None = None,
    revision: str = "main",
) -> DownloadPlan:
    """Build local paths and file list for a Hub download."""
    author = repo_author(repo_id)
    local_dir = models_dir / author
    filenames = shard_filenames(filename, all_ggufs or [])
    for extra in extra_files or []:
        if extra and extra not in filenames:
            filenames.append(extra)
    relative_file = f"{author}/{filename}"
    return DownloadPlan(
        repo_id=repo_id,
        author=author,
        filenames=filenames,
        local_dir=local_dir,
        relative_file=relative_file,
        revision=revision,
    )


def prepare_hub_download(
    repo_id: str,
    filename: str,
    models_dir: Path,
    files: list[HubFile],
    *,
    extra_files: list[str] | None = None,
    revision: str = "main",
) -> tuple[DownloadPlan, int]:
    """Plan a Hub download the same way Hub and the quant picker must.

    Groups shards from the listing, then removes same-named local files whose
    size does not match the listing so ``hf download`` cannot treat a leftover
    blob as already complete.
    """
    plan = build_download_plan(
        repo_id,
        filename,
        models_dir,
        all_ggufs=[item.path for item in files],
        extra_files=extra_files,
        revision=revision,
    )
    sizes = {item.path: item.size for item in files if item.size > 0}
    hashes = {item.path: item.sha256 for item in files if item.sha256}
    for name in plan.filenames:
        discard_mismatched_local_file(
            plan.local_dir,
            name,
            sizes.get(name, 0),
            hashes.get(name, ""),
        )
    expected = sum(sizes[name] for name in plan.filenames if name in sizes)
    return plan, expected


def shard_filenames(selected: str, all_ggufs: list[str]) -> list[str]:
    """If selected is a sharded GGUF, return all shards in the set.

    Matching is per-directory: a repo may keep the same shard numbering under
    several quant folders (``UD-Q4_K_XL/…-00001-of-00004.gguf``), so a shard is
    only grouped with candidates sharing its parent directory.
    """
    match = SHARD_RE.match(Path(selected).name)
    if not match:
        return [selected]

    prefix = match.group("prefix")
    total = match.group("total")
    pattern = re.compile(rf"^{re.escape(prefix)}-\d+-of-{total}\.gguf$", re.IGNORECASE)
    parent = PurePosixPath(selected).parent
    shards: list[str] = []
    for candidate in all_ggufs:
        if PurePosixPath(candidate).parent != parent:
            continue
        if pattern.match(Path(candidate).name):
            shards.append(candidate)
    return sorted(shards) or [selected]


def build_source_metadata(plan: DownloadPlan, filename: str) -> dict[str, str]:
    return {
        "hub": "huggingface",
        "repo": plan.repo_id,
        "filename": filename,
        "author": plan.author,
        "revision": plan.revision,
    }


def _run_hf(args: list[str], *, timeout: float | None = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["hf", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def take_hf_progress_lines(buffer: bytes) -> tuple[list[str], bytes]:
    """Split hf CLI output on newline or carriage return.

    Download progress (tqdm) rewrites the same line with ``\\r``, so
    ``readline()`` stays silent until the whole file finishes.
    """
    lines: list[str] = []
    start = 0
    for index, byte in enumerate(buffer):
        if byte not in (10, 13):
            continue
        piece = buffer[start:index]
        start = index + 1
        if piece:
            lines.append(piece.decode("utf-8", errors="replace"))
    return lines, buffer[start:]


async def _run_hf_async(
    args: list[str],
    *,
    timeout: float | None = None,
    on_line: Callable[[str], None] | None = None,
) -> tuple[int, str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    async def _lifecycle() -> tuple[int, str]:
        proc = await asyncio.create_subprocess_exec(
            "hf",
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        try:
            chunks: list[str] = []
            leftover = b""
            assert proc.stdout is not None
            while True:
                block = await proc.stdout.read(512)
                if not block:
                    break
                leftover += block
                lines, leftover = take_hf_progress_lines(leftover)
                for text in lines:
                    chunks.append(text)
                    if on_line:
                        on_line(text)
            if leftover:
                text = leftover.decode("utf-8", errors="replace").strip()
                if text:
                    chunks.append(text)
                    if on_line:
                        on_line(text)
            rc = await proc.wait()
            return rc, "\n".join(chunks)
        except asyncio.CancelledError:
            # Cancellation (task cancel or timeout) must not leave the
            # ``hf`` subprocess running in the background.
            if proc.returncode is None:
                proc.kill()
                try:
                    await proc.wait()
                except asyncio.CancelledError:
                    pass
            raise

    rc, output = await asyncio.wait_for(_lifecycle(), timeout=timeout)
    return rc, output, output


def auth_whoami() -> AuthStatus:
    if not hf_available():
        return AuthStatus(logged_in=False)
    result = _run_hf(["auth", "whoami", "--format", "json"], timeout=30)
    if result.returncode != 0:
        return AuthStatus(logged_in=False)
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return AuthStatus(logged_in=False)
    if isinstance(data, dict):
        name = data.get("name") or data.get("fullname")
        orgs = data.get("orgs")
        if isinstance(orgs, list):
            org_names = [str(o.get("name", o)) if isinstance(o, dict) else str(o) for o in orgs]
        else:
            org_names = None
        return AuthStatus(logged_in=bool(name), name=str(name) if name else None, orgs=org_names)
    return AuthStatus(logged_in=False)


def auth_login(token: str) -> tuple[bool, str]:
    if not hf_available():
        return False, f"hf CLI not found. {HF_INSTALL_HINT}"
    token = token.strip()
    if not token:
        return False, "Token cannot be empty"
    result = _run_hf(["auth", "login", "--token", token], timeout=60)
    if result.returncode == 0:
        return True, "Logged in to Hugging Face"
    message = (result.stderr or result.stdout or "Login failed").strip()
    return False, message


def filter_hub_repos(
    repos: list[HubRepo],
    *,
    min_context: int | None = None,
) -> list[HubRepo]:
    """Keep repos that meet Hub browse filters. Unknown context fails a min-context cut."""
    if min_context is not None and min_context > 0:
        repos = [
            repo
            for repo in repos
            if repo.context_length is not None and repo.context_length >= min_context
        ]
    return repos


def list_gguf_repos(
    *,
    author: str = "",
    search: str = "",
    min_context: int | None = None,
    limit: int = HUB_LIST_LIMIT,
    sort: str = "trending_score",
) -> tuple[list[HubRepo], str | None]:
    if not hf_available():
        return [], f"hf CLI not found. {HF_INSTALL_HINT}"

    fetch_limit = limit
    if min_context is not None and min_context > 0:
        fetch_limit = max(limit, HUB_FILTER_FETCH_LIMIT)

    args = [
        "models", "list",
        "--filter", "gguf",
        "--sort", sort,
        "--limit", str(fetch_limit),
        "--expand", HUB_REPO_EXPAND,
        "--format", "json",
    ]
    if author.strip():
        args.extend(["--author", author.strip()])
    if search.strip():
        args.extend(["--search", search.strip()])

    result = _run_hf(args, timeout=120)
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "Failed to list models").strip()
        return [], message

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return [], f"Invalid JSON from hf: {exc}"

    if not isinstance(data, list):
        return [], "Unexpected response from hf models list"

    repos = [HubRepo.from_json(item) for item in data if isinstance(item, dict) and item.get("id")]
    repos = filter_hub_repos(repos, min_context=min_context)
    return repos[:limit], None


HF_API_BASE = "https://huggingface.co/api"


def _api_tree(repo_id: str, path: str = "", revision: str = "main") -> list[dict[str, Any]]:
    """List one tree level via the Hub API. ``path`` is a repo-relative subdir."""
    import urllib.parse
    import urllib.request

    url = f"{HF_API_BASE}/models/{urllib.parse.quote(repo_id)}/tree/{revision}"
    if path:
        url = f"{url}/{urllib.parse.quote(path)}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []
    return data if isinstance(data, list) else []


def list_repo_ggufs(repo_id: str, *, revision: str = "main") -> tuple[list[HubFile], str | None]:
    if not hf_available():
        return [], f"hf CLI not found. {HF_INSTALL_HINT}"

    # The ``hf models list`` CLI only lists a repo root and cannot descend into
    # subfolders, but some repos (e.g. unsloth's one-folder-per-quant layout)
    # keep every quant under a subdirectory. The Hub tree API recurses, so use
    # it to collect every GGUF in the repo regardless of layout.
    files: list[HubFile] = []

    def _walk(path: str) -> None:
        for item in _api_tree(repo_id, path, revision):
            if not isinstance(item, dict):
                continue
            if item.get("type") == "directory":
                child = str(item.get("path", "")).strip("/")
                if child:
                    _walk(child)
                continue
            # The tree API already returns repo-relative paths (a subfolder
            # fetch yields ``UD-Q4_K_XL/shard-00001-of-00004.gguf``), so use the
            # item path verbatim rather than re-prefixing it.
            name = str(item.get("path", ""))
            if not name.lower().endswith(".gguf"):
                continue
            size = int(item.get("size") or item.get("lfs", {}).get("size") or 0)
            sha256 = str(item.get("lfs", {}).get("oid") or "")
            files.append(HubFile(path=name, size=size, sha256=sha256))

    _walk("")

    if not files:
        # API unreachable (offline / gated): fall back to the CLI root listing
        # so a single-folder repo still resolves.
        args = ["models", "list", repo_id, "--format", "json"]
        if revision:
            args.extend(["--revision", revision])
        result = _run_hf(args, timeout=120)
        if result.returncode != 0:
            message = (result.stderr or result.stdout or "Failed to list repo files").strip()
            return [], message
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            return [], f"Invalid JSON from hf: {exc}"
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                parsed = HubFile.from_json(item)
                if parsed is not None:
                    files.append(parsed)

    files.sort(key=lambda f: f.path.lower())
    return files, None


def fetch_repo_info(repo_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch Hub model info (tags, pipeline, card) for capability detection."""
    if not hf_available():
        return None, f"hf CLI not found. {HF_INSTALL_HINT}"

    args = [
        "models",
        "info",
        repo_id,
        "--expand",
        HUB_INFO_EXPAND,
        "--format",
        "json",
    ]
    result = _run_hf(args, timeout=60)
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "Failed to fetch model info").strip()
        return None, message
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON from hf: {exc}"
    if not isinstance(data, dict):
        return None, "Unexpected response from hf models info"
    return data, None


async def download_files(
    plan: DownloadPlan,
    *,
    on_line: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    if not hf_available():
        return False, f"hf CLI not found. {HF_INSTALL_HINT}"

    plan.local_dir.mkdir(parents=True, exist_ok=True)
    args = [
        "download",
        plan.repo_id,
        *plan.filenames,
        "--local-dir",
        str(plan.local_dir),
        "--revision",
        plan.revision,
    ]
    rc, output, _ = await _run_hf_async(args, on_line=on_line)
    if rc == 0:
        return True, output or "Download complete"
    return False, output or "Download failed"


def local_download_bytes(plan: DownloadPlan) -> int:
    """Bytes already on disk for this plan (finished or still arriving)."""
    total = 0
    cache_dir = plan.local_dir / ".cache" / "huggingface" / "download"
    cache_files: set[Path] = set()
    target_locks: list[Path] = []
    for name in plan.filenames:
        direct = plan.local_dir / name
        if direct.is_file():
            total += direct.stat().st_size
            continue
        incomplete = plan.local_dir / f"{name}.incomplete"
        if incomplete.is_file():
            total += incomplete.stat().st_size
            continue
        lock = cache_dir / f"{name}.lock"
        if not lock.is_file():
            continue
        target_locks.append(lock)

        # huggingface_hub names the transfer file from its ETag rather than
        # the requested filename. Completed metadata records that ETag on its
        # second line, which lets resumed downloads be matched exactly.
        metadata = cache_dir / f"{name}.metadata"
        if metadata.is_file():
            try:
                lines = metadata.read_text().splitlines()
            except OSError:
                lines = []
            if len(lines) >= 2 and lines[1]:
                candidate = cache_dir / f"{lines[1]}.incomplete"
                if candidate.is_file():
                    cache_files.add(candidate)

    if target_locks and cache_dir.is_dir():
        # Metadata is commonly written only after completion. During a fresh
        # transfer, count incomplete files created/updated since this plan's
        # lock was acquired. Old lock files from earlier downloads must not
        # disable progress reporting.
        lock_mtimes: list[int] = []
        for lock in target_locks:
            try:
                lock_mtimes.append(lock.stat().st_mtime_ns)
            except OSError:
                continue
        if lock_mtimes:
            oldest_lock_mtime = min(lock_mtimes)
            for candidate in cache_dir.glob("*.incomplete"):
                try:
                    if candidate.stat().st_mtime_ns >= oldest_lock_mtime:
                        cache_files.add(candidate)
                except OSError:
                    continue

    for path in cache_files:
        try:
            total += path.stat().st_size
        except OSError:
            # The final rename can happen between polling and stat.
            continue
    return total


def fmt_count(value: int) -> str:
    return f"{value:,}"


def fmt_size(size: int) -> str:
    if size <= 0:
        return "?"
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"
