#!/usr/bin/env bash
# Shared llama.cpp clone/build/update helpers for setup.sh and llm-serve.
# Source this file; do not execute directly.
#
# Requires callers to set LLAMA_DIR, LLAMA_SERVER and LLAMA_BENCH before sourcing.
# LLAMA_BENCH defaults to ${LLAMA_DIR}/build/bin/llama-bench when unset.
# Defensive: sourcing stays safe when the caller only set LLAMA_DIR.
: "${LLAMA_BENCH:=${LLAMA_DIR}/build/bin/llama-bench}"

llama_build_dir() { echo "${LLAMA_DIR}/build"; }
llama_stamp_file()  { echo "$(llama_build_dir)/.llm-serve-build"; }

llama_nproc() {
    nproc 2>/dev/null || echo 1
}

llama_local_head() {
    if [[ -d "${LLAMA_DIR}/.git" ]]; then
        git -C "${LLAMA_DIR}" rev-parse HEAD 2>/dev/null || true
    fi
}

# Populates _LLAMA_STAMP_TYPE and _LLAMA_STAMP_COMMIT.
llama_read_stamp() {
    local stamp_file
    stamp_file="$(llama_stamp_file)"
    _LLAMA_STAMP_TYPE=""
    _LLAMA_STAMP_COMMIT=""
    [[ -f "$stamp_file" ]] || return 0
    _LLAMA_STAMP_TYPE="$(grep -m1 '^type='   "$stamp_file" 2>/dev/null | cut -d= -f2- || true)"
    _LLAMA_STAMP_COMMIT="$(grep -m1 '^commit=' "$stamp_file" 2>/dev/null | cut -d= -f2- || true)"
}

llama_write_stamp() {
    local build_type="$1" commit="$2"
    mkdir -p "$(llama_build_dir)"
    {
        echo "type=${build_type}"
        echo "commit=${commit}"
        echo "date=$(date '+%Y-%m-%d %H:%M:%S')"
    } > "$(llama_stamp_file)"
}

# True when an NVIDIA GPU + driver are present (nvidia-smi works).
llama_has_nvidia_gpu() {
    command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null
}

llama_nvidia_gpu_name() {
    if llama_has_nvidia_gpu; then
        nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true
    fi
}

# True when an AMD GPU is present (via lspci — does not require ROCm to be installed).
llama_has_amd_gpu() {
    command -v lspci &>/dev/null || return 1
    lspci 2>/dev/null | grep -iE 'vga|3d|display' \
        | grep -qiE 'AMD/ATI|Advanced Micro Devices'
}

llama_amd_gpu_name() {
    if llama_has_amd_gpu; then
        lspci 2>/dev/null | grep -iE 'vga|3d|display' \
            | grep -iE 'AMD/ATI|Advanced Micro Devices' | head -1 \
            | sed 's/.*: //' || true
    fi
}

# Put distro ROCm/HIP locations on PATH/LD_LIBRARY_PATH for cmake and runtime.
llama_export_rocm_paths() {
    local d
    export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
    for d in /opt/rocm/bin /opt/rocm/lib/llvm/bin /opt/rocm/llvm/bin; do
        if [[ -d "$d" ]]; then
            export PATH="${d}:${PATH}"
        fi
    done
    for d in /opt/rocm/lib /opt/rocm/lib64; do
        if [[ -d "$d" ]]; then
            export LD_LIBRARY_PATH="${d}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        fi
    done
}

# Install ROCm HIP SDK via the distro package manager.
# Returns 0 when hipcc + hipconfig are available afterward.
llama_install_rocm() {
    if command -v hipcc &>/dev/null && command -v hipconfig &>/dev/null; then
        return 0
    fi
    if ! command -v sudo &>/dev/null; then
        return 1
    fi
    echo "ROCm HIP SDK not found. Installing via package manager..." >&2
    if command -v pacman &>/dev/null; then
        sudo pacman -S --noconfirm rocm-hip-sdk
    elif command -v apt-get &>/dev/null; then
        sudo apt-get install -y rocm-hip-sdk 2>/dev/null \
            || sudo apt-get install -y hipcc rocm-hip-runtime
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y rocm-hip-sdk 2>/dev/null \
            || sudo dnf install -y rocm-hip-runtime rocm-llvm
    elif command -v zypper &>/dev/null; then
        sudo zypper install -y rocm-hip-sdk 2>/dev/null \
            || sudo zypper install -y rocm-hip-runtime
    else
        return 1
    fi
    llama_export_rocm_paths
    command -v hipcc &>/dev/null && command -v hipconfig &>/dev/null
}

# Ensure hipcc/hipconfig exist; install via package manager when possible.
llama_ensure_rocm() {
    llama_export_rocm_paths
    if command -v hipcc &>/dev/null && command -v hipconfig &>/dev/null; then
        return 0
    fi
    llama_install_rocm
}

# Put distro CUDA toolkit locations on PATH/LD_LIBRARY_PATH for cmake and runtime.
llama_export_cuda_paths() {
    local d
    for d in /opt/cuda/bin /usr/local/cuda/bin; do
        if [[ -d "$d" ]]; then
            export PATH="${d}:${PATH}"
        fi
    done
    for d in /opt/cuda/lib64 /usr/local/cuda/lib64; do
        if [[ -d "$d" ]]; then
            export LD_LIBRARY_PATH="${d}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        fi
    done
}

# Install the CUDA compiler toolkit via the distro package manager.
# Returns 0 when nvcc is available afterward.
llama_install_nvcc() {
    if command -v nvcc &>/dev/null; then
        return 0
    fi
    if ! command -v sudo &>/dev/null; then
        return 1
    fi
    echo "CUDA toolkit (nvcc) not found. Installing via package manager..." >&2
    if command -v pacman &>/dev/null; then
        sudo pacman -S --noconfirm cuda
    elif command -v apt-get &>/dev/null; then
        sudo apt-get install -y nvidia-cuda-toolkit
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y nvidia-cuda-toolkit
    elif command -v zypper &>/dev/null; then
        sudo zypper install -y nvidia-cuda-toolkit
    else
        return 1
    fi
    llama_export_cuda_paths
    command -v nvcc &>/dev/null
}

# Ensure nvcc exists; install via package manager when possible.
llama_ensure_nvcc() {
    llama_export_cuda_paths
    if command -v nvcc &>/dev/null; then
        return 0
    fi
    llama_install_nvcc
}

# Resolve cpu|cuda|rocm for setup.sh.
#   force=""    → auto-detect (NVIDIA → cuda, AMD → rocm, else cpu)
#   force=cpu   → force CPU
#   force=cuda  → force CUDA
#   force=rocm  → force ROCm/HIP
# Sets _LLAMA_BUILD_TYPE and optionally _LLAMA_GPU_NAME.
llama_resolve_build_type() {
    local force="${1:-}"

    _LLAMA_GPU_NAME=""

    if [[ "$force" == "cpu" ]]; then
        _LLAMA_BUILD_TYPE="cpu"
        return 0
    fi

    if [[ "$force" == "cuda" ]]; then
        _LLAMA_BUILD_TYPE="cuda"
    elif [[ "$force" == "rocm" ]]; then
        _LLAMA_BUILD_TYPE="rocm"
    elif llama_has_nvidia_gpu; then
        _LLAMA_BUILD_TYPE="cuda"
        _LLAMA_GPU_NAME="$(llama_nvidia_gpu_name)"
    elif llama_has_amd_gpu; then
        _LLAMA_BUILD_TYPE="rocm"
        _LLAMA_GPU_NAME="$(llama_amd_gpu_name)"
    else
        _LLAMA_BUILD_TYPE="cpu"
        return 0
    fi

    if [[ "$_LLAMA_BUILD_TYPE" == "cuda" ]]; then
    if [[ -z "$_LLAMA_GPU_NAME" && "$force" == "cuda" && ! llama_has_nvidia_gpu ]]; then
        echo "Warning: --cuda requested but nvidia-smi not found; proceeding with CUDA build anyway." >&2
    fi
        if llama_ensure_nvcc; then
            return 0
        fi
        if [[ "$force" == "cuda" ]]; then
            echo "Error: CUDA build requested but nvcc could not be installed." >&2
            echo "Install the CUDA toolkit manually, then re-run setup." >&2
            if command -v pacman &>/dev/null; then
                echo "  sudo pacman -S cuda" >&2
            elif command -v apt-get &>/dev/null; then
                echo "  sudo apt-get install nvidia-cuda-toolkit" >&2
            else
                echo "  See: https://developer.nvidia.com/cuda-downloads" >&2
            fi
            return 1
        fi
        echo "Warning: NVIDIA GPU detected but CUDA toolkit could not be installed (need sudo?). Building CPU-only." >&2
        _LLAMA_BUILD_TYPE="cpu"
        return 0
    fi

    # ROCm path
    if [[ -z "$_LLAMA_GPU_NAME" && "$force" == "rocm" && ! llama_has_amd_gpu ]]; then
        echo "Warning: --rocm requested but no AMD GPU found via lspci; proceeding with ROCm build anyway." >&2
    fi
    if llama_ensure_rocm; then
        return 0
    fi
    if [[ "$force" == "rocm" ]]; then
        echo "Error: ROCm build requested but HIP SDK could not be installed." >&2
        echo "Install ROCm manually, then re-run setup." >&2
        if command -v pacman &>/dev/null; then
            echo "  sudo pacman -S rocm-hip-sdk" >&2
        elif command -v apt-get &>/dev/null; then
            echo "  See: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/" >&2
        else
            echo "  See: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/" >&2
        fi
        return 1
    fi
    echo "Warning: AMD GPU detected but ROCm HIP SDK could not be installed (need sudo?). Building CPU-only." >&2
    echo "         Install rocm-hip-sdk and re-run ./setup.sh to enable GPU acceleration." >&2
    _LLAMA_BUILD_TYPE="cpu"
    return 0
}

# Resolve cpu|cuda|rocm: explicit override > stamp > binary heuristic > GPU auto-detect > cpu.
llama_detect_build_type() {
    local explicit="${1:-}"
    if [[ -n "$explicit" ]]; then
        echo "$explicit"
        return 0
    fi
    llama_read_stamp
    if [[ -n "$_LLAMA_STAMP_TYPE" ]]; then
        echo "$_LLAMA_STAMP_TYPE"
        return 0
    fi
    # Detect build type from binary linkage instead of --help text, which
    # can contain "cuda" in CPU builds (e.g. "no CUDA available" messages).
    if [[ -x "${LLAMA_SERVER}" ]]; then
        # Check linked shared libraries first — most reliable signal.
        if ldd "${LLAMA_SERVER}" 2>/dev/null | grep -qiE 'libcuda|libroc|libamd'; then
            if ldd "${LLAMA_SERVER}" 2>/dev/null | grep -qiE 'libcuda'; then
                echo "cuda"
                return 0
            fi
            echo "rocm"
            return 0
        fi
        # Fall back to strings for statically-linked or unusual builds.
        if strings "${LLAMA_SERVER}" 2>/dev/null | grep -qi 'libcuda' && \
           ! strings "${LLAMA_SERVER}" 2>/dev/null | grep -qiE 'hip|rocm'; then
            echo "cuda"
            return 0
        fi
        if strings "${LLAMA_SERVER}" 2>/dev/null | grep -qiE 'hip|rocm' && \
           ! strings "${LLAMA_SERVER}" 2>/dev/null | grep -qi 'libcuda'; then
            echo "rocm"
            return 0
        fi
    fi
    if llama_has_nvidia_gpu; then
        echo "cuda"
        return 0
    fi
    if llama_has_amd_gpu; then
        echo "rocm"
        return 0
    fi
    echo "cpu"
}

# Fetch upstream HEAD. Sets _LLAMA_LOCAL_HEAD, _LLAMA_REMOTE_HEAD, _LLAMA_UPSTREAM_AHEAD (0|1).
# Returns 0 on success, 1 if fetch failed or not a git repo.
# Skips the network fetch if the last check was less than 1 hour ago.
llama_fetch_status() {
    _LLAMA_LOCAL_HEAD="$(llama_local_head)"
    _LLAMA_REMOTE_HEAD=""
    _LLAMA_UPSTREAM_AHEAD=0

    [[ -d "${LLAMA_DIR}/.git" ]] || return 1

    # Skip fetch if we checked less than 3600 seconds ago.
    local fetch_marker="${LLAMA_DIR}/build/.last-fetch"
    if [[ -f "$fetch_marker" ]]; then
        local last_ts
        last_ts="$(cat "$fetch_marker" 2>/dev/null || true)"
        if [[ -n "$last_ts" ]] && (( $(date +%s) - last_ts < 3600 )); then
            _LLAMA_REMOTE_HEAD="$(git -C "${LLAMA_DIR}" rev-parse FETCH_HEAD 2>/dev/null || true)"
            if [[ -n "$_LLAMA_LOCAL_HEAD" && -n "$_LLAMA_REMOTE_HEAD" ]]; then
                local behind
                behind="$(git -C "${LLAMA_DIR}" rev-list --count "${_LLAMA_LOCAL_HEAD}..${_LLAMA_REMOTE_HEAD}" 2>/dev/null || echo 0)"
                [[ "$behind" -gt 0 ]] && _LLAMA_UPSTREAM_AHEAD=1
            fi
            return 0
        fi
    fi

    # This git has no fetch --timeout. Bound the hang with coreutils timeout.
    mkdir -p "$(dirname "$fetch_marker")"
    if command -v timeout &>/dev/null; then
        timeout 20 git -C "${LLAMA_DIR}" fetch --quiet origin HEAD 2>/dev/null || return 1
    else
        git -C "${LLAMA_DIR}" fetch --quiet origin HEAD 2>/dev/null || return 1
    fi
    date +%s > "$fetch_marker"

    _LLAMA_REMOTE_HEAD="$(git -C "${LLAMA_DIR}" rev-parse FETCH_HEAD 2>/dev/null || true)"
    if [[ -n "$_LLAMA_LOCAL_HEAD" && -n "$_LLAMA_REMOTE_HEAD" ]]; then
        # Count commits upstream is ahead of local; only set the flag when
        # upstream actually has commits we don't have (not when local is ahead).
        local behind
        behind="$(git -C "${LLAMA_DIR}" rev-list --count "${_LLAMA_LOCAL_HEAD}..${_LLAMA_REMOTE_HEAD}" 2>/dev/null || echo 0)"
        [[ "$behind" -gt 0 ]] && _LLAMA_UPSTREAM_AHEAD=1
    fi
    return 0
}

llama_pull_upstream() {
    git -C "${LLAMA_DIR}" pull --ff-only --quiet
}

llama_wipe_build() {
    rm -rf "$(llama_build_dir)"
}

# Return 0 when the existing binary matches build_type @ local HEAD.
llama_binary_is_current() {
    local build_type="$1"
    local head
    head="$(llama_local_head)"

    # Load-bearing: pre-existing installs carry a valid stamp from a server-only
    # build, so llama-bench must be part of the "current" test or it never builds.
    [[ -x "${LLAMA_SERVER}" ]] || return 1
    [[ -x "${LLAMA_BENCH:-}" ]] || return 1
    llama_read_stamp
    [[ -n "$_LLAMA_STAMP_TYPE" && -n "$_LLAMA_STAMP_COMMIT" ]] || return 1
    [[ "$_LLAMA_STAMP_TYPE" == "$build_type" ]] || return 1
    [[ -n "$head" && "$_LLAMA_STAMP_COMMIT" == "$head" ]] || return 1
    return 0
}

# Return 0 when a rebuild is needed.
llama_needs_rebuild() {
    local build_type="$1"
    llama_binary_is_current "$build_type" && return 1
    return 0
}

llama_serve_root() {
    cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd
}

# Override with LLAMA_PATCH_DIR in tests. Production patches live in the repo.
llama_patch_dir() {
    if [[ -n "${LLAMA_PATCH_DIR:-}" ]]; then
        echo "${LLAMA_PATCH_DIR}"
        return 0
    fi
    echo "$(llama_serve_root)/patches/llama.cpp"
}

# Re-apply llm-serve patches onto a clean llama.cpp tree. Idempotent.
# A patch that does not apply is left unapplied: no conflict markers in the
# llama.cpp checkout. Refresh the file under patches/llama.cpp/ instead.
llama_apply_local_patches() {
    local patch_dir patch
    patch_dir="$(llama_patch_dir)"
    [[ -d "$patch_dir" && -d "${LLAMA_DIR}/.git" ]] || return 0
    for patch in "$patch_dir"/*.patch; do
        [[ -f "$patch" ]] || continue
        if git -C "$LLAMA_DIR" apply --reverse --check "$patch" >/dev/null 2>&1; then
            continue
        fi
        if git -C "$LLAMA_DIR" apply "$patch" 2>/dev/null; then
            continue
        fi
        echo "failed to apply $(basename "$patch") to llama.cpp" >&2
        echo "  The patch targets a different upstream than this checkout." >&2
        echo "  llama.cpp was left unchanged by this patch. Refresh" >&2
        echo "  patches/llama.cpp/$(basename "$patch") in llm-serve, then rebuild." >&2
        return 1
    done
}

# Undo patches that are currently applied, so pull --ff-only sees a clean tree.
llama_reverse_known_patches() {
    local patch_dir patch
    patch_dir="$(llama_patch_dir)"
    [[ -d "$patch_dir" && -d "${LLAMA_DIR}/.git" ]] || return 0
    for patch in "$patch_dir"/*.patch; do
        [[ -f "$patch" ]] || continue
        if git -C "$LLAMA_DIR" apply --reverse --check "$patch" >/dev/null 2>&1; then
            git -C "$LLAMA_DIR" apply --reverse "$patch" >/dev/null 2>&1 || return 1
        fi
    done
}

# Paths a patch edits, from its diff --git header. One per line.
llama_patch_paths() {
    local patch_dir patch
    patch_dir="$(llama_patch_dir)"
    [[ -d "$patch_dir" ]] || return 0
    for patch in "$patch_dir"/*.patch; do
        [[ -f "$patch" ]] || continue
        grep -E '^diff --git a/' "$patch" | sed -E 's|^diff --git a/([^[:space:]]+).*|\1|'
    done
}

# True when every tracked edit is a file our patches own.
llama_dirt_is_only_patched_files() {
    local dirty path owned
    dirty="$(git -C "${LLAMA_DIR}" status --porcelain --untracked-files=no)"
    [[ -z "$dirty" ]] && return 0
    owned="$(llama_patch_paths)"
    [[ -n "$owned" ]] || return 1
    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        path="${line:3}"
        grep -Fxq "$path" <<< "$owned" || return 1
    done <<< "$dirty"
    return 0
}

# Check one patch against a commit without touching the worktree or its index.
llama_patch_applies_at() {
    local rev="$1"
    local patch="$2"
    local index
    index="$(mktemp)"
    (
        export GIT_INDEX_FILE="$index"
        git -C "${LLAMA_DIR}" read-tree "$rev" >/dev/null 2>&1 &&
            git -C "${LLAMA_DIR}" apply --cached --check "$patch" >/dev/null 2>&1
    )
    local rc=$?
    rm -f "$index"
    return "$rc"
}

llama_patches_apply_at() {
    local rev="$1"
    local patch_dir patch
    patch_dir="$(llama_patch_dir)"
    [[ -d "$patch_dir" ]] || return 0
    for patch in "$patch_dir"/*.patch; do
        [[ -f "$patch" ]] || continue
        llama_patch_applies_at "$rev" "$patch" || return 1
    done
}

# Fetch, and fast-forward when upstream is ahead.
# Sets _LLAMA_SYNC_STATUS to pulled|current|offline|dirty|patch|pull-failed.
# Does not wipe build/ and does not rebuild. Returns 1 when the pull was refused.
llama_sync_upstream() {
    _LLAMA_SYNC_STATUS=""
    _LLAMA_SYNC_DETAIL=""
    [[ -d "${LLAMA_DIR}/.git" ]] || { _LLAMA_SYNC_STATUS="missing"; return 1; }

    if ! llama_fetch_status; then
        _LLAMA_SYNC_STATUS="offline"
        return 0
    fi
    if [[ "${_LLAMA_UPSTREAM_AHEAD}" -ne 1 ]]; then
        _LLAMA_SYNC_STATUS="current"
        return 0
    fi

    llama_reverse_known_patches || { _LLAMA_SYNC_STATUS="dirty"; return 1; }
    if [[ -n "$(git -C "${LLAMA_DIR}" status --porcelain --untracked-files=no)" ]]; then
        # The patch file is the copy that survives a pull. If the only dirt is
        # a previous apply of that patch (the file moved upstream, so reverse
        # no longer matches), drop it and reapply after the fast-forward.
        if llama_patches_apply_at "${_LLAMA_REMOTE_HEAD}" && llama_dirt_is_only_patched_files; then
            echo "Dropping llama.cpp edits that patches/llama.cpp/ will reapply after pull:" >&2
            git -C "${LLAMA_DIR}" status --porcelain --untracked-files=no >&2
            local -a _patch_paths=()
            local _path
            while IFS= read -r _path; do
                [[ -n "$_path" ]] && _patch_paths+=("$_path")
            done < <(llama_patch_paths)
            git -C "${LLAMA_DIR}" checkout -- "${_patch_paths[@]}" || {
                _LLAMA_SYNC_STATUS="dirty"
                return 1
            }
        fi
    fi
    if [[ -n "$(git -C "${LLAMA_DIR}" status --porcelain --untracked-files=no)" ]]; then
        _LLAMA_SYNC_STATUS="dirty"
        _LLAMA_SYNC_DETAIL="$(git -C "${LLAMA_DIR}" status --porcelain --untracked-files=no)"
        return 1
    fi
    if ! llama_patches_apply_at "${_LLAMA_REMOTE_HEAD}"; then
        _LLAMA_SYNC_STATUS="patch"
        return 1
    fi
    if ! llama_pull_upstream; then
        _LLAMA_SYNC_STATUS="pull-failed"
        return 1
    fi
    _LLAMA_SYNC_STATUS="pulled"
    return 0
}

# Configure, compile, and stamp. Caller should wipe build/ first when refreshing.
llama_build_server() {
    local build_type="$1"
    local nproc="${2:-$(llama_nproc)}"
    local build_dir head

    llama_apply_local_patches || return 1

    build_dir="$(llama_build_dir)"
    mkdir -p "$build_dir"

    # Detect ninja — it's the recommended CMake generator for llama.cpp.
    local generator=""
    local build_cmd="make"
    if command -v ninja &>/dev/null; then
        generator="-GNinja"
        build_cmd="ninja"
    fi

    (
        cd "$build_dir"
        case "$build_type" in
            cuda)
                llama_export_cuda_paths
                cmake ${generator} -DBUILD_SHARED_LIBS=OFF \
                    -DCMAKE_BUILD_TYPE=Release \
                    -DGGML_CUDA=ON ..
                ;;
            rocm)
                llama_export_rocm_paths
                # hipcc sets up HIP include/lib paths; raw clang misses hip/hip_fp16.h on Arch.
                cmake ${generator} -DBUILD_SHARED_LIBS=OFF \
                    -DGGML_HIP=ON \
                    -DCMAKE_BUILD_TYPE=Release \
                    -DCMAKE_C_COMPILER=hipcc \
                    -DCMAKE_CXX_COMPILER=hipcc \
                    ..
                ;;
            *)
                cmake ${generator} -DBUILD_SHARED_LIBS=OFF \
                    -DCMAKE_BUILD_TYPE=Release ..
                ;;
        esac
        ${build_cmd} -j"${nproc}" llama-server llama-bench
    )

    if [[ ! -x "${LLAMA_SERVER}" || ! -x "${LLAMA_BENCH:-}" ]]; then
        # A stale stamp would keep llama_binary_is_current reporting "current"
        # for a tree whose build just failed.
        rm -f "$(llama_stamp_file)"
        return 1
    fi
    head="$(llama_local_head)"
    [[ -n "$head" ]] && llama_write_stamp "$build_type" "$head"
    return 0
}

# Pull (if upstream is ahead), wipe build/, rebuild, stamp.
# Refuses to pull when the llama.cpp worktree has edits our patches do not own,
# or when a patch would not apply to upstream. The existing binary stays.
llama_do_update() {
    local build_type="$1"
    local nproc="${2:-$(llama_nproc)}"

    if ! llama_sync_upstream; then
        case "${_LLAMA_SYNC_STATUS}" in
            dirty)
                echo "llama.cpp has changes that are not in patches/llama.cpp/:" >&2
                echo "${_LLAMA_SYNC_DETAIL}" >&2
                echo "Move them into patches/llama.cpp/ or discard them, then run llm-serve update again." >&2
                ;;
            patch)
                echo "A patch in patches/llama.cpp/ does not apply to upstream llama.cpp." >&2
                echo "Not pulling, so the current llama-server binary stays." >&2
                echo "Refresh that patch in llm-serve, then run llm-serve update again." >&2
                ;;
            *)
                echo "llama.cpp update failed (${_LLAMA_SYNC_STATUS})." >&2
                ;;
        esac
        return 1
    fi

    case "${_LLAMA_SYNC_STATUS}" in
        pulled)
            echo "Pulled llama.cpp (${_LLAMA_LOCAL_HEAD:0:7} → ${_LLAMA_REMOTE_HEAD:0:7})."
            ;;
        offline)
            echo "Could not reach llama.cpp upstream. Using the local checkout."
            ;;
        current)
            if llama_binary_is_current "$build_type"; then
                echo "llama-server is current (${build_type} @ $(llama_local_head | cut -c1-7))."
                return 0
            fi
            ;;
    esac

    echo "Rebuilding llama-server (${build_type})..."
    # Apply before wiping build/, so a patch failure keeps the current binary.
    if ! llama_apply_local_patches; then
        return 1
    fi
    llama_wipe_build
    llama_build_server "$build_type" "$nproc"
}

# Sets _LLAMA_OUTDATED (0|1) and _LLAMA_OUTDATED_REASON.
llama_check_outdated() {
    local head
    _LLAMA_OUTDATED=0
    _LLAMA_OUTDATED_REASON=""

    llama_read_stamp
    head="$(llama_local_head)"

    if llama_fetch_status && [[ "$_LLAMA_UPSTREAM_AHEAD" -eq 1 ]]; then
        _LLAMA_OUTDATED=1
        _LLAMA_OUTDATED_REASON="upstream has newer commits (local ${_LLAMA_LOCAL_HEAD:0:7} → upstream ${_LLAMA_REMOTE_HEAD:0:7})"
        return 0
    fi

    if [[ -n "$head" && -n "$_LLAMA_STAMP_COMMIT" && "$_LLAMA_STAMP_COMMIT" != "$head" ]]; then
        _LLAMA_OUTDATED=1
        _LLAMA_OUTDATED_REASON="binary was built @ ${_LLAMA_STAMP_COMMIT:0:7} but llama.cpp is now @ ${head:0:7}"
        return 0
    fi

    if [[ -x "${LLAMA_SERVER}" && -z "$_LLAMA_STAMP_COMMIT" ]]; then
        _LLAMA_OUTDATED=1
        _LLAMA_OUTDATED_REASON="no build stamp (cannot verify llama-server version)"
    fi
}

llama_warn_if_outdated() {
    [[ -x "${LLAMA_SERVER}" ]] || return 0
    local root py
    root="$(llama_serve_root)"
    py="${root}/.venv/bin/python"
    if [[ -x "$py" ]]; then
        "$py" -m tui.data.llama_status --warn || true
        return 0
    fi
    llama_check_outdated
    if [[ "$_LLAMA_OUTDATED" -eq 1 ]]; then
        echo "[!] llama-server is out of date: ${_LLAMA_OUTDATED_REASON}." >&2
        echo "    To update:  llm-serve update" >&2
    fi
}
