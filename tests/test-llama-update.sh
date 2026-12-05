#!/usr/bin/env bash
# Patches stay outside llama.cpp. Update must reverse them, refuse other edits,
# and refuse a pull when the patch does not apply to upstream.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_ROOT="$(mktemp -d /tmp/llm-serve-update-test.XXXXXX)"
PASS=0
FAIL=0

pass() { echo "[PASS] $*"; PASS=$((PASS + 1)); }
fail() { echo "[FAIL] $*"; FAIL=$((FAIL + 1)); }

cleanup() { rm -rf "${TEST_ROOT}"; }
trap cleanup EXIT

export LLAMA_DIR="${TEST_ROOT}/llama.cpp"
export LLAMA_SERVER="${LLAMA_DIR}/build/bin/llama-server"
export LLAMA_BENCH="${LLAMA_DIR}/build/bin/llama-bench"
export LLAMA_PATCH_DIR="${TEST_ROOT}/patches"
mkdir -p "${LLAMA_PATCH_DIR}" "${LLAMA_DIR}/tools/server" "${LLAMA_SERVER%/*}"

# shellcheck source=../lib/llama-build.sh
source "${SCRIPT_DIR}/lib/llama-build.sh"

git -C "${LLAMA_DIR}" init -q
git -C "${LLAMA_DIR}" config user.email "test@test.local"
git -C "${LLAMA_DIR}" config user.name "test"
printf 'line\nold\n' > "${LLAMA_DIR}/tools/server/server-http.cpp"
git -C "${LLAMA_DIR}" add tools/server/server-http.cpp
git -C "${LLAMA_DIR}" commit -q -m base
BASE="$(git -C "${LLAMA_DIR}" rev-parse HEAD)"

printf 'line\nnew\n' > "${LLAMA_DIR}/tools/server/server-http.cpp"
git -C "${LLAMA_DIR}" diff > "${LLAMA_PATCH_DIR}/sample.patch"
git -C "${LLAMA_DIR}" checkout -- tools/server/server-http.cpp
git -C "${LLAMA_DIR}" apply "${LLAMA_PATCH_DIR}/sample.patch"

llama_reverse_known_patches
if [[ -z "$(git -C "${LLAMA_DIR}" status --porcelain)" ]]; then
    pass "applied patch reverses back to a clean tree"
else
    fail "applied patch did not reverse: $(git -C "${LLAMA_DIR}" status --porcelain)"
fi

git -C "${LLAMA_DIR}" apply "${LLAMA_PATCH_DIR}/sample.patch"
echo "extra" >> "${LLAMA_DIR}/tools/server/other.cpp"
git -C "${LLAMA_DIR}" add tools/server/other.cpp
# other.cpp is staged as a new file; porcelain shows it. It is not a patch path.
if llama_dirt_is_only_patched_files; then
    fail "an extra tracked file was treated as patch-owned"
else
    pass "extra tracked file blocks the patched-files check"
fi
git -C "${LLAMA_DIR}" reset -q
rm -f "${LLAMA_DIR}/tools/server/other.cpp"

# Second commit is upstream. The sample patch still applies there.
printf 'line\nold\nmore\n' > "${LLAMA_DIR}/tools/server/server-http.cpp"
git -C "${LLAMA_DIR}" add tools/server/server-http.cpp
git -C "${LLAMA_DIR}" commit -q -m upstream
UP="$(git -C "${LLAMA_DIR}" rev-parse HEAD)"
git -C "${LLAMA_DIR}" checkout -q "$BASE"

if llama_patch_applies_at "$UP" "${LLAMA_PATCH_DIR}/sample.patch"; then
    fail "patch applied to a commit whose context no longer matches"
else
    pass "patch check rejects a commit it does not fit"
fi

# Restore the base file content the patch was made against, committed as upstream-compatible.
git -C "${LLAMA_DIR}" checkout -q "$UP"
printf 'line\nold\n' > "${LLAMA_DIR}/tools/server/server-http.cpp"
git -C "${LLAMA_DIR}" add tools/server/server-http.cpp
git -C "${LLAMA_DIR}" commit -q -m "compatible"
GOOD="$(git -C "${LLAMA_DIR}" rev-parse HEAD)"
if llama_patch_applies_at "$GOOD" "${LLAMA_PATCH_DIR}/sample.patch"; then
    pass "patch check accepts a commit it fits, without dirtying the worktree"
else
    fail "patch check rejected a commit it should fit"
fi
if [[ -z "$(git -C "${LLAMA_DIR}" status --porcelain)" ]]; then
    pass "patch check left the worktree clean"
else
    fail "patch check dirtied the worktree"
fi

echo
echo "${PASS} passed, ${FAIL} failed"
[[ "$FAIL" -eq 0 ]]
