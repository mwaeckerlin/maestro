#!/usr/bin/env bash
# Upstream layout contract: bin/upstream-install.py finds the Python version of
# the Sol runtime where upstream keeps launcher_profile.js, in
# scripts/pinokio/ since upstream moved it from the root, and in the root where
# an older source has it.
#
# Usage: tests/upstream-contract.sh

set -uo pipefail
cd "$(dirname "$0")/.."

PASS=0
FAIL=0
declare -a FAILED_NAMES

_pass() { PASS=$((PASS + 1)); echo "  PASS  $1"; }
_fail() { FAIL=$((FAIL + 1)); FAILED_NAMES+=("$1"); echo "  FAIL  $1: $2"; }

HELPER="$(pwd)/bin/upstream-install.py"
SOURCE=$(mktemp -d)
trap 'rm -rf "${SOURCE}"' EXIT
PROFILE='const solRuntimeProfile = () => ({
    env: "env-sol",
    python: "3.11",
})'

# the helper reads its files relative to the current directory
_python_version() {
    (cd "$1" && python3 -I "${HELPER}" python-version 2>&1)
}

echo "==> Upstream layout contract: launcher_profile.js"

mkdir -p "${SOURCE}/current/scripts/pinokio"
printf '%s\n' "${PROFILE}" > "${SOURCE}/current/scripts/pinokio/launcher_profile.js"
result=$(_python_version "${SOURCE}/current")
if [[ "${result}" == "3.11" ]]; then
    _pass "profile_in_scripts_pinokio"
else
    _fail "profile_in_scripts_pinokio" "${result}"
fi

mkdir -p "${SOURCE}/old"
printf '%s\n' "${PROFILE}" > "${SOURCE}/old/launcher_profile.js"
result=$(_python_version "${SOURCE}/old")
if [[ "${result}" == "3.11" ]]; then
    _pass "profile_in_root"
else
    _fail "profile_in_root" "${result}"
fi

mkdir -p "${SOURCE}/none"
result=$(_python_version "${SOURCE}/none")
if [[ "${result}" == *"cannot read scripts/pinokio/launcher_profile.js"* ]]; then
    _pass "missing_profile_names_the_current_path"
else
    _fail "missing_profile_names_the_current_path" "${result}"
fi

# torch.js installs torch with --no-deps; the helper asks for its dependencies
# once more, without --no-deps, with the index of torch as an extra index
result=$(python3 -I - "${HELPER}" << 'PYTHON' 2>&1
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("upstream_install", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch = ("uv pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 "
         "--index-url https://download.pytorch.org/whl/cu130 --force-reinstall --no-deps")
print(" ".join(module.dependency_command(torch) or ["none"]))
print(module.dependency_command("uv pip install 'triton>=3.6,<3.7' --force-reinstall"))
PYTHON
)
expected="uv pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
None"
if [[ "${result}" == "${expected}" ]]; then
    _pass "torch_dependencies_installed_after_no_deps"
else
    _fail "torch_dependencies_installed_after_no_deps" "${result}"
fi

echo ""
echo "==> Upstream layout contract results: ${PASS} passed, ${FAIL} failed"
if [[ ${FAIL} -gt 0 ]]; then
    echo "==> Failed contracts: ${FAILED_NAMES[*]}"
    exit 1
fi
