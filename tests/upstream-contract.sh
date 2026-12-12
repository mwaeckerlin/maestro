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

echo "==> Upstream patch: bin/upstream-patch.py"

PATCHER="$(pwd)/bin/upstream-patch.py"
SAMPLE="${SOURCE}/patch"
mkdir -p "${SAMPLE}/app/services" "${SAMPLE}/ui/src/lib" "${SAMPLE}/ui/src/api" "${SAMPLE}/ui/src/components/Sidebar"
: > "${SAMPLE}/app/services/__init__.py"
cat > "${SAMPLE}/app/services/llm_service.py" << 'PYTHON'
def load_model():
    pass


def unload_model():
    pass


def generate(prompt, max_new_tokens=256):
    return prompt


def enhance_prompt(prompt, max_new_tokens=200):
    return generate(prompt=prompt, max_new_tokens=max_new_tokens)
PYTHON
cat > "${SAMPLE}/app/launch.py" << 'PYTHON'
import asyncio
from functools import wraps
from fastapi import FastAPI, HTTPException, Request
api = FastAPI()


def _ensure_llm_loaded():
    from services import llm_service
    llm_service.load_model()


def _parse_song_output(raw, instrumental):
    return raw, ""


@api.get("/api/v1/status")
async def status():
    return {}


async def _plan(body):
    from services import llm_service
    return llm_service.generate(prompt=body["prompt"])


@api.post("/api/v1/generate")
async def generate(request: Request):
    body = await request.json()
    return {"plan": await _plan(body)}


@api.post("/api/v1/llm/write-song")
async def llm_write_song(request: Request):
    from services import llm_service
    body = await request.json()
    _ensure_llm_loaded()
    try:
        raw = llm_service.generate(prompt=body["description"], max_new_tokens=body.get("max_new_tokens", 1024))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"raw": raw}


@api.post("/api/v1/director/generate-music")
async def director_generate_music(request: Request):
    from services import llm_service
    body = await request.json()
    _ensure_llm_loaded()
    try:
        raw = await asyncio.to_thread(llm_service.generate, prompt=body["description"], max_new_tokens=body.get("max_new_tokens", 1024))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Song writing failed: {e}")
    return {"raw": raw}


def _interactive_enhancement_slot(function):
    @wraps(function)
    async def wrapped(request: Request):
        try:
            return await function(request)
        except Exception as error:
            raise HTTPException(500, detail=str(error), headers={"X-Maestro-Draft-History": "1"}) from error
    return wrapped


async def _llm_enhance_prompt_payload(body):
    from services import llm_service
    enhance_model = body.get("enhance_model")
    if enhance_model:
        _ensure_llm_loaded(model_id=enhance_model)
    else:
        _ensure_llm_loaded()
    try:
        result = llm_service.enhance_prompt(prompt=body["prompt"], max_new_tokens=body.get("max_new_tokens", 512))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"enhanced": result}


@api.post("/api/v1/llm/enhance-prompt")
@_interactive_enhancement_slot
async def llm_enhance_prompt(request: Request):
    return await _llm_enhance_prompt_payload(await request.json())


@api.post("/api/v1/llm/load")
async def llm_load(request: Request):
    from services import llm_service

    def _load():
        llm_service.load_model()
        return {"status": "ok"}
    return await asyncio.to_thread(_load)


@api.post("/api/v1/llm/unload")
def llm_unload():
    from services import llm_service
    llm_service.unload_model()
    return {"status": "ok"}


@api.post("/api/v1/jobs")
async def submit_job(request: Request):
    from services import llm_service
    llm_service.unload_model()
    return {}


def _check_model_downloaded(model_type: str) -> bool:
    groups = _model_weight_groups(model_type)
    if not groups:
        return False
    return all(groups)


def _download_model_files(model_type: str):
    model_file_list = [wgp.get_model_filename(model_type=model_type)]
    source_type_list = [0]
    for filename, source_type in zip(model_file_list, source_type_list):
        if len(filename) == 0:
            continue
        wgp.download_models(filename, model_type, source_type, 1)
    if not _check_model_downloaded(model_type):
        raise Exception("Download finished but the checkpoint could not be located")
PYTHON
cp -r "${SAMPLE}/app" "${SOURCE}/app-original"
# every synchronous model call in an async function, a helper as much as a
# route, an unload included, runs in a worker thread through
# _maestro_in_thread; the route without a model stays as it is; both song
# writers check the choice in a worker thread where upstream loads the model,
# call maestro_song_writer through _maestro_in_thread, the Director's music
# track instead of asyncio.to_thread, hand it upstream's load of the model,
# which no longer runs on its own, and pass its errors on, and Write Song gets
# its settings route; the prompt enhancement checks its choice in a worker
# thread before the load, hands its loads to maestro_enhancer, which replaces
# llm_service.enhance_prompt in a worker thread, passes its errors on, also
# through upstream's interactive slot, and gets its settings route; the load and unload of Settings answer 409 instead of
# waiting for the model gate; a model without checkpoint URLs downloads the files of its family
# handler, which then decide whether it is downloaded, and a download that
# leaves files missing names them
result=$(cd "${SAMPLE}" && python3 -I "${PATCHER}" launch 2>&1 && python3 -I - app/launch.py << 'PYTHON' 2>&1
import sys

for line in open(sys.argv[1], encoding="utf-8"):
    if "_maestro" in line or 'download_models("' in line or "if not any(" in line:
        print(line.strip())
PYTHON
)
expected='upstream-patch: app/launch.py: model calls in worker threads: _plan, llm_write_song, director_generate_music, _llm_enhance_prompt_payload, submit_job
upstream-patch: app/launch.py: song writer in llm_write_song, director_generate_music, route /api/v1/llm/write-song/options
upstream-patch: app/launch.py: prompt enhancement in _llm_enhance_prompt_payload, _interactive_enhancement_slot, route /api/v1/llm/enhance-prompt/options
upstream-patch: app/launch.py: family files of a model without checkpoint URLs in _download_model_files, _check_model_downloaded
upstream-patch: app/launch.py: llm_load, llm_unload answer 409 where they would wait for the model gate
from maestro_off_loop import in_thread as _maestro_in_thread
import maestro_song_writer as _maestro_song_writer
import maestro_enhancer as _maestro_enhancer
import maestro_model_files as _maestro_model_files
import maestro_model_gate as _maestro_model_gate
return (await _maestro_in_thread(lambda: llm_service.generate(prompt=body["prompt"])))
_maestro_song_choice = (await _maestro_in_thread(lambda: _maestro_song_writer.validate(body, enhancement_settings(wgp.server_config.get("services", {})), answer_tokens=body.get("max_new_tokens", 1024))))
raw = (await _maestro_in_thread(lambda: _maestro_song_writer.writer(_maestro_song_choice, _parse_song_output, load=lambda: _ensure_llm_loaded())(prompt=body["description"], max_new_tokens=body.get("max_new_tokens", 1024))))
except _maestro_song_writer.SongWriterError:
return _maestro_song_writer.options(enhancement_settings(wgp.server_config.get("services", {})))
_maestro_song_choice = (await _maestro_in_thread(lambda: _maestro_song_writer.validate(body, enhancement_settings(wgp.server_config.get("services", {})), answer_tokens=body.get("max_new_tokens", 1024))))
raw = await _maestro_in_thread(lambda: _maestro_song_writer.writer(_maestro_song_choice, _parse_song_output, load=lambda: _ensure_llm_loaded())(prompt=body["description"], max_new_tokens=body.get("max_new_tokens", 1024)))
except _maestro_song_writer.SongWriterError:
if isinstance(error, _maestro_song_writer.SongWriterError):
_maestro_enhance_choice = (await _maestro_in_thread(lambda: _maestro_enhancer.validate(body, enhancement_settings(wgp.server_config.get("services", {})))))
_maestro_enhance_load = lambda: _ensure_llm_loaded(model_id=enhance_model)
_maestro_enhance_load = lambda: _ensure_llm_loaded()
result = (await _maestro_in_thread(lambda: _maestro_enhancer.enhancer(_maestro_enhance_choice, load=_maestro_enhance_load)(prompt=body["prompt"], max_new_tokens=body.get("max_new_tokens", 512))))
except _maestro_song_writer.SongWriterError:
return _maestro_enhancer.options(enhancement_settings(wgp.server_config.get("services", {})))
_maestro_model_gate.unless_used(llm_service.load_model)()
_maestro_model_gate.unless_used(llm_service.unload_model)()
(await _maestro_in_thread(lambda: llm_service.unload_model()))
return _maestro_model_files.family_files_present(wgp, model_type)
if not any(model_file_list):
wgp.download_models("", model_type, 0, -1)
_maestro_model_files.require_family_files(wgp, model_type)'
if [[ "${result}" == "${expected}" ]]; then
    _pass "launch_model_calls_in_worker_threads_and_song_writer"
else
    _fail "launch_model_calls_in_worker_threads_and_song_writer" "${result}"
fi

# a module the call graph cannot read could hide a call of the model, so it
# stops the build
BROKEN="${SOURCE}/broken"
mkdir -p "${BROKEN}"
cp -r "${SOURCE}/app-original" "${BROKEN}/app"
printf '%s\n' "def planner(:" > "${BROKEN}/app/services/planner.py"
result=$(cd "${BROKEN}" && python3 -I "${PATCHER}" launch 2>&1)
if [[ "${result}" == "upstream-patch: services.planner does not parse ("*", line 1), so its calls of the model are unknown" ]]; then
    _pass "unreadable_module_stops_the_patch"
else
    _fail "unreadable_module_stops_the_patch" "${result}"
fi

# a readiness check that no longer answers a model without weight groups with
# False stops the build with the function and the place it looks for
MOVED="${SOURCE}/moved"
mkdir -p "${MOVED}"
cp -r "${SOURCE}/app-original" "${MOVED}/app"
python3 -I - "${MOVED}/app/launch.py" << 'PYTHON'
import sys
from pathlib import Path

launch = Path(sys.argv[1])
launch.write_text(launch.read_text(encoding="utf-8").replace("    if not groups:\n        return False\n", ""), encoding="utf-8")
PYTHON
result=$(cd "${MOVED}" && python3 -I "${PATCHER}" launch 2>&1)
if [[ "${result}" == "upstream-patch: _check_model_downloaded in app/launch.py has 0 places 'if not groups: return False', expected one" ]]; then
    _pass "readiness_check_anchor_missing_stops_the_patch"
else
    _fail "readiness_check_anchor_missing_stops_the_patch" "${result}"
fi

# a download loop that no longer walks the file list with zip stops the build
# with the function and the line of the loop
LOOP="${SOURCE}/loop"
mkdir -p "${LOOP}"
cp -r "${SOURCE}/app-original" "${LOOP}/app"
python3 -I - "${LOOP}/app/launch.py" << 'PYTHON'
import sys
from pathlib import Path

launch = Path(sys.argv[1])
launch.write_text(launch.read_text(encoding="utf-8").replace(
    "zip(model_file_list, source_type_list)", "enumerate(model_file_list)"), encoding="utf-8")
PYTHON
result=$(cd "${LOOP}" && python3 -I "${PATCHER}" launch 2>&1)
if [[ "${result}" == "upstream-patch: _download_model_files in app/launch.py no longer loops over zip(<file list>, ...) (line "*")" ]]; then
    _pass "download_loop_anchor_missing_stops_the_patch"
else
    _fail "download_loop_anchor_missing_stops_the_patch" "${result}"
fi

# a place of the interface that upstream changed stops the build with its file
# and the line the step looks for
: > "${SAMPLE}/ui/src/lib/songWriter.ts"
: > "${SAMPLE}/ui/src/components/Sidebar/SongWriterSettings.tsx"
: > "${SAMPLE}/ui/src/components/Sidebar/MusicControls.tsx"
printf '%s\n' "import { getJson } from './readRequest'" > "${SAMPLE}/ui/src/api/client.ts"
result=$(cd "${SAMPLE}" && python3 -I "${PATCHER}" ui 2>&1)
if [[ "${result}" == *"ui/src/api/client.ts contains 0 times, expected once: export async function writeSong(params: {"* ]]; then
    _pass "ui_anchor_missing_names_file_and_line"
else
    _fail "ui_anchor_missing_names_file_and_line" "${result}"
fi

echo ""
echo "==> Upstream layout contract results: ${PASS} passed, ${FAIL} failed"
if [[ ${FAIL} -gt 0 ]]; then
    echo "==> Failed contracts: ${FAILED_NAMES[*]}"
    exit 1
fi
