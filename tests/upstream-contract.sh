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
if [[ "${result}" == "upstream-patch: _check_model_downloaded in app/launch.py has 0 places 'if not groups: return False' and 0 places 'if ... _handler_files_downloaded(...): return False', expected one" ]]; then
    _pass "readiness_check_anchor_missing_stops_the_patch"
else
    _fail "readiness_check_anchor_missing_stops_the_patch" "${result}"
fi

# upstream's readiness check of the files of chatterbox's handler asks the
# family files instead, which also count an incomplete copy as missing
HANDLER="${SOURCE}/handler"
mkdir -p "${HANDLER}"
cp -r "${SOURCE}/app-original" "${HANDLER}/app"
python3 -I - "${HANDLER}/app/launch.py" << 'PYTHON'
import sys
from pathlib import Path

launch = Path(sys.argv[1])
launch.write_text(launch.read_text(encoding="utf-8").replace(
    "    if not groups:\n        return False\n    return all(groups)\n",
    "    if groups:\n        if not all(groups):\n            return False\n    else:\n"
    "        file_defs = _handler_model_files(model_type)\n"
    "        if not file_defs or not _handler_files_downloaded(file_defs):\n            return False\n    return True\n"),
    encoding="utf-8")
PYTHON
result=$(cd "${HANDLER}" && python3 -I "${PATCHER}" launch > /dev/null 2>&1 && grep -n -e "_handler_files_downloaded" -e "family_files_present" app/launch.py)
if [[ "${result}" =~ ^[0-9]+:"        if not _maestro_model_files.family_files_present(wgp, model_type):"$ ]]; then
    _pass "readiness_check_of_the_handler_files_asks_the_family_files"
else
    _fail "readiness_check_of_the_handler_files_asks_the_family_files" "${result}"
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

# the Studio jobs launch.py recovers at its start go through maestro_resume,
# which the server's startup then runs
RESUME="${SOURCE}/resume"
mkdir -p "${RESUME}/app/services/agent_access"
cat > "${RESUME}/app/launch.py" << 'PYTHON'
"""Maestro's server."""
import threading
from pathlib import Path

from fastapi import FastAPI
from services.job_lifecycle import register_terminal_listener, release_held, snapshot_job, try_start
from services.studio_enhancement import StudioJobArchive

api = FastAPI(title="Maestro API", version="1.0.0")
_app_dir = "."
_studio_job_archive = StudioJobArchive(Path(_app_dir) / "settings" / "studio_queue")
_jobs: dict = _agent_access_backend.registry(_studio_job_archive.recover())
register_terminal_listener(_studio_job_archive.save)


def _run_held_studio_jobs(job_ids):
    return job_ids


def _run_generation(job_id):
    return job_id


def generate(job_id):
    threading.Thread(target=_run_generation, args=(job_id,), daemon=False).start()
PYTHON
cat > "${RESUME}/app/services/studio_enhancement.py" << 'PYTHON'
import json


class StudioJobArchive:
    def save(self, job, *_args):
        with _disk_lock:
            if job.get("dismissed"):
                self.remove(job["id"])
                return
            if not self._eligible(job):
                return
            if job.get("enhancement"):
                data = dict(job)
            else:
                data = {"id": job["id"]}
            self.write(json.dumps(data))

    @staticmethod
    def _eligible(job):
        return bool(job.get("enhancement")) or job.get("status") == "failed"

    def recover(self):
        result = {}
        for job in self.saved():
            if job['status'] in {'queued', 'running'}:
                job.update(status='held', phase='', message='Recovered after restart — ready to resume')
                if job['enhancement']['state'] == 'enhancing':
                    job['enhancement']['state'] = 'pending'
            result[job['id']] = job
        return result
PYTHON
cat > "${RESUME}/app/services/agent_access/jobs.py" << 'PYTHON'
class JobRegistry(dict):
    def __setitem__(self, key, value):
        is_new = key not in self
        dict.__setitem__(self, key, value)
        if is_new and self._on_insert is not None:
            self._on_insert(key, value, None)
PYTHON
cp "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-original.py"
cp "${RESUME}/app/services/studio_enhancement.py" "${SOURCE}/resume-archive-original.py"
cp "${RESUME}/app/services/agent_access/jobs.py" "${SOURCE}/resume-registry-original.py"
result=$(cd "${RESUME}" && python3 -I "${PATCHER}" resume 2>&1 && grep -n _maestro_resume app/launch.py)
expected='upstream-patch: app/launch.py: the jobs _studio_job_archive.recover() holds at line 12 start with the server
upstream-patch: app/services/studio_enhancement.py: StudioJobArchive keeps every job maestro_resume marks with all its parameters until it ends
2:import maestro_resume as _maestro_resume
13:_jobs: dict = _agent_access_backend.registry(_maestro_resume.recover(_studio_job_archive))
14:api.add_event_handler("startup", lambda: _maestro_resume.resume(globals(), _studio_job_archive, _jobs))'
if [[ "${result}" == "${expected}" ]]; then
    _pass "resume_starts_the_recovered_jobs_with_the_server"
else
    _fail "resume_starts_the_recovered_jobs_with_the_server" "${result}"
fi

# the archive keeps an ordinary job maestro_resume marks with all its parameters
# until it ends, and recovers it although it has no enhancement
result=$(grep -n _maestro_resume "${RESUME}/app/services/studio_enhancement.py")
expected='1:import maestro_resume as _maestro_resume
8:            if _maestro_resume.leaves(job) and not self._eligible(job):
16:            if job.get("enhancement") or _maestro_resume.kept(job):
24:        return (bool(job.get("enhancement")) or job.get("status") == "failed") or _maestro_resume.kept(job)'
if [[ "${result}" == "${expected}" ]] \
    && grep -qxF "                if job.get('enhancement') and (job['enhancement']['state'] == 'enhancing'):" \
        "${RESUME}/app/services/studio_enhancement.py"; then
    _pass "resume_keeps_the_ordinary_jobs_in_the_archive"
else
    _fail "resume_keeps_the_ordinary_jobs_in_the_archive" "${result}"
fi

# a second run of the step stops the build instead of patching twice
result=$(cd "${RESUME}" && python3 -I "${PATCHER}" resume 2>&1)
if [[ "${result}" == "upstream-patch: app/launch.py is patched for the restart already" ]]; then
    _pass "resume_twice_stops_the_patch"
else
    _fail "resume_twice_stops_the_patch" "${result}"
fi

# a recovery that no longer holds a queued or running job stops the build,
# because what maestro_resume releases would then be unknown
cp "${SOURCE}/resume-launch-original.py" "${RESUME}/app/launch.py"
python3 -I - "${RESUME}/app/services/studio_enhancement.py" "${SOURCE}/resume-archive-original.py" << 'PYTHON'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text(encoding="utf-8").replace(
    "status='held'", "status='interrupted'"), encoding="utf-8")
PYTHON
result=$(cd "${RESUME}" && python3 -I "${PATCHER}" resume 2>&1)
if [[ "${result}" == "upstream-patch: StudioJobArchive.recover of app/services/studio_enhancement.py (line 22) no longer holds a saved job whose status is queued or running, which maestro_resume starts again" ]] \
    && cmp -s "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-original.py"; then
    _pass "resume_without_the_hold_of_the_archive_stops_the_patch"
else
    _fail "resume_without_the_hold_of_the_archive_stops_the_patch" "${result}"
fi

# a launch.py that no longer recovers the archive into its jobs stops the build
cp "${SOURCE}/resume-archive-original.py" "${RESUME}/app/services/studio_enhancement.py"
python3 -I - "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-original.py" << 'PYTHON'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text(encoding="utf-8").replace(
    "_studio_job_archive.recover()", "{}"), encoding="utf-8")
PYTHON
result=$(cd "${RESUME}" && python3 -I "${PATCHER}" resume 2>&1)
if [[ "${result}" == "upstream-patch: app/launch.py calls _studio_job_archive.recover() 0 times at its top level, expected once" ]]; then
    _pass "resume_without_the_recovery_stops_the_patch"
else
    _fail "resume_without_the_recovery_stops_the_patch" "${result}"
fi

# an archive that no longer writes a job with all its parameters in one place
# stops the build, and neither file changes
cp "${SOURCE}/resume-launch-original.py" "${RESUME}/app/launch.py"
python3 -I - "${RESUME}/app/services/studio_enhancement.py" "${SOURCE}/resume-archive-original.py" << 'PYTHON'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text(encoding="utf-8").replace(
    'if job.get("enhancement"):', 'if job.get("enhancement") is not None:'), encoding="utf-8")
PYTHON
cp "${RESUME}/app/services/studio_enhancement.py" "${SOURCE}/resume-archive-changed.py"
result=$(cd "${RESUME}" && python3 -I "${PATCHER}" resume 2>&1)
if [[ "${result}" == "upstream-patch: StudioJobArchive.save of app/services/studio_enhancement.py (line 5) has 0 places 'if job.get(\"enhancement\"):', where it writes a job with all its parameters, expected one" ]] \
    && cmp -s "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-original.py" \
    && cmp -s "${RESUME}/app/services/studio_enhancement.py" "${SOURCE}/resume-archive-changed.py"; then
    _pass "resume_without_the_full_record_of_the_archive_stops_the_patch"
else
    _fail "resume_without_the_full_record_of_the_archive_stops_the_patch" "${result}"
fi

# a registry that no longer reports a new job stops the build, because a job
# queued held would then not be kept
cp "${SOURCE}/resume-archive-original.py" "${RESUME}/app/services/studio_enhancement.py"
python3 -I - "${RESUME}/app/services/agent_access/jobs.py" "${SOURCE}/resume-registry-original.py" << 'PYTHON'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text(encoding="utf-8").replace(
    "self._on_insert(key, value, None)", "pass"), encoding="utf-8")
PYTHON
result=$(cd "${RESUME}" && python3 -I "${PATCHER}" resume 2>&1)
if [[ "${result}" == "upstream-patch: JobRegistry.__setitem__ of app/services/agent_access/jobs.py no longer calls self._on_insert, through which maestro_resume keeps a job queued held" ]] \
    && cmp -s "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-original.py" \
    && cmp -s "${RESUME}/app/services/studio_enhancement.py" "${SOURCE}/resume-archive-original.py"; then
    _pass "resume_without_the_insert_of_the_registry_stops_the_patch"
else
    _fail "resume_without_the_insert_of_the_registry_stops_the_patch" "${result}"
fi

# a launch.py whose terminal listener no longer saves the archive stops the
# build, because a kept job that ended would then stay and run again
cp "${SOURCE}/resume-registry-original.py" "${RESUME}/app/services/agent_access/jobs.py"
python3 -I - "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-original.py" << 'PYTHON'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text(encoding="utf-8").replace(
    "register_terminal_listener(_studio_job_archive.save)", "register_terminal_listener(print)"), encoding="utf-8")
PYTHON
cp "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-changed.py"
result=$(cd "${RESUME}" && python3 -I "${PATCHER}" resume 2>&1)
if [[ "${result}" == "upstream-patch: app/launch.py registers _studio_job_archive.save as a terminal listener 0 times at its top level, expected once: through it a kept job leaves the archive when it ends" ]] \
    && cmp -s "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-changed.py" \
    && cmp -s "${RESUME}/app/services/studio_enhancement.py" "${SOURCE}/resume-archive-original.py"; then
    _pass "resume_without_the_terminal_listener_of_the_archive_stops_the_patch"
else
    _fail "resume_without_the_terminal_listener_of_the_archive_stops_the_patch" "${result}"
fi

# a Studio submission that starts _run_generation with more than the job id
# stops the build, because maestro_resume keeps a queued job by its id alone
python3 -I - "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-original.py" << 'PYTHON'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text(encoding="utf-8").replace(
    "args=(job_id,)", "args=(job_id, True)"), encoding="utf-8")
PYTHON
cp "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-changed.py"
result=$(cd "${RESUME}" && python3 -I "${PATCHER}" resume 2>&1)
if [[ "${result}" == "upstream-patch: app/launch.py starts _run_generation at line 25 with more than the job id, where maestro_resume keeps a queued job by its id alone" ]] \
    && cmp -s "${RESUME}/app/launch.py" "${SOURCE}/resume-launch-changed.py" \
    && cmp -s "${RESUME}/app/services/studio_enhancement.py" "${SOURCE}/resume-archive-original.py"; then
    _pass "resume_with_a_generation_started_with_more_than_its_id_stops_the_patch"
else
    _fail "resume_with_a_generation_started_with_more_than_its_id_stops_the_patch" "${result}"
fi

# every request to a chat completion address or to Anthropic waits as long as
# services.llm_timeout_seconds says and keeps upstream's connect timeout; the
# list of models and the token count keep their own timeouts
LLM="${SOURCE}/llm"
mkdir -p "${LLM}/app/services"
cat > "${LLM}/app/services/llm_service.py" << 'PYTHON'
"""A language model service."""
import requests


def _server_url():
    return "http://provider"


def models(url):
    return requests.get(f"{url}/v1/models", timeout=10)


def tokens(text):
    return requests.post(f"{_server_url()}/tokenize", json={"content": text}, timeout=(5, 30))


def generate(payload):
    return requests.post(
        f"{_server_url()}/v1/chat/completions",
        json=payload,
        timeout=(10, 600),
    )


def generate_streaming(payload):
    return requests.post(f"{_server_url()}/v1/chat/completions", json=payload, timeout=(10, 600), stream=True)


def generate_anthropic(payload):
    return requests.post("https://api.anthropic.com/v1/messages", json=payload, timeout=600)


def server_command(server_exe, gguf_path):
    cmd = [
        server_exe,
        "--model", gguf_path,
    ]
    return cmd
PYTHON
cp "${LLM}/app/services/llm_service.py" "${SOURCE}/llm_service-original.py"
result=$(cd "${LLM}" && python3 -I "${PATCHER}" llm 2>&1 && python3 -I - app/services/llm_service.py << 'PYTHON' 2>&1
import sys

for line in open(sys.argv[1], encoding="utf-8"):
    if "timeout" in line:
        print(line.strip())
PYTHON
)
expected='upstream-patch: app/services/llm_service.py: read timeout of services.llm_timeout_seconds in 3 requests at lines 18, 26, 30 and in the llama-server command at line 34
import maestro_llm_timeout as _maestro_llm_timeout
return requests.get(f"{url}/v1/models", timeout=10)
return requests.post(f"{_server_url()}/tokenize", json={"content": text}, timeout=(5, 30))
timeout=_maestro_llm_timeout.timeout((10, 600)),
return requests.post(f"{_server_url()}/v1/chat/completions", json=payload, timeout=_maestro_llm_timeout.timeout((10, 600)), stream=True)
return requests.post("https://api.anthropic.com/v1/messages", json=payload, timeout=_maestro_llm_timeout.timeout(600))
cmd += ["--timeout", _maestro_llm_timeout.server_timeout()]'
if [[ "${result}" == "${expected}" ]]; then
    _pass "llm_requests_wait_as_long_as_the_setting"
else
    _fail "llm_requests_wait_as_long_as_the_setting" "${result}"
fi

# a request to the language model without a timeout stops the build with the
# file and its line
python3 -I - "${LLM}/app/services/llm_service.py" "${SOURCE}/llm_service-original.py" << 'PYTHON'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text(encoding="utf-8").replace(
    "json=payload, timeout=600)", "json=payload)"), encoding="utf-8")
PYTHON
result=$(cd "${LLM}" && python3 -I "${PATCHER}" llm 2>&1)
if [[ "${result}" == "upstream-patch: the request of app/services/llm_service.py at line 30 names no timeout, so it waits without the setting services.llm_timeout_seconds" ]]; then
    _pass "llm_request_without_timeout_stops_the_patch"
else
    _fail "llm_request_without_timeout_stops_the_patch" "${result}"
fi

# a llama-server command the patch no longer finds stops the build, because
# llama-server would keep its default read and write timeout of 600 seconds
python3 -I - "${LLM}/app/services/llm_service.py" "${SOURCE}/llm_service-original.py" << 'PYTHON'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text(encoding="utf-8").replace(
    '"--model", gguf_path,', '"-m", gguf_path,'), encoding="utf-8")
PYTHON
result=$(cd "${LLM}" && python3 -I "${PATCHER}" llm 2>&1)
if [[ "${result}" == 'upstream-patch: app/services/llm_service.py has 0 commands cmd = [..., "--model", ...] of llama-server, expected one' ]]; then
    _pass "llm_without_the_llama_server_command_stops_the_patch"
else
    _fail "llm_without_the_llama_server_command_stops_the_patch" "${result}"
fi

# each value of the GPU stands on its own: get_live_stats is wrapped and the
# try of the classic statistics becomes one call that reads each query
GPU="${SOURCE}/gpu"
mkdir -p "${GPU}/app/services" "${GPU}/app/shared/utils"
cat > "${GPU}/app/services/live_stats.py" << 'PYTHON'
"""Live statistics."""


def get_live_stats():
    gpu_available = False
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        gpu_available = True
    except Exception:
        gpu_available = False
    return {"ram": {"used_gb": 1.0, "total_gb": 2.0}, "gpu": {"available": gpu_available}}
PYTHON
cat > "${GPU}/app/shared/utils/stats.py" << 'PYTHON'
"""Classic statistics."""
import pynvml


class SystemStatsApp:
    def get_system_stats(self, first=False):
        ram_used_gb, ram_total_gb, ram_percent = 1.0, 2.0, 50.0
        if first:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_percent = util.gpu
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram_percent = (mem_info.used / mem_info.total) * 100
                vram_used_gb = mem_info.used / (1024**3)
                vram_total_gb = mem_info.total / (1024**3)
            except pynvml.NVMLError:
                gpu_percent, vram_percent, vram_used_gb, vram_total_gb = 0, 0, 0, 0
        return f"{gpu_percent} {vram_percent} {vram_used_gb} {vram_total_gb}"
PYTHON
cp "${GPU}/app/shared/utils/stats.py" "${SOURCE}/stats-original.py"
cp "${GPU}/app/services/live_stats.py" "${SOURCE}/live_stats-original.py"
result=$(cd "${GPU}" && python3 -I "${PATCHER}" gpu 2>&1 && python3 -I - app/services/live_stats.py app/shared/utils/stats.py << 'PYTHON' 2>&1
import sys

print(open(sys.argv[1], encoding="utf-8").read().splitlines()[-4:])
print(open(sys.argv[2], encoding="utf-8").read(), end="")
PYTHON
)
expected='upstream-patch: app/services/live_stats.py: every value of the GPU in get_live_stats on its own
upstream-patch: app/shared/utils/stats.py: every value of the GPU in get_system_stats on its own, line 9
['"'"'# every value of the GPU on its own (app/maestro_gpu_stats.py)'"'"', '"'"'import maestro_gpu_stats as _maestro_gpu_stats  # noqa: E402'"'"', '"'"''"'"', '"'"'get_live_stats = _maestro_gpu_stats.every_value(get_live_stats)'"'"']
"""Classic statistics."""
import maestro_gpu_stats as _maestro_gpu_stats
import pynvml


class SystemStatsApp:
    def get_system_stats(self, first=False):
        ram_used_gb, ram_total_gb, ram_percent = 1.0, 2.0, 50.0
        if first:
            gpu_percent, vram_percent, vram_used_gb, vram_total_gb = _maestro_gpu_stats.classic(ram_used_gb, ram_total_gb, ram_percent)
        return f"{gpu_percent} {vram_percent} {vram_used_gb} {vram_total_gb}"'
if [[ "${result}" == "${expected}" ]]; then
    _pass "gpu_values_each_on_their_own"
else
    _fail "gpu_values_each_on_their_own" "${result}"
fi

# a try of the classic statistics that no longer sets one of the four values
# stops the build before either file is written, because upstream changed
# what the call replaces
python3 -I - "${GPU}/app/shared/utils/stats.py" "${SOURCE}/stats-original.py" "${GPU}/app/services/live_stats.py" "${SOURCE}/live_stats-original.py" << 'PYTHON'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text(encoding="utf-8").replace(
    "                vram_total_gb = mem_info.total / (1024**3)\n", "").replace(
    "gpu_percent, vram_percent, vram_used_gb, vram_total_gb = 0, 0, 0, 0", "gpu_percent = vram_percent = vram_used_gb = 0"),
    encoding="utf-8")
Path(sys.argv[3]).write_text(Path(sys.argv[4]).read_text(encoding="utf-8"), encoding="utf-8")
PYTHON
result=$(cd "${GPU}" && python3 -I "${PATCHER}" gpu 2>&1)
if [[ "${result}" == "upstream-patch: the try of app/shared/utils/stats.py at line 9 no longer sets vram_total_gb" ]] \
    && cmp -s "${GPU}/app/services/live_stats.py" "${SOURCE}/live_stats-original.py"; then
    _pass "gpu_try_without_a_value_stops_the_patch"
else
    _fail "gpu_try_without_a_value_stops_the_patch" "${result}"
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
