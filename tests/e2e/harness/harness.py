"""Serve the built Maestro interface of the image without a GPU.

The Maestro server imports its engine at start, and the engine asks CUDA for
the GPU (upstream's app/wgp.py calls torch.cuda.get_device_capability() at
import); without one it stops with «Found no NVIDIA driver». This harness
serves what the image delivers to the browser — ui/dist with the base path
script, behind maestro_serve's ForwardedPrefix — and answers the requests the
base path tests make, plus the start requests after which the interface
enables its controls. It stands in for the Maestro backend only.

Write Song runs the image's own code: the harness takes both song writers,
Write Song and the Director's music track, the text generation route, the
prompt enhancement route with upstream's interactive slot, and their helpers
out of the image's launch.py and runs them with the real services.llm_service
against the remote provider of SERVICES: LiteLLM with qwen3:0.6b, through the
relay of the stack's fake-llm. The live statistics of the SYSTEM panel run
the image's route and services.live_stats on NVML as the NVIDIA GB10 answers
(gb10_nvml). Only wgp, the engine, the job list, the music rendering of
services.director_pipeline and NVML are replaced.
"""
import ast
import asyncio
import base64
import importlib.util
import math
import os
import re
import sys
import tempfile
import threading
import time
import types
import uuid
from functools import wraps
from pathlib import Path

sys.path.insert(0, "/opt/maestro/src/app")

import maestro_llm_timeout  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from maestro_serve import HOST, PORT, ForwardedPrefix, HealthProbe  # noqa: E402
from services import llm_service  # noqa: E402
from services.studio_enhancement import (  # noqa: E402
    captured_settings, current_settings as enhancement_settings, enhancement_context, enhancement_warnings,
    record_review_warning,
)

LAUNCH = "/opt/maestro/src/app/launch.py"


def ace_music_handler():
    """The handler of ACE Music, whose names launch.py imports; alone, without the handlers of models/TTS/__init__.py."""
    spec = importlib.util.spec_from_file_location("ace_music_flash_handler",
                                                  "/opt/maestro/src/app/models/TTS/ace_music_flash_handler.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ace_music = ace_music_handler()
# what the song writers of launch.py need from their module
SONG_WRITER_CONSTANTS = {
    "_SONG_WRITER_FALLBACK", "_SONG_WRITER_FALLBACK_INSTRUMENTAL",
    "_MUSIC3_SONG_WRITER_FALLBACK", "_MUSIC3_SONG_WRITER_FALLBACK_INSTRUMENTAL",
}
SONG_WRITER_FUNCTIONS = {
    "_llm_default_device", "_ensure_llm_loaded", "_music3_writer_duration_instruction",
    "_parse_song_output", "llm_write_song", "llm_generate",
    # the check of the images a request to llm_generate attaches, which upstream v4.6.0 runs on every request, and
    # the join it checks each image with
    "_llm_image_paths", "_safe_join",
    "_build_music_gen_params", "director_generate_music",
    # the writer guide of ACE Music and the check that its terms are accepted
    "_ace_music_writer_guide", "_require_ace_music_terms",
}
# the route of the song writer settings, which only the patched launch.py has
SONG_WRITER_OPTIONAL = {"llm_write_song_options"}
# the prompt enhancement route, with upstream's slot that keeps it off a running
# generation, and the route of its settings, which only the patched launch.py has
ENHANCEMENT_CONSTANTS = {"_PUBLIC_LLM_PROVIDERS", "_DEFAULT_LLM_REPO"}
ENHANCEMENT_FUNCTIONS = {
    "_interactive_enhancement_slot", "_guard_interactive_llm_against_generation", "_enhancement_settings_snapshot",
    "_active_lora_hint", "_llm_enhance_prompt_payload", "llm_enhance_prompt",
    # the enhancement with WanGP's own enhancer and the transcript of the source audio, both of which
    # _llm_enhance_prompt_payload of upstream v4.6.0 calls
    "_enhance_with_wangp", "_source_audio_enhancement_transcript",
    # the enhancement of a queued job once its turn on the GPU comes
    "_apply_deferred_prompt_enhancement",
}
ENHANCEMENT_OPTIONAL = {"llm_enhance_prompt_options"}
# the live statistics of the SYSTEM panel, on the GPU of gb10_nvml
SYSTEM_FUNCTIONS = {"get_system_stats_live"}
CONSTANTS = SONG_WRITER_CONSTANTS | ENHANCEMENT_CONSTANTS
FUNCTIONS = SONG_WRITER_FUNCTIONS | ENHANCEMENT_FUNCTIONS | SYSTEM_FUNCTIONS
OPTIONAL = SONG_WRITER_OPTIONAL | ENHANCEMENT_OPTIONAL
# the services settings of Maestro: the remote provider is LiteLLM behind the
# relay of fake-llm, with the synthetic key; a test that needs the fake model
# itself sets llm_remote_url to FAKE_MODEL_URL
SERVICES = {
    "llm_provider": "remote",
    "llm_remote_url": "http://fake-llm:8000/relay",
    "llm_model_id": "chat",
    "llm_remote_api_key": os.environ["FAKE_LLM_KEY"],
}
# the Director writes its tracks here; nothing is rendered
DIRECTOR_WORKSPACE = "/tmp/director"

# A 1x1 PNG, so an <img> can prove it loaded.
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

api = FastAPI()
requests_seen = []
# the interface stores these settings through the API and reads them on its next load
stored = {
    "model-visibility": {"configured": True, "enabled_models": [], "initialized_mature_models": [], "defaults_version": 1},
    "h3-window-overrides": {"overrides": {}},
    "studio-preferences": {"configured": False},
    # the interface enables its controls only once Maestro reports configured services
    "services-config": {"configured": True, "nsfw_mode": False, "auto_performance": False},
}
WGP = types.SimpleNamespace(
    server_config={"services": dict(SERVICES)},
    # every music model is known, with its name as architecture
    get_model_def=lambda model_type: {"architecture": model_type},
    get_default_settings=lambda model_type: {},
    # no diffusion model is loaded, which the enhancement slot would release
    wan_model=None, offloadobj=None, release_model=lambda: None,
)
# upstream's generation lock, which a test holds as a running generation does
GENERATION_LOCK = threading.Lock()
# whether the test holds it; an enhancement in the slot holds it as well
HELD_BY_TEST = threading.Event()
# the enhancement slot keeps the writer's drafts below this directory
APP_DIR = tempfile.mkdtemp(prefix="maestro-e2e-")
# what the song writers did, for the tests to read: the model loads and the
# Director's rendered tracks; unload_after_load unloads the model right after
# each of the next that many loads
observed = {"loads": [], "tracks": [], "unload_after_load": 0}


def counted_load(load):
    def load_model(*args, **kwargs):
        observed["loads"].append(kwargs.get("model_id"))
        loaded = load(*args, **kwargs)
        if observed["unload_after_load"]:
            # in the loading thread, right after the load: the song finds the
            # model unloaded at its request, as where a job of the GPU unloaded
            # it between the song's load and its request
            observed["unload_after_load"] -= 1
            llm_service.unload_model()
        return loaded
    return load_model


llm_service.load_model = counted_load(llm_service.load_model)


def submit_and_wait(params, timeout_s=None, out_dir=None, job_id=None):
    # the music rendering of the Director: kept, not rendered
    observed["tracks"].append({"params": params, "out_dir": out_dir, "job_id": job_id})
    return ["track.wav"]


sys.modules["services.director_pipeline"] = types.SimpleNamespace(_submit_and_wait=submit_and_wait)


def gb10_nvml():
    """pynvml as NVML of the NVIDIA GB10 answers for GPU 0.

    Utilisation, temperature and power answer; the memory query raises
    NVMLError_NotSupported, because that GPU uses the memory of the system.
    The harness runs without a GPU, so this stand-in is the GPU of the
    SYSTEM panel, which the image's /api/v1/system-stats and
    services.live_stats read.
    """
    class NVMLError(Exception):
        pass

    class NVMLError_NotSupported(NVMLError):
        pass

    def not_supported(handle):
        raise NVMLError_NotSupported("Not Supported")

    return types.SimpleNamespace(
        NVMLError=NVMLError, NVMLError_NotSupported=NVMLError_NotSupported, NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: None, nvmlDeviceGetHandleByIndex=lambda index: "gpu-0",
        nvmlDeviceGetUtilizationRates=lambda handle: types.SimpleNamespace(gpu=96, memory=0),
        nvmlDeviceGetMemoryInfo=not_supported,
        nvmlDeviceGetTemperature=lambda handle, sensor: 61,
        nvmlDeviceGetPowerUsage=lambda handle: 79000,  # milliwatts
    )


sys.modules["pynvml"] = gb10_nvml()


@api.middleware("http")
async def record(request: Request, call_next):
    requests_seen.append({"path": request.url.path, "root_path": request.scope.get("root_path", "")})
    return await call_next(request)


@api.get("/api/v1/e2e/file-url")
def file_url(request: Request):
    # The same shape as Maestro's answers: a root-absolute file address.
    return {"url": "/api/v1/e2e/file/probe.png", "root_path": request.scope.get("root_path", "")}


@api.get("/api/v1/e2e/file/{name}")
def file(name: str):
    return Response(PIXEL, media_type="image/png")


@api.get("/api/v1/e2e/seen")
def seen():
    return JSONResponse(requests_seen[-200:])


@api.get("/api/v1/e2e/ping")
async def ping():
    # answered on the event loop, so its delay is the time the loop was busy
    return {"pong": True}


@api.put("/api/v1/e2e/services")
async def set_services(request: Request):
    # the settings of SERVICES with the given ones on top, for one test; the
    # launcher reads services.llm_timeout_seconds once at the start, and so
    # does the harness here, at the start of each test
    WGP.server_config["services"] = {**SERVICES, **(await request.json())}
    maestro_llm_timeout.configure(WGP.server_config["services"])
    return WGP.server_config["services"]


@api.get("/api/v1/e2e/observed")
def get_observed():
    # with the figures llm_service kept of its last request, and whether a model is loaded
    return {**observed, "metrics": getattr(llm_service, "_last_generation_metrics", None),
            "loaded": llm_service.is_loaded()}


@api.put("/api/v1/e2e/observed")
async def reset_observed(request: Request):
    # forgets the loads and tracks; {"unload_after_load": the number of loads
    # to unload after, true for one}
    settings = await request.json()
    observed.update(loads=[], tracks=[], unload_after_load=int(settings.get("unload_after_load") or 0))
    return observed


@api.post("/api/v1/e2e/gpu-job-unload")
def gpu_job_unload():
    # what upstream's _run_generation does before a job uses the GPU, in a
    # thread of the server as there
    if llm_service.is_loaded():
        llm_service.unload_model()
    return {"loaded": llm_service.is_loaded()}


@api.put("/api/v1/e2e/generation")
async def set_generation(request: Request):
    # {"running": true} holds upstream's generation lock as a running job of the
    # GPU does, {"running": false} lets it go
    running = bool((await request.json()).get("running"))
    if running and not HELD_BY_TEST.is_set():
        if not GENERATION_LOCK.acquire(timeout=30):
            raise HTTPException(status_code=409, detail="The generation lock stayed held for 30 s.")
        HELD_BY_TEST.set()
    elif not running and HELD_BY_TEST.is_set():
        HELD_BY_TEST.clear()
        GENERATION_LOCK.release()
    return {"running": HELD_BY_TEST.is_set()}


@api.get("/api/v1/models")
def models():
    # the start model of the interface, whose options it loads, as a model that
    # takes text: without one, Video › Frames refuses «Enhance prompt» with «No
    # enabled model can use the current text inputs.» before it sends a request
    return {"families": [], "models": [{
        "model_type": "ltx2_22B_distilled_1_1", "name": "LTX-2", "family": "ltx2",
        "architecture": "ltx2_22B_distilled_1_1", "is_i2v": False, "is_t2v": True,
        "guidance_max_phases": 1, "fps": 16, "is_downloaded": True,
    }]}


@api.get("/api/v1/model-options/{model_type}")
def model_options(model_type: str):
    # the interface loads the options and defaults of its start model before it
    # enables its controls; the shape of upstream's own startup fixture
    # (tests/ui/app_startup.cjs) for a model without audio or images
    return {
        "model_type": model_type, "architecture": model_type,
        "guidance_max_phases": 1, "default_guidance_scale": 2.5, "lock_guidance_phases": False,
        "sliding_window": False, "motion_amplitude": False, "flow_shift": False, "tea_cache": False,
        "returns_audio": False, "any_audio_prompt": False, "audio_scale_name": "",
        "lock_inference_steps": False, "lock_guidance_scale": False, "no_negative_prompt": False,
        "i2v_class": False, "t2v_class": False, "image_outputs": False, "supports_end_frame": False,
        "guide_preprocessing": None, "guide_custom_choices": None, "image_ref_choices": None,
        "audio_prompt_type_sources": None, "background_removal_label": None, "sample_solvers": None,
        "fps": 16, "resolution_preset_order": ["720p"],
        "resolution_presets": {"720p": {"label": "720p", "values": {"16:9": "1280x720"}}},
        "supports_auto_aspect": True, "audio_only": False, "omni_reference": False,
    }


@api.get("/api/v1/defaults/{model_type}")
def defaults(model_type: str):
    return {"num_inference_steps": 9, "guidance_scale": 2.5}


@api.get("/api/v1/{name}")
def setting(name: str):
    if name not in stored:
        raise HTTPException(status_code=404)
    return stored[name]


@api.put("/api/v1/{name}")
async def store_setting(name: str, request: Request):
    if name not in stored:
        raise HTTPException(status_code=404)
    stored[name] = {**stored[name], **(await request.json()), "configured": True}
    return stored[name]


@api.get("/classic")
def classic_redirect():
    # Maestro answers the bare /classic with exactly this redirect.
    return RedirectResponse(url="/classic/")


@api.get("/classic/")
def classic(request: Request):
    return HTMLResponse(f"<p id='root-path'>{request.scope.get('root_path', '')}</p>")


@api.get("/maestro-icon.png")
def icon():
    return Response(PIXEL, media_type="image/png")


def launch_source(path=LAUNCH):
    """The song writer and enhancement handlers of launch.py with their helpers and the imports of the patch."""
    source = open(path, encoding="utf-8").read()
    lines = source.splitlines(keepends=True)
    parts, found = [], set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            take = any(alias.name.startswith("maestro_") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            take = (node.module or "").startswith("maestro_")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)}
            take = bool(names & CONSTANTS)
            found |= names & CONSTANTS
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            take = node.name in FUNCTIONS | OPTIONAL
            found |= {node.name} & (FUNCTIONS | OPTIONAL)
        else:
            take = False
        if take:
            first = min([node.lineno, *(decorator.lineno for decorator in getattr(node, "decorator_list", []))])
            parts.append("".join(lines[first - 1:node.end_lineno]))
    missing = (CONSTANTS | FUNCTIONS) - found
    if missing:
        raise RuntimeError(f"{path} has no {', '.join(sorted(missing))}, which the harness runs")
    return "\n\n".join(parts)


# launch.py's song writer and enhancement routes, registered on this app before the interface
LAUNCH_GLOBALS = {
    "__name__": "launch",
    "api": api, "Request": Request, "HTTPException": HTTPException,
    "asyncio": asyncio, "math": math, "os": os, "re": re,
    "wgp": WGP, "enhancement_settings": enhancement_settings,
    # the enhancement slot: upstream's generation lock, no queued jobs, the
    # enhancement context of the image and a directory for the writer's drafts
    "_gen_lock": GENERATION_LOCK, "_jobs": {}, "snapshot_job": lambda job: job,
    "uuid": uuid, "time": time, "Path": Path, "wraps": wraps, "_app_dir": APP_DIR,
    "captured_settings": captured_settings, "enhancement_context": enhancement_context,
    "enhancement_warnings": enhancement_warnings, "record_review_warning": record_review_warning,
    # the Director's workspace and the pipeline it renders with
    "_get_active_workspace": lambda: "e2e",
    "_workspace_dir": lambda workspace=None: os.path.join(DIRECTOR_WORKSPACE, workspace or "e2e"),
    "_init_pipeline": lambda: None,
    # no GPU: _llm_default_device chooses the CPU
    "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
    # the queued job keeps its phase and message
    "update_job": lambda job, **changes: job.update(changes),
    # the names launch.py imports from the handler of ACE Music
    "_ACE_MUSIC_LICENSE_URL": ace_music.LICENSE_URL, "_ACE_MUSIC_MODEL": ace_music.MODEL_TYPE,
    "_ACE_MUSIC_TERMS_KEY": ace_music.TERMS_KEY, "_ACE_MUSIC_TERMS_REQUIRED": ace_music.TERMS_REQUIRED,
    "_ACE_MUSIC_TERMS_VERSION": ace_music.TERMS_VERSION,
}
exec(compile(launch_source(), LAUNCH, "exec"), LAUNCH_GLOBALS)
# the stored settings above answer every other GET of /api/v1/<name>, so the
# live statistics of launch.py go before them
ROUTES = api.router.routes
LIVE_STATS = [route for route in ROUTES if getattr(route, "path", None) == "/api/v1/system-stats"]
if len(LIVE_STATS) != 1:
    raise RuntimeError(f"launch.py registers /api/v1/system-stats {len(LIVE_STATS)} times, expected once")
ROUTES.remove(LIVE_STATS[0])
STORED = next((index for index, route in enumerate(ROUTES) if getattr(route, "path", None) == "/api/v1/{name}"), None)
if STORED is None:
    raise RuntimeError("the harness registers no GET /api/v1/{name} of the stored settings to put the live statistics before")
ROUTES.insert(STORED, LIVE_STATS[0])


@api.post("/api/v1/e2e/deferred-enhancement")
def deferred_enhancement(payload: dict):
    # upstream's enhancement of a queued job, in a thread of the server without
    # an event loop, as the queue runs it once the job's turn on the GPU comes:
    # the job's prompt afterwards, or the error the job would end with beside
    # the job's prompt at that moment
    job, raw_params = {"id": "e2e-job", "params": {}}, {"_deferred_prompt_enhance": payload, "prompt": payload.get("prompt")}
    try:
        LAUNCH_GLOBALS["_apply_deferred_prompt_enhancement"](job, raw_params)
    except Exception as error:
        detail = getattr(error, "detail", None)
        return {"error": type(error).__name__, "status": getattr(error, "status_code", None),
                "detail": detail if isinstance(detail, (dict, str)) else str(error), "prompt": raw_params["prompt"]}
    return {"prompt": raw_params["prompt"]}


api.mount("/", StaticFiles(directory="/opt/maestro/src/ui/dist", html=True))

if __name__ == "__main__":
    # The launcher's own address, which its HEALTHCHECK asks.
    asyncio.run(uvicorn.Server(uvicorn.Config(HealthProbe(ForwardedPrefix(api)), host=HOST, port=PORT)).serve())
