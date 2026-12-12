"""Serve the built Maestro interface of the image without a GPU.

The Maestro server imports its engine at start, and the engine asks CUDA for
the GPU (upstream's app/wgp.py calls torch.cuda.get_device_capability() at
import); without one it stops with «Found no NVIDIA driver». This harness
serves what the image delivers to the browser — ui/dist with the base path
script, behind maestro_serve's ForwardedPrefix — and answers the requests the
base path tests make, plus the start requests after which the interface
enables its controls. It stands in for the Maestro backend only.

Write Song runs the image's own code: the harness takes both song writers,
Write Song and the Director's music track, the text generation route and their
helpers out of the image's launch.py and runs them with the real
services.llm_service against the remote provider of SERVICES: LiteLLM with
qwen3:0.6b, through the relay of the stack's fake-llm. Only wgp, the engine,
and the music rendering of services.director_pipeline are replaced.
"""
import ast
import asyncio
import base64
import math
import os
import re
import sys
import types

sys.path.insert(0, "/opt/maestro/src/app")

import requests as http  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from maestro_serve import HOST, PORT, ForwardedPrefix  # noqa: E402
from services import llm_service  # noqa: E402
from services.studio_enhancement import current_settings as enhancement_settings  # noqa: E402

LAUNCH = "/opt/maestro/src/app/launch.py"
# what the song writers of launch.py need from their module
SONG_WRITER_CONSTANTS = {
    "_SONG_WRITER_FALLBACK", "_SONG_WRITER_FALLBACK_INSTRUMENTAL",
    "_MUSIC3_SONG_WRITER_FALLBACK", "_MUSIC3_SONG_WRITER_FALLBACK_INSTRUMENTAL",
}
SONG_WRITER_FUNCTIONS = {
    "_llm_default_device", "_ensure_llm_loaded", "_music3_writer_duration_instruction",
    "_parse_song_output", "llm_write_song", "llm_generate",
    "_build_music_gen_params", "director_generate_music",
}
# the route of the song writer settings, which only the patched launch.py has
SONG_WRITER_OPTIONAL = {"llm_write_song_options"}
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
)
# what the song writers did, for the tests to read: the model loads, the
# Director's rendered tracks, and the read timeout of the provider requests;
# unload_after_load unloads the model once, right after the next load
observed = {"loads": [], "tracks": [], "read_timeout": None, "unload_after_load": False}


def counted_load(load):
    def load_model(*args, **kwargs):
        observed["loads"].append(kwargs.get("model_id"))
        loaded = load(*args, **kwargs)
        if observed["unload_after_load"]:
            # in the loading thread, right after the load: the song finds the
            # model unloaded at its request, as where a job of the GPU unloaded
            # it between the song's load and its request
            observed["unload_after_load"] = False
            llm_service.unload_model()
        return loaded
    return load_model


llm_service.load_model = counted_load(llm_service.load_model)


def shortened_read(post):
    # llm_service waits 600 s for an answer; a test shortens it to see the timeout
    def short_post(*args, timeout=None, **kwargs):
        if observed["read_timeout"] is not None and isinstance(timeout, tuple):
            timeout = (timeout[0], observed["read_timeout"])
        return post(*args, timeout=timeout, **kwargs)
    return short_post


http.post = shortened_read(http.post)


def submit_and_wait(params, timeout_s=None, out_dir=None, job_id=None):
    # the music rendering of the Director: kept, not rendered
    observed["tracks"].append({"params": params, "out_dir": out_dir, "job_id": job_id})
    return ["track.wav"]


sys.modules["services.director_pipeline"] = types.SimpleNamespace(_submit_and_wait=submit_and_wait)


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
    # the settings of SERVICES with the given ones on top, for one test
    WGP.server_config["services"] = {**SERVICES, **(await request.json())}
    return WGP.server_config["services"]


@api.get("/api/v1/e2e/observed")
def get_observed():
    # with the figures llm_service kept of its last request, and whether a model is loaded
    return {**observed, "metrics": getattr(llm_service, "_last_generation_metrics", None),
            "loaded": llm_service.is_loaded()}


@api.put("/api/v1/e2e/observed")
async def reset_observed(request: Request):
    # forgets the loads and tracks; {"read_timeout": seconds or null, "unload_after_load": true or false}
    settings = await request.json()
    observed.update(loads=[], tracks=[], read_timeout=settings.get("read_timeout"),
                    unload_after_load=bool(settings.get("unload_after_load")))
    return observed


@api.post("/api/v1/e2e/gpu-job-unload")
def gpu_job_unload():
    # what upstream's _run_generation does before a job uses the GPU, in a
    # thread of the server as there
    if llm_service.is_loaded():
        llm_service.unload_model()
    return {"loaded": llm_service.is_loaded()}


@api.get("/api/v1/models")
def models():
    return {"families": [], "models": []}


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


def song_writer_source(path=LAUNCH):
    """The song writer handlers of launch.py with their helpers and the imports of the patch."""
    source = open(path, encoding="utf-8").read()
    lines = source.splitlines(keepends=True)
    parts, found = [], set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            take = any(alias.name.startswith("maestro_") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            take = (node.module or "").startswith("maestro_")
        elif isinstance(node, ast.Assign):
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
            take = bool(names & SONG_WRITER_CONSTANTS)
            found |= names & SONG_WRITER_CONSTANTS
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            take = node.name in SONG_WRITER_FUNCTIONS | SONG_WRITER_OPTIONAL
            found |= {node.name} & (SONG_WRITER_FUNCTIONS | SONG_WRITER_OPTIONAL)
        else:
            take = False
        if take:
            first = min([node.lineno, *(decorator.lineno for decorator in getattr(node, "decorator_list", []))])
            parts.append("".join(lines[first - 1:node.end_lineno]))
    missing = (SONG_WRITER_CONSTANTS | SONG_WRITER_FUNCTIONS) - found
    if missing:
        raise RuntimeError(f"{path} has no {', '.join(sorted(missing))}, which the harness runs")
    return "\n\n".join(parts)


# launch.py's song writer routes, registered on this app before the interface
exec(compile(song_writer_source(), LAUNCH, "exec"), {
    "__name__": "launch",
    "api": api, "Request": Request, "HTTPException": HTTPException,
    "asyncio": asyncio, "math": math, "os": os, "re": re,
    "wgp": WGP, "enhancement_settings": enhancement_settings,
    # the Director's workspace and the pipeline it renders with
    "_get_active_workspace": lambda: "e2e",
    "_workspace_dir": lambda workspace=None: os.path.join(DIRECTOR_WORKSPACE, workspace or "e2e"),
    "_init_pipeline": lambda: None,
    # no GPU: _llm_default_device chooses the CPU
    "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
})

api.mount("/", StaticFiles(directory="/opt/maestro/src/ui/dist", html=True))

if __name__ == "__main__":
    # The launcher's own address, which its HEALTHCHECK asks.
    asyncio.run(uvicorn.Server(uvicorn.Config(ForwardedPrefix(api), host=HOST, port=PORT)).serve())
