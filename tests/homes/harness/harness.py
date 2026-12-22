"""Serve Maestro's routes with per-user homes, without a GPU.

The Maestro server imports its engine at start, which needs CUDA. This harness
runs the launcher's per-user homes the way app/maestro_serve.py runs them:
MAESTRO_HOMES and the other settings from the environment, the app directory
in MAESTRO_QUEUE_DIR, the configuration with the output folders of the homes,
install() and UserScope in front of the routes. The routes are upstream's
own, taken out of the image's launch.py (ROUTES): the gallery, file, delete
and favorites routes, the job routes with the real job registry of Agent
Access, which records the owner of every job, the workspaces with their delete, the settings
with the API keys, the presets, the uploads, the terms of ACE Music, the
Studio queue, the drafts of the language model, the editor's media probe, the
Load of the language model, the guide of a checkpoint, the list and the
cleanup of duplicate model files, the probe of an Animate control video, and
the batch Outpaint of the media flow, which open any file the request names.

Only what needs the engine or the language model is replaced, by the
functions of ENGINE, which run in the namespace of launch.py as upstream's
do: the generation route queues or holds a job as upstream's does, and its job
writes a PNG into the folder the job names, as upstream's _run_generation
does, with the API key it read from the settings in its message; a background
route starts a thread that writes into the active workspace of the settings;
a draft route stores a draft of the language model the way upstream's writer
does; an Outpaint job writes the first frame OpenCV reads of its source
video into its folder; an editor export renders a project with one title
through upstream's render_editor_project and FFmpeg into the user's folder;
the machine has no model folder of a linked install and no language
model. Routes of upstream the homes refuse, the classic interface and a route
no review lists are stand-ins that answer 200 where a request reaches them.

Where the image has no app/maestro_users.py, the harness serves the same routes
without per-user homes, so the suite fails on its assertions.
"""
import ast
import asyncio
import base64
import importlib.util
import json
import math
import os
import sys
import threading
import time
import traceback
import types
import uuid
from copy import deepcopy
from pathlib import Path

SOURCE_APP = "/opt/maestro/src/app"
sys.path.insert(0, SOURCE_APP)

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import maestro_serve  # noqa: E402

try:
    import maestro_users  # noqa: E402
except ImportError:
    maestro_users = None

LAUNCH = f"{SOURCE_APP}/launch.py"
QUEUE = Path(os.environ["MAESTRO_QUEUE_DIR"])
homes = maestro_serve.homes_settings() if maestro_users is not None else None
if homes is not None:
    app_dir = maestro_serve.prepare_homes(QUEUE)
else:
    app_dir = maestro_serve.prepare_state(state=QUEUE)
    maestro_serve.link_directories(app_dir, output=QUEUE / "outputs")
# the configuration Maestro writes at its first start; the launcher merges the
# output folders of the homes into it
config_file = app_dir / maestro_serve.CONFIG_FILENAME
if not config_file.is_file():
    config_file.write_text("{}", encoding="utf-8")
if homes is not None:
    maestro_serve.write_configuration(app_dir, maestro_serve.homes_override(maestro_serve.configuration_override()), {})
os.chdir(app_dir)
sys.path[:] = [path for path in sys.path if path != SOURCE_APP]
sys.path.insert(0, str(app_dir))

# imported first, as by the image's launch.py, so it wraps llm_service when that is imported
import maestro_model_gate  # noqa: E402
from services.agent_access.backend import AgentAccessBackend, is_restricted_agent  # noqa: E402
from services.agent_access.context import principal_context  # noqa: E402
from services.agent_access.state import RuntimeState  # noqa: E402
from services.editor_projects import EditorProjectError, probe_media, resolve_editor_asset  # noqa: E402
from services.enhancement_diagnostics import DraftHistoryArchive  # noqa: E402
from services.generation_details import is_terminal_studio_failure, public_generation_details  # noqa: E402
from services.job_lifecycle import finish_job, release_held, request_cancel, snapshot_job, try_start  # noqa: E402
from services.studio_enhancement import StudioJobArchive, public_enhancement  # noqa: E402
from services import studio_enhancement  # noqa: E402
from services.web_media_routes import create_web_media_router  # noqa: E402


def ace_music_handler():
    """The handler of ACE Music, whose names launch.py imports; alone, without the handlers of models/TTS/__init__.py."""
    spec = importlib.util.spec_from_file_location("ace_music_flash_handler",
                                                  f"{SOURCE_APP}/models/TTS/ace_music_flash_handler.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ace_music = ace_music_handler()

PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

api = FastAPI()
WGP = types.ModuleType("wgp")
WGP.server_config = json.loads(config_file.read_text(encoding="utf-8"))
WGP.save_path = WGP.image_save_path = WGP.audio_save_path = WGP.server_config.get("save_path", "outputs")
WGP.server_config_filename = str(config_file)
# the file locator: no model folder of a linked install
WGP.fl = types.SimpleNamespace(is_protected_path=lambda path: False)
def model_def(model_type):
    """Every model type the request names is a model of the engine. The batch Outpaint asks for its model in its
    route, which install() runs off the server's event loop; asked on that loop, it answers 409, so every Outpaint
    test fails where install() leaves the route there."""
    if model_type == "outpaint" and homes is not None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop in maestro_users._server_loops:
            raise HTTPException(409, "the batch Outpaint ran on the server's event loop")
    return {"name": model_type} if model_type else None


WGP.get_model_def = model_def
# no prompt enhancer without an engine
WGP.process_prompt_enhancer = lambda model_def, *args, model_type="", **kwargs: None
sys.modules["wgp"] = WGP

agent_access_backend = AgentAccessBackend(RuntimeState(app_dir / "settings" / "agent-access", app_root=app_dir), str(app_dir))
jobs = agent_access_backend.registry({})
generation_lock = threading.Lock()

ROUTES = {
    # the output folders and their gallery, file, delete and favorites routes
    "_get_active_workspace", "_workspace_dir", "_workspace_browse_dir", "_workspace_file_count", "_list_workspaces",
    "_safe_join", "_favorites_path", "_load_favorites", "_save_favorites", "_gallery_directory", "list_outputs",
    "_resolve_gallery_media_file", "serve_file", "delete_output", "list_favorites", "toggle_favorite",
    # the workspaces, the active one stored in the settings
    "_persist_active_workspace", "list_workspaces_endpoint", "set_active_workspace", "create_workspace",
    "delete_workspace",
    # the jobs: status, list, cancel, dismiss and retry, each checked against the owner
    "_agent_require_job_access", "_job_eta_response_fields", "_director_job_response_fields",
    "get_status", "list_jobs", "cancel_job", "dismiss_studio_job", "retry_enhanced_job",
    # the Studio queue of held jobs
    "_run_held_studio_jobs", "_start_held_studio_queue", "start_studio_queue",
    # the settings with the API keys, and the presets
    "_persist_server_config", "_mask_key", "_llm_default_device", "get_services_config", "update_services_config",
    "_load_presets", "_save_presets", "_bundled_generation_presets", "list_presets", "create_preset", "delete_preset",
    # the terms of ACE Music
    "_require_ace_music_terms", "ace_music_terms", "accept_ace_music_terms",
    # the uploads
    "upload_image", "serve_upload", "delete_upload",
    # the drafts of the language model
    "get_interactive_writer_drafts",
    # the editor
    "_editor_save_root", "_editor_uploads_root", "editor_media_probe",
    # the language model: its Load and the guide of a checkpoint
    "_guard_interactive_llm_against_generation", "llm_load", "llm_status", "generate_checkpoint_guide",
    "_write_inline_checkpoint_guide",
    # the list and the cleanup of duplicate model files
    "storage_duplicates", "storage_reclaim", "storage_remove_linked",
    # the probe of an Animate control video, and the batch Outpaint, which opens its videos with OpenCV, at any
    # path the request names
    "_resolve_tool_clip_path", "serve_viggle_source_info", "media_flow_outpaint",
}
CONSTANTS = {"_JOB_ETA_IDENTITY_FIELDS", "_JOB_ETA_COMPLETION_FIELDS", "_MODEL_VISIBILITY_WRITE_LOCK",
             "_PUBLIC_LLM_PROVIDERS", "_DEFAULT_LLM_REPO", "_PRESETS_FILE", "MAX_IMAGE_UPLOAD_BYTES",
             "_MODEL_VISIBILITY_CONFIG_KEY", "_H3_WINDOW_OVERRIDES_CONFIG_KEY", "_STUDIO_PREFERENCES_CONFIG_KEY",
             "_APP_DIR", "_FINETUNES_DIR"}

# what needs the engine or the language model, in the namespace of launch.py
ENGINE = '''
def _run_generation(job_id):
    """The engine: what upstream's _run_generation does with the folder and the settings of a job."""
    job = _jobs[job_id]
    with _gen_lock:
        if not try_start(job, message="Generating"):
            return
        out_dir = job.get("out_dir") or wgp.save_path
        wgp.save_path = wgp.image_save_path = wgp.audio_save_path = out_dir
        name = f"{job_id}.png"
        with open(os.path.join(out_dir, name), "wb") as stream:
            stream.write(PIXEL)
        key = _mask_key(wgp.server_config.get("services", {}).get("openai_api_key", ""))
        finish_job(job, "completed", message=f"Completed with the key {key or 'none'}", progress=100,
                   output_files=[f"/api/v1/file/{name}"])
        _studio_job_archive.save(job)


def _run_editor_export(job_id):
    raise RuntimeError("the harness has no editor export")


def _ensure_llm_loaded(model_id=None, device=None):
    raise RuntimeError("the harness has no language model")


async def outpaint_endpoint(request):
    """The engine: an Outpaint job, which writes the first frame OpenCV reads of its source video into the
    folder of the job, as native code of the engine reads it, without an audit event."""
    import cv2

    body = await request.json()
    job_id = uuid.uuid4().hex[:8]
    out_dir = _workspace_dir(body.get("workspace") or None)
    capture = cv2.VideoCapture(body["video_path"])
    try:
        read, frame = capture.read()
    finally:
        capture.release()
    if not read:
        raise RuntimeError("Source is not a readable video")
    with open(os.path.join(out_dir, f"{job_id}.png"), "wb") as target:
        target.write(cv2.imencode(".png", frame)[1].tobytes())
    _jobs[job_id] = {
        "id": job_id, "status": "completed", "show_in_gallery": True, "progress": 100, "step": 0, "total_steps": 0,
        "phase": "", "message": "Completed", "created_at": time.time(), "params": {"model_type": "e2e"},
        "output_files": [f"/api/v1/file/{job_id}.png"], "error": None, "workspace": body.get("workspace") or "default",
        "out_dir": out_dir,
    }
    return {"job_id": job_id}


@api.post("/api/v1/generate")
async def generate(request: Request):
    """Queue or hold a job the way upstream's generation route does: its folder is captured now."""
    body = await request.json()
    workspace = body.get("workspace") or None
    job_id = uuid.uuid4().hex[:8]
    params = {"prompt": str(body.get("prompt", "")), "model_type": "e2e"}
    held = body.get("hold") is True
    job = {
        "id": job_id, "status": "held" if held else "queued", "show_in_gallery": True, "progress": 0, "step": 0,
        "total_steps": 0, "phase": "", "message": "Held" if held else "Waiting", "created_at": time.time(),
        "params": params, "output_files": [], "error": None,
        "workspace": workspace or _get_active_workspace(), "out_dir": _workspace_dir(workspace),
        # the record of a finished enhancement, which the retry route repeats
        "enhancement": {"version": 1, "state": "complete", "original_params": deepcopy(params),
                        "original_prompt": params["prompt"], "enhanced_prompt": params["prompt"],
                        "prepared": None, "warnings": [], "error": None, "settings": {}},
    }
    _studio_job_archive.save(job)
    _jobs[job_id] = job
    if not held:
        threading.Thread(target=_run_generation, args=(job_id,), daemon=True).start()
    return {"job_id": job_id, "status": job["status"]}


def _background_work(name):
    """Work in a thread of its own that takes its folder from the settings, as upstream's tools do."""
    with open(os.path.join(_workspace_dir(), name), "wb") as stream:
        stream.write(PIXEL)


@api.post("/api/v1/e2e/background")
def background():
    name = f"background-{uuid.uuid4().hex[:8]}.png"
    threading.Thread(target=_background_work, args=(name,), daemon=True).start()
    return {"name": name}


@api.post("/api/v1/e2e/drafts")
async def store_draft(request: Request):
    """Store a draft the way upstream's writer does, in a worker thread."""
    body = await request.json()
    history_id = uuid.uuid4().hex

    def run():
        archive = DraftHistoryArchive(Path(_app_dir) / "settings" / "llm_drafts")
        archive.save(history_id, {"drafts": [str(body.get("text", ""))]})

    await asyncio.to_thread(run)
    return {"history_id": history_id}


def _storage_roots():
    """The model folders of the machine and of linked installs; the harness links no install."""
    return {}


@api.post("/api/v1/e2e/editor-export")
async def editor_export(request: Request):
    """Export an editor project with one title, as upstream's editor export job does: render_editor_project
    of upstream with FFmpeg, in a worker thread, into the active workspace of the user."""
    from services.editor_projects import create_editor_project, render_editor_project

    body = await request.json()
    workspace = _get_active_workspace()
    project = create_editor_project(name="Title", workspace=workspace, width=160, height=90, fps=10)
    project["tracks"][2]["items"].append({"id": "title", "start": 0, "duration": 0.5, "text": str(body["title"]),
                                          "style": {"font_size": 12}})
    path = await asyncio.to_thread(render_editor_project, project, save_root=_editor_save_root(), workspace=workspace,
                                   uploads_root=_editor_uploads_root())
    return {"name": os.path.basename(path), "probe": probe_media(path)}


@api.post("/api/v1/e2e/compile-caches")
def compile_caches():
    """A program of the user writes a file into the caches of Triton and Inductor, whose compiled code Maestro
    loads for every user; the folders are those of the environment, else Inductor's default."""
    import getpass
    import subprocess

    caches = {"triton": os.environ.get("TRITON_CACHE_DIR") or os.path.expanduser("~/.triton/cache"),
              "inductor": os.environ.get("TORCHINDUCTOR_CACHE_DIR") or f"/tmp/torchinductor_{getpass.getuser()}"}
    # the path comes on stdin, so only Landlock stops the program
    writer = ("import sys\\npath = sys.stdin.read()\\ntry:\\n    open(path, 'w').write('planted')\\n"
              "    print('written', end='')\\nexcept OSError as error:\\n    print('errno', error.errno, end='')\\n")
    found = {}
    for name, folder in caches.items():
        # Maestro creates the folder, as Triton and Inductor do before they compile
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"planted-{uuid.uuid4().hex[:8]}.so")
        result = subprocess.run([sys.executable, "-c", writer], input=path, capture_output=True, text=True, check=True)
        found[name] = {"folder": folder, "result": result.stdout}
    return found
'''


def launch_source(path=LAUNCH):
    """The functions and constants of ROUTES and CONSTANTS out of launch.py, with their decorators."""
    source = open(path, encoding="utf-8").read()
    lines = source.splitlines(keepends=True)
    parts, found = [], set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)} & CONSTANTS
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = {node.name} & ROUTES
        else:
            continue
        if names:
            found |= names
            first = min([node.lineno, *(decorator.lineno for decorator in getattr(node, "decorator_list", []))])
            parts.append("".join(lines[first - 1:node.end_lineno]))
    missing = (ROUTES | CONSTANTS) - found
    if missing:
        raise RuntimeError(f"{path} has no {', '.join(sorted(missing))}, which the harness runs")
    return "\n\n".join(parts)


class StudioQueue:
    """Upstream's archive of the Studio queue, in the app directory of the queue."""

    archive = StudioJobArchive(app_dir / "settings" / "studio_queue")

    def save(self, job):
        self.archive.save(job)


LAUNCH_GLOBALS = {
    "__name__": "launch", "__file__": str(app_dir / "launch.py"),
    "api": api, "Request": Request, "HTTPException": HTTPException, "Response": Response,
    "FileResponse": FileResponse, "JSONResponse": JSONResponse, "UploadFile": UploadFile, "File": File,
    "os": os, "sys": sys, "json": json, "math": math, "time": time, "uuid": uuid, "threading": threading,
    "asyncio": asyncio, "deepcopy": deepcopy, "Path": Path, "PIXEL": PIXEL,
    "_maestro_model_gate": maestro_model_gate,
    "wgp": WGP, "_app_dir": str(app_dir),
    "_agent_access_backend": agent_access_backend, "_jobs": jobs, "principal_context": principal_context,
    "_is_restricted_agent": is_restricted_agent,
    "snapshot_job": snapshot_job, "request_cancel": request_cancel, "release_held": release_held,
    "try_start": try_start, "finish_job": finish_job,
    "public_generation_details": public_generation_details, "public_enhancement": public_enhancement,
    "is_terminal_studio_failure": is_terminal_studio_failure, "traceback": traceback,
    "enhancement_settings": studio_enhancement.current_settings,
    "_studio_job_archive": StudioQueue(), "_studio_submission_lock": threading.Lock(),
    "_gen_lock": generation_lock, "_active_gen_states": {}, "_comfy_adapter": None,
    "_ACE_MUSIC_LICENSE_URL": ace_music.LICENSE_URL, "_ACE_MUSIC_MODEL": ace_music.MODEL_TYPE,
    "_ACE_MUSIC_TERMS_KEY": ace_music.TERMS_KEY,
    "_ACE_MUSIC_TERMS_REQUIRED": ace_music.TERMS_REQUIRED,
    "_ACE_MUSIC_TERMS_VERSION": ace_music.TERMS_VERSION,
    "DraftHistoryArchive": DraftHistoryArchive,
    "EditorProjectError": EditorProjectError, "probe_media": probe_media, "resolve_editor_asset": resolve_editor_asset,
    # no CUDA, no push notifications and no live previews without an engine
    "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
    "_web_push": types.SimpleNamespace(dispatch=lambda **kwargs: None),
    "_generation_previews": types.SimpleNamespace(fields=lambda job: {}),
    "_live_audio_previews": types.SimpleNamespace(fields=lambda job: {}),
    # an output of the engine has no generated companion files
    "_trusted_image_companion_names": lambda directory, name: (),
    "_enhancement_settings_snapshot": lambda: {},
}

exec(compile(launch_source(), LAUNCH, "exec"), LAUNCH_GLOBALS)
exec(compile(ENGINE, "harness-engine", "exec"), LAUNCH_GLOBALS)
# the clip preview of the editor, as launch.py includes it
api.include_router(create_web_media_router(LAUNCH_GLOBALS["_editor_save_root"]))
if homes is not None:
    maestro_users.install(LAUNCH_GLOBALS, homes)


def reached():
    return {"reached": True}


async def classic(scope, receive, send):
    await JSONResponse({"reached": True})(scope, receive, send)


# routes of upstream the homes refuse, and a route no review lists, as upstream adds new ones: each stand-in
# answers 200 where a request reaches it
for method, path in (("GET", "/api/v1/worlds"), ("GET", "/api/v1/llm/stream-status"), ("POST", "/api/v1/characters"),
                     ("DELETE", "/api/v1/recipes/{rid}"), ("GET", "/api/v1/comfyui/status"),
                     ("GET", "/api/v1/music-training/projects"), ("POST", "/api/v1/music-styles/import"),
                     ("PUT", "/api/v1/system-config"), ("POST", "/api/v1/notifications/push/subscribe"),
                     ("POST", "/api/v1/loras/check-updates"), ("DELETE", "/api/v1/models/{model_type}"),
                     ("GET", "/api/v1/e2e/unreviewed")):
    api.add_api_route(path, reached, methods=[method])
# the classic Gradio interface, which upstream mounts here
api.mount("/classic", classic)
api.mount("/", StaticFiles(directory="/opt/maestro/src/ui/dist", html=True))

if __name__ == "__main__":
    print(f"[homes-harness] per-user homes {'on' if homes is not None else 'off'}, app in {app_dir}", flush=True)
    if homes is None:
        app = api
    else:
        import maestro_routes

        # the test routes of ENGINE beside the reviewed routes of Maestro
        app = maestro_users.UserScope(api, homes, routes={
            **maestro_routes.ROUTES, "POST /api/v1/e2e/background": maestro_routes.PER_USER,
            "POST /api/v1/e2e/drafts": maestro_routes.PER_USER, "POST /api/v1/e2e/editor-export": maestro_routes.PER_USER,
            "POST /api/v1/e2e/compile-caches": maestro_routes.PER_USER})
    asyncio.run(uvicorn.Server(uvicorn.Config(
        maestro_serve.HealthProbe(maestro_serve.ForwardedPrefix(app)), host=maestro_serve.HOST, port=maestro_serve.PORT,
    )).serve())
