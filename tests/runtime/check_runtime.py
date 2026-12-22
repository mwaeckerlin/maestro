"""Runtime contract: the headless image carries everything Maestro runs with.

Runs inside the image with its own interpreter and without a GPU. It measures
what can be measured without CUDA hardware: the Python and PyTorch builds of
upstream's CUDA 13 runtime, every dependency the build installed from upstream's requirements.txt
installed and importable, the programs Maestro and Triton call, the built
interface with the base path script, and the launcher's configuration from the
environment.

Usage: python check_runtime.py (exit code 0 when every check passes)
"""
import asyncio
import contextlib
import contextvars
import errno
import importlib
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

SOURCE = Path("/opt/maestro/src")
APP = SOURCE / "app"
RESULTS = {"passed": 0, "failed": []}


def check(name):
    def decorator(function):
        try:
            function()
            RESULTS["passed"] += 1
            print(f"  PASS  {name}", flush=True)
        except Exception as error:  # every failure is reported, none stops the run
            RESULTS["failed"].append(name)
            print(f"  FAIL  {name}: {error}", flush=True)
            traceback.print_exc(limit=2)
        return function
    return decorator


def run(*command, **options):
    result = subprocess.run(command, capture_output=True, text=True, **options)
    if result.returncode != 0:
        raise AssertionError(f"{' '.join(command)} exited {result.returncode}: {result.stderr[-500:]}")
    return result.stdout


def python_files_naming(text):
    """The Python files below the app directory whose source contains text; the image has no grep."""
    return [str(path) for path in sorted(APP.rglob("*.py"))
            if path.is_file() and text in path.read_text(encoding="utf-8", errors="replace")]


def upstream_torch_versions():
    source = (SOURCE / "torch.js").read_text(encoding="utf-8")
    branch = re.search(r"solCapable && linux\)\s*\{(.*?)optionalMessage", source, re.S).group(1)
    return dict(re.findall(r"\b(torch|torchvision|torchaudio)==([0-9.]+)", branch))


def requirement_names():
    """Distribution names the build installed on this platform.

    requirements-installed.txt is upstream's requirements.txt on x86_64 and
    its aarch64 variant with the x86_64-only pins replaced on aarch64.
    """
    from packaging.requirements import Requirement

    names = []
    for line in (SOURCE / "requirements-installed.txt").read_text(encoding="utf-8").splitlines():
        line = line.split(" #")[0].strip()
        if not line or line.startswith(("#", "-", "--")):
            continue
        requirement = Requirement(line)
        if requirement.marker is None or requirement.marker.evaluate():
            names.append(requirement.name)
    return names


print("==> Runtime contract: Maestro image")


@check("python_version_is_upstream_runtime")
def _():
    path = SOURCE / "scripts" / "pinokio" / "launcher_profile.js"
    profile = (path if path.is_file() else SOURCE / "launcher_profile.js").read_text(encoding="utf-8")
    expected = re.search(r'env:\s*"env-sol",\s*python:\s*"([0-9.]+)"', profile).group(1)
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    assert actual == expected, f"Python {actual}, upstream runtime {expected}"


@check("torch_builds_are_upstream_cuda13")
def _():
    import torch
    import torchaudio
    import torchvision

    expected = upstream_torch_versions()
    for module in (torch, torchvision, torchaudio):
        version = module.__version__.split("+")[0]
        assert version == expected[module.__name__], f"{module.__name__} {version}, upstream {expected[module.__name__]}"
    assert torch.version.cuda and torch.version.cuda.startswith("13."), f"torch CUDA {torch.version.cuda}"


@check("every_requirement_installed")
def _():
    missing = []
    for name in requirement_names():
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    assert not missing, f"not installed: {', '.join(missing)}"


# Modules Maestro never imports at start, each with the place that shows how
# it uses them, measured on 2026-09-26.
IMPORT_EXCEPTIONS = {
    # opens the audio server at import; Maestro calls it only to play a
    # notification sound on the host and catches every error
    # (shared/utils/notification_sound.py, play_audio_with_sounddevice)
    "sounddevice": "needs an audio server; tested by sounddevice_failure_is_caught_like_maestro",
}


@check("every_requirement_importable")
def _():
    # Maestro puts back the torchaudio functions TorchAudio 2.9 removed before
    # pyannote and speechbrain use them (services/audio_analysis.py)
    sys.path.insert(0, str(APP))
    from shared.torchaudio_compat import ensure_pyannote_audio_compat

    ensure_pyannote_audio_compat()
    distributions = importlib.metadata.packages_distributions()
    wanted = {name.lower().replace("_", "-") for name in requirement_names()}
    modules = sorted(
        module for module, owners in distributions.items()
        if module.isidentifier() and not module.startswith("_")
        and module not in IMPORT_EXCEPTIONS
        and any(owner.lower().replace("_", "-") in wanted for owner in owners)
    )
    failed, declared_only = [], []
    for module in modules:
        if importlib.util.find_spec(module) is None:
            # a name in a package's top_level.txt that the package does not ship
            declared_only.append(module)
            continue
        try:
            importlib.import_module(module)
        except Exception as error:
            failed.append(f"{module} ({type(error).__name__}: {error})")
    if declared_only:
        print(f"        declared by a package but not shipped: {', '.join(declared_only)}", flush=True)
    assert not failed, "cannot import: " + "; ".join(failed)


@check("home_lies_outside_the_mount_of_the_homes")
def _():
    # the per-user homes are mounted on /home, which hides what the image keeps there
    home = Path.home()
    assert str(home) == "/opt/maestro/home" and not str(home.resolve()).startswith("/home/"), home
    assert home.stat().st_uid == os.getuid() and os.access(home, os.W_OK), (home.stat(), os.getuid())
    with tempfile.TemporaryDirectory(dir=home) as directory:
        (Path(directory) / "cache").write_text("a cache of Maestro")


@check("yue2_score_packages_are_installed")
def _():
    # YuE2 installs these into the venv, which Maestro cannot write, on its first job with an audio prompt
    for module in ("mir_eval", "pretty_midi", "mido", "importlib_resources"):
        importlib.import_module(module)
    path = APP / "models" / "TTS" / "yue2" / "score_dependencies.py"
    spec = importlib.util.spec_from_file_location("yue2_score_dependencies", path)
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    # finds every package of requirements-score.txt, so it neither installs nor reaches the cancel
    score.ensure_score_dependencies(cancelled=lambda: True)


@check("onnxruntime_is_the_gpu_build")
def _():
    import onnxruntime

    installed = {d.metadata["Name"].lower() for d in importlib.metadata.distributions()}
    assert "onnxruntime-gpu" in installed, "onnxruntime-gpu is not installed"
    assert "onnxruntime" not in installed, "the CPU build onnxruntime shares its directory with onnxruntime-gpu"
    assert "CUDAExecutionProvider" in onnxruntime.get_available_providers(), onnxruntime.get_available_providers()
    import rembg  # noqa: F401  shared/utils/utils.py imports it when Maestro starts


@check("sounddevice_failure_is_caught_like_maestro")
def _():
    sys.path.insert(0, str(APP))
    import numpy
    from shared.utils.notification_sound import play_audio_with_sounddevice

    # no audio server in the container: Maestro's call reports False and goes on
    assert play_audio_with_sounddevice(numpy.zeros(10, dtype=numpy.float32)) is False


@check("triton_and_xformers_importable")
def _():
    importlib.import_module("triton")
    if platform.machine() == "aarch64":
        # no aarch64 wheel of the xformers release torch.js pins; Maestro's
        # attention module then runs without it
        assert importlib.util.find_spec("xformers") is None, "xformers is installed on aarch64"
        sys.path.insert(0, str(APP))
        attention = importlib.import_module("shared.attention")
        assert attention.memory_efficient_attention is None
    else:
        importlib.import_module("xformers")


# ELF e_machine values of the architectures the image is built for
ELF_MACHINES = {62: "x86_64", 183: "aarch64"}


@check("no_shared_library_of_another_architecture")
def _():
    # a wheel installed for the wrong machine leaves Python files that import
    # and a compiled module that does not, as flash_attn did on aarch64
    foreign = []
    for root in (Path("/opt/maestro/venv"), SOURCE):
        for directory, _, files in os.walk(root):
            for name in files:
                if not (name.endswith(".so") or ".so." in name):
                    continue
                path = Path(directory, name)
                if path.is_symlink():
                    continue
                with path.open("rb") as handle:
                    header = handle.read(20)
                if header[:4] != b"\x7fELF":
                    continue
                machine = ELF_MACHINES.get(int.from_bytes(header[18:20], "little"), "other")
                if machine != platform.machine():
                    foreign.append(f"{path} ({machine})")
    assert not foreign, f"{len(foreign)} for another architecture: " + "; ".join(foreign[:10])


@check("installed_requirements_follow_upstream")
def _():
    import platform

    upstream = (APP / "requirements.txt").read_text(encoding="utf-8")
    installed = (SOURCE / "requirements-installed.txt").read_text(encoding="utf-8")
    if platform.machine() == "x86_64":
        assert installed == upstream, "x86_64 installs upstream's requirements.txt unchanged"
    else:
        for pin in ("decord==", "taichi==", "onnxruntime-gpu=="):
            assert pin not in installed, f"the x86_64-only pin {pin} reached the aarch64 requirements"
        assert "decord2" in installed.splitlines()


@check("taichi_importable")
def _():
    # the SCAIL pose renderer imports taichi (models/wan/scail); on aarch64 it
    # is gstaichi under the same name
    taichi = importlib.import_module("taichi")
    assert hasattr(taichi, "init") and hasattr(taichi, "kernel"), taichi


@check("ffmpeg_and_ffprobe_run")
def _():
    assert "ffmpeg version" in run("ffmpeg", "-hide_banner", "-version")
    assert "ffprobe version" in run("ffprobe", "-hide_banner", "-version")


@check("ffmpeg_encodes_video")
def _():
    with tempfile.TemporaryDirectory() as directory:
        target = os.path.join(directory, "probe.mp4")
        run("ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "testsrc=size=64x64:rate=5", "-t", "1", "-pix_fmt", "yuv420p", target)
        assert os.path.getsize(target) > 0


@check("git_runs")
def _():
    assert "git version" in run("git", "--version")
    import git  # GitPython, used by the plugin manager

    assert git.Git().version_info


@check("gcc_builds_a_python_extension_like_triton")
def _():
    import sysconfig

    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "probe.c")
        library = os.path.join(directory, "probe.so")
        Path(source).write_text("#include <Python.h>\nint probe(void) { return Py_IsInitialized(); }\n")
        run("gcc", source, "-O3", "-shared", "-fPIC", "-o", library,
            f"-I{sysconfig.get_paths()['include']}")
        assert os.path.getsize(library) > 0


@check("ldconfig_lists_libraries")
def _():
    assert "libc.so.6" in run("/sbin/ldconfig", "-p")


@check("ctypes_finds_system_libraries")
def _():
    import ctypes.util

    for name in ("c", "portaudio"):
        assert ctypes.util.find_library(name), f"find_library({name!r}) found nothing"


@check("interface_built_with_base_path_script")
def _():
    dist = SOURCE / "ui" / "dist"
    index = (dist / "index.html").read_text(encoding="utf-8")
    assert index.index('src="./maestro-base-path.js"') < index.index('type="module"'), "base path script must load before the bundle"
    assert (dist / "maestro-base-path.js").is_file()
    assert not re.search(r'(src|href)="/assets/', index), "bundle assets are root-absolute"


@check("voice_conversion_component_present")
def _():
    assert (APP / "postprocessing" / "seedvc" / "__init__.py").is_file()


@check("llm_calls_run_in_worker_threads")
def _():
    # No async function of launch.py, route handler or helper, makes a
    # synchronous call that loads or calls the language model, itself or
    # through functions of launch.py and app/services: each such call runs in a
    # thread of the pool of maestro_off_loop, so the server answers other
    # requests and other model calls meanwhile. Calls inside nested functions and lambdas, and
    # calls handed to a thread, do not count; upstream runs the handlers of
    # _interactive_enhancement_slot in a worker thread as a whole.
    import ast

    threaded = {"to_thread", "run_in_threadpool", "run_in_executor", "submit", "Thread", "create_task", "_maestro_in_thread"}
    trees = {"launch": ast.parse((APP / "launch.py").read_text(encoding="utf-8"))}
    for path in sorted((APP / "services").rglob("*.py")):
        parts = path.relative_to(APP).with_suffix("").parts
        trees[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = ast.parse(path.read_text(encoding="utf-8"))

    def names(module, tree):
        # function name -> (module, function), for the module's own and imported functions and module aliases
        own = {node.name: (module, node.name) for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    if f"{node.module}.{alias.name}" in trees:
                        aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
                    elif node.module in trees:
                        own.setdefault(alias.asname or alias.name, (node.module, alias.name))
            elif isinstance(node, ast.Import):
                aliases.update({alias.asname or alias.name.split(".")[-1]: alias.name for alias in node.names if alias.name in trees})
        return own, aliases

    scopes = {module: names(module, tree) for module, tree in trees.items()}

    def target(module, call):
        own, aliases = scopes[module]
        function = call.func
        if isinstance(function, ast.Name):
            return own.get(function.id)
        if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name) and function.value.id in aliases:
            return aliases[function.value.id], function.attr
        return None

    def own_calls(module, function, everywhere=False):
        # everywhere: also the calls inside nested functions, lambdas and threads
        found, pending = [], list(function.body)
        while pending:
            node = pending.pop()
            if not everywhere and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Call):
                found.append(target(module, node))
                function_name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                if function_name in threaded and not everywhere:
                    continue
            pending.extend(ast.iter_child_nodes(node))
        return found

    functions = {(module, node.name): node for module, tree in trees.items() for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    calls = {key: set(own_calls(key[0], node)) for key, node in functions.items()}
    # an unload waits for the running generations (app/maestro_model_gate.py)
    reaching = {("services.llm_service", name) for name in ("generate", "generate_streaming", "load_model", "unload_model")}
    while more := {key for key, called in calls.items() if key not in reaching and called & reaching}:
        reaching |= more
    asynchronous = {key for key, node in functions.items() if isinstance(node, ast.AsyncFunctionDef)}

    def decorators(node):
        return {getattr(d.func if isinstance(d, ast.Call) else d, "id", None) for d in node.decorator_list}

    on_loop = sorted({
        name for (module, name), node in functions.items()
        if module == "launch" and (module, name) in asynchronous and "_interactive_enhancement_slot" not in decorators(node)
        and any(call in reaching and call not in asynchronous for call in own_calls("launch", node))
    })
    assert not on_loop, f"async functions call the language model on the event loop: {', '.join(on_loop)}"
    # both song writers, the prompt enhancement, the text generation and the
    # job submission reach the model, each through _maestro_in_thread
    for name in ("llm_write_song", "director_generate_music", "_llm_enhance_prompt_payload", "llm_generate",
                 "_prepare_generation_submission"):
        function = functions[("launch", name)]
        assert set(own_calls("launch", function, everywhere=True)) & reaching, f"{name} no longer calls the language model"
        threads = [node for node in ast.walk(function)
                   if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_maestro_in_thread"]
        assert threads, f"{name} calls the language model without _maestro_in_thread"
    # the check of the choice may read the provider's list of models, so it runs
    # in a worker thread as well, and both song writers write in the pool of
    # _maestro_in_thread, the Director's music track too, where upstream hands
    # the model to asyncio.to_thread
    for name in ("llm_write_song", "director_generate_music"):
        function = functions[("launch", name)]
        for attribute, what in (("validate", "checks the choice"), ("writer", "writes the song")):
            in_lambda = {id(node) for call in ast.walk(function)
                         if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "_maestro_in_thread"
                         for argument in call.args if isinstance(argument, ast.Lambda)
                         for node in ast.walk(argument.body) if isinstance(node, ast.Attribute) and node.attr == attribute}
            every = [node for node in ast.walk(function) if isinstance(node, ast.Attribute) and node.attr == attribute]
            assert every, f"{name} no longer {what} with maestro_song_writer.{attribute}"
            outside = [node.lineno for node in every if id(node) not in in_lambda]
            assert not outside, f"{name} {what} outside a lambda of _maestro_in_thread, line {outside}"
        # the model is loaded in the song's own call of the pool, through
        # writer's load, so nothing changes it between the load and the request
        writers = [node for node in ast.walk(function) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Attribute) and node.func.attr == "writer"]
        loads = {id(call) for node in writers for keyword in node.keywords
                 if keyword.arg == "load" and isinstance(keyword.value, ast.Lambda)
                 for call in ast.walk(keyword.value.body) if isinstance(call, ast.Call)
                 and getattr(call.func, "id", None) == "_ensure_llm_loaded"}
        assert loads, f"{name} hands writer no load of the model"
        apart = [node.lineno for node in ast.walk(function) if isinstance(node, ast.Call)
                 and getattr(node.func, "id", None) == "_ensure_llm_loaded" and id(node) not in loads]
        assert not apart, f"{name} loads the model apart from its song, line {apart}"


sys.path.insert(0, str(APP))


@check("song_writer_thinking_arguments")
def _():
    # What llm_service.generate and the provider receive for each thinking
    # level: an OpenAI-compatible provider reasoning_effort, Local its registry
    # entry's thinking switch, aliases and highest level, with Max tokens 6000
    # and a song of 1024 tokens.
    from types import SimpleNamespace

    import maestro_song_writer as writer

    def arguments(provider, reasoning, entry=None):
        service = SimpleNamespace(_active_registry_entry=lambda: entry or {}, _QWEN_REASONING_EFFORTS=frozenset({"low", "medium", "xhigh"}))
        return writer._reasoning_arguments(writer.Choice(provider, "chat", reasoning, 6000, 1024, False), service)

    whole = {"max_new_tokens": 6000, "thinking_budget": 0, "enable_thinking": False}
    split = {"max_new_tokens": 1024, "thinking_budget": 4976}
    for provider in ("remote", "openai"):
        assert arguments(provider, "default") == (split, {})
        assert arguments(provider, "off") == (whole, {"reasoning_effort": "none"})
        for level in ("low", "medium", "high"):
            assert arguments(provider, level) == (split, {"reasoning_effort": level})
    assert arguments("anthropic", "default") == (split, {})
    # Local: a model that never thinks keeps Max tokens for the song at every
    # level (regression: llm_service dropped the thinking budget and asked for
    # the song's 1024 tokens alone); a model that does not think by default,
    # and thinking off
    for level in ("default", "off", "low", "medium", "high"):
        assert arguments("local", level, {"disable_thinking": True}) == (whole, {}), level
    assert arguments("local", "default", {"enable_thinking_by_default": False}) == (whole, {})
    assert arguments("local", "default") == (split, {})
    assert arguments("local", "off") == (whole, {})
    # Local: high falls back to the model's xhigh, an alias names the model's own level
    assert arguments("local", "high") == ({**split, "enable_thinking": True, "reasoning_effort": "xhigh"}, {})
    assert arguments("local", "low") == ({**split, "enable_thinking": True, "reasoning_effort": "low"}, {})
    assert arguments("local", "low", {"reasoning_effort_aliases": {"low": "minimal"}, "reasoning_efforts": {"minimal", "high"}}) == (
        {**split, "enable_thinking": True, "reasoning_effort": "minimal"}, {})
    assert arguments("local", "high", {"reasoning_efforts": {"low", "high"}}) == (
        {**split, "enable_thinking": True, "reasoning_effort": "high"}, {})
    # a level the model does not have: thinking on at the model's own level
    assert arguments("local", "medium", {"reasoning_efforts": {"low", "high"}}) == (
        {**split, "enable_thinking": True, "reasoning_effort": None}, {})


@check("prompt_enhancement_arguments")
def _():
    # What each request of the prompt enhancement passes to llm_service.generate
    # and the provider, with Max tokens 8192 and upstream's answer length 512:
    # upstream's enable_thinking False becomes None at the model's own thinking
    # of a remote model, its True stays, a JSON schema and a local model whose
    # thinking upstream turns off get the whole limit, and without a Max tokens
    # of the user a request upstream gives more keeps upstream's total.
    from types import SimpleNamespace

    import maestro_enhancer as enhancer
    import maestro_song_writer as writer

    def arguments(provider, reasoning, limited=True, max_tokens=8192, **kwargs):
        service = SimpleNamespace(_active_registry_entry=lambda: {}, _QWEN_REASONING_EFFORTS=frozenset({"low", "medium", "xhigh"}))
        choice = writer.Choice(provider, "chat", reasoning, max_tokens, 1, False)
        values, fields, _ = enhancer._arguments(choice, limited, kwargs, 256, service)
        return values, fields

    prompt = {"prompt": "a fox in the snow", "max_new_tokens": 512}
    split = {**prompt, "thinking_budget": 7680}
    for provider in ("remote", "openai", "anthropic"):
        # regression: thinking_budget 0 and 512 tokens, which the thinking used up
        assert arguments(provider, "default", **prompt, enable_thinking=False, thinking_budget=0) == (
            {**split, "enable_thinking": None}, {}), provider
        # the speech writer asks with thinking on: True stays
        assert arguments(provider, "default", **prompt, enable_thinking=True, thinking_budget=16384) == (
            {**split, "enable_thinking": True}, {}), provider
        assert arguments(provider, "default", **prompt) == (split, {}), provider
    whole = {**prompt, "max_new_tokens": 8192, "thinking_budget": 0, "enable_thinking": False}
    assert arguments("remote", "off", **prompt, enable_thinking=False) == (whole, {"reasoning_effort": "none"})
    assert arguments("remote", "high", **prompt, enable_thinking=False) == (
        {**split, "enable_thinking": None}, {"reasoning_effort": "high"})
    # llm_service turns thinking off for a JSON schema: the whole limit for the answer
    schema = {"type": "object"}
    assert arguments("remote", "default", **prompt, json_schema=schema, enable_thinking=False) == (
        {**whole, "json_schema": schema}, {})
    # a local model keeps upstream's False with the whole limit, and thinks by default otherwise
    assert arguments("local", "default", **prompt, enable_thinking=False) == (whole, {})
    assert arguments("local", "default", **prompt) == (split, {})
    # Max tokens below upstream's answer length: the whole limit for the answer
    assert arguments("remote", "default", max_tokens=100, **prompt) == (
        {**prompt, "max_new_tokens": 100, "thinking_budget": 0}, {})
    # without a Max tokens of the user: the speech writer's 2048 plus 16384 of thinking stay,
    # a budget upstream turns off does not count, and a smaller total gets the default
    speech = {"prompt": "a radio play", "max_new_tokens": 2048}
    assert arguments("remote", "default", limited=False, **speech, enable_thinking=True, thinking_budget=16384) == (
        {**speech, "thinking_budget": 16384, "enable_thinking": True}, {})
    assert arguments("remote", "default", limited=False, **prompt, enable_thinking=False, thinking_budget=4096) == (
        {**split, "enable_thinking": None}, {})
    # with a Max tokens of the user, the speech writer gets that limit
    assert arguments("remote", "default", **speech, enable_thinking=True, thinking_budget=16384) == (
        {**speech, "thinking_budget": 6144, "enable_thinking": True}, {})


@check("anthropic_song_stopped_at_the_limit_is_truncated")
def _():
    # Anthropic answers a song cut at max_tokens with stop_reason max_tokens and
    # HTTP 200; llm_service returns the cut text without figures. The real
    # llm_service with the provider Anthropic sends its request to a stand-in
    # of requests.post that answers as Anthropic does.
    import requests

    import maestro_song_writer as writer
    from services import llm_service

    sent = []

    class Answer:
        status_code, encoding = 200, "utf-8"

        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def answers(stop_reason):
        def post(url, json=None, **options):
            sent.append((url, json))
            return Answer({"content": [{"type": "text", "text": "[STYLE]\nDeath metal\n[LYRICS]\n[Verse]\nThe old"}],
                           "stop_reason": stop_reason, "usage": {"input_tokens": 90, "output_tokens": 2000}})
        return post

    def parse(raw, instrumental):
        style, _, lyrics = raw.partition("[LYRICS]")
        return style.replace("[STYLE]", "").strip(), lyrics.strip()

    post = requests.post
    llm_service.load_model("claude-sonnet-4-6", provider="anthropic", api_key="synthetic-key")
    try:
        requests.post = answers("max_tokens")
        choice = writer.Choice("anthropic", "claude-sonnet-4-6", "default", 2000, 1024, False)
        try:
            writer.writer(choice, parse)(prompt="a fast death metal song", max_new_tokens=1024)
        except writer.SongWriterError as error:
            failure = error
        else:
            raise AssertionError("a song Anthropic stopped at max_tokens passed as complete")
        assert failure.code == "song_writer.truncated", failure.detail
        assert failure.params == {"max_tokens": 2000, "reasoning_tokens": None, "answer_tokens": 2000,
                                  "finish_reason": "max_tokens", "model": "claude-sonnet-4-6", "reasoning": "default"}, failure.params
        assert sent[-1][0] == "https://api.anthropic.com/v1/messages" and sent[-1][1]["max_tokens"] == 2000, sent[-1]
        # a complete answer passes
        requests.post = answers("end_turn")
        assert "[LYRICS]" in writer.writer(choice, parse)(prompt="a fast death metal song", max_new_tokens=1024)
    finally:
        requests.post = post
        llm_service.unload_model()
        # the provider and key of this check do not reach a later check
        llm_service._provider, llm_service._remote_url, llm_service._api_key = "local", "", ""


@check("llm_timeout_reaches_every_request_of_llm_service")
def _():
    # Every request of the image's llm_service to a chat completion address or
    # to Anthropic waits as long as services.llm_timeout_seconds says: its
    # source wraps each timeout, the four requests of generate and
    # generate_streaming, remote and Anthropic, send the configured read
    # timeout, the local llama-server starts with the same --timeout, and a
    # provider that never answers, or stops in the middle of its answer, ends
    # a song after the configured second in 504 song_writer.timeout with that
    # second.
    import ast
    import socket
    import threading

    import requests

    source = (APP / "services" / "llm_service.py").read_text(encoding="utf-8")
    assert source.count('cmd += ["--timeout", _maestro_llm_timeout.server_timeout()]') == 1, \
        "llama-server starts without the --timeout of the setting"
    tree = ast.parse(source)
    places = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "requests" and node.args):
            continue
        address = node.args[0]
        if isinstance(address, ast.Constant) and isinstance(address.value, str):
            text = address.value
        elif isinstance(address, ast.JoinedStr):
            text = "".join(part.value for part in address.values if isinstance(part, ast.Constant))
        else:
            continue
        if text.endswith("/v1/chat/completions") or text.startswith("https://api.anthropic.com/v1/messages"):
            timeouts = [keyword.value for keyword in node.keywords if keyword.arg == "timeout"]
            wrapped = len(timeouts) == 1 and isinstance(timeouts[0], ast.Call) and ast.unparse(
                timeouts[0].func) == "_maestro_llm_timeout.timeout"
            places.append((node.lineno, wrapped))
    assert len(places) >= 4, f"llm_service sends {len(places)} requests to the language model, expected at least four"
    assert all(wrapped for _, wrapped in places), f"requests without the setting at lines {places}"

    import maestro_llm_timeout
    import maestro_song_writer as writer
    from services import llm_service

    sent = []

    class Answer:
        status_code, encoding, text = 200, "utf-8", ""

        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def post(url, json=None, timeout=None, stream=False, **options):
        sent.append((url, bool(stream), timeout))
        if stream:
            raise requests.exceptions.ConnectionError("the stand-in provider does not stream")
        if url.startswith("https://api.anthropic.com/"):
            return Answer({"content": [{"type": "text", "text": "text"}], "stop_reason": "end_turn",
                           "usage": {"input_tokens": 1, "output_tokens": 1}})
        return Answer({"choices": [{"message": {"content": "text"}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    def parse(raw, instrumental):
        return "", ""

    original_post = requests.post
    silent, stalling, done = socket.socket(), socket.socket(), threading.Event()
    try:
        maestro_llm_timeout.configure({"llm_timeout_seconds": 2400})
        requests.post = post
        for provider, options in (("remote", {"remote_url": "http://provider.invalid"}), ("anthropic", {})):
            llm_service.load_model("chat", provider=provider, api_key="k", **options)
            for call in (llm_service.generate, llm_service.generate_streaming):
                try:
                    call("a song", max_new_tokens=8)
                except Exception:  # the stand-in does not stream; the request was sent
                    pass
            llm_service.unload_model()
        requests.post = original_post
        assert sorted({(url.split("/v1/")[-1], stream, timeout) for url, stream, timeout in sent}) == [
            ("chat/completions", False, (10, 2400)), ("chat/completions", True, (10, 2400)),
            ("messages", False, (600, 2400)), ("messages", True, (600, 2400)),
        ], sent

        # a provider that accepts the connection and never answers
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        maestro_llm_timeout.configure({"llm_timeout_seconds": 1})
        llm_service.load_model("chat", provider="remote", remote_url=f"http://127.0.0.1:{silent.getsockname()[1]}",
                               api_key="k")
        started = time.monotonic()
        try:
            writer.writer(writer.Choice("remote", "chat", "off", 64, 64, False), parse)(
                prompt="a song", max_new_tokens=64)
        except writer.SongWriterError as error:
            failure = error
        else:
            raise AssertionError("a provider that never answered gave a song")
        assert time.monotonic() - started < 30, "the request waited longer than the configured second"
        assert failure.status_code == 504 and failure.code == "song_writer.timeout", failure.detail
        assert failure.params == {"timeout_seconds": 1, "model": "chat", "reasoning": "off", "max_tokens": 64}, \
            failure.params
        assert "within 1 s" in failure.message, failure.message

        # a provider that sends the start of its answer and then nothing more:
        # urllib3 names no read timeout there, and the message names the setting
        stalling.bind(("127.0.0.1", 0))
        stalling.listen()

        def stall():
            connection, _ = stalling.accept()
            with connection:
                connection.recv(65536)
                connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n"
                                   b'{"choices": [')
                done.wait(60)

        server = threading.Thread(target=stall, daemon=True)
        server.start()
        llm_service.load_model("chat", provider="remote", remote_url=f"http://127.0.0.1:{stalling.getsockname()[1]}",
                               api_key="k")
        started = time.monotonic()
        try:
            writer.writer(writer.Choice("remote", "chat", "off", 64, 64, False), parse)(
                prompt="a song", max_new_tokens=64)
        except writer.SongWriterError as error:
            failure = error
        else:
            raise AssertionError("a provider that stopped in its answer gave a song")
        assert time.monotonic() - started < 30, "the stalled answer waited longer than the configured second"
        assert failure.status_code == 504 and failure.code == "song_writer.timeout", failure.detail
        assert failure.params["timeout_seconds"] == 1, failure.params
        assert "within 1 s" in failure.message, failure.message
    finally:
        requests.post = original_post
        done.set()
        silent.close()
        stalling.close()
        llm_service.unload_model()
        maestro_llm_timeout.configure({})
        llm_service._provider, llm_service._remote_url, llm_service._api_key = "local", "", ""


@check("gpu_values_survive_an_nvml_that_refuses_the_memory")
def _():
    # The SYSTEM panel and the performance plan of a job read get_live_stats
    # of the image's services/live_stats.py, the classic interface reads
    # shared/utils/stats.py. NVML of the NVIDIA GB10, whose GPU uses the
    # memory of the system, refuses nvmlDeviceGetMemoryInfo with
    # NVMLError_NotSupported while utilisation, temperature and power answer.
    # No GB10 and no NVIDIA driver run on the runners or on the workstation,
    # so a stand-in of pynvml answers for GPU 0 as NVML does there, and CUDA
    # is set to run or not; both statistics run as the image ships them.
    import importlib
    import types

    import torch

    class NVMLError(Exception):
        pass

    class NVMLError_NotSupported(NVMLError):
        pass

    def not_supported(*arguments):
        raise NVMLError_NotSupported("Not Supported")

    def nvml(**answers):
        """A stand-in of pynvml for GPU 0; a query without an answer raises NVMLError_NotSupported."""
        module = types.ModuleType("pynvml")
        module.NVMLError, module.NVMLError_NotSupported, module.NVML_TEMPERATURE_GPU = NVMLError, NVMLError_NotSupported, 0
        module.nvmlInit = answers.pop("nvmlInit", lambda: None)
        module.nvmlDeviceGetHandleByIndex = lambda index: "gpu-0"
        for name in ("nvmlDeviceGetUtilizationRates", "nvmlDeviceGetMemoryInfo", "nvmlDeviceGetTemperature",
                     "nvmlDeviceGetPowerUsage"):
            setattr(module, name, answers.get(name, not_supported))
        return module

    gb10 = {"nvmlDeviceGetUtilizationRates": lambda handle: types.SimpleNamespace(gpu=96, memory=0),
            "nvmlDeviceGetTemperature": lambda handle, sensor: 61,
            "nvmlDeviceGetPowerUsage": lambda handle: 79000}
    modules = ("pynvml", "services.live_stats", "shared.utils.stats", "maestro_gpu_stats")
    saved = {name: sys.modules.get(name) for name in modules}
    cuda = torch.cuda.is_initialized, torch.cuda.mem_get_info

    def imported(name, stand_in):
        sys.modules["pynvml"] = stand_in
        for module in modules[1:]:
            sys.modules.pop(module, None)
        return importlib.import_module(name)

    try:
        # CUDA does not run: the memory of the system, as the RAM gauge shows it
        torch.cuda.is_initialized = lambda: False
        stats = imported("services.live_stats", nvml(**gb10)).get_live_stats()
        gpu, ram = stats["gpu"], stats["ram"]
        assert gpu["available"] is True, f"a GPU whose memory NVML refuses is reported as no GPU: {gpu}"
        assert (gpu["percent"], gpu["compute_percent"], gpu["temperature_c"], gpu["power_w"]) == (96.0, 96.0, 61, 79.0), gpu
        assert gpu["shared_memory"] == {"used_gb": ram["used_gb"], "total_gb": ram["total_gb"], "percent": ram["percent"],
                                        "source": "system"}, gpu
        # the performance plan reads vram_used_gb as the memory other processes hold; it stays upstream's 0
        assert (gpu["vram_used_gb"], gpu["vram_total_gb"], gpu["vram_percent"]) == (0.0, 0.0, 0.0), gpu

        # CUDA runs, as in Maestro on the GB10: its free and total memory
        torch.cuda.is_initialized, torch.cuda.mem_get_info = lambda: True, lambda device=None: (80 * 1024 ** 3,
                                                                                                120 * 1024 ** 3)
        gpu = imported("services.live_stats", nvml(**gb10)).get_live_stats()["gpu"]
        assert gpu["shared_memory"] == {"used_gb": 40.0, "total_gb": 120.0, "percent": 33.3, "source": "cuda"}, gpu
        torch.cuda.is_initialized = lambda: False

        # a GPU with memory of its own, whose NVML answers every query
        own = types.SimpleNamespace(used=6 * 1024 ** 3, total=24 * 1024 ** 3, free=18 * 1024 ** 3)
        gpu = imported("services.live_stats", nvml(**gb10, nvmlDeviceGetMemoryInfo=lambda handle: own)).get_live_stats()["gpu"]
        assert (gpu["available"], gpu["vram_used_gb"], gpu["vram_total_gb"], gpu["vram_percent"]) == (True, 6.0, 24.0, 25.0), gpu
        assert "shared_memory" not in gpu, gpu

        # an NVML that refuses every query but the handle loses only those values
        gpu = imported("services.live_stats", nvml()).get_live_stats()["gpu"]
        assert (gpu["available"], gpu["percent"], gpu["temperature_c"], gpu["power_w"]) == (True, 0.0, None, None), gpu

        # no NVML: no GPU, as upstream reports it
        gpu = imported("services.live_stats", nvml(nvmlInit=not_supported)).get_live_stats()["gpu"]
        assert gpu["available"] is False and "temperature_c" not in gpu, gpu

        # the statistics of the classic interface show the utilisation and the memory of the system
        classic = imported("shared.utils.stats", nvml(**gb10))
        html, _ = classic.SystemStatsApp.get_system_stats(object.__new__(classic.SystemStatsApp), first=True)
        assert "GPU: 96.0%" in html, html
        assert "VRAM 0.0%" not in html, html
    finally:
        torch.cuda.is_initialized, torch.cuda.mem_get_info = cuda
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@check("model_gate_keeps_a_change_from_a_running_generation")
def _():
    # A load of another local model stops the running llama-server. The gate
    # of app/maestro_model_gate.py, installed on a stand-in of llm_service with
    # its names, lets that load, a local load where no server runs, and an
    # unload wait for a running generation; lets a load of the running model, a
    # remote load and an unload without a local server, and an idle unload pass
    # at once; and holds a generation and a second load back while a change
    # runs. «Passes» waits for the action's end; «waits» proves for 0.5 s that
    # the action did not end while the generation ran.
    import contextlib
    import threading
    from types import SimpleNamespace

    import maestro_model_gate

    events, started, release = [], threading.Event(), threading.Event()
    load_hold, load_entered, load_release = threading.Event(), threading.Event(), threading.Event()

    def generate(**arguments):
        events.append("generate start")
        started.set()
        assert release.wait(20), "the generation was not released"
        events.append("generate end")
        return "song"

    def load_model(model_id="", device="cpu", force_reload=False, provider="local", remote_url="", api_key="",
                   *, mtp_acceleration=False):
        # llm_service sets the new model before the server answers
        service._model_id = model_id
        events.append(f"load {provider} {model_id}")
        if load_hold.is_set() and not load_entered.is_set():
            load_entered.set()
            assert load_release.wait(20), "the load was not released"
        events.append(f"loaded {provider} {model_id}")

    service = SimpleNamespace(
        generate=generate, generate_streaming=generate, load_model=load_model, unload_model=lambda: events.append("unload"),
        keep_loaded=contextlib.nullcontext, _lock=threading.RLock(), _process=object(), is_loaded=lambda: True,
        DEFAULT_HF_REPO="default", MODEL_REGISTRY={}, _model_id="a", _device="cpu",
        local_model_device=lambda repo, device: device, _runtime_details={}, _mtp_acceleration=False,
        _provider="local", _remote_url="", _api_key="", _openai_compatible_server_url=lambda provider, url: url,
    )
    maestro_model_gate.install(service)

    def during_generation(action, passes, what):
        events.clear()
        started.clear()
        release.clear()
        song = threading.Thread(target=service.generate)
        song.start()
        assert started.wait(10), "the generation did not start"
        done = threading.Event()
        change = threading.Thread(target=lambda: (action(), done.set()))
        change.start()
        if passes:
            assert done.wait(10), f"{what} waited for the generation: {events}"
        else:
            assert not done.wait(0.5), f"{what} ran while a generation ran: {events}"
        release.set()
        song.join(10)
        change.join(10)
        assert not song.is_alive() and not change.is_alive(), events
        return list(events)

    events_seen = during_generation(lambda: service.load_model("b"), False, "a load of another local model")
    assert events_seen == ["generate start", "generate end", "load local b", "loaded local b"], events_seen
    during_generation(lambda: service.load_model("b"), True, "a load of the running model")
    events_seen = during_generation(lambda: service.unload_model(), False, "an unload")
    assert events_seen == ["generate start", "generate end", "unload"], events_seen

    def idle_unload():
        # the idle unload holds llm_service._lock
        with service._lock:
            service.unload_model()
    during_generation(idle_unload, True, "the idle unload")
    service._process, service._provider, service._remote_url = None, "remote", "http://provider"
    during_generation(lambda: service.load_model("chat", provider="remote", remote_url="http://provider"), True,
                      "a remote load of the loaded endpoint without a local server")
    # a song writer's request names its own model, and the endpoint and key are read when it sends
    during_generation(lambda: service.load_model("other", provider="remote", remote_url="http://provider"), True,
                      "a remote load of another model of the loaded endpoint")
    during_generation(lambda: service.load_model("chat", provider="remote", remote_url="http://other"), False,
                      "a remote load of another endpoint")
    during_generation(lambda: service.load_model("chat", provider="anthropic"), False, "a load of another provider")
    # upstream unloads before every job of the GPU; without a local server that unload
    # leaves the model to the running generation and does not wait
    during_generation(lambda: service.unload_model(), True, "an unload without a local server")
    during_generation(lambda: service.load_model("a"), False, "a local load that starts the server")

    # while a change runs, a generation and a second load of the same model wait
    service._process, service._model_id = object(), "a"
    events.clear()
    load_hold.set()
    change = threading.Thread(target=lambda: service.load_model("c"))
    change.start()
    assert load_entered.wait(10), f"the load did not start: {events}"
    started.clear()
    release.set()
    song = threading.Thread(target=service.generate)
    song.start()
    second = threading.Thread(target=lambda: service.load_model("c"))
    second.start()
    assert not started.wait(0.5), f"a generation started while the model changed: {events}"
    waiting = list(events)
    load_release.set()
    change.join(10)
    song.join(10)
    second.join(10)
    assert not change.is_alive() and not song.is_alive() and not second.is_alive(), events
    assert waiting == ["load local c"], f"a load of the model being loaded ran beside the change: {waiting}"
    assert events[:2] == ["load local c", "loaded local c"], events
    assert sorted(events[2:]) == sorted(["generate start", "generate end", "load local c", "loaded local c"]), events
    # launch.py imports the gate first; it installs itself on llm_service when
    # that is imported later, in a fresh interpreter as in the image
    found = run(sys.executable, "-c", "import maestro_model_gate\nfrom services import llm_service\n"
                "print('gate=' + type(getattr(llm_service, '_maestro_model_gate', None)).__name__)", cwd=APP)
    assert "gate=Gate" in found.split(), found


@check("model_gate_on_the_real_llm_service")
def _():
    # The gate on the image's own services.llm_service, with its keep_loaded,
    # _lock, idle unload and generate: only the provider (requests.post) and
    # the llama-server (_process) are stood in. A remote unload during a song
    # unloads nothing and does not wait; an unload of the local server waits
    # for the song; a generation that raises leaves the gate; while the idle
    # timer holds _lock no generation is inside the gate; generate's own call
    # of generate_streaming passes a waiting change; and with_model loads again
    # where an unload came between the load and the song.
    import threading
    import time

    import requests

    import maestro_model_gate
    from services import llm_service, studio_enhancement

    gate = maestro_model_gate.install(llm_service)
    posts, release, failing = [], threading.Event(), threading.Event()

    class Answer:
        encoding = "utf-8"

        def __init__(self, status_code, data):
            self.status_code, self.data, self.text = status_code, data, str(data)

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.exceptions.HTTPError(f"{self.status_code} from the provider", response=self)

        def json(self):
            return self.data

    def provider(url, json=None, **options):
        posts.append(json or {})
        if (json or {}).get("stream"):
            raise requests.exceptions.ConnectionError("the stand-in provider does not stream")
        assert release.wait(20), "the provider was not released"
        if failing.is_set():
            return Answer(500, {"error": {"message": "refused"}})
        return Answer(200, {"choices": [{"message": {"content": "[STYLE]\nmetal\n[LYRICS]\nend"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 9, "completion_tokens": 4}})

    class Server:
        """The llama-server process as llm_service handles it."""

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def remote():
        llm_service.load_model(model_id="chat", provider="remote", remote_url="http://provider.invalid", api_key="k")

    def in_background(call):
        result, done = {}, threading.Event()

        def run():
            try:
                result["value"] = call()
            except Exception as error:  # read by the scenario
                result["error"] = error
            done.set()
        threading.Thread(target=run, daemon=True).start()
        return result, done

    def until(condition, what, seconds=10):
        deadline = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < deadline, what
            time.sleep(0.01)

    def generation():
        posts.clear()
        release.clear()
        song, song_done = in_background(lambda: llm_service.generate(prompt="a song", max_new_tokens=8))
        until(lambda: posts or song_done.is_set(), f"the generation did not reach the provider: {song}")
        assert not song_done.is_set(), song
        return song, song_done

    original_post, cancellable = requests.post, studio_enhancement.is_cancellable
    requests.post = provider
    try:
        # a remote unload during a song unloads nothing and answers at once
        remote()
        song, song_done = generation()
        unloaded, unload_done = in_background(llm_service.unload_model)
        assert unload_done.wait(5), "a remote unload waited for the song"
        assert llm_service.is_loaded(), "a remote unload took the model from a running song"
        release.set()
        assert song_done.wait(10) and song.get("value"), song
        llm_service.unload_model()
        assert not llm_service.is_loaded(), "a remote unload without a song unloaded nothing"

        # a remote load of another endpoint waits for the song, which reads the endpoint when it sends
        remote()
        song, song_done = generation()
        other, other_done = in_background(lambda: llm_service.load_model(
            model_id="chat", provider="remote", remote_url="http://other.invalid", api_key="k"))
        assert not other_done.wait(0.5), "a load of another endpoint ran while a song ran"
        release.set()
        assert song_done.wait(10) and song.get("value"), song
        assert other_done.wait(10) and "error" not in other, other
        assert "other.invalid" in llm_service._remote_url, llm_service._remote_url

        # an unload of the local server waits for the song
        remote()
        llm_service._process = Server()
        song, song_done = generation()
        unloaded, unload_done = in_background(llm_service.unload_model)
        assert not unload_done.wait(0.5), "an unload of the local server ran while a song ran"
        release.set()
        assert song_done.wait(10) and song.get("value"), song
        assert unload_done.wait(10) and "error" not in unloaded, unloaded
        assert llm_service._process is None

        # a generation that raises leaves the gate
        remote()
        failing.set()
        release.set()
        try:
            llm_service.generate(prompt="a song", max_new_tokens=8)
        except RuntimeError:
            pass
        else:
            raise AssertionError("the refused request did not raise")
        failing.clear()
        assert gate.others_using() == 0, "a generation that raised stayed in the gate"
        llm_service._process = Server()
        unloaded, unload_done = in_background(llm_service.unload_model)
        assert unload_done.wait(5), "an unload waited for a generation that had raised"

        # while the idle timer holds _lock, a generation waits in keep_loaded,
        # outside the gate, so the idle unload never takes a model from it
        remote()
        posts.clear()
        release.clear()
        with llm_service._lock:
            song, song_done = in_background(lambda: llm_service.generate(prompt="a song", max_new_tokens=8))
            time.sleep(0.5)
            assert gate.others_using() == 0 and not posts, "a generation entered the gate while the idle timer held _lock"
        until(lambda: posts, "the generation did not go on after _lock")
        # the idle unload during the song unloads nothing and does not wait
        llm_service._auto_unload(llm_service._idle_generation)
        assert llm_service.is_loaded(), "the idle unload took the model from a running song"
        release.set()
        assert song_done.wait(10) and song.get("value"), song
        # after the song, the idle unload holds _lock, passes the gate and unloads
        idle, idle_done = in_background(lambda: llm_service._auto_unload(llm_service._idle_generation))
        assert idle_done.wait(5) and "error" not in idle, f"the idle unload did not end: {idle}"
        assert not llm_service.is_loaded(), "the idle unload after the song unloaded nothing"

        # generate's own call of generate_streaming passes a change waiting for it
        remote()
        llm_service._process = Server()
        entered, go = threading.Event(), threading.Event()

        def is_cancellable():
            entered.set()
            assert go.wait(20), "the generation was not let on"
            return True
        studio_enhancement.is_cancellable = is_cancellable
        posts.clear()
        song, song_done = in_background(lambda: llm_service.generate(prompt="a song", max_new_tokens=8))
        assert entered.wait(10), "the generation did not start"
        unloaded, unload_done = in_background(llm_service.unload_model)
        until(lambda: gate._waiting, "the unload does not wait for the generation")
        go.set()
        assert song_done.wait(10), "generate_streaming waited for the change its own generate held up"
        assert any(payload.get("stream") for payload in posts), f"generate_streaming did not reach the provider: {song}"
        assert unload_done.wait(10) and "error" not in unloaded, unloaded
        studio_enhancement.is_cancellable = cancellable

        # with_model loads again where an unload came between the load and the song
        loads = []

        def load_then_unload():
            remote()
            loads.append(1)
            if len(loads) == 1:
                llm_service.unload_model()
        release.set()
        written = maestro_model_gate.with_model(
            llm_service, load_then_unload, lambda: llm_service.generate(prompt="a song", max_new_tokens=8))
        assert written and len(loads) == 2, (written, loads)

        def always_unloaded():
            remote()
            llm_service.unload_model()
        try:
            maestro_model_gate.with_model(llm_service, always_unloaded, lambda: "song")
        except maestro_model_gate.ModelChanged as error:
            assert error.attempts == maestro_model_gate.ATTEMPTS, error.attempts
        else:
            raise AssertionError("a model unloaded after every load gave a song")

        # the load of Settings answers 409 at once where it would change the model a song uses
        remote()
        settings_load = maestro_model_gate.unless_used(llm_service.load_model)
        song, song_done = generation()
        refused, refused_done = in_background(lambda: settings_load(
            model_id="chat", provider="remote", remote_url="http://other.invalid", api_key="k"))
        assert refused_done.wait(5), "the load of Settings waited for the song"
        error = refused.get("error")
        assert getattr(error, "status_code", None) == 409 and error.detail == maestro_model_gate.IN_USE, refused
        assert "provider.invalid" in llm_service._remote_url, llm_service._remote_url
        # the loaded endpoint passes beside the song
        settings_load(model_id="chat", provider="remote", remote_url="http://provider.invalid", api_key="k")
        release.set()
        assert song_done.wait(10) and song.get("value"), song
        settings_load(model_id="chat", provider="remote", remote_url="http://other.invalid", api_key="k")
        assert "other.invalid" in llm_service._remote_url, llm_service._remote_url

        # while an unload of the local server waits for a song, the load of
        # Settings, even of the running model, and the unload of Settings
        # answer 409 at once instead of waiting with upstream's generation lock
        remote()
        llm_service._process = Server()
        settings_unload = maestro_model_gate.unless_used(llm_service.unload_model)
        song, song_done = generation()
        unloaded, unload_done = in_background(llm_service.unload_model)
        until(lambda: gate._waiting, "the unload of the local server does not wait for the song")
        # the stand-in server now runs the local default model, as llm_service
        # records it; the song's request is already with the provider
        running = llm_service.DEFAULT_HF_REPO
        llm_service._provider, llm_service._model_id = "local", running
        llm_service._device = llm_service.local_model_device(running, "cpu")
        assert not maestro_model_gate.replaces_running_model(llm_service, model_id=running, device="cpu"), \
            "the local load of the running model counts as a change"
        for what, settings in (
                ("the load of the running model", lambda: settings_load(model_id=running, device="cpu")),
                ("the unload", settings_unload)):
            refused, refused_done = in_background(settings)
            assert refused_done.wait(5), f"{what} of Settings waited for the gate"
            error = refused.get("error")
            assert getattr(error, "status_code", None) == 409 and error.detail == maestro_model_gate.IN_USE, (what, refused)
        release.set()
        assert song_done.wait(10) and song.get("value"), song
        assert unload_done.wait(10) and "error" not in unloaded, unloaded
        assert llm_service._process is None
        # the unload of Settings during a song with a remote model unloads nothing and answers
        remote()
        song, song_done = generation()
        kept, kept_done = in_background(settings_unload)
        assert kept_done.wait(5) and "error" not in kept, kept
        assert llm_service.is_loaded(), "the unload of Settings took the remote model from a song"
        release.set()
        assert song_done.wait(10) and song.get("value"), song

        # an unload without a local server that finds no other user takes the
        # change in the same step: a song that starts after that finding, while
        # the unload has not yet taken _lock, waits for the unload and is written
        remote()
        release.set()
        original_lock, held, go, unloader = llm_service._lock, threading.Event(), threading.Event(), {}

        class HeldLock:
            """llm_service._lock, which holds the unloading thread once before it takes the lock."""

            def __enter__(self):
                if threading.get_ident() == unloader.get("thread") and not held.is_set():
                    held.set()
                    assert go.wait(20), "the unload was not let on"
                return original_lock.__enter__()

            def __exit__(self, *failure):
                return original_lock.__exit__(*failure)

            def __getattr__(self, name):
                return getattr(original_lock, name)

        def unload_in_thread():
            unloader["thread"] = threading.get_ident()
            llm_service.unload_model()

        def song_call():
            # where the song got here before the unload ran, the unload now
            # empties the model the song checked
            go.set()
            assert unload_done.wait(10), "the unload did not end"
            return llm_service.generate(prompt="a song", max_new_tokens=8)

        # tells when a thread waits on the gate, here the song held back by the unload
        gate_waits, condition_wait = threading.Event(), gate._condition.wait

        def wait_and_tell(*arguments, **options):
            gate_waits.set()
            return condition_wait(*arguments, **options)

        try:
            llm_service._lock = HeldLock()
            gate._condition.wait = wait_and_tell
            unloaded, unload_done = in_background(unload_in_thread)
            assert held.wait(10), f"the unload did not reach llm_service._lock: {unloaded}"
            written, written_done = in_background(lambda: maestro_model_gate.with_model(llm_service, remote, song_call))
            until(lambda: go.is_set() or gate_waits.is_set(), f"the song neither waited nor started: {written}")
            go.set()
            assert written_done.wait(10) and written.get("value"), f"the song lost its model to the unload: {written}"
            assert unload_done.wait(10) and "error" not in unloaded, unloaded
        finally:
            go.set()
            del gate._condition.wait
            llm_service._lock = original_lock
    finally:
        release.set()
        requests.post = original_post
        studio_enhancement.is_cancellable = cancellable
        llm_service._process = None
        llm_service.unload_model()
        llm_service._provider, llm_service._remote_url, llm_service._api_key = "local", "", ""


@check("model_gate_reads_the_names_of_llm_service")
def _():
    # The gate decides with names of llm_service and with the arguments of
    # load_model by name; a rename upstream stops the build here instead of
    # turning the gate's checks into passes.
    import ast
    import inspect
    from types import SimpleNamespace

    import maestro_model_gate
    from services import llm_service

    missing = [name for name in maestro_model_gate.READS if not hasattr(llm_service, name)]
    assert not missing, f"llm_service no longer has {missing}"
    load = inspect.unwrap(llm_service.load_model)
    names = set(inspect.signature(load).parameters)
    for reader in (maestro_model_gate.replaces_running_model, maestro_model_gate.loaded_as):
        taken = set(inspect.signature(reader).parameters) - {"llm_service", "_"}
        assert taken == names, f"{reader.__name__} takes {sorted(taken)}, load_model {sorted(names)}"
    # upstream's _ensure_llm_loaded, which the song writers hand on, names every argument
    launch = ast.parse((APP / "launch.py").read_text(encoding="utf-8"))
    loader = [node for node in launch.body if isinstance(node, ast.FunctionDef) and node.name == "_ensure_llm_loaded"]
    assert len(loader) == 1, f"launch.py has {len(loader)} functions _ensure_llm_loaded"
    calls = [node for node in ast.walk(loader[0])
             if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "load_model"]
    assert len(calls) == 1, f"_ensure_llm_loaded calls load_model {len(calls)} times"
    keywords = {keyword.arg: None for keyword in calls[0].keywords}
    assert not calls[0].args and None not in keywords, "_ensure_llm_loaded hands load_model unnamed arguments"
    assert maestro_model_gate._load_arguments(load, (), keywords) == keywords, sorted(keywords)
    assert set(keywords) <= names, sorted(set(keywords) - names)
    # a service without a name the gate reads is refused
    service = SimpleNamespace(**{name: getattr(llm_service, name) for name in maestro_model_gate.READS
                                 if name != "_api_key"},
                              generate=len, generate_streaming=len, load_model=len, unload_model=len, keep_loaded=len)
    try:
        maestro_model_gate.install(service)
    except RuntimeError as error:
        assert "_api_key" in str(error), error
    else:
        raise AssertionError("the gate installed itself on a service without _api_key")


@check("song_writer_answers_503_where_the_model_keeps_changing")
def _():
    # where other requests unload the model after each of the song's loads,
    # the song ends with its code, figures and sentence
    import maestro_song_writer as writer
    from services import llm_service

    def always_unloaded():
        llm_service.load_model(model_id="chat", provider="remote", remote_url="http://provider.invalid", api_key="k")
        llm_service.unload_model()

    choice = writer.Choice("remote", "chat", "default", 2000, 1024, False)
    try:
        writer.writer(choice, lambda raw, instrumental: (raw, ""), load=always_unloaded)(
            prompt="a song", max_new_tokens=1024)
    except writer.SongWriterError as error:
        failure = error
    else:
        raise AssertionError("a song whose model was unloaded after every load was written")
    finally:
        llm_service.unload_model()
        llm_service._provider, llm_service._remote_url, llm_service._api_key = "local", "", ""
    assert failure.status_code == 503 and failure.code == "song_writer.model_changed", failure.detail
    assert failure.params == {"attempts": 3, "model": "chat", "reasoning": "default"}, failure.params
    assert failure.message == ("Other requests changed the language model 3 times before this song could start. "
                               "Write the song again."), failure.message


@check("llm_calls_do_not_wait_for_the_default_thread_pool")
def _():
    # Upstream's asyncio.to_thread calls, the Director's rendering among them,
    # share asyncio's default pool and hold a thread up to two hours. With that
    # pool full, a call of in_thread still runs at once, in a thread of its own
    # pool, with the context variables of its caller (regression: a song and
    # a job submission waited for a free thread of the default pool).
    import asyncio
    import contextvars
    import threading

    import maestro_off_loop

    request = contextvars.ContextVar("request")

    async def scenario():
        held = threading.Event()
        rendering = [asyncio.ensure_future(asyncio.to_thread(held.wait, 30)) for _ in range(64)]
        await asyncio.sleep(0.2)
        request.set("song")
        try:
            return await asyncio.wait_for(
                maestro_off_loop.in_thread(lambda: (threading.current_thread().name, request.get())), 5)
        finally:
            held.set()
            await asyncio.gather(*rendering)

    name, value = asyncio.run(scenario())
    assert name.startswith("maestro-llm"), name
    assert value == "song", value


@check("llm_threads_from_the_environment")
def _():
    # MAESTRO_LLM_THREADS sizes the pool of the language model calls; the
    # launcher stops at the start on an invalid value
    import maestro_off_loop
    import maestro_serve

    assert maestro_off_loop.thread_count({}) == 8
    assert maestro_off_loop.thread_count({"MAESTRO_LLM_THREADS": " 3 "}) == 3
    for value in ("0", "-1", "two", "1.5", "²"):
        try:
            maestro_off_loop.thread_count({"MAESTRO_LLM_THREADS": value})
        except ValueError as error:
            assert str(error) == f"MAESTRO_LLM_THREADS must be a whole number of at least 1, not {value!r}", error
        else:
            raise AssertionError(f"MAESTRO_LLM_THREADS={value} was accepted")
    os.environ["MAESTRO_LLM_THREADS"] = "two"
    try:
        maestro_serve.llm_threads()
    except maestro_serve.ConfigurationError as error:
        assert "MAESTRO_LLM_THREADS" in str(error), error
    else:
        raise AssertionError("the launcher accepted MAESTRO_LLM_THREADS=two")
    finally:
        del os.environ["MAESTRO_LLM_THREADS"]


@check("llm_timeout_from_the_settings")
def _():
    # services.llm_timeout_seconds is the read timeout of the language model,
    # default 600; the launcher reads it from wgp_config.json and stops at the
    # start on an invalid value with the name of the setting; llama-server
    # gets it as its --timeout
    import math
    import socket

    import maestro_llm_timeout
    import maestro_serve

    assert maestro_llm_timeout.seconds_from({}) == 600
    assert maestro_llm_timeout.seconds_from({"llm_timeout_seconds": None}) == 600
    assert maestro_llm_timeout.seconds_from({"llm_timeout_seconds": 2400}) == 2400
    assert maestro_llm_timeout.seconds_from({"llm_timeout_seconds": 30.5}) == 30.5
    # the longest read timeout a socket of Python 3.11 waits for: a C int of milliseconds
    assert maestro_llm_timeout.seconds_from({"llm_timeout_seconds": 2147483}) == 2147483
    waiting, peer = socket.socketpair()
    answers = []

    def read():
        try:
            answers.append(waiting.recv(1))
        except OSError as error:
            answers.append(error)

    reader = threading.Thread(target=read, daemon=True)
    try:
        waiting.settimeout(2147483)
        reader.start()
        reader.join(2)
        assert reader.is_alive(), f"a read with the timeout 2147483 s ended within 2 s: {answers}"
    finally:
        # closing the peer ends the read
        peer.close()
        if reader.ident:
            reader.join(5)
        waiting.close()
    for value in (0, -1, "2400", True, math.inf, math.nan, [2400], 2147483.5, 2147484, 4294968, 9223372036,
                  10 ** 400):
        try:
            maestro_llm_timeout.seconds_from({"llm_timeout_seconds": value})
        except ValueError as error:
            assert str(error) == ("services.llm_timeout_seconds must be a number of seconds above 0 and at most "
                                  f"2147483, such as 600, not {value!r}"), error
        else:
            raise AssertionError(f"services.llm_timeout_seconds {value!r} was accepted")
    try:
        with tempfile.TemporaryDirectory() as directory:
            app_dir = Path(directory)
            assert maestro_serve.llm_timeout(app_dir) == 600, "no configuration file gave another timeout than 600"
            assert maestro_llm_timeout.timeout((10, 600)) == (10, 600)
            config_file = app_dir / maestro_serve.CONFIG_FILENAME
            config_file.write_text(json.dumps({"services": {"llm_timeout_seconds": 2400, "llm_provider": "remote"}}))
            assert maestro_serve.llm_timeout(app_dir) == 2400
            assert maestro_llm_timeout.seconds() == 2400
            # upstream's connect timeout stays, the read timeout is the setting
            assert maestro_llm_timeout.timeout((10, 600)) == (10, 2400)
            assert maestro_llm_timeout.timeout(600) == (600, 2400)
            assert maestro_llm_timeout.server_timeout() == "2400"
            maestro_llm_timeout.configure({"llm_timeout_seconds": 30.5})
            assert maestro_llm_timeout.server_timeout() == "31"
            maestro_llm_timeout.configure({"llm_timeout_seconds": 2147483})
            assert maestro_llm_timeout.server_timeout() == "2147483"
            config_file.write_text(json.dumps({"services": {"llm_timeout_seconds": "soon"}}))
            try:
                maestro_serve.llm_timeout(app_dir)
            except maestro_serve.ConfigurationError as error:
                assert "services.llm_timeout_seconds" in str(error) and "'soon'" in str(error), error
            else:
                raise AssertionError("the launcher accepted services.llm_timeout_seconds 'soon'")
    finally:
        maestro_llm_timeout.configure({})


@check("chatterbox_pre_download_finds_its_files")
def _():
    # Settings › Enabled Models pre-downloads chatterbox, whose definition names
    # no checkpoint URL. The image's _download_model_files and
    # _check_model_downloaded run with the real chatterbox handler, upstream's
    # download_models with the functions it calls for chatterbox, and the files
    # locator, against the file list of the Hugging Face repository recorded in
    # chatterbox-tree.json. The transfer of a file becomes an empty file where
    # hf_hub_download writes it.
    import ast
    import importlib
    import types
    from types import SimpleNamespace

    from shared.utils import files_locator as fl

    listing = {entry["path"] for entry in json.loads(Path("/tests/chatterbox-tree.json").read_text(encoding="utf-8"))
               if entry["type"] == "file"}

    def functions(path, names, namespace):
        nodes = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
        assert {node.name for node in nodes} == set(names), f"{path} has no {set(names) - {node.name for node in nodes}}"
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        return namespace

    # the handler alone, without the other handlers models/TTS/__init__.py imports
    packages = {name: types.ModuleType(name) for name in ("models", "models.TTS") if name not in sys.modules}
    for name, package in packages.items():
        package.__path__ = [str(APP.joinpath(*name.split(".")))]
        sys.modules[name] = package
    try:
        handler = importlib.import_module("models.TTS.chatterbox_handler").family_handler
        # launch.py imports the model type of ACE Music as _ACE_MUSIC_MODEL, which both functions compare with
        ace_music_model = importlib.import_module("models.TTS.ace_music_flash_handler").MODEL_TYPE
    finally:
        for name in packages:
            sys.modules.pop(name, None)
    model_def = json.loads((APP / "defaults" / "chatterbox.json").read_text(encoding="utf-8"))["model"]
    fetched = []
    # files whose transfer ends without a file, as a full disk leaves it
    lost = set()

    def hf_download_with_public_fallback(repo_id, filename, local_dir, revision=None, subfolder=None):
        remote = f"{subfolder}/{filename}" if subfolder else filename
        assert repo_id == "ResembleAI/chatterbox" and remote in listing, f"{repo_id} has no {remote}"
        target = Path(local_dir, remote)
        target.parent.mkdir(parents=True, exist_ok=True)
        if remote not in lost:
            target.touch()
        fetched.append(remote)
        return str(target)

    def snapshot_download(**arguments):
        raise AssertionError(f"chatterbox downloads no folder: {arguments}")

    def download_file(url, filename):
        raise AssertionError(f"chatterbox downloads no single file: {url}")

    definition = lambda model_type, *arguments: model_def if model_type == "chatterbox" else None
    engine = functions(APP / "wgp.py", (
        "download_models", "process_files_def", "ensure_audio_condition_assets", "get_model_filename",
        "get_model_recursive_prop", "get_compatible_local_model_filename", "get_local_model_filename"), {
        "os": os, "fl": fl, "hf_download_with_public_fallback": hf_download_with_public_fallback,
        "snapshot_download": snapshot_download, "download_file": download_file, "server_config": {},
        "models_def": {"chatterbox": model_def}, "model_types": ["chatterbox"], "model_types_handlers": {"chatterbox": handler},
        "get_model_def": definition, "get_runtime_model_def": definition,
        "get_base_model_type": lambda model_type: model_type, "get_transformer_dtype": lambda model_type, policy: None,
    })

    wgp = SimpleNamespace(
        fl=fl, get_model_def=definition, get_runtime_model_def=definition,
        get_base_model_type=lambda model_type: model_type, model_types_handlers={"chatterbox": handler},
        transformer_quantization="int8", transformer_dtype_policy="", text_encoder_quantization="int8",
        get_transformer_dtype=lambda model_type, policy: None, **{name: engine[name] for name in (
            "get_model_filename", "get_model_recursive_prop", "get_compatible_local_model_filename", "download_models")},
    )
    namespace = {"wgp": wgp, "os": os, "check_download_cancelled": lambda: None, "_ACE_MUSIC_MODEL": ace_music_model}
    try:
        namespace["_maestro_model_files"] = importlib.import_module("maestro_model_files")
    except ImportError:
        pass  # an image without the patch
    launch = functions(APP / "launch.py", ("_variant_group_filenames", "_variant_group_downloaded", "_model_weight_groups",
                                           "_handler_model_files", "_handler_files_downloaded",
                                           "_check_model_downloaded", "_download_model_files"), namespace)
    expected = handler.query_model_files(lambda filename: [], "chatterbox", model_def)["fileList"][0]
    roots = fl.get_checkpoints_paths()
    try:
        with tempfile.TemporaryDirectory() as root:
            fl.set_checkpoints_paths([root])
            assert not launch["_check_model_downloaded"]("chatterbox"), "chatterbox counts as downloaded before its files exist"
            launch["_download_model_files"]("chatterbox")
            assert sorted(fetched) == sorted(expected), f"fetched {fetched}, the handler names {expected}"
            assert launch["_check_model_downloaded"]("chatterbox"), "chatterbox is not found after its download"
            # one file gone: no longer downloaded, and the next download fetches that file alone
            Path(root, "chatterbox", "s3gen.pt").unlink()
            assert not launch["_check_model_downloaded"]("chatterbox"), "chatterbox counts as downloaded without s3gen.pt"
            fetched.clear()
            launch["_download_model_files"]("chatterbox")
            assert fetched == ["s3gen.pt"], f"the second download fetched {fetched}"
            # a linked checkpoint root that holds every file: nothing to fetch, downloaded
            with tempfile.TemporaryDirectory() as primary:
                fl.set_checkpoints_paths([primary, root])
                fetched.clear()
                assert launch["_check_model_downloaded"]("chatterbox"), "the files of a linked root do not count"
                launch["_download_model_files"]("chatterbox")
                assert fetched == [], f"a complete linked root, and the download fetched {fetched}"
                # an incomplete folder in the primary root hides the linked one, as for process_files_def
                Path(primary, "chatterbox").mkdir()
                Path(primary, "chatterbox", "conds.pt").touch()
                assert not launch["_check_model_downloaded"]("chatterbox"), "an incomplete primary folder counts as downloaded"
        # a file the transfer did not leave: the download names it
        if "_maestro_model_files" in namespace:
            with tempfile.TemporaryDirectory() as root:
                fl.set_checkpoints_paths([root])
                lost.add("s3gen.pt")
                try:
                    launch["_download_model_files"]("chatterbox")
                except Exception as error:
                    message = str(error)
                else:
                    raise AssertionError("the download of chatterbox succeeded without s3gen.pt")
                assert message == (f"Download finished, but chatterbox still misses chatterbox/s3gen.pt in the checkpoint "
                                   f"folders {root}. Check disk space and the terminal output of the download."), message
    finally:
        fl.set_checkpoints_paths(roots)


@check("source_is_read_only_for_the_service_user")
def _():
    assert not os.access(APP, os.W_OK), f"{APP} is writable by the service user"
    assert not os.access(SOURCE / "ui" / "dist" / "index.html", os.W_OK)


@check("launcher_runs_maestro_from_the_state_directory")
def _():
    import maestro_serve

    assert maestro_serve.STATE_DIR == Path("/state")
    with tempfile.TemporaryDirectory() as directory:
        state = Path(directory)
        app_dir = maestro_serve.prepare_state(state=state)
        assert app_dir == state / "app"
        assert (app_dir / "launch.py").is_file() and not (app_dir / "launch.py").is_symlink()
        assert (state / "ui" / "dist" / "index.html").is_file()
        # every other file of the source root is linked into the state directory
        assert (state / "LICENSE").is_file()
        # Maestro writes its settings into its app directory: the copy takes them
        (app_dir / "settings").mkdir(exist_ok=True)
        (app_dir / "settings" / "kept.json").write_text("{}")
        # a new image replaces the code and keeps what Maestro wrote, also over
        # a copy that is read-only (git pack files are 0444)
        (app_dir / "launch.py").write_text("stale")
        (app_dir / "launch.py").chmod(0o444)
        maestro_serve.prepare_state(state=state)
        assert (app_dir / "launch.py").read_text() != "stale"
        assert (app_dir / "settings" / "kept.json").is_file()


@check("image_links_machine_id_to_the_state_directory")
def _():
    import maestro_serve

    machine_id_file = maestro_serve.STATE_DIR / maestro_serve.MACHINE_ID_FILENAME
    assert machine_id_file == Path("/state/machine-id"), machine_id_file
    assert os.path.islink("/etc/machine-id"), "/etc/machine-id is no link"
    assert os.readlink("/etc/machine-id") == str(machine_id_file), os.readlink("/etc/machine-id")


@check("launcher_keeps_the_machine_id_of_the_installation")
def _():
    import maestro_serve

    with tempfile.TemporaryDirectory() as directory:
        state = Path(directory)
        app_dir = state / "app"
        app_dir.mkdir()
        machine_id_file = state / maestro_serve.MACHINE_ID_FILENAME
        bound_file = state / maestro_serve.BOUND_MACHINE_ID_FILENAME

        def start():
            # Maestro reads the file of the state directory, as through the link of the image
            maestro_serve.ensure_machine_id(app_dir, state=state, machine_id_path=machine_id_file)

        # the first start creates the id, in the format of systemd, and records it as bound
        start()
        first = machine_id_file.read_text(encoding="ascii")
        assert re.fullmatch(r"[0-9a-f]{32}\n", first), repr(first)
        assert machine_id_file.stat().st_mode & 0o777 == 0o644, oct(machine_id_file.stat().st_mode)
        assert bound_file.read_text(encoding="ascii") == first
        assert bound_file.stat().st_mode & 0o777 == 0o600, oct(bound_file.stat().st_mode)
        # a second start keeps it
        start()
        assert machine_id_file.read_text(encoding="ascii") == first
        # an id that stands in the file, such as the one of the host, is never replaced
        machine_id_file.write_text("0123456789abcdef0123456789abcdef\n")
        start()
        assert machine_id_file.read_text(encoding="ascii") == "0123456789abcdef0123456789abcdef\n"
        assert bound_file.read_text(encoding="ascii") == "0123456789abcdef0123456789abcdef\n"
        # an empty file receives an id
        machine_id_file.write_text("")
        start()
        replaced = machine_id_file.read_text(encoding="ascii")
        assert re.fullmatch(r"[0-9a-f]{32}\n", replaced) and replaced != first, repr(replaced)
        assert bound_file.read_text(encoding="ascii") == replaced


def remove_machine_id_files():
    """Remove what a check wrote into /state, so the next check starts without an id."""
    import maestro_serve

    for name in ("machine-id", "machine-id.bound"):
        path = maestro_serve.STATE_DIR / name
        if os.path.lexists(path):
            path.unlink()


@check("launcher_rebinds_agent_access_of_an_earlier_container")
def _():
    import uuid

    import maestro_serve
    from services.agent_access.state import RuntimeState

    machine_id_file = maestro_serve.STATE_DIR / maestro_serve.MACHINE_ID_FILENAME
    assert not os.path.lexists(machine_id_file), f"the image ships {machine_id_file}"
    node, getnode = platform.node, uuid.getnode

    def new_container(number):
        # Maestro's fallback without a machine id: hostname and MAC address
        platform.node = lambda: f"container-{number}"
        uuid.getnode = lambda: number

    try:
        with tempfile.TemporaryDirectory() as directory:
            app_dir = Path(directory) / "app"
            settings = app_dir / maestro_serve.AGENT_ACCESS_RUNTIME.parent
            runtime = app_dir / maestro_serve.AGENT_ACCESS_RUNTIME
            # an installation started by an image without the machine id file
            new_container(1)
            RuntimeState(settings, app_root=app_dir)
            earlier = json.loads(runtime.read_text(encoding="utf-8"))
            mode = runtime.stat().st_mode & 0o777
            new_container(2)
            try:
                RuntimeState(settings, app_root=app_dir)
            except ValueError as error:
                assert "belong to another installation" in str(error), error
            else:
                raise AssertionError("a new container without machine id was accepted; the defect is not reproduced")
            # the first start of this image on that installation
            maestro_serve.ensure_machine_id(app_dir)
            assert machine_id_file.is_file()
            released = json.loads(runtime.read_text(encoding="utf-8"))
            assert "installation_binding" not in released, released
            assert released == {key: value for key, value in earlier.items() if key != "installation_binding"}, released
            assert runtime.stat().st_mode & 0o777 == mode, oct(runtime.stat().st_mode)
            # every further container reads the id of /state through /etc/machine-id
            for number in (3, 4):
                new_container(number)
                maestro_serve.ensure_machine_id(app_dir)
                RuntimeState(settings, app_root=app_dir)
            bound = json.loads(runtime.read_text(encoding="utf-8"))
            assert bound["installation_binding"] not in ("", earlier["installation_binding"]), bound
    finally:
        platform.node, uuid.getnode = node, getnode
        remove_machine_id_files()


@check("launcher_rebinds_agent_access_when_the_machine_id_changes")
def _():
    import uuid

    import maestro_serve
    from services.agent_access.state import RuntimeState

    machine_id_file = maestro_serve.STATE_DIR / maestro_serve.MACHINE_ID_FILENAME
    bound_file = maestro_serve.STATE_DIR / maestro_serve.BOUND_MACHINE_ID_FILENAME
    assert not os.path.lexists(machine_id_file), f"{machine_id_file} is left from an earlier check"
    node, getnode = platform.node, uuid.getnode
    try:
        with tempfile.TemporaryDirectory() as directory:
            app_dir = Path(directory) / "app"
            settings = app_dir / maestro_serve.AGENT_ACCESS_RUNTIME.parent
            runtime = app_dir / maestro_serve.AGENT_ACCESS_RUNTIME
            # an installation started by an image without the machine id file
            platform.node, uuid.getnode = (lambda: "container-1"), (lambda: 1)
            RuntimeState(settings, app_root=app_dir)
            earlier = json.loads(runtime.read_text(encoding="utf-8"))["installation_binding"]
            # the deployment now mounts the machine id of its host, which Maestro reads through /etc/machine-id
            machine_id_file.write_text("0123456789abcdef0123456789abcdef\n")
            maestro_serve.ensure_machine_id(app_dir)
            RuntimeState(settings, app_root=app_dir)
            assert bound_file.read_text(encoding="ascii") == "0123456789abcdef0123456789abcdef\n"
            host = json.loads(runtime.read_text(encoding="utf-8"))["installation_binding"]
            assert host not in ("", earlier), host
            # further containers on the same host id keep the binding
            for number in (2, 3):
                platform.node, uuid.getnode = (lambda: f"container-{number}"), (lambda: number)
                maestro_serve.ensure_machine_id(app_dir)
                RuntimeState(settings, app_root=app_dir)
                assert json.loads(runtime.read_text(encoding="utf-8"))["installation_binding"] == host
            # an empty id file receives a new id, and Maestro binds to it
            machine_id_file.write_text("")
            maestro_serve.ensure_machine_id(app_dir)
            replaced = machine_id_file.read_text(encoding="ascii")
            assert re.fullmatch(r"[0-9a-f]{32}\n", replaced), repr(replaced)
            RuntimeState(settings, app_root=app_dir)
            assert json.loads(runtime.read_text(encoding="utf-8"))["installation_binding"] not in ("", earlier, host)
    finally:
        platform.node, uuid.getnode = node, getnode
        remove_machine_id_files()


@check("launcher_links_model_and_output_directories")
def _():
    import maestro_serve

    assert (maestro_serve.MODEL_DIR, maestro_serve.OUTPUT_DIR) == (Path("/models"), Path("/output"))
    with tempfile.TemporaryDirectory() as directory:
        app_dir = Path(directory) / "app"
        app_dir.mkdir()
        models, output = Path(directory) / "models", Path(directory) / "output"
        maestro_serve.link_directories(app_dir, models=models, output=output)
        assert os.path.realpath(app_dir / "ckpts") == str(models)
        assert os.path.realpath(app_dir / "loras") == str(models / "loras")
        assert os.path.realpath(app_dir / "outputs") == str(output)
        (app_dir / "outputs" / "written.png").write_bytes(b"x")
        assert (output / "written.png").is_file()
        # a second start finds the links in place
        maestro_serve.link_directories(app_dir, models=models, output=output)


@check("launcher_merges_maestro_config")
def _():
    import maestro_serve

    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "wgp_config.json"
        config.write_text(json.dumps({
            "video_profile": 1, "vae_config": 0, "save_path": "outputs",
            "services": {"auto_performance": True, "active_workspace": "default"},
        }))
        os.environ["MAESTRO_CONFIG"] = '{"video_profile": 4, "vae_config": 3, "services": {"auto_performance": false}}'
        maestro_serve.write_configuration(Path(directory), maestro_serve.configuration_override(), {})
        merged = json.loads(config.read_text())
        assert merged == {
            "video_profile": 4, "vae_config": 3, "save_path": "outputs",
            "services": {"auto_performance": False, "active_workspace": "default"},
        }, merged
    os.environ["MAESTRO_CONFIG"] = ""


@check("launcher_rejects_invalid_maestro_config")
def _():
    import maestro_serve

    for value in ("{broken", "[1, 2]"):
        os.environ["MAESTRO_CONFIG"] = value
        try:
            maestro_serve.configuration_override()
        except maestro_serve.ConfigurationError as error:
            assert "MAESTRO_CONFIG" in str(error)
        else:
            raise AssertionError(f"MAESTRO_CONFIG={value!r} was accepted")
    os.environ["MAESTRO_CONFIG"] = ""


def apply_api_key_files(app_dir, files, maestro_config=""):
    """Run the launcher's configuration step with these key files; return its output."""
    import contextlib
    import io

    import maestro_serve

    os.environ["MAESTRO_CONFIG"] = maestro_config
    for setting, path in files.items():
        os.environ[maestro_serve.api_key_variable(setting)] = str(path)
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            maestro_serve.write_configuration(
                app_dir, maestro_serve.configuration_override(), maestro_serve.api_keys_from_files())
    finally:
        os.environ["MAESTRO_CONFIG"] = ""
        for setting in maestro_serve.API_KEY_SETTINGS:
            os.environ.pop(maestro_serve.api_key_variable(setting), None)
    return output.getvalue()


@check("launcher_applies_api_key_files")
def _():
    import maestro_serve

    assert maestro_serve.API_KEY_SETTINGS == (
        "llm_remote_api_key", "openai_api_key", "anthropic_api_key", "google_api_key", "civitai_api_key")
    assert maestro_serve.api_key_variable("llm_remote_api_key") == "MAESTRO_LLM_REMOTE_API_KEY_FILE"
    with tempfile.TemporaryDirectory() as directory:
        app_dir = Path(directory)
        config = app_dir / "wgp_config.json"
        config.write_text(json.dumps({"video_profile": 1, "services": {"active_workspace": "default"}}))
        config.chmod(0o644)
        files = {}
        for setting in maestro_serve.API_KEY_SETTINGS:
            files[setting] = app_dir / f"{setting}.secret"
            files[setting].write_text(f"  key-of-{setting}\n")
        output = apply_api_key_files(app_dir, files)
        merged = json.loads(config.read_text())
        assert merged == {"video_profile": 1, "services": {
            "active_workspace": "default",
            **{setting: f"key-of-{setting}" for setting in maestro_serve.API_KEY_SETTINGS},
        }}, merged
        mode = config.stat().st_mode & 0o777
        assert mode == 0o600, f"wgp_config.json has mode {oct(mode)}"
        for setting in maestro_serve.API_KEY_SETTINGS:
            assert f"services.{setting}" in output, output
        assert "key-of-" not in output, "the launcher printed a key"


@check("launcher_api_key_file_wins_over_maestro_config")
def _():
    with tempfile.TemporaryDirectory() as directory:
        app_dir = Path(directory)
        config = app_dir / "wgp_config.json"
        config.write_text(json.dumps({"video_profile": 1, "services": {"llm_remote_api_key": "stored"}}))
        key_file = app_dir / "remote.secret"
        key_file.write_text("from-file")
        output = apply_api_key_files(
            app_dir, {"llm_remote_api_key": key_file},
            '{"video_profile": 4, "services": {"llm_remote_api_key": "from-config", "llm_provider": "remote"}}')
        merged = json.loads(config.read_text())
        assert merged == {"video_profile": 4, "services": {
            "llm_remote_api_key": "from-file", "llm_provider": "remote"}}, merged
        assert "applied MAESTRO_CONFIG: services, video_profile" in output, output
        assert "from-file" not in output and "from-config" not in output, "the launcher printed a key"


@check("launcher_creates_configuration_for_a_key_file_alone")
def _():
    with tempfile.TemporaryDirectory() as directory:
        app_dir = Path(directory)
        # stands in for Maestro's engine, whose import needs a GPU: it writes
        # the configuration the way wgp.py does on a first start
        (app_dir / "wgp.py").write_text(
            "import json\n"
            "with open('wgp_config.json', 'w', encoding='utf-8') as writer:\n"
            "    writer.write(json.dumps({'video_profile': 2, 'services': {'active_workspace': 'default'}}))\n")
        key_file = app_dir / "civitai.secret"
        key_file.write_text("civitai-key\n")
        output = apply_api_key_files(app_dir, {"civitai_api_key": key_file})
        config = app_dir / "wgp_config.json"
        merged = json.loads(config.read_text())
        assert merged == {"video_profile": 2, "services": {
            "active_workspace": "default", "civitai_api_key": "civitai-key"}}, merged
        assert config.stat().st_mode & 0o777 == 0o600, oct(config.stat().st_mode)
        assert "creating Maestro's hardware-tuned configuration" in output, output
        assert "civitai-key" not in output, "the launcher printed a key"


@check("launcher_keeps_configuration_private_without_settings")
def _():
    with tempfile.TemporaryDirectory() as directory:
        app_dir = Path(directory)
        config = app_dir / "wgp_config.json"
        content = json.dumps({"services": {"openai_api_key": "entered-in-the-interface"}})
        config.write_text(content)
        config.chmod(0o644)
        apply_api_key_files(app_dir, {})
        assert config.read_text() == content
        assert config.stat().st_mode & 0o777 == 0o600, oct(config.stat().st_mode)


@check("launcher_rejects_missing_empty_or_unreadable_api_key_file")
def _():
    import maestro_serve

    with tempfile.TemporaryDirectory() as directory:
        app_dir = Path(directory)
        config = app_dir / "wgp_config.json"
        config.write_text(json.dumps({"services": {}}))
        empty = app_dir / "empty.secret"
        empty.write_text(" \n\t\n")
        unreadable = app_dir / "unreadable.secret"
        unreadable.write_text("unreadable-key")
        unreadable.chmod(0)
        cases = {
            "missing": app_dir / "missing.secret",
            "empty": empty,
            "unreadable": unreadable,
            "directory": app_dir,
        }
        for case, path in cases.items():
            try:
                apply_api_key_files(app_dir, {"anthropic_api_key": path})
            except maestro_serve.ConfigurationError as error:
                message = str(error)
                assert "MAESTRO_ANTHROPIC_API_KEY_FILE" in message and str(path) in message, f"{case}: {message}"
                assert "unreadable-key" not in message, f"{case}: the message contains the key"
            else:
                raise AssertionError(f"a {case} key file was accepted")
        assert json.loads(config.read_text()) == {"services": {}}, "a failed start changed the configuration"


@check("launcher_listens_on_the_exposed_port")
def _():
    import maestro_serve

    dockerfile_port = 42003  # EXPOSE of the image
    assert (maestro_serve.HOST, maestro_serve.PORT) == ("0.0.0.0", dockerfile_port)


@check("health_fails_while_nothing_listens")
def _():
    result = subprocess.run(
        [sys.executable, str(APP / "maestro_serve.py"), "--health"],
        capture_output=True, text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "not healthy" in result.stdout


# the HEALTHCHECK of the image
HEALTHCHECK = ["/usr/local/bin/maestro-health"]
# the minor page faults of a command, in a process of their own; ru_maxrss of a child counts its parent's pages before exec
PAGES_PROBE = ("import resource, subprocess, sys\n"
               "subprocess.run(sys.argv[1:], capture_output=True)\n"
               "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt)\n")


def health_check():
    """the HEALTHCHECK of the image: (exit code, standard output, seconds)"""
    started = time.monotonic()
    result = subprocess.run(HEALTHCHECK, capture_output=True, text=True, timeout=30)
    return result.returncode, result.stdout, time.monotonic() - started


@contextlib.contextmanager
def serving(app, host="127.0.0.1"):
    """app served by uvicorn on host and the port of the image, as maestro_serve.main serves it, in a thread, until
    the block ends"""
    import uvicorn

    import maestro_serve

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=maestro_serve.PORT, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "uvicorn did not start within 30 s"
    try:
        yield
    finally:
        server.should_exit = True
        thread.join(30)


@check("health_probe_answers_a_server_whose_workers_wait_and_whose_generation_holds_the_interpreter")
def _():
    import http.client
    import urllib.request

    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles

    import maestro_serve

    # the worker threads of anyio's default limiter, which Starlette runs every synchronous route and file in
    workers = 40
    release, waiting, lock = threading.Event(), [0], threading.Lock()
    api = FastAPI()

    @api.get("/api/v1/waits")
    def waits():
        # a request in a worker thread that waits for the generation, as many requests of the interface can
        with lock:
            waiting[0] += 1
        release.wait(120)
        return {}

    api.mount("/", StaticFiles(directory=str(SOURCE / "ui" / "dist"), html=True))
    stop = threading.Event()

    def generation():
        # Python code that holds the interpreter lock between its switches, as the generation's own code does
        while not stop.is_set():
            sum(range(10_000))

    def request():
        connection = http.client.HTTPConnection("127.0.0.1", maestro_serve.PORT, timeout=120)
        try:
            connection.request("GET", "/api/v1/waits")
            connection.getresponse().read()
        except OSError:
            pass
        finally:
            connection.close()

    clients = [threading.Thread(target=request, daemon=True) for _ in range(workers + 10)]
    busy = threading.Thread(target=generation, daemon=True)
    with serving(maestro_serve.HealthProbe(maestro_serve.ForwardedPrefix(api))):
        try:
            busy.start()
            for client in clients:
                client.start()
            deadline = time.monotonic() + 60
            while waiting[0] < workers and time.monotonic() < deadline:
                time.sleep(0.05)
            assert waiting[0] >= workers, f"{waiting[0]} of {workers} worker threads wait"
            # the interface at / needs a worker thread for its file, so it waits as well
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{maestro_serve.PORT}/", timeout=3)
            except OSError:
                pass
            else:
                raise AssertionError("/ answered while every worker thread waited")
            code, output, seconds = health_check()
            print(f"        the health check answered in {seconds:.2f} s while {workers} worker threads waited", flush=True)
            assert code == 0, output
        finally:
            stop.set()
            release.set()
            for client in clients:
                client.join(30)
            busy.join(30)


@check("health_probe_turns_unhealthy_where_the_server_is_dead")
def _():
    import socket

    from fastapi import FastAPI

    import maestro_serve

    code, output, seconds = health_check()
    assert (code, output.strip()) == (1, "maestro-health: not healthy: Connection refused"), (code, output)
    assert seconds < 5, seconds
    # a process that holds the port and answers nothing: the kernel takes the connection, nobody reads it
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", maestro_serve.PORT))
        listener.listen(8)
        code, output, seconds = health_check()
    finally:
        listener.close()
    assert (code, output.strip()) == (1, "maestro-health: not healthy: no answer within 10 seconds"), (code, output)
    assert 10 <= seconds < 14, seconds
    # a server without HealthProbe gives the path to the application, which has no such route
    with serving(maestro_serve.ForwardedPrefix(FastAPI())):
        code, output, _seconds = health_check()
    assert (code, output.strip()) == (1, 'maestro-health: not healthy: the server answered "HTTP/1.1 404 Not Found"'), \
        (code, output)


@check("health_probe_answers_the_loopback_address_only")
def _():
    import http.client
    import ipaddress
    import socket

    from fastapi import FastAPI

    import maestro_serve

    api = FastAPI()
    # the application's own answer, which a request the probe does not answer gets
    api.get(maestro_serve.HEALTH_PATH)(lambda: {"from": "app"})
    own = socket.gethostbyname(socket.gethostname())
    assert not ipaddress.ip_address(own).is_loopback, f"the container has no address beside the loopback: {own}"

    def ask(source, headers=None):
        # from source to the same address, so the server sees source as its client
        connection = http.client.HTTPConnection(source, maestro_serve.PORT, timeout=10, source_address=(source, 0))
        try:
            connection.request("GET", maestro_serve.HEALTH_PATH, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    # served on every address, as maestro_serve.main serves it, behind uvicorn's proxy headers, which trust 127.0.0.1
    with serving(maestro_serve.HealthProbe(maestro_serve.ForwardedPrefix(api)), host="0.0.0.0"):
        assert ask("127.0.0.1") == (200, b"ok\n")
        # a client on another address reaches the application
        assert ask(own) == (200, b'{"from":"app"}'), ask(own)
        # and so does one that names the loopback in X-Forwarded-For, because uvicorn trusts no other peer
        assert ask(own, {"X-Forwarded-For": "127.0.0.1"}) == (200, b'{"from":"app"}')


@check("health_probe_touches_a_fraction_of_the_pages_python_touches")
def _():
    # under memory pressure every page a new process touches is read from disk again
    measured = {}
    for name, command in (("maestro-health", HEALTHCHECK),
                          ("python --health", [sys.executable, str(APP / "maestro_serve.py"), "--health"])):
        measured[name] = int(run(sys.executable, "-c", PAGES_PROBE, *command))
    print("        page faults: " + ", ".join(f"{name} {pages}" for name, pages in measured.items()), flush=True)
    assert measured["maestro-health"] * 10 < measured["python --health"], measured


@check("telemetry_switched_off")
def _():
    import huggingface_hub.constants
    from gradio import analytics

    assert huggingface_hub.constants.HF_HUB_DISABLE_TELEMETRY is True
    assert analytics.analytics_enabled() is False


@check("no_tailscale_client")
def _():
    assert shutil.which("tailscale") is None


def homes_environment(**values):
    """An environment with the settings of the per-user homes, the others unset."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("MAESTRO_")}
    environment.update(values)
    return environment


@check("homes_settings_from_the_environment")
def _():
    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        homes = Path(directory) / "homes"
        homes.mkdir()
        # without MAESTRO_HOMES, or with an empty one, the homes are off
        assert maestro_users.settings_from_environment(homes_environment()) is None
        assert maestro_users.settings_from_environment(homes_environment(MAESTRO_HOMES="  ")) is None
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24",
        ))
        assert settings.home_subdir == ("ai", "maestro"), settings
        assert settings.user_header == "x-authentik-username" and settings.queue_dir == "/queue", settings
        assert settings.home_path("alice") == str(homes / "alice" / "ai" / "maestro")
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_HOME_SUBDIR="ai/maestro/host1", MAESTRO_USER_HEADER="X-Remote-User",
            MAESTRO_TRUSTED_PROXIES="10.0.1.0/24, 10.0.2.5/32",
            MAESTRO_NETWORK_USERS="10.0.3.0/28=alice,10.0.3.16/28=bob@example.org", MAESTRO_QUEUE_DIR="/srv/queue",
        ))
        assert settings.home_subdir == ("ai", "maestro", "host1") and settings.user_header == "x-remote-user"
        assert [str(network) for network in settings.trusted_proxies] == ["10.0.1.0/24", "10.0.2.5/32"]
        assert [(str(network), user) for network, user in settings.network_users] == [
            ("10.0.3.0/28", "alice"), ("10.0.3.16/28", "bob@example.org")]
        assert settings.queue_dir == "/srv/queue"
        base = {"MAESTRO_HOMES": str(homes), "MAESTRO_TRUSTED_PROXIES": "10.0.1.0/24"}
        refused = {
            "MAESTRO_HOMES": {"MAESTRO_HOMES": "homes"},
            "MAESTRO_HOMES ": {"MAESTRO_HOMES": str(homes / "missing")},
            "MAESTRO_HOME_SUBDIR": {"MAESTRO_HOME_SUBDIR": "../escape"},
            "MAESTRO_HOME_SUBDIR ": {"MAESTRO_HOME_SUBDIR": "/ai/maestro"},
            "MAESTRO_HOME_SUBDIR  ": {"MAESTRO_HOME_SUBDIR": "ai//maestro"},
            "MAESTRO_USER_HEADER": {"MAESTRO_USER_HEADER": "X User"},
            "MAESTRO_TRUSTED_PROXIES": {"MAESTRO_TRUSTED_PROXIES": "10.0.1.1/24"},
            "MAESTRO_NETWORK_USERS": {"MAESTRO_NETWORK_USERS": "10.0.3.0/28"},
            "MAESTRO_NETWORK_USERS ": {"MAESTRO_NETWORK_USERS": "10.0.3.0/28=.."},
            "MAESTRO_NETWORK_USERS  ": {"MAESTRO_NETWORK_USERS": "=alice"},
            "overlaps": {"MAESTRO_NETWORK_USERS": "10.0.1.128/28=alice"},
            "overlaps ": {"MAESTRO_NETWORK_USERS": "10.0.3.0/28=alice,10.0.3.0/29=bob"},
            "neither": {"MAESTRO_TRUSTED_PROXIES": ""},
            "MAESTRO_QUEUE_DIR": {"MAESTRO_QUEUE_DIR": "queue"},
        }
        for named, values in refused.items():
            try:
                maestro_users.settings_from_environment(homes_environment(**{**base, **values}))
            except maestro_users.SettingsError as error:
                assert named.strip() in str(error), f"{values}: {error}"
            else:
                raise AssertionError(f"{values} was accepted")


@check("homes_user_names")
def _():
    import maestro_users

    for name in ("alice", "Bob", "alice.smith", "a@example.org", "a+b", "a-b", "a_b", "0"):
        assert maestro_users.valid_user_name(name), name
    for name in ("", ".", "..", ".alice", "-alice", "a/b", "a b", "a\\b", "ä", "a\nb", None):
        assert not maestro_users.valid_user_name(name), repr(name)


@check("homes_user_of_a_request")
def _():
    import ipaddress

    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=directory, MAESTRO_TRUSTED_PROXIES="10.0.1.0/24", MAESTRO_NETWORK_USERS="10.0.3.0/28=alice",
        ))
    header = [(b"x-authentik-username", b"bob")]

    def user(peer, headers):
        return maestro_users.request_user(settings, ipaddress.ip_address(peer) if peer else None, headers)

    assert user("10.0.1.7", header) == ("bob", None)
    assert user("10.0.1.7", [(b"X-Authentik-Username", b"bob")]) == ("bob", None)
    # a network user is the user of the subnet, whatever header it sends
    assert user("10.0.3.2", header) == ("alice", None)
    assert user("10.0.3.2", []) == ("alice", None)
    for peer, headers in (
        ("10.0.1.7", []), ("10.0.1.7", header * 2), ("10.0.1.7", [(b"x-authentik-username", b"")]),
        ("10.0.1.7", [(b"x-authentik-username", b"..")]), ("10.0.1.7", [(b"x-authentik-username", b"a/b")]),
        ("10.0.2.7", header), ("10.0.3.20", header), (None, header),
    ):
        found, reason = user(peer, headers)
        assert found is None and reason, (peer, headers, found)
    # an IPv4 peer a dual-stack server reports as IPv6
    assert maestro_users.peer_address({"client": ("::ffff:10.0.3.2", 1234)}) == ipaddress.ip_address("10.0.3.2")
    assert maestro_users.peer_address({"client": None}) is None
    assert maestro_users.peer_address({"client": ("not-an-address", 1)}) is None


@check("homes_folder_of_a_user")
def _():
    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        homes = Path(directory) / "homes"
        (homes / "alice" / "ai" / "maestro").mkdir(parents=True)
        (homes / "bob" / "ai").mkdir(parents=True)
        (homes / "bob" / "ai" / "maestro").write_text("a file")
        (homes / "mallory" / "ai").mkdir(parents=True)
        (homes / "mallory" / "ai" / "maestro").symlink_to(homes / "alice" / "ai" / "maestro")
        (homes / "trudy").symlink_to(homes / "alice")
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24",
        ))
        assert maestro_users.user_home(settings, "alice") == str(homes / "alice" / "ai" / "maestro")
        for user in ("bob", "mallory", "trudy", "carol"):
            assert maestro_users.user_home(settings, user) is None, user
        assert not (homes / "carol").exists(), "the check created carol's home"


def asgi_call(app, scope, body=b""):
    """Run one ASGI request; returns the messages the app sent."""
    import asyncio

    sent = []
    received = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return received.pop(0) if received else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent


# the prefix of upstream's router of the clip import, services/web_media_routes.py
CLIP_ROUTE = "/api/v1/editor/media/from-url"


def scoped_app(record):
    """A FastAPI application with every reviewed route of maestro_routes, served by the endpoint record, in the
    order upstream serves them: its routes, GET /api/v1/unreviewed, which no review lists, then the mounts
    /classic and /, served by an ASGI application that calls record as well. The routes of the clip import
    come from a router with a prefix inside a router of include_router, as upstream includes its routers."""
    import maestro_routes
    from fastapi import APIRouter, FastAPI, Request

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    clips = APIRouter(prefix=CLIP_ROUTE)
    for key in maestro_routes.ROUTES:
        method, path = key.split(" ", 1)
        if method == "MOUNT":
            continue
        if path.startswith(CLIP_ROUTE):
            clips.add_api_route(path[len(CLIP_ROUTE):], record, methods=[method])
        else:
            app.add_api_route(path, record, methods=[method])
    services = APIRouter()
    services.include_router(clips)
    app.include_router(services)
    app.add_api_route("/api/v1/unreviewed", record, methods=["GET"])

    async def mounted(scope, receive, send):
        response = await record(Request(scope, receive))
        await response(scope, receive, send)

    app.mount("/classic", mounted)
    app.mount("/", mounted)
    return app


@check("homes_scope_gives_each_request_its_user_or_403")
def _():
    import maestro_users
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from services.agent_access.backend import is_restricted_agent
    from services.agent_access.context import principal_context

    with tempfile.TemporaryDirectory() as directory:
        homes = Path(os.path.realpath(directory))
        (homes / "alice" / "ai" / "maestro").mkdir(parents=True)
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24", MAESTRO_NETWORK_USERS="10.0.3.0/28=alice",
        ))
        (homes / "trudy" / "ai" / "maestro").mkdir(parents=True)
        (homes / "trudy" / "ai" / "maestro" / ".maestro").symlink_to(homes / "alice" / "ai" / "maestro")
        seen = []

        async def record(request: Request):
            body = await request.body()
            seen.append((maestro_users.current_user.get(), maestro_users.current_home.get(), principal_context.get(),
                         maestro_users.current_state.get(), body, maestro_users.current_requested.get()))
            if request.query_params.get("cache") == "unset":
                return JSONResponse({"ok": True})
            # as upstream's editor_media_cache answers
            return JSONResponse({"ok": True}, headers={"Cache-Control": "public, max-age=86400, immutable"})

        scope_app = maestro_users.UserScope(scoped_app(record), settings, log=lambda *args, **kwargs: None)

        def call(peer, path="/api/v1/outputs", method="GET", headers=(), query=b"", root_path="", body=b""):
            seen.clear()
            return asgi_call(scope_app, {"type": "http", "method": method, "path": root_path + path,
                                         "root_path": root_path, "query_string": query, "headers": list(headers),
                                         "client": (peer, 1234) if peer else None}, body)

        def request(*arguments, **options):
            sent = call(*arguments, **options)
            return sent[0]["status"], (json.loads(sent[1]["body"]) if sent[0]["status"] in (403, 413) else None)

        alice = [(b"x-authentik-username", b"alice")]
        assert request("10.0.1.7", headers=alice)[0] == 200
        user, home, principal, state, _body, _requested = seen[0]
        assert (user, home) == ("alice", str(homes / "alice" / "ai" / "maestro")), seen
        assert principal.id == "user:alice" and is_restricted_agent(principal), principal
        # the folder of his uploads and settings, created in his Maestro folder
        assert state == str(homes / "alice" / "ai" / "maestro" / ".maestro") and os.path.isdir(state), state
        # the request leaves no user behind
        assert maestro_users.current_home.get() is None and principal_context.get() is None
        assert maestro_users.current_state.get() is None
        assert request("10.0.3.2", headers=[(b"x-authentik-username", b"bob")])[0] == 200 and seen[0][0] == "alice"
        # behind a proxy that strips a prefix, the route is what follows it
        assert request("10.0.1.7", headers=alice, root_path="/maestro")[0] == 200
        for case in (
            {"peer": "10.0.2.7", "headers": alice},
            {"peer": None, "headers": alice},
            {"peer": "10.0.1.7", "headers": [(b"x-authentik-username", b"carol")]},
            {"peer": "10.0.1.7", "headers": alice, "path": "/classic/"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/classic"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/worlds/abc/save", "method": "POST"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/worlds"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/./worlds"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/llm/stream-status"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/character-transfers/j1"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/characters", "method": "POST"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/recipes/r1", "method": "DELETE"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/classic/", "root_path": "/maestro"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/comfyui/status"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/music-training/projects"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/music-styles/import", "method": "POST"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/system-config", "method": "PUT"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/system-detect/apply", "method": "POST"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/notifications/push/subscribe", "method": "DELETE"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/remote-access/tailscale/enable", "method": "POST"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/loras/display-name", "method": "PUT"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/civitai/download", "method": "POST"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/models/wan", "method": "DELETE"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/system/release-model", "method": "POST"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/downloads/cancel", "method": "POST"},
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/agent-access/owner-login", "method": "POST"},
            # a route of upstream no review lists
            {"peer": "10.0.1.7", "headers": alice, "path": "/api/v1/unreviewed"},
            # a route of an included router that is switched off
            {"peer": "10.0.1.7", "headers": alice, "path": f"{CLIP_ROUTE}/clip/character", "method": "POST"},
            # trudy's .maestro is a link into alice's folder
            {"peer": "10.0.1.7", "headers": [(b"x-authentik-username", b"trudy")]},
        ):
            status, body = request(**case)
            assert status == 403 and body["detail"].startswith("Access refused: "), (case, status, body)
            assert not seen, f"{case} reached the application"
        # a route of APIRouter.frontend of FastAPI 0.137 and later, which serves where no other route matches
        from fastapi import FastAPI

        with tempfile.TemporaryDirectory() as built:
            Path(built, "index.html").write_text("<p>frontend</p>")
            front = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
            front.router.frontend("/front", directory=built)
            sent = asgi_call(maestro_users.UserScope(front, settings, log=lambda *args, **kwargs: None),
                             {"type": "http", "method": "GET", "path": "/front/index.html", "root_path": "",
                              "query_string": b"", "headers": alice, "client": ("10.0.1.7", 1234)})
        assert sent[0]["status"] == 403 and b"frontend route" in sent[1]["body"], sent
        # reading the shared libraries, his own uploads, the models and his acceptance of terms pass, and
        # so do the Load of the language model, the guide of a checkpoint and the cleanup of duplicate
        # models, which their routes check themselves
        for path, method, query in (("/api/v1/characters", "GET", b""), ("/api/v1/recipes", "GET", b""),
                                    ("/api/v1/music-styles", "GET", b""), ("/api/v1/outputs", "GET", b"workspace=__uploads__"),
                                    ("/api/v1/models", "GET", b""), ("/api/v1/system-config", "GET", b""),
                                    ("/api/v1/models/ace_music_v1_flash/terms", "POST", b""),
                                    ("/api/v1/models/wan/download", "POST", b""), ("/api/v1/llm/load", "POST", b""),
                                    ("/api/v1/llm/unload", "POST", b""),
                                    ("/api/v1/checkpoints/wan/generate-guide", "POST", b""),
                                    ("/api/v1/storage/duplicates/reclaim", "POST", b""),
                                    ("/api/v1/storage/duplicates/remove-linked", "POST", b""),
                                    # the routes of an included router, by the path they serve
                                    (CLIP_ROUTE, "POST", b""), (f"{CLIP_ROUTE}/clip/preview", "GET", b""),
                                    (f"{CLIP_ROUTE}/clip", "DELETE", b"")):
            assert request("10.0.1.7", headers=alice, path=path, method=method, query=query)[0] == 200, path
        # an upstream answer that a shared cache would keep for every user is private
        sent = call("10.0.1.7", headers=alice)
        assert dict(sent[0]["headers"])[b"cache-control"] == b"private, max-age=86400, immutable", sent[0]
        sent = call("10.0.1.7", headers=alice, query=b"cache=unset")
        assert dict(sent[0]["headers"])[b"cache-control"] == b"private", sent[0]
        # the paths a request names, in its query and in its JSON or form body, which the application
        # still reads whole
        own = str(homes / "alice" / "ai" / "maestro" / "clip.mp4")
        json_type = alice + [(b"content-type", b"application/json")]
        body = json.dumps({"video_path": own, "items": [{"image": "a/b.png"}], "prompt": "a cat",
                           "url": "http://example.com/x"}).encode()
        assert request("10.0.1.7", path="/api/v1/viggle/source-info", method="POST", headers=json_type,
                       query=b"path=%2Fetc%2Fhostname&n=1", body=body)[0] == 200
        read, requested = seen[0][4], seen[0][5]
        assert read == body, read
        assert {own, "a/b.png", os.path.join(os.getcwd(), "a/b.png"), "/etc/hostname"} <= requested, requested
        assert not {"a cat", "http://example.com/x", "1"} & requested, requested
        assert maestro_users.current_requested.get() == frozenset()
        # the end of the URL path, as /api/v1/file/{filename:path} takes it
        assert request("10.0.1.7", path=f"/api/v1/file/{own}", headers=alice)[0] == 200
        assert own in seen[0][5], seen[0][5]
        # the text fields of a multipart body; the file it uploads is not read for paths
        boundary = b"maestro-e2e"
        body = (b"--" + boundary + b"\r\nContent-Disposition: form-data; name=\"workspace\"\r\n\r\nown/folder\r\n"
                b"--" + boundary + b"\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n"
                b"Content-Type: image/png\r\n\r\n/queue/app/inside/the/upload\r\n--" + boundary + b"--\r\n")
        multipart = alice + [(b"content-type", b"multipart/form-data; boundary=" + boundary)]
        assert request("10.0.1.7", path="/api/v1/upload", method="POST", headers=multipart, body=body)[0] == 200
        read, requested = seen[0][4], seen[0][5]
        assert read == body, read
        assert {"own/folder", os.path.normpath(os.path.join(os.getcwd(), "own/folder"))} <= requested, requested
        assert "/queue/app/inside/the/upload" not in requested, requested
        # a path of another user's folder, of the queue directory or with .., in the URL path, the query, a JSON,
        # form or multipart body, refuses the request before it runs
        bob = str(homes / "bob" / "ai" / "maestro" / "clip.mp4")
        outpaint = {"path": "/api/v1/media-flow/outpaint", "method": "POST"}
        upload = body.replace(b"/queue/app/inside/the/upload", b"x" * maestro_users.MAX_SCANNED_BODY)
        for case in ({"path": f"/api/v1/file/{bob}"},
                     {"path": "/api/v1/viggle/source-info", "method": "POST", "query": b"path=%2Fqueue%2Fapp%2Fwgp_config.json"},
                     {"path": "/api/v1/viggle/source-info", "method": "POST", "query": b"%2Fqueue%2Fapp%2Fwgp_config.json="},
                     {**outpaint, "headers": json_type, "body": json.dumps({"files": [bob]}).encode()},
                     {**outpaint, "headers": json_type,
                      "body": json.dumps({"files": ["../../../bob/ai/maestro/clip.mp4"]}).encode()},
                     {**outpaint, "headers": json_type, "body": json.dumps({"files": [".."]}).encode()},
                     {**outpaint, "headers": json_type, "body": json.dumps({bob: 1}).encode()},
                     {**outpaint, "headers": json_type, "body": json.dumps({"files": [bob + "\0.png"]}).encode()},
                     {**outpaint, "headers": json_type, "body": json.dumps({"x": [[[[[[{"files": [bob]}]]]]]]}).encode()},
                     # the routes read the body with request.json() whatever its Content-Type says
                     {**outpaint, "headers": alice + [(b"content-type", b"text/plain")],
                      "body": json.dumps({"files": [bob]}).encode()},
                     {**outpaint, "body": json.dumps({"files": [bob]}).encode()},
                     {**outpaint, "headers": json_type, "body": b"\xef\xbb\xbf" + json.dumps({"files": [bob]}).encode()},
                     {**outpaint, "headers": json_type, "body": json.dumps({"files": [bob]}).encode("utf-16")},
                     {"path": "/api/v1/viggle/source-info", "method": "POST",
                      "headers": alice + [(b"content-type", b"application/x-www-form-urlencoded")],
                      "body": b"video_path=%2Fqueue%2Fmodel.safetensors"},
                     {"path": "/api/v1/upload", "method": "POST", "headers": multipart,
                      "body": body.replace(b"own/folder", b"x/../../../../bob")},
                     # an upload too large to hold in memory still has its text fields read
                     {"path": "/api/v1/upload", "method": "POST", "headers": multipart,
                      "body": upload.replace(b"own/folder", bob.encode())}):
            status, answer = request("10.0.1.7", **{"headers": alice, **case})
            assert status == 403 and "outside your Maestro folder" in answer["detail"], (case, status, answer)
            assert not seen, f"{case} reached the application"
        # a descriptor, device or file of the process names whatever it has open when native code opens it, also
        # through a link in her folder; a protocol other than http and https opens what FFmpeg reads with it
        (homes / "alice" / "ai" / "maestro" / "fd-link").symlink_to("/proc/self/fd/3")
        for value, detail in (("/proc/self/fd/3", "/proc, /dev or /sys"), ("/dev/fd/3", "/proc, /dev or /sys"),
                              ("/proc/thread-self/fd/3", "/proc, /dev or /sys"),
                              (f"/proc/{os.getpid()}/fd/3", "/proc, /dev or /sys"),
                              ("/sys/kernel/notes", "/proc, /dev or /sys"),
                              (str(homes / "alice" / "ai" / "maestro" / "fd-link"), "/proc, /dev or /sys"),
                              ("file:" + bob, "protocol file"), ("file://" + bob, "protocol file"),
                              ("concat:" + own + "|" + bob, "protocol concat"), ("concat:a.mp4|b.mp4", "protocol concat"),
                              ("subfile,,start,0,end,0,,:" + bob, "protocol subfile"), ("fd:3", "protocol fd"),
                              ("ftp://example.com/clip.mp4", "protocol ftp")):
            status, answer = request("10.0.1.7", **{**outpaint, "headers": json_type,
                                                    "body": json.dumps({"files": [value]}).encode()})
            assert status == 403 and answer["detail"].startswith("Access refused: ") and detail in answer["detail"], (
                value, status, answer)
            assert not seen, f"{value} reached the application"
        # a text with a colon and a slash, and a web link, pass
        assert request("10.0.1.7", **{**outpaint, "headers": json_type, "body": json.dumps(
            {"files": [own], "prompt": "Style: noir/dark", "url": "https://example.com/clip.mp4"}).encode()})[0] == 200
        # a body that is too large, holds too many strings or nests too deep to read for paths is refused, and so
        # is a multipart body its parser cannot read; an upload larger than that passes whole
        for case, detail in (
                ({"headers": json_type, "body": b"{" + b" " * maestro_users.MAX_SCANNED_BODY + b"}"}, "MiB"),
                ({"headers": alice + [(b"content-type", b"text/plain")], "body": b"x" * (maestro_users.MAX_SCANNED_BODY + 1)},
                 "MiB"),
                ({"headers": json_type,
                  "body": json.dumps([f"a/{index}" for index in range(maestro_users.MAX_SCANNED_STRINGS + 1)]).encode()},
                 "paths"),
                ({"headers": json_type,
                  "body": b"[" * (maestro_users.MAX_SCANNED_DEPTH + 2) + b"]" * (maestro_users.MAX_SCANNED_DEPTH + 2)},
                 "levels"),
                ({"headers": multipart, "body": b"no multipart body"}, "multipart"),
                # a large JSON body that only its Content-Type calls an upload, which request.json() reads
                ({"headers": alice + [(b"content-type", b"Multipart/Form-Data ; boundary=x")],
                  "body": json.dumps({"files": [bob], "pad": " " * maestro_users.MAX_SCANNED_BODY}).encode()}, "")):
            status, answer = request("10.0.1.7", **{**outpaint, **case})
            assert status == 413 and detail in answer["detail"] and not seen, (status, answer)
        assert request("10.0.1.7", path="/api/v1/upload", method="POST", headers=multipart, body=upload)[0] == 200
        assert seen[0][4] == upload
        # the HEALTHCHECK of the image, from inside the container, without a user
        assert request("127.0.0.1", path="/")[0] == 200 and seen[0][:4] == (None, None, None, None)
        assert request("127.0.0.1", path="/api/v1/outputs")[0] == 403
        assert request("127.0.0.1", path="/", method="POST")[0] == 403
        # an application without routes to check serves no user
        bare = maestro_users.UserScope(lambda scope, receive, send: None, settings, log=lambda *args, **kwargs: None)
        sent = asgi_call(bare, {"type": "http", "method": "GET", "path": "/api/v1/outputs", "root_path": "",
                                "query_string": b"", "headers": alice, "client": ("10.0.1.7", 1)})
        assert sent[0]["status"] == 403 and b"no routes" in sent[1]["body"], sent
        # a websocket without a user is closed before it is accepted
        sent = asgi_call(scope_app, {"type": "websocket", "path": "/ws", "headers": [], "client": ("10.0.2.7", 1)})
        assert sent == [{"type": "websocket.close", "code": 1008}], sent
        # the lifespan of the server passes through
        lifespan = []

        async def lifespan_app(scope, receive, send):
            lifespan.append(scope["type"])

        asgi_call(maestro_users.UserScope(lifespan_app, settings), {"type": "lifespan"})
        assert lifespan == ["lifespan"]


def homes_tree(directory, *users):
    """homes below directory with the Maestro folder ai/maestro of each user; returns (homes, {user: folder})"""
    homes = Path(os.path.realpath(directory)) / "homes"
    folders = {}
    for user in users:
        folders[user] = homes / user / "ai" / "maestro"
        folders[user].mkdir(parents=True)
    return homes, folders


@contextlib.contextmanager
def as_user(user, home):
    """the context of a request of user with his Maestro folder home"""
    import maestro_users

    tokens = maestro_users.enter(user, str(home), maestro_users.user_state(str(home)))
    try:
        yield
    finally:
        maestro_users.leave(tokens)


def without_a_request(function, *arguments):
    """function, run outside the context of every request, as the deployment reads its own files"""
    return contextvars.Context().run(function, *arguments)


@check("homes_configuration_gives_each_user_his_own_settings")
def _():
    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        alice, bob = str(folders["alice"]), str(folders["bob"])
        defaults = {"save_path": "outputs", "image_save_path": "outputs", "video_profile": 4,
                    "services": {"openai_api_key": "key-of-the-deployment", "active_workspace": "default"}}
        config = maestro_users.UserConfig(json.loads(json.dumps(defaults)))
        assert config.get("save_path") == "outputs" and config["image_save_path"] == "outputs"
        with as_user("alice", alice):
            for key in ("save_path", "image_save_path", "audio_save_path"):
                assert config.get(key, "outputs") == alice and config.setdefault(key, "outputs") == alice, key
            assert config["video_profile"] == 4 and "video_profile" in config and "missing" not in config
            # a change inside a nested setting stays alice's
            config["services"]["openai_api_key"] = "key-of-alice"
            config.setdefault("services", {})["active_workspace"] = "project"
            config["ace_music_terms"] = "1"
            assert config.get("services")["openai_api_key"] == "key-of-alice"
            # an output folder inside her Maestro folder, relative or absolute, and none outside it
            config["save_path"] = "pictures"
            assert config["save_path"] == os.path.join(alice, "pictures")
            for outside in ("/tmp", "../../bob/ai/maestro", bob):
                try:
                    config["image_save_path"] = outside
                except ValueError as error:
                    assert "outside your Maestro folder" in str(error), error
                else:
                    raise AssertionError(f"alice's output folder {outside} was accepted")
            assert config.save_user() is True
            stored = Path(alice) / ".maestro" / "settings" / "wgp_config.json"
            # what alice changed, never a default, with no access for others
            assert json.loads(stored.read_text()) == {
                "services": {"openai_api_key": "key-of-alice", "active_workspace": "project"},
                "ace_music_terms": "1", "save_path": os.path.join(alice, "pictures")}, stored.read_text()
            assert stored.stat().st_mode & 0o607 == 0o600, oct(stored.stat().st_mode)
            # the file Maestro writes for everybody keeps the defaults
            assert json.loads(json.dumps(config)) == defaults
        with as_user("bob", bob):
            assert config["services"] == defaults["services"] and "ace_music_terms" not in config
            assert config["save_path"] == bob
            assert config.pop("ace_music_terms", "none") == "none"
            config.save_user()
            assert json.loads((Path(bob) / ".maestro" / "settings" / "wgp_config.json").read_text()) == {}
        assert dict(config) == defaults and config["services"]["openai_api_key"] == "key-of-the-deployment"
        # after a restart alice's settings come from her folder, over the defaults of that start
        restarted = maestro_users.UserConfig({**defaults, "services": {**defaults["services"], "llm_provider": "openai"}})
        with as_user("alice", alice):
            assert restarted["services"] == {"openai_api_key": "key-of-alice", "active_workspace": "project",
                                             "llm_provider": "openai"}, restarted["services"]
            assert restarted["ace_music_terms"] == "1" and restarted["save_path"] == os.path.join(alice, "pictures")
        assert not (homes / "carol").exists()


# launch.py's functions that bind_launch replaces, in the shape upstream gives them
FAKE_LAUNCH = r'''
import os, json, threading
active = ["default"]
persisted = []
ran = []

def _get_active_workspace():
    return wgp.server_config.get("services", {}).get("active_workspace", active[0])

def _workspace_dir(workspace=None):
    ws = workspace or _get_active_workspace()
    base = wgp.server_config.get("save_path", "outputs")
    if ws == "default":
        return base
    os.makedirs(os.path.join(base, ws), exist_ok=True)
    return os.path.join(base, ws)

def _persist_server_config():
    persisted.append(json.loads(json.dumps(wgp.server_config)))

def _persist_active_workspace(name, apply_save_paths=True):
    persisted.append(name)
    return _workspace_dir(name)

def _load_presets():
    return ["the presets of everybody"]

def _save_presets(presets):
    persisted.append(presets)

def _run_generation(job_id):
    ran.append((job_id, wgp.server_config.get("save_path"), _workspace_dir()))

def _run_editor_export(job_id):
    ran.append((job_id, "export"))

def _safe_join(base, name):
    path = os.path.realpath(os.path.join(base, name))
    return path if path.startswith(os.path.realpath(base) + os.sep) else None
'''


def fake_launch(wgp, owners):
    """a namespace of launch.py with FAKE_LAUNCH, an Agent Access backend of the job and pipeline owners
    (id: "user:<name>"), its jobs and its api"""
    import types

    from fastapi import FastAPI, Request
    from services.agent_access.context import principal_context

    api = FastAPI()
    api.post("/api/v1/jobs/queue/start")(lambda: {"upstream": True})
    api.delete("/api/v1/workspaces/{name}")(lambda name: {"upstream": name})
    api.post("/api/v1/models/ace_music_v1_flash/terms")(lambda: {"upstream": True})
    def cleanup(route):
        async def remove(request: Request):
            return {"upstream": route, "path": (await request.json())["path"]}

        return remove

    for route in ("reclaim", "remove-linked"):
        api.post(f"/api/v1/storage/duplicates/{route}")(cleanup(route))
    # upstream's list of duplicate model files, the rows namespace["duplicates"] holds
    api.get("/api/v1/storage/duplicates")(lambda: {
        "duplicates": namespace["duplicates"], "conflicts": namespace["duplicates"], "shared_via_link": 0,
        "total_reclaimable_bytes": sum(row["size_bytes"] for row in namespace["duplicates"])})
    registered = {}

    def owner(resource):
        return registered.get(resource) or owners.get(resource)

    backend = types.SimpleNamespace(
        journal=types.SimpleNamespace(max_entries=10_000, get_job_any=lambda job_id: None),
        jobs=types.SimpleNamespace(ownership_for=lambda job_id: {"principal_id": owner(job_id)}),
        resource_owner=lambda kind, resource: {"principal_id": owner(resource)} if owner(resource) else None,
        bind_pipeline_owner=lambda resource, principal_id: registered.__setitem__(resource, principal_id),
        can_access_job=lambda job_id, principal: principal is None or owner(job_id) == principal.id,
    )
    namespace = {
        "wgp": wgp, "api": api, "_agent_access_backend": backend, "principal_context": principal_context,
        "_jobs": {}, "snapshot_job": dict, "_active_gen_states": {},
        "_ACE_MUSIC_TERMS_KEY": "ace_music_terms", "_MODEL_VISIBILITY_CONFIG_KEY": "maestro_model_visibility",
        "_H3_WINDOW_OVERRIDES_CONFIG_KEY": "maestro_h3_window_overrides",
        "_STUDIO_PREFERENCES_CONFIG_KEY": "maestro_studio_preferences", "duplicates": [],
    }
    exec(FAKE_LAUNCH, namespace)
    return namespace


@check("homes_launch_works_in_the_folder_and_with_the_settings_of_the_user")
def _():
    import threading
    import types

    import maestro_users
    from fastapi import HTTPException, Request
    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        alice = folders["alice"]
        (alice / "link").symlink_to(folders["bob"])
        wgp = types.ModuleType("wgp")
        wgp.server_config = maestro_users.UserConfig({"save_path": str(homes / "queue-outputs"), "services": {}})
        namespace = fake_launch(wgp, {"job-of-alice": "user:alice", "job-of-bob": "user:bob", "job-of-nobody": None})
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        maestro_users.install_hooks(settings, directory, [namespace])
        maestro_users.bind_launch(namespace, wgp.server_config)
        assert namespace["_agent_access_backend"].journal.max_entries == sys.maxsize
        workspace_dir = namespace["_workspace_dir"]
        with as_user("alice", alice):
            assert workspace_dir() == str(alice)
            assert workspace_dir("project") == str(alice / "project") and (alice / "project").is_dir()
            for workspace in ("../../../bob/ai/maestro", "link", "/tmp"):
                try:
                    workspace_dir(workspace)
                except HTTPException as error:
                    assert error.status_code == 403, error
                else:
                    raise AssertionError(f"the workspace {workspace} outside alice's folder was accepted")
            # her active workspace and her presets are stored in her folder, not for everybody
            assert namespace["_persist_active_workspace"]("project") == str(alice / "project")
            assert workspace_dir() == str(alice / "project")
            namespace["_persist_server_config"]()
            namespace["_save_presets"]([{"id": "p1"}])
            assert namespace["_load_presets"]() == [{"id": "p1"}]
            assert namespace["persisted"] == [], namespace["persisted"]
            stored = json.loads((alice / ".maestro" / "settings" / "wgp_config.json").read_text())
            assert stored == {"services": {"active_workspace": "project"}}, stored
        assert not (folders["bob"] / "project").exists()
        with as_user("bob", folders["bob"]):
            assert workspace_dir() == str(folders["bob"]) and namespace["_load_presets"]() == []
        # without a user, as at the start, the stored folder and upstream's own functions
        assert workspace_dir() == str(homes / "queue-outputs")
        assert namespace["_load_presets"]() == ["the presets of everybody"]
        # a job runs in the folder and with the settings of its owner, whoever starts it
        for starter in (None, "bob"):
            namespace["ran"].clear()

            def start():
                worker = threading.Thread(target=namespace["_run_generation"], args=("job-of-alice",))
                worker.start()
                worker.join()

            if starter is None:
                start()
            else:
                with as_user(starter, folders[starter]):
                    start()
            assert namespace["ran"] == [("job-of-alice", str(alice), str(alice / "project"))], (starter, namespace["ran"])
        namespace["ran"].clear()
        namespace["_run_generation"]("job-of-nobody")
        assert namespace["ran"] == [("job-of-nobody", str(homes / "queue-outputs"), str(homes / "queue-outputs"))]
        # the routes of the Studio queue and of the ACE Music terms are replaced, and a refused
        # file access answers 403
        client = TestClient(namespace["api"])
        assert client.post("/api/v1/jobs/queue/start").json() == {"upstream": True}

        @namespace["api"].get("/refused")
        def refused():
            raise maestro_users.AccessRefused("a test")

        response = client.get("/refused")
        assert response.status_code == 403 and response.json() == {"detail": "Access refused: a test"}, response.text
        routes = {getattr(route, "path", ""): route.endpoint for route in namespace["api"].router.routes}
        assert [routes[path].__name__ for path in ("/api/v1/jobs/queue/start", "/api/v1/workspaces/{name}",
                                                   "/api/v1/models/ace_music_v1_flash/terms",
                                                   "/api/v1/storage/duplicates",
                                                   "/api/v1/storage/duplicates/reclaim",
                                                   "/api/v1/storage/duplicates/remove-linked")
                ] == ["start_studio_queue", "delete_workspace", "accept_ace_music_terms", "storage_duplicates",
                      "remove_duplicate", "remove_duplicate"]
        # the cleanup of duplicate models lists and removes a file of the requesting user's folder only;
        # bob's cleanup never reaches alice's files or the model files of the deployment
        import asyncio

        models = Path(directory) / "models"
        models.mkdir()
        (models / "model.safetensors").write_bytes(b"of the deployment")
        (alice / "model.safetensors").write_bytes(b"of alice")
        (folders["bob"] / "model.safetensors").write_bytes(b"of bob")
        rows = {name: {"primary_path": str(path / "model.safetensors"), "linked_path": str(models / "linked.safetensors"),
                       "size_bytes": size} for name, path, size in (("deployment", models, 7), ("alice", alice, 5),
                                                                     ("bob", folders["bob"], 3))}
        namespace["duplicates"] = list(rows.values())
        with as_user("bob", folders["bob"]):
            listed_rows = routes["/api/v1/storage/duplicates"]()
        assert listed_rows["duplicates"] == [rows["bob"]] and listed_rows["conflicts"] == [rows["bob"]], listed_rows
        assert listed_rows["total_reclaimable_bytes"] == 3, listed_rows
        # without a user, as at the start, upstream's list
        assert routes["/api/v1/storage/duplicates"]()["total_reclaimable_bytes"] == 15

        def cleanup(route, path):
            async def receive():
                return {"type": "http.request", "body": json.dumps({"path": path}).encode(), "more_body": False}

            request = Request({"type": "http", "method": "POST", "path": f"/api/v1/storage/duplicates/{route}",
                               "headers": [(b"content-type", b"application/json")], "query_string": b""}, receive)
            return asyncio.run(routes[f"/api/v1/storage/duplicates/{route}"](request))

        with as_user("bob", folders["bob"]):
            for route in ("reclaim", "remove-linked"):
                for path in (str(alice / "model.safetensors"), str(models / "model.safetensors"),
                             f"{folders['bob']}/../../../alice/ai/maestro/model.safetensors"):
                    try:
                        cleanup(route, path)
                    except HTTPException as error:
                        assert error.status_code == 403 and "outside your Maestro folder" in error.detail, error
                    else:
                        raise AssertionError(f"bob's {route} reached {path}")
                own = str(folders["bob"] / "model.safetensors")
                assert cleanup(route, own) == {"upstream": route, "path": own}
        assert (alice / "model.safetensors").read_bytes() == b"of alice"
        assert (models / "model.safetensors").read_bytes() == b"of the deployment"
        # a held job of alice does not block bob's delete of his workspace; his own does
        delete_workspace = routes["/api/v1/workspaces/{name}"]
        namespace["_jobs"]["job-of-alice"] = {"status": "held"}
        with as_user("bob", folders["bob"]):
            workspace_dir("old")
            result = delete_workspace("old")
            assert result["dir_removed"] is True and not (folders["bob"] / "old").exists(), result
            workspace_dir("kept")
            namespace["_jobs"]["job-of-bob"] = {"status": "held"}
            try:
                delete_workspace("kept")
            except HTTPException as error:
                assert error.status_code == 409, error
            else:
                raise AssertionError("bob deleted a workspace while his own job was held")
        assert (folders["bob"] / "kept").is_dir()
        with as_user("alice", alice):
            try:
                delete_workspace("kept")
            except HTTPException as error:
                assert error.status_code == 404, error
            else:
                raise AssertionError("alice deleted a workspace of bob")
        assert (folders["bob"] / "kept").is_dir()
        # a user's file sets his own settings only, never one of the machine
        carol = homes / "carol" / "ai" / "maestro"
        (carol / ".maestro" / "settings").mkdir(parents=True)
        (carol / ".maestro" / "settings" / "wgp_config.json").write_text(json.dumps(
            {"attention_mode": "of carol", "services": {"llm_provider": "openai"}, "maestro_model_visibility": {"a": 1}}))
        wgp.server_config["attention_mode"] = "of the deployment"
        with as_user("carol", carol):
            assert wgp.server_config["attention_mode"] == "of the deployment"
            assert wgp.server_config["services"] == {"llm_provider": "openai"}
            assert wgp.server_config["maestro_model_visibility"] == {"a": 1}


@check("homes_a_key_of_the_deployment_goes_to_its_server_only")
def _():
    import maestro_users
    import services.llm_service as llm_service

    original = llm_service.provider_api_key
    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        config = maestro_users.UserConfig({"services": {
            "llm_provider": "openai", "openai_api_key": "key-of-the-deployment",
            "llm_remote_url": "http://llm.deployment:4000", "llm_remote_api_key": "remote-key-of-the-deployment"}})
        try:
            maestro_users.bind_llm(llm_service, config)
            key = llm_service.provider_api_key
            assert key("openai", config["services"]) == "key-of-the-deployment"
            with as_user("alice", folders["alice"]):
                services = config["services"]
                # with the servers of the deployment, its keys
                assert key("openai", services) == "key-of-the-deployment"
                assert key("remote", services) == "remote-key-of-the-deployment"
                # with a server of her own, never a key of the deployment, only her own
                services["llm_openai_base_url"] = "http://alice.example"
                services["llm_remote_url"] = "http://alice.example:4000"
                assert key("openai", services) == "" and key("remote", services) == ""
                services["openai_api_key"] = "key-of-alice"
                assert key("openai", services) == "key-of-alice" and key("anthropic", services) == ""
            with as_user("bob", folders["bob"]):
                assert key("openai", config["services"]) == "key-of-the-deployment"
        finally:
            llm_service.provider_api_key = original


@check("homes_load_and_the_model_guide_refuse_the_key_of_the_deployment_for_a_server_of_the_user")
def _():
    import asyncio
    import types

    import maestro_users
    import services.llm_service as real_llm_service
    from fastapi import FastAPI, HTTPException, Request

    # a copy of the module, so the model gate bind_llm installs leaves the real one as it is
    llm_service = types.SimpleNamespace(**vars(real_llm_service))
    original = llm_service.provider_api_key
    loaded = []
    api = FastAPI()

    # upstream's Load and guide, as they read the server and the key
    @api.post("/api/v1/llm/load")
    async def llm_load(request: Request):
        body = await request.json()
        services = config.get("services", {})
        provider = body.get("provider", services.get("llm_provider", "local"))
        url = body.get("remote_url", llm_service.provider_base_url(provider, services))
        loaded.append((url, llm_service.provider_api_key(provider, services)))
        return {"status": "ok"}

    @api.post("/api/v1/checkpoints/{model_type}/generate-guide")
    async def generate_checkpoint_guide(model_type: str, request: Request):
        services = config.get("services", {})
        loaded.append((llm_service.provider_base_url("remote", services), llm_service.provider_api_key("remote", services)))
        return {"guide": model_type}

    api.get("/api/v1/llm/status")(lambda: {"loaded": False})

    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice")
        config = maestro_users.UserConfig({"services": {
            "llm_provider": "remote", "llm_remote_url": "http://llm.deployment:4000",
            "llm_remote_api_key": "remote-key-of-the-deployment"}})
        try:
            # without the loader of a user's own model the start stops, before it changes a route
            try:
                maestro_users.bind_llm(llm_service, config, {"api": api, "enhancement_settings": lambda services: services})
            except RuntimeError as error:
                assert "_ensure_llm_loaded" in str(error), error
            else:
                raise AssertionError("bind_llm bound launch.py without _ensure_llm_loaded")
            assert llm_service.provider_api_key is original
            maestro_users.bind_llm(llm_service, config, {"api": api, "enhancement_settings": lambda services: services,
                                                         "_ensure_llm_loaded": lambda: None})
            routes = {getattr(route, "path", ""): route.endpoint for route in api.router.routes}

            def call(path, body, *arguments):
                async def receive():
                    return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

                request = Request({"type": "http", "method": "POST", "path": path, "query_string": b"",
                                   "headers": [(b"content-type", b"application/json")]}, receive)
                loaded.clear()
                try:
                    asyncio.run(routes[path](*arguments, request))
                except HTTPException as error:
                    assert error.status_code == 403 and "API key of the deployment" in error.detail, error
                    return error.detail
                return loaded[0]

            load, guide = "/api/v1/llm/load", "/api/v1/checkpoints/{model_type}/generate-guide"
            with as_user("alice", folders["alice"]):
                # the server of the deployment gets its key
                deployment = ("http://llm.deployment:4000", "remote-key-of-the-deployment")
                assert call(load, {"provider": "remote"}) == deployment
                assert call(load, {"provider": "remote", "remote_url": "http://llm.deployment:4000/v1/"}) == (
                    "http://llm.deployment:4000/v1/", "remote-key-of-the-deployment")
                assert call(guide, {}, "wan") == deployment
                # a server alice names, in the request or in her settings, with the key of the deployment: 403
                refused = call(load, {"provider": "remote", "remote_url": "http://alice.example:4000"})
                assert "http://alice.example:4000" in refused, refused
                config["services"]["llm_remote_url"] = "http://alice.example:4000"
                assert "http://alice.example:4000" in call(load, {"provider": "remote"})
                assert "http://alice.example:4000" in call(guide, {}, "wan")
                # with her own key, her server
                config["services"]["llm_remote_api_key"] = "key-of-alice"
                assert call(load, {"provider": "remote"}) == ("http://alice.example:4000", "key-of-alice")
                assert call(guide, {}, "wan") == ("http://alice.example:4000", "key-of-alice")
            # without a user, as at the start, upstream decides
            assert call(load, {"provider": "remote", "remote_url": "http://other.example"}) == (
                "http://other.example", "remote-key-of-the-deployment")
        finally:
            llm_service.provider_api_key = original


@check("homes_a_request_of_a_user_to_the_language_model_goes_to_a_server_he_may_send_to")
def _():
    # upstream keeps one loaded model for the process; a stand-in of llm_service
    # with the gate of app/maestro_model_gate.py records the server and the key
    # each request is sent with
    import contextlib
    import threading
    from types import SimpleNamespace

    import maestro_model_gate
    import maestro_users
    import services.llm_service as llm_service
    from fastapi import FastAPI

    sent = []

    def load_model(model_id="", device="cpu", force_reload=False, provider="local", remote_url="", api_key="",
                   *, mtp_acceleration=False):
        if provider in ("remote", "openai"):
            remote_url = llm_service._openai_compatible_server_url(provider, remote_url)
        service._provider, service._remote_url, service._api_key, service._model_id = provider, remote_url, api_key, model_id

    def generate(prompt):
        sent.append((prompt, service._remote_url, service._api_key))
        return "text"

    service = SimpleNamespace(
        generate=generate, generate_streaming=generate, load_model=load_model, unload_model=lambda: None,
        keep_loaded=contextlib.nullcontext, _lock=threading.RLock(), _process=None, is_loaded=lambda: True,
        DEFAULT_HF_REPO="default", MODEL_REGISTRY={}, _model_id="", _device="cpu",
        local_model_device=lambda repo, device: device, _runtime_details={}, _mtp_acceleration=False,
        _provider="local", _remote_url="", _api_key="",
        _openai_compatible_server_url=llm_service._openai_compatible_server_url,
        provider_api_key=llm_service.provider_api_key, provider_base_url=llm_service.provider_base_url,
    )
    maestro_model_gate.install(service)
    api = FastAPI()
    api.post("/api/v1/llm/load")(lambda: {"upstream": True})
    api.post("/api/v1/checkpoints/{model_type}/generate-guide")(lambda model_type: {"upstream": model_type})
    # upstream's status, as llm_service.get_status answers it
    api.get("/api/v1/llm/status")(lambda: {"loaded": True, "model_id": service._model_id, "device": service._device,
                                           "provider": service._provider, "mtp_acceleration": False, "vision": True})
    deployment = ("http://llm.deployment:4000", "remote-key-of-the-deployment")
    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice", "bob", "carol")
        for user, services in (("alice", {"llm_remote_url": "http://llm.alice:4000", "llm_remote_api_key": "key-of-alice"}),
                               ("carol", {"llm_remote_url": "http://llm.carol:4000"})):
            (folders[user] / ".maestro" / "settings").mkdir(parents=True)
            (folders[user] / ".maestro" / "settings" / "wgp_config.json").write_text(json.dumps(
                {"services": {"llm_provider": "remote", "llm_model_id": "m", **services}}))
        config = maestro_users.UserConfig({"services": {
            "llm_provider": "remote", "llm_model_id": "m", "llm_remote_url": deployment[0],
            "llm_remote_api_key": deployment[1]}})

        def ensure_llm_loaded(model_id=None, device=None):
            # upstream's _ensure_llm_loaded: the model of the settings of the request
            services = config.get("services", {})
            provider = services.get("llm_provider", "local")
            service.load_model(model_id=model_id or services.get("llm_model_id", ""), provider=provider,
                               remote_url=service.provider_base_url(provider, services),
                               api_key=service.provider_api_key(provider, services))

        maestro_users.bind_llm(service, config, {"api": api, "enhancement_settings": lambda services: services,
                                                 "_ensure_llm_loaded": ensure_llm_loaded})
        status = next(route.endpoint for route in api.router.routes if getattr(route, "path", "") == "/api/v1/llm/status")
        hidden = {"loaded": True, "model_id": None, "device": None, "provider": None, "mtp_acceleration": False,
                  "vision": True}
        with as_user("alice", folders["alice"]):
            ensure_llm_loaded()
            service.generate("of alice")
            # the model she loaded is named to her
            assert status()["model_id"] == "m" and status()["provider"] == "remote", status()
        assert sent[-1] == ("of alice", "http://llm.alice:4000", "key-of-alice"), sent
        # bob learns only that a model is loaded
        with as_user("bob", folders["bob"]):
            assert status() == hidden, status()
        # bob's request never goes to alice's server with her key: his own model is loaded first
        with as_user("bob", folders["bob"]):
            service.generate("of bob")
            assert service.generate_streaming("streamed by bob") == "text"
        assert sent[-2:] == [("of bob", *deployment), ("streamed by bob", *deployment)], sent
        # the model bob's request loaded is named to him, no more to alice
        with as_user("bob", folders["bob"]):
            assert status()["model_id"] == "m", status()
        with as_user("alice", folders["alice"]):
            assert status() == hidden, status()
        # the server of the deployment with its key takes the request of every user
        with as_user("alice", folders["alice"]):
            service.generate("again of alice")
        assert sent[-1] == ("again of alice", *deployment), sent
        # carol's own server, which has no key of hers, gets none
        with as_user("carol", folders["carol"]):
            ensure_llm_loaded()
            service.generate("of carol")
        assert sent[-1] == ("of carol", "http://llm.carol:4000", ""), sent
        with as_user("bob", folders["bob"]):
            service.generate("again of bob")
        assert sent[-1] == ("again of bob", *deployment), sent
        # without a user, as at the start, the loaded model
        with as_user("carol", folders["carol"]):
            ensure_llm_loaded()
        service.generate("without a user")
        assert sent[-1] == ("without a user", "http://llm.carol:4000", ""), sent


@check("homes_paths_of_a_user_lie_in_his_folder")
def _():
    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice")
        alice = str(folders["alice"])
        app = Path(os.path.realpath(directory)) / "queue" / "app"
        app.mkdir(parents=True)
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        maestro_users.install_hooks(settings, str(app))
        state = f"{alice}/.maestro"
        expected = {
            ("uploads", "a.png"): f"{state}/uploads/a.png",
            ("uploads", "audio"): f"{state}/uploads/audio",
            ("uploads",): f"{state}/uploads",
            ("outputs", "b.png"): f"{alice}/b.png",
            ("settings", "llm_drafts"): f"{state}/settings/llm_drafts",
            ("settings", "editor_operations", "o.json"): f"{state}/settings/editor_operations/o.json",
            ("settings", "editor_auto_edit"): f"{state}/settings/editor_auto_edit",
            ("cache", "gallery-thumbnails", "t.jpg"): f"{state}/cache/gallery-thumbnails/t.jpg",
            ("cache", "source_audio_transcripts", "d.json"): f"{state}/cache/source_audio_transcripts/d.json",
            # the character library every user reads, and the rest of the app directory, stay
            ("uploads", "characters", "c.json"): f"{app}/uploads/characters/c.json",
            ("settings", "studio_queue"): f"{app}/settings/studio_queue",
            ("loras",): f"{app}/loras",
            ("uploadsx",): f"{app}/uploadsx",
        }
        cwd = os.getcwd()
        os.chdir(app)
        try:
            with as_user("alice", alice):
                for parts, path in expected.items():
                    assert os.path.join(str(app), *parts) == path, (parts, os.path.join(str(app), *parts))
                    assert str(Path(app).joinpath(*parts)) == path, (parts, Path(app).joinpath(*parts))
                    # joined in steps, as upstream builds Path.cwd() / "uploads" / "characters"
                    stepped = Path.cwd()
                    for part in parts:
                        stepped = stepped / part
                    assert str(stepped) == path, (parts, stepped)
                    joined = str(app)
                    for part in parts:
                        joined = os.path.join(joined, part)
                    assert joined == path, (parts, joined)
                assert os.path.abspath("uploads/r.png") == f"{state}/uploads/r.png"
                assert os.path.join(os.getcwd(), "uploads") == f"{state}/uploads"
            # without a user every path stays
            assert os.path.join(str(app), "uploads", "a.png") == f"{app}/uploads/a.png"
            assert str(Path(app) / "uploads" / "a.png") == f"{app}/uploads/a.png"
        finally:
            os.chdir(cwd)


@check("homes_audit_refuses_the_files_of_another_user")
def _():
    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        alice, bob = folders["alice"], folders["bob"]
        (bob / "secret.png").write_bytes(b"bob")
        (alice / "own.png").write_bytes(b"alice")
        (alice / "escape.png").symlink_to(bob / "secret.png")
        # the kernel resolves into-bob before the .. after it: alice/into-bob/../x is bob/x
        (bob / "sub").mkdir()
        (alice / "into-bob").symlink_to(bob / "sub")
        beside_link = f"{alice}/into-bob/.."
        app = Path(os.path.realpath(directory)) / "queue" / "app"
        (app / "uploads" / "characters").mkdir(parents=True)
        (app / "uploads" / "earlier.png").write_bytes(b"without a user")
        (app / "uploads" / "characters" / "hero.json").write_text("{}")
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        maestro_users.install_hooks(settings, str(app))
        # built before alice's context, where the uploads of the app directory are hers
        earlier, hero = str(app / "uploads" / "earlier.png"), str(app / "uploads" / "characters" / "hero.json")
        refused = {
            "the file of bob": lambda: open(bob / "secret.png", "rb").read(),
            "a link out of alice's folder": lambda: open(alice / "escape.png", "rb").read(),
            "a write into bob's folder": lambda: open(bob / "planted.png", "wb").close(),
            "the list of bob's folder": lambda: os.listdir(bob),
            "the list of every home": lambda: os.listdir(homes),
            "a copy of bob's file": lambda: shutil.copyfile(bob / "secret.png", alice / "copy.png"),
            "a delete in bob's folder": lambda: os.remove(bob / "secret.png"),
            "an upload of the time without users": lambda: open(earlier, "rb").read(),
            "a program on bob's file": lambda: subprocess.run(["ffprobe", str(bob / "secret.png")], capture_output=True),
            "a folder beside the target of a link": lambda: os.mkdir(f"{beside_link}/planted"),
            "a rename beside the target of a link": lambda: os.rename(alice / "own.png", f"{beside_link}/moved.png"),
            "a replace beside the target of a link": lambda: os.replace(alice / "own.png", f"{beside_link}/moved.png"),
        }
        with as_user("alice", alice):
            for name, access in refused.items():
                try:
                    access()
                except maestro_users.AccessRefused as error:
                    assert str(error.strerror).startswith("Access refused: "), error
                else:
                    raise AssertionError(f"alice was given {name}")
            assert (alice / "own.png").read_bytes() == b"alice"
            (alice / "new.png").write_bytes(b"new")
            assert sorted(os.listdir(alice)) == [".maestro", "escape.png", "into-bob", "new.png", "own.png"]
            assert Path(hero).read_text() == "{}"
            # the image has no cat: Python prints her file, from a program in her folder
            (alice / "show.py").write_text("import sys\nprint(open(sys.argv[1]).read(), end='')\n")
            assert run(sys.executable, str(alice / "show.py"), str(alice / "own.png")) == "alice"
        assert (bob / "secret.png").read_bytes() == b"bob" and not (bob / "planted.png").exists()
        assert sorted(os.listdir(bob)) == ["secret.png", "sub"]
        assert not (alice / "copy.png").exists()
        # without a user, as Maestro at its start, nothing is refused
        assert (alice / "escape.png").read_bytes() == b"bob"


@check("homes_a_program_of_a_user_reaches_his_folder_only")
def _():
    import maestro_users

    # outside the temporary folder, which every program of a user changes
    with tempfile.TemporaryDirectory(dir="/state") as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        alice, bob = folders["alice"], folders["bob"]
        (bob / "secret.mp4").write_bytes(b"bob")
        (alice / "own.mp4").write_bytes(b"alice")
        queue = Path(os.path.realpath(directory)) / "queue"
        app = queue / "app"
        (app / "settings" / "agent-access").mkdir(parents=True)
        (app / "settings" / "agent-access" / "credentials.json").write_text("{}")
        (app / "wgp_config.json").write_text("{}")
        (app / "launch.py").write_text("# the code every user runs\n")
        (app / "uploads" / "characters").mkdir(parents=True)
        (app / "uploads" / "characters" / "c.png").write_text("a character every user reads")
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_QUEUE_DIR=str(queue), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        maestro_users.install_hooks(settings, str(app))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            abi = maestro_users.start_landlock(settings)
        # the test machines and the production host have ABI 4 or later, so the checks of the network below run
        assert abi >= maestro_users.LANDLOCK_NET_ABI, f"Landlock ABI {abi} restricts no network, the test needs 4"
        assert printed.getvalue() == f"[maestro-users] Landlock applied with ABI {abi}\n", printed.getvalue()
        print(f"Landlock ABI {abi} in this container, under the default seccomp profile of Docker", flush=True)
        # a kernel below ABI 3 stops the start with its own cause, never the hint of a Landlock switched off
        calls, original = maestro_users._hooks["landlock"], maestro_users.Landlock._call
        maestro_users._hooks["landlock"] = None
        maestro_users.Landlock._call = lambda self, name, number, *arguments: 2
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                maestro_users.start_landlock(settings)
        except maestro_users.LandlockUnavailable:
            pass
        else:
            raise AssertionError("Landlock started with ABI 2")
        finally:
            maestro_users.Landlock._call = original
            maestro_users._hooks["landlock"] = calls
        assert printed.getvalue().startswith("[maestro-users] Landlock cannot be applied: Landlock ABI 2 is below 3 "
                                             "(Linux 6.2)"), printed.getvalue()
        assert "lsm=" not in printed.getvalue(), printed.getvalue()
        # the temporary folder of the compilers in a folder a program of a user reads, such as /opt, or above one it
        # changes, such as the runtime of MAGI-2 in the app directory, stops the start
        machine_file = os.path.realpath(app / "cache" / "magi2")
        for compilers, expected in (
                ("/opt/maestro/home/tmp", "the temporary folder of the compilers /opt/maestro/home/tmp lies in the "
                                          "folder /opt, which a program of a user reads or changes"),
                (str(app / "cache"), f"the temporary folder of the compilers {os.path.realpath(app / 'cache')} holds "
                                     f"the folder {machine_file}, which a program of a user reads or changes")):
            original, maestro_users.COMPILER_TEMPORARY = maestro_users.COMPILER_TEMPORARY, compilers
            printed = io.StringIO()
            try:
                with contextlib.redirect_stdout(printed):
                    maestro_users.start_landlock(settings)
            except maestro_users.LandlockUnavailable:
                pass
            else:
                raise AssertionError(f"Maestro started with the temporary folder of the compilers {compilers}")
            finally:
                maestro_users.COMPILER_TEMPORARY = original
            assert expected in printed.getvalue(), printed.getvalue()
            assert printed.getvalue().startswith("[maestro-users] Landlock cannot be applied:"), printed.getvalue()
        # the path comes on stdin, so the audit hook does not see it among the arguments
        reader = ("import sys\npath, data = sys.stdin.read().split('\\n', 1)\ntry:\n"
                  "    if data:\n        open(path, 'w').write(data)\n    print(open(path).read(), end='')\n"
                  "except OSError as error:\n    print('errno', error.errno, end='')\n")

        def program(path, data=""):
            return subprocess.run([sys.executable, "-c", reader], input=f"{path}\n{data}", capture_output=True,
                                  text=True, check=True).stdout

        refused = f"errno {errno.EACCES}"
        with as_user("alice", alice):
            assert program(bob / "secret.mp4") == refused
            assert program(bob / "planted.mp4", "x") == refused
            assert program(app / "wgp_config.json") == refused
            assert program(app / "settings" / "agent-access" / "credentials.json") == refused
            assert program(queue / "outputs.mp4", "x") == refused
            assert program(app / "notes.txt", "x") == refused
            assert program(alice / "own.mp4") == "alice"
            assert program(alice / "new.mp4", "new") == "new"
            assert program(app / "launch.py") == "# the code every user runs\n"
            # the character library every user reads, which no program of a user changes
            assert program(app / "uploads" / "characters" / "c.png") == "a character every user reads"
            assert program(app / "uploads" / "characters" / "planted.png", "x") == refused
            assert program(app / "uploads" / "characters" / "c.png", "x") == refused
            # the caches of Triton and Inductor, whose compiled code Maestro's process loads for every user
            for variable in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                cache = Path(os.environ[variable])
                assert str(cache).startswith("/opt/maestro/home/"), f"{variable}={cache}"
                without_a_request(lambda: cache.mkdir(parents=True, exist_ok=True))
                assert program(cache / "planted.so", "x") == refused, variable
                assert not (cache / "planted.so").exists(), variable
            without_a_request(lambda: (app / "cache" / "triton").mkdir(parents=True, exist_ok=True))
            assert program(app / "cache" / "triton" / "planted.so", "x") == refused
            assert program(Path(tempfile.gettempdir()) / f"landlock-{os.getpid()}", "temporary") == "temporary"
            os.remove(Path(tempfile.gettempdir()) / f"landlock-{os.getpid()}")
            # a missing program fails in the parent, as without Landlock
            try:
                subprocess.run(["maestro-no-such-program"], capture_output=True)
            except FileNotFoundError:
                pass
            else:
                raise AssertionError("a missing program started")
        assert not (bob / "planted.mp4").exists() and not (app / "notes.txt").exists()
        # the child runs maestro-landlock-exec with the ruleset in pass_fds and the argv of the program, and no
        # Python code after the fork
        call = maestro_users.confined_call({"args": ["ffmpeg", "-version"], "pass_fds": (3,)}, 9)
        assert call["args"] == [maestro_users.LANDLOCK_EXEC, "9", shutil.which("ffmpeg"), "ffmpeg", "-version"], call
        assert call["pass_fds"] == (3, 9) and call["shell"] is False and "preexec_fn" not in call, call
        # a shell command as Popen builds it, with the executable in place of the shell
        call = maestro_users.confined_call({"args": "echo x", "shell": True, "executable": sys.executable}, 9)
        assert call["args"] == [maestro_users.LANDLOCK_EXEC, "9", sys.executable, sys.executable, "-c", "echo x"], call
        # Inductor's compile workers, torch's own code that writes those caches, start as Maestro's process runs
        import inspect

        import torch._inductor.compile_worker.subproc_pool as subproc_pool

        entry = os.path.join(os.path.dirname(subproc_pool.__file__), "__main__.py")
        assert "entry = os.path.join(os.path.dirname(__file__), \"__main__.py\")" in inspect.getsource(subproc_pool)
        assert "sys.executable,\n            entry," in inspect.getsource(subproc_pool), "torch starts its workers otherwise"
        assert maestro_users.compile_worker({"args": [sys.executable, entry, "--kind=fork"]})
        assert not maestro_users.compile_worker({"args": [sys.executable, "-c", "print()"]})
        assert not maestro_users.compile_worker({"args": [shutil.which("ffmpeg"), entry]})
        assert not maestro_users.compile_worker({"args": f"{sys.executable} {entry}", "shell": True})
        # the compilers of Triton and torch are recognized by the code that starts them, never by their arguments:
        # they write, in a temporary folder no program of a user changes, what Maestro's process loads
        import stat

        import triton.runtime.build as triton_build

        assert "triton/runtime/build.py" in maestro_users.bind_compilers()
        private = maestro_users.compiler_temporary()
        assert private == "/maestro-tmp" and stat.S_IMODE(os.stat(private).st_mode) == 0o700, private
        assert os.stat(private).st_uid == os.getuid(), os.stat(private)
        # a file a compiler leaves there, which a program of a user neither reads nor changes
        intermediate = Path(private) / "maestro-probe.s"
        intermediate.write_text("compiled")
        assert triton_build.tempfile.gettempdir() == private
        with triton_build.tempfile.TemporaryDirectory() as scratch:
            assert os.path.dirname(scratch) == private, scratch
        assert maestro_users.compiler_caller() is None
        starter = ("import subprocess, sys\ndef start(path, reader):\n    return subprocess.run([sys.executable, '-c', "
                   "reader], input=f'{path}\\nx', capture_output=True, text=True, check=True).stdout\n"
                   "def temporary(env):\n    return subprocess.run([sys.executable, '-c', 'import os\\nprint(*(os.environ."
                   "get(name) for name in (\"TMPDIR\", \"TMP\", \"TEMP\")))'], env=env, capture_output=True, text=True, "
                   "check=True).stdout.split()\n"
                   # as Inductor's _worker_task_halide runs the jobs it gets as partial(subprocess.check_call, …), in a
                   # thread of a pool
                   "def halide():\n    import concurrent.futures, functools\n    jobs = [functools.partial(subprocess."
                   "check_output, [sys.executable, '-c', 'import os\\nprint(os.environ.get(\"TMPDIR\"))'], text=True)]\n"
                   "    def task(jobs):\n        return [job() for job in jobs]\n    with concurrent.futures."
                   "ThreadPoolExecutor(1) as pool:\n        return pool.submit(task, jobs).result()[0].strip()\n")
        started = {}
        for name in ("triton/runtime/build.py", "torch/_inductor/compile_worker/subproc_pool.py",
                     "torch/_inductor/codecache.py"):
            module = importlib.import_module(name.removesuffix(".py").replace("/", "."))
            started[name] = {}
            exec(compile(starter, os.path.realpath(module.__file__), "exec"), started[name])
        for name, filename in (("shared", app / "services" / "qwen4_wangp.py"), ("other", "/elsewhere/starter.py")):
            started[name] = {}
            exec(compile(starter, str(filename), "exec"), started[name])
        # Inductor's Halide backend starts its compiler as the job of _worker_task_halide in codecache.py, so the
        # first frame that calls subprocess lies in codecache.py
        import inspect
        import uuid

        import torch._inductor.codecache as codecache

        halide_task = inspect.getsource(codecache._worker_task_halide)
        assert "for job in jobs" in halide_task and "job()" in halide_task, halide_task
        # without a user, a start of a compiler or of a shared server gets the private folder, and any other start
        # keeps the environment of Maestro
        assert started["triton/runtime/build.py"]["temporary"](None) == [private] * 3
        assert started["shared"]["temporary"](None) == [private] * 3
        assert started["torch/_inductor/codecache.py"]["halide"]() == private
        assert started["other"]["temporary"](None)[0] != private
        triton_cache = Path(os.environ["TRITON_CACHE_DIR"])
        with as_user("alice", alice):
            # in alice's job, a shared server and the Halide compiler get the private folder as well
            assert started["shared"]["temporary"](None) == [private] * 3
            assert started["torch/_inductor/codecache.py"]["halide"]() == private
            # the same program, started by Triton's build module, writes into Maestro's cache; started by other code,
            # or by Inductor's pool with other arguments than its compile workers, it does not
            assert started["triton/runtime/build.py"]["start"](triton_cache / "launcher.so", reader) == "x"
            assert program(triton_cache / "elsewhere.so", "x") == refused
            assert started["torch/_inductor/compile_worker/subproc_pool.py"]["start"](
                triton_cache / "pool.so", reader) == refused
            assert program(Path(private) / "swapped.so", "x") == refused
            assert program(intermediate) == refused
            assert program(intermediate, "x") == refused
            # a compiler start keeps its temporary files in the private folder, with Maestro's environment or its own,
            # also one with bytes keys
            temporary = started["triton/runtime/build.py"]["temporary"]
            assert temporary(None) == [private] * 3
            assert temporary({"PATH": os.environ["PATH"], "TMPDIR": "/tmp", "TEMP": "/tmp"}) == [private] * 3
            assert temporary({b"PATH": os.fsencode(os.environ["PATH"]), b"TMPDIR": b"/tmp"}) == [private] * 3
            # Triton builds a launcher with gcc in alice's job and loads it from its cache; CC records the temporary
            # folder gcc gets, where it writes its assembly, object and resource files
            recorder = Path(tempfile.mkdtemp(prefix="maestro-cc-"))
            compiler = recorder / "cc"
            compiler.write_text(f"#!{sys.executable}\nimport os, sys\nwith open({str(recorder / 'tmpdir')!r}, 'w') as "
                                "record:\n    record.write(' '.join(os.environ.get(name, '') for name in ('TMPDIR', "
                                f"'TMP', 'TEMP')))\nos.execv({shutil.which('gcc')!r}, ['gcc', *sys.argv[1:]])\n")
            compiler.chmod(0o755)
            os.environ["CC"] = str(compiler)
            # a name of its own per run, so the cache holds no launcher of that name from an earlier run
            probe = f"maestro_probe_{uuid.uuid4().hex}"
            try:
                before = set(triton_cache.rglob("*"))
                extension = (f'#include <Python.h>\nstatic struct PyModuleDef probe = {{PyModuleDef_HEAD_INIT, '
                             f'"{probe}", NULL, -1, NULL}};\nPyMODINIT_FUNC PyInit_{probe}(void) '
                             '{ return PyModule_Create(&probe); }\n')
                built = triton_build.compile_module_from_src(extension, probe)
            finally:
                del os.environ["CC"]
            assert built.__name__ == probe, built
            assert any(path.name.startswith(probe) for path in set(triton_cache.rglob("*")) - before)
            assert (recorder / "tmpdir").read_text() == " ".join([private] * 3)
        shutil.rmtree(recorder)
        assert intermediate.read_text() == "compiled"
        intermediate.unlink()
        assert not (triton_cache / "elsewhere.so").exists() and not (triton_cache / "pool.so").exists()
        os.remove(triton_cache / "launcher.so")
        # the network: a program of a user connects to 53, 80 and 443 and to the web clip relay of his own, never to
        # a local server such as SAM; Landlock refuses with EACCES, a port nobody listens to with ECONNREFUSED
        import gc
        import http.server
        import socket
        import types

        connector = ("import socket, sys\ns = socket.socket()\ntry:\n    s.connect(('127.0.0.1', int(sys.stdin.read())))\n"
                     "    print('connected', end='')\nexcept OSError as error:\n    print('errno', error.errno, end='')\n")

        def connect(port):
            return subprocess.run([sys.executable, "-c", connector], input=str(port), capture_output=True, text=True,
                                  check=True).stdout

        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen()
        relays = types.SimpleNamespace(ThreadingHTTPServer=http.server.ThreadingHTTPServer)
        maestro_users.bind_web_media_relay(relays)
        try:
            with as_user("alice", alice):
                relay = relays.ThreadingHTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
            try:
                port = relay.server_address[1]
                assert maestro_users.relay_ports(str(alice)) == {port}, maestro_users._relays
                with as_user("alice", alice):
                    assert connect(server.getsockname()[1]) == refused
                    assert connect(443) in ("connected", f"errno {errno.ECONNREFUSED}"), connect(443)
                    assert connect(port) == "connected"
                with as_user("bob", bob):
                    assert connect(port) == refused
            finally:
                relay.server_close()
            assert maestro_users.relay_ports(str(alice)) == set(), dict(maestro_users._relays)
            # a relay whose server thread failed to start, which upstream never closes: once its socket is closed or
            # the relay is gone, its port is no longer open to alice
            with as_user("alice", alice):
                relay = relays.ThreadingHTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
            relay.socket.close()
            assert maestro_users.relay_ports(str(alice)) == set(), dict(maestro_users._relays)
            with as_user("alice", alice):
                relay = relays.ThreadingHTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
            assert maestro_users.relay_ports(str(alice)) == {relay.server_address[1]}
            del relay
            gc.collect()
            assert maestro_users.relay_ports(str(alice)) == set(), dict(maestro_users._relays)
            # a proxy of the environment, with or without its port
            assert maestro_users.proxy_ports({"HTTPS_PROXY": "http://proxy:3128", "http_proxy": "proxy.example",
                                              "ALL_PROXY": "socks5h://proxy"}) == {3128, 80, 1080}
        finally:
            server.close()
        # without a user, as Maestro at its start, a program is not confined
        assert without_a_request(program, bob / "secret.mp4") == "bob"
    # the start stops where Landlock would let every program of a user reach the homes
    with tempfile.TemporaryDirectory() as directory:
        homes, _ = homes_tree(directory, "alice")
        queue = Path(directory) / "queue"
        (queue / "app").mkdir(parents=True)
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_QUEUE_DIR="/state", MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                maestro_users.start_landlock(settings)
        except RuntimeError as error:
            assert "overlap" in str(error), error
        else:
            raise AssertionError("Landlock started with the homes in the temporary folder")
        assert printed.getvalue().startswith("[maestro-users] Landlock cannot be applied: MAESTRO_HOMES "), printed.getvalue()


@check("homes_audit_refuses_the_files_maestro_keeps_for_everybody_and_paths_of_a_request_outside_the_folder")
def _():
    import builtins

    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice")
        alice = folders["alice"]
        queue = Path(os.path.realpath(directory)) / "queue"
        app = queue / "app"
        models = Path(os.path.realpath(directory)) / "models"
        (models / "wan").mkdir(parents=True)
        (models / "wan" / "model.safetensors").write_bytes(b"weights of the deployment")
        (app / "settings" / "agent-access" / "assets").mkdir(parents=True)
        (app / "settings" / "studio_queue").mkdir()
        (app / "services").mkdir()
        (app / "ckpts").symlink_to(models)
        (queue / "outputs").mkdir()
        (queue / "outputs" / "earlier.png").write_bytes(b"without a user")
        config = app / "wgp_config.json"
        config.write_text('{"services": {"openai_api_key": "key-of-the-deployment"}}')
        journal = app / "settings" / "agent-access" / "agent-access-journal.sqlite3"
        journal.write_bytes(b"the jobs of every user")
        (app / "settings" / "studio_queue" / "job-of-bob.json").write_text('{"prompt": "of bob"}')
        (app / "settings" / "web_push.json").write_text('{"vapid_private_key": "private"}')
        (app / "launch.py").write_text("# the code of the image\n")
        (alice / "notes.txt").write_text("notes of alice")
        (alice / "other.txt").write_text("other notes of alice")
        (alice / "config-link").symlink_to(config)
        # the module that keeps the Studio queue, and launch.py, as Maestro runs them from its app directory
        keeper, launch = {}, {}
        exec(compile("def save(path):\n    with open(path, 'w') as stream:\n        stream.write('{}')\n",
                     str(app / "services" / "studio_enhancement.py"), "exec"), keeper)
        exec(compile("def read(path):\n    with open(path) as stream:\n        return stream.read()\n",
                     str(app / "launch.py"), "exec"), launch)
        # a module of Agent Access that keeps its assets below settings/agent-access, as its own folder does
        assets = {}
        (app / "services" / "agent_access").mkdir()
        exec(compile("import os\ndef stage(path):\n    with open(path, 'wb') as stream:\n        stream.write(b'part')\n"
                     "    descriptor = os.open(os.path.dirname(path), os.O_RDONLY)\n    os.close(descriptor)\n",
                     str(app / "services" / "agent_access" / "assets.py"), "exec"), assets)
        # a key file of MAESTRO_<SETTING>_FILE, as a Docker secret
        secret = Path(os.path.realpath(directory)) / "secrets" / "llm_key"
        secret.parent.mkdir()
        secret.write_text("key-of-the-deployment")
        os.environ["MAESTRO_LLM_REMOTE_API_KEY_FILE"] = str(secret)
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24", MAESTRO_QUEUE_DIR=str(queue)))
        try:
            maestro_users.install_hooks(settings, str(app))
        finally:
            del os.environ["MAESTRO_LLM_REMOTE_API_KEY_FILE"]
        assert builtins.open is maestro_users._open and os.open is maestro_users._os_open
        paths = {name: str(path) for name, path in (
            ("config", config), ("journal", journal), ("queue", app / "settings" / "studio_queue" / "job-of-bob.json"),
            ("push", app / "settings" / "web_push.json"), ("earlier", queue / "outputs" / "earlier.png"),
            ("model", models / "wan" / "model.safetensors"), ("model link", app / "ckpts" / "wan" / "model.safetensors"))}

        def remove_relative(folder, name):
            descriptor = os.open(str(folder), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.remove(name, dir_fd=descriptor)
            finally:
                os.close(descriptor)

        refused = {
            "the configuration of the deployment": lambda: open(paths["config"]).read(),
            "the configuration by its name in the app directory": lambda: open("wgp_config.json").read(),
            "the configuration through ../": lambda: open(f"{alice}/../../../../queue/app/wgp_config.json").read(),
            "the configuration through a link": lambda: open(alice / "config-link").read(),
            "a temporary file of the configuration": lambda: open(app / ".wgp_config.json.tmp", "w").close(),
            "the journal": lambda: open(paths["journal"], "rb").read(),
            "the list of the Agent Access files": lambda: os.listdir(app / "settings" / "agent-access"),
            "a job of the Studio queue": lambda: open(paths["queue"]).read(),
            "a job of the Studio queue through launch.py": lambda: launch["read"](paths["queue"]),
            "the key of the push notifications": lambda: open(paths["push"]).read(),
            "an output without a user beside the app directory": lambda: open(paths["earlier"], "rb").read(),
            "a program on the configuration": lambda: subprocess.run(["ffprobe", "wgp_config.json"], cwd=str(app),
                                                                     capture_output=True),
            "a delete of the configuration by a bare name relative to the app directory":
                lambda: remove_relative(app, "wgp_config.json"),
            "a delete of a job of the Studio queue by a bare name":
                lambda: remove_relative(app / "settings" / "studio_queue", "job-of-bob.json"),
            "a key file of the deployment": lambda: open(secret).read(),
            "the environment of the process": lambda: open("/proc/self/environ", "rb").read(),
            "the environment of a thread": lambda: open("/proc/thread-self/environ", "rb").read(),
            "the Agent Access files through launch.py": lambda: launch["read"](str(app / "settings" / "agent-access"
                                                                                   / "assets" / "a.part")),
        }
        cwd = os.getcwd()
        os.chdir(app)
        try:
            with as_user("alice", alice):
                for name, access in refused.items():
                    try:
                        access()
                    except maestro_users.AccessRefused as error:
                        assert str(error.strerror).startswith("Access refused: "), error
                    else:
                        raise AssertionError(f"alice was given {name}")
                # the module that keeps the Studio queue writes it, every module of Agent Access its files;
                # the code and the models are read
                keeper["save"](str(app / "settings" / "studio_queue" / "job-of-alice.json"))
                assets["stage"](str(app / "settings" / "agent-access" / "assets" / "a.part"))
                assert launch["read"](str(app / "launch.py")) == "# the code of the image\n"
                assert open(paths["model link"], "rb").read() == b"weights of the deployment"
                # a write of hers anywhere else in the app directory, where another user would read it by the
                # same relative name; Maestro's files of every job, and a copy out of the app directory, pass
                for name, access in {
                    "a file in the app directory": lambda: open("notes.txt", "w").close(),
                    "a file in a folder of the app directory": lambda: open(app / "services" / "notes.txt", "w").close(),
                    "a folder in the app directory": lambda: os.mkdir(app / "own-folder"),
                    "a copy into the app directory": lambda: shutil.copyfile(alice / "notes.txt", app / "copy.txt"),
                    "a delete in the app directory": lambda: os.remove(app / "launch.py"),
                    # compiled code Maestro's process loads lies in its home, never in the app directory
                    "the cache of Triton in the app directory": lambda: os.makedirs(app / "cache" / "triton" / "kernel"),
                }.items():
                    try:
                        access()
                    except maestro_users.AccessRefused as error:
                        assert "app directory every user shares" in error.strerror, (name, error)
                    else:
                        raise AssertionError(f"alice was given {name}")
                for parts in (("settings", "performance_tuning.sqlite3"), ("settings", "performance_tuning.sqlite3-journal"),
                              ("settings", "wan_settings.json")):
                    app.joinpath(*parts[:-1]).mkdir(parents=True, exist_ok=True)
                    with open(app.joinpath(*parts), "w") as stream:
                        stream.write("of every job")
                os.makedirs(app / "cache" / "magi2" / "kernel", exist_ok=True)
                shutil.copyfile(app / "launch.py", alice / "launch-copy.py")
                # an argument of a program that is no file, such as a filter, is no write into the app directory
                maestro_users._audit("subprocess.Popen", ("ffmpeg", ["ffmpeg", "-i", str(alice / "clip.mp4"), "-vf",
                                                                     "scale=2:-2", str(alice / "out.mp4")], None, None))
                # a path the request names: her folder, and the models read; nothing else
                model_output = str(app / "ckpts" / "wan" / "output.safetensors")
                token = maestro_users.current_requested.set(frozenset({
                    "/etc/hostname", paths["model"], paths["model link"], str(alice / "notes.txt"), model_output,
                    str(alice / "clip.mp4")}))

                def program(*arguments):
                    # the audit event of subprocess.Popen: executable, args, cwd, env
                    maestro_users._audit("subprocess.Popen", (arguments[0], list(arguments), None, None))

                try:
                    assert open(alice / "notes.txt").read() == "notes of alice"
                    assert open(paths["model"], "rb").read() == b"weights of the deployment"
                    # a program reads a model as the input after -i, and every argument of ffprobe
                    program("ffmpeg", "-i", paths["model link"], str(alice / "clip.mp4"))
                    program("/usr/bin/ffprobe", "-v", "error", paths["model link"])
                    for name, access in {
                        "a file of the machine": lambda: open("/etc/hostname").read(),
                        "a program on a file of the machine": lambda: subprocess.run(["ffprobe", "/etc/hostname"],
                                                                                     capture_output=True),
                        "a write into the models": lambda: open(paths["model link"], "ab").close(),
                        "a delete in the models": lambda: os.remove(paths["model"]),
                        "a program output into the models": lambda: program("ffmpeg", "-i", str(alice / "notes.txt"),
                                                                            model_output),
                    }.items():
                        try:
                            access()
                        except maestro_users.AccessRefused:
                            pass
                        else:
                            raise AssertionError(f"the request of alice was given {name}")
                finally:
                    maestro_users.current_requested.reset(token)
                # a link swapped after the check: the opened file is not the file of the path any more
                swap = alice / "swap"
                swap.symlink_to(alice / "notes.txt")
                descriptor = os.open(str(swap), os.O_RDONLY)
                try:
                    assert maestro_users._opened(str(swap), descriptor) is None
                    os.remove(swap)
                    swap.symlink_to(alice / "other.txt")
                    assert "changed while it was opened" in maestro_users._opened(str(swap), descriptor)
                    os.remove(swap)
                    swap.symlink_to(config)
                    assert "link out of your Maestro folder" in maestro_users._opened(str(swap), descriptor)
                finally:
                    os.close(descriptor)
                # a write through a link swapped in after the check: the real paths as the check found them,
                # before the swap, are the paths themselves; the open follows no link and empties nothing
                (alice / "folder-link").symlink_to(app)
                checked_realpath = os.path.realpath
                os.path.realpath = os.path.abspath
                try:
                    for name, path in (("a link to the configuration", swap),
                                       ("a link to the app directory", alice / "folder-link" / "wgp_config.json")):
                        for mode in ("w", "a", "r+"):
                            try:
                                open(path, mode).close()
                            except maestro_users.AccessRefused as error:
                                assert "changed while it was opened" in error.strerror, error
                            else:
                                raise AssertionError(f"alice wrote with {mode} through {name}")
                        try:
                            os.close(os.open(str(path), os.O_WRONLY | os.O_TRUNC))
                        except maestro_users.AccessRefused as error:
                            assert "changed while it was opened" in error.strerror, error
                        else:
                            raise AssertionError(f"alice emptied a file through {name}")
                finally:
                    os.path.realpath = checked_realpath
                configuration = without_a_request(config.read_text)
                assert configuration.startswith('{"services"'), configuration
                # a link that leads to the configuration when the write resolves it and into her folder when
                # the path is checked: the real path that is opened is checked as well
                (alice / "turn").symlink_to(alice / "other.txt")
                answers = [str(config)]
                os.path.realpath = lambda path, **kwargs: answers.pop() if answers else checked_realpath(path, **kwargs)
                try:
                    maestro_users._write_open(str(alice / "turn"), os.O_WRONLY | os.O_TRUNC, 0o666)
                except maestro_users.AccessRefused as error:
                    assert "files Maestro keeps for every user" in error.strerror, error
                else:
                    raise AssertionError("alice emptied the configuration through a link turned after its resolution")
                finally:
                    os.path.realpath = checked_realpath
                configuration = without_a_request(config.read_text)
                assert configuration.startswith('{"services"'), configuration
                # her writes, also through a link inside her folder, and the delete of a tree whose
                # folders and files carry the names of Maestro's own
                (alice / "own-link").symlink_to(alice / "other.txt")
                with open(alice / "own-link", "w") as stream:
                    stream.write("rewritten")
                with open(alice / "own-link", "a") as stream:
                    stream.write(" and added")
                assert (alice / "other.txt").read_text() == "rewritten and added"
                descriptor = os.open(str(alice / "created.txt"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o660)
                os.write(descriptor, b"created")
                os.close(descriptor)
                assert (alice / "created.txt").read_bytes() == b"created"
                with open(alice / "created.txt", "w") as stream:
                    stream.write("new")
                assert (alice / "created.txt").read_text() == "new"
                for parts in (("tree", "uploads", "a.png"), ("tree", "settings", "agent-access", "b"),
                              ("tree", "wgp_config.json")):
                    (alice.joinpath(*parts[:-1])).mkdir(parents=True, exist_ok=True)
                    alice.joinpath(*parts).write_bytes(b"of alice")
                shutil.rmtree(alice / "tree")
                assert not (alice / "tree").exists()
                (alice / "uploads").mkdir()
                (alice / "uploads" / "wgp_config.json").write_text("{}")
                # bare names relative to a folder descriptor, as shutil.rmtree removes them
                for folder, name, remove in ((alice / "uploads", "wgp_config.json", os.remove),
                                             (alice, "uploads", os.rmdir)):
                    descriptor = os.open(str(folder), os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        remove(name, dir_fd=descriptor)
                    finally:
                        os.close(descriptor)
                assert not (alice / "uploads").exists()
        finally:
            os.chdir(cwd)
        assert (app / "settings" / "studio_queue" / "job-of-alice.json").read_text() == "{}"
        assert not (app / ".wgp_config.json.tmp").exists()
        assert not any((app / name).exists() for name in ("notes.txt", "own-folder", "copy.txt", "services/notes.txt"))
        assert (app / "launch.py").is_file() and (alice / "launch-copy.py").is_file()
        assert (models / "wan" / "model.safetensors").read_bytes() == b"weights of the deployment"
        assert journal.read_bytes() == b"the jobs of every user"


@check("homes_a_path_a_request_names_outside_the_folder_refuses_the_request")
def _():
    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        alice, bob = folders["alice"], folders["bob"]
        root = Path(os.path.realpath(directory))
        queue, models = root / "queue", root / "models"
        app = queue / "app"
        (app / "settings" / "agent-access").mkdir(parents=True)
        (models / "wan").mkdir(parents=True)
        (models / "wan" / "model.safetensors").write_bytes(b"weights of the deployment")
        (app / "ckpts").symlink_to(models)
        (queue / "outputs").mkdir()
        (queue / "outputs" / "earlier.png").write_bytes(b"of work without a user")
        (app / "outputs").symlink_to(queue / "outputs")
        (app / "uploads" / "characters").mkdir(parents=True)
        (app / "uploads" / "x.png").write_bytes(b"uploaded without a user")
        (app / "uploads" / "characters" / "c.png").write_bytes(b"a character every user reads")
        (app / "to-bob").symlink_to(bob)
        (app / "wgp_config.json").write_text("{}")
        (bob / "clip.mp4").write_bytes(b"of bob")
        (alice / "clip.mp4").write_bytes(b"of alice")
        (alice / "to-bob.mp4").symlink_to(bob / "clip.mp4")
        (alice / "to-app").symlink_to(app)
        secret = root / "llm_key"
        secret.write_text("key-of-the-deployment")
        os.environ["MAESTRO_LLM_REMOTE_API_KEY_FILE"] = str(secret)
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24", MAESTRO_QUEUE_DIR=str(queue)))
        try:
            maestro_users.install_hooks(settings, str(app))
        finally:
            del os.environ["MAESTRO_LLM_REMOTE_API_KEY_FILE"]

        def refusal(path, named=True):
            return maestro_users.path_refusal(frozenset({path}), str(alice), settings,
                                              frozenset({path}) if named else frozenset())

        for path, where in ((str(bob / "clip.mp4"), "in the folder of another user"),
                            ("..", "holds .."),
                            # native code opens a relative path of the query or the body in the app directory
                            ("outputs/earlier.png", "in the queue directory"),
                            ("uploads/x.png", "in the queue directory"),
                            ("to-bob/clip.mp4", "in the folder of another user"),
                            (os.path.relpath(bob / "clip.mp4", alice), "holds .."),
                            ("x/../../../../bob/ai/maestro/clip.mp4", "holds .."),
                            (str(alice / "to-bob.mp4"), "in the folder of another user"),
                            (str(homes), "in the folder of another user"),
                            (str(app / "wgp_config.json"), "in the queue directory"),
                            (str(alice / "to-app" / "wgp_config.json"), "in the queue directory"),
                            (str(queue / "outputs" / "earlier.png"), "in the queue directory"),
                            ("./wgp_config.json", "in the files Maestro keeps for every user"),
                            ("settings/agent-access/agent-access-journal.sqlite3", "in the files Maestro keeps"),
                            ("settings/performance_tuning.sqlite3", "in the files Maestro keeps"),
                            ("settings/wan_settings.json", "in the files Maestro keeps"),
                            ("/proc/self/fd/0", "in /proc, /dev or /sys"),
                            ("file:clip.mp4", "opens the protocol file"),
                            # FFmpeg opens the nested forms with hls and crypto
                            ("hls+file:clip.m3u8", "opens the protocol hls+file"),
                            ("crypto+file:" + str(bob / "clip.mp4"), "opens the protocol crypto+file"),
                            # a data: URL other than base64 content, which FFmpeg may read as an HLS list
                            ("data:,clip", "opens the protocol data"),
                            ("data:application/vnd.apple.mpegurl,#EXTM3U\n" + str(bob / "clip.mp4"),
                             "opens the protocol data"),
                            ("data:image/png;base64,not base64!", "opens the protocol data"),
                            (str(queue / "logs" / "llm" / "llama-server.log"), "in the queue directory"),
                            (str(secret), "in a key or the environment"),
                            ("/proc/self/environ", "in /proc, /dev or /sys")):
            reason = refusal(path)
            assert reason is not None and where in reason and "outside your Maestro folder" in reason, (path, reason)
        # a path inside a text, as in a title an editor project hands FFmpeg's filter graph
        for text, path in ((f"x';movie={bob / 'clip.mp4'}[b];[b]nullsink;[t]drawtext=text='y", str(bob / "clip.mp4")),
                           ("a title with /proc/self/fd/3 in it", "/proc/self/fd/3"),
                           (f"Style: noir {queue / 'outputs' / 'earlier.png'}", str(queue / "outputs" / "earlier.png"))):
            reason = refusal(text)
            assert reason is not None and f"holds the path {path}," in reason, (text, reason)
        # a text longer than any path the kernel opens costs no look at the file system, its paths still count
        started = time.monotonic()
        assert refusal("a/" * 500_000) is None
        assert time.monotonic() - started < 5, time.monotonic() - started
        assert "holds the path" in refusal("a/" * 500_000 + " " + str(bob / "clip.mp4"))
        many = frozenset(f"{index}/" + "a/" * 99 for index in range(1_001))
        reason = maestro_users.path_refusal(many, str(alice), settings, many)
        assert reason is not None and "folders together" in reason, reason
        # her own files, as absolute and as relative paths, a model every user reads, also through ckpts in the
        # queue directory, a character and a saved recipe every user reads, a file of the machine, which the audit
        # hook refuses once the request runs, a text, an image as a data: URL and a link in capitals
        for path in (str(alice / "clip.mp4"), "clip/sub.mp4", str(app / "ckpts" / "wan" / "model.safetensors"),
                     str(models / "wan" / "model.safetensors"), "ckpts/wan/model.safetensors",
                     "uploads/characters/c.png", "recipes_user/r.json", "/etc/hostname", "a cat / a dog",
                     "data:image/png;base64,iVBORw0KGgo=", "HTTPS://example.com/clip.mp4",
                     f"a title with {alice / 'clip.mp4'} in it"):
            assert refusal(path) is None, (path, refusal(path))
        # the end of a URL path such as /api/v1/outputs/<name>, which the routes join to the user's folder
        for path in ("outputs/earlier.png", "uploads/x.png"):
            assert refusal(path, named=False) is None, (path, refusal(path, named=False))


@check("homes_settings_files_are_for_maestro_and_the_groups_only")
def _():
    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "settings" / "wgp_config.json"
        # the umask of the launcher with MAESTRO_HOMES
        previous = os.umask(0o007)
        try:
            maestro_users.write_private_json(str(path), {"services": {"openai_api_key": "key"}})
        finally:
            os.umask(previous)
        # the group bits are the mask of the ACL of a home, so its group entries keep read and write
        assert path.stat().st_mode & 0o777 == 0o660, oct(path.stat().st_mode)
        assert json.loads(path.read_text()) == {"services": {"openai_api_key": "key"}}


@check("homes_checkpoint_guides_belong_to_their_user")
def _():
    import ast
    import types

    import maestro_users
    from services.enhance_guides import get_enhance_guide

    source = (APP / "launch.py").read_text(encoding="utf-8")
    writer = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.FunctionDef) and node.name == "_write_inline_checkpoint_guide")
    namespace = {"os": os, "json": json}
    exec(compile(ast.get_source_segment(source, writer), "launch.py", "exec"), namespace)
    with tempfile.TemporaryDirectory() as directory:
        homes, _folders = homes_tree(directory, "alice", "bob")
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        users = {user: maestro_users.folders(settings, user) for user in ("alice", "bob")}
        finetune = Path(directory) / "finetunes" / "ckpt.json"
        finetune.parent.mkdir()
        finetune.write_text(json.dumps({"model": {"name": "ckpt", "enhance_guide_text": "the guide of the deployment"}}))
        shared = finetune.read_bytes()
        wgp = types.ModuleType("wgp")
        wgp.get_model_def = lambda model_type: json.loads(finetune.read_text())["model"] if model_type == "ckpt" else None

        # wgp's prompt enhancer of a Studio job, with the definition of wgp's own get_model_def
        def process_prompt_enhancer(model_def, prompt_enhancer, original_prompts, *args, model_type="", **kwargs):
            return get_enhance_guide(model_type, "video", model_def=model_def)

        wgp.process_prompt_enhancer = process_prompt_enhancer

        def enhance_job():
            return wgp.process_prompt_enhancer(wgp.__dict__["get_model_def"]("ckpt"), "T", ["a cat"], None, None,
                                               False, False, 1, resolution="16x16", model_type="ckpt")

        wgp.__class__ = maestro_users.UserWgp
        maestro_users.bind_checkpoint_guides(namespace)
        maestro_users.bind_prompt_enhancer(wgp)
        previous = sys.modules.get("wgp")
        sys.modules["wgp"] = wgp

        def as_user(user, function, *args):
            home, state, _reason = users[user]
            tokens = maestro_users.enter(user, home, state)
            try:
                return function(*args)
            finally:
                maestro_users.leave(tokens)

        try:
            # alice's guide goes into her folder, the finetune definition every user reads stays as it was
            assert as_user("alice", namespace["_write_inline_checkpoint_guide"], str(finetune), "alice's guide") is True
            assert finetune.read_bytes() == shared, finetune.read_text()
            stored = Path(users["alice"][1]) / "settings" / "checkpoint_guides" / "ckpt.json"
            assert json.loads(stored.read_text()) == {"enhance_guide_text": "alice's guide"}
            assert stored.stat().st_mode & 0o007 == 0, oct(stored.stat().st_mode)
            # her prompt enhancement uses her guide, bob's and work without a user the guide of the deployment
            assert as_user("alice", wgp.get_model_def, "ckpt")["enhance_guide_text"] == "alice's guide"
            guide = as_user("alice", get_enhance_guide, "ckpt", "video")
            assert "alice's guide" in guide and "the guide of the deployment" not in guide, guide
            for guide in (as_user("bob", get_enhance_guide, "ckpt", "video"), get_enhance_guide("ckpt", "video")):
                assert "the guide of the deployment" in guide and "alice's guide" not in guide, guide
            # the prompt enhancer of her Studio job as well
            guide = as_user("alice", enhance_job)
            assert "alice's guide" in guide and "the guide of the deployment" not in guide, guide
            for guide in (as_user("bob", enhance_job), enhance_job()):
                assert "the guide of the deployment" in guide and "alice's guide" not in guide, guide
            assert json.loads(finetune.read_text())["model"]["enhance_guide_text"] == "the guide of the deployment"
            assert as_user("bob", wgp.get_model_def, "unknown") is None
            # a link bob puts in place of his guide, or of its folder, is not followed
            guides = Path(users["bob"][1]) / "settings" / "checkpoint_guides"
            guides.mkdir(parents=True)
            (guides / "ckpt.json").symlink_to(stored)
            assert as_user("bob", wgp.get_model_def, "ckpt")["enhance_guide_text"] == "the guide of the deployment"
            (guides / "ckpt.json").unlink()
            guides.rmdir()
            guides.symlink_to(stored.parent)
            assert as_user("bob", wgp.get_model_def, "ckpt")["enhance_guide_text"] == "the guide of the deployment"
            assert as_user("bob", enhance_job).count("alice's guide") == 0
            assert maestro_users.checkpoint_guide_file(users["bob"][1], "../alice") is None
        finally:
            if previous is None:
                del sys.modules["wgp"]
            else:
                sys.modules["wgp"] = previous


@check("homes_a_clip_session_of_the_editor_answers_its_user_only")
def _():
    import asyncio
    import time
    import types

    import maestro_users
    from fastapi import FastAPI, HTTPException
    from services import web_media_import as clips
    from services.web_media_routes import create_web_media_router

    saved = {name: getattr(clips.WebClipLibrary, name) for name in ("_remember", "get", "release")}
    with tempfile.TemporaryDirectory() as directory:
        _homes, folders = homes_tree(directory, "alice", "bob")
        library = clips.WebClipLibrary(Path(directory) / "tools")
        api = FastAPI()
        api.include_router(create_web_media_router(lambda: directory, library=library))
        try:
            maestro_users.bind_web_clips(clips, api)
            endpoints = {(method, path): route.endpoint for _router, route, path in maestro_users.api_routes(api.router)
                         for method in route.methods}
            preview = endpoints[("GET", f"{clips.ROUTE}/{{preview_id}}/preview")]
            release = endpoints[("DELETE", f"{clips.ROUTE}/{{preview_id}}")]
            session = types.SimpleNamespace(id="clip-of-alice", expires=time.monotonic() + 60, touch=lambda: None,
                                            preview=None, audio_preview=None)
            with as_user("alice", folders["alice"]):
                library._remember(session)
                assert library.get("clip-of-alice") is session
            # bob's sessions up to and over upstream's limit close his own oldest, never alice's
            with as_user("bob", folders["bob"]):
                for index in range(clips.SESSION_LIMIT + 1):
                    library._remember(types.SimpleNamespace(id=f"clip-of-bob-{index}", expires=time.monotonic() + 60,
                                                            touch=lambda: None, preview=None, audio_preview=None))
            assert "clip-of-alice" in library.sessions and "clip-of-bob-0" not in library.sessions
            assert sum(key.startswith("clip-of-bob-") for key in library.sessions) == clips.SESSION_LIMIT
            # bob and work without a user find no such session: the preview and the delete answer 404
            for user in ("bob", None):
                with (as_user(user, folders[user]) if user else contextlib.nullcontext()):
                    for name, call in (("get", lambda: library.get("clip-of-alice")),
                                       ("release", lambda: library.release("clip-of-alice"))):
                        try:
                            call()
                        except clips.WebClipExpired:
                            pass
                        else:
                            raise AssertionError(f"{user} reached alice's clip session with {name}")
                    for name, call in (("the preview", lambda: asyncio.run(preview("clip-of-alice", None, None))),
                                       ("the delete", lambda: release("clip-of-alice"))):
                        try:
                            call()
                        except HTTPException as error:
                            assert error.status_code == 404, (user, name, error)
                        else:
                            raise AssertionError(f"{user} reached alice's clip session with {name}")
            assert library.sessions.get("clip-of-alice") is session
            # alice closes her own
            with as_user("alice", folders["alice"]):
                assert release("clip-of-alice").status_code == 204
            assert "clip-of-alice" not in library.sessions
        finally:
            for name, method in saved.items():
                setattr(clips.WebClipLibrary, name, method)


@check("homes_a_title_of_the_editor_is_drawn_as_written")
def _():
    import maestro_users
    from services import editor_projects

    # the font option of upstream's editor export, which names the font of the image
    font = editor_projects._drawtext_font_option()
    assert font, "the image has no font for the titles of the editor"
    titles = ("It's: a [test]; with, commas \\ and\nnew line = 100% done %{pts}",
              "x';movie=clip.mp4[b];[b]nullsink;[t]drawtext=text='y", "  blanks at both ends  ", "\nfirst a line break",
              "back\\\\slash\\", "'", "''", ":", "\\'", "a'\\''b", "= , ; [ ]")

    def frame(graph, debug=False):
        result = subprocess.run(["ffmpeg", "-hide_banner", "-v", "debug" if debug else "error", "-f", "lavfi", "-i",
                                 "color=c=black:s=160x90:d=0.1", "-filter_complex", graph, "-map", "[out]",
                                 "-frames:v", "1", "-f", "framemd5", "-"], capture_output=True, text=True)
        assert result.returncode == 0, (graph, result.stderr[-500:])
        return [line for line in result.stdout.splitlines() if not line.startswith("#")], result.stderr

    with tempfile.TemporaryDirectory() as directory:
        for title in titles:
            # the same title from a file without expansion, which drawtext draws as it stands
            textfile = Path(directory) / "title.txt"
            textfile.write_text(title, encoding="utf-8")
            drawn, log = frame(f"[0:v]drawtext=text='{maestro_users.drawtext_text(title)}'{font}:fontsize=10:"
                               "fontcolor=white[out]", debug=True)
            expected, _ = frame(f"[0:v]drawtext=textfile={textfile}:expansion=none{font}:fontsize=10:fontcolor=white[out]")
            assert drawn and drawn == expected, (title, drawn, expected)
            # one filter of the graph, the drawtext, and none the title adds
            filters = re.findall(r"\[Parsed_([a-z_]+?)_\d+ @ ", log)
            assert set(filters) == {"color", "drawtext"}, (title, sorted(set(filters)))
    # upstream's escape lets the title end the quotes: FFmpeg refuses the graph
    upstream = subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:d=0.1",
                               "-filter_complex", f"[0:v]drawtext=text='{editor_projects._escape_drawtext(titles[0])}'{font}[out]",
                               "-map", "[out]", "-frames:v", "1", "-f", "null", "-"], capture_output=True, text=True)
    assert upstream.returncode != 0, "upstream's escape of a title passed FFmpeg"


@check("homes_the_still_of_a_video_character_is_made_for_every_user")
def _():
    import maestro_users
    from services import character_library

    original = character_library._character_thumbnail
    previous = os.getcwd()
    # outside the temporary folder, which every program of a user changes
    with tempfile.TemporaryDirectory(dir="/state") as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        queue = Path(os.path.realpath(directory)) / "queue"
        app = queue / "app"
        character = "0123456789abcdef"
        library = app / "uploads" / "characters"
        (library / character).mkdir(parents=True)
        # alice's video character, without a still, as the library keeps it for every user
        run("ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=0.5",
            "-pix_fmt", "yuv420p", str(library / character / "visual.mp4"))
        (library / "index.json").write_text(json.dumps({"version": 1, "characters": [
            {"id": character, "name": "alice's character", "visual": {"storage_name": "visual.mp4"}}]}))
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_QUEUE_DIR=str(queue), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        maestro_users.install_hooks(settings, str(app))
        os.chdir(app)
        try:
            still = library / character / "thumbnail.jpg"
            # bob reads the video of the character, through the folder upstream creates where it is missing
            with as_user("bob", folders["bob"]):
                assert character_library.get_character_media(character, "visual") == library / character / "visual.mp4"
            # upstream's still, made in bob's request, fails: his ffmpeg only reads the library, and the audit hook
            # refuses the delete of its temporary file there
            with as_user("bob", folders["bob"]):
                try:
                    made = original(character)
                except maestro_users.AccessRefused:
                    made = None
                assert made is None, made
            assert not still.exists() and not list((library / character).glob("thumbnail-*"))
            maestro_users.bind_character_thumbnails(character_library)
            with as_user("bob", folders["bob"]):
                assert character_library.get_character_media(character, "thumbnail") == still
            assert still.read_bytes()[:2] == b"\xff\xd8", "the still is no JPEG"
            # his program still only reads the library
            with as_user("bob", folders["bob"]):
                written = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                                          "color=c=blue:s=64x64:d=0.1", "-frames:v", "1",
                                          str(library / character / "planted.jpg")], capture_output=True, text=True)
            assert written.returncode != 0 and not (library / character / "planted.jpg").exists(), written.stderr
        finally:
            os.chdir(previous)
            character_library._character_thumbnail = original


@check("homes_sam_opens_videos_of_the_own_folder_only")
def _():
    import inspect
    import types

    import maestro_users
    from services import inpaint_service

    # upstream's segmentation, which launch.py calls with video_path
    for name in ("segment_video", "segment_image_preview"):
        assert "video_path" in inspect.signature(getattr(inpaint_service, name)).parameters, name
    with tempfile.TemporaryDirectory() as directory:
        _homes, folders = homes_tree(directory, "alice", "bob")
        (folders["alice"] / "clip.mp4").write_bytes(b"alice")
        (folders["bob"] / "clip.mp4").write_bytes(b"bob")
        (folders["alice"] / "to-bob.mp4").symlink_to(folders["bob"] / "clip.mp4")
        sent = []
        sam = types.SimpleNamespace(segment_video=lambda video_path, text, **kwargs: sent.append(video_path) or {},
                                    segment_image_preview=lambda video_path, text, **kwargs: sent.append(video_path) or {})
        maestro_users.bind_sam(sam)
        with as_user("alice", folders["alice"]):
            for segment in (sam.segment_video, sam.segment_image_preview):
                for video in (str(folders["bob"] / "clip.mp4"), str(folders["alice"] / "to-bob.mp4"), "/etc/hostname"):
                    for call in (lambda: segment(video_path=video, text="a cat"), lambda: segment(video, "a cat")):
                        try:
                            call()
                        except maestro_users.AccessRefused as error:
                            assert "which SAM would open" in str(error), error
                        else:
                            raise AssertionError(f"SAM was sent {video}")
                segment(video_path=str(folders["alice"] / "clip.mp4"), text="a cat")
                segment(str(folders["alice"] / "clip.mp4"), "a cat")
        assert sent == [str(folders["alice"] / "clip.mp4")] * 4, sent
        # without a user, as the deployment works, SAM is sent any video
        sam.segment_video(video_path="/etc/hostname", text="a cat")
        assert sent[-1] == "/etc/hostname"


def uncompressed_avi(bits, height, compression=0, size=16, colour=(200, 40, 40), form=(b"RIFF", b"AVI "),
                     layout="strl", junk=()):
    """An AVI of one uncompressed frame, as tests/homes/setup/setup.py writes it: a positive height stores the rows
    from the bottom, a negative one from the top; 24 bits per pixel in colour, other depths in grey.

    form is the RIFF chunk and its form type. layout says where strh and strf stand: "strl" in a LIST strl of the
    LIST hdrl, as writers place them; "hdrl" directly in the LIST hdrl; "other" in a LIST of another name; "riff" at
    RIFF level; "second" in a second LIST hdrl; "split" each in a LIST strl of its own. junk gives the sizes of the
    JUNK chunks before the headers."""
    import struct

    def chunk(fourcc, data):
        return fourcc + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)

    def listed(kind, *chunks):
        return chunk(b"LIST", kind + b"".join(chunks))

    row = (size * bits // 8 + 3) // 4 * 4
    frame = bytes(colour) * size * size if bits == 24 else bytes([120]) * row * size
    masks = struct.pack("<III", 0xF800, 0x07E0, 0x001F) if compression == 3 else b""
    header = chunk(b"avih", struct.pack("<10I4I", 40000, 0, 0, 0x10, 1, 0, 1, len(frame), size, size, 0, 0, 0, 0))
    strh = chunk(b"strh", struct.pack("<4s4sIHHIIIIIIIIhhhh", b"vids", b"DIB ", 0, 0, 0, 0, 1, 25, 0, 1,
                                      len(frame), 0xFFFFFFFF, 0, 0, 0, size, size))
    strf = chunk(b"strf", struct.pack("<IiiHHIIiiII", 40, size, height, 1, bits, compression, len(frame),
                                      0, 0, 0, 0) + masks)
    # a data stream before the video, whose strf of one byte has no pad byte: FFmpeg skips a strf of a data stream
    # without one, so it reads the video stream behind it, while Maestro's guard counts the pad byte
    data = chunk(b"strh", struct.pack("<4s4sIHHIIIIIIIIhhhh", b"dats", b"\0\0\0\0", 0, 0, 0, 0, 1, 25, 0, 1,
                                      0, 0xFFFFFFFF, 0, 0, 0, 0, 0)) + b"strf" + struct.pack("<I", 1) + b"\0"
    headers = {"strl": listed(b"hdrl", header, listed(b"strl", strh, strf)),
               "hdrl": listed(b"hdrl", header, strh, strf),
               "other": listed(b"hdrl", header, listed(b"misc", strh, strf)),
               "riff": header + strh + strf,
               "second": listed(b"hdrl", header) + listed(b"hdrl", listed(b"strl", strh, strf)),
               "split": listed(b"hdrl", header, listed(b"strl", strh), listed(b"strl", strf)),
               "behind-data": listed(b"hdrl", header) + data + listed(b"strl", strh, strf)}[layout]
    padding = b"".join(chunk(b"JUNK", bytes(length)) for length in junk)
    stream = b"01db" if layout == "behind-data" else b"00db"
    movie = listed(b"movi", chunk(stream, frame))
    index = chunk(b"idx1", struct.pack("<4sIII", stream, 0x10, 4, len(frame)))
    return chunk(form[0], form[1] + padding + headers + movie + index)


@check("homes_opencv_refuses_an_avi_it_reads_by_corrupting_its_memory")
def _():
    import cv2

    import maestro_users

    maestro_users.bind_opencv(cv2)
    guarded = cv2.VideoCapture
    # a second binding keeps the one guard
    maestro_users.bind_opencv(cv2)
    assert cv2.VideoCapture is guarded and guarded.__name__ == "VideoCapture"
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        refused = {"bottom-up.avi": uncompressed_avi(24, 16), "bottom-up-bitfields.avi": uncompressed_avi(24, 16, 3),
                   # FFmpeg flips the rows of BI_BITFIELDS whatever the sign of the height
                   "top-down-bitfields.avi": uncompressed_avi(24, -16, 3),
                   # FFmpeg reads the content, whatever the name says
                   "bottom-up.mp4": uncompressed_avi(24, 16)}
        for name, content in refused.items():
            (folder / name).write_bytes(content)
            # the guard refuses before OpenCV opens the file, so this check never reads such a frame itself
            for open_it in (lambda: cv2.VideoCapture(str(folder / name)),
                            lambda: cv2.VideoCapture(filename=str(folder / name)),
                            lambda: cv2.VideoCapture(folder / name),
                            lambda: cv2.VideoCapture().open(str(folder / name))):
                try:
                    open_it()
                except maestro_users.VideoRefused as error:
                    assert f"Video refused: {name} is an AVI of uncompressed frames stored from the bottom row up" in \
                        str(error) and "convert it to MP4" in str(error), error
                else:
                    raise AssertionError(f"OpenCV opened {name}, on whose frame it corrupts its heap")
        # FFmpeg reads the stream in each RIFF form type of its AVI demuxer and wherever strh and strf stand (each
        # of these crashes the image's OpenCV, measured), and the guard finds it there; with the rows from the top
        # each reads in its colour
        variants = {f"the form type {form[1]!r}": {"form": form}
                    for form in ((b"RIFF", b"AVIX"), (b"RIFF", b"AVI\x19"), (b"ON2 ", b"ON2f"))}
        variants.update({f"the layout {layout}": {"layout": layout}
                         for layout in ("hdrl", "other", "riff", "second", "split")})
        for case, options in variants.items():
            assert maestro_users.bottom_up_avi(uncompressed_avi(24, 16, **options)), case
            (folder / "variant.avi").write_bytes(uncompressed_avi(24, 16, **options))
            try:
                cv2.VideoCapture(str(folder / "variant.avi"))
            except maestro_users.VideoRefused as error:
                assert "Video refused: variant.avi is an AVI" in str(error), error
            else:
                raise AssertionError(f"OpenCV opened the AVI of {case}, on whose frame it corrupts its heap")
            (folder / "variant.avi").write_bytes(uncompressed_avi(24, -16, **options))
            capture = cv2.VideoCapture(str(folder / "variant.avi"))
            read, frame = capture.read()
            assert read and frame[0, 0].tolist() == [200, 40, 40], (case, read, frame)
            capture.release()
        # two JUNK chunks of 600 000 bytes, which FFmpeg skips, push the headers past the guard's read limit: what
        # follows the cut is unknown, so the guard refuses even rows from the top
        for height in (16, -16):
            (folder / "padded.avi").write_bytes(uncompressed_avi(24, height, junk=(600000, 600000)))
            try:
                cv2.VideoCapture(str(folder / "padded.avi"))
            except maestro_users.VideoRefused as error:
                assert "Video refused: padded.avi is an AVI" in str(error), error
            else:
                raise AssertionError(f"OpenCV opened an AVI of height {height} whose headers pass the read limit")
        # FFmpeg ends the header at a JUNK chunk over 1 000 000 bytes and opens no stream, and so does the guard
        (folder / "junk.avi").write_bytes(uncompressed_avi(24, 16, junk=(1000001,)))
        assert not maestro_users.bottom_up_avi(uncompressed_avi(24, 16, junk=(1000001,)))
        assert not cv2.VideoCapture(str(folder / "junk.avi")).isOpened()
        # the same frame with its rows from the top reads in its colour, and so do the depths OpenCV reads from the
        # bottom without harm
        (folder / "top-down.avi").write_bytes(uncompressed_avi(24, -16))
        capture = cv2.VideoCapture(str(folder / "top-down.avi"))
        read, frame = capture.read()
        assert capture.isOpened() and read and frame[0, 0].tolist() == [200, 40, 40], (read, frame)
        capture.release()
        reopened = cv2.VideoCapture()
        assert reopened.open(str(folder / "top-down.avi")) and reopened.read()[0]
        reopened.release()
        for bits, compression in ((8, 0), (16, 0), (32, 0), (16, 3)):
            name = f"bottom-up-{bits}-{compression}.avi"
            (folder / name).write_bytes(uncompressed_avi(bits, 16, compression))
            capture = cv2.VideoCapture(str(folder / name))
            assert capture.read()[0], name
            capture.release()
        # a missing file, a text file and a truncated AVI with oversized chunks go to OpenCV, which opens none
        (folder / "notes.txt").write_text("notes\n", encoding="utf-8")
        (folder / "truncated.avi").write_bytes(b"RIFF\xff\xff\xff\xffAVI LIST\xff\xff\xff\xffhdrlLIST\xff\xff\xff\xff")
        for name in ("missing.avi", "notes.txt", "truncated.avi"):
            assert not cv2.VideoCapture(str(folder / name)).isOpened(), name
        assert not maestro_users.bottom_up_avi(uncompressed_avi(24, 16)[:100])
        # a camera index is no file
        maestro_users.refuse_bottom_up_avi(0)
        assert isinstance(cv2.VideoCapture(), cv2.VideoCapture)
    # the guard reads the file through the checks of the user's folder, so alice reads no header of bob's video
    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        (folders["bob"] / "clip.avi").write_bytes(uncompressed_avi(24, -16))
        app = Path(os.path.realpath(directory)) / "app"
        app.mkdir()
        maestro_users.install_hooks(maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24")), str(app))
        with as_user("alice", folders["alice"]):
            try:
                cv2.VideoCapture(str(folders["bob"] / "clip.avi"))
            except maestro_users.AccessRefused as error:
                assert str(error.strerror).startswith("Access refused: "), error
            else:
                raise AssertionError("alice opened bob's video")


# a decoder that answers what the mode in its first argument says: open with the bool 2; and after open answered
# true, read with a status byte of 2, a frame whose length or dtype does not fit its header, a frame of more
# dimensions than a video has, a side over 65536, a frame over the largest of 8K, an answer of the wrong kind, or
# nothing; getBackendName with a text of 5000 bytes; "slow" answers open, get and release correctly, each after 0.4
# seconds, and "slower" each after 1 second; "linger" answers open and release correctly and ends 2 seconds after the
# end of its requests; after open answered, "close" closes its answers on the next request and does not end, and
# "exit" ends with the exit status 3
FAKE_DECODER = """
import json, os, struct, sys, time

mode, out = sys.argv[1], sys.stdout.buffer
frames = {"length": (1, 3, 16, 16, 3, 100), "dtype": (9, 3, 16, 16, 3, 768), "dimensions": (1, 4, 16, 16, 3, 768),
          "side": (1, 2, 65537, 1, 1, 65537), "large": (3, 3, 8192, 8192, 4, 8192 * 8192 * 16)}
while True:
    length = sys.stdin.buffer.read(4)
    if len(length) < 4:
        if mode == "linger":
            time.sleep(2)
        sys.exit(0)
    op = json.loads(sys.stdin.buffer.read(struct.unpack("<I", length)[0]))["op"]
    if mode in ("slow", "slower"):
        time.sleep(0.4 if mode == "slow" else 1.0)
        out.write(struct.pack("<BBB", 0, 1, 1) if op == "open" else struct.pack("<BB", 0, 0) if op == "release"
                  else struct.pack("<BBd", 0, 2, 16.0))
    elif mode == "close" and op != "open":
        # the answers end, and the decoder does not
        out.flush()
        os.close(1)
        time.sleep(60)
    elif mode == "exit" and op != "open":
        sys.exit(3)
    elif mode == "linger" and op == "release":
        out.write(struct.pack("<BB", 0, 0))
    elif op == "open":
        out.write(struct.pack("<BBB", 0, 1, 2 if mode == "bool" else 1))
    elif mode == "sleep":
        time.sleep(60)
    elif mode == "kind":
        out.write(struct.pack("<BBd", 0, 2, 1.0))
    elif mode == "status":
        out.write(struct.pack("<BBB", 2, 3, 0))
    elif mode == "text":
        out.write(struct.pack("<BBI", 0, 4, 5000) + bytes(5000))
    else:
        dtype, dimensions, height, width, channels, nbytes = frames[mode]
        out.write(struct.pack("<BBBB", 0, 3, 1, 1)
                  + struct.pack("<BB3IQ", dtype, dimensions, height, width, channels, nbytes))
        # the frame itself only where Maestro reads it
        if mode not in ("side", "large"):
            out.write(bytes(nbytes))
    out.flush()
"""


# the median time to open a capture of path, of five, and the time per frame of reading all of its frames, both in
# milliseconds, and the number of frames
MEASURE_CAPTURES = """
import sys, time
import cv2

def measure(path):
    starts = []
    for _ in range(5):
        started = time.perf_counter()
        capture = cv2.VideoCapture(path)
        assert capture.isOpened()
        starts.append(time.perf_counter() - started)
        capture.release()
    capture, frames = cv2.VideoCapture(path), 0
    started = time.perf_counter()
    while capture.read()[0]:
        frames += 1
    elapsed = time.perf_counter() - started
    capture.release()
    return sorted(starts)[2] * 1000, elapsed / max(frames, 1) * 1000, frames
"""

# what OpenCV's own capture answers to set(CAP_PROP_POS_FRAMES, 2) on the video of argv[1], and the read that follows:
# both bools and the frame in hexadecimal
SEEK_CAPTURE = """
import sys
import cv2

capture = cv2.VideoCapture(sys.argv[1])
moved = capture.set(cv2.CAP_PROP_POS_FRAMES, 2)
read, frame = capture.read()
print(moved, read, frame.tobytes().hex() if read else "-")
"""


def process_ended(pid):
    """True where the process pid no longer runs: gone, or a zombie its parent has not waited for."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state in ("Z", "X")


@check("homes_opencv_decodes_in_a_process_of_its_own")
def _():
    import dataclasses

    import cv2
    import numpy

    import maestro_users

    maestro_users.bind_opencv(cv2)
    colour = numpy.full((16, 16, 3), (200, 40, 40), numpy.uint8)
    # outside the temporary folder, which every program of a user reads
    with tempfile.TemporaryDirectory(dir="/state") as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        alice, bob = folders["alice"], folders["bob"]
        (alice / "clip.avi").write_bytes(uncompressed_avi(24, -16))
        (bob / "clip.avi").write_bytes(uncompressed_avi(24, -16))
        # FFmpeg reads the video behind a data stream whose strf lacks its pad byte, the check of the headers
        # misses it, and OpenCV corrupts its memory reading its rows from the bottom
        (alice / "crash.avi").write_bytes(uncompressed_avi(24, 16, layout="behind-data"))
        assert not maestro_users.bottom_up_avi(uncompressed_avi(24, 16, layout="behind-data"))
        app = Path(os.path.realpath(directory)) / "app"
        app.mkdir()
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        assert (settings.video_decoders, settings.video_decoders_total, settings.video_decoder_timeout,
                settings.video_decoder_loop_timeout, settings.video_decoder_memory) == (4, 16, 120.0, 5.0, 4096), \
            settings
        maestro_users.install_hooks(settings, str(app))
        # the frames come from the decoder, as OpenCV reads them
        capture = cv2.VideoCapture(str(alice / "clip.avi"))
        child = capture._child
        assert capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) == 1.0
        assert capture.getBackendName() and not capture.getExceptionMode()
        read, frame = capture.read()
        assert read and frame.dtype == numpy.uint8 and numpy.array_equal(frame, colour), (read, frame)
        frame[0, 0] = 0
        assert capture.read() == (False, None)
        # the same decoder opens the clip again, and grab and retrieve read its frame
        assert capture.open(str(alice / "clip.avi")) and capture._child is child and capture.grab()
        read, frame = capture.retrieve()
        assert read and numpy.array_equal(frame, colour)
        # set moves a capture to the frame it names: the third of three frames in three colours, as OpenCV's
        # capture reads it in a process without the per-user homes
        colours = [(200, 40, 40), (40, 200, 40), (40, 40, 200)]
        (alice / "colours.bgr").write_bytes(b"".join(bytes(value) * 16 * 16 for value in colours))
        run("ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "16x16", "-r", "25",
            "-i", str(alice / "colours.bgr"), "-c:v", "ffv1", "-pix_fmt", "bgr0", str(alice / "colours.mkv"))
        seeking = cv2.VideoCapture(str(alice / "colours.mkv"))
        moved = seeking.set(cv2.CAP_PROP_POS_FRAMES, 2)
        read, frame = seeking.read()
        seeking.release()
        assert moved is True and read and numpy.array_equal(
            frame, numpy.full((16, 16, 3), colours[2], numpy.uint8)), (moved, read, frame)
        printed = run(sys.executable, "-c", SEEK_CAPTURE, str(alice / "colours.mkv")).split()
        assert printed[:2] == ["True", "True"] and bytes.fromhex(printed[2]) == frame.tobytes(), printed[:2]
        # its environment holds the program path, the language, the proxies and the options of OpenCV, no key
        environment = dict(entry.split(b"=", 1) for entry in
                           Path(f"/proc/{child.pid}/environ").read_bytes().split(b"\0") if entry)
        assert all(name.decode() in maestro_users.VIDEO_DECODER_VARIABLES or name.startswith(b"OPENCV_")
                   or name.decode() in maestro_users.VIDEO_DECODER_FIXED for name in environment), environment
        assert environment[b"OPENBLAS_NUM_THREADS"] == b"1", environment
        # release ends the decoder, and nothing waits for it any more
        capture.release()
        assert child.returncode == 0 and process_ended(child.pid) and child not in maestro_users._decoders
        assert not capture.isOpened() and capture.read() == (False, None)
        # an unopened capture answers as OpenCV's
        empty = cv2.VideoCapture()
        assert not empty.isOpened() and empty.get(cv2.CAP_PROP_FRAME_COUNT) == 0.0 and empty._child is None
        # a capture the program drops ends its decoder, which a thread of its own waits for
        dropped = cv2.VideoCapture(str(alice / "clip.avi"))
        child = dropped._child
        del dropped
        deadline = time.monotonic() + 10
        while child in maestro_users._decoders and time.monotonic() < deadline:
            time.sleep(0.05)
        assert process_ended(child.pid) and child not in maestro_users._decoders
        # the key of the deployment stays out of a decoder's environment
        os.environ["LITELLM_MASTER_KEY"] = "a key of the deployment"
        try:
            capture = cv2.VideoCapture(str(alice / "clip.avi"))
            environment = Path(f"/proc/{capture._child.pid}/environ").read_bytes()
            capture.release()
        finally:
            del os.environ["LITELLM_MASTER_KEY"]
        assert b"LITELLM_MASTER_KEY" not in environment and b"a key of the deployment" not in environment
        # what a decoder costs, as README.md › Limitations gives it: the start of a capture and a frame of 1280x720,
        # through a decoder and in a process without the per-user homes
        video = Path(directory) / "measure.mp4"
        run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=25", "-frames:v", "100",
            "-pix_fmt", "yuv420p", str(video))
        through_decoder = {}
        exec(MEASURE_CAPTURES, through_decoder)
        decoded = through_decoder["measure"](str(video))
        printed = run(sys.executable, "-c", MEASURE_CAPTURES + "print(*measure(sys.argv[1]))", str(video))
        in_process = [float(value) for value in printed.split()]
        assert decoded[2] == in_process[2] == 100, (decoded, in_process)
        capture = cv2.VideoCapture(str(video))
        assert capture.read()[0]
        peak = re.search(r"^VmPeak:\s*(\d+) kB", Path(f"/proc/{capture._child.pid}/status").read_text(), re.M)
        capture.release()
        print(f"OpenCV through a decoder: {decoded[0]:.0f} ms to open a capture, {decoded[1]:.1f} ms a frame of "
              f"1280x720; in the process itself: {in_process[0]:.0f} ms and {in_process[1]:.1f} ms; address space of "
              f"a decoder after a frame of 1280x720: {int(peak.group(1)) >> 10} MiB", flush=True)
        # alice's decoder runs under her Landlock ruleset: past the check of her folder it still opens no video of
        # bob, which a decoder without a user opens
        with as_user("alice", alice):
            capture = cv2.VideoCapture(str(alice / "clip.avi"))
            assert capture.isOpened()
            assert capture._ask("open", maestro_users.ANSWER_BOOL, [str(bob / "clip.avi")]) is False
            capture.release()
        capture = cv2.VideoCapture(str(bob / "clip.avi"))
        assert capture.isOpened()
        capture.release()
        # a video on which OpenCV corrupts its memory ends its decoder once a frame is read: an Outpaint job reads the
        # first frame and releases the capture, and the call in which the decoder ends raises VideoDecoderEnded, which
        # names the video, logs the user and the request, and waits for the decoder, so the video gets no job. On
        # amd64 OpenCV answers the frame and the decoder ends in release, which frees its buffers; on arm64 it ends
        # in read already (pipeline run 50538778956)
        printed = io.StringIO()
        with as_user("alice", alice), contextlib.redirect_stdout(printed):
            token = maestro_users.current_work.set("request POST /api/v1/media-flow/outpaint")
            try:
                capture = cv2.VideoCapture(str(alice / "crash.avi"))
                child = capture._child
                assert capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_WIDTH) == 16.0
                try:
                    # where read does not end the decoder, it answers the frame, as on amd64
                    assert capture.read()[0]
                    capture.release()
                except maestro_users.VideoDecoderEnded as error:
                    assert str(error).startswith("Video decoder ended: crash.avi could not be read (it ended by SIG"), \
                        error
                else:
                    raise AssertionError(f"the decoder of crash.avi read and released it and ended with "
                                         f"{child.wait(10)}")
            finally:
                maestro_users.current_work.reset(token)
        assert (f"[maestro-users] the video decoder of alice for {alice / 'crash.avi'} ended in request POST "
                "/api/v1/media-flow/outpaint: it ended by SIG") in printed.getvalue(), printed.getvalue()
        assert child.returncode < 0 and process_ended(child.pid) and child not in maestro_users._decoders
        # an answer the protocol does not allow, and a call without an answer, end the decoder in the same way
        quick = dataclasses.replace(settings, video_decoder_timeout=1.0)
        original = maestro_users.VIDEO_DECODER
        maestro_users._hooks["settings"] = quick
        try:
            for mode, call, reason in (
                    ("length", "read", "it answered a frame of the dtype 1, 3 dimensions, 16x16x3 and 100 bytes"),
                    ("dtype", "read", "it answered a frame of the dtype 9, 3 dimensions, 16x16x3 and 768 bytes"),
                    ("dimensions", "read", "it answered a frame of the dtype 1, 4 dimensions"),
                    ("side", "read", "it answered a frame of the dtype 1, 2 dimensions, 65537x1x1 and 65537 bytes"),
                    ("large", "read", "it answered a frame of the dtype 3, 3 dimensions, 8192x8192x4 and 1073741824 "
                                      "bytes"),
                    ("kind", "read", "it answered read with the status 0 and the kind 2"),
                    ("status", "read", "it answered read with the status 2 and the kind 3"),
                    ("text", "getBackendName", "it answered a text of 5000 bytes"),
                    ("bool", "open", "it answered the bool 2"),
                    ("sleep", "read", "it did not answer within 1 s")):
                maestro_users.VIDEO_DECODER = [sys.executable, "-I", "-c", FAKE_DECODER, mode]
                capture, started = cv2.VideoCapture(), time.monotonic()
                try:
                    if call == "open":
                        capture.open(str(alice / "clip.avi"))
                    else:
                        assert capture.open(str(alice / "clip.avi")), mode
                        getattr(capture, call)()
                except maestro_users.VideoDecoderEnded as error:
                    assert f"could not be read ({reason}" in str(error), (mode, error)
                else:
                    raise AssertionError(f"the capture took the answer {mode}")
                assert time.monotonic() - started < 10, mode
                # the decoder was ended and waited for
                assert capture._child is None and not maestro_users._decoders, (mode, maestro_users._decoders)
        finally:
            maestro_users.VIDEO_DECODER = original
            maestro_users._hooks["settings"] = settings
        # one user runs at most MAESTRO_VIDEO_DECODERS decoders at the same time; a capture beyond waits for the
        # timeout and is refused
        maestro_users._hooks["settings"] = dataclasses.replace(quick, video_decoders=1)
        maestro_users._decoder_slots.clear()
        try:
            with as_user("alice", alice):
                first = cv2.VideoCapture(str(alice / "clip.avi"))
                try:
                    cv2.VideoCapture(str(alice / "clip.avi"))
                except maestro_users.VideoRefused as error:
                    assert str(error) == ("Video refused: clip.avi: 1 video of yours is being read already; "
                                          "choose it again when one of your jobs is done"), error
                else:
                    raise AssertionError("alice ran a second decoder beyond MAESTRO_VIDEO_DECODERS=1")
                # bob has his own
                with as_user("bob", bob):
                    other = cv2.VideoCapture(str(bob / "clip.avi"))
                    assert other.isOpened()
                    other.release()
                # on the server's event loop, a capture does not wait for a slot and is refused at once
                async def on_the_server_loop():
                    maestro_users._server_loops.add(asyncio.get_running_loop())
                    try:
                        started = time.monotonic()
                        try:
                            cv2.VideoCapture(str(alice / "clip.avi"))
                        except maestro_users.VideoRefused:
                            return time.monotonic() - started
                        raise AssertionError("alice's capture on the server loop got a second decoder")
                    finally:
                        maestro_users._server_loops.discard(asyncio.get_running_loop())

                maestro_users._hooks["settings"] = dataclasses.replace(settings, video_decoders=1)
                assert asyncio.run(on_the_server_loop()) < 0.5
                maestro_users._hooks["settings"] = dataclasses.replace(quick, video_decoders=1)
                first.release()
                second = cv2.VideoCapture(str(alice / "clip.avi"))
                assert second.isOpened()
                second.release()
            # all users together run at most MAESTRO_VIDEO_DECODERS_TOTAL decoders
            maestro_users._hooks["settings"] = dataclasses.replace(quick, video_decoders_total=1)
            maestro_users._decoder_slots.clear()
            with as_user("alice", alice):
                first = cv2.VideoCapture(str(alice / "clip.avi"))
            with as_user("bob", bob):
                try:
                    cv2.VideoCapture(str(bob / "clip.avi"))
                except maestro_users.VideoRefused as error:
                    assert str(error) == ("Video refused: clip.avi: Maestro is reading 1 video for all users "
                                          "already; choose it again later"), error
                else:
                    raise AssertionError("bob ran a decoder beyond MAESTRO_VIDEO_DECODERS_TOTAL=1")
            first.release()
            # a decoder whose address space is too small for OpenCV ends before it answers
            maestro_users._hooks["settings"] = dataclasses.replace(quick, video_decoder_memory=16)
            try:
                cv2.VideoCapture(str(alice / "clip.avi"))
            except maestro_users.VideoDecoderEnded as error:
                assert "could not be read (it ended" in str(error), error
            else:
                raise AssertionError("a decoder of 16 MiB opened the clip")
            assert not maestro_users._decoders
            # a thread that starts the decoders and ended is replaced
            maestro_users._hooks["settings"] = quick
            ended = maestro_users._spawner["thread"]
            maestro_users._spawner["requests"].put(None)
            ended.join(10)
            assert not ended.is_alive()
            capture = cv2.VideoCapture(str(alice / "clip.avi"))
            assert capture.isOpened() and maestro_users._spawner["thread"] is not ended
            capture.release()
            # a start that takes longer than the timeout ends the capture; a thread that takes no request stands in
            # for one that hangs
            original_spawner = dict(maestro_users._spawner)
            stuck = threading.Thread(target=time.sleep, args=(5,), daemon=True)
            stuck.start()
            maestro_users._spawner.update(thread=stuck, requests=queue.SimpleQueue())
            try:
                cv2.VideoCapture(str(alice / "clip.avi"))
            except maestro_users.VideoDecoderEnded as error:
                assert str(error) == "Video decoder ended: clip.avi could not be read (it did not start within 1 s)", \
                    error
            else:
                raise AssertionError("a capture opened without a thread that starts decoders")
            finally:
                maestro_users._spawner.update(original_spawner)
            assert not maestro_users._decoders
        finally:
            maestro_users._hooks["settings"] = settings
            maestro_users._decoder_slots.clear()

        # the batch Outpaint runs in a thread with a loop of its own, with the JSON body and the context of its request
        async def outpaint(request):
            return {"body": await request.json(), "thread": threading.get_ident(), "loop": asyncio.get_running_loop(),
                    "user": maestro_users.current_user.get()}

        class Request:
            async def json(self):
                return {"files": ["clip.avi"]}

        async def served():
            return await maestro_users.off_loop(outpaint)(Request()), threading.get_ident(), asyncio.get_running_loop()

        with as_user("alice", alice):
            answer, thread, loop = asyncio.run(served())
        assert answer["body"] == {"files": ["clip.avi"]} and answer["user"] == "alice", answer
        assert answer["thread"] != thread and answer["loop"] is not loop, answer
        assert maestro_users.OFF_LOOP_ROUTES == (("/api/v1/media-flow/outpaint", "POST"),)
        # the kernel ends a decoder whose Maestro process ended without releasing it
        helper = subprocess.Popen(
            [sys.executable, "-c", "import sys, time\nsys.path.insert(0, sys.argv[1])\nimport cv2, maestro_users\n"
             "maestro_users.bind_opencv(cv2)\ncapture = cv2.VideoCapture(sys.argv[2])\n"
             "print(capture._child.pid, flush=True)\ntime.sleep(60)\n",
             os.path.dirname(maestro_users.__file__), str(alice / "clip.avi")],
            stdout=subprocess.PIPE, text=True)
        try:
            pid = int(helper.stdout.readline())
            assert not process_ended(pid)
        finally:
            helper.kill()
            helper.wait()
            helper.stdout.close()
        deadline = time.monotonic() + 10
        while not process_ended(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert process_ended(pid), f"the decoder {pid} outlived Maestro's process"
    # the settings of the decoders come from the environment
    with tempfile.TemporaryDirectory() as directory:
        base = {"MAESTRO_HOMES": directory, "MAESTRO_TRUSTED_PROXIES": "10.0.1.0/24"}
        settings = maestro_users.settings_from_environment(homes_environment(
            **base, MAESTRO_VIDEO_DECODERS="2", MAESTRO_VIDEO_DECODERS_TOTAL="6", MAESTRO_VIDEO_DECODER_TIMEOUT="30.5",
            MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT="2.5", MAESTRO_VIDEO_DECODER_MEMORY="2048"))
        assert (settings.video_decoders, settings.video_decoders_total, settings.video_decoder_timeout,
                settings.video_decoder_loop_timeout, settings.video_decoder_memory) == (2, 6, 30.5, 2.5, 2048), \
            settings
        # the least and the most address space a decoder can work with
        for memory in ("1600", str(((1 << 63) - 1) >> 20)):
            assert maestro_users.settings_from_environment(homes_environment(
                **base, MAESTRO_VIDEO_DECODER_MEMORY=memory)).video_decoder_memory == int(memory), memory
        for name, value in (("MAESTRO_VIDEO_DECODERS", "0"), ("MAESTRO_VIDEO_DECODERS", "two"),
                            ("MAESTRO_VIDEO_DECODERS_TOTAL", "0"), ("MAESTRO_VIDEO_DECODER_MEMORY", "-1"),
                            ("MAESTRO_VIDEO_DECODER_MEMORY", "4G"),
                            ("MAESTRO_VIDEO_DECODER_TIMEOUT", "0"), ("MAESTRO_VIDEO_DECODER_TIMEOUT", "inf"),
                            ("MAESTRO_VIDEO_DECODER_TIMEOUT", "soon"), ("MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT", "0"),
                            ("MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT", "nan"), ("MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT", "-1")):
            try:
                maestro_users.settings_from_environment(homes_environment(**base, **{name: value}))
            except maestro_users.SettingsError as error:
                assert str(error).startswith(f"{name} is {value!r}"), error
            else:
                raise AssertionError(f"{name}={value} was accepted")


@contextlib.contextmanager
def decoder_homes(**environment):
    """Homes of alice and bob outside the temporary folder, alice's clip.avi, the settings of environment and the
    hooks of Maestro installed, as homes_opencv_decodes_in_a_process_of_its_own sets them up; yields cv2,
    maestro_users and alice's folder, and puts back the decoder command and the settings."""
    import cv2

    import maestro_users

    maestro_users.bind_opencv(cv2)
    original, previous = maestro_users.VIDEO_DECODER, maestro_users._hooks.get("settings")
    with tempfile.TemporaryDirectory(dir="/state") as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        (folders["alice"] / "clip.avi").write_bytes(uncompressed_avi(24, -16))
        app = Path(os.path.realpath(directory)) / "app"
        app.mkdir()
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24", **environment))
        maestro_users.install_hooks(settings, str(app))
        maestro_users._decoder_slots.clear()
        try:
            yield cv2, maestro_users, folders["alice"]
        finally:
            maestro_users.VIDEO_DECODER = original
            maestro_users._hooks["settings"] = previous
            maestro_users._decoder_slots.clear()


def on_the_server_loop(maestro_users, work):
    """The result of work, called in a coroutine on a loop recorded as the server's event loop."""
    async def served():
        maestro_users._server_loops.add(asyncio.get_running_loop())
        try:
            return work()
        finally:
            maestro_users._server_loops.discard(asyncio.get_running_loop())

    return asyncio.run(served())


def decoder_left(maestro_users, child):
    """Wait up to 10 seconds for child to leave the list of decoders and for every decoder slot to be free; True
    where all of that happened and child ended."""
    def done():
        return child not in maestro_users._decoders and all(
            slot._value == slot._initial_value for slot in list(maestro_users._decoder_slots.values()))

    deadline = time.monotonic() + 10
    while not done() and time.monotonic() < deadline:
        time.sleep(0.05)
    return done() and process_ended(child.pid)


@check("homes_opencv_a_capture_freed_under_the_lock_of_the_decoders_ends_its_decoder")
def _():
    # the garbage collector may free a capture in a thread that holds the lock of the decoders (B21)
    with decoder_homes() as (cv2, maestro_users, alice):
        holder = [cv2.VideoCapture(str(alice / "clip.avi"))]
        child = holder[0]._child

        def drop():
            maestro_users._decoders_lock.acquire()
            try:
                holder.clear()
            finally:
                try:
                    maestro_users._decoders_lock.release()
                except RuntimeError:
                    # the check released the lock to end the wait
                    pass

        dropping = threading.Thread(target=drop, daemon=True)
        dropping.start()
        dropping.join(10)
        if dropping.is_alive():
            # a plain Lock may be released by another thread, so the process running the checks goes on
            maestro_users._decoders_lock.release()
            dropping.join(10)
            raise AssertionError("a capture freed under the lock of the decoders waited for that lock")
        assert decoder_left(maestro_users, child), "the decoder of the freed capture did not end"


@check("homes_opencv_a_capture_on_the_server_loop_takes_the_loop_timeout")
def _():
    # on the server's event loop, a capture takes at most MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT seconds in all, its start
    # and every call together, whatever MAESTRO_VIDEO_DECODER_TIMEOUT allows (B24)
    with decoder_homes(MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT="1") as (cv2, maestro_users, alice):
        maestro_users.VIDEO_DECODER = [sys.executable, "-I", "-c", FAKE_DECODER, "slow"]
        children = []

        def slow():
            started = time.monotonic()
            try:
                capture = cv2.VideoCapture(str(alice / "clip.avi"))
                children.append(capture._child)
                for _ in range(10):
                    capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            except maestro_users.VideoDecoderEnded as error:
                return time.monotonic() - started, str(error)
            raise AssertionError("a slow decoder answered ten calls on the server's event loop")

        took, ended = on_the_server_loop(maestro_users, slow)
        assert 0.8 < took < 2.0, (took, ended)
        assert re.fullmatch(r"Video decoder ended: clip\.avi could not be read \(it (did not answer|took no "
                            r"request) within 1 s\)", ended), ended
        assert decoder_left(maestro_users, children[0]), maestro_users._decoders


@check("homes_opencv_release_on_the_server_loop_returns_before_its_decoder_ends")
def _():
    # on that loop, release returns before the decoder ends, which a thread of its own waits for: this decoder ends 2
    # seconds after the end of its requests
    with decoder_homes() as (cv2, maestro_users, alice):
        maestro_users.VIDEO_DECODER = [sys.executable, "-I", "-c", FAKE_DECODER, "linger"]

        def released():
            capture = cv2.VideoCapture(str(alice / "clip.avi"))
            child = capture._child
            started = time.monotonic()
            capture.release()
            return child, time.monotonic() - started, child.returncode

        child, took, code = on_the_server_loop(maestro_users, released)
        assert took < 0.5 and code is None, f"release on the server's event loop took {took:.1f} s, exit status {code}"
        assert decoder_left(maestro_users, child) and child.returncode == 0, child.returncode


@check("homes_opencv_the_log_names_a_link_without_its_credentials")
def _():
    # the log line names a link without its user, password, query and fragment, which may carry a token (B23)
    with decoder_homes(MAESTRO_VIDEO_DECODER_TIMEOUT="1") as (cv2, maestro_users, alice):
        maestro_users.VIDEO_DECODER = [sys.executable, "-I", "-c", FAKE_DECODER, "sleep"]
        printed = io.StringIO()
        capture = cv2.VideoCapture()
        with contextlib.redirect_stdout(printed):
            assert capture.open("https://alice:s3cret@example.invalid:8443/clip.mp4?token=t0ken#start")
            try:
                capture.read()
            except maestro_users.VideoDecoderEnded as error:
                ended = str(error)
            else:
                raise AssertionError("the capture of the link read a frame")
        assert not re.search(r"alice|s3cret|t0ken|start", printed.getvalue()), printed.getvalue()
        assert "for https://example.invalid:8443/clip.mp4 ended in" in printed.getvalue(), printed.getvalue()
        assert ended == "Video decoder ended: clip.mp4 could not be read (it did not answer within 1 s)", ended


@check("homes_opencv_the_log_names_a_local_path_with_a_colon_and_slashes_as_it_is")
def _():
    # a local path that holds «://» is no link, so the log names it as it is
    with decoder_homes(MAESTRO_VIDEO_DECODER_TIMEOUT="1") as (cv2, maestro_users, alice):
        (alice / "odd:").mkdir()
        (alice / "odd:" / "clip.avi").write_bytes(uncompressed_avi(24, -16))
        path = f"{alice}/odd://clip.avi"
        maestro_users.VIDEO_DECODER = [sys.executable, "-I", "-c", FAKE_DECODER, "sleep"]
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            capture = cv2.VideoCapture(path)
            try:
                capture.read()
            except maestro_users.VideoDecoderEnded as error:
                ended = str(error)
            else:
                raise AssertionError("the capture read a frame")
        assert f"for {path} ended in work outside a request or job: it did not answer within 1 s" \
            in printed.getvalue(), printed.getvalue()
        assert ended == "Video decoder ended: clip.avi could not be read (it did not answer within 1 s)", ended


@check("homes_opencv_the_decoder_cuts_an_error_text_to_4096_bytes")
def _():
    # the decoder cuts an error text of OpenCV to the 4096 bytes Maestro takes, at a whole character
    import struct

    import maestro_users
    import maestro_video_decoder

    answer = maestro_video_decoder.text(1, "é" * 3000)
    status, kind, length = struct.unpack_from("<BBI", answer)
    assert (status, kind) == (1, maestro_users.ANSWER_TEXT), (status, kind)
    assert length <= maestro_users.TEXT_MAX_BYTES, f"the decoder answered a text of {length} bytes"
    assert answer[6:].decode("utf-8") == "é" * (length // 2) and len(answer) == 6 + length, length


@check("homes_the_memory_of_a_video_decoder_must_fit_its_need_and_setrlimit")
def _():
    import maestro_users

    # an address space a decoder cannot work with stops the start with the measured need: 4 meant as GiB, one below the
    # need, and one past the limit setrlimit takes (B25)
    with tempfile.TemporaryDirectory() as directory:
        base = {"MAESTRO_HOMES": directory, "MAESTRO_TRUSTED_PROXIES": "10.0.1.0/24"}
        for value in ("4", "1599", str((((1 << 63) - 1) >> 20) + 1)):
            try:
                maestro_users.settings_from_environment(homes_environment(**base, MAESTRO_VIDEO_DECODER_MEMORY=value))
            except maestro_users.SettingsError as error:
                assert str(error).startswith(f"MAESTRO_VIDEO_DECODER_MEMORY is {value!r}; a video decoder needs at "
                                             "least 1600 MiB of address space"), error
            else:
                raise AssertionError(f"MAESTRO_VIDEO_DECODER_MEMORY={value} was accepted")


@check("homes_opencv_a_capture_opened_again_on_the_server_loop_gets_the_whole_loop_timeout")
def _():
    # each decoder of a capture on the server's event loop starts a new MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT: a decoder
    # that answers each call after 1 second uses more than 2 of its 3 seconds for an open and a release, and the next
    # open takes more than another second
    with decoder_homes(MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT="3", MAESTRO_VIDEO_DECODER_TIMEOUT="3") as (
            cv2, maestro_users, alice):
        maestro_users.VIDEO_DECODER = [sys.executable, "-I", "-c", FAKE_DECODER, "slower"]

        def opened_again():
            capture = cv2.VideoCapture(str(alice / "clip.avi"))
            capture.release()
            try:
                assert capture.open(str(alice / "clip.avi"))
            except maestro_users.VideoDecoderEnded as error:
                raise AssertionError(f"the capture opened again had used its loop timeout: {error}") from None
            child = capture._child
            capture.release()
            return child

        assert decoder_left(maestro_users, on_the_server_loop(maestro_users, opened_again))

        # so does the open after a start that took the whole loop timeout; a thread that takes no request stands in
        # for one that hangs
        def opened_after_a_failed_start():
            capture = cv2.VideoCapture()
            original_spawner = dict(maestro_users._spawner)
            stuck = threading.Thread(target=time.sleep, args=(5,), daemon=True)
            stuck.start()
            maestro_users._spawner.update(thread=stuck, requests=queue.SimpleQueue())
            try:
                capture.open(str(alice / "clip.avi"))
            except maestro_users.VideoDecoderEnded as error:
                assert str(error) == "Video decoder ended: clip.avi could not be read (it did not start within 3 s)", \
                    error
            else:
                raise AssertionError("a capture opened without a thread that starts decoders")
            finally:
                maestro_users._spawner.update(original_spawner)
            try:
                assert capture.open(str(alice / "clip.avi"))
            except maestro_users.VideoDecoderEnded as error:
                raise AssertionError(f"the capture opened after a failed start had used its loop timeout: {error}") \
                    from None
            child = capture._child
            capture.release()
            return child

        assert decoder_left(maestro_users, on_the_server_loop(maestro_users, opened_after_a_failed_start))


@check("homes_opencv_a_failed_capture_on_the_server_loop_does_not_wait_for_its_decoder")
def _():
    # on the server's event loop, a capture whose decoder fails returns at once and a thread waits for the decoder:
    # the kernel ends a decoder in an uninterruptible read, such as of a hung network file system, only when that read
    # returns, which a wait that takes 3 seconds stands for here
    with decoder_homes(MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT="2") as (cv2, maestro_users, alice):
        maestro_users.VIDEO_DECODER = [sys.executable, "-I", "-c", FAKE_DECODER, "kind"]

        def failed():
            capture = cv2.VideoCapture(str(alice / "clip.avi"))
            child = capture._child
            wait = child.wait

            def stuck(timeout=None):
                time.sleep(3)
                return wait(timeout)

            child.wait = stuck
            started = time.monotonic()
            try:
                capture.read()
            except maestro_users.VideoDecoderEnded as error:
                return child, time.monotonic() - started, str(error)
            raise AssertionError("the capture took the answer of the wrong kind")

        child, took, ended = on_the_server_loop(maestro_users, failed)
        assert took < 2.0, f"the failed capture waited {took:.1f} s for its decoder on the server's event loop"
        assert ended == "Video decoder ended: clip.avi could not be read (it answered read with the status 0 and " \
                        "the kind 2)", ended
        assert decoder_left(maestro_users, child), maestro_users._decoders
        # a decoder that closed its answers and does not end is waited for at most for what is left of the loop
        # timeout, then ended by that thread
        maestro_users.VIDEO_DECODER = [sys.executable, "-I", "-c", FAKE_DECODER, "close"]

        def closed():
            capture = cv2.VideoCapture(str(alice / "clip.avi"))
            child = capture._child
            started = time.monotonic()
            try:
                capture.read()
            except maestro_users.VideoDecoderEnded as error:
                return child, time.monotonic() - started, str(error)
            raise AssertionError("the capture read a frame from a decoder that ended its answers")

        child, took, ended = on_the_server_loop(maestro_users, closed)
        assert took < 3.5, f"the failed capture waited {took:.1f} s for its decoder on the server's event loop"
        assert ended == "Video decoder ended: clip.avi could not be read (it ended)", ended
        assert decoder_left(maestro_users, child), maestro_users._decoders
        # a decoder that ends on its own within that time is waited for there, so the error names its exit status
        maestro_users.VIDEO_DECODER = [sys.executable, "-I", "-c", FAKE_DECODER, "exit"]
        child, took, ended = on_the_server_loop(maestro_users, closed)
        assert ended == "Video decoder ended: clip.avi could not be read (it ended with the exit status 3)", ended
        assert took < 2.0 and child.returncode == 3, (took, child.returncode)
        assert decoder_left(maestro_users, child), maestro_users._decoders


@check("homes_threads_and_pools_run_as_their_user")
def _():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import maestro_users

    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice")
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        namespace = {"maestro_users": maestro_users, "seen": []}
        exec("def work():\n    seen.append(maestro_users.current_user.get())\n", namespace)
        maestro_users.install_hooks(settings, directory, [namespace])
        seen = namespace["seen"]

        def outside():
            seen.append(maestro_users.current_user.get())

        def started(target):
            thread = threading.Thread(target=target)
            thread.start()
            thread.join()

        with ThreadPoolExecutor(max_workers=1) as pool:
            with as_user("alice", folders["alice"]):
                started(namespace["work"])
                # a thread of other code, such as the engine's long-lived workers, keeps no user
                started(outside)
                pool.submit(outside).result()
            # the pool's thread serves the next task without alice
            pool.submit(outside).result()
            started(namespace["work"])
        assert seen == ["alice", None, "alice", None, None], seen


@check("homes_director_runs_each_pipeline_and_queue_as_its_user")
def _():
    import threading
    import types

    import maestro_users
    import services.director_draft_final as draft_final
    import services.director_pipeline as director

    with tempfile.TemporaryDirectory() as directory:
        homes, folders = homes_tree(directory, "alice", "bob")
        alice, bob = folders["alice"], folders["bob"]
        (bob / "secret.png").write_bytes(b"bob")
        (alice / "own.png").write_bytes(b"alice")
        settings = maestro_users.settings_from_environment(homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
        maestro_users.install_hooks(settings, directory, [vars(director)])
        wgp = types.ModuleType("wgp")
        wgp.server_config = maestro_users.UserConfig({"save_path": str(homes / "queue-outputs")})
        namespace = fake_launch(wgp, {"pipeline-of-alice": "user:alice"})
        wgp.__maestro_workspace_dir__ = lambda: namespace["_workspace_dir"]()
        wgp.__class__ = maestro_users.UserWgp
        # bob's last job left wgp's folder in his Maestro folder
        wgp.save_path = str(bob)
        saved = {name: getattr(director, name) for name in (
            "_run_pipeline", "_run_director_queue", "start_director_queue", "_resolve_director_asset_path", "_wgp",
            "_director_queue_worker", "_director_queue_state", "_director_queue_base", "_load_director_queue_locked",
            "_validate_director_models", "_create_director_video_execution_profile")}
        saved_final, saved_child = draft_final._render_final_worker, draft_final._make_final_child
        saved_launch = sys.modules.pop("launch", None)
        release, alice_renders = threading.Event(), threading.Event()
        seen = {}

        def rendering(pid, resume=False):
            # the rendering, which needs a GPU: what start_pipeline and the worker chose before it
            from launch import _workspace_dir

            user = maestro_users.current_user.get()
            with director._pipeline_lock:
                out_dir = (director._pipelines.get(pid) or {}).get("out_dir")
            seen[pid] = (user, director._wgp.save_path, _workspace_dir(), out_dir)
            if user == "alice" and pid != "pipeline-of-alice":
                alice_renders.set()
                release.wait(30)
            with director._pipeline_lock:
                if pid in director._pipelines:
                    director._pipelines[pid]["status"] = "completed"
                director._pipeline_threads.pop(pid, None)

        # in the place of upstream's _run_pipeline, whose module a thread of a user's work starts in
        rendering.__wrapped__ = saved["_run_pipeline"]

        def final(child_id, base_out_dir):
            seen[child_id] = maestro_users.current_user.get()

        final.__wrapped__ = saved_final

        def entries(base):
            with director._director_queue_lock:
                return {entry["id"]: entry["status"] for entry in director._load_director_queue_locked(base)["entries"]}

        try:
            director._run_pipeline, director._wgp = rendering, wgp
            draft_final._render_final_worker = final
            # the Final upstream validates and registers from the saved project, which needs rendered clips
            draft_final._make_final_child = lambda out_dir, pipeline_id, preset: (f"child-of-{pipeline_id}", preset)
            # the checks of the models and of the GPU's memory, which need the engine
            director._validate_director_models = lambda *args, **kwargs: None
            director._create_director_video_execution_profile = lambda *args, **kwargs: {}
            maestro_users.bind_launch(namespace, wgp.server_config)
            maestro_users.bind_director(director, namespace, draft_final)
            maestro_users.publish_launch(namespace)
            # a pipeline worker started without a user, as at a restart, renders as the owner of the pipeline
            director._start_pipeline_worker("pipeline-of-alice")
            deadline = time.time() + 30
            while "pipeline-of-alice" not in seen and time.time() < deadline:
                time.sleep(0.1)
            assert seen["pipeline-of-alice"] == ("alice", str(alice), str(alice), None), seen
            # each user's Director queue runs upstream's loop and start_pipeline as its user, in his folder,
            # and bob's queue neither pauses nor takes over alice's while her project renders
            for user in ("alice", "bob"):
                with as_user(user, folders[user]):
                    with director._director_queue_lock:
                        director._load_director_queue_locked(str(folders[user]))["entries"].append(
                            {"id": f"entry-of-{user}", "status": "held", "params": {"scene_description": user}})
                    assert director.start_director_queue(str(folders[user]))["running"] is True
                if user == "alice":
                    assert alice_renders.wait(30), f"alice's queue started no project: {entries(str(alice))}"
            time.sleep(2.5)
            assert entries(str(alice)) == {"entry-of-alice": "running"}, entries(str(alice))
            release.set()
            deadline = time.time() + 60
            while time.time() < deadline and (entries(str(alice)), entries(str(bob))) != (
                    {"entry-of-alice": "completed"}, {"entry-of-bob": "completed"}):
                time.sleep(0.2)
            assert entries(str(alice)) == {"entry-of-alice": "completed"}, entries(str(alice))
            assert entries(str(bob)) == {"entry-of-bob": "completed"}, entries(str(bob))
            for user in ("alice", "bob"):
                folder = str(folders[user])
                runs = [value for pid, value in seen.items() if pid != "pipeline-of-alice" and isinstance(value, tuple)
                        and value[0] == user]
                assert runs == [(user, folder, folder, folder)], (user, seen)
                assert list(folders[user].glob("_director_pipeline_*.json")), f"no project file in {user}'s folder"
            # a Final of alice's pipeline is hers: it runs as alice and is recorded as hers
            with director._pipeline_lock:
                director._pipelines["final-of-alice"] = {"_director_source_pipeline_id": "pipeline-of-alice"}
            draft_final._render_final_worker("final-of-alice", str(alice))
            assert seen["final-of-alice"] == "alice", seen
            assert namespace["_agent_access_backend"].resource_owner("pipeline", "final-of-alice") == {
                "principal_id": "user:alice"}
            # and it is recorded as hers before the route answers
            with as_user("alice", alice):
                created = draft_final.finalize_pipeline(str(alice), "pipeline-of-alice", "720p")
            assert created["pipeline_id"] == "child-of-pipeline-of-alice", created
            assert namespace["_agent_access_backend"].resource_owner("pipeline", "child-of-pipeline-of-alice") == {
                "principal_id": "user:alice"}
            # an asset of the Director comes from the user's own folder only
            with as_user("alice", alice):
                assert director._resolve_director_asset_path(str(alice / "own.png"), str(alice)) == str(alice / "own.png")
                assert director._resolve_director_asset_path(str(bob / "secret.png"), str(alice)) is None
        finally:
            release.set()
            for name, value in saved.items():
                setattr(director, name, value)
            draft_final._render_final_worker, draft_final._make_final_child = saved_final, saved_child
            with director._pipeline_lock:
                for pid in list(seen):
                    director._pipelines.pop(pid, None)
                    director._pipeline_threads.pop(pid, None)
            sys.modules.pop("launch", None)
            if saved_launch is not None:
                sys.modules["launch"] = saved_launch


@check("homes_launcher_refuses_output_folders_in_maestro_config")
def _():
    import maestro_serve

    assert maestro_serve.homes_override({"video_profile": 4}) == {
        "video_profile": 4, "save_path": "outputs", "image_save_path": "outputs", "audio_save_path": "outputs"}
    for setting in maestro_serve.OUTPUT_SETTINGS:
        try:
            maestro_serve.homes_override({setting: "/output"})
        except maestro_serve.ConfigurationError as error:
            assert "MAESTRO_CONFIG" in str(error) and setting in str(error), error
        else:
            raise AssertionError(f"MAESTRO_CONFIG with {setting} was accepted with per-user homes")
    saved = os.environ.get("MAESTRO_HOMES")
    os.environ["MAESTRO_HOMES"] = "relative"
    try:
        maestro_serve.homes_settings()
    except maestro_serve.ConfigurationError as error:
        assert "MAESTRO_HOMES" in str(error), error
    else:
        raise AssertionError("a relative MAESTRO_HOMES was accepted")
    finally:
        if saved is None:
            os.environ.pop("MAESTRO_HOMES")
        else:
            os.environ["MAESTRO_HOMES"] = saved


# Runs maestro_serve.main() in its own process with the engine, the server and,
# for the legacy mode, the steps of the start replaced by recorders; prints what
# it saw as JSON. argv: legacy | homes
MAIN_PROBE = r'''
import json, os, runpy, sys, types
sys.path.insert(0, "/opt/maestro/src/app")
# main() takes the source off sys.path; the legacy probe's app directory is empty,
# so main() finds the modules it imports only where the probe imported them first
import maestro_off_loop, maestro_serve, uvicorn
try:
    import maestro_llm_timeout
except ImportError:  # an image without the read timeout setting
    pass
try:
    import maestro_resume
except ImportError:  # an image without the resume after a restart
    pass

mode = sys.argv[1]
calls = []
api = types.SimpleNamespace(name="api")
namespace = {"api": api, "install_quiet_access_filter": lambda: calls.append(["quiet"])}
runpy.run_path = lambda path, run_name=None: calls.append(["run_path", os.path.basename(path), run_name]) or namespace
if mode == "homes":
    import maestro_users

    # the binding itself is checked on its own; here: called once, with what runpy returned
    maestro_users.install = lambda launch, settings: calls.append(
        ["install", launch is namespace, settings.queue_dir, os.getcwd()])
served = []
uvicorn.run = lambda app, host, port: served.append(app)
if mode == "legacy":
    app_dir = sys.argv[2]
    def recorder(name, result=None):
        def record(*args, **kwargs):
            calls.append([name, [str(arg) for arg in args], sorted(kwargs)])
            return result
        return record
    maestro_serve.prepare_state = recorder("prepare_state", maestro_serve.Path(app_dir))
    maestro_serve.ensure_machine_id = recorder("ensure_machine_id")
    maestro_serve.link_directories = recorder("link_directories")
    maestro_serve.write_configuration = recorder("write_configuration")
maestro_serve.main()
umask = os.umask(0)
health = served[0]
outer = getattr(health, "app", None)
inner = getattr(outer, "app", None)
print(json.dumps({
    "calls": calls, "umask": umask, "health": type(health).__name__, "outer": type(outer).__name__,
    "inner": type(inner).__name__,
    "inner_is_api": inner is api, "scoped_is_api": getattr(inner, "app", None) is api, "cwd": os.getcwd(),
    # the read timeout of the language model main() configured, None where it configured none
    "llm_timeout": getattr(sys.modules.get("maestro_llm_timeout"), "seconds", lambda: None)(),
}))
'''


def run_main_probe(mode, environment, *arguments):
    result = subprocess.run([sys.executable, "-c", MAIN_PROBE, mode, *arguments], capture_output=True, text=True,
                            env=environment)
    assert result.returncode == 0, f"main() of the {mode} mode exited {result.returncode}: {result.stderr[-1500:]}"
    return json.loads(result.stdout.strip().splitlines()[-1])


def directory_state(path):
    return sorted((entry.name, entry.stat(follow_symlinks=False).st_mtime_ns) for entry in os.scandir(path))


@check("launcher_without_homes_is_unchanged")
def _():
    with tempfile.TemporaryDirectory() as directory:
        seen = run_main_probe("legacy", homes_environment(), directory)
    assert seen["calls"] == [
        ["prepare_state", [], []],
        ["ensure_machine_id", [directory], []],
        ["link_directories", [directory], []],
        ["write_configuration", [directory, "{}", "{}"], []],
        ["run_path", "launch.py", "maestro_launch"],
        ["quiet"],
    ], seen["calls"]
    assert seen["health"] == "HealthProbe" and seen["outer"] == "ForwardedPrefix" and seen["inner_is_api"], seen
    assert seen["umask"] == 0o022, oct(seen["umask"])
    assert seen["cwd"] == directory, seen


@check("launcher_with_homes_runs_from_the_queue_and_leaves_state_and_output")
def _():
    import maestro_serve

    before = {path: directory_state(path) for path in ("/state", "/output")}
    with tempfile.TemporaryDirectory() as directory:
        homes, queue = Path(directory) / "homes", Path(directory) / "queue"
        homes.mkdir()
        (queue / "app").mkdir(parents=True)
        # a configuration that points the outputs elsewhere, as an earlier start may have left
        (queue / "app" / "wgp_config.json").write_text(json.dumps({"save_path": "/output", "video_profile": 4}))
        # the Agent Access binding of an earlier container
        runtime_file = queue / "app" / maestro_serve.AGENT_ACCESS_RUNTIME
        runtime_file.parent.mkdir(parents=True)
        runtime_file.write_text(json.dumps({"installation_binding": "old", "kept": 1}))
        seen = run_main_probe("homes", homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_QUEUE_DIR=str(queue), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24",
        ))
        assert (seen["health"] == "HealthProbe" and seen["outer"] == "ForwardedPrefix" and seen["inner"] == "UserScope"
                and seen["scoped_is_api"]), seen
        assert seen["calls"][-2:] == [["quiet"], ["install", True, str(queue), str(queue / "app")]], seen["calls"]
        assert seen["umask"] == 0o007, oct(seen["umask"])
        assert seen["cwd"] == str(queue / "app"), seen
        assert (queue / "app" / "launch.py").is_file()
        assert os.path.realpath(queue / "app" / "outputs") == str(queue / "outputs")
        # created after the umask: readable and writable for the group, nothing for others
        assert (queue / "outputs").stat().st_mode & 0o777 == 0o770, oct((queue / "outputs").stat().st_mode)
        configuration = json.loads((queue / "app" / "wgp_config.json").read_text())
        assert configuration == {"save_path": "outputs", "image_save_path": "outputs", "audio_save_path": "outputs",
                                 "video_profile": 4}, configuration
        runtime = json.loads(runtime_file.read_text())
        assert runtime == {"kept": 1}, runtime
    assert {path: directory_state(path) for path in ("/state", "/output")} == before, "the start touched /state or /output"


@check("launcher_applies_the_llm_timeout_at_the_start")
def _():
    # main() reads services.llm_timeout_seconds after MAESTRO_CONFIG is merged
    # and before launch.py runs; an invalid value stops the start with its name
    with tempfile.TemporaryDirectory() as directory:
        assert run_main_probe("legacy", homes_environment(), directory)["llm_timeout"] == 600
    with tempfile.TemporaryDirectory() as directory:
        homes, queue = Path(directory) / "homes", Path(directory) / "queue"
        homes.mkdir()
        (queue / "app").mkdir(parents=True)
        (queue / "app" / "wgp_config.json").write_text(json.dumps({"video_profile": 4}))
        seen = run_main_probe("homes", homes_environment(
            MAESTRO_HOMES=str(homes), MAESTRO_QUEUE_DIR=str(queue), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24",
            MAESTRO_CONFIG=json.dumps({"services": {"llm_timeout_seconds": 2400}}),
        ))
        assert seen["llm_timeout"] == 2400, seen
    with tempfile.TemporaryDirectory() as directory:
        homes, queue = Path(directory) / "homes", Path(directory) / "queue"
        homes.mkdir()
        (queue / "app").mkdir(parents=True)
        (queue / "app" / "wgp_config.json").write_text(json.dumps({"video_profile": 4}))
        result = subprocess.run(
            [sys.executable, "-c", MAIN_PROBE, "homes"], capture_output=True, text=True, env=homes_environment(
                MAESTRO_HOMES=str(homes), MAESTRO_QUEUE_DIR=str(queue), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24",
                MAESTRO_CONFIG=json.dumps({"services": {"llm_timeout_seconds": 0}}),
            ))
        assert result.returncode != 0, f"the start accepted services.llm_timeout_seconds 0: {result.stdout[-1500:]}"
        assert "services.llm_timeout_seconds must be a number of seconds above 0" in result.stderr, result.stderr[-1500:]
        assert "run_path" not in result.stdout, "launch.py ran despite the invalid setting"


@check("resume_limit_from_the_environment")
def _():
    # MAESTRO_RESUME_LIMIT bounds the stops a recovered job may cause; the
    # launcher stops at the start on an invalid value, before launch.py runs
    import maestro_resume

    assert maestro_resume.limit({}) == 3
    assert maestro_resume.limit({"MAESTRO_RESUME_LIMIT": " "}) == 3
    assert maestro_resume.limit({"MAESTRO_RESUME_LIMIT": " 0 "}) == 0
    assert maestro_resume.limit({"MAESTRO_RESUME_LIMIT": "5"}) == 5
    for value in ("-1", "three", "1.5", "²", "٣"):
        try:
            maestro_resume.limit({"MAESTRO_RESUME_LIMIT": value})
        except ValueError as error:
            assert str(error) == f"MAESTRO_RESUME_LIMIT must be a whole number of at least 0, not {value!r}", error
        else:
            raise AssertionError(f"MAESTRO_RESUME_LIMIT={value} was accepted")
    with tempfile.TemporaryDirectory() as directory:
        result = subprocess.run([sys.executable, "-c", MAIN_PROBE, "legacy", directory], capture_output=True, text=True,
                                env=homes_environment(MAESTRO_RESUME_LIMIT="three"))
    assert result.returncode != 0, f"the start accepted MAESTRO_RESUME_LIMIT=three: {result.stdout[-1500:]}"
    assert "MAESTRO_RESUME_LIMIT must be a whole number of at least 0, not 'three'" in result.stderr, result.stderr[-1500:]
    assert "run_path" not in result.stdout, "launch.py ran despite the invalid setting"


@check("resume_relies_on_no_registered_backend")
def _():
    import ast

    # an earlier backend in settings/agent-access/backend.json makes backend.registry() mark the recovered jobs
    # interrupted, so resume would skip them; launch.py registers one, and its shutdown writes one, only as __main__
    tree = ast.parse((APP / "launch.py").read_text(encoding="utf-8"))
    mains = [node for node in tree.body if isinstance(node, ast.If)
             and ast.unparse(node.test) in ("__name__ == '__main__'", '__name__ == "__main__"')]
    inside = {id(node) for main in mains for node in ast.walk(main)}
    registers = [call for call in ast.walk(tree) if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                 and call.func.attr in ("register_backend", "shutdown")
                 and ast.unparse(call.func.value) in ("_agent_access_runtime", "_agent_access_backend")]
    assert registers, "launch.py no longer registers its Agent Access backend through _agent_access_runtime"
    outside = sorted(call.lineno for call in registers if id(call) not in inside)
    assert not outside, f"launch.py registers its Agent Access backend outside __main__, at lines {outside}"
    # maestro_serve runs launch.py under another name, so that block never runs, and registers no backend itself
    serve = ast.parse((APP / "maestro_serve.py").read_text(encoding="utf-8"))
    runs = [call for call in ast.walk(serve) if isinstance(call, ast.Call) and ast.unparse(call.func) == "runpy.run_path"]
    names = [ast.literal_eval(keyword.value) for call in runs for keyword in call.keywords if keyword.arg == "run_name"]
    assert len(runs) == 1 and len(names) == 1 and names[0] != "__main__", (len(runs), names)
    for path in sorted(APP.glob("maestro_*.py")):
        assert "register_backend" not in path.read_text(encoding="utf-8"), f"{path.name} registers a backend"


# the jobs of the Studio queue as Maestro left them when it stopped, by owner: (id, owner, status, created_at, extra)
STOPPED_QUEUE = (
    ("job-ah", "alice", "held", 0, {"message": "Ready — enhance when queue starts"}),
    ("job-bc", "bob", "running", 0.5, {"maestro_stops": 3}),
    ("job-a1", "alice", "queued", 1, {}),
    ("job-b1", "bob", "running", 2, {}),
    # started and put back into the queue, so the archive holds it as queued with the mark of its start
    ("job-a2", "alice", "queued", 3, {"maestro_started": True, "maestro_stops": 2}),
    # waited in the queue, so its earlier stops do not keep it held
    ("job-q", "bob", "queued", 4, {"maestro_stops": 5}),
)

# a _run_generation that waits for the generation slot, starts its job as upstream's does and records it, its folder,
# its user and its parameters; it runs while hold is clear, and a job with the parameter finish completes, which the
# terminal listener of launch.py saves
RESTART_RUN = r'''
def _run_generation(job_id):
    job = _jobs[job_id]
    with slot:
        if try_start(job, message="Starting"):
            ran.append((job_id, wgp.server_config.get("save_path"), maestro_users.current_user.get()))
            run_params[job_id] = json.loads(json.dumps(job["params"]))
            hold.wait(120)
            if job["params"].get("finish"):
                finish_job(job, "completed", message="Completed")
'''

# the terminal listeners restarted_launch registered in job_lifecycle, which forget_restart_listeners removes
RESTART_LISTENERS = []


def forget_restart_listeners():
    from services import job_lifecycle

    while RESTART_LISTENERS:
        job_lifecycle.unregister_terminal_listener(RESTART_LISTENERS.pop())


def register_restart_listener(listener):
    from services import job_lifecycle

    job_lifecycle.register_terminal_listener(listener)
    RESTART_LISTENERS.append(listener)


def restarted_launch(app, wgp, owners):
    """launch.py after a restart over the Studio queue of app: the statements of the image's launch.py that create the
    archive, recover the jobs, register the archive as a terminal listener and start the jobs with the server,
    upstream's _run_held_studio_jobs and job lifecycle, and RESTART_RUN, on fake_launch"""
    import ast
    import types

    import maestro_users
    from services import job_lifecycle

    # the module that keeps the queue runs from the app directory, as in the image, where the audit lets it write
    keeper_file = app / "services" / "studio_enhancement.py"
    keeper_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(APP / "services" / "studio_enhancement.py", keeper_file)
    spec = importlib.util.spec_from_file_location("studio_enhancement_of_the_app", keeper_file)
    keeper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(keeper)
    from services.agent_access.jobs import JobRegistry

    # the archive of an earlier launch writes no more, as at a restart
    forget_restart_listeners()
    namespace = fake_launch(wgp, owners)
    namespace["_agent_access_backend"].registry = lambda recovered: JobRegistry(recovered)
    hold = threading.Event()
    hold.set()
    namespace.update(
        Path=Path, _app_dir=str(app), StudioJobArchive=keeper.StudioJobArchive, maestro_users=maestro_users, pushed=[],
        slot=threading.Lock(), hold=hold, run_params={}, register_terminal_listener=register_restart_listener,
        **{name: getattr(job_lifecycle, name) for name in ("snapshot_job", "release_held", "try_start", "finish_job")})
    namespace["_web_push"] = types.SimpleNamespace(dispatch=lambda **message: namespace["pushed"].append(message))
    exec(RESTART_RUN, namespace)
    tree = ast.parse((APP / "launch.py").read_text(encoding="utf-8"))
    wanted = {"_maestro_resume", "_studio_job_archive", "_jobs", "_run_held_studio_jobs", "startup", "listener"}
    picked = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = {alias.asname for alias in node.names}
        elif isinstance(node, ast.Assign):
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = {node.target.id}
        elif isinstance(node, ast.FunctionDef):
            names = {node.name}
        elif isinstance(node, ast.Expr) and "_maestro_resume.resume" in ast.unparse(node):
            names = {"startup"}
        elif isinstance(node, ast.Expr) and ast.unparse(node) == "register_terminal_listener(_studio_job_archive.save)":
            # the terminal listener through which a job that ended leaves the archive
            names = {"listener"}
        else:
            names = set()
        for name in names & wanted:
            picked.setdefault(name, []).append(node)
    counts = {name: len(picked.get(name, [])) for name in sorted(wanted)}
    assert counts == {name: 1 for name in sorted(wanted)}, f"the image's launch.py at its top level: {counts}"
    nodes = sorted((nodes[0] for nodes in picked.values()), key=lambda node: node.lineno)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP / "launch.py"), "exec"), namespace)
    return namespace


def stopped_queue(app):
    """app with the Studio queue of STOPPED_QUEUE; returns the owners for fake_launch"""
    queue = app / "settings" / "studio_queue"
    queue.mkdir(parents=True)
    for job_id, _owner, status, created_at, extra in STOPPED_QUEUE:
        job = {"id": job_id, "kind": "generation", "status": status, "created_at": created_at, "message": "",
               "params": {"prompt": job_id}, "enhancement": {"state": "complete"}, **extra}
        (queue / f"{job_id}.json").write_text(json.dumps(job), encoding="utf-8")
    return {job_id: f"user:{owner}" for job_id, owner, *_rest in STOPPED_QUEUE}


def start_server(namespace):
    """starts the server of namespace, waits for the jobs it releases, and returns the ids it released"""
    from fastapi.testclient import TestClient

    import maestro_resume

    released = []
    original = maestro_resume.resume

    def resume(*arguments, **options):
        released.extend(original(*arguments, **options)[0])

    maestro_resume.resume = resume
    try:
        with TestClient(namespace["api"]):
            deadline = time.time() + 30
            while released and not namespace["pushed"] and time.time() < deadline:
                time.sleep(0.05)
    finally:
        maestro_resume.resume = original
    assert not released or namespace["pushed"], f"the jobs {released} did not finish within 30 s: {namespace['ran']}"
    return released


def stored_queue(app):
    """the jobs of the Studio queue in app, as the archive holds them, by id"""
    return {path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in (app / "settings" / "studio_queue").glob("*.json")}


@check("restart_starts_the_recovered_studio_jobs_in_their_order")
def _():
    import types

    saved = os.environ.pop("MAESTRO_RESUME_LIMIT", None)
    with tempfile.TemporaryDirectory() as directory:
        app = Path(directory) / "app"
        wgp = types.ModuleType("wgp")
        wgp.server_config = {"save_path": str(Path(directory) / "outputs")}
        stopped_queue(app)
        try:
            namespace = restarted_launch(app, wgp, {})
            jobs = namespace["_jobs"]
            # upstream holds each queued and running job at the start; nothing runs before the server starts
            assert {job_id: (job["status"], job["message"]) for job_id, job in jobs.items()} == {
                "job-ah": ("held", "Ready — enhance when queue starts"),
                **{job_id: ("held", "Recovered after restart — ready to resume")
                   for job_id in ("job-bc", "job-a1", "job-b1", "job-a2", "job-q")}}, jobs
            assert namespace["ran"] == [], namespace["ran"]
            assert start_server(namespace) == ["job-a1", "job-b1", "job-a2", "job-q"]
            outputs = str(Path(directory) / "outputs")
            assert namespace["ran"] == [(job_id, outputs, None) for job_id in ("job-a1", "job-b1", "job-a2", "job-q")], \
                namespace["ran"]
            held = "Held: Maestro stopped {} times while this job ran, more often than MAESTRO_RESUME_LIMIT ({}) allows. " \
                   "Start queue runs it again."
            assert (jobs["job-ah"]["status"], jobs["job-ah"]["message"]) == ("held", "Ready — enhance when queue starts")
            assert (jobs["job-bc"]["status"], jobs["job-bc"]["message"]) == ("held", held.format(4, 3)), jobs["job-bc"]
            stored = stored_queue(app)
            assert (stored["job-ah"]["status"], stored["job-ah"]["message"]) == ("held", "Ready — enhance when queue starts")
            assert (stored["job-bc"]["status"], stored["job-bc"]["message"], stored["job-bc"]["maestro_stops"]) == (
                "held", held.format(4, 3), 4), stored["job-bc"]
            # each job that ran is marked started in the archive, so a stop during its run counts
            assert {job_id: (stored[job_id]["status"], stored[job_id].get("maestro_started"),
                             stored[job_id].get("maestro_stops"))
                    for job_id in ("job-a1", "job-b1", "job-a2", "job-q")} == {
                "job-a1": ("running", True, None), "job-b1": ("running", True, 1), "job-a2": ("running", True, 3),
                "job-q": ("running", True, 5)}, stored
            # Maestro stops while they run; with MAESTRO_RESUME_LIMIT=1 only the job with its first stop runs again
            os.environ["MAESTRO_RESUME_LIMIT"] = "1"
            namespace = restarted_launch(app, wgp, {})
            jobs = namespace["_jobs"]
            assert start_server(namespace) == ["job-a1"]
            assert namespace["ran"] == [("job-a1", outputs, None)], namespace["ran"]
            stored = stored_queue(app)
            for job_id, stops in (("job-b1", 2), ("job-a2", 4), ("job-q", 6)):
                assert (jobs[job_id]["status"], jobs[job_id]["message"]) == ("held", held.format(stops, 1)), jobs[job_id]
                assert (stored[job_id]["status"], stored[job_id]["maestro_stops"]) == ("held", stops), stored[job_id]
            assert (stored["job-bc"]["status"], stored["job-bc"]["message"]) == ("held", held.format(4, 3))
            assert (stored["job-ah"]["status"], stored["job-ah"]["message"]) == ("held", "Ready — enhance when queue starts")
            # the next stop holds job-a1 as well, and a job held at the stop stays held
            namespace = restarted_launch(app, wgp, {})
            assert start_server(namespace) == [] and namespace["ran"] == []
            stored = stored_queue(app)
            assert (stored["job-a1"]["status"], stored["job-a1"]["maestro_stops"]) == ("held", 2), stored["job-a1"]
            assert {job_id: job["status"] for job_id, job in stored.items()} == {job_id: "held" for job_id in stored}
        finally:
            forget_restart_listeners()
            os.environ.pop("MAESTRO_RESUME_LIMIT", None)
            if saved is not None:
                os.environ["MAESTRO_RESUME_LIMIT"] = saved


@check("homes_restart_starts_the_recovered_jobs_of_each_user_as_that_user")
def _():
    import types

    import maestro_users

    saved = os.environ.pop("MAESTRO_RESUME_LIMIT", None)
    try:
        with tempfile.TemporaryDirectory() as directory:
            homes, folders = homes_tree(directory, "alice", "bob")
            app = Path(directory) / "app"
            owners = stopped_queue(app)
            # a job of carol, whose Maestro folder the operator removed, and one for which no owner is recorded
            owners["job-q"] = "user:carol"
            (app / "settings" / "studio_queue" / "job-o.json").write_text(json.dumps({
                "id": "job-o", "kind": "generation", "status": "queued", "created_at": 5, "message": "",
                "params": {"prompt": "job-o"}, "enhancement": {"state": "complete"}}), encoding="utf-8")
            wgp = types.ModuleType("wgp")
            wgp.server_config = maestro_users.UserConfig({"save_path": str(homes / "queue-outputs"), "services": {}})
            namespace = restarted_launch(app, wgp, owners)
            settings = maestro_users.settings_from_environment(homes_environment(
                MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))
            maestro_users.install_hooks(settings, str(app), [namespace])
            maestro_users.bind_launch(namespace, wgp.server_config)
            assert start_server(namespace) == ["job-a1", "job-b1", "job-a2", "job-q"]
            # one queue in the order of submission, each job in the folder and as the user who submitted it
            assert namespace["ran"] == [
                ("job-a1", str(folders["alice"]), "alice"), ("job-b1", str(folders["bob"]), "bob"),
                ("job-a2", str(folders["alice"]), "alice")], namespace["ran"]
            jobs, stored = namespace["_jobs"], stored_queue(app)
            assert (jobs["job-ah"]["status"], jobs["job-ah"]["message"]) == ("held", "Ready — enhance when queue starts")
            assert jobs["job-bc"]["status"] == "held" and "Maestro stopped 4 times" in jobs["job-bc"]["message"]
            # the mark of the start is written in the user's context, where the audit lets only the archive write
            assert all(stored[job_id]["maestro_started"] is True and stored[job_id]["status"] == "running"
                       for job_id in ("job-a1", "job-b1", "job-a2")), stored
            # the job of a user without a folder fails through upstream's queue, with the reason, and stays for display
            missing = "the Maestro folder of carol does not exist or is reached through a link"
            assert jobs["job-q"]["status"] == "failed" and missing in jobs["job-q"]["error"], jobs["job-q"]
            assert stored["job-q"]["status"] == "failed" and missing in stored["job-q"]["error"], stored["job-q"]
            # a job without a recorded owner runs as nobody, so it stays held with the reason
            unowned = ("Held: Maestro has no record of the user who submitted this job, so it does not start it on its "
                       "own after the restart.")
            assert (jobs["job-o"]["status"], jobs["job-o"]["message"]) == ("held", unowned), jobs["job-o"]
            assert (stored["job-o"]["status"], stored["job-o"]["message"]) == ("held", unowned), stored["job-o"]
            # the queue stays in the app directory
            assert not list(folders["alice"].rglob("job-*")) and not list(folders["bob"].rglob("job-*"))
    finally:
        forget_restart_listeners()
        if saved is not None:
            os.environ["MAESTRO_RESUME_LIMIT"] = saved


# ordinary Studio jobs as they are submitted, without enhancement: (id, status, created_at, owner, parameters)
SUBMITTED_JOBS = (
    ("job-held", "held", 1, "alice", {"prompt": "a lighthouse at dusk", "model_type": "ltx2", "seed": 7,
                                     "resolution": "1280x720", "_deferred_generation_prepare": True}),
    ("job-done", "queued", 2, "bob", {"prompt": "a quiet harbour", "model_type": "wan", "seed": 10, "finish": True}),
    ("job-run", "queued", 3, "bob", {"prompt": "waves on rocks", "model_type": "ltx2", "seed": 8,
                                    "image_start": "uploads/rock.png", "video_length": 121}),
    ("job-wait", "queued", 4, "alice", {"prompt": "gulls over the sea", "model_type": "wan", "seed": 9,
                                       "activated_loras": ["gulls.safetensors"]}),
)


def submitted_job(job_id, status, created_at, params, out_dir):
    """a Studio job as launch.py's _prepare_generation_submission registers it"""
    return {"id": job_id, "status": status, "show_in_gallery": status != "held", "progress": 0, "step": 0,
            "total_steps": 0, "phase": "", "created_at": created_at, "client_submission_id": None,
            "message": "Ready - waiting for Start Queue" if status == "held" else "Queued",
            "params": json.loads(json.dumps(params)), "output_files": [], "error": None, "workspace": "default",
            "out_dir": out_dir}


def submit_and_stop(namespace, app, homes_of=None):
    """submits SUBMITTED_JOBS to the running server of namespace as their owners, the way launch.py starts them, and
    returns a copy of the Studio queue as Maestro leaves it when it stops while job-run runs and job-wait waits"""
    jobs, run = namespace["_jobs"], namespace["_run_generation"]

    def as_owner(owner, function, *arguments):
        if homes_of is None:
            return function(*arguments)
        with as_user(owner, homes_of[owner]):
            return function(*arguments)

    def submit(job_id, status, created_at, owner, params):
        as_owner(owner, jobs.__setitem__, job_id,
                 submitted_job(job_id, status, created_at, params, namespace["wgp"].server_config.get("save_path")))

    workers = []
    for job_id, status, created_at, owner, params in SUBMITTED_JOBS:
        if job_id == "job-run":
            namespace["hold"].clear()
        submit(job_id, status, created_at, owner, params)
        if status == "queued":
            worker = threading.Thread(target=run, args=(job_id,), daemon=True)
            worker.start()
            workers.append(worker)
            if job_id == "job-done":
                worker.join(30)
    queue = app / "settings" / "studio_queue"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not (jobs["job-run"]["status"] == "running" and (queue / "job-wait.json").is_file()
                                              and stored_queue(app).get("job-run", {}).get("maestro_started")):
        time.sleep(0.05)
    stopped = Path(str(app) + "-stopped")
    shutil.copytree(queue, stopped / "settings" / "studio_queue")
    namespace["hold"].set()
    for worker in workers:
        worker.join(30)
    return stopped


def check_kept_queue(stopped, out_dir):
    """the Studio queue Maestro left: each held, waiting and running job with all its parameters, none that completed"""
    stored = stored_queue(stopped)
    assert sorted(stored) == ["job-held", "job-run", "job-wait"], sorted(stored)
    submitted = {job_id: (status, params) for job_id, status, _created, _owner, params in SUBMITTED_JOBS}
    for job_id, status in (("job-held", "held"), ("job-run", "running"), ("job-wait", "queued")):
        job = stored[job_id]
        assert (job["status"], job["params"], job["out_dir"], job["maestro_kept"]) == (
            status, submitted[job_id][1], out_dir, True), job
    assert stored["job-run"]["maestro_started"] is True and "maestro_started" not in stored["job-wait"], stored


@check("restart_keeps_the_ordinary_studio_jobs_with_their_parameters")
def _():
    import types

    import maestro_resume

    saved = os.environ.pop("MAESTRO_RESUME_LIMIT", None)
    try:
        with tempfile.TemporaryDirectory() as directory:
            app = Path(directory) / "app"
            outputs = str(Path(directory) / "outputs")
            wgp = types.ModuleType("wgp")
            wgp.server_config = {"save_path": outputs}
            namespace = restarted_launch(app, wgp, {})
            assert start_server(namespace) == []
            stopped = submit_and_stop(namespace, app)
            check_kept_queue(stopped, outputs)
            # a job of a Director pipeline and a job of another kind run in their own flows, so none is kept
            archive = namespace["_studio_job_archive"]
            for job_id, extra in (("job-pipeline", {"params": {"prompt": "a", "_director_pipeline_id": "p1"}}),
                                  ("job-export", {"kind": "editor_export", "params": {}})):
                job = {"id": job_id, "status": "queued", "created_at": 5, **extra}
                maestro_resume.keep(archive, job, ("queued",))
                assert maestro_resume.KEPT not in job and not (app / "settings" / "studio_queue" / f"{job_id}.json").exists()
            # after the restart the waiting and the running job run again with the same parameters, in their order;
            # the job its user queued held stays held
            namespace = restarted_launch(stopped, wgp, {})
            jobs = namespace["_jobs"]
            assert {job_id: (job["status"], job["message"]) for job_id, job in jobs.items()} == {
                "job-held": ("held", "Ready - waiting for Start Queue"),
                "job-run": ("held", "Recovered after restart — ready to resume"),
                "job-wait": ("held", "Recovered after restart — ready to resume")}, jobs
            assert start_server(namespace) == ["job-run", "job-wait"]
            assert [job_id for job_id, *_rest in namespace["ran"]] == ["job-run", "job-wait"], namespace["ran"]
            submitted = {job_id: params for job_id, _status, _created, _owner, params in SUBMITTED_JOBS}
            assert namespace["run_params"] == {job_id: submitted[job_id] for job_id in ("job-run", "job-wait")}, \
                namespace["run_params"]
            assert jobs["job-held"]["status"] == "held"
    finally:
        forget_restart_listeners()
        if saved is not None:
            os.environ["MAESTRO_RESUME_LIMIT"] = saved


@check("homes_restart_keeps_the_ordinary_jobs_of_each_user_and_runs_them_as_that_user")
def _():
    import types

    import maestro_users

    saved = os.environ.pop("MAESTRO_RESUME_LIMIT", None)
    try:
        with tempfile.TemporaryDirectory() as directory:
            homes, folders = homes_tree(directory, "alice", "bob")
            app = Path(directory) / "app"
            owners = {job_id: f"user:{owner}" for job_id, _status, _created, owner, _params in SUBMITTED_JOBS}
            settings = maestro_users.settings_from_environment(homes_environment(
                MAESTRO_HOMES=str(homes), MAESTRO_TRUSTED_PROXIES="10.0.1.0/24"))

            def launched(app_dir):
                wgp = types.ModuleType("wgp")
                wgp.server_config = maestro_users.UserConfig({"save_path": str(homes / "queue-outputs"), "services": {}})
                namespace = restarted_launch(app_dir, wgp, owners)
                maestro_users.install_hooks(settings, str(app_dir), [namespace])
                maestro_users.bind_launch(namespace, wgp.server_config)
                return namespace

            namespace = launched(app)
            assert start_server(namespace) == []
            # each user submits in his own request; the archive writes in the queue directory, as for every user
            stopped = submit_and_stop(namespace, app, folders)
            check_kept_queue(stopped, str(homes / "queue-outputs"))
            assert not list(folders["alice"].rglob("job-*")) and not list(folders["bob"].rglob("job-*"))
            namespace = launched(stopped)
            assert start_server(namespace) == ["job-run", "job-wait"]
            # each job runs again in the folder and as the user who submitted it
            assert [entry[:3] for entry in namespace["ran"]] == [
                ("job-run", str(folders["bob"]), "bob"), ("job-wait", str(folders["alice"]), "alice")], namespace["ran"]
            assert namespace["_jobs"]["job-held"]["status"] == "held"
    finally:
        forget_restart_listeners()
        if saved is not None:
            os.environ["MAESTRO_RESUME_LIMIT"] = saved


@check("homes_rely_on_upstream_names")
def _():
    import ast

    tree = ast.parse((APP / "launch.py").read_text(encoding="utf-8"))
    defined = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assigned = {target.id for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
                if isinstance(target, ast.Name)}
    imported = {alias.asname or alias.name for node in tree.body if isinstance(node, ast.ImportFrom)
                for alias in node.names}
    needed = {"_workspace_dir", "_get_active_workspace", "_safe_join", "_resolve_gallery_media_file",
              "_gallery_directory", "_agent_require_job_access", "_persist_server_config", "_persist_active_workspace",
              "_load_presets", "_save_presets", "_run_generation", "_run_editor_export", "_run_held_studio_jobs",
              "ace_music_terms", "delete_workspace", "llm_load", "generate_checkpoint_guide", "storage_duplicates",
              "storage_reclaim", "storage_remove_linked", "_ensure_llm_loaded", "_write_inline_checkpoint_guide"}
    assert needed <= defined, f"launch.py has no {', '.join(sorted(needed - defined))}"
    # the homes replace the one function of Maestro that names a checkpoint guide and writes a file
    writers = []
    for path in (APP / "launch.py", APP / "wgp.py", *sorted((APP / "services").rglob("*.py"))):
        text = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                segment = ast.get_source_segment(text, node)
                if "enhance_guide_text" in segment and any(
                        write in segment for write in ("json.dump(", ".write(", "write_text(", "os.replace(", "_atomic")):
                    writers.append((path.name, node.name))
    assert writers == [("launch.py", "_write_inline_checkpoint_guide")], writers
    # wgp hands its prompt enhancer the model type by name, which bind_prompt_enhancer reads
    calls = [node for node in ast.walk(ast.parse((APP / "wgp.py").read_text(encoding="utf-8")))
             if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "process_prompt_enhancer"]
    assert calls and all(any(keyword.arg == "model_type" for keyword in call.keywords) for call in calls), len(calls)
    # the homes load a user's own model with _ensure_llm_loaded() before his request to the language model
    ensure = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_ensure_llm_loaded")
    assert len(ensure.args.defaults) == len(ensure.args.args), ast.dump(ensure.args)
    needed = {"_agent_access_backend", "_jobs", "_app_dir", "api", "_studio_job_archive", "_MODEL_VISIBILITY_WRITE_LOCK",
              "_active_gen_states", "_MODEL_VISIBILITY_CONFIG_KEY", "_H3_WINDOW_OVERRIDES_CONFIG_KEY",
              "_STUDIO_PREFERENCES_CONFIG_KEY", "_maestro_settings_dir", "_web_push", "_tailscale"}
    assert needed <= assigned, f"launch.py assigns no {', '.join(sorted(needed - assigned))}"
    needed = {"principal_context", "snapshot_job", "release_held", "_ACE_MUSIC_TERMS_KEY", "_ACE_MUSIC_TERMS_VERSION",
              "enhancement_settings"}
    assert needed <= imported, f"launch.py imports no {', '.join(sorted(needed - imported))}"
    source = (APP / "launch.py").read_text(encoding="utf-8")
    # Load and the guide take the server from the body or from the settings, as the replacements read them
    for name, text in (("llm_load", 'body.get("remote_url", llm_service.provider_base_url(provider, services))'),
                       ("llm_load", "llm_service.provider_api_key(provider, services)"),
                       ("_ensure_llm_loaded", "enhancement_settings(wgp.server_config.get(\"services\", {}))"),
                       ("generate_checkpoint_guide", "_ensure_llm_loaded()"),
                       ("storage_reclaim", 'body.get("path", "")'), ("storage_remove_linked", 'body.get("path", "")')):
        node = next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == name)
        assert text in ast.get_source_segment(source, node), f"{name} of launch.py no longer contains {text}"
    persist = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_persist_active_workspace")
    assert [argument.arg for argument in persist.args.args] == ["name", "apply_save_paths"], ast.dump(persist.args)
    # the files of Maestro's state, and the modules that keep them
    import maestro_users

    for entry, owners in maestro_users.STATE_PATHS:
        name = entry.rpartition("/")[2]
        assert python_files_naming(f'"{name}"'), f"no Python file of Maestro names {name!r}"
        for owner in owners:
            assert (APP / owner).is_dir() if owner.endswith("/") else (APP / owner).is_file(), \
                f"{owner}, which keeps {entry}, is missing"
    # every module of the server that names the Agent Access folder is one of Agent Access; launch.py hands
    # the folder to it, the launcher reads it at the start, and maestro_mcp.py runs as a process of its own
    naming = set(python_files_naming('"agent-access"'))
    outside = {path for path in naming if not path.startswith(str(APP / "services" / "agent_access") + "/")}
    assert outside <= {str(APP / name) for name in ("launch.py", "maestro_serve.py", "maestro_mcp.py")}, \
        f"{sorted(outside)} name the Agent Access folder; STATE_PATHS needs a review"
    # Agent Access hands paths below its folder to modules of services it imports: each of them that writes
    # files keeps the Agent Access files, or writes elsewhere for the reason given here
    elsewhere = {
        "services/audio_analysis.py": "writes its models below ckpts and the vocals beside the analysed audio",
        "services/director_pipeline.py": "writes the Director's projects into the user's folder",
        "services/editor_projects.py": "writes the editor's projects into the user's folder",
        "services/guide_loader.py": "reads the guides of the models and writes nothing",
        "services/remote_access.py": "Agent Access calls find_tailscale only, which looks the program up",
        "services/studio_enhancement.py": "keeps the Studio queue, its own entry of STATE_PATHS",
        "services/title_cards.py": "renders a title card to the destination its caller names in the user's folder",
    }
    owners = dict(maestro_users.STATE_PATHS)["settings/agent-access"]
    writes = ("open(", "os.replace", ".mkdir(", "os.makedirs", "write_text", "write_bytes", "shutil.")
    for module in sorted((APP / "services" / "agent_access").glob("*.py")):
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                target = APP / (name.replace(".", "/") + ".py")
                relative = name.replace(".", "/") + ".py"
                if (not name.startswith("services.") or name.startswith("services.agent_access")
                        or not target.is_file()):
                    continue
                if any(word in target.read_text(encoding="utf-8") for word in writes):
                    assert relative in owners or relative in elsewhere, \
                        f"{module.name} imports {relative}, which writes files; STATE_PATHS needs a review"
    assert 'Path(directory) / "controller.lock"' in (APP / "services/agent_access/state.py").read_text(encoding="utf-8")
    assert '"agent-access-journal.sqlite3"' in (APP / "services/agent_access/jobs.py").read_text(encoding="utf-8")
    # the folders upstream builds below its app directory, which the homes move into the user's folder
    for name in ("uploads", "outputs", "llm_drafts", "editor_operations", "editor_auto_edit", "gallery-thumbnails",
                 "source_audio_transcripts", "characters", "character_imports"):
        assert python_files_naming(f'"{name}"'), f"no Python file of Maestro names {name!r}"
    from services.agent_access.backend import AgentAccessBackend
    from services.agent_access.context import principal_context  # noqa: F401
    from services.agent_access.jobs import SubmissionJournal

    assert hasattr(AgentAccessBackend, "require_job_access") and hasattr(SubmissionJournal, "__init__")
    for name in ("can_access_job", "resource_owner"):
        assert hasattr(AgentAccessBackend, name), f"AgentAccessBackend has no {name}"
    import services.director_pipeline as director

    for name in ("_run_pipeline", "_run_director_queue", "start_director_queue", "_resolve_director_asset_path",
                 "_start_pipeline_worker", "_pipeline_threads", "_director_queue_lock", "_director_queue_worker", "_wgp",
                 "_load_director_queue_locked", "_director_queue_state", "_director_queue_base", "_pipelines",
                 "_pipeline_lock", "_pipeline_child_jobs", "_pipeline_starting", "_pipeline_operations",
                 "_pipeline_deleting", "_ACTIVE_PIPELINE_STATUSES"):
        assert hasattr(director, name), f"the Director has no {name}"
    import services.director_draft_final as draft_final
    import services.llm_service as llm_service
    from services.win_safe_files import safe_delete_dir  # noqa: F401

    assert hasattr(draft_final, "_render_final_worker"), "the Director's Final has no _render_final_worker"
    for name in ("provider_api_key", "provider_base_url", "_openai_compatible_server_url"):
        assert hasattr(llm_service, name), f"llm_service has no {name}"
    for name in ("bind_pipeline_owner",):
        assert hasattr(AgentAccessBackend, name), f"AgentAccessBackend has no {name}"
    assert hasattr(draft_final, "_make_final_child"), "the Director's Final has no _make_final_child"
    # the editor escapes every title it hands drawtext with _escape_drawtext, which the homes replace
    editor = (APP / "services" / "editor_projects.py").read_text(encoding="utf-8")
    assert "def _escape_drawtext(" in editor and editor.count("_escape_drawtext(") >= 2, "the editor has no _escape_drawtext"
    titles = re.findall(r"drawtext=text='\{([a-z_]+)\}'", editor)
    assert titles and set(titles) == {"text"}, titles
    assert "text = _escape_drawtext(" in editor, "the editor builds the text of drawtext without _escape_drawtext"
    # the clip sessions of the editor, which the homes count per user
    from services import web_media_import as clips

    assert isinstance(clips.SESSION_LIMIT, int) and clips.SESSION_LIMIT > 0, clips.SESSION_LIMIT
    for name in ("_remember", "_prune", "get", "release"):
        assert hasattr(clips.WebClipLibrary, name), f"WebClipLibrary has no {name}"
    # the relay of a web clip, whose port the homes open to the programs of its user, built by its module name
    importer = Path(clips.__file__).read_text(encoding="utf-8")
    assert "ThreadingHTTPServer((\"127.0.0.1\", 0), Relay)" in importer, "the web clip relay is built otherwise"
    # the still of a video character, which the homes make without a user, reached by its name at every call
    library = (APP / "services" / "character_library.py").read_text(encoding="utf-8")
    assert "def _character_thumbnail(" in library and "return _character_thumbnail(character_id)" in library
    # launch.py imports SAM's segmentation from its module at each request, so the binding of the homes applies
    assert "from services.inpaint_service import segment_image_preview, segment_video" in source
    # pathlib joins in _make_child before Python 3.12 and through posixpath.join from 3.12 on
    import pathlib

    assert sys.version_info >= (3, 12) or hasattr(pathlib.PurePath, "_make_child"), sys.version


def routes_in_source(path):
    """The routes a Python file of Maestro declares on api or on an APIRouter, as "METHOD path", "WEBSOCKET path"
    or "MOUNT path"; a path the source does not spell out, or a route on an object this reader does not know, is
    None."""
    import ast

    def constants(tree, deep=True):
        found = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                found.update({target.id: node.value.value for target in node.targets if isinstance(target, ast.Name)})
            elif deep and isinstance(node, ast.ImportFrom) and (node.module or "").startswith("services."):
                module = APP / (node.module.replace(".", "/") + ".py")
                if module.is_file():
                    imported = constants(ast.parse(module.read_text(encoding="utf-8")), deep=False)
                    found.update({alias.asname or alias.name: imported[alias.name] for alias in node.names
                                  if alias.name in imported})
        return found

    def text(node, names):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return names.get(node.id)
        if isinstance(node, ast.JoinedStr):
            parts = [text(part.value if isinstance(part, ast.FormattedValue) else part, names) for part in node.values]
            return None if None in parts else "".join(parts)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = text(node.left, names), text(node.right, names)
            return None if None in (left, right) else left + right
        return None

    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = constants(tree)
    prefixes = {"api": ""} if path.name == "launch.py" else {}
    # an application of its own, such as the Agent Access controller, which Maestro's server does not serve
    others = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            kind = getattr(node.value.func, "id", getattr(node.value.func, "attr", None))
            targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if kind == "APIRouter":
                prefix = next((text(keyword.value, names) for keyword in node.value.keywords
                               if keyword.arg == "prefix"), "")
                prefixes.update({target: prefix for target in targets})
            elif kind == "FastAPI":
                others.update(target for target in targets if target not in prefixes)
    found = []

    def add(kind, owner, route):
        prefix, route = prefixes[owner], text(route, names) if route is not None else None
        found.append((f"{kind} {prefix}{route}" if None not in (prefix, route) else None, f"{path.name}:{owner}"))

    declaring = {"get", "post", "put", "delete", "patch", "head", "options", "websocket", "add_api_websocket_route",
                 "add_websocket_route", "mount", "api_route", "add_api_route", "add_route", "include_router",
                 # FastAPI 0.137 and later: the routes of a built frontend, which UserScope refuses
                 "frontend"}
    # a decorator such as @api.get("/x") is a call as well
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        owner = getattr(getattr(call.func, "value", None), "id", None)
        name = getattr(call.func, "attr", None)
        if name == "mount_gradio_app" and call.args and getattr(call.args[0], "id", None) in prefixes:
            add("MOUNT", call.args[0].id, next((keyword.value for keyword in call.keywords if keyword.arg == "path"),
                                               call.args[2] if len(call.args) > 2 else None))
            continue
        route = call.args[0] if call.args else next(
            (keyword.value for keyword in call.keywords if keyword.arg == "path"), None)
        if owner in others or name not in declaring:
            continue
        if owner not in prefixes:
            # a route declared on an object this reader does not know, unless the call is no route at all
            spelled = text(route, names) if route is not None else None
            if name == "include_router" or (spelled or "").startswith("/"):
                found.append((None, f"{path.name}:{call.lineno} {owner}.{name}"))
            continue
        methods = next((keyword.value for keyword in call.keywords if keyword.arg == "methods"), None)
        if name == "frontend":
            found.append((None, f"{path.name}:{call.lineno} {owner}.frontend, whose routes UserScope refuses"))
        elif name in ("get", "post", "put", "delete", "patch", "head", "options"):
            add(name.upper(), owner, route)
        elif name in ("websocket", "add_api_websocket_route", "add_websocket_route"):
            add("WEBSOCKET", owner, route)
        elif name == "mount":
            add("MOUNT", owner, route)
        elif name in ("api_route", "add_api_route", "add_route"):
            for method in getattr(methods, "elts", None) or [ast.Constant("GET")]:
                add(text(method, names) or "UNKNOWN", owner, route)
        elif name == "include_router" and any(keyword.arg == "prefix" for keyword in call.keywords):
            found.append((None, f"{path.name}:{owner}.include_router with a prefix"))
    return found


@check("homes_every_route_of_maestro_is_reviewed")
def _():
    import maestro_routes

    found = [item for path in [APP / "launch.py", *sorted((APP / "services").rglob("*.py"))]
             for item in routes_in_source(path)]
    unread = sorted({where for key, where in found if key is None})
    assert not unread, f"the path of a route cannot be read from the source: {unread}"
    keys = {key for key, _where in found}
    # the static interface of launch.py, the image's own routes of the patch, and the routers of services
    assert {"MOUNT /", "MOUNT /classic", "POST /api/v1/media-flow/outpaint", "GET /api/v1/llm/write-song/options",
            "GET /api/v1/worlds"} <= keys, sorted(keys)
    unlisted = sorted(keys - set(maestro_routes.ROUTES))
    assert not unlisted, (f"no review lists {unlisted}; UserScope refuses them until app/maestro_routes.py names "
                          "each with what it reaches")
    # FastAPI serves its documentation itself
    gone = sorted(set(maestro_routes.ROUTES) - keys
                  - {"GET /openapi.json", "GET /docs", "GET /docs/oauth2-redirect", "GET /redoc"})
    assert not gone, f"app/maestro_routes.py lists {gone}, which Maestro no longer declares"
    assert set(maestro_routes.ROUTES.values()) <= {maestro_routes.PER_USER, maestro_routes.OWNED,
                                                   maestro_routes.SHARED_READ, maestro_routes.SHARED_WRITE,
                                                   maestro_routes.BLOCKED_ALL_USERS,
                                                   maestro_routes.BLOCKED_LIBRARY, maestro_routes.BLOCKED_MACHINE}


@check("runs_unprivileged")
def _():
    import grp
    import pwd

    assert os.getuid() != 0, "the image runs as root"
    # the user of mwaeckerlin/scratch, shared with the other images of the family
    user = pwd.getpwuid(os.getuid()).pw_name
    group = grp.getgrgid(os.getgid()).gr_name
    print(f"        runs as {user} uid={os.getuid()} gid={os.getgid()} ({group})", flush=True)
    assert user == "somebody", user
    # the Swarm deployment shares /output with the rsync collector through the
    # group shared-access (gid 500) the base images create for that, mode 2770;
    # without the membership maestro could not write its outputs there
    shared = grp.getgrnam("shared-access")
    assert shared.gr_gid == 500, f"shared-access has gid {shared.gr_gid}"
    assert 500 in os.getgroups(), f"somebody is not in shared-access: groups {os.getgroups()}"


print("")
print(f"==> Runtime contract results: {RESULTS['passed']} passed, {len(RESULTS['failed'])} failed")
if RESULTS["failed"]:
    print(f"==> Failed contracts: {' '.join(RESULTS['failed'])}")
    sys.exit(1)
