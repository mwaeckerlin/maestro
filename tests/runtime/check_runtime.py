"""Runtime contract: the headless image carries everything Maestro runs with.

Runs inside the image with its own interpreter and without a GPU. It measures
what can be measured without CUDA hardware: the Python and PyTorch builds of
upstream's CUDA 13 runtime, every dependency the build installed from upstream's requirements.txt
installed and importable, the programs Maestro and Triton call, the built
interface with the base path script, and the launcher's configuration from the
environment.

Usage: python check_runtime.py (exit code 0 when every check passes)
"""
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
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
    namespace = {"wgp": wgp, "os": os, "check_download_cancelled": lambda: None}
    try:
        namespace["_maestro_model_files"] = importlib.import_module("maestro_model_files")
    except ImportError:
        pass  # an image without the patch
    launch = functions(APP / "launch.py", ("_variant_group_filenames", "_variant_group_downloaded", "_model_weight_groups",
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


@check("telemetry_switched_off")
def _():
    import huggingface_hub.constants
    from gradio import analytics

    assert huggingface_hub.constants.HF_HUB_DISABLE_TELEMETRY is True
    assert analytics.analytics_enabled() is False


@check("no_tailscale_client")
def _():
    assert shutil.which("tailscale") is None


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
