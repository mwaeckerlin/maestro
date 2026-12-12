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
    # worker thread of its own, so the server answers other requests and other
    # model calls meanwhile. Calls inside nested functions and lambdas, and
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
    reaching = {("services.llm_service", name) for name in ("generate", "generate_streaming", "load_model")}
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
    # both song writers, the text generation and the job submission reach the
    # model, each through a worker thread of its own
    for name in ("llm_write_song", "director_generate_music", "llm_generate", "_prepare_generation_submission"):
        function = functions[("launch", name)]
        assert set(own_calls("launch", function, everywhere=True)) & reaching, f"{name} no longer calls the language model"
        threads = [node for node in ast.walk(function)
                   if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_maestro_in_thread"]
        assert threads, f"{name} calls the language model without a worker thread of its own"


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
    # Local: a model that does not think by default, and thinking off
    assert arguments("local", "default", {"disable_thinking": True}) == (whole, {})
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

    def hf_download_with_public_fallback(repo_id, filename, local_dir, revision=None, subfolder=None):
        remote = f"{subfolder}/{filename}" if subfolder else filename
        assert repo_id == "ResembleAI/chatterbox" and remote in listing, f"{repo_id} has no {remote}"
        target = Path(local_dir, remote)
        target.parent.mkdir(parents=True, exist_ok=True)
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
