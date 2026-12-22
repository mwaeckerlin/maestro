#!/usr/bin/env python3
"""Change the upstream source where Maestro offers no setting for what the image needs.

Usage, from the root of the upstream source:

    upstream-patch.py launch   the API in app/launch.py
    upstream-patch.py resume   the Studio jobs app/launch.py recovers after a restart
    upstream-patch.py llm      the read timeout of the language model in app/services/llm_service.py
    upstream-patch.py gpu      the GPU values of app/services/live_stats.py and app/shared/utils/stats.py
    upstream-patch.py ui       the Write Song panel, the prompt enhancement settings and the SYSTEM panel in ui/src

launch: every call that loads, calls or unloads the language model
synchronously in an async function of launch.py, the route handlers and the
helpers they await, runs in a worker thread through in_thread of
app/maestro_off_loop.py, so the server answers other requests meanwhile; the
handlers upstream already runs in a worker thread
(_interactive_enhancement_slot) stay as they are. Both song writers, Write Song
and the Director's music track, check the choice of the request with
maestro_song_writer.validate in a worker thread where upstream loads the
model, call maestro_song_writer.writer through in_thread instead of
llm_service.generate, the Director's music track instead of asyncio.to_thread,
hand it upstream's load of the model, which it runs in the same thread as the
request, and pass its SongWriterError on; the route
/api/v1/llm/write-song/options follows Write Song. The prompt enhancement
(_llm_enhance_prompt_payload) checks its choice with maestro_enhancer.validate
in a worker thread, hands upstream's load of the model to
maestro_enhancer.enhancer, which runs it in the same worker thread as the
requests, calls it instead of llm_service.enhance_prompt and passes its errors
on, also through upstream's interactive slot; the route
/api/v1/llm/enhance-prompt/options follows it. maestro_model_gate keeps a
load or unload of the language model from replacing the model while it writes;
the load and unload of Settings (llm_load, llm_unload), which hold upstream's
generation lock, answer 409 where they would wait for the gate.
The pre-download of Settings fetches the family files of a model without
checkpoint URLs, such as chatterbox, as wgp.load_models does, names the files
still missing afterwards, and its readiness check finds them through
maestro_model_files.family_files_present.

resume: the archive of the Studio queue that launch.py recovers at its start
goes through maestro_resume.recover, which notes the jobs upstream's
StudioJobArchive.recover holds because Maestro stopped while they were queued
or running, and the server's startup runs maestro_resume.resume, which
releases them and runs them through _run_held_studio_jobs. StudioJobArchive of
app/services/studio_enhancement.py keeps an ordinary generation job that
maestro_resume marks with all its parameters while it is held, queued or
running, removes it once it ends unless upstream keeps it for display, and
recovers it like a job with enhancement. Where launch.py no longer recovers
the archive into its jobs in one statement, StudioJobArchive no longer has one
place for each of these steps or no longer holds a queued or running job,
launch.py no longer registers the archive's save as a terminal listener once
or starts a thread of _run_generation with more than the job id, or
JobRegistry of app/services/agent_access/jobs.py no longer calls _on_insert,
the build stops with the file and the place.

llm: every request of llm_service to a chat completion address or to
Anthropic's messages waits for the answer as long as the setting
services.llm_timeout_seconds says (app/maestro_llm_timeout.py) instead of a
fixed 600 seconds, and keeps upstream's connect timeout; the local
llama-server starts with the same --timeout. Such a request without a
timeout or no such request at all stops the build with the file and the
line, and not exactly one llama-server command with the file and the number
found.

gpu: get_live_stats of services/live_stats.py, which the SYSTEM panel and the
performance plan of a job read, and get_system_stats of shared/utils/stats.py,
the statistics of the classic interface, read each NVML query of the GPU on
its own through app/maestro_gpu_stats.py, so a query NVML refuses, such as the
memory of the NVIDIA GB10, loses only its own value. get_live_stats also
reports the temperature and the power of the GPU.

ui: the Write Song panel shows the song writer settings of
ui/src/components/Sidebar/SongWriterSettings.tsx, and the prompt shows the
same settings for the prompt enhancement below its messages; writeSong,
generateMusic and enhancePrompt of the API client send their requests with the
stored choice through ui/src/lib/songWriter.ts. The SYSTEM panel shows the
temperature and the power of the GPU, and the memory the GPU shares with the
system where NVML reports no memory of its own.

The places are found in the syntax tree of launch.py, so the patch follows
upstream's changes to them; a step that finds no place, or more than one, stops
the build with the name of the step.
"""
import ast
import sys
from pathlib import Path

LAUNCH = Path("app/launch.py")
SERVICES = Path("app/services")
LLM_SERVICE = SERVICES / "llm_service.py"
# where llm_service asks the language model: an OpenAI-compatible server, and Anthropic
CHAT_COMPLETIONS = "/v1/chat/completions"
ANTHROPIC_MESSAGES = "https://api.anthropic.com/v1/messages"
LLM_TIMEOUT_IMPORT = "import maestro_llm_timeout as _maestro_llm_timeout"
LLM_TIMEOUT_FUNCTION = "_maestro_llm_timeout.timeout"
LLM_TIMEOUT_CALL = LLM_TIMEOUT_FUNCTION + "({original})"
# llama-server's read and write timeout, --timeout, is 600 seconds by default
LLAMA_SERVER_TIMEOUT = 'cmd += ["--timeout", _maestro_llm_timeout.server_timeout()]'

STUDIO_ENHANCEMENT = SERVICES / "studio_enhancement.py"
ARCHIVE_CLASS = "StudioJobArchive"
RESUME_IMPORT = "import maestro_resume as _maestro_resume"
RESUME_RECOVER = "_maestro_resume.recover({archive})"
RESUME_START = 'api.add_event_handler("startup", lambda: _maestro_resume.resume(globals(), {archive}, {jobs}))\n'
# what maestro_resume.resume takes from launch.py
RESUME_NAMES = {"api", "_run_generation", "_run_held_studio_jobs", "release_held", "snapshot_job", "try_start"}
# the registry of launch.py's jobs, whose _on_insert maestro_resume extends
JOB_REGISTRY = SERVICES / "agent_access" / "jobs.py"
# StudioJobArchive keeps an ordinary generation job maestro_resume marks with all its parameters until it ends
KEEP_ELIGIBLE = "({test}) or _maestro_resume.kept({job})"
KEEP_RECORD = "{test} or _maestro_resume.kept({job})"
KEEP_STATE = "{job}.get('enhancement') and ({test})"
KEEP_LEAVES = ("{indent}if _maestro_resume.leaves({job}) and not self._eligible({job}):\n"
               "{indent}    self.remove({job}['id'])\n"
               "{indent}    return\n")

LIVE_STATS = SERVICES / "live_stats.py"
CLASSIC_STATS = Path("app/shared/utils/stats.py")
GPU_IMPORT = "import maestro_gpu_stats as _maestro_gpu_stats"
LIVE_STATS_WRAP = (f"# every value of the GPU on its own (app/maestro_gpu_stats.py)\n{GPU_IMPORT}  # noqa: E402\n\n"
                   "get_live_stats = _maestro_gpu_stats.every_value(get_live_stats)\n")
CLASSIC_VALUES = {"gpu_percent", "vram_percent", "vram_used_gb", "vram_total_gb"}
# the memory of the system, which get_system_stats reads before its try
CLASSIC_RAM = ("ram_used_gb", "ram_total_gb", "ram_percent")
CLASSIC_CALL = ("gpu_percent, vram_percent, vram_used_gb, vram_total_gb = "
                f"_maestro_gpu_stats.classic({', '.join(CLASSIC_RAM)})")
# upstream's own decorator that runs a handler in a worker thread
UPSTREAM_OFF_LOOP = "_interactive_enhancement_slot"
IN_THREAD = "_maestro_in_thread"
IMPORTS = (
    f"from maestro_off_loop import in_thread as {IN_THREAD}",
    "import maestro_song_writer as _maestro_song_writer",
    "import maestro_enhancer as _maestro_enhancer",
    "import maestro_model_files as _maestro_model_files",
    "import maestro_model_gate as _maestro_model_gate",
)
# the pre-download of Settings and its readiness check
MODEL_DOWNLOAD = "_download_model_files"
MODEL_READY = "_check_model_downloaded"
FAMILY_DOWNLOAD = (
    "{indent}if not any({files}):\n"
    "{indent}    # as wgp.load_models: a model without checkpoint URLs downloads the files of its family handler\n"
    "{indent}    wgp.download_models(\"\", {model_type}, 0, -1)\n"
    "{indent}    _maestro_model_files.require_family_files(wgp, {model_type})\n"
)
FAMILY_READY = "_maestro_model_files.family_files_present(wgp, {model_type})"
HANDLER_FILES_READY = "_handler_files_downloaded"
# calls that run their callable argument outside the event loop
OFFLOADING_CALLS = {"to_thread", "run_in_threadpool", "run_in_executor", "submit", "Thread", "create_task", IN_THREAD}
# where a call of the language model starts: loading it, generating with it, and
# unloading it, which waits for the running generations (maestro_model_gate)
LLM_ENTRIES = {("services.llm_service", "generate"), ("services.llm_service", "generate_streaming"),
               ("services.llm_service", "load_model"), ("services.llm_service", "unload_model")}
SONG_WRITERS = ("llm_write_song", "director_generate_music")
SERVICES_SETTINGS = 'enhancement_settings(wgp.server_config.get("services", {}))'
CHOICE = "_maestro_song_choice"
# upstream's max_new_tokens of the request is the length of the song; the check
# may read the provider's list of models, so it runs in a worker thread
VALIDATE = (f"{CHOICE} = (await {IN_THREAD}(lambda: _maestro_song_writer.validate(body, {SERVICES_SETTINGS}, "
            "answer_tokens={answer})))\n")
# the song writer loads the model in the same worker thread as the song's
# request, with upstream's own call of the loader, so nothing changes the model
# in between
LOADER = "_ensure_llm_loaded"
WRITER = f"_maestro_song_writer.writer({CHOICE}, _parse_song_output, load=lambda: {{loader}})"
OPTIONS_ROUTE = '''

@api.get("/api/v1/llm/write-song/options")
def llm_write_song_options():
    """The language models, thinking levels and token limit the Write Song panel offers."""
    return _maestro_song_writer.options(enhancement_settings(wgp.server_config.get("services", {})))
'''
SONG_WRITER_ERROR = "except _maestro_song_writer.SongWriterError:\n{indent}    raise\n"
# the prompt enhancement: the choice is checked in a worker thread before the
# model is loaded, upstream's load of the model becomes the load the enhancer
# runs in the same worker thread as the requests, and the enhancer replaces
# llm_service.enhance_prompt
ENHANCER = "_llm_enhance_prompt_payload"
ENHANCE_ROUTE = "llm_enhance_prompt"
ENHANCE_CALL = "enhance_prompt"
ENHANCE_CHOICE = "_maestro_enhance_choice"
ENHANCE_LOAD = "_maestro_enhance_load"
ENHANCE_VALIDATE = (f"{ENHANCE_CHOICE} = (await {IN_THREAD}(lambda: _maestro_enhancer.validate(body, "
                    f"{SERVICES_SETTINGS})))\n")
ENHANCE_WRITER = f"_maestro_enhancer.enhancer({ENHANCE_CHOICE}, load={ENHANCE_LOAD})"
ENHANCE_OPTIONS_ROUTE = '''

@api.get("/api/v1/llm/enhance-prompt/options")
def llm_enhance_prompt_options():
    """The language models, thinking levels and token limit the prompt enhancement offers."""
    return _maestro_enhancer.options(enhancement_settings(wgp.server_config.get("services", {})))
'''
# upstream's interactive slot answers every failure with its text as detail; the
# enhancer's errors keep their code, sentence and figures, with the slot's header
SLOT_PASSES = ("if isinstance({error}, _maestro_song_writer.SongWriterError):\n"
               "{indent}    {error}.headers = {{**({error}.headers or {{}}), **{headers}}}\n"
               "{indent}    raise\n")
# the load and unload of Settings hold upstream's generation lock; where they
# would wait for the model gate, they answer 409 instead
SETTINGS_CHANGES = {"llm_load": "load_model", "llm_unload": "unload_model"}
UNLESS_USED = "_maestro_model_gate.unless_used(llm_service.{name})"


def fail(message):
    raise SystemExit(f"upstream-patch: {message}")


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as error:
        fail(f"cannot read {path}: {error}")


# --- the language model calls of the API ---------------------------------------


def module_sources(launch_source):
    """Every module the call graph follows: launch.py and app/services, by import name."""
    sources = {"launch": launch_source}
    for path in sorted(SERVICES.rglob("*.py")):
        parts = path.relative_to("app").with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        sources[name] = read(path)
    trees = {}
    for name, source in sources.items():
        try:
            trees[name] = ast.parse(source)
        except SyntaxError as error:
            # a module the call graph cannot read could hide a call of the model
            fail(f"{name} does not parse ({error.msg}, line {error.lineno}), so its calls of the model are unknown")
    return trees


def imported_names(tree, trees):
    """Module aliases and imported functions of a module, both resolved to the module they come from."""
    modules, functions = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if f"{node.module}.{alias.name}" in trees:
                    modules[alias.asname or alias.name] = f"{node.module}.{alias.name}"
                elif node.module in trees:
                    functions[alias.asname or alias.name] = (node.module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in trees:
                    modules[alias.asname or alias.name.split(".")[-1]] = alias.name
    return modules, functions


def call_name(call):
    function = call.func
    return function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", None)


def call_targets(module, call, scope):
    modules, functions, local = scope
    function = call.func
    if isinstance(function, ast.Name):
        if function.id in local:
            return [(module, function.id)]
        if function.id in functions:
            return [functions[function.id]]
    elif isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name) and function.value.id in modules:
        return [(modules[function.value.id], function.attr)]
    return []


def loop_calls(module, function, scope):
    """The calls a function makes itself, outside nested functions and outside offloading calls."""
    calls = []

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return
        if isinstance(node, ast.Call):
            calls.extend((node.lineno, target) for target in call_targets(module, node, scope))
            if call_name(node) in OFFLOADING_CALLS:
                return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for statement in function.body:
        visit(statement)
    return calls


def llm_callers(trees):
    """Every function that loads or calls the language model in its own thread, by (module, name)."""
    graph, scopes = {}, {}
    for module, tree in trees.items():
        modules, functions = imported_names(tree, trees)
        local = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        scopes[module] = (modules, functions, local)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                graph[(module, node.name)] = {target for _, target in loop_calls(module, node, scopes[module])}
    callers = set(LLM_ENTRIES)
    grown = True
    while grown:
        grown = False
        for key, targets in graph.items():
            if key not in callers and targets & callers:
                callers.add(key)
                grown = True
    return callers, scopes


def decorator_names(function):
    names = []
    for decorator in function.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        names.append(target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None))
    return names


def blocking_calls(trees):
    """The synchronous calls that load or call the language model on the event loop.

    Every (async function of launch.py, call) where the call runs in the function
    itself, outside nested functions and offloading calls, and reaches the model.
    An awaited async function is no such call: its own calls are listed under it.
    """
    callers, scopes = llm_callers(trees)
    asynchronous = {(name, node.name) for name, tree in trees.items() for node in tree.body
                    if isinstance(node, ast.AsyncFunctionDef)}
    found = []
    for function in trees["launch"].body:
        if not isinstance(function, ast.AsyncFunctionDef) or UPSTREAM_OFF_LOOP in decorator_names(function):
            continue

        def visit(node, inside_generator):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                return
            inside_generator = inside_generator or isinstance(node, ast.GeneratorExp)
            if isinstance(node, ast.Call):
                targets = call_targets("launch", node, scopes["launch"])
                if any(target in callers and target not in asynchronous for target in targets):
                    if inside_generator:
                        # an await there would turn the generator asynchronous
                        fail(f"{function.name} in {LAUNCH} calls the model inside a generator expression "
                             f"(line {node.lineno}), which cannot wait for a worker thread")
                    found.append((function, node))
                if call_name(node) in OFFLOADING_CALLS:
                    return
            for child in ast.iter_child_nodes(node):
                visit(child, inside_generator)

        for statement in function.body:
            visit(statement, False)
    return found


# --- editing launch.py -----------------------------------------------------------


class Edits:
    """Replacements of source ranges, given in line and UTF-8 column positions of the original."""

    def __init__(self, source, path=LAUNCH):
        self.lines = source.splitlines(keepends=True)
        self.data = source.encode("utf-8")
        self.edits = []
        self.path = path

    def offset(self, line, column):
        return sum(len(text.encode("utf-8")) for text in self.lines[:line - 1]) + column

    def text(self, start, end):
        """The original source between two (line, column) positions."""
        return self.data[self.offset(*start):self.offset(*end)].decode("utf-8")

    def replace(self, start, end, text):
        self.edits.append((self.offset(*start), self.offset(*end), text))

    def insert_line(self, line, text):
        position = self.offset(line, 0)
        self.edits.append((position, position, text))

    def apply(self):
        edits = sorted(self.edits, key=lambda edit: (edit[0], edit[1]))
        for (_, end, _), (start, _, _) in zip(edits, edits[1:]):
            if start < end:
                fail(f"two changes of {self.path} overlap; a call of the model inside another one is not supported")
        data = self.data
        for start, end, text in reversed(edits):
            data = data[:start] + text.encode("utf-8") + data[end:]
        return data.decode("utf-8")


def function_named(tree, name):
    found = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
    if len(found) != 1:
        fail(f"launch.py has {len(found)} functions {name}, expected one")
    return found[0]


def generate_references(function):
    """Every llm_service.generate in a function, called or handed on."""
    return [
        node for node in ast.walk(function)
        if isinstance(node, ast.Attribute) and node.attr == "generate"
        and isinstance(node.value, ast.Name) and node.value.id == "llm_service"
    ]


def indentation(lines, line):
    text = lines[line - 1]
    return text[:len(text) - len(text.lstrip())]


def patch_launch():
    source = read(LAUNCH)
    if IMPORTS[0] in source:
        fail(f"{LAUNCH} is patched already")
    trees = module_sources(source)
    tree = trees["launch"]
    edits = Edits(source)

    first_import = next((node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                         and not (isinstance(node, ast.ImportFrom) and node.module == "__future__")), None)
    if first_import is None:
        fail(f"{LAUNCH} has no import to put the song writer's imports beside")
    edits.insert_line(first_import.lineno, "".join(f"{line}\n" for line in IMPORTS))

    writers = {name: function_named(tree, name) for name in SONG_WRITERS}
    # the song writers call writer() where upstream calls llm_service.generate
    written = set()
    # upstream's load of the model in each song writer, which moves into writer()
    loaders, writer_calls = {}, {}
    for name, function in writers.items():
        references = generate_references(function)
        if not references:
            fail(f"{name} in {LAUNCH} no longer calls llm_service.generate")
        written |= {id(node) for node in references}
        found = [node for node in ast.walk(function) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                 and call_name(node.value) == LOADER]
        if len(found) != 1:
            fail(f"{name} in {LAUNCH} calls {LOADER}() {len(found)} times, expected once")
        loader = found[0]
        blocks = [block for node in ast.walk(function) for field in ("body", "orelse", "finalbody", "handlers")
                  for block in [getattr(node, field, None)] if isinstance(block, list) and loader in block]
        if any(len(block) == 1 for block in blocks):
            fail(f"{name} in {LAUNCH} calls {LOADER}() as the only statement of its block (line {loader.lineno})")
        loaders[name] = loader
        writer_calls[name] = WRITER.replace(
            "{loader}", edits.text((loader.value.lineno, loader.value.col_offset),
                                   (loader.value.end_lineno, loader.value.end_col_offset)))
    moved_loaders = {id(loader.value) for loader in loaders.values()}
    enhance_loaders, enhance_call = enhancer_places(function_named(tree, ENHANCER))
    moved_loaders |= {id(loader.value) for loader in enhance_loaders}

    calls = blocking_calls(trees)
    if not calls:
        fail(f"{LAUNCH} has no async function that calls the language model on the event loop")
    enhanced = False
    for function, call in calls:
        start, end = (call.lineno, call.col_offset), (call.end_lineno, call.end_col_offset)
        if id(call) in moved_loaders:
            # removed or replaced below; writer() and enhancer() load the model in their own thread
            continue
        if id(call.func) in written:
            # llm_service.generate(...) of a song writer: writer(...)(...) in the thread
            text = writer_calls[function.name] + edits.text((call.func.end_lineno, call.func.end_col_offset), end)
            written.discard(id(call.func))
        elif call is enhance_call:
            # llm_service.enhance_prompt(...): enhancer(...)(...) in the thread
            text = ENHANCE_WRITER + edits.text((call.func.end_lineno, call.func.end_col_offset), end)
            enhanced = True
        else:
            text = edits.text(start, end)
        edits.replace(start, end, f"(await {IN_THREAD}(lambda: {text}))")
    if not enhanced:
        fail(f"{ENHANCER} in {LAUNCH} no longer calls llm_service.{ENHANCE_CALL} on the event loop")
    patch_enhancer(tree, edits, enhance_loaders, enhance_call)
    # llm_service.generate handed to asyncio.to_thread, as the Director's music
    # track does: writer(...)(...) in the pool of _maestro_in_thread, apart from
    # the default pool, where the Director's rendering holds threads for hours
    for function in writers.values():
        handed = {id(call.args[0]): call for call in ast.walk(function)
                  if isinstance(call, ast.Call) and call_name(call) == "to_thread" and call.args}
        for node in generate_references(function):
            if id(node) not in written:
                continue
            call = handed.get(id(node))
            if call is None:
                fail(f"{function.name} in {LAUNCH} hands llm_service.generate to something other than "
                     f"asyncio.to_thread (line {node.lineno})")
            if len(call.args) > 1:
                # writer() takes the arguments of llm_service.generate by name only
                fail(f"{function.name} in {LAUNCH} hands llm_service.generate positional arguments "
                     f"(line {node.lineno}), which the song writer does not take")
            rest = edits.text((node.end_lineno, node.end_col_offset), (call.end_lineno, call.end_col_offset)).lstrip()
            if not rest.startswith(","):
                fail(f"{function.name} in {LAUNCH} passes no arguments to llm_service.generate (line {node.lineno})")
            edits.replace((call.lineno, call.col_offset), (call.end_lineno, call.end_col_offset),
                          f"{IN_THREAD}(lambda: {writer_calls[function.name]}({rest[1:].lstrip(' ')})")

    for name, function in writers.items():
        loader = loaders[name]
        answers = [keyword.value for node in ast.walk(function) if isinstance(node, ast.Call)
                   and any(id(part) in {id(reference) for reference in generate_references(function)}
                           for part in (node.func, *node.args[:1]))
                   for keyword in node.keywords if keyword.arg == "max_new_tokens"]
        if len(answers) != 1:
            fail(f"{name} in {LAUNCH} hands llm_service.generate {len(answers)} max_new_tokens, expected one")
        answer = edits.text((answers[0].lineno, answers[0].col_offset), (answers[0].end_lineno, answers[0].end_col_offset))
        # the choice is checked where upstream loads the model; the load moves
        # into writer()
        edits.insert_line(loader.lineno, indentation(edits.lines, loader.lineno) + VALIDATE.replace("{answer}", answer))
        edits.replace((loader.lineno, 0), (loader.end_lineno + 1, 0), "")
        # the song writer's own errors reach the browser with their code
        tries = [node for node in ast.walk(function)
                 if isinstance(node, ast.Try) and any(generate_references(statement) for statement in node.body)]
        if len(tries) != 1 or not tries[0].handlers:
            fail(f"{name} in {LAUNCH} no longer calls llm_service.generate inside exactly one try with an except")
        first_handler = tries[0].handlers[0]
        indent = indentation(edits.lines, first_handler.lineno)
        edits.insert_line(first_handler.lineno, indent + SONG_WRITER_ERROR.format(indent=indent))

    edits.insert_line(writers["llm_write_song"].end_lineno + 1, OPTIONS_ROUTE)
    for route, name in SETTINGS_CHANGES.items():
        found = [node.func for node in ast.walk(function_named(tree, route)) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == name
                 and isinstance(node.func.value, ast.Name) and node.func.value.id == "llm_service"]
        if len(found) != 1:
            fail(f"{route} in {LAUNCH} calls llm_service.{name} {len(found)} times, expected once")
        edits.replace((found[0].lineno, found[0].col_offset), (found[0].end_lineno, found[0].end_col_offset),
                      UNLESS_USED.format(name=name))
    patch_family_downloads(tree, edits)

    patched = edits.apply()
    remaining = blocking_calls({**trees, "launch": ast.parse(patched)})
    if remaining:
        fail("calls of the language model still run on the event loop in: "
             + ", ".join(sorted({function.name for function, _ in remaining})))
    LAUNCH.write_text(patched, encoding="utf-8")
    moved = list(dict.fromkeys(function.name for function, _ in calls))
    print(f"upstream-patch: {LAUNCH}: model calls in worker threads: {', '.join(moved)}", flush=True)
    print(f"upstream-patch: {LAUNCH}: song writer in {', '.join(SONG_WRITERS)}, route /api/v1/llm/write-song/options",
          flush=True)
    print(f"upstream-patch: {LAUNCH}: prompt enhancement in {ENHANCER}, {UPSTREAM_OFF_LOOP}, "
          "route /api/v1/llm/enhance-prompt/options", flush=True)
    print(f"upstream-patch: {LAUNCH}: family files of a model without checkpoint URLs in {MODEL_DOWNLOAD}, {MODEL_READY}",
          flush=True)
    print(f"upstream-patch: {LAUNCH}: {', '.join(SETTINGS_CHANGES)} answer 409 where they would wait for the model gate",
          flush=True)


def enhancer_places(function):
    """Upstream's loads of the model and its one call of llm_service.enhance_prompt in the enhancement."""
    loaders = [node for node in ast.walk(function) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
               and call_name(node.value) == LOADER]
    if not loaders:
        fail(f"{ENHANCER} in {LAUNCH} no longer calls {LOADER}()")
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == ENHANCE_CALL
             and isinstance(node.func.value, ast.Name) and node.func.value.id == "llm_service"]
    if len(calls) != 1:
        fail(f"{ENHANCER} in {LAUNCH} calls llm_service.{ENHANCE_CALL} {len(calls)} times, expected once")
    return loaders, calls[0]


def patch_enhancer(tree, edits, loaders, call):
    """The prompt enhancement: its choice, its load in the enhancer, its errors, its settings route and its slot."""
    function = function_named(tree, ENHANCER)
    # the choice is checked before the statement that loads the model
    first = min(loaders, key=lambda node: node.lineno)
    statement = next(node for node in function.body if node.lineno <= first.lineno <= node.end_lineno)
    edits.insert_line(statement.lineno, indentation(edits.lines, statement.lineno) + ENHANCE_VALIDATE)
    # each load becomes the load the enhancer runs, with upstream's arguments
    for loader in loaders:
        start, end = (loader.value.lineno, loader.value.col_offset), (loader.value.end_lineno, loader.value.end_col_offset)
        edits.replace(start, end, f"{ENHANCE_LOAD} = lambda: {edits.text(start, end)}")
    # the enhancer's errors reach the browser with their code
    tries = [node for node in ast.walk(function) if isinstance(node, ast.Try)
             and any(call in ast.walk(statement) for statement in node.body)]
    if len(tries) != 1 or not tries[0].handlers:
        fail(f"{ENHANCER} in {LAUNCH} no longer calls llm_service.{ENHANCE_CALL} inside exactly one try with an except")
    handler = tries[0].handlers[0]
    indent = indentation(edits.lines, handler.lineno)
    edits.insert_line(handler.lineno, indent + SONG_WRITER_ERROR.format(indent=indent))
    edits.insert_line(function_named(tree, ENHANCE_ROUTE).end_lineno + 1, ENHANCE_OPTIONS_ROUTE)

    # upstream's slot answers a failure with its text: the enhancer's error passes as it is
    slot = function_named(tree, UPSTREAM_OFF_LOOP)
    raises = [(handler, node) for handler in ast.walk(slot) if isinstance(handler, ast.ExceptHandler) and handler.name
              for node in handler.body if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
              and call_name(node.exc) == "HTTPException" and any(keyword.arg == "headers" for keyword in node.exc.keywords)]
    if len(raises) != 1:
        fail(f"{UPSTREAM_OFF_LOOP} in {LAUNCH} raises an HTTPException with headers in {len(raises)} except blocks, "
             "expected one")
    handler, raised = raises[0]
    headers = next(keyword.value for keyword in raised.exc.keywords if keyword.arg == "headers")
    indent = indentation(edits.lines, raised.lineno)
    edits.insert_line(raised.lineno, indent + SLOT_PASSES.format(
        error=handler.name, indent=indent,
        headers=edits.text((headers.lineno, headers.col_offset), (headers.end_lineno, headers.end_col_offset))))


def patch_family_downloads(tree, edits):
    """A model without checkpoint URLs, such as chatterbox: pre-download and readiness check through its family files.

    The pre-download skips every empty file name, so it never asks the family
    handler for its files, as wgp.load_models does with download_models("",
    ...); the readiness check calls a model without checkpoint URLs missing.
    """
    download = function_named(tree, MODEL_DOWNLOAD)
    model_type = download.args.args[0].arg
    loops = [node for node in download.body if isinstance(node, ast.For) and any(
        isinstance(call, ast.Call) and call_name(call) == "download_models" for call in ast.walk(node))]
    if len(loops) != 1:
        fail(f"{MODEL_DOWNLOAD} in {LAUNCH} has {len(loops)} loops that call download_models, expected one")
    files = loops[0].iter
    if not (isinstance(files, ast.Call) and call_name(files) == "zip" and files.args and isinstance(files.args[0], ast.Name)):
        fail(f"{MODEL_DOWNLOAD} in {LAUNCH} no longer loops over zip(<file list>, ...) (line {loops[0].lineno})")
    indent = indentation(edits.lines, loops[0].lineno)
    edits.insert_line(loops[0].end_lineno + 1,
                      FAMILY_DOWNLOAD.format(indent=indent, files=files.args[0].id, model_type=model_type))

    ready = function_named(tree, MODEL_READY)
    model_type = ready.args.args[0].arg
    refusals = [node for node in ast.walk(ready) if isinstance(node, ast.If) and len(node.body) == 1
                and isinstance(node.body[0], ast.Return) and isinstance(node.body[0].value, ast.Constant)
                and node.body[0].value.value is False]
    # an older upstream calls a model without weight groups missing
    missing = [node.body[0].value for node in refusals if isinstance(node.test, ast.UnaryOp)
               and isinstance(node.test.op, ast.Not) and isinstance(node.test.operand, ast.Name)
               and node.test.operand.id == "groups"]
    # a newer one checks the files of chatterbox's handler with locate_file alone
    handled = [node.test for node in refusals if any(
        isinstance(call, ast.Call) and call_name(call) == HANDLER_FILES_READY for call in ast.walk(node.test))]
    if len(missing) + len(handled) != 1:
        fail(f"{MODEL_READY} in {LAUNCH} has {len(missing)} places 'if not groups: return False' and {len(handled)} "
             f"places 'if ... {HANDLER_FILES_READY}(...): return False', expected one")
    place, text = ((missing[0], FAMILY_READY) if missing else (handled[0], "not " + FAMILY_READY))
    edits.replace((place.lineno, place.col_offset), (place.end_lineno, place.end_col_offset),
                  text.format(model_type=model_type))


# --- the Studio jobs recovered after a restart ------------------------------------------


def holds_queued_and_running(test):
    """True for the test <job>['status'] in {'queued', 'running'}."""
    return (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.In)
            and isinstance(test.comparators[0], ast.Set)
            and {getattr(item, "value", None) for item in test.comparators[0].elts} == {"queued", "running"})


def check_archive_recovery():
    """Stop where StudioJobArchive.recover no longer turns a saved queued or running job into held."""
    source = read(STUDIO_ENHANCEMENT)
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        fail(f"{STUDIO_ENHANCEMENT} does not parse ({error.msg}, line {error.lineno}), so its recovery is unknown")
    methods = [node for archive in tree.body if isinstance(archive, ast.ClassDef) and archive.name == ARCHIVE_CLASS
               for node in archive.body if isinstance(node, ast.FunctionDef) and node.name == "recover"]
    if len(methods) != 1:
        fail(f"{STUDIO_ENHANCEMENT} has {len(methods)} methods {ARCHIVE_CLASS}.recover, expected one")
    holds = [node for node in ast.walk(methods[0]) if isinstance(node, ast.If) and holds_queued_and_running(node.test)
             and any(isinstance(call, ast.Call) and call_name(call) == "update" and any(
                 keyword.arg == "status" and getattr(keyword.value, "value", None) == "held" for keyword in call.keywords)
                 for statement in node.body for call in ast.walk(statement))]
    if len(holds) != 1:
        fail(f"{ARCHIVE_CLASS}.recover of {STUDIO_ENHANCEMENT} (line {methods[0].lineno}) no longer holds a saved job "
             "whose status is queued or running, which maestro_resume starts again")


def check_registry_insert():
    """Stop where Agent Access's JobRegistry no longer calls _on_insert for a job that enters it."""
    source = read(JOB_REGISTRY)
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        fail(f"{JOB_REGISTRY} does not parse ({error.msg}, line {error.lineno}), so its registry is unknown")
    setters = [node for registry in tree.body if isinstance(registry, ast.ClassDef) and registry.name == "JobRegistry"
               for node in registry.body if isinstance(node, ast.FunctionDef) and node.name == "__setitem__"]
    if len(setters) != 1 or not any(isinstance(call, ast.Call) and ast.unparse(call.func) == "self._on_insert"
                                    for call in ast.walk(setters[0])):
        fail(f"JobRegistry.__setitem__ of {JOB_REGISTRY} no longer calls self._on_insert, through which "
             "maestro_resume keeps a job queued held")


def check_job_flow(tree, archive):
    """Stop where launch.py no longer removes a kept job through its terminal listener, or starts a Studio job with
    more than its id, which is how maestro_resume keeps a queued job."""
    listeners = [node.value for node in tree.body if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                 and call_name(node.value) == "register_terminal_listener"
                 and [ast.unparse(argument) for argument in node.value.args] == [f"{archive}.save"]
                 and not node.value.keywords]
    if len(listeners) != 1:
        fail(f"{LAUNCH} registers {archive}.save as a terminal listener {len(listeners)} times at its top level, "
             "expected once: through it a kept job leaves the archive when it ends")
    starts = [call for call in ast.walk(tree) if isinstance(call, ast.Call) and call_name(call) == "Thread"
              and any(keyword.arg == "target" and ast.unparse(keyword.value) == "_run_generation"
                      for keyword in call.keywords)]
    if not starts:
        fail(f"{LAUNCH} starts no thread of _run_generation, where maestro_resume keeps a queued job")
    for call in starts:
        arguments = {keyword.arg: keyword.value for keyword in call.keywords}
        given = arguments.get("args")
        if call.args or "kwargs" in arguments or not (isinstance(given, ast.Tuple) and len(given.elts) == 1):
            fail(f"{LAUNCH} starts _run_generation at line {call.lineno} with more than the job id, "
                 "where maestro_resume keeps a queued job by its id alone")


def archive_method(archive, name):
    methods = [node for node in archive.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(methods) != 1:
        fail(f"{STUDIO_ENHANCEMENT} has {len(methods)} methods {ARCHIVE_CLASS}.{name}, expected one")
    return methods[0]


def enhancement_state(node):
    """The name of the job in <job>['enhancement']['state'], or None."""
    if (isinstance(node, ast.Subscript) and getattr(node.slice, "value", None) == "state"
            and isinstance(node.value, ast.Subscript) and getattr(node.value.slice, "value", None) == "enhancement"
            and isinstance(node.value.value, ast.Name)):
        return node.value.value.id
    return None


def span(node):
    return (node.lineno, node.col_offset), (node.end_lineno, node.end_col_offset)


def patch_archive():
    """The source of studio_enhancement.py whose StudioJobArchive keeps the jobs maestro_resume marks."""
    source = read(STUDIO_ENHANCEMENT)
    if RESUME_IMPORT in source:
        fail(f"{STUDIO_ENHANCEMENT} is patched for the restart already")
    tree = ast.parse(source)
    archives = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == ARCHIVE_CLASS]
    if len(archives) != 1:
        fail(f"{STUDIO_ENHANCEMENT} has {len(archives)} classes {ARCHIVE_CLASS}, expected one")
    edits = Edits(source, STUDIO_ENHANCEMENT)
    eligible = archive_method(archives[0], "_eligible")
    returns = [node for node in ast.walk(eligible) if isinstance(node, ast.Return)]
    if len(returns) != 1 or returns[0].value is None or not eligible.args.args:
        fail(f"{ARCHIVE_CLASS}._eligible of {STUDIO_ENHANCEMENT} (line {eligible.lineno}) no longer decides in one "
             "return which jobs the archive keeps")
    value = returns[0].value
    edits.replace(*span(value), KEEP_ELIGIBLE.format(test=edits.text(*span(value)), job=eligible.args.args[-1].arg))

    save = archive_method(archives[0], "save")
    locks = [node for node in save.body if isinstance(node, ast.With)]
    if len(save.args.args) < 2 or len(locks) != 1:
        fail(f"{ARCHIVE_CLASS}.save of {STUDIO_ENHANCEMENT} (line {save.lineno}) no longer writes a job in one with "
             "block")
    job = save.args.args[1].arg
    first = locks[0].body[0]
    edits.insert_line(first.lineno, KEEP_LEAVES.format(indent=indentation(edits.lines, first.lineno), job=job))
    records = [node.test for node in ast.walk(save)
               if isinstance(node, ast.If) and ast.unparse(node.test) == f"{job}.get('enhancement')"]
    if len(records) != 1:
        fail(f"{ARCHIVE_CLASS}.save of {STUDIO_ENHANCEMENT} (line {save.lineno}) has {len(records)} places "
             f"'if {job}.get(\"enhancement\"):', where it writes a job with all its parameters, expected one")
    edits.replace(*span(records[0]), KEEP_RECORD.format(test=edits.text(*span(records[0])), job=job))

    recover = archive_method(archives[0], "recover")
    states = [(node.test, name) for node in ast.walk(recover) if isinstance(node, ast.If)
              for name in {enhancement_state(part) for part in ast.walk(node.test)} - {None}]
    if len(states) != 1:
        fail(f"{ARCHIVE_CLASS}.recover of {STUDIO_ENHANCEMENT} (line {recover.lineno}) has {len(states)} places "
             "'if <job>['enhancement']['state'] ...', which a job without enhancement passes, expected one")
    test, job = states[0]
    edits.replace(*span(test), KEEP_STATE.format(job=job, test=edits.text(*span(test))))
    insert_import(tree, edits, STUDIO_ENHANCEMENT, RESUME_IMPORT)
    patched = edits.apply()
    ast.parse(patched)
    return patched


def module_names(tree):
    """The names a module defines at its top level: functions, classes, assignments and imports."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {alias.asname or alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            names |= assigned([node])
    return names


def patch_resume():
    source = read(LAUNCH)
    if RESUME_IMPORT in source:
        fail(f"{LAUNCH} is patched for the restart already")
    check_archive_recovery()
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        fail(f"{LAUNCH} does not parse ({error.msg}, line {error.lineno}), so its recovery is unknown")
    archives = [target.id for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
                and isinstance(node.value, ast.Call) and call_name(node.value) == ARCHIVE_CLASS
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target]) if isinstance(target, ast.Name)]
    if len(archives) != 1:
        fail(f"{LAUNCH} creates {len(archives)} {ARCHIVE_CLASS} at its top level, expected one")
    archive = archives[0]
    recoveries = [(statement, call) for statement in tree.body for call in ast.walk(statement)
                  if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "recover"
                  and isinstance(call.func.value, ast.Name) and call.func.value.id == archive
                  and not call.args and not call.keywords]
    if len(recoveries) != 1:
        fail(f"{LAUNCH} calls {archive}.recover() {len(recoveries)} times at its top level, expected once")
    statement, call = recoveries[0]
    targets = (statement.targets if isinstance(statement, ast.Assign) else [statement.target]
               if isinstance(statement, ast.AnnAssign) else [])
    if len(targets) != 1 or not isinstance(targets[0], ast.Name):
        fail(f"{LAUNCH} recovers {archive} at line {call.lineno} outside an assignment of the jobs to one name")
    jobs = targets[0].id
    missing = RESUME_NAMES - module_names(tree)
    if missing:
        fail(f"{LAUNCH} has no {', '.join(sorted(missing))}, which maestro_resume takes")
    if not any("api" in assigned([node]) for node in tree.body
               if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.end_lineno < statement.lineno):
        fail(f"{LAUNCH} creates api after line {statement.lineno}, where the jobs recovered at the start are assigned")
    check_job_flow(tree, archive)
    check_registry_insert()
    kept = patch_archive()
    edits = Edits(source)
    edits.replace((call.lineno, call.col_offset), (call.end_lineno, call.end_col_offset),
                  RESUME_RECOVER.format(archive=archive))
    edits.insert_line(statement.end_lineno + 1, RESUME_START.format(archive=archive, jobs=jobs))
    insert_import(tree, edits, LAUNCH, RESUME_IMPORT)
    patched = edits.apply()
    ast.parse(patched)
    LAUNCH.write_text(patched, encoding="utf-8")
    STUDIO_ENHANCEMENT.write_text(kept, encoding="utf-8")
    print(f"upstream-patch: {LAUNCH}: the jobs {archive}.recover() holds at line {call.lineno} start with the server",
          flush=True)
    print(f"upstream-patch: {STUDIO_ENHANCEMENT}: {ARCHIVE_CLASS} keeps every job maestro_resume marks with all its "
          "parameters until it ends", flush=True)


# --- the read timeout of the language model ------------------------------------------


def address_text(node):
    """The constant text of a request's address, the formatted parts left out; None for any other address."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value for part in node.values if isinstance(part, ast.Constant))
    return None


def model_requests(tree):
    """Every requests.<method>(...) of a module whose address is a chat completion or Anthropic's messages."""
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "requests" and node.args):
            continue
        address = address_text(node.args[0])
        if address is not None and (address.endswith(CHAT_COMPLETIONS) or address.startswith(ANTHROPIC_MESSAGES)):
            found.append(node)
    return found


def insert_import(tree, edits, path, statement):
    """Put an import statement before the first import of a module, after a from __future__ import."""
    first_import = next((node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                         and not (isinstance(node, ast.ImportFrom) and node.module == "__future__")), None)
    if first_import is None:
        fail(f"{path} has no import to put {statement!r} beside")
    edits.insert_line(first_import.lineno, f"{statement}\n")


def server_commands(tree):
    """Every assignment of the command of the local llama-server: cmd = [<program>, "--model", ...]."""
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and [ast.unparse(target) for target in node.targets] == ["cmd"]
            and isinstance(node.value, ast.List)
            and any(isinstance(item, ast.Constant) and item.value == "--model" for item in node.value.elts)]


def patch_llm():
    source = read(LLM_SERVICE)
    if LLM_TIMEOUT_IMPORT in source:
        fail(f"{LLM_SERVICE} is patched already")
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        fail(f"{LLM_SERVICE} does not parse ({error.msg}, line {error.lineno}), so its requests are unknown")
    found = sorted(model_requests(tree), key=lambda call: (call.lineno, call.col_offset))
    if not found:
        fail(f"{LLM_SERVICE} sends no request to {CHAT_COMPLETIONS} or {ANTHROPIC_MESSAGES}")
    edits = Edits(source, LLM_SERVICE)
    for call in found:
        timeouts = [keyword.value for keyword in call.keywords if keyword.arg == "timeout"]
        if len(timeouts) != 1:
            fail(f"the request of {LLM_SERVICE} at line {call.lineno} names no timeout, so it waits without the "
                 f"setting services.llm_timeout_seconds")
        value = timeouts[0]
        original = edits.text((value.lineno, value.col_offset), (value.end_lineno, value.end_col_offset))
        edits.replace((value.lineno, value.col_offset), (value.end_lineno, value.end_col_offset),
                      LLM_TIMEOUT_CALL.format(original=original))
    commands = server_commands(tree)
    if len(commands) != 1:
        fail(f"{LLM_SERVICE} has {len(commands)} commands cmd = [..., \"--model\", ...] of llama-server, expected one")
    command = commands[0]
    if any(isinstance(item, ast.Constant) and item.value in ("--timeout", "-to") for item in command.value.elts):
        fail(f"the llama-server command of {LLM_SERVICE} at line {command.lineno} names a --timeout already")
    edits.insert_line(command.end_lineno + 1, f"{indentation(edits.lines, command.lineno)}{LLAMA_SERVER_TIMEOUT}\n")
    insert_import(tree, edits, LLM_SERVICE, LLM_TIMEOUT_IMPORT)
    patched = edits.apply()
    unpatched = [call.lineno for call in model_requests(ast.parse(patched))
                 if not any(keyword.arg == "timeout" and isinstance(keyword.value, ast.Call)
                            and ast.unparse(keyword.value.func) == LLM_TIMEOUT_FUNCTION for keyword in call.keywords)]
    if unpatched:
        fail(f"requests of {LLM_SERVICE} still wait without the setting at lines {', '.join(map(str, unpatched))}")
    if patched.count(LLAMA_SERVER_TIMEOUT) != 1:
        fail(f"the llama-server command of {LLM_SERVICE} still runs without the setting")
    LLM_SERVICE.write_text(patched, encoding="utf-8")
    print(f"upstream-patch: {LLM_SERVICE}: read timeout of services.llm_timeout_seconds in {len(found)} requests "
          f"at lines {', '.join(str(call.lineno) for call in found)} and in the llama-server command at line "
          f"{command.lineno}", flush=True)


# --- the GPU in the SYSTEM panel -----------------------------------------------------


def parsed(path):
    """The source of an upstream module and its syntax tree; stops where it is patched already or does not parse."""
    source = read(path)
    if GPU_IMPORT in source:
        fail(f"{path} is patched already")
    try:
        return source, ast.parse(source)
    except SyntaxError as error:
        fail(f"{path} does not parse ({error.msg}, line {error.lineno}), so its GPU values are unknown")


def assigned(nodes):
    """The names a list of statements assigns."""
    return {node.id for statement in nodes for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}


def live_stats_patched():
    """services/live_stats.py with get_live_stats wrapped in maestro_gpu_stats.every_value."""
    source, tree = parsed(LIVE_STATS)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_live_stats"]
    if len(functions) != 1:
        fail(f"{LIVE_STATS} has {len(functions)} functions get_live_stats, expected one")
    keys = {key.value for node in ast.walk(functions[0]) if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)
            for key in node.value.keys if isinstance(key, ast.Constant)}
    if not {"gpu", "ram"} <= keys:
        fail(f"get_live_stats of {LIVE_STATS} returns no dict with \"gpu\" and \"ram\" (line {functions[0].lineno})")
    return f"{source.rstrip()}\n\n\n{LIVE_STATS_WRAP}"


def classic_stats_patched():
    """shared/utils/stats.py with the try around the NVML queries replaced, and the line of that try."""
    source, tree = parsed(CLASSIC_STATS)
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "get_system_stats"]
    if len(functions) != 1:
        fail(f"{CLASSIC_STATS} has {len(functions)} functions get_system_stats, expected one")
    function = functions[0]
    tries = [node for node in ast.walk(function) if isinstance(node, ast.Try) and any(
        isinstance(call, ast.Attribute) and call.attr == "nvmlDeviceGetMemoryInfo" for call in ast.walk(node))]
    if len(tries) != 1:
        fail(f"get_system_stats of {CLASSIC_STATS} has {len(tries)} tries around nvmlDeviceGetMemoryInfo, expected one")
    query = tries[0]
    names = assigned([query])
    if not CLASSIC_VALUES <= names:
        fail(f"the try of {CLASSIC_STATS} at line {query.lineno} no longer sets {', '.join(sorted(CLASSIC_VALUES - names))}")
    inside = range(query.lineno, query.end_lineno + 1)
    used_after = {node.id for node in ast.walk(function) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                  and node.lineno not in inside}
    lost = (names - CLASSIC_VALUES) & used_after
    if lost:
        fail(f"get_system_stats of {CLASSIC_STATS} reads {', '.join(sorted(lost))} of the try at line {query.lineno} "
             f"after it")
    before = assigned([statement for statement in function.body if statement.end_lineno < query.lineno])
    missing = [name for name in CLASSIC_RAM if name not in before]
    if missing:
        fail(f"get_system_stats of {CLASSIC_STATS} sets no {', '.join(missing)} before line {query.lineno}")
    edits = Edits(source, CLASSIC_STATS)
    edits.replace((query.lineno, 0), (query.end_lineno + 1, 0), f"{indentation(edits.lines, query.lineno)}{CLASSIC_CALL}\n")
    insert_import(tree, edits, CLASSIC_STATS, GPU_IMPORT)
    patched = edits.apply()
    ast.parse(patched)
    return patched, query.lineno


def patch_gpu():
    # both files are checked before either is written
    live_stats = live_stats_patched()
    classic_stats, line = classic_stats_patched()
    LIVE_STATS.write_text(live_stats, encoding="utf-8")
    print(f"upstream-patch: {LIVE_STATS}: every value of the GPU in get_live_stats on its own", flush=True)
    CLASSIC_STATS.write_text(classic_stats, encoding="utf-8")
    print(f"upstream-patch: {CLASSIC_STATS}: every value of the GPU in get_system_stats on its own, line {line}",
          flush=True)


# --- the Write Song panel ------------------------------------------------------------

UI_EDITS = {
    "ui/src/api/client.ts": (
        ("import { getJson } from './readRequest'\n",
         "import { getJson } from './readRequest'\n"
         "import { requestDirectorMusic, requestEnhancement, requestSong, type SongWriteParams } from '../lib/songWriter'\n"),
        ("""export async function writeSong(params: {
  description: string
  instrumental?: boolean
  duration_seconds?: number
  seed?: number
  reference_image_path?: string
  model_type?: string
}): Promise<{ style: string; lyrics: string; raw: string }> {
  const res = await fetch(`${BASE}/api/v1/llm/write-song`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Song writing failed' }))
    throw new Error(err.detail || 'Song writing failed')
  }
  return res.json()
}
""",
         """export async function writeSong(params: SongWriteParams): Promise<{ style: string; lyrics: string; raw: string }> {
  return requestSong(`${BASE}/api/v1/llm/write-song`, params)
}
"""),
        ("""}): Promise<{ audio_path: string; filename: string; style: string; lyrics: string; job_id?: string | null }> {
  const res = await fetch(`${BASE}/api/v1/director/generate-music`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Music generation failed' }))
    throw new Error(err.detail || 'Music generation failed')
  }
  return res.json()
}
""",
         """}): Promise<{ audio_path: string; filename: string; style: string; lyrics: string; job_id?: string | null }> {
  return requestDirectorMusic(`${BASE}/api/v1/director/generate-music`, params)
}
"""),
        # api.enhancePrompt sends the stored choice of the prompt enhancement
        ("""  const res = await fetch(`${BASE}/api/v1/llm/enhance-prompt`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Enhancement failed' }))
    throw Object.assign(new Error(err.detail || 'Enhancement failed'), {
      draft_history_id: res.headers.get('X-Maestro-Draft-History') || undefined,
    })
  }
  return res.json()
}
""",
         """  return requestEnhancement(`${BASE}/api/v1/llm/enhance-prompt`, params)
}
"""),
    ),
    "ui/src/components/Sidebar/PromptInput.tsx": (
        ("import { SidebarMenu } from './SidebarMenu'\n",
         "import { SidebarMenu } from './SidebarMenu'\n"
         "import { SongWriterSettings, useSongWriter } from './SongWriterSettings'\n"
         "import { PROMPT_ENHANCER } from '../../lib/songWriter'\n"),
        ("  const promptEnhanceError = useStore(s => s.promptEnhanceError)\n",
         "  const promptEnhanceError = useStore(s => s.promptEnhanceError)\n"
         "  const enhancer = useSongWriter(PROMPT_ENHANCER)\n"),
        # the settings of the prompt enhancement, below its messages
        ("""          {promptEnhanceError}
        </div>
      )}
""",
         """          {promptEnhanceError}
        </div>
      )}
      <details className="mb-1.5 text-[10px] text-text-muted">
        <summary className="cursor-pointer">Prompt enhancement settings</summary>
        <div className="mt-1.5"><SongWriterSettings writer={enhancer} /></div>
      </details>
"""),
    ),
    "ui/src/components/Sidebar/MusicControls.tsx": (
        ("import { Yue2Controls } from './Yue2Controls'\n",
         "import { Yue2Controls } from './Yue2Controls'\n"
         "import { SongWriterSettings, useSongWriter } from './SongWriterSettings'\n"
         "import { songWriterErrorDetail } from '../../lib/songWriter'\n"),
        ("  const [writeError, setWriteError] = useState<string | null>(null)\n",
         "  const [writeError, setWriteError] = useState<string | null>(null)\n"
         "  const [writeDetail, setWriteDetail] = useState<string | null>(null)\n"
         "  const songWriter = useSongWriter()\n"),
        # api.writeSong sends the stored choice, the one the panel shows
        ("    setWriteError(null)\n    try {\n      const r = await api.writeSong({\n",
         "    setWriteError(null)\n    setWriteDetail(null)\n    try {\n      const r = await api.writeSong({\n"),
        ("      setWriteError(e instanceof Error ? e.message : 'Song writing failed')\n",
         "      setWriteError(e instanceof Error ? e.message : 'Song writing failed')\n"
         "      setWriteDetail(songWriterErrorDetail(e))\n"),
        ("        <button\n          onClick={handleWriteSong}\n",
         "        <SongWriterSettings writer={songWriter} />\n        <button\n          onClick={handleWriteSong}\n"),
        ("        {writeError && <p className=\"text-[10px] text-red-400 leading-snug\">{writeError}</p>}\n",
         "        {writeError && <p role=\"alert\" className=\"text-[10px] text-red-400 leading-snug\">{writeError}</p>}\n"
         "        {writeDetail && <details className=\"text-[10px] text-text-muted\">"
         "<summary className=\"cursor-pointer\">Technical details</summary>"
         "<pre className=\"whitespace-pre-wrap\">{writeDetail}</pre></details>}\n"),
    ),
    # the values get_live_stats adds through app/maestro_gpu_stats.py
    "ui/src/types/index.ts": (
        ("""    vram_percent: number
  }
  /** Generation model currently resident in VRAM (WGP/mmgp). `loaded`
""",
         """    vram_percent: number
    /** NVML's temperature (°C) and power draw (W) of the GPU; null where NVML refuses the query. */
    temperature_c?: number | null
    power_w?: number | null
    /** The memory the GPU uses where NVML reports none of its own, such as the
     *  unified memory of the NVIDIA GB10: CUDA's figures, else the system's. */
    shared_memory?: { used_gb: number; total_gb: number; percent: number; source: 'cuda' | 'system' }
  }
  /** Generation model currently resident in VRAM (WGP/mmgp). `loaded`
"""),
    ),
    # the SYSTEM panel shows a GPU whose memory NVML refuses, with its
    # temperature, its power and the memory it shares with the system
    "ui/src/components/Sidebar/HardwareStatusBar.tsx": (
        ("  const fmtG = (v?: number) => (v == null ? '—' : `${v.toFixed(1)}G`)\n",
         """  const fmtG = (v?: number) => (v == null ? '—' : `${v.toFixed(1)}G`)
  const shared = gpu?.shared_memory
  const gpuMemory = shared
    ? { used: shared.used_gb, total: shared.total_gb, percent: shared.percent,
        title: shared.source === 'cuda'
          ? 'Memory the GPU shares with the system, as CUDA reports it (NVML reports no memory for this GPU)'
          : 'Memory of the system, which the GPU shares (NVML reports no memory for this GPU)' }
    : { used: gpu?.vram_used_gb, total: gpu?.vram_total_gb, percent: gpu?.vram_percent ?? 0, title: undefined }
  const temperature = gpu?.temperature_c == null ? '—' : `${gpu.temperature_c.toFixed(0)} °C`
  const power = gpu?.power_w == null ? '—' : `${gpu.power_w.toFixed(0)} W`
  const gpuReadings = gpu?.temperature_c != null || gpu?.power_w != null
"""),
        ("""            title={`GPU compute ${gpu.percent.toFixed(0)}% (NVIDIA) · VRAM ${fmtGb(gpu.vram_used_gb, gpu.vram_total_gb)}`}
          >
            <Zap size={11} className="text-text-muted" />
            <span className="tabular-nums">{gpu.percent.toFixed(0)}%</span>
            <span className={`tabular-nums ${fullnessText(gpu.vram_percent)}`}>{fmtG(gpu.vram_used_gb)}</span>
""",
         """            title={`GPU compute ${gpu.percent.toFixed(0)}% (NVIDIA) · VRAM ${fmtGb(gpuMemory.used, gpuMemory.total)}`
              + (gpuReadings ? ` · ${temperature} · ${power}` : '')}
          >
            <Zap size={11} className="text-text-muted" />
            <span className="tabular-nums">{gpu.percent.toFixed(0)}%</span>
            <span className={`tabular-nums ${fullnessText(gpuMemory.percent)}`}>{fmtG(gpuMemory.used)}</span>
"""),
        ("""            <Gauge
              label="VRAM"
              percent={gpu.vram_percent}
              value={fmtGb(gpu.vram_used_gb, gpu.vram_total_gb)}
              fill={fullnessColor(gpu.vram_percent)}
            />
          </>
""",
         """            <Gauge
              label="VRAM"
              percent={gpuMemory.percent}
              value={fmtGb(gpuMemory.used, gpuMemory.total)}
              fill={fullnessColor(gpuMemory.percent)}
              title={gpuMemory.title}
            />
            {gpuReadings && (
              <div className="flex items-center gap-2 text-[10px]" title="GPU temperature and power draw (NVIDIA, as reported by nvidia-smi)">
                <span className="w-10 shrink-0 text-text-muted uppercase tracking-wide">Temp</span>
                <span className="flex-1 text-text-secondary tabular-nums">{temperature}</span>
                <span className="shrink-0 text-text-muted uppercase tracking-wide">Power</span>
                <span className="w-[92px] shrink-0 text-right text-text-secondary tabular-nums">{power}</span>
              </div>
            )}
          </>
"""),
    ),
}
UI_FILES = ("ui/src/lib/songWriter.ts", "ui/src/components/Sidebar/SongWriterSettings.tsx")


def patch_ui():
    for path in UI_FILES:
        if not Path(path).is_file():
            fail(f"{path} is missing; the Dockerfile copies it from patch/ui before this step")
    for path, replacements in UI_EDITS.items():
        text = read(path)
        for old, new in replacements:
            count = text.count(old)
            if count != 1:
                fail(f"{path} contains {count} times, expected once: {old.splitlines()[0].strip()}")
            text = text.replace(old, new)
        Path(path).write_text(text, encoding="utf-8")
        print(f"upstream-patch: {path}: {len(replacements)} changes", flush=True)


def main(argv):
    actions = {"launch": patch_launch, "resume": patch_resume, "llm": patch_llm, "gpu": patch_gpu, "ui": patch_ui}
    if len(argv) != 2 or argv[1] not in actions:
        fail(f"usage: {argv[0]} {'|'.join(actions)}")
    actions[argv[1]]()


if __name__ == "__main__":
    main(sys.argv)
