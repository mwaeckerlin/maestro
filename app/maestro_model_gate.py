"""Keep a load or unload of the language model from replacing the model while it writes.

The API runs its calls of the language model side by side in worker threads
(app/maestro_off_loop.py). Upstream's llm_service holds no lock while it
generates: a load of another local model, such as the enhancement handler's
_ensure_llm_loaded(model_id=...) beside a song, stops the running llama-server
in _unload_inner(), and the song fails with a connection error; an unload, as
upstream makes before every job of the GPU, empties the model id a remote
request reads, and the next request fails with «LLM not loaded». This module
wraps llm_service when it is imported:

- generate and generate_streaming use the model: any number of them run side by
  side;
- load_model and unload_model change it: such a change waits until every
  running generation has ended, and a generation that starts meanwhile waits
  until the change is done.

A load decides whether it changes the model while it holds the gate as a user,
inside keep_loaded, so neither a change nor the idle unload runs between the
decision and the load. A load that leaves the model alone runs as a user and
does not wait for generations: one of the remote provider, endpoint and key
loaded now while no local server runs (with Anthropic also its model, which
its request names), and one of the local model, device and MTP setting that
already run, which load_model returns from at once. A remote load that
switches the provider, endpoint or key waits for the running generations,
which read them when they send. An unload while no local server runs
holds no memory of the GPU: where another thread uses the model it unloads
nothing, so a job of the GPU does not wait for a remote song and the song keeps
its model, and the idle unload follows once the last generation has ended;
where no other thread uses it, the unload takes the change in the same step
as it finds that out (Gate.change_unless_used), so a song that starts
meanwhile waits for the unload and then loads again.

with_model runs a song's load and its request as one: after the load it checks,
as a user of the model, that the model it asked for is loaded, and loads again
where a change came in between, at most ATTEMPTS times.

unless_used wraps the load and the unload of Settings, which hold upstream's
generation lock: where another change runs or waits, or where they would
change the model while other threads use it, they raise an HTTP 409 at once
instead of waiting; an unload of a remote model in use still unloads nothing
and answers as before.

install stops where llm_service lacks a name the gate reads (READS), so a
rename upstream stops the build instead of turning a check into a pass.

A generation already running in the same thread does not hold up a change it
makes itself; two threads that each run a generation and then change the model
would wait for each other, and nothing in llm_service does that. The idle
unload of llm_service never waits: it calls unload_model holding
llm_service._lock, which a running load needs, and unloads only while no
generation keeps the model (keep_loaded); every generation enters the gate
inside keep_loaded.
"""
import functools
import importlib.abc
import inspect
import sys
import threading
from contextlib import contextmanager

MODULE = "services.llm_service"
# how often with_model loads the model before it gives up
ATTEMPTS = 3

# the names of llm_service the gate reads to decide, besides the functions it wraps
READS = ("_process", "_model_id", "_provider", "_remote_url", "_api_key", "_device", "_runtime_details",
         "_mtp_acceleration", "_lock", "DEFAULT_HF_REPO", "MODEL_REGISTRY", "local_model_device",
         "_openai_compatible_server_url", "is_loaded")
# the sentence of the 409 a load or unload of Settings answers instead of waiting for the model
IN_USE = ("The language model is busy with another request, such as a song or a load. "
          "Nothing was changed; try again when that request is done.")

# the arguments of the last load_model of a thread, for with_model
_wanted = threading.local()
# set while a load or unload of this thread refuses to wait for the gate (unless_used)
_refusing = threading.local()


class ModelChanged(RuntimeError):
    """Another request changed the language model each time between a song's load and its request."""

    def __init__(self, attempts):
        super().__init__(f"the language model changed {attempts} times between its load and the request")
        self.attempts = attempts


class ModelInUse(RuntimeError):
    """A load or unload that refuses to wait would have to wait for a change or for the model's users."""

    def __init__(self):
        super().__init__(IN_USE)


class Gate:
    """Shared use by generations, exclusive change by loads and unloads; a waiting change goes first."""

    def __init__(self):
        self._condition = threading.Condition()
        self._using = 0
        self._changer = None
        self._changes = 0
        self._waiting = 0
        self._local = threading.local()

    def _own_uses(self):
        return getattr(self._local, "uses", 0)

    def others_using(self):
        """How many uses of other threads run now."""
        with self._condition:
            return self._using - self._own_uses()

    @contextmanager
    def use(self, blocking=True):
        """A use of the model: yields True; with blocking False, False and no use where a change runs or waits."""
        own = self._own_uses()
        me = threading.get_ident()
        with self._condition:
            # a thread that already uses the model, or changes it, goes on
            goes_on = own > 0 or self._changer == me
            while not goes_on and (self._changer is not None or self._waiting) and blocking:
                self._condition.wait()
            entered = goes_on or not (self._changer is not None or self._waiting)
            if entered:
                self._using += 1
        if not entered:
            yield False
            return
        self._local.uses = own + 1
        try:
            yield True
        finally:
            self._local.uses = own
            with self._condition:
                self._using -= 1
                self._condition.notify_all()

    @contextmanager
    def change(self):
        own = self._own_uses()
        me = threading.get_ident()
        with self._condition:
            if self._changer != me:
                self._waiting += 1
                try:
                    while self._changer is not None or self._using > own:
                        self._condition.wait()
                finally:
                    self._waiting -= 1
                    # readers held back by this waiting change go on where it gives up
                    self._condition.notify_all()
                self._changer = me
            self._changes += 1
        try:
            yield
        finally:
            self._end_change()

    @contextmanager
    def change_unless_used(self, blocking=True):
        """The change, where no other thread uses the model now: yields True; False, without the change, otherwise.

        The decision and the change are one step under the condition, so no use
        starts between them. It waits only for a change of another thread
        that runs, and with blocking False not even for that one. The condition
        is not held while the caller changes the model: unload_model takes
        llm_service._lock, which a use takes first.
        """
        own = self._own_uses()
        me = threading.get_ident()
        with self._condition:
            if self._changer != me:
                while self._changer is not None and blocking:
                    self._condition.wait()
                if self._changer is not None or self._using > own:
                    free = False
                else:
                    free = True
                    self._changer = me
            else:
                free = True
            if free:
                self._changes += 1
        if not free:
            yield False
            return
        try:
            yield True
        finally:
            self._end_change()

    def _end_change(self):
        with self._condition:
            self._changes -= 1
            if not self._changes:
                self._changer = None
            self._condition.notify_all()


def _local_model_runs(llm_service, model_id, device, mtp_acceleration):
    """True when the local server runs the model, device and MTP setting a local load asks for."""
    repo_id = model_id or llm_service.DEFAULT_HF_REPO
    entry = llm_service.MODEL_REGISTRY.get(repo_id, {})
    mtp_requested = mtp_acceleration is True and entry.get("supports_mtp") is True
    return (
        llm_service._model_id == repo_id
        and llm_service._device == llm_service.local_model_device(repo_id, device)
        and llm_service._runtime_details.get("mtp_requested", llm_service._mtp_acceleration) == mtp_requested
    )


def _remote_model_runs(llm_service, model_id, provider, remote_url, api_key):
    """True when a remote load asks for the provider, endpoint and key that generations send to now.

    A song writer's request names the model it chose, so another model of an
    OpenAI-compatible provider leaves a running song alone; Anthropic's request
    names the loaded model, so there the model counts as well.
    """
    if provider in ("remote", "openai"):
        remote_url = llm_service._openai_compatible_server_url(provider, remote_url)
    return (llm_service._provider == provider and llm_service._remote_url == remote_url
            and llm_service._api_key == api_key
            and (provider != "anthropic" or llm_service._model_id == model_id))


def replaces_running_model(llm_service, model_id="", device="cpu", force_reload=False, provider="local",
                           remote_url="", api_key="", *, mtp_acceleration=False, **_):
    """True when load_model with these arguments changes the model that generations use now.

    The conditions are those of llm_service.load_model: a remote provider stops
    a running local server, and where none runs it switches the provider,
    endpoint and key that generations read when they send; a local load starts
    a server where none runs, which also switches a remote provider to local,
    and returns at once for the model, device and MTP setting that run. Where
    llm_service lacks a name this reads, the load counts as a change.
    """
    try:
        if llm_service._process is None:
            return provider == "local" or not _remote_model_runs(llm_service, model_id, provider, remote_url, api_key)
        if provider != "local" or force_reload or not llm_service.is_loaded():
            return True
        return not _local_model_runs(llm_service, model_id, device, mtp_acceleration)
    except AttributeError:
        return True


def loaded_as(llm_service, model_id="", device="cpu", force_reload=False, provider="local",
              remote_url="", api_key="", *, mtp_acceleration=False, **_):
    """True when the model load_model with these arguments asked for is the one loaded now."""
    if not llm_service.is_loaded():
        return False
    if provider == "local":
        return llm_service._process is not None and _local_model_runs(llm_service, model_id, device, mtp_acceleration)
    return _remote_model_runs(llm_service, model_id, provider, remote_url, api_key)


def _load_arguments(load, args, kwargs):
    """The arguments of a load_model call by name, or None where its positional arguments cannot be named."""
    try:
        signature = inspect.signature(load)
        bound = signature.bind(*args, **kwargs)
    except (TypeError, ValueError):
        return None
    if any(parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
           for parameter in signature.parameters.values()):
        # a wrapper without the names of load_model: keywords only are known
        return None if args else dict(kwargs)
    return dict(bound.arguments)


def install(llm_service):
    """Wrap generate, generate_streaming, load_model and unload_model of llm_service once."""
    if getattr(llm_service, "_maestro_model_gate", None) is not None:
        return llm_service._maestro_model_gate
    for name in ("generate", "generate_streaming", "load_model", "unload_model", "keep_loaded"):
        if not callable(getattr(llm_service, name, None)):
            raise RuntimeError(f"{MODULE} has no {name}, which the model gate wraps")
    for name in READS:
        if not hasattr(llm_service, name):
            raise RuntimeError(f"{MODULE} has no {name}, which the model gate reads")
    gate = Gate()

    def using(function):
        @functools.wraps(function)
        def generation(*args, **kwargs):
            # inside keep_loaded, so the idle unload never waits for the gate
            with llm_service.keep_loaded(), gate.use():
                return function(*args, **kwargs)
        return generation

    load, unload = llm_service.load_model, llm_service.unload_model

    @functools.wraps(load)
    def load_model(*args, **kwargs):
        arguments = _load_arguments(load, args, kwargs)
        _wanted.arguments = arguments
        # decided and, where nothing changes, loaded as a user: no change runs
        # between the decision and the load, and the idle unload does not
        # unload the model the decision found
        if getattr(_refusing, "active", False):
            # the load of Settings holds upstream's generation lock: it waits
            # for no change and no use; the gate first, so a change that holds
            # llm_service._lock for a server start does not hold it up either
            with gate.use(blocking=False) as entered:
                if not entered:
                    raise ModelInUse()
                with llm_service.keep_loaded():
                    if arguments is not None and not replaces_running_model(llm_service, **arguments):
                        return load(*args, **kwargs)
            with gate.change_unless_used(blocking=False) as free:
                if not free:
                    raise ModelInUse()
                return load(*args, **kwargs)
        with llm_service.keep_loaded(), gate.use():
            if arguments is not None and not replaces_running_model(llm_service, **arguments):
                return load(*args, **kwargs)
        with gate.change():
            return load(*args, **kwargs)

    @functools.wraps(unload)
    def unload_model(*args, **kwargs):
        owned = getattr(llm_service._lock, "_is_owned", None)
        if owned is not None and owned():
            # the idle unload calls this holding llm_service._lock, which a
            # running load waits for; it unloads only while no generation keeps
            # the model
            return unload(*args, **kwargs)
        # where no other thread uses the model, the unload is the change at
        # once, so no generation starts between that finding and the unload;
        # the unload of Settings holds upstream's generation lock and waits
        # for nothing
        refusing = getattr(_refusing, "active", False)
        with gate.change_unless_used(blocking=not refusing) as free:
            if free:
                return unload(*args, **kwargs)
        if llm_service._process is None and gate.others_using():
            # a remote model holds no memory of the GPU; the idle unload
            # follows after the last generation
            return None
        if refusing:
            raise ModelInUse()
        with gate.change():
            return unload(*args, **kwargs)

    llm_service.generate = using(llm_service.generate)
    llm_service.generate_streaming = using(llm_service.generate_streaming)
    llm_service.load_model = load_model
    llm_service.unload_model = unload_model
    llm_service._maestro_model_gate = gate
    return gate


def with_model(llm_service, load, call):
    """The result of call(), run with the model that load() loads, kept loaded for the whole call.

    load() calls llm_service.load_model; call() runs as a user of the model, so
    no load of another model and no unload of the local model runs during it.
    Where the model changed between load() and call(), load() runs again, at
    most ATTEMPTS times, then ModelChanged. Where load() named no arguments
    of load_model, call() needs a loaded model at least.
    """
    gate = install(llm_service)
    for _ in range(ATTEMPTS):
        _wanted.arguments = None
        load()
        wanted = _wanted.arguments
        with llm_service.keep_loaded(), gate.use():
            if loaded_as(llm_service, **wanted) if wanted is not None else llm_service.is_loaded():
                return call()
    raise ModelChanged(ATTEMPTS)


@contextmanager
def refusing_while_used():
    """A load_model or unload_model of this thread in the block that would wait for the gate raises ModelInUse."""
    before = getattr(_refusing, "active", False)
    _refusing.active = True
    try:
        yield
    finally:
        _refusing.active = before


def unless_used(function):
    """function, load_model or unload_model, called so that it answers HTTP 409 at once where it would wait for the gate."""
    @functools.wraps(function)
    def call(*args, **kwargs):
        with refusing_while_used():
            try:
                return function(*args, **kwargs)
            except ModelInUse as error:
                from fastapi import HTTPException
                raise HTTPException(409, str(error)) from error
    return call


class _InstallOnImport(importlib.abc.MetaPathFinder):
    """Install the gate the moment services.llm_service is imported, wherever that happens first."""

    def find_spec(self, fullname, path, target=None):
        if fullname != MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader

        class Loader:
            """The module's own loader, which installs the gate once the module ran."""

            def create_module(self, spec):
                return loader.create_module(spec)

            def exec_module(self, module):
                loader.exec_module(module)
                install(module)

            def __getattr__(self, name):
                # get_source, get_code, is_package, the resource reader and the rest
                return getattr(loader, name)

        spec.loader = Loader()
        return spec


if MODULE in sys.modules:
    install(sys.modules[MODULE])
elif not any(isinstance(finder, _InstallOnImport) for finder in sys.meta_path):
    sys.meta_path.insert(0, _InstallOnImport())
