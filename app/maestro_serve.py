"""Start Maestro headless, configured from the environment.

Upstream starts Maestro from Pinokio, which passes the port in SERVER_PORT and
keeps every setting in app/wgp_config.json. This launcher is the entrypoint of
the image and does what Pinokio does:

- /state receives everything Maestro writes besides models and outputs:
  settings, the queue it saves, projects, uploads of the interface. Maestro
  writes all of it into its own app directory, so the launcher runs a copy of
  that directory from /state, and the image itself stays read-only.
- /models receives the model weights, the LoRAs and the HuggingFace cache;
  /output receives every generated file. The launcher links the directories
  Maestro writes them to.
- MAESTRO_CONFIG, a JSON object, is merged into wgp_config.json at every start,
  so a deployment sets any of Maestro's own settings without the interface.
- MAESTRO_<SETTING>_FILE names a file, such as a Docker secret, that holds one
  of Maestro's API keys; its content is set in wgp_config.json at every start,
  after MAESTRO_CONFIG, so the key stands neither in the environment nor in the
  deployment. wgp_config.json is readable for the service user only.
- /state/machine-id is the machine id of the installation, which Maestro reads
  through /etc/machine-id of the image; the launcher writes it on the first
  start, so every new container of the installation has the same id. Where the
  id Maestro reads changes, the launcher removes the Agent Access binding of
  the earlier id.
- MAESTRO_LLM_THREADS, the number of language model calls of the API that run
  at the same time (app/maestro_off_loop.py), is checked at the start; an
  invalid value stops it with the name of the variable.
- MAESTRO_RESUME_LIMIT, how often Maestro starts a Studio job again on its own
  after Maestro stopped while the job ran (app/maestro_resume.py), is checked
  at the start; an invalid value stops it with the name of the variable.
- services.llm_timeout_seconds of wgp_config.json, the seconds every request
  of the language model waits for its answer (app/maestro_llm_timeout.py),
  default 600, is read at the start after MAESTRO_CONFIG; an invalid value
  stops it with the name of the setting.
- HealthProbe answers the HEALTHCHECK of the image, bin/maestro-health, on the
  event loop of the server, before any other part of Maestro sees the request.
- A reverse proxy that strips a path prefix announces it in the header
  X-Forwarded-Prefix; ForwardedPrefix gives it to the application as ASGI
  root_path, which is what the classic Gradio interface builds its URLs from.
- MAESTRO_HOMES switches on the per-user homes of app/maestro_users.py: every
  request belongs to one user and writes into his own folder below
  MAESTRO_HOMES. Then MAESTRO_QUEUE_DIR takes the place of /state, work without
  a user writes into its outputs directory, files are created with umask 0007,
  and /state and /output are never touched. Without MAESTRO_HOMES nothing of
  this runs.

Tailscale, which the Pinokio launcher refreshes at every start, is not started:
the image is reached through the network it is deployed in.
"""
import ipaddress
import json
import os
import runpy
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

# The read-only upstream source of the image: app/, ui/dist and the files
# app/launch.py reads from its parent directory.
SOURCE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILENAME = "wgp_config.json"
# The settings in "services" of wgp_config.json that hold a credential; each is
# read from the file MAESTRO_<SETTING>_FILE names.
API_KEY_SETTINGS = (
    "llm_remote_api_key",
    "openai_api_key",
    "anthropic_api_key",
    "google_api_key",
    "civitai_api_key",
)
# The volumes of the image; a deployment mounts whatever it wants there.
MODEL_DIR = Path("/models")
OUTPUT_DIR = Path("/output")
STATE_DIR = Path("/state")
# The machine id of the installation, in the state directory; /etc/machine-id
# of the image links to /state/machine-id, and Maestro reads that path.
MACHINE_ID_FILENAME = "machine-id"
MACHINE_ID_PATH = Path("/etc/machine-id")
# The machine id Maestro bound its Agent Access settings to at the last start,
# in the state directory.
BOUND_MACHINE_ID_FILENAME = "machine-id.bound"
# Where Maestro binds its Agent Access settings to the machine id, below its
# app directory (services/agent_access/controller.py)
AGENT_ACCESS_RUNTIME = Path("settings", "agent-access", "runtime.json")
# wgp parses the command line at import; launch.py hands it exactly this.
WGP_ARGV = ["wgp.py", "--multiple-images"]
# Inside the container the server listens on every interface; where it is
# reached from outside is the port mapping of the deployment.
HOST = "0.0.0.0"
PORT = 42003
# the path bin/maestro-health asks, answered by HealthProbe
HEALTH_PATH = "/maestro-health"
# Maestro's output folders; with per-user homes they stay the outputs link of
# the app directory, which leads into the queue directory, and each request
# gets the folder of its user (app/maestro_users.py)
OUTPUT_SETTINGS = ("save_path", "image_save_path", "audio_save_path")
# the homes and the queue belong to the cluster's group shared-access, mode
# 2770: files of the service are created readable and writable for that group
HOMES_UMASK = 0o007


class ConfigurationError(Exception):
    """A setting in the environment that the launcher cannot apply."""


class ForwardedPrefix:
    """ASGI middleware: X-Forwarded-Prefix becomes the root_path of the request.

    Per the ASGI specification the path of a request contains its root_path, so
    the prefix goes in front of both; the routes of the application strip it
    again. A redirect to a root-absolute Location gets the prefix as well, the
    way a reverse proxy rewrites it, because Maestro redirects /classic to
    /classic/. Only the header of the proxy in front of the service sets the
    prefix, and a value that is not a path is ignored.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        prefix = ""
        if scope["type"] in ("http", "websocket"):
            prefix = forwarded_prefix(scope.get("headers", []))
            if prefix and not scope["path"].startswith(prefix + "/") and scope["path"] != prefix:
                scope = dict(scope)
                scope["root_path"] = prefix + scope.get("root_path", "")
                scope["path"] = prefix + scope["path"]
                if scope.get("raw_path") is not None:
                    scope["raw_path"] = prefix.encode("utf-8") + scope["raw_path"]
        if not prefix:
            await self.app(scope, receive, send)
            return

        encoded = prefix.encode("utf-8")

        async def send_with_prefix(message):
            if message["type"] == "http.response.start":
                headers = []
                for name, value in message.get("headers", []):
                    if (
                        name.lower() == b"location"
                        and value.startswith(b"/")
                        and not value.startswith(b"//")
                        and not value.startswith(encoded + b"/")
                    ):
                        value = encoded + value
                    headers.append((name, value))
                message = dict(message, headers=headers)
            await send(message)

        await self.app(scope, receive, send_with_prefix)


class HealthProbe:
    """ASGI middleware: answers the HEALTHCHECK of the image on the event loop.

    bin/maestro-health asks HEALTH_PATH from inside the container. The answer
    comes from here, without a worker thread and without a file, so a
    generation that keeps the worker threads busy or a file system under
    memory pressure does not delay it; it shows that the server takes
    connections and that its event loop runs. Every other request, and this
    path from another address, goes to the application.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] == "http" and scope.get("path") == HEALTH_PATH and scope.get("method") in ("GET", "HEAD")
                and loopback(scope.get("client"))):
            await send({"type": "http.response.start", "status": 200,
                        "headers": [(b"content-type", b"text/plain"), (b"content-length", b"3"),
                                    (b"cache-control", b"no-store")]})
            await send({"type": "http.response.body", "body": b"ok\n" if scope["method"] == "GET" else b""})
            return
        await self.app(scope, receive, send)


def loopback(client):
    """True where the ASGI client of a request is an address of this container's loopback."""
    if not client:
        return False
    try:
        return ipaddress.ip_address(client[0]).is_loopback
    except ValueError:
        return False


def forwarded_prefix(headers):
    for name, value in headers:
        if name.lower() == b"x-forwarded-prefix":
            prefix = value.decode("latin-1").split(",")[0].strip().rstrip("/")
            if prefix.startswith("/") and not prefix.startswith("//") and all(
                character.isalnum() or character in "/-._~" for character in prefix
            ):
                return prefix
    return ""


def replace_file(source, target):
    """Copy a file over an older copy, also where that copy is read-only.

    A file the image ships read-only (git's pack files, mode 0444) is copied
    with its mode, so the next start cannot write into it; removing it first
    only needs the directory to be writable, which the state directory is.
    """
    if os.path.lexists(target):
        os.unlink(target)
    return shutil.copy2(source, target)


def prepare_state(source=SOURCE_DIR, state=STATE_DIR):
    """Copy the app directory into the state directory and return the copy.

    The code of the image replaces the code in the copy at every start, so an
    updated image runs its own version; what Maestro wrote there beside the
    code stays. Everything else of the source is linked, read-only.
    """
    state.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(source / "app", state / "app", symlinks=True, dirs_exist_ok=True,
                        copy_function=replace_file)
    except (OSError, shutil.Error) as error:
        raise ConfigurationError(f"cannot write {state}: {error}") from error
    for entry in source.iterdir():
        if entry.name == "app":
            continue
        link = state / entry.name
        if link.is_symlink() and Path(os.readlink(link)) == entry:
            continue
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.exists():
            shutil.rmtree(link)
        link.symlink_to(entry)
    return state / "app"


def link_directories(app_dir, models=MODEL_DIR, output=OUTPUT_DIR):
    """Point the directories Maestro writes into at the volumes."""
    for name, target in (("ckpts", models), ("loras", models / "loras"), ("outputs", output)):
        target.mkdir(parents=True, exist_ok=True)
        link = app_dir / name
        if link.is_symlink() and Path(os.readlink(link)) == target:
            continue
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            raise ConfigurationError(f"{link} is a directory; it must link to {target}")
        link.symlink_to(target)


def configuration_override():
    value = os.environ.get("MAESTRO_CONFIG", "").strip()
    if not value:
        return {}
    try:
        override = json.loads(value)
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"MAESTRO_CONFIG is no valid JSON: {error}") from error
    if not isinstance(override, dict):
        raise ConfigurationError("MAESTRO_CONFIG must be a JSON object, such as {\"video_profile\": 4}")
    return override


def api_key_variable(setting):
    return f"MAESTRO_{setting.upper()}_FILE"


def api_keys_from_files():
    """Read the API keys whose files the environment names, by setting.

    A message names the variable and the path, never the content of the file.
    """
    keys = {}
    for setting in API_KEY_SETTINGS:
        variable = api_key_variable(setting)
        path = os.environ.get(variable, "").strip()
        if not path:
            continue
        try:
            key = Path(path).read_text(encoding="utf-8").strip()
        except OSError as error:
            raise ConfigurationError(f"{variable} names {path}, which cannot be read: {error.strerror}") from None
        except UnicodeDecodeError:
            raise ConfigurationError(f"{variable} names {path}, which is no UTF-8 text") from None
        if not key:
            raise ConfigurationError(f"{variable} names {path}, which is empty")
        keys[setting] = key
    return keys


def merge(configuration, override):
    """Merge override into configuration; nested objects merge key by key.

    Maestro keeps nested settings such as "services", which also holds the
    active workspace, so an override of one nested key keeps its siblings.
    """
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(configuration.get(key), dict):
            merge(configuration[key], value)
        else:
            configuration[key] = value
    return configuration


def replace_text(path, text, mode):
    """Replace path with text in one step, with exactly this mode."""
    temporary = path.with_name(f".{path.name}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    os.fchmod(descriptor, mode)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temporary, path)


def write_private(path, text):
    """Replace path with text in one step, readable for the service user only.

    Maestro rewrites the file in place when a setting changes, which keeps
    the mode.
    """
    replace_text(path, text, 0o600)


def write_configuration(app_dir, override, api_keys):
    """Merge MAESTRO_CONFIG, then the API keys, into Maestro's configuration file.

    Maestro writes that file on its first start, tuned to the hardware it
    detects. Where it does not exist yet, one import of the engine in a
    separate process creates it exactly that way, and the settings are merged
    on top before the server imports the engine with it. The API keys go in
    last, so a key file wins over a key in MAESTRO_CONFIG.
    """
    config_file = app_dir / CONFIG_FILENAME
    if not override and not api_keys:
        # a key entered in the interface is kept private as well
        if config_file.is_file():
            config_file.chmod(0o600)
        return
    if not config_file.is_file():
        print("[maestro-serve] creating Maestro's hardware-tuned configuration", flush=True)
        subprocess.run(
            [sys.executable, "-c", f"import sys; sys.argv = {WGP_ARGV!r}; import wgp"],
            cwd=app_dir,
            check=True,
        )
    configuration = merge(json.loads(config_file.read_text(encoding="utf-8")), override)
    if api_keys:
        configuration = merge(configuration, {"services": dict(api_keys)})
    write_private(config_file, json.dumps(configuration, indent=4))
    if override:
        print(f"[maestro-serve] applied MAESTRO_CONFIG: {', '.join(sorted(override))}", flush=True)
    for setting in sorted(api_keys):
        print(f"[maestro-serve] applied {api_key_variable(setting)}: services.{setting}", flush=True)


def read_machine_id(path):
    """The machine id in path without its newline; empty where there is none."""
    try:
        return path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return ""


def ensure_machine_id(app_dir, state=STATE_DIR, machine_id_path=MACHINE_ID_PATH):
    """Give the installation a machine id, and bind Agent Access to it.

    Maestro binds its Agent Access settings to the machine id it reads from
    /etc/machine-id. The image has none of its own and links that path to
    <state>/machine-id; without the file Maestro takes the hostname and the
    MAC address of the container, which change with every new container, and
    then refuses every start after the first one. An id that Maestro reads is
    never replaced, so a deployment that mounts the machine id of its host
    keeps it. Where Maestro reads no id or an empty one, <state>/machine-id
    receives a random id in the format of systemd: 32 hexadecimal digits and a
    newline.

    <state>/machine-id.bound holds the id of the last start. Where the id
    Maestro reads now differs from it, the binding of the earlier id is
    removed, and Maestro binds the settings to the id it reads now: on the
    first start of this image on a state directory of an earlier version, when
    a deployment starts to mount the id of its host, and when an empty file got
    a new id.
    """
    path = state / MACHINE_ID_FILENAME
    bound = state / BOUND_MACHINE_ID_FILENAME
    try:
        machine_id = read_machine_id(machine_id_path)
        if not machine_id:
            machine_id = uuid.uuid4().hex
            replace_text(path, machine_id + "\n", 0o644)
            print(f"[maestro-serve] created the machine id of this installation in {path}", flush=True)
        if read_machine_id(bound) != machine_id:
            # before the record is written, so a start that breaks off in
            # between removes the binding again at its next start
            release_agent_access_binding(app_dir)
            replace_text(bound, machine_id + "\n", 0o600)
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigurationError(f"cannot set the machine id of this installation in {state}: {error}") from error


def release_agent_access_binding(app_dir):
    """Remove the binding of the Agent Access settings to an earlier identity.

    Maestro stores a hash of its machine id and its app directory as
    installation_binding in settings/agent-access/runtime.json and refuses to
    start when the hash differs, so paired credentials do not work on another
    machine they were copied to. This runs only where the machine id Maestro
    reads differs from the one of the last start in the same state directory.
    Then the binding was made for an identity of an earlier container (the
    hostname and the MAC address an image without machine id file took, or an
    id the deployment no longer gives); the state directory is the
    installation, and keeping the binding would refuse every start from now
    on. Limitation: the launcher cannot tell a copy from a new id of the same
    installation, so the binding never ties /state to one machine: a copy on
    another machine, or a /state that hosts with their own mounted ids share,
    gets a new binding at every start with a different id.

    Maestro writes the binding itself where the key is missing
    (services/agent_access/state.py, RuntimeState._initialize), so the
    launcher removes it and never computes it; every other setting stays.
    """
    runtime = app_dir / AGENT_ACCESS_RUNTIME
    if not runtime.is_file():
        return
    try:
        settings = json.loads(runtime.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"{runtime} is no valid JSON: {error}") from error
    if not isinstance(settings, dict) or "installation_binding" not in settings:
        return
    del settings["installation_binding"]
    replace_text(runtime, json.dumps(settings, indent=2), runtime.stat().st_mode & 0o777)
    print(f"[maestro-serve] removed the Agent Access binding of an earlier machine id from {runtime}; "
          "Maestro binds it to the current machine id", flush=True)


def homes_override(override):
    """MAESTRO_CONFIG with the output folders of the per-user homes.

    The output folder of a request is the folder of its user; the stored one
    is where work without a user writes, the outputs link into the queue
    directory. MAESTRO_CONFIG cannot move it, so nothing writes into /output.
    """
    named = sorted(set(OUTPUT_SETTINGS) & set(override))
    if named:
        raise ConfigurationError(f"MAESTRO_CONFIG sets {', '.join(named)}, which MAESTRO_HOMES decides; "
                                 "remove it from MAESTRO_CONFIG")
    return merge(dict(override), {key: "outputs" for key in OUTPUT_SETTINGS})


def prepare_homes(queue):
    """Run Maestro from the queue directory, and never touch /state or /output.

    Maestro reads no machine id there (the link of the image leads into
    /state) and takes the hostname and the MAC address of the container,
    which change with every container; the binding of the Agent Access
    settings is therefore released at every start, and Maestro binds them
    again.
    """
    os.umask(HOMES_UMASK)
    app_dir = prepare_state(state=queue)
    release_agent_access_binding(app_dir)
    link_directories(app_dir, output=queue / "outputs")
    return app_dir


def llm_threads():
    """MAESTRO_LLM_THREADS, checked at the start, so an invalid value stops it with its name."""
    import maestro_off_loop

    try:
        return maestro_off_loop.thread_count()
    except ValueError as error:
        raise ConfigurationError(str(error)) from error


def resume_limit():
    """MAESTRO_RESUME_LIMIT, checked at the start, so an invalid value stops it with its name."""
    import maestro_resume

    try:
        return maestro_resume.limit()
    except ValueError as error:
        raise ConfigurationError(str(error)) from error


def llm_timeout(app_dir):
    """services.llm_timeout_seconds of the configuration, checked at the start, so an invalid value stops it with its name.

    Read once here, from the configuration of the deployment, so the settings
    file of a user of the per-user homes cannot change it.
    """
    import maestro_llm_timeout

    config_file = app_dir / CONFIG_FILENAME
    services = {}
    if config_file.is_file():
        try:
            configuration = json.loads(config_file.read_text(encoding="utf-8"))
        except ValueError as error:  # also an integer longer than Python reads
            raise ConfigurationError(f"{config_file} is no valid JSON: {error}") from error
        if isinstance(configuration, dict) and isinstance(configuration.get("services"), dict):
            services = configuration["services"]
    try:
        seconds = maestro_llm_timeout.configure(services)
    except ValueError as error:
        raise ConfigurationError(str(error)) from error
    if maestro_llm_timeout.SETTING in services:
        print(f"[maestro-serve] Maestro waits up to {seconds} s for each answer of the language model "
              f"(services.{maestro_llm_timeout.SETTING})", flush=True)
    return seconds


def homes_settings():
    """The settings of the per-user homes, or None where MAESTRO_HOMES is unset."""
    import maestro_users

    try:
        return maestro_users.settings_from_environment()
    except maestro_users.SettingsError as error:
        raise ConfigurationError(str(error)) from None


def main():
    import uvicorn

    # Maestro reads the address it serves on from these, as under Pinokio
    os.environ["SERVER_NAME"], os.environ["SERVER_PORT"] = HOST, str(PORT)
    homes = homes_settings()
    if homes is None:
        app_dir = prepare_state()
        ensure_machine_id(app_dir)
        link_directories(app_dir)
        write_configuration(app_dir, configuration_override(), api_keys_from_files())
    else:
        app_dir = prepare_homes(Path(homes.queue_dir))
        write_configuration(app_dir, homes_override(configuration_override()), api_keys_from_files())
        print(f"[maestro-serve] per-user homes below {homes.homes}, queue in {homes.queue_dir}", flush=True)

    os.chdir(app_dir)
    # Maestro imports its modules from the copy, never from the read-only source.
    sys.path[:] = [path for path in sys.path if Path(path or ".").resolve() != SOURCE_DIR / "app"]
    sys.path.insert(0, str(app_dir))
    # from the copy as well, the module launch.py then uses
    llm_threads()
    resume_limit()
    llm_timeout(app_dir)
    launch = runpy.run_path(str(app_dir / "launch.py"), run_name="maestro_launch")
    launch["install_quiet_access_filter"]()
    app = launch["api"]
    if homes is not None:
        import maestro_users

        try:
            maestro_users.install(launch, homes)
        except maestro_users.LandlockUnavailable:
            # the log names why, in the one line start_landlock printed
            raise SystemExit(1) from None
        app = maestro_users.UserScope(app, homes)
    print(f"[maestro-serve] Maestro listens on {HOST}:{PORT}", flush=True)
    uvicorn.run(HealthProbe(ForwardedPrefix(app)), host=HOST, port=PORT)


def health():
    """Exit code 0 when the server answers HEALTH_PATH, as bin/maestro-health checks.

    The server listens only after launch.py has run to its end, so an answer
    means the whole server is up. The HEALTHCHECK of the image runs
    bin/maestro-health, which starts no interpreter.
    """
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{HEALTH_PATH}", timeout=10) as response:
            return 0 if response.status == 200 else 1
    except OSError as error:
        print(f"[maestro-serve] not healthy: {error}", flush=True)
        return 1


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--health"]:
            sys.exit(health())
        main()
    except ConfigurationError as error:
        raise SystemExit(f"[maestro-serve] configuration error: {error}")
