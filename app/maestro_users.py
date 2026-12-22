"""Per-user homes (MAESTRO_HOMES): every request belongs to one user, who reaches his own Maestro folder only.

maestro_serve.py puts UserScope in front of Maestro and calls install(); README.md › Per-user homes describes
what a user reaches.
"""
import asyncio
import atexit
import builtins
import contextvars
import copy
import ctypes
import errno
import functools
import importlib.util
import inspect
import io
import ipaddress
import itertools
import json
import math
import os
import pathlib
import posixpath
import queue
import re
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlsplit

import maestro_routes

HOMES_VARIABLE = "MAESTRO_HOMES"
HOME_SUBDIR_VARIABLE = "MAESTRO_HOME_SUBDIR"
USER_HEADER_VARIABLE = "MAESTRO_USER_HEADER"
TRUSTED_PROXIES_VARIABLE = "MAESTRO_TRUSTED_PROXIES"
NETWORK_USERS_VARIABLE = "MAESTRO_NETWORK_USERS"
QUEUE_DIR_VARIABLE = "MAESTRO_QUEUE_DIR"
VIDEO_DECODERS_VARIABLE = "MAESTRO_VIDEO_DECODERS"
VIDEO_DECODERS_TOTAL_VARIABLE = "MAESTRO_VIDEO_DECODERS_TOTAL"
VIDEO_DECODER_TIMEOUT_VARIABLE = "MAESTRO_VIDEO_DECODER_TIMEOUT"
VIDEO_DECODER_LOOP_TIMEOUT_VARIABLE = "MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT"
VIDEO_DECODER_MEMORY_VARIABLE = "MAESTRO_VIDEO_DECODER_MEMORY"
DEFAULT_HOME_SUBDIR = "ai/maestro"
DEFAULT_USER_HEADER = "X-authentik-username"
DEFAULT_QUEUE_DIR = "/queue"
DEFAULT_VIDEO_DECODERS = 4
DEFAULT_VIDEO_DECODERS_TOTAL = 16
DEFAULT_VIDEO_DECODER_TIMEOUT = 120.0
# seconds a capture on the server's event loop takes in all, its start and every call together, while every user
# waits for that loop
DEFAULT_VIDEO_DECODER_LOOP_TIMEOUT = 5.0
# MiB of address space of one decoder process: Python, OpenCV and FFmpeg, and the largest frame it sends
DEFAULT_VIDEO_DECODER_MEMORY = 4096
# the least a decoder works with: it reached 1538 to 1594 MiB of address space after one frame of 1280x720 on 16
# CPUs (npm run test:image, 2026-12-19); and the most setrlimit takes, in bytes a signed 64-bit number
VIDEO_DECODER_MEMORY_MIN = 1600
VIDEO_DECODER_MEMORY_MAX = ((1 << 63) - 1) >> 20
USER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@+-]*")
# the settings of wgp_config.json that name where Maestro writes outputs
OUTPUT_KEYS = frozenset({"save_path", "image_save_path", "audio_save_path"})
# the folder in the Maestro folder of a user with what Maestro keeps for him
# beside his outputs; the workspace list skips names that start with a dot
STATE_FOLDER = ".maestro"
SETTINGS_FILE = ("settings", "wgp_config.json")
PRESETS_FILE = "presets.json"
# the guides a user generated for checkpoints, one file per model type
CHECKPOINT_GUIDES = ("settings", "checkpoint_guides")
CHECKPOINT_TYPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# paths below the app directory and where they lie for a user: {home} is his
# Maestro folder, {state} its STATE_FOLDER; None keeps the path of the app
# directory, for the character library every user reads
USER_PATHS = (
    ("uploads/characters", None),
    ("uploads/character_imports", None),
    ("uploads", "{state}/uploads"),
    ("outputs", "{home}"),
    ("settings/llm_drafts", "{state}/settings/llm_drafts"),
    ("settings/editor_operations", "{state}/settings/editor_operations"),
    ("settings/editor_auto_edit", "{state}/settings/editor_auto_edit"),
    ("cache/gallery-thumbnails", "{state}/cache/gallery-thumbnails"),
    # the transcripts of a user's source audio
    ("cache/source_audio_transcripts", "{state}/cache/source_audio_transcripts"),
)
# Maestro's files in its app directory that it keeps for every user, and the only modules that reach them for a
# user; an entry also covers the temporary files beside it, an owner ending in / every module of that folder
STATE_PATHS = (
    # the configuration of the deployment; a user's settings go to his folder
    ("wgp_config.json", ()),
    # the journal of every user's jobs, the credentials of Agent Access, its assets, transfers and spooled
    # uploads, and the take reviews and Polish budgets it keeps there through production_review
    ("settings/agent-access", ("services/agent_access/", "services/production_review.py")),
    # the held and failed Studio jobs of every user
    ("settings/studio_queue", ("services/studio_enhancement.py",)),
    # the browser subscriptions and the private key of the push notifications
    ("settings/web_push.json", ("services/web_push.py",)),
    # the certificates of the remote access
    ("settings/tailscale-certs", ("services/agent_access/tailscale.py",)),
)
# files below the app directory that Maestro writes for every user while it runs his work; any other write of a
# user there is refused, so no file of his lies where another user reaches it by the same relative name
MACHINE_FILES = (
    # the timings and durations of every job: services/performance_tuning.py and services/generation_eta.py
    "settings/performance_tuning.sqlite3",
    "settings/generation_eta_history.sqlite3",
    # yt-dlp, which the clip preview of the editor downloads
    "settings/web-media/tools",
    # model runtimes; the caches of Triton and Inductor, whose code Maestro's process loads, lie in its home
    # (TRITON_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR), which a program of a user only reads
    ".cache/audiocpp",
    "checkpoints/hf_cache",
    # the definition wgp writes for a model it quantizes
    "finetunes",
    # the runtime of MAGI-2, which its first job installs
    "cache/magi2",
)
# the same beside the app directory, in the queue directory: the log of llama-server, the runtime of the Kandinsky
# upscale and the cache of the speaker diarization
QUEUE_MACHINE_FILES = ("logs/llm", "cache/kandinsky-sr", "cache/HF_HOME")
# the defaults wgp writes for a model type it has none of
MACHINE_SETTINGS = re.compile(r"settings/[^/]+_settings\.json")
# the folders below the app directory every user reads, which a path of a request may name
SHARED_LIBRARIES = ("ckpts", "loras")
# a path here names what the process has open, its memory or a device, which may change before native code opens it
SYSTEM_FOLDERS = ("/proc", "/dev", "/sys")
# a prefix FFmpeg, OpenCV, decord and PyAV read as a protocol, such as file:, concat: or subfile,,start,0,end,0,,:
PROTOCOL = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*)(,[^:/]*)?:")
# the protocols of FFmpeg that open local files, devices or descriptors, written without //; FFmpeg compares the
# name case-sensitively
LOCAL_PROTOCOLS = frozenset({"async", "bluray", "cache", "concat", "concatf", "crypto", "fd", "file", "hls",
                             "md5", "pipe", "subfile", "tee", "unix", "ipfs", "ipns", "android_content"})
WEB_PROTOCOLS = ("http://", "https://")
# the longest path the kernel opens; a longer text is no path, and only its protocol and the paths in it count
PATH_MAX = 4096
# the one form of a data: URL that passes: a media type and base64 content, as a browser writes an image
DATA_URL = re.compile(r"data:[A-Za-z0-9.+-]+/[A-Za-z0-9.+-]+(;[A-Za-z0-9.+-]+=[A-Za-z0-9.+-]+)*;base64,[A-Za-z0-9+/]*={0,2}")
# an absolute path inside a text, such as a filter of FFmpeg in a title: a / after no character of a path
EMBEDDED_PATH = re.compile(r"(?<![\w.~+/-])/[^\s'\"\[\];,|:=<>()]+")
# the image's own modules in the app directory, which call Maestro's code and keep no file
OWN_MODULES = frozenset({"maestro_users.py", "maestro_serve.py", "maestro_off_loop.py"})
# the largest request body held in memory to read its paths; a larger body answers 413 unless it is multipart
MAX_SCANNED_BODY = 32 * 1024 * 1024
# a request that names more strings, or nests deeper, answers 413
MAX_SCANNED_STRINGS = 10_000
MAX_SCANNED_DEPTH = 64
# a request whose paths have more folders together answers 403: each costs a look at the file system
MAX_WALKED_FOLDERS = 100_000
UPLOAD_TYPE = b"multipart/form-data"
# the flags of os.open that write
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
READ_METHODS = frozenset({"GET", "HEAD"})
# the environment of a process, which holds MAESTRO_CONFIG
ENVIRONMENT_FILE = re.compile(r"/proc/[^/]+(/task/[^/]+)?/environ")
# file accesses the audit hook checks: the position of each path, and of the
# folder descriptor a bare name of it is relative to, or None
AUDITED = {
    "open": ((0, None),), "os.listdir": ((0, None),), "os.scandir": ((0, None),),
    "os.remove": ((0, 1),), "os.rmdir": ((0, 1),), "os.mkdir": ((0, 2),),
    "os.rename": ((0, 2), (1, 3)), "os.link": ((0, 2), (1, 3)), "os.symlink": ((1, 2),),
    "os.truncate": ((0, None),), "os.chmod": ((0, 2),), "os.chown": ((0, 3),), "os.utime": ((0, 3),),
    "shutil.copyfile": ((0, None), (1, None)), "shutil.copytree": ((0, None), (1, None)),
    "shutil.move": ((0, None), (1, None)), "shutil.rmtree": ((0, 1),),
    "shutil.copymode": ((0, None), (1, None)), "shutil.copystat": ((0, None), (1, None)),
}

# the audited events that read the path of their first argument and write the second
COPIES = frozenset({"os.link", "shutil.copyfile", "shutil.copytree", "shutil.copymode", "shutil.copystat"})

# Landlock (linux/landlock.h): landlock_create_ruleset and landlock_add_rule here, landlock_restrict_self and
# prctl(PR_SET_NO_NEW_PRIVS) in LANDLOCK_EXEC, which starts the program of a user (bin/landlock-exec.c)
LANDLOCK_CALLS = {"x86_64": (444, 445), "aarch64": (444, 445)}
LANDLOCK_EXEC = "/usr/local/bin/maestro-landlock-exec"
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH, LANDLOCK_RULE_NET_PORT = 1, 2
# the lowest ABI Maestro starts with: before ABI 3, Landlock does not restrict truncate, so a program of a user
# could empty a file of another user by its path
LANDLOCK_MIN_ABI = 3
# from ABI 4 on, Landlock restricts the TCP ports a program connects to; listening stays open, as the audio.cpp
# server of Fish Small listens on a free port of 127.0.0.1 for Maestro
LANDLOCK_NET_ABI = 4
LANDLOCK_CONNECT_TCP = 1 << 1
# the TCP ports every program of a user connects to on any host:
#  53  name lookups, which fall back from UDP to TCP for a long answer (yt-dlp, pip, uv, huggingface_hub)
#  80  plain HTTP links, which pip, uv and yt-dlp follow on a redirect
#  443 HTTPS: yt-dlp of the web clip import, the setup of the Kandinsky upscaler and of MAGI-2 with pip and uv
#      (pypi.org, download.pytorch.org, github.com), and huggingface_hub in their workers
# a local server, such as SAM, llama-server, ComfyUI or Maestro itself, is not among them; the port of a web clip
# relay goes to the programs of its user (relay_ports), and the port of a proxy of the environment to every program
LANDLOCK_PORTS = (53, 80, 443)
# the proxy variables pip, uv, git, yt-dlp, huggingface_hub and ffmpeg follow, and the port of a scheme without one
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
PROXY_PORTS = {"http": 80, "https": 443, "socks4": 1080, "socks4a": 1080, "socks5": 1080, "socks5h": 1080}
LANDLOCK_EXECUTE, LANDLOCK_WRITE_FILE, LANDLOCK_READ_FILE, LANDLOCK_READ_DIR = 1, 2, 4, 8
LANDLOCK_TRUNCATE, LANDLOCK_IOCTL_DEV = 1 << 14, 1 << 15
# the rights of ABI 1, up to making links; later ABIs add linking across folders (2), truncate (3) and ioctl (5)
LANDLOCK_BASE_RIGHTS = (1 << 13) - 1
LANDLOCK_ABI_RIGHTS = ((2, 1 << 13), (3, LANDLOCK_TRUNCATE), (5, LANDLOCK_IOCTL_DEV))
# the rights a rule on a file may name, and those of a folder a program only reads
LANDLOCK_FILE_RIGHTS = LANDLOCK_EXECUTE | LANDLOCK_WRITE_FILE | LANDLOCK_READ_FILE | LANDLOCK_TRUNCATE | LANDLOCK_IOCTL_DEV
LANDLOCK_READ_RIGHTS = LANDLOCK_EXECUTE | LANDLOCK_READ_FILE | LANDLOCK_READ_DIR
LANDLOCK_HINTS = {
    errno.ENOSYS: "the kernel has no Landlock, or the seccomp profile of the container refuses "
                  "landlock_create_ruleset, landlock_add_rule and landlock_restrict_self",
    errno.EOPNOTSUPP: "the kernel has Landlock switched off; its boot parameter lsm= must name landlock",
    errno.EPERM: "the seccomp profile of the container refuses the Landlock calls or prctl(PR_SET_NO_NEW_PRIVS)",
    errno.ENOENT: f"the image has no {LANDLOCK_EXEC}",
}
# the folders of the system a program of a user reads and runs
SYSTEM_READS = ("/usr", "/lib", "/lib32", "/lib64", "/libx32", "/bin", "/sbin", "/etc", "/opt", "/var", "/run",
                "/proc", "/sys")
# the modules that start a server every user shares, which outlives the request that starts it, with fixed
# arguments: llama-server, the Qwen4 worker and the SAM server
SHARED_SERVERS = ("services/llm_service.py", "services/llama_linux_runtime.py", "services/qwen4_wangp.py",
                  "services/inpaint_service.py")
# the script of Inductor's compile workers in torch, which torch starts with Popen as
# [sys.executable, <script>, --kind=…, …] (torch/_inductor/compile_worker/subproc_pool.py)
INDUCTOR_COMPILE_WORKER = "_inductor/compile_worker/__main__.py"
INDUCTOR_COMPILE_POOL = "torch/_inductor/compile_worker/subproc_pool.py"
# the modules of Triton and torch that start a compiler whose output Maestro's process loads for every user, also
# inside a user's job; such a start runs without a ruleset and with COMPILER_TEMPORARY as its temporary folder, so
# no program of a user writes or swaps what it compiles
COMPILER_MODULES = (
    # gcc, which builds the launcher of every Triton kernel (triton/runtime/build.py, _build)
    "triton/runtime/build.py",
    # ptxas, which writes the cubin of every Triton kernel for NVIDIA (make_cubin)
    "triton/backends/nvidia/compiler.py",
    # the C++ compiler of Inductor on the CPU
    "torch/_inductor/cpp_builder.py",
    # nvcc and the linker of Inductor's CUDA and AOT code, and the compiler of its Halide backend, which
    # _worker_task_halide starts as partial(subprocess.check_call, …), with no frame of its own between them
    "torch/_inductor/codecache.py",
    # Inductor's compile workers, which compile in processes of their own (compile_worker)
    INDUCTOR_COMPILE_POOL,
)
# the folder where these modules keep their temporary files, which the image creates for the user Maestro runs as,
# with mode 0700, outside every folder a program of a user reads or changes
COMPILER_TEMPORARY = "/maestro-tmp"
# the variables through which gcc, its assembler and linker, ptxas and Python's tempfile find their temporary folder;
# the start of a compiler or of a shared server gets each set to COMPILER_TEMPORARY, also where its caller passes no
# environment of its own
COMPILER_TEMPORARY_VARIABLES = ("TMPDIR", "TMP", "TEMP")
# exits 0 where it cannot list the folder of its argument
LANDLOCK_PROBE = "import os, sys\ntry:\n    os.listdir(sys.argv[1])\nexcept PermissionError:\n    sys.exit(0)\nsys.exit(3)\n"

current_user = contextvars.ContextVar("maestro_user", default=None)
current_home = contextvars.ContextVar("maestro_user_home", default=None)
current_state = contextvars.ContextVar("maestro_user_state", default=None)
# the paths the request of the context names, as written and as absolute paths
current_requested = contextvars.ContextVar("maestro_user_requested", default=frozenset())
# the request or the job of the current context, which a log line names: "request POST /api/v1/...", "job <id>"
current_work = contextvars.ContextVar("maestro_user_work", default=None)
# set while the audit hook resolves a path, so the path mapping stays off
_suspended = contextvars.ContextVar("maestro_users_suspended", default=False)
# set while shutil.rmtree removes a tree whose top the audit hook checked: it
# opens the folders below by bare names relative to the folder above
_removing = contextvars.ContextVar("maestro_users_removing", default=False)

_MISSING = object()
_DELETED = object()
_SAME = object()
_REAL_JOIN = posixpath.join
_REAL_OPEN = builtins.open
_REAL_OS_OPEN = os.open
_hooks = {"settings": None, "paths": None, "namespaces": set(), "installed": False, "landlock": None}
# the web clip relay on each port, which hands one user's clip to his ffprobe and ffmpeg; a relay that is gone or
# whose socket is closed counts no more, also where upstream never reaches its server_close
_relays = weakref.WeakValueDictionary()
_relays_lock = threading.Lock()


class SettingsError(ValueError):
    """A setting of the per-user homes that Maestro cannot apply."""


class AccessRefused(PermissionError):
    """A file access of a user outside his Maestro folder; a request answers it with 403."""

    def __init__(self, reason):
        super().__init__(errno.EACCES, f"Access refused: {reason}")


@dataclass(frozen=True)
class Settings:
    homes: str
    home_subdir: tuple
    user_header: str
    trusted_proxies: tuple
    network_users: tuple
    queue_dir: str
    # how many video decoders of OpenCV one user and all users together have running at the same time, how many
    # seconds one of them has to start or to answer a call, how many seconds a capture on the server's event loop
    # takes in all, and how many MiB of address space a decoder gets
    video_decoders: int = DEFAULT_VIDEO_DECODERS
    video_decoders_total: int = DEFAULT_VIDEO_DECODERS_TOTAL
    video_decoder_timeout: float = DEFAULT_VIDEO_DECODER_TIMEOUT
    video_decoder_memory: int = DEFAULT_VIDEO_DECODER_MEMORY
    video_decoder_loop_timeout: float = DEFAULT_VIDEO_DECODER_LOOP_TIMEOUT

    def home_path(self, user):
        return os.path.join(self.homes, user, *self.home_subdir)


@dataclass(frozen=True)
class UserPrincipal:
    """The requesting user as upstream's Agent Access sees him: no owner, no admin."""

    id: str
    name: str
    owner: bool = False
    scopes: tuple = ()


def valid_user_name(name):
    return isinstance(name, str) and name not in (".", "..") and USER_NAME.fullmatch(name) is not None


def parse_networks(variable, value):
    networks = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=True))
        except ValueError as error:
            raise SettingsError(f"{variable} holds {item!r}, which is no network such as 172.30.0.0/24: {error}") from None
    return tuple(networks)


def parse_network_users(variable, value):
    pairs = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        network, separator, user = item.partition("=")
        if not separator or not network.strip():
            raise SettingsError(f"{variable} holds {item!r}; each entry is <network>=<user>, such as 172.31.5.0/28=alice")
        user = user.strip()
        if not valid_user_name(user):
            raise SettingsError(f"{variable} names the user {user!r}, which is no valid user name")
        pairs.append((parse_networks(variable, network)[0], user))
    return tuple(pairs)


def settings_from_environment(environ=None):
    """The settings of the per-user homes, or None where MAESTRO_HOMES is unset or empty."""
    environ = os.environ if environ is None else environ
    homes = environ.get(HOMES_VARIABLE, "").strip()
    if not homes:
        return None
    if not os.path.isabs(homes):
        raise SettingsError(f"{HOMES_VARIABLE} is {homes!r}; it must be an absolute path, such as /home")
    if not os.path.isdir(homes):
        raise SettingsError(f"{HOMES_VARIABLE} names {homes}, which is no directory")
    subdir_value = environ.get(HOME_SUBDIR_VARIABLE, "").strip() or DEFAULT_HOME_SUBDIR
    subdir = tuple(subdir_value.split("/"))
    if subdir_value.startswith("/") or any(part in ("", ".", "..") for part in subdir):
        raise SettingsError(f"{HOME_SUBDIR_VARIABLE} is {subdir_value!r}; it must be a relative path without "
                            "empty, . or .. parts, such as ai/maestro/host1")
    header = environ.get(USER_HEADER_VARIABLE, "").strip() or DEFAULT_USER_HEADER
    if not re.fullmatch(r"[A-Za-z0-9-]+", header):
        raise SettingsError(f"{USER_HEADER_VARIABLE} is {header!r}, which is no HTTP header name")
    trusted = parse_networks(TRUSTED_PROXIES_VARIABLE, environ.get(TRUSTED_PROXIES_VARIABLE, ""))
    users = parse_network_users(NETWORK_USERS_VARIABLE, environ.get(NETWORK_USERS_VARIABLE, ""))
    if not trusted and not users:
        raise SettingsError(f"{HOMES_VARIABLE} is set, but neither {TRUSTED_PROXIES_VARIABLE} nor "
                            f"{NETWORK_USERS_VARIABLE} names a network, so every request would be refused")
    named = [(network, f"{TRUSTED_PROXIES_VARIABLE} {network}") for network in trusted]
    named += [(network, f"{NETWORK_USERS_VARIABLE} {network}={user}") for network, user in users]
    for index, (first, first_name) in enumerate(named):
        for second, second_name in named[index + 1:]:
            if first.version == second.version and first.overlaps(second):
                raise SettingsError(f"{first_name} overlaps {second_name}; a peer must belong to one of them only")
    queue = environ.get(QUEUE_DIR_VARIABLE, "").strip() or DEFAULT_QUEUE_DIR
    if not os.path.isabs(queue):
        raise SettingsError(f"{QUEUE_DIR_VARIABLE} is {queue!r}; it must be an absolute path, such as /queue")
    decoders = whole_setting(environ, VIDEO_DECODERS_VARIABLE, DEFAULT_VIDEO_DECODERS)
    decoders_total = whole_setting(environ, VIDEO_DECODERS_TOTAL_VARIABLE, DEFAULT_VIDEO_DECODERS_TOTAL)
    memory = whole_setting(environ, VIDEO_DECODER_MEMORY_VARIABLE, DEFAULT_VIDEO_DECODER_MEMORY)
    if not VIDEO_DECODER_MEMORY_MIN <= memory <= VIDEO_DECODER_MEMORY_MAX:
        raise SettingsError(f"{VIDEO_DECODER_MEMORY_VARIABLE} is {environ.get(VIDEO_DECODER_MEMORY_VARIABLE)!r}; a "
                            f"video decoder needs at least {VIDEO_DECODER_MEMORY_MIN} MiB of address space (measured: "
                            "1594 MiB after one frame of 1280x720 on 16 CPUs), and setrlimit takes at most "
                            f"{VIDEO_DECODER_MEMORY_MAX} MiB; give a whole number of MiB, such as "
                            f"{DEFAULT_VIDEO_DECODER_MEMORY}")
    timeout = seconds_setting(environ, VIDEO_DECODER_TIMEOUT_VARIABLE, DEFAULT_VIDEO_DECODER_TIMEOUT)
    loop_timeout = seconds_setting(environ, VIDEO_DECODER_LOOP_TIMEOUT_VARIABLE, DEFAULT_VIDEO_DECODER_LOOP_TIMEOUT)
    return Settings(
        homes=os.path.realpath(homes), home_subdir=subdir, user_header=header.lower(),
        trusted_proxies=trusted, network_users=users, queue_dir=queue,
        video_decoders=decoders, video_decoders_total=decoders_total, video_decoder_timeout=timeout,
        video_decoder_memory=memory, video_decoder_loop_timeout=loop_timeout,
    )


def seconds_setting(environ, variable, default):
    """The finite number of seconds above 0 in variable of environ, default where it is unset or empty."""
    value = environ.get(variable, "").strip()
    try:
        seconds = float(value) if value else default
    except ValueError:
        seconds = 0.0
    if not math.isfinite(seconds) or seconds <= 0:
        raise SettingsError(f"{variable} is {environ.get(variable)!r}; it must be a number of seconds above 0, such "
                            f"as {default:g}")
    return seconds


def whole_setting(environ, variable, default):
    """The whole number of at least 1 in variable of environ, default where it is unset or empty."""
    value = environ.get(variable, "").strip()
    try:
        number = int(value) if value else default
    except ValueError:
        number = 0
    if number < 1:
        raise SettingsError(f"{variable} is {environ.get(variable)!r}; it must be a whole number of at least 1, "
                            f"such as {default}")
    return number


def peer_address(scope):
    client = scope.get("client")
    if not client:
        return None
    try:
        address = ipaddress.ip_address(client[0])
    except ValueError:
        return None
    if address.version == 6 and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def request_user(settings, peer, headers):
    """(user, None) for the user of a request, or (None, reason) for a refusal."""
    if peer is None:
        return None, "the request has no peer address"
    for network, user in settings.network_users:
        if peer in network:
            return user, None
    if not any(peer in network for network in settings.trusted_proxies):
        return None, f"{peer} is neither a trusted proxy nor in a network of a user"
    values = [value for name, value in headers if name.lower() == settings.user_header.encode("ascii")]
    if len(values) != 1:
        return None, f"the trusted proxy sent {len(values)} user headers instead of one"
    user = values[0].decode("latin-1")
    if not valid_user_name(user):
        return None, f"the user name {user!r} is not valid"
    return user, None


def user_home(settings, user):
    """The output folder of a user, or None where it is missing, no directory or reached through a link."""
    path = settings.homes
    for part in (user, *settings.home_subdir):
        path = os.path.join(path, part)
        try:
            mode = os.lstat(path).st_mode
        except OSError:
            return None
        if not stat.S_ISDIR(mode):
            return None
    return path if os.path.realpath(path) == path else None


def user_state(home):
    """The STATE_FOLDER of a Maestro folder, created where missing; None where it is a link or no folder."""
    path = os.path.join(home, STATE_FOLDER)
    try:
        os.mkdir(path, 0o770)
    except FileExistsError:
        pass
    except OSError:
        return None
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return None
    return path if stat.S_ISDIR(mode) else None


def within(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def contained(home, path):
    """True where path, with every link resolved, lies in home; the real path, never the one of USER_PATHS."""
    token = _suspended.set(True)
    try:
        return within(os.path.realpath(path), home)
    finally:
        _suspended.reset(token)


def route_path(scope):
    path = scope.get("path", "")
    root = scope.get("root_path", "")
    if root and path.startswith(root):
        path = path[len(root):] or "/"
    return path


def served_route(route, scope):
    """The route that serves scope once route matched it fully, or None.

    FastAPI 0.137 and later keep a router of include_router as one entry; its _match names the route of the
    router that serves scope, with the context that carries the path the route serves, as FastAPI's own
    telemetry resolves it. A copy of scope keeps the keys _match sets out of the request."""
    while route is not None and hasattr(route, "original_router"):
        _, _, matched, context = route._match(dict(scope))
        route = matched if context is None else (context.starlette_route or context)
    return route


def route_key(route, scope):
    """The key of maestro_routes.ROUTES for a route of Starlette, or for FastAPI's context of an included route."""
    from starlette.routing import Mount

    if isinstance(route, Mount):
        return f"MOUNT {route.path or '/'}"
    method = "WEBSOCKET" if scope["type"] == "websocket" else scope.get("method", "GET").upper()
    return f"{'GET' if method == 'HEAD' else method} {route.path}"


def route_refusal(app, scope, routes):
    """Why the route that would serve scope is refused, or None; a request no route serves gets the app's 404."""
    from starlette.routing import Match

    path = route_path(scope)
    if any(part in (".", "..") for part in path.split("/")):
        return f"{path} holds a . or .. segment"
    router = getattr(app, "router", None)
    if router is None:
        return "the application has no routes Maestro could check"
    # the first full match serves the request, as in Starlette's router
    for route in router.routes:
        if route.matches(scope)[0] == Match.FULL:
            served = served_route(route, scope)
            if served is None:
                return f"{path} has no route Maestro could check"
            key = route_key(served, scope)
            kind = routes.get(key)
            if kind is None:
                return f"{key} is no route reviewed for per-user homes"
            if kind not in maestro_routes.OPEN:
                return f"{key} {kind} and is switched off for per-user homes"
            return None
    # FastAPI 0.137 and later serve a route of APIRouter.frontend where no other route matches; no review lists one
    low_priority = getattr(router, "_match_low_priority", None)
    if low_priority is not None and low_priority(dict(scope))[0] != Match.NONE:
        return f"{path} is served by a frontend route of FastAPI, which no review lists for per-user homes"
    return None


def health_request(scope, peer):
    """The HEALTHCHECK of the image: GET / from inside the container."""
    return (scope["type"] == "http" and peer is not None and peer.is_loopback
            and scope.get("method") in READ_METHODS and route_path(scope) == "/")


def enter(user, home, state):
    """Make user the user of the current context; returns what leave() needs."""
    from services.agent_access.context import principal_context

    return (current_user.set(user), current_home.set(home), current_state.set(state),
            principal_context.set(UserPrincipal(id=f"user:{user}", name=user)))


def leave(tokens):
    from services.agent_access.context import principal_context

    principal_context.reset(tokens[3])
    current_state.reset(tokens[2])
    current_home.reset(tokens[1])
    current_user.reset(tokens[0])


def folders(settings, user):
    """(home, state, None) of a user, or (None, None, reason)."""
    home = user_home(settings, user)
    if home is None:
        return None, None, (f"the Maestro folder of {user} does not exist or is reached through a link; "
                            "it is created by the operator, never by Maestro")
    state = user_state(home)
    if state is None:
        return None, None, f"{STATE_FOLDER} in the Maestro folder of {user} cannot be created, or is a link or no folder"
    return home, state, None


def run_as(user, function, *args, **kwargs):
    """Call function in a context of its own with user, his folder and his settings."""
    # the context that calls may belong to another user, whose audit would refuse this folder
    token = _suspended.set(True)
    try:
        home, state, reason = folders(_hooks["settings"], user)
    finally:
        _suspended.reset(token)
    if reason is not None:
        raise AccessRefused(reason)

    def call():
        enter(user, home, state)
        return function(*args, **kwargs)

    return contextvars.copy_context().run(call)


def user_of_principal(principal_id):
    if isinstance(principal_id, str) and principal_id.startswith("user:"):
        name = principal_id[len("user:"):]
        return name if valid_user_name(name) else None
    return None


def user_of_folder(path):
    """The user whose Maestro folder holds path, or None."""
    settings = _hooks["settings"]
    if settings is None or not isinstance(path, str):
        return None
    real = os.path.realpath(path)
    if not within(real, settings.homes):
        return None
    name = os.path.relpath(real, settings.homes).split(os.sep)[0]
    home = user_home(settings, name) if valid_user_name(name) else None
    return name if home is not None and within(real, home) else None


def bound(function, owner):
    """function, run as the user owner(*args, **kwargs) names, where it names one."""

    @functools.wraps(function)
    def run(*args, **kwargs):
        user = owner(*args, **kwargs)
        if user is None or user == current_user.get():
            return function(*args, **kwargs)
        return run_as(user, function, *args, **kwargs)

    return run


def at_work(function):
    """function(job_id, ...), with "job <job_id>" as the work of its context, which a log line names."""

    @functools.wraps(function)
    def run(*args, **kwargs):
        token = current_work.set(f"job {args[0] if args else kwargs.get('job_id')}")
        try:
            return function(*args, **kwargs)
        finally:
            current_work.reset(token)

    return run


class Unscannable(Exception):
    """A request whose paths cannot all be read; it answers 413 with the reason."""


async def refuse(scope, send, reason, status=403, prefix="Access refused: "):
    if scope["type"] == "websocket":
        # a close before the accept, which the server answers with 403
        await send({"type": "websocket.close", "code": 1008})
        return
    body = json.dumps({"detail": f"{prefix}{reason}."}).encode("utf-8")
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode("ascii")),
        (b"cache-control", b"no-store"),
    ]})
    await send({"type": "http.response.body", "body": body})


def _collect_paths(value, found, depth=0):
    """Add every key and string in value that may name a path, as written; Unscannable where there are too many."""
    if depth > MAX_SCANNED_DEPTH:
        raise Unscannable(f"The request nests deeper than {MAX_SCANNED_DEPTH} levels, the most Maestro checks")
    if isinstance(value, dict):
        for key, item in value.items():
            _collect_paths(key, found, depth + 1)
            _collect_paths(item, found, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_paths(item, found, depth + 1)
    elif isinstance(value, str):
        # native code ends a path at its first NUL
        text = value.split("\0", 1)[0]
        if _web(text):
            return
        if "/" in text or text == ".." or _protocol(text) is not None:
            found.add(text)
            if len(found) > MAX_SCANNED_STRINGS:
                raise Unscannable(f"The request names more than {MAX_SCANNED_STRINGS} paths, the most Maestro checks")


def _web(text):
    """True where text is a link with http:// or https://, in any case."""
    return text[:8].lower().startswith(WEB_PROTOCOLS)


def _protocol(text):
    """The protocol native code would open text with, other than http and https, or None."""
    match = PROTOCOL.match(text)
    if match is None or _web(text):
        return None
    name = match.group(1)
    if name == "data":
        # FFmpeg reads any other data: URL by its content, such as an HLS list whose entries open local files
        return None if DATA_URL.fullmatch(text) else name
    # FFmpeg opens hls+file: and crypto+file: with the protocol before the +
    local = name in LOCAL_PROTOCOLS or name.split("+", 1)[0] in LOCAL_PROTOCOLS
    return name if local or text[match.end():].startswith("//") else None


def _system_path(path):
    """True where the absolute path, or a link on the way to the file it names, lies in SYSTEM_FOLDERS."""
    pending, resolved, links = path.split("/"), "/", 0
    while pending:
        name = pending.pop(0)
        if name in ("", "."):
            continue
        if name == "..":
            resolved = posixpath.dirname(resolved)
            continue
        candidate = _REAL_JOIN(resolved, name)
        if any(within(candidate, folder) for folder in SYSTEM_FOLDERS):
            return True
        try:
            target = os.readlink(candidate)
        except OSError:
            resolved = candidate
            continue
        links += 1
        if links > 40:
            return True
        if target.startswith("/"):
            resolved = "/"
        pending = target.split("/") + pending
    return False


def with_absolute_paths(paths):
    """paths, and each as the absolute path the working directory makes of it."""
    return frozenset(paths) | {posixpath.normpath(path if path.startswith("/") else _REAL_JOIN(os.getcwd(), path))
                               for path in paths}


def _beside_folder(text, home, settings, in_app):
    """Where the path text lies outside the folder home, or None; in_app also resolves it in the app directory."""
    maps = _hooks["paths"]
    queue = os.path.realpath(settings.queue_dir)
    joined = text if text.startswith("/") else _REAL_JOIN(home, text)
    absolute = posixpath.normpath(joined)
    if _system_path(absolute):
        return "in /proc, /dev or /sys, whose files may name another file when the request runs"
    # the links resolved before each .., as the kernel resolves the path
    real = os.path.realpath(joined)
    library = maps is not None and maps.library(real)
    for candidate in (absolute, real):
        if within(candidate, settings.homes) and not within(candidate, home):
            return "in the folder of another user"
        if within(candidate, queue) and not library:
            return "in the queue directory every user shares"
        if ENVIRONMENT_FILE.fullmatch(candidate) or (maps is not None and candidate in maps.secrets):
            return "in a key or the environment of the deployment"
    if maps is None or text.startswith("/") or not in_app:
        return None
    # native code opens a relative path in the app directory, its working directory
    for root in maps.roots:
        absolute = posixpath.normpath(_REAL_JOIN(root, text))
        real = os.path.realpath(_REAL_JOIN(root, text))
        if _system_path(absolute):
            return "in /proc, /dev or /sys, whose files may name another file when the request runs"
        if any(maps.state(path) is not None or maps.machine(path) for path in (absolute, real)):
            return "in the files Maestro keeps for every user"
        if maps.beside_app(real) or maps.shared_uploads(absolute) or maps.shared_uploads(real):
            return "in the queue directory every user shares"
        if within(real, settings.homes) and not within(real, home):
            return "in the folder of another user"
    return None


def path_refusal(paths, home, settings, named=None):
    """Why a path the request names refuses the request, or None; native code opens files without an audit event.
    Only named paths, those of the query and the body, are also resolved in the app directory."""
    walked = 0
    for text in sorted(paths):
        protocol = _protocol(text)
        if protocol is not None:
            return (f"{text[:200]}, which your request names, opens the protocol {protocol}, which may read files "
                    "outside your Maestro folder; links with http:// and https:// pass")
        if ".." in text.split("/"):
            return f"{text[:200]}, which your request names, holds .. and may lead outside your Maestro folder"
        # the text itself, then each path inside it, which FFmpeg reads where the text reaches a filter graph
        embedded = ((match.group(), match) for match in EMBEDDED_PATH.finditer(text) if match.start())
        for path, match in itertools.chain(((text, None),), embedded):
            if len(os.fsencode(path)) >= PATH_MAX:
                continue
            # each folder of a path costs a look at the file system
            walked += path.count("/") + 1
            if walked > MAX_WALKED_FOLDERS:
                return (f"your request names paths with more than {MAX_WALKED_FOLDERS} folders together, the most "
                        "Maestro checks")
            where = _beside_folder(path, home, settings, match is None and (named is None or text in named))
            if where is None:
                continue
            if match is None:
                return f"{text}, which your request names, lies outside your Maestro folder, {where}"
            return (f"{text[:200]}, which your request names, holds the path {path}, which lies outside your "
                    f"Maestro folder, {where}")
    return None


def private_cache(send):
    """send, with every answer private, so a shared cache hands no user's answer to another."""

    async def sending(message):
        if message["type"] == "http.response.start":
            headers, cache = [], False
            for name, value in message.get("headers", []):
                if name.lower() == b"cache-control":
                    cache = True
                    value = b", ".join(b"private" if part.strip().lower() == b"public" else part.strip()
                                       for part in value.split(b","))
                headers.append((name, value))
            if not cache:
                headers.append((b"cache-control", b"private"))
            message = {**message, "headers": headers}
        await send(message)

    return sending


class Requested:
    """The paths a request names, as written, and its body, read before the app runs and replayed to it."""

    CHUNK = 64 * 1024

    def __init__(self, scope, receive):
        self.scope, self.receive = scope, receive
        self.paths, self.named = frozenset(), frozenset()
        self.body = tempfile.SpooledTemporaryFile(max_size=MAX_SCANNED_BODY)
        self.size, self.done, self.last, self.replayed = 0, scope["type"] != "http", None, False

    async def read(self):
        """Read the paths and the body; Unscannable where they cannot all be read."""
        from starlette.concurrency import run_in_threadpool
        from starlette.requests import Request

        found, named = set(), set()
        # a route such as /api/v1/file/{filename:path} takes a path from the end of the URL path
        segments = self.scope.get("path", "").split("/")
        for start in range(1, len(segments)):
            _collect_paths("/".join(segments[start:]), found)
        _collect_paths(parse_qsl(self.scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True),
                       named)
        if self.scope["type"] == "http":
            header = next((value for name, value in self.scope.get("headers", [])
                           if name.lower() == b"content-type"), b"")
            upload = header.split(b";")[0].strip().lower() == UPLOAD_TYPE
            chunks = self._chunks(upload)

            async def receive():
                try:
                    return {"type": "http.request", "body": await chunks.__anext__(), "more_body": True}
                except StopAsyncIteration:
                    return {"type": "http.request", "body": b"", "more_body": False}

            form, uploaded = None, False
            try:
                # the form of a urlencoded or multipart body, read by the parser of the routes
                form = await Request(self.scope, receive).form()
                fields = [[key, value if isinstance(value, str) else value.filename] for key, value in form.multi_items()]
                uploaded = any(not isinstance(value, str) for _key, value in form.multi_items())
                _collect_paths(fields, named)
            except Unscannable:
                raise
            except Exception as error:
                if upload:
                    raise Unscannable(f"The multipart body cannot be read: {error}") from error
            finally:
                if form is not None:
                    await form.close()
            async for _chunk in chunks:
                pass
            if self.size > MAX_SCANNED_BODY and not uploaded:
                # a body the form parser of the routes reads as no upload may be JSON for request.json()
                raise Unscannable(self.too_large())
            if self.size <= MAX_SCANNED_BODY:
                self.body.seek(0)
                body = self.body.read()
                try:
                    # whatever the Content-Type, as a route reads it with request.json()
                    await run_in_threadpool(lambda: _collect_paths(json.loads(body), named))
                except (ValueError, RecursionError):
                    pass
            self.body.seek(0)
        self.paths, self.named = frozenset(found | named), frozenset(named)

    @staticmethod
    def too_large():
        return (f"The request body is larger than {MAX_SCANNED_BODY // 1024 // 1024} MiB, the most whose paths "
                "Maestro checks; only a multipart upload may be larger")

    async def _chunks(self, upload):
        while not self.done:
            message = await self.receive()
            if message["type"] != "http.request":
                self.last, self.done = message, True
                return
            body = message.get("body", b"")
            self.size += len(body)
            if self.size > MAX_SCANNED_BODY and not upload:
                raise Unscannable(self.too_large())
            self.body.write(body)
            self.done = not message.get("more_body", False)
            if body:
                yield body

    async def replay(self):
        body = self.body.read(self.CHUNK)
        if body:
            return {"type": "http.request", "body": body, "more_body": True}
        if not self.replayed:
            self.replayed = True
            return self.last or {"type": "http.request", "body": b"", "more_body": False}
        return await self.receive()

    def close(self):
        self.body.close()


class UserScope:
    """ASGI middleware in front of a Starlette app: the user of each request, his folder, or 403."""

    def __init__(self, app, settings, log=print, routes=None):
        self.app = app
        self.settings = settings
        self.log = log
        self.routes = maestro_routes.ROUTES if routes is None else routes

    async def __call__(self, scope, receive, send):
        from starlette.concurrency import run_in_threadpool

        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        # the server's event loop, on which a video decoder neither waits for a slot nor for its end
        _server_loops.add(asyncio.get_running_loop())
        peer = peer_address(scope)
        if health_request(scope, peer):
            await self.app(scope, receive, send)
            return
        user, reason = request_user(self.settings, peer, scope.get("headers", []))
        if user is not None:
            reason = route_refusal(self.app, scope, self.routes)
        if user is not None and reason is None:
            home, state, reason = folders(self.settings, user)
        if reason is not None:
            await self.refuse(scope, send, peer, reason)
            return
        requested = Requested(scope, receive)
        try:
            try:
                await requested.read()
            except Unscannable as error:
                await self.refuse(scope, send, peer, str(error), status=413, prefix="")
                return
            # the paths of one request are resolved beside the event loop, which serves the other users
            reason = await run_in_threadpool(path_refusal, requested.paths, home, self.settings, requested.named)
            if reason is not None:
                await self.refuse(scope, send, peer, reason)
                return
            tokens = enter(user, home, state)
            token = current_requested.set(with_absolute_paths(requested.paths))
            work = current_work.set(f"request {scope.get('method', 'WEBSOCKET')} {route_path(scope)}")
            try:
                await self.app(scope, requested.replay if scope["type"] == "http" else receive, private_cache(send))
            finally:
                current_work.reset(work)
                current_requested.reset(token)
                leave(tokens)
        finally:
            requested.close()

    async def refuse(self, scope, send, peer, reason, **options):
        self.log(f"[maestro-users] refused {scope.get('method', 'WEBSOCKET')} {route_path(scope)} "
                 f"from {peer}: {reason}", flush=True)
        await refuse(scope, send, reason, **options)


# --- the paths of a user ---------------------------------------------------

class PathMap:
    """The paths of USER_PATHS below an app directory, and where they lie for a user."""

    def __init__(self, app_dir, queue_dir=None):
        roots = {os.path.abspath(app_dir), os.path.realpath(app_dir)}
        self.roots = sorted(roots)
        self.queue = os.path.realpath(queue_dir) if queue_dir else None
        self.rules = sorted(((_REAL_JOIN(root, relative), target) for root in roots for relative, target in USER_PATHS),
                            key=lambda rule: -len(rule[0]))
        self.uploads = [_REAL_JOIN(root, "uploads") for root in roots]
        self.shared = [prefix for prefix, target in self.rules if target is None]
        self.moved = [rule for rule in self.rules if rule[1] is not None]
        # the files of MAESTRO_<SETTING>_FILE with the keys of the deployment, which the launcher reads at the start
        self.secrets = frozenset(os.path.realpath(value) for name, value in os.environ.items()
                                 if name.startswith("MAESTRO_") and name.endswith("_FILE") and value)

    def module(self, filename):
        """The path of a code file below the app directory, or None."""
        for root in self.roots:
            if filename.startswith(root + "/"):
                return filename[len(root) + 1:]
        return None

    def state(self, path):
        """The modules that keep the file of Maestro's state path lies in, or None where it lies in none."""
        for root in self.roots:
            if not path.startswith(root + "/"):
                continue
            relative = path[len(root) + 1:]
            folder, _, name = relative.rpartition("/")
            for entry, owners in STATE_PATHS:
                entry_folder, _, entry_name = entry.rpartition("/")
                if within(relative, entry) or (folder == entry_folder and name.startswith(
                        (entry_name + ".", "." + entry_name))):
                    return owners
        return None

    def machine(self, path):
        """True where path lies in MACHINE_FILES, or QUEUE_MACHINE_FILES of the queue directory, beside one of them
        as a temporary or journal file, or is a folder above one, which Maestro creates before it."""
        bases = [(root, MACHINE_FILES) for root in self.roots] + ([(self.queue, QUEUE_MACHINE_FILES)] if self.queue else [])
        for root, entries in bases:
            if not path.startswith(root + "/"):
                continue
            relative = path[len(root) + 1:]
            if root == self.queue and any(within(path, app) for app in self.roots):
                continue
            if (entries is MACHINE_FILES and MACHINE_SETTINGS.fullmatch(relative)) or any(
                    entry.startswith(relative + "/") for entry in entries):
                return True
            folder, _, name = relative.rpartition("/")
            for entry in entries:
                entry_folder, _, entry_name = entry.rpartition("/")
                if within(relative, entry) or (folder == entry_folder and name.startswith(entry_name)):
                    return True
        return False

    def in_app(self, path):
        """True where path lies in the app directory."""
        return any(within(path, root) for root in self.roots)

    def beside_app(self, real):
        """True where the real path real lies in the queue directory, but outside the app directory."""
        return (self.queue is not None and real != self.queue and within(real, self.queue)
                and not any(within(real, root) for root in self.roots))

    def library(self, real):
        """True where the real path real lies in a library every user reads."""
        roots = [os.path.realpath(_REAL_JOIN(root, name)) for root in self.roots for name in SHARED_LIBRARIES]
        return any(within(real, root) for root in [*self.shared, *roots])

    @staticmethod
    def _target(path, rules, home, state):
        for prefix, target in rules:
            if path == prefix or path.startswith(prefix + "/"):
                return path if target is None else target.format(home=home, state=state) + path[len(prefix):]
        return path

    def map(self, path, home, state):
        # upstream joins in steps, Path.cwd() / "uploads" / "characters": the first step
        # moves uploads into the user's folder, the second reaches the shared folder there
        for shared in self.shared:
            stepped = self._target(shared, self.moved, home, state)
            if stepped != shared and (path == stepped or path.startswith(stepped + "/")):
                return shared + path[len(stepped):]
        return self._target(path, self.rules, home, state)

    def shared_uploads(self, path):
        """True where path lies in the uploads Maestro keeps for work without a user."""
        return any(within(path, root) for root in self.uploads) and not any(within(path, root) for root in self.shared)


def mapped(path):
    paths, home = _hooks["paths"], current_home.get()
    if paths is None or home is None or _suspended.get():
        return path
    return paths.map(path, home, current_state.get())


def _join(path, *paths):
    result = _REAL_JOIN(path, *paths)
    if type(result) is str and current_home.get() is not None:
        return mapped(result)
    return result


def _kept_by(owners, paths):
    """True where the first frame of Maestro's code on the stack lies in one of the modules owners."""
    frame = sys._getframe(1)
    while frame is not None:
        module = paths.module(frame.f_code.co_filename)
        if module is not None and module not in OWN_MODULES:
            return any(module == owner or (owner.endswith("/") and module.startswith(owner)) for owner in owners)
        frame = frame.f_back
    return False


def _refusal(path, home, write=True, cwd=None, program=False):
    """Why a user may not touch path, or None; write is False for a read or a listing, program True for an argument
    of a program, which may be a filter or a codec instead of a file."""
    if path is None or isinstance(path, int):
        return None
    try:
        text = os.fsdecode(os.fspath(path))
    except TypeError:
        return None
    if not text:
        return None
    joined = text if os.path.isabs(text) else _REAL_JOIN(cwd or os.getcwd(), text)
    absolute = os.path.normpath(joined)
    # the links resolved before each .., as the kernel resolves the path: home/link/../x lies beside the target of
    # link, where normpath would put it in home
    real = os.path.realpath(joined)
    homes = _hooks["settings"].homes
    for candidate in (absolute, real):
        if within(candidate, homes) and not within(candidate, home):
            return f"{text} lies in the folder of another user"
    if within(absolute, home) and not within(real, home):
        return f"{text} is a link out of your Maestro folder"
    paths = _hooks["paths"]
    if ENVIRONMENT_FILE.fullmatch(real) or (paths is not None and (real in paths.secrets or absolute in paths.secrets)):
        return f"{text} holds a key or the environment of the deployment"
    if paths is None:
        return None
    if paths.shared_uploads(absolute) or paths.shared_uploads(real):
        return f"{text} lies in the uploads Maestro keeps for work without a user"
    owners = paths.state(absolute)
    if owners is None:
        owners = paths.state(real)
    if owners is None and paths.beside_app(real) and not paths.machine(real):
        owners = ()
    if owners is not None and not _kept_by(owners, paths):
        return f"{text} lies in the files Maestro keeps for every user in its queue directory"
    # the user's own folder is his also where MAESTRO_HOMES lies in the app directory
    if (write and not program and owners is None and (paths.in_app(absolute) or paths.in_app(real)) and not paths.library(real)
            and not paths.machine(absolute) and not paths.machine(real) and not within(real, home)):
        return f"{text} lies in the app directory every user shares, outside your Maestro folder"
    requested = current_requested.get()
    if (text in requested or absolute in requested) and not within(real, home) and (write or not paths.library(real)):
        return f"{text}, which your request names, lies outside your Maestro folder"
    return None


def _writes(event, args):
    """True where the audited event changes a file; False for a read or a listing."""
    if event == "open":
        mode, flags = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else 0)
        if isinstance(mode, str):
            return any(letter in mode for letter in "wax+")
        return isinstance(flags, int) and bool(flags & WRITE_FLAGS)
    return event not in ("os.listdir", "os.scandir")


def _folder_of(descriptor):
    """The path of the folder an open descriptor names, or None."""
    if not isinstance(descriptor, int) or isinstance(descriptor, bool):
        return None
    try:
        return os.readlink(f"/proc/self/fd/{descriptor}")
    except OSError:
        return None


def _existing_folder(path, cwd):
    """True where path, relative to the folder cwd or the working directory, names a folder that exists."""
    try:
        text = os.fsdecode(os.fspath(path))
    except TypeError:
        return False
    return bool(text) and os.path.isdir(text if os.path.isabs(text) else _REAL_JOIN(cwd or os.getcwd(), text))


def _program_paths(args):
    """The paths a program of subprocess.Popen names, relative to its folder, each with True where it may write
    it: the program, the argument after -i and every argument of ffprobe are read, any other may be an output."""
    arguments = args[1] if isinstance(args[1], (list, tuple)) else ()
    if len(arguments) > 3 and arguments[0] == LANDLOCK_EXEC:
        # LANDLOCK_EXEC, the ruleset and the file it runs, then the argv of the program, which is what counts
        arguments = arguments[3:]
    program = os.path.basename(os.fsdecode(arguments[0])) if arguments and isinstance(arguments[0], (str, bytes)) else ""
    found, previous = [], None
    for position, argument in enumerate(arguments):
        if not isinstance(argument, (str, bytes)):
            continue
        text = os.fsdecode(argument)
        if not text.startswith("-"):
            found.append((argument, not (position == 0 or previous == "-i" or program.startswith("ffprobe"))))
        previous = text
    if args[2] is not None:
        found.append((args[2], False))
    return found


def _audit(event, args):
    positions = AUDITED.get(event)
    if positions is None and event != "subprocess.Popen":
        return
    home = current_home.get()
    if home is None or _suspended.get():
        return
    token = _suspended.set(True)
    try:
        if positions is None:
            # subprocess.Popen: executable, args, cwd, env
            cwd = os.fsdecode(args[2]) if args[2] is not None else None
            checks = [(path, write, cwd, True) for path, write in _program_paths(args)]
        else:
            changes = _writes(event, args)
            checks = []
            for index, folder in positions:
                if index >= len(args):
                    continue
                path = args[index]
                write = changes and not (index == 0 and event in COPIES)
                # shutil.rmtree opens the folders below the top it was checked with by their bare names
                if (event == "open" and _removing.get() and not write and isinstance(path, (str, bytes))
                        and not os.path.isabs(os.fsdecode(path))):
                    continue
                cwd = _folder_of(args[folder]) if folder is not None and folder < len(args) else None
                # mkdir of a folder that exists creates nothing, as Path.mkdir(exist_ok=True) of the character
                # library on every read
                if event == "os.mkdir" and _existing_folder(path, cwd):
                    write = False
                checks.append((path, write, cwd, False))
        for path, write, cwd, program in checks:
            reason = _refusal(path, home, write, cwd, program)
            if reason is not None:
                raise AccessRefused(reason)
    finally:
        _suspended.reset(token)


def _opened(path, descriptor):
    """Why the file just opened at path is refused, or None: it must be the file of the checked real path, by
    device and inode, so a link swapped after the audit hook's check is refused."""
    home = current_home.get()
    if home is None or _suspended.get() or path is None or isinstance(path, int):
        return None
    token = _suspended.set(True)
    try:
        reason = _refusal(path, home, write=False)
        if reason is not None:
            return reason
        text = os.fsdecode(os.fspath(path))
        real = os.path.realpath(text)
        if real.startswith(("/proc/", "/dev/", "/sys/")):
            return None
        try:
            found, opened = os.stat(real), os.fstat(descriptor)
        except OSError:
            return f"{text} changed while it was opened"
        if (found.st_dev, found.st_ino) != (opened.st_dev, opened.st_ino):
            return f"{text} changed while it was opened"
        return None
    except TypeError:
        return None
    finally:
        _suspended.reset(token)


def _write_open(path, flags, mode):
    """os.open of path for a write by a user: the checked real path, each folder and the file opened without
    following a link, and emptied only once open, so a link swapped in after the audit hook's check creates
    or empties nothing elsewhere."""
    token = _suspended.set(True)
    try:
        text = os.fsdecode(os.fspath(path))
        real = os.path.realpath(text)
        home = current_home.get()
        reason = _refusal(text, home, write=True) or _refusal(real, home, write=True)
        if reason is not None:
            raise AccessRefused(reason)
        folder, name = posixpath.split(real)
        descriptor = _REAL_OS_OPEN("/", os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            for part in folder.split("/"):
                if part:
                    inner = _REAL_OS_OPEN(part, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                                          dir_fd=descriptor)
                    os.close(descriptor)
                    descriptor = inner
            opened = _REAL_OS_OPEN(name, (flags & ~os.O_TRUNC) | os.O_NOFOLLOW, mode, dir_fd=descriptor)
        except OSError as error:
            if error.errno in (errno.ELOOP, errno.ENOTDIR):
                raise AccessRefused(f"{text} changed while it was opened") from error
            raise
        finally:
            os.close(descriptor)
        if flags & os.O_TRUNC:
            try:
                os.ftruncate(opened, 0)
            except OSError:
                os.close(opened)
                raise
        return opened
    finally:
        _suspended.reset(token)


def _checked(path, flags, dir_fd=None):
    """True where an open of a user is checked: a named path, no folder descriptor, no unnamed temporary
    file, and no file of the kernel."""
    if current_home.get() is None or _suspended.get() or dir_fd is not None or isinstance(path, int):
        return False
    unnamed = getattr(os, "O_TMPFILE", 0)
    if unnamed and flags & unnamed == unnamed:
        return False
    token = _suspended.set(True)
    try:
        real = os.path.realpath(os.fsdecode(os.fspath(path)))
    except TypeError:
        return False
    finally:
        _suspended.reset(token)
    return not real.startswith(("/proc/", "/dev/", "/sys/"))


def _open(file, *args, **kwargs):
    """builtins.open: a write opens the checked real path without following a link; a read is refused
    where the opened file is not the file the audit hook checked."""
    # an opener opens a file of its own, whatever file names
    if kwargs.get("opener") or (len(args) > 6 and args[6]) or not _checked(file, 0):
        return _REAL_OPEN(file, *args, **kwargs)
    mode = args[0] if args else kwargs.get("mode", "r")
    if isinstance(mode, str) and any(letter in mode for letter in "wax+") and len(args) <= 6:
        return _REAL_OPEN(file, *args, **{**kwargs, "opener": lambda path, flags: _write_open(path, flags, 0o666)})
    stream = _REAL_OPEN(file, *args, **kwargs)
    try:
        descriptor = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return stream
    reason = _opened(file, descriptor)
    if reason is not None:
        stream.close()
        raise AccessRefused(reason)
    return stream


def _os_open(path, flags, mode=0o777, *, dir_fd=None):
    """os.open: a write opens the checked real path without following a link; a read is refused where the
    opened file is not the file the audit hook checked."""
    # a file relative to dir_fd, and an unnamed temporary file in a folder, are not the file of the path
    if not _checked(path, flags, dir_fd):
        return _REAL_OS_OPEN(path, flags, mode, dir_fd=dir_fd)
    if flags & WRITE_FLAGS:
        return _write_open(path, flags, mode)
    descriptor = _REAL_OS_OPEN(path, flags, mode)
    reason = _opened(path, descriptor)
    if reason is not None:
        os.close(descriptor)
        raise AccessRefused(reason)
    return descriptor


def _from_namespace(target):
    function = target
    while isinstance(function, functools.partial):
        function = function.func
    function = getattr(function, "__func__", function)
    while hasattr(function, "__wrapped__"):
        function = function.__wrapped__
    namespace = getattr(function, "__globals__", None)
    return namespace is not None and id(namespace) in _hooks["namespaces"]


_real_thread_start = threading.Thread.start
_real_submit = ThreadPoolExecutor.submit
_real_popen_init = subprocess.Popen.__init__


def _thread_start(self):
    """A thread a user's request or job starts in Maestro's code runs as that user."""
    if current_user.get() is not None and _from_namespace(getattr(self, "_target", None)):
        context = contextvars.copy_context()
        run = self.run
        self.run = lambda: context.run(run)
    return _real_thread_start(self)


def _submit(self, function, /, *args, **kwargs):
    """A task a user's request or job hands to a pool runs as that user, for this task only."""
    if current_user.get() is not None:
        return _real_submit(self, contextvars.copy_context().run, function, *args, **kwargs)
    return _real_submit(self, function, *args, **kwargs)


# --- the programs of a user ------------------------------------------------

class _PathBeneath(ctypes.Structure):
    """struct landlock_path_beneath_attr"""
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _NetPort(ctypes.Structure):
    """struct landlock_net_port_attr"""
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


class _RulesetAttributes(ctypes.Structure):
    """struct landlock_ruleset_attr up to handled_access_net (ABI 4)"""
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class LandlockAbiTooLow(OSError):
    """The kernel's Landlock ABI is below LANDLOCK_MIN_ABI."""

    def __init__(self, abi):
        super().__init__(errno.EOPNOTSUPP, f"Landlock ABI {abi} is below {LANDLOCK_MIN_ABI} (Linux 6.2), the first "
                                           "that restricts truncate")
        self.abi = abi


class Landlock:
    """The Landlock calls of the kernel; a call the kernel refuses raises OSError with its errno."""

    def __init__(self):
        machine = os.uname().machine
        if machine not in LANDLOCK_CALLS:
            raise OSError(errno.ENOSYS, f"Maestro knows no Landlock calls on {machine}")
        self.create, self.add = LANDLOCK_CALLS[machine]
        self._syscall = ctypes.CDLL(None, use_errno=True).syscall
        self._syscall.restype = ctypes.c_long
        self.abi = self._call("landlock_create_ruleset", self.create, None, ctypes.c_size_t(0),
                              ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION))
        if self.abi < LANDLOCK_MIN_ABI:
            raise LandlockAbiTooLow(self.abi)
        self.handled = LANDLOCK_BASE_RIGHTS
        for abi, right in LANDLOCK_ABI_RIGHTS:
            if self.abi >= abi:
                self.handled |= right
        self.handled_net = LANDLOCK_CONNECT_TCP if self.abi >= LANDLOCK_NET_ABI else 0

    def _call(self, name, number, *arguments):
        result = self._syscall(ctypes.c_long(number), *arguments)
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, f"{name}: {os.strerror(code)}")
        return result

    def ruleset(self, reads, writes, ports=()):
        """A ruleset that lets a program read and run reads, change writes and, from LANDLOCK_NET_ABI on, connect to
        the TCP ports ports only, as a descriptor to close."""
        attributes = _RulesetAttributes(self.handled, self.handled_net)
        # the kernel of ABI 3 knows handled_access_fs only
        size = ctypes.sizeof(attributes) if self.handled_net else ctypes.sizeof(ctypes.c_uint64)
        ruleset = self._call("landlock_create_ruleset", self.create, ctypes.byref(attributes), ctypes.c_size_t(size),
                             ctypes.c_uint32(0))
        try:
            for paths, rights in ((reads, LANDLOCK_READ_RIGHTS), (writes, self.handled)):
                for path in paths:
                    self._allow(ruleset, path, rights & self.handled)
            if self.handled_net:
                for port in sorted(set(ports)):
                    rule = _NetPort(LANDLOCK_CONNECT_TCP, port)
                    self._call("landlock_add_rule", self.add, ctypes.c_int(ruleset),
                               ctypes.c_int(LANDLOCK_RULE_NET_PORT), ctypes.byref(rule), ctypes.c_uint32(0))
        except BaseException:
            os.close(ruleset)
            raise
        return ruleset

    def _allow(self, ruleset, path, rights):
        try:
            descriptor = _REAL_OS_OPEN(path, os.O_PATH | os.O_CLOEXEC)
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            return
        try:
            if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
                rights &= LANDLOCK_FILE_RIGHTS
            rule = _PathBeneath(rights, descriptor)
            self._call("landlock_add_rule", self.add, ctypes.c_int(ruleset), ctypes.c_int(LANDLOCK_RULE_PATH_BENEATH),
                       ctypes.byref(rule), ctypes.c_uint32(0))
        finally:
            os.close(descriptor)


def landlock():
    """The Landlock calls, made once."""
    if _hooks["landlock"] is None:
        _hooks["landlock"] = Landlock()
    return _hooks["landlock"]


def _app_reads(root, maps):
    """The entries of the app directory root a program reads: all but the files kept for a user or for every user,
    and the folders of USER_PATHS, of which only the shared ones are read."""
    moved = [_REAL_JOIN(root, relative) for relative, target in USER_PATHS if target is not None]
    shared = [_REAL_JOIN(root, relative) for relative, target in USER_PATHS if target is None]
    hidden = moved + [_REAL_JOIN(root, entry) for entry, _ in STATE_PATHS]
    found = []

    def walk(folder):
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            return
        for name in names:
            path = _REAL_JOIN(folder, name)
            if path in moved or maps.state(path) is not None:
                found.extend(entry for entry in shared if within(entry, path))
            elif any(within(entry, path) and entry != path for entry in hidden):
                walk(path)
            else:
                found.append(path)

    walk(root)
    return found


def confined_paths(home):
    """What a program of the user with the Maestro folder home reads and runs, and what it changes: (reads, writes).
    It changes his folder, the temporary folder, the devices, the model libraries and the files Maestro writes for
    every user while it runs his work; it reads the system and the app directory, the character library included."""
    maps = _hooks["paths"]
    reads, writes = list(SYSTEM_READS), [tempfile.gettempdir(), "/dev"]
    if home is not None:
        writes.append(home)
    if maps is not None:
        for root in sorted({os.path.realpath(root) for root in maps.roots}):
            reads.extend(_app_reads(root, maps))
            writes.extend(_REAL_JOIN(root, entry) for entry in (*MACHINE_FILES, *SHARED_LIBRARIES))
        if maps.queue is not None:
            writes.extend(_REAL_JOIN(maps.queue, entry) for entry in QUEUE_MACHINE_FILES)
    return reads, writes


def proxy_ports(env=None):
    """The ports of the proxies the environment env, or Maestro's, names, which a program of a user then connects to."""
    environment = os.environ if env is None else env
    ports = set()
    for name in PROXY_VARIABLES:
        value = environment.get(name)
        if not value:
            continue
        try:
            address = urlsplit(value if "://" in value else f"http://{value}")
            port = address.port or PROXY_PORTS.get(address.scheme.lower())
        except ValueError:
            continue
        if port:
            ports.add(port)
    return ports


def relay_ports(home):
    """The ports of the open web clip relays of the user with the folder home: a relay whose socket is closed, or
    that is gone, leaves a port another program may listen on next."""
    with _relays_lock:
        relays = list(_relays.items())
    return {port for port, relay in relays if relay._maestro_owner == home and relay.socket.fileno() >= 0}


def confined_ports(home, env=None):
    """The TCP ports a program of the user with the folder home connects to: LANDLOCK_PORTS, the proxies of its
    environment env and his open web clip relays."""
    return {*LANDLOCK_PORTS, *proxy_ports(env), *relay_ports(home)}


_POPEN_PARAMETERS = inspect.signature(_real_popen_init)


def _program_file(program, cwd, env):
    """The file Popen would run for program, found as Popen finds it; FileNotFoundError, as from Popen, where
    there is none."""
    name = os.fsdecode(program)
    if "/" in name:
        path = name if os.path.isabs(name) else _REAL_JOIN(os.fsdecode(cwd) if cwd else os.getcwd(), name)
        found = name if os.path.isfile(path) else None
    else:
        found = shutil.which(name, path=os.pathsep.join(os.get_exec_path(env)))
    if found is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), name)
    return found


def confined_call(arguments, ruleset):
    """The arguments of Popen, bound by name, changed so that LANDLOCK_EXEC runs the program under ruleset: the
    program gets the same argv, and the child runs no Python code after the fork."""
    argv = arguments["args"]
    argv = [argv] if isinstance(argv, (str, bytes, os.PathLike)) else list(argv)
    executable = arguments.get("executable")
    if arguments.get("shell"):
        # as Popen builds the command of a shell
        argv = ["/bin/sh", "-c", *argv]
        if executable:
            argv[0] = executable
    run = _program_file(executable or argv[0], arguments.get("cwd"), arguments.get("env"))
    return {**arguments, "args": [LANDLOCK_EXEC, str(ruleset), run, *argv], "executable": None, "shell": False,
            "pass_fds": (*arguments.get("pass_fds", ()), ruleset)}


@functools.lru_cache(maxsize=1)
def _compile_worker_entry():
    """The real path of the script of Inductor's compile workers in torch, found without importing torch."""
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    return os.path.realpath(_REAL_JOIN(os.path.dirname(spec.origin), INDUCTOR_COMPILE_WORKER))


def compile_worker(arguments):
    """True where the Popen arguments arguments start Inductor's compile workers of torch: torch's own code, which
    writes the caches of Triton and Inductor that Maestro's process loads, so it runs without a ruleset, as
    Maestro's process does, also where a user's job compiles first."""
    argv = arguments.get("args")
    if arguments.get("shell") or isinstance(argv, (str, bytes, os.PathLike)):
        return False
    argv, entry = list(argv), _compile_worker_entry()
    program = arguments.get("executable") or (argv[0] if argv else None)
    return (entry is not None and len(argv) > 1 and isinstance(program, (str, bytes, os.PathLike))
            and isinstance(argv[1], (str, bytes, os.PathLike))
            and os.path.realpath(os.fsdecode(program)) == os.path.realpath(sys.executable)
            and os.path.realpath(os.fsdecode(argv[1])) == entry)


@functools.lru_cache(maxsize=1)
def _compiler_files():
    """The real path of each of COMPILER_MODULES that is installed, and its name there; found without importing."""
    files = {}
    for name in COMPILER_MODULES:
        try:
            spec = importlib.util.find_spec(name.split("/")[0])
        except (ImportError, ValueError):
            continue
        if spec is None or not spec.origin:
            continue
        path = os.path.realpath(_REAL_JOIN(os.path.dirname(os.path.dirname(spec.origin)), name))
        if os.path.isfile(path):
            files[path] = name
    return files


_PASSED_FILES = frozenset(os.path.realpath(module.__file__) for module in (subprocess, sys.modules[__name__]))


def compiler_caller():
    """The name in COMPILER_MODULES of the code that starts a program through subprocess, or None: the first frame
    on the stack that is neither subprocess nor this module, the caller of subprocess.run or Popen."""
    frame = sys._getframe(1)
    while frame is not None and os.path.realpath(frame.f_code.co_filename) in _PASSED_FILES:
        frame = frame.f_back
    return None if frame is None else _compiler_files().get(os.path.realpath(frame.f_code.co_filename))


def compiler_temporary():
    """The folder where the compilers and the shared servers keep their temporary files."""
    return COMPILER_TEMPORARY


def compiler_environment(env):
    """The environment env of the start of a compiler or a shared server, or Maestro's own where env is None, with
    each of COMPILER_TEMPORARY_VARIABLES set to compiler_temporary(), so gcc writes its assembly, object and resource
    files there and not into the temporary folder, which every program of a user changes."""
    environment, folder = dict(os.environ if env is None else env), compiler_temporary()
    for name in COMPILER_TEMPORARY_VARIABLES:
        # an environment with bytes keys keeps one entry per variable
        environment.pop(os.fsencode(name), None)
        environment[name] = folder
    return environment


class PrivateTempfile:
    """tempfile for the modules of COMPILER_MODULES: its files and folders lie in folder unless a call names one.
    gettempdirb, tempdir and SpooledTemporaryFile pass through to tempfile unchanged: none of COMPILER_MODULES uses
    them."""

    def __init__(self, folder):
        self.folder = folder

    def __getattr__(self, name):
        return getattr(tempfile, name)

    def gettempdir(self):
        return self.folder

    def TemporaryDirectory(self, suffix=None, prefix=None, dir=None, **kwargs):  # noqa: N802, as tempfile names it
        return tempfile.TemporaryDirectory(suffix, prefix, dir or self.folder, **kwargs)

    def mkdtemp(self, suffix=None, prefix=None, dir=None):
        return tempfile.mkdtemp(suffix, prefix, dir or self.folder)

    def mkstemp(self, suffix=None, prefix=None, dir=None, text=False):
        return tempfile.mkstemp(suffix, prefix, dir or self.folder, text)

    def NamedTemporaryFile(self, *args, **kwargs):  # noqa: N802, as tempfile names it
        if len(args) < 7 and kwargs.get("dir") is None:
            kwargs["dir"] = self.folder
        return tempfile.NamedTemporaryFile(*args, **kwargs)

    def TemporaryFile(self, *args, **kwargs):  # noqa: N802, as tempfile names it
        if len(args) < 7 and kwargs.get("dir") is None:
            kwargs["dir"] = self.folder
        return tempfile.TemporaryFile(*args, **kwargs)


def bind_compilers():
    """The modules of COMPILER_MODULES keep their temporary files in compiler_temporary(), mode 0700, where no
    program of a user writes, so none swaps a launcher or a cubin before Maestro's process loads it."""
    folder = compiler_temporary()
    os.makedirs(folder, mode=0o700, exist_ok=True)
    os.chmod(folder, 0o700)
    private = PrivateTempfile(folder)
    bound = []
    for name in COMPILER_MODULES:
        module_name = name.removesuffix(".py").replace("/", ".")
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            # not installed on this machine, so nothing compiles with it
            continue
        if getattr(module, "tempfile", None) is tempfile:
            module.tempfile = private
            bound.append(name)
    return bound


def _popen_init(self, *args, **kwargs):
    """A program a user's request or job starts runs confined by Landlock to confined_paths of his folder, through
    LANDLOCK_EXEC, which applies the ruleset and runs the program."""
    home, paths = current_home.get(), _hooks["paths"]
    # a compiler of Triton or torch, recognized by the code that starts it, writes what Maestro's process loads, and
    # a shared server, such as the Qwen4 worker, builds the launchers of its Triton kernels in a process of its own;
    # with a user and without one, both run without a ruleset and keep their temporary files in compiler_temporary()
    caller, shared = compiler_caller(), paths is not None and _kept_by(SHARED_SERVERS, paths)
    if caller is not None or shared:
        call = _POPEN_PARAMETERS.bind(self, *args, **kwargs)
        if shared or caller != INDUCTOR_COMPILE_POOL or compile_worker(call.arguments):
            call.arguments["env"] = compiler_environment(call.arguments.get("env"))
            return _real_popen_init(*call.args, **call.kwargs)
    if home is None or _suspended.get():
        return _real_popen_init(self, *args, **kwargs)
    call = _POPEN_PARAMETERS.bind(self, *args, **kwargs)
    calls = landlock()
    token = _suspended.set(True)
    try:
        ruleset = calls.ruleset(*confined_paths(home), confined_ports(home, call.arguments.get("env")))
        try:
            call.arguments.update(confined_call(call.arguments, ruleset))
        except BaseException:
            os.close(ruleset)
            raise
    finally:
        _suspended.reset(token)
    try:
        return _real_popen_init(*call.args, **call.kwargs)
    finally:
        os.close(ruleset)


class LandlockUnavailable(RuntimeError):
    """Landlock cannot confine the programs of a user; start_landlock has logged why."""


def start_landlock(settings):
    """Check at the start that Landlock confines a program of a user, and log the ABI; otherwise log why not and
    raise LandlockUnavailable, so Maestro does not start."""
    try:
        temporary = os.path.realpath(tempfile.gettempdir())
        for name, folder in ((HOMES_VARIABLE, settings.homes), (QUEUE_DIR_VARIABLE, os.path.realpath(settings.queue_dir))):
            if within(folder, temporary) or within(temporary, folder):
                raise OSError(errno.EINVAL, f"{name} {folder} and the temporary folder {temporary} overlap, and "
                                            "every program of a user changes the temporary folder")
        # the temporary folder of the compilers, which no program of a user may read or change: it lies in none of
        # the paths of confined_paths, the temporary folder among them, nor in the homes or the queue directory, and
        # holds none of them
        compilers = os.path.realpath(compiler_temporary())
        reads, writes = confined_paths(None)
        for name, folder in (*(("the folder", os.path.realpath(path)) for path in (*reads, *writes)),
                             (HOMES_VARIABLE, settings.homes),
                             (QUEUE_DIR_VARIABLE, os.path.realpath(settings.queue_dir))):
            if within(compilers, folder):
                raise OSError(errno.EINVAL, f"the temporary folder of the compilers {compilers} lies in {name} "
                                            f"{folder}, which a program of a user reads or changes")
            if within(folder, compilers):
                raise OSError(errno.EINVAL, f"the temporary folder of the compilers {compilers} holds {name} "
                                            f"{folder}, which a program of a user reads or changes")
        calls = landlock()
        token = _suspended.set(True)
        try:
            ruleset = calls.ruleset(*confined_paths(None), confined_ports(None))
        finally:
            _suspended.reset(token)
        try:
            # the queue directory, which a program of a user does not read, through LANDLOCK_EXEC as every program
            # of a user
            probe = subprocess.run([LANDLOCK_EXEC, str(ruleset), sys.executable, sys.executable, "-c", LANDLOCK_PROBE,
                                    os.path.realpath(settings.queue_dir)],
                                   pass_fds=(ruleset,), capture_output=True, text=True)
        finally:
            os.close(ruleset)
        # LANDLOCK_EXEC exits 100 + errno where prctl or landlock_restrict_self fails, 125 to 127 where it cannot
        # start the program
        if probe.returncode > 100 and probe.returncode not in (125, 126, 127):
            code = probe.returncode - 100
            raise OSError(code, f"landlock_restrict_self or prctl(PR_SET_NO_NEW_PRIVS): {os.strerror(code)}")
        if probe.returncode in (125, 126, 127):
            raise OSError(errno.ENOEXEC, f"{LANDLOCK_EXEC} did not start the check: {probe.stderr.strip()[-300:]}")
        if probe.returncode != 0:
            raise OSError(errno.EPERM, f"a program under Landlock still lists {settings.queue_dir} (exit "
                                       f"{probe.returncode}{': ' + probe.stderr.strip()[-300:] if probe.stderr.strip() else ''})")
    except OSError as error:
        name = errno.errorcode.get(error.errno, str(error.errno))
        # an ABI below LANDLOCK_MIN_ABI is its own cause: Landlock is on, the kernel is too old
        hint = None if isinstance(error, LandlockAbiTooLow) else LANDLOCK_HINTS.get(error.errno)
        reason = f"{error.strerror} ({name}){'; ' + hint if hint else ''}"
        print(f"[maestro-users] Landlock cannot be applied: {reason}; Maestro stops, because a program of a user "
              "would reach the folders of every user", flush=True)
        raise LandlockUnavailable(f"Landlock cannot be applied: {reason}") from error
    if calls.handled_net:
        print(f"[maestro-users] Landlock applied with ABI {calls.abi}", flush=True)
    else:
        print(f"[maestro-users] Landlock applied with ABI {calls.abi}; the network of a program of a user is not "
              f"restricted, which Landlock does from ABI {LANDLOCK_NET_ABI} (Linux 6.7) on", flush=True)
    return calls.abi


def install_hooks(settings, app_dir, namespaces=()):
    """The process-wide part: path mapping, audit hook, threads and pools. Repeated calls update the settings."""
    _hooks["settings"] = settings
    _hooks["paths"] = PathMap(app_dir, settings.queue_dir)
    _hooks["namespaces"].update(id(namespace) for namespace in namespaces)
    if _hooks["installed"]:
        return
    _hooks["installed"] = True
    posixpath.join = _join
    if hasattr(pathlib.PurePath, "_make_child"):
        # Python 3.11 joins pathlib paths in _make_child; later versions call posixpath.join
        real_make_child = pathlib.PurePath._make_child

        def _make_child(self, args):
            child = real_make_child(self, args)
            if current_home.get() is None:
                return child
            text = str(child)
            target = mapped(text)
            return child if target == text else type(child)(target)

        pathlib.PurePath._make_child = _make_child
    threading.Thread.start = _thread_start
    ThreadPoolExecutor.submit = _submit
    subprocess.Popen.__init__ = _popen_init
    builtins.open = io.open = _open
    os.open = _os_open
    real_rmtree = shutil.rmtree

    @functools.wraps(real_rmtree)
    def rmtree(*args, **kwargs):
        token = _removing.set(True)
        try:
            return real_rmtree(*args, **kwargs)
        finally:
            _removing.reset(token)

    shutil.rmtree = rmtree
    sys.addaudithook(_audit)


# --- the settings of a user ------------------------------------------------

def _difference(value, base):
    """What value adds to base: _SAME, or the changed keys of a dict, or value."""
    if value == base:
        return _SAME
    if isinstance(value, dict) and isinstance(base, dict):
        changed = {}
        for key, item in value.items():
            difference = _difference(item, base.get(key, _MISSING))
            if difference is not _SAME:
                changed[key] = difference
        return changed or _SAME
    return value


def _merged(base, stored):
    if isinstance(base, dict) and isinstance(stored, dict):
        result = copy.deepcopy(base)
        for key, value in stored.items():
            result[key] = _merged(result.get(key, _MISSING), value)
        return result
    return copy.deepcopy(stored)


def write_private_json(path, data):
    """Replace path with data in one step: readable and writable for Maestro and the groups, nothing for others."""
    os.makedirs(os.path.dirname(path), mode=0o770, exist_ok=True)
    temporary = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    # the group bits of the mode set the mask of a default ACL, so 0o660 keeps the ACL's group entries
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o660)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=4)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.lexists(temporary):
            os.remove(temporary)


class UserSettings:
    """The settings one user changed, in his folder; of his file, which he may edit himself, only keys count."""

    def __init__(self, path, keys=None):
        self.path = path
        self.lock = threading.RLock()
        self.values = {}
        try:
            with open(path, encoding="utf-8") as stream:
                self.stored = json.load(stream)
        except FileNotFoundError:
            self.stored = {}
        except json.JSONDecodeError as error:
            raise SettingsError(f"{path} is no valid JSON: {error}") from None
        if not isinstance(self.stored, dict):
            raise SettingsError(f"{path} holds no JSON object")
        if keys is not None:
            self.stored = {key: value for key, value in self.stored.items() if key in keys}


class UserConfig(dict):
    """Maestro's configuration: the defaults of the deployment, and over them the settings of each user.

    Without a user the dictionary itself answers. In a user's context a read answers his value, else the
    default, and a change, also inside a nested setting such as "services", stays his; iterating, as json.dump
    does, yields the defaults only.
    """

    # the settings a user's file may set; None: every setting (bind_launch names them)
    user_keys = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._users = {}
        self._users_lock = threading.Lock()

    def _settings(self):
        state = current_state.get()
        if state is None:
            return None
        with self._users_lock:
            found = self._users.get(state)
            if found is None:
                found = self._users[state] = UserSettings(os.path.join(state, *SETTINGS_FILE), self.user_keys)
            return found

    def _value(self, user, key):
        if key in OUTPUT_KEYS:
            chosen = user.values.get(key, user.stored.get(key))
            home = current_home.get()
            return chosen if isinstance(chosen, str) and contained(home, chosen) else home
        if key in user.values:
            return user.values[key]
        base = dict.get(self, key, _MISSING)
        if key in user.stored:
            value = _merged(base, user.stored[key])
        elif isinstance(base, (dict, list)):
            value = copy.deepcopy(base)
        else:
            return base
        user.values[key] = value
        return value

    def __getitem__(self, key):
        user = self._settings()
        if user is None:
            return dict.__getitem__(self, key)
        with user.lock:
            value = self._value(user, key)
        if value is _MISSING or value is _DELETED:
            raise KeyError(key)
        return value

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        user = self._settings()
        if user is None:
            return dict.__contains__(self, key)
        with user.lock:
            return self._value(user, key) not in (_MISSING, _DELETED)

    def output_folder(self, key, value):
        """value as an output folder of the current user: inside his Maestro folder, else ValueError."""
        home = current_home.get()
        if not isinstance(value, str) or not value:
            raise ValueError(f"{key} must name a folder")
        folder = os.path.normpath(value if os.path.isabs(value) else os.path.join(home, value))
        if not contained(home, folder):
            raise ValueError(f"{key} {value!r} lies outside your Maestro folder {home}")
        return folder

    def __setitem__(self, key, value):
        user = self._settings()
        if user is None:
            dict.__setitem__(self, key, value)
            return
        if key in OUTPUT_KEYS:
            value = self.output_folder(key, value)
        with user.lock:
            user.values[key] = value

    def setdefault(self, key, default=None):
        if self._settings() is None:
            return dict.setdefault(self, key, default)
        if key not in self:
            self[key] = default
        return self[key]

    def pop(self, key, *default):
        user = self._settings()
        if user is None:
            return dict.pop(self, key, *default)
        with user.lock:
            value = self._value(user, key)
            user.values[key] = _DELETED
        if value is _MISSING or value is _DELETED:
            if default:
                return default[0]
            raise KeyError(key)
        return value

    def __delitem__(self, key):
        self.pop(key)

    def update(self, *args, **kwargs):
        if self._settings() is None:
            dict.update(self, *args, **kwargs)
            return
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def save_user(self):
        """Store what the current user changed in his folder; False without a user."""
        user = self._settings()
        if user is None:
            return False
        with user.lock:
            stored = dict(user.stored)
            for key, value in user.values.items():
                difference = _SAME if value is _DELETED else _difference(value, dict.get(self, key, _MISSING))
                if difference is _SAME:
                    stored.pop(key, None)
                else:
                    stored[key] = difference
            write_private_json(user.path, stored)
            user.stored = stored
        return True


class UserWgp(types.ModuleType):
    """The module wgp, whose output folders, read from outside wgp, answer the user's active workspace where
    another user's job left a folder outside his Maestro folder."""


def _wgp_folder(key):
    def get(module):
        stored = module.__dict__.get(key)
        home = current_home.get()
        # a relative folder lies in the app directory, whatever the mapping of a user's paths says
        if home is None or (isinstance(stored, str) and os.path.isabs(stored) and contained(home, stored)):
            return stored
        return module.__dict__["__maestro_workspace_dir__"]()

    def put(module, value):
        module.__dict__[key] = value

    return property(get, put)


for _key in sorted(OUTPUT_KEYS):
    setattr(UserWgp, _key, _wgp_folder(_key))


def checkpoint_guide_file(state, model_type):
    """The file of a user's guide for a checkpoint in his .maestro folder, or None for no plain model type."""
    if not isinstance(model_type, str) or not CHECKPOINT_TYPE.fullmatch(model_type):
        return None
    return os.path.join(state, *CHECKPOINT_GUIDES, f"{model_type}.json")


_checkpoint_guides = {}


def checkpoint_guide(state, model_type):
    """The guide a user generated for a checkpoint, or None."""
    path = checkpoint_guide_file(state, model_type)
    if path is None:
        return None
    token = _suspended.set(True)
    try:
        try:
            descriptor = _REAL_OS_OPEN(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError:
            return None
        with os.fdopen(descriptor, encoding="utf-8") as stream:
            if not within(os.path.realpath(path), state):
                return None
            modified = os.fstat(stream.fileno()).st_mtime_ns
            cached = _checkpoint_guides.get(path)
            if cached is not None and cached[0] == modified:
                return cached[1]
            try:
                text = json.load(stream).get("enhance_guide_text")
            except (ValueError, AttributeError):
                text = None
        text = text if isinstance(text, str) and text.strip() else None
        _checkpoint_guides[path] = (modified, text)
        return text
    finally:
        _suspended.reset(token)


def _user_model_def(module):
    """wgp.get_model_def as code outside wgp calls it: a checkpoint carries the guide its user generated."""
    try:
        original = module.__dict__["get_model_def"]
    except KeyError:
        raise AttributeError("module 'wgp' has no attribute 'get_model_def'") from None

    @functools.wraps(original)
    def get_model_def(model_type, *args, **kwargs):
        return _with_user_guide(original(model_type, *args, **kwargs), model_type)

    return get_model_def


def _with_user_guide(definition, model_type):
    """definition with the guide the user of the context generated for model_type, where he has one."""
    state = current_state.get()
    guide = checkpoint_guide(state, model_type) if state is not None and isinstance(definition, dict) else None
    # a copy: wgp keeps the definition it returns for every user
    return definition if guide is None else {**definition, "enhance_guide_text": guide}


UserWgp.get_model_def = property(_user_model_def, lambda module, value: module.__dict__.__setitem__("get_model_def", value))


def bind_prompt_enhancer(wgp):
    """The prompt enhancer of a Studio job reads the guide of its user; wgp hands it the definition of its own
    get_model_def, which the property of UserWgp does not reach."""
    original = wgp.__dict__.get("process_prompt_enhancer")
    if original is None:
        raise RuntimeError("wgp has no process_prompt_enhancer, which the per-user homes wrap so a job reads the "
                           "checkpoint guide of its user")

    @functools.wraps(original)
    def process_prompt_enhancer(model_def, *args, model_type="", **kwargs):
        return original(_with_user_guide(model_def, model_type), *args, model_type=model_type, **kwargs)

    wgp.__dict__["process_prompt_enhancer"] = process_prompt_enhancer


def bind_checkpoint_guides(namespace):
    """A guide a user generates for a checkpoint goes into his folder; upstream writes it into the finetune
    definition every user reads."""
    original = namespace.get("_write_inline_checkpoint_guide")
    if original is None:
        raise RuntimeError("launch.py has no _write_inline_checkpoint_guide, which the per-user homes replace so a "
                           "checkpoint guide goes into the folder of its user")

    @functools.wraps(original)
    def write_inline_checkpoint_guide(finetune_path, guide_text):
        state = current_state.get()
        if state is None:
            return original(finetune_path, guide_text)
        path = checkpoint_guide_file(state, os.path.splitext(os.path.basename(finetune_path))[0])
        if path is None:
            return False
        try:
            write_private_json(path, {"enhance_guide_text": guide_text})
        except OSError as error:
            print(f"[maestro-users] the checkpoint guide of {current_user.get()} cannot be written: {error}", flush=True)
            return False
        return True

    namespace["_write_inline_checkpoint_guide"] = write_inline_checkpoint_guide


CLIP_EXPIRED = "This preview expired. Open the link again."


def bind_web_clips(clips, api):
    """A clip session of the editor answers the user who opened it, every other user 404 as for an expired one;
    upstream checks nothing but its random id."""
    from fastapi import HTTPException

    library = clips.WebClipLibrary
    remember, get, release = library._remember, library.get, library.release

    def foreign(self, id):
        with self._lock:
            session = self.sessions.get(id)
        return session is not None and getattr(session, "maestro_user", None) != current_user.get()

    @functools.wraps(remember)
    def remember_owner(self, session):
        # upstream's limit of open sessions, counted per user, so no user closes the preview of another
        session.maestro_user = user = current_user.get()
        with self._lock:
            self._prune()
            own = [key for key, item in self.sessions.items() if getattr(item, "maestro_user", None) == user]
            while len(own) >= clips.SESSION_LIMIT:
                self.sessions.pop(own.pop(0))
            self.sessions[session.id] = session

    @functools.wraps(get)
    def get_own(self, id):
        if foreign(self, id):
            raise clips.WebClipExpired(CLIP_EXPIRED)
        return get(self, id)

    @functools.wraps(release)
    def release_own(self, id):
        if foreign(self, id):
            raise clips.WebClipExpired(CLIP_EXPIRED)
        return release(self, id)

    library._remember, library.get, library.release = remember_owner, get_own, release_own

    def release_route(original):
        def release_web_clip(preview_id: str):
            """Close a clip session of the user; another user's answers 404."""
            try:
                return original(preview_id)
            except clips.WebClipExpired as error:
                raise HTTPException(status_code=404, detail=str(error)) from error

        return release_web_clip

    replace_route(api, f"{clips.ROUTE}/{{preview_id}}", "DELETE", release_route)


def bind_web_media_relay(module):
    """The relay of the web clip import serves the clip of one user to his ffprobe and ffmpeg on a free port of
    127.0.0.1, which only the programs of that user connect to (confined_ports), while its socket is open."""
    base = module.ThreadingHTTPServer

    class UserRelay(base):
        def server_bind(self):
            super().server_bind()
            self._maestro_owner = current_home.get()
            if self._maestro_owner is not None:
                with _relays_lock:
                    _relays[self.server_address[1]] = self

        def server_close(self):
            with _relays_lock:
                if _relays.get(self.server_address[1]) is self:
                    del _relays[self.server_address[1]]
            super().server_close()

    UserRelay.__name__ = UserRelay.__qualname__ = base.__name__
    module.ThreadingHTTPServer = UserRelay


class VideoRefused(ValueError):
    """A video the image's OpenCV reads only by corrupting the memory of Maestro's process (BUGS.md › B20)."""


# how much of an AVI the guard of OpenCV reads to find the headers of its streams
AVI_HEADERS_LIMIT = 1 << 20
# the RIFF form types FFmpeg's AVI demuxer reads (libavformat/avidec.c › avi_headers); its AMV form carries no
# bitmap header in strf and stays out
AVI_FORMS = ((b"RIFF", b"AVI "), (b"RIFF", b"AVIX"), (b"RIFF", b"AVI\x19"), (b"ON2 ", b"ON2f"))
# the chunks avidec.c reads in a case of their own; any other chunk over AVI_CHUNK_LIMIT bytes ends its header,
# and so do the tags of AVI_STREAM_TAGS before the first stream
AVI_HEADER_CHUNKS = (b"IDIT", b"dmlh", b"amvh", b"avih", b"strh", b"strf", b"strd", b"indx", b"vprp", b"idx1")
AVI_STREAM_TAGS = (b"strn", b"isbj", b"inam", b"iart", b"icop", b"icmt", b"ignr", b"ipod", b"isof")
AVI_CHUNK_LIMIT = 1000000
# the biCompression values of uncompressed rows in a BITMAPINFOHEADER
BI_RGB, BI_BITFIELDS = 0, 3


def bottom_up_avi(data):
    """Whether data, the start of a file, is an AVI that FFmpeg decodes into 24-bit rows from the bottom: a video
    stream with biCompression BI_RGB and a positive biHeight, or BI_BITFIELDS, which FFmpeg flips whatever the sign
    of the height. The pass follows avidec.c: a LIST gives only its subtype, so its chunks count as chunks of the
    header; INFO and ncdt are read whole; a strf belongs to the stream of the last strh, wherever that stands; the
    header ends at LIST movi or at a chunk avidec.c gives up on. Where the read limit cut the header before its end,
    the stream after the cut is unknown, and the file counts as such an AVI."""
    if (data[:4], data[8:12]) not in AVI_FORMS:
        return False
    position, kind, streams = 12, None, False
    while position + 8 <= len(data):
        fourcc = data[position:position + 4]
        size = struct.unpack_from("<I", data, position + 4)[0]
        body = position + 8
        if fourcc == b"LIST":
            subtype = data[body:body + 4]
            if subtype == b"movi":
                return False
            position = body + size if subtype in (b"INFO", b"ncdt") else body + 4
            continue
        if fourcc == b"strh":
            if body + 4 > len(data):
                break
            stream = data[body:body + 4]
            if stream != b"pads":
                # a DV stream leaves the stream list, so a strf after it has no stream
                kind = None if stream in (b"iavs", b"ivas") else stream
                streams = True
            # avidec.c skips a strh without its pad byte
            position = body + size
            continue
        if fourcc == b"strf" and kind == b"vids" and size:
            if body + 20 > len(data):
                break
            height, _, bits, compression = struct.unpack_from("<iHHI", data, body + 8)
            if bits == 24 and (compression == BI_BITFIELDS or compression == BI_RGB and height > 0):
                return True
            # avidec.c reads the 40 bytes of the bitmap header, even from a shorter strf
            position = body + max(size, 40) + (size & 1)
            continue
        if size > AVI_CHUNK_LIMIT and fourcc not in AVI_HEADER_CHUNKS and not (streams and fourcc in AVI_STREAM_TAGS):
            return False
        position = body + size + (size & 1)
    return len(data) >= AVI_HEADERS_LIMIT


def refuse_bottom_up_avi(source):
    """Raise VideoRefused where source is a file OpenCV would read by corrupting its memory; a file the check cannot
    read goes to OpenCV, which answers it as before, while a file a user may not read stays refused."""
    if not isinstance(source, (str, bytes, os.PathLike)):
        return
    try:
        with open(source, "rb") as file:
            data = file.read(AVI_HEADERS_LIMIT)
    except AccessRefused:
        raise
    except (OSError, ValueError):
        return
    if bottom_up_avi(data):
        raise VideoRefused(f"Video refused: {os.path.basename(os.fsdecode(source))} is an AVI of uncompressed frames "
                           "stored from the bottom row up, which OpenCV cannot read safely; convert it to MP4 and "
                           "choose it again")


class VideoDecoderEnded(RuntimeError):
    """The decoder process of a capture ended, answered nothing within the timeout or answered what the protocol does
    not allow; the capture reads nothing more, so no job ends a video early as if it were complete."""


# the decoder of one capture: maestro_video_decoder.py beside this module, run by Maestro's Python without the
# environment variables of Python and without the folder of the script on its path; the process id of Maestro
# follows when it starts
VIDEO_DECODER = [sys.executable, "-I", _REAL_JOIN(os.path.dirname(os.path.abspath(__file__)), "maestro_video_decoder.py")]
# the variables of Maestro's environment a decoder gets: the program path, the language, and the proxies and the
# options of OpenCV, with which FFmpeg opens a link; no key of a server or a provider
VIDEO_DECODER_VARIABLES = frozenset({"PATH", "LANG", "LC_ALL", "TZ", "NO_PROXY", "no_proxy", *PROXY_VARIABLES})
VIDEO_DECODER_PREFIXES = ("OPENCV_",)
# set for every decoder: OpenBLAS of numpy reserves address space per thread, which the decoder does not use
VIDEO_DECODER_FIXED = {"OPENBLAS_NUM_THREADS": "1"}
# the kinds of the answers of maestro_video_decoder.py
ANSWER_NONE, ANSWER_BOOL, ANSWER_FLOAT, ANSWER_FRAME, ANSWER_TEXT = range(5)
# what a frame of a decoder may be; anything else counts as a decoder that ended. The largest frame is one of 8K
# (8192x4320) with 3 channels of float32, about 405 MiB
FRAME_DTYPES = {1: "uint8", 2: "uint16", 3: "float32"}
FRAME_MAX_SIDE = 1 << 16
FRAME_MAX_CHANNELS = 4
FRAME_MAX_BYTES = 8192 * 4320 * 3 * 4
TEXT_MAX_BYTES = 4096
# how long a released decoder has to end on its own before it is ended
VIDEO_DECODER_EXIT_SECONDS = 5

_decoders = set()
_decoders_lock = threading.Lock()
_decoder_slots = {}
_spawner = {"requests": None, "thread": None}
_server_loops = set()
# the decoders and slots of captures freed without release; SimpleQueue.put is reentrant, as Python documents it
# for __del__, so the garbage collector may call it in any thread, one that holds _decoders_lock included
_dropped = queue.SimpleQueue()


class _DecoderFailure(Exception):
    """Why a decoder counts as ended; ended is True where its process ended on its own."""

    def __init__(self, reason, ended=False):
        super().__init__(reason)
        self.ended = ended


def decoder_environment(environ=None):
    """The environment of a decoder: the variables of VIDEO_DECODER_VARIABLES and VIDEO_DECODER_PREFIXES of environ,
    and VIDEO_DECODER_FIXED."""
    environ = os.environ if environ is None else environ
    return {**{name: value for name, value in environ.items()
               if name in VIDEO_DECODER_VARIABLES or name.startswith(VIDEO_DECODER_PREFIXES)}, **VIDEO_DECODER_FIXED}


def _decoder_setting(name, default):
    return getattr(_hooks["settings"], name, default)


def _source_for_log(source):
    """source as a log line and an error name it: a link without its user, password, query and fragment, which may
    carry a token; a path as it is."""
    if isinstance(source, (bytes, os.PathLike)):
        source = os.fsdecode(source)
    if not isinstance(source, str) or "://" not in source:
        return source
    try:
        parts = urlsplit(source)
        if not parts.scheme:
            # a local path that holds «://»
            return source
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return "a link Maestro cannot read"
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme}://{host}{f':{port}' if port else ''}{parts.path}"


def _start_decoders(requests):
    """The thread that starts every decoder: the kernel ends a decoder when the thread that started it ends
    (PR_SET_PDEATHSIG), and this one lives as long as Maestro's process. Each start runs in the context of its
    caller, so _popen_init confines the decoder of a user with his Landlock ruleset."""
    while True:
        request = requests.get()
        if request is None:
            # the end of the thread, which the next start replaces
            return
        context, command, env, future = request
        if not future.set_running_or_notify_cancel():
            continue
        try:
            future.set_result(context.run(subprocess.Popen, command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=env, bufsize=0, close_fds=True))
        except BaseException as error:
            future.set_exception(error)


def _end_late_decoder(future):
    """End a decoder that started after its caller stopped waiting for it."""
    if future.cancelled() or future.exception() is not None:
        return
    child = future.result()
    child.kill()
    child.wait()
    for stream in (child.stdin, child.stdout):
        stream.close()


def _started_decoder(seconds, wait=None):
    """A new decoder process, started from the thread of _start_decoders in the context of the caller; a thread
    that ended is replaced, and a start that takes longer than wait, by default seconds, raises _DecoderFailure,
    which names seconds."""
    with _decoders_lock:
        thread = _spawner["thread"]
        if thread is None or not thread.is_alive():
            requests = queue.SimpleQueue()
            thread = threading.Thread(target=_start_decoders, args=(requests,), name="maestro-video-decoders",
                                      daemon=True)
            thread.start()
            _spawner.update(requests=requests, thread=thread)
        requests = _spawner["requests"]
    future = Future()
    memory = _decoder_setting("video_decoder_memory", DEFAULT_VIDEO_DECODER_MEMORY) << 20
    # options, so the check of the paths a program of a user names does not take a number for a file
    requests.put((contextvars.copy_context(), [*VIDEO_DECODER, f"--parent={os.getpid()}", f"--memory={memory}"],
                  decoder_environment(), future))
    try:
        return future.result(seconds if wait is None else wait)
    except FutureTimeout:
        if not future.cancel():
            future.add_done_callback(_end_late_decoder)
        raise _DecoderFailure(f"it did not start within {seconds:g} s") from None


def _decoder_slots_for(user):
    """The semaphores that limit the decoders of user, or of Maestro's own work where user is None, and of all
    users together."""
    with _decoders_lock:
        for key, setting, default in ((("user", user), "video_decoders", DEFAULT_VIDEO_DECODERS),
                                      (("total",), "video_decoders_total", DEFAULT_VIDEO_DECODERS_TOTAL)):
            if key not in _decoder_slots:
                _decoder_slots[key] = threading.BoundedSemaphore(_decoder_setting(setting, default))
        return _decoder_slots[("user", user)], _decoder_slots[("total",)]


def _on_event_loop():
    """True on the server's event loop, which UserScope records."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    return loop in _server_loops


def _ended_decoder(child, slots, kill):
    """End child, wait for it, close its pipes and free its slots; returns its exit status."""
    try:
        if kill:
            child.kill()
        else:
            # the end of its requests ends a decoder; one that does not end in time is ended
            child.stdin.close()
            try:
                child.wait(VIDEO_DECODER_EXIT_SECONDS)
            except subprocess.TimeoutExpired:
                child.kill()
        child.wait()
    finally:
        for stream in (child.stdin, child.stdout):
            stream.close()
        with _decoders_lock:
            _decoders.discard(child)
        for slot in slots:
            slot.release()
    return child.returncode


def _end_logged(child, slots, kill):
    """_ended_decoder in a thread, which logs what it cannot end."""
    try:
        _ended_decoder(child, slots, kill)
    except Exception as error:
        print(f"[maestro-users] the video decoder {child.pid} could not be ended: {error}", flush=True)


def _end_in_thread(child, slots, kill):
    """End child in a thread of its own, which waits for it and frees its slots, so a decoder the kernel cannot end
    at once, such as one in a read of a hung network file system, holds up no other decoder. Where no thread can
    start, such as at the limit of processes, the caller waits for it."""
    if kill:
        child.kill()
    try:
        threading.Thread(target=_end_logged, args=(child, slots, kill), name="maestro-video-decoder-end",
                         daemon=True).start()
    except RuntimeError:
        _ended_decoder(child, slots, kill)


def _end_dropped_decoders():
    """The thread that hands each decoder of a capture freed without release, which _dropped holds, to a thread of
    its own: freeing may run in a thread that holds _decoders_lock or starts a thread, so the capture itself takes
    no lock and starts no thread."""
    while True:
        child, slots = _dropped.get()
        try:
            _end_in_thread(child, slots, True)
        except Exception as error:
            print(f"[maestro-users] the video decoder {child.pid} of a dropped capture could not be ended: {error}",
                  flush=True)


def _end_decoders():
    """End every decoder that is still running when Maestro's process exits."""
    with _decoders_lock:
        children = list(_decoders)
    for child in children:
        child.kill()
        child.wait()


def _plain(value):
    """A value of numpy, such as numpy.int64, as JSON writes it."""
    item = getattr(value, "item", None)
    if item is None:
        raise TypeError(f"{type(value).__name__} is no argument of cv2.VideoCapture")
    return item()


def _received(descriptor, size, deadline, seconds):
    """size bytes from descriptor into a bytearray, by deadline."""
    buffer = bytearray(size)
    view, done = memoryview(buffer), 0
    poller = select.poll()
    poller.register(descriptor, select.POLLIN)
    while done < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _DecoderFailure(f"it did not answer within {seconds:g} s")
        if not poller.poll(math.ceil(remaining * 1000)):
            continue
        count = os.readv(descriptor, [view[done:]])
        if count == 0:
            raise _DecoderFailure("it ended", ended=True)
        done += count
    return buffer


def _sent(descriptor, data, deadline, seconds):
    """Write data to descriptor by deadline."""
    view = memoryview(data)
    poller = select.poll()
    poller.register(descriptor, select.POLLOUT)
    while view:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _DecoderFailure(f"it took no request within {seconds:g} s")
        if not poller.poll(math.ceil(remaining * 1000)):
            continue
        try:
            view = view[os.write(descriptor, view):]
        except BrokenPipeError:
            raise _DecoderFailure("it ended", ended=True) from None


def bind_opencv(cv2):
    """cv2.VideoCapture decodes in a process of its own per capture, so a video on which the image's OpenCV corrupts
    its memory ends that process, and Maestro's process keeps serving every user (BUGS.md › B20); upstream calls
    it through the module attribute, so the replacement reaches every caller.

    The replacement answers the methods of OpenCV's capture through maestro_video_decoder.py, which a user's
    decoder runs under his Landlock ruleset with decoder_environment(). It trusts no answer: a frame of another
    dtype, shape or length, a call without an answer within MAESTRO_VIDEO_DECODER_TIMEOUT and a decoder that ended
    all end the decoder and raise VideoDecoderEnded, which names the video; the log names the user and the request
    or the job. Each user runs at most MAESTRO_VIDEO_DECODERS decoders at the same time and all users together at
    most MAESTRO_VIDEO_DECODERS_TOTAL, each with MAESTRO_VIDEO_DECODER_MEMORY MiB of address space. On the server's
    event loop, a capture neither waits for a slot nor for the end of its decoder, and its start and all its calls
    together take at most MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT seconds. A capture freed without release ends its
    decoder through a thread of its own. An AVI of uncompressed 24-bit rows from the bottom is still refused before
    it opens, with a message that says how to convert it.

    A subclass of OpenCV's type is no option: OpenCV 4.13 corrupts the heap when it frees an instance of any Python
    subclass, even an empty one that never opened a file (measured in the image). So the static
    cv2.VideoCapture.waitAny, the one native function that takes captures, is not reached through the replacement;
    no Python file in the image calls it (measured)."""
    original = cv2.VideoCapture
    if getattr(original, "maestro_refuses_bottom_up_avi", False):
        return
    threading.Thread(target=_end_dropped_decoders, name="maestro-video-decoder-end", daemon=True).start()

    class VideoCapture:
        maestro_refuses_bottom_up_avi = True

        def __init__(self, *args, **kwargs):
            self._lock = threading.RLock()
            self._child = self._slot = self._source = self._ended = self._user = self._loop_deadline = None
            self._exceptions = False
            if args or kwargs:
                self.open(*args, **kwargs)

        def open(self, *args, **kwargs):
            source = args[0] if args else kwargs.get("filename", kwargs.get("index"))
            refuse_bottom_up_avi(source)
            args = [os.fsdecode(value) if isinstance(value, (bytes, os.PathLike)) else value for value in args]
            kwargs = {key: os.fsdecode(value) if isinstance(value, (bytes, os.PathLike)) else value
                      for key, value in kwargs.items()}
            with self._lock:
                self._ended = None
                self._source = source
                if self._child is None:
                    self._start()
                return self._ask("open", ANSWER_BOOL, args, kwargs)

        def isOpened(self):  # noqa: N802, as OpenCV names it
            with self._lock:
                return self._child is not None and self._ended is None and self._ask("isOpened", ANSWER_BOOL)

        def grab(self):
            with self._lock:
                return self._ask("grab", ANSWER_BOOL, unopened=False)

        def get(self, prop_id):
            with self._lock:
                return self._ask("get", ANSWER_FLOAT, [prop_id], unopened=0.0)

        def set(self, prop_id, value):
            with self._lock:
                return self._ask("set", ANSWER_BOOL, [prop_id, value], unopened=False)

        def read(self, image=None):
            with self._lock:
                return self._frame(self._ask("read", ANSWER_FRAME, unopened=(False, None)), image)

        def retrieve(self, image=None, flag=0):
            with self._lock:
                return self._frame(self._ask("retrieve", ANSWER_FRAME, [flag], unopened=(False, None)), image)

        def getBackendName(self):  # noqa: N802, as OpenCV names it
            with self._lock:
                if self._child is None:
                    raise cv2.error("the capture is not open, so it has no backend")
                return self._ask("getBackendName", ANSWER_TEXT)

        def setExceptionMode(self, enable):  # noqa: N802, as OpenCV names it
            with self._lock:
                self._exceptions = bool(enable)
                if self._child is not None:
                    self._ask("setExceptionMode", ANSWER_NONE, [self._exceptions])

        def getExceptionMode(self):  # noqa: N802, as OpenCV names it
            return self._exceptions

        def release(self):
            with self._lock:
                self._ended = None
                try:
                    # OpenCV frees the buffers of the video in the decoder, where a video that corrupted its memory
                    # ends it; release raises that as every other call does
                    self._ask("release", ANSWER_NONE)
                finally:
                    self._stop(kill=False)

        def __del__(self):
            # the garbage collector may free a capture in a thread that holds _decoders_lock, so this takes no lock:
            # it kills the decoder, and _end_dropped_decoders hands it to a thread that waits for it and frees its slots
            try:
                child, slots = self._child, self._slot
                if child is None:
                    return
                self._child = self._slot = None
                child.kill()
                _dropped.put((child, slots))
            except Exception:
                # the interpreter is shutting down; _end_decoders ends what is left
                pass

        def _limited(self, seconds):
            """How long the next step may wait and the seconds its failure names: seconds, or on the server's event
            loop what is left of MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT for this capture where that is less."""
            if not _on_event_loop():
                return seconds, seconds
            loop_seconds = _decoder_setting("video_decoder_loop_timeout", DEFAULT_VIDEO_DECODER_LOOP_TIMEOUT)
            now = time.monotonic()
            if self._loop_deadline is None:
                self._loop_deadline = now + loop_seconds
            left = max(0.0, self._loop_deadline - now)
            return (left, loop_seconds) if left < seconds else (seconds, seconds)

        def _start(self):
            # each decoder starts a new MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT, also after a start that failed
            self._loop_deadline = None
            user = current_user.get()
            own, total = _decoder_slots_for(user)
            seconds = _decoder_setting("video_decoder_timeout", DEFAULT_VIDEO_DECODER_TIMEOUT)
            # a capture on the server's event loop does not wait for a slot, so no other user waits for it
            waits = not _on_event_loop()
            # a semaphore takes a timeout only where it waits
            timeout = seconds if waits else None
            if not own.acquire(blocking=waits, timeout=timeout):
                limit = _decoder_setting("video_decoders", DEFAULT_VIDEO_DECODERS)
                videos = "1 video of yours is" if limit == 1 else f"{limit} videos of yours are"
                raise VideoRefused(f"Video refused: {self._name()}: {videos} being read already; choose it again "
                                   "when one of your jobs is done")
            if not total.acquire(blocking=waits, timeout=timeout):
                own.release()
                limit = _decoder_setting("video_decoders_total", DEFAULT_VIDEO_DECODERS_TOTAL)
                raise VideoRefused(f"Video refused: {self._name()}: Maestro is reading {limit} "
                                   f"video{'' if limit == 1 else 's'} for all users already; choose it again later")
            try:
                wait, seconds = self._limited(seconds)
                child = _started_decoder(seconds, wait)
            except _DecoderFailure as failure:
                own.release()
                total.release()
                self._ended = f"Video decoder ended: {self._name()} could not be read ({failure})"
                print(f"[maestro-users] the video decoder of {user or 'Maestro'} for {_source_for_log(self._source)} "
                      f"ended in {current_work.get() or 'work outside a request or job'}: {failure}", flush=True)
                raise VideoDecoderEnded(self._ended) from None
            except BaseException:
                own.release()
                total.release()
                raise
            self._child, self._slot, self._user = child, (own, total), user
            with _decoders_lock:
                _decoders.add(child)
            if self._exceptions:
                self._ask("setExceptionMode", ANSWER_NONE, [True])

        def _stop(self, kill, wait=False):
            """End the decoder, wait for it and free its slots; returns its exit status, or None without a decoder or
            where a thread of its own ends it. On the server's event loop, such a thread ends every decoder, except
            one that ended on its own within what is left of MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT where wait is true:
            the kernel ends a decoder in an uninterruptible read, such as of a hung network file system, only when
            that read returns."""
            child, slots = self._child, self._slot
            if child is None:
                return None
            self._child = self._slot = None
            if not _on_event_loop():
                return _ended_decoder(child, slots, kill)
            if wait and not kill:
                try:
                    child.wait(self._limited(VIDEO_DECODER_EXIT_SECONDS)[0])
                except subprocess.TimeoutExpired:
                    kill = True
                except BaseException:
                    _end_in_thread(child, slots, True)
                    raise
                else:
                    return _ended_decoder(child, slots, False)
            _end_in_thread(child, slots, kill)
            return None

        def _name(self):
            source = self._source
            if isinstance(source, (str, bytes, os.PathLike)):
                return os.path.basename(_source_for_log(source))
            return str(source)

        def _fail(self, failure):
            """End the decoder, mark the capture ended, log it and raise VideoDecoderEnded."""
            # a decoder that ended on its own is waited for, so its exit status names the cause
            code, reason = self._stop(kill=not failure.ended, wait=True), str(failure)
            if failure.ended and code is not None and code < 0:
                try:
                    reason = f"{reason} by {signal.Signals(-code).name}"
                except ValueError:
                    reason = f"{reason} by signal {-code}"
            elif failure.ended and code:
                reason = f"{reason} with the exit status {code}"
            self._ended = f"Video decoder ended: {self._name()} could not be read ({reason})"
            print(f"[maestro-users] the video decoder of {self._user or 'Maestro'} for "
                  f"{_source_for_log(self._source)} ended in {current_work.get() or 'work outside a request or job'}: "
                  f"{reason}", flush=True)
            raise VideoDecoderEnded(self._ended)

        def _ask(self, op, kind, args=(), kwargs=None, unopened=None):
            """The answer of the decoder to op, checked against kind; unopened without a decoder."""
            if self._ended is not None:
                raise VideoDecoderEnded(self._ended)
            if self._child is None:
                return unopened
            request = json.dumps({"op": op, "args": list(args), "kwargs": kwargs or {}}, default=_plain).encode()
            wait, seconds = self._limited(_decoder_setting("video_decoder_timeout", DEFAULT_VIDEO_DECODER_TIMEOUT))
            deadline = time.monotonic() + wait
            answers = self._child.stdout.fileno()
            try:
                _sent(self._child.stdin.fileno(), struct.pack("<I", len(request)) + request, deadline, seconds)
                status, answered = struct.unpack("<BB", _received(answers, 2, deadline, seconds))
                if status not in (0, 1) or answered != (kind if status == 0 else ANSWER_TEXT):
                    raise _DecoderFailure(f"it answered {op} with the status {status} and the kind {answered}")
                value = self._value(answered, answers, deadline, seconds)
            except _DecoderFailure as failure:
                self._fail(failure)
            if status == 1:
                raise cv2.error(value)
            return value

        def _value(self, kind, answers, deadline, seconds):
            if kind == ANSWER_NONE:
                return None
            if kind == ANSWER_BOOL:
                value = _received(answers, 1, deadline, seconds)[0]
                if value > 1:
                    raise _DecoderFailure(f"it answered the bool {value}")
                return bool(value)
            if kind == ANSWER_FLOAT:
                return struct.unpack("<d", _received(answers, 8, deadline, seconds))[0]
            if kind == ANSWER_TEXT:
                (length,) = struct.unpack("<I", _received(answers, 4, deadline, seconds))
                if length > TEXT_MAX_BYTES:
                    raise _DecoderFailure(f"it answered a text of {length} bytes")
                return bytes(_received(answers, length, deadline, seconds)).decode("utf-8", "replace")
            read, present = _received(answers, 2, deadline, seconds)
            if read > 1 or present > 1:
                raise _DecoderFailure(f"it answered a frame with the flags {read} and {present}")
            if not present:
                return bool(read), None
            dtype, dimensions, height, width, channels, length = struct.unpack(
                "<BB3IQ", _received(answers, struct.calcsize("<BB3IQ"), deadline, seconds))
            import numpy

            if (dtype not in FRAME_DTYPES or dimensions not in (2, 3) or not 0 < height <= FRAME_MAX_SIDE
                    or not 0 < width <= FRAME_MAX_SIDE or not 0 < channels <= FRAME_MAX_CHANNELS
                    or dimensions == 2 and channels != 1
                    or length != height * width * channels * numpy.dtype(FRAME_DTYPES[dtype]).itemsize
                    or length > FRAME_MAX_BYTES):
                raise _DecoderFailure(f"it answered a frame of the dtype {dtype}, {dimensions} dimensions, "
                                      f"{height}x{width}x{channels} and {length} bytes")
            shape = (height, width) if dimensions == 2 else (height, width, channels)
            frame = numpy.frombuffer(_received(answers, length, deadline, seconds), FRAME_DTYPES[dtype]).reshape(shape)
            return bool(read), frame

        @staticmethod
        def _frame(answer, image):
            """answer as OpenCV returns it: into image where the caller gave one of the same shape and dtype."""
            read, frame = answer
            if frame is not None and image is not None and getattr(image, "shape", None) == frame.shape \
                    and getattr(image, "dtype", None) == frame.dtype:
                image[...] = frame
                frame = image
            return read, frame

    VideoCapture.__qualname__ = VideoCapture.__name__ = original.__name__
    cv2.VideoCapture = VideoCapture
    atexit.register(_end_decoders)


# the async routes of launch.py that open videos with OpenCV directly, on the server's event loop; each
# reads nothing of its request but its JSON body
OFF_LOOP_ROUTES = (("/api/v1/media-flow/outpaint", "POST"),)


class _BodyRequest:
    """The request of a route that reads only its JSON body, for the route in a loop of its own."""

    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


def off_loop(endpoint):
    """endpoint, run with its JSON body in a thread with a loop of its own, in the context of the request, so the
    server's event loop waits for none of its decoders to start, open or end."""
    from fastapi import Request

    @functools.wraps(endpoint)
    async def run(request: Request):
        body = await request.json()
        return await asyncio.to_thread(asyncio.run, endpoint(_BodyRequest(body)))

    return run


def bind_off_loop_routes(api):
    for path, method in OFF_LOOP_ROUTES:
        replace_route(api, path, method, off_loop)


def bind_character_thumbnails(library):
    """The still of a video character, which upstream's ffmpeg writes into the character library every user reads,
    is made without a user: its input and output are files of the library, never a path of the request, and every
    program a user starts only reads the library."""
    original = library._character_thumbnail

    @functools.wraps(original)
    def character_thumbnail(character_id):
        return contextvars.Context().run(original, character_id)

    library._character_thumbnail = character_thumbnail


def bind_sam(inpaint):
    """The SAM server every user shares runs without a ruleset and opens the video its request names; a user's
    segmentation names a video of his own folder only, whatever the checks before it let through; a path of the
    app directory goes to SAM where it lies for the user, as his own opens find it."""
    for name in ("segment_video", "segment_image_preview"):
        original = getattr(inpaint, name)

        def segment(*args, original=original, **kwargs):
            home = current_home.get()
            if home is None:
                return original(*args, **kwargs)
            positional = "video_path" not in kwargs
            video = args[0] if positional and args else kwargs.get("video_path")
            if not isinstance(video, (str, bytes, os.PathLike)):
                raise AccessRefused(f"{video}, which SAM would open, lies outside your Maestro folder")
            target = mapped(os.path.abspath(os.fsdecode(video)))
            if not contained(home, target):
                raise AccessRefused(f"{video}, which SAM would open, lies outside your Maestro folder")
            if positional:
                args = (target, *args[1:])
            else:
                kwargs["video_path"] = target
            return original(*args, **kwargs)

        setattr(inpaint, name, functools.wraps(original)(segment))


# --- binding upstream ------------------------------------------------------

def api_routes(router, prefix=""):
    """(router, route, path) for every APIRoute of router: router holds route in its list, path is the path it serves.

    FastAPI 0.137 and later keep a router of include_router as one entry, whose original_router holds its routes;
    older versions copy those routes into the list of the including router."""
    from fastapi.routing import APIRoute

    for route in router.routes:
        included = getattr(route, "original_router", None)
        if included is not None:
            context = getattr(route, "include_context", None)
            yield from api_routes(included, prefix + getattr(context, "prefix", ""))
        elif isinstance(route, APIRoute):
            yield router, route, prefix + route.path


def replace_route(api, path, method, make_endpoint):
    """Put make_endpoint(upstream's endpoint) in the place of upstream's route method path."""
    for router, route, served in api_routes(api.router):
        if served == path and method in route.methods:
            index = router.routes.index(route)
            # add_api_route puts the router's own prefix before the path it gets
            own = getattr(router, "prefix", "")
            router.add_api_route(route.path[len(own):] if own and route.path.startswith(own) else route.path,
                                 make_endpoint(route.endpoint), methods=[method], name=route.name,
                                 status_code=route.status_code, response_class=route.response_class)
            router.routes[index] = router.routes.pop()
            changed = getattr(router, "_mark_routes_changed", None)
            if changed is not None:
                changed()
            return
    raise RuntimeError(f"launch.py has no route {method} {path}, which the per-user homes replace")


def job_owner(namespace):
    """The user who owns a job of upstream's registry, by its id."""

    def owner(job_id, *args, **kwargs):
        backend = namespace["_agent_access_backend"]
        recorded = backend.jobs.ownership_for(job_id) if getattr(backend, "jobs", None) is not None else None
        principal_id = (recorded or {}).get("principal_id")
        if not principal_id:
            durable = backend.journal.get_job_any(str(job_id))
            principal_id = (durable or {}).get("principal_id")
        return user_of_principal(principal_id)

    return owner


def bind_launch(namespace, config):
    """The functions of launch.py that store settings, presets and queues for everybody."""
    from fastapi import HTTPException, Request
    from fastapi.responses import JSONResponse

    original_workspace_dir = namespace["_workspace_dir"]

    def workspace_dir(workspace=None):
        home = current_home.get()
        if home is not None:
            name = workspace or namespace["_get_active_workspace"]()
            if name != "default" and not contained(home, os.path.join(home, name)):
                raise HTTPException(status_code=403, detail="This workspace lies outside your Maestro folder.")
        directory = original_workspace_dir(workspace)
        if home is not None and not contained(home, directory):
            raise HTTPException(status_code=403, detail="This workspace lies outside your Maestro folder.")
        return directory

    workspace_dir.__wrapped__ = original_workspace_dir
    namespace["_workspace_dir"] = workspace_dir

    original_persist = namespace["_persist_server_config"]

    @functools.wraps(original_persist)
    def persist_server_config():
        if not config.save_user():
            original_persist()

    namespace["_persist_server_config"] = persist_server_config

    original_active = namespace["_persist_active_workspace"]

    @functools.wraps(original_active)
    def persist_active_workspace(name, apply_save_paths=True):
        if current_state.get() is None:
            return original_active(name, apply_save_paths)
        services = config.setdefault("services", {})
        services["active_workspace"] = name
        config["services"] = services
        config.save_user()
        return namespace["_workspace_dir"](name)

    namespace["_persist_active_workspace"] = persist_active_workspace

    original_load, original_save = namespace["_load_presets"], namespace["_save_presets"]

    @functools.wraps(original_load)
    def load_presets():
        state = current_state.get()
        if state is None:
            return original_load()
        try:
            with open(os.path.join(state, PRESETS_FILE), encoding="utf-8") as stream:
                presets = json.load(stream)
        except (OSError, ValueError):
            return []
        return presets if isinstance(presets, list) else []

    @functools.wraps(original_save)
    def save_presets(presets):
        state = current_state.get()
        if state is None:
            return original_save(presets)
        write_private_json(os.path.join(state, PRESETS_FILE), presets)

    namespace["_load_presets"], namespace["_save_presets"] = load_presets, save_presets

    owner = job_owner(namespace)
    for name in ("_run_generation", "_run_editor_export"):
        namespace[name] = bound(at_work(namespace[name]), owner)
    # maestro_resume keeps a recovered job without an owner held instead of running it bound to no user
    import maestro_resume

    namespace[maestro_resume.OWNER] = owner

    # every job of a user is recorded in the journal; upstream stops at 10,000
    namespace["_agent_access_backend"].journal.max_entries = sys.maxsize

    def studio_queue_start(original):
        def start_studio_queue():
            """Release the held Studio jobs of the requesting user; the held jobs of others stay."""
            if current_user.get() is None:
                return original()
            principal = namespace["principal_context"].get()
            backend, snapshot_job = namespace["_agent_access_backend"], namespace["snapshot_job"]
            candidates = sorted(
                ((snapshot_job(job).get("created_at", 0), job_id, job)
                 for job_id, job in list(namespace["_jobs"].items())
                 if snapshot_job(job).get("status") == "held" and backend.can_access_job(job_id, principal)),
                key=lambda item: (item[0], item[1]),
            )
            released = []
            for _created_at, job_id, job in candidates:
                if namespace["release_held"](job, message="Queued"):
                    namespace["_studio_job_archive"].save(job)
                    released.append(job_id)
            if released:
                threading.Thread(target=namespace["_run_held_studio_jobs"], args=(released,), daemon=False,
                                 name="maestro_studio_queue").start()
            return {"status": "started" if released else "idle", "job_ids": released, "released": len(released)}

        return start_studio_queue

    def own_work_active(home):
        """True while a job or Director pipeline of the requesting user is held, queued or running."""
        import services.director_pipeline as director

        principal = namespace["principal_context"].get()
        backend, snapshot_job = namespace["_agent_access_backend"], namespace["snapshot_job"]
        if any(snapshot_job(job).get("status") in ("held", "queued", "running") and backend.can_access_job(job_id, principal)
               for job_id, job in list(namespace["_jobs"].items())):
            return True
        if any(backend.can_access_job(job_id, principal) for job_id in list(namespace["_active_gen_states"])):
            return True
        with director._pipeline_lock:
            pipelines = dict(director._pipelines)
            live = set(director._pipeline_threads) | set(director._pipeline_child_jobs) | set(director._pipeline_starting) \
                | set(director._pipeline_operations) | set(director._pipeline_deleting)
        live |= {pid for pid, pipeline in pipelines.items()
                 if isinstance(pipeline, dict) and pipeline.get("status") in director._ACTIVE_PIPELINE_STATUSES}
        for pid in live:
            out_dir = (pipelines.get(pid) or {}).get("out_dir")
            # a pipeline that starts has no folder yet: it may be his
            if not isinstance(out_dir, str) or contained(home, out_dir):
                return True
        return False

    def workspace_delete(original):
        def delete_workspace(name: str):
            """Delete a workspace of the requesting user; the held and running work of others does not block it."""
            home = current_home.get()
            if home is None:
                return original(name)
            if name == "default":
                raise HTTPException(status_code=400, detail="The default workspace is the outputs folder itself and cannot be deleted.")
            if not re.match(r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$", name):
                raise HTTPException(status_code=400, detail="Invalid workspace name.")
            base = os.path.abspath(config.get("save_path", "outputs"))
            directory = namespace["_safe_join"](base, name)
            if directory is None or not contained(home, directory):
                raise HTTPException(status_code=400, detail="Invalid workspace path.")
            if not os.path.isdir(directory):
                raise HTTPException(status_code=404, detail=f"Workspace not found: {name}")
            if own_work_active(home):
                raise HTTPException(status_code=409, detail="A generation or Director pipeline of yours is held, queued, "
                                    "or running. Remove it or wait for it to finish before deleting a workspace.")
            switched = namespace["_get_active_workspace"]() == name
            if switched:
                namespace["_persist_active_workspace"]("default")
            from services.win_safe_files import safe_delete_dir

            result = safe_delete_dir(directory)
            return {
                "status": "ok", "name": name,
                "files_deleted": result["files_deleted"], "files_deferred": result["files_deferred"],
                "dir_removed": result["removed"], "switched_to_default": switched, "errors": result["errors"],
            }

        return delete_workspace

    def ace_music_terms_accept(original):
        async def accept_ace_music_terms(request: Request):
            """Each user accepts the ACE Music terms for himself; the acceptance is stored in his folder."""
            if current_user.get() is None:
                return await original(request)
            version = namespace["_ACE_MUSIC_TERMS_VERSION"]
            body = await request.json()
            if not isinstance(body, dict) or body.get("accepted") is not True or body.get("version") != version:
                raise HTTPException(status_code=400, detail="Confirm the current ACE Music terms to continue.")
            with namespace["_MODEL_VISIBILITY_WRITE_LOCK"]:
                config[namespace["_ACE_MUSIC_TERMS_KEY"]] = version
                namespace["_persist_server_config"]()
            return namespace["ace_music_terms"]()

        return accept_ace_music_terms

    def own_duplicate(original):
        async def remove_duplicate(request: Request):
            """Remove a duplicate model file only where it lies in the requesting user's folder: the model
            files of the deployment and the files of other users stay."""
            home = current_home.get()
            if home is not None:
                body = await request.json()
                path = body.get("path") if isinstance(body, dict) else None
                if not isinstance(path, str) or not path or not contained(home, path):
                    raise HTTPException(status_code=403, detail=(
                        f"{path} lies outside your Maestro folder {home}; the cleanup removes duplicates there only, "
                        "and the model files of the deployment stay."))
            return await original(request)

        return remove_duplicate

    def own_duplicates(original):
        def storage_duplicates():
            """The duplicate model files the requesting user may remove: those in his folder only. The model
            files of the deployment lie outside every folder, so a user sees none of them."""
            found = original()
            home = current_home.get()
            if home is None:
                return found

            def own(row):
                return any(isinstance(row.get(key), str) and contained(home, row[key])
                           for key in ("primary_path", "linked_path"))

            duplicates = [row for row in found.get("duplicates", []) if own(row)]
            return {**found, "duplicates": duplicates, "conflicts": [row for row in found.get("conflicts", []) if own(row)],
                    "total_reclaimable_bytes": sum(row.get("size_bytes", 0) for row in duplicates)}

        return storage_duplicates

    api = namespace["api"]
    replace_route(api, "/api/v1/storage/duplicates", "GET", own_duplicates)
    replace_route(api, "/api/v1/storage/duplicates/reclaim", "POST", own_duplicate)
    replace_route(api, "/api/v1/storage/duplicates/remove-linked", "POST", own_duplicate)
    replace_route(api, "/api/v1/jobs/queue/start", "POST", studio_queue_start)
    replace_route(api, "/api/v1/workspaces/{name}", "DELETE", workspace_delete)
    replace_route(api, "/api/v1/models/ace_music_v1_flash/terms", "POST", ace_music_terms_accept)
    # what a user's own routes store for him; his file sets nothing else
    config.user_keys = frozenset({
        "services", *OUTPUT_KEYS, namespace["_ACE_MUSIC_TERMS_KEY"], namespace["_MODEL_VISIBILITY_CONFIG_KEY"],
        namespace["_H3_WINDOW_OVERRIDES_CONFIG_KEY"], namespace["_STUDIO_PREFERENCES_CONFIG_KEY"],
    })

    async def access_refused(request, error):
        return JSONResponse({"detail": error.strerror}, status_code=403)

    api.add_exception_handler(AccessRefused, access_refused)


def bind_llm(llm_service, config, namespace=None):
    """A key of the deployment goes to the server of the deployment only; upstream would send it to a server the
    user names. Load and the model guide answer 403 there, any other load gets no key."""
    from fastapi import HTTPException, Request

    if namespace is not None and "_ensure_llm_loaded" not in namespace:
        raise RuntimeError("launch.py has no _ensure_llm_loaded, which the per-user homes call to load a user's "
                           "own model before his request")

    original_key, original_url = llm_service.provider_api_key, llm_service.provider_base_url

    def defaults():
        services = dict.get(config, "services", None)
        return services if isinstance(services, dict) else {}

    def server(provider, url):
        # Anthropic has one server; the others are compared as upstream connects to them
        if provider == "anthropic":
            return provider
        try:
            return llm_service._openai_compatible_server_url(provider, url)
        except ValueError:
            return str(url or "").strip().rstrip("/")

    def foreign_server(provider, services, url):
        """The server of the user's own that url names, where the key of the deployment would go there; else None."""
        key = original_key(provider, services)
        if not key or key != original_key(provider, defaults()):
            return None
        target = server(provider, url)
        return None if target == server(provider, original_url(provider, defaults())) else target or "no server URL"

    @functools.wraps(original_key)
    def provider_api_key(provider, services):
        key = original_key(provider, services)
        if current_state.get() is None or not key:
            return key
        return "" if foreign_server(provider, services, original_url(provider, services)) is not None else key

    llm_service.provider_api_key = provider_api_key
    if namespace is None:
        return

    def refuse_foreign(provider, services, url):
        target = foreign_server(provider, services, url)
        if target is not None:
            raise HTTPException(status_code=403, detail=(
                f"This would send the API key of the deployment to {target}, a server you set yourself. "
                "Enter your own API key for this server in Settings, or use the server of the deployment."))

    def user_services():
        services = config.get("services", {})
        return services if isinstance(services, dict) else {}

    def llm_load(original):
        async def llm_load(request: Request):
            """Load the language model; refused where it would pair the key of the deployment with the user's server."""
            if current_state.get() is not None:
                body = {}
                if request.headers.get("content-type", "").startswith("application/json"):
                    body = await request.json()
                body = body if isinstance(body, dict) else {}
                services = user_services()
                provider = body.get("provider", services.get("llm_provider", "local"))
                refuse_foreign(provider, services, body.get("remote_url", original_url(provider, services)))
            return await original(request)

        return llm_load

    def checkpoint_guide(original):
        async def generate_checkpoint_guide(model_type: str, request: Request):
            """Write the guide of a checkpoint; refused where the model it loads would get the key of the
            deployment for the user's server."""
            if current_state.get() is not None:
                services = namespace["enhancement_settings"](user_services())
                provider = services.get("llm_provider", "local")
                refuse_foreign(provider, services, original_url(provider, services))
            return await original(model_type, request)

        return generate_checkpoint_guide

    api = namespace["api"]
    replace_route(api, "/api/v1/llm/load", "POST", llm_load)
    replace_route(api, "/api/v1/checkpoints/{model_type}/generate-guide", "POST", checkpoint_guide)
    bind_llm_requests(llm_service, namespace, user_services, defaults, server, provider_api_key, original_key,
                      original_url)


def bind_llm_requests(llm_service, namespace, user_services, defaults, server, provider_api_key, original_key,
                      original_url):
    """A user's request to the language model runs, as a use of the model gate, with the deployment's server and
    key or with his own; upstream would send it with whatever model another user loaded."""
    import maestro_model_gate

    gate = maestro_model_gate.install(llm_service)

    def permitted():
        provider = llm_service._provider
        if provider == "local" or llm_service._process is not None:
            return True
        loaded = (server(provider, llm_service._remote_url), llm_service._api_key)
        deployment = (server(provider, original_url(provider, defaults())), original_key(provider, defaults()))
        own = [(server(provider, original_url(provider, services)), provider_api_key(provider, services))
               for services in (user_services(), namespace["enhancement_settings"](user_services()))]
        return loaded == deployment or loaded in own

    def own_server(function):
        @functools.wraps(function)
        def request(*args, **kwargs):
            if current_state.get() is None:
                return function(*args, **kwargs)
            for _attempt in range(maestro_model_gate.ATTEMPTS):
                with llm_service.keep_loaded(), gate.use():
                    if permitted():
                        return function(*args, **kwargs)
                namespace["_ensure_llm_loaded"]()
            raise maestro_model_gate.ModelChanged(maestro_model_gate.ATTEMPTS)

        return request

    llm_service.generate = own_server(llm_service.generate)
    llm_service.generate_streaming = own_server(llm_service.generate_streaming)

    # the user whose request loaded the model of the process, None for a load without a user
    loader = {"user": None}
    load = llm_service.load_model

    @functools.wraps(load)
    def load_model(*args, **kwargs):
        result = load(*args, **kwargs)
        loader["user"] = current_user.get()
        return result

    llm_service.load_model = load_model

    def llm_status(original):
        def llm_status():
            """The state of the language model; the model, its provider and device only to the user who loaded it."""
            status = original()
            user = current_user.get()
            if user is None or loader["user"] == user or not isinstance(status, dict):
                return status
            return {"loaded": status.get("loaded"), "model_id": None, "device": None, "provider": None,
                    "mtp_acceleration": status.get("mtp_acceleration"), "vision": status.get("vision")}

        return llm_status

    replace_route(namespace["api"], "/api/v1/llm/status", "GET", llm_status)


def bind_director(director, namespace, draft_final=None):
    """The Director's pipelines, Finals and queues run as their user; its assets come from his folder."""
    backend = namespace["_agent_access_backend"]

    def pipeline_owner(pid, *args, **kwargs):
        recorded = backend.resource_owner("pipeline", pid)
        return user_of_principal((recorded or {}).get("principal_id"))

    director._run_pipeline = bound(director._run_pipeline, pipeline_owner)
    director._run_director_queue = bound(director._run_director_queue,
                                         lambda base_out_dir, *args, **kwargs: user_of_folder(base_out_dir))
    if draft_final is not None:
        def final_owner(child_id, *args, **kwargs):
            # the Final of a pipeline belongs to the owner of that pipeline, who lists and opens it
            with director._pipeline_lock:
                source = (director._pipelines.get(child_id) or {}).get("_director_source_pipeline_id")
            recorded = backend.resource_owner("pipeline", source) if isinstance(source, str) else None
            if recorded and backend.resource_owner("pipeline", child_id) is None:
                backend.bind_pipeline_owner(child_id, recorded.get("principal_id"))
            return user_of_principal((recorded or {}).get("principal_id"))

        draft_final._render_final_worker = bound(draft_final._render_final_worker, final_owner)
        original_child = draft_final._make_final_child

        @functools.wraps(original_child)
        def make_final_child(out_dir, pipeline_id, resolution_preset):
            # recorded before the route answers, so the user's first look at his Final finds it
            child_id, resolution = original_child(out_dir, pipeline_id, resolution_preset)
            recorded = backend.resource_owner("pipeline", pipeline_id)
            if recorded and backend.resource_owner("pipeline", child_id) is None:
                backend.bind_pipeline_owner(child_id, recorded.get("principal_id"))
            return child_id, resolution

        draft_final._make_final_child = make_final_child
    original_load = director._load_director_queue_locked
    queues = {}

    @functools.wraps(original_load)
    def load_director_queue_locked(base_out_dir):
        # upstream keeps one queue in memory and loads another one as after a restart, which pauses
        # the first; each user's queue stays in memory as his own
        key = os.path.realpath(base_out_dir)
        director._director_queue_state, director._director_queue_base = queues.get(key), key
        state = original_load(base_out_dir)
        queues[key] = state
        return state

    director._load_director_queue_locked = load_director_queue_locked
    original_start = director.start_director_queue
    workers = {}

    @functools.wraps(original_start)
    def start_director_queue(base_out_dir):
        # upstream runs one worker for one queue; each user has his own queue in his folder
        with director._director_queue_lock:
            key = os.path.realpath(base_out_dir)
            director._director_queue_worker = workers.get(key)
            try:
                return original_start(base_out_dir)
            finally:
                workers[key] = director._director_queue_worker

    director.start_director_queue = start_director_queue
    original_resolve = director._resolve_director_asset_path

    @functools.wraps(original_resolve)
    def resolve_director_asset_path(value, out_dir):
        found = original_resolve(value, out_dir)
        home = current_home.get()
        return found if found is None or home is None or contained(home, found) else None

    director._resolve_director_asset_path = resolve_director_asset_path


def drawtext_text(value):
    """value as the text of FFmpeg's drawtext between '…' in a filter graph, drawn as written: the editor's
    replacement of upstream's _escape_drawtext, whose \\' ends the quotes and lets a title add filters."""
    # drawtext expands \ and %; the option parser reads \, ' and : and drops white space at the start and the end
    # unless a \ precedes it; the graph parser ends '…' at the next '
    shown = str(value).replace("\\", "\\\\").replace("%", "\\%")
    return re.sub(r"([\\': \t\r\n])", r"\\\1", shown).replace("'", "'\\''")


def publish_launch(namespace):
    """Register launch.py as the module launch, which the Director imports."""
    if "launch" in sys.modules:
        return
    module = types.ModuleType("launch")

    def attribute(name):
        try:
            return namespace[name]
        except KeyError:
            raise AttributeError(f"module 'launch' has no attribute {name!r}") from None

    module.__getattr__ = attribute
    sys.modules["launch"] = module


def install(launch, settings):
    """Bind launch.py to the per-user homes; launch is what runpy returned, whose functions read their own
    globals, so the replacements go there."""
    namespace = launch["_workspace_dir"].__globals__
    wgp = sys.modules["wgp"]
    config = UserConfig(wgp.server_config)
    wgp.server_config = config
    wgp.__maestro_workspace_dir__ = lambda: namespace["_workspace_dir"]()
    wgp.__class__ = UserWgp
    bind_launch(namespace, config)
    bind_checkpoint_guides(namespace)
    bind_prompt_enhancer(wgp)
    import services.character_library as character_library
    import services.director_draft_final as draft_final
    import services.director_pipeline as director
    import services.editor_projects as editor_projects
    import services.inpaint_service as inpaint
    import services.llm_service as llm_service
    import services.web_media_import as web_clips

    import cv2

    bind_opencv(cv2)
    bind_off_loop_routes(namespace["api"])
    editor_projects._escape_drawtext = drawtext_text
    bind_character_thumbnails(character_library)
    bind_sam(inpaint)
    bind_web_clips(web_clips, namespace["api"])
    bind_web_media_relay(web_clips)
    bind_llm(llm_service, config, namespace)
    bind_director(director, namespace, draft_final)
    publish_launch(namespace)
    install_hooks(settings, namespace["_app_dir"], (namespace, vars(director), vars(draft_final)))
    bind_compilers()
    start_landlock(settings)
