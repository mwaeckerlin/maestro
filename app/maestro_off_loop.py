"""Run the blocking language model calls of Maestro's API in a thread pool of their own.

The server answers every request on one asyncio event loop. Several async
functions of upstream Maestro load or call the language model synchronously,
among them the handlers of Write Song, of the Director's planners and of job
submission (generate, inpaint, upscale, retry), and while such a call runs the
loop answers nothing else. bin/upstream-patch.py rewrites each of these calls
at build time into

    (await _maestro_in_thread(lambda: <the call>))

The handler stays on the server's loop and only the blocking call moves to a
worker thread of the pool below, which serves these calls and nothing else.
Upstream's own asyncio.to_thread calls share asyncio's default pool, among them
the Director's rendering, which waits up to two hours per track; a pool of its
own keeps a song, a model load and a job submission from waiting behind them.
MAESTRO_LLM_THREADS sets how many of these calls run at the same time, default
8; one more waits for a free thread. The call keeps the context variables of
its request. A client that disconnects ends the handler; the call in its
thread runs to its end.
"""
import asyncio
import contextvars
import functools
import os
import threading
from concurrent.futures import ThreadPoolExecutor

THREADS_VARIABLE = "MAESTRO_LLM_THREADS"
DEFAULT_THREADS = 8

_executor = None
_executor_lock = threading.Lock()


def thread_count(environ=os.environ):
    """The size of the pool: MAESTRO_LLM_THREADS, a whole number of at least 1, or the default."""
    value = environ.get(THREADS_VARIABLE, "").strip()
    if not value:
        return DEFAULT_THREADS
    if not (value.isascii() and value.isdigit()) or int(value) < 1:
        raise ValueError(f"{THREADS_VARIABLE} must be a whole number of at least 1, not {value!r}")
    return int(value)


def executor():
    """The thread pool of the language model calls, created on first use."""
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=thread_count(), thread_name_prefix="maestro-llm")
        return _executor


async def in_thread(call):
    """The result of `call()`, run in a thread of the pool while the event loop goes on."""
    context = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(executor(), functools.partial(context.run, call))
