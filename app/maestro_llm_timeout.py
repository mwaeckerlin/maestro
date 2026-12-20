"""The read timeout of every request of upstream's language model service.

bin/upstream-patch.py rewrites the fixed 600 seconds of each request of
services/llm_service.py into _maestro_llm_timeout.timeout(<upstream's timeout>)
and starts the local llama-server with the same --timeout. The seconds come
from services.llm_timeout_seconds of Maestro's configuration, default 600; the
launcher reads it once at the start and stops on an invalid value.
"""
import math

SETTING = "llm_timeout_seconds"
DEFAULT_SECONDS = 600
# about 24 days: Python 3.11 waits on a socket for a C int of milliseconds, so
# a longer read timeout wraps around and ends the read at once; llama-server
# reads --timeout as a C int of seconds, which this also fits
MAXIMUM_SECONDS = (2 ** 31 - 1) // 1000

_seconds = DEFAULT_SECONDS


def seconds_from(services):
    """services.llm_timeout_seconds, a number of seconds above 0, or the default where it is absent or null."""
    value = services.get(SETTING) if isinstance(services, dict) else None
    if value is None:
        return DEFAULT_SECONDS
    # the comparison refuses nan and infinity, and compares an integer of any size without converting it
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= MAXIMUM_SECONDS:
        raise ValueError(f"services.{SETTING} must be a number of seconds above 0 and at most {MAXIMUM_SECONDS}, "
                         f"such as {DEFAULT_SECONDS}, not {value!r}")
    return value


def configure(services):
    """Take the read timeout from the services settings of Maestro's configuration, and return it."""
    global _seconds
    _seconds = seconds_from(services)
    return _seconds


def seconds():
    """The read timeout in seconds every request of llm_service waits for the language model."""
    return _seconds


def timeout(upstream):
    """The timeout of one request: upstream's connect timeout, and the configured read timeout."""
    connect = upstream[0] if isinstance(upstream, tuple) else upstream
    return (connect, _seconds)


def server_timeout():
    """The --timeout of the local llama-server: the configured seconds, rounded up."""
    return str(math.ceil(_seconds))
