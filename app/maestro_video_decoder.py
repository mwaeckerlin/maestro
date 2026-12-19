"""The decoder of one video capture for the per-user homes: maestro_users.VideoCapture starts this script for each
capture and asks it what it would ask OpenCV, so a video on which OpenCV corrupts its memory ends this process and
leaves Maestro's process running (BUGS.md › B20).

Usage: maestro_video_decoder.py --parent=<process id of Maestro> [--memory=<bytes of address space>]

A request is a length of 4 bytes, little-endian, and that many bytes of JSON: {"op": <method of
cv2.VideoCapture>, "args": [...], "kwargs": {...}}. An answer is a status byte, 0 where OpenCV answered and 1 where
it raised, and a kind byte, followed by the value of that kind; an error is a text:

- 0, nothing
- 1, a bool: one byte, 0 or 1
- 2, a float: an IEEE double
- 3, a frame: one byte for whether it was read and one for whether a frame follows; a frame gives the code of its
  dtype (1 uint8, 2 uint16, 3 float32), its number of dimensions, its height, width and channels and its length in
  bytes ("<BB3IQ"), then its bytes
- 4, a text: its length in 4 bytes, then UTF-8

The script limits its address space to the bytes of --memory before it loads OpenCV. It ends at the end of its
requests, and the kernel ends it when the thread of Maestro's process that started it ends.
"""
import ctypes
import json
import os
import resource
import signal
import struct
import sys

PR_SET_PDEATHSIG = 1
NONE, BOOL, FLOAT, FRAME, TEXT = range(5)
DTYPES = {"uint8": 1, "uint16": 2, "float32": 3}
# the longest text Maestro takes, as maestro_users.TEXT_MAX_BYTES
TEXT_MAX_BYTES = 4096
# the kind of the answer of each method of cv2.VideoCapture
KINDS = {"open": BOOL, "isOpened": BOOL, "grab": BOOL, "set": BOOL, "get": FLOAT, "read": FRAME, "retrieve": FRAME,
         "getBackendName": TEXT, "setExceptionMode": NONE, "getExceptionMode": BOOL, "release": NONE}


class Refused(Exception):
    """A request this script does not answer, or a frame it cannot send."""


def read_exactly(stream, size):
    """size bytes of stream, or None at its end."""
    data = b""
    while len(data) < size:
        part = stream.read(size - len(data))
        if not part:
            return None
        data += part
    return data


def text(status, value):
    """A text answer, cut at a whole character to TEXT_MAX_BYTES, so a long error of OpenCV reaches Maestro."""
    encoded = str(value).encode("utf-8", "replace")
    if len(encoded) > TEXT_MAX_BYTES:
        encoded = encoded[:TEXT_MAX_BYTES].decode("utf-8", "ignore").encode("utf-8")
    return struct.pack("<BBI", status, TEXT, len(encoded)) + encoded


def frame_answer(read, frame, numpy):
    """The header of a frame answer and the frame's bytes."""
    if frame is None:
        return struct.pack("<BBBB", 0, FRAME, bool(read), 0), b""
    frame = numpy.ascontiguousarray(frame)
    code = DTYPES.get(frame.dtype.name)
    if code is None:
        raise Refused(f"OpenCV returned a frame of the dtype {frame.dtype.name}, which the decoder does not send")
    if frame.ndim == 2:
        height, width, channels = (*frame.shape, 1)
    elif frame.ndim == 3:
        height, width, channels = frame.shape
    else:
        raise Refused(f"OpenCV returned a frame of {frame.ndim} dimensions, which the decoder does not send")
    header = struct.pack("<BBBB", 0, FRAME, bool(read), 1) + struct.pack(
        "<BB3IQ", code, frame.ndim, height, width, channels, frame.nbytes)
    return header, memoryview(frame).cast("B")


def answer(capture, op, args, kwargs, numpy):
    """The header of the answer of capture to op and the bytes that follow it."""
    kind = KINDS.get(op)
    if kind is None:
        raise Refused(f"the decoder does not answer {op!r}")
    value = getattr(capture, op)(*args, **kwargs)
    if kind == BOOL:
        return struct.pack("<BBB", 0, BOOL, bool(value)), b""
    if kind == FLOAT:
        return struct.pack("<BBd", 0, FLOAT, float(value)), b""
    if kind == FRAME:
        return frame_answer(value[0], value[1], numpy)
    if kind == TEXT:
        return text(0, value), b""
    return struct.pack("<BB", 0, NONE), b""


def main(parent, memory=None):
    # the kernel ends this process when the thread that started it ends; Maestro starts every decoder from one
    # thread, which lives as long as its process
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL) != 0:
        # without it the decoder could outlive Maestro's process; Maestro logs the exit status
        print(f"maestro_video_decoder: prctl(PR_SET_PDEATHSIG) failed: {os.strerror(ctypes.get_errno())}",
              file=sys.stderr, flush=True)
        return 1
    if os.getppid() != parent:
        # Maestro's process ended before prctl took effect
        return 0
    if memory:
        # before OpenCV is loaded, so a video that makes it allocate without end fails in this process alone
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    # OpenCV and FFmpeg write to standard output; the answers keep a descriptor of their own, and standard output
    # goes to standard error, which Maestro's log shows
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    requests = sys.stdin.buffer
    import cv2
    import numpy

    capture = cv2.VideoCapture()
    while True:
        length = read_exactly(requests, 4)
        if length is None:
            return 0
        body = read_exactly(requests, struct.unpack("<I", length)[0])
        if body is None:
            return 0
        request = json.loads(body)
        try:
            header, data = answer(capture, request["op"], request.get("args", []), request.get("kwargs", {}), numpy)
        except Exception as error:
            # what OpenCV raises, such as cv2.error or the TypeError of arguments it does not take, goes to the
            # caller in Maestro's process
            header, data = text(1, f"{type(error).__name__}: {error}" if not isinstance(error, (cv2.error, Refused))
                                else error), b""
        answers.write(header)
        if data:
            answers.write(data)
        answers.flush()


if __name__ == "__main__":
    options = dict(argument.removeprefix("--").split("=", 1) for argument in sys.argv[1:])
    sys.exit(main(int(options["parent"]), int(options["memory"]) if "memory" in options else None))
