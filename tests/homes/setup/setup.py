"""The homes and the queue of the per-user homes suite, as the cluster prepares them.

Runs once before the harness, as uid 100 with gid 1000 and the supplementary
group 500, on the named volumes homes and queue. The homes get what the
cluster gives /srv/ceph/home: owner 100, group 1000, mode 2770, and a POSIX
ACL with rwx for group 500, as access ACL and as default ACL, so every folder
and file created below inherits it. The owner sets it with setfacl. The queue
gets group 500 and mode 2770.

- alice and bob get their Maestro folder; alice's holds secret.png, notes.txt,
  clip.avi, a video of one blue frame, bottom-up.avi and crash.avi, the same
  frame stored as OpenCV reads it only by corrupting its memory (see video()),
  and config-link, a link to the configuration of the deployment in the queue
  directory
- bob's holds real.png, clip.avi, a video of one red frame, and escape.png, a
  link to alice's secret.png
- mallory's Maestro folder is a link to alice's
- carol has no home
- the queue directory holds model.safetensors, a file of the deployment outside every home
- the model folder holds model.safetensors, a model of the deployment, which Maestro reaches through ckpts
"""
import base64
import os
import struct
import subprocess
from pathlib import Path

HOMES = Path(os.environ["MAESTRO_HOMES"])
QUEUE = Path(os.environ["MAESTRO_QUEUE_DIR"])
MODELS = Path("/models")
SUBDIR = Path(os.environ["MAESTRO_HOME_SUBDIR"])
MODE = 0o2770
SHARED_GROUP = 500
# A 1x1 PNG
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def chunk(fourcc, data):
    return fourcc + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)


def video(blue, green, red, size=16, bottom_up=False, behind_data=False):
    """An AVI of one uncompressed 24-bit frame in one colour.

    By default the bitmap header gives a negative height, so the rows run from the top, which OpenCV reads. With
    bottom_up the height is positive and the rows run from the bottom: the image's OpenCV 4.13 corrupts its heap
    reading such a frame (BUGS.md › B20), so Maestro refuses the video. With behind_data as well, a data stream
    whose strf of one byte lacks its pad byte stands before the video stream: FFmpeg reads the video behind it,
    while Maestro's check of the headers misses it, so the video reaches OpenCV, whose decoder process ends."""
    frame = bytes((blue, green, red)) * size * size
    header = chunk(b"avih", struct.pack("<10I4I", 40000, 0, 0, 0x10, 1, 0, 1, len(frame), size, size, 0, 0, 0, 0))
    stream = chunk(b"strh", struct.pack("<4s4sIHHIIIIIIIIhhhh", b"vids", b"DIB ", 0, 0, 0, 0, 1, 25, 0, 1,
                                        len(frame), 0xFFFFFFFF, 0, 0, 0, size, size))
    height = size if bottom_up else -size
    stream += chunk(b"strf", struct.pack("<IiiHHIIiiII", 40, size, height, 1, 24, 0, len(frame), 0, 0, 0, 0))
    if behind_data:
        data = chunk(b"strh", struct.pack("<4s4sIHHIIIIIIIIhhhh", b"dats", b"\0\0\0\0", 0, 0, 0, 0, 1, 25, 0, 1,
                                          0, 0xFFFFFFFF, 0, 0, 0, 0, 0)) + b"strf" + struct.pack("<I", 1) + b"\0"
        headers = chunk(b"LIST", b"hdrl" + header) + data + chunk(b"LIST", b"strl" + stream)
        name = b"01db"
    else:
        headers = chunk(b"LIST", b"hdrl" + header + chunk(b"LIST", b"strl" + stream))
        name = b"00db"
    movie = chunk(b"LIST", b"movi" + chunk(name, frame))
    index = chunk(b"idx1", struct.pack("<4sIII", name, 0x10, 4, len(frame)))
    return chunk(b"RIFF", b"AVI " + headers + movie + index)


def directory(path):
    path.mkdir(exist_ok=True)
    path.chmod(MODE)
    return path


def tree(user, *, last=True):
    """The home of user and the directories of SUBDIR below it, the last one only where last is true."""
    parts = [HOMES / user] + [HOMES / user / parent for parent in reversed(SUBDIR.parents) if parent != Path(".")]
    if last:
        parts.append(HOMES / user / SUBDIR)
    for part in parts:
        directory(part)
    return HOMES / user / SUBDIR


def main():
    directory(HOMES)
    subprocess.run(["setfacl", "-m", f"g:{SHARED_GROUP}:rwx,d:g:{SHARED_GROUP}:rwx", str(HOMES)], check=True)
    directory(QUEUE)
    os.chown(QUEUE, -1, SHARED_GROUP)
    alice, bob = tree("alice"), tree("bob")
    (alice / "secret.png").write_bytes(PIXEL)
    (alice / "notes.txt").write_text("alice's notes\n", encoding="utf-8")
    (alice / "clip.avi").write_bytes(video(200, 40, 40))
    (alice / "bottom-up.avi").write_bytes(video(200, 40, 40, bottom_up=True))
    (alice / "crash.avi").write_bytes(video(200, 40, 40, bottom_up=True, behind_data=True))
    config = alice / "config-link"
    if not config.is_symlink():
        config.symlink_to(QUEUE / "app" / "wgp_config.json")
    (QUEUE / "model.safetensors").write_bytes(PIXEL)
    (MODELS / "model.safetensors").write_bytes(PIXEL)
    (bob / "real.png").write_bytes(PIXEL)
    (bob / "clip.avi").write_bytes(video(40, 40, 200))
    escape = bob / "escape.png"
    if not escape.is_symlink():
        escape.symlink_to(alice / "secret.png")
    mallory = tree("mallory", last=False)
    if not mallory.is_symlink():
        mallory.symlink_to(alice)
    subprocess.run(["getfacl", "-p", str(HOMES), str(alice)], check=True)
    print(f"[homes-setup] homes in {HOMES}, queue in {QUEUE}", flush=True)


if __name__ == "__main__":
    main()
