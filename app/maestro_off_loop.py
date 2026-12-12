"""Run the blocking language model calls of Maestro's API in worker threads.

The server answers every request on one asyncio event loop. Several async
functions of upstream Maestro load or call the language model synchronously,
among them the handlers of Write Song, of the Director's planners and of job
submission (generate, inpaint, upscale, retry), and while such a call runs the
loop answers nothing else. bin/upstream-patch.py rewrites each of these calls
at build time into

    (await _maestro_in_thread(lambda: <the call>))

as upstream itself does in director_generate_music with asyncio.to_thread. The
handler stays on the server's loop and only the blocking call moves to a
worker thread, one per call: a song that takes minutes holds its own thread,
and every other request, a job submission included, is answered meanwhile.
The call keeps the context variables of its request. A client that disconnects
ends the handler; the call in its thread runs to its end, as with
asyncio.to_thread anywhere else.
"""
import asyncio


async def in_thread(call):
    """The result of `call()`, run in a worker thread while the event loop goes on."""
    return await asyncio.to_thread(call)
