"""Keep every Studio job over a restart, and start the recovered jobs without Start queue.

Upstream keeps the Studio jobs with a prompt enhancement, and failed ones for
display, in settings/studio_queue of its app directory (StudioJobArchive of
services/studio_enhancement.py); an ordinary generation lives only in memory.
keep_jobs() marks every ordinary generation job with KEPT when it is
submitted: a job queued held when it enters launch.py's jobs, a queued one
when _run_generation takes it, which is the one function that runs a job of
the Studio queue again. bin/upstream-patch.py resume lets the archive save a
marked job with all its parameters while it is held, queued or running, and
remove it once it completes; a failed or cancelled one stays for display, as
upstream keeps it.

At its start, StudioJobArchive.recover turns each saved job whose status is
queued or running into held, with the message «Recovered after restart —
ready to resume», and the job waits until its user presses Start queue. A job
its user queued held is saved as held and stays held. bin/upstream-patch.py
resume hands launch.py's archive to recover() here, which notes the jobs
upstream held because of the restart, and runs resume() when the server
starts: it releases those jobs in their saved order and runs them through
upstream's _run_held_studio_jobs, as Start queue does. With per-user homes,
the archive stays in the queue directory, where upstream keeps it for every
user, and maestro_users binds _run_generation to the owner Agent Access
recorded for each job, so every job runs with its user's folder, settings and
Landlock rule set. A recovered job for which Agent Access recorded no owner
stays held, so no job runs bound to no user.

A job that ran when Maestro stopped may be what stopped it. try_start of
launch.py marks a job as started in the archive; a job recovered with that
mark counts one more stop, and a job with more stops than
MAESTRO_RESUME_LIMIT stays held with a message that names them, so it cannot
stop Maestro again and again. A job that waited in the queue never ran: it
counts no stop and starts again whatever its count.
"""
import functools
import json
import os
import threading

LIMIT_VARIABLE = "MAESTRO_RESUME_LIMIT"
DEFAULT_LIMIT = 3
# the statuses upstream's recover() turns into held
RECOVERED_STATUSES = ("queued", "running")
# what the archive keeps of a job beside upstream's fields: it started since it
# was last recovered, and how often Maestro stopped while it ran
STARTED = "maestro_started"
STOPS = "maestro_stops"
# the mark of an ordinary generation job the archive keeps until it ends, and the statuses it keeps it in
KEPT = "maestro_kept"
KEPT_STATUSES = ("held", "queued", "running")
RESUMED_MESSAGE = "Queued after the restart of Maestro"
HELD_MESSAGE = ("Held: Maestro stopped {stops} times while this job ran, more often than "
                f"{LIMIT_VARIABLE} ({{limit}}) allows. Start queue runs it again.")
# the name in launch.py's namespace of the owner of a job by its id, which maestro_users sets with per-user homes
OWNER = "_maestro_job_owner"
UNOWNED_MESSAGE = ("Held: Maestro has no record of the user who submitted this job, so it does not start it on its own "
                   "after the restart.")

# job id: True where the job had started before the stop, from recover() to resume()
_recovered = {}


def limit(environ=None):
    """MAESTRO_RESUME_LIMIT, a whole number of at least 0, or the default."""
    value = (os.environ if environ is None else environ).get(LIMIT_VARIABLE, "").strip()
    if not value:
        return DEFAULT_LIMIT
    if not (value.isascii() and value.isdigit()):
        raise ValueError(f"{LIMIT_VARIABLE} must be a whole number of at least 0, not {value!r}")
    return int(value)


def _stored(archive):
    """The jobs as the archive holds them on disk, by id, before recover() changes them."""
    stored = {}
    for path in archive.directory.glob("*.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(job, dict) and isinstance(job.get("id"), str):
            stored[job["id"]] = job
    return stored


def recover(archive):
    """Upstream's archive.recover(); notes each job it held because Maestro stopped while it was queued or running."""
    stored = _stored(archive)
    jobs = archive.recover()
    _recovered.clear()
    for job_id, job in jobs.items():
        before = stored.get(job_id) or {}
        if job.get("status") == "held" and before.get("status") in RECOVERED_STATUSES:
            _recovered[job_id] = before.get("status") == "running" or before.get(STARTED) is True
    return jobs


def _marked(job):
    return isinstance(job, dict) and job.get(KEPT) is True and not job.get("enhancement")


def kept(job):
    """True for an ordinary generation job the archive keeps with all its parameters: marked, and not ended."""
    return _marked(job) and job.get("status") in KEPT_STATUSES


def leaves(job):
    """True for a marked job that ended; the archive removes it unless upstream keeps it for display."""
    return _marked(job) and job.get("status") not in KEPT_STATUSES


def keep(archive, job, statuses, log=print):
    """Mark an ordinary generation job in one of statuses and save it; a failure costs only its restart."""
    if not isinstance(job, dict) or job.get("enhancement") or job.get(KEPT) is True:
        return
    params = job.get("params")
    if (job.get("status") not in statuses or job.get("kind", "generation") != "generation"
            or not isinstance(params, dict) or params.get("_director_pipeline_id")):
        return
    job[KEPT] = True
    try:
        archive.save(job)
    except Exception as error:
        job.pop(KEPT, None)
        log(f"[maestro-resume] job {job.get('id')} is not kept for a restart: {type(error).__name__}: {error}",
            flush=True)


def keep_jobs(namespace, archive, jobs, log=print):
    """Keep each ordinary generation job from its submission: a held one when it enters jobs, a queued one when
    _run_generation of launch.py takes it with its id alone, as Start queue and every Studio submission call it."""
    original = namespace["_run_generation"]
    if not getattr(original, "__maestro_keeps_jobs__", False):
        @functools.wraps(original)
        def run_generation(job_id, *arguments, **options):
            if not arguments and not options:
                keep(archive, jobs.get(job_id), ("queued",), log)
            return original(job_id, *arguments, **options)

        run_generation.__maestro_keeps_jobs__ = True
        namespace["_run_generation"] = run_generation
    # Agent Access's JobRegistry calls _on_insert for every job that enters it; bin/upstream-patch.py checks that
    if not hasattr(jobs, "_on_insert") or getattr(jobs._on_insert, "__maestro_keeps_jobs__", False):
        return
    inserted = jobs._on_insert

    def on_insert(job_id, job, owner):
        if inserted is not None:
            inserted(job_id, job, owner)
        keep(archive, job, ("held",), log)

    on_insert.__maestro_keeps_jobs__ = True
    jobs._on_insert = on_insert


def mark_starts(namespace, archive):
    """try_start of launch.py marks a job of the archive as started there, once, so a stop while it runs is counted."""
    original = namespace["try_start"]
    if getattr(original, "__maestro_marks_starts__", False):
        return

    @functools.wraps(original)
    def try_start(job, **updates):
        started = original(job, **updates)
        if started and (job.get("enhancement") or job.get(KEPT) is True) and job.get(STARTED) is not True:
            job[STARTED] = True
            try:
                archive.save(job)
            except Exception as error:
                # the job runs; only a stop during this run goes uncounted
                print(f"[maestro-resume] job {job.get('id')}: the start is not saved: {type(error).__name__}: {error}",
                      flush=True)
        return started

    try_start.__maestro_marks_starts__ = True
    namespace["try_start"] = try_start


def resume(namespace, archive, jobs, environ=None, log=print):
    """Keep every new job from now on, release the jobs recover() noted, in their saved order, and run them as Start
    queue does.

    Runs when the server starts, before it answers a request. Returns the ids
    it released and those it kept held.
    """
    bound = limit(environ)
    mark_starts(namespace, archive)
    keep_jobs(namespace, archive, jobs, log)
    snapshot_job, release_held = namespace["snapshot_job"], namespace["release_held"]
    owner = namespace.get(OWNER)
    # an earlier backend in settings/agent-access/backend.json would make backend.registry() mark these jobs
    # interrupted; launch.py registers one only as __main__ (check: resume_relies_on_no_registered_backend)
    noted = [(snapshot_job(jobs[job_id]).get("created_at", 0), job_id, started)
             for job_id, started in _recovered.items() if job_id in jobs]
    _recovered.clear()
    released, held = [], []
    for _created_at, job_id, started in sorted(noted, key=lambda item: (item[0], item[1])):
        job = jobs[job_id]
        if snapshot_job(job).get("status") != "held":
            continue
        try:
            job.pop(STARTED, None)
            stops = job.get(STOPS) if isinstance(job.get(STOPS), int) and job.get(STOPS) > 0 else 0
            if started:
                stops += 1
                job[STOPS] = stops
            if started and stops > bound:
                job["message"] = HELD_MESSAGE.format(stops=stops, limit=bound)
                archive.save(job)
                held.append(job_id)
                log(f"[maestro-resume] job {job_id} stays held: Maestro stopped {stops} times while it ran, "
                    f"more often than {LIMIT_VARIABLE}={bound}", flush=True)
                continue
            if owner is not None and owner(job_id) is None:
                job["message"] = UNOWNED_MESSAGE
                archive.save(job)
                held.append(job_id)
                log(f"[maestro-resume] job {job_id} stays held: no user is recorded for it", flush=True)
                continue
            if release_held(job, message=RESUMED_MESSAGE):
                released.append(job_id)
                archive.save(job)
        except Exception as error:
            # a failure here would stop the start of the server, and with it every other job
            if job_id not in released:
                held.append(job_id)
            log(f"[maestro-resume] job {job_id}: {type(error).__name__}: {error}", flush=True)
    if released:
        threading.Thread(target=namespace["_run_held_studio_jobs"], args=(released,), daemon=False,
                         name="maestro_studio_queue").start()
        log(f"[maestro-resume] started the jobs Maestro recovered after its restart: {', '.join(released)}", flush=True)
    return released, held
