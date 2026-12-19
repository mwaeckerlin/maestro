"""Per-user homes through a real Authentik outpost: every user works in his own folder.

Each test signs its users in through Authentik in Chromium and calls Maestro's
routes with the session of that browser context, as the interface does.
"""
import base64
import errno
import json
import os
import time
import uuid
from pathlib import Path

import requests

from conftest import ACL_GROUP, ACL_MASK, ACL_OTHER, AGENT, DIRECT, HOMES, JOB_BOUND, acl, folder, state

PNG = b"\x89PNG"
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
# the queue directory, mounted read-only like the homes
QUEUE_OUTPUTS = "/queue/outputs"
QUEUE_APP = "/queue/app"
# a file of the deployment outside every home (tests/homes/setup)
DEPLOYMENT_MODEL = "/queue/model.safetensors"
# a model of the deployment in its model folder, as Maestro reaches it through ckpts (tests/homes/setup)
DEPLOYMENT_CHECKPOINT = "/queue/app/ckpts/model.safetensors"
# the language model server of the deployment and its key (MAESTRO_CONFIG of tests/homes/docker-compose.yml)
DEPLOYMENT_SERVER = "http://llm.deployment.invalid:4000"
DEPLOYMENT_KEY = "remote-key-of-the-deployment"
# a server a user sets himself
OWN_SERVER = "http://llm.bob.invalid:4000"


def output_name(status):
    assert status["status"] == "completed", status
    return status["output_files"][0].rsplit("/", 1)[1]


def listed(user, workspace=""):
    response = user.get(f"/api/v1/outputs?workspace={workspace}" if workspace else "/api/v1/outputs")
    assert response.status == 200, f"{user.username}: outputs answered {response.status}: {response.text()}"
    return {item["name"] for item in response.json()["outputs"]}


def job_ids(user):
    response = user.get("/api/v1/jobs")
    assert response.status == 200, f"{user.username}: jobs answered {response.status}: {response.text()}"
    return {job["job_id"] for job in response.json()["jobs"]}


def queue_outputs():
    return set(os.listdir(QUEUE_OUTPUTS)) if os.path.isdir(QUEUE_OUTPUTS) else set()


def assert_group_shares(path):
    """group 500 reads and writes path through the ACL, others have nothing"""
    entries = acl(path)
    assert entries[(ACL_GROUP, 500)] & 6 == 6 and entries[(ACL_MASK, None)] & 6 == 6, (path, entries)
    assert entries[(ACL_OTHER, None)] == 0 and path.stat().st_mode & 0o007 == 0, (path, entries)


def test_each_output_lands_in_the_folder_of_its_user(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    alice_name = output_name(alice.generate("a picture of alice"))
    bob_name = output_name(bob.generate("a picture of bob"))
    assert (folder("alice") / alice_name).is_file(), f"{alice_name} is not in alice's folder"
    assert (folder("bob") / bob_name).is_file(), f"{bob_name} is not in bob's folder"
    assert not (folder("bob") / alice_name).exists() and not (folder("alice") / bob_name).exists()
    assert {alice_name, bob_name}.isdisjoint(queue_outputs()), "an output of a user lies in the queue directory"
    assert alice_name in listed(alice) and alice_name not in listed(bob)
    assert bob_name in listed(bob) and bob_name not in listed(alice)


def test_another_user_cannot_read_list_or_change_an_output_or_job(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    status = alice.generate("only for alice")
    name, job_id = output_name(status), status["job_id"]
    assert bob.get(f"/api/v1/file/{name}").status == 404
    assert bob.get(f"/api/v1/status/{job_id}").status == 404
    assert job_id not in job_ids(bob)
    assert bob.post(f"/api/v1/jobs/{job_id}/retry", data={"action": "retry"}).status == 404
    assert bob.post(f"/api/v1/cancel/{job_id}").status == 404
    assert bob.delete(f"/api/v1/jobs/{job_id}").status == 404
    # the delete route looks in bob's own folder, where the file is not
    bob.delete(f"/api/v1/outputs/{name}")
    assert (folder("alice") / name).is_file(), "bob deleted alice's output"
    # a user header bob's browser sends is replaced by the one of the outpost
    forged = signed_in("bob", headers={"X-authentik-username": "alice"})
    assert forged.get(f"/api/v1/file/{name}").status == 404
    assert alice.get(f"/api/v1/file/{name}").status == 200
    assert job_id in job_ids(alice)


def test_the_owner_lists_reads_retries_and_deletes_his_own(signed_in):
    alice = signed_in("alice")
    status = alice.generate("alice retries this")
    name, job_id = output_name(status), status["job_id"]
    assert name in listed(alice)
    assert job_id in job_ids(alice)
    served = alice.get(f"/api/v1/file/{name}")
    assert served.status == 200 and served.body().startswith(PNG)
    retry = alice.post(f"/api/v1/jobs/{job_id}/retry", data={"action": "retry"})
    assert retry.status == 200, retry.text()
    retried = output_name(alice.wait(retry.json()["job_id"]))
    assert (folder("alice") / retried).is_file(), f"the retried output {retried} is not in alice's folder"
    assert alice.delete(f"/api/v1/outputs/{name}").json() == {"deleted": name}
    assert not (folder("alice") / name).exists()
    assert alice.get(f"/api/v1/file/{name}").status == 404
    assert alice.delete(f"/api/v1/jobs/{job_id}").json() == {"dismissed": True}
    assert job_id not in job_ids(alice)


def test_a_link_out_of_the_folder_is_not_followed(signed_in):
    bob = signed_in("bob")
    # escape.png in bob's folder links to alice's secret.png
    assert bob.get("/api/v1/file/real.png").status == 200
    assert bob.get("/api/v1/file/escape.png").status == 404
    assert "escape.png" not in listed(bob)
    assert bob.delete("/api/v1/outputs/escape.png").status == 400
    assert (folder("alice") / "secret.png").is_file()
    # mallory's Maestro folder is a link into alice's
    mallory = signed_in("mallory")
    refused = mallory.get("/api/v1/outputs")
    assert refused.status == 403, refused.text()
    assert mallory.get("/api/v1/file/secret.png").status == 403


def test_a_user_without_a_folder_is_refused(signed_in):
    carol = signed_in("carol")
    for response in (carol.get("/api/v1/outputs"), carol.post("/api/v1/generate", data={"prompt": "x"})):
        assert response.status == 403, response.text()
        assert "does not exist" in response.json()["detail"]
    assert not folder("carol").exists(), "Maestro created carol's folder"


def test_a_peer_maestro_does_not_trust_is_refused_whatever_header_it_sends():
    for headers in ({}, {"X-authentik-username": "alice"}):
        response = requests.get(f"{DIRECT}/api/v1/outputs", headers=headers, timeout=30)
        assert response.status_code == 403, response.text
        response = requests.get(f"{DIRECT}/api/v1/file/secret.png", headers=headers, timeout=30)
        assert response.status_code == 403, response.text


def test_an_agent_network_is_the_user_it_is_mapped_to(signed_in):
    alice = signed_in("alice")
    name = output_name(alice.generate("seen by alice's agent"))
    # the agent's subnet belongs to alice; a user header it sends changes nothing
    for headers in ({}, {"X-authentik-username": "bob"}):
        response = requests.get(f"{AGENT}/api/v1/file/{name}", headers=headers, timeout=30)
        assert response.status_code == 200 and response.content.startswith(PNG), response.status_code
        response = requests.get(f"{AGENT}/api/v1/file/real.png", headers=headers, timeout=30)
        assert response.status_code == 404, "the agent of alice read bob's file"
    job = requests.post(f"{AGENT}/api/v1/generate", json={"prompt": "written by the agent"}, timeout=30)
    assert job.status_code == 200, job.text
    assert job.json()["job_id"] in job_ids(alice)
    agent_name = output_name(alice.wait(job.json()["job_id"]))
    assert (folder("alice") / agent_name).is_file()


def test_routes_with_data_of_every_user_are_refused(signed_in):
    alice = signed_in("alice")
    for method, path in (("get", "/classic/"), ("get", "/api/v1/worlds"), ("get", "/api/v1/llm/stream-status"),
                         ("post", "/api/v1/characters"), ("delete", "/api/v1/recipes/r1"),
                         ("get", "/api/v1/comfyui/status"), ("get", "/api/v1/music-training/projects"),
                         ("post", "/api/v1/music-styles/import"), ("put", "/api/v1/system-config"),
                         ("post", "/api/v1/notifications/push/subscribe"), ("post", "/api/v1/loras/check-updates"),
                         ("delete", "/api/v1/models/ace_music_v1_flash")):
        response = getattr(alice, method)(path)
        assert response.status == 403, f"{method.upper()} {path}: {response.status}"
        assert response.json()["detail"].startswith("Access refused"), response.text()


def test_a_route_no_review_lists_is_refused(signed_in):
    # the harness serves this route as upstream would serve a new one
    response = signed_in("alice").get("/api/v1/e2e/unreviewed")
    assert response.status == 403, response.text()
    assert "no route reviewed for per-user homes" in response.json()["detail"], response.text()


def test_load_and_the_model_guide_keep_the_key_of_the_deployment_on_its_server(signed_in):
    bob = signed_in("bob")
    load = {"provider": "remote", "model_id": "e2e-model"}
    # with the server of the deployment, its key
    loaded = bob.post("/api/v1/llm/load", data=load)
    assert loaded.status == 200 and loaded.json()["status"] == "ok", loaded.text()
    # a server bob names in the request would get the key of the deployment
    refused = bob.post("/api/v1/llm/load", data={**load, "remote_url": OWN_SERVER})
    assert refused.status == 403 and OWN_SERVER in refused.json()["detail"], refused.text()
    try:
        # his own server in his settings, still without a key of his own
        assert bob.put("/api/v1/services-config", data={"llm_remote_url": OWN_SERVER}).status == 200
        for response in (bob.post("/api/v1/llm/load", data=load),
                         bob.post("/api/v1/checkpoints/e2e/generate-guide", data={})):
            assert response.status == 403, response.text()
            assert "API key of the deployment" in response.json()["detail"], response.text()
        # with his own key for his own server
        own_key = f"key-of-bob-{uuid.uuid4().hex}"
        assert bob.put("/api/v1/services-config", data={"llm_remote_api_key": own_key}).status == 200
        own = bob.post("/api/v1/llm/load", data=load)
        assert own.status == 200 and own.json()["status"] == "ok", own.text()
        # the guide reaches upstream, which knows no checkpoint e2e
        guide = bob.post("/api/v1/checkpoints/e2e/generate-guide", data={})
        assert guide.status == 404, guide.text()
    finally:
        bob.put("/api/v1/services-config", data={"llm_remote_url": DEPLOYMENT_SERVER,
                                                  "llm_remote_api_key": DEPLOYMENT_KEY})
    # alice keeps the server and the key of the deployment
    assert signed_in("alice").post("/api/v1/llm/load", data=load).status == 200


def test_the_cleanup_of_duplicate_models_lists_and_removes_nothing_outside_the_own_folder(signed_in):
    bob = signed_in("bob")
    listed_duplicates = bob.get("/api/v1/storage/duplicates")
    assert listed_duplicates.status == 200, listed_duplicates.text()
    assert listed_duplicates.json()["duplicates"] == [] and listed_duplicates.json()["conflicts"] == []
    for path in (str(folder("alice") / "secret.png"), DEPLOYMENT_MODEL, DEPLOYMENT_CHECKPOINT):
        for route in ("reclaim", "remove-linked"):
            response = bob.post(f"/api/v1/storage/duplicates/{route}", data={"path": path})
            assert response.status == 403, f"{route} {path}: {response.status} {response.text()}"
            assert "outside your Maestro folder" in response.json()["detail"], response.text()
    assert (folder("alice") / "secret.png").read_bytes().startswith(PNG)
    assert Path(DEPLOYMENT_MODEL).read_bytes().startswith(PNG)
    # in his own folder the cleanup reaches upstream's check, which finds no identical copy of a linked install
    own = bob.post("/api/v1/storage/duplicates/reclaim", data={"path": str(folder("bob") / "real.png")})
    assert own.status == 409, own.text()
    assert (folder("bob") / "real.png").is_file()


def test_a_path_of_a_request_opens_files_of_the_own_folder_only(signed_in):
    alice = signed_in("alice")

    def probe(path):
        return alice.post("/api/v1/viggle/source-info", data={"video_path": path})

    for path in (f"{QUEUE_APP}/settings/agent-access/agent-access-journal.sqlite3",
                 f"{QUEUE_APP}/wgp_config.json",
                 f"{folder('alice')}/../../../../../{QUEUE_APP}/wgp_config.json",
                 str(folder("alice") / "config-link"),
                 "/etc/hostname"):
        response = probe(path)
        # upstream's probe answers the refusal of ffprobe as a file it cannot read
        assert response.status in (400, 403) and "Access refused" in response.json()["detail"], (path, response.text())
    # her own file reaches ffprobe, which finds no video in the text
    notes = probe(str(folder("alice") / "notes.txt"))
    assert notes.status == 400 and "Access refused" not in notes.json()["detail"], notes.text()
    # a model every user reads reaches ffprobe, which reads the PNG the deployment keeps as its checkpoint as one
    # image, whose length upstream v4.6.0 answers
    model = probe(DEPLOYMENT_CHECKPOINT)
    assert model.status == 200 and "duration_seconds" in model.json(), model.text()


def test_a_tool_that_opens_videos_with_native_code_reads_no_file_of_another_user(signed_in):
    alice = signed_in("alice")
    bob_files = {name: (folder("bob") / name).read_bytes() for name in ("real.png", "clip.avi")}
    before = set(os.listdir(folder("alice")))

    def outpaint(path):
        # OpenCV opens the video, the job writes its first frame into alice's folder
        return alice.post("/api/v1/media-flow/outpaint", data={
            "files": [path], "margins_percent": [10, 10, 10, 10], "model_type": "outpaint"})

    # a descriptor of the process names whatever it has open when OpenCV opens it; a protocol such as file: or
    # concat: opens files FFmpeg reads with it
    for path in (str(folder("bob") / "clip.avi"), os.path.relpath(folder("bob") / "clip.avi", folder("alice")),
                 str(folder("bob") / "real.png"), "/proc/self/fd/3", "/dev/fd/3",
                 "file:" + str(folder("bob") / "clip.avi"), "concat:" + str(folder("bob") / "clip.avi")):
        response = outpaint(path)
        assert response.status == 403, (path, response.status, response.text())
        assert response.json()["detail"].startswith("Access refused"), response.text()
    assert {name: (folder("bob") / name).read_bytes() for name in bob_files} == bob_files
    assert set(os.listdir(folder("alice"))) == before, "a tool wrote a frame of bob's video into alice's folder"
    # her own video reaches OpenCV, and its frame lands in her folder
    own = outpaint(str(folder("alice") / "clip.avi"))
    assert own.status == 200 and len(own.json()["job_ids"]) == 1, own.text()
    assert "Access refused" not in json.dumps(own.json()["errors"]), own.text()
    assert (folder("alice") / f"{own.json()['job_ids'][0]}.png").read_bytes().startswith(PNG)


def test_a_video_opencv_reads_by_corrupting_its_memory_is_refused_and_maestro_keeps_answering(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")

    def outpaint(path):
        return alice.post("/api/v1/media-flow/outpaint", data={
            "files": [path], "margins_percent": [10, 10, 10, 10], "model_type": "outpaint"})

    # her AVI of uncompressed rows from the bottom, on which OpenCV corrupts its heap and ends the process
    refused = outpaint(str(folder("alice") / "bottom-up.avi"))
    assert refused.status == 200 and refused.json()["job_ids"] == [], refused.text()
    assert "Video refused: bottom-up.avi" in json.dumps(refused.json()["errors"]), refused.text()
    # Maestro still answers both users (listed requires 200), and the same clip with its rows from the top reaches
    # OpenCV
    listed(alice)
    listed(bob)
    own = outpaint(str(folder("alice") / "clip.avi"))
    assert own.status == 200 and len(own.json()["job_ids"]) == 1, own.text()


def test_a_video_whose_decoder_ends_gets_no_job_and_maestro_keeps_answering(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    before = set(os.listdir(folder("alice")))

    def outpaint(path):
        return alice.post("/api/v1/media-flow/outpaint", data={
            "files": [path], "margins_percent": [10, 10, 10, 10], "model_type": "outpaint"})

    # crash.avi passes Maestro's check of the headers, and OpenCV corrupts its memory reading its frame: the decoder
    # process of the job's capture ends when it releases the video, so the batch Outpaint queues no job for it, names
    # the video in its errors and writes nothing
    ended = outpaint(str(folder("alice") / "crash.avi"))
    assert ended.status == 200 and ended.json()["job_ids"] == [], ended.text()
    assert "Video decoder ended: crash.avi" in json.dumps(ended.json()["errors"]), ended.text()
    assert set(os.listdir(folder("alice"))) == before, "the job wrote output of a video it could not read"
    # Maestro's process still answers both users (listed requires 200), and her readable clip gets its job
    listed(alice)
    listed(bob)
    own = outpaint(str(folder("alice") / "clip.avi"))
    assert own.status == 200 and len(own.json()["job_ids"]) == 1, own.text()


def test_a_clip_preview_of_the_editor_answers_the_user_who_opened_it_only(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    video = (folder("alice") / "clip.avi").read_bytes()
    opened = alice.post("/api/v1/editor/media/from-url/upload", multipart={"file": {
        "name": "clip.avi", "mimeType": "video/x-msvideo", "buffer": video}})
    assert opened.status == 200, opened.text()
    clip = opened.json()
    session = f"/api/v1/editor/media/from-url/{clip['id']}"
    # bob neither sees nor closes it: 404, as for an expired preview
    for response in (bob.get(clip["preview_url"]), bob.delete(session)):
        assert response.status == 404, (response.status, response.text())
    shown = alice.get(clip["preview_url"])
    assert shown.status == 200 and shown.body() == video, (shown.status, shown.text()[:200])
    assert alice.delete(session).status == 204
    assert alice.get(clip["preview_url"]).status == 404


def test_an_editor_export_draws_a_title_with_quotes_and_filter_characters(signed_in):
    alice = signed_in("alice")
    title = "It's: a [test]; with, commas \\ and\nnew line = 100% done %{pts}"
    exported = alice.post("/api/v1/e2e/editor-export", data={"title": title})
    assert exported.status == 200, exported.text()
    name, probe = exported.json()["name"], exported.json()["probe"]
    assert probe["type"] == "video" and (probe["width"], probe["height"]) == (160, 90) and probe["duration"] > 0, probe
    video = folder("alice") / name
    assert video.is_file() and video.read_bytes()[4:8] == b"ftyp", f"{name} is no MP4 in alice's folder"
    assert name not in queue_outputs() and not (folder("bob") / name).exists()


def test_a_program_of_a_user_writes_no_compiled_code_maestro_loads_for_everybody(signed_in):
    # Triton and Inductor compile code into their caches, which Maestro's own process loads for every user
    written = signed_in("alice").post("/api/v1/e2e/compile-caches")
    assert written.status == 200, written.text()
    for name, cache in written.json().items():
        assert cache["result"] == f"errno {errno.EACCES}", f"alice's program wrote into the {name} cache {cache}"
        assert not cache["folder"].startswith(("/tmp/", "/home/")), f"the {name} cache lies in {cache['folder']}"


def test_the_homes_carry_the_acl_of_the_cluster_and_maestro_keeps_it(signed_in):
    # the tests read as a user that neither owns the files nor is in their group 1000
    assert os.getuid() == 2000 and 500 in os.getgroups() and 1000 not in os.getgroups(), os.getgroups()
    for path in (HOMES, folder("alice")):
        for default in (False, True):
            entries = acl(path, default)
            assert entries.get((ACL_GROUP, 500)) == 7, f"{path} default={default}: {entries}"
    name = output_name(signed_in("alice").generate("readable through the acl"))
    written = folder("alice") / name
    status = written.stat()
    assert status.st_uid == 100 and status.st_gid == 1000, f"uid {status.st_uid}, gid {status.st_gid}"
    assert_group_shares(written)
    assert written.read_bytes().startswith(PNG)


def test_uploads_belong_to_their_user(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    content = PIXEL + f"alice-{uuid.uuid4().hex}".encode()
    upload = alice.upload(content)
    name = upload["filename"]
    assert Path(upload["path"]).parent == state("alice") / "uploads", upload
    assert (state("alice") / "uploads" / name).read_bytes() == content
    assert not (Path(QUEUE_APP) / "uploads" / name).exists(), "the upload lies in the queue directory"
    assert alice.get(f"/api/v1/uploads/{name}").body() == content
    assert name in listed(alice, "__uploads__")
    # bob neither reads nor lists nor deletes it
    assert bob.get(f"/api/v1/uploads/{name}").status == 404
    assert name not in listed(bob, "__uploads__")
    # upstream answers the delete of a missing upload as done; bob's delete looks in his own folder
    bob.delete(f"/api/v1/uploads/{name}")
    assert (state("alice") / "uploads" / name).is_file(), "bob deleted alice's upload"
    # an identical upload of bob is a file of his own, in his folder
    reused = bob.upload(content, reuse=True)
    assert Path(reused["path"]).parent == state("bob") / "uploads", reused
    assert (state("alice") / "uploads" / name).read_bytes() == content


def test_settings_and_api_keys_belong_to_their_user(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    key = f"sk-alice-{uuid.uuid4().hex}"
    response = alice.put("/api/v1/services-config", data={"openai_api_key": key})
    assert response.status == 200, response.text()
    mine = alice.get("/api/v1/services-config").json()
    assert mine["openai_api_key_set"] and mine["openai_api_key"] == f"{key[:4]}...{key[-4:]}", mine
    assert not bob.get("/api/v1/services-config").json()["openai_api_key_set"], "bob sees alice's key"
    # the job of each user, which runs in a thread of its own, reads the key of its user
    assert alice.generate("with alice's key")["message"] == f"Completed with the key {key[:4]}...{key[-4:]}"
    assert bob.generate("without a key")["message"] == "Completed with the key none"
    # the key lies in alice's folder, which group 500 reads and writes through the ACL of the cluster
    stored = state("alice") / "settings" / "wgp_config.json"
    assert_group_shares(stored)
    assert key in stored.read_text()
    # bob's settings file, which an earlier test of his own settings may have left, holds nothing of alice's
    bob_stored = state("bob") / "settings" / "wgp_config.json"
    assert not bob_stored.exists() or key not in bob_stored.read_text()


def test_the_studio_queue_starts_the_held_jobs_of_its_user_only(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    alice_job, bob_job = alice.submit("held by alice", hold=True), bob.submit("held by bob", hold=True)
    started = bob.post("/api/v1/jobs/queue/start")
    assert started.status == 200, started.text()
    assert started.json()["job_ids"] == [bob_job], started.json()
    output_name(bob.wait(bob_job))
    assert alice.get(f"/api/v1/status/{alice_job}").json()["status"] == "held"
    assert bob.get(f"/api/v1/status/{alice_job}").status == 404
    started = alice.post("/api/v1/jobs/queue/start")
    assert started.status == 200 and started.json()["job_ids"] == [alice_job], started.text()
    assert (folder("alice") / output_name(alice.wait(alice_job))).is_file()


def test_each_user_accepts_the_ace_music_terms_himself(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    terms = alice.get("/api/v1/models/ace_music_v1_flash/terms").json()
    assert terms["accepted"] is False, terms
    accepted = alice.post("/api/v1/models/ace_music_v1_flash/terms", data={"accepted": True, "version": terms["version"]})
    assert accepted.status == 200 and accepted.json()["accepted"] is True, accepted.text()
    assert alice.get("/api/v1/models/ace_music_v1_flash/terms").json()["accepted"] is True
    assert bob.get("/api/v1/models/ace_music_v1_flash/terms").json()["accepted"] is False, "bob shares alice's acceptance"


def test_drafts_of_the_language_model_belong_to_their_user(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    stored = alice.post("/api/v1/e2e/drafts", data={"text": "alice's draft"})
    assert stored.status == 200, stored.text()
    history_id = stored.json()["history_id"]
    assert alice.get(f"/api/v1/llm/drafts/{history_id}").json() == {"drafts": ["alice's draft"]}
    assert bob.get(f"/api/v1/llm/drafts/{history_id}").status == 404
    assert (state("alice") / "settings" / "llm_drafts" / f"{history_id}.json").is_file()
    assert not (Path(QUEUE_APP) / "settings" / "llm_drafts" / f"{history_id}.json").exists()


def test_presets_belong_to_their_user(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    preset = alice.post("/api/v1/presets", data={"name": "alice's preset", "prompt": "a cat"}).json()

    def ids(user):
        return {item["id"] for item in user.get("/api/v1/presets").json()["presets"]}

    assert preset["id"] in ids(alice) and preset["id"] not in ids(bob)
    assert bob.delete(f"/api/v1/presets/{preset['id']}").status == 404
    assert preset["id"] in ids(alice)
    assert_group_shares(state("alice") / "presets.json")
    assert "alice's preset" in (state("alice") / "presets.json").read_text()


def test_the_editor_opens_files_of_the_own_folder_only(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    name = output_name(alice.generate("probed by the editor"))
    own = alice.post("/api/v1/editor/media/probe", data={"asset": {"name": name, "origin": "output"}})
    assert own.status == 200, own.text()
    for asset in ({"name": name, "origin": "output"}, {"name": name, "path": str(folder("alice") / name)},
                  {"name": "escape.png", "origin": "output"}):
        refused = bob.post("/api/v1/editor/media/probe", data={"asset": asset})
        assert refused.status in (400, 403, 404), f"{asset}: {refused.status} {refused.text()}"


def test_a_workspace_moves_the_outputs_of_its_user_only(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    workspace = f"project-{uuid.uuid4().hex[:8]}"
    created = alice.post("/api/v1/workspaces", data={"name": workspace})
    assert created.status == 200 and created.json()["path"] == str(folder("alice") / workspace), created.text()
    try:
        switched = alice.put("/api/v1/workspaces/active", data={"name": workspace})
        assert switched.status == 200 and switched.json()["path"] == str(folder("alice") / workspace), switched.text()
        assert (folder("alice") / workspace / output_name(alice.generate("in the workspace"))).is_file()
        # bob's active workspace and outputs stay where they were
        workspaces = bob.get("/api/v1/workspaces").json()
        assert workspaces["active"] == "default" and workspace not in {item["name"] for item in workspaces["workspaces"]}
        assert (folder("bob") / output_name(bob.generate("in bob's folder"))).is_file()
    finally:
        alice.put("/api/v1/workspaces/active", data={"name": "default"})


def test_the_held_job_of_another_user_does_not_block_a_workspace_delete(signed_in):
    alice, bob = signed_in("alice"), signed_in("bob")
    workspace = f"old-{uuid.uuid4().hex[:8]}"
    assert bob.post("/api/v1/workspaces", data={"name": workspace}).status == 200
    held = alice.submit("held while bob tidies up", hold=True)
    # alice cannot delete bob's workspace, which does not lie in her folder
    assert alice.delete(f"/api/v1/workspaces/{workspace}").status == 404
    deleted = bob.delete(f"/api/v1/workspaces/{workspace}")
    assert deleted.status == 200 and deleted.json()["dir_removed"] is True, deleted.text()
    assert not (folder("bob") / workspace).exists()
    # his own held job blocks his delete, as upstream's guard does
    own = f"own-{uuid.uuid4().hex[:8]}"
    assert bob.post("/api/v1/workspaces", data={"name": own}).status == 200
    bob_held = bob.submit("held by bob", hold=True)
    assert bob.delete(f"/api/v1/workspaces/{own}").status == 409
    for user, job in ((bob, bob_held), (alice, held)):
        assert user.post("/api/v1/jobs/queue/start").json()["job_ids"] == [job]
        output_name(user.wait(job))
    assert bob.delete(f"/api/v1/workspaces/{own}").status == 200


def test_background_work_writes_into_the_folder_of_its_user(signed_in):
    alice = signed_in("alice")
    name = alice.post("/api/v1/e2e/background").json()["name"]
    deadline = time.monotonic() + JOB_BOUND
    while not (folder("alice") / name).is_file():
        assert time.monotonic() < deadline, f"{name} did not appear in alice's folder; queue: {queue_outputs()}"
        time.sleep(0.5)
    assert name not in queue_outputs() and not (folder("bob") / name).exists()
