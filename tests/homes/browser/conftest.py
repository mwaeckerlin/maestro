"""Shared settings of the per-user homes suite: addresses, readiness, sign-in.

The browser reaches Traefik as http://maestro:8080 and Authentik as
http://authentik:9000 over the network front and signs in through Authentik's
login flow, to which the outpost behind Traefik sends it. Over the network
direct it reaches Maestro without a proxy, from an address Maestro does not
trust; over the network agent it reaches Maestro from the subnet that
MAESTRO_NETWORK_USERS gives to alice. The named volume of the homes is mounted
read-only at /home, so a test reads where Maestro wrote; the tests run as uid
2000 with the group 500, so they read through the ACL of group 500.
"""
import os
import re
import struct
import time
from pathlib import Path

import pytest
import requests
from playwright.sync_api import expect, sync_playwright

MAESTRO = "http://maestro:8080"
AUTHENTIK = "http://authentik:9000"
DIRECT = "http://homes-direct:42003"
AGENT = "http://homes-agent:42003"
USER_PASSWORD = os.environ["HOMES_USER_PASSWORD"]
HOMES = Path("/home")
SUBDIR = Path(os.environ["MAESTRO_HOME_SUBDIR"])
# Authentik migrates its database at the first start and the outpost loads its
# provider after it; on a loaded machine that takes minutes
STARTUP_BOUND = 900
# a generation of the harness writes one PNG; the bound covers a loaded machine
JOB_BOUND = 60
REDIRECTS = (302, 307)
AT_AUTHENTIK = re.compile("^" + re.escape(AUTHENTIK) + "/")
BACK_AT_MAESTRO = re.compile("^" + re.escape(MAESTRO) + "/(?!outpost\\.goauthentik\\.io/)")


def folder(user):
    return HOMES / user / SUBDIR


def state(user):
    """the folder of a user's uploads, settings and drafts in his Maestro folder"""
    return folder(user) / ".maestro"


# the tags of the entries of a POSIX ACL in its extended attribute
ACL_GROUP, ACL_MASK, ACL_OTHER = 0x08, 0x10, 0x20


def acl(path, default=False):
    """{(tag, id): permissions} of the access or default ACL of path, from its extended attribute"""
    data = os.getxattr(path, "system.posix_acl_default" if default else "system.posix_acl_access")
    assert struct.unpack_from("<I", data)[0] == 2, f"{path}: unknown ACL version"
    entries = {}
    for offset in range(4, len(data), 8):
        tag, permissions, identity = struct.unpack_from("<HHI", data, offset)
        entries[(tag, identity if tag == ACL_GROUP else None)] = permissions
    return entries


def wait_for(name, probe, deadline):
    """until probe() returns True; the services announce no readiness event, so
    the probe runs again every two seconds"""
    last = None
    while time.time() < deadline:
        try:
            outcome = probe()
            if outcome is True:
                return
            last = outcome
        except requests.RequestException as error:
            last = error
        time.sleep(2)
    raise TimeoutError(f"{name} was not ready within {STARTUP_BOUND}s: {last}")


def outpost_sends_to_the_sign_in():
    response = requests.get(f"{MAESTRO}/", allow_redirects=False, timeout=30)
    return True if response.status_code in REDIRECTS else f"status {response.status_code}"


@pytest.fixture(scope="session", autouse=True)
def stack_ready():
    deadline = time.time() + STARTUP_BOUND
    wait_for("Authentik", lambda: requests.get(f"{AUTHENTIK}/-/health/ready/", timeout=10).ok or "not ready", deadline)
    wait_for("Maestro", lambda: requests.get(f"{DIRECT}/", timeout=10).status_code in (200, 403) or "no answer", deadline)
    wait_for("the outpost behind Traefik", outpost_sends_to_the_sign_in, deadline)


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as driver:
        engine = driver.chromium.launch()
        yield engine
        engine.close()


class User:
    """A browser context of one user, signed in through Authentik; request is
    the API client of that context, which sends its session cookie"""

    def __init__(self, browser, username, headers=None):
        self.username = username
        options = {"extra_http_headers": headers} if headers else {}
        self.context = browser.new_context(**options)
        self.page = self.context.new_page()
        # an Authentik page renders its flow with several API calls
        self.page.set_default_timeout(60_000)
        self.request = self.context.request

    def sign_in(self):
        self.page.goto(f"{MAESTRO}/")
        expect(self.page).to_have_url(AT_AUTHENTIK)
        uid = self.page.locator('input[name="uidField"]')
        uid.fill(self.username)
        uid.press("Enter")
        password = self.page.locator('ak-stage-password input[type="password"]')
        password.fill(USER_PASSWORD)
        password.press("Enter")
        self.page.wait_for_url(BACK_AT_MAESTRO)
        return self

    def get(self, path, **options):
        return self.request.get(f"{MAESTRO}{path}", **options)

    def post(self, path, **options):
        return self.request.post(f"{MAESTRO}{path}", **options)

    def put(self, path, **options):
        return self.request.put(f"{MAESTRO}{path}", **options)

    def delete(self, path, **options):
        return self.request.delete(f"{MAESTRO}{path}", **options)

    def generate(self, prompt):
        """queue a job, wait until it ended, and return its status"""
        return self.wait(self.submit(prompt))

    def submit(self, prompt, hold=False):
        """queue or hold a job; returns its id"""
        response = self.post("/api/v1/generate", data={"prompt": prompt, "hold": hold})
        assert response.status == 200, f"{self.username}: generate answered {response.status}: {response.text()}"
        return response.json()["job_id"]

    def upload(self, content, reuse=False):
        """upload a PNG as the interface does; returns the answer"""
        response = self.post("/api/v1/upload", params={"reuse_identical": "true"} if reuse else None,
                             multipart={"file": {"name": "picture.png", "mimeType": "image/png", "buffer": content}})
        assert response.status == 200, f"{self.username}: upload answered {response.status}: {response.text()}"
        return response.json()

    def wait(self, job_id):
        deadline = time.monotonic() + JOB_BOUND
        while True:
            response = self.get(f"/api/v1/status/{job_id}")
            assert response.status == 200, f"{self.username}: status of {job_id} answered {response.status}"
            status = response.json()
            if status["status"] in ("completed", "failed", "cancelled"):
                return status
            assert time.monotonic() < deadline, f"job {job_id} did not end within {JOB_BOUND}s: {status}"
            time.sleep(0.5)

    def close(self):
        self.context.close()


@pytest.fixture
def signed_in(browser):
    opened = []

    def sign_in(username, headers=None):
        user = User(browser, username, headers).sign_in()
        opened.append(user)
        return user

    yield sign_in
    for user in opened:
        user.close()
