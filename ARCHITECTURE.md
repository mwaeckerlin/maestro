# Maestro architecture

- **Subject:** the image `mwaeckerlin/maestro`, which runs the [generation studio](#generation-studio) headless on a [GPU](#gpu), as the repository builds and publishes it
- **Audience:** operators who run the image on a [GPU](#gpu) server, developers who change the image
- **Basis:** `Dockerfile`, `app/maestro_serve.py`, `app/maestro-base-path.js`, `bin/upstream-install.py`, `bin/collect-runtime.py`, `docker-compose.yml`, `tests/`, `.github/workflows/docker.yml`, [FEATURES.md](FEATURES.md), [README.md](README.md)
- **Date:** 2026-12-09

## 1. Introduction and Goals

`mwaeckerlin/maestro` runs the [generation studio](#generation-studio) for image, video and music generation as a server container on a [GPU](#gpu). Upstream installs the studio through its [desktop launcher](#desktop-launcher) only; the image runs the same installation steps at build time and starts the studio from environment variables, without a shell, below a path prefix of a [reverse proxy](#reverse-proxy) if needed.

### 1.1 Requirements Overview

The operator comes to generate images, videos and music on his [GPU](#gpu) server, reached through his own [reverse proxy](#reverse-proxy). The path, from [FEATURES.md](FEATURES.md):

![User story](maestro-user-story.svg)

<details>
<summary>PlantUML source</summary>

```plantuml
@startuml maestro-user-story
hide empty description
state "Container started" as started : [[#gpu GPU]], volumes /models,\n/output, /state, port 42003
state "Start refused" as refused : MAESTRO_CONFIG invalid,\nan API key file unreadable or empty,\nor no driver of the [[#gpu GPU]]
state "Engine starting" as starting : health status starting,\nup to 15 minutes
state "Studio open" as studio : / , /classic/, /api/v1/, /docs
state "Model downloaded" as model : first use, kept in /models
state "Result stored" as result : file in /output
[*] --> started : docker run --gpus all
started --> refused
refused --> started : setting corrected
started --> starting
starting --> studio : interface answers at /
studio --> model : task with a new model
model --> result
studio --> result : task with a known model
result --> studio
@enduml
```

</details>

| Feature | Requirement |
| --- | --- |
| F1 | The installation steps of upstream's `install.js` and `torch.js` run at build time; every version comes from the launcher files; `MAESTRO_SOURCE` names the source. |
| F2 | The [final stage](#final-stage) is `mwaeckerlin/ubuntu-scratch`: [headless](#headless), unprivileged, the code read-only. |
| F3 | The runtime of upstream for CUDA 13; the [GPU](#gpu) container toolkit hands device and driver to the container. |
| F4 | The server listens on port 42003. |
| F5 | `/models` holds weights, LoRAs and the cache of the [model hub](#model-hub). |
| F6 | `/output` holds every generated file. |
| F7 | `/state` holds settings, projects and the saved queue; the studio runs from a copy of its app directory there. |
| F8 | `MAESTRO_CONFIG` is merged into `wgp_config.json` at every start. |
| F9 | Behind a [reverse proxy](#reverse-proxy) that strips a prefix the interface works unchanged. |
| F10 | `ffmpeg`, `ffprobe`, `gcc` with the C headers, `git` and `/sbin/ldconfig` as a binary. |
| F11 | Published for `linux/amd64` and `linux/arm64`; on arm64 the pins that exist for x86_64 only are replaced or skipped. |
| F12 | Telemetry is off and the [remote access network](#remote-access) of the launcher does not start. |
| F13 | `HEALTHCHECK`: healthy once `/` answers; start period 15 minutes. |
| F15 | An API key of the studio comes from a file, such as a Docker secret, named by `MAESTRO_<SETTING>_FILE`; `wgp_config.json` is readable for the service user only. |
| F16 | Every new container on the same `/state` starts: `/etc/machine-id` links to `/state/machine-id`, which a start writes where it is missing or empty; where the id changes, Agent Access binds to the new one. |

### 1.2 Quality Goals

| Priority | Goal | Measure |
| --- | --- | --- |
| 1 | Same result as upstream | Every version comes from upstream's launcher files at build time; on amd64 `requirements.txt` installs unchanged. |
| 2 | Security | No shell, no package manager, the service as `somebody`, the code read-only for it, telemetry off. |
| 3 | Operation without the desktop | Configuration by environment variables and volumes, health check without configuration, path prefix behind a [reverse proxy](#reverse-proxy). |
| 4 | Two architectures | amd64 and arm64 from the same `Dockerfile`, without a shared library of another architecture. |

### 1.3 Stakeholders

| Role | Expectation |
| --- | --- |
| Operator | `docker run` or a compose file on a [GPU](#gpu) host, the studio below a path of his [reverse proxy](#reverse-proxy), results in a volume. |
| User of the studio | The interface at `/`, the classic interface at `/classic/`, the API at `/api/v1/`. |
| Maintainer | One build that follows upstream, tests that run without a [GPU](#gpu). |

## 2. Architecture Constraints

| Constraint | Source |
| --- | --- |
| The [build stage](#build-stage) builds on `mwaeckerlin/ubuntu-very-base`, the [final stage](#final-stage) on `mwaeckerlin/ubuntu-scratch`: the wheels of `torch` for the [GPU](#gpu) exist for the GNU C library only. | `Dockerfile`, README |
| No version number stands in the repository; `bin/upstream-install.py` reads them from upstream's launcher files. | `bin/upstream-install.py` |
| The studio needs a [GPU](#gpu) with driver 580 or newer to start; build hosts and runners have none. | README, TESTS.md |
| The studio is under the WanGP Non-Commercial Evaluation License 1.1; the MIT licence of the repository covers only its own files. | README, «Licence» |
| Builds and tests run through the npm scripts; `npm run build` repeats `docker compose build` up to three times. | `package.json` |
| The workflow runs on `master` only. | `.github/workflows/docker.yml` |

## 3. Context and Scope

### 3.1 Business Context

![Business context](maestro-context.svg)

<details>
<summary>PlantUML source</summary>

```plantuml
@startuml maestro-context
skinparam componentStyle rectangle
actor "User" as user
rectangle "mwaeckerlin" {
  component "mwaeckerlin/maestro" as img
}
component "[[#reverse-proxy Reverse proxy]]" as proxy
component "[[#gpu GPU]] with driver\nand container toolkit" as gpu
component "[[#model-hub Model hub]]" as hub
component "[[#source-hosting Source hosting]]\nupstream repository" as src
component "[[#python-package-index Python package index]]" as pypi
user --> proxy : HTTPS, authentication
proxy --> img : HTTP 42003, X-Forwarded-Prefix
img --> gpu : CUDA 13
img --> hub : model download on first use
src --> img : source at build time
pypi --> img : packages at build time
@enduml
```

</details>

| Partner | Exchange |
| --- | --- |
| User | Uses the studio, the classic interface and the API through the [reverse proxy](#reverse-proxy). |
| [Reverse proxy](#reverse-proxy) | Routes a prefix to port 42003, strips it, sends `X-Forwarded-Prefix`, and carries the authentication the studio does not have. |
| [GPU](#gpu) | Driver and device, handed in by the container toolkit through `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`. |
| [Model hub](#model-hub) | Serves model weights the studio downloads the first time a model is used. |
| [Source hosting](#source-hosting) | Serves the upstream repository at build time, `https://github.com/Blizaine/Maestro.git#main` by default; the component `maestro-seedvc` is cloned from the address upstream's `install.js` names. |
| [Python package index](#python-package-index), [PyTorch package index](#pytorch-index), [JavaScript package registry](#javascript-registry) | Serve the packages of the build. |

### 3.2 Technical Context

| Interface | Detail |
| --- | --- |
| HTTP | `0.0.0.0:42003`; `/` interface, `/classic/` classic interface, `/api/v1/…` API, `/docs` API documentation |
| Header | `X-Forwarded-Prefix`, first value, a plain path of letters, digits and `/-._~` |
| Environment | `MAESTRO_CONFIG` (JSON object, default empty), `MAESTRO_LLM_REMOTE_API_KEY_FILE`, `MAESTRO_OPENAI_API_KEY_FILE`, `MAESTRO_ANTHROPIC_API_KEY_FILE`, `MAESTRO_GOOGLE_API_KEY_FILE`, `MAESTRO_CIVITAI_API_KEY_FILE` (path of a key file, default unset), `HF_HOME=/models/huggingface`, `TRITON_CACHE_DIR=/tmp/triton`, `HF_HUB_DISABLE_TELEMETRY=1`, `GRADIO_ANALYTICS_ENABLED=False`, `DO_NOT_TRACK=1`, `NVIDIA_VISIBLE_DEVICES=all`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` |
| Volumes | `/models`, `/output`, `/state`; `/tmp` without a mount |
| Health | `maestro_serve.py --health`: `GET http://127.0.0.1:42003/` within 10 seconds answers 200 |
| Build argument | `MAESTRO_SOURCE`, default `https://github.com/Blizaine/Maestro.git#main` |

## 4. Solution Strategy

| Decision | Reason | Feature |
| --- | --- | --- |
| `bin/upstream-install.py` runs each step of upstream's `install.js` and `torch.js`, reading versions from `launcher_profile.js`, `torch.js` and `requirements.txt`. | The image follows every upstream release without a version of its own. | F1 |
| `bin/collect-runtime.py` collects the shared libraries of every binary below `/opt/maestro` and the named programs and packages into `/runtime`, and refuses a shell. | The [final stage](#final-stage) receives the runtime closure and nothing else. | F2, F10 |
| `app/maestro_serve.py` replaces the [desktop launcher](#desktop-launcher) as the entry point. | It does what the launcher does: port, settings, directories, without the desktop. | F4 to F9, F12, F15 |
| The studio runs from a copy of its app directory in `/state`. | The studio writes into its own app directory, and the code of the image stays read-only. | F2, F7 |
| A script before the bundle rebases root-absolute URLs, and an ASGI middleware turns `X-Forwarded-Prefix` into `root_path`. | The studio has no setting for a base path. | F9 |
| Native build per architecture, with replacements for the x86_64-only pins on arm64. | The arm64 target is a [GPU](#gpu) system with unified memory. | F11 |

## 5. Building Block View

### 5.1 Stages

![Stages](maestro-blocks.svg)

<details>
<summary>PlantUML source</summary>

```plantuml
@startuml maestro-blocks
skinparam componentStyle rectangle
rectangle "mwaeckerlin" {
  rectangle "mwaeckerlin/ubuntu-very-base" as vb
  rectangle "mwaeckerlin/ubuntu-scratch" as sc
  rectangle "mwaeckerlin/maestro" {
    component "stage build" as build
    component "stage install" as install
    component "final stage" as final
    component "bin/upstream-install.py\nbin/collect-runtime.py" as bin
    component "app/maestro_serve.py\napp/maestro-base-path.js" as app
  }
}
vb --> build : FROM
build --> install : FROM
bin --> build : COPY
app --> install : COPY
sc --> final : FROM
install --> final : /runtime, python, venv, src
@enduml
```

</details>

| Building block | Responsibility |
| --- | --- |
| Stage `build` | Build tools, `curl`, `git`, `python3`, `nodejs`, `npm`, `ffmpeg` and libraries from the [Linux distribution](#linux-distribution); `uv` from the [Python package manager](#python-package-manager) installer; the upstream source from `MAESTRO_SOURCE` with `ADD`; a virtual environment in `/opt/maestro/venv` with upstream's Python version in `/opt/maestro/python`. |
| Stage `install` | `requirements`, `onnxruntime-gpu`, `hf-xet` and `pip`, `torch`, `aarch64-extras`, both optional kernel installers, `seedvc` without its `.git`, `foreign-libraries`; the interface built with `npm ci` and `npx vite build --base=./`, with `maestro-base-path.js` loaded first in `index.html`; `maestro_serve.py` added and the app compiled; the runtime closure in `/runtime`, `ldconfig` as a binary, `/runtime/tmp` with mode 1777, the link `/runtime/etc/machine-id` to `/state/machine-id`, and `/volumes/models`, `/volumes/output`, `/volumes/state`. |
| [Final stage](#final-stage) | `mwaeckerlin/ubuntu-scratch` with `/runtime`, `/opt/maestro/python`, `/opt/maestro/venv` and `/opt/maestro/src` owned by root, the three volume directories owned by `somebody`, `EXPOSE 42003`, `VOLUME`, `HEALTHCHECK`, `WORKDIR /state` and the entry point `maestro_serve.py`. |
| `bin/upstream-install.py` | One subcommand per installation step: `python-version`, `pytorch-index`, `requirements`, `onnxruntime-gpu`, `aarch64-extras`, `torch`, `seedvc`, `optional-kernels`, `foreign-libraries`. |
| `bin/collect-runtime.py` | Copies binaries, their shared libraries, named files and the files of named packages into one directory. |
| `app/maestro_serve.py` | The launcher of 6.1 and the health check of 6.3. |
| `app/maestro-base-path.js` | Loaded before the bundle; puts the prefix of the page address in front of every root-absolute URL the page requests. |

### 5.2 Runtime Content

`/opt/maestro/src` holds the upstream source with `app/`, the built interface in `ui/dist` and `requirements-installed.txt`, the list the build installed. `/opt/maestro/venv` holds the Python packages, among them `torch`, `triton`, `onnxruntime-gpu`, `gradio` and `uvicorn`. The runtime closure adds `ffmpeg` and `ffprobe` for the media pipeline, `git` for plugin installation, `gcc` with assembler, linker and the C library headers for the kernel launchers `triton` compiles on first use, and `/sbin/ldconfig`, which `triton` and `ctypes` run to find `libcuda`.

## 6. Runtime View

### 6.1 Start

![Start](maestro-start.svg)

<details>
<summary>PlantUML source</summary>

```plantuml
@startuml maestro-start
participant "[[#container-engine Container engine]]" as eng
participant "maestro_serve.py" as serve
database "/state" as state
database "/models, /output" as vols
participant "engine of the studio\n(launch.py, wgp)" as studio
eng -> serve : start as somebody in /state
serve -> serve : SERVER_NAME=0.0.0.0, SERVER_PORT=42003
serve -> state : copy app/ from the image,\nlink the rest
alt /etc/machine-id gives no id
  serve -> state : write machine-id, mode 0644
end
alt the id differs from machine-id.bound
  serve -> state : remove the Agent Access binding\nof the earlier id, record the id
end
serve -> vols : link ckpts, loras, outputs
alt MAESTRO_CONFIG or a key file set
  serve -> studio : import wgp once,\nif wgp_config.json is missing
  serve -> state : merge MAESTRO_CONFIG, then the keys,\ninto wgp_config.json, mode 0600
end
serve -> studio : run launch.py from the copy
studio -> studio : import the engine,\nmount API, classic, interface
serve -> serve : uvicorn on 0.0.0.0:42003\nbehind ForwardedPrefix
@enduml
```

</details>

The copy replaces every code file of the image in `/state/app` and keeps what the studio wrote there; a file the image ships read-only is removed before it is copied again. Where `/etc/machine-id` gives no id or an empty one, the launcher writes a random id of 32 hexadecimal digits and a newline to `/state/machine-id`; an id the studio reads stays. The studio reads it through `/etc/machine-id` and binds its Agent Access settings to it in `settings/agent-access/runtime.json`. `/state/machine-id.bound` holds the id of the last start; where the id now differs, the launcher first removes `installation_binding` from `runtime.json`: that binding came from an earlier identity (the hostname and the MAC address of an earlier container, or an id the deployment no longer mounts), and the studio writes the binding of the current id itself. The content of each key file, without surrounding whitespace, becomes `services.<setting>` after the merge of `MAESTRO_CONFIG`, so the file wins. `wgp_config.json` is replaced in one step with mode 0600, and every start sets that mode again. Invalid JSON in `MAESTRO_CONFIG`, a value that is no object, a key file that is missing, unreadable or empty, a `/state` that is not writable, or a directory where a link belongs ends the start with `[maestro-serve] configuration error: …`; a message about a key file names the variable and the path, never the content. Without the driver of the [GPU](#gpu) the import of the engine ends the start with «Found no NVIDIA driver».

### 6.2 Request Below a Prefix

![Request below a prefix](maestro-prefix.svg)

<details>
<summary>PlantUML source</summary>

```plantuml
@startuml maestro-prefix
participant "Browser" as browser
participant "[[#reverse-proxy Reverse proxy]]" as proxy
participant "ForwardedPrefix" as mw
participant "studio" as app
browser -> proxy : GET /spark-4d3f/maestro/api/v1/…
proxy -> mw : GET /api/v1/…\nX-Forwarded-Prefix: /spark-4d3f/maestro
mw -> app : path and root_path with the prefix
app --> mw : answer, Location /classic/
mw --> proxy : Location /spark-4d3f/maestro/classic/
proxy --> browser : answer
@enduml
```

</details>

In the browser `maestro-base-path.js` takes the prefix from the address the page was loaded from and rewrites `fetch`, element `src` and `href`, `window.open` and the service worker registration. Foreign, protocol-relative, relative, data and already prefixed URLs stay unchanged. Served at the root, nothing changes.

### 6.3 Health Check

Every 30 seconds the [container engine](#container-engine) runs `maestro_serve.py --health`, which requests `/` on `127.0.0.1:42003` with a timeout of 10 seconds and exits 0 on status 200. The studio mounts `/` as the last step of its start, so the status stays `starting` while the engine imports, for a start period of 900 seconds; three failures after it mark the container unhealthy.

## 7. Deployment View

### 7.1 Build and Publication

Architecture tags include the GitHub run ID: `latest-run<run-id>-amd64` and `latest-run<run-id>-arm64`. Other image variants use the same pattern. These staging tags remain in the registry after publication; the published runtime tags keep their existing names.

![Build and publication](maestro-publish.svg)

<details>
<summary>PlantUML source</summary>

```plantuml
@startuml maestro-publish
left to right direction
node "CI service" [[#ci-service]] {
  node "runner amd64" as amd
  node "runner arm64" as arm
  node "job deploy" as deploy
}
node "[[#image-registry Image registry]]" as reg
amd --> reg : push latest-run<run-id>-amd64
arm --> reg : push latest-run<run-id>-arm64
deploy --> reg : join into all tags
@enduml
```

</details>

`.github/workflows/docker.yml` calls the shared workflow `mwaeckerlin/scratch/.github/workflows/docker-image.yml@master` with the architectures amd64 and arm64 and `free-disk: true`, on every push to `master`, every hour at minute 17 and on a manual start. The hourly run builds when upstream, a base image or a download changed or the published image is a week old. A native runner per architecture removes the preinstalled software of the runner, builds, runs `npm test` and pushes under the architecture tag; the job `deploy` joins both. The published tags are `latest`, `<YYYYMMDD>`, `<version>` from `package.json` and `<version>-<YYYYMMDD>`. The token comes from the secret `DOCKERHUB_TOKEN`.

### 7.2 Operation

![Operation](maestro-deploy.svg)

<details>
<summary>PlantUML source</summary>

```plantuml
@startuml maestro-deploy
node "[[#gpu GPU]] host" {
  component "[[#reverse-proxy Reverse proxy]]\nwith authentication" as proxy
  node "[[#container-engine Container engine]] with the\n[[#gpu GPU]] container toolkit" {
    node "container mwaeckerlin/maestro" as c
    database "volume models" as models
    database "volume output" as output
    database "volume state" as st
  }
}
proxy --> c : 42003
c --> models : /models
c --> output : /output
c --> st : /state
@enduml
```

</details>

`docker-compose.yml` maps port 42003, mounts the volumes `models`, `output` and `state`, and reserves every [GPU](#gpu) with the driver `nvidia`. Under a [container orchestrator](#container-orchestrator), which has no `--gpus`, the [GPU](#gpu) node sets the default runtime `nvidia` in its engine configuration. The container runs as `somebody`, uid 100, gid 1000, member of `shared-access` (gid 500); the volumes must be writable for it.

## 8. Cross-cutting Concepts

### 8.1 Security

- The image is [headless](#headless); `gcc`, `git` and the Python runtime are the programs it carries, and none of them is a shell.
- The service runs as `somebody`; `/opt/maestro` belongs to root and is read-only for it.
- The studio has no authentication; every path, `/`, `/classic/`, `/api/` and `/docs`, belongs behind the authentication of the [reverse proxy](#reverse-proxy).
- A prefix header that is no plain path is ignored.
- An API key comes from a file the deployment mounts, such as a Docker secret, so it stands neither in the environment nor in the deployment; the launcher prints the setting it applied, never the key, and `wgp_config.json` has mode 0600.
- The studio refuses Agent Access settings bound to another machine id. `/state` carries the machine id, so a copy of `/state` is the same installation for the studio; a deployment that binds the settings to its host mounts the host's `/etc/machine-id`. The launcher removes the binding whenever the id the studio reads differs from the id of the last start in `/state/machine-id.bound`: on a `/state` of a version before 1.0.26, whose binding came from a container that no longer exists, when a deployment starts to mount the host's id, and when an empty id file got a new id. Limitation: the state directory is the installation, so the settings are never tied to one machine; a copy of `/state` on another machine, or a `/state` that hosts with their own mounted ids share, gets a new binding at every start with a different id.

### 8.2 Privacy

The telemetry of the [model hub](#model-hub) client and of `gradio` is off, and the route of the [remote access network](#remote-access) that the [desktop launcher](#desktop-launcher) refreshes at every start is not started. The studio prints the prompt of every task to standard output without a switch; a logging driver that writes nothing locally keeps prompts off the disk. `/state` holds the saved queue, which contains prompts.

### 8.3 Build Robustness

`UV_HTTP_TIMEOUT=600`, `UV_HTTP_RETRIES=10` and `UV_CONCURRENT_DOWNLOADS=2` make a slow package feed slow instead of fatal. The `uv` and `npm` caches are cache mounts of the [container engine](#container-engine). `npm run build` starts over up to three times, because a failed lookup or download ends the build while the finished steps stay cached.

### 8.4 Tests

`npm test` runs, none of them with a [GPU](#gpu): `tests/docs-contract.sh`; `tests/image-contract.sh` (no `sh`, `bash`, `busybox`, `perl`); `tests/runtime/check_runtime.py` inside the image (Python and `torch` builds of upstream, every requirement installed and importable, the programs, the launcher, no library of another architecture); `tests/run-start.sh`, the `docker run` of the README up to «Found no NVIDIA driver»; and `tests/e2e/`, the interface of the image behind a [reverse proxy](#reverse-proxy) with a stripped prefix, driven by a browser against a harness that serves the real interface. The running server is not measured.

## 9. Architecture Decisions

| Decision | Alternatives | Reason |
| --- | --- | --- |
| Base `mwaeckerlin/ubuntu-scratch` | `mwaeckerlin/scratch` on musl | The wheels of `torch` for the [GPU](#gpu) exist for the GNU C library only. |
| Versions read from upstream's launcher files | Versions pinned in the repository | The image follows each upstream release. |
| `gcc` and the C headers in the runtime | Without a compiler | `triton` compiles a C launcher for every kernel on first use. |
| `ldconfig.real` installed as `/sbin/ldconfig` | The shell wrapper of the [Linux distribution](#linux-distribution) | The wrapper cannot run without a shell. |
| App directory copied to `/state` at every start | Writable code in the image | The code stays read-only and an updated image brings its own version. |
| Machine id in `/state/machine-id`, linked from `/etc/machine-id` | The host's id mounted by every deployment; one fixed id in the image | Every deployment restarts without a setting of its own, and every installation has its own id. |
| Base path in a browser script and an ASGI middleware | A patch of the studio | The upstream source stays unchanged. |
| arm64 replacements: `onnxruntime-gpu` latest, `decord2`, `gstaichi`, `torchcodec` from the [PyTorch package index](#pytorch-index) with `nvidia-npp` | Leave arm64 out | The arm64 [GPU](#gpu) system needs them; four upstream pins exist for x86_64 only. |

## 10. Quality Requirements

### 10.1 Quality Scenarios

| Scenario | Expected result | Test |
| --- | --- | --- |
| The image is started without a [GPU](#gpu) as the README shows. | The start passes the volumes, `MAESTRO_CONFIG` and the engine import and ends with «Found no NVIDIA driver». | `tests/run-start.sh` › stops_only_at_the_missing_gpu |
| `MAESTRO_CONFIG` is a JSON array. | The start stops and names the variable. | `tests/runtime/check_runtime.py` › launcher_rejects_invalid_maestro_config |
| `MAESTRO_ANTHROPIC_API_KEY_FILE` names a missing, empty or unreadable file. | The start stops and names the variable and the path, never the content. | `tests/runtime/check_runtime.py` › launcher_rejects_missing_empty_or_unreadable_api_key_file |
| A second container starts on the same `/state`. | It finds the copy the first one wrote. | `tests/run-start.sh` › state_survives_a_new_container |
| A new container starts on a `/state` whose Agent Access settings an earlier container bound. | The studio accepts the settings with the machine id of `/state`. | `tests/runtime/check_runtime.py` › launcher_rebinds_agent_access_of_an_earlier_container |
| A deployment starts to mount the host's machine id on a `/state` with an earlier binding, or the id file is empty. | The studio accepts the settings with the id it reads now. | `tests/runtime/check_runtime.py` › launcher_rebinds_agent_access_when_the_machine_id_changes |
| The interface is loaded below `/spark-test/maestro`. | Every request of the page stays below the prefix. | `tests/e2e/test_base_path.py` › test_interface_mounts_below_prefix |
| A prefix header carries a scheme or markup. | It is ignored. | `tests/e2e/test_base_path.py` › test_invalid_forwarded_prefix_is_ignored |
| The arm64 image is inspected. | No shared library of another architecture. | `tests/runtime/check_runtime.py` › no_shared_library_of_another_architecture |
| A shell is started as entry point. | The start fails for `sh`, `bash`, `busybox` and `perl`. | `tests/image-contract.sh` |

[TESTS.md](TESTS.md) lists every test with its feature.

## 11. Risks and Technical Debt

| Risk | Consequence | State |
| --- | --- | --- |
| The running server is never measured. | A failure after the check for the [GPU](#gpu) shows only on a host that has one. | No build host or runner has a [GPU](#gpu); stated in TESTS.md. |
| The source follows the branch `main` of upstream. | Every upstream commit reaches the next build, including a breaking one. | Intended; `MAESTRO_SOURCE` names another branch. |
| Licence of the studio | Hosting it for paying customers, or as a service end users invoke, needs a commercial licence of the WanGP licensor. | Stated in the README. |
| No authentication in the studio | Whoever reaches port 42003 uses the studio. | The README requires the authentication of the [reverse proxy](#reverse-proxy). |
| Prompts in the log and in `/state` | Prompts reach the disk of the host. | The README names the logging driver `none`. |
| `xformers`, `lightx2v_kernel`, `nunchaku` and the optional attention and GGUF kernels are absent on arm64. | The studio uses other attention modes and dequantises GGUF models without those kernels. | Named in the build log and in the README. |
| Two build warnings of upstream's interface | The bundle exceeds 500kB, and one module is imported dynamically and statically. | They come from the unchanged upstream source. |

## 12. Glossary

### 12.1 Terms

| Term | Definition |
| --- | --- |
| <a id="build-stage"></a>Build stage | A stage of a multi-stage `Dockerfile` that compiles or installs and is not shipped. |
| <a id="final-stage"></a>Final stage | The last stage of a multi-stage `Dockerfile`, the one the image consists of. |
| <a id="headless"></a>Headless | Runtime without a shell, busybox, perl or package manager; the studio's Python runtime is the only interpreter. |

### 12.2 Logical Designations

<table>
<tr><th>Logical designation</th><th>Description</th><th>Company in the UK</th><th>Company in Switzerland</th></tr>
<tr><td><a id="generation-studio"></a>Generation studio</td><td>The application the image runs, Maestro, on the WanGP pipeline</td><td colspan="2">Blizaine (upstream maintainer)</td></tr>
<tr><td><a id="desktop-launcher"></a>Desktop launcher</td><td>The launcher upstream installs and starts the studio with, Pinokio, with its scripts <code>install.js</code> and <code>torch.js</code></td><td colspan="2">Pinokio project</td></tr>
<tr><td><a id="gpu"></a>GPU</td><td>The graphics processor with driver 580 or newer and the container toolkit; NVIDIA GPU with CUDA 13, NVIDIA GB10 on arm64, NVIDIA container toolkit</td><td colspan="2">NVIDIA Corporation</td></tr>
<tr><td><a id="model-hub"></a>Model hub</td><td>Serves model weights on first use, cached in <code>HF_HOME</code>; Hugging Face Hub</td><td colspan="2">Hugging Face, Inc.</td></tr>
<tr><td><a id="source-hosting"></a>Source hosting</td><td>Hosts the upstream repository; GitHub</td><td colspan="2">GitHub, Inc.</td></tr>
<tr><td><a id="python-package-index"></a>Python package index</td><td>Serves the packages of <code>requirements.txt</code>; PyPI</td><td colspan="2">Python Software Foundation</td></tr>
<tr><td><a id="pytorch-index"></a>PyTorch package index</td><td>Serves the CUDA 13 builds of <code>torch</code> and <code>torchcodec</code></td><td colspan="2">PyTorch Foundation</td></tr>
<tr><td><a id="javascript-registry"></a>JavaScript package registry</td><td>Serves the packages of <code>npm ci</code> for the interface; npm registry</td><td colspan="2">npm, Inc.</td></tr>
<tr><td><a id="python-package-manager"></a>Python package manager</td><td>Creates the environment and installs the packages; <code>uv</code>, installed from astral.sh</td><td colspan="2">Astral Software Inc.</td></tr>
<tr><td><a id="linux-distribution"></a>Linux distribution</td><td>Build tools, <code>ffmpeg</code>, <code>git</code>, <code>gcc</code> and the GNU C library of the runtime; Ubuntu</td><td colspan="2">Canonical Ltd.</td></tr>
<tr><td><a id="reverse-proxy"></a>Reverse proxy</td><td>Routes and strips the path prefix and authenticates; Traefik in the README example and in the test stack</td><td colspan="2">Traefik Labs</td></tr>
<tr><td><a id="remote-access"></a>Remote access network</td><td>The route the desktop launcher refreshes at every start; Tailscale</td><td colspan="2">Tailscale Inc.</td></tr>
<tr><td><a id="container-engine"></a>Container engine</td><td>Builds and runs the image, runs the health check; Docker Engine with BuildKit and Docker Compose</td><td colspan="2">Docker, Inc.</td></tr>
<tr><td><a id="container-orchestrator"></a>Container orchestrator</td><td>Runs the image as a service over several hosts; Docker Swarm</td><td colspan="2">Docker, Inc.</td></tr>
<tr><td><a id="image-registry"></a>Image registry</td><td>Receives the published image; Docker Hub</td><td colspan="2">Docker, Inc.</td></tr>
<tr><td><a id="ci-service"></a>CI service</td><td>Builds and tests on native amd64 and arm64 runners; GitHub Actions</td><td colspan="2">GitHub, Inc.</td></tr>
</table>
