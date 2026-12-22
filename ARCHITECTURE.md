# Maestro architecture

- **Subject:** the image `mwaeckerlin/maestro`, which runs the [generation studio](#generation-studio) headless on a [GPU](#gpu), as the repository builds and publishes it
- **Audience:** operators who run the image on a [GPU](#gpu) server, developers who change the image
- **Basis:** `Dockerfile`, `app/maestro_serve.py`, `app/maestro-base-path.js`, `app/maestro_off_loop.py`, `app/maestro_llm_timeout.py`, `app/maestro_gpu_stats.py`, `app/maestro_model_gate.py`, `app/maestro_song_writer.py`, `app/maestro_enhancer.py`, `app/maestro_model_files.py`, `app/maestro_resume.py`, `app/maestro_users.py`, `app/maestro_routes.py`, `patch/ui/`, `bin/upstream-install.py`, `bin/upstream-patch.py`, `bin/collect-runtime.py`, `bin/landlock-exec.c`, `docker-compose.yml`, `tests/`, `.github/workflows/docker.yml`, [FEATURES.md](FEATURES.md), [README.md](README.md)
- **Date:** 2026-12-11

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
| F13 | `HEALTHCHECK`: healthy once the server answers `/maestro-health` on its event loop; start period 15 minutes. |
| F15 | An API key of the studio comes from a file, such as a Docker secret, named by `MAESTRO_<SETTING>_FILE`; `wgp_config.json` is readable for the service user only. |
| F16 | Every new container on the same `/state` starts: `/etc/machine-id` links to `/state/machine-id`, which a start writes where it is missing or empty; where the id changes, Agent Access binds to the new one. |
| F17 | Write Song and the Director's music track ask for Max tokens for thinking and song together; the user chooses language model, thinking level and Max tokens, default `services.song_writer_max_tokens` or 12288; a song that does not come back ends with a code, a sentence and its figures. |
| F18 | Every synchronous call of an async function of the API that loads, calls or unloads the language model, and both song writers, run in a worker thread of a pool of `MAESTRO_LLM_THREADS` threads, default 8, beside the event loop of the server and beside the other calls; upstream's `_interactive_enhancement_slot` handlers and its own `asyncio.to_thread` calls keep asyncio's default pool, while the prompt enhancement inside them runs its check and its requests in the pool; a load of another local model and an unload of the local model wait for the running generations. |
| F19 | The download in Settings › Enabled Models fetches the files of the family handler of a model without checkpoint URLs, such as chatterbox, and names the files still missing afterwards. |
| F20 | The prompt enhancement asks for Max tokens for thinking and prompt together; the user chooses language model, thinking level and Max tokens, default `services.enhance_max_tokens` or 8192; an empty or cut prompt ends with 502 `enhance.empty` or 422 `enhance.truncated`, and the interface keeps the prompt and shows the sentence. |
| F22 | Every request of `llm_service` to the language model waits `services.llm_timeout_seconds`, read at the start, default 600, for its answer, and the local llama-server gets it as its `--timeout`; an invalid value stops the start with the name of the setting. |
| F23 | The SYSTEM panel shows the GPU where NVML refuses one of its values, as the memory of the NVIDIA GB10, with its utilisation, temperature, power and the memory CUDA or the system reports. |
| F24 | At the start of the server, the Studio jobs upstream recovers held because Maestro stopped while they were queued or running continue in the order of submission, each as its user; a job held by its user stays held, and a job with more stops during its run than `MAESTRO_RESUME_LIMIT`, default 3, stays held. Every Studio generation job is kept in the archive with all its parameters while it is held, queued or running. |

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
| Environment | `MAESTRO_CONFIG` (JSON object, default empty), `MAESTRO_LLM_REMOTE_API_KEY_FILE`, `MAESTRO_OPENAI_API_KEY_FILE`, `MAESTRO_ANTHROPIC_API_KEY_FILE`, `MAESTRO_GOOGLE_API_KEY_FILE`, `MAESTRO_CIVITAI_API_KEY_FILE` (path of a key file, default unset), `HOME=/opt/maestro/home` and `RUN_HOME=/opt/maestro/home` (owned by the user Maestro runs as, outside `/home`, where the per-user homes are mounted), `HF_HOME=/models/huggingface`, `TRITON_CACHE_DIR=/opt/maestro/home/.triton/cache` and `TORCHINDUCTOR_CACHE_DIR=/opt/maestro/home/.cache/torchinductor` (compiled code Maestro's process loads, which a program of a user reads and does not change), `HF_HUB_DISABLE_TELEMETRY=1`, `GRADIO_ANALYTICS_ENABLED=False`, `DO_NOT_TRACK=1`, `NVIDIA_VISIBLE_DEVICES=all`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` |
| Volumes | `/models`, `/output`, `/state`; `/tmp` without a mount |
| Health | `/usr/local/bin/maestro-health`: `GET http://127.0.0.1:42003/maestro-health` within 10 seconds answers 200; `maestro_serve.py --health` asks the same path |
| Build argument | `MAESTRO_SOURCE`, default `https://github.com/Blizaine/Maestro.git#main` |
| Studio setting | `services.song_writer_max_tokens` in `wgp_config.json` or `MAESTRO_CONFIG`, a whole number of at least 1, default 12288; `services.enhance_max_tokens` the same, default 8192 |
| Song writer | `POST /api/v1/llm/write-song` and `POST /api/v1/director/generate-music` with `llm_model`, `reasoning`, `max_tokens` beside upstream's fields; `GET /api/v1/llm/write-song/options`; the remote provider receives `max_tokens` and `reasoning_effort`; a song that does not come back answers with `detail` `code`, `message`, `params` |
| Prompt enhancement | `POST /api/v1/llm/enhance-prompt` with `llm_model`, `reasoning`, `max_tokens` beside upstream's fields; `GET /api/v1/llm/enhance-prompt/options`; the remote provider receives `max_tokens` and `reasoning_effort`; a prompt that does not come back answers with `detail` `code`, `message`, `params`; upstream's 409 with its sentence as `detail` |

## 4. Solution Strategy

| Decision | Reason | Feature |
| --- | --- | --- |
| `bin/upstream-install.py` runs each step of upstream's `install.js` and `torch.js`, reading versions from `launcher_profile.js`, `torch.js` and `requirements.txt`. | The image follows every upstream release without a version of its own. | F1 |
| `bin/collect-runtime.py` collects the shared libraries of every binary below `/opt/maestro` and the named programs and packages into `/runtime`, and refuses a shell. | The [final stage](#final-stage) receives the runtime closure and nothing else. | F2, F10 |
| `app/maestro_serve.py` replaces the [desktop launcher](#desktop-launcher) as the entry point. | It does what the launcher does: port, settings, directories, without the desktop. | F4 to F9, F12, F15 |
| The studio runs from a copy of its app directory in `/state`. | The studio writes into its own app directory, and the code of the image stays read-only. | F2, F7 |
| A script before the bundle rebases root-absolute URLs, and an ASGI middleware turns `X-Forwarded-Prefix` into `root_path`. | The studio has no setting for a base path. | F9 |
| Native build per architecture, with replacements for the x86_64-only pins on arm64. | The arm64 target is a [GPU](#gpu) system with unified memory. | F11 |
| `bin/upstream-patch.py` changes `launch.py`, `services/llm_service.py`, the statistics of the GPU, the Write Song panel, the prompt field and the SYSTEM panel at build time, found in the syntax tree and by exact text; a place that changed stops the build. | The studio has no setting for the model, thinking and limit of the song writer and the prompt enhancement nor for the read timeout of the language model, its async functions call the language model on the event loop, its download in Settings › Enabled Models fetches nothing for a model without checkpoint URLs, its statistics drop every value of the GPU where NVML refuses one, and it holds the Studio jobs it recovers after a restart until a user starts them. | F17, F18, F19, F20, F22, F23, F24 |
| With `MAESTRO_HOMES`, `app/maestro_users.py` puts an ASGI middleware in front of the studio that names the user of each request and keeps the user, his folder and his `.maestro` folder in context variables. Maestro's configuration answers the settings of that user over the defaults of the deployment, the paths upstream builds below its app directory for uploads, outputs, drafts, editor records and thumbnails lie in his folder, jobs, Director pipelines and Director queues run as their owner. Before a request runs, the middleware refuses every route `app/maestro_routes.py` does not list as per-user, ownership-checked, shared-read or shared-write, and every request whose URL, query or body, read as JSON whatever its `Content-Type` and as a form with the parser of the routes, names a path with a `..` segment, in another user's folder, in the queue directory outside the libraries every user reads, among the files Maestro keeps for everybody, in a key file of the deployment or in `/proc`, `/dev` or `/sys`, or a text that starts with a protocol of FFmpeg that opens local files, because native code such as OpenCV, decord or PyAV opens a file without an audit event. As a second layer, an audit hook refuses every file access into another user's folder, into the files Maestro keeps for everybody in the queue directory from any module but the one that keeps them, into the key files and the process environment of the deployment, to a path the request names outside the user's folder, and every write of a user into the app directory outside the files Maestro writes there for every job; a read open is checked again by device and inode, and a write open walks the checked real path without following a link. A request of a user to the language model runs as a reader of the model gate, after his own model is loaded where another user's server or key is. | The studio has no users of its own and keeps these files below one app directory; its routes build their paths there, read the output folder from its settings, and its Agent Access backend records the owner of each job. A context per request and per job, followed into the threads Maestro starts, separates the users without a change to upstream's routes. | F21 |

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
    component "stage static" as static
    component "stage build" as build
    component "stage install" as install
    component "final stage" as final
    component "bin/landlock-exec.c\nbin/maestro-health.c" as csrc
    component "bin/upstream-install.py\nbin/upstream-patch.py\nbin/collect-runtime.py" as bin
    component "app/maestro_serve.py\napp/maestro-base-path.js\napp/maestro_off_loop.py\napp/maestro_model_gate.py\napp/maestro_song_writer.py\napp/maestro_enhancer.py\napp/maestro_model_files.py\napp/maestro_resume.py\napp/maestro_users.py\napp/maestro_routes.py\npatch/ui/" as app
  }
}
vb --> static : FROM
csrc --> static : COPY
static --> install : maestro-landlock-exec,\nmaestro-health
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
| Stage `static` | `build-essential` from the [Linux distribution](#linux-distribution); `bin/landlock-exec.c` compiled statically to `/usr/local/bin/maestro-landlock-exec` and `bin/maestro-health.c` to `/usr/local/bin/maestro-health`, so a change of either rebuilds neither the packages nor the interface. |
| Stage `build` | Build tools, `curl`, `git`, `python3`, `nodejs`, `npm`, `ffmpeg` and libraries from the [Linux distribution](#linux-distribution); `uv` from the [Python package manager](#python-package-manager) installer; the upstream source from `MAESTRO_SOURCE` with `ADD`; a virtual environment in `/opt/maestro/venv` with upstream's Python version in `/opt/maestro/python`. |
| Stage `install` | `requirements`, `onnxruntime-gpu`, `hf-xet` and `pip`, `torch`, `aarch64-extras`, both optional kernel installers, the score packages of YuE2 (`yue2-score`), `seedvc` without its `.git`, `foreign-libraries`, `fonts-dejavu-core`; the interface installed with `npm ci`, the song writer files of `patch/ui/` copied in and `upstream-patch.py ui` applied, checked with `npx tsc -b` and built with `npx vite build --base=./`, with `maestro-base-path.js` loaded first in `index.html`; `maestro_serve.py`, `maestro_off_loop.py`, `maestro_model_gate.py`, `maestro_song_writer.py`, `maestro_enhancer.py`, `maestro_model_files.py`, `maestro_users.py`, `maestro_routes.py`, `maestro_video_decoder.py`, `maestro_llm_timeout.py`, `maestro_gpu_stats.py` and `maestro_resume.py` added, `upstream-patch.py launch`, `upstream-patch.py resume`, `upstream-patch.py llm` and `upstream-patch.py gpu` applied and the app compiled; the two programs of the stage `static`; the runtime closure in `/runtime`, `ldconfig` as a binary, `/runtime/tmp` with mode 1777, the link `/runtime/etc/machine-id` to `/state/machine-id`, and `/volumes/models`, `/volumes/output`, `/volumes/state`. |
| [Final stage](#final-stage) | `mwaeckerlin/ubuntu-scratch` with `/runtime`, `/opt/maestro/python`, `/opt/maestro/venv` and `/opt/maestro/src` owned by root, the three volume directories owned by `somebody`, `EXPOSE 42003`, `VOLUME`, `HEALTHCHECK`, `WORKDIR /state` and the entry point `maestro_serve.py`. |
| `bin/upstream-install.py` | One subcommand per installation step: `python-version`, `pytorch-index`, `requirements`, `onnxruntime-gpu`, `aarch64-extras`, `torch`, `seedvc`, `optional-kernels`, `foreign-libraries`. |
| `bin/collect-runtime.py` | Copies binaries, their shared libraries, named files and the files of named packages into one directory. |
| `bin/upstream-patch.py` | `launch`: every synchronous call that loads, calls or unloads the language model in an async function into a worker thread, the import of `maestro_model_gate`, the song writer and its check, both in a worker thread, in Write Song and the Director's music track, with upstream's load of the model handed to the song writer, the load of `llm_load` and the unload of `llm_unload` through `unless_used` of the gate, the route of the song writer settings, in `_llm_enhance_prompt_payload` the check of the enhancement's choice and `maestro_enhancer.enhancer` in a worker thread with upstream's load handed to it, its error passed on through `_interactive_enhancement_slot`, and the route of its settings, and in `_download_model_files` and `_check_model_downloaded` the files of the family handler for a model without checkpoint URLs and the check that none of them is missing after the download. `resume`: the recovery of the Studio queue archive through `maestro_resume.recover`, the startup handler of `api` that runs `maestro_resume.resume`, and the import of that module, after the check that `StudioJobArchive.recover` of `services/studio_enhancement.py` still holds a queued or running job; in `StudioJobArchive` the jobs `maestro_resume.kept` names saved with all their parameters, removed where `maestro_resume.leaves` names them, and recovered without a prompt enhancement, after the checks that `JobRegistry.__setitem__` of `services/agent_access/jobs.py` still calls `_on_insert`, that `launch.py` registers the archive's `save` once as a terminal listener at its top level, and that every thread of `_run_generation` gets the job id alone. `llm`: the timeout of every request of `services/llm_service.py` to `/v1/chat/completions` or to Anthropic's messages through `maestro_llm_timeout.timeout`, the `--timeout` of the llama-server command through `maestro_llm_timeout.server_timeout`, and the import of that module. `gpu`: `get_live_stats` of `services/live_stats.py` wrapped in `maestro_gpu_stats.every_value`, and the `try` around the NVML queries of `get_system_stats` of `shared/utils/stats.py` replaced with `maestro_gpu_stats.classic`. `ui`: the song writer settings in the Write Song panel, the prompt enhancement settings below the prompt field, the requests of the API client, and in the SYSTEM panel the temperature, the power and the shared memory of the GPU. |
| `app/maestro_serve.py` | The launcher of 6.1, and `HealthProbe`, which answers the health check of 6.3. |
| `bin/maestro-health.c` | The health check of 6.3, linked statically. |
| `app/maestro-base-path.js` | Loaded before the bundle; puts the prefix of the page address in front of every root-absolute URL the page requests. |
| `app/maestro_off_loop.py` | `in_thread` of 6.4: one call in a thread of a pool that serves the calls of the language model only, `MAESTRO_LLM_THREADS` threads, default 8, awaited by the async function that makes it, with the context variables of its caller. |
| `app/maestro_llm_timeout.py` | The read timeout of every request of `llm_service` to the language model: `services.llm_timeout_seconds`, default 600, which the launcher reads from `wgp_config.json` at the start (`configure`), and `timeout`, which gives a request upstream's connect timeout and that read timeout, and `server_timeout`, the `--timeout` of llama-server: those seconds rounded up. The largest value is 2147483 seconds, because Python 3.11 waits on a socket for a C int of milliseconds. |
| `app/maestro_gpu_stats.py` | Every value of GPU 0 for the statistics, each NVML query on its own: utilisation, temperature, power and memory, where NVML refuses the memory CUDA's (`torch.cuda.mem_get_info`, once CUDA runs) or the system's; `every_value` wraps `get_live_stats` and keeps its `vram_*` values at upstream's 0 where NVML refuses the memory, because the performance plan and the interface read them as the memory of the GPU itself; `classic` gives the four values of the classic statistics. |
| `app/maestro_model_gate.py` | The gate of 6.4 around `generate`, `generate_streaming`, `load_model` and `unload_model` of `llm_service`, installed when `launch.py` imports `llm_service`: generations run side by side, a load that changes the model or an unload of the running local model waits for them, an unload without a local server leaves the model to them, `with_model` loads the model and sends the song's request in one call, and `unless_used` turns a load or unload of Settings that would wait on the gate into a 409. |
| `app/maestro_song_writer.py` | The song writer of 6.4: the check of a request's choice, the arguments of `llm_service.generate`, the wrappers of the three `llm_service` functions that build, record and measure a request, the codes of a song that does not come back and the choices of the panel; the check, the choices and the codes of a request the provider does not answer take a `Purpose`, so the prompt enhancement uses them with its own prefix, sentences and settings. |
| `app/maestro_enhancer.py` | The prompt enhancement of 6.4: the check of a request's choice, the wrappers of `generate` and `generate_streaming` of `llm_service` that give each request of the enhancement's thread Max tokens and the thinking level, the codes of a prompt that comes back empty or cut, and the choices of its settings. |
| `app/maestro_model_files.py` | The files the family handler of a model names in `query_model_files`, whether `process_files_def` would fetch none of them (a checkpoint root holds every file of a folder, and the download target holds no incomplete copy of that folder), and the error that names the files still missing after the download. |
| `app/maestro_resume.py` | The restart of the Studio queue: `recover` notes the jobs upstream's `StudioJobArchive.recover` holds because their saved status was queued or running, and whether they had started; `resume`, at the start of the server, releases them in the order of `created_at` and hands them to one thread of upstream's `_run_held_studio_jobs`, counts in `maestro_stops` each stop during a job's run and keeps a job held with more stops than `MAESTRO_RESUME_LIMIT`, and, with per-user homes, a job for which `job_owner` of `maestro_users` finds no user; the wrapped `try_start` of `launch.py` marks a job of the archive as started (`maestro_started`); `keep_jobs` marks every Studio generation job without a prompt enhancement, Director pipeline or editor export as `maestro_kept` and saves it, a held job as `_on_insert` of the job registry adds it and a queued one as `_run_generation` starts. |
| `app/maestro_users.py` | The per-user homes: the settings from the environment, the user of a request from the header of a trusted proxy or the network of a user, `UserScope` with the 403 for every other request, for a missing or linked folder or `.maestro`, for every route `app/maestro_routes.py` does not open and for a path of the request outside the user's folder, the 413 for a body over 32 MiB that is no multipart upload, for too many paths and for too deep a nesting, and `Cache-Control: private` on every answer; `UserConfig`, which gives each user his own settings over the defaults and stores what he changes in his folder; the path mapping of `os.path.join` and `pathlib`, the paths each request names in its URL path, query and body, the audit hook with folder descriptors resolved and `shutil.rmtree` below its checked top, `open` and `os.open` checked again after a read and opened without following a link for a write, threads and pools that keep the user of their start, and the Landlock rule set every program of a user starts under through `/usr/local/bin/maestro-landlock-exec`, with the TCP ports it connects to from ABI 4 on, among them the relay of the user's web clip, which `start_landlock` checks at the start, stopping it where the kernel has an ABI below 3 or the kernel or seccomp refuses it; the compilers of Triton and torch, recognized by the module that starts them, start without the rule set and keep their temporary files in `/maestro-tmp` (`bind_compilers`, `compiler_environment`), as the shared servers do, which `start_landlock` checks lies in no path of `confined_paths`, `MAESTRO_HOMES` or `MAESTRO_QUEUE_DIR` and holds none; and `install`, which binds `launch.py` (workspace and its delete, settings, presets, jobs, the Studio queue start, the ACE Music terms, and the list and cleanup of duplicate models), the keys and the requests of the language model service with Load and the model guide, the model guide a user writes into his folder and the model definition `wgp.get_model_def` and wgp's prompt enhancer give with his guide, the status of the language model for the user who loaded it, the clip sessions of the editor to the user who opened them, with upstream's limit per user, the escape of the editor's titles for `drawtext`, the still of a video character made without a user, SAM's segmentation for videos in the user's folder only, and the Director (pipelines, Finals, one queue in memory per user, and assets) to the user and lifts the limit of the job journal. |
| `patch/ui/` | `songWriter.ts`, the choices of the song writer and the prompt enhancement kept in the browser, and the requests with their errors, and `SongWriterSettings.tsx`, the panel «Song writer» and the group «Prompt enhancement». |

### 5.2 Runtime Content

`/opt/maestro/src` holds the upstream source with `app/`, the built interface in `ui/dist` and `requirements-installed.txt`, the list the build installed. `/opt/maestro/venv` holds the Python packages, among them `torch`, `triton`, `onnxruntime-gpu`, `gradio` and `uvicorn`. The runtime closure adds `ffmpeg` and `ffprobe` for the media pipeline, the font DejaVu Sans of the editor's titles, `maestro-landlock-exec`, which starts a program of a user under his Landlock rule set, `git` for plugin installation, `gcc` with assembler, linker and the C library headers for the kernel launchers `triton` compiles on first use, and `/sbin/ldconfig`, which `triton` and `ctypes` run to find `libcuda`.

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
studio -> studio : startup: run the Studio jobs\nrecovered from /state
@enduml
```

</details>

The copy replaces every code file of the image in `/state/app` and keeps what the studio wrote there; a file the image ships read-only is removed before it is copied again. Where `/etc/machine-id` gives no id or an empty one, the launcher writes a random id of 32 hexadecimal digits and a newline to `/state/machine-id`; an id the studio reads stays. The studio reads it through `/etc/machine-id` and binds its Agent Access settings to it in `settings/agent-access/runtime.json`. `/state/machine-id.bound` holds the id of the last start; where the id now differs, the launcher first removes `installation_binding` from `runtime.json`: that binding came from an earlier identity (the hostname and the MAC address of an earlier container, or an id the deployment no longer mounts), and the studio writes the binding of the current id itself. The content of each key file, without surrounding whitespace, becomes `services.<setting>` after the merge of `MAESTRO_CONFIG`, so the file wins. `wgp_config.json` is replaced in one step with mode 0600, and every start sets that mode again. Invalid JSON in `MAESTRO_CONFIG`, a value that is no object, a key file that is missing, unreadable or empty, a `/state` that is not writable, or a directory where a link belongs ends the start with `[maestro-serve] configuration error: …`; a message about a key file names the variable and the path, never the content. Without the driver of the [GPU](#gpu) the import of the engine ends the start with «Found no NVIDIA driver». An invalid `MAESTRO_RESUME_LIMIT` ends the start before `launch.py` runs. When uvicorn starts the server, the startup handler of `app/maestro_resume.py` releases the Studio jobs upstream recovered held from `settings/studio_queue` because they were queued or running, and runs them as «Start queue» does.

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

Every 30 seconds the [container engine](#container-engine) runs `/usr/local/bin/maestro-health`, a statically linked C program, which requests `/maestro-health` on `127.0.0.1:42003` within 10 seconds for connection, request and answer together and exits 0 on status 200; otherwise it prints the reason and exits 1. `HealthProbe`, the outermost ASGI middleware of `maestro_serve.py`, answers that path for a client on the loopback address on the event loop, without a worker thread or a file. uvicorn listens once `launch.py` has run, so the status stays `starting` while the engine imports, for a start period of 900 seconds; three failures after it mark the container unhealthy. The program loads no interpreter and no shared library, so the memory a generation fills does not delay its start.

### 6.4 Write Song

![Write Song](maestro-write-song.svg)

<details>
<summary>PlantUML source</summary>

```plantuml
@startuml maestro-write-song
participant "Browser" as browser
participant "event loop\nof the server" as loop
participant "pool of the model calls\n(in_thread)" as worker
participant "[[#language-model Language model]]" as llm
browser -> loop : POST /api/v1/llm/write-song\ndescription, llm_model, reasoning, max_tokens
loop -> worker : validate the choice
worker -> llm : /v1/models, for another model\nthan the configured one
alt invalid choice
  worker --> browser : 400 song_writer.invalid_*
end
loop -> worker : writer(choice, load) with upstream's arguments
worker -> worker : load the model,\nafter the running generations\nwhere it replaces the local model
loop another request changed the model, at most 3 attempts
  worker -> worker : load again
end
alt the model changed 3 times
  worker --> browser : 503 song_writer.model_changed
end
worker -> llm : max_tokens, model,\nreasoning_effort where chosen
alt timeout, no connection or HTTP error
  worker --> browser : 504 song_writer.timeout, 502 song_writer.unreachable\nor 502 song_writer.provider_error
else answer
  llm --> worker : answer, finish_reason\nor stop_reason, usage
  alt finish_reason length,\nstop_reason max_tokens
    worker --> browser : 422 song_writer.truncated
  else no [STYLE] or [LYRICS]
    worker --> browser : 502 song_writer.no_sections
  else song complete
    worker --> browser : 200 style, lyrics
  end
end
@enduml
```

</details>

The panel loads `GET /api/v1/llm/write-song/options` and sends the stored choice with every song, as the Director's «Write Song» and music track do. Before upstream loads the model, the song writer checks the choice: a model it does not list (with Remote and OpenAI the configured one and those of the provider's `/v1/models`, asked only when the request names another model; with Local and Anthropic the configured one), an unknown level, a `max_new_tokens` that is no whole number and Max tokens below it answer 400. Max tokens is the limit of the request. An OpenAI-compatible provider receives it as `max_tokens` and the level as `reasoning_effort`, «Off» as `none` and «Model's default» as no field, and the model divides the limit between thinking and song; Local receives upstream's `max_new_tokens` for the song and the rest as thinking budget, with its thinking switch and level; a local model whose registry entry sets `disable_thinking` receives the whole of Max tokens at every level, because `llm_service` drops the thinking budget of such a model. The chosen model goes into this request only; the loaded model stays the configured one, which every other request uses. `llm_service` builds the request, records it and builds its completion figures in three functions, which the song writer wraps for the requests of its own thread: the request and its record carry the chosen model, and the figures give `finish_reason` and the token counts. Anthropic's path builds no figures, so the song writer keeps the answer of `https://api.anthropic.com/v1/messages` for its own thread and reads `stop_reason` and `usage` from it. The check of the choice runs in a thread of the pool, and loading the model and the request run together in one call of a thread of the pool of `app/maestro_off_loop.py`, in Write Song and in the Director's music track, so the event loop answers every other request and other calls of the model run beside the song. The pool serves the calls the patch moves off the event loop only: upstream's Director holds threads of asyncio's default pool for up to two hours while it renders, so a song in that pool could wait for a free thread. The calls upstream hands to `asyncio.to_thread` itself, such as `/api/v1/llm/load`, stay in the default pool. `MAESTRO_LLM_THREADS` sets its size, 8 by default, and the launcher stops on a value that is no whole number of at least 1. Every request of `llm_service` to the model waits `services.llm_timeout_seconds` for its answer, which the launcher reads from `wgp_config.json` before `launch.py` runs and `bin/upstream-patch.py llm` hands to each request and to the llama-server command through `app/maestro_llm_timeout.py`; the browser's request and the server set no time limit of their own, and the WanGP Qwen4 worker sets none either.

`llm_service` keeps one llama-server for the local model, and `load_model` stops it before it starts another model, while `generate` takes no lock. `app/maestro_model_gate.py` therefore wraps the four functions: `generate` and `generate_streaming` enter the gate as readers inside upstream's `keep_loaded`, so any number run side by side and the idle timer does not unload under them; a `load_model` that changes the model generations use (another repository, device or MTP setting, `force_reload`, another provider while the llama-server runs, or a local load that starts the server) and an `unload_model` while the llama-server runs enter as the writer and wait until the readers are done; a waiting writer holds back new readers, so a load is not starved by a queue of songs. A load decides as a reader whether it changes the model and, where it does not, loads as a reader, so no change runs between the decision and the load. A load of the running model passes beside the readers, as does a remote load without a local process that keeps the provider, endpoint and key, with Anthropic also the model, because generations read them when they send; a song writer's OpenAI-compatible request names its own model. A remote load that switches them enters as the writer. An unload without a local process returns at once and unloads nothing while generations use the model: upstream unloads before every job of the GPU, and with a remote provider that unload only empties the model id, so the next request of a running song would fail with «LLM not loaded»; the idle timer unloads the model once it is idle. Every unload outside the idle timer first asks the gate for the writer's place without waiting for readers (`change_unless_used`): the gate finds no reader and makes the unload the writer in one step under its condition, so a song cannot pass its check between that finding and the unload; the condition is released before `unload_model` takes `llm_service._lock`, the order a reader takes them in. Where readers run, an unload of the local server waits for them as the writer, and an unload without one returns. The song writer receives upstream's `_ensure_llm_loaded` as its load and runs it with the request in one call (`with_model`): after the load it takes `keep_loaded` and enters the gate as a reader, checks that the provider, endpoint and key, and with Local and Anthropic the model, are the ones its load asked for, and only then sends the request; where another request unloaded or replaced the model in between, it loads again, and after three attempts it ends with 503 `song_writer.model_changed`. The idle timer calls `unload_model` while it holds `llm_service._lock`, after `keep_loaded` found no reader, and passes the gate, because a reader that waits for that lock would otherwise wait for the gate. With a local model, a job of the GPU therefore waits for the running song at upstream's unload before it uses the GPU, as does a submission that loads another model for its prompt enhancement or unloads after its H3 planning. `/api/v1/llm/load` and `/api/v1/llm/unload` hold upstream's generation lock around their call, so the patch hands their `load_model` and `unload_model` to `unless_used`, which never waits on the gate's condition: where a change runs or waits, or where the call would change the model while readers run (another local model, another remote endpoint, key or provider, an unload of the local server), it answers 409 at once; the load enters the gate before `keep_loaded`, so a change that holds `llm_service._lock` while it starts a server does not hold it up either, and a change it makes is decided and taken as the writer in one step like the unload. `install` stops on a name of `llm_service` the gate reads (`READS`), and `with_model` without named load arguments still requires a loaded model, so an upstream rename stops the build instead of turning a check into a pass. The patch moves the unloads of async functions off the event loop. A request the provider does not answer within `services.llm_timeout_seconds` (default 600), cannot receive or refuses ends with its code; the part of a song written before Max tokens is not returned. The Director's music track runs the same song writer and renders no track when the song fails.

The prompt enhancement uses the same check, choices and request errors through a `Purpose` with the prefix `enhance` and the setting `enhance_max_tokens`, on the settings upstream's `captured_settings` runs it with: where `enhance_llm_model_id` names a model, the local provider with that model and `enhance_llm_device`. Upstream's `llm_service.enhance_prompt` runs several requests, among them the speech writer's and the repairs of a draft, each through the module's `generate`, which calls `generate_streaming` inside `_interactive_enhancement_slot`. `app/maestro_enhancer.py` wraps both functions once; inside an enhancement's thread, each request receives Max tokens in total, or upstream's own total where it is higher and the request names no `max_tokens`, as the interface does while the user enters none; upstream's answer length goes to the answer and the rest as thinking budget at «Model's default» and the levels, the whole of Max tokens at «Off» and for a JSON schema, for which `llm_service` turns thinking off; upstream's `enable_thinking` `False` becomes `None` at «Model's default», because `llm_service` would set the thinking budget to 0, while a remote model, which receives no switch, thinks anyway. A local model keeps upstream's `False` for that task and receives Max tokens for the answer. The request goes to the chosen model where the user chose another one, otherwise to the model upstream loads, which the enhancer of a video model replaces. After `enhance_prompt` returns, the figures of its last request decide: a request stopped at the limit ends in 422 `enhance.truncated`, unless the speech writer returned text, and an empty prompt in 502 `enhance.empty`. Upstream's slot turns every failure into `HTTPException(detail=str(error))`; the patch lets a coded error pass with its headers, and `str()` of its detail is its sentence for the draft history. The load and the requests run in one call of `with_model`, as for a song. The 409 of upstream's guard while a generation uses or waits for the GPU stays as it is; the interface shows it as «Prompt enhancement failed: » with the sentence, and keeps the prompt for every failure.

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
  node "test jobs per architecture" as test
  node "job deploy" as deploy
}
node "[[#image-registry Image registry]]" as reg
amd --> reg : push latest-run<run-id>-amd64
arm --> reg : push latest-run<run-id>-arm64
reg --> test : pull latest-run<run-id>-<arch>
deploy --> reg : join into all tags
@enduml
```

</details>

`.github/workflows/docker.yml` calls the shared workflow `mwaeckerlin/scratch/.github/workflows/docker-image.yml@master` with the architectures amd64 and arm64, `free-disk: true` and the test jobs `npm run test:contracts`, `npm run test:e2e:image:songs:long`, `npm run test:e2e:image:songs:rest`, `npm run test:e2e:image:enhancement` and `npm run test:homes:image`, on every push to `master`, every hour at minute 17 and on a manual start. The hourly run builds when upstream, a base image or a download changed or the published image is a week old. A native runner per architecture removes the preinstalled software of the runner, builds and pushes under the architecture tag. Then one job per architecture and test command pulls that image under the name `mwaeckerlin/maestro` and runs its command: the contracts in one job, the runtime contract on the pulled image as well; the e2e tests of the base path, the SYSTEM panel and the song writer in two jobs, the five longest song writer tests and the rest; those of the prompt enhancement in a fourth; and the per-user homes in a fifth, so that no job runs the whole of `npm test`. The job `deploy` joins both architectures after every test job succeeded. The published tags are `latest`, `<YYYYMMDD>`, `<version>` from `package.json` and `<version>-<YYYYMMDD>`. The token comes from the secret `DOCKERHUB_TOKEN`.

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

`npm test` runs, none of them with a [GPU](#gpu): `tests/docs-contract.sh`; `tests/image-contract.sh` (no `sh`, `bash`, `busybox`, `perl`); `tests/runtime/check_runtime.py` inside the image (Python and `torch` builds of upstream, every requirement installed and importable, the programs, the launcher, no library of another architecture); `tests/run-start.sh`, the `docker run` of the README up to «Found no NVIDIA driver»; and `tests/e2e/`, the interface of the image behind a [reverse proxy](#reverse-proxy) with a stripped prefix, driven by a browser against a harness that serves the real interface and runs both song writers of the image's `launch.py` against LiteLLM with `qwen3:0.6b` on Ollama as [language model](#language-model), which also stops at a small Max tokens, runs past a `services.llm_timeout_seconds` of 1 second and writes beside other requests, and against a fake OpenAI-compatible model for an answer without sections, and shows the SYSTEM panel on a stand-in of NVML that refuses the memory as on the NVIDIA GB10; and `tests/homes/`, the per-user homes behind Traefik with forward auth to a real Authentik outpost, driven by a browser that signs four users in against a harness that serves the gallery, file, delete, job, upload, Settings, preset, workspace, Studio queue, ACE Music terms, draft, editor, Load, checkpoint guide, duplicate list and cleanup, Animate probe and batch Outpaint routes of the image's `launch.py` behind `UserScope`, on homes with the POSIX ACL of the cluster. The running server is not measured.

## 9. Architecture Decisions

| Decision | Alternatives | Reason |
| --- | --- | --- |
| Base `mwaeckerlin/ubuntu-scratch` | `mwaeckerlin/scratch` on musl | The wheels of `torch` for the [GPU](#gpu) exist for the GNU C library only. |
| Versions read from upstream's launcher files | Versions pinned in the repository | The image follows each upstream release. |
| `gcc` and the C headers in the runtime | Without a compiler | `triton` compiles a C launcher for every kernel on first use. |
| `ldconfig.real` installed as `/sbin/ldconfig` | The shell wrapper of the [Linux distribution](#linux-distribution) | The wrapper cannot run without a shell. |
| App directory copied to `/state` at every start | Writable code in the image | The code stays read-only and an updated image brings its own version. |
| Machine id in `/state/machine-id`, linked from `/etc/machine-id` | The host's id mounted by every deployment; one fixed id in the image | Every deployment restarts without a setting of its own, and every installation has its own id. |
| Base path in a browser script and an ASGI middleware | A patch of the studio | The studio needs no change for it. |
| Song writer and model calls patched at build time by `bin/upstream-patch.py` | A fork of the studio; a proxy in front of the API | The image keeps following upstream's `main`; the patch finds its places in the syntax tree and by exact text, and a changed place stops the build with its name. |
| Each synchronous call of the language model in a worker thread, as upstream's `await asyncio.to_thread(...)` | One worker loop for every handler; one lock for whole handlers | One shared worker made a job submission and every other model call wait for a song, and a lock over whole handlers would hold a job submission for the minutes of the Director's music rendering. The song writer keeps the figures of its request per thread, so a call beside it cannot change them; upstream's Director pipeline reads `llm_service`'s figures of the last call, as it already does beside upstream's own threaded calls. |
| These calls and both song writers in a pool of their own, `MAESTRO_LLM_THREADS` threads, default 8 | asyncio's default pool, as `asyncio.to_thread` uses it | Upstream's Director waits in threads of the default pool for up to 7200 seconds while it renders, so a song or a job submission could wait for a free thread there. 8 threads let several songs, prompt plans and image descriptions run at once. |
| Readers and writer gate around `llm_service` (`app/maestro_model_gate.py`): generations as readers, a load that changes the model and an unload of the running local model as the writer, with writer preference | `llm_service._lock` around `generate`; no gate | `_lock` around `generate` would let only one generation run at a time, also with a remote provider. Without a gate, a load of another local model, such as the prompt enhancement with its own model, stopped the llama-server under a running song. The idle timer's unload holds `_lock` and passes the gate, because generations enter the gate inside upstream's `keep_loaded`, which takes that lock. An unload without a local server does not wait and unloads nothing while generations run, so with a remote provider a job of the GPU does not wait for a song and the song keeps its model. The song writer loads and checks the model inside its reader and loads again where it changed, because a load in a call of its own left a gap in which another request could unload the model. An unload finds no reader and becomes the writer in one step, because a reader's check of the readers left a gap in which a song could start. Load and Unload in Settings answer 409 instead of waiting, because they hold upstream's generation lock while they wait. |
| The song writer names its chosen model in its own request | Load the chosen model | The loaded model stays the configured one, so a choice never reaches another request. |
| Max tokens default 12288 | A limit of millions of tokens | The studio waits `services.llm_timeout_seconds`, 600 seconds by default, for an answer; at 784 tokens in 31 seconds, 12288 tokens take about 490 seconds. |
| Read timeout of the language model as the setting `services.llm_timeout_seconds`, read once at the start, default 600 | Upstream's fixed 600 seconds; an environment variable of its own | Max tokens far above 8192 need more than 600 seconds. The setting stands beside `song_writer_max_tokens` and `enhance_max_tokens` in `MAESTRO_CONFIG`, so a deployment sets all three in one place; read at the start, a user's settings file of the per-user homes cannot change it. |
| The Studio jobs recovered after a restart start with the server, in one thread in the order of `created_at`, each as its owner | Upstream's hold until a user presses «Start queue»; one queue per user | Upstream's own «Start queue» releases its jobs in that order into one thread, and the GPU runs one generation at a time. A job that was running when Maestro stopped may be what stopped it, so only a stop during a job's run counts, and a job with more stops than `MAESTRO_RESUME_LIMIT` stays held; a job that waited never ran and starts again. |
| Every Studio generation job in upstream's `StudioJobArchive`, marked by `maestro_resume` | A queue file of Maestro's own; the journal of Agent Access | The archive already writes, recovers and removes jobs in upstream's format, and with per-user homes it lies in the queue directory where only `services/studio_enhancement.py` writes; the journal keeps no prompt. |
| Health check as a statically linked C program asking a path the outermost middleware answers | `maestro_serve.py --health` asking `/`; a longer timeout | Python with its imports causes 2967 page faults, the C program 29, pages the kernel reads from disk again where a generation reclaimed them, and `/` waits for one of anyio's 40 threads and a file. |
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
| A model that thinks writes a song through LiteLLM, and Write Song runs without a choice. | Style and Lyrics are filled. | `tests/e2e/test_song_writer.py` › test_default_song_from_the_real_model |
| Max tokens ends before the song is complete. | The panel names the limit and the thinking tokens. | `tests/e2e/test_song_writer.py` › test_song_stopped_at_the_limit_shows_the_cause |
| The real model writes a song. | The server answers within 2 seconds, and a second model call reaches the model before the song is done. | `tests/e2e/test_song_writer.py` › test_server_and_other_model_calls_answer_while_the_model_writes |
| The Director holds every thread of asyncio's default pool. | A call of the language model still runs at once. | `tests/runtime/check_runtime.py` › llm_calls_do_not_wait_for_the_default_thread_pool |
| Maestro restarts with Studio jobs of two users that were queued or running, one job held by its user and one job past `MAESTRO_RESUME_LIMIT`. | The recovered jobs run in their order, each as its user; the other two stay held. | `tests/runtime/check_runtime.py` › homes_restart_starts_the_recovered_jobs_of_each_user_as_that_user |
| Maestro restarts after users of two homes submitted ordinary Studio jobs, one of them completed. | The completed job is gone, the others come back with their parameters and run as their users. | `tests/runtime/check_runtime.py` › homes_restart_keeps_the_ordinary_jobs_of_each_user_and_runs_them_as_that_user |
| Every worker thread of the server waits and a generation holds the interpreter. | The health check answers 200. | `tests/runtime/check_runtime.py` › health_probe_answers_a_server_whose_workers_wait_and_whose_generation_holds_the_interpreter |
| Nothing listens, or the server accepts and answers nothing. | The health check fails with the reason, the silent server within 14 seconds. | `tests/runtime/check_runtime.py` › health_probe_turns_unhealthy_where_the_server_is_dead |
| A load of another local model arrives while a song is written. | The load waits until the song is done. | `tests/runtime/check_runtime.py` › model_gate_keeps_a_change_from_a_running_generation |
| A job of the GPU unloads the remote model while a song is written. | The unload answers at once, and the song is written. | `tests/e2e/test_song_writer.py` › test_unload_for_a_job_of_the_gpu_leaves_a_remote_song_its_model |
| The model is unloaded right after the song's load, before its request. | The song loads the model again and is written. | `tests/e2e/test_song_writer.py` › test_song_loads_again_where_the_model_was_unloaded_before_its_request |
| A remote unload finds the model unused, and a song starts before the unload runs. | The song waits for the unload, loads the model again and is written. | `tests/runtime/check_runtime.py` › model_gate_on_the_real_llm_service |
| Load in Settings would change the model while a song is written, or Load and Unload in Settings arrive while an unload waits for a song. | 409 at once; the song keeps its model. | `tests/runtime/check_runtime.py` › model_gate_on_the_real_llm_service |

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
| Two build warnings of upstream's interface | The bundle exceeds 500kB, and one module is imported dynamically and statically. | They come from parts of the upstream source the image does not change. |
| The build patches upstream's `launch.py` and Write Song panel. | An upstream change to a patched place stops the build until the patch follows it. | Intended; the step names the file and the place. |
| A Studio job that was running when Maestro stopped starts its generation again from the beginning. | A generation that finished just before the stop runs a second time, which upstream's hold avoided. | Intended; a job with more stops during its run than `MAESTRO_RESUME_LIMIT` stays held, and the README names the trade-off. |
| Docker reports «timed out starting health check» where it cannot start a process in the container in time. | The health check counts as failed although the server answers. | Outside the image; the check starts no interpreter and loads no library, so its start touches the fewest pages. |
| The Director queue holds its pipelines at a restart. | A Director pipeline waits for its user after a restart. | Upstream's own behaviour, unchanged. |
| The per-user homes bind upstream's names at run time and map paths below the app directory. | A renamed function, or a route `app/maestro_routes.py` opens that later keeps data for every user in another folder, shares that data between users. | `homes_rely_on_upstream_names` fails on a renamed name; a new route of upstream is refused until `app/maestro_routes.py` lists it, and `homes_every_route_of_maestro_is_reviewed` names it; a new folder needs a new entry in `USER_PATHS`. |
| The audit hook knows the modules that keep Maestro's own files in `MAESTRO_QUEUE_DIR` by their file names or their folder (`STATE_PATHS`), the paths of a request by their text, and whether a program writes an argument by its position. | A module upstream adds outside these folders to keep one of these files is refused until `STATE_PATHS` names it; a path a route builds from a part of the request is checked by where it lies; a program that reads a model the request names other than after `-i` or as ffprobe answers 403. | `homes_rely_on_upstream_names` fails where a file or a module of `STATE_PATHS` is gone or a module outside Agent Access names its folder; the others are stated in the README. |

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
<tr><td><a id="language-model"></a>Language model</td><td>Writes songs and plans prompts for the studio, local or through an OpenAI-compatible provider; LiteLLM in the README example, in front of an Ollama Qwen 35B-A3B</td><td colspan="2">BerriAI (LiteLLM), Ollama Inc., Alibaba Cloud (Qwen)</td></tr>
<tr><td><a id="remote-access"></a>Remote access network</td><td>The route the desktop launcher refreshes at every start; Tailscale</td><td colspan="2">Tailscale Inc.</td></tr>
<tr><td><a id="container-engine"></a>Container engine</td><td>Builds and runs the image, runs the health check; Docker Engine with BuildKit and Docker Compose</td><td colspan="2">Docker, Inc.</td></tr>
<tr><td><a id="container-orchestrator"></a>Container orchestrator</td><td>Runs the image as a service over several hosts; Docker Swarm</td><td colspan="2">Docker, Inc.</td></tr>
<tr><td><a id="image-registry"></a>Image registry</td><td>Receives the published image; Docker Hub</td><td colspan="2">Docker, Inc.</td></tr>
<tr><td><a id="ci-service"></a>CI service</td><td>Builds and tests on native amd64 and arm64 runners; GitHub Actions</td><td colspan="2">GitHub, Inc.</td></tr>
</table>
