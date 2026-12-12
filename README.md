# Maestro

[mwaeckerlin/maestro] runs [Maestro], the image, video and music studio built on WanGP, on an NVIDIA GPU server. Use its browser interface, Director and editor without installing a desktop launcher on the server.

The image performs Pinokio's installation steps at build time and starts Maestro from environment variables. It runs without Pinokio, a desktop or a shell, in Docker Compose or Swarm, behind a reverse proxy and below a shared URL path. Maestro uses the WanGP Non-Commercial Evaluation License 1.1; the [licence section](#licence) explains its conditions and those of the bundled components.

All features are listed in [FEATURES.md](FEATURES.md), all tests in [TESTS.md](TESTS.md), the architecture is described in [ARCHITECTURE.md](ARCHITECTURE.md); `npm run build:doc` renders its diagrams with PlantUML.

The image is a production service image and runs directly. It is built on [mwaeckerlin/ubuntu-very-base] and ships on the headless runtime base [mwaeckerlin/ubuntu-scratch], the Ubuntu counterparts of [mwaeckerlin/very-base] and [mwaeckerlin/scratch]: PyTorch and the CUDA wheels exist for glibc only, so the Alpine bases cannot carry them.

## Studio

- **Studio** — the React interface at `/`: image, video and music generation, the Director, characters, the editor
- **Classic interface** — the WanGP Gradio interface at `/classic/`
- **REST API** — at `/api/v1/…`, documented at `/docs`

Maestro downloads a model the first time it is used and keeps it in the model directory.

Open the URL supplied by the administrator. Use Studio for image, video and audio generation, Director for productions, and Editor for the timeline.

In Studio › Audio › Music, «Write Song» has the language model write Style and Lyrics from your description. The panel «Song writer» above the button chooses the language model, how much it thinks («Model's default», «Off», «Low», «Medium», «High») and «Max tokens», the limit of thinking and song together, which the model divides between them. A song needs about 1024 tokens, so more thinking needs a higher limit and more time. Your browser keeps the choice for the next song, and the Director's «Write Song» and music track use it as well. Where no song comes back, the panel names the cause with its code and figures; where the model stopped at Max tokens before the song was complete, these are the limit and, where the provider reports them, the tokens the thinking used: raise Max tokens or lower Thinking. LiteLLM in front of Ollama reports no thinking tokens. The upstream [Studio guide](https://github.com/Blizaine/Maestro/blob/main/docs/Studio-controls.md), [Director guide](https://github.com/Blizaine/Maestro/blob/main/docs/Director-controls.md) and [user guides](https://github.com/Blizaine/Maestro/blob/main/docs/README.md) explain the model-specific controls and workflows.

## Administration

### Installation

Requirements on the host: an NVIDIA GPU with driver 580 or newer (CUDA 13) and the [NVIDIA container toolkit].

```bash
docker run -d --name maestro --gpus all -p 42003:42003 -v maestro-models:/models -v maestro-output:/output -v maestro-state:/state mwaeckerlin/maestro
```

Browse to `http://localhost:42003`. With Docker Compose, [docker-compose.yml](docker-compose.yml) does the same: `npm start`. Compose publishes the port on every address of the host, IPv4 and IPv6, as long as `BIND_ADDRESS` is unset or empty; `BIND_ADDRESS=127.0.0.1` limits it to the local machine. Maestro has no authentication of its own: everyone who reaches the published port uses the studio and its GPU, so publish it on a trusted network only or behind a proxy that authenticates.

### Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `MAESTRO_CONFIG` | *(empty)* | JSON object merged into Maestro's own `wgp_config.json` at every start, nested objects key by key |
| `MAESTRO_LLM_REMOTE_API_KEY_FILE` | *(unset)* | file with the API key of the LLM provider «Remote OpenAI-Compatible» (`services.llm_remote_api_key`) |
| `MAESTRO_OPENAI_API_KEY_FILE` | *(unset)* | file with the OpenAI API key (`services.openai_api_key`) |
| `MAESTRO_ANTHROPIC_API_KEY_FILE` | *(unset)* | file with the Anthropic API key (`services.anthropic_api_key`) |
| `MAESTRO_GOOGLE_API_KEY_FILE` | *(unset)* | file with the Google API key (`services.google_api_key`) |
| `MAESTRO_CIVITAI_API_KEY_FILE` | *(unset)* | file with the Civitai API key (`services.civitai_api_key`) |
| `MAESTRO_LLM_THREADS` | `8` | how many of the calls of the language model the image moves off the server's event loop, such as songs, prompt plans and image descriptions, run at the same time; one more waits for a free thread; a whole number of at least 1, anything else stops the start |

The server listens on port 42003; another port outside is the port mapping of the deployment, such as `-p 8080:42003`.

### Volumes

- `/models` — model weights, LoRAs (`loras/`) and the HuggingFace cache; persist it to avoid downloading models again, it holds nothing personal.
- `/output` — every generated image, video and audio file. Collect them from here.
- `/state` — everything else Maestro writes: settings, projects and the queue it saves after a crash, which contains prompts. As a volume it keeps projects and the saved queue across a restart; the settings of `MAESTRO_CONFIG` and the key files are applied again at every start. `/state/machine-id` is the machine id of the installation: the first start writes it, `/etc/machine-id` of the image links to it, and Maestro binds its Agent Access settings to it, so every new container on the same `/state` starts. Where the id Maestro reads changes, for example when a deployment starts to mount the host's id, the start removes the earlier binding and Maestro binds the settings to the current id. Limitation: the settings are therefore never tied to one machine; a `/state` that hosts with their own mounted ids share gets a new binding at every start on another host. A copy of `/state` is the same installation for Maestro; to bind it to the host instead, mount the host's id with `-v /etc/machine-id:/etc/machine-id:ro`.

`/tmp` needs no mount: it receives the files uploaded through the interface and the Triton cache, and every new container starts with it empty.

The container runs as `somebody` of [mwaeckerlin/ubuntu-scratch], uid 100, gid 1000, member of the group `shared-access` (gid 500), the same user as in [mwaeckerlin/scratch]; the volumes must be writable for it, and a volume shared with another image of the family is shared through `shared-access`.

### Maestro settings

Maestro tunes itself to the detected hardware on its first start and keeps its settings in `wgp_config.json`. `MAESTRO_CONFIG` overrides any of them. On a machine whose GPU shares its memory with other services, such as the NVIDIA GB10 with 128GB of unified memory, offloading and tiling keep Maestro from holding everything at once:

```bash
MAESTRO_CONFIG='{"profile":4,"video_profile":4,"image_profile":4,"vae_config":3,"services":{"auto_performance":false}}'
```

- `video_profile`, `image_profile` (and the legacy `profile`) — the mmgp memory profile: `1` HighRAM_HighVRAM … `4` LowRAM_LowVRAM (offloading) … `5` VerylowRAM_LowVRAM
- `vae_config` — `0` automatic, `1` full, `2` medium tiling, `3` aggressive tiling
- `services.auto_performance: false` — Maestro keeps these values instead of re-tuning them after an update

The song writer of «Write Song» and of the Director's music track takes its default of Max tokens from `services.song_writer_max_tokens`, a whole number of at least 1, 12288 where it is not set:

```bash
MAESTRO_CONFIG='{"services":{"song_writer_max_tokens":12288}}'
```

Trade-off: Maestro waits 600 seconds for an answer of the language model, then the panel reports `song_writer.timeout`. A remote Qwen 35B-A3B measured 784 tokens in 31 seconds, so 12288 tokens take about 490 seconds; a higher default on a model of that speed ends in the timeout instead of a song, a lower one leaves less thinking before the song. The user can change Max tokens for each song.

The prompt enhancement, «Enhance prompt» beside the prompt, takes its default of Max tokens from `services.enhance_max_tokens`, a whole number of at least 1, 8192 where it is not set. Its default model is the configured one; upstream's `services.enhance_llm_model_id` names a local model, with which upstream runs the enhancement on the local provider whatever the configured provider is, and the settings then offer that model only:

```bash
MAESTRO_CONFIG='{"services":{"enhance_max_tokens":8192}}'
```

Trade-off: at the speed measured above, 8192 tokens take about 330 seconds, within the 600 seconds Maestro waits. Every request of an enhancement asks for Max tokens, so an enhancement that sends several requests, such as the speech writer, can take longer. While the user enters no Max tokens, a request for which upstream asks more, such as the speech writer's 2048 tokens with 16384 of thinking, keeps upstream's limit. The user can change Max tokens in «Prompt enhancement settings».

### API keys

An API key belongs in a file, such as a Docker secret, and not in `MAESTRO_CONFIG`, where it would stand in the environment and in the deployment. Each `MAESTRO_<SETTING>_FILE` of the [configuration](#configuration) names the file of one key. At every start the launcher reads the file, removes surrounding whitespace and sets the key in `wgp_config.json` after `MAESTRO_CONFIG`, so the file wins over `MAESTRO_CONFIG` and over a key entered in the interface. Example for a Swarm or Compose deployment with the secret `litellm_maestro_key`:

```yaml
services:
  maestro:
    image: mwaeckerlin/maestro
    environment:
      MAESTRO_CONFIG: '{"services":{"llm_provider":"remote","llm_remote_url":"http://litellm:4000"}}'
      MAESTRO_LLM_REMOTE_API_KEY_FILE: /run/secrets/litellm_maestro_key
    secrets:
      - litellm_maestro_key
secrets:
  litellm_maestro_key:
    external: true
```

A named file that is missing, unreadable or empty stops the start with `[maestro-serve] configuration error:` and the variable and path. The log names the setting that was applied, never the key. Every start sets mode 0600 on `wgp_config.json` in `/state`, readable only for `somebody`.

### Reverse proxy

Route a prefix to the container and strip it; the proxy must send `X-Forwarded-Prefix`, which Traefik's `stripPrefix` does. Example with Traefik labels for the prefix `/spark-4d3f/maestro`:

```text
traefik.http.routers.maestro.rule=PathPrefix(`/spark-4d3f/maestro`)
traefik.http.routers.maestro.middlewares=maestro-strip
traefik.http.middlewares.maestro-strip.stripprefix.prefixes=/spark-4d3f/maestro
traefik.http.services.maestro.loadbalancer.server.port=42003
```

The page must be opened with a trailing slash (`/spark-4d3f/maestro/`); redirect the bare prefix to it. Maestro has no authentication of its own: every path — `/`, `/classic/`, `/api/`, `/docs` — must sit behind the authentication of the proxy.

### Health

The image declares a `HEALTHCHECK`: healthy once the interface at `/` answers, which Maestro mounts as the last step of its start. The first start of a container imports the engine and builds the model registry, so the status stays `starting` for up to 15 minutes.

### Privacy

- **Logs contain prompts.** Maestro prints the prompt of every task to standard output, without a switch to turn it off. Where no prompt may reach a disk, run the container with a logging driver that writes nothing locally (`--log-driver none`, Swarm `logging: driver: none`).
- Telemetry of HuggingFace and Gradio is switched off; the Tailscale route of the Pinokio launcher is not started.

### Swarm GPU access

A Swarm service has no `--gpus`. Set `"default-runtime": "nvidia"` in `/etc/docker/daemon.json` of the GPU node; the image sets `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`, which the NVIDIA runtime reads.

### Architectures

The image is built for `linux/amd64` and `linux/arm64` (NVIDIA GB10). On amd64 it installs upstream's `requirements.txt` unchanged. Four of its pins exist on PyPI for x86_64 Linux only; on arm64 they are replaced, and the PyTorch CUDA 13 index that upstream's `torch.js` names is added:

| Upstream | On arm64 |
| --- | --- |
| `onnxruntime-gpu==1.25.0.dev20260210001` (nightly) | `onnxruntime-gpu`, the latest release, which has aarch64 wheels from 1.29 on |
| `decord==0.6.0` | `decord2`, a maintained fork that ships the same `decord` module |
| `taichi==1.7.4` | `gstaichi`, the Genesis fork, installed under the module name `taichi` for the SCAIL pose renderer |
| `torchcodec==0.10.0` | `0.10.0+cu130` from the PyTorch index, plus `nvidia-npp` for CUDA 13, which it links against |

From upstream's `torch.js`, the arm64 image installs PyTorch and Triton. Three of its wheels exist for x86_64 only and are left out, each named in the build log: `xformers`, which upstream installs as an option and which Maestro's attention code does without by choosing another attention mode, and the optional `lightx2v_kernel` and `nunchaku` kernels. Upstream's optional installers for FlashAttention, SageAttention and the GGUF kernels name Linux wheels for x86_64 only, so the arm64 build skips them; Maestro then uses PyTorch's SDPA attention and dequantises GGUF models without those kernels.

The build keeps the list it installed in the image (`/opt/maestro/src/requirements-installed.txt`), and the runtime contract checks that list. The arm64 image is built natively on the arm64 runner of GitHub Actions, and the suites of `npm test` run against it on arm64 runners as well.

## Development

```bash
npm run build
npm test
```

`npm run build` builds the image with Docker Compose and starts over up to three times when the build fails, because a name lookup or a download that breaks off ends the whole build while the finished steps stay cached; `npm test` runs every suite. None of them needs a GPU, because the build hosts and the GitHub runners have none. The image contract does not build the image; it checks the image of the last `npm run build`. `npm test` is `npm run test:contracts`, suites 1 to 7 below, followed by `npm run test:e2e`, suite 8. `npm run test:e2e:image` runs suite 8 on the image `mwaeckerlin/maestro` as it is, without building it, `npm run test:e2e:image:songs` its tests of the base path and the song writer, and `npm run test:e2e:image:enhancement` those of the prompt enhancement; `tests/run-e2e.sh` reads the image to test from `E2E_IMAGE` and hands its arguments to pytest.

GitHub Actions builds the image and publishes it on Docker Hub on every push to `master`, and in an hourly check when upstream Maestro, a base image or a download changed or the image is a week old ([.github/workflows/docker.yml](.github/workflows/docker.yml), the reusable workflow of [mwaeckerlin/scratch]), natively for `linux/amd64` and `linux/arm64`. After the build, `npm run test:contracts`, `npm run test:e2e:image:songs` and `npm run test:e2e:image:enhancement` run in jobs of their own on each architecture, against the image the build pushed, and the image is published only when all of them pass. Each build is published as `latest`, as the day of the build (`20261130`), as the version of `package.json` (`1.0.15`) and as both together (`1.0.15-20261130`), so a rebuild of the same version stays addressable.

`npm test` runs, and fails on any single error:

1. **Docs contract** (`tests/docs-contract.sh`) — every feature has a test, no test is skipped.
2. **Pipeline contract** (`tests/pipeline-contract.sh`): no npm script of the tests builds an image.
3. **Compose contract** (`tests/compose-contract.sh`): the published port takes its host address from `BIND_ADDRESS` and is on every address while it is unset.
4. **Upstream layout contract** (`tests/upstream-contract.sh`): the helper finds `launcher_profile.js` where upstream keeps it now and where it kept it before, and `bin/upstream-patch.py` patches a sample source, stops with the file and line where a place it edits changed or the readiness check of a download lacks its place, and stops on a module it cannot read.
5. **Image contract** (`tests/image-contract.sh`) — no shell, no busybox, no perl in the image.
6. **Runtime contract** (`tests/runtime/check_runtime.py`, inside the image) — the upstream Python and PyTorch builds, every requirement installed and importable, ffmpeg, gcc, git and ldconfig without a shell, the launcher, every call of the language model in the API, the prompt enhancement and the check of a song's choice in a worker thread, the pool of these threads beside a full default pool and its size from `MAESTRO_LLM_THREADS`, a load of another model that waits for a running generation, what the song writer sends for each thinking level, a song Anthropic cut off at Max tokens, and the download of chatterbox against the recorded file list of its Hugging Face repository.
7. **Start contract** (`tests/run-start.sh`) — the image started with the `docker run` above, without a GPU. Maestro needs an NVIDIA GPU to start: upstream's `app/wgp.py` calls `torch.cuda.get_device_capability()` while it is imported, and without a driver the start ends with «Found no NVIDIA driver», measured on an amd64 host without a GPU. The contract passes when the start gets through the volumes, `MAESTRO_CONFIG` and the import of the engine and stops at exactly that point.
8. **Base path, song writer and prompt enhancement e2e** (`tests/e2e/`) — the interface of the image behind Traefik with a stripped prefix, driven by Chromium. A harness serves the real interface, answers the test requests and runs both song writers of the image's `launch.py`, Write Song and the Director's music track, and its prompt enhancement with upstream's guard against a running generation, against [LiteLLM] with `qwen3:0.6b` on [Ollama], on the CPU, reached through LiteLLM's `openai` provider at Ollama's `/v1` and, for the provider refusal of the prompt enhancement, through `ollama_chat`; the test prints the thinking tokens each thinking level costs. The real model also stops at a Max tokens of 16, runs past a read timeout shortened to 1 second and writes a song while the server answers other requests. `tests/e2e/fake-llm` relays the requests to LiteLLM and keeps them, delays the list of models for one test, and answers itself only for an answer without [STYLE] and [LYRICS] and for an empty answer, as OpenAI-compatible models, because a small model gives neither on demand.

The running Maestro server is not measured: it needs an NVIDIA GPU, and no build host or runner has one. The start contract covers the start up to the question for the GPU, the e2e suite covers the interface, the song writer and the prompt enhancement.

## Internals

### Build stages

1. **`build`** — `mwaeckerlin/ubuntu-very-base` with the build tools, [uv], the upstream source (`MAESTRO_SOURCE`, fetched by BuildKit, which compares the remote commit on every build) and the virtual environment with upstream's Python version.
2. **`install`** — the steps of upstream's `install.js`: `requirements.txt`, PyTorch with xformers and Triton from `torch.js`, the optional acceleration and GGUF kernels, `maestro-seedvc`, the React interface with the [upstream patches](#upstream-patches), type-checked and built with relative asset URLs and the base path script, and the patches of `launch.py`. `bin/upstream-install.py` reads every version from the launcher files, so no version number is written in this repository. `bin/collect-runtime.py` then collects the shared libraries of every binary, ffmpeg, git and gcc into the directory the final stage copies, and refuses a result that contains a shell.
3. **final** — `mwaeckerlin/ubuntu-scratch` with that directory, the Python runtime and the read-only Maestro source.

### Upstream patches

Maestro offers no setting for two things the image needs, and its download in Settings › Enabled Models misses chatterbox, so `bin/upstream-patch.py` changes the upstream source at build time:

- **`launch`** — every synchronous call that loads, calls or unloads the language model in an async function of `launch.py`, a route handler or a helper it awaits, itself or through other functions of `launch.py` and `app/services`, runs in a worker thread through `in_thread` of `app/maestro_off_loop.py`, as upstream's `await asyncio.to_thread(...)` does, in a pool of `MAESTRO_LLM_THREADS` threads that serves these calls only, apart from the default pool where upstream's Director holds threads while it renders. The server answers other requests meanwhile, and another model call does not wait for a song; with a local model, a submission that loads another model or unloads it, and the start of a job on the GPU, wait for the running song. `/api/v1/llm/load` and `/api/v1/llm/unload`, which hold upstream's generation lock, answer 409 at once where they would wait for the model gate. Upstream runs the handlers of `_interactive_enhancement_slot` in a worker thread of asyncio's default pool as a whole, and the calls it hands to `asyncio.to_thread` itself stay there; inside the prompt enhancement, the check of its choice and the enhancement run in the pool as well. `app/maestro_model_gate.py` makes a load of another local model, and an unload of a running local model outside the idle timer, wait until the running generations of `llm_service` are done, and a generation wait for a running load; an unload without a local server, the one before a job of the GPU and «Unload» in Settings alike, leaves the model to the running generations, and the idle timer unloads it afterwards; where none runs, it unloads at once, and a generation that starts meanwhile waits for it; a remote load of another endpoint, key or provider waits for them. Write Song and the Director's music track check the choice of the request in a worker thread, because the check may read the provider's list of models; they call `writer` of `app/maestro_song_writer.py` in the pool instead of `llm_service.generate`, hand it upstream's `_ensure_llm_loaded`, which it runs in the same call before the request and again where another request changed the model in between, the Director's music track instead of upstream's `asyncio.to_thread`, and pass its coded errors on; the route `GET /api/v1/llm/write-song/options` lists the choices of the panel. The prompt enhancement (`_llm_enhance_prompt_payload`, behind `POST /api/v1/llm/enhance-prompt` and the queued enhancement of a job) checks its choice with `validate` of `app/maestro_enhancer.py` in the pool, calls `enhancer` in the pool instead of `llm_service.enhance_prompt` with upstream's load of the enhancement model as its `load`, and passes its coded errors on through `_interactive_enhancement_slot`; the route `GET /api/v1/llm/enhance-prompt/options` lists the choices of its settings. A model that names no checkpoint URL, chatterbox among the definitions of upstream, gets the files of its family handler in Settings › Enabled Models, as loading the model fetches them, and counts as downloaded when `app/maestro_model_files.py` finds that the download has none of them left to fetch; where files are still missing after the download, its message names them.
- **`ui`** — `patch/ui/songWriter.ts` and `patch/ui/SongWriterSettings.tsx` are copied into the interface, the Write Song panel shows the settings and sends them, and the API client turns the error code into the sentence of the panel. The prompt field gets «Prompt enhancement settings» with the same controls and a choice of its own, «Enhance prompt» sends that choice, and a failed enhancement keeps the prompt and shows the sentence of its code, or upstream's `detail` where it has none. The interface has no translation files; its texts are English, as upstream's.

The patch finds the model calls in the syntax tree of `launch.py` and `app/services` and the places of the interface by their exact text, so it follows upstream's changes elsewhere. Where a place changed, a module does not parse, or a call still runs on the event loop afterwards, the build stops with the name of the step, the file and the line or the function and place it looked for.

Max tokens is at least the length upstream asks for the song (`max_new_tokens`, 1024, 1536 for MiniMax Music3). An OpenAI-compatible provider receives Max tokens as `max_tokens` and the thinking level as `reasoning_effort`, «Off» as `none`, and the model divides the limit between thinking and song; Local receives the song's length and the rest of Max tokens as a separate thinking budget, and a local model that never thinks receives the whole of Max tokens for the song. A song the writer cannot deliver ends with an HTTP error whose `detail` carries `code`, `message` and `params`; the part of a song the model wrote before Max tokens is not returned:

| Code | Status | Cause | `params` |
| --- | --- | --- | --- |
| `song_writer.truncated` | 422 | the model stopped at Max tokens (`finish_reason` `length`, Anthropic's `stop_reason` `max_tokens`) | `max_tokens`, `reasoning_tokens`, `answer_tokens`, `finish_reason`, `model`, `reasoning` |
| `song_writer.no_sections` | 502 | the answer lacks [STYLE] or [LYRICS] | `missing`, `finish_reason`, `answer_characters`, `model`, `reasoning` |
| `song_writer.timeout` | 504 | the model did not answer within the read timeout of 600 seconds | `timeout_seconds`, `model`, `reasoning`, `max_tokens` |
| `song_writer.unreachable` | 502 | Maestro cannot connect to the provider | `url`, `model`, `reasoning`, `max_tokens` |
| `song_writer.provider_error` | 502 | the provider refused the request with an HTTP error | `status`, `provider_message`, `model`, `reasoning`, `max_tokens` |
| `song_writer.model_changed` | 503 | other requests unloaded or replaced the language model three times between the song's load and its request | `attempts`, `model`, `reasoning` |
| `song_writer.invalid_max_tokens` | 400 | Max tokens not a whole number, or below the length of the song | `value`, `minimum` |
| `song_writer.invalid_answer_tokens` | 400 | `max_new_tokens` of the request not a whole number of at least 1 | `value`, `minimum` |
| `song_writer.invalid_model` | 400 | a model the song writer does not list: with Remote and OpenAI the configured one and those the provider lists in `/v1/models`, with Local and Anthropic the configured one | `value`, `allowed` |
| `song_writer.models_unreadable` | 502 | another model than the configured one, while Remote or OpenAI lists no model in `/v1/models` or the list cannot be read | `provider`, `url`, `value`, `allowed` |
| `song_writer.no_model` | 400 | Remote, OpenAI or Anthropic without a configured model, and the request names none | `provider` |
| `song_writer.invalid_reasoning` | 400 | a thinking level the provider does not offer | `value`, `allowed` |
| `song_writer.invalid_setting` | 500 | `services.song_writer_max_tokens` is not a whole number of at least 1 | `setting`, `value` |

`POST /api/v1/llm/load` and `POST /api/v1/llm/unload`, Load and Unload of Settings, answer 409 where another load or unload of the language model runs or waits, or where they would change the model while a song or another request uses it: another local model, another remote endpoint, key or provider, or an unload of the local model. An unload of a remote model in use unloads nothing and answers `ok`. The `detail` of the 409 is the sentence «The language model is busy with another request, such as a song or a load. Nothing was changed; try again when that request is done.», a text as in upstream's own 409 «Generation resources are busy». Settings shows `detail` as it is for Load; for Unload, upstream's interface ignores the body of the answer and shows «Failed to unload LLM», so there the sentence is in the API answer only.

The Director's music track (`POST /api/v1/director/generate-music` with a `description`) writes its song with the same writer, the same choice and the same codes, and renders nothing when the song fails. The interface shows a code with its sentence and, under «Technical details», the HTTP status, the code and `params`.

The prompt enhancement (`POST /api/v1/llm/enhance-prompt` with `llm_model`, `reasoning` and `max_tokens`) checks the same choice and ends with the same codes under the prefix `enhance.`, with «enhance the prompt again» in place of «write the song again»: `enhance.timeout`, `enhance.unreachable`, `enhance.provider_error`, `enhance.model_changed`, `enhance.invalid_model`, `enhance.models_unreadable`, `enhance.no_model`, `enhance.invalid_reasoning`, `enhance.invalid_setting` for `services.enhance_max_tokens`, and `enhance.invalid_max_tokens` for a Max tokens that is not a whole number of at least 1. Every request of the enhancement asks for Max tokens in total; the length upstream asks for the prompt (512, 2048 for the speech writer) goes to the prompt where the provider takes a separate thinking budget. Without `max_tokens` in the request, a request for which upstream asks more, answer and thinking budget together, keeps upstream's total; the interface sends `max_tokens` only where the user entered it. Two codes are its own:

| Code | Status | Cause | `params` |
| --- | --- | --- | --- |
| `enhance.truncated` | 422 | the last request stopped at Max tokens (`finish_reason` `length`); the speech writer keeps a draft with text, as upstream does | `max_tokens`, `reasoning_tokens`, `answer_tokens`, `finish_reason`, `model`, `reasoning` |
| `enhance.empty` | 502 | the model answered with an empty prompt | `finish_reason`, `model`, `reasoning` |

Upstream's 409 while a generation uses or waits for the GPU stays as it is, with its sentence as `detail`.

Upstream's prompt enhancement sends `presence_penalty` and `frequency_penalty`. LiteLLM refuses `presence_penalty` for a model served by Ollama through `ollama_chat` with HTTP 400, which ends in `enhance.provider_error` with LiteLLM's message; `drop_params: true` under `litellm_settings` of LiteLLM's configuration drops it.

### Upstream build warnings

Vite reports two warnings while it builds the React interface: its main bundle exceeds 500kB, and `ui/src/editor/useEditorStore.ts` is imported both dynamically and statically. Both come from parts of the upstream source the image does not change.

### Runtime compiler

Triton compiles a small C launcher for every CUDA kernel the first time it runs, with the C compiler and the Python headers. gcc, the assembler, the linker and the C library headers are therefore part of the runtime; none of them is a shell, and gcc starts its stages directly.

### ldconfig

Triton finds `libcuda.so` with `/sbin/ldconfig -p`, and `ctypes.util.find_library` does the same. Where Ubuntu ships `/sbin/ldconfig` as a shell script around `ldconfig.real`, the script cannot run without a shell, so the build copies the binary under that name.

### Base path mechanism

Maestro has no setting for a base path: its interface requests `/api/v1/…` and its answers contain root-absolute file addresses. `app/maestro-base-path.js` loads before the bundle, takes the prefix from the address the page was loaded from and rebases every root-absolute URL the page requests. `app/maestro_serve.py` turns `X-Forwarded-Prefix` into the ASGI `root_path`, which the Gradio interface builds its URLs from, and puts the prefix in front of a root-absolute `Location` of a redirect.

## Licence

The MIT licence in [LICENSE](LICENSE) covers only the files of this repository: the Dockerfile, the helpers, the tests and the documentation. The image contains Maestro, which is based on WanGP and is distributed under one licence only, the **WanGP Non-Commercial Evaluation License 1.1** ([summary](https://github.com/Blizaine/Maestro/blob/main/LICENSE), [full text](https://github.com/Blizaine/Maestro/blob/main/app/LICENSE.txt)); there is no alternative open source licence for Maestro itself. The full text ships in the image at `/opt/maestro/src/app/LICENSE.txt`.

- **Permitted:** using the image for your own, non-commercial purposes, headless included, and selling the generated images, videos and audio with a notice that they were produced with WanGP.
- **Not permitted without a commercial licence from the WanGP licensor:** running Maestro as a hosted service for paying customers, selling it or offering it as part of a paid product or API. Section 1.5 c) of the licence also counts services that end users access or invoke, paid or not, as commercial use; a deployment for the operator's own use stays outside it.
- **Components keep their own licences:** the voice conversion `maestro-seedvc` is GPL-3.0, other bundled parts are MIT or Apache-2.0 (upstream `THIRD_PARTY_NOTICES.md`). Model weights have their own terms, which Maestro downloads on first use: Qwen Image 2.1 carries a research and evaluation licence, commercial use needs a separate licence from Qwen; YuE2 music weights are non-commercial.

[Maestro]: https://github.com/Blizaine/Maestro "Maestro on GitHub"

[mwaeckerlin/maestro]: https://hub.docker.com/r/mwaeckerlin/maestro "get the image from docker hub"

[mwaeckerlin/ubuntu-very-base]: https://github.com/mwaeckerlin/ubuntu-very-base "Ubuntu build-only base image"

[mwaeckerlin/ubuntu-scratch]: https://github.com/mwaeckerlin/ubuntu-scratch "Ubuntu runtime base image"

[mwaeckerlin/very-base]: https://github.com/mwaeckerlin/very-base "build-only base image, never for production"

[mwaeckerlin/scratch]: https://github.com/mwaeckerlin/scratch "minimalistic runtime base image"

[NVIDIA container toolkit]: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html "NVIDIA container toolkit"

[uv]: https://docs.astral.sh/uv/ "uv, the Python package manager"

[LiteLLM]: https://github.com/mwaeckerlin/litellm "LiteLLM image"

[Ollama]: https://ollama.com "Ollama, local language models"
