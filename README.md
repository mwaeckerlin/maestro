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
| `MAESTRO_HOMES` | *(unset)* | directory with one folder per user, such as `/home`; set, it switches on the [per-user homes](#per-user-homes); unset or empty, Maestro writes into `/output` and `/state` as described here |
| `MAESTRO_HOME_SUBDIR` | `ai/maestro` | path below the folder of a user that receives his work, `<MAESTRO_HOMES>/<user>/<MAESTRO_HOME_SUBDIR>`, such as `ai/maestro/host1`; relative, without empty, `.` or `..` parts |
| `MAESTRO_USER_HEADER` | `X-authentik-username` | header that names the user of a request; it counts only from a peer in `MAESTRO_TRUSTED_PROXIES` |
| `MAESTRO_TRUSTED_PROXIES` | *(empty)* | comma-separated networks, such as `10.0.5.0/24`, of the proxies that set `MAESTRO_USER_HEADER` after the sign-in, the Authentik outpost |
| `MAESTRO_NETWORK_USERS` | *(empty)* | comma-separated `<network>=<user>`, such as `10.0.6.0/28=alice`: every request from that network belongs to that user, without a header, as for an agent of the user |
| `MAESTRO_QUEUE_DIR` | `/queue` | directory of this host for Maestro's settings, the journal of the jobs and the outputs of work no user started, in place of `/state` and `/output` |

The server listens on port 42003; another port outside is the port mapping of the deployment, such as `-p 8080:42003`.

### Volumes

- `/models` — model weights, LoRAs (`loras/`) and the HuggingFace cache; persist it to avoid downloading models again, it holds nothing personal.
- `/output` — every generated image, video and audio file. Collect them from here.
- `/state` — everything else Maestro writes: settings, projects and the queue it saves after a crash, which contains prompts. As a volume it keeps projects and the saved queue across a restart; the settings of `MAESTRO_CONFIG` and the key files are applied again at every start. `/state/machine-id` is the machine id of the installation: the first start writes it, `/etc/machine-id` of the image links to it, and Maestro binds its Agent Access settings to it, so every new container on the same `/state` starts. Where the id Maestro reads changes, for example when a deployment starts to mount the host's id, the start removes the earlier binding and Maestro binds the settings to the current id. Limitation: the settings are therefore never tied to one machine; a `/state` that hosts with their own mounted ids share gets a new binding at every start on another host. A copy of `/state` is the same installation for Maestro; to bind it to the host instead, mount the host's id with `-v /etc/machine-id:/etc/machine-id:ro`.

With `MAESTRO_HOMES`, two other mounts take the place of `/output` and `/state`, which Maestro then never reads or writes:

- `/home` (`MAESTRO_HOMES`) — the folders of the users, one per user name, as in Unix; each user's work goes to `<user>/<MAESTRO_HOME_SUBDIR>`, which the operator creates. Maestro uses nothing in `/home`: the home of the user Maestro runs as is `/opt/maestro/home`, and the mount hides the folders `somebody` and `coder` with their shell files, which the base image keeps in `/home`.
- `/queue` (`MAESTRO_QUEUE_DIR`) — one directory per host: the copy of the app directory with Maestro's settings, the shared character and recipe libraries, the journal of the jobs with their users, and `outputs/` for work that no user started.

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

### Per-user homes

With `MAESTRO_HOMES` set, every request belongs to one user, and each user sees and changes only his own work. Maestro still has no sign-in of its own; the user comes from the identity provider, Authentik, through its outpost.

```yaml
services:
  maestro:
    image: mwaeckerlin/maestro
    user: "100:500"
    environment:
      MAESTRO_HOMES: /home
      MAESTRO_HOME_SUBDIR: ai/maestro/host1
      MAESTRO_TRUSTED_PROXIES: 10.0.5.0/24
      MAESTRO_NETWORK_USERS: 10.0.6.0/28=alice
    volumes:
      - /srv/ceph/home:/home
      - /srv/ceph/volumes/maestro/host1:/queue
```

- **The user of a request.** A request from a network in `MAESTRO_NETWORK_USERS` belongs to the user of that network. A request from a network in `MAESTRO_TRUSTED_PROXIES` belongs to the user its header `MAESTRO_USER_HEADER` names, exactly once; the Authentik outpost sets `X-authentik-username` after the sign-in, and the proxy passes it on to Maestro (Traefik: `authResponseHeaders` of the `forwardAuth` middleware). Every other request gets 403, and there is no default user. A user name starts with an ASCII letter or digit and contains ASCII letters, digits and `.`, `_`, `@`, `+`, `-`, and is never `.` or `..`; any other name gets 403.
- **Where the work goes.** Every image, video and audio file a user generates goes to `<MAESTRO_HOMES>/<user>/<MAESTRO_HOME_SUBDIR>`, together with his Director queue and productions; a workspace is a folder in it, and choosing a workspace moves his outputs within this folder only. A job, a Director project with its Final and a Director queue write into the folder of the user who submitted them, also when they run later or in a thread of their own. The operator creates the folder, Maestro never does: a request of a user whose folder is missing, is no directory or is reached through a symbolic link gets 403.
- **What Maestro keeps for a user.** The folder `.maestro` in his Maestro folder holds his uploads, his settings with the API keys he enters in Settings, his presets, his acceptance of the ACE Music terms, his drafts of the language model, his editor records, the thumbnails of his gallery and the transcripts of his source audio. Maestro creates `.maestro` at his first request; a `.maestro` that is a symbolic link refuses his requests with 403. Defaults for every user come from `MAESTRO_CONFIG` and the key files of the deployment, which no user changes; a user reads only his own values. An API key of the deployment goes only to the server of the deployment: a user who enters a server URL of his own uses his own key there. Load of the language model in Settings and the generation of a model guide answer 403 where they would send the key of the deployment to a server the user set, in Settings or in the request, and the answer names that server. Upstream keeps one loaded language model for every request. A request of a user to the language model goes to the local model, to the server of the deployment with its key, or to his own server with his own key; where the server or key of another user is loaded, Maestro loads his own model first, and no load of another user changes the model before his request is sent. His settings file sets only what Maestro stores for him there, never a setting of the machine.
- **Jobs and queues.** Every job records its user in the journal in `MAESTRO_QUEUE_DIR`. A user lists, reads, retries, cancels and dismisses only his own jobs, and a job of another user answers 404. The start of the Studio queue releases the held jobs of the requesting user only, and only his own held or running work keeps him from deleting a workspace. Each user's Director queue runs in a worker of its own and stays as he left it while another user works with his; the projects of all queues still render one after the other on the GPU.
- **File access.** For every file a request or job of a user opens, lists, creates, copies, moves or deletes, and for every path a program it starts names, Maestro checks the path with every link resolved. A path in the folder of another user, a link out of the own folder, and the uploads Maestro keeps for work without a user answer 403 `Access refused:`. So do the files Maestro keeps for every user in `MAESTRO_QUEUE_DIR`: the configuration of the deployment, the journal and the credentials of Agent Access, the Studio queue, the keys of the push notifications and the remote access, and everything beside the app directory there; only the module of Maestro that keeps such a file reaches it. The key files of the `MAESTRO_<SETTING>_FILE` variables and the environment of a process in `/proc`, which holds `MAESTRO_CONFIG`, answer 403 for every user. Before a request runs, Maestro reads every path it names in its URL path, in the names and values of its query, and in its body, which it reads as JSON whatever its `Content-Type` says, keys included, and as a form or multipart body with the parser of Maestro's routes. Each path counts as written, against the user's folder, and with every link resolved, and a relative path of the query or the body also in the app directory, where native code opens it: a path in the folder of another user, in `MAESTRO_QUEUE_DIR`, in Maestro's own files, in a key file or the environment of the deployment, or one with a `..` part answers 403 at once. Maestro also checks every absolute path inside a longer text, such as a title the editor hands FFmpeg: a text that holds a path in the folder of another user, in `MAESTRO_QUEUE_DIR`, in `/proc`, `/dev` or `/sys` answers 403. A `data:` URL passes only as `data:<type>;base64,<base64 characters>`, as a browser writes an image; FFmpeg reads any other `data:` URL by its content, such as a playlist whose entries open local files, so it answers 403. This also covers tools that open a file in native code without a check of Python, such as the batch Outpaint, which opens its videos with OpenCV. While the request runs, a file outside his folder that it names is refused as well; the character library and the model folders stay readable for everybody, also through `ckpts` in `MAESTRO_QUEUE_DIR`, and a program Maestro starts reads a model there as its input after `-i`, as ffmpeg does, or as an argument of ffprobe. A file opened for reading is checked again afterwards: Maestro compares it with the file at its path by device and inode, so a link swapped after the first check is refused. A file opened for writing is opened at the checked path, with no link followed in any part of it, and emptied only once it is open, so a link swapped after the check creates and empties no file.
- **Programs of a user.** Every program a request or job of a user starts, such as ffmpeg, runs under a Landlock rule set of the kernel, which the program cannot leave. It reads and runs the system folders `/usr`, `/lib`, `/bin`, `/sbin`, `/etc`, `/opt`, `/var`, `/run`, `/proc` and `/sys`, and the app directory except the files Maestro keeps for every user and the folders it keeps per user; it changes the user's folder, the temporary folder, `/dev`, the model libraries `ckpts` and `loras`, and the files Maestro writes there for every job, such as the runtimes of models. The caches of Triton and Inductor hold compiled code Maestro's own process loads for every user, so they lie in Maestro's home, `/opt/maestro/home/.triton/cache` (`TRITON_CACHE_DIR`) and `/opt/maestro/home/.cache/torchinductor` (`TORCHINDUCTOR_CACHE_DIR`), which a program of a user reads and does not change. The compilers whose output lands there start without the rule set, as Maestro's process runs, and keep their temporary files in `/maestro-tmp`: Python's `tempfile` of these modules creates its files there, and `TMPDIR`, `TMP` and `TEMP` of each start name it, so gcc writes its assembly, object and resource files there too. The image creates `/maestro-tmp` for the user Maestro runs as, with mode 0700, outside every folder a program of a user reads or changes, so a program of a user neither reads nor changes it; Maestro does not start where it lies in a folder a program of a user reads or changes, such as `/opt`, the temporary folder, `MAESTRO_HOMES` or `MAESTRO_QUEUE_DIR`, or holds one. These compilers are gcc, which Triton's `triton/runtime/build.py` starts for the launcher of a kernel, ptxas, which `triton/backends/nvidia/compiler.py` starts for its cubin, the C++ compiler, nvcc and the linker of Inductor and the compiler of its Halide backend (`torch/_inductor/cpp_builder.py`, `torch/_inductor/codecache.py`), and Inductor's compile workers (`torch/_inductor/compile_worker/subproc_pool.py`). Maestro recognizes such a start by the module of Triton or torch that calls `subprocess`, in a user's job and without a user; the same program started by other code runs under the rule set in a user's job. The servers every user shares, llama-server, the Qwen4 worker and the SAM server, get the same three variables when they start, with a user and without one, because the Qwen4 worker builds the launchers of its Triton kernels in its own process. The code of these servers in Maestro creates its temporary files beside their target, never in the temporary folder: the downloads and builds of llama-server in its `bin` folder (`services/llm_service.py`, `services/llama_linux_runtime.py`), and the setup of the Qwen4 kernels beside their runtime (`services/qwen4_wangp.py`). A file in another user's folder, in Maestro's own files or in the character library opens for writing with `EACCES`, and a file of another user or of `MAESTRO_QUEUE_DIR` beside the app directory does not open at all. Maestro builds the rule set with `landlock_create_ruleset` and `landlock_add_rule` and starts the program through `/usr/local/bin/maestro-landlock-exec` (`bin/landlock-exec.c`), which sets `prctl(PR_SET_NO_NEW_PRIVS)`, applies the rule set with `landlock_restrict_self` and runs the program, so no Python code runs between the fork and the program. From Landlock ABI 4 on, the rule set also names the TCP ports the program connects to, on any host: 53 for name lookups over TCP, 80, 443, the ports of the proxies in `HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY` of its environment, and the port of each open relay of the web clip import that Maestro started for the same user, through which ffprobe and ffmpeg read his clip; a connect to any other port, such as that of SAM, llama-server or Maestro itself, fails with `EACCES`. yt-dlp of the web clip import, and pip, uv and huggingface_hub in the setup of the Kandinsky upscaler and of MAGI-2, connect on 443. The servers every user shares, llama-server, the Qwen4 worker and the SAM server, run without the rule set, with the fixed arguments Maestro gives them; a segmentation of SAM names a video of the user's own folder only. The still of a video character, which ffmpeg writes into the character library, is made without a user, from and into the files of the library only.
- **Kernel and seccomp.** The homes need Landlock ABI 3 or later, Linux 6.2 or later, because Landlock restricts truncate from ABI 3 on, and a seccomp profile that allows `landlock_create_ruleset`, `landlock_add_rule` and `landlock_restrict_self`; no capability is needed. Landlock restricts the TCP connections of a program from ABI 4 on, Linux 6.7; with ABI 3 the network of a program of a user is not restricted, and the start log says so. The start log names the ABI it measured. TESTS.md names the ABI and the Docker version of the test runs, under the default seccomp profile of Docker.
- **Titles of the editor.** Maestro escapes a title of the editor for FFmpeg's `drawtext` as FFmpeg's rules for quoting and escaping in a filter graph require, so a title with `'`, `:`, `,`, `;`, `[`, `]`, `\`, `%` or a line break is drawn as written and adds no filter; no title is refused for its characters. The image carries the font DejaVu Sans, which the export of the editor names for its titles.
- **Files.** Maestro creates files with umask 0007, readable and writable for their owner and group. In the cluster the homes carry a POSIX default ACL that gives group `shared-access` (gid 500) `rwx`; the container user `somebody` (uid 100) belongs to that group, and the files Maestro creates there keep the ACL. A user's settings and presets files are created with mode 0660, so group 500 reads and writes them through the ACL, and others have no access.
- **Refused routes.** `app/maestro_routes.py` lists every route of Maestro with what it reaches: the user's own folder and settings, a job, pipeline or queue entry that Agent Access hands to its owner only, what every user may read, the download of missing model files, or refused. A route the list does not name, such as one a new upstream version adds, answers 403 until it is reviewed, and the runtime contract names it. Upstream keeps the data of these routes in one place for every user, so they answer 403: the classic interface at `/classic/`, Worlds, the text of the running language model request at `/api/v1/llm/stream-status`, character transfers, ComfyUI, music training, and adding, changing and deleting characters, recipes and music styles, also a character from a web clip. Reading these libraries stays. The routes that change the machine every user shares answer 403 as well: system configuration and detection, push notifications, the notification sound of the host, remote access, LoRAs, imports from Hugging Face and Civitai, reloading and deleting models, the check for checkpoint updates, stopping a model download or any download, releasing the models of the machine, unloading the models of a remote server, and the owner settings, sign-in, grants and clients of Agent Access; the operator sets these in the deployment. Two routes change what every user shares and stay open to every user. The download of a model at `/api/v1/models/{model_type}/download` is the one route that changes the model library: upstream fetches only the files it does not find, from the URLs of the model definition; where a file has the name of a folder the download needs, upstream removes that file. Unload at `/api/v1/llm/unload` unloads the one language model of the process, which the next request of any user loads again. `/api/v1/llm/status` names the loaded model, its provider and its device only to the user whose request loaded it; every other user sees whether a model is loaded. A model guide a user generates at `/api/v1/checkpoints/{model_type}/generate-guide` goes to `.maestro/settings/checkpoint_guides/<model type>.json` in his folder with mode 0660; his prompt enhancement, the prompt enhancer of his Studio jobs and the Director read it, otherwise the guide of the finetune definition of the deployment, which no user writes. A clip preview of the editor at `/api/v1/editor/media/from-url` answers only the user who opened it; its preview, import and close answer 404 to every other user, as for an expired preview. Upstream's limit of 12 open clip previews counts per user: a new preview closes the oldest one of the same user, never one of another user. A request that names a path in `/proc`, `/dev` or `/sys`, also through a link in the user's folder, answers 403, and so does a text that starts with a protocol of FFmpeg that opens local files, such as `file:`, `concat:` or `subfile,`, or with a link of another scheme than `http://` and `https://`. A user's request or job writes nowhere in the app directory but in the files Maestro writes there for every job, its timings, compiled kernels and runtimes, which no request may name. Every answer to a user carries `Cache-Control: private`, also one upstream marks `public`, such as a preview of the editor, so a shared cache hands it to no other user. For a user, the Storage Manager shows only duplicate model files in his own folder. Upstream removes copies only in its model folders and in linked installs, so his list is empty and the cleanup removes nothing for him; a file of another user or a model file of the deployment answers 403 and stays.
- **Start.** An invalid value of a variable stops the start with `[maestro-serve] configuration error:` and the variable: `MAESTRO_HOMES` that is no absolute path of a directory, neither `MAESTRO_TRUSTED_PROXIES` nor `MAESTRO_NETWORK_USERS` naming a network, two networks that overlap, and `MAESTRO_CONFIG` that sets `save_path`, `image_save_path` or `audio_save_path`. Where the kernel or the seccomp profile of the container refuses Landlock, or the kernel has a Landlock ABI below 3, the start stops with one line `[maestro-users] Landlock cannot be applied:` that names the error number and its likely cause, such as a kernel without Landlock or a seccomp profile that refuses its calls; where it applies, Maestro logs `[maestro-users] Landlock applied with ABI <n>`, with ABI 3 followed by `; the network of a program of a user is not restricted, …`. `MAESTRO_HOMES` and `MAESTRO_QUEUE_DIR` must lie outside the temporary folder, which every program of a user changes. The check of the `HEALTHCHECK` from inside the container needs no user. Maestro reads no machine id in this mode, so every start removes the binding of the Agent Access settings, and Maestro binds them again.

Trade-off: every peer in a network of `MAESTRO_TRUSTED_PROXIES` can name any user in the header, and every peer in a network of `MAESTRO_NETWORK_USERS` is that user. A network of `MAESTRO_TRUSTED_PROXIES` must therefore hold the proxy alone, and a network of `MAESTRO_NETWORK_USERS` the agents of its user alone; a peer in any other network gets 403.

Limitations:

- All users share one GPU, and the state of the running generation is the same for every user.
- A local language model is one for the machine. On a shared GPU host, the device a user chooses for it in Settings, GPU or CPU, changes the model every user's requests run on.
- Users with servers of their own take turns: before a request, Maestro loads the requesting user's model where another user's server is loaded, and that load waits until the running requests to the language model are done.
- The check of a path runs before a listing, a copy, a move or a delete; a link put in place between that check and the call is followed. An open is checked again afterwards, and a write follows no link.
- Where a program Maestro starts writes a file the request names is unknown to the check: every argument except the program, the input after `-i` and the arguments of ffprobe counts as a write, so a request that names a model for another program to read gets 403.
- Whether a file of a given name exists in the folder of another user is not hidden from a route that tests a path from the request; its content is.
- Upstream offers no setting for the output folder outside the workspaces, so a user moves his outputs with a workspace.
- A path the request names counts as written in the request, or as an absolute path of it. A request body larger than 32 MiB answers 413, unless it is a multipart upload with a file: Maestro reads its text fields, up to 1 MiB each, and the name of each uploaded file, and keeps the upload in a temporary file until the request ends. A request that names more than 10000 paths or nests deeper than 64 levels, and a multipart body its parser cannot read, answer 413 as well. A text of the request with `/` and a `..` part, or `..` alone, also in a prompt, refuses the request, and so does a prompt that starts with `file:`, `concat:` or another protocol of FFmpeg that opens local files. A file elsewhere on the machine, outside the homes, `MAESTRO_QUEUE_DIR`, `/proc`, `/dev` and `/sys`, that the request names is refused only where Python or a program Maestro starts opens it, so a tool with native code, such as OpenCV in the batch Outpaint, reads it. A path a route builds from a part of the request, and a path a job keeps from its request and opens later, is checked by where it lies: in the folder of another user, in Maestro's own files or beside the app directory it answers 403, elsewhere it passes.
- Upstream downloads the files of a model from a subfolder of its repository through one temporary folder, which it removes afterwards, so two downloads of different models at the same time can break each other.
- The Director's rendering needs a GPU and is not measured; the tests cover the choice of the user and his folder up to the rendering.
- A program under Landlock reads `/proc`, so it sees the command lines of the programs of other users, such as the paths an ffmpeg of another user names.
- The programs of all users share the temporary folder and the caches Maestro writes for every job, such as compiled kernels.
- The worker of MAGI-2 and the audio.cpp server of Fish Small keep the rule set of the first user whose job starts them.
- Trade-off: the runtimes of MAGI-2 (`cache/magi2`), of the Kandinsky upscaler (`cache/kandinsky-sr` in `MAESTRO_QUEUE_DIR`) and of Fish Small (`.cache/audiocpp`) stay writable for a program of a user. The first job that needs one installs it with uv and pip under the rule set of its user, and the workers of MAGI-2 and of the Kandinsky upscaler write their caches of Triton, Inductor and Hugging Face into the same folders while they run. So a compromised program of alice can change code that later runs in bob's job under bob's rule set, which reaches bob's folder and port 443: the Kandinsky worker runs once per job, while the worker of MAGI-2 and the audio.cpp server of Fish Small keep running between jobs. The setup could run without a user, as the still of a video character is made, and the runtime could then be read-only for a program of a user while the caches of the workers stay writable; that split is not built, because no runner has the GPU to test the workers with it.
- A compile through `torch.utils.cpp_extension` is not recognized as a compiler start: in a user's job its compiler runs under the rule set and fails to write its build folder. Upstream calls it only for the CUDA kernel of BigVGAN, which IndexTTS2 turns off (`use_cuda_kernel=False` in `models/TTS/index_tts2/pipeline.py`).
- Where the deployment sets `TORCHINDUCTOR_WORKER_START=spawn`, Inductor starts its compile workers through `multiprocessing` and not through `subprocess`, so Maestro does not recognize them as a compiler start: they get no `TMPDIR`, `TMP` or `TEMP` of `/maestro-tmp`, and their compilers write their intermediate files into the temporary folder. The image and the README examples do not set it.
- Maestro applies the rule set and `/maestro-tmp` to the programs started through `subprocess`. The other ways to start a process stay outside it, and none of them runs in a user's job today:
  - `multiprocessing` with the spawn context starts one process per further GPU in the engine of YuE2 (`models/TTS/yue2/_engine/engine/llm_engine.py`) and of nano-vLLM (`shared/llm_engines/nanovllm/engine/llm_engine.py`), whose tensor parallelism upstream sets to 1, and in the video predictor of SAM3 (`preprocessing/sam3/model/sam3_video_predictor.py`), whose only caller, the SAM server, asks for one GPU. Such a process would run upstream's own Python with the configuration of the engine, which names the model and no path of a request.
  - `os.system` and `os.popen` start `/bin/sh`, which the image does not contain, so they fail; upstream's `setup.py` clears the screen of its environment manager this way, outside the server.
  - In the libraries of the image, `multiprocessing` with spawn or forkserver, `ProcessPoolExecutor`, `os.exec*`, `pty.spawn` and `_posixsubprocess.fork_exec` appear only in command line tools, examples and functions upstream does not call: the TunableOp tuning and the distributed tools of torch, joblib's loky, `parallel_map` of SpeechBrain, fontTools, Cython, `show` of Pillow and the video tools of Taichi. No code calls `os.posix_spawn`. Inductor's own pool is the case of `TORCHINDUCTOR_WORKER_START` above.
- Landlock restricts the TCP connections of a program only: UDP and Unix sockets stay open to it, and so does listening on a port.
- A link on another port than 80 or 443, such as `https://host:8443/…`, fails where yt-dlp or ffmpeg of a user opens it itself; the web clip import reads such a link through its relay and works.
- A program of a user reaches every service on port 80 or 443 in the networks of Maestro's container.
- Landlock ABI 6 can keep a program from sending signals to processes outside its rule set; Maestro does not use it.
- A model that starts its workers with Python's multiprocessing, such as YuE2 with nanovllm and `tensor_parallel_size` above 1, starts them without the rule set.
- Maestro decodes videos with OpenCV, decord and PyAV in its own process, the process of every user. The image's OpenCV 4.13 corrupts its heap and ends that process on an AVI that FFmpeg decodes into uncompressed 24-bit rows from the bottom (BUGS.md › B20). With `MAESTRO_HOMES`, `cv2.VideoCapture` reads the first MiB of the file the way FFmpeg's AVI demuxer reads its headers and refuses such a stream with «Video refused: … convert it to MP4»; an AVI whose headers run past that MiB is refused as well. These gaps remain:
    - A video that makes a decoder fail in another way still reaches it.
    - The file can be swapped between the guard's read and OpenCV's open. That ends the process for every user, but gives the user no data of another user.
    - SAM (`services/sam/sam_service.py`) decodes its videos in a process of its own, which Maestro starts without the guard, so one user's video ends SAM for every user.
    - The guard reads local files only, and a request may name a link with `http://` or `https://`. One route passes such a link to `cv2.VideoCapture`: `POST /api/v1/generate` hands `video_guide` to upstream's `generate_video`, which opens it for the model Hunyuan Video Custom Edit. That code reads only the frame count, and opening such a video and reading its frame count does not end the process (measured); a frame read there would.
    - The guard steps through some chunks differently from FFmpeg, so an AVI crafted for that purpose can still pass the check. Like a file swapped after the check, that takes a deliberate act.
    - Only a decoder in a process of its own per capture closes these gaps.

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

`npm run build` builds the image with Docker Compose and starts over up to three times when the build fails, because a name lookup or a download that breaks off ends the whole build while the finished steps stay cached; `npm test` runs every suite. None of them needs a GPU, because the build hosts and the GitHub runners have none. The image contract does not build the image; it checks the image of the last `npm run build`. `npm test` is `npm run test:contracts`, suites 1 to 7 below, followed by `npm run test:e2e`, suite 8, and `npm run test:homes`, suite 9. `npm run test:e2e:image` runs suite 8 on the image `mwaeckerlin/maestro` as it is, without building it, `npm run test:e2e:image:songs` its tests of the base path and the song writer, and `npm run test:e2e:image:enhancement` those of the prompt enhancement; `npm run test:homes:image` runs suite 9 on that image; `tests/run-e2e.sh` and `tests/run-homes.sh` read the image to test from `E2E_IMAGE` and hand their arguments to pytest.

GitHub Actions builds the image and publishes it on Docker Hub on every push to `master`, and in an hourly check when upstream Maestro, a base image or a download changed or the image is a week old ([.github/workflows/docker.yml](.github/workflows/docker.yml), the reusable workflow of [mwaeckerlin/scratch]), natively for `linux/amd64` and `linux/arm64`. After the build, `npm run test:contracts`, `npm run test:e2e:image:songs`, `npm run test:e2e:image:enhancement` and `npm run test:homes:image` run in jobs of their own on each architecture, against the image the build pushed, and the image is published only when all of them pass. Each build is published as `latest`, as the day of the build (`20261130`), as the version of `package.json` (`1.0.15`) and as both together (`1.0.15-20261130`), so a rebuild of the same version stays addressable.

`npm test` runs, and fails on any single error:

1. **Docs contract** (`tests/docs-contract.sh`) — every feature has a test, no test is skipped.
2. **Pipeline contract** (`tests/pipeline-contract.sh`): no npm script of the tests builds an image.
3. **Compose contract** (`tests/compose-contract.sh`): the published port takes its host address from `BIND_ADDRESS` and is on every address while it is unset.
4. **Upstream layout contract** (`tests/upstream-contract.sh`): the helper finds `launcher_profile.js` where upstream keeps it now and where it kept it before, and `bin/upstream-patch.py` patches a sample source, stops with the file and line where a place it edits changed or the readiness check of a download lacks its place, and stops on a module it cannot read.
5. **Image contract** (`tests/image-contract.sh`) — no shell, no busybox, no perl in the image.
6. **Runtime contract** (`tests/runtime/check_runtime.py`, inside the image) — the upstream Python and PyTorch builds, every requirement installed and importable, ffmpeg, gcc, git and ldconfig without a shell, the launcher, every call of the language model in the API, the prompt enhancement and the check of a song's choice in a worker thread, the pool of these threads beside a full default pool and its size from `MAESTRO_LLM_THREADS`, a load of another model that waits for a running generation, what the song writer sends for each thinking level, a song Anthropic cut off at Max tokens, the download of chatterbox against the recorded file list of its Hugging Face repository, and the per-user homes: the settings and user names they accept, the user of a request or its 403, the folder of a user, the settings, presets and workspace of each user over the defaults of the deployment, the delete of a workspace beside another user's held job, the list and the cleanup of duplicate models in the user's own folder only, the keys of the deployment kept from a server of a user, Load and the model guide with the server of the deployment, with a server of the user and the key of the deployment (403), and with his own key, the request of one user to the language model while another user's server is loaded, the jobs that run as their owner whoever starts them, the paths below the app directory that lie in the user's folder, the refused file accesses, the files Maestro keeps for every user, which only their own modules reach, the key files and the environment of the deployment, the paths a request names in its URL path, query and body, whatever its `Content-Type`, and the refusal of a request that names a path of another user, of the queue directory, of a key or with `..` before it runs, also as a relative path in the app directory, the 413 of a body over 32 MiB that is no multipart upload, of too many paths, of too deep a nesting and of an unreadable multipart body, every answer marked `Cache-Control: private`, every route of `launch.py` and the routers of its services on the reviewed list of `app/maestro_routes.py` and a route the list does not name refused, the settings files with mode 0660, the model guide of a user in his own folder, which his prompt enhancement reads and another user's does not, beside the unchanged guide of the deployment, the inputs and outputs of a program, the check of an opened file by device and inode, a write through a swapped link, and a delete by names relative to a folder, threads and pools that run as their user, each Director pipeline, Final and Director queue as its user with its folder through upstream's queue loop and `start_pipeline` up to the rendering, with two users' queues side by side, the start with `MAESTRO_HOMES` from the queue directory with `/state` and `/output` untouched, and the start without it, unchanged.
7. **Start contract** (`tests/run-start.sh`) — the image started with the `docker run` above, without a GPU. Maestro needs an NVIDIA GPU to start: upstream's `app/wgp.py` calls `torch.cuda.get_device_capability()` while it is imported, and without a driver the start ends with «Found no NVIDIA driver», measured on an amd64 host without a GPU. The contract passes when the start gets through the volumes, `MAESTRO_CONFIG` and the import of the engine and stops at exactly that point.
8. **Base path, song writer and prompt enhancement e2e** (`tests/e2e/`) — the interface of the image behind Traefik with a stripped prefix, driven by Chromium. A harness serves the real interface, answers the test requests and runs both song writers of the image's `launch.py`, Write Song and the Director's music track, and its prompt enhancement with upstream's guard against a running generation, against [LiteLLM] with `qwen3:0.6b` on [Ollama], on the CPU, reached through LiteLLM's `openai` provider at Ollama's `/v1`; for the provider refusal of the prompt enhancement, LiteLLM sends the model `refused` to `tests/e2e/fake-llm`, which refuses it with HTTP 400; the test prints the thinking tokens each thinking level costs. The real model also stops at a Max tokens of 16, runs past a read timeout shortened to 1 second and writes a song while the server answers other requests. `tests/e2e/fake-llm` relays the requests to LiteLLM and keeps them, delays the list of models for one test, and answers itself only for an answer without [STYLE] and [LYRICS] and for an empty answer, as OpenAI-compatible models, because a small model gives neither on demand.
9. **Per-user homes e2e** (`tests/homes/`) — Maestro with `MAESTRO_HOMES`, as uid 100 with gid 500, behind Traefik with `forwardAuth` to a real [Authentik] outpost of the newest release, driven by Chromium. Authentik's blueprint creates the users alice, bob, mallory and carol; each signs in through Authentik's login page. A harness serves the image's `launch.py` routes of the gallery, the files, delete, favourites, the jobs, the uploads, Settings, presets, workspaces, the Studio queue, workspace delete, the ACE Music terms, the drafts of the language model, the editor, Load of the language model, the guide of a checkpoint, the list and the cleanup of duplicate models, the probe of an Animate control video and the batch Outpaint, which open any file the request names, the second with OpenCV, behind the launcher's `UserScope`, with `maestro_users.install` as the launcher calls it, and a generation stand-in writes a file where the job says, as suite 8 replaces the engine, because no runner has a GPU; stand-ins of refused upstream routes, of the classic interface and of a route no review lists answer 200 where a request reaches them. The homes belong to uid 100 and group 1000 with mode 2770, and their owner sets the POSIX ACL of the cluster with `setfacl`, `g:500:rwx` and the same default entry, without root. The tests read as uid 2000 in group 500 alone. They check that the homes carry that ACL and the files Maestro writes keep it, that each user's output, upload, settings and API key, preset, workspace, held Studio job, acceptance of the ACE Music terms, draft and editor file is his own, that another user's held job does not block his workspace delete, and that another user neither lists it nor opens it by id or by name, that background work writes into the folder of its user, that the owner lists, reads, retries and deletes his own, that a link out of the folder is not followed, that a user without a folder gets 403, that a peer outside the trusted networks gets 403 whatever header it sends, that the network of an agent is the user it maps to, that the routes with the data of every user or of the machine, and a route no review lists, answer 403, that his settings and presets files give group 500 read and write through the ACL and others nothing, that the batch Outpaint answers 403 for a video of another user, by its absolute path and through `../`, leaves it as it is and writes nothing into his folder, while the frame of his own video lands in his folder, that Load and the model guide answer 403 where they would send the key of the deployment to a server the user set and work with the server of the deployment or with his own key, that the Storage Manager lists no duplicate model of the deployment for a user and its cleanup leaves another user's file and the files of the deployment, in the queue directory and in the model folder, in place, and that a path the request names opens no file outside the user's folder: the journal, the configuration of the deployment, a path through `../`, a link and a file of the machine, while his own file and a model of the deployment are read.

The running Maestro server is not measured: it needs an NVIDIA GPU, and no build host or runner has one. The start contract covers the start up to the question for the GPU, the e2e suites cover the interface, the song writer, the prompt enhancement and the per-user homes.

## Internals

### Build stages

1. **`build`** — `mwaeckerlin/ubuntu-very-base` with the build tools, [uv], the upstream source (`MAESTRO_SOURCE`, fetched by BuildKit, which compares the remote commit on every build) and the virtual environment with upstream's Python version.
2. **`install`** — the steps of upstream's `install.js`: `requirements.txt`, PyTorch with xformers and Triton from `torch.js`, the optional acceleration and GGUF kernels, `maestro-seedvc`, the React interface with the [upstream patches](#upstream-patches), type-checked and built with relative asset URLs and the base path script, and the patches of `launch.py`. `bin/upstream-install.py` reads every version from the launcher files, so no version number is written in this repository. `bin/collect-runtime.py` then collects the shared libraries of every binary, ffmpeg with the font DejaVu Sans of the editor's titles, git and gcc into the directory the final stage copies, and refuses a result that contains a shell.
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

Upstream's prompt enhancement sends `presence_penalty` and `frequency_penalty`. LiteLLM 1.116 passes both on to a model served by Ollama through `ollama_chat`. Older versions refuse `presence_penalty` there with HTTP 400, which ends in `enhance.provider_error` with LiteLLM's message; `drop_params: true` under `litellm_settings` of LiteLLM's configuration drops it.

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

[Authentik]: https://goauthentik.io "Authentik, the identity provider"
