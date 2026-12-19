- 2026-12-19 **1.0.33**
    - With `MAESTRO_HOMES`, an AVI that FFmpeg decodes into uncompressed 24-bit rows from the bottom is refused with «Video refused: … convert it to MP4» before OpenCV opens it (B20): the image's OpenCV 4.13 corrupts its heap reading such a frame and ended Maestro's process for every user, as in the batch Outpaint. Maestro reads the headers in the first MiB of the file the way FFmpeg's AVI demuxer does, in each of its form types and wherever the stream headers stand, and refuses an AVI whose headers run past that MiB. The README names under Limitations the gaps that remain: other videos that make a decoder fail, a file swapped after the check, SAM's own process, and a link in the request
    - The e2e harness runs upstream v4.6.0's check of the images a request of the text generation route attaches, which `llm_generate` calls on every request, with the join it checks each image with, and the enhancement with WanGP's enhancer and the transcript of the source audio, which the prompt enhancement calls; before, a second model call while the model wrote a song answered 500
    - The homes setup writes `clip.avi` with its rows from the top, which OpenCV reads, and `bottom-up.avi` with its rows from the bottom, which Maestro refuses
    - The homes test of upstream's probe of an Animate control video expects upstream v4.6.0's answer 200 with the length of the PNG the setup writes as the model of the deployment, and 400 without a refusal for `notes.txt`
    - The homes test of the settings of each user checks that bob's settings file holds nothing of alice's; an earlier test leaves him a file of his own
    - TESTS.md names the Landlock ABI and the Docker version of the test runs: ABI 8 under Docker 28.0.4 on the GitHub runners, and under Docker 29.1.3 on the development host

- 2026-12-19 **1.0.32**
    - With `MAESTRO_HOMES`, Maestro starts on upstream Maestro v4.6.0, which brings FastAPI 0.163 (B17): from FastAPI 0.137 on, a router of `include_router` keeps its routes, so the per-user homes find the close route of the clip import there and put their endpoint into that router, and the check of a request reads the route an included router serves; before, the start stopped with «launch.py has no route DELETE /api/v1/editor/media/from-url/{preview_id}»
    - A user's write into his own folder is no longer refused as a write into the app directory where `MAESTRO_HOMES` lies in the app directory (B18)
    - A path with a link followed by `..`, such as `<folder>/link/../x`, is checked where the kernel resolves it, beside the target of the link, so a new folder, a rename, a replace or a delete through it no longer reaches another user's folder (B19)
    - A route of FastAPI's `APIRouter.frontend`, which serves where no other route matches, answers 403 for a user, and the runtime contract fails on such a route in Maestro's code, as on any route no review lists
    - The runtime contract serves the routes of the clip import from an included router, refuses a folder, a rename and a replace through a link to another user's folder and `..`, and checks that a folder of Triton's cache in the app directory is refused and a folder in the runtime of MAGI-2 is not
    - The e2e harness runs upstream v4.6.0's song writers with the writer guide of ACE Music, the check of its terms and the names `launch.py` imports from its handler
    - The provider refusal of the e2e prompt enhancement test uses the model `refused`, which LiteLLM sends to `tests/e2e/fake-llm` and fake-llm refuses with HTTP 400, in place of `ollama-chat`: LiteLLM 1.116 passes `presence_penalty` on through `ollama_chat`, where older versions refused it. The README says so

- 2026-12-19 **1.0.31**
    - Per-user homes (F21): with `MAESTRO_HOMES`, every request belongs to the user the Authentik outpost names in `X-authentik-username` (`MAESTRO_USER_HEADER`), counted only from a network in `MAESTRO_TRUSTED_PROXIES`, or to the user of its network in `MAESTRO_NETWORK_USERS`; every other request gets 403, and there is no default user
    - A user's outputs, Director queue and productions go to `<MAESTRO_HOMES>/<user>/<MAESTRO_HOME_SUBDIR>` (default `ai/maestro`), which the operator creates and Maestro never does; a missing folder or one reached through a symbolic link refuses the user with 403. The gallery, files, delete, favourites and jobs work on the user's own folder and jobs only, another user's answer 404, and every job records its user
    - Each user has his own uploads, Settings with the API keys he enters there, presets, workspaces, acceptance of the ACE Music terms, drafts of the language model, editor records, gallery thumbnails and the model guides he generates, which his prompt enhancement reads before the guide of the deployment, kept in the folder `.maestro` of his folder; defaults for everybody come from the deployment, and a key of the deployment goes to the server of the deployment only: Load of the language model and the guide of a checkpoint answer 403 with the server where they would send it to a server the user set. A request of a user to the language model never goes to another user's server or with another user's key: where one is loaded, his own model is loaded first. Another user's upload or draft answers 404, and changing the workspace stays inside the user's folder
    - Jobs, Director projects with their Finals, Director queues and work in threads of their own run with the folder and settings of their user, also when another user or nobody starts them; the start of the Studio queue starts the held jobs of the requesting user only, another user's held job no longer blocks the delete of a workspace, and each user's Director queue runs on its own without pausing another's
    - Every file a user's request or job touches is checked with its links resolved: a file of another user's folder, a link out of the own folder and the uploads of the time without users answer 403, in the editor and the Director as everywhere else. The files Maestro keeps for everybody in `MAESTRO_QUEUE_DIR`, such as the configuration of the deployment, the journal and the Studio queue, are reached only by the modules that keep them, and the key files and the process environment of the deployment by none; a request whose URL, query or body names a path of another user's folder, of `MAESTRO_QUEUE_DIR`, of a key or with `..` answers 403 before it runs, whatever `Content-Type` its body declares, so a tool that opens a video with OpenCV, decord or PyAV reads none of them either, and a body over 32 MiB that is no multipart upload answers 413; a file opened for reading is checked again by device and inode, and a file opened for writing is opened without following a link and emptied only once it is open
    - With `MAESTRO_HOMES`, Maestro runs from `MAESTRO_QUEUE_DIR` (default `/queue`), creates files with umask 0007, the settings and presets of a user with mode 0660, so group 500 keeps its ACL entry, and never reads or writes `/output` or `/state`; without it, the start is unchanged. Every route of Maestro is on the reviewed list of `app/maestro_routes.py`, and a route it does not name, such as a new one of upstream, answers 403 and fails the runtime contract; every answer to a user is marked `Cache-Control: private`. The classic interface, Worlds, `stream-status`, character transfers, ComfyUI, music training and changes of the character, recipe and music style libraries answer 403, because upstream keeps their data in one place for every user, and so do changes of the machine every user shares, such as the system configuration, LoRAs, model deletes, stopping a download, releasing the models and the owner settings of Agent Access; the download of a model, which adds only missing files from the source of the model definition, and Unload of the one language model stay open to every user; the status of the language model names the model only to the user who loaded it, and a clip preview of the editor answers only the user who opened it; a request that names a path in `/proc`, `/dev` or `/sys`, or a text that starts with a protocol of FFmpeg such as `file:` or `concat:`, answers 403, and a user's request or job writes nowhere in the app directory but in the files Maestro writes there for every job; for a user, the Storage Manager shows only duplicate model files in his own folder, and its cleanup answers 403 for any other file; `MAESTRO_CONFIG` with an output folder stops the start
    - Every program a user's request or job starts, such as ffmpeg, runs under a Landlock rule set of the kernel, which the program `maestro-landlock-exec` of the image applies before it starts the program: it reads the system and the app directory without the files Maestro keeps for every user, and changes only the user's folder, the temporary folder, `/dev`, the model libraries and the files Maestro writes for every job; the character library is read-only for a user's program, and Maestro makes the still of a video character without a user. From Landlock ABI 4 on, such a program connects over TCP only to ports 53, 80 and 443, to the proxies of its environment and to the relay of its user's web clip, so it reaches no local server such as SAM. Where the kernel has a Landlock ABI below 3 the start stops with «Landlock ABI n is below 3 (Linux 6.2)»; where the kernel or the seccomp profile refuses Landlock, it stops with one line naming the error; where Landlock applies, the log names its ABI, and with ABI 3 that the network is not restricted. SAM segments only a video in the user's folder. A user's read of the character library no longer fails on the creation of its existing folder, and `recipes_user`, `settings/music_training` and `settings/music_styles` are no longer files a user's program may change. A text of a request that holds an absolute path in another user's folder, in `MAESTRO_QUEUE_DIR`, `/proc`, `/dev` or `/sys` answers 403, and so does a `data:` URL other than `data:<type>;base64,<base64 characters>`. The transcripts of a user's source audio lie in his folder, and the limit of 12 open clip previews of the editor counts per user
    - A title of the editor is escaped for FFmpeg's `drawtext` as FFmpeg's filter graph requires, so a title with `'`, `:`, `,`, `;`, `[`, `]`, `\`, `%` or a line break is drawn as written; upstream's escape let such a title end the quotes, so its export failed or the title added filters. The image carries the font DejaVu Sans, without which the export of a title failed
    - The per-user homes are mounted on `/home`, as in Unix: the README example mounts `/srv/ceph/home:/home` with `MAESTRO_HOMES=/home`. The home of the user Maestro runs as moves from `/home/somebody` to `/opt/maestro/home` (`HOME`, `RUN_HOME`), where Maestro and its libraries keep their caches, such as `~/.triton/autotune`, `~/.cache` and `~/.config`; Maestro uses nothing in `/home`, and the mount hides the folders the base image keeps there
    - The caches of Triton and Inductor, whose compiled code Maestro's process loads, move from `/tmp/triton` and `/tmp/torchinductor_somebody` to `/opt/maestro/home/.triton/cache` (`TRITON_CACHE_DIR`) and `/opt/maestro/home/.cache/torchinductor` (`TORCHINDUCTOR_CACHE_DIR`), and `cache/triton` of the app directory is no longer a file a user's program may change. The compilers of Triton and torch, gcc for a launcher, ptxas for a cubin, Inductor's C++ compiler, nvcc, linker and Halide compiler and its compile workers, start without the rule set when Triton's or torch's own module starts them, also in a user's job, and keep their temporary files in `/maestro-tmp`, which a user's program neither reads nor changes, through Python's `tempfile` and through `TMPDIR`, `TMP` and `TEMP`, which gcc uses for its assembly, object and resource files; with a user and without one, and also the shared servers such as the Qwen4 worker, which build the launchers of their Triton kernels in their own processes. So no program of a user writes or swaps compiled code Maestro's process or a shared server loads. The README names under Limitations that the runtimes of MAGI-2, the Kandinsky upscaler and Fish Small stay writable for a user's program, and that compiles through `torch.utils.cpp_extension` and compile workers started with `TORCHINDUCTOR_WORKER_START=spawn` are not recognized, and which starts of a process outside `subprocess` the code holds, none of which runs in a user's job
    - YuE2 generates with an audio prompt again: the image carries its score packages mir_eval, pretty_midi, mido and importlib_resources; before, YuE2 tried to install them into Maestro's Python environment at the first such job, which the user of the container cannot write, and the job failed
    - `npm run test:homes` runs Maestro with the homes behind Traefik and a real Authentik outpost and signs alice, bob, mallory and carol in through Chromium; its homes carry the POSIX ACL of the cluster, which their owner sets without root; the pipeline runs it on the pushed image (`npm run test:homes:image`), and `npm test` includes it

- 2026-12-12 **1.0.30**
    - The pipeline tests the image in parallel jobs: after the build of each architecture, one job runs the contracts (`npm run test:contracts`), one the e2e tests of the base path and the song writer (`npm run test:e2e:image:songs`) and one those of the prompt enhancement (`npm run test:e2e:image:enhancement`) on the pushed image, so that no job runs the whole of `npm test`; before, the build job ran it and took 25:56 on amd64 for 1.0.28, and 30:13 on arm64 until the e2e suite failed
    - `tests/run-e2e.sh` tests the image `E2E_IMAGE` names as it is, without building it, and hands its arguments to pytest, so a run can test a part of the suite
    - «Enhance prompt» returns a prompt with a model that thinks first: each request of the enhancement asks for Max tokens, 8192 by default, for thinking and prompt together, and while the user enters no Max tokens a request for which the studio asks more, such as for speech, keeps its limit; before, it asked for 512 tokens, the thinking used them all, the route answered 200 with an empty prompt, and the interface put it in place of the user's prompt
    - «Prompt enhancement settings» below the prompt offers the language model, the thinking level from off to high with the model's default, and Max tokens, as the song writer does; the browser keeps the choice apart from the song writer's, `services.enhance_max_tokens` sets the default of Max tokens, and an OpenAI-compatible provider receives the level as `reasoning_effort`; where upstream's `services.enhance_llm_model_id` names a model, the settings offer that local model only, because upstream runs the enhancement with it on the local provider
    - A prompt the model cut at the limit ends in 422 `enhance.truncated` and an empty one in 502 `enhance.empty`, each with a sentence; the interface keeps the prompt and shows the sentence, also upstream's 409 sentence while a generation uses the GPU
    - The prompt enhancement loads the model in the same call as its requests and loads it again where another request unloaded or replaced it in between
    - The e2e LiteLLM reaches Ollama's OpenAI-compatible `/v1` through its `openai` provider for the models `chat` and `chat-large`, as a LiteLLM in front of Ollama offers its models in production, so the e2e tests send what production sends, upstream's penalties included; the third model `ollama-chat` goes through LiteLLM's `ollama_chat` without `drop_params`, which refuses the `presence_penalty` of upstream's prompt enhancement with HTTP 400, and the provider refusal test of the prompt enhancement uses it. The README names `drop_params` for a LiteLLM that serves Ollama through `ollama_chat`

- 2026-12-12 **1.0.29**
    - README and F18 state that Settings shows the 409 sentence for Load only; for Unload, upstream's interface shows «Failed to unload LLM», and the sentence is in the API answer
    - The runtime check of the gate notices a song waiting on the gate through a wrapped wait of its condition instead of private state of Python's `threading.Condition`
    - The e2e LiteLLM samples a request without a seed with seed 7, so Write Song of the interface no longer draws a random seed with which qwen3:0.6b at times repeats itself up to 12288 tokens; the browser test of Write Song ends at the cause the panel shows, and a failed e2e run prints Maestro's whole log with timestamps

- 2026-12-12 **1.0.28**
    - The check of the song writer's choice runs in a worker thread as well: for a model other than the configured one it reads the provider's list of models, which can take up to 10 seconds, and the server answered nothing during that time
    - The calls of the language model that the image moves off the event loop, and both song writers, the Director's music track included, run in a pool of threads of their own, whose size `MAESTRO_LLM_THREADS` sets, 8 by default; before, they shared Python's default pool with the Director, whose jobs hold a thread for up to two hours, so a song could wait for a free thread; an invalid value stops the start with the variable and the value
    - A load of another local model, or an unload of the local model, waits until the running generation is done, and an unload in an async function of the API waits in a worker thread; before, the prompt enhancement could replace the local model while a song was being written. With a local model, submitting a job that loads another model for its prompt enhancement, and the start of a job on the GPU, therefore wait for the running song
    - With a remote provider, the unload upstream runs before every job of the GPU leaves the model to the songs that run and answers at once; before, it emptied the model and the next song failed with «LLM not loaded»
    - With a remote provider, a load of another endpoint, key or provider waits for the running songs, which send to the loaded one
    - Load and Unload in Settings answer 409 with a sentence where they would wait for the language model, because another load or unload runs or a song uses the model they would change, instead of waiting up to 600 seconds while they hold upstream's generation lock
    - An unload without a local server that finds the model unused unloads it in the same step, so a song that starts meanwhile waits and loads the model again
    - «Unload» in Settings during a song with a remote provider answers ok and leaves the model loaded until the idle timer unloads it
    - A song loads the language model in the same call as its request and loads it again where another request unloaded or replaced it in between; after three such changes it reports «song_writer.model_changed» with the sentence to write it again; before, the model could change between the load and the request
    - A song cut off by Anthropic at Max tokens reports «song_writer.truncated» with the figures of the request; before, the cut-off song passed as a complete one
    - A local model that never thinks gets the whole of Max tokens at every thinking level; before, Low, Medium and High shrank its request to 1024 tokens
    - Where the download in Settings › Enabled Models ends without every file of a model, the message names the missing files and the checkpoint folders
    - The e2e suite stops a song at the limit, runs into the read timeout and writes a song beside other requests with the real model; the fake model remains only for an answer without [STYLE] and [LYRICS] and for a slow list of models, and its image is built on `mwaeckerlin/python`

- 2026-12-12 **1.0.27**
    - Write Song in Audio › Music writes the song again with a model that thinks first: the request asks for Max tokens, 12288 by default, for thinking and song together; before, it asked for 1024 tokens, the thinking used them all and Style and Lyrics came back empty
    - The panel «Song writer» above «Write Song» offers the language model, among them every model the remote provider lists, the thinking level from off to high, and Max tokens; the browser keeps the choice for the next song, the Director's «Write Song» and music track use it as well, and `services.song_writer_max_tokens` sets the default of Max tokens
    - Where no song comes back, the panel names the cause with a sentence, and «Technical details» shows the HTTP status, the code and the figures of the request, instead of empty fields: the model stopped at Max tokens, the answer lacks [STYLE] or [LYRICS], the model did not answer within 600 seconds, Maestro cannot reach the provider, the provider refused the request, the provider's list of models cannot be read for a model other than the configured one, no model is configured, a choice or `max_new_tokens` is invalid, or the browser or Maestro does not answer
    - A model the panel does not list, and an invalid Max tokens or `max_new_tokens`, are refused before the model is loaded; before, an unknown model went to the provider, and `max_new_tokens` as text, `null`, `NaN` or `Infinity` answered 500
    - The studio answers its other requests while the language model writes a song, plans a prompt or describes an image, and a new job or a second request to the model does not wait for the song: each call of the model runs in a worker thread of its own; before, the server answered nothing until the model was done
    - `bin/upstream-patch.py` stops the build where a module of `app/services` does not parse, instead of leaving its calls of the model unchecked
    - The download in Settings › Enabled Models fetches chatterbox, and the list shows it as «Downloaded» once its files are there; before, the download fetched nothing and ended with «Download finished but the checkpoint could not be located», because chatterbox names no checkpoint URL and its files come from its family handler, which only loading the model asked for
    - The e2e suite writes songs with LiteLLM and `qwen3:0.6b` on Ollama and prints the thinking tokens of each level; the fake model remains for a song stopped at the limit, an answer without sections and a timeout

- 2026-12-09 **1.0.26**
    - Maestro reads its API keys from files, such as Docker secrets: `MAESTRO_LLM_REMOTE_API_KEY_FILE`, `MAESTRO_OPENAI_API_KEY_FILE`, `MAESTRO_ANTHROPIC_API_KEY_FILE`, `MAESTRO_GOOGLE_API_KEY_FILE` and `MAESTRO_CIVITAI_API_KEY_FILE` name the file of each key, which is applied at every start after `MAESTRO_CONFIG` and wins over it, so no key needs to stand in the environment or the deployment; a missing, unreadable or empty file stops the start with the variable and the path, and the log never shows a key
    - Maestro's settings file, which holds the API keys, is readable for the service user only
    - Maestro restarts in a new container on the same `/state`; before, every start after the first ended with exit 1 and «Agent Access settings belong to another installation», because Maestro took the hostname and the MAC address of the container as its machine id. The image links `/etc/machine-id` to `/state/machine-id`, which the first start writes once. Whenever the id Maestro reads changes (a `/state` of an earlier version, a newly mounted machine id of the host, an empty id file), the start removes the Agent Access binding of the earlier id, and Maestro binds the settings to the current one

- 2026-12-01 **1.0.25**
    - `npm test` no longer builds the image with `npm run build` before the image contract, which checks the image of the build; the extra build resolved the parent images again and could build the whole image a second time in the pipeline
    - Publication diagrams show the run-specific architecture tags and explain that these staging tags remain in the registry. Runtime tags keep their existing names.

- 2026-12-01 **1.0.24**
    - The end-to-end and runtime runs build the image under test themselves: the build of the test stack gives it the tag of the run and the product tag `mwaeckerlin/maestro` at once, the harness and runtime images are built `FROM` the tag of the run, so the image that runs is the image of that build and the pipeline publishes it; the retagging of the shared tag at the start of the run of 1.0.21 is gone

- 2026-12-01 **1.0.23**
    - A failed `compose down` fails the cleanup of the end-to-end and runtime runs and their exit status: the images stay and no later command masks the failure; `npm run test:owned` covers a failed down, an unowned stack and an unreadable listing, and runs in `npm test`

- 2026-12-01 **1.0.22**
    - The ownership check of the end-to-end and runtime runs lists every container with its id and owner label and requires the run's owner on every line, so a container without a label counts as foreign and the stack stays; `npm run test:owned` checks it against a fake docker: a failed listing, no container, own containers, an unlabelled container, and own containers before or after an unlabelled one

- 2026-12-01 **1.0.21**
    - The end-to-end and runtime runs tag the built image `mwaeckerlin/maestro` under a tag of its own before they start, and the harness and runtime images are built `FROM` that tag, so a build of another checkout that moves the shared tag does not change the image under test

- 2026-12-01 **1.0.20**
    - A push never cancels a run that a person started by hand

- 2026-12-01 **1.0.19**
    - A push cancels the running pipeline of an earlier commit of the same branch

- 2026-12-01 **1.0.18**
    - The end-to-end and runtime runs keep their stack when they cannot read the owner labels of the containers: a failed listing no longer counts as «no foreign container»

- 2026-12-01 **1.0.17**
    - Each end-to-end and runtime run owns its compose project, its images and an owner label, removes only containers that carry its owner and only its own images instead of every image of a fixed project, and labels its containers for the machine queue, so a second checkout or a concurrent run keeps its containers, volumes and images

- 2026-12-01 **1.0.16**
    - The README, the architecture document and the feature list use the headings, the licence reference and the published tags of the current release

- 2026-11-30 **1.0.15**
    - The browser tests of the base path run with the current pytest: the test runner installs `pytest-playwright[base-url]`, whose `base_url` fixture replaces the deprecated one that pytest 9.2 turns into an error under `-W error`

- 2026-11-30 **1.0.14**
    - The end-to-end test runner builds on the current `python:slim`: Playwright's driver needs `libatomic`, which that image no longer carries, so the runner installs it

- 2026-11-30 **1.0.13**
    - PyTorch imports again with the current upstream Maestro: upstream's `torch.js` installs torch, torchvision and torchaudio without their dependencies, so the CUDA 13 libraries such as `libcurand.so.10` were missing; the build installs those dependencies next
    - The runtime test reads the profile of the Sol runtime where upstream keeps it now, and checks a file of the source root that exists in the current upstream

- 2026-11-30 **1.0.12**
    - The interface builds with the current upstream Maestro: upstream's `npm run build` accepts no `--base` any more, so the image runs `vite build --base=./` itself and the interface keeps its relative asset addresses

- 2026-11-30 **1.0.11**
    - The image builds again with the current upstream Maestro: upstream moved `launcher_profile.js` into `scripts/pinokio/`, and the build, which could not find the file, took the newest Python instead of the 3.11 of the Sol runtime and stopped at `torchcodec`

- 2026-11-30 **1.0.10**
    - `BIND_ADDRESS` limits the port that the sample stack publishes to one address of the host, `127.0.0.1` for the local machine alone; without it the port stays on every address, as before. The README states that Maestro has no authentication
    - The architecture of the image is documented in `ARCHITECTURE.md`, with diagrams
    - The README names the tags every build is published under, the day, the version and both together, and the hourly check that rebuilds the image when one of its sources changed; its commands can be copied as they stand

- 2026-10-26 **1.0.9**
    - The arm64 image carries no prebuilt library for x86_64: upstream now ships compiled helpers for x86_64 only, such as the VRAM allocator `app/mmgp/allocator/vmm_alloc_linux_x86_64.so`; Maestro picks such a file by machine and never loads it on arm64, and the build removes it there

- 2026-10-25 **1.0.8**
    - The build reads the current package lists before it installs, as `mwaeckerlin/ubuntu-very-base` asks; with the lists of the base image's last build, apt asked for a `ca-certificates` the Ubuntu mirror no longer had, and the arm64 build failed with 404

- 2026-09-29 **1.0.7**
    - `/state` is a volume that keeps projects and the saved queue across a restart, and `/tmp` needs no mount; the tmpfs mounts are gone from the documented start

- 2026-09-28 **1.0.6**
    - The test suite that needed a GPU host is gone, because no build host or runner has an NVIDIA GPU; the start test covers the start up to that point

- 2026-09-28 **1.0.5**
    - The server always listens on port 42003 and uses the volumes `/models`, `/output` and `/state`; the variables that moved them are gone, because a port mapping and a mount do the same
    - The documented `docker run` starts again: its tmpfs mounts for `/state` and `/tmp` now carry the owner and mode the service needs, where before the start stopped with «Permission denied»

- 2026-09-27 **1.0.4**
    - The image is published on Docker Hub for `linux/amd64` and `linux/arm64`; the build-time check that the arm64 packages exist is gone, because the arm64 runner now builds and tests the image itself

- 2026-09-27 **1.0.3**
    - On arm64, upstream's optional FlashAttention, SageAttention and GGUF kernels are left out, because they exist for x86_64 only and a half-installed FlashAttention stopped the model libraries from loading

- 2026-09-27 **1.0.2**
    - The arm64 build no longer stops at xformers, which upstream installs as an option and publishes for x86_64 only; Maestro uses another attention mode there

- 2026-09-27 **1.0.1**
    - Also built for arm64, such as the NVIDIA GB10: the upstream packages that exist for x86_64 only are replaced there by releases and forks that ship arm64 builds
        - the amd64 image installs exactly what upstream specifies, as before

- 2026-09-26 **1.0.0**
    - Maestro, the studio for image, video and music on NVIDIA GPUs, as a headless container: no Pinokio, no desktop, no shell in the image
    - Built on the Ubuntu base images of the family, because PyTorch and the CUDA libraries exist for glibc only
    - Model weights, generated files and everything else Maestro writes each get their own directory, so a deployment keeps personal data such as prompts in memory only
    - Maestro's own settings, such as memory offloading and VAE tiling, are set from the environment
    - Works behind a reverse proxy below a path such as `/<hostname>/maestro`
    - Reports its health to Docker and Swarm once the server is up
    - Runs as the family's unprivileged user, a member of the group through which volumes are shared with other images
    - The licence states that the image may be used for one's own, non-commercial purposes only, or under a separate licence from the WanGP licensor
