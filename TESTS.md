# Tests

Register of all tests, grouped by kind and sorted by the [FEATURES.md](FEATURES.md) number each test covers. `npm test` runs every suite, none of which needs a GPU; the runtime contract runs on the arm64 runner of GitHub Actions against the arm64 image. The guard `tests/docs-contract.sh` fails when a feature has no test entry here or when any test carries a skip/xfail marker — tests are never skipped.

Maestro needs an NVIDIA GPU to start: upstream's `app/wgp.py` calls `torch.cuda.get_device_capability()` while it is imported, and without a driver the start ends with «Found no NVIDIA driver», measured on an amd64 host without a GPU. The start contract runs the image up to that point, and the e2e suite therefore serves the real interface of the image through a harness (`tests/e2e/harness/harness.py`) that answers the requests of the base path tests and runs both song writers and the text generation route of the image's `launch.py`.

## Image contract

- **F2** `tests/image-contract.sh` › no sh, no bash, no busybox, no perl — the shipped image is headless.

## Runtime contract

Runs inside the image, without a GPU.

- **F1** `tests/runtime/check_runtime.py` › python_version_is_upstream_runtime — the Python version is the one upstream's launcher names for the CUDA 13 runtime.
- **F1** `tests/runtime/check_runtime.py` › every_requirement_installed — every distribution of upstream's `requirements.txt` that applies to the platform is installed.
- **F1** `tests/runtime/check_runtime.py` › every_requirement_importable — every module of those distributions imports, after Maestro's own TorchAudio adapter; `sounddevice` is exempt, it needs an audio server.
- **F3** `tests/runtime/check_runtime.py` › onnxruntime_is_the_gpu_build — only `onnxruntime-gpu` owns the `onnxruntime` package, it offers CUDA, and `rembg`, which Maestro imports at start, loads.
- **F1** `tests/runtime/check_runtime.py` › voice_conversion_component_present — `maestro-seedvc` is in place.
- **F1** `tests/runtime/check_runtime.py` › interface_built_with_base_path_script — the React interface is built with relative asset URLs and loads the base path script before its bundle.
- **F2** `tests/runtime/check_runtime.py` › runs_unprivileged — the service runs as `somebody` of `mwaeckerlin/ubuntu-scratch` and is a member of `shared-access` (gid 500), the group through which the output directory is shared, never as root.
- **F2** `tests/runtime/check_runtime.py` › source_is_read_only_for_the_service_user — the code of the image cannot be changed by the service.
- **F3** `tests/runtime/check_runtime.py` › torch_builds_are_upstream_cuda13 — torch, torchvision and torchaudio are the versions upstream pins, built for CUDA 13.
- **F3** `tests/runtime/check_runtime.py` › triton_and_xformers_importable — Triton and xformers import; on aarch64 xformers is absent and Maestro's attention module loads without it.
- **F4** `tests/runtime/check_runtime.py` › launcher_listens_on_the_exposed_port — the launcher listens on `0.0.0.0:42003`, the port of `EXPOSE`.
- **F5** `tests/runtime/check_runtime.py` › launcher_links_model_and_output_directories — `/models` is the model directory, `ckpts` and `loras` point into it, and a second start keeps the links.
- **F6** `tests/runtime/check_runtime.py` › launcher_links_model_and_output_directories — `/output` is the output directory, `outputs` points into it, and a file written there arrives in the volume.
- **F7** `tests/runtime/check_runtime.py` › launcher_runs_maestro_from_the_state_directory — `/state` is the state directory, the app runs from a copy there, the interface and icon are reachable from it, what Maestro wrote stays and stale code is replaced, also where the old copy is read-only.
- **F8** `tests/runtime/check_runtime.py` › launcher_merges_maestro_config — `MAESTRO_CONFIG` overrides the named keys, merges nested objects key by key and keeps every other setting.
- **F8** `tests/runtime/check_runtime.py` › launcher_rejects_invalid_maestro_config — invalid JSON and a JSON array stop the start with the name of the variable.
- **F10** `tests/runtime/check_runtime.py` › ffmpeg_and_ffprobe_run — both programs run without a shell.
- **F10** `tests/runtime/check_runtime.py` › ffmpeg_encodes_video — ffmpeg encodes an H.264 video.
- **F10** `tests/runtime/check_runtime.py` › git_runs — git runs and GitPython finds it.
- **F10** `tests/runtime/check_runtime.py` › gcc_builds_a_python_extension_like_triton — gcc compiles and links a shared object against the Python headers, as Triton does.
- **F10** `tests/runtime/check_runtime.py` › ldconfig_lists_libraries — `/sbin/ldconfig -p` runs and lists the C library.
- **F10** `tests/runtime/check_runtime.py` › ctypes_finds_system_libraries — `ctypes.util.find_library` finds libc and PortAudio.
- **F10** `tests/runtime/check_runtime.py` › sounddevice_failure_is_caught_like_maestro — without an audio server Maestro's own call to play a notification sound reports failure and goes on.
- **F12** `tests/runtime/check_runtime.py` › telemetry_switched_off — HuggingFace Hub and Gradio report their telemetry as disabled.
- **F12** `tests/runtime/check_runtime.py` › no_tailscale_client — the image carries no Tailscale client, so the launcher's Tailscale route cannot start.
- **F13** `tests/runtime/check_runtime.py` › health_fails_while_nothing_listens — the health check reports unhealthy while no server answers.
- **F15** `tests/runtime/check_runtime.py` › launcher_applies_api_key_files — the five variables `MAESTRO_<SETTING>_FILE` set the five keys in `services`, stripped of surrounding whitespace, without `MAESTRO_CONFIG`; every other setting stays, the file gets mode 0600, and the output names each setting and no key.
- **F15** `tests/runtime/check_runtime.py` › launcher_api_key_file_wins_over_maestro_config — a key file replaces the same key from `MAESTRO_CONFIG` and from the stored configuration, the other values of `MAESTRO_CONFIG` are applied, and neither key reaches the output.
- **F15** `tests/runtime/check_runtime.py` › launcher_creates_configuration_for_a_key_file_alone — without `wgp_config.json` and without `MAESTRO_CONFIG`, a key file has the engine create the configuration and sets the key in it with mode 0600; a stand-in for the engine writes the file the way `wgp.py` does, because the real import needs a GPU.
- **F15** `tests/runtime/check_runtime.py` › launcher_keeps_configuration_private_without_settings — without `MAESTRO_CONFIG` and key files, an existing `wgp_config.json` keeps its content and gets mode 0600.
- **F15** `tests/runtime/check_runtime.py` › launcher_rejects_missing_empty_or_unreadable_api_key_file — a missing file, a file of whitespace only, a file without read permission and a directory stop the start with the variable and the path, the message never contains the content, and the configuration stays unchanged.
- **F16** `tests/runtime/check_runtime.py` › image_links_machine_id_to_the_state_directory — `/etc/machine-id` of the image is a link to `/state/machine-id`, the file the launcher writes.
- **F16** `tests/runtime/check_runtime.py` › launcher_keeps_the_machine_id_of_the_installation — the first start writes 32 hexadecimal digits and a newline with mode 0644 and records it in `machine-id.bound` with mode 0600, a second start keeps them, an id that stands in the file is not replaced and becomes the recorded id, and an empty file receives an id.
- **F16** `tests/runtime/check_runtime.py` › launcher_rebinds_agent_access_of_an_earlier_container — the image ships no `/state/machine-id`; Maestro's own `RuntimeState`, bound by a container without the id file, refuses the next container with «belong to another installation» (regression: every restart on the production node failed with exit 1); after the first start of the launcher the binding is gone, every other Agent Access setting and the mode of `runtime.json` stay, and two further containers with other hostnames and MAC addresses start through `/etc/machine-id` with the new binding.
- **F16** `tests/runtime/check_runtime.py` › launcher_rebinds_agent_access_when_the_machine_id_changes — on a binding Maestro's own `RuntimeState` made from hostname and MAC address, the host's id appears in `/state/machine-id` as a mount puts it there; after the launcher's step Maestro accepts the settings and binds them to that id, two further containers keep that binding, and an emptied id file gets a new id that Maestro binds to (regression: the review of 1.0.26 found the old binding kept in both cases).

- **F18** `tests/runtime/check_runtime.py` › llm_calls_run_in_worker_threads — no async function of the image's `launch.py`, route handler or helper, makes a synchronous call that loads or calls the language model, itself or through functions of `launch.py` and `app/services`, outside upstream's `_interactive_enhancement_slot`; both song writers, the text generation and the job submission (`_prepare_generation_submission`) reach the model through `_maestro_in_thread`. The check reads the syntax trees with a search of its own, apart from the one of `bin/upstream-patch.py` (regression: one shared worker ran every model call in turn, so a job submission waited for Write Song).
- **F17** `tests/runtime/check_runtime.py` › song_writer_thinking_arguments — what `llm_service.generate` and the provider receive for each thinking level: Remote and OpenAI the whole limit with `reasoning_effort`, «Off» as `none`; Local the song's length plus the rest as thinking budget, the registry entry's thinking switch, its aliases, «High» as `xhigh` where the model has no `high`, and no level where the model has none of that name; Anthropic no level.
- **F5** `tests/runtime/check_runtime.py` › chatterbox_pre_download_finds_its_files — the image's `_download_model_files` and `_check_model_downloaded` run with the real chatterbox handler, upstream's `download_models` with the functions of `wgp.py` it calls for chatterbox, and the files locator on empty checkpoint roots, against `tests/runtime/chatterbox-tree.json`, the file list of the Hugging Face repository `ResembleAI/chatterbox` recorded on 2026-12-12; only the transfer of a file becomes an empty file where it would land, and a file the recorded list lacks fails. Chatterbox is not downloaded before, the download fetches exactly the six files of the handler and succeeds, chatterbox counts as downloaded afterwards, no longer once `s3gen.pt` is gone, and the next download fetches `s3gen.pt` alone; a linked root that holds all six files counts as downloaded and the download fetches nothing, until an incomplete `chatterbox` folder in the primary root hides it (regression B5: the download fetched nothing and ended with «Download finished but the checkpoint could not be located»).

- **F11** `tests/runtime/check_runtime.py` › installed_requirements_follow_upstream — on x86_64 the installed list is upstream's `requirements.txt` unchanged, on aarch64 none of the x86_64-only pins reached it and `decord2` did.
- **F11** `tests/runtime/check_runtime.py` › taichi_importable — `taichi` imports, on aarch64 as `gstaichi`, with `init` and `kernel`.
- **F11** `tests/runtime/check_runtime.py` › no_shared_library_of_another_architecture — no ELF shared library in the environment or the source is built for another architecture than the image.

## Compose contract

- **F14** `tests/compose-contract.sh` › docker-compose_ports_bind_address, readme_example_ports_bind_address, selftest_fixed_address_detected — every port published in `docker-compose.yml` and in the YAML examples of the README starts with `${BIND_ADDRESS:+${BIND_ADDRESS:-}:}`, and an entry without it or with a fixed default address is detected.
- **F14** `tests/compose-contract.sh` › docker-compose_rendered_every_address, docker-compose_renders_without_warning, docker-compose_rendered_bind_address — `docker compose config` renders without a warning, without a host address while `BIND_ADDRESS` is unset or empty, and with exactly the address `BIND_ADDRESS` names when it is set.

## Upstream layout contract

- **F3** `tests/upstream-contract.sh` › torch_dependencies_installed_after_no_deps — for a `--no-deps` install of torch the helper issues the same packages again without `--no-deps` and with the index of torch as an extra index, and for another line it issues nothing (regression: `libcurand.so.10` was missing, because torch.js installs torch without its CUDA 13 dependencies).
- **F1** `tests/upstream-contract.sh` › profile_in_scripts_pinokio, profile_in_root, missing_profile_names_the_current_path — `bin/upstream-install.py python-version` reads the Python of the Sol runtime from `scripts/pinokio/launcher_profile.js`, where upstream keeps it now, and from the root where an older source has it, and a source with neither stops with a message naming the current path (regression: upstream moved the file and the build failed in the arm64 job with the newest Python, because the version lookup read a file that no longer exists).

- **F18** `tests/upstream-contract.sh` › launch_model_calls_in_worker_threads_and_song_writer — on a sample `launch.py`, `bin/upstream-patch.py launch` runs every synchronous model call of an async function in `_maestro_in_thread`, in an awaited helper as much as in a route, and leaves the call already handed to a thread and the route without a model as they are; both song writers check the choice before they load the model, call `maestro_song_writer` instead of `llm_service.generate` and pass its error on, and Write Song gets the route of its settings; after the download loop of `_download_model_files` an empty file list asks for the files of the family handler with `wgp.download_models("", model_type, 0, -1)`, and `_check_model_downloaded` answers a model without weight groups with `_maestro_model_files.family_files_present`.
- **F18** `tests/upstream-contract.sh` › unreadable_module_stops_the_patch — a module of `app/services` that does not parse stops `bin/upstream-patch.py launch` with its name and line, because it could hide a call of the model.
- **F5** `tests/upstream-contract.sh` › readiness_check_anchor_missing_stops_the_patch — a `_check_model_downloaded` without `if not groups: return False` stops `bin/upstream-patch.py launch` with the function and the place it looks for.
- **F5** `tests/upstream-contract.sh` › download_loop_anchor_missing_stops_the_patch — a download loop of `_download_model_files` that no longer walks the file list with `zip` stops `bin/upstream-patch.py launch` with the function and the line of the loop.
- **F17** `tests/upstream-contract.sh` › ui_anchor_missing_names_file_and_line — where upstream changed a place of the interface the patch edits, `bin/upstream-patch.py ui` stops with the file and the line it looks for.

## Start contract

`tests/run-start.sh`: the image started with the `docker run` of the README, without a GPU.

- **F5** `tests/run-start.sh` › state_and_volumes_writable — no «Permission denied» for the volumes `/models` and `/output`, and `/tmp` without a mount.
- **F7** `tests/run-start.sh` › state_and_volumes_writable — the volume at `/state` is writable for the service.
- **F7** `tests/run-start.sh` › state_owned_by_the_service_with_mode_0700 — the start runs on a `/state` owned by uid 100 with mode 0700, as an encrypted scratch volume of a deployment hands it over.
- **F7** `tests/run-start.sh` › state_survives_a_new_container — a second container on the same volume finds the copy of the app the first one wrote to `/state`.
- **F16** `tests/run-start.sh` › host_machine_id_mount_kept — with the host's id mounted at `/etc/machine-id` read-only, the container reads that id through `/etc/machine-id` after the launcher's machine id step.
- **F8** `tests/run-start.sh` › maestro_config_reaches_the_engine — with `MAESTRO_CONFIG` set, the launcher has the engine create its hardware-tuned configuration.
- **F1** `tests/run-start.sh` › launcher_accepts_the_documented_setup — the launcher reports no configuration error for the documented command.
- **F1** `tests/run-start.sh` › engine_imported — Maestro's engine loads and reports its Python and PyTorch runtime.
- **F1** `tests/run-start.sh` › stops_only_at_the_missing_gpu — the start ends with «Found no NVIDIA driver» and with nothing earlier.
- **F1** `tests/run-start.sh` › start_ends — the container ends by itself within 900 seconds.

## Base path e2e

Playwright with Chromium, Traefik with the route of the Swarm deployment, no GPU.

- **F13** `tests/e2e/docker-compose.yml` › proxy `depends_on: condition: service_healthy` — the proxy starts only after the image's own `HEALTHCHECK` reported the server healthy; `tests/run-e2e.sh` fails otherwise.
- **F9** `tests/e2e/test_base_path.py` › test_bare_prefix_redirects_to_slash — the bare prefix redirects to its slash form.
- **F9** `tests/e2e/test_base_path.py` › test_interface_mounts_below_prefix — React mounts and every request of the page stays below the prefix.
- **F9** `tests/e2e/test_base_path.py` › test_bundle_and_assets_load_below_prefix — bundle and stylesheets answer 200 below the prefix.
- **F9** `tests/e2e/test_base_path.py` › test_fetch_of_root_absolute_api_reaches_maestro — `fetch('/api/v1/…')` reaches the server with the prefix as `root_path`.
- **F9** `tests/e2e/test_base_path.py` › test_fetch_with_request_object_and_url_object — the same for a `Request` and a `URL` argument.
- **F9** `tests/e2e/test_base_path.py` › test_server_file_url_loads_as_image — a root-absolute file address from a server answer loads as image, set by property and by attribute.
- **F9** `tests/e2e/test_base_path.py` › test_link_and_window_open_keep_prefix — link targets and `window.open` keep the prefix.
- **F9** `tests/e2e/test_base_path.py` › test_icon_of_index_html_is_rebased — the icon link written in `index.html` is rebased and loads.
- **F9** `tests/e2e/test_base_path.py` › test_service_worker_registers_below_prefix — the service worker registers with the prefix as scope.
- **F9** `tests/e2e/test_base_path.py` › test_foreign_and_prefixed_urls_stay_unchanged — foreign, protocol-relative, relative, data and already prefixed URLs stay as they are.
- **F9** `tests/e2e/test_base_path.py` › test_forwarded_prefix_reaches_the_server — the server sees path and `root_path` with the prefix.
- **F9** `tests/e2e/test_base_path.py` › test_classic_redirect_keeps_prefix — the redirect `/classic` → `/classic/` keeps the prefix, and the classic page sees it as `root_path`.
- **F9** `tests/e2e/test_base_path.py` › test_interface_at_root_without_prefix — served at the root, the script changes no URL.
- **F9** `tests/e2e/test_base_path.py` › test_invalid_forwarded_prefix_is_ignored — a prefix header with spaces, a scheme, a double slash or markup is ignored.

## Song writer e2e

The harness runs Write Song, the Director's music track and the text generation route of the image's `launch.py` with the image's `services.llm_service`; only the engine and the music rendering of the Director are replaced, and the harness counts the model loads and keeps the tracks the Director would render. The remote provider is LiteLLM (`tests/e2e/litellm`, the image `mwaeckerlin/litellm`) with the models `chat` and `chat-large`, both `qwen3:0.6b` on Ollama on the CPU (`tests/e2e/ollama`, the model is pulled when the image builds), with a synthetic key. Maestro reaches it through the relay below `/relay` of `tests/e2e/fake-llm`, which keeps every request Maestro sends.

A real model does not stop at a given token count, leave out [STYLE] and [LYRICS] or take longer than a read timeout on demand. For these cases, and for the server's answers while a model writes, a test sets the provider to `tests/e2e/fake-llm` itself: an OpenAI-compatible model that thinks 1500 tokens without `reasoning_effort`, 0 at `none`, 400 at `low`, 1500 at `medium` and 4000 at `high`, then writes a song of 800 tokens, ends with `finish_reason` `length` where `max_tokens` ends earlier, answers without sections to a description with `NO-SECTIONS` and waits 6 seconds for one with `SLOW`.

The interface enables its Video, Image and Audio switch only after Maestro reported configured services and the options and defaults of its start model. The harness answers `/api/v1/services-config`, `/api/v1/model-options/<model>` and `/api/v1/defaults/<model>` in the shape of upstream's own startup fixture (`tests/ui/app_startup.cjs`), and the browser tests mark the first-run welcome dialog as seen.

With the real model:

- **F17** `tests/e2e/test_song_writer.py` › test_default_song_from_the_real_model — without a choice the model receives the configured model, `max_tokens` 12288 and no `reasoning_effort`, Style and Lyrics come back filled, and the model is loaded once (regression: with 1024 tokens the thinking used the whole limit, and Write Song answered 200 with empty Style and Lyrics).
- **F17** `tests/e2e/test_song_writer.py` › test_thinking_levels_on_the_real_model — «Model's default», «Off», «Low», «Medium» and «High» reach LiteLLM as no field, `none`, `low`, `medium` and `high`, each writes a song, «Off» returns no thinking and every other level some; LiteLLM reports no thinking tokens for Ollama, so the test measures the characters of the thinking LiteLLM returns and prints them with the completion tokens, the song's characters, `finish_reason` and seconds of each level.
- **F17** `tests/e2e/test_song_writer.py` › test_chosen_model_and_max_tokens_reach_the_model — the chosen model and Max tokens are the model and `max_tokens` of the request and the model of its figures, and the next request without a choice gets the configured model again.
- **F17** `tests/e2e/test_song_writer.py` › test_options_list_the_models_of_the_provider — the panel's choices: the configured model and the models of LiteLLM's `/v1/models`, the five thinking levels, the defaults.
- **F17** `tests/e2e/test_song_writer.py` › test_setting_sets_the_default_max_tokens — `services.song_writer_max_tokens` is the default of the panel and of the request.
- **F17** `tests/e2e/test_song_writer.py` › test_setting_null_means_the_default — `services.song_writer_max_tokens` `null` gives the default 12288.
- **F17** `tests/e2e/test_song_writer.py` › test_invalid_setting_names_the_setting — an invalid `services.song_writer_max_tokens` is refused with its name and sentence before the model is asked, and a Max tokens of the user still writes.
- **F17** `tests/e2e/test_song_writer.py` › test_provider_refusal_reports_the_providers_message — a model LiteLLM does not know answers 502 `song_writer.provider_error` with LiteLLM's status 400 and message.
- **F17** `tests/e2e/test_song_writer.py` › test_unreachable_provider_names_its_address — a provider address nobody answers at gives 502 `song_writer.unreachable` with the address and its sentence.
- **F17** `tests/e2e/test_song_writer.py` › test_invalid_choice_is_refused_before_the_model_is_loaded — Max tokens 0, text, a fraction, below the 1024 tokens of the song and below a longer `max_new_tokens`, `max_new_tokens` as text and `null`, an unknown level and a model LiteLLM does not list are refused with their code and figures, before the model is loaded and asked (regression: `max_new_tokens` text or `null` answered 500, an unknown model went to the provider).
- **F17** `tests/e2e/test_song_writer.py` › test_invalid_choice_messages — the sentences of `invalid_max_tokens`, `invalid_answer_tokens`, `invalid_reasoning` and `invalid_model`.
- **F17** `tests/e2e/test_song_writer.py` › test_unreadable_model_list_names_its_address — with a provider address nobody answers at, the configured model needs no list, and another model answers 502 `song_writer.models_unreadable` with the address of `/v1/models`, the model, the configured model as the only one allowed and its sentence, before the model is loaded (regression: the review found 400 `invalid_model` «Choose one of the language models the song writer lists.» for a stored choice whose list Maestro could not read).
- **F17** `tests/e2e/test_song_writer.py` › test_remote_provider_without_a_model_says_so — the remote provider without a configured model and without a choice answers 400 `song_writer.no_model` with upstream's sentence «Choose a model for the selected LLM provider in Settings.», before the model is loaded and asked.
- **F17** `tests/e2e/test_song_writer.py` › test_non_finite_number_is_refused_with_its_code — `NaN` and `Infinity` in the JSON request are refused with their code and the value as text (regression: they answered a bare 500).
- **F17** `tests/e2e/test_song_writer.py` › test_director_writes_the_song_with_the_choice_and_renders_it — the Director's music track writes its song with the chosen model, level and Max tokens and hands Style and Lyrics to the rendering.
- **F17** `tests/e2e/test_song_writer.py` › test_director_refuses_an_invalid_choice_before_the_model_is_loaded — the Director refuses `max_new_tokens` `null` and an unlisted model with their codes, before the model is loaded, and renders nothing.

With the fake model:

- **F17** `tests/e2e/test_song_writer.py` › test_song_stopped_at_the_limit_reports_the_limit — a song stopped at Max tokens answers 422 `song_writer.truncated` with the limit, the tokens of thinking and of the song, `finish_reason`, model, level and its sentence.
- **F17** `tests/e2e/test_song_writer.py` › test_answer_without_sections_names_the_missing_sections — an answer without [STYLE] and [LYRICS] answers 502 `song_writer.no_sections` with the missing sections and its sentence, for an instrumental song [STYLE] only.
- **F17** `tests/e2e/test_song_writer.py` › test_model_slower_than_the_read_timeout_reports_the_timeout — a model that answers after the read timeout, shortened to 2 seconds, gives 504 `song_writer.timeout` with the seconds, the choice and its sentence.
- **F17** `tests/e2e/test_song_writer.py` › test_director_reports_the_coded_error_and_renders_nothing — a song of the Director stopped at Max tokens answers `song_writer.truncated`, and no track is rendered.
- **F18** `tests/e2e/test_song_writer.py` › test_server_and_other_model_calls_answer_while_the_model_writes — while the model holds a song for 6 seconds, the server answers another request and a second model call (`POST /api/v1/llm/generate`) answers within 2 seconds (regressions: the server answered nothing for the whole time the model wrote; with one shared worker, the second model call waited for the song).

In the browser, below the prefix of the proxy:

- **F17** `tests/e2e/test_song_writer.py` › test_panel_offers_and_keeps_the_choice — in Studio › Audio › Music the panel «Song writer» has «Language model», «Thinking» and «Max tokens» in this order with the choices and defaults of the server, Max tokens empty with the default as placeholder, the sentence about Max tokens, and a chosen model, level and limit are still chosen after a reload.
- **F17** `tests/e2e/test_song_writer.py` › test_write_song_fills_style_and_lyrics_with_the_choice — «Write Song» with Thinking «Off» fills Style and Lyrics from the real model, and the model received `reasoning_effort` `none`.
- **F17** `tests/e2e/test_song_writer.py` › test_retired_stored_choice_gives_way_visibly — a stored model and level the server no longer offers show which default replaces them, and the request carries that default.
- **F17** `tests/e2e/test_song_writer.py` › test_song_stopped_at_the_limit_shows_the_cause — with Max tokens 2000 and the fake model the panel shows the sentence with the limit and the thinking tokens, «Technical details» shows status, code and figures, and Style stays empty.
- **F17** `tests/e2e/test_song_writer.py` › test_max_tokens_below_the_song_shows_the_minimum — Max tokens 500 shows the server's sentence with the minimum 1024, and nothing reaches the model.
- **F17** `tests/e2e/test_song_writer.py` › test_offline_browser_says_so — an offline browser shows that it is offline.
- **F17** `tests/e2e/test_song_writer.py` › test_unreachable_maestro_says_so — a request that does not reach Maestro shows that Maestro does not answer.
- **F17** `tests/e2e/test_song_writer.py` › test_other_http_answer_shows_its_status — an uncoded HTTP 503 shows its status in the sentence and under «Technical details».
- **F17** `tests/e2e/test_song_writer.py` › test_options_that_fail_to_load_show_the_cause — choices that answer HTTP 500 show the cause in the panel, and the selects stay disabled.
- **F17** `tests/e2e/test_song_writer.py` › test_options_that_do_not_arrive_end_after_ten_seconds — choices that do not arrive show after 10 seconds that Maestro did not answer.

## Workflow contract

- **F11** `tests/pipeline-contract.sh` › test_reads_built_image — no npm script named `test` or `test:*`, no pre or post script and no script they call with `npm run` builds an image, so the test step of the pipeline tests the image of its build step (regression: `npm run build` inside `test:image` built the image a second time and resolved its parent images again).

## Limitations

The arm64 runner of GitHub Actions builds the arm64 image and runs every suite of `npm test` against it, the start contract included. The running server is not measured: it needs an NVIDIA GPU, and no build host or runner has one. That no request leaves the container is not measured; the runtime contract measures that HuggingFace and Gradio read their telemetry switches as off and that no Tailscale client exists.
