# Bugs

## B5: The download of chatterbox ends with «the checkpoint could not be located»

Fixed in 1.0.27. Measured on the cluster on 2026-12-12 with `POST /api/v1/models/chatterbox/download` and `GET /api/v1/models/downloads/status`: the status of chatterbox ended with «Download finished but the checkpoint could not be located — check disk space and earlier terminal output.», with 1.2 TB free and 1 % of the inodes used, while 19 other model types downloaded.

The definition `defaults/chatterbox.json` names no checkpoint URL (`"URLs": []`); its six files (`ve.safetensors`, `t3_mtl23ls_v2.safetensors`, `s3gen.pt`, `grapheme_mtl_merged_expanded_v1.json`, `conds.pt`, `Cangjie5_TC.json`) come from `models/TTS/chatterbox_handler.py`, which names them in the root of the Hugging Face repository `ResembleAI/chatterbox`, where the recorded file list of the repository has all six. Upstream's `_download_model_files` of `launch.py` skips every empty file name, so it never called `wgp.download_models` and fetched nothing; `wgp.load_models` asks the family handler for these files with `download_models("", ...)` when the file list is empty. `_check_model_downloaded` then answered False for a model without weight groups, so chatterbox also never showed «Downloaded».

`bin/upstream-patch.py launch` adds that call of `wgp.load_models` to `_download_model_files` when no file name is left, and `_check_model_downloaded` answers a model without weight groups with `family_files_present` of `app/maestro_model_files.py`: True when the family handler names files and `process_files_def` would fetch none of them, so every file lies in one checkpoint root and the download target holds no incomplete folder of them. The build stops where either place changed.

Regression: `tests/runtime/check_runtime.py`, `chatterbox_pre_download_finds_its_files`; `tests/upstream-contract.sh`, `launch_model_calls_in_worker_threads_and_song_writer`, `readiness_check_anchor_missing_stops_the_patch` and `download_loop_anchor_missing_stops_the_patch`.

## B4: The server answers nothing while the language model writes

Fixed in 1.0.27. Upstream's async handler `llm_write_song` called the synchronous `llm_service.generate` on the event loop of the server, so the server answered no other request while the model wrote a song. Sixteen more async handlers of `launch.py` load or call the language model the same way, among them the prompt planning of the Director, describing an image and `/api/v1/generate` with prompt enhancement.

`bin/upstream-patch.py launch` finds these calls in the syntax tree of `launch.py` and of `app/services` and runs each synchronous call of the model in an async function in a worker thread of its own, through `in_thread` of `app/maestro_off_loop.py`, as upstream's `await asyncio.to_thread(...)` does. The server's loop stays free, and a job submission or a second model call does not wait for a song. The build stops where a call still runs on the event loop after the patch, or where a module does not parse.

Regression: `tests/e2e/test_song_writer.py`, `test_server_and_other_model_calls_answer_while_the_model_writes`; `tests/runtime/check_runtime.py`, `llm_calls_run_in_worker_threads`.

## B3: Write Song returns an empty song

Fixed in 1.0.27. Measured on the cluster with the provider «Remote OpenAI-Compatible», LiteLLM and an Ollama Qwen 35B-A3B behind it: Write Song answered 200 with empty Style and Lyrics. Upstream asked for 1024 tokens without a thinking budget; the model thought first, used the whole limit and stopped with `finish_reason` `length` before it wrote a word of the song, and the handler returned the empty fields without a message.

The song writer asks for Max tokens (default 12288) for thinking and song together, at least the 1024 tokens of the song, offers the choice of model, thinking and limit, and answers a song stopped at the limit with 422 `song_writer.truncated` and an answer without [STYLE] or [LYRICS] with 502 `song_writer.no_sections`, which the panel shows as a sentence with the figures.

Regression: `tests/e2e/test_song_writer.py`, `test_default_song_from_the_real_model`, `test_song_stopped_at_the_limit_reports_the_limit`, `test_answer_without_sections_names_the_missing_sections`, `test_song_stopped_at_the_limit_shows_the_cause`.

## B2: Every restart fails with «Agent Access settings belong to another installation»

Fixed in 1.0.26. Measured on 2026-12-09 on the production node: every new container of Maestro on an existing `/state` ended with exit 1 and `ValueError: Agent Access settings belong to another installation. Do not copy paired credentials between Main, Dev or workstations.` Maestro stores in `settings/agent-access/runtime.json` of its app directory a hash of its machine id and its app directory and compares it at every start (`services/agent_access/state.py`, `RuntimeState._initialize`). It reads the machine id from `/etc/machine-id` or `/var/lib/dbus/machine-id`; the image had neither, so Maestro took the hostname and the MAC address of the container, which change with every container.

The image links `/etc/machine-id` to `/state/machine-id`, and the launcher writes a random id there where Maestro reads no id or an empty one, and keeps every id it reads. Where the id Maestro reads differs from the id of the last start, recorded in `/state/machine-id.bound`, the launcher removes `installation_binding` from `runtime.json`, and Maestro writes the binding of the current id itself; this covers a `/state` of an earlier version, a deployment that mounts the id of its host on such a `/state`, and an empty id file.

Regression: `tests/runtime/check_runtime.py`, `launcher_rebinds_agent_access_of_an_earlier_container` and `launcher_rebinds_agent_access_when_the_machine_id_changes`.

## B1: The pipeline builds the image a second time

Fixed in 1.0.25. The npm script `test:image` ran `npm run build` before `tests/image-contract.sh`. The reusable workflow builds the image in its step `build` and runs `npm test` afterwards, so the test step built the image once more. That build resolved the parent images again; when one had been published in between, the cache missed and the whole image was built a second time.

`test:image` no longer runs `npm run build`; the image contract checks the image the build step built. `tests/pipeline-contract.sh` checks that no npm script of the tests builds an image.

Regression: `tests/pipeline-contract.sh`, `test_reads_built_image`.
