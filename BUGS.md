# Bugs

## B35: The runtime contract built the image again in every pipeline test job

Fixed in 1.0.38, found when the amd64 job `test:contracts` of the 1.0.37 pipeline (run 50940412369) reached the limit of 20 minutes and the runner cancelled it, so no 1.0.37 image was published. `test:image` handed `mwaeckerlin/maestro` to the image contract, but called `tests/run-runtime.sh` without it, and the runner built the service `app` of `tests/runtime/docker-compose.yml` from the checkout. A pipeline test job has none of the build job's layers, so that build ran the whole Dockerfile again: 12:51 on amd64 and 7:13 on arm64 in 1.0.37, 10:01 and 8:44 in 1.0.36. The runtime checks then tested that build and not the image the build job pushed, and its tag `mwaeckerlin/maestro` replaced the pulled image for the start contract as well. The pipeline contract checked only the npm scripts, so the build inside the runner passed it. Since then `tests/run-runtime.sh` takes the image to test as its argument and tags it with the tag of the run, as `tests/run-e2e.sh` does with `E2E_IMAGE`, and `test:image` hands it `mwaeckerlin/maestro`; without an argument it builds the image as before. It builds the runtime image by its service name, and `tests/run-e2e.sh` and `tests/run-homes.sh` build their stacks with `COMPOSE_PROFILES` cleared, because the reusable workflow exports its input `compose-profiles` into every test job as `COMPOSE_PROFILES`, and with the profile `build` active a build of the whole stack would build `app` from the checkout over the pulled image.

Regression: `tests/pipeline-contract.sh`, `runners_test_the_named_image`.

## B34: A restart lost every ordinary Studio job with its prompt

Fixed in 1.0.37, found in production on swarm-ai-01: `settings/studio_queue` was empty, and the journal of Agent Access held 11 jobs that stayed «queued» without a prompt, the last at 00:59 CET on 2026-12-21. Upstream's `StudioJobArchive` of `app/services/studio_enhancement.py` saves a job only where `_eligible` (lines 399 to 401) finds a prompt enhancement or a terminal failure, and `save` writes all parameters only of a job with enhancement (line 376); `_prepare_generation_submission` of `launch.py` (line 14681) keeps an ordinary job in memory alone, and `_enqueue_deferred_generation_preparation` (lines 12694 and 12695) saves it only with enhancement. Since then the start of the server marks every ordinary generation job as it is submitted, and `bin/upstream-patch.py resume` lets the archive save it with all its parameters while it is held, queued or running, remove it once it completes, and recover it, so B31's start after a restart runs it again.

Regression: `tests/runtime/check_runtime.py`, `restart_keeps_the_ordinary_studio_jobs_with_their_parameters` and `homes_restart_keeps_the_ordinary_jobs_of_each_user_and_runs_them_as_that_user`; `tests/upstream-contract.sh`, `resume_keeps_the_ordinary_jobs_in_the_archive`, `resume_without_the_full_record_of_the_archive_stops_the_patch` and `resume_without_the_insert_of_the_registry_stops_the_patch`.

## B33: The health check killed Maestro in the middle of a generation

Fixed in 1.0.37, found in production on swarm-ai-01, an NVIDIA DGX Spark with the GB10: Docker ended the container twice with exit code 137 «unhealthy container» while a generation ran, at 23:57 CET on 2026-12-20 after «timed out starting health check» and «Health check exceeded timeout (15s)», and at 00:51 CET on 2026-12-21 after three times «Health check exceeded timeout (15s)»; the kernel killed nothing for memory. During a generation the SYSTEM panel showed 117.5 of 122 GB of the memory the GPU shares with the system in use, and the GB10 has no swap, so the kernel keeps reclaiming the file pages of every program. The `HEALTHCHECK` started the Python of the image with `maestro_serve.py --health`, which imports `json`, `subprocess`, `shutil`, `uuid`, `pathlib` and `urllib.request` with `http.client`, `email` and `ssl`: measured in the image, 2967 page faults before the request, each a page read from disk again where it was reclaimed, where `maestro-health` causes 29; Docker's own log «timed out starting health check» shows that once even the start of the process took longer than 15 seconds. The request went to `/`, which Starlette's `StaticFiles` answers from a worker thread of anyio's 40 and a file read, so a server whose worker threads all waited did not answer it either. Since then the `HEALTHCHECK` runs `/usr/local/bin/maestro-health`, a statically linked C program, which asks `/maestro-health`; `HealthProbe` of `app/maestro_serve.py` answers it on the event loop before any other part of Maestro, and the check ends after 10 seconds with its reason.

Regression: `tests/runtime/check_runtime.py`, `health_probe_answers_a_server_whose_workers_wait_and_whose_generation_holds_the_interpreter`, `health_probe_turns_unhealthy_where_the_server_is_dead` and `health_probe_touches_a_fraction_of_the_pages_python_touches`; `tests/run-start.sh`, `healthcheck_runs_the_static_probe`.

## B32: The build stopped at the patch of the readiness check of a model

Found and fixed in 1.0.37, before its release: the build of the image stopped with «_check_model_downloaded in app/launch.py has 0 places 'if not groups: return False', expected one». Upstream's `_check_model_downloaded` no longer calls a model without weight groups missing; it checks the files of chatterbox's handler with `_handler_files_downloaded`, which finds each file with `locate_file`, and its `_download_model_files` calls `download_models("", ...)` for chatterbox. Since then `bin/upstream-patch.py launch` replaces that check with `family_files_present` of `app/maestro_model_files.py`, so the readiness check stays as F19 describes it, and the older form is still patched as before.

Regression: `tests/upstream-contract.sh`, `readiness_check_of_the_handler_files_asks_the_family_files`; `tests/runtime/check_runtime.py`, `chatterbox_pre_download_finds_its_files`.

## B31: After a restart, the Studio jobs waited for «Start queue»

Fixed in 1.0.37, found in production on swarm-ai-02: after the restart of the container at 03:12 CET on 2026-12-21, the 12 waiting Studio jobs stood as «held — Recovered after restart — ready to resume», and none ran until a user pressed «Start queue». Upstream's `StudioJobArchive.recover` of `app/services/studio_enhancement.py` (lines 410 to 413) turns every saved job whose status is queued or running into held with that message, so that a generation that may have finished before an unclean stop does not run again unasked, and `launch.py` (line 496) keeps the result as its jobs. Since then `bin/upstream-patch.py resume` hands the archive to `app/maestro_resume.py`, and the start of the server releases those jobs in the order they were submitted, each as its user; a job held by its user stays held, and a job with more stops during its run than `MAESTRO_RESUME_LIMIT` stays held with a message that names them.

Regression: `tests/runtime/check_runtime.py`, `restart_starts_the_recovered_studio_jobs_in_their_order` and `homes_restart_starts_the_recovered_jobs_of_each_user_as_that_user`; `tests/upstream-contract.sh`, `resume_starts_the_recovered_jobs_with_the_server`.

## B30: A read timeout above 2147483 seconds ended every request to the language model at once

Found and fixed in 1.0.36, before its release, in the review of `services.llm_timeout_seconds` (F22). The setting took up to 9223372036 seconds, the longest timeout Python's locks take. Python 3.11, which the image runs, waits on a socket for a C int of milliseconds, so a longer read timeout wraps around: measured with the Python of the image, a read with the timeout 4294968 raised `TimeoutError` after 0.7 seconds, and 2147484 waited without a limit. A value such as 4294968 passed the start, and every song and enhancement then ended at once with 504 `song_writer.timeout`. Since then the setting takes at most 2147483 seconds, about 24 days, which llama-server's `--timeout` also reads, and a larger value stops the start with the name of the setting.

Regression: `tests/runtime/check_runtime.py`, `llm_timeout_from_the_settings`.

## B29: The SYSTEM panel shows «No NVIDIA GPU detected» on the NVIDIA GB10

Fixed in 1.0.36, found in production on a DGX Spark (NVIDIA GB10), there since upstream's code. During a generation, `nvidia-smi` on the node showed 96 % utilisation, 79 W and 2450 MHz, Maestro's process held 4639 MiB on the GPU, and torch in the container reported CUDA with the NVIDIA GB10, while the SYSTEM panel showed «No NVIDIA GPU detected». `nvidia-smi` shows «Memory-Usage: Not Supported» on the GB10, whose GPU uses the memory of the system. Upstream's `get_live_stats` of `app/services/live_stats.py` (lines 69 to 80) reads the handle, the utilisation and the memory of GPU 0 (`nvmlDeviceGetMemoryInfo`, line 72) in one `try` and reports `available: False` on any exception, and `HardwareStatusBar.tsx` (line 190) shows the sentence for a GPU that is not available. `get_system_stats` of `app/shared/utils/stats.py` (lines 77 to 87), the statistics of the classic interface, reads the same queries in one `try` and sets every value to 0. Since then `bin/upstream-patch.py gpu` reads each query through `app/maestro_gpu_stats.py` on its own, so a query NVML refuses loses only its own value; `get_live_stats` adds the temperature and the power, and where NVML refuses the memory, `shared_memory` with CUDA's figures, or the memory of the system where CUDA reports none, which the VRAM gauge shows. `vram_used_gb`, `vram_total_gb` and `vram_percent` stay 0 there, as before, because the performance plan of a job reads `vram_used_gb` as the memory other processes hold on the GPU and the interface reads `vram_total_gb` as the memory of the GPU itself. `app/services/hardware_detect.py` reads the name and the memory of the GPU through torch and only the driver version through NVML, each in a `try` of its own, so it was not affected.

Regression: `tests/runtime/check_runtime.py`, `gpu_values_survive_an_nvml_that_refuses_the_memory`; `tests/e2e/test_system_panel.py`, `test_system_panel_shows_a_gpu_whose_memory_nvml_refuses`; `tests/upstream-contract.sh`, `gpu_values_each_on_their_own` and `gpu_try_without_a_value_stops_the_patch`.

## B28: The log named a local path that holds «://» as a broken link

Found and fixed in 1.0.34, before its release. The log line and the error of a decoder that ended took every source that holds «://» for a link and rebuilt it without its user, password, query and fragment, so a local path such as `/home/alice/odd://clip.avi` appeared as `:///home/alice/odd://clip.avi`. Since then only a source with a scheme counts as a link, and a local path appears as it is.

Regression: `tests/runtime/check_runtime.py`, `homes_opencv_the_log_names_a_local_path_with_a_colon_and_slashes_as_it_is`.

## B27: A capture that failed on the server's event loop waited for its decoder

Found and fixed in 1.0.34, before its release. On the server's event loop, a capture whose decoder failed ended the decoder and waited for it there: after the kill until the kernel ended it, and up to 5 seconds where the decoder had closed its answers. The kernel ends a decoder in an uninterruptible read, such as of a hung network file system, only when that read returns, so every user waited past `MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT`. Since then such a capture waits for a decoder that ended on its own at most for what is left of `MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT`, for its exit status, and hands every other decoder to a thread of its own, which ends it and frees its slots. A decoder of a dropped capture gets a thread of its own as well, so one decoder stuck in such a read holds up the end of no other decoder and keeps no other slot.

Regression: `tests/runtime/check_runtime.py`, `homes_opencv_a_failed_capture_on_the_server_loop_does_not_wait_for_its_decoder`.

## B26: A capture opened again on the server's event loop started with its loop time used

Found and fixed in 1.0.34, before its release. The `MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT` of a capture on the server's event loop counted from its first start and never started again, so a capture released and opened again, or opened again after a start that failed, had only what was left, and its new decoder could be ended after its first call or before it started. Since then every start of a decoder starts these seconds again.

Regression: `tests/runtime/check_runtime.py`, `homes_opencv_a_capture_opened_again_on_the_server_loop_gets_the_whole_loop_timeout`.

## B25: A decoder memory that cannot work started, and every OpenCV read failed

Found and fixed in 1.0.34, before its release. `MAESTRO_VIDEO_DECODER_MEMORY` took any whole number from 1. A value such as 4, meant as GiB, or one past what `setrlimit` takes started Maestro, and every decoder then ended with the exit status 1, so every OpenCV read failed. Since then a value below 1600 MiB, the measured need of a decoder (1538 to 1594 MiB after one frame of 1280×720 on 16 CPUs), or above 8796093022207 MiB stops the start with the name of the variable, its value and the measured need.

Regression: `tests/runtime/check_runtime.py`, `homes_the_memory_of_a_video_decoder_must_fit_its_need_and_setrlimit`.

## B24: A capture on the server's event loop held every user for up to 120 seconds a call

Found and fixed in 1.0.34, before its release. The upload and the `scail2` generation start a decoder on the server's event loop where ffprobe cannot read a video. Its start and each call waited up to `MAESTRO_VIDEO_DECODER_TIMEOUT`, 120 seconds by default, so one crafted video held every user for minutes. Since then such a capture takes at most `MAESTRO_VIDEO_DECODER_LOOP_TIMEOUT` seconds in all, 5 by default, its start and every call together, and its decoder is ended after that.

Regression: `tests/runtime/check_runtime.py`, `homes_opencv_a_capture_on_the_server_loop_takes_the_loop_timeout`.

## B23: The log named a link of a video with its user, password and query

Found and fixed in 1.0.34, before its release. The log line of a decoder that ended named the source of its capture as it stood, so a link such as `https://user:token@host/clip.mp4?token=…` put its credentials into the log every administrator reads. Since then the log line and the error name a link without its user, password, query and fragment.

Regression: `tests/runtime/check_runtime.py`, `homes_opencv_the_log_names_a_link_without_its_credentials`.

## B22: A capture on the server's event loop failed with a ValueError

Found and fixed in 1.0.34, before its release. A capture on the server's event loop takes a decoder slot without waiting; it called `BoundedSemaphore.acquire(blocking=False, timeout=-1)`, which Python refuses with «can't specify timeout for non-blocking acquire», so every such capture failed. Since then it passes no timeout where it does not wait, and a capture beyond the limit is refused at once with «Video refused: …».

Regression: `tests/runtime/check_runtime.py`, `homes_opencv_decodes_in_a_process_of_its_own`.

## B21: A capture freed under the lock of the decoders stopped every later capture

Found and fixed in 1.0.34, before its release. A capture freed without `release` ended its decoder in `__del__`, which takes the lock of the decoders. The garbage collector can free a capture in a thread that holds that lock, while a start creates a thread or a semaphore; the thread then waited for itself, and every later capture, on the server's event loop too, waited for ever. Since then `__del__` takes no lock: it kills the decoder and hands it to a thread of its own, which waits for it and frees its slots.

Regression: `tests/runtime/check_runtime.py`, `homes_opencv_a_capture_freed_under_the_lock_of_the_decoders_ends_its_decoder`.

## B20: An uncompressed AVI with its rows from the bottom ends the server in OpenCV

Fixed in 1.0.34, published in 1.0.35, guarded in 1.0.33 for the measured layout, found in the pipeline of 1.0.32. The image's OpenCV 4.13.0, which upstream installs, corrupts its heap in `VideoCapture.read` through its FFmpeg backend on an AVI of uncompressed 24-bit frames whose bitmap header gives a positive height, the layout with the rows from the bottom: `read` answers the frame, and the process ends with a segmentation fault or «double free or corruption (out)». Measured in `mwaeckerlin/maestro:latest` with no code of Maestro for 24 bits with BI_RGB, also in the RIFF form types AVIX, «AVI\x19» and ON2 and with strh and strf directly in `hdrl`, in a LIST of another name, at RIFF level, in a second `hdrl` and in two LISTs; 8, 16 and 32 bits with BI_RGB, BI_BITFIELDS with 16, 24 and 32 bits, and every depth with the rows from the top read without harm, and PyAV, decord and imageio read the 24-bit file. FFmpeg flips the rows of BI_BITFIELDS whatever the sign of the height, so 24 bits with BI_BITFIELDS and a negative height read upside down. Opening such a file and reading its frame count does not crash; reading the frame does. In `npm run test:homes` the batch Outpaint of such a video, which opens it with OpenCV in the server process, ended the server, and every later request answered 502. With `MAESTRO_HOMES`, `cv2.VideoCapture` reads the first MiB of a file before OpenCV opens it, passes its chunks the way FFmpeg's AVI demuxer (`libavformat/avidec.c`) reads its headers, and refuses with «Video refused: …» a video stream that FFmpeg decodes into 24-bit rows from the bottom: BI_RGB with a positive height, or BI_BITFIELDS with any height. It also refuses an AVI whose headers the MiB cuts before LIST `movi`. Upstream's batch Outpaint answers the refusal among the errors of that video. A subclass of OpenCV's type was no option: OpenCV 4.13 corrupts the heap when it frees an instance of any Python subclass. So the replacement of 1.0.33 held an OpenCV capture and passed every other attribute on to it. The check of the headers steps through some chunks differently from FFmpeg: an AVI with a data stream before the video stream, whose `strf` of one byte lacks its pad byte, passes the check, and FFmpeg reads the video behind it, which ended the process again (measured). Since 1.0.34 the replacement decodes every capture in a process of its own, `app/maestro_video_decoder.py`, under the Landlock rule set of the user and with an environment without keys; on such a video the decoder ends once a frame is read: on amd64 it answers `read` and ends in the following `release`, which frees OpenCV's buffers in that process, and on arm64 it ends in `read` already (pipeline run 50538778956), while a capture that reads no frame releases it without harm on amd64 (measured); the call in which the decoder ends raises «Video decoder ended: …», and Maestro's process keeps serving every user. The check of the headers stays, for its message that says how to convert the video. decord, PyAV and SAM are listed in the README under Limitations.

Regression: `tests/runtime/check_runtime.py`, `homes_opencv_refuses_an_avi_it_reads_by_corrupting_its_memory` and `homes_opencv_decodes_in_a_process_of_its_own`; `tests/homes/browser/test_homes.py`, `test_a_video_opencv_reads_by_corrupting_its_memory_is_refused_and_maestro_keeps_answering` and `test_a_video_whose_decoder_ends_gets_no_job_and_maestro_keeps_answering`.

## B19: A folder, rename or delete through a link and `..` lands beside the link's target

Fixed in 1.0.32, found in coder's review of 1.0.32, there since 1.0.31. The check of a user's file access put the path in normal form before it resolved its links, so `<folder>/link/../x` counted as `<folder>/x`, while the kernel resolves `link` first and reaches `x` beside the link's target. An open was safe, because the open for writing checks the opened file again, but a new folder, a rename, a replace and a delete, which only the check of the path guards, could land beside the target of a link in the user's folder, such as in another user's folder. The check and the check of the paths a request names now resolve the links before each `..`, as the kernel does.

Regression: `tests/runtime/check_runtime.py`, `homes_audit_refuses_the_files_of_another_user`.

## B18: A user's write into his own folder is refused where `MAESTRO_HOMES` lies in the app directory

Fixed in 1.0.32, found in the pipeline of 1.0.31. The check of a user's file access refused every write in the app directory outside the files Maestro writes there for every job, also a write into the user's own folder where `MAESTRO_HOMES` lies in the app directory, with «lies in the app directory every user shares». Setting a workspace and a Director queue failed with it. A write into the user's own folder is no longer refused as one into the app directory.

Regression: `tests/runtime/check_runtime.py`, `homes_launch_works_in_the_folder_and_with_the_settings_of_the_user` and `homes_director_runs_each_pipeline_and_queue_as_its_user`.

## B17: With `MAESTRO_HOMES`, Maestro does not start on FastAPI 0.137 or later

Fixed in 1.0.32, found in the pipeline of 1.0.31, there since upstream Maestro v4.6.0 brings FastAPI 0.163. From FastAPI 0.137 on, a router of `include_router` stays one entry of the including router, which holds its routes, where older versions copied the routes into the list of the including router. The per-user homes found no route `DELETE /api/v1/editor/media/from-url/{preview_id}` of the clip import in that list, so the start stopped with «launch.py has no route DELETE …», and the check of a request read no path from such an entry. `maestro_users.api_routes` reads the routes of included routers with the path they serve, the replacement of the clip route puts its endpoint into the router that holds it, and the check of a request takes the route FastAPI's `_match` names in an included router, as FastAPI's own telemetry does.

Regression: `tests/runtime/check_runtime.py`, `homes_a_clip_session_of_the_editor_answers_its_user_only` and `homes_scope_gives_each_request_its_user_or_403`, which serves the routes of the clip import from a router with a prefix inside an included router; `npm run test:homes`, whose stack starts with the clip import of the image.

## B16: YuE2 with an audio prompt fails on the install of its score packages

Fixed in 1.0.31, found in coder's review of 1.0.31, there since the image runs as a user. On its first job with an audio prompt (`POST /api/v1/generate`), YuE2's `models/TTS/yue2/score_dependencies.py` installs the packages of `requirements-score.txt` it does not find, mir_eval, pretty_midi, mido and importlib_resources, with `uv pip install --no-deps` into `/opt/maestro/venv`. The image copies the venv as owner 0 with mode 0755 and Maestro runs as uid 100, so the install fails with `EACCES` and the job with it. `bin/upstream-install.py yue2-score` installs them at build time from the same file and with `--no-deps`, as upstream does, so YuE2 finds them and installs nothing.

Regression: `tests/runtime/check_runtime.py`, `yue2_score_packages_are_installed`.

## B15: A queued enhancement loads the enhancement model of Settings on the configured provider

Known limitation, found in coder's review of 1.0.30, there since upstream's code. With `services.enhance_llm_model_id` set, upstream's interactive enhancement runs inside `enhancement_context`, whose `captured_settings` load that model on the local provider. The queued enhancement (`_apply_deferred_prompt_enhancement`) runs outside that context, so `_ensure_llm_loaded` loads the same model id on the configured provider, a remote one included, while Maestro checks the queued request's choice as one for the local provider. Without `enhance_llm_model_id` both paths use the configured provider and model.

## B14: Prompt enhancement with a model that thinks first empties the prompt

Fixed in 1.0.30, found in production with a reasoning model behind LiteLLM. `POST /api/v1/llm/enhance-prompt` asked for 512 tokens and sent a remote model no thinking control, because `llm_service` drops `enable_thinking` from an OpenAI-compatible request. The model spent the 512 tokens on its thinking, the route answered 200 with an empty prompt, and the interface put the empty prompt in place of the user's. The enhancement now asks for Max tokens, 8192 by default, sends the chosen thinking level as `reasoning_effort`, ends a prompt cut at the limit in 422 `enhance.truncated` and an empty one in 502 `enhance.empty`, and the interface keeps the prompt and shows the sentence (F20).

Regression: `tests/e2e/test_prompt_enhancement.py`, `test_default_enhancement_of_the_real_model_returns_a_prompt`, `test_enhancement_stopped_at_the_limit_reports_the_limit`, `test_empty_answer_reports_an_empty_prompt`, `test_empty_answer_of_the_model_keeps_the_prompt`, `test_queued_enhancement_returns_a_prompt_with_the_defaults`; `tests/runtime/check_runtime.py`, `prompt_enhancement_arguments`.

## B13: Text generation and prompt enhancement load and generate in two calls

Known limitation for the text generation, found in coder's second review of 1.0.28, there since upstream's code. `/api/v1/llm/generate` calls `_ensure_llm_loaded` and `llm_service.generate` one after the other, so another request can unload or replace the model in between, and the generation then fails with «LLM not loaded» or reaches another model. The song writers (B11) and, since 1.0.30, the prompt enhancement, the queued one included, run the load and the requests in one call.

Regression for the prompt enhancement: `tests/e2e/test_prompt_enhancement.py`, `test_enhancement_loads_again_where_the_model_was_unloaded_before_its_request`, `test_queued_enhancement_returns_a_prompt_with_the_defaults`.

## B12: Load and Unload in Settings hang while a song is written

Fixed in 1.0.28, found in coder's second review of 1.0.28 and in the review after it. `/api/v1/llm/load` and `/api/v1/llm/unload` take upstream's generation lock and then call the model; where the call changed the model while a song ran, or met another load or unload that ran or waited for a song, it waited in the gate, up to the song's read timeout of 600 seconds, while the enhancement handlers answered 409 and a job of the GPU waited, and behind a proxy the request ended with a gateway error while the call went on. The patch hands both calls to `maestro_model_gate.unless_used`, which never waits on the gate and answers 409 at once instead.

Regression: `tests/runtime/check_runtime.py`, `model_gate_on_the_real_llm_service`; `tests/upstream-contract.sh`, `launch_model_calls_in_worker_threads_and_song_writer`.

## B11: A song can lose its model between the load and the request

Fixed in 1.0.28, found in the review of the gate of B7. Write Song and the Director's music track loaded the model with `_ensure_llm_loaded` in one call of a worker thread and sent the request in a second call. In between, another request could unload or replace the model: upstream unloads before every job of the GPU, and with a remote provider that unload empties the model id, so the song failed with «LLM not loaded»; with a local model, a load of another model replaced it. The song writer now receives upstream's load and runs it with the request in one call: after the load it enters the gate as a reader, checks that the loaded model is the one the load asked for, loads again where it changed, and after three attempts answers 503 `song_writer.model_changed`. An unload without a local server unloads nothing while generations use the model. Where it finds the model unused, it becomes the gate's writer in the same step (`change_unless_used`), so a song cannot pass its check between that finding and the unload; found in coder's second review of 1.0.28, where the unload checked the other users as a reader and then unloaded. The gate stops on an `llm_service` without a name it reads, so a rename upstream cannot turn the check of the loaded model into a pass.

Regression: `tests/runtime/check_runtime.py`, `model_gate_on_the_real_llm_service` (with an unload held between its finding and `llm_service._lock`), `model_gate_reads_the_names_of_llm_service`, `song_writer_answers_503_where_the_model_keeps_changing` and `llm_calls_run_in_worker_threads`; `tests/upstream-contract.sh`, `launch_model_calls_in_worker_threads_and_song_writer`; `tests/e2e/test_song_writer.py`, `test_unload_for_a_job_of_the_gpu_leaves_a_remote_song_its_model` and `test_song_loads_again_where_the_model_was_unloaded_before_its_request`.

## B10: A local model that never thinks gets 1024 tokens for its song

Fixed in 1.0.28, found in the review of 1.0.27. For a local model whose registry entry sets `disable_thinking`, the song writer split Max tokens at Low, Medium and High into the song's 1024 tokens and a thinking budget, and `llm_service` drops the thinking budget of such a model, so the request asked for 1024 tokens instead of Max tokens. The song writer now gives such a model the whole of Max tokens at every level.

Regression: `tests/runtime/check_runtime.py`, `song_writer_thinking_arguments`.

## B9: A song Anthropic cut off at Max tokens passes as complete

Fixed in 1.0.28, found in the review of 1.0.27. Anthropic answers a song cut off at `max_tokens` with HTTP 200 and `stop_reason` `max_tokens`, and `llm_service` returns the cut text without the figures it builds for the other providers, so the song writer had no `finish_reason` and returned the cut song. The song writer now keeps Anthropic's answer for the requests of its own thread and answers `stop_reason` `max_tokens` with 422 `song_writer.truncated`.

Regression: `tests/runtime/check_runtime.py`, `anthropic_song_stopped_at_the_limit_is_truncated`.

## B8: A call of the language model can wait for the Director's rendering

Fixed in 1.0.28, found in the review of 1.0.27. `asyncio.to_thread` takes its threads from asyncio's default pool, which `in_thread` shared with upstream's own threaded calls; the Director's rendering of a music track holds a thread of that pool for 1800 to 7200 seconds, so once these calls held every thread, a song or a job submission waited for a free one. The Director's music track handed its song to `asyncio.to_thread` as well. `in_thread` now runs the calls of the language model it gets in a pool of its own, whose size `MAESTRO_LLM_THREADS` sets, 8 by default, and the patch hands the Director's song to `in_thread`.

Regression: `tests/runtime/check_runtime.py`, `llm_calls_do_not_wait_for_the_default_thread_pool`, `llm_threads_from_the_environment` and `llm_calls_run_in_worker_threads`; `tests/upstream-contract.sh`, `launch_model_calls_in_worker_threads_and_song_writer`.

## B7: A load of another local model stops the model under a running song

Fixed in 1.0.28, found in the review of 1.0.27. Since 1.0.27 the calls of the language model run side by side. The prompt enhancement loads its own model with `_ensure_llm_loaded(model_id=enhance_model)`; `load_model` of `llm_service` stops the running llama-server before it starts another model, and `generate` holds no lock, so the load could stop the server while a song was written. `app/maestro_model_gate.py` now makes such a load, and an unload of the running local model outside the idle timer, wait until the running generations are done. Because an unload may now wait for a song, `bin/upstream-patch.py launch` moves the unloads in async functions of `launch.py` off the event loop as well, and an unload without a local server, as upstream makes before every job of the GPU, returns at once and leaves the model to the running generations (B11).

Regression: `tests/runtime/check_runtime.py`, `model_gate_keeps_a_change_from_a_running_generation`, `model_gate_on_the_real_llm_service` and `llm_calls_run_in_worker_threads`; `tests/upstream-contract.sh`, `launch_model_calls_in_worker_threads_and_song_writer`.

## B6: The server answers nothing while the song writer reads the provider's list of models

Fixed in 1.0.28, found in the review of 1.0.27. For a model other than the configured one, the check of a song's choice (`maestro_song_writer.validate`) reads `/v1/models` of the provider with a timeout of 10 seconds, and both song writers called it on the event loop of the server. The check now runs in a worker thread through `in_thread`.

Regression: `tests/e2e/test_song_writer.py`, `test_server_answers_while_the_choice_reads_a_slow_model_list`; `tests/runtime/check_runtime.py`, `llm_calls_run_in_worker_threads`.

## B5: The download of chatterbox ends with «the checkpoint could not be located»

Fixed in 1.0.27. Measured on the cluster on 2026-12-12 with `POST /api/v1/models/chatterbox/download` and `GET /api/v1/models/downloads/status`: the status of chatterbox ended with «Download finished but the checkpoint could not be located — check disk space and earlier terminal output.», with 1.2 TB free and 1 % of the inodes used, while 19 other model types downloaded.

The definition `defaults/chatterbox.json` names no checkpoint URL (`"URLs": []`); its six files (`ve.safetensors`, `t3_mtl23ls_v2.safetensors`, `s3gen.pt`, `grapheme_mtl_merged_expanded_v1.json`, `conds.pt`, `Cangjie5_TC.json`) come from `models/TTS/chatterbox_handler.py`, which names them in the root of the Hugging Face repository `ResembleAI/chatterbox`, where the recorded file list of the repository has all six. Upstream's `_download_model_files` of `launch.py` skips every empty file name, so it never called `wgp.download_models` and fetched nothing; `wgp.load_models` asks the family handler for these files with `download_models("", ...)` when the file list is empty. `_check_model_downloaded` then answered False for a model without weight groups, so chatterbox also never showed «Downloaded».

`bin/upstream-patch.py launch` adds that call of `wgp.load_models` to `_download_model_files` when no file name is left, and `_check_model_downloaded` answers a model without weight groups with `family_files_present` of `app/maestro_model_files.py`: True when the family handler names files and `process_files_def` would fetch none of them, so every file lies in one checkpoint root and the download target holds no incomplete folder of them. The build stops where either place changed. Since 1.0.28 a download after which files are still missing ends with a message that names them and the checkpoint folders, through `require_family_files` of `app/maestro_model_files.py`.

Regression: `tests/runtime/check_runtime.py`, `chatterbox_pre_download_finds_its_files`; `tests/upstream-contract.sh`, `launch_model_calls_in_worker_threads_and_song_writer`, `readiness_check_anchor_missing_stops_the_patch` and `download_loop_anchor_missing_stops_the_patch`.

## B4: The server answers nothing while the language model writes

Fixed in 1.0.27. Upstream's async handler `llm_write_song` called the synchronous `llm_service.generate` on the event loop of the server, so the server answered no other request while the model wrote a song. Sixteen more async handlers of `launch.py` load or call the language model the same way, among them the prompt planning of the Director, describing an image and `/api/v1/generate` with prompt enhancement.

`bin/upstream-patch.py launch` finds these calls in the syntax tree of `launch.py` and of `app/services` and runs each synchronous call of the model in an async function in a worker thread, through `in_thread` of `app/maestro_off_loop.py`, as upstream's `await asyncio.to_thread(...)` does. The server's loop stays free, and a job submission or a second model call does not wait for a song. The build stops where a call still runs on the event loop after the patch, or where a module does not parse. In 1.0.27 these threads came from asyncio's default pool; B8 describes why 1.0.28 gives them a pool of their own.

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
