# Open Tasks

One line per task, newest on top: date, status, who asked. An entry is removed when the task is implemented, entered in [FEATURES.md](FEATURES.md), tested green and entered in [TESTS.md](TESTS.md).

## Maintainer

- 2026-12-12, in progress, coordinator session: 1.0.28, the items 1 to 10 of the second review of 1.0.27 (validate off the loop, model gate, own thread pool with `MAESTRO_LLM_THREADS`, e2e on the real model, Anthropic truncation, `disable_thinking` keeps Max tokens, missing files named, F19, fake-llm on `mwaeckerlin/python`, clear failure after `join`), plus the findings B1 (a song loads its model in the same call, a remote unload leaves the model to running songs) and B2 (gate checked on the real `llm_service`, e2e unloads during a song) and six nits of coder's review, then coder's second verdict (unload race, gate reads stop on a rename, 503 check, Settings load 409, B13 recorded, e2e description); implemented, npnp and full `npm test` green on 2026-12-12, uncommitted, waits for coder's release
