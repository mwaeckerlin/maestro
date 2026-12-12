# Open Tasks

One line per task, newest on top: date, status, who asked. An entry is removed when the task is implemented, entered in [FEATURES.md](FEATURES.md), tested green and entered in [TESTS.md](TESTS.md).

## Maintainer

- 2026-12-12, in progress, coordinator session: Prompt enhancement (`POST /api/v1/llm/enhance-prompt`) with a reasoning model through LiteLLM gets 512 tokens and no thinking control, comes back empty, and the interface empties the prompt; the enhancement gets the choices of Write Song (model, thinking level with the model's default and off, Max tokens), the level reaches the provider, an empty or cut answer gives 422 `enhance.truncated` or 502 `enhance.empty` and the interface keeps the prompt and shows the sentence, also the 409 sentence while a GPU job runs; red repro with qwen3:0.6b first; implemented in 1.0.30 (F20, B14, B15), red on the published 1.0.29, build, contracts and both e2e jobs green locally on the final tree, uncommitted, released by coder, waits for the commit and the pipeline
- 2026-12-12, in progress, coordinator session: 1.0.30, the tests in parallel CI jobs of at most 15 minutes each, through the input `test-jobs` of the shared `docker-image.yml` of mwaeckerlin/scratch (1.1.27): `test:contracts`, `test:e2e:image:songs` and `test:e2e:image:enhancement`; every job green locally (scratch npm test included), uncommitted, released by coder, the durations of the jobs in the pipeline still to be read after the push
