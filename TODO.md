# Open Tasks

One line per task, newest on top: date, status, who asked. An entry is removed when the task is implemented, entered in [FEATURES.md](FEATURES.md), tested green and entered in [TESTS.md](TESTS.md).

## Maintainer

- 2026-12-12, in progress, coordinator session: the arm64 e2e failure of the 1.0.28 pipeline (run 48993373797): the e2e LiteLLM samples a request without a seed with seed 7, the browser test of Write Song ends at the cause the panel shows, a failed e2e run prints Maestro's log; implemented, every suite of npm test green locally on the final tree, uncommitted, waits for coder's release of 1.0.29
- 2026-12-12, open, coordinator session: 1.0.30, split build, test and the e2e range across parallel CI jobs of at most 15 minutes each, preferably as an opt-in input for test ranges in the shared `docker-image.yml` of mwaeckerlin/scratch
- 2026-12-12, in progress, coordinator session: 1.0.29, the Unload message of Settings named in README and F18, the runtime check of the gate without `Condition._waiters`; implemented, tests pending, uncommitted, waits for coder's release
