# Open Tasks

One line per task, newest on top: date, status, who asked. An entry is removed when the task is implemented, entered in [FEATURES.md](FEATURES.md), tested green and entered in [TESTS.md](TESTS.md).

## Maintainer

- 2026-12-13, open, development/coder/ai, machine-queue priority 1: split the CI `build` job, measured at 15.7–26.2 minutes in the last successful push runs (its test jobs 7.0–13.5 minutes), below 15 minutes (move tests into `test-jobs` of scratch's docker-image.yml or split the build), so scratch can set `timeout-minutes: 20` on the build job.
- 2026-12-13, open, coordinator session: the comment above `test-jobs` in `.github/workflows/docker.yml` (lines 37-39) carries measured durations; keep one comment line and move the figures to TESTS.md, as in hermes, opencode and paperclip
- 2026-12-12, open, coordinator session: the CI job `test:contracts` takes 11:25 for its test step in pipeline 49021041831 against 2:06 locally (amd64; 12:21 for the whole job on arm64); find which contract takes the time in CI before the next version, and split `test:contracts` into ranges if the job approaches 15 minutes
