#!/usr/bin/env bash
# Runtime contract: every dependency, program and launcher function works in
# the headless image. Tests IMAGE, or without it builds the image under test
# itself, from the cache of `npm run build`; no GPU.
# Usage: bash tests/run-runtime.sh [IMAGE]
set -euo pipefail

COMPOSE="tests/runtime/docker-compose.yml"
source "$(dirname "$0")/owned.sh"
cd "$(dirname "$0")/.."

# every run owns its compose project, its image and its owner label, so another
# checkout or run is neither stopped nor deprived of its images
export RUNTIME_OWNER="maestro-runtime-$$-$(date +%s)"
export COMPOSE_PROJECT_NAME="$RUNTIME_OWNER" RUNTIME_IMAGE="$RUNTIME_OWNER-test" RUNTIME_APP_IMAGE="$RUNTIME_OWNER-app"

# every container of the project carries this run's owner; a failed listing and a
# container without an owner count as not owned, and the resources stay
owned() { owned_by maestro.runtime-owner "$RUNTIME_OWNER"; }
stack_down() { docker compose -f "$COMPOSE" down --remove-orphans > /dev/null 2>&1; }
trap 'finish maestro.runtime-owner "$RUNTIME_OWNER" "$RUNTIME_IMAGE" "$RUNTIME_APP_IMAGE"' EXIT
owned || exit 1

# IMAGE names an image that is already built, such as the image the pipeline
# pushed and pulled for a test job; the run tests it under the tag of the run,
# and the cleanup removes only that tag. Without it the run builds the image.
if [[ -n "${1:-}" ]]; then
    docker tag "$1" "$RUNTIME_APP_IMAGE"
else
    docker compose -f "$COMPOSE" build --quiet app
fi
# by name, so an active COMPOSE_PROFILES=build does not build app over the image under test
docker compose -f "$COMPOSE" build --quiet runtime
docker compose -f "$COMPOSE" run --rm runtime
