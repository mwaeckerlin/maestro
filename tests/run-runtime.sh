#!/usr/bin/env bash
# Runtime contract: every dependency, program and launcher function works in
# the headless image. Needs the image built by `npm run build`; no GPU.
# Usage: bash tests/run-runtime.sh
set -euo pipefail

COMPOSE="tests/runtime/docker-compose.yml"
cd "$(dirname "$0")/.."

# every run owns its compose project, its image and its owner label, so another
# checkout or run is neither stopped nor deprived of its images
export RUNTIME_OWNER="maestro-runtime-$$-$(date +%s)"
export COMPOSE_PROJECT_NAME="$RUNTIME_OWNER" RUNTIME_IMAGE="$RUNTIME_OWNER-test" RUNTIME_APP_IMAGE="$RUNTIME_OWNER-app"

# no container of the project carries another owner label; a failed listing
# proves nothing, so it counts as not owned and the resources stay
owned() {
    local listing
    listing=$(docker ps -a --filter "label=com.docker.compose.project=$COMPOSE_PROJECT_NAME" --format '{{.Label "maestro.runtime-owner"}}') || return 1
    [[ -z "$listing" ]] && return 0
    grep -q -v -x "$RUNTIME_OWNER" <<< "$listing" && return 1
    return 0
}
cleanup() {
    owned || { echo "the project $COMPOSE_PROJECT_NAME holds a container of another owner and stays"; return 0; }
    docker compose -f "$COMPOSE" down --remove-orphans 2>/dev/null || true
    docker image rm "$RUNTIME_IMAGE" "$RUNTIME_APP_IMAGE" > /dev/null 2>&1 || true
}
trap cleanup EXIT
owned || exit 1

# the image under test: the run holds it under a tag of its own from here on, so
# a build of another checkout that moves the shared tag does not change what runs
docker tag mwaeckerlin/maestro "$RUNTIME_APP_IMAGE" || { echo "FAIL  the image mwaeckerlin/maestro is not built, run npm run build"; exit 1; }

docker compose -f "$COMPOSE" build --quiet
docker compose -f "$COMPOSE" run --rm runtime
