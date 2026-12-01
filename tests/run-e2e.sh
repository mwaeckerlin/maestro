#!/usr/bin/env bash
# Base path e2e suite: the built interface of the image behind Traefik with the
# prefix route of the Swarm deployment, driven by Chromium. Needs the image
# built by `npm run build`; no GPU.
# Usage: bash tests/run-e2e.sh [pytest-args...]
set -euo pipefail

COMPOSE="tests/e2e/docker-compose.yml"
cd "$(dirname "$0")/.."

# every run owns its compose project, its images and its owner label, so another
# checkout or run is neither stopped nor deprived of its volumes and images
export E2E_OWNER="maestro-e2e-$$-$(date +%s)"
export COMPOSE_PROJECT_NAME="$E2E_OWNER" E2E_HARNESS_IMAGE="$E2E_OWNER-harness" E2E_PROXY_IMAGE="$E2E_OWNER-proxy" E2E_RUNNER_IMAGE="$E2E_OWNER-runner" E2E_APP_IMAGE="$E2E_OWNER-app"

# no container of the project carries another owner label; a failed listing
# proves nothing, so it counts as not owned and the resources stay
owned() {
    local listing
    listing=$(docker ps -a --filter "label=com.docker.compose.project=$COMPOSE_PROJECT_NAME" --format '{{.Label "maestro.e2e-owner"}}') || return 1
    [[ -z "$listing" ]] && return 0
    grep -q -v -x "$E2E_OWNER" <<< "$listing" && return 1
    return 0
}
cleanup() {
    owned || { echo "the project $COMPOSE_PROJECT_NAME holds a container of another owner and stays"; return 0; }
    docker compose -f "$COMPOSE" down -v --remove-orphans 2>/dev/null || true
    docker image rm "$E2E_HARNESS_IMAGE" "$E2E_PROXY_IMAGE" "$E2E_RUNNER_IMAGE" "$E2E_APP_IMAGE" > /dev/null 2>&1 || true
}
trap cleanup EXIT
owned || exit 1

# the image under test: the run holds it under a tag of its own from here on, so
# a build of another checkout that moves the shared tag does not change what runs
docker tag mwaeckerlin/maestro "$E2E_APP_IMAGE" || { echo "FAIL  the image mwaeckerlin/maestro is not built, run npm run build"; exit 1; }

echo "==> Building test stack..."
docker compose -f "$COMPOSE" build --quiet

echo "==> Starting services..."
docker compose -f "$COMPOSE" up -d --remove-orphans harness proxy

echo "==> Running tests..."
EXIT=0
docker compose -f "$COMPOSE" run --rm test-runner "$@" || EXIT=$?

if [[ $EXIT -ne 0 ]]; then
    echo "==> Collecting logs on failure..."
    docker compose -f "$COMPOSE" logs harness proxy 2>&1 | tail -120
fi

exit $EXIT
