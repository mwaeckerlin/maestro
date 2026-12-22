#!/usr/bin/env bash
# Base path e2e suite: the built interface of the image behind Traefik with the
# prefix route of the Swarm deployment, driven by Chromium, and Write Song and
# the prompt enhancement against LiteLLM with qwen3:0.6b on the CPU. Builds the
# image under test itself, from the cache of `npm run build`, unless E2E_IMAGE
# names it; no GPU. Arguments go to pytest, such as the test files of a part of
# the suite; without them every test runs.
# Usage: bash tests/run-e2e.sh [pytest-args...]
set -euo pipefail

COMPOSE="tests/e2e/docker-compose.yml"
source "$(dirname "$0")/owned.sh"
cd "$(dirname "$0")/.."

# every run owns its compose project, its images and its owner label, so another
# checkout or run is neither stopped nor deprived of its volumes and images
export E2E_OWNER="maestro-e2e-$$-$(date +%s)"
export COMPOSE_PROJECT_NAME="$E2E_OWNER" E2E_HARNESS_IMAGE="$E2E_OWNER-harness" E2E_PROXY_IMAGE="$E2E_OWNER-proxy" E2E_RUNNER_IMAGE="$E2E_OWNER-runner" E2E_APP_IMAGE="$E2E_OWNER-app" E2E_FAKE_LLM_IMAGE="$E2E_OWNER-fake-llm" E2E_LITELLM_IMAGE="$E2E_OWNER-litellm" E2E_OLLAMA_IMAGE="$E2E_OWNER-ollama"

# every container of the project carries this run's owner; a failed listing and a
# container without an owner count as not owned, and the resources stay
owned() { owned_by maestro.e2e-owner "$E2E_OWNER"; }
stack_down() { docker compose -f "$COMPOSE" down -v --remove-orphans > /dev/null 2>&1; }
trap 'finish maestro.e2e-owner "$E2E_OWNER" "$E2E_HARNESS_IMAGE" "$E2E_PROXY_IMAGE" "$E2E_RUNNER_IMAGE" "$E2E_APP_IMAGE" "$E2E_FAKE_LLM_IMAGE" "$E2E_LITELLM_IMAGE" "$E2E_OLLAMA_IMAGE"' EXIT
owned || exit 1

# E2E_IMAGE names an image that is already built, such as the image the pipeline
# pushed and pulled for a test job; the run tests it under the tag of the run,
# and the cleanup removes only that tag. Without it the run builds the image.
if [[ -n "${E2E_IMAGE:-}" ]]; then
    echo "==> Testing ${E2E_IMAGE}, building the test stack..."
    docker tag "$E2E_IMAGE" "$E2E_APP_IMAGE"
else
    echo "==> Building the image under test and the test stack..."
    docker compose -f "$COMPOSE" build --quiet app
fi
# without profiles, so an active COMPOSE_PROFILES=build does not build app over the image under test
COMPOSE_PROFILES= docker compose -f "$COMPOSE" build --quiet

echo "==> Starting services..."
docker compose -f "$COMPOSE" up -d --remove-orphans harness proxy

echo "==> Running tests..."
EXIT=0
docker compose -f "$COMPOSE" run --rm test-runner pytest "$@" || EXIT=$?

if [[ $EXIT -ne 0 ]]; then
    echo "==> Collecting logs on failure..."
    # Maestro's whole log, with the time of every line, so the answer to a failed
    # test shows beside the time pytest names; the others only their end
    docker compose -f "$COMPOSE" logs --timestamps harness 2>&1
    docker compose -f "$COMPOSE" logs --timestamps proxy fake-llm litellm ollama 2>&1 | tail -200
fi

exit $EXIT
