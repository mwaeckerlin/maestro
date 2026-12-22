#!/usr/bin/env bash
# Per-user homes e2e suite: Maestro with MAESTRO_HOMES behind Traefik with
# forward auth to a real Authentik outpost, as uid 100 with gid 500, driven by
# Chromium. Builds the image under test itself, from the cache of `npm run
# build`, unless E2E_IMAGE names it; no GPU. Authentik and its outpost run from
# the images of the newest release. Arguments go to pytest.
# Usage: bash tests/run-homes.sh [pytest-args...]
set -euo pipefail

COMPOSE="tests/homes/docker-compose.yml"
source "$(dirname "$0")/owned.sh"
cd "$(dirname "$0")/.."

# every run owns its compose project, its images, its volumes and its owner
# label, so another checkout or run is neither stopped nor deprived of them
export HOMES_OWNER="maestro-homes-$$-$(date +%s)"
export COMPOSE_PROJECT_NAME="$HOMES_OWNER" HOMES_APP_IMAGE="$HOMES_OWNER-app" HOMES_HARNESS_IMAGE="$HOMES_OWNER-harness" HOMES_SETUP_IMAGE="$HOMES_OWNER-setup" HOMES_AUTHENTIK_IMAGE="$HOMES_OWNER-authentik" HOMES_TRAEFIK_IMAGE="$HOMES_OWNER-traefik" HOMES_BROWSER_IMAGE="$HOMES_OWNER-browser"
# test values of this stack only
export HOMES_AUTHENTIK_SECRET_KEY="e2e-authentik-secret-key-of-the-maestro-homes-stack"
export HOMES_AUTHENTIK_DB_PASSWORD="e2e-authentik-db-password-of-the-maestro-homes-stack"
export HOMES_AUTHENTIK_ADMIN_PASSWORD="e2e-authentik-admin-password-of-the-maestro-homes-stack"
export HOMES_USER_PASSWORD="e2e-user-password-of-the-maestro-homes-stack"

owned() { owned_by maestro.homes-owner "$HOMES_OWNER"; }
stack_down() { docker compose -f "$COMPOSE" down -v --remove-orphans > /dev/null 2>&1; }
trap 'finish maestro.homes-owner "$HOMES_OWNER" "$HOMES_APP_IMAGE" "$HOMES_HARNESS_IMAGE" "$HOMES_SETUP_IMAGE" "$HOMES_AUTHENTIK_IMAGE" "$HOMES_TRAEFIK_IMAGE" "$HOMES_BROWSER_IMAGE"' EXIT
owned || exit 1

# Maestro trusts the subnet of the network it shares with Traefik and gives the
# subnet of the network agent to alice, so both are chosen before the start
read -r HOMES_PROXY_SUBNET HOMES_AGENT_SUBNET <<< "$(python3 tests/homes/free-subnets.py)"
export HOMES_PROXY_SUBNET HOMES_AGENT_SUBNET
HOMES_AUTHENTIK_VERSION=$(python3 tests/homes/authentik-release.py)
export HOMES_AUTHENTIK_VERSION
echo "==> Authentik ${HOMES_AUTHENTIK_VERSION}, proxy ${HOMES_PROXY_SUBNET}, agent ${HOMES_AGENT_SUBNET}"

if [[ -n "${E2E_IMAGE:-}" ]]; then
    echo "==> Testing ${E2E_IMAGE}, building the test stack..."
    docker tag "$E2E_IMAGE" "$HOMES_APP_IMAGE"
else
    echo "==> Building the image under test and the test stack..."
    docker compose -f "$COMPOSE" build --quiet app
fi
# without profiles, so an active COMPOSE_PROFILES=build does not build app over the image under test
COMPOSE_PROFILES= docker compose -f "$COMPOSE" build --quiet

echo "==> Starting Authentik..."
docker compose -f "$COMPOSE" up -d --wait --wait-timeout 900 authentik-db authentik authentik-worker

# the worker applies the blueprint after its start, and Authentik creates the
# token of the outpost with it; it is read as soon as the outpost exists, for
# at most 600 s, enough for a loaded machine
READ_TOKEN='from authentik.outposts.models import Outpost; outpost = Outpost.objects.filter(name="maestro-outpost").first(); print("OUTPOST_TOKEN=" + (outpost.token.key if outpost else ""))'
HOMES_OUTPOST_TOKEN=""
for _ in $(seq 1 120); do
    HOMES_OUTPOST_TOKEN=$(docker compose -f "$COMPOSE" exec -T authentik-worker ak shell -c "${READ_TOKEN}" 2>/dev/null | sed -n 's/^OUTPOST_TOKEN=//p' || true)
    [[ -n "${HOMES_OUTPOST_TOKEN}" ]] && break
    sleep 5
done
if [[ -z "${HOMES_OUTPOST_TOKEN}" ]]; then
    echo "==> The blueprint created no outpost within 600 s"
    docker compose -f "$COMPOSE" logs --tail 60 authentik authentik-worker 2>&1
    exit 1
fi
export HOMES_OUTPOST_TOKEN

echo "==> Preparing the homes, starting the outpost, Traefik and Maestro..."
# the setup ends once the homes stand; `up --wait` would count its end as a failure
docker compose -f "$COMPOSE" run --rm homes-setup
if ! docker compose -f "$COMPOSE" up -d --wait --wait-timeout 900 --no-deps authentik-outpost homes traefik; then
    echo "==> The stack did not start"
    docker compose -f "$COMPOSE" logs --timestamps --tail 100 homes traefik authentik-outpost 2>&1
    exit 1
fi
# Maestro stops at its start where Landlock cannot be applied; the line names
# the ABI under the default seccomp profile of this Docker
LANDLOCK_LINE=$(docker compose -f "$COMPOSE" logs --no-log-prefix homes 2>&1 | grep 'Landlock' || echo 'no Landlock line in the log of Maestro')
echo "==> Docker $(docker version --format '{{.Server.Version}}'), ${LANDLOCK_LINE}"

echo "==> Running tests..."
EXIT=0
docker compose -f "$COMPOSE" run --rm browser /opt/venv/bin/pytest -v --tb=short --durations=0 -W error -p no:cacheprovider "$@" || EXIT=$?

# the network of a program of a user is restricted from ABI 4 on, which the
# runtime contract checks; a machine below it runs these tests without it
LANDLOCK_ABI=$(sed -n 's/.*Landlock applied with ABI \([0-9][0-9]*\).*/\1/p' <<< "${LANDLOCK_LINE}")
if [[ -z "${LANDLOCK_ABI}" || "${LANDLOCK_ABI}" -lt 4 ]]; then
    echo "==> Landlock ABI ${LANDLOCK_ABI:-unknown}: the homes need ABI 4 or later here, which restricts the network"
    EXIT=1
fi

if [[ $EXIT -ne 0 ]]; then
    echo "==> Collecting logs on failure..."
    docker compose -f "$COMPOSE" logs --timestamps homes-setup homes 2>&1
    docker compose -f "$COMPOSE" logs --timestamps traefik authentik-outpost 2>&1 | tail -200
fi

exit $EXIT
