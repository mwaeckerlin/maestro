#!/usr/bin/env bash
# Unit test of owned_by in tests/owned.sh against a docker that is a function of
# this script: a failing listing, no container, own containers, an entirely
# unlabelled container, own containers followed or preceded by an unlabelled
# one, and a foreign owner.
#
# Usage: npm run test:owned
set -uo pipefail
source "$(dirname "$0")/owned.sh"

COMPOSE_PROJECT_NAME=project
FAKE_STATUS=0
FAKE_LISTING=""
docker() { [[ "${FAKE_STATUS}" == 0 ]] || return "${FAKE_STATUS}"; [[ -z "${FAKE_LISTING}" ]] || printf '%b\n' "${FAKE_LISTING}"; }

FAIL=0
expect() {
    local name="$1" wanted="$2" status
    owned_by label mine
    status=$?
    if [[ "${status}" == "${wanted}" ]]; then
        echo "  PASS  ${name}"
    else
        echo "  FAIL  ${name}: status ${status}, wanted ${wanted}"
        FAIL=1
    fi
}

echo "==> owned_by"
FAKE_STATUS=1;  FAKE_LISTING="";                  expect failed_listing_is_not_owned 1
FAKE_STATUS=0;  FAKE_LISTING="";                  expect no_container_is_owned 0
FAKE_LISTING="a1 mine";                           expect own_container_is_owned 0
FAKE_LISTING="a1 mine\nb2 mine";                  expect own_containers_are_owned 0
FAKE_LISTING="a1 ";                               expect unlabelled_container_is_not_owned 1
FAKE_LISTING="a1 mine\nb2 mine\nc3 ";             expect own_containers_then_unlabelled_is_not_owned 1
FAKE_LISTING="a1 \nb2 mine";                      expect unlabelled_then_own_is_not_owned 1
FAKE_LISTING="a1 other";                          expect foreign_container_is_not_owned 1
FAKE_LISTING="a1 mine\nb2 other";                 expect own_then_foreign_is_not_owned 1
FAKE_LISTING="a1 mine other";                     expect owner_with_extra_word_is_not_owned 1

if [[ ${FAIL} -ne 0 ]]; then
    echo "==> owned_by: failed"
    exit 1
fi
echo "==> owned_by: green"
