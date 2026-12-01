#!/usr/bin/env bash
# Unit test of owned_by and remove_stack in tests/owned.sh against a docker and
# a stack_down that are functions of this script. owned_by: a failing listing,
# no container, own containers, an entirely unlabelled container, own containers
# followed or preceded by an unlabelled one, and a foreign owner. remove_stack:
# a failed down fails the cleanup and keeps the images, an unowned stack is not
# taken down, and an owned stack is taken down and its images removed.
#
# Usage: npm run test:owned
set -uo pipefail
source "$(dirname "$0")/owned.sh"

COMPOSE_PROJECT_NAME=project
FAKE_STATUS=0
FAKE_LISTING=""
DOWN_STATUS=0
DOWN_CALLS=0
IMAGE_CALLS=0
docker() {
    if [[ "$1" == image ]]; then
        IMAGE_CALLS=$((IMAGE_CALLS + 1))
        return 0
    fi
    [[ "${FAKE_STATUS}" == 0 ]] || return "${FAKE_STATUS}"
    [[ -z "${FAKE_LISTING}" ]] || printf '%b\n' "${FAKE_LISTING}"
}
stack_down() { DOWN_CALLS=$((DOWN_CALLS + 1)); return "${DOWN_STATUS}"; }

FAIL=0
check() {
    local name="$1" got="$2" wanted="$3"
    if [[ "${got}" == "${wanted}" ]]; then
        echo "  PASS  ${name}"
    else
        echo "  FAIL  ${name}: got ${got}, wanted ${wanted}"
        FAIL=1
    fi
}
expect() {
    local name="$1" wanted="$2" status
    owned_by label mine
    status=$?
    check "${name}" "${status}" "${wanted}"
}
cleanup_case() {
    local name="$1" wanted_status="$2" wanted_down="$3" wanted_images="$4" status
    DOWN_CALLS=0
    IMAGE_CALLS=0
    remove_stack label mine image-a image-b > /dev/null
    status=$?
    check "${name}_status" "${status}" "${wanted_status}"
    check "${name}_down_calls" "${DOWN_CALLS}" "${wanted_down}"
    check "${name}_image_removals" "${IMAGE_CALLS}" "${wanted_images}"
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

echo "==> remove_stack"
FAKE_STATUS=0; FAKE_LISTING="a1 mine"; DOWN_STATUS=0; cleanup_case owned_stack_is_removed 0 1 1
FAKE_STATUS=0; FAKE_LISTING="a1 mine"; DOWN_STATUS=1; cleanup_case failed_down_fails_the_cleanup 1 1 0
FAKE_STATUS=0; FAKE_LISTING="a1 ";     DOWN_STATUS=0; cleanup_case unlabelled_stack_is_kept 1 0 0
FAKE_STATUS=1; FAKE_LISTING="";        DOWN_STATUS=0; cleanup_case unreadable_stack_is_kept 1 0 0

echo "==> finish"
( stack_down() { return 1; }; FAKE_STATUS=0; FAKE_LISTING="a1 mine"; true; finish label mine image-a ) > /dev/null
check failed_down_ends_a_green_run_with_1 "$?" 1
( stack_down() { return 0; }; FAKE_STATUS=0; FAKE_LISTING="a1 mine"; true; finish label mine image-a ) > /dev/null
check removed_stack_ends_a_green_run_with_0 "$?" 0
( stack_down() { return 0; }; FAKE_STATUS=0; FAKE_LISTING="a1 mine"; (exit 3); finish label mine image-a ) > /dev/null
check removed_stack_keeps_the_status_of_a_red_run "$?" 3

if [[ ${FAIL} -ne 0 ]]; then
    echo "==> ownership: failed"
    exit 1
fi
echo "==> ownership: green"
