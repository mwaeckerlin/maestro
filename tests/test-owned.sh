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
FAKE_V_LISTING=""
FAKE_N_LISTING=""
FAKE_V_STATUS=0
FAKE_N_STATUS=0
FAKE_VIA=both
docker() {
    if [[ "$1" == image ]]; then
        IMAGE_CALLS=$((IMAGE_CALLS + 1))
        return 0
    fi
    if [[ "$1" == volume || "$1" == network ]]; then
        local query="${4%%=*}" listing status
        if [[ "$1" == volume ]]; then listing="${FAKE_V_LISTING}"; status="${FAKE_V_STATUS}"; else listing="${FAKE_N_LISTING}"; status="${FAKE_N_STATUS}"; fi
        # FAKE_VIA names the query that answers; the other one is listed successfully and empty
        [[ "${FAKE_VIA}" != both && "${FAKE_VIA}" != "${query}" ]] && return 0
        [[ "${status}" == 0 ]] || return "${status}"
        [[ -z "${listing}" ]] || printf '%b\n' "${listing}"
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

echo "==> owned_by, volumes and networks"
# with no container: a volume or network that is unlabelled, foreign or mixed, or whose listing fails,
# found by the label query or by the name query alone, is not owned
for kind in V N; do
    for via in name label; do
        for state in unlabelled foreign mixed fail; do
            FAKE_STATUS=0; FAKE_LISTING=""; FAKE_V_LISTING=""; FAKE_N_LISTING=""; FAKE_V_STATUS=0; FAKE_N_STATUS=0; FAKE_VIA="${via}"
            case "${state}" in
                unlabelled) listing="project_x " ;;
                foreign) listing="project_x other" ;;
                mixed) listing="project_x mine\nproject_y " ;;
                fail) listing="" ;;
            esac
            if [[ "${state}" == fail ]]; then printf -v "FAKE_${kind}_STATUS" '%s' 1; else printf -v "FAKE_${kind}_LISTING" '%s' "${listing}"; fi
            expect "via_${via}_${state}_${kind}_is_not_owned" 1
        done
    done
    # an unrelated name that only contains the project name is no resource of the project
    FAKE_V_LISTING=""; FAKE_N_LISTING=""; FAKE_V_STATUS=0; FAKE_N_STATUS=0; FAKE_VIA=name
    printf -v "FAKE_${kind}_LISTING" '%s' "xproject_x other"
    expect "unrelated_substring_${kind}_name_is_owned" 0
done
FAKE_V_LISTING="project_x mine"; FAKE_N_LISTING="project_default mine"; FAKE_VIA=both
expect own_volumes_and_networks_are_owned 0
FAKE_VIA=both
FAKE_V_LISTING="project_x other"; FAKE_N_LISTING=""
FAKE_STATUS=0; FAKE_LISTING=""; DOWN_STATUS=0; cleanup_case foreign_volume_keeps_the_stack 1 0 0
FAKE_V_LISTING=""; FAKE_N_LISTING="project_default "
FAKE_STATUS=0; FAKE_LISTING=""; DOWN_STATUS=0; cleanup_case unlabelled_network_keeps_the_stack 1 0 0
FAKE_V_LISTING="project_x mine"; FAKE_N_LISTING="project_default mine"
FAKE_STATUS=0; FAKE_LISTING="a1 mine"; DOWN_STATUS=0; cleanup_case owned_volumes_and_networks_are_removed 0 1 1
FAKE_V_LISTING=""; FAKE_N_LISTING=""

# negative in a copy: without the volume and network check, a foreign volume is owned
MUTANT_FILE=$(mktemp)
LOOP='for kind in volume network; do'
NOLOOP='for kind in; do'
MUTANT=$(<"$(dirname "$0")/owned.sh")
MUTANT="${MUTANT/"${LOOP}"/"${NOLOOP}"}"
if [[ "${MUTANT}" != *"${LOOP}"* ]]; then
    printf '%s\n' "${MUTANT}" > "${MUTANT_FILE}"
    FAKE_STATUS=0; FAKE_LISTING=""; FAKE_V_LISTING="project_x other"; FAKE_N_LISTING=""; FAKE_VIA=both
    ( source "${MUTANT_FILE}"; owned_by label mine )
    check mutant_without_the_volume_and_network_check_owns_a_foreign_volume "$?" 0
else
    echo "  FAIL  mutant_of_the_volume_check_was_built: the loop of owned_by has another form"
    FAIL=1
fi
rm -f "${MUTANT_FILE}"
FAKE_V_LISTING=""; FAKE_N_LISTING=""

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
