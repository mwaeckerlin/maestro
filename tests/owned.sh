# Ownership check and cleanup of the end-to-end runner, sourced by
# tests/run-e2e.sh.
#
#   owned_by <label> <owner>
#
# Succeeds when every container of the compose project COMPOSE_PROJECT_NAME
# carries the label <label> with the value <owner>, and when the project has no
# container. It fails when the listing fails, and when any container carries
# another owner or none: the listing prints the id before the label, so a
# container without the label is a line of its own and counts as foreign.
owned_by() {
    local listing id owner
    listing=$(docker ps -a --filter "label=com.docker.compose.project=${COMPOSE_PROJECT_NAME}" --format "{{.ID}} {{.Label \"$1\"}}") || return 1
    [[ -z "${listing}" ]] && return 0
    while read -r id owner; do
        [[ -n "${id}" && "${owner}" == "$2" ]] || return 1
    done <<< "${listing}"
    return 0
}

#   remove_stack <label> <owner> <image>...
#
# Removes the stack with its volumes through the function stack_down of the
# runner and then the images of the run. It fails, and removes nothing, when the
# stack is not owned, and it fails when stack_down fails. An image that is gone
# already is no failure.
remove_stack() {
    local label="$1" owner="$2"
    shift 2
    owned_by "${label}" "${owner}" || { echo "the project ${COMPOSE_PROJECT_NAME} holds a container of another owner, or its owner cannot be read, and stays"; return 1; }
    stack_down || { echo "the project ${COMPOSE_PROJECT_NAME} could not be removed"; return 1; }
    docker image rm "$@" > /dev/null 2>&1 || true
}

#   finish <label> <owner> <image>...
#
# The EXIT trap of the runner: the run ends with its own status, or with 1 when
# it succeeded and the stack could not be removed.
finish() {
    local status=$?
    remove_stack "$@" || status=1
    trap - EXIT
    exit "${status}"
}
