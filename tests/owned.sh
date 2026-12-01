# Ownership check of the end-to-end runner, sourced by tests/run-e2e.sh.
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
