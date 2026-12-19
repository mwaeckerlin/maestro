/*
 * maestro-landlock-exec: runs a program of a user under the Landlock rule set
 * Maestro built for him, without Python code between the fork and the program.
 *
 * Usage: maestro-landlock-exec <rule set descriptor> <file to run> <argv0> [argument...]
 *
 * app/maestro_users.py builds the rule set, hands its descriptor to the child
 * through pass_fds, and runs this file in place of the program. It sets
 * PR_SET_NO_NEW_PRIVS, which landlock_restrict_self requires without a
 * capability, restricts itself, closes the descriptor and replaces itself with
 * the program; the rule set stays with the program and every child of it.
 *
 * Exit codes before the program runs: 100 + errno where prctl or
 * landlock_restrict_self fails, 126 where the program cannot run, 127 where it
 * does not exist, 125 for wrong arguments.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef __NR_landlock_restrict_self
#define __NR_landlock_restrict_self 446
#endif

int main(int argc, char *argv[]) {
    if (argc < 4) {
        fprintf(stderr, "maestro-landlock-exec: usage: maestro-landlock-exec <rule set descriptor> <file to run> <argv0> [argument...]\n");
        return 125;
    }
    char *end = NULL;
    errno = 0;
    long descriptor = strtol(argv[1], &end, 10);
    if (errno != 0 || end == argv[1] || *end != '\0' || descriptor < 0 || descriptor > INT_MAX) {
        fprintf(stderr, "maestro-landlock-exec: %s is no descriptor\n", argv[1]);
        return 125;
    }
    if (prctl(PR_SET_NO_NEW_PRIVS, 1UL, 0UL, 0UL, 0UL) != 0) {
        int code = errno;
        fprintf(stderr, "maestro-landlock-exec: prctl(PR_SET_NO_NEW_PRIVS): %s\n", strerror(code));
        return 100 + code;
    }
    if (syscall(__NR_landlock_restrict_self, (int)descriptor, 0) != 0) {
        int code = errno;
        fprintf(stderr, "maestro-landlock-exec: landlock_restrict_self: %s\n", strerror(code));
        return 100 + code;
    }
    close((int)descriptor);
    execv(argv[2], argv + 3);
    int code = errno;
    fprintf(stderr, "maestro-landlock-exec: %s: %s\n", argv[2], strerror(code));
    return code == ENOENT ? 127 : 126;
}
