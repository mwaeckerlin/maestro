/*
 * maestro-health: the HEALTHCHECK of the image. Exit code 0 once Maestro's
 * server answers GET /maestro-health on 127.0.0.1:42003 with status 200.
 *
 * Usage: maestro-health
 *
 * Under memory pressure without swap the kernel drops the file pages of every
 * program, and a new process reads each page it touches from disk again; this
 * program is linked statically and loads no interpreter and no module.
 * HealthProbe of app/maestro_serve.py answers the request on the server's
 * event loop, without a worker thread and without a file.
 *
 * The whole check ends within BUDGET_SECONDS, below the HEALTHCHECK timeout.
 * Exit code 1 where nothing listens, the server does not answer in time, or it
 * answers with another status; the reason goes to standard output.
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

/* the port of app/maestro_serve.py, EXPOSE of the image */
#define PORT 42003
/* below the HEALTHCHECK timeout of 15 seconds */
#define BUDGET_SECONDS 10
#define TEXT(value) #value
#define WITHIN(value) " within " TEXT(value) " seconds"

static const char REQUEST[] = "GET /maestro-health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n";

static long long now_ms(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (long long)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

static int unhealthy(const char *reason) {
    printf("maestro-health: not healthy: %s\n", reason);
    return 1;
}

/* waits until descriptor is ready for events, or the deadline passes; 1 ready, 0 deadline, -1 error */
static int wait_for(int descriptor, short events, long long deadline) {
    for (;;) {
        long long left = deadline - now_ms();
        if (left <= 0) {
            return 0;
        }
        struct pollfd entry = {.fd = descriptor, .events = events};
        int ready = poll(&entry, 1, (int)left);
        if (ready > 0) {
            return 1;
        }
        if (ready < 0 && errno != EINTR) {
            return -1;
        }
    }
}

int main(void) {
    long long deadline = now_ms() + BUDGET_SECONDS * 1000LL;
    int descriptor = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (descriptor < 0) {
        return unhealthy(strerror(errno));
    }
    struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons(PORT)};
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(descriptor, (struct sockaddr *)&address, sizeof address) < 0) {
        if (errno != EINPROGRESS) {
            return unhealthy(strerror(errno));
        }
        int ready = wait_for(descriptor, POLLOUT, deadline);
        if (ready == 0) {
            return unhealthy("no connection" WITHIN(BUDGET_SECONDS));
        }
        int error = 0;
        socklen_t length = sizeof error;
        if (ready < 0 || getsockopt(descriptor, SOL_SOCKET, SO_ERROR, &error, &length) < 0) {
            return unhealthy(strerror(errno));
        }
        if (error != 0) {
            return unhealthy(strerror(error));
        }
    }
    size_t sent = 0;
    while (sent < sizeof REQUEST - 1) {
        ssize_t count = send(descriptor, REQUEST + sent, sizeof REQUEST - 1 - sent, MSG_NOSIGNAL);
        if (count > 0) {
            sent += (size_t)count;
            continue;
        }
        if (count < 0 && errno != EAGAIN && errno != EINTR) {
            return unhealthy(strerror(errno));
        }
        int ready = wait_for(descriptor, POLLOUT, deadline);
        if (ready < 0) {
            return unhealthy(strerror(errno));
        }
        if (ready == 0) {
            return unhealthy("the server took no request" WITHIN(BUDGET_SECONDS));
        }
    }
    /* the status line, such as "HTTP/1.1 200 OK" */
    char answer[64] = {0};
    size_t received = 0;
    while (received < sizeof answer - 1 && memchr(answer, '\n', received) == NULL) {
        ssize_t count = recv(descriptor, answer + received, sizeof answer - 1 - received, 0);
        if (count > 0) {
            received += (size_t)count;
            continue;
        }
        if (count == 0) {
            break;
        }
        if (errno != EAGAIN && errno != EINTR) {
            return unhealthy(strerror(errno));
        }
        int ready = wait_for(descriptor, POLLIN, deadline);
        if (ready < 0) {
            return unhealthy(strerror(errno));
        }
        if (ready == 0) {
            return unhealthy("no answer" WITHIN(BUDGET_SECONDS));
        }
    }
    answer[received] = '\0';
    close(descriptor);
    char *end = strpbrk(answer, "\r\n");
    if (end != NULL) {
        *end = '\0';
    }
    if (strncmp(answer, "HTTP/1.", 7) == 0 && strncmp(answer + 8, " 200", 4) == 0) {
        return 0;
    }
    char reason[128];
    snprintf(reason, sizeof reason, "the server answered \"%s\"", answer);
    return unhealthy(reason);
}
