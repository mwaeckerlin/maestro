# Traefik of tests/run-homes.sh with its configuration copied in, run as an
# unprivileged user: it reads two files and listens on port 8080
FROM traefik:latest
COPY traefik.yml dynamic.yml /etc/traefik/
USER 65534:65534
