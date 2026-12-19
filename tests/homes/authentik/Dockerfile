# The identity provider of tests/run-homes.sh with its blueprint, from the image
# of the Authentik release tests/run-homes.sh names (tests/homes/authentik-release.py);
# Authentik carries no tag latest, and the proxy outpost runs the same release
ARG AUTHENTIK_VERSION
FROM ghcr.io/goauthentik/server:${AUTHENTIK_VERSION}
COPY --chown=1000:1000 blueprints /blueprints/custom
USER 1000:1000
