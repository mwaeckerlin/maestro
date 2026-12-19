# The image under test with the GPU-free harness of the per-user homes as
# entrypoint. The image comes from the run's own tag; the default is the
# shared tag of a manual build. The setup of the homes, which creates the
# volumes, is the image of tests/homes/setup.
ARG MAESTRO_IMAGE=mwaeckerlin/maestro

FROM ${MAESTRO_IMAGE}
COPY harness.py /tests/
ENTRYPOINT ["/opt/maestro/venv/bin/python", "/tests/harness.py"]
