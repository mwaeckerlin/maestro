# The image under test with the GPU-free harness as entrypoint. The image comes
# from the run's own tag; the default is the shared tag of a manual build.
ARG MAESTRO_IMAGE=mwaeckerlin/maestro
FROM ${MAESTRO_IMAGE}
COPY harness.py /tests/harness.py
ENTRYPOINT ["/opt/maestro/venv/bin/python", "/tests/harness.py"]
