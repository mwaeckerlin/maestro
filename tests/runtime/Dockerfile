# The image under test plus the runtime contract; the image has no shell to
# receive a script at run time. The image comes from the run's own tag; the
# default is the shared tag of a manual build.
ARG MAESTRO_IMAGE=mwaeckerlin/maestro
FROM ${MAESTRO_IMAGE}
COPY check_runtime.py /tests/check_runtime.py
# the file list of huggingface.co/api/models/ResembleAI/chatterbox/tree/main,
# recorded 2026-12-12
COPY chatterbox-tree.json /tests/chatterbox-tree.json
ENTRYPOINT ["/opt/maestro/venv/bin/python", "/tests/check_runtime.py"]
