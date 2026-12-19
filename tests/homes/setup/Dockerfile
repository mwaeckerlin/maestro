# The setup of the per-user homes: the owner of the homes sets the POSIX ACL
# of the cluster with setfacl, which needs no root. The mount points give the
# named volumes homes and queue owner 100, group 1000 and mode 2770 on their
# first mount, as the cluster's /srv/ceph/home has; the model volume gets the
# same owner, so the setup writes a model of the deployment into it.
FROM python:slim
RUN apt-get update && apt-get install -y --no-install-recommends acl && rm -rf /var/lib/apt/lists/*
RUN install -d -m 2770 -o 100 -g 1000 /home /queue /models
COPY setup.py /tests/setup.py
USER 100:1000
ENTRYPOINT ["python", "/tests/setup.py"]
