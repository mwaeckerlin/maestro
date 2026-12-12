FROM python:slim
WORKDIR /tests
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# the node of playwright's driver needs libatomic, which python:slim does not carry
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 && rm -rf /var/lib/apt/lists/*
RUN playwright install --with-deps chromium
COPY pytest.ini conftest.py test_*.py ./
