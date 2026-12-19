# pytest with Playwright and Chromium, run as an unprivileged user; the Python
# packages live in a virtual environment of their own
FROM python:slim
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/playwright
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/venv/bin
WORKDIR /tests
# the Playwright driver needs libatomic, which python:slim no longer carries
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
RUN /opt/venv/bin/pip install --no-cache-dir --upgrade pip
COPY requirements.txt ./
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements.txt
RUN /opt/venv/bin/playwright install --with-deps chromium
RUN useradd --create-home --uid 2000 --user-group tester
COPY conftest.py test_*.py ./
USER tester
CMD ["/opt/venv/bin/pytest", "-v", "--tb=short", "--durations=0", "-W", "error", "-p", "no:cacheprovider"]
