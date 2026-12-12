# The language model address of the song writer tests: a relay to LiteLLM and
# a model that answers without sections, on the standard library only.
FROM mwaeckerlin/python
COPY fake_llm.py /app/main.py
EXPOSE 8000
HEALTHCHECK --interval=2s --timeout=3s --retries=30 \
    CMD ["/usr/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["-u", "main.py"]
