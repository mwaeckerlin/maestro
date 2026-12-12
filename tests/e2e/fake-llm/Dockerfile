# The language model address of the song writer tests: a relay to LiteLLM and
# an OpenAI-compatible model for forced cases, on the standard library only.
FROM python:slim
COPY fake_llm.py /fake/fake_llm.py
USER nobody
EXPOSE 8000
HEALTHCHECK --interval=2s --timeout=3s --retries=30 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
ENTRYPOINT ["python", "-u", "/fake/fake_llm.py"]
