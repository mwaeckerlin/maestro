# The language model behind LiteLLM in the song writer tests: Ollama on the
# CPU with qwen3:0.6b, a reasoning model of about 520 MB that Ollama thinks
# with or without on request. The model is pulled while the image builds, so a
# test run downloads nothing; the build cache keeps the layer. The context holds
# the song writer's prompt and the 12288 tokens of the default Max tokens.
FROM ollama/ollama:latest
ARG MODEL=qwen3:0.6b
ENV HOME=/var/lib/ollama \
    OLLAMA_MODELS=/var/lib/ollama/models \
    OLLAMA_HOST=0.0.0.0:11434 \
    OLLAMA_CONTEXT_LENGTH=16384
RUN install -d -o 65534 -g 65534 /var/lib/ollama
USER 65534:65534
# the server runs only for the pull, then the step ends it
RUN ollama serve & server=$!; \
    for attempt in $(seq 60); do ollama list > /dev/null 2>&1 && break; sleep 1; done; \
    ollama pull "${MODEL}" && kill "${server}"
EXPOSE 11434
HEALTHCHECK --interval=5s --timeout=5s --retries=60 CMD ["ollama", "list"]
