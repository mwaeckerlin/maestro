# LiteLLM of the song writer tests: the image mwaeckerlin/litellm with the
# models of config.yaml, which pass every request on to tests/e2e/ollama.
FROM mwaeckerlin/litellm
COPY config.yaml /etc/litellm/song-writer.yaml
CMD ["--config", "/etc/litellm/song-writer.yaml", "--port", "4000"]
