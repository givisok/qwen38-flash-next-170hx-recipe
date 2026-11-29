# Test image for the base-jump prep: the upstream nightly plus the few test
# dependencies its own tests import at collection time (tblib for
# tests/conftest.py, pytest plugins, httpx for the API-layer tests, the Cohere
# parser packages for tests/parser/cohere) and ruff, for linting the ports the
# way upstream's CI does. Nothing else is added: torch / vLLM / transformers
# stay exactly as shipped.
FROM vllm/vllm-openai:nightly-70b67cf80585b671b57ea748232ff6c68e7ba4d7
RUN pip install --no-cache-dir \
    tblib pytest-asyncio pytest-timeout pytest-forked httpx \
    "cohere-melody>=0.14.0" "cohere>=7.0.0" ruff
