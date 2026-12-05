# Test image for a base move: the upstream nightly plus the few test
# dependencies its own tests import at collection time (tblib for
# tests/conftest.py, pytest plugins, httpx for the API-layer tests, the Cohere
# parser packages for tests/parser/cohere) and ruff, for linting the ports the
# way upstream's CI does. Nothing else is added: torch / vLLM / transformers
# stay exactly as shipped.
#
#   docker build -t vllm-jump-test:<base> --build-arg BASE=<nightly tag> .
#
# BASE is the nightly of the upstream commit the jump targets (the image vLLM's
# own CI built for that commit); the default is the base of 2026-12-05
# (2026-11-29: nightly-70b67cf80585b671b57ea748232ff6c68e7ba4d7).
ARG BASE=vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05
FROM ${BASE}
RUN pip install --no-cache-dir \
    tblib pytest-asyncio pytest-timeout pytest-forked httpx \
    "cohere-melody>=0.14.0" "cohere>=7.0.0" ruff
