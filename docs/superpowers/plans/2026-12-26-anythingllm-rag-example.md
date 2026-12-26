# `anythingllm-rag-example` Implementation Plan

**Goal:** Build and publish standalone Project #4 (`anythingllm-rag-example`) targeting AnythingLLM `v1.21.0` with hardened single-container Compose, Aurora Robotics sample docs, typed REST/SSE client, loopback mock server, 12-command CLI, bilingual English/Vietnamese READMEs, and full offline tests.

**Spec:** [2026-12-26-anythingllm-rag-example-design.md](../specs/2026-12-26-anythingllm-rag-example-design.md)

## Tasks
1. Config validation (`config.py`) + path-safe file upload & deterministic MIME guards (`files.py`) + tests (`tests/test_config_and_files.py`).
2. Single-container `docker-compose.yml` (`mintplexlabs/anythingllm:1.21.0` on `127.0.0.1:3001`) + 4 Aurora Robotics docs (`data/docs/*.md`) + asset tests (`tests/test_assets_and_compose.py`).
3. Typed AnythingLLM v1.21.0 REST & SSE client (`client.py`) + mock transport tests (`tests/test_client.py`).
4. Loopback `MockAnythingLLMServer` (`mock_server.py`), 12-subcommand CLI (`cli.py`, `__main__.py`), `Makefile`, and end-to-end tests (`tests/test_cli_and_mock_server.py`).
5. English default `README.md` + Vietnamese `README.vi.md`, full offline verification, independent whole-branch code review, TDD fix pass, and GitHub publish.
