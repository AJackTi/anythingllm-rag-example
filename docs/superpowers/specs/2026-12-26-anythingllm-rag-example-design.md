# Design Document: `anythingllm-rag-example` (Project #4 of 8)

- **Date:** 2026-12-26
- **Local Directory:** `<RAG-root>/anythingllm-rag-example`
- **GitHub Repo:** `https://github.com/AJackTi/anythingllm-rag-example` (public, standalone)
- **Upstream Baseline:** `Mintplex-Labs/anything-llm@v1.21.0` (`mintplexlabs/anythingllm:1.21.0`)

## Intent & Core RAG Concepts
Teaches **All-in-One Private Workspace RAG** with embedded LanceDB and Developer API (`/api/v1/*`):
1. **Workspace Isolation:** Dedicated LanceDB vector namespace, `similarityThreshold`, `topN`, system prompt, and chat history per workspace slug.
2. **`query` vs `chat` Mode:** Strict grounded RAG (`query` refuses out-of-scope questions) vs blended conversational mode (`chat`).
3. **Document Library → Workspace Embedding + Document Pinning (`update-pin`):** Separating upload from workspace vectorization (`adds`/`deletes`) and pinning critical policy docs directly into prompt context.
4. **Raw Vector Search (`/vector-search`) & Threaded Conversations (`/thread/*`):** Debugging `score`/`distance` independent of the LLM and isolating multi-turn threads.

## Security & Verification Constraints
- Single-container `docker-compose.yml` pinned to `mintplexlabs/anythingllm:1.21.0`, strictly bound to `127.0.0.1:3001:3001`, running as non-root `USER anythingllm` (`UID 1000`), `./storage:/app/server/storage` gitignored, least privilege (no `SYS_ADMIN` enabled by default).
- Blank API keys in `.env.example`, Bearer token redaction in `AnythingLLMAPIError`, non-mutating `dotenv_values()`, path-safe uploads with symlink deduplication & loop guard & 10 MB cap, loopback-only (`127.0.0.1:0`) `MockAnythingLLMServer`, zero `pickle`.
- English default `README.md` + Vietnamese `README.vi.md`.
- Offline TDD verification (`pytest -v` + `make demo-offline`) + independent whole-branch review before publishing.
