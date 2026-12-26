> 🌐 **Language:** **English** | [Tiếng Việt](README.vi.md)

# AnythingLLM v1.21.0 Workspace RAG Example (`anythingllm-rag-example`)

> **Project #4 / 9 in the hands-on RAG Mastery Series (one standalone repo per framework):**
> Learn **All-in-One Private Workspace RAG** with **AnythingLLM v1.21.0** — embedded **LanceDB** vector storage, **Workspace isolation**, **`query` vs `chat` grounding modes**, **Document Pinning**, **raw vector search debugging**, and **isolated Threads** over the official `/api/v1/*` Developer REST & SSE API. Runs in **1 lightweight Docker container (~400–800 MB RAM)** and ships with an **offline loopback demo (`make demo-offline`)**.

```text
data/docs/*.md (Aurora Robotics Engineering & Safety KB)
   │
   ▼  POST /api/v1/document/upload            (Shared Document Library)
   ▼  POST /api/v1/workspace/{slug}/update-embeddings  (Embedded LanceDB)
   ├─ Optional: POST /api/v1/workspace/{slug}/update-pin (Always-in-context Pinned Doc)
   ├─ Debug retrieval: POST /api/v1/workspace/{slug}/vector-search (topN, scoreThreshold)
   ▼
  POST /api/v1/workspace/{slug}[/thread/{threadSlug}]/stream-chat
       • mode="query" -> Strict RAG (refuses out-of-scope questions)
       • mode="chat"  -> Hybrid (blends RAG context + general LLM knowledge)
```

---

## 1. Five Core AnythingLLM RAG Concepts You Will Master

1. **Workspace-Scoped Isolation (Embedded LanceDB):** Each workspace (`slug`) gets its own LanceDB vector namespace, `similarityThreshold`, `topN`, system prompt, and chat history inside one self-contained `./storage` folder.
2. **`query` Mode vs `chat` Mode:** Compare strict grounded RAG (`mode="query"` refuses when no chunks pass `similarityThreshold`) against conversational blending (`mode="chat"`). AnythingLLM's own default, `mode="automatic"`, is also accepted: it runs an agent with tools when the model supports tool calling, and otherwise behaves like `chat`.
3. **Document Pinning (`update-pin`):** Pin short, mission-critical policy files (like `safety_protocol.md`) directly into every prompt so safety thresholds (`EST-01`, `12 kg` payload) are never lost to chunking or top-K cutoffs.
4. **Two-Stage Library → Workspace Embeddings:** Upload once to the shared library (`/api/v1/document/upload`), then selectively attach or remove documents across workspaces (`/update-embeddings`).
5. **Raw Vector Search & Isolated Threads:** Debug similarity `score` / `distance` directly via `/vector-search` without paying LLM latency, and separate engineering investigations into clean Threads (`/thread/new`, `/thread/{threadSlug}/stream-chat`).

---

## 2. Try It in 5 Seconds (Offline Mode — Zero Docker Needed)

```bash
# 1. Install minimal .venv (httpx + python-dotenv only)
make setup

# 2. Run the full 8-step API lifecycle offline against an ephemeral 127.0.0.1 mock server
make demo-offline
```

---

## 3. Running Real AnythingLLM Locally (Single-Container Docker Compose)

### Step 1: Start AnythingLLM on Loopback `127.0.0.1:3001`
```bash
cp .env.example .env && chmod 600 .env
make up
```
On Linux, `make up` changes the owner of `./storage` to UID 1000, the user the image runs as, so you may need `sudo` to edit or delete it.

Open **http://127.0.0.1:3001** in your browser and complete onboarding:
* **Free local Ollama on macOS:** select **Ollama** (`http://host.docker.internal:11434`, chat model `qwen2.5:3b`, embedding model `nomic-embed-text`).
* **OpenAI / Gemini / Groq:** select your cloud provider and enter your key in the AnythingLLM UI.
* **Vector Database:** keep the default embedded **LanceDB** (zero extra containers!).
* Go to **Settings → Developer API → Generate New API Key**, paste it into `ANYTHINGLLM_API_KEY` inside `.env`.

### Step 2: Run the 5 CLI Labs Against Live AnythingLLM
```bash
# Lab 1: Verify health, API key scopes, and create an isolated workspace
make ping
make auth
.venv/bin/python -m anythingllm_rag create-workspace --name "Aurora Robotics KB" --mode query --similarity-threshold 0.25 --top-n 4

# Lab 2: Upload & embed all 4 Aurora Robotics docs into LanceDB
# (safe to re-run: unchanged files are skipped and changed files replace the old version)
# (files are matched by the folder's absolute path, so moving the folder uploads them again as new documents)
.venv/bin/python -m anythingllm_rag upload --slug aurora-robotics-kb --embed

# Lab 3: Pin safety_protocol.md (replace <doc_path> from Lab 2 output)
.venv/bin/python -m anythingllm_rag pin --slug aurora-robotics-kb --doc-path "<doc_path>" --status true

# Lab 4: Debug raw LanceDB vector search without calling an LLM
.venv/bin/python -m anythingllm_rag search "BMS-410 cell imbalance" --slug aurora-robotics-kb --top-n 3

# Lab 5: Compare strict `query` mode (SSE streaming), unpin to test out-of-scope refusal, & Threads
# Note: in AnythingLLM v1.21.0, pinned docs are always injected into prompt context (bypassing the empty-context refusal gate),
# so unpin safety_protocol.md before testing strict out-of-scope refusal.
# Sources cited earlier in a session are also reused as context, so ask that question in a new --session-id.
# Refusal also needs every chunk to score below the workspace's similarityThreshold. If the LLM still answers, check the
# scores with `search "Who won the 1998 World Cup?" --threshold 0` and raise the threshold in the workspace settings.
.venv/bin/python -m anythingllm_rag ask "What is the max payload and EST-01 response time?" --slug aurora-robotics-kb --mode query --stream
.venv/bin/python -m anythingllm_rag pin --slug aurora-robotics-kb --doc-path "<doc_path>" --status false
.venv/bin/python -m anythingllm_rag ask "Who won the 1998 World Cup?" --slug aurora-robotics-kb --mode query --session-id refusal-test
.venv/bin/python -m anythingllm_rag threads create --slug aurora-robotics-kb --name "OTA Debug"
```

---

## 4. Testing & Security Practices

```bash
make test
```

* `docker-compose.yml` pins `mintplexlabs/anythingllm:1.21.0`, binds strictly to **`127.0.0.1:3001:3001`**, runs as non-root `UID 1000`, and omits `cap_add: SYS_ADMIN` by default (least privilege).
* Zero secrets in tracked files; `AnythingLLMAPIError` redacts Bearer tokens (`[REDACTED]`) and suppresses raw `httpx` exception chains.
* File uploads enforce directory containment (`Path.resolve().is_relative_to`), symlink-loop protection, canonical deduplication, deterministic MIME types, and a 10 MB upload cap.

---

## 5. Official References & Series Navigation

* **Official AnythingLLM Repository:** [Mintplex-Labs/anything-llm](https://github.com/Mintplex-Labs/anything-llm)
* **Official AnythingLLM Docs & Swagger API:** [AnythingLLM Docs](https://docs.anythingllm.com/) *(live Swagger UI at `http://127.0.0.1:3001/api/docs`)*
* **Previous (#3/9):** [flowise-rag-example](https://github.com/AJackTi/flowise-rag-example) · **Next (#5/9):** [pathway-rag-example](https://github.com/AJackTi/pathway-rag-example)

---

## 6. License

MIT © AJackTi. See [LICENSE](LICENSE). AnythingLLM itself is a separate project with its own licence.
