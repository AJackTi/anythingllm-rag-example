> 🌐 **Language:** [English](README.md) | **Tiếng Việt**

# AnythingLLM v1.21.0 Workspace RAG Example (`anythingllm-rag-example`)

> **Dự án #4 / 9 trong lộ trình học thực chiến RAG (mỗi thư viện một repo độc lập):**
> Nắm vững mô hình **All-in-One Private Workspace RAG** với **AnythingLLM v1.21.0** — tích hợp sẵn **LanceDB** không cần cài thêm Vector DB ngoài, cô lập tri thức theo **Workspace**, so sánh chế độ **`query` vs `chat`**, **Document Pinning (ghim tài liệu vào ngữ cảnh)**, **Vector Search debug** và **Threads** qua Developer REST/SSE API (`/api/v1/*`). Chạy chỉ bằng **1 container Docker nhẹ (~400–800 MB RAM)** và có sẵn chế độ **chạy offline không cần Docker (`make demo-offline`)**.

```text
data/docs/*.md (Aurora Robotics Engineering & Safety KB)
   │
   ▼  POST /api/v1/document/upload            (Thư viện tài liệu dùng chung)
   ▼  POST /api/v1/workspace/{slug}/update-embeddings  (Embedded LanceDB)
   ├─ Tùy chọn: POST /api/v1/workspace/{slug}/update-pin (Ghim tài liệu luôn vào prompt)
   ├─ Debug retrieval thuần: POST /api/v1/workspace/{slug}/vector-search (topN, scoreThreshold)
   ▼
  POST /api/v1/workspace/{slug}[/thread/{threadSlug}]/stream-chat
       • mode="query" -> RAG chặt (từ chối trả lời nếu ngoài tài liệu)
       • mode="chat"  -> Lai giữa ngữ cảnh RAG và kiến thức chung của LLM
```

---

## 1. Năm kiến thức RAG cốt lõi bạn sẽ nắm vững từ AnythingLLM

1. **Cô lập tri thức theo Workspace (Embedded LanceDB):** Mỗi workspace (`slug`) sở hữu namespace LanceDB riêng, `similarityThreshold`, `topN`, system prompt và lịch sử chat lưu gọn trong thư mục `./storage`.
2. **Chế độ `query` vs `chat`:** So sánh trực tiếp chế độ RAG chặt (`mode="query"` từ chối khi không tìm thấy chunk vượt ngưỡng) với chế độ hội thoại mở (`mode="chat"`). Client cũng hỗ trợ `mode="automatic"`, mặc định của AnythingLLM: chạy agent kèm công cụ nếu model hỗ trợ tool calling, nếu không thì hoạt động như `chat`.
3. **Document Pinning (`update-pin`):** Ghim toàn bộ nội dung tài liệu quan trọng ngắn (như `safety_protocol.md`) thẳng vào cửa sổ prompt để các giới hạn an toàn (`EST-01`, tải trọng `12 kg`) không bao giờ bị rơi mất khi chia chunk.
4. **Tách bước Upload thư viện & Nhúng vào Workspace:** Upload tài liệu một lần (`/api/v1/document/upload`), rồi gắn hoặc gỡ linh hoạt cho nhiều workspace khác nhau (`/update-embeddings`).
5. **Debug Vector Search thuần & Thread cô lập:** Kiểm tra trực tiếp điểm `score` / `distance` bằng `/vector-search` không tốn gọi LLM, đồng thời tách các phiên điều tra sự cố thành từng Thread độc lập (`/thread/new`).

---

## 2. Chạy thử ngay trong 5 giây (Chế độ Offline — không cần Docker)

```bash
# 1. Cài .venv cực nhẹ (chỉ httpx + python-dotenv)
make setup

# 2. Chạy trọn bộ 8 bước API offline qua mock server 127.0.0.1 tạm thời
make demo-offline
```

---

## 3. Chạy AnythingLLM thật trên máy cá nhân (Docker Compose 1 container)

### Bước 1: Khởi động AnythingLLM trên loopback `127.0.0.1:3001`
```bash
cp .env.example .env && chmod 600 .env
make up
```
Trên Linux, `make up` đổi chủ sở hữu của `./storage` sang UID 1000 (user mà image sử dụng), nên có thể bạn cần `sudo` để sửa hoặc xóa thư mục này.

Mở **http://127.0.0.1:3001** trên trình duyệt để thiết lập ban đầu:
* **Dùng Ollama miễn phí trên Mac:** chọn **Ollama** (`http://host.docker.internal:11434`, chat model `qwen2.5:3b`, embedding `nomic-embed-text`).
* **Dùng OpenAI / Gemini / Groq:** chọn nhà cung cấp cloud và dán API key ngay trên UI AnythingLLM.
* **Vector Database:** giữ mặc định **LanceDB** tích hợp sẵn (không cần thêm container).
* Vào **Settings → Developer API → Generate New API Key**, copy dán vào `ANYTHINGLLM_API_KEY` trong `.env`.

### Bước 2: Năm bài thực hành CLI với AnythingLLM thật
```bash
# Bài 1: Kiểm tra server, quyền API key và tạo workspace cô lập
make ping
make auth
.venv/bin/python -m anythingllm_rag create-workspace --name "Aurora Robotics KB" --mode query --similarity-threshold 0.25 --top-n 4

# Bài 2: Upload & nhúng toàn bộ 4 tài liệu Aurora Robotics vào LanceDB
# (chạy lại an toàn: file không đổi được bỏ qua, file đã sửa sẽ thay thế bản cũ)
# (file được nhận diện theo đường dẫn tuyệt đối của thư mục, nên nếu chuyển thư mục thì chúng sẽ được upload lại thành tài liệu mới)
.venv/bin/python -m anythingllm_rag upload --slug aurora-robotics-kb --embed

# Bài 3: Ghim safety_protocol.md (thay <doc_path> lấy từ kết quả Bài 2)
.venv/bin/python -m anythingllm_rag pin --slug aurora-robotics-kb --doc-path "<doc_path>" --status true

# Bài 4: Debug vector search trực tiếp không gọi LLM
.venv/bin/python -m anythingllm_rag search "BMS-410 cell imbalance" --slug aurora-robotics-kb --top-n 3

# Bài 5: Hỏi đáp chế độ `query` chặt (SSE streaming), gỡ ghim để test từ chối ngoài phạm vi & tạo Thread
# Lưu ý: trên AnythingLLM v1.21.0, tài liệu đang ghim luôn được chèn vào ngữ cảnh prompt (vượt qua cổng từ chối ngữ cảnh rỗng),
# nên hãy gỡ ghim safety_protocol.md trước khi thử câu hỏi ngoài phạm vi.
# Các nguồn đã trích dẫn trước đó trong cùng session cũng được dùng lại làm ngữ cảnh, nên hãy hỏi câu này với --session-id mới.
# Để bị từ chối, mọi chunk cũng phải có điểm thấp hơn similarityThreshold của workspace. Nếu LLM vẫn trả lời, hãy xem điểm
# bằng `search "Who won the 1998 World Cup?" --threshold 0` rồi tăng ngưỡng trong phần cài đặt workspace.
.venv/bin/python -m anythingllm_rag ask "What is the max payload and EST-01 response time?" --slug aurora-robotics-kb --mode query --stream
.venv/bin/python -m anythingllm_rag pin --slug aurora-robotics-kb --doc-path "<doc_path>" --status false
.venv/bin/python -m anythingllm_rag ask "Who won the 1998 World Cup?" --slug aurora-robotics-kb --mode query --session-id refusal-test
.venv/bin/python -m anythingllm_rag threads create --slug aurora-robotics-kb --name "OTA Debug"
```

---

## 4. Kiểm thử & Lưu ý bảo mật

```bash
make test
```

* `docker-compose.yml` ghim bản `mintplexlabs/anythingllm:1.21.0`, chỉ bind **`127.0.0.1:3001:3001`**, chạy bằng user không phải root (`UID 1000`), và mặc định **không bật** `cap_add: SYS_ADMIN` (nguyên tắc tối thiểu đặc quyền).
* Không lưu API key trong mã nguồn; `AnythingLLMAPIError` tự động che Bearer token (`[REDACTED]`).
* Upload kiểm soát ranh giới thư mục (`Path.resolve().is_relative_to`), chặn vòng lặp symlink, khử trùng lặp symlink, map MIME tường minh và giới hạn dung lượng 10 MB.

---

## 5. Tham chiếu chính thức & Điều hướng chuỗi dự án

* **Mã nguồn chính thức AnythingLLM:** [Mintplex-Labs/anything-llm](https://github.com/Mintplex-Labs/anything-llm)
* **Tài liệu & Swagger API:** [AnythingLLM Docs](https://docs.anythingllm.com/) *(xem Swagger trực tiếp tại `http://127.0.0.1:3001/api/docs`)*
* **Dự án trước (#3/9):** [flowise-rag-example](https://github.com/AJackTi/flowise-rag-example) · **Tiếp theo (#5/9):** [pathway-rag-example](https://github.com/AJackTi/pathway-rag-example)

---

## 6. Giấy phép

MIT © AJackTi. Xem [LICENSE](LICENSE). AnythingLLM là dự án riêng với giấy phép riêng.
