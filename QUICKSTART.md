# Quick Start Guide

## Step 1: Configure Gemini

Create or update `.env`:

```bash
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3-flash-preview
```

## Step 2: Start Qdrant

```bash
docker compose up -d qdrant
```

Open the dashboard at:

```text
http://localhost:6335/dashboard
```

## Step 3: Build the App Image

```bash
docker build -t rag:latest .
```

The image includes ONNX Runtime and an embedded MiniLM model.

## Step 4: Index a PDF

Put your PDFs in `./pdfs`, then run:

```bash
docker run --rm -it \
  --env-file .env \
  --network rag_practice_default \
  -e QDRANT_HOST=qdrant \
  -e QDRANT_PORT=6334 \
  -e QDRANT_COLLECTION=documents \
  -v "$PWD/pdfs:/app/pdfs" \
  rag:latest index /app/pdfs/your-file.pdf
```

Expected output:

```text
[1/1] Processing: /app/pdfs/your-file.pdf
Loading PDF: /app/pdfs/your-file.pdf
✓ Extracted 25 pages
✓ Created 87 chunks
Generating embeddings and storing in Qdrant...
✓ Stored 87 vectors
✓ Successfully indexed: /app/pdfs/your-file.pdf

Indexing complete!
```

## Step 5: Chat

```bash
docker run --rm -it \
  --env-file .env \
  --network rag_practice_default \
  -e QDRANT_HOST=qdrant \
  -e QDRANT_PORT=6334 \
  -e QDRANT_COLLECTION=documents \
  rag:latest chat
```

Example:

```text
🤖 RAG Assistant (Session: a1b2c3d4)
You: What is this document about?
Assistant: Based on the indexed documents, this appears to be about...
You: exit
Goodbye!
```

## Local Go Run

For local Go execution, start Qdrant with Compose and point the app at the host-mapped gRPC port:

```bash
export GEMINI_API_KEY=your-gemini-api-key
export QDRANT_HOST=localhost
export QDRANT_PORT=6336
export ONNXRUNTIME_LIB_PATH=/path/to/libonnxruntime.so

go build -o rag main.go
./rag index /path/to/document.pdf
./rag chat
```

## Troubleshooting

### Missing Gemini API Key

Set `GEMINI_API_KEY` in `.env` or export it in your shell.

### ONNX Runtime Error

The Docker image sets `ONNXRUNTIME_LIB_PATH` automatically. For local Go runs, install ONNX Runtime and set `ONNXRUNTIME_LIB_PATH` to the shared library path.

### Qdrant Connection Refused

- Start Qdrant: `docker compose up -d qdrant`
- Dashboard: `http://localhost:6335/dashboard`
- App inside Docker network: `QDRANT_HOST=qdrant`, `QDRANT_PORT=6334`
- App running on host: `QDRANT_HOST=localhost`, `QDRANT_PORT=6336`

## Useful Tuning

- `CHUNK_SIZE`: text chunk size, default `1024`
- `CHUNK_OVERLAP`: chunk overlap, default `256`
- `TOP_K`: retrieved chunks per query, default `5`
- `SCORE_THRESHOLD`: minimum relevance score, default `0.7`
