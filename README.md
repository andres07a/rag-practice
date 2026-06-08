# Go RAG Pipeline

A Retrieval-Augmented Generation (RAG) pipeline built in Go with local MiniLM embeddings, Qdrant vector search, and Google Gemini for answer generation.

## Features

- PDF document indexing with page and source metadata
- Local `all-MiniLM-L6-v2` embeddings through ONNX Runtime
- Qdrant vector storage and semantic search
- Gemini-powered chat with per-session conversation history
- Docker Compose setup for Qdrant and the RAG CLI

## Architecture

**Write Path**
```text
PDF -> Text Extraction -> Chunking -> MiniLM Embedding -> Qdrant
```

**Read Path**
```text
User Query -> MiniLM Embedding -> Qdrant Search -> Context -> Gemini
```

## Prerequisites

- Docker and Docker Compose
- Go 1.25.5 or later, if running locally outside Docker
- Gemini API key from Google AI Studio

Embeddings run inside the Go process using ONNX Runtime.

## Configuration

Create a `.env` file:

```bash
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3-flash-preview
```

Optional variables:

```bash
QDRANT_HOST=localhost
QDRANT_PORT=6334
QDRANT_COLLECTION=documents
VECTOR_DIMENSION=384
CHUNK_SIZE=1024
CHUNK_OVERLAP=256
TOP_K=5
SCORE_THRESHOLD=0.7
ONNXRUNTIME_LIB_PATH=/usr/local/lib/libonnxruntime.so.1.22.0
```

## Docker Usage

Start Qdrant:

```bash
docker compose up -d qdrant
```

Build the app image:

```bash
docker build -t rag:latest .
```

Index a PDF mounted from `./pdfs`:

```bash
docker run --rm -it \
  --env-file .env \
  --network rag_practice_default \
  -e QDRANT_HOST=qdrant \
  -e QDRANT_PORT=6334 \
  -v "$PWD/pdfs:/app/pdfs" \
  rag:latest index /app/pdfs/your-file.pdf
```

Start chat:

```bash
docker run --rm -it \
  --env-file .env \
  --network rag_practice_default \
  -e QDRANT_HOST=qdrant \
  -e QDRANT_PORT=6334 \
  rag:latest chat
```

Qdrant dashboard:

```text
http://localhost:6335/dashboard
```

The dashboard uses `6335` because `docker-compose.yml` maps host `6335` to Qdrant container port `6333`.

## Local Go Usage

If you run the app without Docker, install ONNX Runtime locally and point the app at the shared library:

```bash
export ONNXRUNTIME_LIB_PATH=/path/to/libonnxruntime.so
export GEMINI_API_KEY=your-gemini-api-key
export QDRANT_HOST=localhost
export QDRANT_PORT=6336
```

Then build and run:

```bash
go build -o rag main.go
./rag index /path/to/document.pdf
./rag chat
```

Use `QDRANT_PORT=6336` locally when talking to the Compose-managed Qdrant gRPC port.

## Commands

```bash
./rag index <pdf-file> [<pdf-file>...]
./rag chat [--session <id>]
```

Chat commands:

- `exit` or `quit`: close chat
- `new`: start a new session
- `clear`: clear current session history
- `history`: print current session history

## Troubleshooting

**`GEMINI_API_KEY environment variable is required`**

Set `GEMINI_API_KEY` in `.env` or export it before running locally.

**`failed to load minilm model` or ONNX Runtime errors**

Make sure `ONNXRUNTIME_LIB_PATH` points to the ONNX Runtime shared library. Docker images already set this.

**Qdrant connection refused**

Start Qdrant with `docker compose up -d qdrant`. For browser access, use `http://localhost:6335/dashboard`. For the app inside Docker Compose, use `qdrant:6334`. For the app running on your host against Compose Qdrant, use `localhost:6336`.
