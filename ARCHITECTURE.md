# Architecture Overview

## Component Diagram

```text
Write Path:
PDF -> PDF Loader -> Text Splitter -> MiniLM Embedder -> Qdrant

Read Path:
Question -> MiniLM Embedder -> Qdrant Search -> Context Builder -> Gemini -> Answer
```

## Package Structure

```text
rag_practice/
├── main.go
├── internal/
│   ├── chunking/
│   │   └── splitter.go
│   ├── config/
│   │   └── config.go
│   ├── embeddings/
│   │   └── minilm.go
│   ├── llm/
│   │   └── gemini.go
│   ├── pdf/
│   │   └── extractor.go
│   ├── rag/
│   │   └── service.go
│   └── vectorstore/
│       └── qdrant.go
├── Dockerfile
├── docker-compose.yml
└── go.mod
```

## Data Flow

### Indexing

1. `internal/pdf/extractor.go` reads PDF pages and creates Eino documents with page metadata.
2. `internal/chunking/splitter.go` splits page text into overlapping chunks.
3. `internal/embeddings/minilm.go` generates 384-dimensional vectors with `all-MiniLM-L6-v2` through ONNX Runtime.
4. `internal/vectorstore/qdrant.go` creates the Qdrant collection if needed and stores chunk vectors plus metadata.

### Querying

1. `internal/embeddings/minilm.go` embeds the user query with the same local model used for indexing.
2. `internal/vectorstore/qdrant.go` performs cosine similarity search in Qdrant.
3. `internal/rag/service.go` formats the retrieved chunks with source/page metadata.
4. `internal/llm/gemini.go` sends the question, retrieved context, and session history to Gemini.

## Key Design Choices

### Local Embeddings

The app embeds text locally with MiniLM. This avoids an external embedding service and keeps indexing/query embeddings in the same vector space.

### Embedded Model Asset

The MiniLM Go dependency uses `go:embed` for `model.onnx`, but the module contains a Git LFS pointer. The Dockerfile downloads the real ONNX model, verifies its SHA-256, replaces the pointer before `go build`, and embeds the real model into the binary.

### ONNX Runtime

ONNX Runtime is required as a shared library at runtime. The Dockerfile downloads ONNX Runtime in the builder stage and copies only `libonnxruntime.so.1.22.0` into the final image.

### Qdrant Ports

In `docker-compose.yml`, Qdrant maps:

- Host `6335` -> container REST port `6333`
- Host `6336` -> container gRPC port `6334`

The Go Qdrant client uses gRPC. Inside the Docker network, the app connects to `qdrant:6334`. From the host, use `localhost:6336`.

### Metadata Preservation

Chunks keep source metadata so answers can be traced back to documents and pages:

```go
metadata := map[string]any{
    "source":    filePath,
    "filename":  fileName,
    "doc_id":    docID,
    "page_num":  pageNum,
    "chunk_idx": chunkIndex,
}
```

### Session History

The RAG service stores conversation history by session ID:

```go
type Service struct {
    sessions map[string][]*schema.Message
}
```

The CLI supports `new`, `clear`, `history`, `exit`, and `quit`.

## Performance Notes

- Embedding generation is local and CPU-bound.
- The embedded model makes the binary large, but removes runtime model downloads.
- Qdrant storage grows with the number of chunks.
- Gemini calls are the main per-query external dependency and cost driver.

## Configuration Defaults

```text
QDRANT_HOST=localhost
QDRANT_PORT=6334
QDRANT_COLLECTION=documents
VECTOR_DIMENSION=384
GEMINI_MODEL=gemini-3-flash-preview
CHUNK_SIZE=1024
CHUNK_OVERLAP=256
TOP_K=5
SCORE_THRESHOLD=0.7
```
