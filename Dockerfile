# Stage 1: Build
FROM golang:1.25-bookworm AS builder

ARG MINILM_MODEL_SHA256=994a58868f7abacacbf2192aa0aae8f56da8c4505dbde2740c861b24426ede6b

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget ca-certificates tar \
    && rm -rf /var/lib/apt/lists/*

# Download ONNX Runtime 1.22.0, arch-aware.
RUN ARCH=$(dpkg --print-architecture) && \
    case "$ARCH" in \
      amd64) ONNX_ARCH="x64"     ;; \
      arm64) ONNX_ARCH="aarch64" ;; \
      *) echo "Unsupported arch: $ARCH" && exit 1 ;; \
    esac && \
    wget -q "https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-${ONNX_ARCH}-1.22.0.tgz" && \
    tar -xzf onnxruntime-linux-${ONNX_ARCH}-1.22.0.tgz && \
    cp onnxruntime-linux-${ONNX_ARCH}-1.22.0/lib/libonnxruntime.so.1.22.0 /usr/local/lib/ && \
    cp -r onnxruntime-linux-${ONNX_ARCH}-1.22.0/include /usr/local/ && \
    ln -s /usr/local/lib/libonnxruntime.so.1.22.0 /usr/local/lib/libonnxruntime.so.1 && \
    ln -s /usr/local/lib/libonnxruntime.so.1.22.0 /usr/local/lib/libonnxruntime.so && \
    ldconfig && \
    rm -rf onnxruntime-linux-${ONNX_ARCH}-1.22.0.tgz onnxruntime-linux-${ONNX_ARCH}-1.22.0

# Verify the real ONNX model against the SHA-256 from the Git LFS pointer.
RUN wget -q -O /tmp/model.onnx \
    "https://media.githubusercontent.com/media/clems4ever/all-minilm-l6-v2-go/v0.0.9/all_minilm_l6_v2/model.onnx" && \
    echo "${MINILM_MODEL_SHA256}  /tmp/model.onnx" | sha256sum -c - && \
    ls -lh /tmp/model.onnx

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

# The library uses go:embed, so the real model must be in place before go build.
RUN MODEL_DIR=$(go list -m -f '{{.Dir}}' github.com/clems4ever/all-minilm-l6-v2-go) && \
    MODEL_PATH="${MODEL_DIR}/all_minilm_l6_v2/model.onnx" && \
    if [ ! -f "$MODEL_PATH" ]; then echo "ERROR: model.onnx not found at $MODEL_PATH" && exit 1; fi && \
    chmod u+w "$MODEL_PATH" && \
    cp /tmp/model.onnx "$MODEL_PATH" && \
    ls -lh "$MODEL_PATH"

COPY main.go ./
COPY internal ./internal

RUN CGO_ENABLED=1 GOOS=linux \
    CGO_CFLAGS="-I/usr/local/include/onnxruntime" \
    CGO_LDFLAGS="-L/usr/local/lib" \
    go build -trimpath -ldflags="-s -w" -o rag main.go

# Stage 2: Runtime
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Reuse the ONNX Runtime library already downloaded in the builder stage.
COPY --from=builder /usr/local/lib/libonnxruntime.so.1.22.0 /usr/local/lib/
RUN ln -s /usr/local/lib/libonnxruntime.so.1.22.0 /usr/local/lib/libonnxruntime.so.1 && \
    ln -s /usr/local/lib/libonnxruntime.so.1.22.0 /usr/local/lib/libonnxruntime.so && \
    ldconfig

WORKDIR /app

COPY --from=builder /app/rag .

ENV ONNXRUNTIME_LIB_PATH=/usr/local/lib/libonnxruntime.so.1.22.0

ENTRYPOINT ["./rag"]
