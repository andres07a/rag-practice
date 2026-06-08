package embeddings

import (
	"context"
	"fmt"
	"os"
	"sync"

	"github.com/clems4ever/all-minilm-l6-v2-go/all_minilm_l6_v2"
)

var (
	minilmInstance *all_minilm_l6_v2.Model
	minilmOnce     sync.Once
	minilmInitErr  error
)

// MinilmEmbedder implements the Embedder interface using all-MiniLM-L6-v2 locally via ONNX
type MinilmEmbedder struct {
	model *all_minilm_l6_v2.Model
	mu    sync.Mutex
}

// NewMinilmEmbedder creates (or returns the cached) local minilm embedder.
func NewMinilmEmbedder() (*MinilmEmbedder, error) {
	minilmOnce.Do(func() {
		runtimePath := os.Getenv("ONNXRUNTIME_LIB_PATH")
		if runtimePath == "" {
			runtimePath = "libonnxruntime.so"
		}
		minilmInstance, minilmInitErr = all_minilm_l6_v2.NewModel(
			all_minilm_l6_v2.WithRuntimePath(runtimePath),
		)
	})
	if minilmInitErr != nil {
		return nil, fmt.Errorf("failed to load minilm model (set ONNXRUNTIME_LIB_PATH): %w", minilmInitErr)
	}
	return &MinilmEmbedder{model: minilmInstance}, nil
}

// EmbedStrings generates embeddings for multiple texts in one batch.
func (e *MinilmEmbedder) EmbedStrings(ctx context.Context, texts []string) ([][]float64, error) {
	if len(texts) == 0 {
		return nil, fmt.Errorf("no texts provided")
	}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	default:
	}

	e.mu.Lock()
	raw, err := e.model.ComputeBatch(texts, false)
	e.mu.Unlock()
	if err != nil {
		return nil, fmt.Errorf("minilm ComputeBatch: %w", err)
	}
	if len(raw) != len(texts) {
		return nil, fmt.Errorf("expected %d embeddings, got %d", len(texts), len(raw))
	}

	result := make([][]float64, len(raw))
	for i, v32 := range raw {
		f64 := make([]float64, len(v32))
		for j, v := range v32 {
			f64[j] = float64(v)
		}
		result[i] = f64
	}
	return result, nil
}

// EmbedString generates an embedding for a single text.
func (e *MinilmEmbedder) EmbedString(ctx context.Context, text string) ([]float64, error) {
	vecs, err := e.EmbedStrings(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	return vecs[0], nil
}

// GetDimension returns 384 (all-MiniLM-L6-v2 output size).
func (e *MinilmEmbedder) GetDimension() int { return 384 }

// CloseGlobal releases the ONNX Runtime environment. Call once on app shutdown.
func CloseGlobal() {
	if minilmInstance != nil {
		minilmInstance.Close()
		minilmInstance = nil
	}
}
