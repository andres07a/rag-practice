package embeddings

import (
	"context"
	"math"
	"os"
	"sync"
	"testing"
)

// skipIfNoONNX skips the test when ONNX Runtime is not available.
// Set ONNXRUNTIME_LIB_PATH before running to exercise these tests.
func skipIfNoONNX(t *testing.T) *MinilmEmbedder {
	t.Helper()
	e, err := NewMinilmEmbedder()
	if err != nil {
		t.Skipf("ONNX Runtime not available (%v) — set ONNXRUNTIME_LIB_PATH to run embedding tests", err)
	}
	return e
}

// ── Dimensions ───────────────────────────────────────────────────────────────

func TestGetDimensionIs384(t *testing.T) {
	e := skipIfNoONNX(t)
	if e.GetDimension() != 384 {
		t.Errorf("expected 384, got %d", e.GetDimension())
	}
}

func TestEmbedStringOutputIs384Dims(t *testing.T) {
	e := skipIfNoONNX(t)
	vec, err := e.EmbedString(context.Background(), "hello world")
	if err != nil {
		t.Fatal(err)
	}
	if len(vec) != 384 {
		t.Errorf("expected 384-dim vector, got %d", len(vec))
	}
}

func TestEmbedStringsOutputDimsMatchInput(t *testing.T) {
	e := skipIfNoONNX(t)
	texts := []string{"first sentence", "second sentence", "third sentence"}
	vecs, err := e.EmbedStrings(context.Background(), texts)
	if err != nil {
		t.Fatal(err)
	}
	if len(vecs) != len(texts) {
		t.Fatalf("expected %d embeddings, got %d", len(texts), len(vecs))
	}
	for i, v := range vecs {
		if len(v) != 384 {
			t.Errorf("embedding[%d]: expected 384 dims, got %d", i, len(v))
		}
	}
}

// ── Determinism ───────────────────────────────────────────────────────────────

func TestSameTextProducesSameEmbedding(t *testing.T) {
	e := skipIfNoONNX(t)
	text := "The quick brown fox jumps over the lazy dog"
	v1, err := e.EmbedString(context.Background(), text)
	if err != nil {
		t.Fatal(err)
	}
	v2, err := e.EmbedString(context.Background(), text)
	if err != nil {
		t.Fatal(err)
	}
	for i := range v1 {
		if v1[i] != v2[i] {
			t.Errorf("embedding is non-deterministic at index %d: %f != %f", i, v1[i], v2[i])
		}
	}
}

// ── Semantic sanity ───────────────────────────────────────────────────────────

func TestSimilarTextsAreCloserThanDissimilar(t *testing.T) {
	e := skipIfNoONNX(t)
	ctx := context.Background()

	vecs, err := e.EmbedStrings(ctx, []string{
		"The dog is running in the park",
		"A dog runs through the park",    // semantically close
		"I love eating pizza for dinner", // semantically different
	})
	if err != nil {
		t.Fatal(err)
	}

	simClose := cosineSimilarity(vecs[0], vecs[1])
	simFar := cosineSimilarity(vecs[0], vecs[2])

	if simClose <= simFar {
		t.Errorf("expected similar texts (%.4f) to be closer than dissimilar (%.4f)", simClose, simFar)
	}
}

// ── Batch vs single consistency ───────────────────────────────────────────────

func TestBatchAndSingleEmbeddingsMatch(t *testing.T) {
	e := skipIfNoONNX(t)
	ctx := context.Background()
	texts := []string{"hello world", "foo bar baz"}

	batch, err := e.EmbedStrings(ctx, texts)
	if err != nil {
		t.Fatal(err)
	}
	for i, text := range texts {
		single, err := e.EmbedString(ctx, text)
		if err != nil {
			t.Fatal(err)
		}
		for j := range single {
			if math.Abs(single[j]-batch[i][j]) > 1e-6 {
				t.Errorf("batch/single mismatch at text %d dim %d: %f vs %f", i, j, single[j], batch[i][j])
			}
		}
	}
}

// ── Error cases ───────────────────────────────────────────────────────────────

func TestEmbedStringsEmptyInputReturnsError(t *testing.T) {
	e := skipIfNoONNX(t)
	_, err := e.EmbedStrings(context.Background(), []string{})
	if err == nil {
		t.Error("expected error for empty input")
	}
}

func TestEmbedStringsCancelledContextReturnsError(t *testing.T) {
	e := skipIfNoONNX(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // cancel immediately
	_, err := e.EmbedStrings(ctx, []string{"hello"})
	if err == nil {
		t.Error("expected error for cancelled context")
	}
}

// ── ONNX path not set ─────────────────────────────────────────────────────────

func TestNewMinilmEmbedderFailsWithoutONNX(t *testing.T) {
	// Only run this test when the runtime is NOT configured
	if os.Getenv("ONNXRUNTIME_LIB_PATH") != "" {
		t.Skip("ONNXRUNTIME_LIB_PATH is set — skipping failure test")
	}
	// Reset the singleton so the test is not affected by previous calls
	minilmOnce = *new(sync.Once) // re-initialise sync.Once
	minilmInstance = nil
	minilmInitErr = nil

	_, err := NewMinilmEmbedder()
	if err == nil {
		t.Error("expected error when ONNX Runtime library is missing")
	}
}

// ── helpers ───────────────────────────────────────────────────────────────────

func cosineSimilarity(a, b []float64) float64 {
	var dot, normA, normB float64
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}
