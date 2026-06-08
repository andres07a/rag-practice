package config

import (
	"os"
	"testing"
)

func TestLoadConfig_Defaults(t *testing.T) {
	os.Setenv("GEMINI_API_KEY", "test-key")
	defer os.Unsetenv("GEMINI_API_KEY")

	cfg, err := LoadConfig()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if cfg.QdrantHost != "localhost" {
		t.Errorf("expected QdrantHost=localhost, got %s", cfg.QdrantHost)
	}
	if cfg.QdrantPort != 6334 {
		t.Errorf("expected QdrantPort=6334, got %d", cfg.QdrantPort)
	}
	if cfg.VectorDimension != 384 {
		t.Errorf("expected VectorDimension=384, got %d", cfg.VectorDimension)
	}
	if cfg.ChunkSize != 1024 {
		t.Errorf("expected ChunkSize=1024, got %d", cfg.ChunkSize)
	}
	if cfg.ChunkOverlap != 256 {
		t.Errorf("expected ChunkOverlap=256, got %d", cfg.ChunkOverlap)
	}
	if cfg.TopK != 5 {
		t.Errorf("expected TopK=5, got %d", cfg.TopK)
	}
	if cfg.ScoreThreshold != 0.7 {
		t.Errorf("expected ScoreThreshold=0.7, got %f", cfg.ScoreThreshold)
	}
}

func TestLoadConfig_MissingGeminiKey(t *testing.T) {
	os.Unsetenv("GEMINI_API_KEY")

	_, err := LoadConfig()
	if err == nil {
		t.Error("expected error when GEMINI_API_KEY is missing")
	}
}

func TestLoadConfig_EnvOverrides(t *testing.T) {
	os.Setenv("GEMINI_API_KEY", "my-key")
	os.Setenv("QDRANT_HOST", "qdrant-server")
	os.Setenv("QDRANT_PORT", "6335")
	os.Setenv("TOP_K", "10")
	os.Setenv("CHUNK_SIZE", "256")
	defer func() {
		os.Unsetenv("GEMINI_API_KEY")
		os.Unsetenv("QDRANT_HOST")
		os.Unsetenv("QDRANT_PORT")
		os.Unsetenv("TOP_K")
		os.Unsetenv("CHUNK_SIZE")
	}()

	cfg, err := LoadConfig()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if cfg.QdrantHost != "qdrant-server" {
		t.Errorf("expected qdrant-server, got %s", cfg.QdrantHost)
	}
	if cfg.QdrantPort != 6335 {
		t.Errorf("expected 6335, got %d", cfg.QdrantPort)
	}
	if cfg.TopK != 10 {
		t.Errorf("expected 10, got %d", cfg.TopK)
	}
	if cfg.ChunkSize != 256 {
		t.Errorf("expected 256, got %d", cfg.ChunkSize)
	}
}
