package config

import (
	"fmt"
	"os"
	"strconv"
)

// Config holds the configuration for the RAG pipeline
type Config struct {
	// Qdrant configuration
	QdrantHost       string
	QdrantPort       int
	QdrantAPIKey     string
	QdrantCollection string
	VectorDimension  int

	// Gemini configuration
	GeminiAPIKey string
	GeminiModel  string

	// Chunking configuration
	ChunkSize    int
	ChunkOverlap int

	// Retrieval configuration
	TopK           int
	ScoreThreshold float64
}

// LoadConfig loads configuration from environment variables with sensible defaults
func LoadConfig() (*Config, error) {
	config := &Config{
		// Qdrant defaults
		QdrantHost:       getEnv("QDRANT_HOST", "localhost"),
		QdrantPort:       getEnvAsInt("QDRANT_PORT", 6334),
		QdrantAPIKey:     getEnv("QDRANT_API_KEY", ""),
		QdrantCollection: getEnv("QDRANT_COLLECTION", "documents"),
		VectorDimension:  getEnvAsInt("VECTOR_DIMENSION", 384), // all-MiniLM-L6-v2 outputs 384 dims

		// Gemini defaults
		GeminiAPIKey: getEnv("GEMINI_API_KEY", ""),
		GeminiModel:  getEnv("GEMINI_MODEL", "gemini-3-flash-preview"),

		// Chunking defaults
		ChunkSize:    getEnvAsInt("CHUNK_SIZE", 1024),
		ChunkOverlap: getEnvAsInt("CHUNK_OVERLAP", 256),

		// Retrieval defaults
		TopK:           getEnvAsInt("TOP_K", 5),
		ScoreThreshold: getEnvAsFloat("SCORE_THRESHOLD", 0.7),
	}

	// Validate required fields
	if config.GeminiAPIKey == "" {
		return nil, fmt.Errorf("GEMINI_API_KEY environment variable is required")
	}

	return config, nil
}

// getEnv gets an environment variable or returns a default value
func getEnv(key, defaultValue string) string {
	value := os.Getenv(key)
	if value == "" {
		return defaultValue
	}
	return value
}

// getEnvAsInt gets an environment variable as an integer or returns a default value
func getEnvAsInt(key string, defaultValue int) int {
	valueStr := os.Getenv(key)
	if valueStr == "" {
		return defaultValue
	}
	value, err := strconv.Atoi(valueStr)
	if err != nil {
		return defaultValue
	}
	return value
}

// getEnvAsFloat gets an environment variable as a float64 or returns a default value
func getEnvAsFloat(key string, defaultValue float64) float64 {
	valueStr := os.Getenv(key)
	if valueStr == "" {
		return defaultValue
	}
	value, err := strconv.ParseFloat(valueStr, 64)
	if err != nil {
		return defaultValue
	}
	return value
}
