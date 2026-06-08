package vectorstore

import (
	"context"
	"fmt"

	"github.com/cloudwego/eino/schema"
	"github.com/google/uuid"
	"github.com/qdrant/go-client/qdrant"
)

// QdrantStore implements both Indexer and Retriever interfaces
type QdrantStore struct {
	client         *qdrant.Client
	collectionName string
	dimension      int
	embedder       Embedder
}

// Embedder interface for generating embeddings
type Embedder interface {
	EmbedStrings(ctx context.Context, texts []string) ([][]float64, error)
	EmbedString(ctx context.Context, text string) ([]float64, error)
}

// Config holds configuration for QdrantStore
type Config struct {
	Host           string
	Port           int
	APIKey         string
	UseTLS         bool
	CollectionName string
	Dimension      int
	Embedder       Embedder
}

// NewQdrantStore creates a new Qdrant vector store
func NewQdrantStore(ctx context.Context, cfg *Config) (*QdrantStore, error) {
	// Create Qdrant client
	client, err := qdrant.NewClient(&qdrant.Config{
		Host:   cfg.Host,
		Port:   cfg.Port,
		APIKey: cfg.APIKey,
		UseTLS: cfg.UseTLS,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create Qdrant client: %w", err)
	}

	store := &QdrantStore{
		client:         client,
		collectionName: cfg.CollectionName,
		dimension:      cfg.Dimension,
		embedder:       cfg.Embedder,
	}

	// Ensure collection exists
	if err := store.ensureCollection(ctx); err != nil {
		return nil, fmt.Errorf("failed to ensure collection: %w", err)
	}

	return store, nil
}

// ensureCollection creates the collection if it doesn't exist
func (qs *QdrantStore) ensureCollection(ctx context.Context) error {
	// Check if collection exists
	exists, err := qs.client.CollectionExists(ctx, qs.collectionName)
	if err != nil {
		return fmt.Errorf("failed to check collection existence: %w", err)
	}

	if exists {
		return nil
	}

	// Create collection
	err = qs.client.CreateCollection(ctx, &qdrant.CreateCollection{
		CollectionName: qs.collectionName,
		VectorsConfig: qdrant.NewVectorsConfig(&qdrant.VectorParams{
			Size:     uint64(qs.dimension),
			Distance: qdrant.Distance_Cosine,
		}),
	})
	if err != nil {
		return fmt.Errorf("failed to create collection: %w", err)
	}

	// Create field indexes for metadata filtering
	fieldIndexes := []string{"doc_id", "page_num", "chunk_idx", "source"}
	for _, field := range fieldIndexes {
		_, err := qs.client.CreateFieldIndex(ctx, &qdrant.CreateFieldIndexCollection{
			CollectionName: qs.collectionName,
			FieldName:      field,
		})
		if err != nil {
			// Field index creation can fail if it already exists, continue
			continue
		}
	}

	return nil
}

// Store indexes documents in Qdrant (implements Indexer interface)
func (qs *QdrantStore) Store(ctx context.Context, docs []*schema.Document) ([]string, error) {
	if len(docs) == 0 {
		return nil, nil
	}

	// Extract texts for embedding
	texts := make([]string, len(docs))
	for i, doc := range docs {
		texts[i] = doc.Content
	}

	// Generate embeddings
	embeddings, err := qs.embedder.EmbedStrings(ctx, texts)
	if err != nil {
		return nil, fmt.Errorf("failed to generate embeddings: %w", err)
	}

	// Prepare points for upsert
	points := make([]*qdrant.PointStruct, len(docs))
	ids := make([]string, len(docs))

	for i, doc := range docs {
		pointID := uuid.New().String()
		ids[i] = pointID

		// Convert float64 to float32 for Qdrant
		vector := make([]float32, len(embeddings[i]))
		for j, v := range embeddings[i] {
			vector[j] = float32(v)
		}

		// Prepare payload
		payload := make(map[string]any)
		payload["text"] = doc.Content
		payload["doc_id"] = doc.MetaData["doc_id"]

		// Add all metadata
		for k, v := range doc.MetaData {
			payload[k] = v
		}

		points[i] = &qdrant.PointStruct{
			Id:      qdrant.NewID(pointID),
			Vectors: qdrant.NewVectors(vector...),
			Payload: qdrant.NewValueMap(payload),
		}
	}

	// Upsert points
	_, err = qs.client.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: qs.collectionName,
		Points:         points,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to upsert points: %w", err)
	}

	return ids, nil
}

// Retrieve performs semantic search (implements Retriever interface)
func (qs *QdrantStore) Retrieve(ctx context.Context, query string, topK int, scoreThreshold float64) ([]*schema.Document, error) {
	fmt.Printf("[Qdrant] Generating embedding for query: %s\n", query)
	// Generate query embedding
	queryEmbedding, err := qs.embedder.EmbedString(ctx, query)
	if err != nil {
		return nil, fmt.Errorf("failed to generate query embedding: %w", err)
	}
	fmt.Printf("[Qdrant] Embedding generated (%d dimensions)\n", len(queryEmbedding))

	// Convert to float32
	queryVector := make([]float32, len(queryEmbedding))
	for i, v := range queryEmbedding {
		queryVector[i] = float32(v)
	}

	// Perform search
	fmt.Printf("[Qdrant] Searching collection '%s' (topK=%d, threshold=%.2f)\n", qs.collectionName, topK, scoreThreshold)
	searchResult, err := qs.client.Query(ctx, &qdrant.QueryPoints{
		CollectionName: qs.collectionName,
		Query:          qdrant.NewQuery(queryVector...),
		WithPayload:    qdrant.NewWithPayload(true),
		Limit:          qdrant.PtrOf(uint64(topK)),
		ScoreThreshold: qdrant.PtrOf(float32(scoreThreshold)),
	})
	if err != nil {
		return nil, fmt.Errorf("failed to query Qdrant: %w", err)
	}
	fmt.Printf("[Qdrant] Found %d results\n", len(searchResult))

	// Convert results to documents
	var docs []*schema.Document
	for _, point := range searchResult {
		payload := point.GetPayload()

		// Extract text
		text := ""
		if textVal, ok := payload["text"]; ok {
			if textStr, ok := textVal.GetKind().(*qdrant.Value_StringValue); ok {
				text = textStr.StringValue
			}
		}

		// Extract metadata
		metadata := make(map[string]any)
		for key, value := range payload {
			metadata[key] = extractValue(value)
		}

		// Add score to metadata
		metadata["score"] = point.GetScore()

		doc := &schema.Document{
			ID:       fmt.Sprintf("%v", point.GetId()),
			Content:  text,
			MetaData: metadata,
		}
		docs = append(docs, doc)
	}

	return docs, nil
}

// extractValue extracts Go values from Qdrant Value protobuf
func extractValue(v *qdrant.Value) any {
	if v == nil {
		return nil
	}

	switch val := v.GetKind().(type) {
	case *qdrant.Value_StringValue:
		return val.StringValue
	case *qdrant.Value_IntegerValue:
		return val.IntegerValue
	case *qdrant.Value_DoubleValue:
		return val.DoubleValue
	case *qdrant.Value_BoolValue:
		return val.BoolValue
	default:
		return nil
	}
}

// Close closes the Qdrant client connection
func (qs *QdrantStore) Close() error {
	if qs.client != nil {
		return qs.client.Close()
	}
	return nil
}
