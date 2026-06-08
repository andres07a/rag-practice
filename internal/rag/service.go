package rag

import (
	"context"
	"fmt"
	"strings"

	"example.com/eino/internal/chunking"
	"example.com/eino/internal/config"
	"example.com/eino/internal/embeddings"
	"example.com/eino/internal/llm"
	"example.com/eino/internal/pdf"
	"example.com/eino/internal/vectorstore"
	"github.com/cloudwego/eino/schema"
)

// Service orchestrates the RAG pipeline
type Service struct {
	config       *config.Config
	pdfLoader    *pdf.Loader
	textSplitter *chunking.TextSplitter
	embedder     *embeddings.MinilmEmbedder
	vectorStore  *vectorstore.QdrantStore
	llmClient    *llm.GeminiClient
	sessions     map[string][]*schema.Message // session ID -> conversation history
}

// NewService creates a new RAG service
func NewService(ctx context.Context, cfg *config.Config) (*Service, error) {
	fmt.Println("[RAG] Initializing RAG service...")
	fmt.Printf("[RAG] Embedding: all-MiniLM-L6-v2 (local, ONNX Runtime)\n")
	fmt.Printf("[RAG] Gemini Model: %s\n", cfg.GeminiModel)
	fmt.Printf("[RAG] Qdrant: %s:%d (collection: %s)\n", cfg.QdrantHost, cfg.QdrantPort, cfg.QdrantCollection)

	// Initialize components
	pdfLoader := pdf.NewLoader()
	textSplitter, err := chunking.NewTextSplitter(cfg.ChunkSize, cfg.ChunkOverlap)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize text splitter: %w", err)
	}

	// Initialize minilm embedder (local, no external service)
	embedder, err := embeddings.NewMinilmEmbedder()
	if err != nil {
		return nil, fmt.Errorf("failed to initialize minilm embedder: %w", err)
	}

	// Initialize vector store
	vectorStore, err := vectorstore.NewQdrantStore(ctx, &vectorstore.Config{
		Host:           cfg.QdrantHost,
		Port:           cfg.QdrantPort,
		APIKey:         cfg.QdrantAPIKey,
		UseTLS:         false,
		CollectionName: cfg.QdrantCollection,
		Dimension:      cfg.VectorDimension,
		Embedder:       embedder,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to initialize vector store: %w", err)
	}

	// Initialize LLM client
	llmClient, err := llm.NewGeminiClient(ctx, &llm.Config{
		APIKey:      cfg.GeminiAPIKey,
		Model:       cfg.GeminiModel,
		Temperature: 0.7,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to initialize LLM client: %w", err)
	}

	return &Service{
		config:       cfg,
		pdfLoader:    pdfLoader,
		textSplitter: textSplitter,
		embedder:     embedder,
		vectorStore:  vectorStore,
		llmClient:    llmClient,
		sessions:     make(map[string][]*schema.Message),
	}, nil
}

// IndexDocument processes and indexes a PDF document (Write Path)
func (s *Service) IndexDocument(ctx context.Context, filePath string) error {
	fmt.Printf("Loading PDF: %s\n", filePath)

	// Step 1: Load PDF and extract text
	docs, err := s.pdfLoader.Load(ctx, filePath)
	if err != nil {
		return fmt.Errorf("failed to load PDF: %w", err)
	}
	fmt.Printf("✓ Extracted %d pages\n", len(docs))

	// Step 2: Chunk documents
	chunks, err := s.textSplitter.Transform(ctx, docs)
	if err != nil {
		return fmt.Errorf("failed to chunk documents: %w", err)
	}
	fmt.Printf("✓ Created %d chunks\n", len(chunks))

	// Step 3: Generate embeddings and store in vector database
	fmt.Println("Generating embeddings and storing in Qdrant...")
	ids, err := s.vectorStore.Store(ctx, chunks)
	if err != nil {
		return fmt.Errorf("failed to store documents: %w", err)
	}
	fmt.Printf("✓ Stored %d vectors\n", len(ids))

	return nil
}

// Query performs a RAG query (Read Path)
func (s *Service) Query(ctx context.Context, sessionID, query string) (string, error) {
	fmt.Printf("\n[RAG] Processing query: %s\n", query)
	fmt.Printf("[RAG] Session: %s, TopK: %d, Threshold: %.2f\n", sessionID, s.config.TopK, s.config.ScoreThreshold)

	// Step 1: Retrieve relevant documents
	fmt.Println("[RAG] Retrieving relevant documents...")
	docs, err := s.vectorStore.Retrieve(ctx, query, s.config.TopK, s.config.ScoreThreshold)
	if err != nil {
		return "", fmt.Errorf("failed to retrieve documents: %w", err)
	}
	fmt.Printf("[RAG] Retrieved %d documents\n", len(docs))

	if len(docs) == 0 {
		fmt.Println("[RAG] No relevant documents found")
		return "I couldn't find any relevant information in the indexed documents to answer your question.", nil
	}

	// Step 2: Format context from retrieved documents
	fmt.Println("[RAG] Formatting context from retrieved documents...")
	context := s.formatContext(docs)

	// Step 3: Get conversation history for this session
	history := s.sessions[sessionID]
	fmt.Printf("[RAG] Conversation history: %d messages\n", len(history))

	// Step 4: Generate response using LLM with context and history
	fmt.Printf("[RAG] Generating response with model: %s\n", s.config.GeminiModel)
	response, err := s.llmClient.GenerateWithContext(ctx, query, context, history)
	if err != nil {
		return "", fmt.Errorf("failed to generate response: %w", err)
	}

	// Step 5: Update conversation history
	s.sessions[sessionID] = append(history,
		&schema.Message{Role: schema.User, Content: query},
		&schema.Message{Role: schema.Assistant, Content: response},
	)

	return response, nil
}

// formatContext formats retrieved documents into a context string
func (s *Service) formatContext(docs []*schema.Document) string {
	var builder strings.Builder

	for i, doc := range docs {
		builder.WriteString(fmt.Sprintf("\n--- Document %d ---\n", i+1))

		// Add metadata
		if source, ok := doc.MetaData["source"].(string); ok {
			builder.WriteString(fmt.Sprintf("Source: %s\n", source))
		}
		if pageNum, ok := doc.MetaData["page_num"].(int); ok {
			builder.WriteString(fmt.Sprintf("Page: %d\n", pageNum))
		}
		if score, ok := doc.MetaData["score"].(float64); ok {
			builder.WriteString(fmt.Sprintf("Relevance: %.2f\n", score))
		}

		builder.WriteString("\nContent:\n")
		builder.WriteString(doc.Content)
		builder.WriteString("\n")
	}

	return builder.String()
}

// ClearHistory clears conversation history for a session
func (s *Service) ClearHistory(sessionID string) {
	delete(s.sessions, sessionID)
}

// GetHistory returns conversation history for a session
func (s *Service) GetHistory(sessionID string) []*schema.Message {
	return s.sessions[sessionID]
}

// Close closes all resources
func (s *Service) Close() error {
	var errors []error

	if err := s.vectorStore.Close(); err != nil {
		errors = append(errors, fmt.Errorf("vector store close error: %w", err))
	}

	if err := s.llmClient.Close(); err != nil {
		errors = append(errors, fmt.Errorf("LLM client close error: %w", err))
	}

	if len(errors) > 0 {
		return fmt.Errorf("errors closing service: %v", errors)
	}

	return nil
}
