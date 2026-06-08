package llm

import (
	"context"
	"fmt"

	"github.com/cloudwego/eino/schema"
	"github.com/google/generative-ai-go/genai"
	"google.golang.org/api/option"
)

// GeminiClient wraps the Gemini API for RAG applications
type GeminiClient struct {
	client *genai.Client
	model  *genai.GenerativeModel
}

// Config holds configuration for Gemini client
type Config struct {
	APIKey      string
	Model       string
	Temperature float32
}

// NewGeminiClient creates a new Gemini LLM client
func NewGeminiClient(ctx context.Context, cfg *Config) (*GeminiClient, error) {
	fmt.Printf("[Gemini] Initializing client with model: %s\n", cfg.Model)
	client, err := genai.NewClient(ctx, option.WithAPIKey(cfg.APIKey))
	if err != nil {
		return nil, fmt.Errorf("failed to create Gemini client: %w", err)
	}

	model := client.GenerativeModel(cfg.Model)
	fmt.Println("[Gemini] Client initialized successfully")

	// Set default configuration
	if cfg.Temperature > 0 {
		model.SetTemperature(cfg.Temperature)
	} else {
		model.SetTemperature(0.7)
	}

	model.SetTopP(0.9)
	model.SetTopK(20)
	model.SetMaxOutputTokens(2048)

	return &GeminiClient{
		client: client,
		model:  model,
	}, nil
}

// Generate generates a response from the model given messages
func (gc *GeminiClient) Generate(ctx context.Context, messages []*schema.Message) (*schema.Message, error) {
	if len(messages) == 0 {
		return nil, fmt.Errorf("no messages provided")
	}

	// Convert Eino messages to Gemini format
	var parts []genai.Part
	var history []*genai.Content

	for i, msg := range messages {
		role := "user"
		if msg.Role == schema.Assistant {
			role = "model"
		} else if msg.Role == schema.System {
			// System messages become part of the first user message or system instruction
			if i == 0 {
				gc.model.SystemInstruction = &genai.Content{
					Parts: []genai.Part{genai.Text(msg.Content)},
				}
				continue
			}
		}

		content := &genai.Content{
			Parts: []genai.Part{genai.Text(msg.Content)},
			Role:  role,
		}

		// Last message becomes the prompt, others become history
		if i < len(messages)-1 {
			history = append(history, content)
		} else {
			parts = append(parts, genai.Text(msg.Content))
		}
	}

	// Start chat session with history
	cs := gc.model.StartChat()
	cs.History = history

	// Generate response
	fmt.Println("[Gemini] Sending message to API...")
	resp, err := cs.SendMessage(ctx, parts...)
	if err != nil {
		fmt.Printf("[Gemini] ERROR: %v\n", err)
		return nil, fmt.Errorf("failed to generate response: %w", err)
	}
	fmt.Println("[Gemini] Response received successfully")

	// Extract text from response
	var responseText string
	for _, cand := range resp.Candidates {
		if cand.Content != nil {
			for _, part := range cand.Content.Parts {
				responseText += fmt.Sprintf("%v", part)
			}
		}
	}

	return &schema.Message{
		Role:    schema.Assistant,
		Content: responseText,
	}, nil
}

// GenerateWithContext generates a response with RAG context
func (gc *GeminiClient) GenerateWithContext(ctx context.Context, query string, context string, history []*schema.Message) (string, error) {
	fmt.Println("[Gemini] Building prompt with context...")
	// Build prompt with context
	systemPrompt := `You are a helpful AI assistant that answers questions based on the provided context. 
Use the context below to answer the user's question accurately. If the answer cannot be found in the context, say so clearly.

Context:
` + context

	// Build message list
	messages := []*schema.Message{
		{
			Role:    schema.System,
			Content: systemPrompt,
		},
	}

	// Add conversation history
	messages = append(messages, history...)

	// Add current query
	messages = append(messages, &schema.Message{
		Role:    schema.User,
		Content: query,
	})

	// Generate response
	response, err := gc.Generate(ctx, messages)
	if err != nil {
		return "", err
	}

	return response.Content, nil
}

// Close closes the Gemini client
func (gc *GeminiClient) Close() error {
	if gc.client != nil {
		return gc.client.Close()
	}
	return nil
}
