package main

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"example.com/eino/internal/config"
	"example.com/eino/internal/embeddings"
	"example.com/eino/internal/rag"
	"github.com/google/uuid"
)

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}

	command := os.Args[1]

	// Load configuration
	cfg, err := config.LoadConfig()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error loading configuration: %v\n", err)
		os.Exit(1)
	}

	// Create context with cancellation
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Handle interrupt signal
	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-sigChan
		fmt.Println("\n\nShutting down gracefully...")
		cancel()
	}()

	// Initialize RAG service
	service, err := rag.NewService(ctx, cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error initializing RAG service: %v\n", err)
		os.Exit(1)
	}
	defer service.Close()

	// Cleanup embeddings resources on shutdown
	defer embeddings.CloseGlobal()

	switch command {
	case "index":
		if len(os.Args) < 3 {
			fmt.Fprintf(os.Stderr, "Usage: %s index <pdf-file> [<pdf-file>...]\n", os.Args[0])
			os.Exit(1)
		}
		handleIndex(ctx, service, os.Args[2:])

	case "chat":
		sessionID := extractSessionID(os.Args[2:])
		handleChat(ctx, service, sessionID)

	default:
		fmt.Fprintf(os.Stderr, "Unknown command: %s\n", command)
		printUsage()
		os.Exit(1)
	}
}

func handleIndex(ctx context.Context, service *rag.Service, filePaths []string) {
	fmt.Printf("Indexing %d document(s)...\n\n", len(filePaths))

	for i, filePath := range filePaths {
		fmt.Printf("[%d/%d] Processing: %s\n", i+1, len(filePaths), filePath)

		if err := service.IndexDocument(ctx, filePath); err != nil {
			fmt.Fprintf(os.Stderr, "✗ Error indexing %s: %v\n\n", filePath, err)
			continue
		}

		fmt.Printf("✓ Successfully indexed: %s\n\n", filePath)
	}

	fmt.Println("Indexing complete!")
}

func handleChat(ctx context.Context, service *rag.Service, sessionID string) {
	fmt.Printf("🤖 RAG Assistant (Session: %s)\n", sessionID)
	fmt.Println("Type your questions below. Commands:")
	fmt.Println("  'exit' or 'quit' - Exit the chat")
	fmt.Println("  'new' - Start a new session")
	fmt.Println("  'clear' - Clear conversation history")
	fmt.Println("  'history' - Show conversation history")
	fmt.Println()

	scanner := bufio.NewScanner(os.Stdin)

	for {
		// Check if context was cancelled
		select {
		case <-ctx.Done():
			fmt.Println("Chat terminated.")
			return
		default:
		}

		fmt.Print("You: ")
		if !scanner.Scan() {
			break
		}

		input := strings.TrimSpace(scanner.Text())
		if input == "" {
			continue
		}

		// Handle commands
		switch strings.ToLower(input) {
		case "exit", "quit":
			fmt.Println("Goodbye!")
			return

		case "new":
			sessionID = uuid.New().String()[:8]
			fmt.Printf("Started new session: %s\n\n", sessionID)
			continue

		case "clear":
			service.ClearHistory(sessionID)
			fmt.Print("✓ Conversation history cleared\n\n")
			continue

		case "history":
			history := service.GetHistory(sessionID)
			if len(history) == 0 {
				fmt.Print("No conversation history yet.\n\n")
			} else {
				fmt.Printf("\n--- Conversation History (%d messages) ---\n", len(history))
				for i, msg := range history {
					role := "User"
					if msg.Role == "assistant" {
						role = "Assistant"
					}
					fmt.Printf("[%d] %s: %s\n\n", i+1, role, truncate(msg.Content, 100))
				}
			}
			continue
		}

		// Query the RAG system
		fmt.Print("Assistant: ")
		response, err := service.Query(ctx, sessionID, input)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n\n", err)
			continue
		}

		fmt.Printf("%s\n\n", response)
	}

	if err := scanner.Err(); err != nil {
		fmt.Fprintf(os.Stderr, "Error reading input: %v\n", err)
	}
}

func extractSessionID(args []string) string {
	// Look for --session flag
	for i, arg := range args {
		if arg == "--session" && i+1 < len(args) {
			return args[i+1]
		}
	}
	// Generate new session ID
	return uuid.New().String()[:8]
}

func truncate(s string, maxLen int) string {
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen] + "..."
}

func printUsage() {
	fmt.Println("RAG Pipeline - A Go-based Retrieval-Augmented Generation system")
	fmt.Println()
	fmt.Println("Usage:")
	fmt.Printf("  %s index <pdf-file> [<pdf-file>...]     Index PDF document(s)\n", os.Args[0])
	fmt.Printf("  %s chat [--session <id>]                Start interactive chat\n", os.Args[0])
	fmt.Println()
	fmt.Println("Examples:")
	fmt.Printf("  %s index document.pdf\n", os.Args[0])
	fmt.Printf("  %s index doc1.pdf doc2.pdf doc3.pdf\n", os.Args[0])
	fmt.Printf("  %s chat\n", os.Args[0])
	fmt.Printf("  %s chat --session my-session\n", os.Args[0])
	fmt.Println()
	fmt.Println("Environment Variables:")
	fmt.Println("  GEMINI_API_KEY          - Required: Your Google Gemini API key")
	fmt.Println("  ONNXRUNTIME_LIB_PATH    - Optional: ONNX Runtime library path (default: libonnxruntime.so)")
	fmt.Println("  QDRANT_HOST             - Optional: Qdrant host (default: localhost)")
	fmt.Println("  QDRANT_PORT             - Optional: Qdrant port (default: 6334)")
	fmt.Println("  QDRANT_COLLECTION       - Optional: Collection name (default: documents)")
}
