package chunking

import (
	"context"
	"fmt"
	"strings"

	"github.com/cloudwego/eino/schema"
)

// TextSplitter implements a recursive character text splitter similar to LangChain
type TextSplitter struct {
	chunkSize    int
	chunkOverlap int
	separators   []string
}

// NewTextSplitter creates a new hierarchical text splitter
func NewTextSplitter(chunkSize, chunkOverlap int) (*TextSplitter, error) {
	return &TextSplitter{
		chunkSize:    chunkSize,
		chunkOverlap: chunkOverlap,
		// Hierarchical separators: try paragraphs → lines → sentences → words → chars
		separators: []string{"\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""},
	}, nil
}

// Transform splits documents into smaller chunks with hierarchical splitting
func (ts *TextSplitter) Transform(ctx context.Context, docs []*schema.Document) ([]*schema.Document, error) {
	var result []*schema.Document

	for _, doc := range docs {
		chunks, err := ts.splitDocument(doc)
		if err != nil {
			return nil, fmt.Errorf("failed to split document %s: %w", doc.ID, err)
		}
		result = append(result, chunks...)
	}

	return result, nil
}

// splitDocument splits a single document using recursive character splitting
func (ts *TextSplitter) splitDocument(doc *schema.Document) ([]*schema.Document, error) {
	text := doc.Content
	if text == "" {
		return nil, fmt.Errorf("empty document content")
	}

	// Split text recursively
	splits := ts.splitTextRecursive(text, ts.separators)

	// Merge splits into chunks with overlap
	chunks := ts.mergeIntoChunks(splits)

	// Convert to documents with metadata
	var documents []*schema.Document
	for i, chunk := range chunks {
		chunkDoc := &schema.Document{
			ID:      fmt.Sprintf("%s_chunk_%d", doc.ID, i),
			Content: chunk,
			MetaData: map[string]any{
				"chunk_idx":         i,
				"chunk_text_length": len(chunk),
				"parent_id":         doc.ID,
			},
		}

		// Copy original metadata
		for k, v := range doc.MetaData {
			chunkDoc.MetaData[k] = v
		}

		documents = append(documents, chunkDoc)
	}

	return documents, nil
}

// splitTextRecursive recursively splits text using hierarchical separators
func (ts *TextSplitter) splitTextRecursive(text string, separators []string) []string {
	if len(separators) == 0 {
		// Base case: no more separators, return text as-is
		return []string{text}
	}

	separator := separators[0]
	remainingSeps := separators[1:]

	// Split by current separator
	var splits []string
	if separator == "" {
		// Character-level split
		for _, char := range text {
			splits = append(splits, string(char))
		}
	} else {
		splits = strings.Split(text, separator)
		// Add separator back to maintain context
		for i := 0; i < len(splits)-1; i++ {
			splits[i] += separator
		}
	}

	// Check if splits are small enough
	var finalSplits []string
	for _, split := range splits {
		split = strings.TrimSpace(split)
		if split == "" {
			continue
		}

		if len(split) <= ts.chunkSize {
			finalSplits = append(finalSplits, split)
		} else {
			// Still too large, recurse with next separator
			subSplits := ts.splitTextRecursive(split, remainingSeps)
			finalSplits = append(finalSplits, subSplits...)
		}
	}

	return finalSplits
}

// mergeIntoChunks merges small splits into chunks with overlap
func (ts *TextSplitter) mergeIntoChunks(splits []string) []string {
	var chunks []string
	var currentChunk strings.Builder
	var currentLength int

	for i, split := range splits {
		splitLen := len(split)

		// If adding this split would exceed chunk size, save current chunk
		if currentLength+splitLen > ts.chunkSize && currentLength > 0 {
			chunks = append(chunks, strings.TrimSpace(currentChunk.String()))

			// Start new chunk with overlap
			currentChunk.Reset()
			currentLength = 0

			// Add overlap from previous chunk
			if ts.chunkOverlap > 0 && len(chunks) > 0 {
				prevChunk := chunks[len(chunks)-1]
				if len(prevChunk) > ts.chunkOverlap {
					overlap := prevChunk[len(prevChunk)-ts.chunkOverlap:]
					currentChunk.WriteString(overlap)
					currentLength = len(overlap)
					if currentLength > 0 && !strings.HasSuffix(overlap, " ") {
						currentChunk.WriteString(" ")
						currentLength++
					}
				} else {
					currentChunk.WriteString(prevChunk)
					currentLength = len(prevChunk)
					if currentLength > 0 {
						currentChunk.WriteString(" ")
						currentLength++
					}
				}
			}
		}

		// Add current split
		if currentLength > 0 && !strings.HasSuffix(currentChunk.String(), " ") && split != "" {
			currentChunk.WriteString(" ")
			currentLength++
		}
		currentChunk.WriteString(split)
		currentLength += splitLen

		// If this is the last split, save the chunk
		if i == len(splits)-1 && currentChunk.Len() > 0 {
			chunks = append(chunks, strings.TrimSpace(currentChunk.String()))
		}
	}

	return chunks
}
