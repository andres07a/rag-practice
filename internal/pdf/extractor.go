package pdf

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/cloudwego/eino/schema"
	"github.com/google/uuid"
	pdflib "github.com/ledongthuc/pdf"
)

// Loader implements the Eino Loader interface for PDF documents
type Loader struct{}

// NewLoader creates a new PDF loader
func NewLoader() *Loader {
	return &Loader{}
}

// Load extracts text from PDF files and returns Eino documents
func (l *Loader) Load(ctx context.Context, filePath string) ([]*schema.Document, error) {
	// Open PDF file
	f, r, err := pdflib.Open(filePath)
	if err != nil {
		return nil, fmt.Errorf("failed to open PDF: %w", err)
	}
	defer f.Close()

	totalPages := r.NumPage()
	if totalPages == 0 {
		return nil, fmt.Errorf("PDF has no pages")
	}

	// Generate document ID
	docID := uuid.New().String()
	fileName := filepath.Base(filePath)

	// Extract text from each page
	var documents []*schema.Document

	for pageIdx := 1; pageIdx <= totalPages; pageIdx++ {
		page := r.Page(pageIdx)
		if page.V.IsNull() {
			continue
		}

		// Extract plain text from the page
		text, err := page.GetPlainText(nil)
		if err != nil {
			// Skip pages with extraction errors but continue processing
			continue
		}

		// Clean up text
		text = strings.TrimSpace(text)
		if text == "" {
			continue
		}

		// Create document for this page
		doc := &schema.Document{
			ID:      fmt.Sprintf("%s_page_%d", docID, pageIdx),
			Content: text,
			MetaData: map[string]any{
				"source":      filePath,
				"filename":    fileName,
				"doc_id":      docID,
				"page_num":    pageIdx,
				"total_pages": totalPages,
			},
		}

		documents = append(documents, doc)
	}

	if len(documents) == 0 {
		return nil, fmt.Errorf("no text extracted from PDF")
	}

	return documents, nil
}

// LoadMultiple loads multiple PDF files
func (l *Loader) LoadMultiple(ctx context.Context, filePaths []string) ([]*schema.Document, error) {
	var allDocs []*schema.Document

	for _, filePath := range filePaths {
		docs, err := l.Load(ctx, filePath)
		if err != nil {
			return nil, fmt.Errorf("failed to load %s: %w", filePath, err)
		}
		allDocs = append(allDocs, docs...)
	}

	return allDocs, nil
}
