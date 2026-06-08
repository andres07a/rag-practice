package chunking

import (
	"context"
	"strings"
	"testing"

	"github.com/cloudwego/eino/schema"
)

func doc(id, content string, meta map[string]any) *schema.Document {
	if meta == nil {
		meta = map[string]any{}
	}
	return &schema.Document{ID: id, Content: content, MetaData: meta}
}

// ── Chunk count and sizing ────────────────────────────────────────────────────

func TestShortTextProducesSingleChunk(t *testing.T) {
	ts, _ := NewTextSplitter(512, 256)
	chunks, err := ts.Transform(context.Background(), []*schema.Document{
		doc("d1", "Short text.", nil),
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 1 {
		t.Errorf("expected 1 chunk, got %d", len(chunks))
	}
}

func TestLongTextProducesMultipleChunks(t *testing.T) {
	ts, _ := NewTextSplitter(100, 20)
	long := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 30)
	chunks, err := ts.Transform(context.Background(), []*schema.Document{
		doc("d1", long, nil),
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) < 2 {
		t.Errorf("expected >1 chunks for long text, got %d", len(chunks))
	}
}

func TestNoneOfTheChunksExceedChunkSize(t *testing.T) {
	chunkSize := 150
	ts, _ := NewTextSplitter(chunkSize, 30)
	long := strings.Repeat("Some sentence ends here. ", 50)
	chunks, err := ts.Transform(context.Background(), []*schema.Document{
		doc("d1", long, nil),
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range chunks {
		// Allow up to chunkSize + overlap as a generous bound
		if len(c.Content) > chunkSize+30 {
			t.Errorf("chunk %d too large: %d chars (limit %d)", i, len(c.Content), chunkSize+30)
		}
	}
}

// ── Metadata ─────────────────────────────────────────────────────────────────

func TestOriginalMetadataIsCopiedToChunks(t *testing.T) {
	ts, _ := NewTextSplitter(100, 20)
	long := strings.Repeat("Some text. ", 20)
	d := doc("d1", long, map[string]any{"source": "test.pdf", "page_num": 3})

	chunks, err := ts.Transform(context.Background(), []*schema.Document{d})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range chunks {
		if c.MetaData["source"] != "test.pdf" {
			t.Errorf("source metadata not preserved: %v", c.MetaData["source"])
		}
		if c.MetaData["page_num"] != 3 {
			t.Errorf("page_num metadata not preserved: %v", c.MetaData["page_num"])
		}
	}
}

func TestChunksHaveChunkIdxMetadata(t *testing.T) {
	ts, _ := NewTextSplitter(100, 20)
	long := strings.Repeat("Some text. ", 20)
	chunks, err := ts.Transform(context.Background(), []*schema.Document{doc("d1", long, nil)})
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range chunks {
		idx, ok := c.MetaData["chunk_idx"].(int)
		if !ok {
			t.Errorf("chunk %d missing chunk_idx metadata", i)
			continue
		}
		if idx != i {
			t.Errorf("chunk %d has wrong chunk_idx: %d", i, idx)
		}
	}
}

func TestChunksHaveParentIDMetadata(t *testing.T) {
	ts, _ := NewTextSplitter(100, 20)
	chunks, err := ts.Transform(context.Background(), []*schema.Document{
		doc("my-doc", strings.Repeat("Text. ", 20), nil),
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range chunks {
		if c.MetaData["parent_id"] != "my-doc" {
			t.Errorf("expected parent_id=my-doc, got %v", c.MetaData["parent_id"])
		}
	}
}

// ── IDs and uniqueness ────────────────────────────────────────────────────────

func TestChunkIDsAreUnique(t *testing.T) {
	ts, _ := NewTextSplitter(100, 20)
	chunks, err := ts.Transform(context.Background(), []*schema.Document{
		doc("d1", strings.Repeat("Sentence here. ", 30), nil),
	})
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, c := range chunks {
		if seen[c.ID] {
			t.Errorf("duplicate chunk ID: %s", c.ID)
		}
		seen[c.ID] = true
	}
}

// ── Error cases ───────────────────────────────────────────────────────────────

func TestEmptyContentReturnsError(t *testing.T) {
	ts, _ := NewTextSplitter(512, 256)
	_, err := ts.Transform(context.Background(), []*schema.Document{doc("d1", "", nil)})
	if err == nil {
		t.Error("expected error for empty content")
	}
}

func TestMultipleDocumentsAllChunked(t *testing.T) {
	ts, _ := NewTextSplitter(512, 100)
	docs := []*schema.Document{
		doc("doc1", "First document content with enough words.", nil),
		doc("doc2", "Second document content with enough words.", nil),
	}
	chunks, err := ts.Transform(context.Background(), docs)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) < 2 {
		t.Errorf("expected chunks from both docs, got %d", len(chunks))
	}
}
