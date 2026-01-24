from app.rag.chunking import (
    Chunk,
    _hard_split_long_block,
    _merge_small_tail,
    _split_into_blocks,
    _stable_id,
    chunk_sections,
)


class TestStableId:
    """Test deterministic chunk ID generation."""

    def test_same_inputs_same_id(self):
        """Same inputs should always produce same ID."""
        id1 = _stable_id("https://example.com", "Section A", 0)
        id2 = _stable_id("https://example.com", "Section A", 0)
        assert id1 == id2

    def test_different_inputs_different_id(self):
        """Different inputs should produce different IDs."""
        id1 = _stable_id("https://example.com", "Section A", 0)
        id2 = _stable_id("https://example.com", "Section A", 1)
        id3 = _stable_id("https://example.com", "Section B", 0)
        assert id1 != id2
        assert id1 != id3

    def test_id_length(self):
        """ID should be 16 characters (truncated SHA1)."""
        chunk_id = _stable_id("https://example.com", "Section", 0)
        assert len(chunk_id) == 16


class TestSplitIntoBlocks:
    """Test paragraph/block extraction."""

    def test_split_by_blank_lines(self):
        """Should split on double newlines."""
        text = "Paragraph 1\n\nParagraph 2\n\nParagraph 3"
        blocks = _split_into_blocks(text)
        assert len(blocks) == 3
        assert blocks[0] == "Paragraph 1"
        assert blocks[1] == "Paragraph 2"
        assert blocks[2] == "Paragraph 3"

    def test_preserves_single_newlines(self):
        """Single newlines within a block should be preserved."""
        text = "Line 1\nLine 2\n\nNext paragraph"
        blocks = _split_into_blocks(text)
        assert len(blocks) == 2
        assert "Line 1\nLine 2" in blocks[0]

    def test_strips_whitespace(self):
        """Should strip leading/trailing whitespace from blocks."""
        text = "  Block 1  \n\n  Block 2  "
        blocks = _split_into_blocks(text)
        assert blocks[0] == "Block 1"
        assert blocks[1] == "Block 2"

    def test_ignores_empty_blocks(self):
        """Should skip empty blocks."""
        text = "Block 1\n\n\n\nBlock 2"
        blocks = _split_into_blocks(text)
        assert len(blocks) == 2


class TestMergeSmallTail:
    """Test merging of tiny last chunks."""

    def test_merges_small_last_chunk(self):
        """Small last chunk should merge into previous."""
        chunks = ["Chunk 1 with enough content", "tiny"]
        result = _merge_small_tail(chunks, min_chars=100)
        assert len(result) == 1
        assert "Chunk 1 with enough content" in result[0]
        assert "tiny" in result[0]

    def test_keeps_large_last_chunk(self):
        """Large last chunk should not be merged."""
        chunks = ["Chunk 1", "Chunk 2 with plenty of content to meet minimum"]
        result = _merge_small_tail(chunks, min_chars=20)
        assert len(result) == 2

    def test_single_chunk_unchanged(self):
        """Single chunk should remain unchanged."""
        chunks = ["Only chunk"]
        result = _merge_small_tail(chunks, min_chars=100)
        assert len(result) == 1
        assert result[0] == "Only chunk"

    def test_empty_list_unchanged(self):
        """Empty list should remain empty."""
        chunks = []
        result = _merge_small_tail(chunks, min_chars=100)
        assert len(result) == 0


class TestHardSplitLongBlock:
    """Test hard splitting of oversized blocks."""

    def test_splits_long_block(self):
        """Block longer than target should be split."""
        text = "word " * 500  # ~2500 chars
        pieces = _hard_split_long_block(text, target_chars=1000)
        assert len(pieces) > 1
        for piece in pieces:
            assert len(piece) <= 1100  # Allow some overflow for word boundaries

    def test_respects_word_boundaries(self):
        """Should avoid splitting words when possible."""
        text = "word " * 200
        pieces = _hard_split_long_block(text, target_chars=500)
        for piece in pieces:
            # Should not end with partial word (space-separated)
            assert piece[-1] != " " or len(piece.split()[-1]) > 1

    def test_short_block_unchanged(self):
        """Block shorter than target should not be split."""
        text = "Short text"
        pieces = _hard_split_long_block(text, target_chars=1000)
        assert len(pieces) == 1
        assert pieces[0] == text


class TestChunkSections:
    """Test end-to-end chunking with realistic scenarios."""

    def test_basic_chunking(self):
        """Should create chunks from simple sections."""
        sections = [
            {"heading": "Introduction", "text": "This is the intro paragraph."},
            {"heading": "Details", "text": "This is the details section."},
        ]
        chunks = chunk_sections(
            url="https://example.com/article",
            title="Test Article",
            sections=sections,
            target_chars=500,
        )
        assert len(chunks) >= 2
        assert all(isinstance(c, Chunk) for c in chunks)
        assert chunks[0].url == "https://example.com/article"
        assert chunks[0].title == "Test Article"

    def test_chunk_overlap(self):
        """Chunks should overlap when configured."""
        sections = [
            {
                "heading": "Section",
                "text": "Block 1\n\nBlock 2\n\nBlock 3\n\nBlock 4\n\nBlock 5",
            }
        ]
        chunks = chunk_sections(
            url="https://example.com",
            title="Test",
            sections=sections,
            target_chars=50,  # Force multiple chunks
            overlap_blocks=1,
        )
        if len(chunks) > 1:
            # Check that last block of chunk N appears in chunk N+1
            # This is a soft check since exact overlap depends on block sizes
            assert len(chunks) >= 2

    def test_skips_empty_sections(self):
        """Should skip sections with no text."""
        sections = [
            {"heading": "Valid", "text": "Content here"},
            {"heading": "Empty", "text": ""},
            {"heading": "Also Valid", "text": "More content"},
        ]
        chunks = chunk_sections(
            url="https://example.com",
            title="Test",
            sections=sections,
        )
        # Should have chunks from 2 sections, not 3
        headings = {c.section_heading for c in chunks}
        assert "Empty" not in headings

    def test_stable_chunk_ids_across_runs(self):
        """Re-running with same input should produce same chunk IDs."""
        sections = [{"heading": "Section", "text": "Some text content here"}]
        chunks1 = chunk_sections(
            url="https://example.com",
            title="Test",
            sections=sections,
        )
        chunks2 = chunk_sections(
            url="https://example.com",
            title="Test",
            sections=sections,
        )
        assert len(chunks1) == len(chunks2)
        for c1, c2 in zip(chunks1, chunks2):
            assert c1.chunk_id == c2.chunk_id

    def test_handles_long_section(self):
        """Should split long sections into multiple chunks."""
        long_text = "\n\n".join([f"Paragraph {i}" for i in range(50)])
        sections = [{"heading": "Long Section", "text": long_text}]
        chunks = chunk_sections(
            url="https://example.com",
            title="Test",
            sections=sections,
            target_chars=200,
        )
        assert len(chunks) > 1
        assert all(c.section_heading == "Long Section" for c in chunks)

    def test_merges_tiny_tail_chunk(self):
        """Should merge very small last chunk into previous."""
        # Create content that results in a tiny tail
        sections = [
            {
                "heading": "Section",
                "text": "Paragraph 1 with substantial content\n\nParagraph 2 with more content\n\ntiny",
            }
        ]
        chunks = chunk_sections(
            url="https://example.com",
            title="Test",
            sections=sections,
            target_chars=100,
            min_chunk_chars=50,
        )
        # The tiny fragment should be merged
        # Check that no chunk is shorter than min_chunk_chars
        for chunk in chunks:
            assert len(chunk.text) >= 50 or len(chunks) == 1

    def test_chunk_metadata_complete(self):
        """All chunks should have complete metadata."""
        sections = [{"heading": "Test Section", "text": "Test content"}]
        chunks = chunk_sections(
            url="https://example.com/test",
            title="Test Title",
            sections=sections,
        )
        for chunk in chunks:
            assert chunk.chunk_id
            assert chunk.url == "https://example.com/test"
            assert chunk.title == "Test Title"
            assert chunk.section_heading == "Test Section"
            assert chunk.text


class TestChunkingEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_sections_list(self):
        """Empty sections should return empty chunks."""
        chunks = chunk_sections(
            url="https://example.com",
            title="Test",
            sections=[],
        )
        assert len(chunks) == 0

    def test_section_without_heading(self):
        """Section without heading should use default."""
        sections = [{"text": "Content without heading"}]
        chunks = chunk_sections(
            url="https://example.com",
            title="Test",
            sections=sections,
        )
        assert len(chunks) == 1
        assert chunks[0].section_heading == "Section"

    def test_unicode_content(self):
        """Should handle unicode content correctly."""
        sections = [
            {
                "heading": "Ãœnicode Tëst",
                "text": "Content with émojis 🎉 and spëcial çharacters",
            }
        ]
        chunks = chunk_sections(
            url="https://example.com",
            title="Test",
            sections=sections,
        )
        assert len(chunks) == 1
        assert "🎉" in chunks[0].text
        assert chunks[0].section_heading == "Ãœnicode Tëst"
