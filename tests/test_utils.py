import json

from app.rag.utils import normalize_citations, read_jsonl, write_json, write_jsonl


class TestNormalizeCitations:
    """Test citation format normalization."""

    def test_normalizes_adjacent_citations(self):
        """Should convert [1][2] to [1,2]."""
        text = "This is a fact [1][2] from sources."
        result = normalize_citations(text)
        assert result == "This is a fact [1,2] from sources."

    def test_normalizes_multiple_groups(self):
        """Should handle multiple citation groups."""
        text = "Fact one [1][2] and fact two [3][4][5]."
        result = normalize_citations(text)
        assert result == "Fact one [1,2] and fact two [3,4,5]."

    def test_handles_single_citations(self):
        """Should not modify single citations."""
        text = "Fact [1] and another fact [2]."
        result = normalize_citations(text)
        assert result == "Fact [1] and another fact [2]."

    def test_handles_no_citations(self):
        """Should return text unchanged if no citations."""
        text = "Text with no citations."
        result = normalize_citations(text)
        assert result == text

    def test_handles_whitespace_between_citations(self):
        """Should handle citations with spaces."""
        text = "Fact [1] [2] [3]."
        result = normalize_citations(text)
        assert result == "Fact [1,2,3]."

    def test_preserves_other_brackets(self):
        """Should not affect other bracket content."""
        text = "Use [variable_name] and see source [1][2]."
        result = normalize_citations(text)
        assert "[variable_name]" in result
        assert "[1,2]" in result


class TestWriteJson:
    """Test JSON file writing."""

    def test_writes_valid_json(self, tmp_path):
        """Should write valid JSON file."""
        data = {"key": "value", "number": 42, "list": [1, 2, 3]}
        path = tmp_path / "test.json"

        write_json(path, data)

        assert path.exists()
        loaded = json.loads(path.read_text())
        assert loaded == data

    def test_creates_parent_directories(self, tmp_path):
        """Should create parent directories if they don't exist."""
        path = tmp_path / "nested" / "dirs" / "test.json"

        write_json(path, {"test": "data"})

        assert path.exists()
        assert path.parent.exists()

    def test_handles_unicode(self, tmp_path):
        """Should handle unicode content correctly."""
        data = {"text": "Hello 🌍", "emoji": "🎉", "special": "café"}
        path = tmp_path / "unicode.json"

        write_json(path, data)

        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert loaded["text"] == "Hello 🌍"
        assert loaded["emoji"] == "🎉"

    def test_pretty_prints(self, tmp_path):
        """Should write indented JSON for readability."""
        data = {"nested": {"key": "value"}}
        path = tmp_path / "pretty.json"

        write_json(path, data)

        content = path.read_text()
        # Should have newlines (indented)
        assert "\n" in content
        assert "  " in content  # indentation


class TestWriteJsonl:
    """Test JSONL file writing."""

    def test_writes_jsonl_format(self, tmp_path):
        """Should write one JSON object per line."""
        rows = [
            {"id": 1, "text": "First"},
            {"id": 2, "text": "Second"},
        ]
        path = tmp_path / "test.jsonl"

        write_jsonl(path, rows)

        lines = path.read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0]) == rows[0]
        assert json.loads(lines[1]) == rows[1]

    def test_handles_empty_list(self, tmp_path):
        """Should create empty file for empty list."""
        path = tmp_path / "empty.jsonl"

        write_jsonl(path, [])

        assert path.exists()
        assert path.read_text() == ""

    def test_handles_unicode_in_jsonl(self, tmp_path):
        """Should preserve unicode in JSONL."""
        rows = [{"text": "café ☕"}, {"emoji": "🎉"}]
        path = tmp_path / "unicode.jsonl"

        write_jsonl(path, rows)

        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert "café" in lines[0]
        assert "☕" in lines[0]


class TestReadJsonl:
    """Test JSONL file reading."""

    def test_reads_jsonl_format(self, tmp_path):
        """Should read JSONL into list of dicts."""
        path = tmp_path / "test.jsonl"
        path.write_text(
            '{"id": 1, "text": "First"}\n'
            '{"id": 2, "text": "Second"}\n'
        )

        rows = read_jsonl(path)

        assert len(rows) == 2
        assert rows[0] == {"id": 1, "text": "First"}
        assert rows[1] == {"id": 2, "text": "Second"}

    def test_skips_empty_lines(self, tmp_path):
        """Should skip blank lines."""
        path = tmp_path / "test.jsonl"
        path.write_text(
            '{"id": 1}\n'
            '\n'
            '{"id": 2}\n'
            '   \n'
            '{"id": 3}\n'
        )

        rows = read_jsonl(path)

        assert len(rows) == 3

    def test_handles_empty_file(self, tmp_path):
        """Should return empty list for empty file."""
        path = tmp_path / "empty.jsonl"
        path.write_text("")

        rows = read_jsonl(path)

        assert rows == []

    def test_handles_unicode(self, tmp_path):
        """Should handle unicode content."""
        path = tmp_path / "unicode.jsonl"
        path.write_text('{"text": "café ☕"}\n', encoding="utf-8")

        rows = read_jsonl(path)

        assert rows[0]["text"] == "café ☕"

    def test_roundtrip_write_read(self, tmp_path):
        """Write and read should be inverse operations."""
        original = [
            {"id": 1, "data": "test"},
            {"id": 2, "data": "more"},
        ]
        path = tmp_path / "roundtrip.jsonl"

        write_jsonl(path, original)
        loaded = read_jsonl(path)

        assert loaded == original
