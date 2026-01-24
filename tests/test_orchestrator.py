from unittest.mock import Mock, patch

import pytest

from app.core.errors import AppError
from app.rag.orchestrator import (
    Source,
    _build_context,
    _filter_matches,
    answer_question,
    retrieve_sources,
)


class TestFilterMatches:
    """Test retrieval result filtering."""

    def test_filters_related_articles(self):
        """Should remove 'Related articles' sections."""
        matches = [
            {"metadata": {"section_heading": "How to use", "text": "Content"}},
            {"metadata": {"section_heading": "Related articles", "text": "Links"}},
            {"metadata": {"section_heading": "FAQ", "text": "Questions"}},
        ]
        filtered = _filter_matches(matches)
        assert len(filtered) == 2
        headings = [m["metadata"]["section_heading"] for m in filtered]
        assert "Related articles" not in headings

    def test_preserves_valid_sections(self):
        """Should keep all valid sections."""
        matches = [
            {"metadata": {"section_heading": "Introduction", "text": "Intro"}},
            {"metadata": {"section_heading": "Details", "text": "Details"}},
        ]
        filtered = _filter_matches(matches)
        assert len(filtered) == 2

    def test_handles_missing_metadata(self):
        """Should handle matches without metadata gracefully."""
        matches = [
            {"metadata": {"section_heading": "Valid"}},
            {"metadata": None},
            {},
        ]
        filtered = _filter_matches(matches)
        # Should not crash, should keep non-filtered items
        assert len(filtered) >= 1


class TestBuildContext:
    """Test context string construction."""

    def test_builds_numbered_context(self):
        """Should create numbered context blocks."""
        sources = [
            Source(
                url="https://example.com/1",
                title="Article 1",
                section_heading="Section A",
                score=0.95,
                text="Content 1",
            ),
            Source(
                url="https://example.com/2",
                title="Article 2",
                section_heading="Section B",
                score=0.85,
                text="Content 2",
            ),
        ]
        context = _build_context(sources)

        # Check numbering
        assert "[1]" in context
        assert "[2]" in context

        # Check all metadata present
        assert "Article 1" in context
        assert "Section A" in context
        assert "https://example.com/1" in context
        assert "Content 1" in context

    def test_handles_empty_sources(self):
        """Should handle empty source list."""
        context = _build_context([])
        assert context == ""

    def test_preserves_order(self):
        """Should preserve source ordering."""
        sources = [
            Source("url1", "Title 1", "Sec 1", 0.9, "Text 1"),
            Source("url2", "Title 2", "Sec 2", 0.8, "Text 2"),
        ]
        context = _build_context(sources)
        # Title 1 should appear before Title 2
        assert context.index("Title 1") < context.index("Title 2")


class TestRetrieveSources:
    """Test source retrieval with mocked dependencies."""

    @patch("app.rag.orchestrator.embed_texts")
    @patch("app.rag.orchestrator.query")
    def test_successful_retrieval(self, mock_query, mock_embed):
        """Should retrieve and filter sources successfully."""
        # Mock embeddings
        mock_embed.return_value = [[0.1] * 1536]

        # Mock Pinecone results
        mock_query.return_value = [
            {
                "id": "chunk1",
                "score": 0.95,
                "metadata": {
                    "url": "https://example.com",
                    "title": "Test Article",
                    "section_heading": "Introduction",
                    "text": "Test content",
                },
            },
            {
                "id": "chunk2",
                "score": 0.85,
                "metadata": {
                    "url": "https://example.com",
                    "title": "Test Article",
                    "section_heading": "Details",
                    "text": "More content",
                },
            },
        ]

        sources = retrieve_sources("test question")

        assert len(sources) == 2
        assert isinstance(sources[0], Source)
        assert sources[0].score == 0.95
        assert sources[0].title == "Test Article"
        mock_embed.assert_called_once_with(["test question"])

    @patch("app.rag.orchestrator.embed_texts")
    def test_embedding_failure_raises_error(self, mock_embed):
        """Should raise AppError if embedding fails."""
        mock_embed.side_effect = Exception("OpenAI API error")

        with pytest.raises(AppError) as exc_info:
            retrieve_sources("test question")

        assert exc_info.value.code == "embedding_upstream_error"
        assert exc_info.value.status_code == 502

    @patch("app.rag.orchestrator.embed_texts")
    @patch("app.rag.orchestrator.query")
    def test_pinecone_failure_raises_error(self, mock_query, mock_embed):
        """Should raise AppError if Pinecone query fails."""
        mock_embed.return_value = [[0.1] * 1536]
        mock_query.side_effect = Exception("Pinecone connection error")

        with pytest.raises(AppError) as exc_info:
            retrieve_sources("test question")

        assert exc_info.value.code == "vector_store_unavailable"
        assert exc_info.value.status_code == 503


class TestAnswerQuestion:
    """Test end-to-end question answering."""

    def test_empty_question_raises_error(self):
        """Should reject empty questions."""
        with pytest.raises(AppError) as exc_info:
            answer_question("")

        assert exc_info.value.code == "bad_request"
        assert exc_info.value.status_code == 400

    def test_whitespace_only_question_raises_error(self):
        """Should reject whitespace-only questions."""
        with pytest.raises(AppError) as exc_info:
            answer_question("   \n\t  ")

        assert exc_info.value.code == "bad_request"

    @patch("app.rag.orchestrator.retrieve_sources")
    def test_no_sources_raises_error(self, mock_retrieve):
        """Should raise error if no sources found."""
        mock_retrieve.return_value = []

        with pytest.raises(AppError) as exc_info:
            answer_question("test question")

        assert exc_info.value.code == "not_found"
        assert exc_info.value.status_code == 404

    @patch("app.rag.orchestrator.retrieve_sources")
    @patch("app.rag.orchestrator.settings")
    def test_low_confidence_raises_error(self, mock_settings, mock_retrieve):
        """Should raise error if top score below threshold."""
        mock_settings.rag_score_threshold = 0.5
        mock_retrieve.return_value = [
            Source("url", "title", "section", 0.3, "text")  # Below threshold
        ]

        with pytest.raises(AppError) as exc_info:
            answer_question("test question")

        assert exc_info.value.code == "low_confidence"
        assert exc_info.value.status_code == 404

    @patch("app.rag.orchestrator.retrieve_sources")
    @patch("app.rag.orchestrator.get_openai_client")
    @patch("app.rag.orchestrator.settings")
    def test_successful_answer(self, mock_settings, mock_openai_client, mock_retrieve):
        """Should return answer with sources on success."""
        mock_settings.rag_score_threshold = 0.3
        mock_settings.openai_chat_model = "gpt-4o-mini"

        # Mock sources
        mock_retrieve.return_value = [
            Source(
                url="https://example.com",
                title="Help Article",
                section_heading="How to",
                score=0.95,
                text="Instructions here",
            )
        ]

        # Mock OpenAI response
        mock_client = Mock()
        mock_openai_client.return_value = mock_client
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="The answer is: follow the instructions."))]
        mock_client.chat.completions.create.return_value = mock_response

        result = answer_question("How do I do this?")

        assert "answer" in result
        assert "sources" in result
        assert result["answer"] == "The answer is: follow the instructions."
        assert len(result["sources"]) == 1
        assert result["sources"][0]["url"] == "https://example.com"
        assert result["reason"] == "ok"

    @patch("app.rag.orchestrator.retrieve_sources")
    @patch("app.rag.orchestrator.get_openai_client")
    @patch("app.rag.orchestrator.settings")
    def test_llm_failure_raises_error(self, mock_settings, mock_openai_client, mock_retrieve):
        """Should raise AppError if LLM call fails."""
        mock_settings.rag_score_threshold = 0.3
        mock_retrieve.return_value = [
            Source("url", "title", "section", 0.95, "text")
        ]

        # Mock LLM failure
        mock_client = Mock()
        mock_openai_client.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception("OpenAI timeout")

        with pytest.raises(AppError) as exc_info:
            answer_question("test question")

        assert exc_info.value.code == "llm_upstream_error"
        assert exc_info.value.status_code == 502

    @patch("app.rag.orchestrator.retrieve_sources")
    @patch("app.rag.orchestrator.get_openai_client")
    @patch("app.rag.orchestrator.settings")
    def test_normalizes_citations(self, mock_settings, mock_openai_client, mock_retrieve):
        """Should normalize citation format in answer."""
        mock_settings.rag_score_threshold = 0.3
        mock_retrieve.return_value = [
            Source("url", "title", "section", 0.95, "text")
        ]

        # Mock LLM response with separate citations
        mock_client = Mock()
        mock_openai_client.return_value = mock_client
        mock_response = Mock()
        mock_response.choices = [
            Mock(message=Mock(content="Answer from sources [1][2][3]."))
        ]
        mock_client.chat.completions.create.return_value = mock_response

        result = answer_question("test question")

        # Citations should be normalized to [1,2,3]
        assert "[1,2,3]" in result["answer"]
        assert "[1][2][3]" not in result["answer"]


class TestSourceClass:
    """Test Source dataclass."""

    def test_source_creation(self):
        """Should create Source with all fields."""
        source = Source(
            url="https://example.com",
            title="Test",
            section_heading="Section",
            score=0.95,
            text="Content",
        )
        assert source.url == "https://example.com"
        assert source.score == 0.95

    def test_source_equality(self):
        """Sources with same data should be equal."""
        s1 = Source("url", "title", "section", 0.9, "text")
        s2 = Source("url", "title", "section", 0.9, "text")
        assert s1 == s2
