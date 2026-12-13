"""Regression tests for every P0 and P1 finding from the blind security & parity audit."""

from __future__ import annotations

import time

import langchain_text_splitters_rs as rs
import pytest


class TestP0AuditRegressions:
    def test_p0_1_iterative_recursive_splitter_survives_deep_separator_chain(self) -> None:
        """25,000 separators in Rayon batch must not stack overflow."""
        n = 5_000
        seps = [f"S{i}:" for i in range(n)] + [""]
        s = rs.RecursiveCharacterTextSplitter(separators=seps, chunk_size=5, chunk_overlap=0)
        text = "".join(f"aS{i}:" for i in range(n)) + "zzzzzz"
        batch = s.split_texts_batch([text, text])
        assert len(batch) == 2
        assert len(batch[0]) >= n

    def test_p0_2_recursive_json_rejects_non_dict_root_and_returns_empty_for_empty_dict(self) -> None:
        splitter = rs.RecursiveJsonSplitter(max_chunk_size=50)
        with pytest.raises(TypeError, match="json_data must be a dict"):
            splitter.split_json([1, 2, 3], convert_lists=False)  # type: ignore[arg-type]
        assert splitter.split_json({}) == []
        # Top-level list works when convert_lists=True
        chunks = splitter.split_json([1, 2, 3], convert_lists=True)
        assert len(chunks) >= 1

    def test_p0_3_recursive_json_respects_max_chunk_size_with_python_formatting_and_unicode(self) -> None:
        s1 = rs.RecursiveJsonSplitter(max_chunk_size=20, min_chunk_size=5)
        chunks1 = s1.split_text([1, 2, 3, 4, 5], convert_lists=True)
        assert len(chunks1) >= 3
        assert all(len(c) <= 20 for c in chunks1), f"Exceeded 20: {chunks1}"

        s2 = rs.RecursiveJsonSplitter(max_chunk_size=60, min_chunk_size=10)
        chunks2 = s2.split_text({"k1": "日本語" * 10, "k2": "🚀" * 10}, ensure_ascii=True)
        assert len(chunks2) == 2

    def test_p0_4_recursive_json_linear_scaling_on_2000_flat_keys(self) -> None:
        payload = {f"key_{i}": f"val_{i}" for i in range(2_000)}
        s = rs.RecursiveJsonSplitter(max_chunk_size=100_000)
        t0 = time.perf_counter()
        chunks = s.split_json(payload)
        elapsed = time.perf_counter() - t0
        assert len(chunks) == 1
        assert len(chunks[0]) == 2_000
        assert elapsed < 0.05, f"Quadratic regression ({elapsed:.3f}s)"

    def test_p0_5_markdown_header_splitter_merges_consecutive_headers_when_strip_headers_false(self) -> None:
        headers = [("#", "H1"), ("##", "H2")]
        s = rs.MarkdownHeaderTextSplitter(headers_to_split_on=headers, strip_headers=False)
        docs = s.split_text("# H1\n## H2\nbody")
        assert len(docs) == 1
        assert docs[0].page_content == "# H1  \n## H2\nbody"
        assert docs[0].metadata == {"H1": "H1", "H2": "H2"}


class TestP1AuditRegressions:
    def test_p1_1_length_function_supported_for_len_and_custom_callable(self) -> None:
        s_len = rs.RecursiveCharacterTextSplitter(chunk_size=20, chunk_overlap=4, length_function=len)
        assert len(s_len.split_text("hello world\n\nfoo bar baz qux")) >= 2

        word_len = lambda t: len(t.split())  # noqa: E731
        s_custom = rs.RecursiveCharacterTextSplitter(
            chunk_size=3, chunk_overlap=0, length_function=word_len
        )
        chunks = s_custom.split_text("one two three four five six")
        assert all(len(c.split()) <= 3 for c in chunks)

    def test_p1_2_negative_params_raise_value_error_not_overflow_error(self) -> None:
        with pytest.raises(ValueError):
            rs.CharacterTextSplitter(chunk_size=-5)
        with pytest.raises(ValueError):
            rs.RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=-1)
        with pytest.raises(ValueError):
            rs.RecursiveJsonSplitter(max_chunk_size=-5)
        with pytest.raises(ValueError):
            rs.RecursiveJsonSplitter(max_chunk_size=100, min_chunk_size=-1)

    def test_p1_3_invalid_regex_fails_immediately_at_init(self) -> None:
        with pytest.raises(ValueError, match="Invalid separator regex"):
            rs.CharacterTextSplitter(separator="[unclosed", is_separator_regex=True)
        with pytest.raises(ValueError, match="Invalid separator regex"):
            rs.RecursiveCharacterTextSplitter(separators=["[unclosed", ""], is_separator_regex=True)

    def test_p1_4_create_documents_checks_metadata_length_and_deepcopies(self) -> None:
        s = rs.RecursiveCharacterTextSplitter(chunk_size=20, chunk_overlap=0)
        with pytest.raises(ValueError, match="metadatas length"):
            s.create_documents(["a", "b"], metadatas=[{"k": 1}])

        nested = {"tags": ["a"]}
        docs = s.create_documents(["hello world " * 5], metadatas=[nested])
        assert len(docs) >= 2
        docs[0].metadata["tags"].append("mutated")
        assert docs[1].metadata["tags"] == ["a"]
        assert nested["tags"] == ["a"]
