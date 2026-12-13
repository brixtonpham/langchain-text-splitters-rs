"""Differential parity, language, Markdown header, JSON, and Rayon batch tests."""

from __future__ import annotations

import threading

import langchain_text_splitters_rs as rs
import pytest


def _import_upstream():
    return pytest.importorskip("langchain_text_splitters")


SAMPLE_PROSE = (
    "First paragraph with several sentences about retrieval augmented generation.\n"
    "It spans two lines to test newline splitting.\n\n"
    "Second paragraph discusses Rust bindings, Rayon parallelism, and GIL release.\n\n"
    "Third paragraph has unicode café naïve 日本語 emojis 🚀✨ to verify character length.\n\n"
    "Fourth paragraph closes the sample document with more words to trigger overlap."
)

SAMPLE_PYTHON = '''
class Alpha:
    def first(self, x: int) -> int:
        return x + 1

    def second(self, y: int) -> int:
        return y * 2


def standalone_helper(items: list[str]) -> str:
    return ", ".join(items)


def another_helper(a: int, b: int) -> int:
    total = a + b
    return total * 3
'''

SAMPLE_MARKDOWN = """# Architecture

Intro paragraph explaining the system.

```python
# This is a comment inside a fenced code block
def run():
    pass
```

## Ingestion

Details about chunking pipelines.

### Batch Mode

Rayon parallelizes across CPU cores.

## Storage

Vector database notes.
"""


class TestDifferentialParity:
    def test_character_text_splitter_matches_upstream(self) -> None:
        up = _import_upstream()
        for keep_sep in (False, True, "start", "end"):
            py_s = up.CharacterTextSplitter(
                separator="\n\n", chunk_size=100, chunk_overlap=20, keep_separator=keep_sep
            )
            rs_s = rs.CharacterTextSplitter(
                separator="\n\n", chunk_size=100, chunk_overlap=20, keep_separator=keep_sep
            )
            assert rs_s.split_text(SAMPLE_PROSE) == py_s.split_text(SAMPLE_PROSE)

    def test_recursive_character_text_splitter_matches_upstream(self) -> None:
        up = _import_upstream()
        for chunk_size, overlap in ((80, 15), (120, 0), (50, 10)):
            py_s = up.RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
            rs_s = rs.RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
            assert rs_s.split_text(SAMPLE_PROSE) == py_s.split_text(SAMPLE_PROSE)

    @pytest.mark.parametrize(
        "lang_name",
        ["python", "js", "ts", "rust", "go", "markdown", "html"],
    )
    def test_from_language_matches_upstream(self, lang_name: str) -> None:
        up = _import_upstream()
        up_lang = up.Language(lang_name)
        rs_lang = rs.Language(lang_name)
        py_s = up.RecursiveCharacterTextSplitter.from_language(
            up_lang, chunk_size=120, chunk_overlap=20
        )
        rs_s = rs.RecursiveCharacterTextSplitter.from_language(
            rs_lang, chunk_size=120, chunk_overlap=20
        )
        sample = SAMPLE_MARKDOWN if lang_name == "markdown" else SAMPLE_PYTHON
        assert rs_s.split_text(sample) == py_s.split_text(sample)

    def test_markdown_header_splitter_matches_upstream(self) -> None:
        up = _import_upstream()
        headers = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
        py_s = up.MarkdownHeaderTextSplitter(headers_to_split_on=headers)
        rs_s = rs.MarkdownHeaderTextSplitter(headers_to_split_on=headers)

        py_docs = py_s.split_text(SAMPLE_MARKDOWN)
        rs_docs = rs_s.split_text(SAMPLE_MARKDOWN)
        assert len(rs_docs) == len(py_docs)
        for r_doc, p_doc in zip(rs_docs, py_docs):
            assert r_doc.metadata == p_doc.metadata
            assert r_doc.page_content == p_doc.page_content

    def test_recursive_json_splitter_produces_valid_bounded_chunks(self) -> None:
        payload = {
            "users": {f"u{i}": {"name": f"User {i}", "bio": "x" * 40} for i in range(15)},
            "meta": {"version": 1, "active": True},
        }
        rs_s = rs.RecursiveJsonSplitter(max_chunk_size=250)
        chunks = rs_s.split_json(payload)
        assert len(chunks) >= 2
        # Verify all leaf users preserved
        seen_users: set[str] = set()
        for c in chunks:
            if "users" in c:
                seen_users.update(c["users"].keys())
        assert len(seen_users) == 15


class TestStandaloneAndBatch:
    def test_split_texts_batch_matches_single(self) -> None:
        splitter = rs.RecursiveCharacterTextSplitter(chunk_size=90, chunk_overlap=15)
        docs = [f"Doc {i}\n\n" + SAMPLE_PROSE for i in range(40)]
        assert splitter.split_texts_batch(docs) == [splitter.split_text(d) for d in docs]
        assert rs.split_texts_batch(docs, chunk_size=90, chunk_overlap=15) == [
            splitter.split_text(d) for d in docs
        ]

    def test_create_documents_and_add_start_index(self) -> None:
        splitter = rs.RecursiveCharacterTextSplitter(
            chunk_size=80, chunk_overlap=10, add_start_index=True
        )
        docs = splitter.create_documents([SAMPLE_PROSE], metadatas=[{"src": "a.md"}])
        assert len(docs) >= 3
        for d in docs:
            assert d.metadata["src"] == "a.md"
            idx = d.metadata["start_index"]
            assert idx >= 0
            assert SAMPLE_PROSE[idx : idx + len(d.page_content)] == d.page_content

    def test_multithreaded_gil_release(self) -> None:
        splitter = rs.RecursiveCharacterTextSplitter(chunk_size=60, chunk_overlap=10)
        results: list[list[str]] = []
        errors: list[Exception] = []

        def worker(i: int) -> None:
            try:
                results.append(splitter.split_text(f"Worker {i}\n\n" + SAMPLE_PROSE))
            except Exception as exc:  # noqa: BLE001  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert len(results) == 8

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            rs.RecursiveCharacterTextSplitter(chunk_size=0, chunk_overlap=0)
        with pytest.raises(ValueError, match="overlap"):
            rs.RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=20)
        with pytest.raises(ValueError, match="not supported"):
            rs.RecursiveCharacterTextSplitter.from_language("cobol")
