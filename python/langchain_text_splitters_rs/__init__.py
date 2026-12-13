"""Fast, GIL-released Rust drop-in replacement for ``langchain-text-splitters``."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from langchain_text_splitters_rs import _core

__version__ = "0.1.0"


class Language(str, Enum):
    """Supported languages for ``RecursiveCharacterTextSplitter.from_language``."""

    PYTHON = "python"
    JS = "js"
    TS = "ts"
    RUST = "rust"
    GO = "go"
    MARKDOWN = "markdown"
    HTML = "html"
    JSON = "json"


_LANGUAGE_SEPARATORS: dict[Language, list[str]] = {
    Language.PYTHON: ["\nclass ", "\ndef ", "\n\tdef ", "\n\n", "\n", " ", ""],
    Language.JS: [
        "\nfunction ",
        "\nconst ",
        "\nlet ",
        "\nvar ",
        "\nclass ",
        "\nif ",
        "\nfor ",
        "\nwhile ",
        "\nswitch ",
        "\ncase ",
        "\ndefault ",
        "\n\n",
        "\n",
        " ",
        "",
    ],
    Language.TS: [
        "\nenum ",
        "\ninterface ",
        "\nnamespace ",
        "\ntype ",
        "\nclass ",
        "\nfunction ",
        "\nconst ",
        "\nlet ",
        "\nvar ",
        "\nif ",
        "\nfor ",
        "\nwhile ",
        "\nswitch ",
        "\ncase ",
        "\ndefault ",
        "\n\n",
        "\n",
        " ",
        "",
    ],
    Language.RUST: [
        "\nfn ",
        "\nconst ",
        "\nlet ",
        "\nif ",
        "\nwhile ",
        "\nfor ",
        "\nloop ",
        "\nmatch ",
        "\n\n",
        "\n",
        " ",
        "",
    ],
    Language.GO: [
        "\nfunc ",
        "\nvar ",
        "\nconst ",
        "\ntype ",
        "\nif ",
        "\nfor ",
        "\nswitch ",
        "\ncase ",
        "\n\n",
        "\n",
        " ",
        "",
    ],
    Language.MARKDOWN: [
        "\n#{1,6} ",
        "```\n",
        "\n\\*\\*\\*+\n",
        "\n---+\n",
        "\n___+\n",
        "\n\n",
        "\n",
        " ",
        "",
    ],
    Language.HTML: [
        "<body",
        "<div",
        "<p",
        "<br",
        "<li",
        "<h1",
        "<h2",
        "<h3",
        "<h4",
        "<h5",
        "<h6",
        "<span",
        "<table",
        "<tr",
        "<td",
        "<th",
        "<ul",
        "<ol",
        "<header",
        "<footer",
        "<nav",
        "<head",
        "<style",
        "<script",
        "<meta",
        "<title",
        "",
    ],
    Language.JSON: ['\n  "', "\n}", "\n]", "\n", " ", ""],
}


@dataclass
class Document:
    """Lightweight ``langchain_core.documents.Document``-compatible container."""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_keep_separator(keep_separator: bool | Literal["start", "end"]) -> str:
    if keep_separator is False:
        return "none"
    if keep_separator is True or keep_separator == "start":
        return "start"
    if keep_separator == "end":
        return "end"
    raise ValueError(f"Unsupported keep_separator value: {keep_separator!r}")


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> tuple[int, int]:
    cs = int(chunk_size)
    co = int(chunk_overlap)
    if cs <= 0:
        raise ValueError(f"chunk_size must be > 0, got {cs}")
    if co < 0:
        raise ValueError(f"chunk_overlap must be >= 0, got {co}")
    if co > cs:
        raise ValueError(
            f"Got a larger chunk overlap ({co}) than chunk size ({cs}), should be smaller."
        )
    return cs, co


def _py_merge_splits(
    splits: list[str],
    separator: str,
    chunk_size: int,
    chunk_overlap: int,
    length_function: Callable[[str], int],
    strip_whitespace: bool,
) -> list[str]:
    sep_len = length_function(separator)
    docs: list[str] = []
    current_doc: list[str] = []
    total = 0
    for d in splits:
        d_len = length_function(d)
        if total + d_len + (sep_len if current_doc else 0) > chunk_size and current_doc:
            joined = separator.join(current_doc)
            if strip_whitespace:
                joined = joined.strip()
            if joined:
                docs.append(joined)
            while total > chunk_overlap or (
                total + d_len + (sep_len if current_doc else 0) > chunk_size and total > 0
            ):
                popped = current_doc.pop(0)
                total -= length_function(popped) + (sep_len if current_doc else 0)
        current_doc.append(d)
        total += d_len + (sep_len if len(current_doc) > 1 else 0)
    if current_doc:
        joined = separator.join(current_doc)
        if strip_whitespace:
            joined = joined.strip()
        if joined:
            docs.append(joined)
    return docs


def _py_split_regex(
    text: str, separator: str, keep_separator: bool | Literal["start", "end"]
) -> list[str]:
    if not separator:
        return list(text)
    if keep_separator:
        parts = re.split(f"({separator})", text)
        if keep_separator == "end":
            merged = [parts[i] + parts[i + 1] for i in range(0, len(parts) - 1, 2)]
            if len(parts) % 2 == 1 and parts[-1]:
                merged.append(parts[-1])
        else:
            merged = [parts[i] + parts[i + 1] for i in range(1, len(parts) - 1, 2)]
            if parts[0]:
                merged.insert(0, parts[0])
            if len(parts) % 2 == 0 and parts[-1]:
                merged.append(parts[-1])
        return [p for p in merged if p]
    return [p for p in re.split(separator, text) if p]


class CharacterTextSplitter:
    """Drop-in Rust replacement for ``langchain_text_splitters.CharacterTextSplitter``."""

    def __init__(
        self,
        separator: str = "\n\n",
        is_separator_regex: bool = False,
        chunk_size: int = 4000,
        chunk_overlap: int = 200,
        length_function: Callable[[str], int] = len,
        keep_separator: bool | Literal["start", "end"] = False,
        add_start_index: bool = False,
        strip_whitespace: bool = True,
    ) -> None:
        cs, co = _validate_chunk_params(chunk_size, chunk_overlap)
        self._separator = separator
        self._is_separator_regex = bool(is_separator_regex)
        self._chunk_size = cs
        self._chunk_overlap = co
        self._length_function = length_function
        self._keep_separator = keep_separator
        self._add_start_index = bool(add_start_index)
        self._strip_whitespace = bool(strip_whitespace)
        self._engine = _core.CharacterSplitterEngine(
            separator=self._separator,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            keep_separator=_normalize_keep_separator(keep_separator),
            is_separator_regex=self._is_separator_regex,
            strip_whitespace=self._strip_whitespace,
        )

    def split_text(self, text: str) -> list[str]:
        if self._length_function is len:
            return self._engine.split_text(text)
        sep_pat = self._separator if self._is_separator_regex else re.escape(self._separator)
        splits = _py_split_regex(text, sep_pat, self._keep_separator)
        merge_sep = "" if self._keep_separator else self._separator
        return _py_merge_splits(
            splits,
            merge_sep,
            self._chunk_size,
            self._chunk_overlap,
            self._length_function,
            self._strip_whitespace,
        )

    def split_texts_batch(self, texts: Sequence[str]) -> list[list[str]]:
        """Split a batch of texts in parallel across CPU cores via Rayon (GIL released)."""
        if self._length_function is len:
            return self._engine.split_texts_batch(list(texts))
        return [self.split_text(t) for t in texts]

    def create_documents(
        self,
        texts: Sequence[str],
        metadatas: Sequence[dict[str, Any]] | None = None,
    ) -> list[Document]:
        if metadatas is None:
            meta_list: list[dict[str, Any]] = [{} for _ in texts]
        else:
            meta_list = list(metadatas)
            if len(meta_list) != len(texts):
                raise ValueError(
                    f"metadatas length ({len(meta_list)}) must match texts length ({len(texts)})"
                )
        batch_chunks = self.split_texts_batch(texts)
        documents: list[Document] = []
        for text, chunks, meta in zip(texts, batch_chunks, meta_list):
            index = 0
            prev_chunk_len = 0
            for chunk in chunks:
                doc_meta = copy.deepcopy(meta)
                if self._add_start_index:
                    offset = index + prev_chunk_len - self._chunk_overlap
                    found = text.find(chunk, max(0, offset))
                    doc_meta["start_index"] = found
                    index = found
                    prev_chunk_len = len(chunk)
                documents.append(Document(page_content=chunk, metadata=doc_meta))
        return documents

    def split_documents(self, documents: Iterable[Any]) -> list[Document]:
        texts = [d.page_content for d in documents]
        metadatas = [copy.deepcopy(getattr(d, "metadata", {}) or {}) for d in documents]
        return self.create_documents(texts, metadatas=metadatas)


class RecursiveCharacterTextSplitter:
    """Drop-in Rust replacement for ``langchain_text_splitters.RecursiveCharacterTextSplitter``."""

    def __init__(
        self,
        separators: Sequence[str] | None = None,
        keep_separator: bool | Literal["start", "end"] = True,
        is_separator_regex: bool = False,
        chunk_size: int = 4000,
        chunk_overlap: int = 200,
        length_function: Callable[[str], int] = len,
        add_start_index: bool = False,
        strip_whitespace: bool = True,
    ) -> None:
        cs, co = _validate_chunk_params(chunk_size, chunk_overlap)
        self._separators = list(separators) if separators is not None else ["\n\n", "\n", " ", ""]
        self._keep_separator = keep_separator
        self._is_separator_regex = bool(is_separator_regex)
        self._chunk_size = cs
        self._chunk_overlap = co
        self._length_function = length_function
        self._add_start_index = bool(add_start_index)
        self._strip_whitespace = bool(strip_whitespace)
        self._engine = _core.RecursiveSplitterEngine(
            separators=self._separators,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            keep_separator=_normalize_keep_separator(keep_separator),
            is_separator_regex=self._is_separator_regex,
            strip_whitespace=self._strip_whitespace,
        )

    @staticmethod
    def get_separators_for_language(language: Language | str) -> list[str]:
        if isinstance(language, str):
            try:
                lang = Language(language.lower())
            except ValueError as exc:
                raise ValueError(
                    f"Language {language!r} is not supported! Please choose from {[lang.value for lang in Language]}"
                ) from exc
        elif isinstance(language, Language):
            lang = language
        else:
            raise TypeError(f"Expected Language or str, got {type(language).__name__}")
        return list(_LANGUAGE_SEPARATORS[lang])

    @classmethod
    def from_language(
        cls,
        language: Language | str,
        **kwargs: Any,
    ) -> RecursiveCharacterTextSplitter:
        separators = cls.get_separators_for_language(language)
        kwargs.setdefault("is_separator_regex", True)
        return cls(separators=separators, **kwargs)

    def _py_split_recursive(self, text: str, separators: list[str]) -> list[str]:
        final_chunks: list[str] = []
        separator = separators[-1]
        new_separators: list[str] = []
        for i, _s in enumerate(separators):
            pat = _s if self._is_separator_regex else re.escape(_s)
            if _s == "":
                separator = _s
                break
            if re.search(pat, text):
                separator = _s
                new_separators = separators[i + 1 :]
                break
        pat = separator if self._is_separator_regex else re.escape(separator)
        splits = _py_split_regex(text, pat, self._keep_separator)
        merge_sep = "" if self._keep_separator else separator
        good: list[str] = []
        for s in splits:
            if self._length_function(s) < self._chunk_size:
                good.append(s)
            else:
                if good:
                    final_chunks.extend(
                        _py_merge_splits(
                            good,
                            merge_sep,
                            self._chunk_size,
                            self._chunk_overlap,
                            self._length_function,
                            self._strip_whitespace,
                        )
                    )
                    good = []
                if not new_separators:
                    final_chunks.append(s)
                else:
                    final_chunks.extend(self._py_split_recursive(s, new_separators))
        if good:
            final_chunks.extend(
                _py_merge_splits(
                    good,
                    merge_sep,
                    self._chunk_size,
                    self._chunk_overlap,
                    self._length_function,
                    self._strip_whitespace,
                )
            )
        return final_chunks

    def split_text(self, text: str) -> list[str]:
        if self._length_function is len:
            return self._engine.split_text(text)
        return self._py_split_recursive(text, self._separators)

    def split_texts_batch(self, texts: Sequence[str]) -> list[list[str]]:
        """Split a batch of texts in parallel across CPU cores via Rayon (GIL released)."""
        if self._length_function is len:
            return self._engine.split_texts_batch(list(texts))
        return [self.split_text(t) for t in texts]

    def create_documents(
        self,
        texts: Sequence[str],
        metadatas: Sequence[dict[str, Any]] | None = None,
    ) -> list[Document]:
        if metadatas is None:
            meta_list: list[dict[str, Any]] = [{} for _ in texts]
        else:
            meta_list = list(metadatas)
            if len(meta_list) != len(texts):
                raise ValueError(
                    f"metadatas length ({len(meta_list)}) must match texts length ({len(texts)})"
                )
        batch_chunks = self.split_texts_batch(texts)
        documents: list[Document] = []
        for text, chunks, meta in zip(texts, batch_chunks, meta_list):
            index = 0
            prev_chunk_len = 0
            for chunk in chunks:
                doc_meta = copy.deepcopy(meta)
                if self._add_start_index:
                    offset = index + prev_chunk_len - self._chunk_overlap
                    found = text.find(chunk, max(0, offset))
                    doc_meta["start_index"] = found
                    index = found
                    prev_chunk_len = len(chunk)
                documents.append(Document(page_content=chunk, metadata=doc_meta))
        return documents

    def split_documents(self, documents: Iterable[Any]) -> list[Document]:
        texts = [d.page_content for d in documents]
        metadatas = [copy.deepcopy(getattr(d, "metadata", {}) or {}) for d in documents]
        return self.create_documents(texts, metadatas=metadatas)


class MarkdownHeaderTextSplitter:
    """Drop-in Rust replacement for ``langchain_text_splitters.MarkdownHeaderTextSplitter``."""

    def __init__(
        self,
        headers_to_split_on: Sequence[tuple[str, str]],
        return_each_line: bool = False,
        strip_headers: bool = True,
    ) -> None:
        self.headers_to_split_on = [(str(k), str(v)) for k, v in headers_to_split_on]
        self.return_each_line = bool(return_each_line)
        self.strip_headers = bool(strip_headers)

    def split_text(self, text: str) -> list[Document]:
        raw_chunks = _core.split_markdown_headers(
            text,
            self.headers_to_split_on,
            self.return_each_line,
            self.strip_headers,
        )
        return [Document(page_content=content, metadata=meta) for content, meta in raw_chunks]


class RecursiveJsonSplitter:
    """Drop-in Rust replacement for ``langchain_text_splitters.RecursiveJsonSplitter``."""

    def __init__(
        self,
        max_chunk_size: int = 2000,
        min_chunk_size: int | None = None,
    ) -> None:
        mcs = int(max_chunk_size)
        if mcs <= 0:
            raise ValueError(f"max_chunk_size must be > 0, got {mcs}")
        if min_chunk_size is not None:
            min_cs = int(min_chunk_size)
            if min_cs < 0:
                raise ValueError(f"min_chunk_size must be >= 0, got {min_cs}")
            self.min_chunk_size: int | None = min_cs
        else:
            self.min_chunk_size = None
        self.max_chunk_size = mcs

    def _validate_root(self, json_data: Any, convert_lists: bool) -> None:
        if convert_lists:
            if not isinstance(json_data, (dict, list)):
                raise TypeError(
                    f"json_data must be a dict or list when convert_lists=True, got {type(json_data).__name__}"
                )
        elif not isinstance(json_data, dict):
            raise TypeError(
                f"json_data must be a dict, got {type(json_data).__name__}. "
                "Top-level lists can be split by passing convert_lists=True."
            )

    def split_json(
        self,
        json_data: dict[str, Any] | list[Any],
        convert_lists: bool = False,
        ensure_ascii: bool = True,
    ) -> list[dict[str, Any]]:
        self._validate_root(json_data, convert_lists)
        raw = json.dumps(json_data, ensure_ascii=False)
        chunk_strs = _core.split_json(
            raw,
            self.max_chunk_size,
            self.min_chunk_size,
            bool(convert_lists),
            bool(ensure_ascii),
        )
        return [json.loads(s) for s in chunk_strs]

    def split_text(
        self,
        json_data: dict[str, Any] | list[Any],
        convert_lists: bool = False,
        ensure_ascii: bool = True,
    ) -> list[str]:
        chunks = self.split_json(json_data, convert_lists=convert_lists, ensure_ascii=ensure_ascii)
        return [json.dumps(c, ensure_ascii=ensure_ascii) for c in chunks]

    def create_documents(
        self,
        texts: Sequence[dict[str, Any]],
        convert_lists: bool = False,
        ensure_ascii: bool = True,
        metadatas: Sequence[dict[str, Any]] | None = None,
    ) -> list[Document]:
        if metadatas is None:
            meta_list: list[dict[str, Any]] = [{} for _ in texts]
        else:
            meta_list = list(metadatas)
            if len(meta_list) != len(texts):
                raise ValueError(
                    f"metadatas length ({len(meta_list)}) must match texts length ({len(texts)})"
                )
        docs: list[Document] = []
        for obj, meta in zip(texts, meta_list):
            for chunk_str in self.split_text(
                obj, convert_lists=convert_lists, ensure_ascii=ensure_ascii
            ):
                docs.append(Document(page_content=chunk_str, metadata=copy.deepcopy(meta)))
        return docs


def split_texts_batch(
    texts: Sequence[str],
    *,
    chunk_size: int = 4000,
    chunk_overlap: int = 200,
    separators: Sequence[str] | None = None,
    keep_separator: bool | Literal["start", "end"] = True,
    is_separator_regex: bool = False,
    strip_whitespace: bool = True,
) -> list[list[str]]:
    """Convenience GIL-released Rayon batch recursive splitter for bulk RAG ingestion."""
    splitter = RecursiveCharacterTextSplitter(
        separators=separators,
        keep_separator=keep_separator,
        is_separator_regex=is_separator_regex,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strip_whitespace=strip_whitespace,
    )
    return splitter.split_texts_batch(texts)


__all__ = [
    "CharacterTextSplitter",
    "Document",
    "Language",
    "MarkdownHeaderTextSplitter",
    "RecursiveCharacterTextSplitter",
    "RecursiveJsonSplitter",
    "__version__",
    "split_texts_batch",
]
