# langchain-text-splitters-rs

Fast, GIL-released Rust drop-in replacement for [`langchain-text-splitters`](https://github.com/langchain-ai/langchain) backed by [`rayon`](https://docs.rs/rayon) and PyO3 (`abi3-py39`, `#![forbid(unsafe_code)]`, zero runtime Python dependencies).

## Features

- **Drop-in `langchain_text_splitters` API**:
  - `CharacterTextSplitter`
  - `RecursiveCharacterTextSplitter` (including `from_language` for Python, JS, TS, Rust, Go, Markdown, HTML, JSON)
  - `MarkdownHeaderTextSplitter` (fenced-code-block aware)
  - `RecursiveJsonSplitter`
- **GIL-released Rayon `split_texts_batch(list[str])`**: multi-core parallel chunking for bulk RAG ingestion pipelines.
- **Linear-time ReDoS-safe regexes**: powered by Rust's `regex` NFA engine (`#![forbid(unsafe_code)]`), iterative recursive splitter (zero stack overflow), and O(N) Python-sized JSON chunking.

## Benchmarks

Measured on Apple Silicon with `tracemalloc` disabled (`demos/bench_splitters.py`, `langchain-text-splitters 1.2.0` vs `langchain-text-splitters-rs 0.1.0`):

| Workload | Python (ms) | Rust (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Recursive split (100 KB doc) | 0.185 | 0.059 | **3.2x** |
| `from_language(PYTHON, 50 KB)` | 0.151 | 0.031 | **4.9x** |
| RAG batch (200 × 10 KB, Rayon) | 3.798 | 1.108 | **3.4x** |
| `MarkdownHeaderTextSplitter` (400 sections) | 3.774 | 0.991 | **3.8x** |
| `RecursiveJsonSplitter` (1,000 objects) | 3.761 | 1.754 | **2.1x** |

## Installation

```bash
pip install langchain-text-splitters-rs
```

## Quick Start

```python
from langchain_text_splitters_rs import RecursiveCharacterTextSplitter, Language

splitter = RecursiveCharacterTextSplitter.from_language(
    Language.PYTHON, chunk_size=500, chunk_overlap=50
)
chunks = splitter.split_text(source_code)

# Multi-core parallel batch chunking (releases Python GIL)
batch_chunks = splitter.split_texts_batch(corpus_docs)
```

## License

MIT
