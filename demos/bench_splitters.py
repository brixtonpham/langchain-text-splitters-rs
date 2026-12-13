"""Honest tracemalloc-OFF benchmark comparing langchain-text-splitters vs langchain-text-splitters-rs."""

from __future__ import annotations

import importlib.metadata
import statistics
import time

import langchain_text_splitters as py_lts
import langchain_text_splitters_rs as rs_lts

PARA = (
    "Retrieval-augmented generation (RAG) pipelines split large corpora of technical documentation, "
    "source code, and structured JSON payloads into overlapping semantic chunks before embedding.\n"
    "Recursive splitting tries paragraph breaks first, then newlines, spaces, and characters.\n\n"
)


def make_doc(target_bytes: int) -> str:
    reps = max(1, target_bytes // len(PARA) + 1)
    return PARA * reps


def bench_ms(fn, rounds: int = 11, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main() -> None:
    doc_100kb = make_doc(100_000)
    rag_200 = [make_doc(10_000) for _ in range(200)]

    md_section = "# Section {i}\n\nIntro paragraph.\n\n## Details\n\nBody text for item {i}.\n\n```python\n# comment\nx = {i}\n```\n\n"
    big_md = "".join(md_section.format(i=i) for i in range(400))

    big_json = {
        f"service_{i}": {f"endpoint_{j}": {"path": f"/api/v1/{i}/{j}", "desc": "payload " * 8} for j in range(25)}
        for i in range(40)
    }

    py_rec = py_lts.RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    rs_rec = rs_lts.RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    py_code_sample = (
        "\nclass Handler:\n    def run(self, x):\n        return x + 1\n\n"
        "def process_batch(items):\n    return [i * 2 for i in items]\n"
    ) * 400
    py_code = py_lts.RecursiveCharacterTextSplitter.from_language(
        py_lts.Language.PYTHON, chunk_size=300, chunk_overlap=30
    )
    rs_code = rs_lts.RecursiveCharacterTextSplitter.from_language(
        rs_lts.Language.PYTHON, chunk_size=300, chunk_overlap=30
    )

    headers = [("#", "H1"), ("##", "H2")]
    py_md = py_lts.MarkdownHeaderTextSplitter(headers_to_split_on=headers)
    rs_md = rs_lts.MarkdownHeaderTextSplitter(headers_to_split_on=headers)

    py_json = py_lts.RecursiveJsonSplitter(max_chunk_size=500)
    rs_json = rs_lts.RecursiveJsonSplitter(max_chunk_size=500)

    cases = [
        ("Recursive split (100 KB doc)", lambda: py_rec.split_text(doc_100kb), lambda: rs_rec.split_text(doc_100kb), 15),
        ("from_language(PYTHON, 50 KB)", lambda: py_code.split_text(py_code_sample), lambda: rs_code.split_text(py_code_sample), 15),
        (
            "RAG batch (200 x 10 KB, Rayon)",
            lambda: [py_rec.split_text(d) for d in rag_200],
            lambda: rs_rec.split_texts_batch(rag_200),
            7,
        ),
        ("MarkdownHeaderTextSplitter (400 secs)", lambda: py_md.split_text(big_md), lambda: rs_md.split_text(big_md), 11),
        ("RecursiveJsonSplitter (1,000 objs)", lambda: py_json.split_json(big_json), lambda: rs_json.split_json(big_json), 5),
    ]

    up_ver = importlib.metadata.version("langchain-text-splitters")
    print(f"langchain-text-splitters {up_ver} vs langchain-text-splitters-rs {rs_lts.__version__} (tracemalloc=OFF)")
    print(f"{'Workload':<38} {'Python (ms)':>12} {'Rust (ms)':>12} {'Speedup':>10}")
    print("-" * 76)
    for name, py_fn, rs_fn, rounds in cases:
        py_t = bench_ms(py_fn, rounds=rounds)
        rs_t = bench_ms(rs_fn, rounds=rounds)
        print(f"{name:<38} {py_t:>12.3f} {rs_t:>12.3f} {(py_t / rs_t):>9.1f}x")


if __name__ == "__main__":
    main()
