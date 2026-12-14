# HAT: Hierarchical Attention Tree

HAT is a vector index for chat and agent memory that stores embeddings in the tree of
sessions, documents and chunks the application already knows, and searches that tree one
level at a time.

[![PyPI](https://img.shields.io/pypi/v/arms-hat.svg)](https://pypi.org/project/arms-hat/)
[![crates.io](https://img.shields.io/crates/v/arms-hat.svg)](https://crates.io/crates/arms-hat)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Lumi-node/HAT/blob/master/LICENSE)
[![DOI](https://zenodo.org/badge/1132306142.svg)](https://doi.org/10.5281/zenodo.18263616)

**Status:** research prototype. Every result below was measured on synthetic data built in
the same session, document and chunk shape that HAT is given, which favours HAT. Standard
retrieval benchmarks (BEIR, MS MARCO) and real conversation logs have not been run.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/hat-search-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/hat-search-light.svg" alt="A tree of four sessions, each holding documents, each holding chunks. A query embedding is compared with the mean of every session; only the best two sessions are opened. Their documents are compared and only the best two documents are opened. Their chunks are compared and the top three are returned. Sessions 1 and 4 and documents 2A and 3B are scored once and never opened, so their chunks are never compared." width="820">
  </picture>
</p>

An assistant's memory grows by thousands of messages, and finding the few that matter
means comparing a query embedding with the stored ones. That memory already arrives
grouped: a message belongs to a topic, and a topic to a conversation. HAT keeps the
grouping as a tree of **sessions** (conversations), **documents** (topics within a
session) and **chunks** (one stored embedding each), and every session and document keeps
the mean of the embeddings under it. A query is compared with every session's mean, then
only with the documents of the best few sessions, then only with the chunks of the best few
documents. Recall and build time were measured against an HNSW index and against exact
search, on synthetic data of this shape ([Results](#results)).

## Try it

```bash
pip install arms-hat
```

The package is `arms-hat` and the import is `arms_hat`. Version 0.1.0 on PyPI has one
wheel, for CPython 3.12 on Linux x86-64 (glibc 2.34 or later); anywhere else,
[build it from source](#install-from-source).

This stores 120 vectors in three sessions of four documents each, then asks for the three
nearest to a slightly changed copy of one of them. Random vectors stand in for embeddings,
so no model is needed.

```python
import random

from arms_hat import HatIndex

random.seed(0)
DIMS = 64


def near(center, spread):
    """A vector close to `center`: stands in for a real embedding."""
    return [c + random.gauss(0, spread) for c in center]


index = HatIndex.cosine(DIMS)
where = {}  # id -> where the chunk was stored

for s in range(3):  # three conversations: sessions
    index.new_session()
    for d in range(4):  # four topics in each: documents
        index.new_document()
        topic = [random.gauss(0, 1) for _ in range(DIMS)]
        for c in range(10):  # ten messages per topic: chunks
            vector = near(topic, 0.1)
            where[index.add(vector)] = f"session {s}, document {d}, chunk {c}"
            if (s, d, c) == (1, 2, 7):
                remembered = vector

print(index.stats())
for result in index.near(near(remembered, 0.02), k=3):
    print(f"{result.score:.3f}  {where[result.id]}")
```

Output (Python 3.12, arms-hat 0.1.0):

```text
HatStats(points=120, sessions=3, documents=12, chunks=120)
1.000  session 1, document 2, chunk 7
0.993  session 1, document 2, chunk 0
0.993  session 1, document 2, chunk 9
```

The first result is the chunk the query was made from; the next two are its neighbours in
the same document. `add()` returns an id (a 32-character hex string). HAT stores vectors
and ids only, so the application keeps its own map from id to text, as `where` does here.

## How it works

### The caller declares the tree

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/hat-build-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/hat-build-light.svg" alt="Fourteen chunks added in order. The caller calls new_document after the fifth chunk and new_session after the ninth, so the chunks form three documents, and the first two documents form session 1 while the third starts session 2. Each session and document keeps the mean of the embeddings under it." width="820">
  </picture>
</p>

`add()` puts an embedding into the current document. `new_document()` starts a new
document in the current session, and `new_session()` starts a new session. Nothing is
clustered or learned: the tree is the one these calls describe (`consolidate_full()` is the
exception: it merges a document of fewer than 3 chunks into the smallest other document of
its session). Each session and
document keeps the normalised mean of the embeddings under it, updated on every `add()`.
A document that reaches 50 chunks, or a session that reaches 50 documents, is closed and a
new one opened (`max_children` in `HatConfig`).

### The search keeps the best few at each level

The search scores every session against the query by cosine similarity to its mean and
keeps the best few: the **beam**. It then scores the documents of the kept sessions and
keeps the best few of those, then compares the chunks of the kept documents one by one and
returns the best `k`. The beam is `max(beam_width, k)` wide, with `beam_width` 3 by
default, so asking for 10 results keeps 10 sessions and then 10 documents. A query is
compared with every session, then with at most beam × 50 documents and beam × 50 chunks, so
its cost grows with the number of sessions rather than with the chunks inside them.
The code is `search_tree` in [`src/adapters/index/hat.rs`](https://github.com/Lumi-node/HAT/blob/master/src/adapters/index/hat.rs).

### What it can miss

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/hat-missed-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/hat-missed-light.svg" alt="A query matches one chunk in document B, but the other nine chunks of document B are about something else, so the mean of document B ranks below the mean of document A. Document A is opened and its chunks compared; document B is not opened, and the matching chunk is never compared." width="812">
  </picture>
</p>

The search never looks inside a session or document it did not keep. A chunk unlike the
others in its document barely moves the document's mean, so a query that matches only that
chunk can leave the document outside the beam, and the chunk is never compared. Exact
search would find it. A wider beam (`HatConfig().with_beam_width(n)`) compares more of the
tree, at the cost of time. In the needle tests recorded by
[infinite-context](https://github.com/Lumi-node/infinite-context#results), which uses this
index, one of four planted facts was found in each of two runs over 100,000 messages.

## Results

All measurements come from tests on synthetic vectors generated with the same session,
document and chunk structure that HAT is told about: the case HAT is designed for. Recall
at k is the share of the true k nearest neighbours, found by exact search, that an index
returns.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/recall-at-k-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/recall-at-k-light.svg" alt="Recall at k on 1,000 synthetic points: HAT found all of the true nearest neighbours at every k from 1 to 30; the HNSW index found 76 percent at k = 1, 70.6 percent at k = 10 and 66 percent at k = 30." width="752">
  </picture>
</p>

| k | HAT | HNSW |
|---|---|---|
| 1 | 100% | 76.0% |
| 5 | 100% | 72.0% |
| 10 | 100% | 70.6% |
| 20 | 100% | 68.0% |
| 30 | 100% | 66.0% |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/build-time-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/HAT/master/docs/assets/figures/build-time-light.svg" alt="Time to build each index over the same 1,000 synthetic points: 1.0 ms for exact flat search, 31.4 ms for HAT and 2,095 ms for HNSW, in one run of an unoptimized test build." width="752">
  </picture>
</p>

| Index | Build time | Time per query |
|---|---|---|
| Exact search (flat) | 1.0 ms | not recorded |
| HAT | 31.4 ms | 1.43 ms |
| HNSW | 2,094.5 ms | 0.49 ms |

Both charts and tables: 1,000 points (20 sessions × 5 documents × 10 chunks, 128
dimensions), one run of `cargo test` in the unoptimized test build, on one machine.
HNSW is the Rust crate `hnsw` 0.11. HNSW answered queries about three times faster than
HAT; HAT built its index faster. The beam is at least k wide and this data has 20 sessions,
so at k = 20 and k = 30 HAT kept every session and pruned only at the document level. Source:
[`benchmarks/results/benchmark_results_20260110_181653.txt`](https://github.com/Lumi-node/HAT/blob/master/benchmarks/results/benchmark_results_20260110_181653.txt).

The same tests at other sizes, from the draft paper's table
([`paper/HAT_paper_complete.md`](https://github.com/Lumi-node/HAT/blob/master/paper/HAT_paper_complete.md), Appendix A.1):

| Points | HAT build | HNSW build | HAT recall@10 | HNSW recall@10 |
|---|---|---|---|---|
| 500 | 16 ms | 1.0 s | 100% | 55% |
| 1,000 | 25 ms | 2.0 s | 100% | 44.5% |
| 2,000 | 50 ms | 4.3 s | 100% | 67.5% |
| 5,000 | 127 ms | 11.9 s | 100% | 55% |

The recorded output above contains only the 500-point row (15.5 ms, 1.00 s, 100%, 55.0%).
The two 1,000-point HNSW figures (70.6% and 44.5%) come from different tests in the same
suite; the repository does not record the HNSW settings or the number of queries, so the gap
cannot be explained from it.

`examples/demo_hat_memory.py` stores 2,000 generated chat messages on five topics
(embedded with `all-MiniLM-L6-v2` when sentence-transformers is installed) and asks 100
"Tell me about <topic>" questions. A question counts as answered when at least three of its
five results contain the first word of the topic's name; the paper reports 100% (§4.5 and
Appendix A.4). The generated messages name their topic, so this is an easy test, and the
script's output is not recorded in this repository.

**Not measured:**

- Standard retrieval benchmarks (BEIR, MS MARCO) or real conversation logs.
- Data whose real structure differs from the declared tree, such as a session that changes
  topic or a single odd chunk in a document ([What it can miss](#what-it-can-miss)).
- An HNSW index tuned for recall: its settings are not recorded here, and HNSW recall
  depends on its search width.
- Query time of exact search, optimized (release) builds, and more than 5,000 points.

The test sources behind these runs (`tests/phase31_hat_vs_hnsw.rs` and the others named in
[`benchmarks/README.md`](https://github.com/Lumi-node/HAT/blob/master/benchmarks/README.md))
are not in this repository, so these runs cannot be repeated from a clone, and
`benchmarks/run_all_benchmarks.sh` stops with a message saying so. The recorded output and
the paper's tables are what remain.

## Reference

### Install from source

Rust library (crate `arms-hat`, library name `arms_hat`):

```bash
git clone https://github.com/Lumi-node/HAT
cd HAT
cargo build --release
```

Python bindings, built with [maturin](https://www.maturin.rs/) from the repository root
inside a virtual environment (`pyproject.toml` turns on the `python` feature):

```bash
pip install maturin
maturin develop --release
```

### Using it from Rust

`HatIndex` and `HatConfig` live in `arms_hat::adapters::index`; `add` and `near` come
from the `Near` trait.

```rust
use arms_hat::adapters::index::{HatConfig, HatIndex};
use arms_hat::{Id, Near, Point};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut index = HatIndex::cosine(3).with_config(HatConfig::default().with_beam_width(5));

    index.new_session(); // a new conversation
    index.new_document(); // a new topic inside it
    index.add(Id::now(), &Point::new(vec![1.0, 0.0, 0.0]))?;
    index.add(Id::now(), &Point::new(vec![0.9, 0.1, 0.0]))?;

    index.new_document();
    index.add(Id::now(), &Point::new(vec![0.0, 1.0, 0.0]))?;

    for r in index.near(&Point::new(vec![1.0, 0.05, 0.0]), 2)? {
        println!("{} {:.3}", r.id, r.score);
    }
    index.save_to_file(std::path::Path::new("memory.hat"))?;
    Ok(())
}
```

### Python API

| Call | What it does |
|---|---|
| `HatIndex.cosine(dims)` | A new, empty index using cosine similarity |
| `HatIndex.with_config(dims, config)` | The same, with a `HatConfig` |
| `HatConfig().with_beam_width(n)` | Sessions and documents kept per level (default 3; never fewer than `k`) |
| `HatConfig().with_temporal_weight(w)` | Mix recency into the score: 0 is similarity only (default), 1 is recency only |
| `HatConfig().with_propagation_threshold(t)` | Skip updating a parent's mean when the change is below `t` (default 0: always update) |
| `add(embedding)` | Store a vector in the current document; returns its id |
| `add_with_id(id_hex, embedding)` | The same, with your own 32-character hex id |
| `new_session()`, `new_document()` | Start a new session, or a new document in the current session |
| `near(query, k)` | The `k` best chunks as `SearchResult` objects (`id`, `score`) |
| `near_sessions(query, k)` | The `k` best sessions (`SessionSummary`: `id`, `score`, `chunk_count`, `timestamp_ms`) |
| `near_documents(session_id, query, k)` | The `k` best documents in one session |
| `near_in_document(doc_id, query, k)` | The `k` best chunks in one document |
| `remove(id_hex)` | Remove a chunk; the means above it are not updated |
| `consolidate()` | Recompute every mean from the stored vectors |
| `consolidate_full()` | Recompute means, then merge documents of fewer than 3 chunks into a sibling |
| `stats()`, `len(index)` | Counts of sessions, documents and chunks |
| `save(path)`, `HatIndex.load(path)` | Write the index to a file and read it back |
| `to_bytes()`, `HatIndex.from_bytes(data)` | The same, in memory |

The Rust index also has two alternative ways to score containers, both off by default:
subspace routing and learnable routing weights. The draft paper reports no consistent gain
in recall from either (§4.4).

### Where it may fit

HAT is built for data that arrives with a known hierarchy and whose queries look for items
that resemble their neighbours: assistant and agent memory, session-based retrieval. Other
data with a known hierarchy (repository, file, function; case, filing, paragraph) could be
indexed the same way; that has not been tried. For unstructured collections, static
knowledge bases, or where a missed item is costly, use an established index such as HNSW,
or exact search.

### About the name

The project set out to store a model's attention states for later reuse.
[`src/adapters/attention.rs`](https://github.com/Lumi-node/HAT/blob/master/src/adapters/attention.rs)
defines a serialization format for stored messages with an optional slot for a model's
key/value cache; nothing in this repository loads such a cache into a model. The index
itself stores and compares embeddings.

### Repository layout

```text
src/
  core/            points, ids, similarity and mean functions
  ports/           the Place, Near and Latency traits
  adapters/
    index/         HatIndex (hat.rs), exact FlatIndex, consolidation, persistence,
                   subspace and learnable routing
    storage/       in-memory storage
    attention.rs   serialization format for stored messages
    python.rs      PyO3 bindings
  engine/          Arms: wires storage to an index
python/arms_hat/   Python package (python/tests/ holds its tests)
examples/          demo_hat_memory.py
benchmarks/        run_all_benchmarks.sh, results/ (recorded output)
paper/             draft paper, Markdown and PDF, with its figures
images/            figures used by earlier versions of this page
docs/assets/figures/  the figures on this page and the script that draws them
```

### Paper

A draft paper describes the algorithm and the tests above:
[Markdown](https://github.com/Lumi-node/HAT/blob/master/paper/HAT_paper_complete.md) ·
[PDF](https://github.com/Lumi-node/HAT/blob/master/paper/HAT_Context_Extension_Young_2026.pdf) (59 MB).
It has not been peer-reviewed. The Markdown was corrected in December 2026 to match the
recorded results and the code; the PDF was not, and
[`paper/CORRECTIONS.md`](https://github.com/Lumi-node/HAT/blob/master/paper/CORRECTIONS.md)
lists the statements in it that are wrong.

## Citation

```bibtex
@article{hat2026,
  title={Hierarchical Attention Tree: Extending LLM Context Through Structural Memory},
  author={Young, Lucas and Automate Capture Research},
  year={2026},
  doi={10.5281/zenodo.18263616},
  url={https://github.com/Lumi-node/HAT}
}
```

## License

MIT. See [LICENSE](https://github.com/Lumi-node/HAT/blob/master/LICENSE).
