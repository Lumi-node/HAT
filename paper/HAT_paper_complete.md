# Hierarchical Attention Tree: Extending LLM Context Through Structural Memory

**Authors**: AI Research Lab
**Date**: January 2026, corrected December 2026
**Status**: Draft v1.1, not peer-reviewed

---

## Correction (December 2026)

The January 2026 draft (v1.0) was checked against the code in this repository and against
the one benchmark output it records, `benchmarks/results/benchmark_results_20260110_181653.txt`.
These statements changed:

1. **"100% recall vs 70% for HNSW"** now carries its conditions: 1,000 synthetic points
   generated in the same tree of 20 sessions × 5 documents × 10 chunks that HAT was given,
   128 dimensions, one run of an unoptimized (debug) test build, against an HNSW index whose
   parameters were not recorded. It says nothing about data whose structure differs from the
   declared tree, or about a tuned HNSW index.
2. **"70x faster index construction"** is withdrawn as a general claim. In the recorded run
   HAT built its index in 31.4 ms and HNSW (Rust crate `hnsw` 0.11) in 2,094.5 ms, a ratio of
   67, in an unoptimized build with unrecorded HNSW settings. No optimized build was timed.
3. **"O(log n) query complexity"** is withdrawn. The search compares the query with every
   session, so its cost grows linearly with the number of sessions (Section 3.2).
4. **"A model with 10K native context achieves 100% recall on 60K+ token conversations with
   3.1 ms latency"** and **"extends the effective context of language models by an order of
   magnitude"** are withdrawn. The script behind them, `examples/demo_hat_memory.py`, scores
   retrieval only: no language model takes part in the score, the token count is an estimate
   of 30 tokens per message, and the memory figure is a formula. Its output is not recorded
   in this repository (Section 4.5).
5. **Attention states.** The draft said HAT stores and returns pre-computed attention states.
   HAT stores embeddings and returns ids and scores. `src/adapters/attention.rs` defines a
   byte format with an optional slot for a key/value cache; nothing in the repository fills
   that slot from a model or loads it into one.
6. **Consolidation.** The "Full (θ): complete rebuild" level runs the same steps as Deep, and
   the layout-optimization step is an empty placeholder (Section 3.4).
7. **Numbers without recorded output** (other scales, embedding sizes, persistence
   throughput, routing variants, sparse propagation, consolidation timings, the end-to-end
   demo) now appear only in Appendix A, labelled as reported by the January draft. The test
   sources that produced them (`tests/phase31_hat_vs_hnsw.rs`, `tests/phase32_real_embeddings.rs`,
   `tests/phase33_persistence.rs`, `tests/phase42_attention_state.rs`) are not in the
   repository, so they cannot be rerun from it.
8. Wording that claimed novelty, priority or optimality ("novel", "first index", "already
   optimal", "functions as an artificial hippocampus") is removed.

The title is kept because the draft is cited under it; no experiment in this repository
measures a language model's use of context. The PDF beside this file is a separate LaTeX
document whose source is not in the repository. It was not rebuilt; `CORRECTIONS.md` lists
the statements in it that are wrong.

---

## Abstract

The Hierarchical Attention Tree (HAT) is a vector index for chat and agent memory. Instead
of learning a structure from the data, as approximate nearest-neighbour indexes such as HNSW
do, it uses a hierarchy the application already knows: sessions contain documents, and
documents contain chunks. Every session and document keeps the mean (centroid) of the
embeddings under it, and a query descends the tree with a beam search: it scores every
session, then the documents of the best few sessions, then the chunks of the best few
documents. The index has no trained parameters.

In one recorded run on 1,000 synthetic 128-dimensional points generated in the same tree of
20 sessions × 5 documents × 10 chunks that HAT was given, HAT returned all of the true 10
nearest neighbours (recall@10 of 100%) and an HNSW index with unrecorded settings returned
70.6%. In the same unoptimized test build HAT built its index in 31.4 ms and HNSW in
2,094.5 ms, and HNSW answered a query in 0.49 ms against HAT's 1.43 ms. No standard
retrieval benchmark, no real conversation log and no data whose structure differs from the
declared tree has been tested.

---

## 1. Introduction

### 1.1 The Context Window Problem

Large language models have a finite context window. A model with a 10K-token context can
only "see" the most recent 10K tokens, losing access to earlier conversation history.
Current approaches include:

- **Longer context models**: expensive to train and run (128K+ context)
- **Summarization**: lossy compression that discards detail
- **Retrieval (RAG)**: find relevant stored text and add it to the prompt, so the model
  processes it again

HAT is an index for the third approach, specialised for conversation and agent memory.

### 1.2 The HAT Approach

General-purpose vector indexes treat the stored vectors as an unstructured set.
Conversation memory arrives grouped:

```
Session (conversation boundary)
  └── Document (topic or turn)
       └── Chunk (individual message)
```

HAT keeps this grouping and uses it to limit how much of the index a query compares,
without any training.

### 1.3 What Was Measured

One benchmark run is recorded in the repository (Section 4). It used synthetic data
generated in the same tree that HAT was given: the case HAT is designed for. Other results
reported by the January draft have no recorded output and are listed in Appendix A.

---

## 2. Background and Motivation

### 2.1 HAT and RAG

| Aspect | RAG over an HNSW index | HAT |
|--------|------------------------|-----|
| **Content type** | Static knowledge (handbooks, catalogs) | Conversation and agent memory |
| **Structure** | Learned from the data (a graph) | Declared by the caller (session, document, chunk) |
| **Returns** | Ids of the nearest stored vectors | Ids of the nearest stored vectors |
| **Use case** | "What does the handbook say about X?" | "Remember when we discussed Y?" |

Both return ids of stored embeddings, and the application maps them to its stored text.
HAT does not return attention states. `src/adapters/attention.rs` defines a byte format for
stored messages with an optional key/value-cache slot; nothing in the repository fills or
uses that slot.

### 2.2 The Hippocampus Analogy

The design borrowed names from human memory:

| Human Memory | HAT Equivalent |
|--------------|----------------|
| Working memory (7±2 items) | Current context window |
| Short-term memory | Recent session containers |
| Long-term episodic | HAT hierarchical storage |
| Memory consolidation (sleep) | HAT consolidation phases |
| Hippocampal indexing | Centroid-based routing |

The analogy named the parts of the design. It is not a claim about how either system works,
and it was not tested.

---

## 3. Algorithm

### 3.1 Data Structure

HAT organizes points into a tree with four levels:

```
Global (root)
  └── Session (conversation boundaries)
       └── Document (topic groupings)
            └── Chunk (leaf nodes with points)
```

Each non-leaf container keeps:
- **Centroid**: the normalised mean of the embeddings under it, updated on every insert
- **Children**: the ids of its child containers
- **Timestamp**: its creation time, used in scoring only when `temporal_weight` is above 0

The caller starts sessions and documents (`new_session()`, `new_document()`); `add()` puts an
embedding into the current document. A document that reaches 50 chunks, or a session that
reaches 50 documents, is closed and a new one opened (`max_children`). The root has no
limit, so the number of sessions grows with the data.

### 3.2 Beam Search Query

```
Algorithm 1: HAT Query
─────────────────────────────────────────────────
Input: query point q, number of results k
Output: k nearest neighbors found by the search

1: b ← max(beam_width, k)          // beam_width = 3 by default
2: beam ← {root}
3: for level ∈ [Session, Document, Chunk] do
4:     candidates ← ∅
5:     for container ∈ beam do
6:         for child ∈ container.children do
7:             score ← cosine(q, child.centroid)
8:             candidates ← candidates ∪ {(child, score)}
9:     beam ← top-b(candidates)
10: return top-k(beam)
```

**Cost.** A query computes one similarity per session (S sessions), then about m·b at the
document level and m·b at the chunk level, where m is `max_children` (50 by default), each
in O(d) for d dimensions: O(d·(S + 2·m·b)) in all. The cost is linear in the number of
sessions, not O(log n); with sessions of bounded size, S grows linearly with the number of
points. It is smaller than exact search when there are many large sessions.

Like any beam search, it never looks inside a session or document it did not keep. A chunk
unlike the rest of its document barely moves that document's centroid, so a query that
matches only that chunk can leave the document outside the beam (Section 7.3).

### 3.3 Sparse Centroid Propagation

To skip some ancestor updates on insertion:

```
Algorithm 2: Sparse Propagation
─────────────────────────────────────────────────
Input: new point p, container c, threshold τ

1: δ ← update_centroid(c, p)
2: ancestor ← c.parent
3: while ancestor ≠ null and δ > τ do
4:     δ ← update_centroid(ancestor, p)
5:     ancestor ← ancestor.parent
```

The threshold τ (`propagation_threshold`) is 0 by default, so every insert updates the
document, session and root centroids. The draft reported an insertion speed-up with τ > 0
(Appendix A.5).

### 3.4 Consolidation Phases

Consolidation recomputes centroids from the stored vectors and tidies the tree. The levels
were named after sleep stages:

| Level | What the code does |
|-------|--------------------|
| Light (α) | Recompute every document, session and root centroid |
| Medium (β) | Light, then merge each document of fewer than 3 chunks with the smallest other document of its session, and split documents of more than 100 chunks (not reached with the default limit of 50) |
| Deep (δ) | Medium, then remove empty sessions and documents; the layout-optimization step is an empty placeholder |
| Full (θ) | The same steps as Deep |

Consolidation runs in steps (`consolidation_tick`), so a caller can interleave queries
between steps; it does not run concurrently with queries. The Python `consolidate()` and
`consolidate_full()` run Light and Full to completion. The draft's per-level timings are in
Appendix A.5.

---

## 4. Experiments

One benchmark output is recorded in the repository:
`benchmarks/results/benchmark_results_20260110_181653.txt` (10 January 2026,
`run_all_benchmarks.sh --quick`, rustc 1.92.0, `cargo test` in the unoptimized test
profile, one machine). It holds the HAT-versus-HNSW test of Section 4.1 and one row of the
scale test, and ends after that test's summary. Every other number reported by the
January draft is in Appendix A. The test sources are not in the repository.

### 4.1 HAT vs HNSW: Hierarchical Synthetic Data

**Setup**: 1,000 points = 20 sessions × 5 documents × 10 chunks, 128 dimensions, generated
by the test in that tree. The same tree was given to HAT. Recall@k is the share of the true
k nearest neighbours, found by exact search, that an index returns.

| Metric | HAT | HNSW |
|--------|-----|------|
| Recall@1 | 100.0% | 76.0% |
| Recall@5 | 100.0% | 72.0% |
| Recall@10 | 100.0% | 70.6% |
| Recall@20 | 100.0% | 68.0% |
| Recall@30 | 100.0% | 66.0% |
| Build time | 31.4 ms | 2,094.5 ms |
| Query time | 1.43 ms | 0.49 ms |

Exact (flat) search built in 1.0 ms; its query time was not recorded.

Conditions that limit what this shows:

- One run, in an unoptimized build. Build and query times in an optimized build were not
  measured and may change by large and different factors for the two indexes.
- HNSW is the Rust crate `hnsw` 0.11. Its parameters and the number of queries were not
  recorded. HNSW recall depends on its search width, so a tuned index may do better.
- The data was generated in the tree HAT was given, which favours HAT.
- The beam is at least k wide and the data has 20 sessions, so at k = 20 and k = 30 HAT
  kept every session and pruned only at the document level.

### 4.2 Scale

The recorded output has one row of the scale test: at 500 points HAT built in 15.48 ms and
HNSW in 1.00 s, with recall@10 of 100.0% and 55.0%. The rows for 1,000, 2,000 and 5,000
points are in Appendix A.1. At 1,000 points that table gives HNSW 44.5%, where Section 4.1
gives 70.6%; the two come from different tests, and the repository does not record why they
differ.

### 4.3 Embedding Dimensions

The draft reported recall@10 of 100% with 384, 768 and 1,536 dimensions (Appendix A.2). The
repository does not show whether those vectors came from the named embedding models or were
synthetic vectors of the same size.

### 4.4 Routing Variants

The index implements two alternatives to plain centroid scoring, both off by default:
subspace routing (each container also keeps principal directions of the points under it)
and learnable routing weights (per-dimension weights adjusted from feedback). The draft
reported that neither improved recall in its tests (Appendix A.5). Their conditions and
output are not recorded.

### 4.5 End-to-End Demo

`examples/demo_hat_memory.py` generates conversations on five topics (quantum computing,
machine learning, cooking recipes, travel planning, personal finance) and stores every
message in HAT, embedded with `all-MiniLM-L6-v2` when sentence-transformers is installed
and with hash-based pseudo-embeddings otherwise. Its scale test stores 2,000 messages (20
sessions × 50 exchanges) and asks 100 questions of the form "Tell me about <topic>". A
question counts as answered when at least three of its five results contain the topic's
first word. The generated messages name their topic, so this is an easy test.

The demo also passes three example questions and the retrieved messages to `gemma3:1b`
through Ollama, if installed, and prints the replies; the replies are not scored. Its token
count is an estimate (30 tokens per message), its latency includes embedding the query, and
its memory figure is a formula (messages × dimensions × 4 bytes + 100 bytes per message).
The draft reported 100% and 3.1 ms (Appendix A.4); the script's output is not recorded in
this repository.

---

## 5. Implementation

### 5.1 System Architecture

HAT is implemented in Rust with Python bindings via PyO3:

```
┌─────────────────────────────────────────────────────────────┐
│                      ARMS-HAT                                │
├─────────────────────────────────────────────────────────────┤
│  Core (Rust)                                                 │
│  ├── HatIndex: the index (src/adapters/index/hat.rs)        │
│  ├── FlatIndex: exact search                                │
│  ├── Consolidation: centroid recomputation and merging      │
│  ├── Persistence: binary serialization                      │
│  └── attention.rs: byte format for stored messages          │
├─────────────────────────────────────────────────────────────┤
│  Python Bindings (PyO3, feature "python")                    │
│  └── HatIndex, HatConfig, SearchResult, SessionSummary,     │
│      DocumentSummary, HatStats                               │
└─────────────────────────────────────────────────────────────┘
```

### 5.2 Persistence Format

| Component | Description |
|-----------|-------------|
| Header | Magic bytes, version, dimensionality |
| Containers | ID, level, parent, children, centroid |
| Active state | Current session/document IDs |

The format stores each chunk's vector twice, as its centroid and as its running sum, so a
saved index is a little more than twice the size of the raw vectors. The draft's
throughput figures are in Appendix A.3.

### 5.3 Python API

```python
from arms_hat import HatIndex

index = HatIndex.cosine(4)

index.new_session()                      # a conversation
index.new_document()                     # a topic inside it
first = index.add([1.0, 0.0, 0.0, 0.0])  # returns a 32-character hex id
index.add([0.9, 0.1, 0.0, 0.0])

results = index.near([1.0, 0.05, 0.0, 0.0], k=2)
print(results[0].id == first)            # True

index.save("memory.hat")
loaded = HatIndex.load("memory.hat")
print(len(loaded))                       # 2
```

---

## 6. Related Work

### 6.1 Approximate Nearest Neighbor

- **HNSW** (Malkov & Yashunin, 2018): Navigable small-world graphs
- **Annoy** (Spotify): Random projection trees
- **FAISS** (Facebook): GPU-accelerated, IVF + PQ

**Key difference**: these methods build their structure (a graph, trees or clusters) from
the data. HAT takes it from the caller.

### 6.2 Memory-Augmented Neural Networks

- Neural Turing Machines (Graves et al., 2014)
- Memory Networks (Weston et al., 2015)
- Differentiable Neural Computer (Graves et al., 2016)

**Key difference**: these are trained with the model. HAT is an index outside the model
with no trained parameters (learnable routing is off by default).

### 6.3 RAG Systems

- RAG (Lewis et al., 2020): Retrieval-augmented generation
- RETRO (Borgeaud et al., 2022): Retrieval-enhanced transformers
- Atlas (Izacard et al., 2022): Few-shot learning with retrieval

**Key difference**: HAT is a retrieval index that such a system could use. It has not been
evaluated inside a scored RAG or long-context task.

---

## 7. Discussion

### 7.1 What the Results Show

On data generated in the tree HAT was given, HAT found all of the true nearest neighbours
in the recorded run. That is the case HAT is designed for: it shows that the search behaves
as intended there. It does not show that HAT is more accurate than HNSW in general, because
the HNSW index was not tuned and its settings were not recorded, and no other kind of data
was tested. The reported routing variants did not improve recall in the draft's tests; that
is not evidence that the plain centroid design is optimal.

### 7.2 Practical Properties

HAT has no trained parameters, and its search uses no random numbers: with the default
`temporal_weight` of 0, the same tree and query give the same results. It needs the caller
to declare sessions and documents; HNSW does not.

### 7.3 Limitations

1. **Hierarchy assumption**: the caller must declare sessions and documents. If the declared
   groups do not match the data (a session that changes topic, a chunk unlike the rest of its
   document), the beam can skip the session or document that holds the best match, and that
   chunk is never compared. Exact search would find it. This case was not measured.
2. **Query cost** grows linearly with the number of sessions (Section 3.2).
3. **Evidence**: one recorded run, on synthetic data built in the declared tree, in an
   unoptimized build, against an HNSW index with unrecorded settings, at no more than 1,000
   points. The draft's other figures have no recorded output.
4. **Memory**: each chunk's vector is held twice (the point and its running sum), and each
   session and document allocates a zero-filled buffer of d(d+1)/2 floats for subspace
   routing even when that routing is off (about 4.7 MB per container at 1,536 dimensions).
   How much of it becomes resident memory depends on the allocator and was not measured.
5. **Removal**: `remove()` deletes a chunk but does not update the centroids above it until
   consolidation.
6. **No model integration** is evaluated: the key/value-cache slot in `attention.rs` is
   unused.

### 7.4 Future Work

1. Evaluate on standard retrieval benchmarks (BEIR, MS MARCO) and real conversation logs,
   and on data whose structure differs from the declared tree
2. Compare with a tuned HNSW index in an optimized build, and record every output
3. Allocate the subspace buffers only when subspace routing is on
4. **Memory-mapped persistence**: for indexes >1GB
5. **Distributed HAT**: sharding across multiple nodes
6. **Multi-modal support**: images, audio alongside text

---

## 8. Conclusion

HAT is a vector index that uses a session > document > chunk hierarchy declared by the
application and searches it level by level with a beam. In one recorded run on synthetic
data generated in that hierarchy it found all of the true nearest neighbours where an
untuned HNSW index found 66% to 76% (k from 1 to 30), and it built its index faster in an
unoptimized build. Whether this holds on real conversation data, on data that does not
follow the declared hierarchy, against a tuned HNSW index or at larger scale has not been
tested, and no experiment here measures a language model's use of retrieved context.

---

## References

1. Malkov, Y. A., & Yashunin, D. A. (2018). Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs. IEEE TPAMI.

2. Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS.

3. Graves, A., Wayne, G., & Danihelka, I. (2014). Neural turing machines. arXiv.

4. Weston, J., Chopra, S., & Bordes, A. (2015). Memory networks. ICLR.

5. Borgeaud, S., et al. (2022). Improving language models by retrieving from trillions of tokens. ICML.

---

## Appendix A: Reported by the January 2026 Draft Without Recorded Output

The numbers in this appendix come from the January 2026 draft. The runs that produced them
are not recorded in the repository and their test sources are not in it, so they cannot be
checked or rerun from the repository. Conditions are given where the draft or the code
states them.

### A.1 Phase 3.1: HAT vs HNSW at Other Scales

Synthetic hierarchical data; dimensions, HNSW settings and number of queries not recorded;
unoptimized test build. The 500-point row matches the recorded output (Section 4.2).

| Scale | HAT Build | HNSW Build | HAT R@10 | HNSW R@10 |
|-------|-----------|------------|----------|-----------|
| 500 | 16ms | 1.0s | 100% | 55% |
| 1000 | 25ms | 2.0s | 100% | 44.5% |
| 2000 | 50ms | 4.3s | 100% | 67.5% |
| 5000 | 127ms | 11.9s | 100% | 55% |

### A.2 Phase 3.2: Embedding Dimensions

The draft named the models `all-MiniLM-L6-v2` (384), BERT-base (768) and OpenAI ada-002
(1,536); the repository does not show whether their vectors or synthetic vectors of the
same size were used.

| Dimension | Points | Build Time | Query Time | Recall@10 |
|-----------|--------|------------|------------|-----------|
| 384 | 1000 | 45ms | 2.1ms | 100% |
| 768 | 1000 | 52ms | 2.8ms | 100% |
| 1536 | 500 | 89ms | 3.5ms | 100% |

### A.3 Phase 3.3: Persistence

The draft reported serialization at 328 MB/s, deserialization at 101 MB/s, and files about
110% larger than the raw embeddings, which agrees with the format storing each chunk's
vector twice (Section 5.2).

| Points | Dims | Serialize | Deserialize | Size | Recall |
|--------|------|-----------|-------------|------|--------|
| 100 | 128 | 342μs | 1.3ms | 112KB | 100% |
| 5000 | 256 | 33ms | 106ms | 10.75MB | 100% |
| 500 | 1536 | - | - | 6.32MB | 100% |

### A.4 Phase 4.3: End-to-End Demo

From `examples/demo_hat_memory.py` (Section 4.5). Tokens are estimated at 30 per message;
"Context %" is 10,000 divided by that estimate; "Recall" is the share of 100 "Tell me about
<topic>" questions with at least three of five results containing the topic's first word;
latency includes embedding the query; memory is the formula in Section 4.5, not a
measurement. No language model takes part in these numbers.

| Messages | Tokens | Context % | Recall | Latency | Memory |
|----------|--------|-----------|--------|---------|--------|
| 1000 | 30K | 33% | 100% | 1.7ms | 1.6MB |
| 2000 | 60K | 17% | 100% | 3.1ms | 3.3MB |

### A.5 Other Figures

- **Sparse propagation** (Section 3.3): a 1.3–1.7× insertion speed-up with τ > 0 and
  negligible recall impact; τ and the data were not recorded.
- **Consolidation** (Section 3.4): 9 ms per 1,000 points for Light, Medium and Deep, and
  10 ms for Full.
- **Subspace routing** (Section 4.4): recall 8.7% lower and latency 11.8% higher than plain
  centroids.
- **Learnable routing weights** (Section 4.4): recall from 2% lower to 4% higher, latency
  about the same.

---

## Appendix B: Code Availability

- Rust library: crate `arms-hat` (library name `arms_hat`)
- Python bindings: `pip install arms-hat` (import name `arms_hat`)
- Demo: `examples/demo_hat_memory.py`

The benchmark tests named in Section 4 and Appendix A are not in this repository, so the
`cargo test --test phase31_hat_vs_hnsw` commands of the January draft do not run from a
clone. The unit tests, doctests and Python tests do, from the repository root inside a
virtual environment:

```bash
cargo test
pip install maturin pytest
maturin develop --release
pytest
python examples/demo_hat_memory.py
```

The demo uses sentence-transformers and Ollama when they are installed; without them it
uses hash-based pseudo-embeddings and prints a placeholder reply instead of calling a model.
