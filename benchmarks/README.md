# HAT benchmarks

This directory holds the one recorded benchmark run and the script that produced it.

- `results/benchmark_results_20260110_181653.txt`: output of `run_all_benchmarks.sh --quick`
  on 10 January 2026 (rustc 1.92.0, `cargo test` in the unoptimized test profile, one
  machine). It holds the HAT-versus-HNSW test on hierarchical data and one row of the scale
  test, and ends after that test's summary.
- `run_all_benchmarks.sh`: the script. It runs Rust test files that are not in this
  repository (`tests/phase31_hat_vs_hnsw.rs`, `tests/phase32_real_embeddings.rs`,
  `tests/phase33_persistence.rs`, `tests/phase42_attention_state.rs`, and the
  `tests/benchmark_db.rs` helper named in the recorded output), so run from a clone it stops
  with a message. The recorded results cannot be reproduced from this repository.

## Recorded results

From `results/benchmark_results_20260110_181653.txt`. Data: 1,000 synthetic points generated
in a tree of 20 sessions × 5 documents × 10 chunks, 128 dimensions; HAT was given the same
tree. Recall@k is the share of the true k nearest neighbours, found by exact search, that
an index returns.

| k | HAT recall | HNSW recall |
|---|------------|-------------|
| 1 | 100.0% | 76.0% |
| 5 | 100.0% | 72.0% |
| 10 | 100.0% | 70.6% |
| 20 | 100.0% | 68.0% |
| 30 | 100.0% | 66.0% |

| Index | Build time | Time per query |
|-------|------------|----------------|
| Exact search (flat) | 1.0 ms | not recorded |
| HAT | 31.4 ms | 1.43 ms |
| HNSW | 2,094.5 ms | 0.49 ms |

The scale test's recorded row: at 500 points HAT built in 15.48 ms and HNSW in 1.00 s, with
recall@10 of 100.0% and 55.0%.

Conditions:

- One run, in an unoptimized build. Optimized (release) builds were not timed.
- HNSW is the Rust crate `hnsw` 0.11. Its parameters and the number of queries were not
  recorded; HNSW recall depends on its search width.
- The data has exactly the structure HAT is told about, which favours HAT. Data whose
  structure differs from the declared tree was not tested.
- The beam is at least k wide and there are 20 sessions, so at k = 20 and k = 30 HAT kept
  every session.

## What the other tests measured, as reported

These figures come from the January 2026 draft paper
([`../paper/HAT_paper_complete.md`](../paper/HAT_paper_complete.md), Appendix A). Their output
is not recorded here and their sources are not in the repository.

| Test file | What it measured | Reported |
|-----------|------------------|----------|
| `tests/phase31_hat_vs_hnsw.rs` | HAT and HNSW at 500 to 5,000 synthetic points | HAT recall@10 100% at every size; HNSW 44.5% to 67.5% |
| `tests/phase32_real_embeddings.rs` | Recall at 384, 768 and 1,536 dimensions | recall@10 100%; the repository does not show whether real model embeddings were used |
| `tests/phase33_persistence.rs` | Save and load of an index | 328 MB/s to serialize, 101 MB/s to deserialize, recall 100% after loading |
| `tests/phase42_attention_state.rs` | Round trips of the message byte format in `src/adapters/attention.rs` | no result reported |

`examples/demo_hat_memory.py` stores 2,000 generated messages on five topics and asks 100
"Tell me about <topic>" questions; a question counts when at least three of its five results
contain the topic's first word. The messages name their topic, so this is an easy test. The
draft reported 100% and 3.1 ms; the token count it quoted (60,000) is an estimate of 30
tokens per message, and no language model takes part in the score.

## What runs from a clone

The unit tests and doctests:

```bash
cargo test
```

The Python tests and the demo, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install maturin pytest
maturin develop --release
pytest
python examples/demo_hat_memory.py
```

The demo uses sentence-transformers and Ollama when they are installed; without them it
uses hash-based pseudo-embeddings and prints a placeholder reply instead of calling a model.

## Citation

See the citation in the [README](../README.md#citation).
