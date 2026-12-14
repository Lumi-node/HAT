# Corrections to HAT_Context_Extension_Young_2026.pdf (December 2026)

`HAT_Context_Extension_Young_2026.pdf` (13 pages) was compiled with pdfTeX 1.40.25 on
11 January 2026 from a LaTeX source that is not in this repository. It is not a rendering
of `HAT_paper_complete.md`: it adds a table of 10,000 to 500,000 points, the "15M+ tokens"
and "1,500× context extension" claims, and ten raster figures (the files in `../images/`).
Without its source it cannot be rebuilt faithfully, so it is left unchanged and this file
lists the statements in it that the repository does not support or that the code
contradicts. The corrected text is `HAT_paper_complete.md` (v1.1), whose "Correction
(December 2026)" section explains each change.

The only recorded benchmark output is `../benchmarks/results/benchmark_results_20260110_181653.txt`:
one run of an unoptimized (debug) test build on 1,000 synthetic 128-dimensional points
generated in the same tree of 20 sessions × 5 documents × 10 chunks that HAT was given,
against the Rust crate `hnsw` 0.11 with unrecorded parameters.

## Statements that are wrong or unsupported

| Where in the PDF | Statement | What the repository shows |
|---|---|---|
| Abstract; Section 8 | HAT "extends the effective context of language models by three orders of magnitude" | No experiment measures a language model's use of context. |
| Abstract; Section 1.3; Section 8, finding 4; Figure 10 | "A model with 10K native context achieves 100% recall on 15M+ token conversation histories … with sub-6ms query latency", "a 1,500× context extension", "validated by benchmarks at scale with production-grade 1536-dimensional embeddings" | No run at 500,000 points, at 15M tokens or with 1,536-dimensional production embeddings is recorded, and no test for it is in the repository. No language model takes part in any recorded score. |
| Abstract; Section 1.2; Section 3.2; Figures 1 and 4 | "O(log n) query complexity"; "O(b · d · c) = O(log n) when balanced" | The search compares the query with every session, then with up to `max_children` × beam documents and chunks. Its cost grows linearly with the number of sessions. The beam is `max(beam_width, k)`, not `beam_width`. |
| Abstract (1); Section 1.3, contribution 2; Section 8, finding 1; Table 4; Figure 6 | "100% recall vs 70% for HNSW on hierarchically-structured data"; "PERFECT RECALL"; "HNSW loses 30% of relevant results" | Recorded for one run on synthetic data built in HAT's own tree shape, in a debug build, against an HNSW index whose settings were not recorded. It does not show how either index does on other data or against a tuned HNSW. |
| Abstract (2); Section 1.3, contribution 3; Table 4; Section 8, finding 2; Figures 7 and 10 | "70× faster index construction than HNSW"; "Over two orders of magnitude improvement" | One debug-build run: HAT 31.4 ms, HNSW 2,094.5 ms, a ratio of 67, which is less than two orders of magnitude. No optimized build was timed, and the HNSW settings were not recorded, so there is no general build-time result. Table 4's "30ms" is 31.4 ms in the record. |
| Abstract (3); Section 1.3, contribution 4; Sections 4.4 and 7.1; Section 8, finding 3 | Neither subspace routing nor learnable weights improve on centroids; "Empirical validation that simple centroids outperform geometric sophistication"; "HAT's simple design is already optimal" | The −8.7% / +11.8% and −2% to +4% figures have no recorded output or test source in the repository. They do not establish optimality. |
| Abstract | "deterministic behavior" | The search uses no random numbers, but results depend on the time of the query when `temporal_weight` is above 0. |
| Section 1.3, contribution 1 | "First index structure to exploit known AI workload hierarchy" | Not supported; removed. |
| Section 1.3, contribution 5; Section 4.5; Table 7; Figure 9 | "End-to-end integration demonstrated with real LLM"; "HAT recall 100%"; "Retrieval latency 3.1ms"; "Memory usage 3.3 MB"; "The LLM correctly answers questions about 'past' conversations"; "Total retrieval overhead ~6ms"; "6x context extension with 100% recall" | `examples/demo_hat_memory.py` scores retrieval only: a "Tell me about <topic>" question counts when at least 3 of its 5 results contain the topic's first word, on generated messages that name their topic. Tokens are estimated at 30 per message, memory is a formula, latency includes embedding the query, and the LLM's replies are printed, not scored. The script's output is not recorded. |
| Table 1 and Section 2.1; Figure 2; Section 6 | HAT "Returns attention states (pre-computed)"; "retrievable compute"; "HAT can store pre-computed attention states" | HAT stores embeddings and returns ids and scores. `src/adapters/attention.rs` defines a byte format with an optional key/value-cache slot; nothing fills it from a model or loads it into one. |
| Figure 2 | HAT "Deterministic: Yes (exact for hierarchy)" | HAT's search is approximate: it can miss a chunk that exact search finds (README, "What it can miss"). |
| Section 3.3 | "Result: 1.3-1.7× insertion speedup with negligible recall impact" | No recorded output. The threshold is 0 by default, so the feature is off unless set. |
| Table 3; Figure 5 | Consolidation timings (9–10 ms per 1K points); "Full (θ): Complete rebuild"; "No query interruption during consolidation" | Timings have no recorded output. Full runs the same steps as Deep; the layout step is an empty placeholder. Consolidation runs in steps between which a caller may query; it does not run concurrently with queries. |
| Table 4 | "Key finding: The query latency advantage of HNSW is meaningless at 70% recall" | Opinion resting on an untuned HNSW baseline; removed. |
| Section 4.2; Table 5; Figure 8 | 10,000 to 500,000 points at 1,536 dimensions, build 165 ms to 17 s, query 0.68 to 5.84 ms, recall 100% at every size | No source in the repository. The Markdown draft's scale table covers 500 to 5,000 points instead. |
| Section 4.3; Table 6 | Recall 100% with all-MiniLM-L6-v2, BERT-base and OpenAI ada-002 | No recorded output; the repository does not show whether vectors from these models or synthetic vectors of the same size were used. |
| Section 5 | Serialize 328 MB/s, deserialize 101 MB/s | No recorded output. (The ~110% size overhead agrees with the format, which stores each chunk's vector twice.) |
| Section 7.2, limitation 2 | "~110% overhead for centroids" | In memory each chunk's vector is held twice, and every session and document also allocates a zero-filled buffer of d(d+1)/2 floats for subspace routing even when it is off. |
| Section 7.3 | "superior performance on hierarchical data"; a "new class of structural vector databases" | Superior performance is not established (see above). |
| Figure 10 | "Summary of Experimental Results: Validated at 500K points" | Mixes the 1,000-point debug-build recall and build times with the unsourced 500,000-point query latency in one table. |
| Appendix B | The implementation is "available upon request" by email; the codebase "includes … all benchmarks from this paper" | The code is public at github.com/Lumi-node/HAT and published as `arms-hat` on crates.io and PyPI. The benchmark test sources are not in it. |

## Other files in this directory

`figures/` holds charts that neither paper uses. `fig3_latency_scale`, `fig5_memory_breakdown`
and `fig7_embedding_dims` plot values that have no recorded source in the repository.
`fig4_architecture` labels the search "O(log n)", which is wrong (see above). `fig1_recall_comparison`,
`fig2_build_time` and `fig6_recall_by_k` plot the recorded 1,000-point run; `fig2_build_time`
labels the ratio "67x faster" without saying it was an unoptimized build.
