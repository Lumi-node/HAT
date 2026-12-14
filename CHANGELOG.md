# Changelog

## 0.1.2 (December 2026)

### Fixed

- The package description on crates.io and PyPI claimed "100% recall at 70x faster build
  times than HNSW" and "a new database paradigm". It now says what the index does and that
  it is a research prototype measured on synthetic data only.
- The repository, homepage and documentation links pointed at a GitHub organisation and a
  website that do not exist. They now point at github.com/Lumi-node/HAT and, for the crate,
  docs.rs.
- `cargo test` failed: six doctests imported the crate under its old name, `arms`.
- The crate documentation described an NVMe storage adapter, an HNSW index adapter,
  retrieval of attention states and O(log n) queries, none of which the code has. It now
  describes `HatIndex` as it works.
- `arms_hat.__version__` was hard-coded as 0.1.0; it now comes from the compiled extension.

### Changed

- The Python extension is built against the stable ABI (abi3): one wheel per platform
  serves CPython 3.8 and later. Version 0.1.0 had a single wheel, for CPython 3.12 on
  Linux x86-64.
- The crate no longer includes the README figures, the figure scripts, the Python demo or
  `pyproject.toml`.
- The draft paper (`paper/HAT_paper_complete.md`) is corrected to the recorded results and
  the code, with a dated correction note; `paper/CORRECTIONS.md` lists the wrong statements
  in the PDF.
- `examples/demo_hat_memory.py` reports what it measures instead of "recall accuracy on N
  tokens", and `benchmarks/run_all_benchmarks.sh` stops with a message because the
  benchmark test sources are not in the repository.

### Added

- Continuous integration: build, tests (including the README's Rust and Python examples),
  clippy, crate packaging, and the Python tests on CPython 3.8, 3.12 and 3.14.
- A release workflow that builds the sdist and wheels for Linux (x86-64, aarch64), macOS
  (x86-64, arm64) and Windows (x64) and publishes them to PyPI by Trusted Publishing.

### Removed

- 954 files of build output under `src/target/` that had been committed.

## 0.1.1 (tag only)

README and package-metadata changes after 0.1.0; no code changes. Not published to
crates.io or PyPI.

## 0.1.0 (January 2026)

First release on crates.io and PyPI.
