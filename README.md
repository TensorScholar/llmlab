# llmlab

`llmlab` pairs analytical LLM serving models with a PostgreSQL 16 durable execution runtime for multi-agent workflows. The serving side models Roofline bottlenecks, MHA/GQA/MLA KV-cache memory, Kingman queueing, PagedAttention, RadixPrefixTree, and Prefill/Decode sizing. The runtime side enforces Tarjan SCC cycle checks, row-locked CAS with fencing tokens, HMAC-SHA256 two-phase idempotency, and `FOR UPDATE SKIP LOCKED` human-in-the-loop suspension.

Case study: https://muhammad-atashi.pages.dev/work/llmlab | Release: `v0.1.3` (MIT, Python 3.11+, PostgreSQL 16)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg">
  <img alt="llmlab architecture: Part 1 analytical serving models (Roofline, KV-cache, Kingman queueing, PagedAttention, P/D sizing) paired with Part 3 PostgreSQL 16 durable execution" src="assets/architecture-light.svg" width="880">
</picture>

## Verify

```bash
pip install -e ".[dev]"
make verify-part1
# Full PostgreSQL 16 suite (46 tests): docker compose up -d && make verify-book
```

## Verification & Scope

- **CPU suite (`make verify-part1`):** `mypy --strict llmlab tests` passes across 36 source files (`0` issues). `pytest` passes `34/34` analytical, serving, graph, envelope, and Chapter 10 API-alignment tests without Docker.
- **PostgreSQL 16 suite (`make verify-book`):** Runs `mypy --strict` plus all `46` tests, covering `CAS_HEAD_SQL` concurrency races, monotonic fencing-token rejection, two-phase crash recovery, and `FOR UPDATE SKIP LOCKED` suspension sweeps in CI.
- **Hardware profiles:** Models `H100_SXM5`, `H200_SXM`, and `B200_SXM` Roofline ridge points, `MHA`/`GQA`/`MLA` (`FP16`/`BF16`/`FP8`/`INT8`/`INT4`/`NVFP4`) KV bytes, `PagedKVBlockManager`, `RadixPrefixTree`, and NVLink/RDMA P/D migration sizing.

Scope limits: these are analytical capacity models only. `llmlab` does not include distributed CUDA kernels, physical GPU silicon counters, or multi-node cluster throughput benchmarks in CI. Power-loss durability depends on underlying OS and PostgreSQL `fsync` semantics, and Firecracker/gVisor/WASM tool sandboxing is not packaged inside `llmlab/` `v0.1.3`.

## Layout

```text
llmlab/tracing/  # Ch. 1: TraceSpan/TraceGraph critical paths, FourBudgetLedger, five contracts
llmlab/memory/   # Ch. 2: H100/H200/B200 profiles, MHA/GQA/MLA KV-cache, RooflineAnalyzer
llmlab/loadgen/  # Ch. 3: Empirical quantiles, Kingman VUT queueing, open/closed loadgen, sizing
llmlab/serving/  # Ch. 4: PagedAttention, UnifiedTokenScheduler, RadixPrefixTree, P/D sizing
llmlab/durable/  # Ch. 10: Tarjan SCC graph checks, CAS/fencing, HMAC idempotency, HITL, envelopes
sql/ · tests/    # PostgreSQL 16 schema (01_schema.sql) and 9 pytest suites (34 CPU / 46 full DB)
```

License: [MIT](LICENSE) | Reviewer manifest: [docs/reviewer-quickstart.md](docs/reviewer-quickstart.md) | [CITATION.cff](CITATION.cff)
