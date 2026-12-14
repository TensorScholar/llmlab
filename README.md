# llmlab

Analytical LLM serving models (Roofline, MHA/GQA/MLA KV-cache, Kingman queueing, PagedAttention,
RadixPrefixTree, and Prefill/Decode disaggregation) paired with a PostgreSQL 16 durable multi-agent
execution runtime (Tarjan SCC cycle checks, row-locked CAS with fencing tokens, HMAC-SHA256
two-phase idempotency, and `FOR UPDATE SKIP LOCKED` HITL suspension).

Case study: https://muhammad-atashi.pages.dev/work/llmlab · Release: `v0.1.3` (MIT · Python 3.11+ · PostgreSQL 16)

## Verify

```bash
pip install -e ".[dev]"
make verify-part1
# Full PostgreSQL 16 suite (46 tests): docker compose up -d && make verify-book
```

## Measured & Boundaries

- **CPU-only verification (`make verify-part1`):** `mypy --strict llmlab tests` passes across 36
  source files (`0` issues); `pytest` passes `34/34` analytical, serving, graph, envelope, and
  Chapter 10 API-alignment tests without Docker.
- **PostgreSQL 16 integration (`make verify-book`):** Runs `mypy --strict` plus all `46` tests,
  including `CAS_HEAD_SQL` concurrency races, monotonic fencing-token rejection, two-phase crash
  recovery, and `FOR UPDATE SKIP LOCKED` suspension sweeps in CI.
- **Parameterized serving models:** Models `H100_SXM5`, `H200_SXM`, and `B200_SXM` Roofline ridge
  points, `MHA`/`GQA`/`MLA` (`FP16`/`BF16`/`FP8`/`INT8`/`INT4`/`NVFP4`) KV bytes,
  `PagedKVBlockManager`, `RadixPrefixTree`, and NVLink/RDMA P/D migration sizing.
- **Not claimed:** Distributed CUDA kernels, physical GPU silicon counters, or multi-node cluster
  hardware throughput (analytical capacity models only; GPU silicon is not benchmarked in CI).
- **Scope limit:** Power-loss durability depends on underlying OS and PostgreSQL `fsync` semantics;
  Firecracker/gVisor/WASM tool sandboxing is not packaged inside `llmlab/` `v0.1.3`.

## Layout

```text
llmlab/tracing/  # Ch. 1: TraceSpan/TraceGraph critical paths, FourBudgetLedger, five contracts
llmlab/memory/   # Ch. 2: H100/H200/B200 profiles, MHA/GQA/MLA KV-cache, RooflineAnalyzer
llmlab/loadgen/  # Ch. 3: Empirical quantiles, Kingman VUT queueing, open/closed loadgen, sizing
llmlab/serving/  # Ch. 4: PagedAttention, UnifiedTokenScheduler, RadixPrefixTree, P/D sizing
llmlab/durable/  # Ch. 10: Tarjan SCC graph checks, CAS/fencing, HMAC idempotency, HITL, envelopes
sql/ · tests/    # PostgreSQL 16 schema (01_schema.sql) and 9 pytest suites (34 CPU / 46 full DB)
```

License: [MIT](LICENSE) · Reviewer manifest: [docs/reviewer-quickstart.md](docs/reviewer-quickstart.md) · [CITATION.cff](CITATION.cff)
