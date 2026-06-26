# Tokenomics Lab

Tokenomics Lab is a self-contained AI data platform that demonstrates one thesis:
**the data platform layer, not the model, drives the value you get per token and the
cost you pay per token.**

It runs an identical workload through two **AI data pipelines** that wrap the *same*
language model, tokenizer, and dataset — so the only thing that differs between them is
the data platform layer:

- **Naive_Pipeline (Path A)** — a naive data pipeline: a realistic first-implementation
  baseline with fixed-size chunking, top-k = 5, no reranking, no cache, and no governance
  on context assembly.
- **Optimized_Pipeline (Path B)** — an engineered data pipeline: cleaning, deduplication,
  contextual semantic chunking, metadata pre-filtering, reranking, embedding + answer
  caching, and governance.

Because the AI data pipeline is the only variable that changes, every measured difference
in cost-per-token, value-per-token, accuracy, hallucination, and token growth is
attributable to the data platform — not the model.

## Headline result

A representative run on the real model (Anthropic Claude Sonnet 4.6) with real semantic
retrieval (Amazon Titan Text Embeddings v2) over the public-domain corpus, on the full
ten-question default workload — which exercises all four platform effects in a single
run, with faithfulness scored by an independent LLM judge (Claude Haiku 4.5):

| Metric | Naive_Pipeline | Optimized_Pipeline |
|---|---|---|
| Accuracy | 10/10 | 10/10 |
| Hallucination rate (LLM-judged) | 0% | 0% |
| Cache hit rate | 0% | **20%** |
| Governance blocks | 0 | **2** |
| Cost per correct answer | $0.0018 | **$0.0008** (~56% lower) |
| Aggregate tokens | 3,828 | **1,387** (~64% fewer) |

Same model, same questions, same corpus — **equal quality** (10/10 accuracy and 0%
hallucination on both, the latter graded by a separate judge model against each
pipeline's retrieved context) — the Optimized pipeline delivers it with roughly **56%
lower cost per correct answer** and **64% fewer tokens**, purely from data-platform work
(cleaning, deduplication, contextual semantic chunking, reranking, bounded context). In
the same run its answer cache serves the two repeated questions (20% hit rate) and its
governance check excludes the `restricted` "poisoned" record every time it surfaces as a
candidate (2 governance blocks, across the two France-area queries), whereas the Naive
pipeline pulls that record straight into its prompt. The judge's own tokens are excluded
from the cost figures; retrieval embedding spend is negligible (~$0.00002 per pipeline at
the Titan rate). Reproduce with:

```
python -m tokenomics_lab --llm bedrock --embeddings bedrock --region us-east-1 \
    --faithfulness llm --per-query
```

These are real numbers, not tuned. Caveat: it is a single run and both the answer model
and the judge are nondeterministic, so exact figures vary run to run (the offline Mock
path is the deterministic one); the token-efficiency gap is consistently large. The
faithfulness tie is the point: equal quality at far lower cost. (An earlier run flagged
one Optimized answer as unfaithful — traced to semantic chunks that had been split away
from their subject; fixing the chunker to keep each chunk self-contained, a real
retrieval improvement, resolved it.)

### What the workload exercises

The default workload is built to surface all four platform effects in one run:

- **Token/cost efficiency** — semantic chunking + dedup + rerank shrink the context.
- **Cache** — two questions are asked twice; the Optimized answer cache serves the
  repeats with no new model call (cache hit rate > 0), while Naive always misses.
- **Governance** — the corpus includes one `restricted` record with a deliberately
  wrong value for France's area (unverified "poisoned" data). The Optimized pipeline's
  policy check excludes it from model context (governance blocks > 0); the Naive
  pipeline applies no governance and can let it into the prompt.
- **Accuracy** — because governance keeps the poisoned record out of Optimized's
  context, Optimized answers from trusted sources while Naive can be misled — so
  governance directly protects answer quality. (This one is probabilistic: a strong
  model sometimes ignores the bad context anyway.)

Even on the offline Mock path the cache hit rate (~20% for Optimized) and governance
block count (Optimized excludes the restricted record; Naive does not) are visible and
deterministic; only the accuracy/cost columns need the real model.

## Requirements

- Python 3.10+ (the import-boundary tests use `sys.stdlib_module_names`).
- **No third-party packages** are required for the default (Mock) path — standard
  library only.
- The Bedrock path additionally requires `boto3` plus AWS credentials (see below).

## Quick start (offline, zero dependencies)

Run everything from the project root (the directory containing this README):

```
python -m tokenomics_lab
```

This prints a side-by-side terminal Metrics_Report comparing the two data pipelines using
the offline, deterministic **Mock_LLM**. No network access, no installs.

Render a single self-contained HTML report instead:

```
python -m tokenomics_lab --format html --html-out report.html
```

The HTML embeds all styling and charts inline — no external scripts, stylesheets, or
network resources — so it opens anywhere.

### Useful flags

| Flag | Description | Default |
|---|---|---|
| `--llm` | LLM implementation: `mock` or `bedrock` | `mock` |
| `--embeddings` | Retrieval embeddings: `mock` (offline std-lib) or `bedrock` (real Amazon Titan semantic embeddings) | `mock` |
| `--model-id` | Model id override (Bedrock only; ignored by Mock) | Claude Sonnet 4.6 |
| `--region` | AWS region for Bedrock (ignored by Mock) | resolved from AWS config |
| `--groundedness-threshold` | Fraction (0.0–1.0) of an answer's words that must be supported by the query's retrieved context to count as grounded (lexical mode only) | `0.6` |
| `--faithfulness` | How groundedness is scored: `claim` (deterministic, labeled fact present in retrieved context), `lexical` (word-overlap, uses `--groundedness-threshold`), or `llm` (opt-in LLM-as-judge, Bedrock; judge tokens excluded from cost) | `claim` |
| `--judge-model-id` | Judge model id when `--faithfulness llm` (use a small model distinct from the one under test; not metered) | Claude Haiku 4.5 |
| `--currency` | Currency label for cost values | `USD` |
| `--input-price` | Price per input token | $3.00 / 1M tokens (Claude Sonnet rate) |
| `--output-price` | Price per output token | $15.00 / 1M tokens (Claude Sonnet rate) |
| `--format` | `terminal` or `html` | `terminal` |
| `--html-out` | File path to write when `--format html` | stdout |

Run `python -m tokenomics_lab --help` for the authoritative list.

## Running against a real model (AWS Bedrock)

The Mock path proves the platform mechanics offline. The **Bedrock path** makes the
quality metrics (accuracy, groundedness, hallucination, cost per correct answer)
credible against a real model using ground-truth token usage.

1. Install the AWS SDK (the only third-party dependency, confined to the
   `Bedrock_LLM` module):

   ```
   pip install boto3
   ```

2. Provide AWS credentials and a region via the standard AWS chain — for example
   `aws configure`, or environment variables (`AWS_REGION` / `AWS_DEFAULT_REGION`
   plus credentials).

3. Enable model access in the AWS Bedrock console for the model you intend to use.
   The default is **Anthropic Claude Sonnet 4.6**, invoked through its cross-region
   inference profile (`us.anthropic.claude-sonnet-4-6`). Bedrock's Claude models are
   called through an inference profile, not the bare on-demand model id.

4. Run:

   ```
   python -m tokenomics_lab --llm bedrock --region us-east-1
   ```

   For a *realistic* comparison, also enable real semantic retrieval embeddings
   (Amazon Titan) — otherwise retrieval uses the offline std-lib hashing
   embedder, which has no semantic signal and makes retrieval essentially
   random:

   ```
   python -m tokenomics_lab --llm bedrock --embeddings bedrock --region us-east-1 --per-query
   ```

   Override the model if your region needs a different id or an inference-profile ARN:

   ```
   python -m tokenomics_lab --llm bedrock --region us-east-1 --model-id <model-id-or-arn>
   ```

Bedrock calls enforce a 30-second timeout; on timeout or failure the platform returns
a typed model-call error and records no token counts for that call, rather than
crashing.

## What to confirm

**On the default Mock run**, you are validating *platform mechanics*, not answer
quality:

- Both pipelines execute and a complete side-by-side report is produced.
- Token usage is metered per model call and attributed to one pipeline + one query.
- The run is deterministic — repeating it yields byte-identical output.

The evaluation corpus is real public-domain text — excerpts from the 1990 CIA World
Factbook (via Project Gutenberg eBook #14), vendored statically so the run stays
offline. It deliberately includes naturally occurring noise (near-duplicate French
overseas-possession entries) that the Optimized pipeline's rerank and pre-filter handle
but the Naive pipeline does not — which is why Optimized shows a markedly lower
aggregate token count even on the Mock path.

Note: Mock_LLM emits deterministic placeholder text that never matches the golden
answers, so you will see **hallucination rate 100%** and **cost per correct answer
"undefined"** (zero correct answers) on *both* pipelines. That is expected — the mock
proves plumbing and token economics, not quality.

**On the Bedrock run**, the quality metrics become meaningful. Look for the thesis:
the Optimized_Pipeline should show **lower cost per correct answer** and **fewer
hallucinations** than the Naive_Pipeline, with the data platform layer as the only
changed variable.

The evaluation corpus deliberately includes noise — near-duplicate records, competing
distractor facts that share question keywords, and long rambling passages. This is what
lets the comparison separate: the Naive_Pipeline (no dedup, no rerank, blind top-5)
pulls that noise into its prompts, while the Optimized_Pipeline deduplicates and reranks
it away. You can see this even on the Mock path in the aggregate token counts (Optimized
< Naive).

Groundedness (the hallucination metric) is a **faithfulness check against each
query's retrieved context** — what the pipeline actually put in the prompt, not
the corpus at large. There are three modes via `--faithfulness`:

- **`claim`** (default): grounded when the labeled fact for the question appears
  in the retrieved context. Deterministic, immune to paraphrase and to the
  boilerplate a verbose model adds, and it never penalizes the Optimized
  pipeline merely for retrieving a leaner, deduplicated context. It asks the
  honest question "was the supporting fact retrieved?".
- **`lexical`**: grounded when at least `--groundedness-threshold` (default
  `0.6`) of the answer's words appear in the retrieved context. Tunable, but
  sensitive to phrasing and context size — a paraphrasing model over leaner
  context can score *worse* even with identical accuracy, so this is offered as
  an option, not the default.
- **`llm`**: an opt-in **LLM-as-judge** (matching Bedrock's *Faithfulness*) that
  asks a separate judge model whether the answer is supported by the retrieved
  context. This is the only mode that genuinely verifies claims rather than
  word overlap. It is non-deterministic and requires the Bedrock path:

  ```
  python -m tokenomics_lab --llm bedrock --embeddings bedrock --region us-east-1 \
      --faithfulness llm
  ```

  The judge defaults to a small, fast model (Claude Haiku 4.5) distinct from the
  model under test, set via `--judge-model-id`. **The judge's tokens are
  excluded from cost-per-correct-answer and aggregate tokens** — the thesis
  measures the cost of *answering*, not of grading — and are reported separately
  as excluded. If the judge errors or returns an unparseable verdict (including
  the offline Mock judge), scoring falls back to the deterministic claim-anchored
  classification, so `--faithfulness llm` is safe to run offline (it simply
  degrades to `claim`).

None of these verify factual correctness beyond the corpus; for that, see the
accuracy metric. The default `claim` mode is a deliberate, explicit choice (not
silently tuned per run).

The **bounded-token-growth claim** for multi-step / agentic workloads (Optimized
aggregate tokens ≤ Naive) is exercised by the harness tests, not the default CLI run.
The default CLI run performs the RAG comparison.

## Running the tests

The full suite is offline and deterministic. From the project root:

```
python -m pytest tokenomics_lab/tests -q
```

or, without pytest installed:

```
python -m unittest discover -s tokenomics_lab/tests
```

The suite includes unit/example tests, import-boundary and core-naming boundary
checks, and a single end-to-end Mock integration run. An optional real-Bedrock
contract test (if present) is gated behind opt-in flags and AWS credentials and is
never part of the default offline suite.

## How it flows

There are two flows worth understanding separately:

1. **The app flow** — what one `python -m tokenomics_lab` invocation does end to end.
2. **The AI data platform flow** — what happens *inside* a single pipeline as it turns
   a corpus + questions into answers. This is where the Naive-vs-Optimized difference
   lives.

### 1. App flow (the comparison run)

The CLI validates the config, runs the **same workload through both pipelines** over
one shared LLM_Client / Tokenizer / Golden_Dataset, meters every model call, then
compiles the side-by-side report. It is fail-closed: a config mismatch or a failing
pipeline halts the run with a typed error and produces no report.

```mermaid
flowchart TB
    Op["python -m tokenomics_lab"] --> Val{"Both pipelines share<br/>one LLM + dataset?"}
    Val -- no --> Cfg["ConfigurationError<br/>(nothing runs)"]
    Val -- yes --> Shared["Shared LLM + Tokenizer<br/>+ Golden_Dataset"]

    Shared --> RunN["Run Naive_Pipeline<br/>(full workload)"]
    Shared --> RunO["Run Optimized_Pipeline<br/>(same workload)"]

    RunN -- "fails" --> Halt["PipelineExecutionError<br/>(no report)"]
    RunO -- "fails" --> Halt

    RunN --> Meter["Metering_Engine<br/>tokens per model call"]
    RunO --> Meter
    Meter --> Collect["MetricsCollector<br/>per-query + aggregate"]
    Collect --> Report["Metrics_Report<br/>Naive vs Optimized"]
```

The two pipelines are **independent runs of the same workload** — neither feeds the
other. They are linked only by what they *share*: the harness hands both the same
LLM_Client, Tokenizer, and Golden_Dataset instances (holding the model constant), runs
each one over the full workload, and routes both into the same Metering_Engine so the
results can be placed side by side. The harness runs them one after another purely for
sequencing; the order carries no data dependency.

### 2. AI data platform flow (inside one pipeline)

Each pipeline is a plugin the platform drives through exactly three operations —
`prepare → run → evaluate` — via the plugin registry. The same three phases run for
both pipelines; only the *configuration* of each phase differs.

```mermaid
flowchart TB
    subgraph Prepare["prepare — build the index"]
        direction LR
        Ing["ingest corpus"] --> Tag["tag records<br/>(Optimized)"] --> Chunk["chunk"] --> Emb["embed"] --> Idx["Vector_Store"]
    end

    subgraph Run["run — answer each question"]
        direction LR
        QE["embed question"] --> Ret["retrieve candidates"] --> Gov["governance check<br/>(Optimized)"] --> RR["rerank ≤ cap<br/>(Optimized)"] --> Asm["assemble prompt"] --> Ans{"answer cache hit?<br/>(Optimized)"}
        Ans -- yes --> Cached["reuse answer<br/>(no model call)"]
        Ans -- no --> LLM["LLM call → meter"]
    end

    subgraph Eval["evaluate — score"]
        direction LR
        Sc["score vs Golden_Dataset"] --> Res["per-query results +<br/>governance / cache counters"]
    end

    Idx --> QE
    Cached --> Sc
    LLM --> Sc
```

### What the data platform actually changes

Both pipelines run the identical three phases above; the Optimized pipeline simply
turns on data-platform techniques at each stage. That difference is the *only* variable
in the comparison:

| Stage | Naive_Pipeline | Optimized_Pipeline |
|---|---|---|
| Ingest | raw | clean + deduplicate + normalize |
| Tagging / governance | none | tag every record; check every candidate against policy |
| Chunk | fixed-size, constant token length | semantic, with metadata; subject-prefixed (self-contained) |
| Pre-filter | none | metadata pre-filter before vector search |
| Retrieve | top-k = 5, include all | top-k = 8 → governance → rerank to ≤ 5 |
| Cache | none (every call hits the model) | embedding + answer cache |

The model, tokenizer, and dataset are held constant, so any difference in cost per
correct answer, hallucination rate, or token growth is attributable to that column —
the data platform layer.

## Appendix: Architecture

Reference for contributors. The platform is layered so workloads plug in without
touching the core:

| Path | Responsibility |
|---|---|
| `cli.py` / `__main__.py` | Operator entry point; wires the comparison run end to end |
| `plugins/` | Workloads behind a generic `prepare/run/evaluate` contract: `rag`, `agentic` |
| `core/` | Use-case-agnostic engines: ingestion, processing, orchestrator, governance, metering, metrics |
| `shared/` | Deterministic primitives + services: tokenizer, embeddings, vector_store, cache, reranker, scoring, golden_dataset, models, results, errors |
| `llm/` | Swappable LLM boundary: `mock_llm` (default), `bedrock_llm` (AWS-only) |
| `report/` | Side-by-side terminal + self-contained HTML renderer |
| `tests/` | Offline unit, boundary, and integration tests |

Three boundaries hold it together:

1. **Core vs. plugins** — the core carries no use-case vocabulary; plugins add workloads with zero core changes.
2. **One LLM boundary** — all model calls flow through `LLMClient`; only `bedrock_llm` may import the AWS SDK.
3. **Zero-dependency default** — with `mock_llm`, the whole platform runs on the standard library.
