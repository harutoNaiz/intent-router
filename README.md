# intent-router

[![ci](https://github.com/harutoNaiz/intent-router/actions/workflows/ci.yml/badge.svg)](https://github.com/harutoNaiz/intent-router/actions/workflows/ci.yml) [![quickstart](https://github.com/harutoNaiz/intent-router/actions/workflows/quickstart.yml/badge.svg)](https://github.com/harutoNaiz/intent-router/actions/workflows/quickstart.yml)

A cheap classifier answers the requests it's sure about, and only the rest go to an LLM. This repo measures that
trade-off on a public dataset (CLINC150): how much accuracy each extra cent buys, and where to set the threshold.

```mermaid
flowchart LR
    R[Request] --> C[Cheap tier: TF-IDF + logistic regression<br/>1.7 ms p95, $0, calibrated]
    C --> D{confidence >= t?}
    D -->|yes| A[Answer: intent or out-of-scope]
    D -->|no| L[LLM sees only the top 10 intents + oos]
    L --> V{reply is one of the options?}
    V -->|yes| A
    V -->|no| X[Counted wrong, never passed through]
```

**Status:** the cheap tier is measured. The LLM tier has been run once, with a free local model (`qwen3:4b-instruct`
through Ollama on GitHub Actions), and **it never beat the cheap tier alone** (below). The two OpenRouter models are
not run yet (no API key on this machine), so their rows are still a ceiling and a cost estimate, labelled as such.

## Results (CLINC150 test: 4,500 in-scope requests over 150 intents + 1,000 out-of-scope)

**Cheap tier**: TF-IDF + logistic regression, CPU only, in-process:

| Features | In-scope acc | OOS recall | Accuracy (all 5,500) | p95 latency | API cost per 1K |
|---|---|---|---|---|---|
| words | 75.8% | 92.9% | 78.9% | 1.45 ms | $0 |
| char n-grams (used) | 83.6% | 90.4% | 84.9% | 1.69 ms | $0 |
| words + chars | 84.8% | 89.7% | 85.7% | 2.70 ms | $0 |

The out-of-scope threshold is tuned on validation for the mean of in-scope accuracy and OOS recall, which is why
in-scope accuracy is below the 92% the same model gets when it never says "oos". Calibration error (ECE) drops from
~0.1 to 0.02 after temperature scaling. Full table: [`results/RESULTS.md`](results/RESULTS.md).

**Cascade**: below confidence `t`, the request goes to an LLM, which sees only the cheap tier's top 10 intents plus "oos":

![accuracy against cost per 1K requests](results/pareto.png)

At `t = 0.9`, 31.5% of requests are escalated. The ceiling is 97.0% accuracy. The estimated cost is $0.0019 per 1K requests with
`llama-3.1-8b-instruct` and $0.14 with `gemini-4-neon`: the same ceiling, 70x the price. Whether the small model gets
near the ceiling is exactly what the LLM run will show.

**Measured with a local 4B model** (`qwen3:4b-instruct`, 2,036 escalated requests, $0): the cascade's best point is
84.6% at `t = 0.8`, below the cheap tier's 84.9%, so for this model the right threshold is "never escalate".
- On in-scope requests it was escalated, it picks the right intent a little more often than the cheap tier's top-1
  (801 vs 776 of 1,099).
- On out-of-scope requests it loses badly: it says "oos" for 444 of 937, where the cheap tier's own threshold
  catches 851. OOS recall falls from 90.4% to 46.6% at `t = 0.8`.
- Keeping the cheap tier's "oos" verdict and escalating only the requests above its threshold doesn't help either
  (84.0-84.9%, worked out afterwards from the same answers, not pre-registered).
- It stays inside the answer space: 2 invalid replies in 2,036. Median 1.3 s per call on a 4-vCPU runner.

So a cascade needs an LLM that is better than the cheap tier at refusing, not only at choosing. The predictions were
written before the run ([DECISIONS.md](DECISIONS.md)); one of three missed.

One measured fact already shapes the design: for 98.2% of the requests the cheap tier is unsure about, the right
answer is among its top 10 candidates. So the LLM never needs the full list of 150 intents, and the prompt stays small.

## Run it in 60 seconds

```bash
git clone https://github.com/harutoNaiz/intent-router && cd intent-router
pip install -e ".[dev]"
python -m intent_router fetch              # CLINC150 from a pinned commit, sha256 checked
python -m intent_router eval --kinds char  # the cheap tier the cascade uses: accuracy, latency, threshold sweep
```

CI runs this block literally from a fresh clone on every README change ([quickstart](.github/workflows/quickstart.yml)): 62 s on a GitHub runner, pip install included.
The full eval (all three feature sets), the tests and the LLM tier are under [Run it](#run-it).

## How it works

- **Calibrated confidence.** The threshold only means something if 0.9 means "right 90% of the time"; one
  temperature fitted on validation fixes that without changing any prediction.
- **Closed answer space.** The LLM's reply is accepted only if it's one of the offered options; anything else is
  counted as wrong, never passed through.
- **Bounds before measurements.** Without an LLM run, the report shows the floor (LLM always wrong) and ceiling (LLM
  right whenever it can be) instead of a guess.
- **Models picked by rule** from OpenRouter's live list (`scripts/pick_models.py`): the cheapest 7-9B open model and
  the newest frontier model, with prices recorded.

Why each choice was made, and the questions it raises: [DECISIONS.md](DECISIONS.md).

## Run it

```bash
pip install -e ".[dev]"
python -m pytest -q                        # 20 tests, no download needed
python -m intent_router fetch              # CLINC150 from a pinned commit, sha256 checked
python -m intent_router eval               # cheap tiers, sweep, results/RESULTS.md + pareto.png (~3 min on a laptop)

# the LLM tier (key read from the environment, never stored)
export OPENROUTER_API_KEY=...
python scripts/pick_models.py              # prints the chosen ids and prices
python -m intent_router llm --model meta-llama/llama-3.1-8b-instruct --usd-in 0.05 --usd-out 0.08

# or a local model, no key: Ollama's OpenAI-compatible endpoint
python -m intent_router llm --model qwen3:4b-instruct --base-url http://localhost:11434/v1 --api-key-env none
```

`--shard K/N` splits the requests across parallel jobs; `.github/workflows/llm-local.yml` runs a local model that
way on GitHub Actions CPU runners.

`llm` only calls the model for requests below `--up-to` (0.95), which covers every threshold in the sweep (about
2,000 calls), and caches each answer, so an interrupted run resumes. It needs `eval` to have run first (it reads the
cheap tier's per-request predictions). The raw answers stay local, since they quote the dataset; the summary rows go
into `results/RESULTS.md`.

## Roadmap

1. LLM rows for both OpenRouter models (needs a key). The local `qwen3:4b-instruct` run is done (above).
2. Embedding tier (sentence embeddings + LR) behind `--embeddings`; refuses to start below 3 GB free RAM.
3. Banking77 as a second table.

## Data and license

CLINC150: Larson et al., "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP 2019,
[github.com/clinc/oos-eval](https://github.com/clinc/oos-eval), CC BY 3.0. Not redistributed here; `fetch` downloads
it, and `results/test_predictions.jsonl` (which contains the test requests) is regenerated by `eval` rather than
committed. Code: MIT.

## AI assistance

Built with Claude Code (Anthropic's coding agent), which wrote most of the code, experiments and docs. I set the
goals and the rules it works under: synthetic or public data only, no number without a committed result behind it,
real commit dates. Why each design choice was made is in [DECISIONS.md](DECISIONS.md).
