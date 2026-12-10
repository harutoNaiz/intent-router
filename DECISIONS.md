# Decisions

## Data and measurement

| Decision | Why | Rejected |
|---|---|---|
| CLINC150 "full", with its out-of-scope split | Real assistants get requests they can't handle; a router that never says "I don't know" fails silently. CLINC150 is the standard set with 1,000 out-of-scope test requests. | Banking77 alone (no out-of-scope, and near-saturated) |
| Everything tuned on validation, reported on test once | Picking a threshold on test makes the test score a training score | tuning on test |
| Accuracy over all 5,500, plus in-scope accuracy and OOS recall separately | A single number hides the trade: saying "oos" more often raises OOS recall and lowers in-scope accuracy | in-scope accuracy only (what many papers report) |
| Out-of-scope threshold maximises (in-scope acc + OOS recall) / 2 on validation | Validation has 100 oos against 3,000 in-scope; plain accuracy would pick "never say oos" | plain accuracy; a fixed 0.5 |
| Latency measured one request at a time | A router sees one request at a time; batch throughput would flatter it | batch timing |
| Dataset pinned to a commit and checked by sha256 | Same bytes every run, in CI too | downloading "latest" |

## The cheap tier

| Decision | Why | Rejected |
|---|---|---|
| TF-IDF + logistic regression, three feature sets | Fast (~1 ms), no GPU, explainable, and a strong baseline on short requests. Character n-grams handle typos and word forms. | a transformer encoder now (the laptop has ~1.5 GB free; it's on the roadmap behind a flag) |
| Router feature set chosen on validation (char n-grams) | words+chars is slightly better on test but its p95 latency is 60% higher; the choice must not peek at test | picking the best test row |
| Temperature scaling, one parameter | The cascade acts on confidence, so confidence must mean what it says. One parameter can't overfit 3,100 validation examples and never changes the argmax. Raw ECE ~0.1 → 0.02. | isotonic or per-class calibration (more parameters, more data needed); no calibration |
| Character features capped at 60,000 | Model size is classes × features × 8 bytes; uncapped it would not fit the memory budget | no cap |

## The LLM tier and the cascade

| Decision | Why | Rejected |
|---|---|---|
| LLM sees the cheap tier's top 10 + "oos" | Measured: 98.2% of the unsure requests have the answer in the top 10. The prompt is ~6x smaller than listing all 150 intents (~100 vs ~590 tokens), so it's cheaper and faster, and the answer space is small. | all 150 intents in every prompt |
| Reply accepted only if it is one of the options | An LLM can invent an intent name. Downstream code would then route to something that doesn't exist. Invalid counts as wrong. | fuzzy-matching the reply to the nearest intent |
| Escalate on confidence below t, one global threshold | Simple and explainable. The sweep shows the whole curve, so t is a business decision (cost vs accuracy), not a guess. | per-intent thresholds (more knobs, needs more data) |
| A request that isn't escalated gets the cheap tier's own answer, "oos" below its threshold included | So t = 0 is exactly the cheap tier alone. Until 2026-12-10 the cascade used bare top-1 there, which dropped OOS detection whenever t was below 0.81: at t = 0 it scored 81.1% against 84.9% for the cheap tier. Rows at t ≥ 0.81 never changed (everything under 0.81 is escalated there). | bare top-1 for kept requests |
| Unmeasured LLM shown as floor/ceiling, cost as estimate | A plausible-looking guessed curve would be indistinguishable from a measured one | assuming an accuracy for the LLM |
| One LLM run below the highest threshold covers the whole sweep | Escalated sets are nested, so ~2,000 calls give every point; answers are cached per request | a run per threshold |
| Any OpenAI-compatible endpoint, key from a named env var, plain urllib | Swap OpenRouter, Groq or a local server without code changes; no key in any file; no SDK dependency | a vendor SDK |
| Models picked by a written rule from the live list | Ids from memory go stale; the rule and its date are recorded with the results | hard-coded ids |

## Known limits

- LLM rows are not measured yet. Ceilings and cost estimates are labelled as such.
- Cost estimates use 4 characters per token; real token counts replace them in a measured run.
- CLINC150 requests are short, clean English. Real traffic has code-mixed text (e.g. Hinglish), typos and longer
  messages; char n-grams help with typos but nothing here is tested on code-mixing.
- One global threshold. If some intents are much harder than others, per-intent thresholds may win.
- p95 latency is from a laptop; the LLM's latency (hundreds of ms) will dominate the cascade's p95 whenever more than
  5% of requests are escalated.

## How to explain this in an interview

**60 seconds.** "Most requests to an assistant are easy, and sending every one to an LLM pays frontier prices for
work a 1-millisecond classifier can do. So a cheap classifier answers when it's confident and escalates the rest. The
question is where to put the threshold. That's a cost-accuracy trade-off, so I measured the whole curve on CLINC150,
which has out-of-scope requests. The classifier alone gets 85% at zero API cost. One measured fact shaped the design:
for 98% of the requests it's unsure about, the answer is in its top 10, so the LLM only chooses among 10 options plus
'none of these'. That keeps the prompt small, and it can't invent an intent."

**Questions to expect, and the short answer:**
1. *Why calibrate?* The threshold compares confidence to a number. If the model says 0.9 but is right 75% of the
   time, the threshold means nothing. Temperature scaling fixes the scale without changing any prediction.
2. *Why is in-scope accuracy lower than the raw classifier's?* The out-of-scope threshold trades some in-scope
   accuracy for OOS recall (32% → 90%). Which way to lean is a product decision; I tuned for balance on validation.
3. *What does the LLM see, and why not all 150 intents?* Top 10 + oos: 98% recall of the right answer, a ~6x
   smaller prompt (~100 tokens instead of ~590), and a closed answer set.
4. *What if the LLM answers something that isn't an option?* It counts as wrong and is never passed through.
5. *How do you choose t?* From the curve: the cheapest point that meets the accuracy target. It's a business
   decision, and the curve makes it explicit.
6. *Why not just fine-tune a bigger encoder?* That's the next tier on the roadmap. The cascade logic doesn't change;
   only the cheap tier's curve moves.
7. *How would you run this in production?* Log every escalation with the cheap tier's top 10 and the LLM's answer.
   Those become new training data, so the cheap tier learns the escalated cases and the escalation rate falls over
   time. Watch the escalation rate as a drift signal.
8. *What breaks on real traffic?* Code-mixed language, new intents (they look like oos until retrained), and
   latency: the LLM dominates p95 once more than 5% of requests escalate.

**Be ready to walk through, line by line:** `CheapClassifier.fit_temperature`, `evaluate.tune_oos_threshold`,
`llm.parse`, `cascade.sweep` (bounds and the nested escalation sets), and the numpy dtype bug the tests caught
(`cascade.sweep`'s `dtype=object`).

## Predictions for the local LLM run (written 2026-12-10, before it)

No API key on this machine, so the first measured LLM rows come from `qwen3:4b-instruct` through Ollama on GitHub
Actions (`.github/workflows/llm-local.yml`, $0). It answers every request the cheap tier is less than 0.95 sure about
(2,036 of 5,500), so every threshold up to 0.95 gets a measured row. What I expect, so the run can prove me wrong:

1. **The cascade helps.** At some threshold ≤ 0.95, overall accuracy beats the cheap tier alone (84.9%) by at least
   2 points. The right intent is in the top 10 for 98.2% of unsure requests, and choosing among 11 is easier than 150.
2. **The small model under-says "oos".** At t = 0.8, OOS recall is below the cheap tier's 90.4%: small models
   tend to pick the nearest intent rather than refuse. If so, the fix is to keep the cheap tier's oos verdict for
   requests below its own threshold, not to escalate them.
3. **It stays in the answer space.** Under 2% of replies are invalid (not one of the options).

**Result** (run [48460337342](https://github.com/harutoNaiz/intent-router/actions/runs/48460337342), model digest
`0edcdef3…`, 4 shards on 4-vCPU runners; the escalated requests matched this machine's `eval` exactly, 2,036 of 2,036):

| # | prediction | result |
|---|---|---|
| 1 | cascade beats cheap-only by ≥ 2 points at some t ≤ 0.95 | **missed.** Best is 84.6% at t = 0.8, below 84.9%. No threshold helps |
| 2 | OOS recall at t = 0.8 below 90.4% | **held, by far more than expected:** 46.6%. The LLM says "oos" for 444 of 937 escalated oos requests; the cheap threshold catches 851 |
| 3 | under 2% invalid replies | **held:** 2 of 2,036 (0.1%) |

The suggested fix in prediction 2 (keep the cheap tier's oos verdict, escalate only above its 0.81 threshold) was
checked afterwards on the same answers and doesn't help: 84.9% / 84.7% / 84.0% at t = 0.85 / 0.9 / 0.95. Above that
threshold the cheap tier's top-1 is already about as good as the 4B model. Decision: with this model, don't escalate.
