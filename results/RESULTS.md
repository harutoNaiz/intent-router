# Results

CLINC150 "full" test split: 4,500 in-scope requests over 150 intents plus 1,000 out-of-scope (oos). Data: Larson et al., EMNLP 2019, CC BY 3.0. Thresholds and temperatures are fitted on the validation split only.

## Cheap tier (CPU, in-process)

| Features | In-scope acc | OOS recall | OOS precision | Accuracy (all 5,500) | ECE raw → calibrated | p50 / p95 latency | Train time | Cost per 1K |
|---|---|---|---|---|---|---|---|---|
| word | 75.8% | 92.9% | 47.7% | 78.9% | 0.113 → 0.021 | 0.62 / 1.45 ms | 34 s | $0 |
| char (router) | 83.6% | 90.4% | 58.3% | 84.9% | 0.095 → 0.020 | 0.80 / 1.69 ms | 54 s | $0 |
| word+char | 84.8% | 89.7% | 60.2% | 85.7% | 0.074 → 0.020 | 1.45 / 2.70 ms | 68 s | $0 |

The router uses `char` (best on validation). Below confidence 0.81 it says oos. Cost per 1K is $0 in API spend: it runs in the service's own process; the CPU time is the latency column. Latency is one request at a time on a laptop CPU.

## Cascade with the small model: `meta-llama/llama-3.1-8b-instruct`

$0.05 in / $0.08 out per 1M tokens. The LLM sees the cheap tier's top 10 intents plus "oos". **Not run yet** (no API key on this machine): accuracy is a range from the LLM getting every escalated request wrong to it getting every reachable one right; cost is estimated from prompt size and listed price.

| Escalate below | Escalated | Accuracy | OOS recall | USD per 1K | p95 latency |
|---|---|---|---|---|---|
| 0.00 | 0.0% | 81.1% – 81.1% | 32.5% – 32.5% | $0 (est.) | – |
| 0.10 | 0.9% | 80.9% – 81.8% | 31.6% – 36.2% | $0.0001 (est.) | – |
| 0.20 | 4.7% | 79.7% – 84.3% | 25.6% – 48.6% | $0.0003 (est.) | – |
| 0.30 | 8.4% | 78.7% – 86.8% | 20.9% – 60.8% | $0.0005 (est.) | – |
| 0.40 | 12.1% | 77.4% – 89.1% | 16.2% – 70.2% | $0.0007 (est.) | – |
| 0.50 | 16.1% | 75.8% – 91.5% | 12.7% – 78.5% | $0.0009 (est.) | – |
| 0.60 | 19.4% | 74.2% – 93.2% | 9.8% – 82.9% | $0.0011 (est.) | – |
| 0.70 | 22.9% | 72.2% – 94.5% | 7.2% – 86.7% | $0.0013 (est.) | – |
| 0.80 | 26.7% | 69.6% – 95.8% | 5.4% – 89.9% | $0.0016 (est.) | – |
| 0.90 | 31.5% | 66.0% – 97.0% | 2.8% – 92.9% | $0.0019 (est.) | – |
| 0.95 | 37.0% | 61.3% – 97.7% | 1.3% – 95.0% | $0.0022 (est.) | – |
| 0.99 | 49.7% | 49.5% – 98.7% | 0.4% – 97.7% | $0.0029 (est.) | – |
| always | 100.0% | 0.0% – 99.4% | 0.0% – 100.0% | $0.0059 (est.) | – |

## Cascade with the frontier model: `google/gemini-4-neon`

$3.0 in / $15.0 out per 1M tokens. The LLM sees the cheap tier's top 10 intents plus "oos". **Not run yet** (no API key on this machine): accuracy is a range from the LLM getting every escalated request wrong to it getting every reachable one right; cost is estimated from prompt size and listed price.

| Escalate below | Escalated | Accuracy | OOS recall | USD per 1K | p95 latency |
|---|---|---|---|---|---|
| 0.00 | 0.0% | 81.1% – 81.1% | 32.5% – 32.5% | $0 (est.) | – |
| 0.10 | 0.9% | 80.9% – 81.8% | 31.6% – 36.2% | $0.0041 (est.) | – |
| 0.20 | 4.7% | 79.7% – 84.3% | 25.6% – 48.6% | $0.0212 (est.) | – |
| 0.30 | 8.4% | 78.7% – 86.8% | 20.9% – 60.8% | $0.0382 (est.) | – |
| 0.40 | 12.1% | 77.4% – 89.1% | 16.2% – 70.2% | $0.0551 (est.) | – |
| 0.50 | 16.1% | 75.8% – 91.5% | 12.7% – 78.5% | $0.0734 (est.) | – |
| 0.60 | 19.4% | 74.2% – 93.2% | 9.8% – 82.9% | $0.0883 (est.) | – |
| 0.70 | 22.9% | 72.2% – 94.5% | 7.2% – 86.7% | $0.10 (est.) | – |
| 0.80 | 26.7% | 69.6% – 95.8% | 5.4% – 89.9% | $0.12 (est.) | – |
| 0.90 | 31.5% | 66.0% – 97.0% | 2.8% – 92.9% | $0.14 (est.) | – |
| 0.95 | 37.0% | 61.3% – 97.7% | 1.3% – 95.0% | $0.17 (est.) | – |
| 0.99 | 49.7% | 49.5% – 98.7% | 0.4% – 97.7% | $0.23 (est.) | – |
| always | 100.0% | 0.0% – 99.4% | 0.0% – 100.0% | $0.46 (est.) | – |

![accuracy against cost per 1K requests](pareto.png)

Dashed lines are ceilings, not results: what the cascade would score if the LLM were right on every escalated request whose answer is among its options. Measured runs replace them.

## Notes

- Of the requests the cheap tier is less than 90% sure about (1,735), 98.2% have the right answer among the LLM's options (top 10 or oos). That caps what the LLM can fix.
- "Accuracy" counts oos as a 151st class, so a request correctly refused counts as correct.

Models chosen from https://openrouter.ai/api/v1/models on 2026-12-08 by the rule in `scripts/pick_models.py`.
