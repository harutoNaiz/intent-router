"""The cascade: the cheap tier answers when it is at least `t` sure, otherwise the request goes to the LLM.

For every threshold t the sweep reports what fraction is escalated, accuracy, OOS recall, cost per 1,000 requests and
p95 latency. Escalated sets are nested (anything escalated at t is escalated at every higher t), so one LLM run over
the requests below the highest threshold covers the whole sweep.

Until an LLM run exists, the LLM's part is shown as bounds, never as a number:
  lower  the LLM gets every escalated request wrong
  upper  the LLM is right whenever the answer is among its options (top-K candidates or "oos")
Cost is then estimated from prompt size and the model's listed price, and labelled as an estimate.
"""
import csv
import json
from pathlib import Path

import numpy as np

from .data import OOS
from .evaluate import RESULTS, scores
from .llm import estimate_tokens

THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]
OUT_TOKENS = 10


def load_predictions(results: Path = RESULTS) -> list:
    return [json.loads(l) for l in (results / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines()]


def load_llm(path: Path) -> dict:
    return {r["i"]: r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())}


def sweep(preds: list, price: tuple | None = None, llm: dict | None = None, cheap_oos_threshold: float = 0.0) -> list:
    """price = (usd per 1M in, usd per 1M out). llm = {request index: LLM result} from a measured run."""
    # dtype=object: a numpy string array is as wide as its longest entry, and writing a longer label into it
    # silently truncates ("oos" into a 1-character array becomes "o").
    truth = np.array([p["truth"] for p in preds], dtype=object)
    top1 = np.array([p["top"][0] for p in preds], dtype=object)
    conf = np.array([p["conf"] for p in preds])
    cheap_ms = np.array([p["cheap_ms"] for p in preds])
    reachable = np.array([p["truth"] == OOS or p["truth"] in p["top"] for p in preds])
    est_cost = np.array([(estimate_tokens(p["text"], p["top"]) * price[0] + OUT_TOKENS * price[1]) / 1e6
                         if price else np.nan for p in preds])
    # What the cheap tier answers on its own, "oos" below its threshold included. A request the cascade doesn't
    # escalate gets exactly this answer; using bare top-1 there would throw away the cheap tier's OOS detection
    # whenever t is below the OOS threshold (at t=0 the cascade scored below "cheap only"). Escalated requests are
    # the LLM's to answer, so they start from top-1 as before and are overwritten below.
    cheap = np.where(conf < cheap_oos_threshold, OOS, top1).astype(object)
    rows = [{"policy": "cheap only", "threshold": cheap_oos_threshold, "escalated": 0.0,
             **scores(cheap, truth), "usd_per_1k": 0.0,
             "cost_kind": "measured", "p95_ms": float(np.percentile(cheap_ms, 95)), "llm": "none"}]
    for t in THRESHOLDS:
        esc = conf < t
        kept = np.where(esc, top1, cheap)
        base = {"policy": "cascade", "threshold": t, "escalated": float(esc.mean())}
        if llm is not None and all(int(i) in llm for i in np.flatnonzero(esc)):
            pred = kept.copy()
            ms = cheap_ms.copy()
            cost = 0.0
            for i in np.flatnonzero(esc):
                r = llm[int(i)]
                pred[i] = r["intent"] if r["valid"] else "<invalid>"
                ms[i] += r["latency_ms"]
                cost += r["usd"]
            rows.append({**base, **scores(pred, truth), "usd_per_1k": cost / len(preds) * 1000,
                         "cost_kind": "measured", "p95_ms": float(np.percentile(ms, 95)), "llm": "measured"})
        else:
            lo, hi = kept.copy(), kept.copy()
            lo[esc] = "<escalated>"
            hi[esc & reachable] = truth[esc & reachable]
            s_lo, s_hi = scores(lo, truth), scores(hi, truth)
            rows.append({**base, **{k: s_lo[k] for k in s_lo}, **{f"{k}_upper": s_hi[k] for k in s_hi},
                         "usd_per_1k": float(est_cost[esc].sum() / len(preds) * 1000) if price else float("nan"),
                         "cost_kind": "estimate", "p95_ms": float("nan"), "llm": "bounds"})
    return rows


def pareto(rows: list, key: str = "accuracy") -> list:
    """Rows no other row beats on both cost and accuracy."""
    pts = [r for r in rows if not np.isnan(r["usd_per_1k"])]
    return [r for r in pts if not any(o["usd_per_1k"] <= r["usd_per_1k"] and o[key] > r[key]
                                      or o["usd_per_1k"] < r["usd_per_1k"] and o[key] >= r[key] for o in pts)]


def write_csv(rows: list, path: Path):
    keys = list(dict.fromkeys(k for r in rows for k in r))  # first appearance: stable between runs
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def plot(curves: dict, path: Path):
    """curves = {label: rows}. Accuracy against cost per 1K requests; unmeasured LLM tiers drawn as their ceiling."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=130)
    cheap = None
    for (label, rows), color in zip(curves.items(), ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1"]):
        cas = [r for r in rows if r["policy"] == "cascade" and not np.isnan(r["usd_per_1k"])]
        cheap = cheap or next(r for r in rows if r["policy"] == "cheap only")
        bounds = [r for r in cas if r["llm"] == "bounds"]
        measured = [r for r in cas if r["llm"] == "measured"]
        if bounds:
            x = [r["usd_per_1k"] for r in bounds]
            # Only the ceiling: the floor ("LLM always wrong") is true but says nothing. The table has both.
            ax.plot(x, [r["accuracy_upper"] for r in bounds], color=color, lw=1.2, ls="--", marker=".",
                    label=f"{label}: ceiling, LLM not measured yet")
        if measured:
            ax.plot([r["usd_per_1k"] for r in measured], [r["accuracy"] for r in measured], marker="o", ms=3,
                    color=color, label=f"{label}: measured")
        for r in cas:
            if r["threshold"] in (0.5, 0.9):
                ax.annotate(f"t={r['threshold']}", (r["usd_per_1k"], r.get("accuracy_upper", r["accuracy"])),
                            fontsize=7, xytext=(3, 3), textcoords="offset points", color=color)
    if cheap:
        ax.scatter([0], [cheap["accuracy"]], color="black", zorder=5, label="cheap tier only (CPU, ~$0)")
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_ylim(0.75, 1.0)
    ax.set_xlabel("USD per 1,000 requests (symlog)")
    ax.set_ylabel("accuracy on CLINC150 test (5,500, incl. 1,000 out-of-scope)")
    ax.set_title("Cheap classifier first, LLM for the unsure rest", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
