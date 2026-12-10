"""results/RESULTS.md, results/sweep_<model>.csv and results/pareto.png from the saved artifacts."""
import json
import re
from pathlib import Path

import numpy as np

from . import cascade
from .evaluate import RESULTS


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def pct(x) -> str:
    return "–" if x is None or np.isnan(x) else f"{100 * x:.1f}%"


def usd(x) -> str:
    return "–" if np.isnan(x) else ("$0" if x == 0 else f"${x:.4f}" if x < 0.1 else f"${x:.2f}")


def build(results: Path = RESULTS) -> str:
    cheap = json.loads((results / "cheap.json").read_text(encoding="utf-8"))
    preds = cascade.load_predictions(results)
    sel_path = results / "model_selection.json"
    sel = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.exists() else None
    models = [(k, sel[k]) for k in ("small", "frontier")] if sel else []
    local_path = results / "local_model.json"  # a model run on a CPU runner through Ollama: no key, no API spend
    if local_path.exists():
        models.append(("local", json.loads(local_path.read_text(encoding="utf-8"))))

    out = ["# Results", "",
           "CLINC150 \"full\" test split: 4,500 in-scope requests over 150 intents plus 1,000 out-of-scope (oos). "
           "Data: Larson et al., EMNLP 2019, CC BY 3.0. Thresholds and temperatures are fitted on the validation "
           "split only.", "",
           "## Cheap tier (CPU, in-process)", "",
           "| Features | In-scope acc | OOS recall | OOS precision | Accuracy (all 5,500) | ECE raw → calibrated | "
           "p50 / p95 latency | Train time | Cost per 1K |", "|---|---|---|---|---|---|---|---|---|"]
    for r in cheap["tiers"]:
        mark = " (router)" if r["kind"] == cheap["router_kind"] else ""
        out.append(f"| {r['kind']}{mark} | {pct(r['in_scope_acc'])} | {pct(r['oos_recall'])} | "
                   f"{pct(r['oos_precision'])} | {pct(r['accuracy'])} | {r['ece_val_raw']:.3f} → "
                   f"{r['ece_val_calibrated']:.3f} | {r['latency_ms']['p50']:.2f} / {r['latency_ms']['p95']:.2f} ms | "
                   f"{r['train_s']:.0f} s | $0 |")
    out += ["", f"The router uses `{cheap['router_kind']}` (best on validation). Below confidence "
            f"{cheap['oos_threshold']:.2f} it says oos. Cost per 1K is $0 in API spend: it runs in the service's "
            "own process; the CPU time is the latency column. Latency is one request at a time on a laptop CPU.", ""]

    curves = {}
    for role, m in models:
        llm_file = results / f"llm_{slug(m['id'])}.jsonl"
        llm = cascade.load_llm(llm_file) if llm_file.exists() else None
        rows = cascade.sweep(preds, (m["usd_per_m_in"], m["usd_per_m_out"]), llm, cheap["oos_threshold"])
        cascade.write_csv(rows, results / f"sweep_{slug(m['id'])}.csv")
        curves[f"{role}: {m['id']}"] = rows
        measured = llm is not None
        out += [f"## Cascade with the {role} model: `{m['id']}`", "",
                f"${m['usd_per_m_in']} in / ${m['usd_per_m_out']} out per 1M tokens. The LLM sees the cheap tier's "
                f"top {cheap['top_k']} intents plus \"oos\". "
                + ("LLM results measured." + (f" {m['note']}" if m.get("note") else "") if measured else
                   "**Not run yet** (no API key on this machine): accuracy is a range from the LLM getting every "
                   "escalated request wrong to it getting every reachable one right; cost is estimated from prompt "
                   "size and listed price."), "",
                "| Escalate below | Escalated | Accuracy | OOS recall | USD per 1K | p95 latency |",
                "|---|---|---|---|---|---|"]
        for r in rows:
            if r["policy"] == "cheap only":
                continue
            acc = (pct(r["accuracy"]) if r["llm"] == "measured"
                   else f"{pct(r['accuracy'])} – {pct(r['accuracy_upper'])}")
            oos = (pct(r["oos_recall"]) if r["llm"] == "measured"
                   else f"{pct(r['oos_recall'])} – {pct(r['oos_recall_upper'])}")
            est = "" if r["cost_kind"] == "measured" else " (est.)"
            lat = "–" if np.isnan(r["p95_ms"]) else f"{r['p95_ms']:.0f} ms"
            t = "always" if r["threshold"] > 1 else f"{r['threshold']:.2f}"
            out.append(f"| {t} | {pct(r['escalated'])} | {acc} | {oos} | {usd(r['usd_per_1k'])}{est} "
                       f"| {lat} |")
        out.append("")
    if curves:
        cascade.plot(curves, results / "pareto.png")
        out += ["![accuracy against cost per 1K requests](pareto.png)", "",
                "Dashed lines are ceilings, not results: what the cascade would score if the LLM were right on every "
                "escalated request whose answer is among its options. Measured runs replace them.", ""]

    esc = [p for p in preds if p["conf"] < 0.9]
    reach = np.mean([p["truth"] == "oos" or p["truth"] in p["top"] for p in esc]) if esc else float("nan")
    out += ["## Notes", "",
            f"- Of the requests the cheap tier is less than 90% sure about ({len(esc):,}), {pct(reach)} have the "
            f"right answer among the LLM's options (top {cheap['top_k']} or oos). That caps what the LLM can fix.",
            "- \"Accuracy\" counts oos as a 151st class, so a request correctly refused counts as correct.", ""]
    if sel:
        out += [f"Models chosen from {sel['source']} on {sel['fetched'][:10]} by the rule in "
                "`scripts/pick_models.py`.", ""]
    text = "\n".join(out)
    (results / "RESULTS.md").write_text(text, encoding="utf-8")
    return text
