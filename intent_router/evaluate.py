"""Train and measure the cheap tier, then save per-request test predictions for the cascade.

The out-of-scope threshold is tuned on the validation set to maximise the mean of in-scope accuracy and OOS recall.
Validation has 100 oos examples against 3,000 in-scope, so plain accuracy would reward never saying "oos".
"""
import json
import time
from pathlib import Path

import numpy as np

from .cheap import CheapClassifier, expected_calibration_error
from .data import OOS

RESULTS = Path(__file__).resolve().parent.parent / "results"
TOP_K = 10  # candidates handed to the LLM tier


def scores(pred, truth) -> dict:
    pred, truth = np.asarray(pred, dtype=object), np.asarray(truth, dtype=object)
    ins, said_oos = truth != OOS, pred == OOS
    return {"in_scope_acc": float(np.mean(pred[ins] == truth[ins])),
            "oos_recall": float(np.mean(said_oos[~ins])) if (~ins).any() else float("nan"),
            "oos_precision": float(np.mean(truth[said_oos] == OOS)) if said_oos.any() else float("nan"),
            "accuracy": float(np.mean(pred == truth))}


def tune_oos_threshold(conf, top, truth, grid=np.linspace(0, 0.95, 96)) -> float:
    best, best_t = -1.0, 0.0
    for t in grid:
        s = scores(np.where(conf < t, OOS, top), truth)
        bal = (s["in_scope_acc"] + s["oos_recall"]) / 2
        if bal > best:
            best, best_t = bal, float(t)
    return best_t


def evaluate_kind(kind: str, data: dict) -> tuple:
    t0 = time.perf_counter()
    m = CheapClassifier(kind).fit(data["train"].texts, data["train"].labels)
    train_s = time.perf_counter() - t0
    val = data["val"]
    _, conf_raw, _ = m.predict(val.texts)
    top_v = m.classes[m.proba(val.texts).argmax(axis=1)]
    ece_raw = expected_calibration_error(conf_raw, top_v == np.array(val.labels))
    m.fit_temperature(val.texts, val.labels)
    _, conf_v, _ = m.predict(val.texts)
    ece_cal = expected_calibration_error(conf_v, top_v == np.array(val.labels))
    oos_t = tune_oos_threshold(conf_v, top_v, val.labels)
    test = data["test"]
    pred, conf, p = m.predict(test.texts, oos_threshold=oos_t)
    metrics = {"kind": kind, "temperature": m.T, "oos_threshold": oos_t, "ece_val_raw": ece_raw,
               "ece_val_calibrated": ece_cal, "train_s": train_s, **scores(pred, test.labels),
               "val_balanced": (lambda s: (s["in_scope_acc"] + s["oos_recall"]) / 2)(
                   scores(np.where(conf_v < oos_t, OOS, top_v), val.labels)),
               "latency_ms": m.latency_ms(test.texts)}
    return m, metrics


def save_predictions(m: CheapClassifier, test, path: Path):
    """One line per test request: what the cheap tier would say, how sure it is, its top-K, and its own latency."""
    p = m.proba(test.texts)
    order = np.argsort(-p, axis=1)[:, :TOP_K]
    with path.open("w", encoding="utf-8") as f:
        for i, (text, truth) in enumerate(zip(test.texts, test.labels)):
            start = time.perf_counter()
            m.proba([text])
            ms = (time.perf_counter() - start) * 1000
            f.write(json.dumps({"i": i, "text": text, "truth": truth, "top": [str(c) for c in m.classes[order[i]]],
                                "conf": float(p[i, order[i, 0]]), "cheap_ms": round(ms, 3)}) + "\n")


def run(data: dict, kinds=("word", "char", "word+char"), results: Path = RESULTS) -> dict:
    results.mkdir(parents=True, exist_ok=True)
    rows, models = [], {}
    for k in kinds:
        models[k], metrics = evaluate_kind(k, data)
        rows.append(metrics)
        print(f"{k}: in-scope {metrics['in_scope_acc']:.3f}, oos recall {metrics['oos_recall']:.3f}, "
              f"p95 {metrics['latency_ms']['p95']:.2f} ms")
    best = max(rows, key=lambda r: r["val_balanced"])  # chosen on validation, never on test
    save_predictions(models[best["kind"]], data["test"], results / "test_predictions.jsonl")
    out = {"router_kind": best["kind"], "oos_threshold": best["oos_threshold"], "top_k": TOP_K, "tiers": rows}
    (results / "cheap.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out
