import hashlib
import json

import numpy as np
import pytest

from intent_router import cascade, data, evaluate, llm, report
from intent_router.cheap import CheapClassifier, expected_calibration_error

INTENTS = {"balance": ["what is my balance", "how much money do i have", "show my account balance",
                       "balance please", "check balance on my card"],
           "transfer": ["send money to mom", "transfer 50 to savings", "move cash to my other account",
                        "wire funds to john", "transfer money now"],
           "weather": ["what is the weather", "will it rain today", "is it sunny outside",
                       "weather forecast tomorrow", "how cold is it"]}


def toy():
    texts = [t for ts in INTENTS.values() for t in ts]
    labels = [k for k, ts in INTENTS.items() for _ in ts]
    oos = ["tell me a joke", "who won the match", "recipe for pasta"]
    return data.Split(texts + oos, labels + ["oos"] * len(oos))


def test_load_merges_oos_and_checks_hash(tmp_path, monkeypatch):
    raw = {f"{s}": [["hi", "greet"]] for s in ("train", "val", "test")}
    raw.update({f"oos_{s}": [["meaning of life", "oos"]] for s in ("train", "val", "test")})
    p = tmp_path / "clinc150_full.json"
    p.write_text(json.dumps(raw))
    d = data.load(p)
    assert d["test"].labels == ["greet", "oos"] and len(d["train"]) == 2
    monkeypatch.setenv("INTENT_ROUTER_DATA", str(tmp_path))
    with pytest.raises(ValueError, match="sha256"):  # a file that isn't the pinned one is refused
        data.fetch()
    assert hashlib.sha256(p.read_bytes()).hexdigest() != data.SHA256


def test_cheap_tier_learns_and_temperature_only_rescales():
    s = toy()
    m = CheapClassifier("word", C=10).fit(s.texts, s.labels)
    before = m.predict(s.texts)[0]
    m.fit_temperature(s.texts, s.labels)
    after = m.predict(s.texts)[0]
    assert list(before) == list(after)  # temperature never changes the answer
    assert np.mean(after == np.array(s.labels)) == 1.0
    pred, conf, _ = m.predict(["completely unrelated words here"], oos_threshold=1.01)
    assert pred[0] == "oos"  # below the threshold, the answer is oos


def test_calibration_error():
    assert expected_calibration_error([0.9] * 10, [1] * 9 + [0]) == pytest.approx(0.0)
    assert expected_calibration_error([1.0] * 4, [0] * 4) == pytest.approx(1.0)


def test_scores_and_threshold_tuning():
    s = evaluate.scores(["a", "oos", "oos", "b"], ["a", "oos", "b", "b"])
    assert s == {"in_scope_acc": 2 / 3, "oos_recall": 1.0, "oos_precision": 0.5, "accuracy": 0.75}
    conf = np.array([0.9, 0.2, 0.8, 0.3])
    t = evaluate.tune_oos_threshold(conf, np.array(["a", "a", "b", "b"]), ["a", "oos", "b", "oos"])
    assert 0.3 < t <= 0.8


@pytest.mark.parametrize("reply,expected", [
    ('{"intent": "balance"}', ("balance", True)),
    ('Sure! {"intent": "OOS"}', ("oos", True)),
    ('{"intent": "delete_account"}', ("delete_account", False)),  # not an option: never accepted
    ("balance", ("", False)),
    ('{"intent": ', ("", False)),
])
def test_parse_only_accepts_offered_options(reply, expected):
    assert llm.parse(reply, ["balance", "transfer"]) == expected


def test_prompt_offers_candidates_then_oos():
    msgs = llm.messages("what is my balance", ["balance", "oos", "transfer"])
    assert msgs[-1]["content"].endswith("Options: balance, transfer, oos")


def test_classify_costs_tokens_times_price():
    r = llm.classify(llm.Scripted(lambda t: '{"intent": "balance"}'), "my balance?", ["balance"], 1.0, 2.0)
    assert r["intent"] == "balance" and r["usd"] == pytest.approx((50 * 1.0 + 5 * 2.0) / 1e6)


def preds():
    rows = [("a", ["a", "b"], 0.95), ("b", ["a", "b"], 0.4), ("oos", ["a", "b"], 0.3), ("c", ["a", "b"], 0.2)]
    return [{"i": i, "text": f"req {i}", "truth": t, "top": top, "conf": c, "cheap_ms": 1.0}
            for i, (t, top, c) in enumerate(rows)]


def test_sweep_bounds_and_measured():
    rows = cascade.sweep(preds(), price=(1.0, 1.0))
    by_t = {r["threshold"]: r for r in rows if r["policy"] == "cascade"}
    assert by_t[0.0]["escalated"] == 0 and by_t[0.5]["escalated"] == 0.75
    assert by_t[0.5]["accuracy"] == 0.25          # floor: the LLM gets all three escalated wrong
    assert by_t[0.5]["accuracy_upper"] == 0.75    # ceiling: "c" isn't among the options, so it can't be fixed
    esc = [r["escalated"] for r in by_t.values()]
    assert esc == sorted(esc)
    answers = {1: "b", 2: "oos", 3: "a"}
    measured = {i: {"intent": answers[i], "valid": True, "usd": 0.001, "latency_ms": 500.0} for i in (1, 2, 3)}
    m = {r["threshold"]: r for r in cascade.sweep(preds(), (1.0, 1.0), measured) if r["policy"] == "cascade"}
    assert m[0.5]["llm"] == "measured" and m[0.5]["accuracy"] == 0.75
    assert m[0.5]["usd_per_1k"] == pytest.approx(0.75) and m[0.5]["p95_ms"] > 400



def test_a_request_the_cascade_keeps_gets_the_cheap_tiers_own_answer():
    """Not escalated means the cheap tier answers, OOS threshold included: at t=0 the cascade is 'cheap only'."""
    rows = cascade.sweep(preds(), price=(1.0, 1.0), cheap_oos_threshold=0.35)
    cheap = next(r for r in rows if r["policy"] == "cheap only")
    by_t = {r["threshold"]: r for r in rows if r["policy"] == "cascade"}
    assert by_t[0.0]["accuracy"] == cheap["accuracy"] == 0.5    # "a" right, conf 0.3 -> oos right
    assert by_t[0.0]["oos_recall"] == cheap["oos_recall"] == 1.0
    assert by_t[0.3]["accuracy_upper"] >= by_t[0.0]["accuracy"]

def test_pareto_drops_dominated_points():
    rows = [{"usd_per_1k": 0.0, "accuracy": 0.8}, {"usd_per_1k": 1.0, "accuracy": 0.7},
            {"usd_per_1k": 2.0, "accuracy": 0.9}]
    assert [r["accuracy"] for r in cascade.pareto(rows)] == [0.8, 0.9]


def test_report_end_to_end(tmp_path):
    with (tmp_path / "test_predictions.jsonl").open("w") as f:
        for p in preds():
            f.write(json.dumps(p) + "\n")
    tier = {"kind": "char", "temperature": 0.7, "oos_threshold": 0.35, "ece_val_raw": 0.1, "ece_val_calibrated": 0.02,
            "train_s": 1, "in_scope_acc": 0.9, "oos_recall": 0.8, "oos_precision": 0.6, "accuracy": 0.88,
            "val_balanced": 0.85, "latency_ms": {"p50": 0.5, "p95": 1.2}}
    (tmp_path / "cheap.json").write_text(json.dumps({"router_kind": "char", "oos_threshold": 0.35, "top_k": 2,
                                                     "tiers": [tier]}))
    card = {"id": "x/small-8b", "usd_per_m_in": 0.05, "usd_per_m_out": 0.08, "released": "2026-01-01"}
    (tmp_path / "model_selection.json").write_text(json.dumps(
        {"source": "test", "fetched": "2026-12-08T00:00:00", "rule": "r", "small": card,
         "frontier": {**card, "id": "y/frontier"}}))
    text = report.build(tmp_path)
    assert "Not run yet" in text and "(est.)" in text and (tmp_path / "pareto.png").stat().st_size > 1000
    assert (tmp_path / "sweep_x_small_8b.csv").exists()


def test_embedding_tier_refuses_on_low_memory(monkeypatch):
    psutil = pytest.importorskip("psutil")
    from intent_router import embeddings
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("M", (), {"available": 1 * 2 ** 30})())
    with pytest.raises(SystemExit, match="GB free"):
        embeddings.check_resources()
