"""python -m intent_router {fetch, eval, llm, report}"""
import argparse
import json
import sys

from . import cascade, data, evaluate, report


def cmd_fetch(_):
    print(data.fetch())


def cmd_eval(a):
    if a.embeddings:
        from .embeddings import check_resources
        check_resources()
        sys.exit("embedding tier: resources ok, but it isn't wired into the eval yet (see the roadmap)")
    evaluate.run(data.load(), kinds=a.kinds)
    print(report.build())


def shard(spec: str) -> tuple:
    """"2/4" -> (1, 4): the second of four disjoint slices (by request index), so parallel jobs share the work."""
    k, n = (int(x) for x in spec.split("/"))
    if not 1 <= k <= n:
        raise SystemExit(f"--shard {spec}: want K/N with 1 <= K <= N")
    return k - 1, n


def cmd_llm(a):
    """Run the LLM tier on every request the cheap tier is less than --up-to sure about (covers the whole sweep up
    to that threshold). Results are cached per request, so an interrupted run resumes."""
    from .llm import OpenAICompatible, classify
    preds = cascade.load_predictions()
    todo = [p for p in preds if p["conf"] < a.up_to]
    k, n = shard(a.shard)
    todo = [p for p in todo if p["i"] % n == k]
    path = evaluate.RESULTS / f"llm_{report.slug(a.model)}{'' if n == 1 else f'.{k}of{n}'}.jsonl"
    done = cascade.load_llm(path) if path.exists() else {}
    todo = [p for p in todo if p["i"] not in done]
    if len(todo) > a.max_calls:
        sys.exit(f"{len(todo)} calls needed, more than --max-calls {a.max_calls}")
    client = OpenAICompatible(a.model, a.base_url, a.api_key_env)
    with path.open("a", encoding="utf-8") as f:
        for j, p in enumerate(todo, 1):
            r = classify(client, p["text"], p["top"], a.usd_in, a.usd_out)
            f.write(json.dumps({"i": p["i"], **r}) + "\n")
            f.flush()
            if j % 100 == 0:
                print(f"{j}/{len(todo)}", file=sys.stderr)
    print(report.build() if n == 1 else f"shard {k + 1}/{n} done: {path}")


def cmd_report(_):
    print(report.build())


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the report has arrows and dashes; Windows consoles default to cp1252
    ap = argparse.ArgumentParser(prog="intent_router")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download CLINC150 (pinned commit, hash checked)")
    e = sub.add_parser("eval", help="train and measure the cheap tier, then write results/")
    e.add_argument("--kinds", nargs="+", default=["word", "char", "word+char"])
    e.add_argument("--embeddings", action="store_true", help="embedding tier (needs >= 3 GB free RAM)")
    l = sub.add_parser("llm", help="run the LLM tier on the requests the cheap tier is unsure about")
    l.add_argument("--model", required=True)
    l.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    l.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    l.add_argument("--usd-in", type=float, default=0.0, help="USD per 1M input tokens")
    l.add_argument("--usd-out", type=float, default=0.0, help="USD per 1M output tokens")
    l.add_argument("--up-to", type=float, default=0.95, help="escalate every request below this confidence")
    l.add_argument("--max-calls", type=int, default=4000)
    l.add_argument("--shard", default="1/1", help="K/N: run only every N-th request, starting at the K-th")
    sub.add_parser("report", help="rebuild results/RESULTS.md and the chart from saved results")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "eval": cmd_eval, "llm": cmd_llm, "report": cmd_report}[a.cmd](a)
