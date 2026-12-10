"""sha256 of the cheap tier's test predictions without the latency field, which differs per machine.

Two `eval` runs that agree on every request's candidates and confidence give the same hash, so LLM answers made
from one machine's predictions can be checked against another's before they are combined in a report.
"""
import hashlib
import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/test_predictions.jsonl")
h = hashlib.sha256()
for line in path.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    h.update(json.dumps([r["i"], r["truth"], r["top"], round(r["conf"], 6)]).encode())
print(h.hexdigest(), path.as_posix())
