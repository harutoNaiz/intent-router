"""CLINC150 (Larson et al., EMNLP 2019), "full" variant: 150 intents plus an out-of-scope (oos) class.

License: CC BY 3.0 (https://github.com/clinc/oos-eval). Not committed here; `fetch()` downloads it from a pinned commit
and checks the hash, so every run uses the same bytes.

  train  15,000 in-scope + 100 oos     val  3,000 + 100     test  4,500 + 1,000
"""
import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

URL = ("https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/"
       "data_full.json")
SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
OOS = "oos"


def data_dir() -> Path:
    return Path(os.environ.get("INTENT_ROUTER_DATA", Path(__file__).resolve().parent.parent / "data"))


@dataclass
class Split:
    texts: list
    labels: list

    def __len__(self):
        return len(self.texts)


def fetch() -> Path:
    path = data_dir() / "clinc150_full.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{path} has sha256 {digest}, expected {SHA256}; delete it and fetch again")
    return path


def load(path: Path | None = None) -> dict:
    """{"train", "val", "test"}: each split includes its oos examples, labelled "oos"."""
    raw = json.loads(Path(path or fetch()).read_text(encoding="utf-8"))
    out = {}
    for name in ("train", "val", "test"):
        rows = raw[name] + raw[f"oos_{name}"]
        out[name] = Split([t for t, _ in rows], [l for _, l in rows])
    return out
