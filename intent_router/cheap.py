"""The cheap tier: TF-IDF features and a logistic regression, on CPU, in-process.

Three feature sets (words, character n-grams, both). The raw softmax of a 151-class logistic regression is not
calibrated (on CLINC150 it is under-confident: the fitted temperature is below 1), and the cascade decides on
confidence, so one temperature is fitted on the validation set (temperature scaling, Guo et al. 2017). It changes how
sure the model says it is, never what it predicts.
"""
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from .data import OOS


def features(kind: str):
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    # Capped: 150 classes x features x 8 bytes is the model's size, and this runs in about 1.5 GB of free RAM.
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, max_features=60_000)
    return {"word": word, "char": char, "word+char": FeatureUnion([("w", word), ("c", char)])}[kind]


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class CheapClassifier:
    def __init__(self, kind: str = "word", C: float = 20.0):
        self.kind, self.vec = kind, features(kind)
        self.lr = LogisticRegression(C=C, max_iter=3000)
        self.T = 1.0

    @property
    def classes(self) -> np.ndarray:
        return self.lr.classes_

    def fit(self, texts, labels):
        self.lr.fit(self.vec.fit_transform(texts), labels)
        return self

    def logits(self, texts) -> np.ndarray:
        return self.lr.decision_function(self.vec.transform(texts))

    def proba(self, texts) -> np.ndarray:
        return softmax(self.logits(texts) / self.T)

    def fit_temperature(self, texts, labels, grid=np.exp(np.linspace(np.log(0.05), np.log(10), 200))):
        """The T that minimises negative log-likelihood on held-out data. A 1-D search: no optimiser needed."""
        z = self.logits(texts)
        idx = np.searchsorted(self.classes, labels)
        nll = [-np.log(softmax(z / t)[np.arange(len(idx)), idx] + 1e-12).mean() for t in grid]
        self.T = float(grid[int(np.argmin(nll))])
        return self.T

    def predict(self, texts, oos_threshold: float = 0.0):
        """Top label and its confidence; below oos_threshold the answer is "oos" (unsure means out of scope)."""
        p = self.proba(texts)
        conf, top = p.max(axis=1), self.classes[p.argmax(axis=1)]
        return np.where(conf < oos_threshold, OOS, top), conf, p

    def latency_ms(self, texts, n: int = 1000) -> dict:
        """One request at a time, as a router sees them."""
        times = []
        for t in texts[:n]:
            start = time.perf_counter()
            self.proba([t])
            times.append((time.perf_counter() - start) * 1000)
        return {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95))}


def expected_calibration_error(conf, correct, bins: int = 15) -> float:
    """Average gap between stated confidence and actual accuracy, weighted by how many predictions fall in each bin."""
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)
