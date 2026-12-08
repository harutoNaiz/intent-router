"""Embedding tier (sentence embeddings + logistic regression): behind a flag, because the model alone needs more memory
than the 7 GB development laptop can spare most of the time. Refuses to start below MIN_FREE_GB."""
MIN_FREE_GB = 3.0


def check_resources(min_free_gb: float = MIN_FREE_GB):
    try:
        import psutil
    except ImportError:
        raise SystemExit("pip install psutil (needed to check free memory before loading a model)")
    free = psutil.virtual_memory().available / 2 ** 30
    if free < min_free_gb:
        raise SystemExit(f"only {free:.1f} GB free; the embedding tier needs {min_free_gb} GB")
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        raise SystemExit("pip install sentence-transformers (pulls in torch, ~1 GB)")
