import pytest

from intent_router.cli import shard
from intent_router.llm import OpenAICompatible


def test_shards_split_the_requests_without_overlap():
    assert shard("1/1") == (0, 1) and shard("4/4") == (3, 4)
    slices = [{i for i in range(10) if i % n == k} for k, n in (shard(f"{j}/3") for j in (1, 2, 3))]
    assert set().union(*slices) == set(range(10)) and sum(map(len, slices)) == 10
    with pytest.raises(SystemExit):
        shard("0/4")


def test_a_local_server_needs_no_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    c = OpenAICompatible("qwen3:4b-instruct", "http://localhost:11434/v1", "none")
    assert "Authorization" not in c._headers and c.url.endswith("/v1/chat/completions")
    with pytest.raises(SystemExit):
        OpenAICompatible("m", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")
