"""Agent unit tests — OpenAI client and scraper both mocked."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import APIError, RateLimitError

import agent


def test_validate_tool_args_accepts_minimum_valid_call() -> None:
    args, err = agent._validate_tool_args('{"keyword":"任天堂"}')
    assert err is None and args == {"keyword": "任天堂"}


def test_validate_tool_args_accepts_full_call() -> None:
    args, err = agent._validate_tool_args(
        '{"keyword":"switch","max_price":25000,"min_price":1000,"limit":5}'
    )
    assert err is None
    assert args == {"keyword": "switch", "max_price": 25000, "min_price": 1000, "limit": 5}


def test_validate_tool_args_rejects_broken_json() -> None:
    _, err = agent._validate_tool_args("{not json")
    assert err and "valid JSON" in err


def test_validate_tool_args_rejects_non_object_payload() -> None:
    _, err = agent._validate_tool_args("[1,2,3]")
    assert err == "tool arguments must be a JSON object"


def test_validate_tool_args_rejects_empty_keyword() -> None:
    _, err = agent._validate_tool_args('{"keyword":"   "}')
    assert err and "keyword" in err


def test_validate_tool_args_rejects_missing_keyword() -> None:
    _, err = agent._validate_tool_args('{"limit":3}')
    assert err and "keyword" in err


@pytest.mark.parametrize("payload", [
    '{"keyword":"a","max_price":0}',
    '{"keyword":"a","min_price":-1}',
    '{"keyword":"a","limit":"5"}',
    '{"keyword":"a","limit":true}',  # bool is int subclass in Python; must be rejected
])
def test_validate_tool_args_rejects_bad_numerics(payload: str) -> None:
    args, err = agent._validate_tool_args(payload)
    assert args is None and err is not None


def test_validate_tool_args_rejects_inverted_price_range() -> None:
    _, err = agent._validate_tool_args('{"keyword":"x","min_price":500,"max_price":100}')
    assert err == "min_price must be <= max_price"


def test_dispatch_tool_rejects_unknown_tool() -> None:
    assert agent._dispatch_tool("nope", "{}") == {"error": "unknown tool: nope"}


def test_dispatch_tool_surfaces_arg_validation_error() -> None:
    out = agent._dispatch_tool("search_mercari", "not json")
    assert "error" in out and "JSON" in out["error"]


def test_dispatch_tool_invokes_scraper(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def fake_search(**kwargs):
        seen.update(kwargs)
        return {"items": [{"name": "x", "price_jpy": 1, "url": "u", "condition": "Like new"}],
                "count": 1, "warning": None}

    monkeypatch.setattr(agent, "search_mercari", fake_search)
    out = agent._dispatch_tool("search_mercari", '{"keyword":"switch","max_price":10000}')
    assert out["count"] == 1
    assert seen == {"keyword": "switch", "max_price": 10000}


def test_dispatch_tool_wraps_scraper_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**_): raise RuntimeError("playwright sad")
    monkeypatch.setattr(agent, "search_mercari", boom)
    out = agent._dispatch_tool("search_mercari", '{"keyword":"x"}')
    assert "error" in out and "playwright sad" in out["error"]


def _rate_limit_error() -> RateLimitError:
    resp = MagicMock(); resp.request = MagicMock()
    return RateLimitError("429", response=resp, body=None)


def _api_error() -> APIError:
    return APIError("nope", request=MagicMock(), body=None)


def test_chat_with_retry_recovers_after_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent.time, "sleep", lambda _s: None)
    client = MagicMock()
    client.chat.completions.create.side_effect = [_rate_limit_error(), _rate_limit_error(), "ok"]
    assert agent._chat_with_retry(client, model="m", messages=[]) == "ok"
    assert client.chat.completions.create.call_count == 3


def test_chat_with_retry_raises_after_exhausting_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent.time, "sleep", lambda _s: None)
    monkeypatch.setattr(agent, "OPENAI_MAX_ATTEMPTS", 2)
    client = MagicMock()
    client.chat.completions.create.side_effect = [_rate_limit_error(), _rate_limit_error()]
    with pytest.raises(RuntimeError, match="exceeded"):
        agent._chat_with_retry(client, model="m", messages=[])


def test_chat_with_retry_does_not_retry_non_transient(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    client.chat.completions.create.side_effect = _api_error()
    with pytest.raises(APIError):
        agent._chat_with_retry(client, model="m", messages=[])
    assert client.chat.completions.create.call_count == 1


def _msg(content=None, tool_calls=None):
    m = MagicMock()
    m.content = content
    m.tool_calls = tool_calls or []
    m.model_dump.return_value = {
        "role": "assistant",
        "content": content,
        "tool_calls": [{"id": tc.id, "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                       for tc in (tool_calls or [])],
    }
    return m


def _tool_call(id_: str, name: str, args: dict):
    return SimpleNamespace(id=id_, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _resp(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_run_golden_path(monkeypatch: pytest.MonkeyPatch) -> None:
    tc = _tool_call("call_1", "search_mercari", {"keyword": "任天堂"})
    responses = iter([_resp(_msg(tool_calls=[tc])),
                      _resp(_msg(content="Here are 3 picks."))])

    client = MagicMock()
    client.chat.completions.create.side_effect = lambda **_: next(responses)
    monkeypatch.setattr(agent, "OpenAI", lambda: client)
    monkeypatch.setattr(agent, "search_mercari",
                        lambda **_: {"items": [{"name": "n", "price_jpy": 1, "url": "u", "condition": "Like new"}],
                                     "count": 1, "warning": None})
    assert agent.run("Nintendo Switch please") == "Here are 3 picks."
    assert client.chat.completions.create.call_count == 2


def test_run_returns_budget_message_when_model_never_finalises(monkeypatch: pytest.MonkeyPatch) -> None:
    def make_resp(*_a, **_k):
        return _resp(_msg(tool_calls=[_tool_call("c", "search_mercari", {"keyword": "x"})]))
    client = MagicMock()
    client.chat.completions.create.side_effect = make_resp
    monkeypatch.setattr(agent, "OpenAI", lambda: client)
    monkeypatch.setattr(agent, "search_mercari", lambda **_: {"items": [], "count": 0, "warning": "x"})
    monkeypatch.setattr(agent, "TOOL_BUDGET", 3)
    out = agent.run("buy something")
    assert "tool-call budget" in out
    assert client.chat.completions.create.call_count == 3


def test_run_feeds_arg_validation_error_back_to_model(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = SimpleNamespace(id="c1", function=SimpleNamespace(name="search_mercari", arguments="not json"))
    good = _tool_call("c2", "search_mercari", {"keyword": "switch"})
    responses = iter([
        _resp(_msg(tool_calls=[bad])),
        _resp(_msg(tool_calls=[good])),
        _resp(_msg(content="done")),
    ])
    client = MagicMock()
    client.chat.completions.create.side_effect = lambda **_: next(responses)
    monkeypatch.setattr(agent, "OpenAI", lambda: client)
    monkeypatch.setattr(agent, "search_mercari", lambda **_: {"items": [], "count": 0, "warning": None})
    assert agent.run("x") == "done"
