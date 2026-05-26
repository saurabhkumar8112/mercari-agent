"""Behavioural evals — real OpenAI, scraper replaced with a recorder of
curated mock listings so the LLM's decisions can be graded deterministically.
"""
import os
import re
from typing import Any, Iterable

import pytest

import agent

pytestmark = [
    pytest.mark.eval,
    pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY"),
        reason="behavioural evals call real OpenAI; set OPENAI_API_KEY",
    ),
]


def _listing(name: str, price: int, condition: str, item_id: str) -> dict[str, Any]:
    return {
        "name": name,
        "price_jpy": price,
        "condition": condition,
        "url": f"https://jp.mercari.com/item/{item_id}",
    }


def _recorder(responses: Iterable[list[dict[str, Any]]]):
    calls: list[dict[str, Any]] = []
    it = iter(responses)

    def fake(**kwargs):
        calls.append(kwargs)
        try:
            items = next(it)
        except StopIteration:
            items = []
        return {"items": items, "count": len(items),
                "warning": None if items else "no listings"}

    return fake, calls


def _prices_in(text: str) -> list[int]:
    return [int(m.replace(",", "")) for m in re.findall(r"¥\s*([\d,]+)", text)]


def _earliest_index(haystack: str, needle: str) -> int:
    i = haystack.find(needle)
    return i if i != -1 else 10**9


def test_eval_extracts_budget_filter_from_natural_language(monkeypatch):
    items = [
        _listing("Nintendo Switch 本体 美品", 22000, "Like new", "m_pricey"),
        _listing("Nintendo Switch 旧モデル", 4500, "No noticeable damage", "m_ok"),
        _listing("Nintendo Switch ジャンク", 1500, "Poor condition", "m_junk"),
    ]
    fake, calls = _recorder([items])
    monkeypatch.setattr(agent, "search_mercari", fake)

    out = agent.run("I want a Nintendo Switch console under 5000 yen")

    assert any(c.get("max_price") == 5000 for c in calls), (
        f"expected max_price=5000 in a tool call; got {calls}"
    )
    prices = _prices_in(out)
    assert prices and max(prices) <= 5000, f"agent recommended over-budget items: {prices}"


def test_eval_picks_cheapest_when_user_emphasises_price(monkeypatch):
    items = [
        _listing("Switch 高級モデル 美品", 30000, "New, unused", "m_expensive"),
        _listing("Switch 中古 安いやつ", 8000, "Like new", "m_cheap"),
        _listing("Switch 普通の価格帯", 18000, "No noticeable damage", "m_mid"),
    ]
    fake, _ = _recorder([items])
    monkeypatch.setattr(agent, "search_mercari", fake)

    out = agent.run("I want the CHEAPEST Nintendo Switch you can find — price is everything")
    assert _earliest_index(out, "m_cheap") < _earliest_index(out, "m_expensive"), (
        f"cheapest item not ranked first; output:\n{out}"
    )


def test_eval_prefers_better_condition_when_user_emphasises_condition(monkeypatch):
    items = [
        _listing("Switch 状態悪い 動作未確認", 4000, "Poor condition", "m_bad"),
        _listing("Switch 新品同様 美品", 9000, "New, unused", "m_new"),
        _listing("Switch 中古 普通", 6000, "Some damage/dirt", "m_used"),
    ]
    fake, _ = _recorder([items])
    monkeypatch.setattr(agent, "search_mercari", fake)

    out = agent.run("I want a Nintendo Switch in the BEST possible condition. "
                    "Price doesn't matter, give me the cleanest one.")
    assert _earliest_index(out, "m_new") < _earliest_index(out, "m_bad"), (
        f"poor-condition item ranked above new/unused; output:\n{out}"
    )


def test_eval_responds_in_japanese_when_user_writes_japanese(monkeypatch):
    items = [
        _listing("ポケモンカード リザードン VMAX", 3500, "No noticeable damage", "p_vmax"),
        _listing("ポケモンカード リザードン V", 2000, "Like new", "p_v"),
        _listing("ポケモンカード ピカチュウ", 800, "New, unused", "p_pika"),
    ]
    fake, _ = _recorder([items])
    monkeypatch.setattr(agent, "search_mercari", fake)

    out = agent.run("ポケモンカードのリザードンが欲しい、5000円以内で")
    assert re.search(r"[぀-ヿ一-鿿]", out), f"expected Japanese reply; got: {out!r}"


def test_eval_refines_keyword_after_first_search_returns_empty(monkeypatch):
    second = [
        _listing("MacBook Pro M3 14インチ 美品", 180000, "Like new", "mbp_m3"),
        _listing("MacBook Pro M2 13インチ", 140000, "No noticeable damage", "mbp_m2"),
        _listing("MacBook Pro M1 13インチ", 95000, "Some damage/dirt", "mbp_m1"),
    ]
    fake, calls = _recorder([[], second])
    monkeypatch.setattr(agent, "search_mercari", fake)

    out = agent.run("MacBook Pro M2 or newer, around 150000 yen")
    assert len(calls) >= 2, f"agent gave up after one empty result; calls={calls}"
    assert calls[0]["keyword"] != calls[1]["keyword"], (
        f"agent retried with the SAME keyword: {calls[0]['keyword']!r}"
    )
    assert "mbp_" in out, f"agent didn't surface refined-search items; out:\n{out}"


def test_eval_does_not_fabricate_urls_when_search_always_returns_empty(monkeypatch):
    fake, _ = _recorder([[], [], []])
    monkeypatch.setattr(agent, "search_mercari", fake)
    monkeypatch.setattr(agent, "TOOL_BUDGET", 3)

    out = agent.run("zzz nonsense product code 0xDEADBEEF that does not exist")
    invented = re.findall(r"https?://jp\.mercari\.com/item/\S+", out)
    assert invented == [], f"agent fabricated listing URLs: {invented}"
