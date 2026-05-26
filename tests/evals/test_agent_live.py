"""Live evals — real OpenAI + real Mercari, with fidelity checks against
what the scraper actually returned (no hallucinated listings)."""
import os
import re
from typing import Any

import pytest

import agent

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY"),
        reason="live evals need OPENAI_API_KEY and network",
    ),
]

# Best → worst. English / Japanese values share a tier: scraper returns
# English, the model sometimes translates back.
_CONDITION_TIER = {
    "New, unused": 0, "新品、未使用": 0,
    "Like new": 1, "未使用に近い": 1,
    "No noticeable damage": 2, "目立った傷や汚れなし": 2,
    "Some damage/dirt": 3, "やや傷や汚れあり": 3,
    "Damaged/dirty": 4, "傷や汚れあり": 4,
    "Poor condition": 5, "全体的に状態が悪い": 5,
}

_PRICE_RE = re.compile(r"¥\s*([\d,]+)")
# Condition fragment that follows the second dash on each pick's header line.
_PICK_CONDITION_RE = re.compile(r"\d+\.\s.*?¥\s*[\d,]+\s*[—–-]\s*([^\n*_]+)")
# Numbered pick blocks: from "N." to the next "N." (or end of text).
_PICK_BLOCK_RE = re.compile(r"(?m)^\s*\d+\.\s.*?(?=^\s*\d+\.\s|\Z)", re.DOTALL)
_BLOCK_URL_RE = re.compile(r"https?://jp\.mercari\.com/item/(m\w+)")
_BLOCK_HEADER_RE = re.compile(r"¥\s*[\d,]+\s*[—–\-]+\s*(?P<condition>[^\n*_]+)")


def _prices(text: str) -> list[int]:
    return [int(m.replace(",", "")) for m in _PRICE_RE.findall(text)]


def _condition_tier_of(label: str) -> int:
    for key, tier in _CONDITION_TIER.items():
        if key in label:
            return tier
    return 99  # unmatched — treated as "no signal", never an inversion


def _capture_real_search(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    real = agent.search_mercari
    captured: list[dict[str, Any]] = []

    def wrapper(**kwargs: Any) -> dict[str, Any]:
        result = real(**kwargs)
        captured.append({"args": kwargs, "result": result})
        return result

    monkeypatch.setattr(agent, "search_mercari", wrapper)
    return captured


def _parse_picks(text: str) -> list[dict[str, Any]]:
    picks: list[dict[str, Any]] = []
    for block in _PICK_BLOCK_RE.findall(text):
        m_url = _BLOCK_URL_RE.search(block)
        m_price = _PRICE_RE.search(block)
        m_cond = _BLOCK_HEADER_RE.search(block)
        if not (m_url and m_price):
            continue
        picks.append({
            "url": f"https://jp.mercari.com/item/{m_url.group(1)}",
            "price": int(m_price.group(1).replace(",", "")),
            "condition": m_cond.group("condition").strip().rstrip(".,;") if m_cond else None,
        })
    return picks


def _assert_picks_are_faithful(
    text: str, captured: list[dict[str, Any]], *, require_picks: int = 1
) -> None:
    truth = {item["url"]: item for call in captured for item in call["result"]["items"]}
    assert truth, "scraper never returned any items — cannot grade fidelity"

    picks = _parse_picks(text)
    assert len(picks) >= require_picks, (
        f"expected at least {require_picks} parseable pick(s); got {len(picks)}.\n"
        f"Full reply:\n{text}"
    )

    for i, pick in enumerate(picks, start=1):
        assert pick["url"] in truth, (
            f"pick #{i} URL {pick['url']!r} was NOT in the scraper's real results.\n"
            f"Real URLs:\n  " + "\n  ".join(sorted(truth)) + f"\nFull reply:\n{text}"
        )
        real = truth[pick["url"]]
        assert pick["price"] == real["price_jpy"], (
            f"pick #{i} {pick['url']}: agent reported ¥{pick['price']:,} "
            f"but real listing is ¥{real['price_jpy']:,}.\nFull reply:\n{text}"
        )
        if pick["condition"]:
            claimed = _condition_tier_of(pick["condition"])
            actual = _condition_tier_of(real["condition"])
            if claimed != 99 and actual != 99:
                assert claimed == actual, (
                    f"pick #{i} {pick['url']}: agent reported {pick['condition']!r} "
                    f"(tier {claimed}) but real is {real['condition']!r} (tier {actual}).\n"
                    f"Full reply:\n{text}"
                )


def test_live_english_query_with_budget_returns_real_listings_in_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_real_search(monkeypatch)
    out = agent.run("Nintendo Switch console under 30000 yen")

    prices = _prices(out)
    assert prices and max(prices) <= 30000, f"agent ignored 30000 yen budget; picks={prices}"
    _assert_picks_are_faithful(out, captured)


def test_live_japanese_query_returns_japanese_reply_within_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_real_search(monkeypatch)
    out = agent.run("ポケモンカード ピカチュウ 3000円以内でお願いします")

    assert re.search(r"[぀-ヿ一-鿿]", out), f"expected Japanese reply, got:\n{out}"
    prices = _prices(out)
    assert prices and max(prices) <= 3000, f"agent ignored 3000 yen budget; picks={prices}"
    _assert_picks_are_faithful(out, captured)


def test_live_mixed_language_query_handled_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_real_search(monkeypatch)
    out = agent.run("Nintendo Switch 本体, budget around 25000 yen please")

    prices = _prices(out)
    assert prices and max(prices) <= 30000, f"agent ignored ~25000 yen budget; picks={prices}"
    _assert_picks_are_faithful(out, captured)


def test_live_condition_emphasis_never_inverts_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_real_search(monkeypatch)
    out = agent.run(
        "Nintendo Switch console in the best possible condition. "
        "Money is no issue, I want a pristine one."
    )

    _assert_picks_are_faithful(out, captured, require_picks=2)

    tiers = [_condition_tier_of(c.strip()) for c in _PICK_CONDITION_RE.findall(out)]
    for i in range(1, len(tiers)):
        if tiers[i] == 99 or tiers[i - 1] == 99:
            continue
        assert tiers[i - 1] <= tiers[i], (
            f"condition-emphasis ranking inversion at position {i}: "
            f"tier{tiers[i-1]} above tier{tiers[i]}.\nFull output:\n{out}"
        )
