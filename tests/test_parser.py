"""Parser tests anchored to real Mercari HTML fixtures."""
import pathlib

import pytest

from parser import (
    BASE,
    CONDITIONS,
    Listing,
    parse_condition,
    parse_search_results,
)

FIX = pathlib.Path(__file__).parent / "fixtures"


def _read(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


def test_parse_search_results_extracts_many_listings() -> None:
    assert len(parse_search_results(_read("search_results.html"))) >= 10


def test_every_listing_has_well_formed_fields() -> None:
    for l in parse_search_results(_read("search_results.html")):
        assert l.name and isinstance(l.name, str)
        assert l.price_jpy > 0
        assert l.url.startswith(f"{BASE}/item/")
        assert l.condition is None


def test_parse_search_results_uses_custom_base_url() -> None:
    listings = parse_search_results(_read("search_results.html"), base_url="https://example.test")
    assert listings
    assert all(l.url.startswith("https://example.test/item/") for l in listings)


def test_parse_search_results_on_no_results_page_still_parses_recommendations() -> None:
    for l in parse_search_results(_read("search_empty.html")):
        assert l.price_jpy > 0
        assert l.url.startswith(f"{BASE}/item/")


def test_parse_search_results_on_blank_html() -> None:
    assert parse_search_results("") == []
    assert parse_search_results("<html><body><p>nothing</p></body></html>") == []


def test_parse_search_results_skips_malformed_cells() -> None:
    html = """
    <div data-testid="item-cell"><p>broken</p></div>
    <div data-testid="item-cell">
      <a data-testid="thumbnail-link" href="/item/m999">x</a>
      <div aria-label="ガジェット名の画像 12,500円"></div>
    </div>
    <div data-testid="item-cell">
      <a data-testid="thumbnail-link" href="/notitem/m111">bad path</a>
      <div aria-label="ノイズの画像 100円"></div>
    </div>
    """
    out = parse_search_results(html)
    assert out == [Listing(name="ガジェット名", price_jpy=12500, url=f"{BASE}/item/m999")]


def test_parse_search_results_handles_prices_with_commas_and_no_commas() -> None:
    html = """
    <div data-testid="item-cell">
      <a data-testid="thumbnail-link" href="/item/m1">x</a>
      <div aria-label="A の画像 999円"></div>
    </div>
    <div data-testid="item-cell">
      <a data-testid="thumbnail-link" href="/item/m2">x</a>
      <div aria-label="B の画像 1,234,567円"></div>
    </div>
    """
    assert sorted(l.price_jpy for l in parse_search_results(html)) == [999, 1_234_567]


def test_parse_condition_extracts_canonical_value_from_real_page() -> None:
    assert parse_condition(_read("item_detail.html")) in CONDITIONS


def test_parse_condition_returns_none_without_label() -> None:
    assert parse_condition("<html><body><p>no condition here</p></body></html>") is None


@pytest.mark.parametrize("value", CONDITIONS)
def test_parse_condition_recognises_every_canonical_value(value: str) -> None:
    html = f"""
    <section>
      <div><div><h3>商品の状態</h3></div></div>
      <div>{value}</div>
    </section>
    """
    assert parse_condition(html) == value


def test_listing_to_dict_emits_unknown_when_condition_missing() -> None:
    assert Listing("x", 100, f"{BASE}/item/m1").to_dict() == {
        "name": "x", "price_jpy": 100, "url": f"{BASE}/item/m1", "condition": "unknown",
    }
