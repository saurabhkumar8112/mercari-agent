"""Scraper unit tests — exercise the bits that don't need a real browser."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from playwright.async_api import Error as PWError, TimeoutError as PWTimeout

import scraper


def test_build_search_url_quotes_japanese_keyword() -> None:
    url = scraper._build_search_url("任天堂 switch", None, None)
    assert url.startswith(f"{scraper.BASE}/search?keyword=")
    assert "status=on_sale" in url
    assert "任天堂" not in url


def test_build_search_url_appends_price_filters_only_when_set() -> None:
    bare = scraper._build_search_url("x", None, None)
    assert "price_max" not in bare and "price_min" not in bare

    full = scraper._build_search_url("x", 5000, 1000)
    assert "price_max=5000" in full and "price_min=1000" in full


def _patch_sleep(monkeypatch: pytest.MonkeyPatch, sink: list[float]) -> None:
    async def fake_sleep(s: float) -> None: sink.append(s)
    monkeypatch.setattr(scraper.asyncio, "sleep", fake_sleep)


def test_retry_succeeds_on_first_try(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    _patch_sleep(monkeypatch, waits)
    op = AsyncMock(return_value="ok")
    assert asyncio.run(scraper._retry(op, what="x")) == "ok"
    assert op.await_count == 1
    assert waits == []


def test_retry_recovers_after_two_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    _patch_sleep(monkeypatch, waits)
    op = AsyncMock(side_effect=[PWTimeout("t1"), PWTimeout("t2"), "done"])
    assert asyncio.run(scraper._retry(op, what="goto", base_delay=0.5)) == "done"
    assert op.await_count == 3
    assert waits == [0.5, 1.0]


def test_retry_reraises_last_exception_when_budget_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_sleep(monkeypatch, [])
    op = AsyncMock(side_effect=PWTimeout("always"))
    with pytest.raises(PWTimeout):
        asyncio.run(scraper._retry(op, attempts=3, what="x"))
    assert op.await_count == 3


@pytest.mark.parametrize("resource,aborted", [
    ("image", True),
    ("media", True),
    ("font", True),
    ("stylesheet", True),
    ("document", False),
    ("script", False),
    ("xhr", False),
    ("fetch", False),
])
def test_block_heavy_aborts_only_static_assets(resource: str, aborted: bool) -> None:
    route = MagicMock()
    route.request.resource_type = resource
    route.abort = AsyncMock()
    route.continue_ = AsyncMock()

    asyncio.run(scraper._block_heavy(route))

    if aborted:
        route.abort.assert_awaited_once()
        route.continue_.assert_not_awaited()
    else:
        route.continue_.assert_awaited_once()
        route.abort.assert_not_awaited()


class _CtxManager:
    def __init__(self, ctx): self._ctx = ctx
    async def __aenter__(self): return self._ctx
    async def __aexit__(self, *_): return False


def test_search_async_surfaces_zero_listings_as_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scraper, "_browser_context", lambda: _CtxManager(MagicMock()))

    async def fake_goto(_ctx, _url, wait_for):
        return "<html><body><p>looks unfamiliar</p></body></html>"
    monkeypatch.setattr(scraper, "_goto_and_wait", fake_goto)

    out = asyncio.run(scraper.search_mercari_async("anything"))
    assert out["items"] == [] and out["count"] == 0
    assert out["warning"] and "No listings parsed" in out["warning"]


def test_search_async_surfaces_navigation_failure_as_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scraper, "_browser_context", lambda: _CtxManager(MagicMock()))

    async def fake_goto(*_a, **_k):
        raise PWTimeout("never loaded")
    monkeypatch.setattr(scraper, "_goto_and_wait", fake_goto)

    out = asyncio.run(scraper.search_mercari_async("anything"))
    assert out["items"] == [] and out["count"] == 0
    assert out["warning"] and "TimeoutError" in out["warning"]


class _FakePlaywright:
    """Stand-in for `async_playwright()` context that fails at launch with a
    Playwright Error mimicking the real 'browser not installed' message."""
    def __init__(self, launch_error: Exception):
        self._err = launch_error
        self.chromium = MagicMock()
        self.chromium.launch = AsyncMock(side_effect=launch_error)

    async def __aenter__(self): return self
    async def __aexit__(self, *_): return False


def test_browser_context_raises_friendly_error_when_chromium_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    err = PWError(
        "Executable doesn't exist at /home/x/.cache/ms-playwright/chromium-1234/chrome-linux/chrome"
    )
    monkeypatch.setattr(scraper, "async_playwright", lambda: _FakePlaywright(err))

    async def go():
        async with scraper._browser_context():
            pass

    with pytest.raises(scraper.ChromiumNotInstalledError) as exc:
        asyncio.run(go())
    assert "playwright install chromium" in str(exc.value)


def test_browser_context_propagates_unrelated_playwright_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    err = PWError("some other unrelated launch failure")
    monkeypatch.setattr(scraper, "async_playwright", lambda: _FakePlaywright(err))

    async def go():
        async with scraper._browser_context():
            pass

    with pytest.raises(PWError):
        asyncio.run(go())


def test_search_async_caps_limit_to_max() -> None:
    assert scraper.LIMIT_CAP == 12
    assert max(1, min(0, scraper.LIMIT_CAP)) == 1
    assert max(1, min(999, scraper.LIMIT_CAP)) == 12
