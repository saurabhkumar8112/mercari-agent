"""Async Playwright scraper for Mercari Japan."""
import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, Awaitable, Callable, TypeVar
from urllib.parse import quote_plus

from playwright.async_api import (
    BrowserContext,
    Error as PWError,
    Route,
    TimeoutError as PWTimeout,
    async_playwright,
)

from parser import (
    BASE,
    CONDITION_EN,
    Listing,
    parse_condition,
    parse_search_results,
)

log = logging.getLogger("scraper")

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

NAV_TIMEOUT_MS = 25_000
WAIT_TIMEOUT_MS = 18_000
DETAIL_CONCURRENCY = 4
DEFAULT_LIMIT = 8
LIMIT_CAP = 12

_BROWSER_ARGS = [
    "--disable-dev-shm-usage",
    "--no-sandbox",
    "--disable-gpu",
    "--disable-extensions",
    "--disable-blink-features=AutomationControlled",
]
_BLOCKED_RESOURCES = {"image", "media", "font", "stylesheet"}

HEADED = os.environ.get("MERCARI_HEADED") == "1"
SLOW_MO_MS = int(os.environ.get("MERCARI_SLOW_MO", "0"))

T = TypeVar("T")


async def _block_heavy(route: Route) -> None:
    if route.request.resource_type in _BLOCKED_RESOURCES:
        await route.abort()
    else:
        await route.continue_()


class ChromiumNotInstalledError(RuntimeError):
    """Raised when Playwright is installed but the Chromium binary is missing."""


def _missing_chromium_hint() -> str:
    py = os.path.basename(sys.executable) or "python"
    return (
        "Chromium browser is not installed for Playwright.\n"
        "Playwright's Python package ships only the SDK; the browser binary "
        "must be fetched separately (one-time, ~170MB).\n\n"
        f"Run:    {py} -m playwright install chromium\n\n"
        "On Linux you may additionally need system libs:\n"
        f"        {py} -m playwright install-deps chromium"
    )


@asynccontextmanager
async def _browser_context():
    async with async_playwright() as p:
        try:
            if HEADED:
                # System Chrome for the headed demo; the bundled headless-shell
                # cannot run with a visible window.
                browser = await p.chromium.launch(
                    headless=False, channel="chrome",
                    slow_mo=SLOW_MO_MS, args=_BROWSER_ARGS,
                )
            else:
                browser = await p.chromium.launch(headless=True, args=_BROWSER_ARGS)
        except PWError as e:
            if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
                raise ChromiumNotInstalledError(_missing_chromium_hint()) from e
            raise
        try:
            ctx = await browser.new_context(user_agent=UA, viewport={"width": 1280, "height": 800})
            if not HEADED:
                await ctx.route("**/*", _block_heavy)
            yield ctx
        finally:
            await browser.close()


async def _retry(op: Callable[[], Awaitable[T]], *, attempts: int = 3,
                 base_delay: float = 0.6, what: str = "op") -> T:
    last: BaseException | None = None
    for i in range(attempts):
        try:
            return await op()
        except (PWTimeout, asyncio.TimeoutError) as e:
            last = e
            wait = base_delay * (2 ** i)
            log.warning("%s timed out (%d/%d); backoff %.2fs", what, i + 1, attempts, wait)
        except Exception as e:
            last = e
            wait = base_delay * (2 ** i)
            log.warning("%s raised %s (%d/%d); backoff %.2fs", what, e, i + 1, attempts, wait)
        await asyncio.sleep(wait)
    raise last  # type: ignore[misc]


async def _goto_and_wait(ctx: BrowserContext, url: str, wait_for: str) -> str:
    page = await ctx.new_page()
    try:
        async def go() -> str:
            await page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
            await page.wait_for_selector(wait_for, timeout=WAIT_TIMEOUT_MS)
            return await page.content()
        return await _retry(go, what=f"goto({url})")
    finally:
        await page.close()


def _build_search_url(keyword: str, max_price: int | None, min_price: int | None) -> str:
    url = f"{BASE}/search?keyword={quote_plus(keyword)}&status=on_sale"
    if max_price:
        url += f"&price_max={max_price}"
    if min_price:
        url += f"&price_min={min_price}"
    return url


async def _fetch_condition(ctx: BrowserContext, url: str) -> str:
    try:
        html = await _goto_and_wait(ctx, url, wait_for="h3:has-text('商品の状態')")
    except Exception as e:
        log.warning("condition fetch failed for %s: %s", url, e)
        return "unknown"
    ja = parse_condition(html)
    return CONDITION_EN.get(ja, ja) if ja else "unknown"


async def search_mercari_async(keyword: str, max_price: int | None = None,
                               min_price: int | None = None,
                               limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """Search Mercari Japan; enrich each listing with its condition.

    Returns {"items": list[dict], "count": int, "warning": str | None}.
    Expected failure modes (empty results, layout drift, transient timeouts)
    are surfaced as a warning, not raised.
    """
    limit = max(1, min(limit, LIMIT_CAP))
    url = _build_search_url(keyword, max_price, min_price)
    log.info("search %s limit=%d", url, limit)

    async with _browser_context() as ctx:
        try:
            html = await _goto_and_wait(ctx, url, wait_for='[data-testid="item-cell"]')
        except Exception as e:
            log.warning("search page failed: %s", e)
            return {"items": [], "count": 0,
                    "warning": f"Search page failed to load: {type(e).__name__}"}

        listings = parse_search_results(html)[:limit]
        if not listings:
            return {"items": [], "count": 0,
                    "warning": "No listings parsed from the search page (zero results, layout change, or interstitial)."}

        sem = asyncio.Semaphore(DETAIL_CONCURRENCY)

        async def enrich(l: Listing) -> Listing:
            async with sem:
                cond = await _fetch_condition(ctx, l.url)
            return Listing(name=l.name, price_jpy=l.price_jpy, url=l.url, condition=cond)

        enriched = await asyncio.gather(*(enrich(l) for l in listings))

    return {"items": [l.to_dict() for l in enriched], "count": len(enriched), "warning": None}


def search_mercari(keyword: str, max_price: int | None = None,
                   min_price: int | None = None,
                   limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    return asyncio.run(search_mercari_async(keyword, max_price, min_price, limit))
