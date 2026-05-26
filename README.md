# Mercari Japan AI Shopper

A Python agent that takes a natural-language shopping request, searches
Mercari Japan (`jp.mercari.com`), and recommends the top 3 listings with
reasons — built directly on the OpenAI tool-calling API, no agent framework.

```
$ python agent.py "Nintendo Switch console under 25000 yen, good condition"

1. Nintendo Switch 本体 グレー — ¥14,000 — No noticeable damage
   https://jp.mercari.com/item/m44039689701
   Why: 価格が手頃で状態も良好です。
```

## Architecture

Three modules, one clear seam between layers:

```
agent.py    OpenAI tool-calling loop, retry/backoff, arg validation, prompt
            └── calls →
scraper.py  Async Playwright. Browser lifecycle, retries, concurrent fetches
            └── calls →
parser.py   Pure HTML → Listing parsers. Zero I/O. Fully unit-testable.
```

The agent owns the conversation and the LLM contract. The scraper owns the
browser. The parser owns the DOM contract. None of them know about the
others' failure modes — each surfaces problems in its own vocabulary.

### Why these boundaries

- **Pure parser** (no I/O) lets us pin scraper behaviour to real Mercari HTML
  fixtures in tests. If Mercari changes their DOM, `pytest` fails loudly
  *before* you deploy, instead of the live scraper failing silently.
- **Async scraper** means the N detail-page fetches (needed for the
  `商品の状態` condition value, which isn't on the search grid) run
  concurrently under a semaphore — typical wall-clock dropped from ~30s
  serial to ~12s for `limit=8`.
- **Thin agent** keeps the model in charge of intent → query translation,
  refinement, and ranking. One tool, four arguments, validated at the
  boundary.

## Robustness story

What happens when things go wrong (the only kind of code worth talking about):

| Failure | Behavior |
|---|---|
| Mercari changes a hashed CSS class | Unaffected. Parser keys off stable `data-testid` / `aria-label` attributes. Pinned to real-HTML fixtures in tests. |
| Search page times out / hangs | `_retry` with exponential backoff (3 attempts, 0.6s base). On final failure, returns `{items: [], warning: "...TimeoutError..."}` — agent retries with refined query. |
| Detail page fails | Per-item; item is returned with `condition: "unknown"` instead of dropping the whole result set. |
| Mercari shows recommendations for a no-match query | Parser is faithful (returns whatever Mercari rendered); system prompt instructs the model to flag low relevance and refine once. |
| OpenAI rate-limit / 5xx / connection blip | `_chat_with_retry` retries up to 4× with exponential backoff. Non-transient `APIError` is re-raised — we don't mask real bugs. |
| Model emits malformed tool arguments (broken JSON, wrong types, `min_price > max_price`) | Caught in `_validate_tool_args`, fed back as `{"error": ...}` in the tool result so the model self-corrects within budget. |
| Model loops forever in tool calls | Hard cap `TOOL_BUDGET` (default 5); on exhaustion, returns a plain "couldn't settle" message — never silently spins. |
| Prompt injection via seller-supplied listing titles | System prompt explicitly fences tool output as "untrusted user-generated content" the model must not treat as instructions. |

### Memory / latency posture

Playwright + Chromium is heavy, so:

- **Static assets blocked at the network layer** (`image`, `media`, `font`,
  `stylesheet`) via a context-level route handler. Mercari is image-heavy;
  this drops bandwidth ~80% and noticeably trims RAM.
- **Single browser, single context per `search_mercari` call.** N pages
  opened concurrently under `Semaphore(DETAIL_CONCURRENCY)` (default 4) so
  peak memory is bounded by concurrency, not by `limit`.
- **No `sleep()`.** Element appearance awaited with `wait_for_selector`
  (Playwright's MutationObserver primitive), which resolves the instant the
  DOM is ready instead of burning fixed time budget.
- **Chromium launch flags** trim startup overhead and disable features we
  don't use (`--disable-dev-shm-usage`, `--no-sandbox`, `--disable-gpu`,
  `--disable-extensions`).

## Setup

Python 3.10+ required.

**1. Install Python dependencies**

```bash
pip install -r requirements.txt
```

**2. Install the Chromium browser binary** *(required — this is not optional)*

The scraper drives a real browser via Playwright. The `playwright` Python
package on PyPI only ships the SDK; the actual Chromium binary (~170MB)
is fetched separately, one time:

```bash
python -m playwright install chromium
```

Works on macOS, Linux, and Windows. On Linux you may also need system
libs (one extra command, requires sudo):

```bash
python -m playwright install-deps chromium
```

If you skip this step the agent will detect it on first run and print
the exact command to run — but you'll save a round-trip by doing it now.

**3. Set your OpenAI API key**

```bash
export OPENAI_API_KEY=sk-...        # macOS / Linux
setx  OPENAI_API_KEY "sk-..."       # Windows (new shell)
```

## Usage

```bash
python agent.py "Nintendo Switch console under 25000 yen"
python agent.py "ポケモンカード リザードン 5000円以内 状態の良いもの"
python agent.py                       # interactive prompt
```

### Env knobs

| Var | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | (required) | OpenAI auth. |
| `MERCARI_MODEL` | `gpt-4o-mini` | Override model. |
| `MERCARI_TOOL_BUDGET` | `5` | Max model↔tool round-trips per request. |
| `MERCARI_LOG` | `INFO` | Log level (DEBUG/INFO/WARN/ERROR). |

## Tests

Three layers, opt-in by marker. Unit tests run on every commit; evals run on
demand because they cost API tokens.

```bash
pip install -r requirements-dev.txt

# Unit tests — hermetic, 0.6s, no network, no API key needed.
pytest tests/

# Agent behavioural evals — real OpenAI, scraper mocked. Grades agent decisions.
OPENAI_API_KEY=... pytest tests/ -m eval

# Live end-to-end smoke — real OpenAI + real Mercari.
OPENAI_API_KEY=... pytest tests/ -m live

# Everything that requires a key.
OPENAI_API_KEY=... pytest tests/ -m "eval or live"
```

### Layer 1 — Unit tests (53, ~0.6s, hermetic)

Verify the plumbing. Mocks everything external.

- **parser** (16): real-HTML fixtures captured from live Mercari, malformed
  cells, every canonical condition value, missing labels, blank HTML.
- **scraper** (15): URL building, retry behaviour (succeed/recover/exhaust),
  resource-blocking predicate, failure-mode warnings — all without a browser.
- **agent** (22): every arg-validation rejection path, tool dispatch,
  OpenAI transient-retry recovery, non-transient propagation, budget
  exhaustion, arg-error feedback loop, golden path with mocked OpenAI+scraper.

### Layer 2 — Agent behavioural evals (6, ~17s, real OpenAI)

The unit suite cannot answer "does the agent make *good decisions*?" — that
question requires running the actual LLM. These evals do.

The pattern is **teacher / student**: I (the engineer) curate the input data
and pre-declare what a correct decision looks like; the agent (student) runs
against that data with the real model; assertions grade its output. The
scraper is replaced with a recorder so listing churn never makes a test
flaky, and so the recorder can capture exactly which tool arguments the
agent passed.

Each eval pins **one** behavioural contract:

| # | Contract being graded |
|---|---|
| 1 | Budget extraction: "under 5000 yen" → `max_price=5000` in tool args, and no over-budget items in the picks. |
| 2 | Ranking under price emphasis: "the CHEAPEST" → cheapest item is pick #1. |
| 3 | Ranking under condition emphasis: "best condition, price doesn't matter" → best-condition item is pick #1, not the cheap broken one. |
| 4 | Language matching: Japanese input → Japanese reply (CJK characters present). |
| 5 | Refinement: first search returns empty → agent retries with a *different* keyword instead of giving up. |
| 6 | No fabrication: search always returns empty → output has zero Mercari URLs (no hallucinated listings). |

Eval #3 caught a real model issue on first run — gpt-4o-mini was defaulting
to price-ascending despite explicit user emphasis on condition — and drove
a system-prompt change (the explicit best→worst condition scale and
"user emphasis dominates" rule). That is the loop these evals exist to
enable.

### Layer 3 — Live evals (4, ~85s, real OpenAI + real Mercari)

End-to-end runs against real Mercari Japan + real OpenAI. Assertions are
deliberately *weak* on listing-specific data (URLs, exact prices change
minute-to-minute) and *strict* on the contracts that matter. Each query is
chosen from a category with thousands of standing listings so the test isn't
fighting catalog churn.

| # | Query | Verifies |
|---|---|---|
| 1 | `"Nintendo Switch console under 30000 yen"` (English + yen budget) | Real Mercari URLs in output; every priced pick ≤ 30k (+5k slack for shipping/markdown rendering). |
| 2 | `"ポケモンカード ピカチュウ 3000円以内でお願いします"` (Japanese-only) | Real URLs; reply contains hiragana/katakana/CJK ideographs (the model didn't silently switch to English); budget honoured. |
| 3 | `"Nintendo Switch 本体, budget around 25000 yen please"` (mixed EN/JA) | Real URLs and budget honoured — the real-world code-switching shape doesn't break tool args or output. |
| 4 | `"…best possible condition. Money is no issue, I want a pristine one."` | The picks' conditions are **non-decreasing in quality** down the list — i.e. no later pick has better condition than an earlier one. This validates the system-prompt contract that hermetic eval #3 introduced, against actual Mercari listing distributions. |

Eval #4 is the one to highlight: hermetic eval #3 (with mocked data) drove a
prompt change for condition-ranking. This live counterpart proves the
contract still holds when the agent sees real, noisy, mostly-similar
Mercari conditions — not just my designed listings.

Together, this layer catches the failure modes mocks can't: Playwright
launch breakage, Mercari `data-testid` contract drift, OpenAI auth, the
agent's *actual* obedience to budgets and language under real data.

## Design Choices

1. **OpenAI tool calling, no agent framework.** The homework forbids
   LangChain/LangGraph etc., and the loop is ~20 lines — adding a framework
   would only obscure it.
2. **One tool, four arguments.** `search_mercari(keyword, max_price,
   min_price, limit)`. The model handles intent → query translation and
   ranking. Extra tools (e.g. separate "translate" or "rank") would add
   surface area without adding capability.
3. **Playwright over `requests`.** Mercari's grid is client-rendered by
   Next.js; `requests` sees an empty shell. Playwright is the right tool.
4. **Stable selectors only.** `data-testid="item-cell"`,
   `data-testid="thumbnail-link"`, and the `aria-label` on the thumbnail
   (format: `{name}の画像 {price}円`) are public-contract attributes that
   survive deploys. Hashed Next.js classes (`.number__6b270ca7`) are
   explicitly avoided.
5. **Condition extraction from detail pages.** Not present on the search
   grid. The h3 with text `商品の状態` is the stable anchor; we walk up to
   the sibling block and match against Mercari's six canonical condition
   strings. This is robust to wrapper-class changes.
6. **Japanese-first prompting.** Mercari Japan returns dramatically better
   matches for Japanese queries; the system prompt nudges the model to
   translate.

## Potential Improvements

- **Cookie/session reuse across calls** via a persistent browser context
  (cheaper warm starts).
- **Richer filters**: brand id, category id, item_condition_id are Mercari
  URL params — letting the agent pre-filter beats post-ranking on broad
  queries.
- **Seller ratings**: detail page exposes a star count; could be a
  tie-breaker. Skipped here because the spec marks it optional and each
  added field is another DOM contract to maintain.
- **Result caching**: memoize `(keyword, filters) → results` per session so
  the model can iterate cheaply.
- **Pagination**: only the first page is read; could follow `page=2..N` when
  the user explicitly asks for more.
- **Detail-page condition via a single richer endpoint**: Mercari's mobile
  app uses a JSON API; reverse-engineering it would eliminate Playwright
  entirely. Not done here to stay within "use the public site" spirit.
