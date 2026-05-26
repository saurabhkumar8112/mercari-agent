import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "eval: agent behavioural eval (real OpenAI, mocked scraper).")
    config.addinivalue_line("markers", "live: live end-to-end (real OpenAI + real Mercari).")


def pytest_collection_modifyitems(config, items):
    if config.getoption("-m"):
        return
    skip = pytest.mark.skip(reason="needs `-m eval` or `-m live` to opt in")
    for item in items:
        if "eval" in item.keywords or "live" in item.keywords:
            item.add_marker(skip)
