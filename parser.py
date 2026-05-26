"""Pure HTML parsers for Mercari Japan — I/O-free, fixture-testable."""
import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

BASE = "https://jp.mercari.com"

# Mercari's six canonical condition values, ordered best → worst.
CONDITIONS = (
    "新品、未使用",
    "未使用に近い",
    "目立った傷や汚れなし",
    "やや傷や汚れあり",
    "傷や汚れあり",
    "全体的に状態が悪い",
)
CONDITION_EN = {
    "新品、未使用": "New, unused",
    "未使用に近い": "Like new",
    "目立った傷や汚れなし": "No noticeable damage",
    "やや傷や汚れあり": "Some damage/dirt",
    "傷や汚れあり": "Damaged/dirty",
    "全体的に状態が悪い": "Poor condition",
}

# aria-label on every thumbnail: "{name}の画像 {price_with_commas}円".
_LABEL_RE = re.compile(r"^(?P<name>.+?)の画像\s+(?P<price>[\d,]+)円$")


@dataclass(frozen=True, slots=True)
class Listing:
    name: str
    price_jpy: int
    url: str
    condition: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "price_jpy": self.price_jpy,
            "url": self.url,
            "condition": self.condition or "unknown",
        }


def parse_search_results(html: str, base_url: str = BASE) -> list[Listing]:
    soup = BeautifulSoup(html, "html.parser")
    out: list[Listing] = []
    for cell in soup.select('[data-testid="item-cell"]'):
        link = cell.select_one('a[data-testid="thumbnail-link"]')
        label_el = cell.find(attrs={"aria-label": _LABEL_RE})
        if not (link and label_el):
            continue
        href = link.get("href", "")
        if not href.startswith("/item/"):
            continue
        m = _LABEL_RE.match(label_el["aria-label"])
        if not m:
            continue
        out.append(Listing(
            name=m.group("name").strip(),
            price_jpy=int(m.group("price").replace(",", "")),
            url=f"{base_url}{href}",
        ))
    return out


def parse_condition(html: str) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    h3 = soup.find("h3", string="商品の状態")
    if h3 is None:
        return None
    node = h3
    for _ in range(6):  # walk up; sibling block holds the value
        node = node.parent
        if node is None:
            return None
        text = node.get_text(" ", strip=True)
        for c in CONDITIONS:
            if c in text:
                return c
    return None
