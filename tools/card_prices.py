"""Card prices for estimating what a deck costs to buy.

Prices come from the Scryfall oracle dump the GA already loads for land
classification (`reports/scryfall-cache/oracle-cards.jsonl.gz`): one record per
card, whose `prices.usd` belongs to the printing Scryfall picked for that
oracle card, so it is a rough estimate rather than the cheapest printing.
Basic lands are free. A card with no USD price is reported as unpriced instead
of counting as zero.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

PRICE_FIELDS = ("usd", "usd_foil", "usd_etched")


def _card_price(obj: dict) -> float | None:
    prices = obj.get("prices") or {}
    for field in PRICE_FIELDS:
        try:
            value = prices.get(field)
            if value not in (None, ""):
                return float(value)
        except (TypeError, ValueError):
            continue
    return None


def load_prices(oracle_gz: Path) -> dict[str, float | None]:
    """card name -> USD price (None when unpriced; 0.0 for basic lands).

    Double-faced cards are keyed by the full "A // B" name and by each face,
    since decks and the engine name them either way."""
    prices: dict[str, float | None] = {}
    with gzip.open(oracle_gz, "rt") as fp:
        for line in fp:
            obj = json.loads(line)
            name = obj.get("name")
            if not name:
                continue
            basic = "Basic Land" in (obj.get("type_line") or "")
            price = 0.0 if basic else _card_price(obj)
            prices[name] = price
            if " // " in name:
                for face in name.split(" // "):
                    prices.setdefault(face.strip(), price)
    return prices


def deck_cost(counts: dict[str, int],
              prices: dict[str, float | None]) -> tuple[float, int]:
    """(estimated USD cost, number of distinct cards with no price)."""
    total, unpriced = 0.0, 0
    for card, n in counts.items():
        if n <= 0:
            continue
        price = prices.get(card)
        if price is None:
            unpriced += 1
        else:
            total += price * n
    return round(total, 2), unpriced
