"""Links to item pictures for the demo, from the Dark Souls Wiki on Fandom.

The pictures are the game's own item icons (FromSoftware). They are *linked*, not
copied: this module stores only their URLs, and the viewer's browser loads each
picture from the wiki's image server. The links come from the wiki's MediaWiki API (its
robots.txt allows it): every page of the Dark Souls III item categories with its main
picture, one request at a time with a pause in between.

    uv run python -m ds3_build_advisor.data.images   # writes resources/item_images.json
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ds3_build_advisor.data.bosses import WIKI, WIKI_API

if TYPE_CHECKING:  # httpx is only needed to fetch the links, not to serve them
    import httpx

logger = logging.getLogger(__name__)

IMAGE_TABLE = Path(__file__).resolve().parents[1] / "resources" / "item_images.json"
THUMB_WIDTH = 128  # pixels: sharp enough for the demo's 44 px tiles on high-density screens

# Catalog table -> the wiki categories its items live in.
CATEGORIES = {
    "weapons": ["Dark Souls III: Weapons", "Dark Souls III: Shields",
                "Dark Souls III: Catalysts", "Dark Souls III: Talismans"],
    "armor": ["Dark Souls III: Armor"],
    "rings": ["Dark Souls III: Rings"],
    "spells": ["Dark Souls III: Sorceries", "Dark Souls III: Miracles",
               "Dark Souls III: Pyromancies"],
}  # fmt: skip
NAME_COLUMNS = {"weapons": "name", "armor": "name", "rings": "name", "spells": "name"}
# Catalog names the wiki spells differently: catalog name -> wiki page. A page is only
# used if it is in a Dark Souls III category, so that no other game's picture slips in.
ALIASES = {
    "Longsword": "Long Sword",  # "Longsword" is the Dark Souls page
    "Greatsword of Judgement": "Greatsword of Judgment",
    "Red and White Shield": "Red and White Round Shield (Dark Souls III)",
    "Carthus Milk Ring": "Carthus Milkring",
    "Loincloth (TRC)": "Loincloth",  # The Ringed City copy of the same piece
    "Pestilent Mercury": "Pestilent Mercury",  # redirects to its page
    "Witch Tree Branch": "Witchtree Branch",
}


def normalize(name: str) -> str:
    """Page titles and catalog names written the same way: no game suffix, plain
    apostrophes, single spaces, lower case."""
    name = re.sub(r"\s*\((?:Dark Souls III|DSIII|DaSIII)\)\s*$", "", name)
    name = name.replace("’", "'").replace("_", " ")
    return re.sub(r"\s+", " ", name).strip().lower()


def fetch_category(category: str, client: httpx.Client, min_interval: float = 2.5,
                   sleep: Callable[[float], None] = time.sleep) -> dict[str, str]:  # fmt: skip
    """Page title -> thumbnail URL for every page of a category."""
    params = {
        "action": "query", "format": "json", "generator": "categorymembers",
        "gcmtitle": f"Category:{category}", "gcmlimit": 50, "gcmtype": "page",
        "prop": "pageimages", "piprop": "thumbnail", "pithumbsize": THUMB_WIDTH,
        "pilimit": 50,
    }  # fmt: skip
    found, first = {}, True
    while True:
        if not first:
            sleep(min_interval)
        first = False
        response = client.get(WIKI_API, params=params)
        response.raise_for_status()
        data = response.json()
        for page in data.get("query", {}).get("pages", {}).values():
            if "thumbnail" in page:
                found[page["title"]] = page["thumbnail"]["source"]
        if "continue" not in data:
            return found
        params.update(data["continue"])


Links = dict[str, dict[str, str]]  # catalog table -> {item name: picture URL}


def fetch_links(catalog: dict[str, pd.DataFrame], min_interval: float = 2.5,
                transport: httpx.BaseTransport | None = None,
                sleep: Callable[[float], None] = time.sleep) -> Links:  # fmt: skip
    """Catalog table -> {item name: picture URL}, for the items the wiki has a picture of."""
    import httpx

    from ds3_build_advisor.data.api import USER_AGENT

    links: dict[str, dict[str, str]] = {}
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30.0,
                      transport=transport) as client:  # fmt: skip
        for i, (kind, categories) in enumerate(CATEGORIES.items()):
            pages: dict[str, str] = {}
            for j, category in enumerate(categories):
                if i or j:
                    sleep(min_interval)
                pages.update(fetch_category(category, client, min_interval, sleep))
                logger.info("%s: %d pages with a picture so far", kind, len(pages))
            by_name = {normalize(title): url for title, url in pages.items()}
            names = catalog[kind][NAME_COLUMNS[kind]].dropna().unique()
            links[kind] = {n: by_name[normalize(n)] for n in names if normalize(n) in by_name}
        missing = {n: ALIASES[n] for kind in links for n in catalog[kind]["name"].dropna()
                   if n not in links[kind] and n in ALIASES}  # fmt: skip
        if missing:
            sleep(min_interval)
            found = fetch_titles(list(missing.values()), client)
            for kind in links:
                for name in catalog[kind]["name"].dropna().unique():
                    if name in missing and missing[name] in found:
                        links[kind][name] = found[missing[name]]
    return links


def fetch_titles(titles: list[str], client: httpx.Client) -> dict[str, str]:
    """Requested title -> thumbnail URL, following redirects, for the pages that are in a
    Dark Souls III category."""
    response = client.get(WIKI_API, params={
        "action": "query", "format": "json", "titles": "|".join(titles), "redirects": 1,
        "prop": "pageimages|categories", "piprop": "thumbnail", "pithumbsize": THUMB_WIDTH,
        "pilimit": 50, "cllimit": 500,
    })  # fmt: skip
    response.raise_for_status()
    query = response.json()["query"]
    target = {t: t for t in titles}
    for hop in query.get("normalized", []) + query.get("redirects", []):
        for title, current in target.items():
            if current == hop["from"]:
                target[title] = hop["to"]
    pages = {
        p["title"]: p["thumbnail"]["source"] for p in query["pages"].values()
        if "thumbnail" in p and any("Dark Souls III" in c["title"] for c in p.get("categories", []))
    }  # fmt: skip
    return {title: pages[page] for title, page in target.items() if page in pages}


def write_links(links: dict[str, dict[str, str]], path: Path = IMAGE_TABLE) -> None:
    payload = {
        "source": f"{WIKI} (the main picture of each item page)",
        "note": "Links only: the pictures are game art by FromSoftware, hosted by the wiki "
        "and loaded by the viewer's browser; none is stored in this repository.",
        **{kind: dict(sorted(items.items())) for kind, items in links.items()},
    }
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_links(path: Path = IMAGE_TABLE) -> dict[str, dict[str, str]]:
    """Catalog table -> {item name: picture URL}; empty if the table is missing."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {kind: data.get(kind, {}) for kind in CATEGORIES}


if __name__ == "__main__":
    from ds3_build_advisor.data.catalog import load_catalog

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    catalog = load_catalog()
    links = fetch_links(catalog)
    write_links(links)
    for kind, items in links.items():
        names = catalog[kind]["name"].dropna().unique()
        missing = sorted(set(names) - set(items))
        print(f"{kind}: {len(items)} of {len(names)} items have a picture; missing: {missing[:15]}")
