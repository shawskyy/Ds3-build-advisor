"""Download a small, spread-out sample of builds for exploration.

Pages are ordered from newest (page 1) to oldest. Taking consecutive pages would
only show recent builds, so we take ``n_pages`` pages evenly spaced across the
whole range to see every period of the game's life.

    uv run python -m ds3_build_advisor.data.sample --n-pages 10

With the default 3 s pause, 10 pages take about 30 seconds.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import UTC, datetime
from pathlib import Path

from ds3_build_advisor.config import RAW_DATA_DIR
from ds3_build_advisor.data.api import BuildsPage, MugenMonkeyClient

logger = logging.getLogger(__name__)

SAMPLE_DIR = RAW_DATA_DIR / "sample"
PER_PAGE = 100


def spread_pages(last_page: int, n_pages: int) -> list[int]:
    """``n_pages`` page numbers evenly spaced from 1 to ``last_page`` (inclusive)."""
    if n_pages <= 1 or last_page == 1:
        return [1]
    step = (last_page - 1) / (n_pages - 1)
    return sorted({1 + round(i * step) for i in range(n_pages)})


def save_page(page: BuildsPage, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"page_{page.page:05d}.json"
    record = {
        "page": page.page,
        "per_page": page.per_page,
        "total_count": page.total_count,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "builds": page.builds,  # personal fields already removed by the client
    }
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return path


def load_sample(sample_dir: Path = SAMPLE_DIR) -> list[dict]:
    """Return all builds of the saved sample, each tagged with its page number."""
    builds = []
    for path in sorted(sample_dir.glob("page_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        builds.extend({**build, "page": record["page"]} for build in record["builds"])
    return builds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-pages", type=int, default=10)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with MugenMonkeyClient() as client:
        first = client.get_builds_page(1, PER_PAGE)
        last_page = math.ceil(first.total_count / PER_PAGE)
        pages = spread_pages(last_page, args.n_pages)
        logger.info(
            "%d builds on the server -> %d pages; sampling %s", first.total_count, last_page, pages
        )
        for number in pages:
            page = first if number == 1 else client.get_builds_page(number, PER_PAGE)
            path = save_page(page, SAMPLE_DIR)
            logger.info("page %5d: %3d builds -> %s", number, len(page.builds), path.name)


if __name__ == "__main__":
    main()
