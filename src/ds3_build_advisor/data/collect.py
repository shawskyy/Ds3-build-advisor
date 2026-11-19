"""Collect every public build, one page at a time, in a way that survives interruptions.

    uv run python -m ds3_build_advisor.data.collect

* Resumable: pages already on disk are skipped, so re-running the command after a
  crash or Ctrl+C continues where it stopped.
* Polite: one request at a time, ``min_interval`` seconds between requests (enforced
  by the client), and growing pauses after errors.
* Robust: temporary failures (timeouts, HTTP 429 / 5xx) are retried; after
  ``max_retries`` failures in a row the crawl stops instead of insisting.

Note on consistency: page 1 holds the newest builds, so a build created during the
crawl shifts every later build by one position. That can duplicate a build across two
pages (never lose one); duplicates are removed by id when the dataset is built.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx

from ds3_build_advisor.config import RAW_DATA_DIR
from ds3_build_advisor.data.api import BuildsPage, MugenMonkeyClient
from ds3_build_advisor.data.storage import page_path, save_page

logger = logging.getLogger(__name__)

BUILDS_DIR = RAW_DATA_DIR / "builds"
PER_PAGE = 100
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def is_retryable(error: Exception) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in RETRYABLE_STATUS
    # Timeouts, refused or reset connections, DNS hiccups...
    return isinstance(error, httpx.TransportError)


def retry_delay(error: Exception, attempt: int, base: float) -> float:
    """Seconds to wait before the next attempt: Retry-After if given, else exponential."""
    if isinstance(error, httpx.HTTPStatusError):
        retry_after = error.response.headers.get("Retry-After", "")
        if retry_after.isdigit():
            return float(retry_after)
    return base * 2**attempt  # 10 s, 20 s, 40 s, 80 s, ...


def with_retries[T](
    call: Callable[[], T],
    max_retries: int = 5,
    base_delay: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``call``; on a retryable error wait and try again, up to ``max_retries`` times."""
    for attempt in range(max_retries + 1):
        try:
            return call()
        except Exception as error:
            if not is_retryable(error) or attempt == max_retries:
                raise
            delay = retry_delay(error, attempt, base_delay)
            logger.warning("attempt %d failed (%s); retrying in %.0f s", attempt + 1, error, delay)
            sleep(delay)
    raise AssertionError("unreachable")


def collect(
    client: MugenMonkeyClient,
    out_dir: Path = BUILDS_DIR,
    per_page: int = PER_PAGE,
    max_retries: int = 5,
    base_delay: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Download every page that is not on disk yet. Returns a small summary."""

    def fetch(page: int) -> BuildsPage:
        return with_retries(
            lambda: client.get_builds_page(page, per_page), max_retries, base_delay, sleep
        )

    first = fetch(1)
    save_page(first, out_dir)
    last_page = math.ceil(first.total_count / per_page)
    logger.info("%d builds on the server -> %d pages", first.total_count, last_page)

    started = time.monotonic()
    fetched = 0
    page = 2
    # Keep going past `last_page` while the previous page was full: builds created
    # during the crawl push the oldest ones onto an extra page.
    previous_full = len(first.builds) == per_page
    while page <= last_page or previous_full:
        path = page_path(out_dir, page)
        if path.exists():  # already downloaded by an earlier run
            if page >= last_page:  # only the tail pages matter for the stop condition
                stored = json.loads(path.read_text(encoding="utf-8"))["builds"]
                previous_full = len(stored) == per_page
            page += 1
            continue
        current = fetch(page)
        if not current.builds:
            break
        save_page(current, out_dir)
        previous_full = len(current.builds) == per_page
        fetched += 1
        if fetched % 50 == 0:
            rate = (time.monotonic() - started) / fetched
            remaining = max(last_page - page, 0) * rate
            logger.info("page %d/%d, ~%.0f min left", page, last_page, remaining / 60)
        page += 1

    summary = {
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "server_total_count": first.total_count,
        "pages_on_disk": len(list(out_dir.glob("page_*.json"))),
        "pages_fetched_this_run": fetched + 1,
    }
    (out_dir / "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-interval", type=float, default=3.0, help="seconds between requests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is too noisy

    with MugenMonkeyClient(min_interval=args.min_interval) as client:
        logger.info("done: %s", collect(client))


if __name__ == "__main__":
    main()
