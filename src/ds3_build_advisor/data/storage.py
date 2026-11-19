"""Save and load pages of builds as JSON files (one file per API page)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ds3_build_advisor.data.api import BuildsPage


def page_path(out_dir: Path, page: int) -> Path:
    return out_dir / f"page_{page:05d}.json"


def save_page(page: BuildsPage, out_dir: Path) -> Path:
    """Write one page atomically: a crash never leaves a half-written file behind.

    We write to a temporary file first, then rename it. Renaming is atomic on the
    same disk, so a page file is either complete or absent. That is what makes
    "skip pages that already exist" a safe way to resume an interrupted crawl.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = page_path(out_dir, page.page)
    record = {
        "page": page.page,
        "per_page": page.per_page,
        "total_count": page.total_count,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "builds": page.builds,  # personal fields already removed by the client
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_pages(pages_dir: Path) -> list[dict[str, Any]]:
    """Return all builds stored in ``pages_dir``, each tagged with its page number."""
    builds = []
    for path in sorted(pages_dir.glob("page_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        builds.extend({**build, "page": record["page"]} for build in record["builds"])
    return builds
