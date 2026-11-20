"""From raw API pages to a clean, split dataset.

    uv run python -m ds3_build_advisor.dataset                 # full crawl
    uv run python -m ds3_build_advisor.dataset --pages-dir data/raw/sample

Steps, each one logged in ``cleaning_report.json`` with the number of builds removed:

1. remove duplicate build ids (a build can appear on two pages during a crawl)
2. remove impossible builds (a stat below the class minimum or above 99)
3. recompute the level from the stats (level = sum of stats - 89, for every class)
4. remove untouched starting classes (every stat still at its base value)
5. remove builds without a usable target (right hand 1 empty or holding a shield)
6. remove builds that reference item ids missing from the catalog
7. remove exact duplicates of an earlier build (same class, stats and equipment)

Then: targets, style tags from the free text (the text itself is then dropped), and
a time-based split: the oldest 80% of builds for training, the next 10% for
validation, the newest 10% for testing. The test set therefore measures what the
real product would face: recommending to players who arrive *after* training.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from ds3_build_advisor.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from ds3_build_advisor.data.bosses import target_bosses
from ds3_build_advisor.data.catalog import INFUSIONS, STATS, load_catalog
from ds3_build_advisor.data.collect import BUILDS_DIR
from ds3_build_advisor.data.storage import load_pages
from ds3_build_advisor.features import (
    ARMOR_SLOTS,
    HAND_SLOTS,
    RING_SLOTS,
    SPELL_SLOTS,
    build_tokens,
    extract_tags,
)

logger = logging.getLogger(__name__)

DATASET_PATH = PROCESSED_DATA_DIR / "builds.parquet"
REPORT_PATH = PROCESSED_DATA_DIR / "cleaning_report.json"
LEVEL_OFFSET = 89  # level = sum(stats) - 89 for every starting class
SPLIT_QUANTILES = (0.8, 0.9)

WEAPON_SLOTS = ("rh1_id", *HAND_SLOTS["rh"], *HAND_SLOTS["lh"])
# Columns that define what a build *is*; two builds equal on all of them are duplicates.
IDENTITY_COLUMNS = (
    "starting_class", *STATS, "hollowing", "covenant", "two_hand",
    *WEAPON_SLOTS, "rh1_infusion", *ARMOR_SLOTS, *RING_SLOTS, *SPELL_SLOTS,
)  # fmt: skip


def load_builds(pages_dir: Path) -> pd.DataFrame:
    builds = pd.DataFrame(load_pages(pages_dir))
    builds["id"] = builds["id"].astype(int)
    builds["created_at"] = pd.to_datetime(builds["created_at"], utc=True)
    builds["updated_at"] = pd.to_datetime(builds["updated_at"], utc=True)
    return builds


class _Cleaner:
    """Applies filters one by one and records how many builds each one removes."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self.report: list[dict] = [{"step": "raw builds", "removed": 0, "remaining": len(frame)}]

    def drop(self, mask: pd.Series, step: str) -> None:
        self.frame = self.frame[~mask]
        self.report.append({"step": step, "removed": int(mask.sum()), "remaining": len(self.frame)})

    def note(self, step: str, affected: int) -> None:
        self.report.append(
            {"step": step, "removed": 0, "affected": affected, "remaining": len(self.frame)}
        )


def clean(builds: pd.DataFrame, catalog: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list]:
    weapons = catalog["weapons"].set_index("weapon_id")
    classes = catalog["starting_classes"].set_index("starting_class")
    c = _Cleaner(builds.sort_values("created_at", kind="stable"))

    c.drop(c.frame["id"].duplicated(), "duplicate build id")

    f = c.frame
    known_class = f["starting_class"].isin(classes.index)
    base = classes.reindex(f["starting_class"])[list(STATS)].to_numpy()
    below_base = (f[list(STATS)].to_numpy() < base).any(axis=1)
    above_max = (f[list(STATS)] > 99).any(axis=1).to_numpy()
    c.drop(
        pd.Series(~known_class.to_numpy() | below_base | above_max, index=f.index),
        "impossible stats (below class minimum or above 99)",
    )

    f = c.frame.copy()
    recomputed = f[list(STATS)].sum(axis=1) - LEVEL_OFFSET
    c.frame = f.assign(level=recomputed)
    c.note("level recomputed from stats", int((f["level"] != recomputed).sum()))

    f = c.frame
    untouched = f["level"] == f["starting_class"].map(classes["level"])
    c.drop(untouched, "untouched starting class")

    f = c.frame
    rh1_type = f["rh1_id"].map(
        lambda i: weapons["weapon_type"].get(int(i)) if pd.notna(i) else None
    )
    c.drop(f["rh1_id"].isna(), "right hand 1 empty")
    c.drop(rh1_type.reindex(c.frame.index) == "Shield", "right hand 1 is a shield")

    f = c.frame
    known = {
        "weapons": set(catalog["weapons"]["weapon_id"]),
        "armor": set(catalog["armor"]["armor_id"]),
        "rings": set(catalog["rings"]["ring_id"]),
        "spells": set(catalog["spells"]["spell_id"]),
    }
    slot_tables = [(WEAPON_SLOTS, "weapons"), (ARMOR_SLOTS, "armor"), (RING_SLOTS, "rings"),
                   (SPELL_SLOTS, "spells")]  # fmt: skip
    unknown = pd.Series(False, index=f.index)
    for slots, table in slot_tables:
        for slot in slots:
            ids = f[slot]
            unknown |= ids.notna() & ~ids.fillna(-1).astype(int).isin(known[table])
    c.drop(unknown, "unknown item id")

    f = c.frame
    c.drop(f.duplicated(subset=list(IDENTITY_COLUMNS), keep="first"),
           "exact duplicate of an earlier build")  # fmt: skip
    return c.frame, c.report


def add_targets_and_features(frame: pd.DataFrame, catalog: dict[str, pd.DataFrame]) -> pd.DataFrame:
    weapons = catalog["weapons"].set_index("weapon_id")
    frame = frame.copy()
    frame["target_weapon_id"] = frame["rh1_id"].astype(int)
    infusable = frame["target_weapon_id"].map(weapons["infusable"]).astype(bool)
    # The infusion task only makes sense for weapons that can be infused; a missing
    # infusion on such a weapon means "normal". Unknown values are left without target.
    infusion = frame["rh1_infusion"].fillna("normal")
    frame["target_infusion"] = infusion.where(infusable & infusion.isin(INFUSIONS), None)

    text = frame["title"].fillna("") + " " + frame["description"].fillna("")
    frame["tags"] = text.map(extract_tags)
    # Bosses the build says it is made to beat ("vs Midir"): for evaluating the boss
    # layer only, never a model input.
    frame["target_bosses"] = text.map(target_bosses)
    frame["tokens"] = [build_tokens(row) for row in frame.to_dict("records")]
    # Free text is no longer needed: drop it so it never reaches a model or a report.
    return frame.drop(columns=["title", "description"])


def time_split(frame: pd.DataFrame, quantiles=SPLIT_QUANTILES) -> tuple[pd.DataFrame, dict]:
    """Label each build train / val / test by creation date."""
    val_start, test_start = frame["created_at"].quantile(list(quantiles))
    split = pd.Series("train", index=frame.index)
    split[frame["created_at"] > val_start] = "val"
    split[frame["created_at"] > test_start] = "test"
    info = {
        "val_start": val_start.isoformat(),
        "test_start": test_start.isoformat(),
        **{f"n_{name}": int((split == name).sum()) for name in ("train", "val", "test")},
    }
    return frame.assign(split=split), info


def build_dataset(pages_dir: Path, out_path: Path = DATASET_PATH) -> dict:
    catalog = load_catalog()
    raw = load_builds(pages_dir)
    raw.to_parquet(INTERIM_DATA_DIR / "builds_raw.parquet", index=False)
    cleaned, steps = clean(raw, catalog)
    dataset, split_info = time_split(add_targets_and_features(cleaned, catalog))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(out_path, index=False)
    report = {"source": str(pages_dir), "cleaning": steps, "split": split_info}
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    # Parquet stores list columns as numpy arrays; models expect plain lists.
    frame["tokens"] = frame["tokens"].map(list)
    frame["tags"] = frame["tags"].map(list)
    if "target_bosses" in frame:
        frame["target_bosses"] = frame["target_bosses"].map(list)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages-dir", type=Path, default=BUILDS_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = build_dataset(args.pages_dir)
    for step in report["cleaning"]:
        logger.info("%-45s removed %7d  remaining %7d", step["step"], step["removed"],
                    step["remaining"])  # fmt: skip
    logger.info("split: %s", report["split"])


if __name__ == "__main__":
    main()
