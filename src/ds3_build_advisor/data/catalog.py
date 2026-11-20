"""Item catalog: weapons, armor, rings, spells and starting classes from the planner.

Builds returned by the API only contain item ids (``rh1_id: 75``). The names and
stats of those items live in the planner's JavaScript bundle. This module turns
the tables of that bundle into pandas DataFrames.

Run as a script to download the bundle (once, cached) and write the tables:

    uv run python -m ds3_build_advisor.data.catalog
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ds3_build_advisor.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from ds3_build_advisor.data.js_literal import parse_literal, parse_table

logger = logging.getLogger(__name__)

BUNDLE_PATH = RAW_DATA_DIR / "planner" / "ds3application.js"
CATALOG_DIR = INTERIM_DATA_DIR / "catalog"

_TABLE_PREFIX = "DarkSouls3.Equipment."
_STARTING_CLASSES = "window.ds3StartingClasses"

STATS = (
    "vigor", "attunement", "endurance", "vitality", "strength",
    "dexterity", "intelligence", "faith", "luck",
)  # fmt: skip

# Order of the 16 infusions inside the packed weapon arrays. Taken from the
# `DarkSouls3.weaponBasePositions` map in the bundle (normalPhys:0, heavyPhys:5, ...).
INFUSIONS = (
    "normal", "heavy", "sharp", "refined", "simple", "crystal", "fire", "chaos",
    "lightning", "deep", "dark", "poison", "blood", "raw", "blessed", "hollow",
)  # fmt: skip
DAMAGE_TYPES = ("physical", "magic", "fire", "lightning", "dark")
# `scaling_coefficients` (from `DarkSouls3.coefficientPositions`): the first 64 values
# are 16 infusions x (str, dex, faith, luck); the last 16 are the int coefficient
# of each infusion, appended later by the site author.
_SCALING_STATS_FIRST_BLOCK = ("strength", "dexterity", "faith", "luck")
_INT_BLOCK_START = len(INFUSIONS) * len(_SCALING_STATS_FIRST_BLOCK)  # 64


# ------------------------------------------------------------------ decoding ---


def decode_infusion_stats(weapon: dict[str, Any]) -> list[dict[str, Any]]:
    """Unpack one weapon's 80-value arrays into one row per infusion.

    Damage values are attack ratings at max upgrade; scaling coefficients are
    divided by 100 (the site stores 56.0 for a 0.56 coefficient).
    Infusions that do not exist for this weapon (all damage at 0) are skipped:
    a non-infusable weapon therefore only has its "normal" row.
    """
    damage = json.loads(weapon["base_damage"])
    coefficients = json.loads(weapon["scaling_coefficients"])
    rows = []
    for i, infusion in enumerate(INFUSIONS):
        row: dict[str, Any] = {"weapon_id": weapon["id"], "infusion": infusion}
        for j, damage_type in enumerate(DAMAGE_TYPES):
            row[f"dmg_{damage_type}"] = float(damage[i * len(DAMAGE_TYPES) + j])
        for j, stat in enumerate(_SCALING_STATS_FIRST_BLOCK):
            row[f"scl_{stat}"] = coefficients[i * len(_SCALING_STATS_FIRST_BLOCK) + j] / 100
        row["scl_intelligence"] = coefficients[_INT_BLOCK_START + i] / 100
        if any(row[f"dmg_{damage_type}"] > 0 for damage_type in DAMAGE_TYPES):
            rows.append(row)
    return rows


# ------------------------------------------------------------------ tables ---


def _effects_text(effects: list[dict[str, Any]]) -> str:
    return "; ".join(effect["description"] for effect in effects)


def _effect_rows(kind: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per item effect, kept in the planner's structured form.

    ``alters`` names what changes ("equip" load, attunement "slots", "fire" absorption,
    "intelligence"...), ``method`` is "multiply" or "add", ``value`` the amount. Effects
    with nothing to compute (e.g. "Removes fall damage") have an empty ``alters``.
    """
    return [
        {
            "kind": kind,
            "item_id": item["id"],
            "alters": effect["alters"],
            "method": effect["alter_method"],
            "value": float(effect["alter_value"]),
            "description": effect["description"],
        }
        for item in items
        for effect in item["effects"]
    ]


def build_catalog(bundle_js: str) -> dict[str, pd.DataFrame]:
    """Parse the bundle into the catalog tables (weapons, armor, rings, spells...)."""

    def table(name: str) -> list[dict[str, Any]]:
        # The site omits the trailing "effects" column when an item has none.
        return parse_table(bundle_js, _TABLE_PREFIX + name, optional_trailing={"effects": []})

    raw_weapons = table("Ds3Weapon")
    weapons = pd.DataFrame(
        [
            {
                "weapon_id": w["id"],
                "name": w["name"],
                "weapon_type": w["weapon_type"],
                "weight": w["weight"],
                "req_strength": w["strength_req"],
                "req_dexterity": w["dex_req"],
                "req_intelligence": w["intelligence_req"],
                "req_faith": w["faith_req"],
                "bleed": w["bleed"],
                "poison": w["poison"],
                "frost": w["frost"],
                "infusable": w["infusable"],
                "dual_wield": w["dual_wield"],
                "effects": _effects_text(w["effects"]),
            }
            for w in raw_weapons
        ]
    )
    weapon_infusions = pd.DataFrame([row for w in raw_weapons for row in decode_infusion_stats(w)])

    raw_armor = table("Ds3Armor")
    armor = pd.DataFrame(raw_armor).rename(columns={"id": "armor_id"})
    armor["effects"] = armor["effects"].map(_effects_text)

    raw_rings = table("Ds3Ring")
    rings = pd.DataFrame(raw_rings).rename(columns={"id": "ring_id"})
    rings["effects"] = rings["effects"].map(_effects_text)
    # "Havel's Ring" exists as rank 0 and rank 1 (Havel's Ring+1): give each a unique name.
    rings["display_name"] = rings["name"] + rings["rank"].map(lambda r: f"+{r}" if r else "")

    spells = pd.DataFrame(table("Ds3Spell")).rename(columns={"id": "spell_id"})

    effect_columns = ["kind", "item_id", "alters", "method", "value", "description"]
    effects = pd.DataFrame(
        _effect_rows("weapon", raw_weapons)
        + _effect_rows("armor", raw_armor)
        + _effect_rows("ring", raw_rings),
        columns=effect_columns,
    )

    return {
        "weapons": weapons,
        "weapon_infusions": weapon_infusions,
        "armor": armor,
        "rings": rings,
        "spells": spells,
        "effects": effects,
        "starting_classes": parse_starting_classes(bundle_js),
    }


def parse_starting_classes(bundle_js: str) -> pd.DataFrame:
    """Base level and base stats of the 10 starting classes.

    Stored in the bundle as ``{schema: ["level", "strength", ...], Knight: [9, 13, ...]}``.
    """
    raw = parse_literal(bundle_js, _STARTING_CLASSES)
    schema = raw.pop("schema")
    if set(schema) != {"level", *STATS}:
        raise ValueError(f"unexpected starting class schema: {schema}")
    rows = [
        {"starting_class": name, **dict(zip(schema, values, strict=True))}
        for name, values in raw.items()
    ]
    return pd.DataFrame(rows)[["starting_class", "level", *STATS]]


# ------------------------------------------------------------------ script ---


def load_or_download_bundle(path: Path = BUNDLE_PATH, refresh: bool = False) -> str:
    """Return the bundle text, downloading it only if it is not cached yet."""
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    from ds3_build_advisor.data.api import MugenMonkeyClient  # network only when needed

    logger.info("downloading planner bundle")
    with MugenMonkeyClient() as client:
        text = client.get_planner_bundle()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def save_catalog(tables: dict[str, pd.DataFrame], out_dir: Path = CATALOG_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
        logger.info("wrote %-17s %4d rows", name, len(frame))


def load_catalog(out_dir: Path = CATALOG_DIR) -> dict[str, pd.DataFrame]:
    return {path.stem: pd.read_parquet(path) for path in sorted(out_dir.glob("*.parquet"))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="re-download the bundle")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    save_catalog(build_catalog(load_or_download_bundle(refresh=args.refresh)))


if __name__ == "__main__":
    main()
