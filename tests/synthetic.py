"""Synthetic builds with a known rule (strength >= 40 -> great hammer, dex >= 30 -> katana)."""

import numpy as np
import pandas as pd

from ds3_build_advisor.data.catalog import STATS
from ds3_build_advisor.features import build_tokens

# A tiny catalog: three weapons, a catalyst and a shield.
WEAPONS = pd.DataFrame(
    {
        "weapon_id": [1, 2, 3, 4, 5],
        "name": ["Great Hammer", "Katana", "Longsword", "Talisman", "Shield"],
        "weapon_type": ["Great Hammer", "Katana", "Straight Sword", "Talisman", "Shield"],
        "weight": [10.0, 5.0, 4.0, 0.5, 5.0],
        "req_strength": [40, 10, 10, 4, 10],
        "req_dexterity": [0, 30, 10, 0, 0],
        "req_intelligence": [0, 0, 0, 0, 0],
        "req_faith": [0, 0, 0, 10, 0],
        "bleed": [0, 0, 0, 0, 0],
        "poison": [0, 0, 0, 0, 0],
        "frost": [0, 0, 0, 0, 0],
        "infusable": [True, True, True, False, True],
        "dual_wield": [False, False, False, False, False],
        "effects": ["", "", "", "", ""],
    }
)


def make_builds(n: int, seed: int = 0) -> pd.DataFrame:
    """Builds whose main weapon follows a rule on stats (+ a correlated ring)."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({stat: rng.integers(10, 60, n) for stat in STATS})
    frame["starting_class"] = rng.choice(["Knight", "Deprived"], n)
    frame["covenant"] = None
    frame["two_hand"] = rng.random(n) < 0.2
    frame["hollowing"] = 0
    frame["level"] = frame[list(STATS)].sum(axis=1) - 89
    target = np.where(frame["strength"] >= 40, 1, np.where(frame["dexterity"] >= 30, 2, 3))
    frame["target_weapon_id"] = target
    frame["target_infusion"] = np.where(frame["faith"] >= 40, "blessed",
                                        np.where(target == 1, "heavy", "sharp"))  # fmt: skip
    # A ring that great hammer users like: equipment signal for co-occurrence / ALS.
    frame["ring1_id"] = np.where((target == 1) & (rng.random(n) < 0.8), 13.0, 7.0)
    frame["tags"] = [["pvp"] if lvl > 250 else [] for lvl in frame["level"]]
    frame["id"] = np.arange(n)
    frame["created_at"] = pd.date_range("2016-01-01", periods=n, freq="h", tz="UTC")
    frame["tokens"] = [build_tokens(row) for row in frame.to_dict("records")]
    return frame


BASE_STATS = {"vigor": 10, "attunement": 10, "endurance": 10, "vitality": 10, "strength": 10,
              "dexterity": 10, "intelligence": 10, "faith": 10, "luck": 10}  # fmt: skip

# The rest of a serving catalog, consistent with WEAPONS and make_builds().
CATALOG = {
    "weapons": WEAPONS,
    "armor": pd.DataFrame({"armor_id": [2], "name": ["Hood"]}),
    "rings": pd.DataFrame({"ring_id": [7, 13], "name": ["Ring A", "Havel's Ring"],
                           "rank": [0, 1], "display_name": ["Ring A", "Havel's Ring+1"]}),
    "spells": pd.DataFrame({"spell_id": [1], "name": ["Soul Arrow"]}),
    "starting_classes": pd.DataFrame([
        {"starting_class": "Deprived", "level": 1, **BASE_STATS},
        {"starting_class": "Knight", "level": 9, **BASE_STATS, "vitality": 15, "strength": 13},
    ]),
}  # fmt: skip
