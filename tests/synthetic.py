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


# --------------------------------------------------------------- full builds ---
# Armor, rings and spells for the full-build recommender, with rules it should learn.
FULL_CATALOG = {
    "weapons": WEAPONS,
    "armor": pd.DataFrame({
        "armor_id": [20, 21, 22, 23, 24, 25],
        "name": ["Heavy Helm", "Hood", "Heavy Armor", "Robe", "Gloves", "Boots"],
        "armor_type": ["Head", "Head", "Body", "Body", "Arms", "Legs"],
        "weight": [6.0, 1.0, 15.0, 3.0, 2.0, 2.0],
        "fire": [5.0, 1.0, 12.0, 2.0, 1.0, 1.0],
    }),
    "rings": pd.DataFrame({
        "ring_id": [7, 8, 13, 14], "name": ["Ring A", "Ring B", "Havel's Ring", "Havel's Ring"],
        "rank": [0, 0, 0, 1], "weight": [0.5, 0.5, 1.5, 1.5],
        "display_name": ["Ring A", "Ring B", "Havel's Ring", "Havel's Ring+1"],
    }),
    "spells": pd.DataFrame({
        "spell_id": [1, 2, 3, 4], "name": ["Heal", "Soul Arrow", "Force", "Lightning Spear"],
        "faith_req": [12, 0, 12, 20], "int_req": [0, 10, 0, 0], "slots": [1, 1, 1, 1],
        "spell_type": ["miracle", "sorcery", "miracle", "miracle"],
    }),
    "effects": pd.DataFrame([{
        "kind": "ring", "item_id": 13, "alters": "equip", "method": "multiply", "value": 1.15,
        "description": "Increases max equip load by 15%",
    }]),
    "starting_classes": CATALOG["starting_classes"],
}  # fmt: skip


def make_full_builds(
    n: int, seed: int = 0, naked: float = 0.0, many_spells: bool = False, blank_spells: float = 0.0
) -> pd.DataFrame:
    """`make_builds` plus off-hand, armor, rings and spells that follow simple rules.

    ``naked``: share of builds that wear no armor at all, at random.
    ``many_spells``: casters list three miracles instead of one;
    ``blank_spells``: share of casters who leave their spell list empty, at random.
    """
    frame = make_builds(n, seed)
    rng = np.random.default_rng(seed + 1)
    main = frame["target_weapon_id"].to_numpy()
    hammer, caster = main == 1, frame["faith"].to_numpy() >= 40
    frame["rh1_id"] = main.astype(float)
    frame["lh1_id"] = np.where(main == 3, 5.0, np.where(caster, 4.0, np.nan))  # shield, talisman
    frame["head_id"] = np.where(hammer, 20.0, 21.0)  # heavy armor for hammer users
    frame["body_id"] = np.where(hammer, 22.0, 23.0)
    frame["arms_id"] = 24.0
    frame["legs_id"] = np.where(rng.random(n) < 0.9, 25.0, np.nan)
    frame["ring2_id"] = np.where(main == 2, 8.0, np.nan)  # ring1: Havel's (13) or Ring A (7)
    lists = caster & (rng.random(n) >= blank_spells)
    frame["spell1_id"] = np.where(lists, 1.0, np.nan)
    if many_spells:
        frame["spell2_id"] = np.where(lists, 3.0, np.nan)
        frame["spell3_id"] = np.where(lists, 4.0, np.nan)
    no_armor = rng.random(n) < naked
    for slot in ("head_id", "body_id", "arms_id", "legs_id"):
        frame.loc[no_armor, slot] = np.nan
    return frame
