"""Matchups against a boss: how well an item protects from what the boss deals, and how
well an infusion hits what the boss is weak to.

This is game knowledge, not a learned model: only about a hundred builds say which boss
they are made to beat, far too few to learn from. The boss table comes from the wiki
(`data/bosses.py`), the item numbers from the planner's catalog.

* Armor: for each damage type the boss deals, the piece's absorption (physical, magic,
  fire, lightning, dark) or resistance (bleed, poison, frost, curse), standardized
  among the candidates of its slot; the score is the mean over the boss's damage types.
* Rings: the same with ring effects (Flame Stoneplate Ring: 20% fire absorption,
  Chillbite Ring: +140 frost resistance...), standardized among the candidate rings.
* Infusions of a weapon: the share of each damage type in the weapon's base damage,
  times the boss's defense against it (1 weak, 0 normal, -1 resistant, -2 immune); a
  Blood or Poison infusion adds half of the boss's defense against that status.

The generator turns scores into a preference with an exponential tilt:
p'(item) ∝ p(item) · exp(focus · score), where `focus` is how much the boss matters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ds3_build_advisor.data.bosses import load_bosses

ELEMENTS = ("physical", "magic", "fire", "lightning", "dark")  # absorption (%)
STATUSES = ("bleed", "poison", "frost", "curse")  # resistance (points)
INFUSION_STATUS = {"blood": "bleed", "poison": "poison"}
STATUS_WEIGHT = 0.5  # a status infusion still deals mostly physical damage
BOSS_FOCUS = 1.0  # default strength of the tilt (see notebook 06)


def standardize(values: np.ndarray) -> np.ndarray:
    """Zero mean, unit variance; all zeros when the values do not vary."""
    values = np.asarray(values, dtype=float)
    std = values.std()
    return (values - values.mean()) / std if std > 0 else np.zeros_like(values)


def tilt(probabilities: np.ndarray, scores: np.ndarray, focus: float) -> np.ndarray:
    """p · exp(focus · score), rescaled to the same total: the boss changes *which*
    item is preferred, not how likely the slot is to be filled."""
    probabilities = np.asarray(probabilities, dtype=float)
    if focus == 0 or probabilities.sum() == 0:
        return probabilities
    weighted = probabilities * np.exp(focus * np.asarray(scores, dtype=float))
    return weighted * probabilities.sum() / weighted.sum()


class BossMatchups:
    def __init__(self, catalog: dict[str, pd.DataFrame], bosses: dict[str, dict] | None = None):
        self.bosses = bosses if bosses is not None else load_bosses()
        self.armor = catalog["armor"].set_index("armor_id")
        effects = catalog.get("effects", pd.DataFrame(columns=["kind", "item_id", "alters",
                                                                "method", "value"]))  # fmt: skip
        self.ring_effects = effects[effects["kind"] == "ring"]
        # Damage per infusion; without it (older artifacts) every infusion scores 0.
        infusions = catalog.get("weapon_infusions")
        self.infusions = (infusions.set_index(["weapon_id", "infusion"]) if infusions is not None
                          else pd.DataFrame(index=pd.MultiIndex.from_tuples(
                              [], names=["weapon_id", "infusion"])))  # fmt: skip

    def boss(self, name: str) -> dict:
        if name not in self.bosses:
            raise KeyError(f"unknown boss: {name}")
        return self.bosses[name]

    # ------------------------------------------------------------ defense ---

    def armor_scores(self, name: str, armor_ids: list[int]) -> np.ndarray:
        """Protection against the boss's damage, for pieces of one slot."""
        table = self.armor.reindex(armor_ids)
        columns = [t for t in self.boss(name)["deals"] if t in table]
        if not columns:
            return np.zeros(len(armor_ids))
        values = table[columns].fillna(0.0).to_numpy()
        return np.mean([standardize(values[:, j]) for j in range(len(columns))], axis=0)

    def ring_protection(self, ring_id: int, kind: str) -> float:
        """Absorption (0.20 for 20%) or resistance points a ring gives against one type."""
        rows = self.ring_effects[(self.ring_effects["item_id"] == ring_id)
                                 & (self.ring_effects["alters"] == kind)]  # fmt: skip
        if kind in STATUSES:
            return float(rows.loc[rows["method"] == "add", "value"].sum())
        kept = np.prod(rows.loc[rows["method"] == "multiply", "value"].to_numpy())
        return float(1 - kept)

    def ring_scores(self, name: str, ring_ids: list[int]) -> np.ndarray:
        kinds = [t for t in self.boss(name)["deals"] if t in ELEMENTS + STATUSES]
        if not kinds:
            return np.zeros(len(ring_ids))
        return np.mean([standardize([self.ring_protection(r, k) for r in ring_ids])
                        for k in kinds], axis=0)  # fmt: skip

    # ------------------------------------------------------------ offense ---

    def infusion_values(self, name: str, weapon_id: int, infusions: list[str]) -> np.ndarray:
        """Expected effectiveness of each infusion: 1 = all damage of a type the boss is
        weak to, -2 = all damage of a type it is immune to."""
        defense = self.boss(name)["defense"]
        values = []
        for infusion in infusions:
            key = (weapon_id, infusion)
            if key not in self.infusions.index:
                values.append(0.0)
                continue
            damage = np.array([self.infusions.loc[key, f"dmg_{t}"] for t in ELEMENTS], float)
            share = damage / damage.sum() if damage.sum() > 0 else damage
            value = float(share @ np.array([defense[t] for t in ELEMENTS]))
            if infusion in INFUSION_STATUS:
                value += STATUS_WEIGHT * defense[INFUSION_STATUS[infusion]]
            values.append(value)
        return np.array(values)

    def infusion_scores(self, name: str, weapon_id: int, infusions: list[str]) -> np.ndarray:
        """`infusion_values`, standardized among the given infusions."""
        return standardize(self.infusion_values(name, weapon_id, infusions))

    # ------------------------------------------------------------ display ---

    def summary(self, name: str) -> dict:
        boss = self.boss(name)
        labels = boss["defense_labels"]
        kinds = list(ELEMENTS) + ["strike", "slash", "thrust", "bleed", "poison", "frost"]
        return {
            "name": name,
            "page": boss["page"],
            "deals": boss["deals"],
            **{f"{group}_to": [k for k in kinds if labels.get(k) == group]
               for group in ("weak", "resistant", "immune")},
        }  # fmt: skip
