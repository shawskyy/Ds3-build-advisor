"""Game rules for checking and completing a whole build.

Every rule here is the one the MugenMonkey planner applies (read from its JavaScript
bundle, like the item catalog), so a build this project completes would also be valid
in the planner:

* **equip load** = vitality + 40, then multiplied by ring effects (Havel's Ring,
  Ring of Favor...). The total weight counts the four armor pieces, the four rings and
  the six weapon slots. The planner's armor optimizer keeps that weight under
  **70% of the equip load** by default (its "Up to 70% Burden" breakpoint).
* **attunement slots**: 0 below 10 attunement, then one more slot at 10, 14, 18, 24,
  30, 40, 50, 60, 80 and 99, plus ring effects (Darkmoon Ring +2...). Each spell uses
  its own number of slots.
* **effects** come from rings, weapons and the head piece only, and an item counts once
  per name: Havel's Ring and Havel's Ring+1 share a name, which is also why two of them
  cannot be worn together.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import pandas as pd

EQUIP_LOAD_BASE = 40
BURDEN_LIMIT = 0.70
ATTUNEMENT_THRESHOLDS = (10, 14, 18, 24, 30, 40, 50, 60, 80, 99)
ARMOR_SLOTS = ("head", "body", "arms", "legs")

Effect = tuple[str, str, float]  # (alters, method, value)


@dataclass
class Loadout:
    """The equipment of one build (catalog ids)."""

    weapons: list[int] = field(default_factory=list)  # right and left hands
    armor: dict[str, int] = field(default_factory=dict)  # slot ("head"...) -> armor_id
    rings: list[int] = field(default_factory=list)
    spells: list[int] = field(default_factory=list)


def apply_effects(value: float, effects: Iterable[Effect], alters: str) -> float:
    """Apply every effect on ``alters`` in order, as the planner does."""
    for name, method, amount in effects:
        if name != alters:
            continue
        if method == "multiply":
            value *= amount
        elif method == "add":
            value += amount
    return value


def attunement_slots(attunement: int, effects: Iterable[Effect] = ()) -> int:
    base = sum(attunement >= threshold for threshold in ATTUNEMENT_THRESHOLDS)
    return int(apply_effects(base, effects, "slots"))


def equip_load(vitality: int, effects: Iterable[Effect] = ()) -> float:
    return apply_effects(vitality + EQUIP_LOAD_BASE, effects, "equip")


class GameRules:
    """Fast lookups over the catalog for the rules above."""

    def __init__(self, catalog: dict[str, pd.DataFrame]) -> None:
        weapons, armor, rings = catalog["weapons"], catalog["armor"], catalog["rings"]
        spells = catalog["spells"]
        self.weapon_weight = dict(zip(weapons["weapon_id"], weapons["weight"], strict=True))
        self.weapon_name = dict(zip(weapons["weapon_id"], weapons["name"], strict=True))
        self.armor_weight = dict(zip(armor["armor_id"], armor["weight"], strict=True))
        self.armor_slot = dict(zip(armor["armor_id"], armor["armor_type"].str.lower(), strict=True))
        self.ring_weight = dict(zip(rings["ring_id"], rings["weight"], strict=True))
        self.ring_name = dict(zip(rings["ring_id"], rings["name"], strict=True))
        self.spell_slots = dict(zip(spells["spell_id"], spells["slots"], strict=True))
        self.effects: dict[tuple[str, int], list[Effect]] = {}
        for row in catalog["effects"].itertuples():
            if row.alters:
                key = (row.kind, int(row.item_id))
                self.effects.setdefault(key, []).append((row.alters, row.method, row.value))

    def weight(self, loadout: Loadout) -> float:
        return (
            sum(self.weapon_weight.get(w, 0.0) for w in loadout.weapons)
            + sum(self.armor_weight.get(a, 0.0) for a in loadout.armor.values())
            + sum(self.ring_weight.get(r, 0.0) for r in loadout.rings)
        )

    def active_effects(self, loadout: Loadout) -> list[Effect]:
        """Effects of the rings, weapons and head piece, each item name counted once."""
        items = [("ring", r, self.ring_name.get(r)) for r in loadout.rings]
        items += [("weapon", w, self.weapon_name.get(w)) for w in loadout.weapons]
        if "head" in loadout.armor:
            items.append(("armor", loadout.armor["head"], f"armor:{loadout.armor['head']}"))
        seen: set[str | None] = set()
        effects: list[Effect] = []
        for kind, item_id, name in items:
            if name in seen:
                continue
            seen.add(name)
            effects += self.effects.get((kind, int(item_id)), [])
        return effects

    def burden(self, loadout: Loadout, vitality: int) -> float:
        """Share of the equip load used (the planner's "% Burden", as a fraction)."""
        return self.weight(loadout) / equip_load(vitality, self.active_effects(loadout))

    def free_attunement_slots(self, loadout: Loadout, attunement: int) -> int:
        total = attunement_slots(attunement, self.active_effects(loadout))
        return total - sum(self.spell_slots.get(s, 1) for s in loadout.spells)

    def ring_conflicts(self, loadout: Loadout, ring_id: int) -> bool:
        """True if a ring with the same name (any +level) is already worn."""
        name = self.ring_name.get(ring_id)
        return any(self.ring_name.get(r) == name for r in loadout.rings)
