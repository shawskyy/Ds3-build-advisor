"""Complete a build slot by slot with the full-build network, under the game's rules.

Order: weapons (main weapon first), rings, spells, then armor. Armor comes last so
that it uses the weight budget that is left, including the extra equip load of a ring
such as Havel's. At each step the network sees everything chosen so far (and any item
the user locked), and the best candidate *that the rules allow* is taken:

* weapons: the build's stats meet the requirements (`features.effective_strength`;
  only the main weapon uses the build's two-handing);
* weight: after adding the item, the burden stays within the limit (70% by default,
  as the planner's armor optimizer). The main weapon is exempt: it comes first and is
  the heart of the build;
* rings: no two rings with the same name (Havel's Ring and Havel's Ring+1);
* spells: intelligence and faith meet the requirements (ring stat bonuses included)
  and the spell fits in the free attunement slots.

END ("leave this slot empty" / "no more rings or spells") competes with the items, so
the network decides, for example, whether a build carries spells at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from ds3_build_advisor.features import effective_strength
from ds3_build_advisor.models.neural import numpy_forward
from ds3_build_advisor.rules import (
    BURDEN_LIMIT,
    GameRules,
    Loadout,
    apply_effects,
    attunement_slots,
    equip_load,
)
from ds3_build_advisor.slots import FAMILIES

HANDS = ("right1", "left1", "right2", "left2")
ARMOR = ("body", "head", "arms", "legs")  # heaviest piece first
MAX_ITEMS = {"ring": 4, "spell": 10}


@dataclass
class Choice:
    family: str
    item_id: int | None  # None: the slot stays empty
    probability: float  # the network's probability for this choice within its family
    locked: bool = False  # chosen by the user, not by the model
    alternatives: list[tuple[int, float]] = field(default_factory=list)  # next best allowed


@dataclass
class CompletedBuild:
    choices: list[Choice]
    loadout: Loadout
    weight: float
    equip_load: float
    burden: float
    attunement_slots: int
    attunement_used: int


class BuildGenerator:
    def __init__(self, weights: dict[str, np.ndarray], metadata: dict,
                 catalog: dict[str, pd.DataFrame]) -> None:  # fmt: skip
        self.weights = weights
        self.profile_index = {t: i for i, t in enumerate(metadata["profile_vocabulary"])}
        self.n_profile = len(self.profile_index)
        self.offset = {f: m["offset"] for f, m in metadata["families"].items()}
        self.candidates = {f: list(m["candidates"]) for f, m in metadata["families"].items()}
        self.local = {
            f: {item: i for i, item in enumerate(ids)} for f, ids in self.candidates.items()
        }
        self.n_inputs = self.n_profile + len(weights["item_bias"])
        self.rules = GameRules(catalog)
        weapons = catalog["weapons"].set_index("weapon_id")
        self.weapon_table = {f: weapons.loc[self.candidates[f]].reset_index()
                             for f in HANDS}  # fmt: skip
        spells = catalog["spells"].set_index("spell_id")
        self.spell_req = spells.loc[self.candidates["spell"], ["int_req", "faith_req"]].to_numpy()

    # ---------------------------------------------------------------- scoring ---

    def _family_logits(self, tokens: list[int], numeric: np.ndarray, family: str) -> np.ndarray:
        x = sparse.csr_matrix(
            (np.ones(len(tokens), np.float32), ([0] * len(tokens), tokens)),
            shape=(1, self.n_inputs),
        )
        logits = numpy_forward(self.weights, x, numeric[None, :], output="item")[0]
        lo = self.offset[family]
        return logits[lo : lo + len(self.candidates[family]) + 1]  # candidates + END

    def _token(self, family: str, item: int) -> int | None:
        j = self.local[family].get(item)
        return None if j is None else self.n_profile + self.offset[family] + j

    # ---------------------------------------------------------------- rules ---

    def _allowed(self, family: str, loadout: Loadout, stats: dict, two_hand: bool,
                 limit: float, chosen: list[int]) -> np.ndarray:  # fmt: skip
        """Boolean mask over the family's candidates + END."""
        n = len(self.candidates[family])
        ok = np.ones(n + 1, dtype=bool)
        ok[n] = family != "right1"  # the main weapon slot is never left empty
        ids = self.candidates[family]
        if family in HANDS:
            table = self.weapon_table[family]
            strength = effective_strength([stats["strength"]], [two_hand and family == "right1"],
                                          table)[0]  # fmt: skip
            ok[:n] &= strength >= table["req_strength"].to_numpy()
            for stat in ("dexterity", "intelligence", "faith"):
                ok[:n] &= stats[stat] >= table[f"req_{stat}"].to_numpy()
        if family == "ring":
            ok[:n] &= np.array([not self.rules.ring_conflicts(loadout, r) for r in ids])
        if family == "spell":
            effects = self.rules.active_effects(loadout)
            intelligence = apply_effects(stats["intelligence"], effects, "intelligence")
            faith = apply_effects(stats["faith"], effects, "faith")
            free = self.rules.free_attunement_slots(loadout, stats["attunement"])
            slots = np.array([self.rules.spell_slots.get(s, 1) for s in ids])
            ok[:n] &= (self.spell_req[:, 0] <= intelligence) & (self.spell_req[:, 1] <= faith)
            ok[:n] &= slots <= free
            ok[:n] &= ~np.isin(ids, chosen)
        if family != "right1" and family not in ("spell",):
            ok[:n] &= self._within_burden(family, ids, loadout, stats["vitality"], limit)
        return ok

    def _within_burden(self, family: str, ids: list[int], loadout: Loadout, vitality: int,
                       limit: float) -> np.ndarray:  # fmt: skip
        base = self.rules.weight(loadout)
        if family in HANDS:
            weights = np.array([self.rules.weapon_weight.get(i, 0.0) for i in ids])
        elif family == "ring":
            weights = np.array([self.rules.ring_weight.get(i, 0.0) for i in ids])
            # A ring can raise the equip load itself (Havel's Ring): check each one.
            loads = np.array([
                equip_load(vitality, self.rules.active_effects(
                    Loadout(loadout.weapons, loadout.armor, [*loadout.rings, i])))
                for i in ids
            ])  # fmt: skip
            return base + weights <= limit * loads
        else:
            weights = np.array([self.rules.armor_weight.get(i, 0.0) for i in ids])
        load = equip_load(vitality, self.rules.active_effects(loadout))
        return base + weights <= limit * load

    # ---------------------------------------------------------------- search ---

    def complete(
        self,
        profile_tokens: list[str],
        numeric: np.ndarray,
        stats: dict,
        two_hand: bool = False,
        locked: dict[str, list[int]] | None = None,
        limit: float = BURDEN_LIMIT,
        n_alternatives: int = 3,
    ) -> CompletedBuild:
        """Fill every slot; ``locked`` items (family -> ids) are kept as they are."""
        locked = {f: list(v) for f, v in (locked or {}).items() if v}
        tokens = [self.profile_index[t] for t in profile_tokens if t in self.profile_index]
        loadout = Loadout()
        choices: list[Choice] = []

        def take(family: str, item: int | None, probability: float, is_locked: bool,
                 alternatives: list[tuple[int, float]]) -> None:  # fmt: skip
            choices.append(Choice(family, item, probability, is_locked, alternatives))
            if item is None:
                return
            token = self._token(family, item)
            if token is not None:
                tokens.append(token)
            if family in HANDS:
                loadout.weapons.append(item)
            elif family == "ring":
                loadout.rings.append(item)
            elif family == "spell":
                loadout.spells.append(item)
            else:
                loadout.armor[family] = item

        # Locked items first, so every model choice sees them.
        for family in [f.name for f in FAMILIES]:
            for item in locked.get(family, [])[: MAX_ITEMS.get(family, 1)]:
                take(family, item, 1.0, True, [])

        for family in (*HANDS, "ring", "spell", *ARMOR):
            limit_items = MAX_ITEMS.get(family, 1)
            chosen = list(locked.get(family, []))
            while len(chosen) < limit_items:
                logits = self._family_logits(tokens, numeric, family)
                probabilities = np.exp(logits - logits.max())
                probabilities /= probabilities.sum()
                allowed = self._allowed(family, loadout, stats, two_hand, limit, chosen)
                if not allowed.any():
                    break
                order = [i for i in np.argsort(-probabilities) if allowed[i]]
                best = order[0]
                n = len(self.candidates[family])
                alternatives = [(self.candidates[family][i], round(float(probabilities[i]), 4))
                                for i in order[1:] if i < n][:n_alternatives]  # fmt: skip
                if best == n:  # END
                    if family not in MAX_ITEMS:
                        take(family, None, float(probabilities[best]), False, alternatives)
                    break
                item = self.candidates[family][best]
                take(family, item, float(probabilities[best]), False, alternatives)
                chosen.append(item)

        effects = self.rules.active_effects(loadout)
        load = equip_load(stats["vitality"], effects)
        weight = self.rules.weight(loadout)
        total_slots = attunement_slots(stats["attunement"], effects)
        used = total_slots - self.rules.free_attunement_slots(loadout, stats["attunement"])
        return CompletedBuild(choices, loadout, weight, load, weight / load, total_slots, used)
