"""Complete a build slot by slot with the full-build network, under the game's rules.

Order: weapons (main weapon first), rings, spells, then armor. Armor comes last so
that it uses the weight budget that is left, including the extra equip load of a ring
such as Havel's. At each step the network sees everything chosen so far (and any item
the user locked), and the best candidate *that the rules allow* is taken. The four armor
pieces are chosen together instead (a small beam search, see `_choose_armor`), because
they share one weight budget. The rules:

* weapons: the build's stats meet the requirements (`features.effective_strength`;
  only the main weapon uses the build's two-handing);
* weight: after adding the item, the burden stays within the limit (70% by default,
  as the planner's armor optimizer). The main weapon is exempt: it comes first and is
  the heart of the build;
* rings: no two rings with the same name (Havel's Ring and Havel's Ring+1);
* spells: intelligence and faith meet the requirements (ring stat bonuses included)
  and the spell fits in the free attunement slots.

END ("leave this slot empty" / "no more rings or spells") competes with all the allowed
items together, so the network decides, for example, whether a build carries spells at
all. Every family starts "undecided" (see `slots.py`) and is decided once filled, so a
slot that is simply not chosen yet never looks like an empty one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from ds3_build_advisor.boss import BOSS_FOCUS, BossMatchups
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
ARMOR_BEAM = 4  # default armor beam; training picks one on validation builds
ARMOR_BEAMS = (1, 2, 4, 8, 16)  # the beam widths compared (1: one piece at a time)
UNLIKELY = 0.01  # an armor piece the network gives less than 1%: an odd choice

ArmorPick = tuple[str, int | None, float, list[tuple[int, float]]]  # family, item, p, alternatives
Preference = tuple[np.ndarray, float]  # (score per candidate, focus): see `boss.py`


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
                 catalog: dict[str, pd.DataFrame],
                 armor_beam: int | None = None) -> None:  # fmt: skip
        self.weights = weights
        # Partial armor sets kept by the search (1: one piece at a time); training stores
        # the width it chose in the metadata.
        self.armor_beam = armor_beam or metadata.get("armor_beam", ARMOR_BEAM)
        self.profile_index = {t: i for i, t in enumerate(metadata["profile_vocabulary"])}
        self.n_profile = len(self.profile_index)
        self.offset = {f: m["offset"] for f, m in metadata["families"].items()}
        self.candidates = {f: list(m["candidates"]) for f, m in metadata["families"].items()}
        self.local = {
            f: {item: i for i, item in enumerate(ids)} for f, ids in self.candidates.items()
        }
        # Inputs: profile tokens, item tokens, then one "not decided yet" token per family.
        self.unknown = {f: self.n_profile + len(weights["item_bias"]) + i
                        for i, f in enumerate(metadata["family_order"])}  # fmt: skip
        self.n_inputs = self.n_profile + len(weights["item_bias"]) + len(self.unknown)
        self.rules = GameRules(catalog)
        weapons = catalog["weapons"].set_index("weapon_id")
        self.weapon_table = {f: weapons.loc[self.candidates[f]].reset_index()
                             for f in HANDS}  # fmt: skip
        spells = catalog["spells"].set_index("spell_id")
        self.spell_req = spells.loc[self.candidates["spell"], ["int_req", "faith_req"]].to_numpy()
        armor = catalog["armor"]
        self.armor_set = (armor.set_index("armor_id")["armor_set"].dropna().to_dict()
                          if "armor_set" in armor else {})  # fmt: skip
        self.matchups = BossMatchups(catalog)
        self._boss_scores: dict[str, dict[str, np.ndarray]] = {}

    def boss_scores(self, boss: str) -> dict[str, np.ndarray]:
        """Matchup score of every armor and ring candidate against a boss (`boss.py`)."""
        if boss not in self._boss_scores:
            scores = {f: self.matchups.armor_scores(boss, self.candidates[f]) for f in ARMOR}
            scores["ring"] = self.matchups.ring_scores(boss, self.candidates["ring"])
            self._boss_scores[boss] = scores
        return self._boss_scores[boss]

    # ---------------------------------------------------------------- scoring ---

    def _family_probabilities(self, token_lists: list[list[int]], numeric: np.ndarray,
                              family: str) -> np.ndarray:  # fmt: skip
        """(len(token_lists), candidates + END): the family's softmax for each partial build."""
        rows = np.repeat(np.arange(len(token_lists)), [len(t) for t in token_lists])
        cols = np.concatenate([np.asarray(t, dtype=np.int64) for t in token_lists])
        x = sparse.csr_matrix((np.ones(len(cols), np.float32), (rows, cols)),
                              shape=(len(token_lists), self.n_inputs))  # fmt: skip
        numeric = np.repeat(numeric[None, :], len(token_lists), axis=0)
        logits = numpy_forward(self.weights, x, numeric, output="item")
        lo = self.offset[family]
        logits = logits[:, lo : lo + len(self.candidates[family]) + 1]
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    @staticmethod
    def _tilt(probabilities: np.ndarray, prefer: Preference | None) -> np.ndarray:
        """Items (not END) tilted toward high scores: p · exp(focus · score), rescaled to
        the same total. ``prefer`` = (score per candidate, focus), from a boss matchup."""
        if prefer is None or prefer[1] == 0:
            return probabilities
        scores, focus = prefer
        tilted = probabilities.copy()
        items = probabilities[:, :-1]
        weighted = items * np.exp(focus * scores)[None, :]
        tilted[:, :-1] = weighted * items.sum(1, keepdims=True) / weighted.sum(1, keepdims=True)
        return tilted

    def _ranked(self, family: str, probabilities: np.ndarray, allowed: np.ndarray,
                untilted: np.ndarray | None = None) -> tuple[list[int], bool]:  # fmt: skip
        """The allowed candidates, likeliest first, and whether END (empty) wins.

        END competes with *all* the allowed items together. Compared with the best item
        alone, END would win whenever the rules rule out the likeliest items (heavy armor
        over the weight limit), even though the model is sure that the slot is used.
        With a boss, items are ranked by the tilted probabilities but END is decided on
        the ``untilted`` ones: the boss changes which item fills a slot, not whether.
        Otherwise the tilt could pile up on items the rules forbid (a second Ring of
        Steel Protection) and leave the slot empty.
        """
        n = len(self.candidates[family])
        order = [i for i in np.argsort(-probabilities, kind="stable") if allowed[i] and i < n]
        base = probabilities if untilted is None else untilted
        p_items = float(base[order].sum()) if order else 0.0
        return order, bool(allowed[n] and (not order or base[n] >= p_items))

    def _alternatives(self, family: str, probabilities: np.ndarray, order: list[int],
                      best: int, k: int) -> list[tuple[int, float]]:  # fmt: skip
        return [(self.candidates[family][i], round(float(probabilities[i]), 4))
                for i in order if i != best][:k]  # fmt: skip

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
        boss: str | None = None,
        boss_focus: float = BOSS_FOCUS,
    ) -> CompletedBuild:
        """Fill every slot; ``locked`` items (family -> ids) are kept as they are.

        With a ``boss``, armor and rings lean toward protection against what it deals,
        by ``boss_focus`` (0: ignore the boss)."""
        locked = {f: list(v) for f, v in (locked or {}).items() if v}
        boss_scores = self.boss_scores(boss) if boss else {}
        prefer = {f: (s, boss_focus) for f, s in boss_scores.items()}
        tokens = [self.profile_index[t] for t in profile_tokens if t in self.profile_index]
        # Every family starts undecided; it is decided once filled (or left empty).
        tokens += list(self.unknown.values())
        loadout = Loadout()
        choices: list[Choice] = []

        def decide(family: str) -> None:
            if self.unknown[family] in tokens:
                tokens.remove(self.unknown[family])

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

        # Locked items first, so every model choice sees them. A locked single slot is
        # decided; a ring or spell set stays open to more items.
        for family in [f.name for f in FAMILIES]:
            for item in locked.get(family, [])[: MAX_ITEMS.get(family, 1)]:
                take(family, item, 1.0, True, [])
            if family in locked and family not in MAX_ITEMS:
                decide(family)

        # Weapons, rings and spells: one item at a time, the best one the rules allow.
        for family in (*HANDS, "ring", "spell"):
            limit_items = MAX_ITEMS.get(family, 1)
            chosen = list(locked.get(family, []))
            while len(chosen) < limit_items:
                untilted = self._family_probabilities([tokens], numeric, family)
                probabilities = self._tilt(untilted, prefer.get(family))[0]
                allowed = self._allowed(family, loadout, stats, two_hand, limit, chosen)
                if not allowed.any():
                    break
                n = len(self.candidates[family])
                order, end_wins = self._ranked(family, probabilities, allowed, untilted[0])
                best = n if end_wins else order[0]
                alternatives = self._alternatives(family, probabilities, order, best,
                                                  n_alternatives)  # fmt: skip
                if best == n:  # END
                    if family not in MAX_ITEMS:
                        take(family, None, float(probabilities[best]), False, alternatives)
                    break
                item = self.candidates[family][best]
                take(family, item, float(probabilities[best]), False, alternatives)
                chosen.append(item)
            decide(family)

        # Armor: the pieces the user did not lock, chosen together as a set.
        free = [f for f in ARMOR if f not in locked]
        for family, item, probability, alternatives in self._choose_armor(
            free, tokens, numeric, loadout, stats, limit, n_alternatives, prefer
        ):
            take(family, item, probability, False, alternatives)
            decide(family)

        effects = self.rules.active_effects(loadout)
        load = equip_load(stats["vitality"], effects)
        weight = self.rules.weight(loadout)
        total_slots = attunement_slots(stats["attunement"], effects)
        used = total_slots - self.rules.free_attunement_slots(loadout, stats["attunement"])
        return CompletedBuild(choices, loadout, weight, load, weight / load, total_slots, used)

    def _choose_armor(self, families: list[str], tokens: list[int], numeric: np.ndarray,
                      loadout: Loadout, stats: dict, limit: float, n_alternatives: int,
                      prefer: dict | None = None) -> list[ArmorPick]:  # fmt: skip
        """The armor pieces, chosen together by a beam search over the four slots.

        The four pieces share one weight budget. Chosen one at a time, the likeliest chest
        can use up the budget and leave only odd, unlikely pieces (or nothing) for the
        other slots: Havel's Armor with a Loincloth. The beam keeps the `armor_beam` best
        partial sets, scored by the sum of the log probabilities of their pieces (each
        given the pieces before it), and returns the best complete set. Every partial set
        stays under the weight limit, and END is decided per slot as in the greedy loop.
        Returns (family, item or None, probability, alternatives) in slot order.
        """
        # A beam: (score, input tokens, armor so far, choices so far).
        beams = [(0.0, list(tokens), dict(loadout.armor), [])]
        for family in families:
            n = len(self.candidates[family])
            untilted = self._family_probabilities([b[1] for b in beams], numeric, family)
            probabilities = self._tilt(untilted, (prefer or {}).get(family))
            expanded = []
            for (score, beam_tokens, armor, picks), p, base in zip(
                beams, probabilities, untilted, strict=True
            ):
                state = Loadout(loadout.weapons, armor, loadout.rings, loadout.spells)
                allowed = self._allowed(family, state, stats, False, limit, [])
                order, end_wins = self._ranked(family, p, allowed, base)
                for best in [n] if end_wins else order[: self.armor_beam]:
                    item = None if best == n else self.candidates[family][best]
                    next_tokens = [t for t in beam_tokens if t != self.unknown[family]]
                    next_armor = dict(armor)
                    if item is not None:
                        token = self._token(family, item)
                        if token is not None:
                            next_tokens.append(token)
                        next_armor[family] = item
                    pick = (family, item, float(p[best]),
                            self._alternatives(family, p, order, best, n_alternatives))  # fmt: skip
                    expanded.append((score + float(np.log(max(p[best], 1e-12))), next_tokens,
                                     next_armor, [*picks, pick]))  # fmt: skip
            expanded.sort(key=lambda beam: -beam[0])  # stable: ties keep the likelier piece
            beams = expanded[: self.armor_beam]
        return beams[0][3]


# ------------------------------------------------------------------ evaluation ---


def real_items(row: dict) -> dict[str, list[int]]:
    """The items of a dataset row, by family."""
    return {
        f.name: [int(row[c]) for c in f.columns if c in row and pd.notna(row[c])] for f in FAMILIES
    }


def compare_with_real(generator: BuildGenerator, frame: pd.DataFrame, n: int = 1000,
                      seed: int = 0) -> dict:  # fmt: skip
    """Generate builds from the profiles of real builds and compare them with the real ones.

    Per family: how often the slot is filled (rings, spells: how many items) in real and
    generated builds, and how often the generated item is the player's own (rings,
    spells: share of generated items that the player also used). Also the burden, and
    the armor as a whole (`armor_summary`). This checks what slot-by-slot ranking metrics
    cannot: whether whole builds look real.
    """
    from ds3_build_advisor.features import build_tokens, is_profile_token, numeric_features

    rows = frame.sample(min(n, len(frame)), random_state=seed).to_dict("records")
    real_fill, gen_fill, hits, totals = {}, {}, {}, {}
    real_burden, gen_burden = [], []
    real_armor, gen_armor, unlikely = [], [], 0
    for row in rows:
        stats = {s: int(row[s]) for s in ("vigor", "attunement", "endurance", "vitality",
                 "strength", "dexterity", "intelligence", "faith", "luck")}  # fmt: skip
        tokens = [t for t in build_tokens(row) if is_profile_token(t)]
        numeric = numeric_features(pd.DataFrame([row]))[0]
        build = generator.complete(tokens, numeric, stats, two_hand=bool(row["two_hand"]))
        real = real_items(row)
        generated = {f.name: [] for f in FAMILIES}
        for choice in build.choices:
            if choice.item_id is not None:
                generated[choice.family].append(choice.item_id)
        for family in generated:
            real_fill.setdefault(family, []).append(len(real[family]))
            gen_fill.setdefault(family, []).append(len(generated[family]))
            if generated[family] and real[family]:
                hits[family] = hits.get(family, 0) + len(set(generated[family]) & set(real[family]))
                totals[family] = totals.get(family, 0) + len(generated[family])
        gen_burden.append(build.burden)
        hands = [i for f in ("right1", "right2", "left1", "left2") for i in real[f]]
        loadout = Loadout(hands, {f: real[f][0] for f in ARMOR if real[f]}, real["ring"],
                          real["spell"])  # fmt: skip
        real_burden.append(generator.rules.burden(loadout, stats["vitality"]))
        real_armor.append(loadout.armor)
        gen_armor.append(build.loadout.armor)
        unlikely += any(c.family in ARMOR and c.item_id is not None and not c.locked
                        and c.probability < UNLIKELY for c in build.choices)  # fmt: skip
    single = {f.name for f in FAMILIES if not f.multi}
    report = {"n": len(rows), "families": {}}
    for family in real_fill:
        real_values, gen_values = np.array(real_fill[family]), np.array(gen_fill[family])
        report["families"][family] = {
            ("filled_real" if family in single else "items_real"): round(
                float((real_values > 0).mean() if family in single else real_values.mean()), 3),
            ("filled_generated" if family in single else "items_generated"): round(
                float((gen_values > 0).mean() if family in single else gen_values.mean()), 3),
            "player_item_share": round(hits.get(family, 0) / max(totals.get(family, 0), 1), 3),
        }  # fmt: skip
    for name, values in (("real", real_burden), ("generated", gen_burden)):
        values = np.array(values)
        report[f"burden_{name}"] = {
            "median": round(float(np.median(values)), 3),
            "at_most_70": round(float((values <= 0.7).mean()), 3),
        }
    armor_hits = sum(hits.get(f, 0) for f in ARMOR)
    pieces = sum(totals.get(f, 0) for f in ARMOR)  # generated pieces where the player has one
    report["armor"] = {
        "real": armor_summary(real_armor, generator.armor_set),
        "generated": {
            **armor_summary(gen_armor, generator.armor_set),
            "unlikely_piece": round(unlikely / len(rows), 3),
            "player_piece": round(armor_hits / max(pieces, 1), 4),
            "pieces": pieces,
        },
    }
    return report


def armor_summary(sets: list[dict[str, int]], armor_set: dict[int, str]) -> dict:
    """How whole the armor is: all four pieces worn, one complete set (every piece from the
    same armor set), and how many different chests appear (variety)."""
    four = [len(s) == len(ARMOR) for s in sets]
    names = [{armor_set.get(i) for i in s.values()} for s in sets]  # None: not in a set
    one_set = [w and len(n) == 1 and None not in n for w, n in zip(four, names, strict=True)]
    return {
        "all_four": round(float(np.mean(four)), 3),
        "one_set": round(float(np.mean(one_set)), 3),
        "distinct_chests": len({s["body"] for s in sets if "body" in s}),
    }


def choose_armor_beam(generator: BuildGenerator, frame: pd.DataFrame,
                      widths: tuple[int, ...] = ARMOR_BEAMS, n: int = 1000,
                      seed: int = 0) -> dict:  # fmt: skip
    """Compare armor beam widths on builds the model did not train on (validation).

    Accuracy first: how often the generated piece is the player's own. Widths within one
    standard error of the best share are tied (exact matches among hundreds of pieces
    are rare and noisy), and among them the one with the fewest odd pieces (< 1% for the
    network) wins, which is what the search is for. Also reported: complete sets, variety.
    """
    previous, per_width = generator.armor_beam, {}
    try:
        for width in widths:
            generator.armor_beam = width
            report = compare_with_real(generator, frame, n=n, seed=seed)
            per_width[width] = report["armor"]["generated"]
    finally:
        generator.armor_beam = previous
    share = {w: per_width[w]["player_piece"] for w in widths}
    best = max(widths, key=lambda w: share[w])
    se = float(np.sqrt(share[best] * (1 - share[best]) / max(per_width[best]["pieces"], 1)))
    tied = [w for w in widths if share[w] >= share[best] - se]
    chosen = min(tied, key=lambda w: (per_width[w]["unlikely_piece"], w))
    return {"n": report["n"], "real": report["armor"]["real"],
            "widths": {str(w): per_width[w] for w in widths},
            "standard_error": round(se, 4), "tied": tied, "chosen": chosen}  # fmt: skip
