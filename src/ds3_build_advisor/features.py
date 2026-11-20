"""Turn a build into model inputs.

Every model sees the same information about a build, in two forms:

* **tokens**: a bag of discrete facts such as ``class=Knight``, ``strength=40-49``,
  ``ring=r13`` or ``tag=pvp``. Co-occurrence and matrix factorization models work on
  these directly; the neural model learns one embedding per token.
* **numeric features**: the raw stats scaled to [0, 1], for models that can use
  exact values (logistic regression, gradient boosting, neural network).

The main weapon (right hand 1) and its infusion are the prediction targets, so they
never appear in the inputs.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from ds3_build_advisor.data.catalog import STATS

# ------------------------------------------------------------------ style tags ---

# Play-style vocabulary matched in a build's title and description. On purpose it
# contains no weapon names, weapon types or infusion names: those would reveal the
# answer (e.g. "Dark Sword PvP") instead of describing how the player wants to play.
STYLE_TAGS: dict[str, str] = {
    "pvp": r"\bpvp\b|\bduel(?:s|ing|ist)?\b|fight ?club|\bfc\b|\barena\b",
    "invasion": r"\binvad(?:e|er|ers|ing)\b|\binvasions?\b|\bgank(?:er|ers|ing)?\b",
    "pve": r"\bpve\b|\bboss(?:es)?\b|\bplaythrough\b|\bspeedrun\b",
    "coop": r"\bco-?op\b|\bsunbro\b|\bsummon(?:s|ing)?\b|\bjolly\b",
    "cosplay": r"\bcosplay\b|\brole ?play\b|\brp\b|\blore\b|\bfashion\b|\bdrip\b",
    "meme": r"\bmeme\b|\bjoke\b|\btroll\b|\bchallenge\b|\bsl1\b",
    "tank": r"\btank(?:y)?\b|\bpoise\b",
    "quality": r"\bquality\b",
    "strength": r"\bstr(?:ength)?\b",
    "dexterity": r"\bdex(?:terity)?\b",
    "sorcery": r"\bsorc(?:ery|erer|eress)?\b|\bmage\b|\bwizard\b|\bint(?:elligence)?\b",
    "faith": r"\bfaith\b|\bmiracles?\b|\bcleric\b|\bpaladin\b",
    "pyromancy": r"\bpyro(?:mancy|mancer)?\b",
    "hex": r"\bhex(?:er|es)?\b|\bdark magic\b",
    "luck": r"\bluck\b",
    "bleed": r"\bbleed(?:ing)?\b",
    "frost": r"\bfrost\b",
}
_TAG_PATTERNS = {tag: re.compile(pattern) for tag, pattern in STYLE_TAGS.items()}


def extract_tags(text: str | None) -> list[str]:
    """Style tags found in free text, in vocabulary order."""
    lowered = (text or "").lower()
    return [tag for tag, pattern in _TAG_PATTERNS.items() if pattern.search(lowered)]


# ------------------------------------------------------------------ tokens ---

# Bin edges chosen around common weapon requirements and the game's soft caps (40/60).
STAT_EDGES = (10, 15, 20, 25, 30, 40, 50, 60)
LEVEL_EDGES = (30, 60, 90, 120, 126, 151, 201)  # 120-125 is the PvP matchmaking standard

HAND_SLOTS = {"rh": ("rh2_id", "rh3_id"), "lh": ("lh1_id", "lh2_id", "lh3_id")}
ARMOR_SLOTS = ("head_id", "body_id", "arms_id", "legs_id")
RING_SLOTS = ("ring1_id", "ring2_id", "ring3_id", "ring4_id")
SPELL_SLOTS = tuple(f"spell{i}_id" for i in range(1, 11))


def bin_label(value: float, edges: Iterable[int]) -> str:
    """Human-readable bin: ``bin_label(42, (10, 20, 40, 50)) == "40-49"``."""
    edges = list(edges)
    if value < edges[0]:
        return f"<{edges[0]}"
    for low, high in zip(edges, edges[1:], strict=False):
        if value < high:
            return f"{low}-{high - 1}"
    return f"{edges[-1]}+"


def _present(value: Any) -> bool:
    return value is not None and not (isinstance(value, float) and np.isnan(value))


PROFILE_PREFIXES = ("class=", *(f"{s}=" for s in STATS), "level=", "two_hand", "tag=")


def is_profile_token(token: str) -> bool:
    """Tokens a demo user typically provides: class, stats, level, two-handing, style.

    Everything else (armor, rings, spells, other weapons, covenant) is "equipment".
    """
    return token.startswith(PROFILE_PREFIXES)


def build_tokens(build: Mapping[str, Any]) -> list[str]:
    """All discrete facts about a build, except its main weapon and that weapon's infusion."""
    tokens = [f"class={build['starting_class']}"]
    if _present(build.get("covenant")):
        tokens.append(f"covenant={build['covenant']}")
    if build.get("two_hand"):
        tokens.append("two_hand")
    tokens += [f"{stat}={bin_label(build[stat], STAT_EDGES)}" for stat in STATS]
    tokens.append(f"level={bin_label(build['level'], LEVEL_EDGES)}")
    for hand, slots in HAND_SLOTS.items():
        tokens += [f"{hand}=w{int(build[s])}" for s in slots if _present(build.get(s))]
    tokens += [f"armor=a{int(build[s])}" for s in ARMOR_SLOTS if _present(build.get(s))]
    tokens += [f"ring=r{int(build[s])}" for s in RING_SLOTS if _present(build.get(s))]
    tokens += [f"spell=s{int(build[s])}" for s in SPELL_SLOTS if _present(build.get(s))]
    tokens += [f"tag={tag}" for tag in build.get("tags", [])]
    return sorted(set(tokens))  # a bag: order and repeats carry no meaning


# ------------------------------------------------------------------ numeric ---

NUMERIC_FEATURES = (*STATS, "level", "hollowing", "two_hand")


def numeric_features(frame: pd.DataFrame) -> np.ndarray:
    """Stats scaled to [0, 1] with fixed constants (no fitting, so no train/test leakage)."""
    columns = [frame[stat] / 99 for stat in STATS]
    columns.append(frame["level"] / 802)  # 802 = every stat at 99
    columns.append(frame["hollowing"].clip(0, 99) / 99)
    columns.append(frame["two_hand"].astype(float))
    return np.column_stack(columns).astype(np.float32)


# ------------------------------------------------------------------ requirements ---


BOW_TYPES = ("Bow", "Greatbow", "Crossbow")


def effective_strength(
    strength: np.ndarray, two_hand: np.ndarray, weapons: pd.DataFrame
) -> np.ndarray:
    """Strength used for each (build, weapon) requirement check: (n_builds, n_weapons).

    Same rule as the game planner: two-handing multiplies strength by 1.5 (rounded down,
    at most 99); bows and crossbows always count as two-handed; weapons wielded as a pair
    (``dual_wield``: twinblades, paired swords...) never get the bonus.
    """
    strength = np.asarray(strength, dtype=float)[:, None]
    boosted = np.minimum(np.floor(strength * 1.5), 99)
    two_handed = np.asarray(two_hand, dtype=bool)[:, None]
    bow = weapons["weapon_type"].isin(BOW_TYPES).to_numpy()[None, :]
    paired = weapons["dual_wield"].to_numpy(dtype=bool)[None, :]
    return np.where(paired, strength, np.where(two_handed | bow, boosted, strength))


def meets_requirements(frame: pd.DataFrame, weapons: pd.DataFrame) -> np.ndarray:
    """Boolean matrix (n_builds, n_weapons): can each build wield each weapon properly?"""
    strength = effective_strength(frame["strength"], frame["two_hand"], weapons)
    ok = strength >= weapons["req_strength"].to_numpy()[None, :]
    for stat in ("dexterity", "intelligence", "faith"):
        ok &= frame[stat].to_numpy()[:, None] >= weapons[f"req_{stat}"].to_numpy()[None, :]
    return ok


# ------------------------------------------------------------------ encoder ---


@dataclass
class Encoded:
    """Model-ready view of a set of builds."""

    tokens: sparse.csr_matrix  # (n_builds, n_tokens), 1 where the build has the token
    numeric: np.ndarray  # (n_builds, n_numeric)
    y: np.ndarray  # (n_builds,) index of the main weapon in `Encoder.candidates`
    frame: pd.DataFrame  # the original rows (stats, dates...) for analysis

    def __len__(self) -> int:
        return len(self.y)

    def keep_tokens(self, mask: np.ndarray) -> Encoded:
        """Same builds, with only the token columns where ``mask`` is True."""
        filtered = sparse.csr_matrix(self.tokens.multiply(mask[None, :].astype(np.float32)))
        # Masked entries must disappear from the structure, not stay as stored zeros:
        # some models read the positions of stored entries (EmbeddingBag, ALS fold-in).
        filtered.eliminate_zeros()
        return Encoded(filtered, self.numeric, self.y, self.frame)


class Encoder:
    """Maps builds to token indices and main weapons to candidate indices.

    The token vocabulary is learned on the training split only (tokens seen fewer
    than ``min_count`` times are dropped: too rare to learn anything from).
    The candidates are fixed by the catalog: every weapon that is not a shield.
    """

    def __init__(self, weapons: pd.DataFrame, min_count: int = 5) -> None:
        self.min_count = min_count
        candidates = weapons[weapons["weapon_type"] != "Shield"].sort_values("weapon_id")
        self.candidates = candidates.reset_index(drop=True)
        self.candidate_index = {wid: i for i, wid in enumerate(self.candidates["weapon_id"])}
        self.vocabulary: dict[str, int] = {}

    @property
    def n_candidates(self) -> int:
        return len(self.candidates)

    @property
    def tokens(self) -> list[str]:
        return list(self.vocabulary)

    def profile_mask(self) -> np.ndarray:
        """Boolean array over the vocabulary: True for profile tokens."""
        return np.array([is_profile_token(t) for t in self.vocabulary], dtype=bool)

    def fit(self, frame: pd.DataFrame) -> Encoder:
        counts = Counter(token for tokens in frame["tokens"] for token in tokens)
        kept = sorted(token for token, count in counts.items() if count >= self.min_count)
        self.vocabulary = {token: i for i, token in enumerate(kept)}
        return self

    def token_matrix(self, token_lists: Iterable[list[str]]) -> sparse.csr_matrix:
        rows, cols = [], []
        n = 0
        for n, tokens in enumerate(token_lists, start=1):
            for token in tokens:
                index = self.vocabulary.get(token)
                if index is not None:
                    rows.append(n - 1)
                    cols.append(index)
        data = np.ones(len(rows), dtype=np.float32)
        return sparse.csr_matrix((data, (rows, cols)), shape=(n, len(self.vocabulary)))

    def transform(self, frame: pd.DataFrame) -> Encoded:
        y = frame["target_weapon_id"].map(self.candidate_index)
        if y.isna().any():
            raise ValueError("some targets are not candidate weapons")
        return Encoded(
            tokens=self.token_matrix(frame["tokens"]),
            numeric=numeric_features(frame),
            y=y.to_numpy(dtype=np.int64),
            frame=frame.reset_index(drop=True),
        )
