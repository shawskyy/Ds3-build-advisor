"""Whole builds as slots, for the full-build recommender.

A build fills ten kinds of slots ("families"):

* four hand slots: ``right1`` (the main weapon), ``right2``, ``left1``, ``left2``;
* four armor slots: ``head``, ``body``, ``arms``, ``legs``;
* ``ring`` (up to 4) and ``spell`` (up to 10), which hold sets of items.

Each family has its own list of candidate items plus one special last candidate, END:
for a single slot it means "leave it empty", for rings and spells "no more". The same
weapon is a different candidate in ``right2`` and in ``left1``, so the model can learn
that shields go in the left hand and backup weapons in the right.

The model sees a build as tokens: the profile tokens of `features.py` (class, stats,
level, two-handing, style tags), one token per *visible* item, such as ``left1=w5`` or
``ring=r13``, and one "unknown" token per family that is not decided yet. Without that
last kind, a missing helmet token would be ambiguous: "the build has no helmet" or "the
helmet is still to be chosen". Which items are visible changes during training (see
`models/completion.py`); this module only says which items a build has.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from ds3_build_advisor.features import build_tokens, is_profile_token, numeric_features


@dataclass(frozen=True)
class Family:
    name: str
    columns: tuple[str, ...]  # dataset columns holding this family's item ids
    kind: str  # catalog table: "weapon", "armor", "ring" or "spell"
    multi: bool = False  # a set of items (rings, spells) rather than one slot
    prefix: str = "w"  # token letter: right1=w12, head=a3, ring=r13, spell=s4


FAMILIES: tuple[Family, ...] = (
    Family("right1", ("rh1_id",), "weapon"),
    Family("right2", ("rh2_id",), "weapon"),
    Family("left1", ("lh1_id",), "weapon"),
    Family("left2", ("lh2_id",), "weapon"),
    Family("head", ("head_id",), "armor", prefix="a"),
    Family("body", ("body_id",), "armor", prefix="a"),
    Family("arms", ("arms_id",), "armor", prefix="a"),
    Family("legs", ("legs_id",), "armor", prefix="a"),
    Family("ring", tuple(f"ring{i}_id" for i in range(1, 5)), "ring", multi=True, prefix="r"),
    Family("spell", tuple(f"spell{i}_id" for i in range(1, 11)), "spell", multi=True, prefix="s"),
)
FAMILY_INDEX = {family.name: i for i, family in enumerate(FAMILIES)}
ARMOR_TYPES = {"head": "Head", "body": "Body", "arms": "Arms", "legs": "Legs"}


def family_candidates(catalog: dict[str, pd.DataFrame]) -> dict[str, list[int]]:
    """Catalog ids each family can hold, sorted (END is added by `SlotVocabulary`)."""
    weapons, armor = catalog["weapons"], catalog["armor"]
    all_weapons = sorted(weapons["weapon_id"])
    out = {
        # The main weapon task excludes shields, as in the main-weapon models.
        "right1": sorted(weapons.loc[weapons["weapon_type"] != "Shield", "weapon_id"]),
        "right2": all_weapons,
        "left1": all_weapons,
        "left2": all_weapons,
        "ring": sorted(catalog["rings"]["ring_id"]),
        "spell": sorted(catalog["spells"]["spell_id"]),
    }
    for family, armor_type in ARMOR_TYPES.items():
        out[family] = sorted(armor.loc[armor["armor_type"] == armor_type, "armor_id"])
    return {family.name: [int(i) for i in out[family.name]] for family in FAMILIES}


class SlotVocabulary:
    """Numbering of every (family, item) pair, shared by inputs and outputs.

    Outputs are laid out family after family: family ``f`` owns the output range
    ``[offset[f], offset[f] + size[f])``, whose last position is END.
    """

    def __init__(self, catalog: dict[str, pd.DataFrame]) -> None:
        self.candidates = family_candidates(catalog)
        self.local = {
            f: {item: i for i, item in enumerate(ids)} for f, ids in self.candidates.items()
        }
        self.size = {f: len(ids) + 1 for f, ids in self.candidates.items()}  # + END
        self.offset: dict[str, int] = {}
        total = 0
        for family in FAMILIES:
            self.offset[family.name] = total
            total += self.size[family.name]
        self.n_outputs = total

    def end(self, family: str) -> int:
        """Local index of END in ``family``."""
        return self.size[family] - 1

    def token(self, family: str, item: int) -> str:
        return f"{family}={FAMILIES[FAMILY_INDEX[family]].prefix}{item}"


@dataclass
class SlotData:
    """Builds ready for the full-build models."""

    profile: sparse.csr_matrix  # (n_builds, n_profile_tokens)
    numeric: np.ndarray  # (n_builds, 12)
    # One row per item a build has: which build, which family, which candidate.
    entry_build: np.ndarray
    entry_family: np.ndarray
    entry_local: np.ndarray
    frame: pd.DataFrame

    def __len__(self) -> int:
        return self.profile.shape[0]

    def entry_output(self, vocab: SlotVocabulary) -> np.ndarray:
        """Global output (and item input) index of every entry."""
        offsets = np.array([vocab.offset[f.name] for f in FAMILIES])
        return offsets[self.entry_family] + self.entry_local


class SlotEncoder:
    """Profile-token vocabulary + item numbering, fitted on training builds."""

    def __init__(self, catalog: dict[str, pd.DataFrame], min_count: int = 5) -> None:
        self.vocab = SlotVocabulary(catalog)
        self.min_count = min_count

    def fit(self, frame: pd.DataFrame) -> SlotEncoder:
        counts = Counter(t for tokens in self._profile_tokens(frame) for t in tokens)
        kept = sorted(t for t, c in counts.items() if c >= self.min_count)
        self.profile_vocabulary = {t: i for i, t in enumerate(kept)}
        return self

    @property
    def n_profile(self) -> int:
        return len(self.profile_vocabulary)

    def metadata(self) -> dict:
        """What serving needs to rebuild the inputs and read the outputs (JSON-ready)."""
        vocab = self.vocab
        return {
            "profile_vocabulary": sorted(self.profile_vocabulary, key=self.profile_vocabulary.get),
            "families": {
                f.name: {"offset": vocab.offset[f.name], "candidates": vocab.candidates[f.name]}
                for f in FAMILIES
            },
            "family_order": [f.name for f in FAMILIES],  # order of the "unknown" tokens
        }

    @property
    def unknown_offset(self) -> int:
        """Index of the first "family not decided yet" input token."""
        return self.n_profile + self.vocab.n_outputs

    def unknown_token(self, family: str) -> int:
        return self.unknown_offset + FAMILY_INDEX[family]

    @property
    def n_inputs(self) -> int:
        """Input tokens: profile tokens, one per (family, item) output, one per family."""
        return self.n_profile + self.vocab.n_outputs + len(FAMILIES)

    @staticmethod
    def _profile_tokens(frame: pd.DataFrame) -> list[list[str]]:
        tokens = frame["tokens"] if "tokens" in frame else [
            build_tokens(row) for row in frame.to_dict("records")
        ]  # fmt: skip
        return [[t for t in row if is_profile_token(t)] for row in tokens]

    def transform(self, frame: pd.DataFrame) -> SlotData:
        frame = frame.reset_index(drop=True)
        rows, cols = [], []
        for i, tokens in enumerate(self._profile_tokens(frame)):
            for t in tokens:
                j = self.profile_vocabulary.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        profile = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(frame), self.n_profile)
        )
        builds, families, locals_ = [], [], []
        for f_index, family in enumerate(FAMILIES):
            local = self.vocab.local[family.name]
            seen: set[tuple[int, int]] = set()
            for column in family.columns:
                if column not in frame:
                    continue
                values = frame[column].to_numpy()
                for i in np.flatnonzero(pd.notna(values)):
                    j = local.get(int(values[i]))
                    if j is not None and (i, j) not in seen:  # unknown items are skipped
                        seen.add((i, j))
                        builds.append(i)
                        families.append(f_index)
                        locals_.append(j)
        order = np.lexsort((locals_, families, builds))
        return SlotData(
            profile=profile,
            numeric=numeric_features(frame),
            entry_build=np.asarray(builds, dtype=np.int64)[order],
            entry_family=np.asarray(families, dtype=np.int64)[order],
            entry_local=np.asarray(locals_, dtype=np.int64)[order],
            frame=frame,
        )
