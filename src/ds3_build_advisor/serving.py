"""Recommendation service shared by the FastAPI app and the Streamlit demo.

Loads the artifacts written by `train.py` (NumPy arrays + JSON + the item catalog)
and answers "which main weapon for this build?". No PyTorch or scikit-learn needed.
"""

from __future__ import annotations

import json
import os
from functools import cached_property
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ds3_build_advisor.config import PROJECT_ROOT
from ds3_build_advisor.data.catalog import INFUSIONS, STATS
from ds3_build_advisor.features import (
    STYLE_TAGS,
    build_tokens,
    meets_requirements,
    numeric_features,
)
from ds3_build_advisor.models.infusion import softmax
from ds3_build_advisor.models.neural import numpy_forward

DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def resolve_artifacts_dir() -> Path:
    """The artifacts folder: $DS3_ARTIFACTS_DIR if set (Docker, tests), else <project>/artifacts.

    Read when needed rather than at import time, so the variable can be set later.
    """
    return Path(os.environ.get("DS3_ARTIFACTS_DIR", DEFAULT_ARTIFACTS_DIR))


CLASSES = ("Knight", "Mercenary", "Warrior", "Herald", "Thief",
           "Assassin", "Sorcerer", "Pyromancer", "Cleric", "Deprived")  # fmt: skip

StyleTag = Literal[tuple(STYLE_TAGS)]  # type: ignore[valid-type]
StatValue = Annotated[int, Field(ge=1, le=99)]


class Stats(BaseModel):
    vigor: StatValue
    attunement: StatValue
    endurance: StatValue
    vitality: StatValue
    strength: StatValue
    dexterity: StatValue
    intelligence: StatValue
    faith: StatValue
    luck: StatValue


class BuildProfile(BaseModel):
    """What a player tells the advisor. Only class and stats are required."""

    starting_class: Literal[CLASSES]  # type: ignore[valid-type]
    stats: Stats
    two_hand: bool = False
    style: list[StyleTag] = Field(default_factory=list, max_length=len(STYLE_TAGS))
    armor: list[str] = Field(default_factory=list, max_length=4, description="armor names")
    rings: list[str] = Field(default_factory=list, max_length=4, description="e.g. Havel's Ring+1")
    spells: list[str] = Field(default_factory=list, max_length=10)
    other_weapons: list[str] = Field(
        default_factory=list, max_length=5, description="weapons in the other hand slots"
    )

    @property
    def level(self) -> int:
        return sum(self.stats.model_dump().values()) - 89


class RecommendRequest(BaseModel):
    build: BuildProfile
    k: int = Field(default=10, ge=1, le=50)
    only_wieldable: bool = Field(
        default=False, description="hide weapons whose stat requirements are not met"
    )


class InfusionSuggestion(BaseModel):
    infusion: str
    probability: float


class Recommendation(BaseModel):
    weapon_id: int
    name: str
    weapon_type: str
    score: float = Field(description="probability among all candidate weapons")
    requirements: dict[str, int]
    meets_requirements: bool
    missing: dict[str, int] = Field(description="points still needed per stat")
    infusions: list[InfusionSuggestion] = Field(description="top 3, empty if not infusable")


class ValidationError(ValueError):
    """Raised for builds that are impossible in the game or name unknown items."""


class Advisor:
    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.dir = Path(artifacts_dir) if artifacts_dir else resolve_artifacts_dir()
        self.metadata = json.loads((self.dir / "metadata.json").read_text(encoding="utf-8"))
        with np.load(self.dir / "model.npz") as weights:
            self.weights = {name: weights[name] for name in weights.files}
        with np.load(self.dir / "infusion.npz") as infusion:
            self.infusion = {name: infusion[name] for name in infusion.files}
        self.catalog = {
            path.stem: pd.read_parquet(path) for path in (self.dir / "catalog").glob("*.parquet")
        }
        self.vocabulary = {token: i for i, token in enumerate(self.metadata["vocabulary"])}
        weapons = self.catalog["weapons"].set_index("weapon_id")
        self.candidates = weapons.loc[self.metadata["candidates"]].reset_index()
        self.classes = self.catalog["starting_classes"].set_index("starting_class")
        self._infusion_prior_row = {
            int(w): i for i, w in enumerate(self.infusion["prior_weapon_ids"])
        }
        neighbors_path = self.dir / "weapon_neighbors.json"
        self.neighbors = (
            json.loads(neighbors_path.read_text(encoding="utf-8"))
            if neighbors_path.exists()
            else {}
        )

    # ------------------------------------------------------------ name lookups ---

    @cached_property
    def item_ids(self) -> dict[str, dict[str, int]]:
        """Item name -> id, per kind (rings use their +1/+2 display name)."""
        c = self.catalog
        return {
            "armor": dict(zip(c["armor"]["name"], c["armor"]["armor_id"], strict=True)),
            "rings": dict(zip(c["rings"]["display_name"], c["rings"]["ring_id"], strict=True)),
            "spells": dict(zip(c["spells"]["name"], c["spells"]["spell_id"], strict=True)),
            "weapons": dict(zip(c["weapons"]["name"], c["weapons"]["weapon_id"], strict=True)),
        }

    def _ids(self, kind: str, names: list[str]) -> list[int]:
        unknown = [n for n in names if n not in self.item_ids[kind]]
        if unknown:
            raise ValidationError(f"unknown {kind}: {', '.join(unknown)}")
        return [self.item_ids[kind][n] for n in names]

    # ------------------------------------------------------------ build -> row ---

    def to_row(self, profile: BuildProfile) -> dict:
        """The profile as a build row, in the same format as the training data."""
        stats = profile.stats.model_dump()
        base = self.classes.loc[profile.starting_class]
        too_low = {s: int(base[s]) for s in STATS if stats[s] < base[s]}
        if too_low:
            raise ValidationError(f"stats below the {profile.starting_class} minimum: {too_low}")
        row: dict = {"starting_class": profile.starting_class, **stats, "level": profile.level,
                     "two_hand": profile.two_hand, "hollowing": 0, "covenant": None,
                     "tags": list(dict.fromkeys(profile.style))}  # fmt: skip
        weapon_ids = self._ids("weapons", profile.other_weapons)
        for slot, wid in zip(("rh2_id", "rh3_id", "lh1_id", "lh2_id", "lh3_id"), weapon_ids,
                             strict=False):  # fmt: skip
            row[slot] = wid
        armor_ids = self._ids("armor", profile.armor)
        for slot, aid in zip(("head_id", "body_id", "arms_id", "legs_id"), armor_ids, strict=False):
            row[slot] = aid
        for i, rid in enumerate(self._ids("rings", profile.rings), start=1):
            row[f"ring{i}_id"] = rid
        for i, sid in enumerate(self._ids("spells", profile.spells), start=1):
            row[f"spell{i}_id"] = sid
        return row

    # ------------------------------------------------------------ inference ---

    def weapon_scores(self, profile: BuildProfile) -> tuple[np.ndarray, pd.DataFrame]:
        from scipy import sparse

        row = self.to_row(profile)
        indices = sorted({self.vocabulary[t] for t in build_tokens(row) if t in self.vocabulary})
        tokens = sparse.csr_matrix(
            (np.ones(len(indices), dtype=np.float32), (np.zeros(len(indices), int), indices)),
            shape=(1, len(self.vocabulary)),
        )
        frame = pd.DataFrame([row])
        logits = numpy_forward(self.weights, tokens, numeric_features(frame))[0]
        return softmax(logits[None, :])[0], frame

    def suggest_infusions(self, frame: pd.DataFrame, weapon_ids: list[int]) -> np.ndarray:
        """(len(weapon_ids), 16) infusion probabilities for this build."""
        types = self.metadata["infusion_weapon_types"]
        weapon_types = self.candidates.set_index("weapon_id")["weapon_type"]
        rows = []
        for wid in weapon_ids:
            one_hot = [float(weapon_types[wid] == t) for t in types]
            prior_index = self._infusion_prior_row.get(int(wid))
            prior = (self.infusion["prior"][prior_index] if prior_index is not None
                     else self.infusion["default_prior"])  # fmt: skip
            rows.append(np.concatenate([numeric_features(frame)[0], one_hot, prior]))
        logits = np.array(rows) @ self.infusion["coef"].T + self.infusion["intercept"]
        return softmax(logits)

    def recommend(self, request: RecommendRequest) -> list[Recommendation]:
        probabilities, frame = self.weapon_scores(request.build)
        ok = meets_requirements(frame, self.candidates)[0]
        order = np.argsort(-probabilities)
        if request.only_wieldable:
            order = order[ok[order]]
        top = order[: request.k]
        weapons = self.candidates.iloc[top]
        infusable = weapons["infusable"].to_numpy()
        infusion_proba = self.suggest_infusions(frame, weapons["weapon_id"].tolist())

        stats = frame.iloc[0]
        effective = {
            "strength": int(np.floor(stats["strength"] * 1.5)) if stats["two_hand"]
            else int(stats["strength"]),
            "dexterity": int(stats["dexterity"]),
            "intelligence": int(stats["intelligence"]),
            "faith": int(stats["faith"]),
        }  # fmt: skip
        results = []
        for i, (index, weapon) in enumerate(zip(top, weapons.itertuples(), strict=True)):
            requirements = {s: int(getattr(weapon, f"req_{s}")) for s in effective}
            missing = {s: r - effective[s] for s, r in requirements.items() if r > effective[s]}
            suggestions = []
            if infusable[i]:
                best = np.argsort(-infusion_proba[i])[:3]
                suggestions = [
                    InfusionSuggestion(
                        infusion=INFUSIONS[j], probability=round(float(infusion_proba[i, j]), 4)
                    )
                    for j in best
                ]
            results.append(
                Recommendation(
                    weapon_id=int(weapon.weapon_id),
                    name=weapon.name,
                    weapon_type=weapon.weapon_type,
                    score=round(float(probabilities[index]), 5),
                    requirements=requirements,
                    meets_requirements=bool(ok[index]),
                    missing=missing,
                    infusions=suggestions,
                )
            )
        return results

    # ------------------------------------------------------------ similarity ---

    def similar_weapons(self, weapon_id: int, space: str = "usage", k: int = 5) -> list[dict]:
        if space not in ("usage", "stats"):
            raise ValidationError("space must be 'usage' or 'stats'")
        entry = self.neighbors.get(str(weapon_id))
        if entry is None:
            raise ValidationError(f"no neighbors for weapon {weapon_id}")
        names = self.catalog["weapons"].set_index("weapon_id")
        return [
            {"weapon_id": int(w), "name": names.at[int(w), "name"],
             "weapon_type": names.at[int(w), "weapon_type"], "similarity": round(float(s), 3)}
            for w, s in entry[space][:k]
        ]  # fmt: skip

    def options(self) -> dict:
        """Everything a client needs to build its input form."""
        return {
            "classes": self.classes.reset_index().to_dict("records"),
            "style_tags": list(STYLE_TAGS),
            "armor": sorted(self.item_ids["armor"]),
            "rings": sorted(self.item_ids["rings"]),
            "spells": sorted(self.item_ids["spells"]),
            "weapons": sorted(self.item_ids["weapons"]),
        }
