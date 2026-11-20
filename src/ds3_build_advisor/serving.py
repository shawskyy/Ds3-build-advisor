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

from ds3_build_advisor.boss import BOSS_FOCUS, tilt
from ds3_build_advisor.config import PROJECT_ROOT
from ds3_build_advisor.data.catalog import INFUSIONS, STATS
from ds3_build_advisor.data.images import load_links
from ds3_build_advisor.features import (
    STYLE_TAGS,
    build_tokens,
    effective_strength,
    is_profile_token,
    meets_requirements,
    numeric_features,
)
from ds3_build_advisor.generate import BuildGenerator
from ds3_build_advisor.models.infusion import softmax
from ds3_build_advisor.models.neural import numpy_forward
from ds3_build_advisor.slots import FAMILIES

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
IMAGE_HELP = ("link to the item's picture on the Dark Souls Wiki (game art by FromSoftware, "
              "not hosted here); None if the wiki has none")  # fmt: skip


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
    image: str | None = Field(default=None, description=IMAGE_HELP)


Hand = Literal["right1", "right2", "left1", "left2"]


class FullBuildRequest(BaseModel):
    build: BuildProfile = Field(
        description="class, stats, style; its armor, rings and spells are kept in the build "
        "(other_weapons is ignored here: use `weapons` to keep weapons in given hands)"
    )
    weapons: dict[Hand, str] = Field(
        default_factory=dict, description='weapons to keep, by hand: {"right1": "Claymore"}'
    )
    burden_limit: float = Field(
        default=0.70, gt=0, le=1, description="max share of the equip load (0.70 = 70%)"
    )
    boss: str | None = Field(
        default=None, description="prepare for this boss (names: GET /options); armor and "
        "rings lean toward what protects from its damage, the infusion toward its weaknesses",
    )  # fmt: skip
    boss_focus: float = Field(
        default=BOSS_FOCUS, ge=0, le=5, description="how much the boss matters (0: not at all)"
    )


class BuildItem(BaseModel):
    slot: str = Field(description="right1 (main weapon), right2, left1, left2, head, body, "
                      "arms, legs, ring or spell")  # fmt: skip
    name: str | None = Field(description="None: the model leaves this slot empty")
    item_type: str | None
    probability: float = Field(description="the model's probability for this choice")
    locked: bool = Field(description="kept from the request, not chosen by the model")
    alternatives: list[str] = Field(description="next best choices the rules allow")
    infusions: list[InfusionSuggestion] = Field(default_factory=list)
    image: str | None = Field(default=None, description=IMAGE_HELP)


class BossSummary(BaseModel):
    name: str
    page: str = Field(description="wiki page (Dark Souls Wiki on Fandom, CC BY-SA 3.0)")
    deals: list[str] = Field(description="damage types the boss deals")
    weak_to: list[str]
    resistant_to: list[str]
    immune_to: list[str]


class FullBuild(BaseModel):
    items: list[BuildItem]
    weight: float
    equip_load: float
    burden: float = Field(description="weight / equip load")
    attunement_slots: int
    attunement_used: int
    boss: BossSummary | None = None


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
        # Links to item pictures (data/images.py); the pictures stay on the wiki.
        self.image_links = load_links()
        self.neighbors = (
            json.loads(neighbors_path.read_text(encoding="utf-8"))
            if neighbors_path.exists()
            else {}
        )
        # The full-build model is optional: older artifact folders do not have it.
        self.generator = None
        if (self.dir / "build_model.npz").exists():
            self.build_metadata = json.loads(
                (self.dir / "build_metadata.json").read_text(encoding="utf-8")
            )
            with np.load(self.dir / "build_model.npz") as weights:
                build_weights = {name: weights[name] for name in weights.files}
            self.generator = BuildGenerator(build_weights, self.build_metadata, self.catalog)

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
        strength = effective_strength(frame["strength"], frame["two_hand"], weapons)[0]
        results = []
        for i, (index, weapon) in enumerate(zip(top, weapons.itertuples(), strict=True)):
            effective = {"strength": int(strength[i])} | {
                s: int(stats[s]) for s in ("dexterity", "intelligence", "faith")
            }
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
                    image=self.image("weapon", int(weapon.weapon_id)),
                )
            )
        return results

    # ------------------------------------------------------------ full build ---

    def complete_build(self, request: FullBuildRequest) -> FullBuild:
        """Fill every slot of the build under the game's rules (`generate.py`)."""
        if self.generator is None:
            raise ValidationError("the full-build model is not available")
        profile = request.build
        row = self.to_row(profile)  # validates the stats and the item names
        locked: dict[str, list[int]] = {"ring": self._ids("rings", profile.rings),
                                        "spell": self._ids("spells", profile.spells)}  # fmt: skip
        armor_slot = self.catalog["armor"].set_index("armor_id")["armor_type"].str.lower()
        for armor_id, name in zip(self._ids("armor", profile.armor), profile.armor, strict=True):
            slot = armor_slot[armor_id]
            if slot in locked:
                raise ValidationError(f"two {slot} pieces: {name} and another one")
            locked[slot] = [armor_id]
        for hand, name in request.weapons.items():
            (weapon_id,) = self._ids("weapons", [name])
            if weapon_id not in self.generator.local[hand]:
                raise ValidationError(f"{name} cannot be used as {hand}")
            locked[hand] = [weapon_id]
        boss = request.boss
        if boss is not None and boss not in self.generator.matchups.bosses:
            raise ValidationError(f"unknown boss: {boss}")
        focus = request.boss_focus if boss else 0.0

        frame = pd.DataFrame([row])
        tokens = [t for t in build_tokens(row) if is_profile_token(t)]
        result = self.generator.complete(
            tokens, numeric_features(frame)[0], profile.stats.model_dump(),
            two_hand=profile.two_hand, locked=locked, limit=request.burden_limit,
            boss=boss, boss_focus=focus,
        )  # fmt: skip

        items = []
        for choice in result.choices:
            name, item_type = self._describe(choice.family, choice.item_id)
            infusions = []
            if choice.family == "right1" and choice.item_id is not None:
                weapon = self.candidates.set_index("weapon_id").loc[choice.item_id]
                if weapon["infusable"]:
                    proba = self.suggest_infusions(frame, [choice.item_id])[0]
                    if boss:  # lean toward what the boss is weak to
                        scores = self.generator.matchups.infusion_scores(
                            boss, choice.item_id, list(INFUSIONS)
                        )
                        proba = tilt(proba, scores, focus)  # fmt: skip
                    infusions = [InfusionSuggestion(infusion=INFUSIONS[j],
                                                    probability=round(float(proba[j]), 4))
                                 for j in np.argsort(-proba)[:3]]  # fmt: skip
            items.append(BuildItem(
                slot=choice.family, name=name, item_type=item_type,
                probability=round(choice.probability, 4), locked=choice.locked,
                alternatives=[self._describe(choice.family, i)[0] for i, _ in choice.alternatives],
                infusions=infusions,
                image=self.image(next(f.kind for f in FAMILIES if f.name == choice.family),
                                 choice.item_id),  # fmt: skip
            ))  # fmt: skip
        return FullBuild(
            items=items, weight=round(result.weight, 2), equip_load=round(result.equip_load, 2),
            burden=round(result.burden, 4), attunement_slots=result.attunement_slots,
            attunement_used=result.attunement_used,
            boss=BossSummary(**self.generator.matchups.summary(boss)) if boss else None,
        )  # fmt: skip

    @cached_property
    def _item_tables(self) -> dict[str, pd.DataFrame]:
        c = self.catalog
        return {
            "weapon": c["weapons"].set_index("weapon_id")[["name", "weapon_type"]],
            "armor": c["armor"].set_index("armor_id")[["name", "armor_type"]],
            "ring": c["rings"].set_index("ring_id")[["display_name"]].assign(kind="ring"),
            "spell": c["spells"].set_index("spell_id")[["name", "spell_type"]],
        }

    def image(self, kind: str, item_id: int | None) -> str | None:
        """Link to the picture of an item (kind: weapon, armor, ring or spell)."""
        if item_id is None:
            return None
        table, key = {
            "weapon": ("weapons", "weapon_id"), "armor": ("armor", "armor_id"),
            "ring": ("rings", "ring_id"), "spell": ("spells", "spell_id"),
        }[kind]  # fmt: skip
        names = self.catalog[table].set_index(key)["name"]  # rings: the base name (no +1)
        name = names.get(item_id)
        return self.image_links.get(table, {}).get(name) if name is not None else None

    def _describe(self, family: str, item_id: int | None) -> tuple[str | None, str | None]:
        """(name, type) of an item for display; (None, None) for an empty slot."""
        if item_id is None:
            return None, None
        kind = next(f.kind for f in FAMILIES if f.name == family)
        name, item_type = self._item_tables[kind].loc[item_id].tolist()
        return str(name), str(item_type)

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
             "weapon_type": names.at[int(w), "weapon_type"], "similarity": round(float(s), 3),
             "image": self.image("weapon", int(w))}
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
            # In game order; empty without the full-build model.
            "bosses": list(self.generator.matchups.bosses) if self.generator else [],
        }
