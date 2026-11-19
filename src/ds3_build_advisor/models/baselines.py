"""Simple baselines every other model must beat."""

from __future__ import annotations

from typing import Self

import numpy as np

from ds3_build_advisor.features import Encoded, Encoder, meets_requirements
from ds3_build_advisor.models.base import Recommender


class Popularity(Recommender):
    """Recommends the most used main weapons to everybody, ignoring the build."""

    name = "Popularity"

    def fit(self, train: Encoded, encoder: Encoder) -> Self:
        self.counts = np.bincount(train.y, minlength=encoder.n_candidates).astype(float)
        return self

    def score(self, data: Encoded) -> np.ndarray:
        return np.tile(self.counts, (len(data), 1))


class RequirementPopularity(Popularity):
    """Most used weapons, but weapons the build can wield properly come first.

    Uses game knowledge instead of learning: a weapon is "wieldable" when the build
    meets its strength / dexterity / intelligence / faith requirements (strength x1.5
    when two-handing). Wieldable weapons are ranked first, by popularity, then the rest.
    """

    name = "Popularity + requirements"

    def fit(self, train: Encoded, encoder: Encoder) -> Self:
        super().fit(train, encoder)
        self.candidates = encoder.candidates
        return self

    def score(self, data: Encoded) -> np.ndarray:
        ok = meets_requirements(data.frame, self.candidates)
        bonus = self.counts.max() + 1  # larger than any popularity difference
        return self.counts[None, :] + ok * bonus
