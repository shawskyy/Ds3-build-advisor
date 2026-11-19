"""Co-occurrence recommender: "builds with these items / stats usually use this weapon".

We count, on the training builds, how often each token (an armor piece, a ring, a stat
range, a style tag...) appears together with each main weapon:

    counts[token, weapon] = number of training builds that have `token` and use `weapon`

Two ways to turn counts into a score are available (chosen on the validation set):

* ``mode="mean"``: average over the build's tokens of P(weapon | token).
  Each token "votes" for the weapons it is usually seen with.
* ``mode="bayes"``: multinomial naive Bayes,
  log P(weapon) + sum over tokens of log P(token | weapon).
  Evidence from several tokens multiplies, which makes rankings sharper.

``alpha`` is additive smoothing: it keeps rare token / weapon pairs from getting
probability 0 (or 1) just because they were seen only a few times.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from scipy import sparse

from ds3_build_advisor.features import Encoded, Encoder
from ds3_build_advisor.models.base import Recommender


def one_hot(y: np.ndarray, n_classes: int) -> sparse.csr_matrix:
    data = np.ones(len(y), dtype=np.float32)
    return sparse.csr_matrix((data, (np.arange(len(y)), y)), shape=(len(y), n_classes))


class Cooccurrence(Recommender):
    name = "Co-occurrence"

    def __init__(self, mode: str = "mean", alpha: float = 1.0) -> None:
        if mode not in ("mean", "bayes"):
            raise ValueError(f"unknown mode {mode!r}")
        super().__init__(mode=mode, alpha=alpha)
        self.mode, self.alpha = mode, alpha

    def fit(self, train: Encoded, encoder: Encoder) -> Self:
        n_weapons = encoder.n_candidates
        counts = (train.tokens.T @ one_hot(train.y, n_weapons)).toarray()  # (tokens, weapons)
        prior = (np.bincount(train.y, minlength=n_weapons) + self.alpha) / (
            len(train.y) + self.alpha * n_weapons
        )
        self.log_prior = np.log(prior)
        if self.mode == "mean":
            # P(weapon | token), smoothed towards the overall popularity of the weapon.
            token_totals = counts.sum(axis=1, keepdims=True)
            self.table = (counts + self.alpha * prior) / (token_totals + self.alpha)
        else:
            # log P(token | weapon), smoothed over the token vocabulary.
            weapon_totals = counts.sum(axis=0, keepdims=True)
            self.table = np.log((counts + self.alpha) / (weapon_totals + self.alpha * len(counts)))
        return self

    def score(self, data: Encoded) -> np.ndarray:
        summed = np.asarray(data.tokens @ self.table)
        if self.mode == "mean":
            n_tokens = np.maximum(np.asarray(data.tokens.sum(axis=1)), 1)
            return summed / n_tokens
        return summed + self.log_prior[None, :]
