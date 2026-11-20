"""Second task: which infusion should a build use on a given weapon?

Only weapons that can be infused are concerned. The model is a multinomial logistic
regression whose inputs are:

* the build's scaled stats (high faith -> blessed or lightning, high strength -> heavy...)
* the weapon type (one-hot)
* how often each infusion was chosen for *this* weapon in the training builds
  (log frequencies, smoothed towards the global frequencies). This lets the model
  know, for instance, that a weapon with poor base scaling is rarely refined.

Two baselines show what the model adds: always "normal" (never infuse the weapon),
and the most common infusion for the weapon in the training builds.

The fitted model is a few NumPy arrays (`export`), so serving needs no scikit-learn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ds3_build_advisor.data.catalog import INFUSIONS
from ds3_build_advisor.features import numeric_features


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def infusion_prior(train: pd.DataFrame, smoothing: float = 5.0) -> tuple[pd.DataFrame, pd.Series]:
    """Log P(infusion | weapon) smoothed towards the global frequencies, and the global ones.

    The global log frequencies are used for weapons never seen in training.
    """
    counts = pd.crosstab(train["target_weapon_id"], train["target_infusion"])
    counts = counts.reindex(columns=list(INFUSIONS), fill_value=0)
    global_freq = (counts.sum() + 1) / (counts.to_numpy().sum() + len(INFUSIONS))
    smoothed = (counts + smoothing * global_freq) / (
        counts.sum(axis=1).to_numpy()[:, None] + smoothing
    )
    return np.log(smoothed), np.log(global_freq)


class InfusionModel:
    def __init__(self, c: float = 1.0) -> None:
        self.c = c

    def _features(self, frame: pd.DataFrame, weapon_ids: np.ndarray) -> np.ndarray:
        types = pd.Series(weapon_ids).map(self.weapon_types)
        one_hot = (types.to_numpy()[:, None] == np.array(self.type_list)[None, :]).astype(float)
        prior = self.prior.reindex(weapon_ids).fillna(self.default_prior).to_numpy()
        return np.hstack([numeric_features(frame), one_hot, prior])

    def fit(self, train: pd.DataFrame, weapons: pd.DataFrame) -> InfusionModel:
        from sklearn.linear_model import LogisticRegression

        train = train[train["target_infusion"].notna()]
        self.weapon_types = weapons.set_index("weapon_id")["weapon_type"]
        self.type_list = sorted(weapons.loc[weapons["infusable"], "weapon_type"].unique())
        self.prior, self.default_prior = infusion_prior(train)
        x = self._features(train, train["target_weapon_id"].to_numpy())
        # The inputs have very different scales (stats in [0, 1], log frequencies down to
        # about -9), which makes the solver crawl. Fit on standardized inputs...
        mean, std = x.mean(axis=0), x.std(axis=0)
        std[std == 0] = 1.0
        model = LogisticRegression(C=self.c, max_iter=2000)
        model.fit((x - mean) / std, train["target_infusion"])
        # ...then fold the scaling into the weights, so they apply to raw inputs:
        # w . (x - mean) / std + b  ==  (w / std) . x + (b - (w / std) . mean)
        raw_coef = model.coef_ / std
        raw_intercept = model.intercept_ - raw_coef @ mean
        # Re-order the coefficients to the fixed INFUSIONS order (absent classes: -inf).
        coef = np.zeros((len(INFUSIONS), x.shape[1]))
        intercept = np.full(len(INFUSIONS), -1e9)
        for row, name in enumerate(model.classes_):
            coef[INFUSIONS.index(name)] = raw_coef[row]
            intercept[INFUSIONS.index(name)] = raw_intercept[row]
        self.n_iter = int(model.n_iter_.max())
        self.coef, self.intercept = coef, intercept
        return self

    def predict_proba(self, frame: pd.DataFrame, weapon_ids: np.ndarray) -> np.ndarray:
        """(n, 16) probabilities over INFUSIONS."""
        return softmax(self._features(frame, weapon_ids) @ self.coef.T + self.intercept)

    def export(self) -> dict:
        return {
            "coef": self.coef,
            "intercept": self.intercept,
            "type_list": self.type_list,
            "prior_weapon_ids": self.prior.index.to_numpy(),
            "prior": self.prior.to_numpy(),
            "default_prior": self.default_prior.to_numpy(),
        }


def evaluate_infusion(model: InfusionModel, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Top-1 / top-3 accuracy of the model and of the two baselines on infusable builds."""
    test = test[test["target_infusion"].notna()]
    truth = test["target_infusion"].map(INFUSIONS.index).to_numpy()
    proba = model.predict_proba(test, test["target_weapon_id"].to_numpy())
    ranking = np.argsort(-proba, axis=1)

    per_weapon_mode = (
        train[train["target_infusion"].notna()]
        .groupby("target_weapon_id")["target_infusion"]
        .agg(lambda s: s.value_counts().index[0])
    )
    weapon_mode = test["target_weapon_id"].map(per_weapon_mode).fillna("normal")
    return {
        "n_test": int(len(test)),
        "always_normal_top1": float((test["target_infusion"] == "normal").mean()),
        "weapon_mode_top1": float((weapon_mode == test["target_infusion"]).mean()),
        "model_top1": float((ranking[:, 0] == truth).mean()),
        "model_top3": float((ranking[:, :3] == truth[:, None]).any(axis=1).mean()),
    }
