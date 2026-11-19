"""Supervised classifiers: predict the main weapon as a class among all candidates.

Inputs are the token matrix plus the scaled numeric stats. Unlike the co-occurrence
and ALS models, these see exact stat values, so they can learn thresholds such as
"strength >= 40 -> great hammers".
"""

from __future__ import annotations

from typing import Self

import numpy as np
from scipy import sparse

from ds3_build_advisor.features import Encoded, Encoder
from ds3_build_advisor.models.base import Recommender


def design_matrix(data: Encoded) -> sparse.csr_matrix:
    return sparse.hstack([data.tokens, sparse.csr_matrix(data.numeric)]).tocsr()


def expand_to_candidates(proba: np.ndarray, classes: np.ndarray, n_candidates: int) -> np.ndarray:
    """Classifier probabilities -> scores for every candidate (unseen classes get -inf)."""
    scores = np.full((proba.shape[0], n_candidates), -np.inf)
    scores[:, classes] = np.log(np.clip(proba, 1e-12, None))
    return scores


class LogisticRegressionModel(Recommender):
    """Multinomial logistic regression: one linear score per weapon."""

    name = "Logistic regression"

    def __init__(self, c: float = 1.0, max_iter: int = 300) -> None:
        super().__init__(c=c)
        self.c, self.max_iter = c, max_iter

    def fit(self, train: Encoded, encoder: Encoder) -> Self:
        from sklearn.linear_model import LogisticRegression

        self.n_candidates = encoder.n_candidates
        self.model = LogisticRegression(C=self.c, max_iter=self.max_iter)
        self.model.fit(design_matrix(train), train.y)
        return self

    def score(self, data: Encoded) -> np.ndarray:
        proba = self.model.predict_proba(design_matrix(data))
        return expand_to_candidates(proba, self.model.classes_, self.n_candidates)


class LightGBMModel(Recommender):
    """Gradient-boosted decision trees (LightGBM), multiclass.

    The number of boosting rounds is chosen by early stopping on the validation set,
    then reused as is when the final model is trained on train + validation.
    """

    name = "Gradient boosting (LightGBM)"

    def __init__(
        self,
        learning_rate: float = 0.1,
        num_leaves: int = 31,
        n_rounds: int = 400,
        early_stopping: int = 20,
        valid: Encoded | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(learning_rate=learning_rate, num_leaves=num_leaves, n_rounds=n_rounds)
        self.learning_rate, self.num_leaves, self.n_rounds = learning_rate, num_leaves, n_rounds
        self.early_stopping, self.valid, self.seed = early_stopping, valid, seed
        self.best_rounds: int | None = None

    def fit(self, train: Encoded, encoder: Encoder) -> Self:
        import lightgbm as lgb

        # LightGBM needs every class id to be < num_class; candidates indices are.
        self.n_candidates = encoder.n_candidates
        params = {
            "objective": "multiclass",
            "num_class": self.n_candidates,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "max_bin": 63,
            "seed": self.seed,
            "verbosity": -1,
        }
        dtrain = lgb.Dataset(design_matrix(train).astype(np.float32), label=train.y)
        callbacks = []
        valid_sets = []
        if self.valid is not None:
            dvalid = lgb.Dataset(design_matrix(self.valid).astype(np.float32),
                                 label=self.valid.y, reference=dtrain)  # fmt: skip
            valid_sets = [dvalid]
            callbacks.append(lgb.early_stopping(self.early_stopping, verbose=False))
        self.booster = lgb.train(params, dtrain, num_boost_round=self.n_rounds,
                                 valid_sets=valid_sets, callbacks=callbacks)  # fmt: skip
        self.best_rounds = self.booster.best_iteration or self.n_rounds
        return self

    def score(self, data: Encoded) -> np.ndarray:
        proba = self.booster.predict(
            design_matrix(data).astype(np.float32), num_iteration=self.best_rounds
        )
        return np.log(np.clip(proba, 1e-12, None))
