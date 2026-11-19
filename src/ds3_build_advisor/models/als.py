"""Matrix factorization with Alternating Least Squares (implicit feedback).

The build x item matrix has one row per training build and one column per token
(armor, rings, stat ranges...) plus one column per main weapon. ALS learns a small
vector for every row and every column so that their dot product is high where the
matrix has a 1 (Hu, Koren & Volinsky, 2008). Items used in similar builds end up
with similar vectors.

Recommending for a *new* build (not seen during training) needs its vector first.
We compute it exactly, with the same least-squares step ALS uses ("fold-in").
With the `implicit` library's convention, an item the build has gets confidence
``alpha`` and target 1, every other item confidence 1 and target 0, so:

    x = (Y^T Y + (alpha - 1) * Y_S^T Y_S + lambda * I)^-1  alpha * sum of Y_S rows

where Y holds the item vectors and Y_S the vectors of the items this build has.
Its scores for the weapons are then x . y_weapon.

Training uses the `implicit` library (fast C++); fold-in is ours, so its maths is
explicit and tested.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from scipy import sparse

from ds3_build_advisor.features import Encoded, Encoder
from ds3_build_advisor.models.base import Recommender
from ds3_build_advisor.models.cooccurrence import one_hot


def fold_in(
    item_factors: np.ndarray,
    rows: sparse.csr_matrix,
    alpha: float,
    regularization: float,
    chunk: int = 2048,
) -> np.ndarray:
    """Least-squares user vectors for unseen rows of a binary implicit-feedback matrix.

    Observed items have confidence ``alpha`` (the `implicit` library multiplies the
    matrix by alpha), unobserved ones confidence 1 and target 0.
    """
    factors = item_factors.astype(np.float64)
    d = factors.shape[1]
    gram = factors.T @ factors + regularization * np.eye(d)
    rows = sparse.csr_matrix(rows)
    rows.eliminate_zeros()
    users = np.zeros((rows.shape[0], d))
    for start in range(0, rows.shape[0], chunk):
        block = rows[start : start + chunk]
        a = np.repeat(gram[None, :, :], block.shape[0], axis=0)
        b = np.zeros((block.shape[0], d))
        for i in range(block.shape[0]):
            items = block.indices[block.indptr[i] : block.indptr[i + 1]]
            if len(items):
                y_s = factors[items]
                a[i] += (alpha - 1) * (y_s.T @ y_s)
                b[i] = alpha * y_s.sum(axis=0)
        users[start : start + chunk] = np.linalg.solve(a, b[:, :, None])[:, :, 0]
    return users


class ALS(Recommender):
    name = "Matrix factorization (ALS)"

    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.1,
        alpha: float = 10.0,
        iterations: int = 15,
        seed: int = 0,
    ) -> None:
        super().__init__(factors=factors, regularization=regularization, alpha=alpha)
        self.factors, self.regularization, self.alpha = factors, regularization, alpha
        self.iterations, self.seed = iterations, seed

    def fit(self, train: Encoded, encoder: Encoder) -> Self:
        from implicit.cpu.als import AlternatingLeastSquares  # training-only dependencies
        from threadpoolctl import threadpool_limits

        n_tokens = train.tokens.shape[1]
        matrix = sparse.hstack([train.tokens, one_hot(train.y, encoder.n_candidates)]).tocsr()
        # implicit parallelizes over users itself; BLAS threads inside each small solve
        # would compete with it (the library checks this when the model is created and
        # warns), so limit BLAS to 1 thread for both creation and training.
        with threadpool_limits(1, "blas"):
            model = AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.regularization,
                alpha=self.alpha,
                iterations=self.iterations,
                random_state=self.seed,
            )
            model.fit(matrix.astype(np.float32), show_progress=False)
        item_factors = np.asarray(model.item_factors)
        self.token_factors = item_factors[:n_tokens]
        self.weapon_factors = item_factors[n_tokens:]
        return self

    def score(self, data: Encoded) -> np.ndarray:
        # New builds only have tokens (their weapon is what we predict).
        users = fold_in(self.token_factors, data.tokens.tocsr(), self.alpha, self.regularization)
        return users @ self.weapon_factors.T
