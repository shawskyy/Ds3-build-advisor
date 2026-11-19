"""Common interface for all recommenders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Self

import numpy as np

from ds3_build_advisor.features import Encoded, Encoder


class Recommender(ABC):
    """Learns from training builds, then scores every candidate weapon for new builds."""

    name: str = "recommender"

    def __init__(self, **params: Any) -> None:
        self.params = params

    @abstractmethod
    def fit(self, train: Encoded, encoder: Encoder) -> Self: ...

    @abstractmethod
    def score(self, data: Encoded) -> np.ndarray:
        """Array (n_builds, n_candidates); higher means more recommended."""

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{type(self).__name__}({args})"
