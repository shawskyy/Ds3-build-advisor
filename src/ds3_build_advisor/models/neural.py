"""Neural recommender (PyTorch) with a NumPy forward pass for serving.

Architecture
------------
    tokens  --EmbeddingBag(mean)-->  t (dim)            one learned vector per token
    stats   ------------------------> s (12)             already scaled to [0, 1]
    [t, s] --Linear--ReLU--Dropout--Linear--> z (dim)    "what this build is about"
    logits  = z . weapon_vector + bias                   one score per candidate weapon

The last layer holds one vector per weapon: these are the *usage-based* weapon
embeddings analysed in step 8 (weapons that fit the same builds get close vectors).

Training
--------
* cross-entropy over all candidate weapons, AdamW optimizer, mini-batches
* early stopping on validation NDCG@10 (the metric we report), best weights restored
* **equipment dropout**: each training build has a ``profile_dropout`` chance of
  losing every equipment token (armor, rings, spells, other weapons). The model
  then also learns to recommend from a profile alone (class, stats, style), which is
  what a visitor of the demo usually provides.

Serving
-------
`export()` returns plain NumPy arrays and `numpy_forward()` recomputes the scores
without PyTorch, so the API and the demo stay light. A test checks both forward
passes give the same result.
"""

from __future__ import annotations

import logging
from typing import Self

import numpy as np
from scipy import sparse

from ds3_build_advisor.evaluation import evaluate
from ds3_build_advisor.features import Encoded, Encoder
from ds3_build_advisor.models.base import Recommender

logger = logging.getLogger(__name__)


def numpy_forward(weights: dict[str, np.ndarray], tokens: sparse.csr_matrix,
                  numeric: np.ndarray, output: str = "weapon") -> np.ndarray:  # fmt: skip
    """Scores (n, n_outputs) from exported weights, identical to the PyTorch model.

    ``output`` names the last layer: "weapon" for this model, "item" for the full-build
    model of `models/completion.py`, which shares the architecture.
    """
    tokens = sparse.csr_matrix(tokens)
    tokens.eliminate_zeros()
    counts = np.diff(tokens.indptr)  # number of tokens of each build
    summed = tokens @ weights["token_embedding"]  # sum of the build's token vectors
    t = summed / np.maximum(counts, 1)[:, None]  # mean (zeros for an empty bag)
    hidden = np.maximum(np.hstack([t, numeric]) @ weights["w1"].T + weights["b1"], 0)
    z = hidden @ weights["w2"].T + weights["b2"]
    return z @ weights[f"{output}_embedding"].T + weights[f"{output}_bias"]


class NeuralRecommender(Recommender):
    name = "Neural network"

    def __init__(
        self,
        dim: int = 64,
        hidden: int = 256,
        dropout: float = 0.2,
        profile_dropout: float = 0.25,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        max_epochs: int = 300,  # an upper bound only: early stopping ends training
        patience: int = 10,  # validation NDCG is noisy from one epoch to the next
        epochs: int | None = None,
        valid: Encoded | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(dim=dim, hidden=hidden, dropout=dropout, profile_dropout=profile_dropout)
        self.dim, self.hidden, self.dropout = dim, hidden, dropout
        self.profile_dropout, self.lr, self.weight_decay = profile_dropout, lr, weight_decay
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.epochs, self.valid, self.seed = epochs, valid, seed
        self.best_epoch: int | None = None

    # ---------------------------------------------------------------- model ---

    def _build(self, n_tokens: int, n_numeric: int, n_candidates: int):
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(self, dim, hidden, dropout):
                super().__init__()
                self.token_embedding = nn.EmbeddingBag(n_tokens, dim, mode="mean")
                self.body = nn.Sequential(
                    nn.Linear(dim + n_numeric, hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, dim),
                )
                self.weapons = nn.Linear(dim, n_candidates)

            def forward(self, indices, offsets, numeric):
                t = self.token_embedding(indices, offsets)
                return self.weapons(self.body(torch.cat([t, numeric], dim=1)))

        return Net(self.dim, self.hidden, self.dropout)

    # ---------------------------------------------------------------- batches ---

    def _batch(self, data: Encoded, rows: np.ndarray, drop_equipment: np.ndarray | None):
        import torch

        block = data.tokens[rows].tocsr()
        block.eliminate_zeros()
        indices, counts = block.indices, np.diff(block.indptr)
        if drop_equipment is not None and drop_equipment.any():
            row_of_entry = np.repeat(np.arange(len(rows)), counts)
            keep = self._is_profile[indices] | ~drop_equipment[row_of_entry]
            indices = indices[keep]
            counts = np.bincount(row_of_entry[keep], minlength=len(rows))
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
        to = {"device": self._device}
        return (
            torch.as_tensor(indices, dtype=torch.long, **to),
            torch.as_tensor(offsets, dtype=torch.long, **to),
            torch.as_tensor(data.numeric[rows], dtype=torch.float32, **to),
        )

    # ---------------------------------------------------------------- training ---

    def fit(self, train: Encoded, encoder: Encoder) -> Self:
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._is_profile = encoder.profile_mask()
        self.net = self._build(train.tokens.shape[1], train.numeric.shape[1],
                               encoder.n_candidates).to(self._device)  # fmt: skip
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = torch.nn.CrossEntropyLoss()
        labels = torch.tensor(train.y, dtype=torch.long, device=self._device)  # a copy

        n_epochs = self.epochs or self.max_epochs
        best_score, best_state, waited = -np.inf, None, 0
        for epoch in range(1, n_epochs + 1):
            self.net.train()
            order = rng.permutation(len(train))
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                rows = order[start : start + self.batch_size]
                drop = rng.random(len(rows)) < self.profile_dropout
                logits = self.net(*self._batch(train, rows, drop))
                loss = loss_fn(logits, labels[rows])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(rows)

            message = f"epoch {epoch:2d} loss {total / len(train):.4f}"
            if self.valid is not None and self.epochs is None:  # early stopping mode
                score = evaluate(self.score(self.valid), self.valid.y)["ndcg@10"]
                message += f" val ndcg@10 {score:.4f}"
                if score > best_score:
                    best_score, waited, self.best_epoch = score, 0, epoch
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                else:
                    waited += 1
            logger.info(message)
            if self.valid is not None and self.epochs is None and waited >= self.patience:
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        else:
            self.best_epoch = n_epochs
        self.weights = self.export()
        return self

    # ---------------------------------------------------------------- inference ---

    def torch_scores(self, data: Encoded) -> np.ndarray:
        import torch

        self.net.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(data), 8192):
                rows = np.arange(start, min(start + 8192, len(data)))
                out.append(self.net(*self._batch(data, rows, None)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.net.weapons.out_features))

    def score(self, data: Encoded) -> np.ndarray:
        return self.torch_scores(data)

    def export(self) -> dict[str, np.ndarray]:
        state = {k: v.detach().cpu().numpy() for k, v in self.net.state_dict().items()}
        return {
            "token_embedding": state["token_embedding.weight"],
            "w1": state["body.0.weight"],
            "b1": state["body.0.bias"],
            "w2": state["body.3.weight"],
            "b2": state["body.3.bias"],
            "weapon_embedding": state["weapons.weight"],
            "weapon_bias": state["weapons.bias"],
        }
