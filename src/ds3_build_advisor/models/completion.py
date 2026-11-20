"""Full-build recommender: fill every slot of a build ("set completion").

**Task.** The main-weapon task hides one item; here any part of a build can be hidden.
Given the profile and the items already chosen, the model ranks the candidates of each
slot family (see `slots.py`): which off-hand, which helmet, which next ring...

**Training mimics the use case.** At every epoch each build gets a fresh random mask.
Every family is either *decided* (all its items visible: an empty slot is known to be
empty) or *undecided* (its "unknown" token is added; see `slots.py`), with probability
``hide_prob`` per family, or all families are undecided (only the profile is left) with
probability ``profile_only_prob``. In an undecided ring or spell set, some items may be
chosen already (visible): their number is uniform between 0 and all of them, as along a
generation that adds them one by one, and the example is weighted so that each of these
states counts once per build. For each undecided family the network predicts:

* single slot: the hidden item, or END if the slot is empty in the build;
* rings and spells: one of the hidden items, or END if none is hidden ("the set is
  complete"). The other hidden items are right answers too, so they are not penalised,
  and visible ones cannot be chosen twice: both are masked out.

Generation (`generate.py`) follows the same convention, so "the helmet is not chosen
yet" never looks like "this build has no helmet".

**Architecture** = the main-weapon network (`models/neural.py`): mean of the visible
tokens' embeddings + numeric stats -> MLP -> a "build vector" -> dot product with one
vector per (family, item) output. Exported as NumPy arrays for serving.

**Evaluation** (`make_tasks`): in each test build, hide one item of a family and rank that
family's candidates, either with everything else visible ("full") or with the profile
only ("profile"). Two baselines show what the network adds: per-family popularity and a
naive Bayes co-occurrence model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Self

import numpy as np
from scipy import sparse

from ds3_build_advisor.evaluation import evaluate
from ds3_build_advisor.models.neural import numpy_forward
from ds3_build_advisor.slots import FAMILIES, SlotData, SlotEncoder

logger = logging.getLogger(__name__)

MULTI = np.array([family.multi for family in FAMILIES])
IGNORE = -100  # "no target for this family in this build" (PyTorch's ignore_index)


# ------------------------------------------------------------------ tasks ---


@dataclass
class Task:
    """One hidden item per build, for one family."""

    family: str
    builds: np.ndarray  # row of each example in the SlotData
    inputs: sparse.csr_matrix  # (n, n_inputs) visible tokens
    numeric: np.ndarray  # (n, 12)
    y: np.ndarray  # local index of the hidden item
    exclude: sparse.csr_matrix  # (n, n_candidates) items that must not be ranked

    def __len__(self) -> int:
        return len(self.y)


def entry_pointers(data: SlotData) -> np.ndarray:
    """``entries[ptr[b]:ptr[b + 1]]`` are the items of build ``b`` (entries are sorted)."""
    return np.searchsorted(data.entry_build, np.arange(len(data) + 1))


def full_inputs(data: SlotData, encoder: SlotEncoder) -> sparse.csr_matrix:
    """Every build with all its items visible: (n_builds, n_inputs)."""
    profile = data.profile.tocoo()
    rows = np.concatenate([profile.row, data.entry_build])
    cols = np.concatenate([profile.col, encoder.n_profile + data.entry_output(encoder.vocab)])
    values = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(data), encoder.n_inputs))


def make_tasks(
    data: SlotData, encoder: SlotEncoder, scenario: str, seed: int = 0,
    max_builds: int | None = None,
) -> dict[str, Task]:  # fmt: skip
    """One task per family, over the builds that have at least one item of that family.

    ``scenario="full"``: the build's other items stay visible and only the target family
    is undecided; the other items of that family are excluded from the ranking (they are
    already in the build).
    ``scenario="profile"``: no item is visible and every family is undecided; the build's
    other items of that family are excluded too (they are right answers as well).
    """
    if scenario not in ("full", "profile"):
        raise ValueError(f"unknown scenario {scenario!r}")
    rng = np.random.default_rng(seed)
    n = len(data)
    builds = np.arange(n)
    if max_builds is not None and max_builds < n:
        builds = np.sort(rng.choice(n, max_builds, replace=False))
    ptr = entry_pointers(data)
    item_column = encoder.n_profile + data.entry_output(encoder.vocab)
    profile = data.profile.tocsr()
    tasks = {}
    for f_index, family in enumerate(FAMILIES):
        n_candidates = encoder.vocab.size[family.name] - 1
        kept, y = [], []
        in_rows, in_cols, ex_rows, ex_cols = [], [], [], []
        for b in builds:
            entries = np.arange(ptr[b], ptr[b + 1])
            own = entries[data.entry_family[entries] == f_index]
            if len(own) == 0:
                continue
            hidden = rng.choice(own)
            r = len(kept)
            kept.append(b)
            y.append(data.entry_local[hidden])
            visible = profile.indices[profile.indptr[b] : profile.indptr[b + 1]].tolist()
            if scenario == "full":
                visible += item_column[entries[entries != hidden]].tolist()
                visible.append(encoder.unknown_token(family.name))
            else:
                visible += [encoder.unknown_token(f.name) for f in FAMILIES]
            in_rows += [r] * len(visible)
            in_cols += visible
            others = data.entry_local[own[own != hidden]].tolist()
            ex_rows += [r] * len(others)
            ex_cols += others
        m = len(kept)
        kept_a = np.asarray(kept, dtype=np.int64)
        tasks[family.name] = Task(
            family=family.name,
            builds=kept_a,
            inputs=sparse.csr_matrix(
                (np.ones(len(in_rows), np.float32), (in_rows, in_cols)),
                shape=(m, encoder.n_inputs),
            ),
            numeric=data.numeric[kept_a],
            y=np.asarray(y, dtype=np.int64),
            exclude=sparse.csr_matrix(
                (np.ones(len(ex_rows), bool), (ex_rows, ex_cols)), shape=(m, n_candidates)
            ),
        )
    return tasks


def evaluate_tasks(model, tasks: dict[str, Task], with_ci: bool = False) -> dict[str, dict]:
    """Metrics per family (`evaluation.evaluate`), plus their unweighted mean."""
    results = {}
    for name, task in tasks.items():
        if len(task) == 0:
            continue
        scores = np.asarray(model.family_scores(task), dtype=np.float64)
        excluded = task.exclude.tocoo()
        scores[excluded.row, excluded.col] = -np.inf
        results[name] = evaluate(scores, task.y, with_ci=with_ci) | {"n": len(task)}
    keys = ("recall@1", "recall@10", "ndcg@10", "mrr")
    results["mean"] = {k: float(np.mean([r[k] for r in results.values()])) for k in keys}
    return results


# ------------------------------------------------------------------ baselines ---


class SlotPopularity:
    """Each family's most used items first, the same for every build."""

    name = "Popularity"

    def fit(self, data: SlotData, encoder: SlotEncoder) -> Self:
        self.counts = {}
        for f_index, family in enumerate(FAMILIES):
            local = data.entry_local[data.entry_family == f_index]
            n = encoder.vocab.size[family.name] - 1
            self.counts[family.name] = np.bincount(local, minlength=n)[:n].astype(float)
        return self

    def family_scores(self, task: Task) -> np.ndarray:
        return np.tile(self.counts[task.family], (len(task), 1))


class SlotCooccurrence:
    """Naive Bayes per family: log P(item) + sum over visible tokens of log P(token | item).

    The same idea as `models/cooccurrence.py` (its best variant on the main-weapon task),
    with every other item of the build as evidence.
    """

    name = "Co-occurrence"

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, data: SlotData, encoder: SlotEncoder) -> Self:
        inputs = full_inputs(data, encoder)
        n_known = encoder.unknown_offset  # profile and item tokens
        self.table, self.log_prior = {}, {}
        for f_index, family in enumerate(FAMILIES):
            mask = data.entry_family == f_index
            n_items = encoder.vocab.size[family.name] - 1
            target = sparse.csr_matrix(
                (np.ones(mask.sum(), np.float32), (data.entry_build[mask], data.entry_local[mask])),
                shape=(len(data), n_items),
            )
            counts = (inputs.T @ target).toarray()  # (n_inputs, n_items)
            item_counts = np.asarray(target.sum(axis=0)).ravel()
            # An item's own token always appears with it: remove that self-count.
            own = encoder.n_profile + encoder.vocab.offset[family.name] + np.arange(n_items)
            counts[own, np.arange(n_items)] -= item_counts
            totals = counts.sum(axis=0, keepdims=True)
            table = np.log((counts + self.alpha) / (totals + self.alpha * n_known))
            table[encoder.unknown_offset :] = 0.0  # "not decided yet" tokens carry no evidence
            self.table[family.name] = table
            self.log_prior[family.name] = np.log(
                (item_counts + self.alpha) / (len(data) + self.alpha * n_items)
            )
        return self

    def family_scores(self, task: Task) -> np.ndarray:
        return np.asarray(task.inputs @ self.table[task.family]) + self.log_prior[task.family]


# ------------------------------------------------------------------ network ---


class BuildCompleter:
    name = "Neural network"

    def __init__(
        self,
        dim: int = 64,
        hidden: int = 256,
        dropout: float = 0.2,
        hide_prob: float | None = 0.5,
        profile_only_prob: float = 0.25,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        max_epochs: int = 300,  # an upper bound only: early stopping ends training
        patience: int = 10,
        epochs: int | None = None,
        valid: list[dict[str, Task]] | None = None,  # task sets scored for early stopping
        seed: int = 0,
    ) -> None:
        self.dim, self.hidden, self.dropout = dim, hidden, dropout
        self.hide_prob, self.profile_only_prob = hide_prob, profile_only_prob
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.max_epochs, self.patience, self.epochs = max_epochs, patience, epochs
        self.valid, self.seed = valid, seed
        self.best_epoch: int | None = None
        self.params = {"dim": dim, "hidden": hidden, "dropout": dropout,
                       "hide_prob": hide_prob, "profile_only_prob": profile_only_prob}  # fmt: skip

    # ---------------------------------------------------------------- batches ---

    def _setup(self, data: SlotData, encoder: SlotEncoder) -> None:
        self.encoder = encoder
        self.n_profile = encoder.n_profile
        vocab = encoder.vocab
        self.offsets = np.array([vocab.offset[f.name] for f in FAMILIES])
        self.ends = np.array([vocab.end(f.name) for f in FAMILIES])
        self.ranges = [(vocab.offset[f.name], vocab.offset[f.name] + vocab.size[f.name])
                       for f in FAMILIES]  # fmt: skip
        self.unknown_offset = encoder.unknown_offset

    def training_batch(self, data: SlotData, ptr: np.ndarray, rows: np.ndarray, rng):
        """Hide a random part of each build; return inputs, targets and masks."""
        n_rows, n_families = len(rows), len(FAMILIES)
        starts, ends = ptr[rows], ptr[rows + 1]
        counts = ends - starts
        row_of = np.repeat(np.arange(n_rows), counts)
        entry = np.repeat(starts, counts) + (np.arange(counts.sum()) - np.repeat(
            np.cumsum(counts) - counts, counts))  # fmt: skip
        family, local = data.entry_family[entry], data.entry_local[entry]
        output = self.offsets[family] + local

        # Which families are undecided. hide_prob=None: a new rate per build, uniform in
        # [0, 1], so training sees every stage from "one slot left" to "nothing chosen".
        profile_only = rng.random(n_rows) < self.profile_only_prob
        rate = rng.random(n_rows) if self.hide_prob is None else np.full(n_rows, self.hide_prob)
        undecided = profile_only[:, None] | (rng.random((n_rows, n_families)) < rate[:, None])

        # In an undecided ring or spell set of k items, m items are already chosen, m
        # uniform in 0..k: one of the states a generation that adds the items one by one
        # goes through. Its target is weighted by k + 1, so that each state counts once
        # per build. (With every item visible at 50%, "nothing chosen yet" would be rare
        # for a build with 4 spells (1/16) but certain for a build with none, and the
        # model would learn that a caster with no spell chosen yet probably casts nothing.)
        key = row_of * n_families + family
        k = np.bincount(key, minlength=n_rows * n_families).reshape(n_rows, n_families)
        sampled = MULTI[None, :] & undecided & ~profile_only[:, None]
        m = np.where(sampled, np.floor(rng.random((n_rows, n_families)) * (k + 1)), 0)
        by_group = np.lexsort((rng.random(len(entry)), key))  # random order within groups
        sorted_key = key[by_group]
        first = np.concatenate([[True], sorted_key[1:] != sorted_key[:-1]]) if len(key) else []
        group_start = np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
        position = np.empty(len(entry), dtype=np.int64)
        position[by_group] = np.arange(len(entry)) - group_start
        already = position < m[row_of, family]
        hidden = undecided[row_of, family] & ~already
        weight = np.where(sampled, k + 1, 1).astype(np.float32)

        # Inputs: profile tokens, visible items and one "unknown" token per undecided
        # family, grouped by build for EmbeddingBag.
        block = data.profile[rows].tocsr()
        unknown_rows, unknown_families = np.nonzero(undecided)
        tok_rows = np.concatenate([np.repeat(np.arange(n_rows), np.diff(block.indptr)),
                                   row_of[~hidden], unknown_rows])  # fmt: skip
        tok_cols = np.concatenate([block.indices, self.n_profile + output[~hidden],
                                   self.unknown_offset + unknown_families])  # fmt: skip
        order = np.argsort(tok_rows, kind="stable")
        indices = tok_cols[order]
        offsets = np.concatenate([[0], np.cumsum(np.bincount(tok_rows, minlength=n_rows))[:-1]])

        # Targets, for undecided families only: one random hidden item, or END (an empty
        # slot, or a ring/spell set whose items are all chosen already).
        target = np.where(undecided, self.ends[None, :], IGNORE).astype(np.int64)
        h = np.flatnonzero(hidden)
        h = h[np.lexsort((rng.random(len(h)), family[h], row_of[h]))]
        hidden_key = row_of[h] * n_families + family[h]
        new_group = np.concatenate([[True], hidden_key[1:] != hidden_key[:-1]])
        chosen = h[new_group] if len(h) else h
        target[row_of[chosen], family[chosen]] = local[chosen]
        # Masks: in undecided ring/spell sets, the items other than the target (already
        # chosen, or right answers as well).
        is_chosen = np.zeros(len(entry), bool)
        is_chosen[chosen] = True
        masked = MULTI[family] & undecided[row_of, family] & ~is_chosen
        return (indices, offsets, data.numeric[rows], target, row_of[masked], output[masked],
                weight)  # fmt: skip

    # ---------------------------------------------------------------- model ---

    def _build(self, n_inputs: int, n_numeric: int, n_outputs: int):
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(self, dim, hidden, dropout):
                super().__init__()
                self.token_embedding = nn.EmbeddingBag(n_inputs, dim, mode="mean")
                self.body = nn.Sequential(
                    nn.Linear(dim + n_numeric, hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, dim),
                )
                self.items = nn.Linear(dim, n_outputs)

            def forward(self, indices, offsets, numeric):
                t = self.token_embedding(indices, offsets)
                return self.items(self.body(torch.cat([t, numeric], dim=1)))

        return Net(self.dim, self.hidden, self.dropout)

    def fit(self, data: SlotData, encoder: SlotEncoder) -> Self:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self._setup(data, encoder)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = self._build(encoder.n_inputs, data.numeric.shape[1],
                               encoder.vocab.n_outputs).to(self._device)  # fmt: skip
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr,
                                      weight_decay=self.weight_decay)  # fmt: skip
        ptr = entry_pointers(data)
        to = {"device": self._device}

        n_epochs = self.epochs or self.max_epochs
        early_stopping = self.valid is not None and self.epochs is None
        best_score, best_state, waited = -np.inf, None, 0
        for epoch in range(1, n_epochs + 1):
            self.net.train()
            order = rng.permutation(len(data))
            total, n_targets = 0.0, 0
            for start in range(0, len(order), self.batch_size):
                rows = order[start : start + self.batch_size]
                indices, offsets, numeric, target, m_rows, m_cols, weight = self.training_batch(
                    data, ptr, rows, rng
                )
                logits = self.net(
                    torch.as_tensor(indices, dtype=torch.long, **to),
                    torch.as_tensor(offsets, dtype=torch.long, **to),
                    torch.as_tensor(numeric, dtype=torch.float32, **to),
                )
                if len(m_rows):
                    penalty = torch.zeros_like(logits)
                    penalty[torch.as_tensor(m_rows, **to), torch.as_tensor(m_cols, **to)] = -1e9
                    logits = logits + penalty
                target_t = torch.as_tensor(target, **to)
                weight_t = torch.as_tensor(np.where(target != IGNORE, weight, 0.0), **to)
                loss = torch.zeros((), **to)
                for f_index, (lo, hi) in enumerate(self.ranges):
                    per_build = F.cross_entropy(logits[:, lo:hi], target_t[:, f_index],
                                                ignore_index=IGNORE, reduction="none")  # fmt: skip
                    loss = loss + (per_build * weight_t[:, f_index]).sum()
                count = float(weight_t.sum())
                optimizer.zero_grad()
                (loss / max(count, 1.0)).backward()
                optimizer.step()
                total += loss.item()
                n_targets += count

            message = f"epoch {epoch:3d} loss {total / max(n_targets, 1):.4f}"
            if early_stopping:
                self.weights = self.export()
                score = float(np.mean([evaluate_tasks(self, tasks)["mean"]["ndcg@10"]
                                       for tasks in self.valid]))  # fmt: skip
                message += f" val mean ndcg@10 {score:.4f}"
                if score > best_score:
                    best_score, waited, self.best_epoch = score, 0, epoch
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                else:
                    waited += 1
            logger.info(message)
            if early_stopping and waited >= self.patience:
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        else:
            self.best_epoch = n_epochs
        self.weights = self.export()
        return self

    # ---------------------------------------------------------------- inference ---

    def export(self) -> dict[str, np.ndarray]:
        state = {k: v.detach().cpu().numpy() for k, v in self.net.state_dict().items()}
        return {
            "token_embedding": state["token_embedding.weight"],
            "w1": state["body.0.weight"],
            "b1": state["body.0.bias"],
            "w2": state["body.3.weight"],
            "b2": state["body.3.bias"],
            "item_embedding": state["items.weight"],
            "item_bias": state["items.bias"],
        }

    def logits(self, inputs: sparse.csr_matrix, numeric: np.ndarray, chunk: int = 4096):
        """All output scores (n, n_outputs) from the exported NumPy weights."""
        parts = [
            numpy_forward(self.weights, inputs[i : i + chunk], numeric[i : i + chunk], "item")
            for i in range(0, inputs.shape[0], chunk)
        ]
        return np.concatenate(parts) if parts else np.zeros((0, len(self.weights["item_bias"])))

    def family_scores(self, task: Task) -> np.ndarray:
        lo = self.encoder.vocab.offset[task.family]
        n_candidates = self.encoder.vocab.size[task.family] - 1  # END is not ranked
        return self.logits(task.inputs, task.numeric)[:, lo : lo + n_candidates]
