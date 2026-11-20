import numpy as np
import pytest
from synthetic import FULL_CATALOG, make_full_builds

from ds3_build_advisor.models.completion import (
    IGNORE,
    BuildCompleter,
    SlotCooccurrence,
    SlotPopularity,
    entry_pointers,
    evaluate_tasks,
    make_tasks,
)
from ds3_build_advisor.slots import FAMILIES, FAMILY_INDEX, SlotEncoder


@pytest.fixture(scope="module")
def full():
    builds = make_full_builds(3000)
    train, test = builds.iloc[:2500], builds.iloc[2500:]
    encoder = SlotEncoder(FULL_CATALOG, min_count=1).fit(train)
    return encoder, encoder.transform(train), encoder.transform(test)


def test_profile_tasks_show_no_items_and_exclude_other_right_answers(full):
    encoder, _, test = full
    tasks = make_tasks(test, encoder, "profile", seed=0)
    for task in tasks.values():
        assert task.inputs[:, encoder.n_profile : encoder.unknown_offset].nnz == 0
        assert (task.inputs[:, encoder.unknown_offset :].sum(axis=1) == len(FAMILIES)).all()
    rings = tasks["ring"]
    two_rings = np.diff(rings.exclude.indptr) == 1
    assert two_rings.any()  # builds with two rings exclude the one that is not the target


def test_full_tasks_hide_only_the_target(full):
    encoder, _, test = full
    task = make_tasks(test, encoder, "full", seed=0)["head"]
    head_columns = encoder.n_profile + encoder.vocab.offset["head"] + np.arange(2)
    assert task.inputs[:, head_columns].nnz == 0  # the hidden helmet is not an input
    unknown = task.inputs[:, encoder.unknown_offset :].toarray()
    assert (unknown[:, FAMILY_INDEX["head"]] == 1).all() and unknown.sum() == len(task)
    assert task.inputs[:, encoder.n_profile :].nnz > 0  # the rest of the build is


def test_training_targets_follow_the_rules(full):
    encoder, train, _ = full
    model = BuildCompleter(profile_only_prob=1.0)  # hide everything
    model._setup(train, encoder)
    rows = np.arange(200)
    _, _, _, target, m_rows, m_cols, weight = model.training_batch(
        train, entry_pointers(train), rows, np.random.default_rng(0)
    )
    frame = train.frame.iloc[rows]
    left = target[:, FAMILY_INDEX["left1"]]
    empty_left = frame["lh1_id"].isna().to_numpy()
    assert (left[empty_left] == encoder.vocab.end("left1")).all()  # empty slot -> END
    assert (left[~empty_left] != encoder.vocab.end("left1")).all()
    assert (target != IGNORE).all()  # everything hidden: every family has a target
    two_rings = frame["ring2_id"].notna().to_numpy()
    assert set(m_rows) == set(np.flatnonzero(two_rings))  # the other ring is masked
    assert (weight == 1).all()  # profile only: nothing sampled, no weights

    model = BuildCompleter(hide_prob=0.0, profile_only_prob=0.0)  # nothing hidden
    model._setup(train, encoder)
    _, _, _, target, _, _, _ = model.training_batch(
        train, entry_pointers(train), rows, np.random.default_rng(0)
    )
    assert (target == IGNORE).all()  # every family decided: nothing to predict


def test_models_learn_the_slot_rules(full):
    encoder, train, test = full
    tasks = make_tasks(test, encoder, "full", seed=1)
    popularity = evaluate_tasks(SlotPopularity().fit(train, encoder), tasks)
    cooc = evaluate_tasks(SlotCooccurrence().fit(train, encoder), tasks)
    # 60 epochs: only a quarter of the training examples are profile-only.
    neural_model = BuildCompleter(dim=16, hidden=32, max_epochs=60, batch_size=256).fit(
        train, encoder
    )
    neural = evaluate_tasks(neural_model, tasks)
    # The helmet follows the main weapon (hammer -> heavy helm), the off-hand too.
    for family in ("head", "left1"):
        assert cooc[family]["recall@1"] > popularity[family]["recall@1"] + 0.1
        assert neural[family]["recall@1"] > popularity[family]["recall@1"] + 0.1
    profile = evaluate_tasks(neural_model, make_tasks(test, encoder, "profile", seed=1))
    assert profile["right1"]["recall@1"] > 0.8  # stats alone give the main weapon


def test_numpy_scores_match_pytorch(full):
    import torch

    encoder, train, test = full
    model = BuildCompleter(dim=8, hidden=16, max_epochs=2).fit(train, encoder)
    task = make_tasks(test, encoder, "full", seed=2)["ring"]
    inputs = task.inputs.tocsr()
    indices = torch.as_tensor(inputs.indices, dtype=torch.long, device=model._device)
    offsets = torch.as_tensor(inputs.indptr[:-1], dtype=torch.long, device=model._device)
    model.net.eval()
    with torch.no_grad():
        expected = model.net(indices, offsets, torch.as_tensor(task.numeric, device=model._device))
    np.testing.assert_allclose(model.logits(inputs, task.numeric), expected.cpu().numpy(),
                               rtol=1e-4, atol=1e-4)  # fmt: skip


def test_ring_sets_are_seen_at_every_stage_with_weights(full):
    encoder, train, _ = full
    model = BuildCompleter(hide_prob=1.0, profile_only_prob=0.0)  # every family undecided
    model._setup(train, encoder)
    rows = np.arange(train.profile.shape[0])
    two_rings = train.frame["ring2_id"].notna().to_numpy()
    seen = np.zeros(3)
    rng = np.random.default_rng(0)
    for _ in range(30):
        indices, offsets, _, target, _, _, weight = model.training_batch(
            train, entry_pointers(train), rows, rng
        )
        ring = FAMILY_INDEX["ring"]
        assert (weight[two_rings, ring] == 3).all() and (weight[~two_rings, ring] == 2).all()
        assert (weight[:, FAMILY_INDEX["head"]] == 1).all()  # single slots: no weight
        # How many rings are visible ("already chosen") for builds that have two.
        ring_tokens = encoder.n_profile + encoder.vocab.offset["ring"] + np.arange(4)
        counts = np.add.reduceat(np.isin(indices, ring_tokens), offsets)
        seen += np.bincount(counts[two_rings], minlength=3)
        complete = counts[two_rings] == 2
        assert (target[two_rings, ring][complete] == encoder.vocab.end("ring")).all()
    assert (seen / seen.sum() > 0.25).all()  # 0, 1 and 2 chosen: about a third each
