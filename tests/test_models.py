"""Every model must learn the synthetic rule much better than chance."""

import numpy as np
import pytest

from ds3_build_advisor.evaluation import evaluate
from ds3_build_advisor.features import Encoder
from ds3_build_advisor.models.als import ALS, fold_in
from ds3_build_advisor.models.baselines import Popularity, RequirementPopularity
from ds3_build_advisor.models.cooccurrence import Cooccurrence
from ds3_build_advisor.models.infusion import InfusionModel, evaluate_infusion
from ds3_build_advisor.models.neural import NeuralRecommender, numpy_forward
from ds3_build_advisor.models.supervised import LightGBMModel, LogisticRegressionModel


@pytest.fixture(scope="module")
def data(builds, weapons):
    train, test = builds.iloc[:2500], builds.iloc[2500:]
    encoder = Encoder(weapons).fit(train)
    return encoder, encoder.transform(train), encoder.transform(test)


def recall_at_1(model, data):
    encoder, train, test = data
    model.fit(train, encoder)
    scores = model.score(test)
    assert scores.shape == (len(test), encoder.n_candidates)
    return evaluate(scores, test.y)["recall@1"]


def test_popularity_predicts_the_most_common_weapon(data):
    encoder, train, test = data
    scores = Popularity().fit(train, encoder).score(test)
    assert (scores.argmax(axis=1) == np.bincount(train.y).argmax()).all()


@pytest.mark.parametrize(
    "model",
    [
        RequirementPopularity(),
        Cooccurrence(mode="mean", alpha=1.0),
        Cooccurrence(mode="bayes", alpha=1.0),
        ALS(factors=8, iterations=10),
        LogisticRegressionModel(c=1.0),
        LightGBMModel(n_rounds=30),
        NeuralRecommender(dim=16, hidden=32, max_epochs=15, batch_size=256),
    ],
    ids=lambda m: type(m).__name__ + str(getattr(m, "mode", "")),
)
def test_models_learn_the_rule(model, data):
    # chance level is 1/4; the most common weapon alone is right ~45% of the time
    assert recall_at_1(model, data) > 0.6


def test_neural_numpy_forward_matches_pytorch(data):
    encoder, train, test = data
    model = NeuralRecommender(dim=8, hidden=16, max_epochs=2).fit(train, encoder)
    expected = model.torch_scores(test)
    actual = numpy_forward(model.weights, test.tokens, test.numeric)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_fold_in_solves_the_least_squares_problem():
    rng = np.random.default_rng(0)
    factors = rng.normal(size=(12, 3))
    from scipy import sparse

    rows = sparse.csr_matrix(np.array([[1, 0, 1] + [0] * 9, [0] * 12], dtype=np.float32))
    alpha, reg = 5.0, 0.3
    users = fold_in(factors, rows, alpha, reg)
    # direct solution of (Y^T C Y + reg I) x = Y^T C p, confidence alpha for observed items
    p = rows.toarray()[0]
    c = np.where(p > 0, alpha, 1.0)
    expected = np.linalg.solve(factors.T @ (c[:, None] * factors) + reg * np.eye(3),
                               factors.T @ (c * p))  # fmt: skip
    np.testing.assert_allclose(users[0], expected, rtol=1e-6)
    np.testing.assert_allclose(users[1], 0, atol=1e-12)  # no items -> zero vector


def test_fold_in_matches_the_implicit_library():
    """Our fold-in must use the same confidence convention as the trained ALS model."""
    from implicit.cpu.als import AlternatingLeastSquares
    from scipy import sparse

    rng = np.random.default_rng(0)
    matrix = sparse.csr_matrix((rng.random((300, 40)) < 0.15).astype(np.float32))
    model = AlternatingLeastSquares(factors=6, regularization=0.5, alpha=8.0, iterations=5,
                                    use_cg=False, random_state=0)  # fmt: skip
    model.fit(matrix, show_progress=False)
    new_user = sparse.csr_matrix((rng.random((1, 40)) < 0.2).astype(np.float32))
    expected = model.recalculate_user(0, new_user)
    actual = fold_in(np.asarray(model.item_factors), new_user, alpha=8.0, regularization=0.5)
    np.testing.assert_allclose(actual[0], np.ravel(expected), rtol=1e-3, atol=1e-4)


def test_keep_tokens_removes_entries_from_the_structure(data):
    encoder, _, test = data
    profile = test.keep_tokens(encoder.profile_mask())
    assert (profile.tokens.data == 1).all()  # no stored zeros left behind
    assert profile.tokens.nnz < test.tokens.nnz


def test_infusion_model_beats_its_baselines(builds, weapons):
    train, test = builds.iloc[:2500], builds.iloc[2500:]
    model = InfusionModel().fit(train, weapons)
    result = evaluate_infusion(model, train, test)
    assert result["model_top1"] > result["weapon_mode_top1"] + 0.05
    proba = model.predict_proba(test, test["target_weapon_id"].to_numpy())
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_infusion_weights_apply_to_raw_inputs(builds, weapons):
    """The model is fitted on standardized inputs; the exported weights must not need them."""
    from sklearn.linear_model import LogisticRegression

    from ds3_build_advisor.data.catalog import INFUSIONS

    train = builds[builds["target_infusion"].notna()]
    model = InfusionModel().fit(train, weapons)
    x = model._features(train, train["target_weapon_id"].to_numpy())
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    reference = LogisticRegression(max_iter=2000).fit((x - mean) / std, train["target_infusion"])
    expected = reference.predict_proba((x - mean) / std)
    columns = [INFUSIONS.index(name) for name in reference.classes_]
    proba = model.predict_proba(train, train["target_weapon_id"].to_numpy())
    np.testing.assert_allclose(proba[:, columns], expected, atol=1e-9)
