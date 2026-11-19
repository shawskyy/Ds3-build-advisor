import json

import pytest
from synthetic import CATALOG, WEAPONS, make_builds


@pytest.fixture(scope="session")
def weapons():
    return WEAPONS.copy()


@pytest.fixture(scope="session")
def builds():
    return make_builds(3000)


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory, builds):
    """Serving artifacts (model, infusion model, catalog) trained on synthetic builds."""
    from ds3_build_advisor.features import Encoder
    from ds3_build_advisor.models.infusion import InfusionModel
    from ds3_build_advisor.models.neural import NeuralRecommender
    from ds3_build_advisor.train import save_artifacts

    out = tmp_path_factory.mktemp("artifacts")
    encoder = Encoder(WEAPONS).fit(builds)
    model = NeuralRecommender(dim=16, hidden=32, max_epochs=10).fit(
        encoder.transform(builds), encoder
    )
    infusion = InfusionModel().fit(builds, WEAPONS)
    info = {
        "model": model.name,
        "params": {},
        "trained_at": "2026-01-01",
        "data": {"n_train": 2400, "n_val": 300, "n_test": 300},
        "test_metrics": {"full": {"recall@10": 0.9}, "profile": {"recall@10": 0.8}},
    }
    save_artifacts(out, model, encoder, infusion, CATALOG, info)
    neighbors = {"1": {"stats": [[2, 0.9], [3, 0.5]], "usage": [[3, 0.8]]}}
    (out / "weapon_neighbors.json").write_text(json.dumps(neighbors))
    return out
