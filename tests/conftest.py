import json

import pytest
from synthetic import FULL_CATALOG, WEAPONS, make_builds, make_full_builds


@pytest.fixture(scope="session")
def weapons():
    return WEAPONS.copy()


@pytest.fixture(scope="session")
def builds():
    return make_builds(3000)


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory, builds):
    """Serving artifacts (both models, infusion model, catalog) trained on synthetic builds."""
    from ds3_build_advisor.features import Encoder
    from ds3_build_advisor.models.completion import BuildCompleter
    from ds3_build_advisor.models.infusion import InfusionModel
    from ds3_build_advisor.models.neural import NeuralRecommender
    from ds3_build_advisor.slots import SlotEncoder
    from ds3_build_advisor.train import save_artifacts
    from ds3_build_advisor.train_builds import save_build_artifacts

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
    save_artifacts(out, model, encoder, infusion, FULL_CATALOG, info)

    full = make_full_builds(3000)
    slot_encoder = SlotEncoder(FULL_CATALOG, min_count=1).fit(full)
    completer = BuildCompleter(dim=16, hidden=32, max_epochs=40, batch_size=256).fit(
        slot_encoder.transform(full), slot_encoder
    )
    build_info = {"model": completer.name, "params": {}, "epochs": 40,
                  "trained_at": "2026-01-01", "test_metrics": {}}  # fmt: skip
    save_build_artifacts(out, completer, slot_encoder, FULL_CATALOG, build_info)

    neighbors = {"1": {"stats": [[2, 0.9], [3, 0.5]], "usage": [[3, 0.8]]}}
    (out / "weapon_neighbors.json").write_text(json.dumps(neighbors))
    return out
