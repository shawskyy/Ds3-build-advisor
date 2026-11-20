"""Tune, train and evaluate every recommender; write reports and serving artifacts.

    uv run python -m ds3_build_advisor.train            # full run
    uv run python -m ds3_build_advisor.train --quick    # tiny grids: pipeline smoke test

Protocol (the test set is used exactly once, at the end):

1. Tuning: every hyperparameter setting is trained on *train* and compared on
   *validation* (NDCG@10). Models with early stopping also learn their number of
   rounds / epochs there.
2. Final: the best setting is retrained on *train + validation* and evaluated on
   *test*, in two scenarios:
     - full build: every token of the build (equipment included)
     - profile only: class, stats, level, two-handing and style tags, as a demo
       visitor would type them
   with 95% bootstrap confidence intervals and per-segment results.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ds3_build_advisor.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT
from ds3_build_advisor.data.catalog import load_catalog
from ds3_build_advisor.dataset import load_dataset
from ds3_build_advisor.evaluation import evaluate
from ds3_build_advisor.features import Encoded, Encoder
from ds3_build_advisor.models.als import ALS
from ds3_build_advisor.models.base import Recommender
from ds3_build_advisor.models.baselines import Popularity, RequirementPopularity
from ds3_build_advisor.models.cooccurrence import Cooccurrence
from ds3_build_advisor.models.infusion import InfusionModel, evaluate_infusion
from ds3_build_advisor.models.neural import NeuralRecommender
from ds3_build_advisor.models.supervised import LightGBMModel, LogisticRegressionModel

logger = logging.getLogger(__name__)

REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SERVED_MODEL = "neural"


@dataclass
class ModelSpec:
    key: str
    make: Callable[..., Recommender]  # make(valid=..., **params)
    grid: list[dict] = field(default_factory=lambda: [{}])
    uses_valid: bool = False  # early stopping on the validation set


def model_specs(quick: bool) -> list[ModelSpec]:
    def first(grid):
        return grid[:1] if quick else grid

    return [
        ModelSpec("popularity", lambda **p: Popularity()),
        ModelSpec("popularity_requirements", lambda **p: RequirementPopularity()),
        ModelSpec(
            "cooccurrence",
            lambda valid=None, **p: Cooccurrence(**p),
            first([{"mode": m, "alpha": a} for m in ("mean", "bayes") for a in (0.1, 1.0, 10.0)]),
        ),
        ModelSpec(
            "als",
            lambda valid=None, **p: ALS(**p),
            first(
                [
                    {"factors": 64, "regularization": 0.1, "alpha": 10.0},
                    {"factors": 128, "regularization": 0.1, "alpha": 10.0},
                    {"factors": 64, "regularization": 1.0, "alpha": 10.0},
                    {"factors": 64, "regularization": 0.1, "alpha": 40.0},
                ]
            ),
        ),
        ModelSpec(
            "logistic_regression",
            lambda valid=None, **p: LogisticRegressionModel(**p),
            first([{"c": 1.0}, {"c": 0.1}]),
        ),
        ModelSpec(
            "lightgbm",
            lambda valid=None, **p: LightGBMModel(valid=valid, **p),
            # n_rounds is an upper bound: early stopping on the validation set picks it.
            [{"n_rounds": 20}]
            if quick
            else [
                {"learning_rate": 0.1, "num_leaves": 31, "n_rounds": 1000},
                {"learning_rate": 0.05, "num_leaves": 31, "n_rounds": 1000},
                {"learning_rate": 0.1, "num_leaves": 63, "n_rounds": 1000},
            ],
            uses_valid=True,
        ),
        ModelSpec(
            "neural",
            lambda valid=None, **p: NeuralRecommender(valid=valid, **p),
            first([{"dim": 64}, {"dim": 128}]) if not quick else [{"dim": 32, "max_epochs": 3}],
            uses_valid=True,
        ),
    ]


def stopping_params(model: Recommender) -> dict:
    """Number of rounds / epochs found by early stopping, to reuse in the final fit."""
    if isinstance(model, LightGBMModel):
        return {"n_rounds": model.best_rounds, "early_stopping": 0}
    if isinstance(model, NeuralRecommender):
        return {"epochs": model.best_epoch}
    return {}


def segments(data: Encoded, head: set[int]) -> dict[str, np.ndarray]:
    level = data.frame["level"].to_numpy()
    is_head = np.isin(data.y, list(head))
    return {
        "pvp_level_120_125": (level >= 120) & (level <= 125),
        "other_levels": (level < 120) | (level > 125),
        "popular_weapons_top20": is_head,
        "other_weapons": ~is_head,
    }


def ranks_frame(model_key: str, scenario: str, scores: np.ndarray, data: Encoded) -> pd.DataFrame:
    from ds3_build_advisor.evaluation import true_ranks

    return pd.DataFrame({
        "build_id": data.frame["id"].to_numpy(),
        "model": model_key,
        "scenario": scenario,
        "target": data.y,
        "rank": true_ranks(scores, data.y),
    })  # fmt: skip


def run(quick: bool = False) -> dict:
    started = time.monotonic()
    catalog = load_catalog()
    weapons = catalog["weapons"]
    data = load_dataset()
    train_df = data[data["split"] == "train"]
    val_df = data[data["split"] == "val"]
    test_df = data[data["split"] == "test"]
    trainval_df = data[data["split"] != "test"]
    logger.info("builds: train %d, val %d, test %d", len(train_df), len(val_df), len(test_df))

    # ---------------------------------------------------------------- tuning ---
    encoder = Encoder(weapons).fit(train_df)
    enc_train, enc_val = encoder.transform(train_df), encoder.transform(val_df)
    tuning: dict[str, list] = {}
    best: dict[str, dict] = {}
    for spec in model_specs(quick):
        tuning[spec.key] = []
        for params in spec.grid:
            t0 = time.monotonic()
            model = spec.make(valid=enc_val if spec.uses_valid else None, **params)
            model.fit(enc_train, encoder)
            metrics = evaluate(model.score(enc_val), enc_val.y)
            entry = {"params": params, **stopping_params(model), "val": metrics,
                     "seconds": round(time.monotonic() - t0, 1)}  # fmt: skip
            tuning[spec.key].append(entry)
            logger.info("[tune] %-24s %s ndcg@10 %.4f (%.0fs)", spec.key, params,
                        metrics["ndcg@10"], entry["seconds"])  # fmt: skip
        chosen = max(tuning[spec.key], key=lambda e: e["val"]["ndcg@10"])
        best[spec.key] = {**chosen["params"], **{k: chosen[k] for k in ("n_rounds", "epochs",
                          "early_stopping") if k in chosen}}  # fmt: skip

    # ---------------------------------------------------------------- final ---
    final_encoder = Encoder(weapons).fit(trainval_df)
    enc_trainval = final_encoder.transform(trainval_df)
    enc_test = final_encoder.transform(test_df)
    enc_test_profile = enc_test.keep_tokens(final_encoder.profile_mask())
    popularity = np.bincount(enc_trainval.y, minlength=final_encoder.n_candidates)
    head = set(np.argsort(-popularity)[:20].tolist())

    results: dict[str, dict] = {}
    all_ranks = []
    fitted: dict[str, Recommender] = {}
    for spec in model_specs(quick):
        t0 = time.monotonic()
        model = spec.make(valid=None, **best[spec.key])
        model.fit(enc_trainval, final_encoder)
        fitted[spec.key] = model
        entry = {"name": model.name, "params": best[spec.key]}
        for scenario, test in (("full", enc_test), ("profile", enc_test_profile)):
            scores = model.score(test)
            entry[scenario] = evaluate(scores, test.y, with_ci=True)
            entry[f"{scenario}_segments"] = {
                name: evaluate(scores[mask], test.y[mask]) | {"n": int(mask.sum())}
                for name, mask in segments(test, head).items()
            }
            all_ranks.append(ranks_frame(spec.key, scenario, scores, test))
        entry["seconds"] = round(time.monotonic() - t0, 1)
        results[spec.key] = entry
        logger.info("[test] %-24s full ndcg@10 %.4f recall@10 %.4f | profile ndcg@10 %.4f",
                    spec.key, entry["full"]["ndcg@10"], entry["full"]["recall@10"],
                    entry["profile"]["ndcg@10"])  # fmt: skip

    infusion_model = InfusionModel().fit(trainval_df, weapons)
    infusion_results = evaluate_infusion(infusion_model, trainval_df, test_df)
    logger.info("[infusion] %s", infusion_results)

    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "quick": quick,
        "data": {
            "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
            "train_period": [str(train_df["created_at"].min()), str(train_df["created_at"].max())],
            "test_period": [str(test_df["created_at"].min()), str(test_df["created_at"].max())],
            "n_candidates": final_encoder.n_candidates,
            "n_tokens": len(final_encoder.vocabulary),
        },
        "results": results,
        "infusion": infusion_results,
        "tuning": tuning,
        "runtime_minutes": round((time.monotonic() - started) / 60, 1),
    }  # fmt: skip
    REPORTS_DIR.mkdir(exist_ok=True)
    suffix = "_quick" if quick else ""
    (REPORTS_DIR / f"results{suffix}.json").write_text(json.dumps(report, indent=2))
    (REPORTS_DIR / f"results{suffix}.md").write_text(results_markdown(report))
    pd.concat(all_ranks).to_parquet(PROCESSED_DATA_DIR / f"test_ranks{suffix}.parquet")

    served = results[SERVED_MODEL]
    info = {
        "model": served["name"],
        "params": served["params"],
        "trained_at": report["created_at"],
        "data": report["data"],
        "test_metrics": {
            s: {k: v for k, v in served[s].items() if k != "ci"} for s in ("full", "profile")
        },  # fmt: skip
    }
    out = ARTIFACTS_DIR if not quick else MODELS_DIR / "artifacts_quick"
    save_artifacts(out, fitted[SERVED_MODEL], final_encoder, infusion_model, catalog, info)
    return report


# ------------------------------------------------------------------ reporting ---


def results_markdown(report: dict) -> str:
    def cell(metrics: dict, name: str) -> str:
        low, high = metrics["ci"][name]
        return f"{metrics[name]:.3f} ({low:.3f}-{high:.3f})"

    lines = [
        "| Model | Recall@10 | NDCG@10 | MRR | Coverage@10 | Recall@10 (profile only) "
        "| NDCG@10 (profile only) |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in report["results"].values():
        full, profile = entry["full"], entry["profile"]
        lines.append(
            f"| {entry['name']} | {cell(full, 'recall@10')} | {cell(full, 'ndcg@10')} "
            f"| {full['mrr']:.3f} | {full['coverage@10']:.2f} "
            f"| {cell(profile, 'recall@10')} | {cell(profile, 'ndcg@10')} |"
        )
    inf = report["infusion"]
    lines += [
        "",
        f"Infusion (test, {inf['n_test']} builds with an infusable main weapon): "
        f"always 'normal' {inf['always_normal_top1']:.3f}, most common for the weapon "
        f"{inf['weapon_mode_top1']:.3f}, model top-1 {inf['model_top1']:.3f}, "
        f"top-3 {inf['model_top3']:.3f}.",
    ]
    return "\n".join(lines) + "\n"


SERVING_TABLES = ("weapons", "armor", "rings", "spells", "starting_classes")


def save_artifacts(out: Path, model: Recommender, encoder: Encoder, infusion: InfusionModel,
                   catalog: dict[str, pd.DataFrame], info: dict) -> None:  # fmt: skip
    """Everything the API and the demo need, with no training dependency.

    ``info`` describes the served model (name, params, training date, test metrics).
    """
    if not isinstance(model, NeuralRecommender):
        raise TypeError("serving expects the neural model (NumPy forward pass)")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "model.npz", **model.weights)
    exported = infusion.export()
    np.savez_compressed(
        out / "infusion.npz",
        coef=exported["coef"], intercept=exported["intercept"],
        prior_weapon_ids=exported["prior_weapon_ids"], prior=exported["prior"],
        default_prior=exported["default_prior"],
    )  # fmt: skip
    metadata = {
        **info,
        "vocabulary": encoder.tokens,
        "candidates": encoder.candidates["weapon_id"].tolist(),
        "infusion_weapon_types": exported["type_list"],
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    catalog_out = out / "catalog"
    catalog_out.mkdir(exist_ok=True)
    for name in SERVING_TABLES:
        catalog[name].to_parquet(catalog_out / f"{name}.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="tiny grids for a smoke test")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    report = run(quick=args.quick)
    logger.info("done in %.1f min", report["runtime_minutes"])


if __name__ == "__main__":
    main()
