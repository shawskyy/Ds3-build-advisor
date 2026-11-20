"""Tune, train and evaluate the full-build recommender; write its report and artifacts.

    uv run python -m ds3_build_advisor.train_builds            # full run (~20 min)
    uv run python -m ds3_build_advisor.train_builds --quick    # tiny grid: smoke test

Same protocol as `train.py`, on the same time split:

1. Tuning: each network setting is trained on *train*; early stopping on *validation*
   (5,000 builds per scenario) picks its number of epochs, and the best setting is the
   one with the highest mean NDCG@10 over slot families and scenarios.
2. Final: the baselines and the chosen network are refitted on *train + validation* and
   scored once on *test*. In every test build and for every slot family, one item is
   hidden and must be ranked first, with the rest of the build visible ("full") or the
   profile only ("profile"), with 95% bootstrap confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ds3_build_advisor.config import MODELS_DIR, PROJECT_ROOT
from ds3_build_advisor.data.catalog import load_catalog
from ds3_build_advisor.dataset import load_dataset
from ds3_build_advisor.generate import BuildGenerator, choose_armor_beam, compare_with_real
from ds3_build_advisor.models.completion import (
    BuildCompleter,
    SlotCooccurrence,
    SlotPopularity,
    evaluate_tasks,
    make_tasks,
)
from ds3_build_advisor.slots import FAMILIES, SlotEncoder

logger = logging.getLogger(__name__)

REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SCENARIOS = ("full", "profile")
# Tables the full-build service needs besides those written by train.py.
SERVING_TABLES = ("armor", "rings", "spells", "effects", "weapon_infusions")


def grid(quick: bool) -> list[dict]:
    if quick:
        return [{"dim": 32, "max_epochs": 3}]
    return [
        {"dim": 64, "hide_prob": 0.5},
        {"dim": 64, "hide_prob": None},
        {"dim": 128, "hide_prob": 0.5},
        {"dim": 128, "hide_prob": None},
    ]


def summary(results: dict) -> dict:
    """Per family: the main metrics without the confidence intervals."""
    return {
        family: {k: round(v, 4) for k, v in metrics.items() if k != "ci" and k != "n"}
        for family, metrics in results.items()
    }


def run(quick: bool = False) -> dict:
    started = time.monotonic()
    catalog = load_catalog()
    data = load_dataset()
    train_df = data[data["split"] == "train"]
    val_df = data[data["split"] == "val"]
    test_df = data[data["split"] == "test"]
    trainval_df = data[data["split"] != "test"]

    # ---------------------------------------------------------------- tuning ---
    encoder = SlotEncoder(catalog).fit(train_df)
    train, val = encoder.transform(train_df), encoder.transform(val_df)
    valid = [make_tasks(val, encoder, s, seed=i + 1, max_builds=5000)
             for i, s in enumerate(SCENARIOS)]  # fmt: skip
    tuning, tuned_weights = [], []
    for params in grid(quick):
        t0 = time.monotonic()
        model = BuildCompleter(valid=valid, **params).fit(train, encoder)
        scores = {
            s: evaluate_tasks(model, tasks)["mean"]
            for s, tasks in zip(SCENARIOS, valid, strict=True)
        }
        entry = {"params": params, "epochs": model.best_epoch,
                 "val": {s: round(m["ndcg@10"], 4) for s, m in scores.items()},
                 "seconds": round(time.monotonic() - t0, 1)}  # fmt: skip
        entry["val"]["mean"] = round(float(np.mean(list(entry["val"].values()))), 4)
        tuning.append(entry)
        tuned_weights.append(model.weights)
        logger.info("[tune] %s epochs %s val ndcg@10 %s (%.0fs)", params, model.best_epoch,
                    entry["val"], entry["seconds"])  # fmt: skip
    best_index = max(range(len(tuning)), key=lambda i: tuning[i]["val"]["mean"])
    best = tuning[best_index]
    final_params = {k: v for k, v in best["params"].items() if k != "max_epochs"}

    # The armor search width, chosen like the network: on validation builds, with the
    # tuned network (trained on the training builds only).
    tuned = BuildGenerator(tuned_weights[best_index], encoder.metadata(), catalog)
    armor_search = choose_armor_beam(tuned, val_df, n=200 if quick else 1000)
    logger.info("[armor beam] chosen %s: %s", armor_search["chosen"], armor_search["widths"])

    # ---------------------------------------------------------------- final ---
    final_encoder = SlotEncoder(catalog).fit(trainval_df)
    trainval, test = final_encoder.transform(trainval_df), final_encoder.transform(test_df)
    test_tasks = {
        s: make_tasks(test, final_encoder, s, seed=11 + i) for i, s in enumerate(SCENARIOS)
    }
    models = {
        "popularity": SlotPopularity().fit(trainval, final_encoder),
        "cooccurrence": SlotCooccurrence().fit(trainval, final_encoder),
        "neural": BuildCompleter(epochs=best["epochs"], **final_params).fit(
            trainval, final_encoder
        ),
    }
    results = {}
    for key, model in models.items():
        results[key] = {"name": model.name}
        for scenario, tasks in test_tasks.items():
            results[key][scenario] = evaluate_tasks(model, tasks, with_ci=True)
        logger.info("[test] %-12s full mean ndcg@10 %.4f | profile %.4f", key,
                    results[key]["full"]["mean"]["ndcg@10"],
                    results[key]["profile"]["mean"]["ndcg@10"])  # fmt: skip

    # Whole builds generated from test profiles, compared with what the players wore;
    # the armor also one piece at a time (beam 1), as before the search.
    n_generated = 200 if quick else 1000
    generation = compare_with_real(
        BuildGenerator(models["neural"].weights, final_encoder.metadata(), catalog,
                       armor_beam=armor_search["chosen"]),
        test_df, n=n_generated, seed=0,
    )  # fmt: skip
    one_at_a_time = compare_with_real(
        BuildGenerator(models["neural"].weights, final_encoder.metadata(), catalog,
                       armor_beam=1),
        test_df, n=n_generated, seed=0,
    )  # fmt: skip
    armor_search["test"] = {"one_at_a_time": one_at_a_time["armor"]["generated"],
                            "beam": generation["armor"]["generated"]}  # fmt: skip
    logger.info("[generation] %s", generation)

    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "quick": quick,
        "data": {
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "n_outputs": final_encoder.vocab.n_outputs,
            "n_profile_tokens": final_encoder.n_profile,
        },  # fmt: skip
        "tuning": tuning,
        "chosen": {"params": final_params, "epochs": best["epochs"]},
        "results": results,
        "generation": generation,
        "armor_search": armor_search,
        "runtime_minutes": round((time.monotonic() - started) / 60, 1),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    suffix = "_quick" if quick else ""
    stem = REPORTS_DIR / f"full_build_results{suffix}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    stem.with_suffix(".md").write_text(results_markdown(report), encoding="utf-8")

    out = ARTIFACTS_DIR if not quick else MODELS_DIR / "artifacts_quick"
    info = {
        "model": models["neural"].name,
        "params": final_params,
        "epochs": best["epochs"],
        "armor_beam": armor_search["chosen"],
        "trained_at": report["created_at"],
        "test_metrics": {s: summary(results["neural"][s]) for s in SCENARIOS},
    }
    save_build_artifacts(out, models["neural"], final_encoder, catalog, info)
    return report


# ------------------------------------------------------------------ reporting ---


def results_markdown(report: dict) -> str:
    results = report["results"]
    names = [results[k]["name"] for k in results]
    lines = []
    for scenario in SCENARIOS:
        title = "everything else visible" if scenario == "full" else "profile only"
        lines += [f"NDCG@10 per slot ({title}):", "",
                  "| Slot | Builds | " + " | ".join(names) + " |",
                  "|---|---:|" + "---:|" * len(names)]  # fmt: skip
        for family in [f.name for f in FAMILIES] + ["mean"]:
            first = results["popularity"][scenario][family]
            n = f"{first['n']:,}" if "n" in first else ""
            cells = [f"{results[k][scenario][family]['ndcg@10']:.3f}" for k in results]
            lines.append(f"| {family} | {n} | " + " | ".join(cells) + " |")
        lines.append("")
    chosen = report["chosen"]
    lines += [f"Network: {chosen['params']}, {chosen['epochs']} epochs.", ""]

    generation = report["generation"]
    lines += [
        f"Builds generated from {generation['n']:,} test profiles vs the real builds "
        "(single slots: share filled; rings and spells: items per build; player's item: "
        "share of generated items the player also used):",
        "",
        "| Slot | Real | Generated | Player's item |",
        "|---|---:|---:|---:|",
    ]
    for family, row in generation["families"].items():
        real, generated, share = row.values()
        lines.append(f"| {family} | {real:.2f} | {generated:.2f} | {share:.1%} |")
    real, gen = generation["burden_real"], generation["burden_generated"]
    lines += [
        "",
        f"Burden: median {real['median']:.0%} real vs {gen['median']:.0%} generated; "
        f"at most 70%: {real['at_most_70']:.0%} real vs {gen['at_most_70']:.0%} generated.",
    ]
    if "armor_search" in report:
        lines += [""] + armor_markdown(report["armor_search"], generation["armor"]["real"])
    return "\n".join(lines) + "\n"


ARMOR_ROWS = {
    "all_four": "All four pieces",
    "one_set": "One complete set",
    "distinct_chests": "Different chests",
    "unlikely_piece": "A piece the network gives < 1%",
    "player_piece": "Player's own piece",
}


def armor_markdown(search: dict, real: dict) -> list[str]:
    """The armor search: widths compared on validation, then the test builds."""

    def cell(key: str, value: float | None) -> str:
        if value is None:
            return "—"
        return f"{value:,}" if key == "distinct_chests" else f"{value:.1%}"

    widths = list(search["widths"])
    tied = ", ".join(str(w) for w in search["tied"])
    lines = [
        f"Armor search width, compared on {search['n']:,} validation builds (1 = one piece "
        f"at a time). Within one standard error ({search['standard_error']:.1%}) of the best "
        f"share of player's own pieces: {tied}; of these, the fewest odd pieces: "
        f"**{search['chosen']}**.",
        "",
        "| | Real | " + " | ".join(f"Beam {w}" for w in widths) + " |",
        "|---|---:|" + "---:|" * len(widths),
    ]
    for key, label in ARMOR_ROWS.items():
        cells = [cell(key, search["widths"][w][key]) for w in widths]
        lines.append(f"| {label} | {cell(key, search['real'].get(key))} | "
                     + " | ".join(cells) + " |")  # fmt: skip
    test = search["test"]
    lines += [
        "",
        "Armor on the test builds, one piece at a time vs chosen as a set:",
        "",
        "| | Real | One at a time | As a set |",
        "|---|---:|---:|---:|",
    ]
    for key, label in ARMOR_ROWS.items():
        cells = [cell(key, real.get(key))] + [cell(key, test[m][key]) for m in test]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def save_build_artifacts(out: Path, model: BuildCompleter, encoder: SlotEncoder,
                         catalog: dict[str, pd.DataFrame], info: dict) -> None:  # fmt: skip
    """The full-build network and its vocabulary, next to the main-weapon artifacts."""
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "build_model.npz", **model.weights)
    metadata = {**info, **encoder.metadata()}
    (out / "build_metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    catalog_out = out / "catalog"
    catalog_out.mkdir(exist_ok=True)
    for name in SERVING_TABLES:
        if name in catalog:  # small test catalogs lack some tables
            catalog[name].to_parquet(catalog_out / f"{name}.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="tiny grid for a smoke test")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    report = run(quick=args.quick)
    logger.info("done in %.1f min", report["runtime_minutes"])


if __name__ == "__main__":
    main()
