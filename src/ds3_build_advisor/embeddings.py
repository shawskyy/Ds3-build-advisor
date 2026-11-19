"""Weapon embeddings: similar by in-game stats vs similar by player usage.

    uv run python -m ds3_build_advisor.embeddings      (after train.py)

* Stats space: each weapon is described by its catalog numbers (weight, stat
  requirements, base damage per type, scaling, status effects), standardized
  (z-scores) so that no unit dominates.
* Usage space: the weapon vectors learned by the last layer of the neural
  recommender. Two weapons are close when the model scores them high for the same
  builds, i.e. when players with similar builds pick them.

Comparison, on weapons used at least ``MIN_USES`` times as a main weapon in training
(rarer weapons have barely trained usage vectors):

* neighbour overlap: share of a weapon's 10 nearest neighbours that are the same in
  both spaces (random level: 10 / (n - 1))
* Spearman correlation between the two weapon x weapon similarity matrices
* same-type rate: share of the 10 nearest neighbours that have the same weapon type
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from ds3_build_advisor.config import PROJECT_ROOT
from ds3_build_advisor.data.catalog import load_catalog
from ds3_build_advisor.dataset import load_dataset
from ds3_build_advisor.serving import resolve_artifacts_dir

logger = logging.getLogger(__name__)

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MIN_USES = 30
K = 10

STAT_FEATURES = (
    "weight", "req_strength", "req_dexterity", "req_intelligence", "req_faith",
    "dmg_physical", "dmg_magic", "dmg_fire", "dmg_lightning", "dmg_dark",
    "scl_strength", "scl_dexterity", "scl_intelligence", "scl_faith", "scl_luck",
    "bleed", "poison", "frost",
)  # fmt: skip


def stat_vectors(weapons: pd.DataFrame, infusions: pd.DataFrame) -> pd.DataFrame:
    """One standardized row per weapon (base, uninfused version)."""
    normal = infusions[infusions["infusion"] == "normal"].set_index("weapon_id")
    table = weapons.set_index("weapon_id").join(normal.drop(columns="infusion"))
    x = table[list(STAT_FEATURES)].astype(float).fillna(0.0)
    std = x.std().replace(0, 1)
    return (x - x.mean()) / std


def cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return unit @ unit.T


def neighbors(similarity: np.ndarray, k: int = K) -> np.ndarray:
    """Indices of the k most similar items (excluding the item itself)."""
    sim = similarity.copy()
    np.fill_diagonal(sim, -np.inf)
    return np.argsort(-sim, axis=1)[:, :k]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ranks_a = pd.Series(a).rank().to_numpy()
    ranks_b = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ranks_a, ranks_b)[0, 1])


def compare_spaces(sim_stats: np.ndarray, sim_usage: np.ndarray, types: np.ndarray) -> dict:
    n = len(types)
    nn_stats, nn_usage = neighbors(sim_stats), neighbors(sim_usage)
    overlap = np.mean([len(set(a) & set(b)) / K for a, b in zip(nn_stats, nn_usage, strict=True)])
    upper = np.triu_indices(n, k=1)
    return {
        "n_weapons": n,
        "neighbor_overlap@10": float(overlap),
        "neighbor_overlap@10_random": K / (n - 1),
        "spearman_similarity": spearman(sim_stats[upper], sim_usage[upper]),
        "same_type@10_stats": float((types[nn_stats] == types[:, None]).mean()),
        "same_type@10_usage": float((types[nn_usage] == types[:, None]).mean()),
    }


def tsne_map(vectors: np.ndarray, seed: int = 0) -> np.ndarray:
    from sklearn.manifold import TSNE

    perplexity = min(30, max(5, len(vectors) // 4))
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed,
                metric="cosine").fit_transform(vectors)  # fmt: skip


def plot_maps(maps: dict[str, np.ndarray], types: np.ndarray, names: np.ndarray, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top_types = pd.Series(types).value_counts().index[:9]
    colors = dict(zip(top_types, plt.get_cmap("tab10").colors, strict=False))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, (title, xy) in zip(axes, maps.items(), strict=True):
        for t in [*top_types, "other"]:
            mask = np.isin(types, top_types, invert=True) if t == "other" else types == t
            ax.scatter(xy[mask, 0], xy[mask, 1], s=22, label=t,
                       color=colors.get(t, (0.75, 0.75, 0.75)))  # fmt: skip
        for i in np.linspace(0, len(names) - 1, 14).astype(int):  # a few labels for orientation
            ax.annotate(names[i], xy[i], fontsize=7, alpha=0.8)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(min_uses: int = MIN_USES) -> dict:
    artifacts = resolve_artifacts_dir()
    catalog = load_catalog()
    metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    with np.load(artifacts / "model.npz") as weights:
        usage_vectors = weights["weapon_embedding"]
    candidates = np.array(metadata["candidates"])
    weapons = catalog["weapons"].set_index("weapon_id").loc[candidates]
    stats = stat_vectors(catalog["weapons"], catalog["weapon_infusions"]).loc[candidates]

    data = load_dataset()
    uses = data[data["split"] != "test"]["target_weapon_id"].value_counts()
    reliable = np.array([uses.get(w, 0) >= min_uses for w in candidates])
    if reliable.sum() < 2 * K:
        raise ValueError(
            f"only {reliable.sum()} weapons are used at least {min_uses} times: too few to "
            "compare neighbourhoods (lower --min-uses or use the full dataset)"
        )

    sim_stats_all = cosine_matrix(stats.to_numpy())
    sim_usage_all = cosine_matrix(usage_vectors)
    types = weapons["weapon_type"].to_numpy()
    names = weapons["name"].to_numpy()

    idx = np.flatnonzero(reliable)
    summary = compare_spaces(sim_stats_all[np.ix_(idx, idx)], sim_usage_all[np.ix_(idx, idx)],
                             types[idx])  # fmt: skip
    summary["min_uses"] = min_uses

    # Pairs where the two views disagree most: close for players, far apart in stats.
    sub_stats = sim_stats_all[np.ix_(idx, idx)]
    sub_usage = sim_usage_all[np.ix_(idx, idx)]
    nn_usage = neighbors(sub_usage, 1)[:, 0]
    surprise = [(names[idx[i]], names[idx[j]], float(sub_usage[i, j]), float(sub_stats[i, j]))
                for i, j in enumerate(nn_usage)]  # fmt: skip
    surprise.sort(key=lambda r: r[3])
    summary["usage_twins_far_in_stats"] = [
        {"weapon": a, "closest_by_usage": b, "usage_similarity": round(u, 3),
         "stats_similarity": round(s, 3)} for a, b, u, s in surprise[:8]
    ]  # fmt: skip

    # Neighbour lists for the API / demo: usage among reliable weapons, stats among all.
    out = {}
    nn_stats_all = neighbors(sim_stats_all, K)
    for pos, wid in enumerate(candidates):
        stats_list = [(int(candidates[j]), float(sim_stats_all[pos, j])) for j in nn_stats_all[pos]]
        usage_list = []
        if reliable[pos]:
            order = [j for j in np.argsort(-sim_usage_all[pos]) if j != pos and reliable[j]][:K]
            usage_list = [(int(candidates[j]), float(sim_usage_all[pos, j])) for j in order]
        out[str(int(wid))] = {"stats": stats_list, "usage": usage_list}
    (artifacts / "weapon_neighbors.json").write_text(json.dumps(out), encoding="utf-8")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    maps = {
        "Similar by in-game stats (t-SNE)": tsne_map(stats.to_numpy()[idx]),
        "Similar by player usage (t-SNE)": tsne_map(usage_vectors[idx]),
    }
    plot_maps(maps, types[idx], names[idx], FIGURES_DIR / "weapon_maps.png")
    (REPORTS_DIR / "embeddings.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-uses", type=int, default=MIN_USES,
                        help="minimum training builds for a weapon's usage vector")  # fmt: skip
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info(json.dumps(run(args.min_uses), indent=2))


if __name__ == "__main__":
    main()
