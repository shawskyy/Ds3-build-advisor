"""Do players who say which boss a build is for gear up for that boss?

The builds that name exactly one boss (`target_bosses` in the dataset: "vs Midir",
"Friede killer") against a control group: builds that name no boss, each paired with a
boss drawn from the same distribution. Two checks:

1. Without a model: the matchup score (`boss.py`) of the build's real armor pieces and
   rings for its boss. Scores are standardized among a slot's candidates, so 0 is an
   average item.
2. With the full-build network: hide the build's armor (or its rings), keep the rest,
   and find the focus λ of the tilt p·exp(λ·score) that best predicts the real pieces
   (maximum likelihood). λ = 0 means the boss changes nothing beyond what the rest of
   the build already predicts. 95% intervals by bootstrap over builds.

    uv run python -m ds3_build_advisor.boss_evaluation
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ds3_build_advisor.boss import BossMatchups
from ds3_build_advisor.config import PROJECT_ROOT
from ds3_build_advisor.data.catalog import load_catalog
from ds3_build_advisor.dataset import load_dataset
from ds3_build_advisor.features import build_tokens, is_profile_token, numeric_features
from ds3_build_advisor.generate import ARMOR, BuildGenerator, real_items

logger = logging.getLogger(__name__)

REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
GROUPS = {"armor": list(ARMOR), "rings": ["ring"]}
N_CONTROL = 2000
N_BOOTSTRAP = 1000
FOCUS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
N_CURVE = 300


@dataclass
class Event:
    """One real item of a build: the network's probabilities over the slot's candidate
    items (renormalized, without "empty"), their matchup scores, the real item's index."""

    build: int
    group: str
    probabilities: np.ndarray
    scores: np.ndarray
    real: int


def events(generator: BuildGenerator, matchups: BossMatchups, frame: pd.DataFrame,
           bosses: list[str]) -> list[Event]:  # fmt: skip
    """For each build and group (armor, rings): hide the group, keep the rest, and score
    every real item of the group against the build's boss."""
    out = []
    score_cache: dict[tuple[str, str], np.ndarray] = {}
    for b, (row, boss) in enumerate(zip(frame.to_dict("records"), bosses, strict=True)):
        real = real_items(row)
        profile = [generator.profile_index[t] for t in build_tokens(row)
                   if is_profile_token(t) and t in generator.profile_index]  # fmt: skip
        numeric = numeric_features(pd.DataFrame([row]))[0]
        for group, families in GROUPS.items():
            tokens = list(profile)
            for family, items in real.items():
                if family in families:
                    tokens.append(generator.unknown[family])
                else:
                    tokens += [t for i in items if (t := generator._token(family, i)) is not None]
            for family in families:
                candidates = generator.candidates[family]
                key = (boss, family)
                if key not in score_cache:
                    score = matchups.ring_scores if family == "ring" else matchups.armor_scores
                    score_cache[key] = score(boss, candidates)
                p = generator._family_probabilities([tokens], numeric, family)[0][:-1]
                for item in real[family]:
                    if item in generator.local[family]:
                        out.append(Event(b, group, p / p.sum(), score_cache[key],
                                         generator.local[family][item]))  # fmt: skip
    return out


class Fit:
    """All the events of a group as flat arrays, so that the log-likelihood of a focus
    (and its derivatives) is a few vectorized sums over every candidate of every event."""

    def __init__(self, items: list[Event]) -> None:
        sizes = np.array([len(e.scores) for e in items])
        self.starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.segment = np.repeat(np.arange(len(items)), sizes)
        self.log_p = np.log(np.maximum(np.concatenate([e.probabilities for e in items]), 1e-300))
        self.scores = np.concatenate([e.scores for e in items])
        self.real_score = np.array([e.scores[e.real] for e in items])
        self.real_log_p = self.log_p[self.starts + np.array([e.real for e in items])]
        self.builds = np.array([e.build for e in items])

    def _moments(self, focus: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per event: log normalizer, mean and variance of the score under the tilt."""
        z = self.log_p + focus * self.scores
        top = np.maximum.reduceat(z, self.starts)
        e = np.exp(z - top[self.segment])
        total = np.add.reduceat(e, self.starts)
        q = e / total[self.segment]
        mean = np.add.reduceat(q * self.scores, self.starts)
        var = np.add.reduceat(q * self.scores**2, self.starts) - mean**2
        return top + np.log(total), mean, var

    def log_likelihood(self, focus: float, weights: np.ndarray | None = None) -> float:
        log_norm, _, _ = self._moments(focus)
        ll = self.real_log_p + focus * self.real_score - log_norm
        return float(ll.sum() if weights is None else ll @ weights)

    def focus(self, weights: np.ndarray | None = None) -> float:
        """Maximum-likelihood focus by Newton's method (the log-likelihood is concave)."""
        weights = np.ones(len(self.real_score)) if weights is None else weights
        focus = 0.0
        for _ in range(50):
            _, mean, var = self._moments(focus)
            gradient = weights @ (self.real_score - mean)
            curvature = weights @ var
            step = gradient / curvature if curvature > 0 else 0.0
            focus = float(np.clip(focus + step, -5, 5))
            if abs(step) < 1e-6:
                break
        return round(focus, 3)


def summarize(items: list[Event], seed: int = 0, n_bootstrap: int = N_BOOTSTRAP) -> dict:
    """Mean matchup score of the real items, and the fitted focus, with 95% bootstrap
    intervals (resampling builds)."""
    fit = Fit(items)
    builds, index = np.unique(fit.builds, return_inverse=True)
    rng = np.random.default_rng(seed)
    boot_scores, boot_focus = [], []
    for _ in range(n_bootstrap):
        counts = np.bincount(rng.integers(0, len(builds), len(builds)), minlength=len(builds))
        weights = counts[index].astype(float)
        boot_scores.append(weights @ fit.real_score / weights.sum())
        boot_focus.append(fit.focus(weights))
    return {
        "builds": len(builds),
        "items": len(items),
        "mean_score": round(float(fit.real_score.mean()), 3),
        "mean_score_ci": [round(float(q), 3) for q in np.percentile(boot_scores, [2.5, 97.5])],
        "focus": fit.focus(),
        "focus_ci": [round(float(q), 3) for q in np.percentile(boot_focus, [2.5, 97.5])],
        "log_likelihood_gain": round(fit.log_likelihood(fit.focus()) - fit.log_likelihood(0.0), 2),
    }


def focus_curve(generator: BuildGenerator, frame: pd.DataFrame, bosses: list[str],
                focuses: tuple[float, ...] = FOCUS_GRID) -> dict:  # fmt: skip
    """What the focus does to generated builds: the mean matchup score of the generated
    armor pieces and rings (0 = an average item), and how much of the armor and rings
    differ from the build generated without a boss (Jaccard distance)."""
    from ds3_build_advisor.data.catalog import STATS

    curve = {f: {"armor": [], "rings": [], "changed": []} for f in focuses}
    for row, boss in zip(frame.to_dict("records"), bosses, strict=True):
        stats = {s: int(row[s]) for s in STATS}
        tokens = [t for t in build_tokens(row) if is_profile_token(t)]
        numeric = numeric_features(pd.DataFrame([row]))[0]
        scores = generator.boss_scores(boss)
        base = None
        for focus in focuses:
            build = generator.complete(tokens, numeric, stats, two_hand=bool(row["two_hand"]),
                                       boss=boss, boss_focus=focus)  # fmt: skip
            picked = [(c.family, c.item_id) for c in build.choices
                      if c.family in scores and c.item_id is not None]  # fmt: skip
            base = picked if base is None else base
            for group, families in GROUPS.items():
                values = [scores[f][generator.local[f][i]] for f, i in picked if f in families]
                curve[focus][group].extend(values)
            union = set(picked) | set(base)  # Jaccard distance; two empty builds: unchanged
            curve[focus]["changed"].append(1 - len(set(picked) & set(base)) / len(union)
                                           if union else 0.0)  # fmt: skip
    return {str(f): {k: round(float(np.mean(v)), 3) for k, v in values.items()}
            for f, values in curve.items()}  # fmt: skip


def run(n_control: int = N_CONTROL, seed: int = 0) -> dict:
    catalog = load_catalog()
    data = load_dataset()
    with np.load(ARTIFACTS_DIR / "build_model.npz") as weights:
        weights = {k: weights[k] for k in weights.files}
    metadata = json.loads((ARTIFACTS_DIR / "build_metadata.json").read_text(encoding="utf-8"))
    generator = BuildGenerator(weights, metadata, catalog)
    matchups = BossMatchups(catalog)

    one_boss = data["target_bosses"].map(len) == 1
    targeted = data[one_boss]
    target = [b[0] for b in targeted["target_bosses"]]
    rng = np.random.default_rng(seed)
    control = data[data["target_bosses"].map(len) == 0].sample(n_control, random_state=seed)
    control_boss = list(rng.choice(target, len(control)))

    report = {"bosses": pd.Series(target).value_counts().to_dict(), "groups": {}}
    for name, frame, bosses in (("targeted", targeted, target),
                                ("control", control, control_boss)):  # fmt: skip
        found = events(generator, matchups, frame, bosses)
        for group in GROUPS:
            items = [e for e in found if e.group == group]
            report["groups"].setdefault(group, {})[name] = summarize(items, seed)
            logger.info("[%s] %s: %s", group, name, report["groups"][group][name])
    # The focus curve: test profiles, each with a boss drawn uniformly from the table.
    test = data[data["split"] == "test"].sample(N_CURVE, random_state=seed)
    names = list(matchups.bosses)
    curve_bosses = [names[i] for i in rng.integers(0, len(names), len(test))]
    report["focus_curve"] = focus_curve(generator, test, curve_bosses)
    logger.info("[focus curve] %s", report["focus_curve"])

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "boss_results.json").write_text(json.dumps(report, indent=2),
                                                   encoding="utf-8")  # fmt: skip
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run()


if __name__ == "__main__":
    main()
