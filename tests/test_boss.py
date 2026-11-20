import numpy as np
import pandas as pd
import pytest

from ds3_build_advisor.boss import BossMatchups, standardize, tilt

ELEMENTS = ("physical", "magic", "fire", "lightning", "dark")
NORMAL = dict.fromkeys((*ELEMENTS, "bleed", "poison", "frost"), 0.0)
BOSSES = {
    # Deals fire; resists fire, is immune to bleed, weak to dark.
    "Fire Demon": {"page": "https://example.org/Fire_Demon", "deals": ["physical", "fire"],
                   "defense": {**NORMAL, "fire": -1.0, "dark": 1.0, "bleed": -2.0},
                   "defense_labels": {"fire": "resistant", "dark": "weak", "bleed": "immune"}},
    # Deals frost only.
    "Ice Witch": {"page": "https://example.org/Ice_Witch", "deals": ["frost"],
                  "defense": {**NORMAL, "bleed": 1.0}, "defense_labels": {"bleed": "weak"}},
}  # fmt: skip
CATALOG = {
    "armor": pd.DataFrame({
        "armor_id": [1, 2, 3], "armor_type": ["Body"] * 3,
        "physical": [10.0, 10.0, 2.0], "fire": [2.0, 12.0, 2.0], "frost": [20, 20, 60],
    }),
    "effects": pd.DataFrame([
        {"kind": "ring", "item_id": 10, "alters": "fire", "method": "multiply", "value": 0.8},
        {"kind": "ring", "item_id": 11, "alters": "frost", "method": "add", "value": 140.0},
        {"kind": "ring", "item_id": 12, "alters": "physical", "method": "multiply", "value": 0.9},
    ]),
    "weapon_infusions": pd.DataFrame([
        {"weapon_id": 5, "infusion": i, "dmg_physical": p, "dmg_magic": 0.0, "dmg_fire": f,
         "dmg_lightning": 0.0, "dmg_dark": d}
        for i, p, f, d in [("normal", 200, 0, 0), ("fire", 100, 100, 0), ("dark", 100, 0, 100),
                           ("blood", 170, 0, 0)]
    ]),
}  # fmt: skip


@pytest.fixture
def matchups():
    return BossMatchups(CATALOG, BOSSES)


def test_standardize_and_tilt():
    assert np.allclose(standardize([3, 3, 3]), 0)
    p = np.array([0.3, 0.3, 0.2])
    tilted = tilt(p, np.array([1.0, -1.0, 0.0]), focus=1.0)
    assert tilted.sum() == pytest.approx(p.sum())  # the slot is as likely to be filled
    assert tilted[0] > p[0] and tilted[1] < p[1]
    assert np.array_equal(tilt(p, np.array([1.0, -1.0, 0.0]), focus=0), p)


def test_armor_protects_against_what_the_boss_deals(matchups):
    fire = matchups.armor_scores("Fire Demon", [1, 2, 3])
    assert fire.argmax() == 1  # as solid as piece 1, and much better against fire
    frost = matchups.armor_scores("Ice Witch", [1, 2, 3])
    assert frost.argmax() == 2  # the only one with real frost resistance


def test_rings(matchups):
    assert matchups.ring_protection(10, "fire") == pytest.approx(0.2)
    assert matchups.ring_protection(11, "frost") == 140
    assert matchups.ring_protection(10, "frost") == 0
    assert matchups.ring_scores("Ice Witch", [10, 11, 12]).argmax() == 1
    scores = matchups.ring_scores("Fire Demon", [10, 11, 12])
    assert scores[1] < min(scores[0], scores[2])  # frost does not help against fire


def test_infusions_hit_weaknesses(matchups):
    values = matchups.infusion_values("Fire Demon", 5, ["normal", "fire", "dark", "blood"])
    assert values.tolist() == pytest.approx([0.0, -0.5, 0.5, -1.0])  # blood: immune to bleed
    assert matchups.infusion_values("Fire Demon", 5, ["unknown"]).tolist() == [0.0]


def test_summary_and_unknown_boss(matchups):
    summary = matchups.summary("Fire Demon")
    assert summary["weak_to"] == ["dark"] and summary["resistant_to"] == ["fire"]
    assert summary["immune_to"] == ["bleed"] and summary["deals"] == ["physical", "fire"]
    with pytest.raises(KeyError, match="unknown boss"):
        matchups.boss("Nobody")
