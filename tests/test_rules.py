import pandas as pd
import pytest

from ds3_build_advisor.rules import GameRules, Loadout, attunement_slots, equip_load

CATALOG = {
    "weapons": pd.DataFrame({"weapon_id": [1, 2], "name": ["Claymore", "Talisman"],
                             "weight": [9.0, 0.5]}),
    "armor": pd.DataFrame({"armor_id": [10, 11, 12], "name": ["Helm", "Armor", "Crown"],
                           "weight": [4.0, 10.0, 1.0], "armor_type": ["Head", "Body", "Head"]}),
    "rings": pd.DataFrame({"ring_id": [13, 14, 56], "weight": [1.5, 1.5, 0.8],
                           "name": ["Havel's Ring", "Havel's Ring", "Darkmoon Ring"]}),
    "spells": pd.DataFrame({"spell_id": [1, 2], "slots": [1, 2]}),
    "effects": pd.DataFrame([
        {"kind": "ring", "item_id": 13, "alters": "equip", "method": "multiply", "value": 1.15},
        {"kind": "ring", "item_id": 14, "alters": "equip", "method": "multiply", "value": 1.17},
        {"kind": "ring", "item_id": 56, "alters": "slots", "method": "add", "value": 2.0},
        {"kind": "armor", "item_id": 12, "alters": "slots", "method": "add", "value": 1.0},
        {"kind": "armor", "item_id": 11, "alters": "slots", "method": "add", "value": 5.0},
        {"kind": "ring", "item_id": 56, "alters": "", "method": "", "value": 0.0},
    ]),
}  # fmt: skip


@pytest.fixture
def rules():
    return GameRules(CATALOG)


@pytest.mark.parametrize(
    ("attunement", "slots"),
    [(9, 0), (10, 1), (13, 1), (14, 2), (23, 3), (24, 4), (30, 5), (59, 7), (80, 9), (99, 10)],
)
def test_attunement_slot_thresholds(attunement, slots):
    assert attunement_slots(attunement) == slots


def test_equip_load_is_vitality_plus_40_times_ring_effects():
    assert equip_load(15) == 55
    assert equip_load(15, [("equip", "multiply", 1.15)]) == pytest.approx(63.25)


def test_weight_and_burden(rules):
    loadout = Loadout(weapons=[1, 2], armor={"head": 10, "body": 11}, rings=[56])
    assert rules.weight(loadout) == pytest.approx(9 + 0.5 + 4 + 10 + 0.8)
    assert rules.burden(loadout, vitality=20) == pytest.approx(24.3 / 60)


def test_havels_ring_raises_the_equip_load_once_per_name(rules):
    one = Loadout(rings=[13])
    both = Loadout(rings=[13, 14])  # Havel's Ring and Havel's Ring+1 share a name
    assert rules.active_effects(one) == [("equip", "multiply", 1.15)]
    assert rules.active_effects(both) == [("equip", "multiply", 1.15)]
    assert rules.ring_conflicts(one, 14) and not rules.ring_conflicts(one, 56)


def test_attunement_slots_count_rings_and_the_head_piece_only(rules):
    loadout = Loadout(armor={"head": 12, "body": 11}, rings=[56], spells=[1, 2])
    # 30 attunement = 5 slots, +2 Darkmoon Ring, +1 head piece; the body piece is ignored.
    assert rules.free_attunement_slots(loadout, attunement=30) == 5 + 2 + 1 - (1 + 2)
