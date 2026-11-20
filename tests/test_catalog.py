import json

import pytest

from ds3_build_advisor.data.catalog import INFUSIONS, build_catalog, decode_infusion_stats


def make_weapon(**overrides):
    """A weapon row as it appears in the bundle, with packed 80-value arrays."""
    damage = [0.0] * 80
    damage[0] = 100.0  # normal physical
    damage[10 + 3] = 40.0  # sharp lightning   (infusion 2 * 5 types + type 3)
    damage[10] = 90.0  # sharp physical
    coefficients = [0.0] * 80
    coefficients[0] = 56.0  # normal strength
    coefficients[2 * 4 + 1] = 75.0  # sharp dexterity  (infusion 2 * 4 stats + stat 1)
    coefficients[64 + 2] = 12.0  # sharp intelligence (int block starts at 64)
    weapon = {
        "id": 75,
        "name": "Claymore",
        "weapon_type": "Greatsword",
        "weight": 9,
        "bleed": 0,
        "poison": 0,
        "frost": 0,
        "strength_req": 16,
        "dex_req": 13,
        "intelligence_req": 0,
        "faith_req": 0,
        "physical_def": 0,
        "magic_def": 0,
        "fire_def": 0,
        "lightning_def": 0,
        "dark_def": 0,
        "infusable": True,
        "dual_wield": False,
        "base_damage": json.dumps(damage),
        "scaling_coefficients": json.dumps(coefficients),
        "stat_funcs": json.dumps([0] * 80),
    }
    weapon.update(overrides)
    return weapon


def test_infusion_order_matches_bundle():
    assert len(INFUSIONS) == 16
    assert INFUSIONS[:3] == ("normal", "heavy", "sharp")


def test_decode_keeps_only_existing_infusions():
    rows = decode_infusion_stats(make_weapon())
    assert [row["infusion"] for row in rows] == ["normal", "sharp"]


def test_decode_reads_the_right_positions():
    normal, sharp = decode_infusion_stats(make_weapon())
    assert normal["dmg_physical"] == 100.0
    assert normal["scl_strength"] == pytest.approx(0.56)
    assert sharp["dmg_physical"] == 90.0
    assert sharp["dmg_lightning"] == 40.0
    assert sharp["scl_dexterity"] == pytest.approx(0.75)
    assert sharp["scl_intelligence"] == pytest.approx(0.12)


def _bundle(weapon_rows, ring_rows):
    weapon_header = list(make_weapon().keys()) + ["effects"]
    return (
        f"DarkSouls3.Equipment.Ds3Weapon={json.dumps([weapon_header, *weapon_rows])},"
        'DarkSouls3.Equipment.Ds3Armor=[["id","name","armor_type","effects"],[2,"Hood","Head"]],'
        f"DarkSouls3.Equipment.Ds3Ring={json.dumps([['id', 'name', 'rank', 'weight', 'effects'], *ring_rows])},"  # noqa: E501
        'DarkSouls3.Equipment.Ds3Spell=[["id","name"],[1,"Soul Arrow"]];'
        'window.ds3StartingClasses={schema:["level","strength","vigor","dexterity","attunement",'
        '"intelligence","endurance","faith","vitality","luck"],Knight:[9,13,12,12,10,9,11,9,15,7]};'
    )


def test_build_catalog_tables():
    weapon = list(make_weapon().values())  # no effects column: it is optional
    havel = {"alters": "equip", "alter_value": 1.15, "alter_method": "multiply",
             "description": "Increases max equip load by 15%"}  # fmt: skip
    rings = [[13, "Havel's Ring", 0, 1.5, [havel]], [14, "Havel's Ring", 1, 1.5, []]]
    tables = build_catalog(_bundle([weapon], rings))

    assert set(tables) == {
        "weapons", "weapon_infusions", "armor", "rings", "spells", "effects", "starting_classes"
    }  # fmt: skip
    effect = tables["effects"].iloc[0]
    assert (effect["kind"], effect["item_id"], effect["alters"]) == ("ring", 13, "equip")
    assert (effect["method"], effect["value"]) == ("multiply", 1.15)
    assert len(tables["effects"]) == 1
    knight = tables["starting_classes"].iloc[0]
    assert knight["starting_class"] == "Knight"
    assert (knight["level"], knight["vitality"], knight["luck"]) == (9, 15, 7)
    weapons = tables["weapons"]
    assert weapons.loc[0, "name"] == "Claymore"
    assert weapons.loc[0, "req_strength"] == 16
    assert weapons.loc[0, "effects"] == ""
    assert len(tables["weapon_infusions"]) == 2
    assert list(tables["rings"]["display_name"]) == ["Havel's Ring", "Havel's Ring+1"]
