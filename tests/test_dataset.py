import pandas as pd
from synthetic import WEAPONS

from ds3_build_advisor.data.catalog import STATS
from ds3_build_advisor.dataset import add_targets_and_features, clean, time_split

KNIGHT = {"vigor": 12, "attunement": 10, "endurance": 11, "vitality": 15, "strength": 13,
          "dexterity": 12, "intelligence": 9, "faith": 9, "luck": 7}  # fmt: skip

CATALOG = {
    "weapons": WEAPONS,
    "armor": pd.DataFrame({"armor_id": [2]}),
    "rings": pd.DataFrame({"ring_id": [13]}),
    "spells": pd.DataFrame({"spell_id": [1]}),
    "starting_classes": pd.DataFrame([{"starting_class": "Knight", "level": 9, **KNIGHT}]),
}


def build(build_id, **changes):
    row = {
        "id": build_id, "created_at": pd.Timestamp("2017-01-01", tz="UTC") + pd.Timedelta(
            days=build_id), "starting_class": "Knight", **KNIGHT, "level": 0, "hollowing": 0,
        "covenant": None, "two_hand": False, "rh1_id": 3.0, "rh1_infusion": "sharp",
        "title": "my pvp build", "description": "", "head_id": 2.0, "ring1_id": 13.0,
    }  # fmt: skip
    row["strength"] = 20  # leveled up: not an untouched class
    row.update(changes)
    return row


def run_clean(rows):
    frame = pd.DataFrame(rows)
    for column in ("rh2_id", "rh3_id", "lh1_id", "lh2_id", "lh3_id", "body_id", "arms_id",
                   "legs_id", "ring2_id", "ring3_id", "ring4_id",
                   *[f"spell{i}_id" for i in range(1, 11)]):  # fmt: skip
        frame[column] = frame.get(column, float("nan"))
    return clean(frame, CATALOG)


def removed(report, step):
    return next(s["removed"] for s in report if s["step"].startswith(step))


def test_cleaning_rules():
    rows = [
        build(1),
        build(1),  # duplicate id
        build(2, dexterity=5),  # below the Knight minimum (12)
        build(3, strength=13),  # untouched Knight: every stat at base
        build(4, rh1_id=float("nan")),  # no main weapon
        build(5, rh1_id=5.0),  # shield in the main hand
        build(6, ring1_id=999.0),  # unknown ring
        build(7),  # same content as build 1, created later
        build(8, strength=45),  # a second valid build
    ]
    kept, report = run_clean(rows)
    assert sorted(kept["id"]) == [1, 8]
    for step in ("duplicate build id", "impossible stats", "untouched", "right hand 1 empty",
                 "right hand 1 is a shield", "unknown item", "exact duplicate"):  # fmt: skip
        assert removed(report, step) == 1, step


def test_level_is_recomputed_from_stats():
    kept, _ = run_clean([build(1, level=3)])
    assert kept["level"].iloc[0] == sum({**KNIGHT, "strength": 20}.values()) - 89


def test_targets_tags_and_no_free_text():
    kept, _ = run_clean([build(1), build(2, rh1_id=4.0, rh1_infusion="normal",
                                         description="made to beat Midir")])  # fmt: skip
    out = add_targets_and_features(kept, CATALOG)
    assert out["target_weapon_id"].tolist() == [3, 4]
    assert out["target_infusion"].iloc[0] == "sharp"
    assert pd.isna(out["target_infusion"].iloc[1])  # talisman: not infusable, no target
    assert out["tags"].iloc[0] == ["pvp"]
    assert out["target_bosses"].tolist() == [[], ["Darkeater Midir"]]
    assert "title" not in out and "description" not in out


def test_time_split_orders_by_date():
    frame = pd.DataFrame({"created_at": pd.date_range("2016-01-01", periods=100, tz="UTC")})
    split, info = time_split(frame)
    assert (split["split"].value_counts() == pd.Series({"train": 80, "val": 10, "test": 10})).all()
    assert split.loc[split["split"] == "train", "created_at"].max() < split.loc[
        split["split"] == "test", "created_at"].min()  # fmt: skip
    assert list(STATS)  # sanity: stats constant importable
    assert info["n_test"] == 10
