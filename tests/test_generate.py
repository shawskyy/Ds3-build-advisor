import numpy as np
import pandas as pd
import pytest
from synthetic import FULL_CATALOG, make_full_builds

from ds3_build_advisor.features import build_tokens, is_profile_token, numeric_features
from ds3_build_advisor.generate import (
    BuildGenerator,
    armor_summary,
    choose_armor_beam,
    compare_with_real,
)
from ds3_build_advisor.models.completion import BuildCompleter
from ds3_build_advisor.slots import SlotEncoder

STRONG = {"vigor": 30, "attunement": 10, "endurance": 30, "vitality": 30, "strength": 55,
          "dexterity": 12, "intelligence": 10, "faith": 10, "luck": 10}  # fmt: skip
CASTER = {**STRONG, "strength": 20, "dexterity": 35, "faith": 50, "attunement": 20}


@pytest.fixture(scope="module")
def generator():
    builds = make_full_builds(3000)
    encoder = SlotEncoder(FULL_CATALOG, min_count=1).fit(builds)
    model = BuildCompleter(dim=16, hidden=32, max_epochs=40, batch_size=256).fit(
        encoder.transform(builds), encoder
    )
    return BuildGenerator(model.weights, encoder.metadata(), FULL_CATALOG)


def profile(stats, two_hand=False):
    row = {**stats, "starting_class": "Knight", "two_hand": two_hand, "covenant": None,
           "hollowing": 0, "level": sum(stats.values()) - 89, "tags": []}  # fmt: skip
    tokens = [t for t in build_tokens(row) if is_profile_token(t)]
    return tokens, numeric_features(pd.DataFrame([row]))[0]


def items(build, family):
    return [c.item_id for c in build.choices if c.family == family and c.item_id is not None]


def test_a_strength_build_gets_the_hammer_and_heavy_armor(generator):
    build = generator.complete(*profile(STRONG), stats=STRONG)
    assert items(build, "right1") == [1]  # Great Hammer
    assert items(build, "head") == [20] and items(build, "body") == [22]
    assert 13 in items(build, "ring") or 14 in items(build, "ring")  # Havel's
    assert build.burden <= 0.70 + 1e-9


def test_rules_are_never_broken(generator):
    for stats in (STRONG, CASTER, {**CASTER, "attunement": 9}, {**STRONG, "vitality": 5}):
        build = generator.complete(*profile(stats), stats=stats)
        rings = items(build, "ring")
        names = [FULL_CATALOG["rings"].set_index("ring_id").loc[r, "name"] for r in rings]
        assert len(names) == len(set(names))  # never Havel's Ring and Havel's Ring+1
        assert build.attunement_used <= build.attunement_slots
        main = FULL_CATALOG["weapons"].set_index("weapon_id").loc[items(build, "right1")[0]]
        assert stats["strength"] >= main["req_strength"]
        assert stats["dexterity"] >= main["req_dexterity"]
    no_slots = {**CASTER, "attunement": 9}
    assert items(generator.complete(*profile(no_slots), stats=no_slots), "spell") == []


def test_a_caster_gets_a_talisman_and_a_miracle(generator):
    build = generator.complete(*profile(CASTER), stats=CASTER)
    assert items(build, "right1") == [2]  # dexterity 35: the katana
    assert items(build, "left1") == [4] and items(build, "spell") == [1]


def test_a_tight_weight_limit_leaves_out_heavy_armor(generator):
    build = generator.complete(*profile(STRONG), stats=STRONG, limit=0.30)
    assert 22 not in items(build, "body")  # 15 kg of armor no longer fits
    assert build.burden <= 0.30 + 1e-9


def test_locked_items_are_kept(generator):
    build = generator.complete(*profile(STRONG), stats=STRONG, locked={"left1": [5]})
    locked = [c for c in build.choices if c.locked]
    assert [(c.family, c.item_id) for c in locked] == [("left1", 5)]
    assert items(build, "left1") == [5]


def test_armor_chosen_last_is_not_mistaken_for_a_naked_build():
    """Regression: once weapons and rings were chosen, the missing armor tokens used to
    look like "this build wears no armor" and armor was left empty."""
    builds = make_full_builds(3000, naked=0.1)  # 10% of the builds wear no armor at all
    encoder = SlotEncoder(FULL_CATALOG, min_count=1).fit(builds)
    model = BuildCompleter(dim=16, hidden=32, max_epochs=40, batch_size=256).fit(
        encoder.transform(builds), encoder
    )
    generator = BuildGenerator(model.weights, encoder.metadata(), FULL_CATALOG)
    sample = builds.sample(60, random_state=0)
    worn = 0
    for row in sample.to_dict("records"):
        stats = {s: int(row[s]) for s in STRONG}
        build = generator.complete(*profile(stats, row["two_hand"]), stats=stats,
                                   two_hand=row["two_hand"])  # fmt: skip
        worn += bool(items(build, "body"))
    assert worn / len(sample) >= 0.8  # real builds: 90%


def test_generated_builds_look_like_real_ones(generator):
    real = make_full_builds(400, seed=5)
    report = compare_with_real(generator, real, n=120)
    families = report["families"]
    assert families["right1"]["filled_generated"] == 1.0
    assert families["right1"]["player_item_share"] > 0.9  # the rule-based main weapon
    # The off-hand and the chest follow the build: same fill rate as the real builds.
    for family in ("left1", "body"):
        assert abs(families[family]["filled_generated"] - families[family]["filled_real"]) < 0.1
    # Legs are missing at random in 10% of real builds; greedy choices always add them.
    assert families["legs"]["filled_generated"] == 1.0 > families["legs"]["filled_real"]
    assert abs(families["spell"]["items_generated"] - families["spell"]["items_real"]) < 0.1
    assert report["burden_generated"]["at_most_70"] == 1.0


def test_armor_is_chosen_as_a_set(generator, monkeypatch):
    """Regression: chosen one piece at a time, the likeliest chest used up the weight budget
    and the head got an odd piece that no one wears with it. Chosen together, the pieces
    form the set that fits.

    The armor probabilities are fixed here, so that the test checks the search itself: 60%
    of the players wear Heavy Armor, always with the Heavy Helm; 40% the Robe, always with
    the Hood. At 40% burden the Heavy Armor fits next to the hammer, the heavy set does not.
    """
    network = generator._family_probabilities

    def known_sets(token_lists, numeric, family):
        if family not in ("head", "body"):
            return network(token_lists, numeric, family)
        rows = []
        for tokens in token_lists:
            p = np.full(len(generator.candidates[family]) + 1, 1e-6)  # + END
            if family == "body":
                chances = {22: 0.6, 23: 0.4}
            else:
                heavy = generator._token("body", 22) in tokens
                chances = {20: 0.99, 21: 0.01} if heavy else {20: 0.01, 21: 0.99}
            for item, chance in chances.items():
                p[generator.local[family][item]] = chance
            rows.append(p / p.sum())
        return np.array(rows)

    monkeypatch.setattr(generator, "_family_probabilities", known_sets)
    tokens, numeric = profile(STRONG)

    def armor(beam: int) -> tuple[list[int], list[int]]:
        monkeypatch.setattr(generator, "armor_beam", beam)
        build = generator.complete(tokens, numeric, stats=STRONG, limit=0.40)
        assert items(build, "right1") == [1] and build.burden <= 0.40 + 1e-9
        return items(build, "body"), items(build, "head")

    assert armor(1) == ([22], [21])  # one at a time: Heavy Armor with a Hood (1%)
    assert armor(4) == ([23], [21])  # together: the Robe and its Hood


def test_armor_summary():
    sets = {1: "Knight Set", 2: "Knight Set", 3: "Knight Set", 4: "Knight Set", 5: "Thief Set"}
    knight = {"head": 1, "body": 2, "arms": 3, "legs": 4}
    report = armor_summary(
        [knight, {**knight, "legs": 5}, {**knight, "legs": 6}, {"body": 2}], sets
    )
    # Mixed sets, a piece outside any set and a lone chest are not complete sets.
    assert report == {"all_four": 0.75, "one_set": 0.25, "distinct_chests": 1}


def test_the_armor_beam_is_chosen_on_held_out_builds(generator):
    held_out = make_full_builds(300, seed=9)
    search = choose_armor_beam(generator, held_out, widths=(1, 4), n=60)
    assert set(search["widths"]) == {"1", "4"} and search["chosen"] in search["tied"]
    assert set(search["widths"]["4"]) == {"all_four", "one_set", "distinct_chests",
                                          "unlikely_piece", "player_piece", "pieces"}  # fmt: skip
    # Among the widths tied on the player's own pieces, the fewest odd pieces wins.
    odd = {w: search["widths"][str(w)]["unlikely_piece"] for w in search["tied"]}
    assert odd[search["chosen"]] == min(odd.values())
    assert generator.armor_beam == 4  # the generator's own width is left as it was
    # Training stores the chosen width with the model; the generator reads it back.
    encoder = SlotEncoder(FULL_CATALOG, min_count=1).fit(make_full_builds(3000))  # as above
    metadata = {**encoder.metadata(), "armor_beam": 2}
    assert BuildGenerator(generator.weights, metadata, FULL_CATALOG).armor_beam == 2


def test_casters_still_get_spells_when_some_leave_their_list_blank():
    """Regression: with 3 spells per caster and 15% of blank lists, "no spell chosen yet"
    used to look like "this caster uses no spells" and spells were left out."""
    builds = make_full_builds(3000, many_spells=True, blank_spells=0.15)
    encoder = SlotEncoder(FULL_CATALOG, min_count=1).fit(builds)
    model = BuildCompleter(dim=16, hidden=32, max_epochs=40, batch_size=256).fit(
        encoder.transform(builds), encoder
    )
    generator = BuildGenerator(model.weights, encoder.metadata(), FULL_CATALOG)
    casters = builds[(builds["faith"] >= 40) & (builds["attunement"] >= 18)].head(40)
    with_spells = 0
    for row in casters.to_dict("records"):
        stats = {s: int(row[s]) for s in STRONG}
        build = generator.complete(*profile(stats, row["two_hand"]), stats=stats,
                                   two_hand=row["two_hand"])  # fmt: skip
        with_spells += bool(items(build, "spell"))
    assert with_spells / len(casters) >= 0.8  # real casters: 85% list their spells


def test_a_boss_pulls_armor_toward_protection_from_its_damage(generator, monkeypatch):
    """Old Demon King deals fire. With fixed probabilities (70% of players wear the Robe,
    30% the Heavy Armor, each with its own helm), a focus of 1 is enough to prefer the
    Heavy Armor (fire 12 vs 2) and its helm; without a focus, nothing changes."""
    network = generator._family_probabilities

    def fixed(token_lists, numeric, family):
        p = network(token_lists, numeric, family)
        if family in ("head", "body"):
            p = np.full_like(p, 1e-6)
            for row, tokens in enumerate(token_lists):
                if family == "body":
                    chances = {22: 0.3, 23: 0.7}
                else:
                    heavy = generator._token("body", 22) in tokens
                    chances = {20: 0.99, 21: 0.01} if heavy else {20: 0.01, 21: 0.99}
                for item, chance in chances.items():
                    p[row, generator.local[family][item]] = chance
            p /= p.sum(axis=1, keepdims=True)
        return p

    monkeypatch.setattr(generator, "_family_probabilities", fixed)
    tokens, numeric = profile(CASTER)
    plain = generator.complete(tokens, numeric, stats=CASTER)
    assert items(plain, "body") == [23] and items(plain, "head") == [21]
    ignored = generator.complete(tokens, numeric, stats=CASTER, boss="Old Demon King",
                                 boss_focus=0)  # fmt: skip
    assert [c.item_id for c in ignored.choices] == [c.item_id for c in plain.choices]
    boss = generator.complete(tokens, numeric, stats=CASTER, boss="Old Demon King",
                              boss_focus=1)  # fmt: skip
    assert items(boss, "body") == [22] and items(boss, "head") == [20]
    assert boss.burden <= 0.70 + 1e-9
    assert items(boss, "right1") == items(plain, "right1")  # the weapons are not affected


def test_the_boss_tilt_keeps_the_chance_of_an_empty_slot(generator):
    tokens = [generator.profile_index[t] for t in profile(STRONG)[0]
              if t in generator.profile_index] + list(generator.unknown.values())  # fmt: skip
    numeric = profile(STRONG)[1]
    plain = generator._family_probabilities([tokens], numeric, "head")
    scores = generator.boss_scores("Old Demon King")["head"]
    tilted = generator._tilt(plain, (scores, 2.0))[0]
    plain = plain[0]
    assert tilted[-1] == pytest.approx(plain[-1]) and tilted.sum() == pytest.approx(1)
    best = int(np.argmax(scores))  # the helm with the most fire absorption gains
    assert tilted[best] > plain[best]


def test_a_boss_never_empties_a_slot_that_would_be_filled():
    """Regression: the tilt piled up on rings the rules forbid (Ring of Steel Protection+1
    and +2 once +3 is worn), and "no more rings" won: three rings instead of four. Uses the
    trained artifacts, where it happened."""
    import json

    from ds3_build_advisor.config import PROJECT_ROOT

    artifacts = PROJECT_ROOT / "artifacts"
    catalog = {p.stem: pd.read_parquet(p) for p in (artifacts / "catalog").glob("*.parquet")}
    with np.load(artifacts / "build_model.npz") as w:
        weights = {k: w[k] for k in w.files}
    metadata = json.loads((artifacts / "build_metadata.json").read_text(encoding="utf-8"))
    real = BuildGenerator(weights, metadata, catalog)
    stats = {"vigor": 40, "attunement": 12, "endurance": 35, "vitality": 20, "strength": 15,
             "dexterity": 40, "intelligence": 10, "faith": 8, "luck": 9}  # fmt: skip
    row = {**stats, "starting_class": "Mercenary", "two_hand": False, "covenant": None,
           "hollowing": 0, "level": sum(stats.values()) - 89, "tags": []}  # fmt: skip
    tokens = [t for t in build_tokens(row) if is_profile_token(t)]
    numeric = numeric_features(pd.DataFrame([row]))[0]
    plain = real.complete(tokens, numeric, stats)
    for boss in ("Yhorm the Giant", "Old Demon King", "Sister Friede"):
        build = real.complete(tokens, numeric, stats, boss=boss, boss_focus=1.0)
        for family in ("ring", "head", "body", "arms", "legs"):
            assert len(items(build, family)) == len(items(plain, family)), (boss, family)
