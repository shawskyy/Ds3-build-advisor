import pandas as pd
import pytest
from synthetic import FULL_CATALOG, make_full_builds

from ds3_build_advisor.features import build_tokens, is_profile_token, numeric_features
from ds3_build_advisor.generate import BuildGenerator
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
