import numpy as np
import pandas as pd

from ds3_build_advisor.features import (
    Encoder,
    bin_label,
    build_tokens,
    effective_strength,
    extract_tags,
    is_profile_token,
    meets_requirements,
    numeric_features,
)


def test_extract_tags_matches_whole_words_only():
    assert extract_tags("Dex PvP invader, very TANKY") == ["pvp", "invasion", "tank", "dexterity"]
    assert extract_tags("Pyromancer for co-op") == ["coop", "pyromancy"]
    # "strategy" contains "str", "interesting" contains "int": no tag
    assert extract_tags("an interesting strategy") == []
    assert extract_tags(None) == []


def test_style_vocabulary_has_no_weapon_or_infusion_words():
    from ds3_build_advisor.features import STYLE_TAGS

    vocabulary = " ".join(STYLE_TAGS.values())
    for word in ("sword", "katana", "spear", "axe", "sharp", "heavy", "refined", "lightning"):
        assert word not in vocabulary


def test_bin_label():
    edges = (10, 15, 20, 40)
    assert bin_label(5, edges) == "<10"
    assert bin_label(10, edges) == "10-14"
    assert bin_label(39, edges) == "20-39"
    assert bin_label(99, edges) == "40+"


def test_build_tokens_excludes_the_target_slot():
    build = {
        "starting_class": "Knight", "covenant": None, "two_hand": True, "level": 120,
        "vigor": 27, "attunement": 10, "endurance": 20, "vitality": 15, "strength": 40,
        "dexterity": 12, "intelligence": 9, "faith": 9, "luck": 7,
        "rh1_id": 75, "rh1_infusion": "heavy", "rh2_id": 11.0, "lh1_id": float("nan"),
        "ring1_id": 13, "head_id": 2, "spell1_id": None, "tags": ["pvp"],
    }  # fmt: skip
    tokens = build_tokens(build)
    assert "class=Knight" in tokens and "two_hand" in tokens and "tag=pvp" in tokens
    assert "strength=40-49" in tokens and "level=120-125" in tokens
    assert "rh=w11" in tokens and "ring=r13" in tokens and "armor=a2" in tokens
    assert not any("75" in t or "heavy" in t for t in tokens)  # the answer never leaks
    assert not any(t.startswith("lh=") or t.startswith("spell=") for t in tokens)


def test_profile_tokens():
    assert is_profile_token("class=Knight") and is_profile_token("strength=40-49")
    assert is_profile_token("tag=pvp") and is_profile_token("two_hand")
    assert not is_profile_token("ring=r13") and not is_profile_token("covenant=Blue")


def test_requirements_use_two_handed_strength(weapons):
    frame = pd.DataFrame({"strength": [27, 27], "dexterity": [10, 10], "intelligence": [10, 10],
                          "faith": [10, 10], "two_hand": [False, True]})  # fmt: skip
    ok = meets_requirements(frame, weapons)
    assert not ok[0, 0]  # 27 < 40 one-handed
    assert ok[1, 0]  # floor(27 * 1.5) = 40 two-handed


def test_bows_always_and_paired_weapons_never_get_the_two_handed_bonus():
    weapons = pd.DataFrame({
        "weapon_type": ["Bow", "Curved Sword", "Greatsword"],
        "dual_wield": [False, True, False],
        "req_strength": [18, 18, 18],
        "req_dexterity": [0, 0, 0], "req_intelligence": [0, 0, 0], "req_faith": [0, 0, 0],
    })  # fmt: skip
    frame = pd.DataFrame({"strength": [12, 12], "dexterity": [10, 10], "intelligence": [10, 10],
                          "faith": [10, 10], "two_hand": [False, True]})  # fmt: skip
    ok = meets_requirements(frame, weapons)
    assert ok[:, 0].all()  # bow: floor(12 * 1.5) = 18 even one-handed
    assert not ok[:, 1].any()  # twinblades: 12 < 18 even two-handed
    assert ok.tolist() == [[True, False, False], [True, False, True]]
    assert effective_strength([80], [True], weapons)[0, 2] == 99  # 120 is capped at 99


def test_numeric_features_are_scaled(builds):
    x = numeric_features(builds)
    assert x.shape == (len(builds), 12)
    assert x.min() >= 0 and x.max() <= 1


def test_encoder_vocabulary_and_targets(builds, weapons):
    encoder = Encoder(weapons, min_count=5).fit(builds)
    encoded = encoder.transform(builds)
    assert encoder.n_candidates == 4  # the shield is not a candidate
    assert encoded.tokens.shape == (len(builds), len(encoder.vocabulary))
    assert set(encoder.candidates.loc[encoded.y, "weapon_id"]) == {1, 2, 3}
    profile = encoded.keep_tokens(encoder.profile_mask())
    kept = [encoder.tokens[i] for i in np.unique(profile.tokens.indices)]
    assert kept and all(is_profile_token(t) for t in kept)
