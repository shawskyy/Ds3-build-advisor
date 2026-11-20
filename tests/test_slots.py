import numpy as np
import pandas as pd
from synthetic import FULL_CATALOG, make_full_builds

from ds3_build_advisor.slots import FAMILIES, FAMILY_INDEX, SlotEncoder, SlotVocabulary


def test_family_candidates_follow_the_slot_rules():
    vocab = SlotVocabulary(FULL_CATALOG)
    assert vocab.candidates["right1"] == [1, 2, 3, 4]  # no shield as main weapon
    assert vocab.candidates["left1"] == [1, 2, 3, 4, 5]
    assert vocab.candidates["head"] == [20, 21] and vocab.candidates["body"] == [22, 23]
    assert vocab.candidates["ring"] == [7, 8, 13, 14]
    assert vocab.size["right1"] == 5 and vocab.end("right1") == 4  # 4 weapons + END
    assert vocab.offset["right2"] == 5
    assert vocab.n_outputs == sum(vocab.size.values())
    assert vocab.token("left1", 5) == "left1=w5" and vocab.token("ring", 13) == "ring=r13"


def test_transform_lists_each_item_once_and_skips_unknown_ones():
    frame = make_full_builds(3).iloc[:1].copy()
    frame["rh2_id"] = 999.0  # not in the catalog
    frame["ring3_id"] = frame["ring1_id"]  # duplicate ring
    encoder = SlotEncoder(FULL_CATALOG, min_count=1).fit(frame)
    data = encoder.transform(frame)
    families = [FAMILIES[f].name for f in data.entry_family]
    assert "right2" not in families
    assert families.count("ring") == 1 + int(pd.notna(frame["ring2_id"].iloc[0]))
    assert data.entry_build.tolist() == [0] * len(families)
    right1 = data.entry_local[data.entry_family == FAMILY_INDEX["right1"]]
    assert encoder.vocab.candidates["right1"][right1[0]] == frame["rh1_id"].iloc[0]


def test_profile_tokens_never_contain_items():
    frame = make_full_builds(200)
    encoder = SlotEncoder(FULL_CATALOG, min_count=1).fit(frame)
    assert encoder.profile_vocabulary
    assert not any(
        t.startswith(("ring=", "armor=", "lh=", "rh=", "spell="))
        for t in encoder.profile_vocabulary
    )
    data = encoder.transform(frame)
    assert data.profile.shape == (200, encoder.n_profile)
    assert encoder.n_inputs == encoder.n_profile + encoder.vocab.n_outputs + len(FAMILIES)
    assert encoder.unknown_token("ring") == encoder.unknown_offset + FAMILY_INDEX["ring"]
    outputs = data.entry_output(encoder.vocab)
    assert outputs.max() < encoder.vocab.n_outputs
    hammer = frame["rh1_id"].to_numpy() == 1
    heavy_helm = encoder.vocab.offset["head"] + encoder.vocab.local["head"][20]
    has_helm = np.zeros(200, bool)
    has_helm[data.entry_build[outputs == heavy_helm]] = True
    assert (has_helm == hammer).all()
