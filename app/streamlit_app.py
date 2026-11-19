"""Streamlit demo of the DS3 Build Advisor.

uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from ds3_build_advisor.serving import (
        Advisor,
        BuildProfile,
        RecommendRequest,
        Stats,
        ValidationError,
    )  # fmt: skip
except ModuleNotFoundError:  # running from a plain checkout without installing the package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from ds3_build_advisor.serving import (
        Advisor,
        BuildProfile,
        RecommendRequest,
        Stats,
        ValidationError,
    )  # fmt: skip

STAT_LABELS = {
    "vigor": "Vigor", "attunement": "Attunement", "endurance": "Endurance",
    "vitality": "Vitality", "strength": "Strength", "dexterity": "Dexterity",
    "intelligence": "Intelligence", "faith": "Faith", "luck": "Luck",
}  # fmt: skip
REPO_URL = "https://github.com/shawskyy/Ds3-build-advisor"

st.set_page_config(page_title="DS3 Build Advisor", page_icon="⚔️", layout="wide")


@st.cache_resource
def load_advisor() -> Advisor:
    return Advisor()


advisor = load_advisor()
options = advisor.options()
classes = {c["starting_class"]: c for c in options["classes"]}

# ------------------------------------------------------------------ sidebar ---
with st.sidebar:
    st.header("Your character")
    starting_class = st.selectbox("Starting class", list(classes), index=0)
    base = classes[starting_class]
    stats = {}
    for stat, label in STAT_LABELS.items():
        # Keys include the class, so changing class resets sliders to its base values.
        stats[stat] = st.slider(label, min_value=int(base[stat]), max_value=99,
                                value=int(base[stat]), key=f"{starting_class}-{stat}")  # fmt: skip
    level = sum(stats.values()) - 89
    st.metric("Soul level", level)
    two_hand = st.checkbox("I two-hand my weapon (strength x1.5 for requirements)")
    style = st.multiselect("Play style (optional)", options["style_tags"])

    with st.expander("Equipment (optional)"):
        armor = st.multiselect("Armor", options["armor"], max_selections=4)
        rings = st.multiselect("Rings", options["rings"], max_selections=4)
        spells = st.multiselect("Spells", options["spells"], max_selections=10)
        other = st.multiselect("Other weapons / shields", options["weapons"], max_selections=5)

    st.header("Results")
    k = st.slider("Number of recommendations", 5, 20, 10)
    only_wieldable = st.checkbox("Only weapons I can wield", value=False)

# ------------------------------------------------------------------ main ---
st.title("⚔️ DS3 Build Advisor")
st.caption(
    "Main weapon recommendations for Dark Souls III, learned from about 250,000 real "
    f"player builds. [Source code and evaluation]({REPO_URL})"
)

profile = BuildProfile(
    starting_class=starting_class, stats=Stats(**stats), two_hand=two_hand, style=style,
    armor=armor, rings=rings, spells=spells, other_weapons=other,
)  # fmt: skip
try:
    recommendations = advisor.recommend(
        RecommendRequest(build=profile, k=k, only_wieldable=only_wieldable)
    )
except ValidationError as error:
    st.error(str(error))
    st.stop()

rows = []
for rank, r in enumerate(recommendations, start=1):
    if r.meets_requirements:
        requirement = "✅"
    else:
        requirement = "❌ needs " + ", ".join(f"+{v} {s[:3].upper()}" for s, v in r.missing.items())
    infusion = ", ".join(f"{i.infusion} ({i.probability:.0%})" for i in r.infusions) or "—"
    rows.append({"#": rank, "Weapon": r.name, "Type": r.weapon_type, "Match": 100 * r.score,
                 "Requirements": requirement, "Suggested infusions": infusion})  # fmt: skip

st.subheader("Recommended main weapons")
st.dataframe(
    pd.DataFrame(rows),
    hide_index=True,
    width="stretch",
    column_config={
        "Match": st.column_config.ProgressColumn(
            "Match",
            help="Model probability among all weapons",
            format="%.1f%%",
            min_value=0,
            max_value=max(r["Match"] for r in rows) if rows else 1,
        ),
    },  # fmt: skip
)
st.caption("Match = the model's probability that a player with this build uses the weapon.")

# ------------------------------------------------------------------ explorer ---
st.subheader("Weapon explorer: similar by stats vs similar by usage")
names = {r.name: r.weapon_id for r in recommendations}
choices = list(names) + [n for n in options["weapons"] if n not in names]
picked = st.selectbox("Weapon", choices, index=0)
weapon_id = names.get(picked) or advisor.item_ids["weapons"][picked]
left, right = st.columns(2)
for column, space, title, help_text in (
    (left, "stats", "By in-game stats", "Closest weight, requirements, damage and scaling."),
    (right, "usage", "By player usage", "Weapons that players with similar builds pick."),
):
    with column:
        st.markdown(f"**{title}**")
        st.caption(help_text)
        try:
            similar = advisor.similar_weapons(weapon_id, space, k=8)
        except ValidationError:
            similar = []
        if similar:
            st.dataframe(pd.DataFrame(similar)[["name", "weapon_type", "similarity"]],
                         hide_index=True, width="stretch")  # fmt: skip
        else:
            st.info("Not enough builds use this weapon to learn its usage profile.")

meta = advisor.metadata
with st.expander("About the model"):
    full, prof = meta["test_metrics"]["full"], meta["test_metrics"]["profile"]
    st.markdown(
        f"**{meta['model']}**, trained on {meta['data']['n_train'] + meta['data']['n_val']:,} "
        f"builds and tested on the {meta['data']['n_test']:,} most recent ones.\n\n"
        f"- Full build known: the real main weapon is in the top 10 for "
        f"**{full['recall@10']:.0%}** of test builds.\n"
        f"- Only class, stats and style known (like here without equipment): "
        f"**{prof['recall@10']:.0%}**.\n\n"
        "Data: public builds from the MugenMonkey planner; author names are never stored."
    )
