"""Streamlit demo of the DS3 Build Advisor.

uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from ds3_build_advisor.boss import BOSS_FOCUS
    from ds3_build_advisor.serving import (
        Advisor,
        BuildProfile,
        FullBuildRequest,
        RecommendRequest,
        Stats,
        ValidationError,
    )  # fmt: skip
except ModuleNotFoundError:  # running from a plain checkout without installing the package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from ds3_build_advisor.boss import BOSS_FOCUS
    from ds3_build_advisor.serving import (
        Advisor,
        BuildProfile,
        FullBuildRequest,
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
SLOT_LABELS = {  # in reading order
    "right1": "Right hand (main)", "left1": "Left hand", "right2": "Right hand 2",
    "left2": "Left hand 2", "head": "Head", "body": "Chest", "arms": "Hands", "legs": "Legs",
    "ring": "Ring", "spell": "Spell",
}  # fmt: skip
BUILD_GROUPS = {
    "Weapons": ("right1", "left1", "right2", "left2"),
    "Armor": ("head", "body", "arms", "legs"),
    "Rings": ("ring",),
    "Spells": ("spell",),
}
EMPTY_GROUPS = {
    "Weapons": "No weapons.",
    "Armor": "No armor: the model leaves it out, or nothing fits under the weight limit.",
    "Rings": "No rings.",
    "Spells": "No spells: this build does not cast (or has no attunement slot).",
}
TABLE_ROW_PX = 35  # height of a Streamlit table row, to size tables without a scroll bar
LET_MODEL_CHOOSE = "Let the model choose"
NO_BOSS = "No particular boss"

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

    with st.expander("Items you already use (optional)"):
        st.caption(
            "Leave these empty and the model picks everything from your class, stats and "
            "style. Anything you add is kept in the full build (🔒) and refines the "
            "main-weapon ranking."
        )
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
    "Weapon and full-build recommendations for Dark Souls III, learned from about 250,000 "
    f"real player builds. [Source code and evaluation]({REPO_URL})"
)
weapon_tab, build_tab, explorer_tab = st.tabs(["Main weapon", "Full build", "Weapon explorer"])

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

with weapon_tab:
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

# ------------------------------------------------------------------ full build ---
with build_tab:
    if advisor.generator is None:
        st.info("The full-build model is not available in these artifacts.")
    else:
        st.subheader("A complete build for this character")
        st.caption(
            "The model picks every item from your class, stats and style: weapons first, then "
            "rings and spells, then the armor that fits the weight left. Each choice is made "
            "by a second network that sees everything chosen so far, and respects the game's "
            "rules: stat requirements, equip load, attunement slots, one copy of each ring. "
            "Items added in the sidebar are kept (🔒)."
        )
        left, right = st.columns(2)
        main_choice = left.selectbox(
            "Main weapon", [LET_MODEL_CHOOSE] + [r.name for r in recommendations]
        )
        limit = right.slider("Max equip burden (%)", 30, 100, 70,
                             help="70% keeps a medium roll; the planner's armor optimizer "
                             "uses 70% by default.")  # fmt: skip
        weapons = {} if main_choice == LET_MODEL_CHOOSE else {"right1": main_choice}
        left, right = st.columns(2)
        boss_choice = left.selectbox(
            "Prepare for a boss (optional)", [NO_BOSS] + options["bosses"],
            help="Armor and rings lean toward protection against the boss's damage, and the "
            "main weapon's infusion toward what it is weak to.",
        )  # fmt: skip
        boss = None if boss_choice == NO_BOSS else boss_choice
        focus = right.slider(
            "Boss focus", 0.0, 5.0, BOSS_FOCUS, 0.5, disabled=boss is None,
            help="How much the boss matters. An item one standard deviation better against "
            "the boss gets its odds multiplied by e^focus (0: ignore the boss).",
        )  # fmt: skip
        try:
            build = advisor.complete_build(
                FullBuildRequest(
                    build=profile,
                    weapons=weapons,
                    burden_limit=limit / 100,
                    boss=boss,
                    boss_focus=focus,
                )  # fmt: skip
            )
        except ValidationError as error:
            st.error(str(error))
        else:
            a, b, c = st.columns(3)
            a.metric("Equip burden", f"{build.burden:.0%}")
            b.metric("Weight / equip load", f"{build.weight:.1f} / {build.equip_load:.1f}")
            c.metric("Attunement slots used", f"{build.attunement_used} / {build.attunement_slots}")
            if build.boss is not None:
                b = build.boss
                facts = [f"**Deals:** {', '.join(b.deals)}"] + [
                    f"**{label}:** {', '.join(kinds)}"
                    for label, kinds in (("Weak to", b.weak_to), ("Resists", b.resistant_to),
                                         ("Immune to", b.immune_to)) if kinds
                ]  # fmt: skip
                st.info(f"{b.name} · " + " · ".join(facts))
                st.caption(f"Boss data: [Dark Souls Wiki]({b.page}) (CC BY-SA 3.0).")
            # Shown in reading order (the items come in the order they were chosen), one
            # table per group, each tall enough that no row hides behind a scroll bar.
            position = {slot: i for i, slot in enumerate(SLOT_LABELS)}
            items = sorted(build.items, key=lambda item: position[item.slot])
            for title, slots in BUILD_GROUPS.items():
                group = [item for item in items if item.slot in slots]
                st.markdown(f"**{title}**")
                if not any(item.name for item in group):
                    st.caption(EMPTY_GROUPS[title])
                    continue
                build_rows = []
                for item in group:
                    detail = item.item_type or ""
                    if item.infusions:
                        detail += f" · {item.infusions[0].infusion}"
                    build_rows.append({
                        "Slot": SLOT_LABELS[item.slot],
                        "Item": ("🔒 " if item.locked else "") + (item.name or "— (empty)"),
                        "Type": detail,
                        "Confidence": 100 * item.probability,
                        "Alternatives": ", ".join(item.alternatives) or "—",
                    })  # fmt: skip
                st.dataframe(
                    pd.DataFrame(build_rows),
                    hide_index=True,
                    width="stretch",
                    height=TABLE_ROW_PX * (len(build_rows) + 1) + 3,
                    column_config={
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence",
                            help="The model's probability for this choice",
                            format="%.0f%%",
                            min_value=0,
                            max_value=100,
                        ),
                    },  # fmt: skip
                )

# ------------------------------------------------------------------ explorer ---
with explorer_tab:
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
with st.expander("About the models"):
    full, prof = meta["test_metrics"]["full"], meta["test_metrics"]["profile"]
    text = (
        f"**Main weapon: {meta['model']}**, trained on "
        f"{meta['data']['n_train'] + meta['data']['n_val']:,} builds and tested on the "
        f"{meta['data']['n_test']:,} most recent ones.\n\n"
        f"- Full build known: the real main weapon is in the top 10 for "
        f"**{full['recall@10']:.0%}** of test builds.\n"
        f"- Only class, stats and style known (like here without equipment): "
        f"**{prof['recall@10']:.0%}**.\n\n"
    )
    build_metrics = getattr(advisor, "build_metadata", {}).get("test_metrics", {})
    if "full" in build_metrics:
        text += (
            "**Full build: a second network**, tested on the same builds by hiding one item "
            "of a slot and checking whether it comes back in the top 10 for that slot: "
            f"**{build_metrics['full']['mean']['recall@10']:.0%}** on average over the "
            "slots with the rest of the build known, "
            f"**{build_metrics['profile']['mean']['recall@10']:.0%}** from the profile only."
            "\n\n"
        )
    st.markdown(
        text + "Data: public builds from the MugenMonkey planner; author names are never stored."
    )
