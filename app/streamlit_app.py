"""Streamlit demo of the DS3 Build Advisor.

uv run streamlit run app/streamlit_app.py

The look (palette, fonts, components) lives in `components.py` and
`.streamlit/config.toml`.
"""

from __future__ import annotations

import sys
from pathlib import Path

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import components as ui  # noqa: E402  (next to this file)

STAT_LABELS = {
    "vigor": "Vigor", "attunement": "Attunement", "endurance": "Endurance",
    "vitality": "Vitality", "strength": "Strength", "dexterity": "Dexterity",
    "intelligence": "Intelligence", "faith": "Faith", "luck": "Luck",
}  # fmt: skip
REPO_URL = "https://github.com/shawskyy/Ds3-build-advisor"
SLOT_LABELS = {
    "right1": "Right hand 1 · main", "left1": "Left hand 1", "right2": "Right hand 2",
    "left2": "Left hand 2", "head": "Head", "body": "Chest", "arms": "Hands", "legs": "Legs",
    "ring": "Ring", "spell": "Spell",
}  # fmt: skip
EQUIPMENT = {
    "Weapons": ("right1", "left1", "right2", "left2"),
    "Armor": ("head", "body", "arms", "legs"),
    "Rings": ("ring",),
}
LET_MODEL_CHOOSE = "Let the model choose"
NO_BOSS = "No particular boss"

st.set_page_config(page_title="DS3 Build Advisor", page_icon=":material/swords:", layout="wide")
# The entrance animation (rows, tiles and bars appearing in turn) is added to the first
# run of a session only; later runs, after each change in the sidebar, skip it.
first_view = not st.session_state.get("shown", False)
st.session_state.shown = True
st.html(ui.CSS + (ui.INTRO_CSS if first_view else ""))


@st.cache_resource
def load_advisor() -> Advisor:
    return Advisor()


advisor = load_advisor()
options = advisor.options()
classes = {c["starting_class"]: c for c in options["classes"]}

# ------------------------------------------------------------------ character ---
with st.sidebar:
    st.html('<div class="dsa-overline" style="margin-top:6px">Your character</div>')
    starting_class = st.selectbox("Starting class", list(classes), index=0)
    base = classes[starting_class]
    stats = {}
    cells = st.columns(2) * 5  # two columns, in the game's order
    for cell, (stat, label) in zip(cells, STAT_LABELS.items(), strict=False):
        # Keys include the class: changing class resets the stats to its base values.
        stats[stat] = cell.number_input(label, min_value=int(base[stat]), max_value=99,
                                        value=int(base[stat]), step=1,
                                        key=f"{starting_class}-{stat}")  # fmt: skip
    level = sum(stats.values()) - 89
    cells[9].html(
        '<div data-testid="stWidgetLabel"><p>Level</p></div>'
        '<div class="dsa-num" style="font-size:30px;line-height:1.3;color:var(--gold)">'
        f"{level}</div>"
    )  # fmt: skip
    two_hand = st.toggle("Two-handing", help="Strength counts 1.5 times for weapon requirements.")
    style = st.multiselect("Play style", options["style_tags"], placeholder="Any")
    with st.expander("Items you already use"):
        st.caption(
            "Optional. Leave these empty and the model picks everything from your class, "
            "stats and style. Anything added here is kept in the full build and refines the "
            "main-weapon ranking."
        )
        armor = st.multiselect("Armor", options["armor"], max_selections=4)
        rings = st.multiselect("Rings", options["rings"], max_selections=4)
        spells = st.multiselect("Spells", options["spells"], max_selections=10)
        other = st.multiselect("Other weapons and shields", options["weapons"], max_selections=5)

profile = BuildProfile(
    starting_class=starting_class, stats=Stats(**stats), two_hand=two_hand, style=style,
    armor=armor, rings=rings, spells=spells, other_weapons=other,
)  # fmt: skip

# ------------------------------------------------------------------ header ---
st.html(ui.header(
    "Build Advisor",
    "Weapons and complete builds for your character, learned from 213,456 real player "
    f'builds. <a href="{REPO_URL}" target="_blank">Source and evaluation</a>',
))  # fmt: skip
weapon_tab, build_tab, explorer_tab, about_tab = st.tabs(
    ["Main weapon", "Full build", "Weapon explorer", "About"]
)

# ------------------------------------------------------------------ main weapon ---
with weapon_tab:
    st.html(ui.note(
        "The weapons that players with this character use most, with the stat points still "
        "missing and the infusions they choose."
    ))  # fmt: skip
    left, right, _ = st.columns([1, 2, 2], vertical_alignment="bottom")
    k = left.selectbox("Show", [5, 10, 15, 20], index=1, format_func=lambda n: f"Top {n}")
    only_wieldable = right.toggle("Only wieldable")
    try:
        recommendations = advisor.recommend(
            RecommendRequest(build=profile, k=k, only_wieldable=only_wieldable)
        )
    except ValidationError as error:
        st.error(str(error))
        st.stop()
    rows = [
        {"name": r.name, "type": r.weapon_type, "score": r.score,
         "top": recommendations[0].score, "missing": r.missing,
         "infusions": [(i.infusion, i.probability) for i in r.infusions], "image": r.image}
        for r in recommendations
    ]  # fmt: skip
    st.html(ui.weapon_table(rows))
    st.html(ui.note(
        "Match: the model's probability that a player with this build uses the weapon; the "
        "bars compare each weapon with the first."
    ))  # fmt: skip

# ------------------------------------------------------------------ full build ---
with build_tab:
    if advisor.generator is None:
        st.info("The full-build model is not available in these artifacts.")
    else:
        st.html(ui.note(
            "Every slot filled by the model from your character: weapons, then rings and "
            "spells, then the armor that fits the weight left, within the game's rules (stat "
            "requirements, equip load, attunement slots, one copy of each ring)."
        ))  # fmt: skip
        c1, c2 = st.columns(2, gap="medium")
        c3, c4 = st.columns(2, gap="medium")
        main_choice = c1.selectbox(
            "Main weapon", [LET_MODEL_CHOOSE] + [r.name for r in recommendations]
        )
        limit = c2.slider("Max equip load", 30, 100, 70, format="%d%%",
                          help="Below 70% you keep a medium roll. The planner's armor "
                          "optimizer uses 70% by default.")  # fmt: skip
        boss_choice = c3.selectbox(
            "Prepare for a boss", [NO_BOSS] + options["bosses"],
            help="Armor and rings lean toward protection against the boss's damage, and the "
            "main weapon's infusion toward what it is weak to.",
        )  # fmt: skip
        boss = None if boss_choice == NO_BOSS else boss_choice
        focus = c4.slider(
            "Boss focus", 0.0, 5.0, BOSS_FOCUS, 0.5, disabled=boss is None,
            help="How much the boss matters: an item one standard deviation better against "
            "the boss has its odds multiplied by e^focus. 0 ignores the boss.",
        )  # fmt: skip
        weapons = {} if main_choice == LET_MODEL_CHOOSE else {"right1": main_choice}
        try:
            build = advisor.complete_build(FullBuildRequest(
                build=profile, weapons=weapons, burden_limit=limit / 100, boss=boss,
                boss_focus=focus,
            ))  # fmt: skip
        except ValidationError as error:
            st.error(str(error))
        else:
            gauges = ui.burden_stat(build.burden, build.weight, build.equip_load)
            gauges += ui.attunement_stat(build.attunement_used, build.attunement_slots)
            st.html(f'<div class="dsa-stats">{gauges}</div>')
            if build.boss is not None:
                st.html(ui.boss_panel(build.boss))

            def tile(item) -> str:
                detail = item.item_type or ""
                if item.slot in EQUIPMENT["Armor"] or item.slot == "ring":
                    detail = ""  # the slot already says it
                if item.infusions:
                    best = item.infusions[0]
                    detail += f" · infuse {best.infusion} ({best.probability:.0%})"
                return ui.slot_tile(
                    item.slot, SLOT_LABELS[item.slot], item.name, detail, item.probability,
                    item.locked, item.alternatives[:2], item.image,
                )  # fmt: skip

            columns = []
            for title, slots in EQUIPMENT.items():
                tiles = "".join(tile(i) for s in slots for i in build.items if i.slot == s)
                columns.append(f'<div class="dsa-column"><div class="dsa-label">{title}</div>'
                               f"{tiles}</div>")  # fmt: skip
            st.html(
                ui.section("Equipment") + f'<div class="dsa-equipment">{"".join(columns)}</div>'
            )
            spells = [i for i in build.items if i.slot == "spell"]
            st.html(ui.section("Spells") + (
                f'<div class="dsa-spells">{"".join(tile(i) for i in spells)}</div>' if spells
                else ui.note("No spells: this character does not cast, or has no attunement slot.")
            ))  # fmt: skip
            st.html(ui.note(
                "The bar under each item is the model's probability for that choice; "
                "“or” lists the next best items the rules allow."
            ))  # fmt: skip

# ------------------------------------------------------------------ explorer ---
with explorer_tab:
    st.html(ui.note(
        "Two ways to call weapons similar: by their numbers in the game (weight, "
        "requirements, damage, scaling), or by who uses them (weapons that players with "
        "similar builds pick). They agree only partly."
    ))  # fmt: skip
    names = {r.name: r.weapon_id for r in recommendations}
    choices = list(names) + [n for n in options["weapons"] if n not in names]
    picked = st.selectbox("Weapon", choices, index=0)
    weapon_id = names.get(picked) or advisor.item_ids["weapons"][picked]
    left, right = st.columns(2, gap="large")
    for column, space, title in ((left, "stats", "Closest in-game stats"),
                                 (right, "usage", "Closest player usage")):  # fmt: skip
        with column:
            try:
                similar = advisor.similar_weapons(weapon_id, space, k=8)
            except ValidationError:
                similar = []
            body = (ui.neighbour_list(similar) if similar else
                    ui.note("Not enough builds use this weapon to learn its usage."))  # fmt: skip
            st.html(f'<div class="dsa-panel"><div class="dsa-label">{title}</div>{body}</div>')

# ------------------------------------------------------------------ about ---
with about_tab:
    meta = advisor.metadata
    full, prof = meta["test_metrics"]["full"], meta["test_metrics"]["profile"]
    build_metrics = getattr(advisor, "build_metadata", {}).get("test_metrics", {})
    facts = [
        ("Main weapon", f"{meta['model']}, trained on "
         f"{meta['data']['n_train'] + meta['data']['n_val']:,} builds and tested on the "
         f"{meta['data']['n_test']:,} newest. The real weapon is in its top 10 for "
         f"{full['recall@10']:.0%} of test builds, {prof['recall@10']:.0%} from class, "
         "stats and style alone."),
    ]  # fmt: skip
    if "full" in build_metrics:
        with_rest = build_metrics["full"]["mean"]["recall@10"]
        alone = build_metrics["profile"]["mean"]["recall@10"]
        facts.append((
            "Full build",
            "A second network, tested by hiding one item of a slot: it comes back in the "
            f"slot's top 10 {with_rest:.0%} of the time with the rest of the build known, "
            f"{alone:.0%} from the profile only.",
        ))  # fmt: skip
    facts += [
        ("Bosses", "Game knowledge, not learned: what each boss deals and what hurts it, "
         "from the Dark Souls Wiki on Fandom (CC BY-SA 3.0)."),
        ("Pictures", "Item pictures and the background (Dark Souls III key art) are the "
         "game's own art (FromSoftware), shown from the Dark Souls Wiki on Fandom. They are "
         "linked, not stored in this project."),
        ("Data", "Public builds from the MugenMonkey planner. Author names and user ids "
         "are deleted before anything is stored."),
    ]  # fmt: skip
    rows = "".join(f"<span>{label}</span><p class='dsa-note' style='margin:0'>{text}</p>"
                   for label, text in facts)  # fmt: skip
    st.html(f'<div class="dsa-panel dsa-boss"><div class="rows">{rows}</div>'
            f'<div class="src"><a href="{REPO_URL}" target="_blank">Source code, '
            "evaluation and notebooks</a></div></div>")  # fmt: skip
