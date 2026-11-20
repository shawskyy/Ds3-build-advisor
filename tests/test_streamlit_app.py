"""Run the Streamlit demo headless (Streamlit's own testing tool) on synthetic artifacts.

The demo draws its tables and the equipment screen as HTML (`app/components.py`); the
tests read the data attributes of that HTML (data-weapon, data-slot, data-item...).
"""

import re
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
APP = str(APP_DIR / "streamlit_app.py")
sys.path.insert(0, str(APP_DIR))
import components as ui  # noqa: E402


def run_app(artifacts_dir, monkeypatch) -> AppTest:
    monkeypatch.setenv("DS3_ARTIFACTS_DIR", str(artifacts_dir))
    import streamlit as st

    st.cache_resource.clear()  # do not reuse an advisor loaded by another test
    return AppTest.from_file(APP, default_timeout=60).run()


def html(app: AppTest, marker: str) -> str:
    """All the HTML blocks that contain ``marker``, joined."""
    return "".join(e.value for e in app.get("html") if marker in e.value)


def weapons(app: AppTest) -> list[str]:
    return re.findall(r'<tr data-weapon="([^"]+)"', html(app, "dsa-table"))


def slots(app: AppTest) -> list[tuple[str, str, bool]]:
    """(slot, item, locked) for every tile of the full build, in display order."""
    found = re.findall(r'data-slot="(\w+)" data-item="([^"]*)" data-locked="(\w+)"',
                       html(app, "dsa-slot"))  # fmt: skip
    return [(slot, item.replace("&#x27;", "'"), locked == "true") for slot, item, locked in found]


def strong_deprived(app: AppTest) -> AppTest:
    next(s for s in app.selectbox if s.label == "Starting class").set_value("Deprived").run()
    next(n for n in app.number_input if n.label == "Strength").set_value(55).run()
    return app


def test_app_renders_recommendations(artifacts_dir, monkeypatch):
    app = run_app(artifacts_dir, monkeypatch)
    assert not app.exception
    ranked = weapons(app)
    assert len(ranked) == 4  # all synthetic candidates (k is capped by the catalog)
    assert "Shield" not in ranked


def test_strength_build_gets_the_hammer_first(artifacts_dir, monkeypatch):
    app = strong_deprived(run_app(artifacts_dir, monkeypatch))
    assert not app.exception
    assert weapons(app)[0] == "Great Hammer"
    level = next(e.value for e in app.get("html") if "Level" in e.value)
    assert ">46<" in level  # every Deprived stat at 10, strength 55: 90 - 10 + 55 - 89


def test_full_build_tab(artifacts_dir, monkeypatch):
    app = strong_deprived(run_app(artifacts_dir, monkeypatch))
    assert not app.exception
    tiles = slots(app)
    assert tiles[0][:2] == ("right1", "Great Hammer")
    # Nothing was entered in the sidebar: the armor is the model's own choice.
    armor = [t for t in tiles if t[0] in ("head", "body", "arms", "legs")]
    assert [t[0] for t in armor] == ["head", "body", "arms", "legs"]
    assert not any(locked for _, _, locked in armor)
    assert "Equip load" in html(app, "dsa-stats") and "Attunement slots" in html(app, "dsa-stats")
    next(s for s in app.selectbox if s.label == "Main weapon").set_value("Katana").run()
    assert slots(app)[0] == ("right1", "Katana", True)


def test_full_build_for_a_boss(artifacts_dir, monkeypatch):
    app = run_app(artifacts_dir, monkeypatch)
    boss = next(s for s in app.selectbox if s.label == "Prepare for a boss")
    assert boss.value == "No particular boss" and len(boss.options) == 26
    assert not html(app, "data-boss=")
    boss.set_value("Old Demon King").run()
    assert not app.exception
    panel = html(app, "data-boss=")
    assert 'data-boss="Old Demon King"' in panel and "fire" in panel and "CC BY-SA" in panel


def test_explorer_and_about_tabs(artifacts_dir, monkeypatch):
    app = run_app(artifacts_dir, monkeypatch)
    assert "Closest in-game stats" in html(app, "dsa-panel")
    assert "MugenMonkey" in html(app, "dsa-boss")  # the About panel


def test_components_escape_names_and_clip_bars():
    tile = ui.slot_tile("ring", "Ring", "Havel's Ring+1", "", 0.42, False, ["<b>x</b>"])
    assert "Havel&#x27;s Ring+1" in tile and "<b>x</b>" not in tile
    assert "width:100.0%" in ui.bar(1.7) and "width:0.0%" in ui.bar(-1)
    empty = ui.slot_tile("left2", "Left hand 2", None, "", 0.62, False, [])
    assert "Empty" in empty and "left empty by the model (62%)" in empty
    assert "overloaded" in ui.burden_stat(1.2, 60, 50)


def test_pictures_are_links_and_escaped():
    assert ui.picture(None) == ""
    tag = ui.picture('https://img.example/a.png?x="1"', 36)
    assert (
        tag.startswith('<img src="https://img.example/a.png?x=&quot;1&quot;"') and 'alt=""' in tag
    )
    tile = ui.slot_tile("head", "Head", "Knight Helm", "", 0.8, False, [], "https://img/h.png")
    assert '<img src="https://img/h.png"' in tile


def test_entrance_plays_on_the_first_view_only(artifacts_dir, monkeypatch):
    app = run_app(artifacts_dir, monkeypatch)
    assert ".dsa-column:nth-child(3)" in html(app, "--ease-out")  # first run: entrance on
    app.run()  # any change in the sidebar reruns the script in the same session
    css = html(app, "--ease-out")
    assert "dsa-refresh" in css and ".dsa-column:nth-child(3)" not in css


def test_motion_is_light_and_respects_reduced_motion():
    css = ui.CSS + ui.INTRO_CSS
    assert "transition: all" not in css and "ease-in;" not in css
    assert "prefers-reduced-motion: reduce" in css and "(hover: hover)" in css
    rules = ui.stagger(".x li:nth-child({n})", 3, 100, 50).splitlines()
    assert rules == [
        ".x li { animation-delay: 200ms; }",  # items after the third wait as long as it
        ".x li:nth-child(1) { animation-delay: 100ms; }",
        ".x li:nth-child(2) { animation-delay: 150ms; }",
    ]


def test_background_art_is_a_credited_link(artifacts_dir, monkeypatch):
    assert ui.BACKGROUND["url"].startswith("https://static.wikia.nocookie.net/darksouls/")
    assert ui.BACKGROUND["url"] in ui.CSS and "__BACKGROUND__" not in ui.CSS
    app = run_app(artifacts_dir, monkeypatch)
    assert 'class="dsa-hero"' in html(app, "dsa-title")  # the title sits on the art
    assert "background (Dark Souls III key art)" in html(app, "dsa-boss")  # About tab credit
