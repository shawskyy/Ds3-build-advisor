"""Run the Streamlit demo headless (Streamlit's own testing tool) on synthetic artifacts."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def run_app(artifacts_dir, monkeypatch) -> AppTest:
    monkeypatch.setenv("DS3_ARTIFACTS_DIR", str(artifacts_dir))
    import streamlit as st

    st.cache_resource.clear()  # do not reuse an advisor loaded by another test
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_renders_recommendations(artifacts_dir, monkeypatch):
    app = run_app(artifacts_dir, monkeypatch)
    assert not app.exception
    table = app.dataframe[0].value
    assert len(table) == 4  # all synthetic candidates (k is capped by the catalog)
    assert "Shield" not in set(table["Type"])


def test_strength_build_gets_the_hammer_first(artifacts_dir, monkeypatch):
    app = run_app(artifacts_dir, monkeypatch)
    next(s for s in app.selectbox if s.label == "Starting class").set_value("Deprived").run()
    strength = next(s for s in app.slider if s.label == "Strength")
    strength.set_value(55).run()
    assert not app.exception
    assert app.dataframe[0].value["Weapon"].iloc[0] == "Great Hammer"


def build_tables(app: AppTest) -> list:
    """The full-build tables (weapons, armor, rings, spells): the ones with a Slot column."""
    return [t.value for t in app.dataframe if "Slot" in t.value.columns]


def test_full_build_tab(artifacts_dir, monkeypatch):
    app = run_app(artifacts_dir, monkeypatch)
    next(s for s in app.selectbox if s.label == "Starting class").set_value("Deprived").run()
    next(s for s in app.slider if s.label == "Strength").set_value(55).run()
    assert not app.exception
    weapons, armor, *_ = build_tables(app)
    assert weapons["Slot"].iloc[0] == "Right hand (main)"
    assert weapons["Item"].iloc[0] == "Great Hammer"
    # Nothing was entered in the sidebar: the armor is the model's own choice.
    assert armor["Slot"].tolist() == ["Head", "Chest", "Hands", "Legs"]
    assert not armor["Item"].str.startswith("🔒").any()
    next(s for s in app.selectbox if s.label == "Main weapon").set_value("Katana").run()
    weapons = build_tables(app)[0]
    assert weapons["Item"].iloc[0] == "🔒 Katana"


def test_full_build_for_a_boss(artifacts_dir, monkeypatch):
    app = run_app(artifacts_dir, monkeypatch)
    boss = next(s for s in app.selectbox if s.label == "Prepare for a boss (optional)")
    assert boss.value == "No particular boss" and len(boss.options) == 26
    boss.set_value("Old Demon King").run()
    assert not app.exception
    assert any("Old Demon King" in i.value and "fire" in i.value for i in app.info)
