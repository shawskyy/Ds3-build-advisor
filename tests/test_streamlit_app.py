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


def test_full_build_tab(artifacts_dir, monkeypatch):
    app = run_app(artifacts_dir, monkeypatch)
    next(s for s in app.selectbox if s.label == "Starting class").set_value("Deprived").run()
    next(s for s in app.slider if s.label == "Strength").set_value(55).run()
    assert not app.exception
    build = app.dataframe[1].value  # the second table: the full build
    main = build.loc[build["Slot"] == "Right hand (main)", "Item"].tolist()
    assert main == ["Great Hammer"]
    assert {"Head", "Chest", "Hands", "Legs"} <= set(build["Slot"])
    next(s for s in app.selectbox if s.label == "Main weapon").set_value("Katana").run()
    build = app.dataframe[1].value
    assert build.loc[build["Slot"] == "Right hand (main)", "Item"].tolist() == ["🔒 Katana"]
