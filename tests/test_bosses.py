import httpx
import pytest

from ds3_build_advisor.data.bosses import (
    BOSS_PAGES,
    box_defense,
    fetch_wikitext,
    infoboxes,
    load_bosses,
    physical_codes,
    target_bosses,
)

PAGE = """{{DaSIIIEnemy
|name       = Old Demon King
|hp         = 5,301
|phys-atk   =
|fire-atk   = R
|dark-atk   = W
|bld-atk    = I
}}
The '''Old Demon King''' is an optional boss.
"""


def test_infobox_fields():
    (box,) = infoboxes(PAGE)
    assert box["name"] == "Old Demon King" and box["fire-atk"] == "R" and box["phys-atk"] == ""


def test_box_defense_codes():
    defense = box_defense(infoboxes(PAGE)[0])
    assert defense["fire"] == -1 and defense["dark"] == 1 and defense["bleed"] == -2
    assert defense["magic"] == 0 and defense["physical"] == 0  # missing or blank: normal


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("R", {"physical": -1, "thrust": -1}),
        # Resistant overall, but weak to thrust (the Ancient Wyvern).
        ("R<br />W ([[Thrust (damage type)|T]])", {"physical": -1, "slash": -1, "thrust": 1}),
        # Only some subtypes: the overall value is their mean (Yhorm).
        ("R ([[Slash (Dark Souls III)|S]])<br />R ([[Thrust (Dark Souls III)|T]])",
         {"physical": -0.5, "strike": 0, "slash": -1, "thrust": -1}),
        # A code, then the subtypes it applies to on the next line (Lothric).
        ("W<br />([[Slash (damage type)|S]], [[Thrust (damage type)|T]])",
         {"physical": 0.5, "standard": 0, "slash": 1, "thrust": 1}),
        # "Regular" is standard physical damage (Gael).
        ("W ([[Strike (Dark Souls III)|S]])<br />R ([[Regular (Dark Souls III)|R]])",
         {"physical": 0, "strike": 1, "standard": -1, "slash": 0}),
    ],
)  # fmt: skip
def test_physical_subtypes(value, expected):
    codes = physical_codes(value)
    assert {k: codes[k] for k in expected} == expected


def test_the_committed_boss_table():
    bosses = load_bosses()
    assert set(bosses) == set(BOSS_PAGES)
    kinds = {"physical", "magic", "fire", "lightning", "dark", "bleed", "poison", "frost", "curse"}
    for boss in bosses.values():
        assert boss["deals"] and set(boss["deals"]) <= kinds
        assert all(-2 <= v <= 1 for v in boss["defense"].values())
        assert boss["page"].startswith("https://darksouls.fandom.com/wiki/")
    # A few well-known facts.
    assert bosses["Yhorm the Giant"]["defense_labels"]["fire"] == "immune"
    assert bosses["Yhorm the Giant"]["defense_labels"]["lightning"] == "weak"
    assert "fire" in bosses["Old Demon King"]["deals"]
    assert bosses["Aldrich, Devourer of Gods"]["defense_labels"]["fire"] == "weak"
    assert "frost" in bosses["Sister Friede"]["deals"]
    # Halflight's page also describes other enemies; only Halflight is kept.
    assert bosses["Halflight, Spear of the Church"]["parts"] == ["Halflight, Spear of the Church"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Pyromancer vs Friede", ["Sister Friede"]),
        ("anti-Midir setup", ["Darkeater Midir"]),
        ("how to beat the Nameless King", ["The Nameless King"]),
        ("Yhorm killer", ["Yhorm the Giant"]),
        ("versus nk", ["The Nameless King"]),
        # Item names and cosplay are not targets.
        ("Gael's Greatsword build", []),
        ("Abyss Watchers build", []),
        ("vs Lothric knights", []),
        ("pontiff knight vs pontiff knights", []),
        ("", []),
        (None, []),
    ],
)
def test_target_bosses(text, expected):
    assert target_bosses(text) == expected


def test_fetching_is_cached_and_paced(tmp_path):
    requests, pauses = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.params["page"])
        return httpx.Response(200, json={"parse": {"wikitext": {"*": f"text of {requests[-1]}"}}})

    transport = httpx.MockTransport(handler)
    texts = fetch_wikitext(["A", "B"], tmp_path, transport=transport, sleep=pauses.append)
    assert texts == {"A": "text of A", "B": "text of B"}
    assert requests == ["A", "B"] and pauses == [2.5]  # one pause between two requests
    fetch_wikitext(["A", "B"], tmp_path, transport=transport, sleep=pauses.append)
    assert requests == ["A", "B"]  # served from the cache the second time
