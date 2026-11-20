"""The HTTP API, served from small artifacts trained on synthetic builds."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from synthetic import BASE_STATS as BASE

from ds3_build_advisor.api import create_app


@pytest.fixture(scope="module")
def client(artifacts_dir):
    with TestClient(create_app(artifacts_dir)) as test_client:
        yield test_client


def request(strength=10, dexterity=10, **build):
    stats = {**BASE, "strength": strength, "dexterity": dexterity}
    return {"build": {"starting_class": "Deprived", "stats": stats, **build}}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_recommend_follows_the_learned_rule(client):
    strong = client.post("/recommend", json=request(strength=55)).json()
    nimble = client.post("/recommend", json=request(dexterity=50)).json()
    assert strong[0]["name"] == "Great Hammer"
    assert nimble[0]["name"] == "Katana"
    assert all(r["weapon_type"] != "Shield" for r in strong)  # shields are never recommended


def test_recommend_response_details(client):
    results = client.post("/recommend", json=request(strength=30) | {"k": 3}).json()
    assert len(results) == 3
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    hammer = next(r for r in results if r["name"] == "Great Hammer")
    assert hammer["meets_requirements"] is False
    assert hammer["missing"] == {"strength": 10}  # needs 40, has 30
    assert len(hammer["infusions"]) == 3  # infusable weapon: top-3 infusions
    talisman = client.post("/recommend", json=request() | {"k": 4}).json()
    assert next(r for r in talisman if r["name"] == "Talisman")["infusions"] == []


def test_two_handing_counts_for_requirements(client):
    body = request(strength=27, two_hand=True) | {"k": 4}
    hammer = next(r for r in client.post("/recommend", json=body).json()
                  if r["name"] == "Great Hammer")  # fmt: skip
    assert hammer["meets_requirements"] is True  # floor(27 * 1.5) = 40


def test_only_wieldable_filter(client):
    body = request(strength=12, dexterity=12) | {"only_wieldable": True}
    names = {r["name"] for r in client.post("/recommend", json=body).json()}
    assert names and "Great Hammer" not in names and "Katana" not in names


def test_equipment_by_name(client):
    body = request(rings=["Havel's Ring+1"], armor=["Hood"], style=["pvp"])
    assert client.post("/recommend", json=body).status_code == 200


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (request(rings=["Ring of Nonsense"]), "unknown rings"),
        ({"build": {"starting_class": "Knight", "stats": BASE}}, "below the Knight minimum"),
    ],
)
def test_invalid_builds_are_rejected(client, body, fragment):
    response = client.post("/recommend", json=body)
    assert response.status_code == 422
    assert fragment in response.json()["detail"]


def test_schema_validation(client):
    bad_stat = request() | {"build": {"starting_class": "Deprived",
                                      "stats": {**BASE, "luck": 120}}}  # fmt: skip
    assert client.post("/recommend", json=bad_stat).status_code == 422
    assert client.post("/recommend", json=request(style=["no-such-tag"])).status_code == 422
    assert client.post("/recommend", json=request() | {"k": 0}).status_code == 422


def test_similar_weapons(client):
    usage = client.get("/weapons/1/similar", params={"space": "usage"}).json()
    stats = client.get("/weapons/1/similar", params={"space": "stats", "k": 1}).json()
    assert [w["name"] for w in usage] == ["Longsword"]
    assert [w["name"] for w in stats] == ["Katana"]
    assert client.get("/weapons/99/similar").status_code == 404


def test_options(client):
    options = client.get("/options").json()
    assert "Havel's Ring+1" in options["rings"]
    assert {c["starting_class"] for c in options["classes"]} == {"Deprived", "Knight"}
    assert np.isclose(len(options["style_tags"]), 17)


def build_request(**kwargs):
    stats = {**BASE, "strength": 55, "vitality": 30}
    body = {"build": {"starting_class": "Deprived", "stats": stats}}
    for key in ("rings", "armor", "spells"):
        if key in kwargs:
            body["build"][key] = kwargs.pop(key)
    return body | kwargs


def test_build_fills_every_slot_under_the_weight_limit(client):
    response = client.post("/build", json=build_request())
    assert response.status_code == 200
    result = response.json()
    by_slot = {}
    for item in result["items"]:
        by_slot.setdefault(item["slot"], []).append(item)
    assert by_slot["right1"][0]["name"] == "Great Hammer"
    assert by_slot["right1"][0]["infusions"]  # the main weapon gets infusion suggestions
    assert by_slot["body"][0]["name"] == "Heavy Armor"
    assert {"right1", "left1", "head", "body", "arms", "legs"} <= set(by_slot)
    assert result["burden"] <= 0.70
    assert abs(result["weight"] - result["burden"] * result["equip_load"]) < 0.01


def test_build_keeps_locked_items(client):
    body = build_request(rings=["Ring B"], armor=["Hood"], weapons={"left1": "Shield"})
    items = client.post("/build", json=body).json()["items"]
    locked = {(i["slot"], i["name"]) for i in items if i["locked"]}
    assert locked == {("ring", "Ring B"), ("head", "Hood"), ("left1", "Shield")}
    assert [i["name"] for i in items if i["slot"] == "head"] == ["Hood"]


def test_build_respects_a_lower_weight_limit(client):
    result = client.post("/build", json=build_request(burden_limit=0.3)).json()
    assert result["burden"] <= 0.3
    assert "Heavy Armor" not in [i["name"] for i in result["items"]]


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (build_request(weapons={"right1": "Shield"}), "cannot be used as right1"),
        (build_request(armor=["Hood", "Heavy Helm"]), "two head pieces"),
        (build_request(rings=["Ring of Nonsense"]), "unknown rings"),
    ],
)
def test_build_rejects_impossible_locks(client, body, fragment):
    response = client.post("/build", json=body)
    assert response.status_code == 422
    assert fragment in response.json()["detail"]


def test_bosses_endpoint_and_options(client):
    bosses = client.get("/bosses").json()
    assert len(bosses) == 25
    yhorm = next(b for b in bosses if b["name"] == "Yhorm the Giant")
    assert "fire" in yhorm["immune_to"] and "lightning" in yhorm["weak_to"]
    assert yhorm["page"].startswith("https://darksouls.fandom.com/wiki/")
    assert client.get("/options").json()["bosses"][0] == "Iudex Gundyr"  # in game order


def test_build_for_a_boss(client):
    plain = client.post("/build", json=build_request()).json()
    result = client.post("/build", json=build_request(boss="Old Demon King")).json()
    assert result["boss"]["name"] == "Old Demon King"
    assert "fire" in result["boss"]["deals"] and "dark" in result["boss"]["weak_to"]
    assert plain["boss"] is None
    # A focus of 0 ignores the boss: the same build as without one.
    ignored = client.post("/build", json=build_request(boss="Old Demon King", boss_focus=0))
    assert [i["name"] for i in ignored.json()["items"]] == [i["name"] for i in plain["items"]]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (build_request(boss="Ornstein"), 422),
        (build_request(boss="Crystal Sage", boss_focus=9), 422),
    ],
)
def test_build_rejects_an_unknown_boss_or_focus(client, body, status):
    assert client.post("/build", json=body).status_code == status


def test_items_come_with_picture_links(client):
    ranked = client.post("/recommend", json={"build": build_request()["build"]}).json()
    longsword = next(r for r in ranked if r["name"] == "Longsword")  # a real item name
    assert longsword["image"].startswith("https://static.wikia.nocookie.net/darksouls/")
    hammer = next(r for r in ranked if r["name"] == "Great Hammer")
    assert hammer["image"] is None  # no item of that name in the game: no picture
    shield = next((r for r in ranked if r["name"] == "Shield"), None)
    assert shield is None or shield["image"] is None  # not a real item name: no picture
    items = client.post("/build", json=build_request()).json()["items"]
    assert all("image" in i for i in items)
    assert all(i["image"] is None for i in items if i["name"] is None)  # empty slots
