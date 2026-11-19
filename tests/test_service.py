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
