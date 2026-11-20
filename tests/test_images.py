import httpx
import pandas as pd

from ds3_build_advisor.data.images import (
    fetch_category,
    fetch_links,
    fetch_titles,
    load_links,
    normalize,
)

API = "https://darksouls.fandom.com/api.php"


def test_normalize():
    assert normalize("Avelyn (Dark Souls III)") == "avelyn"
    assert normalize("Havel’s  Ring") == "havel's ring"
    assert normalize("Black_Knight_Sword") == "black knight sword"


def test_categories_are_read_page_after_page():
    """The API returns 50 pages at a time with a "continue" token."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        if "gcmcontinue" not in request.url.params:
            pages = {
                "1": {"title": "Arbalest", "thumbnail": {"source": "https://img/a.png"}},
                "2": {"title": "Weapons (Dark Souls III)"},
            }  # no picture: skipped
            return httpx.Response(200, json={"query": {"pages": pages},
                                             "continue": {"gcmcontinue": "next"}})  # fmt: skip
        pages = {
            "3": {"title": "Avelyn (Dark Souls III)", "thumbnail": {"source": "https://img/b.png"}}
        }
        return httpx.Response(200, json={"query": {"pages": pages}})

    pauses = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        found = fetch_category("Dark Souls III: Weapons", client, sleep=pauses.append)
    assert found == {
        "Arbalest": "https://img/a.png",
        "Avelyn (Dark Souls III)": "https://img/b.png",
    }
    assert len(calls) == 2 and calls[1]["gcmcontinue"] == "next" and pauses == [2.5]


def test_aliases_only_accept_dark_souls_iii_pages():
    def handler(request: httpx.Request) -> httpx.Response:
        query = {
            "redirects": [{"from": "Pestilent Mercury", "to": "Pestilent Mist"}],
            "pages": {
                "1": {"title": "Pestilent Mist", "thumbnail": {"source": "https://img/p.png"},
                      "categories": [{"title": "Category:Dark Souls III: Sorceries"}]},
                "2": {"title": "Witchtree Branch", "thumbnail": {"source": "https://img/w.png"},
                      "categories": [{"title": "Category:Dark Souls II: Staves"}]},
            },
        }  # fmt: skip
        return httpx.Response(200, json={"query": query})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        found = fetch_titles(["Pestilent Mercury", "Witchtree Branch"], client)
    assert found == {"Pestilent Mercury": "https://img/p.png"}  # another game: left out


def test_links_match_catalog_names(monkeypatch):
    catalog = {
        "weapons": pd.DataFrame({"name": ["Arbalest", "Longsword", "Mystery Blade"]}),
        "armor": pd.DataFrame({"name": ["Alva Helm"]}),
        "rings": pd.DataFrame({"name": ["Havel's Ring"]}),
        "spells": pd.DataFrame({"name": ["Heal"]}),
    }
    pages = {"Arbalest": "https://img/a.png", "Alva Helm (Dark Souls III)": "https://img/h.png",
             "Havel’s Ring (Dark Souls III)": "https://img/r.png"}  # fmt: skip
    monkeypatch.setattr("ds3_build_advisor.data.images.fetch_category",
                        lambda category, client, *args: pages)  # fmt: skip
    monkeypatch.setattr("ds3_build_advisor.data.images.fetch_titles",
                        lambda titles, client: {"Long Sword": "https://img/l.png"})  # fmt: skip
    links = fetch_links(catalog, sleep=lambda _: None)
    assert links["weapons"] == {"Arbalest": "https://img/a.png", "Longsword": "https://img/l.png"}
    assert links["armor"] == {"Alva Helm": "https://img/h.png"}
    assert links["rings"] == {"Havel's Ring": "https://img/r.png"}
    assert links["spells"] == {}


def test_the_committed_links(tmp_path):
    links = load_links()
    assert len(links["weapons"]) > 250 and len(links["armor"]) > 300 and links["rings"]
    assert all(url.startswith("https://static.wikia.nocookie.net/darksouls/")
               for kind in links.values() for url in kind.values())  # fmt: skip
    assert "Longsword" in links["weapons"]  # found through its alias, "Long Sword"
    assert load_links(tmp_path / "missing.json") == {}
