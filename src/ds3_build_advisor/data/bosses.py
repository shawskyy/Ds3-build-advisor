"""Dark Souls III bosses: which damage types hurt them, and which ones they deal.

Source: the Dark Souls Wiki on Fandom (https://darksouls.fandom.com), whose text is
licensed CC BY-SA 3.0. Pages are read through the wiki's MediaWiki API, which its
robots.txt allows, one request at a time with a pause in between, and cached under
data/raw/bosses (never committed). The boss table built from them is
`resources/bosses.json`, under the same license, with a link to each page.

* What hurts a boss comes from the `{{DaSIIIEnemy}}` box of its page: for each damage
  type the player can deal, W (weak), R (resistant), I (immune) or nothing (normal).
* What a boss deals has no field in the box. It was read from each article (attacks
  and strategy sections) and is written below in `DEALS`, with a short note on the
  evidence.

    uv run python -m ds3_build_advisor.data.bosses   # fetch the pages, write the table
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ds3_build_advisor.config import RAW_DATA_DIR

if TYPE_CHECKING:  # httpx is only needed to fetch the pages, not to serve the table
    import httpx

logger = logging.getLogger(__name__)

WIKI = "https://darksouls.fandom.com"
WIKI_API = f"{WIKI}/api.php"
RAW_BOSS_DIR = RAW_DATA_DIR / "bosses"
BOSS_TABLE = Path(__file__).resolve().parents[1] / "resources" / "bosses.json"
LICENSE = "CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/)"

# The 25 bosses of the wiki's "Boss (Dark Souls III)" page (base game, Ashes of Ariandel,
# The Ringed City), without the minibosses: display name -> wiki page.
BOSS_PAGES = {
    "Iudex Gundyr": "Iudex Gundyr",
    "Vordt of the Boreal Valley": "Vordt of the Boreal Valley",
    "Curse-rotted Greatwood": "Curse-rotted Greatwood",
    "Crystal Sage": "Crystal Sage",
    "Deacons of the Deep": "Deacons of the Deep",
    "Abyss Watchers": "Abyss Watchers",
    "High Lord Wolnir": "High Lord Wolnir",
    "Old Demon King": "Old Demon King",
    "Pontiff Sulyvahn": "Pontiff Sulyvahn",
    "Aldrich, Devourer of Gods": "Aldrich, Devourer of Gods",
    "Yhorm the Giant": "Yhorm the Giant",
    "Dancer of the Boreal Valley": "Dancer of the Boreal Valley",
    "Oceiros, the Consumed King": "Oceiros, the Consumed King",
    "Champion Gundyr": "Champion Gundyr",
    "Dragonslayer Armour": "Dragonslayer Armour",
    "Ancient Wyvern": "Ancient Wyvern",
    "The Nameless King": "The Nameless King",
    "Lorian and Lothric (Twin Princes)": "Lorian, Elder Prince and Lothric, Younger Prince",
    "Soul of Cinder": "Soul of Cinder",
    "Champion's Gravetender": "Champion's Gravetender and Gravetender Greatwolf",
    "Sister Friede": "Sister Friede",
    "Demon Prince": "Demon Prince",
    "Halflight, Spear of the Church": "Spear of the Church",
    "Darkeater Midir": "Darkeater Midir",
    "Slave Knight Gael": "Slave Knight Gael",
}

# Pages with boxes for enemies other than the boss: the boxes to keep.
PARTS = {"Halflight, Spear of the Church": ["Halflight, Spear of the Church"]}

# The damage types each boss deals, read from its article (and, for Friede's phases,
# from the Father Ariandel and Onyx Blade pages).
DEALS: dict[str, tuple[list[str], str]] = {
    "Iudex Gundyr": (["physical"], "halberd attacks; no elemental attack described"),
    "Vordt of the Boreal Valley": (["physical", "frost"], "icy breath inflicts frost"),
    "Curse-rotted Greatwood": (["physical"], "no elemental attack described"),
    "Crystal Sage": (["magic"], "casts soul arrows, crystal balls and other sorceries"),
    "Deacons of the Deep": (
        ["physical", "dark", "curse"],
        "the Archdeacon adds dark attacks and a dark orb; a fog builds curse",
    ),
    "Abyss Watchers": (["physical", "fire"], "the second phase sword ignites: fire damage"),
    "High Lord Wolnir": (["physical", "dark"], "his fog deals heavy dark damage"),
    "Old Demon King": (
        ["physical", "fire"],
        "fire breath, flame waves, combustion; sets his melee attacks on fire",
    ),
    "Pontiff Sulyvahn": (
        ["physical", "fire", "magic"],
        "Profaned Flame greatsword; magic projectiles in the second phase",
    ),
    "Aldrich, Devourer of Gods": (
        ["physical", "dark", "fire"],
        "purple projectiles deal dark damage; buffs his scythe with fire",
    ),
    "Yhorm the Giant": (["physical"], "no elemental attack described"),
    "Dancer of the Boreal Valley": (
        ["physical", "fire", "magic"],
        "fire sword (the wiki suggests fire protection); a second blade deals magic damage",
    ),
    "Oceiros, the Consumed King": (
        ["physical", "curse"],
        "crystal breath and fountains build curse",
    ),
    "Champion Gundyr": (["physical"], "no elemental attack described"),
    "Dragonslayer Armour": (
        ["physical", "lightning"],
        "greataxe infused with lightning; lightning-buffed shield",
    ),
    "Ancient Wyvern": (["physical", "fire"], "flame breath"),
    "The Nameless King": (
        ["physical", "lightning", "fire"],
        "lightning swordspear and bolts; his mount breathes fire",
    ),
    "Lorian and Lothric (Twin Princes)": (
        ["physical", "fire", "magic"],
        "Lorian's attacks split physical and fire; Lothric's magic",
    ),
    "Soul of Cinder": (
        ["physical", "magic", "fire", "lightning"],
        "sorcery, pyromancy and miracle stances; sunlight spears; fire blasts",
    ),
    "Champion's Gravetender": (
        ["physical", "magic", "frost"],
        "casts Snap Freeze and soul sorceries; the wolf breathes frost",
    ),
    "Sister Friede": (
        ["physical", "magic", "frost", "fire"],
        "magic scythe, frostbite attacks; Ariandel's fire and the blackflame",
    ),
    "Demon Prince": (["physical", "fire", "poison"], "fire orbs and fiery slams; toxic breath"),
    "Halflight, Spear of the Church": (["physical", "dark"], "dark shockwaves"),
    "Darkeater Midir": (["physical", "fire", "dark"], "fire breath; dark beam and abyssal flame"),
    "Slave Knight Gael": (["physical", "lightning"], "lightning strikes in the third phase"),
}

# Box field -> damage type the player deals.
ATTACK_FIELDS = {"phys-atk": "physical", "mag-atk": "magic", "fire-atk": "fire",
                 "ltn-atk": "lightning", "dark-atk": "dark", "bld-atk": "bleed",
                 "psn-atk": "poison", "fst-atk": "frost"}  # fmt: skip
PHYSICAL_SUBTYPES = ("standard", "strike", "slash", "thrust")
CODES = {"W": 1.0, "": 0.0, "-": 0.0, "R": -1.0, "I": -2.0}  # weak ... immune
LABELS = ((0.5, "weak"), (-0.5, "normal"), (-1.5, "resistant"), (float("-inf"), "immune"))


# ------------------------------------------------------------------ fetching ---


def page_url(page: str) -> str:
    return f"{WIKI}/wiki/{page.replace(' ', '_')}"


def cache_path(page: str, out_dir: Path = RAW_BOSS_DIR) -> Path:
    return out_dir / f"{re.sub(r'[^A-Za-z0-9]+', '_', page).strip('_')}.wiki"


def fetch_wikitext(
    pages: list[str],
    out_dir: Path = RAW_BOSS_DIR,
    min_interval: float = 2.5,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, str]:
    """The wikitext of each page, from the cache or from the wiki (one request at a time)."""
    import httpx

    from ds3_build_advisor.data.api import USER_AGENT

    out_dir.mkdir(parents=True, exist_ok=True)
    texts, fetched = {}, 0
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30.0,
                      transport=transport) as client:  # fmt: skip
        for page in pages:
            path = cache_path(page, out_dir)
            if path.exists():
                texts[page] = path.read_text(encoding="utf-8")
                continue
            if fetched:
                sleep(min_interval)
            response = client.get(WIKI_API, params={
                "action": "parse", "page": page, "prop": "wikitext",
                "format": "json", "redirects": 1,
            })  # fmt: skip
            response.raise_for_status()
            fetched += 1
            texts[page] = response.json()["parse"]["wikitext"]["*"]
            path.write_text(texts[page], encoding="utf-8")
            logger.info("fetched %s", page)
    return texts


# ------------------------------------------------------------------ parsing ---


def infoboxes(wikitext: str, template: str = "DaSIIIEnemy") -> list[dict[str, str]]:
    """The fields of every `{{DaSIIIEnemy ...}}` box on a page (a page can have several:
    the Twin Princes, the Demon Prince's phases...)."""
    boxes = []
    for match in re.finditer(r"\{\{\s*" + template + r"\s*\n(.*?)\n\}\}", wikitext, re.S):
        fields = {}
        for line in match.group(1).splitlines():
            key, sep, value = line.lstrip("|").partition("=")
            if sep:
                fields[key.strip()] = value.strip()
        boxes.append(fields)
    return boxes


def physical_codes(value: str) -> dict[str, float]:
    """The physical field: an overall code and/or codes per subtype, such as
    "R<br />W ([[Thrust (damage type)|T]])" (resistant, but weak to thrust) or
    "W<br />([[Slash...]], [[Thrust...]])" (weak to slash and thrust).

    Returns a value for "physical" and for each subtype (standard, strike, slash,
    thrust). Without an overall code, "physical" is the mean of the subtypes."""
    overall, subtypes, pending = None, {}, None
    for segment in re.split(r"<br\s*/?>", value):
        code = re.match(r"\s*([WRI-]?)", segment).group(1)
        names = [n.split(" (")[0].lower() for n in re.findall(r"\[\[([^|\]]+)", segment)]
        names = ["standard" if n == "regular" else n for n in names]
        if not names:
            if code:
                overall, pending = code, code
            continue
        code = code or pending or ""
        if pending and code == pending:  # "W" then "(Slash, Thrust)": W applies to those
            overall = None if overall == pending else overall
        for name in names:
            subtypes[name] = CODES[code]
    base = CODES[overall] if overall is not None else 0.0
    out = {s: subtypes.get(s, base) for s in PHYSICAL_SUBTYPES}
    out["physical"] = base if overall is not None else sum(out.values()) / len(out)
    return out


def box_defense(box: dict[str, str]) -> dict[str, float]:
    """Damage type -> -2 (immune) ... 1 (weak) for one box."""
    defense = physical_codes(box.get("phys-atk", ""))
    for field, kind in ATTACK_FIELDS.items():
        if kind != "physical":
            code = box.get(field, "").strip()
            defense[kind] = CODES.get(code[:1], 0.0) if code else 0.0
    return defense


def label(value: float) -> str:
    return next(name for threshold, name in LABELS if value >= threshold)


def build_table(texts: dict[str, str]) -> list[dict]:
    """One record per boss: what hurts it (parts averaged) and what it deals."""
    table = []
    for name, page in BOSS_PAGES.items():
        boxes, seen = [], set()
        for box in infoboxes(texts[page]):
            part = box.get("name", name)
            if part in seen or (name in PARTS and part not in PARTS[name]):
                continue  # duplicated box, or an enemy that is not the boss
            seen.add(part)
            boxes.append((part, box_defense(box)))
        kinds = list(boxes[0][1])
        defense = {k: round(sum(d[k] for _, d in boxes) / len(boxes), 3) for k in kinds}
        deals, evidence = DEALS[name]
        table.append({
            "name": name,
            "page": page_url(page),
            "parts": [part for part, _ in boxes],
            "deals": deals,
            "deals_evidence": evidence,
            "defense": defense,
            "defense_labels": {k: label(v) for k, v in defense.items()},
        })  # fmt: skip
    return table


def write_table(table: list[dict], path: Path = BOSS_TABLE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": f"{WIKI} (one page per boss, linked in each record)",
        "license": LICENSE,
        "defense_scale": "1 weak, 0 normal, -1 resistant, -2 immune (mean over the boss's parts)",
        "bosses": table,
    }
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_bosses(path: Path = BOSS_TABLE) -> dict[str, dict]:
    """Boss name -> record, from the committed table."""
    return {b["name"]: b for b in json.loads(path.read_text(encoding="utf-8"))["bosses"]}


# ------------------------------------------------------------------ targets ---

# How players name each boss in build titles and descriptions. Several names are also
# item names (Yhorm's Great Machete, Lothric Knight armor), so a possessive or an item
# word right after the name does not count.
BOSS_NAMES = {
    "Iudex Gundyr": r"iudex(?: gundyr)?",
    "Vordt of the Boreal Valley": r"vordt",
    "Curse-rotted Greatwood": r"(?:curse[- ]rotted )?greatwood",
    "Crystal Sage": r"crystal sages?",
    "Deacons of the Deep": r"deacons(?: of the deep)?",
    "Abyss Watchers": r"abyss watchers?",
    "High Lord Wolnir": r"(?:high lord )?wolnir",
    "Old Demon King": r"old demon king|odk",
    "Pontiff Sulyvahn": r"pontiff(?: sulyvahn)?(?! knight)|sulyvahn",
    "Aldrich, Devourer of Gods": r"aldrich(?! faithful)",
    "Yhorm the Giant": r"yhorm(?: the giant)?",
    "Dancer of the Boreal Valley": r"dancer(?: of the boreal valley)?",
    "Oceiros, the Consumed King": r"oceiros",
    "Champion Gundyr": r"champion gundyr",
    "Dragonslayer Armour": r"dragonslayer armou?r",
    "Ancient Wyvern": r"(?:ancient )?wyvern",
    "The Nameless King": r"nameless king|nk",
    "Lorian and Lothric (Twin Princes)": r"twin princes|lorian|lothric(?! knight| castle)",
    "Soul of Cinder": r"soul of cinder|soc",
    "Champion's Gravetender": r"(?:champion'?s )?gravetender",
    "Sister Friede": r"(?:sister )?friede|(?:father )?ariandel",
    "Demon Prince": r"demon prince",
    "Halflight, Spear of the Church": r"halflight|spear of the church",
    "Darkeater Midir": r"(?:darkeater )?midir",
    "Slave Knight Gael": r"(?:slave knight )?gael",
}
# Only phrases about *beating* the boss: "vs Midir", "Friede killer". "<Boss> build" and
# "for <Boss>" are left out: they mostly describe cosplay (playing as the boss).
_VERBS = (r"vs\.?|versus|against|beat(?:ing)?|kill(?:ing)?|defeat(?:ing)?|fight(?:ing)?|"
          r"chees(?:e|ing)|melt(?:ing)?|destroy(?:ing)?|slay(?:ing)?|counter|anti")  # fmt: skip
_BEFORE = rf"(?:{_VERBS})[ -]+(?:the )?"
_AFTER = r"[ -]+(?:killer|slayer|cheese|destroyer|melter|buster)\b"
_TARGETS = {
    boss: re.compile(rf"\b{_BEFORE}(?:{names})\b(?!'s)|\b(?:{names})\b(?!'s){_AFTER}")
    for boss, names in BOSS_NAMES.items()
}


def target_bosses(text: str | None) -> list[str]:
    """The bosses a build says it is made to beat, from its title and description."""
    lowered = (text or "").lower()
    return [boss for boss, pattern in _TARGETS.items() if pattern.search(lowered)]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    texts = fetch_wikitext(list(BOSS_PAGES.values()))
    table = build_table(texts)
    write_table(table)
    for boss in table:
        weak = [k for k, v in boss["defense_labels"].items() if v == "weak"]
        print(f"{boss['name']:36s} deals {', '.join(boss['deals']):28s} weak to {', '.join(weak)}")
