"""Look of the demo: design tokens, CSS and small HTML components.

The palette and type are chosen to feel like the game's menus (bone text on soot, thin
rules, gold corner marks). Item pictures are the game's own icons, linked from the Dark
Souls Wiki on Fandom (see `data/images.py`): the viewer's browser loads them from the
wiki, none is stored here. Components are pure functions that return HTML strings, so
they are easy to test; every text from the data is escaped.
"""

from __future__ import annotations

from html import escape

# ------------------------------------------------------------------ tokens ---

DAMAGE_COLORS = {
    "physical": "#b9b09f",
    "strike": "#b9b09f",
    "slash": "#b9b09f",
    "thrust": "#b9b09f",
    "magic": "#86a3db",
    "fire": "#d9823f",
    "lightning": "#e3cd6e",
    "dark": "#9a7fb3",
    "bleed": "#b54a40",
    "poison": "#93a352",
    "frost": "#a3cbd9",
    "curse": "#7c7a74",
}
# The damage an infusion adds, for the color of its chip.
INFUSION_KIND = {
    "fire": "fire", "chaos": "fire", "crystal": "magic", "simple": "magic",
    "lightning": "lightning", "deep": "dark", "dark": "dark", "blood": "bleed",
    "poison": "poison",
}  # fmt: skip

# The page background: Dark Souls III key art (the knight in embers, FromSoftware),
# linked from the Dark Souls Wiki on Fandom like the item pictures; it is not stored here.
BACKGROUND = {
    "url": "https://static.wikia.nocookie.net/darksouls/images/2/24/"
           "Dark_Souls_3_-_E3_artworks_3.jpg/revision/latest/scale-to-width-down/1920"
           "?cb=20150616181955",
    "page": "https://darksouls.fandom.com/wiki/File:Dark_Souls_3_-_E3_artworks_3.jpg",
}  # fmt: skip

CSS = """
<style>
:root {
  --bg: #0b0a08; --panel: #13110e; --panel-2: #181510; --line: #2f2a22;
  --line-strong: #4a4236; --text: #ddd5c3; --muted: #968c7a; --faint: #5d564a;
  --gold: #c4a66c; --ember: #d9823f; --blood: #b54a40;
  --serif: "EB Garamond", Garamond, Georgia, serif;
  --caps: "Cinzel", "Trajan Pro", Georgia, serif;
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);  /* fast start, long soft landing */
}
/* Motion. The game's menus fade in out of the dark and never bounce, so every animation
   here is a fade, sometimes with a short rise, on one strong ease-out curve. Only opacity
   and transform move (cheap for the browser: no layout). */
@keyframes dsa-rise { from { opacity: 0; transform: translateY(8px); } }
@keyframes dsa-settle { from { opacity: 0; transform: translateY(4px); } }
@keyframes dsa-fade { from { opacity: 0; } }
@keyframes dsa-refresh { from { opacity: 0.5; } }
@keyframes dsa-draw { from { transform: scaleX(0); } }
@keyframes dsa-kindle { from { background-color: transparent; border-color: var(--line-strong); } }
/* The title appears once, when the page opens (Streamlit never rebuilds it): overline,
   title and subtitle rise one after another, then the rule extends out of its diamond. */
.dsa-hero > * { animation: dsa-rise 700ms var(--ease-out) backwards; }
.dsa-hero .dsa-overline { animation-duration: 600ms; }
.dsa-hero .dsa-title { animation-delay: 80ms; }
.dsa-hero .dsa-sub { animation-delay: 160ms; }
.dsa-hero .dsa-divider { animation: none; }
.dsa-hero .dsa-divider::before { animation: dsa-draw 900ms var(--ease-out) 240ms backwards; }
.dsa-hero .dsa-divider span { animation: dsa-fade 600ms var(--ease-out) 320ms backwards; }
/* A tab's content settles in when the tab opens, quickly: tabs are switched often. */
[data-testid="stTabPanel"]:not([data-st-inactive]) {
  animation: dsa-settle 220ms var(--ease-out); }
/* Results are rebuilt after every change in the sidebar. Instead of swapping at once,
   they come back from half opacity: a short pulse that says "updated". */
.dsa-table, .dsa-equipment, .dsa-spells, .dsa-stats, .dsa-list {
  animation: dsa-refresh 220ms var(--ease-out); }
.dsa-panel[data-boss] { animation: dsa-rise 260ms var(--ease-out); }
/* Streamlit chrome */
.stApp { background:
  radial-gradient(1200px 500px at 50% -200px, rgba(217,130,63,0.07), transparent 70%),
  var(--bg); }
[data-testid="stHeader"] { background: transparent; }
/* The art fills the top of the page and scrolls away with it (the main area is the
   scroll container): darkened on the left for the title, faded into the page below. */
[data-testid="stMain"] {
  background-image:
    linear-gradient(180deg, rgba(11,10,8,0) 0%, rgba(11,10,8,0.2) 38%,
                    rgba(11,10,8,0.85) 76%, #0b0a08 100%),
    linear-gradient(90deg, rgba(11,10,8,0.88) 0%, rgba(11,10,8,0.5) 30%,
                    rgba(11,10,8,0) 62%),
    url("__BACKGROUND__");
  background-repeat: no-repeat;
  background-position: top left, top left, top right;
  background-size: 100% 600px, 100% 600px, auto 600px;
  background-attachment: local;
}
.dsa-hero { min-height: 250px; display: flex; flex-direction: column;
  justify-content: flex-end; }
.dsa-hero .dsa-title, .dsa-hero .dsa-sub { text-shadow: 0 1px 12px rgba(0,0,0,0.85); }
.block-container { padding: 2.2rem 2.4rem 3rem; max-width: 1180px; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.stTabs [role="tablist"] { gap: 24px; border-bottom: 1px solid var(--line); }
.stTabs [data-testid="stTab"] p { font-family: var(--caps); letter-spacing: .1em;
  font-size: 13px; text-transform: uppercase; color: var(--muted); white-space: nowrap; }
.stTabs [data-testid="stTab"] p { transition: color 150ms ease; }
.stTabs [data-testid="stTab"][aria-selected="true"] p { color: var(--text); }
[data-testid="stWidgetLabel"] p { font-family: var(--caps); font-size: 12px;
  letter-spacing: .1em; color: var(--muted); text-transform: uppercase; }
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 2px; }
[data-testid="stExpander"] summary p { font-family: var(--caps); letter-spacing: .08em; }

/* Text */
.dsa-overline, .dsa-label { font-family: var(--caps); text-transform: uppercase;
  letter-spacing: .16em; font-size: 12px; color: var(--gold); }
.dsa-title { font-family: var(--caps); font-weight: 500; font-size: 42px;
  letter-spacing: .06em; color: var(--text); margin: 2px 0 6px; line-height: 1.1; }
.dsa-sub { font-family: var(--serif); font-style: italic; color: var(--muted);
  font-size: 18px; margin: 0; }
.dsa-sub a { color: var(--gold); }
.dsa-note { font-family: var(--serif); color: var(--muted); font-size: 16px;
  margin: 4px 0 14px; line-height: 1.45; }
.dsa-section { display: flex; align-items: center; gap: 14px; margin: 26px 0 12px; }
.dsa-section::after { content: ""; flex: 1; height: 1px;
  background: linear-gradient(90deg, var(--line-strong), transparent); }
.dsa-divider { position: relative; height: 14px; margin: 16px 0 10px; }
.dsa-divider::before { content: ""; position: absolute; left: 0; right: 0; top: 50%;
  height: 1px; background: linear-gradient(90deg, transparent, var(--line-strong) 12%,
  var(--line-strong) 47%, transparent 47.5%, transparent 52.5%, var(--line-strong) 53%,
  var(--line-strong) 88%, transparent); }
.dsa-divider span { position: absolute; left: 50%; top: 50%; width: 8px; height: 8px;
  border: 1px solid var(--gold); transform: translate(-50%, -50%) rotate(45deg); }

.dsa-num { font-variant-numeric: tabular-nums lining-nums; }

/* Panels with gold corner marks */
.dsa-panel { position: relative; background: linear-gradient(180deg, var(--panel-2),
  var(--panel)); border: 1px solid var(--line); padding: 16px 18px; }
.dsa-panel::before, .dsa-panel::after { content: ""; position: absolute; width: 10px;
  height: 10px; border-color: var(--gold); border-style: solid; opacity: .7; }
.dsa-panel::before { top: -1px; left: -1px; border-width: 1px 0 0 1px; }
.dsa-panel::after { bottom: -1px; right: -1px; border-width: 0 1px 1px 0; }

/* Bars */
.dsa-bar { position: relative; height: 4px; background: var(--line); flex: 1; }
.dsa-bar > span { position: absolute; inset: 0 auto 0 0; background: var(--ember); }
.dsa-bar.gold > span { background: var(--gold); }

/* Chips */
.dsa-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.dsa-chip { display: inline-flex; align-items: center; gap: 6px; border: 1px solid
  var(--line); padding: 0 7px 1px; font-family: var(--serif); font-size: 14.5px;
  color: var(--text); white-space: nowrap; }
.dsa-chip i { width: 7px; height: 7px; transform: rotate(45deg); display: inline-block; }
.dsa-chip em { color: var(--muted); font-style: normal; }

/* Ranked weapons */
.dsa-table { width: 100%; border-collapse: collapse; font-family: var(--serif); }
.dsa-table th { font-family: var(--caps); font-weight: 400; font-size: 11px;
  letter-spacing: .14em; color: var(--muted); text-transform: uppercase; text-align: left;
  padding: 0 10px 8px; border-bottom: 1px solid var(--line-strong); }
.dsa-table td { padding: 11px 10px; border-bottom: 1px solid var(--line);
  vertical-align: middle; transition: background-color 150ms ease; }
.dsa-rank { font-family: var(--caps); color: var(--faint); font-size: 15px; width: 30px; }
.dsa-thumb { width: 52px; padding-right: 0 !important; }
.dsa-weapon { display: flex; align-items: center; gap: 12px; }
.dsa-name { font-size: 19px; color: var(--text); line-height: 1.2; }
.dsa-type { font-size: 14px; color: var(--muted); }
.dsa-match { display: flex; align-items: center; gap: 10px; min-width: 150px; }
.dsa-match b { font-weight: 400; color: var(--text); width: 46px; text-align: right; }
.dsa-ok { color: var(--muted); }
.dsa-needs { color: var(--blood); }

/* Equipment screen */
.dsa-equipment { display: grid; gap: 22px;
  grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); }
.dsa-column { display: flex; flex-direction: column; gap: 8px; }
.dsa-slot { display: grid; grid-template-columns: 48px 1fr; gap: 12px; align-items: start;
  padding: 10px 12px; border: 1px solid var(--line); background: var(--panel); }
.dsa-slot.locked { border-color: rgba(196,166,108,0.55); }
.dsa-icon { width: 48px; height: 48px; border: 1px solid var(--line-strong);
  display: grid; place-items: center; overflow: hidden;
  background: radial-gradient(circle at 50% 42%, #221d15, #0d0b09 75%); }
.dsa-icon img { width: 44px; height: 44px; object-fit: contain; }
.dsa-icon.sm { width: 40px; height: 40px; }
.dsa-icon.sm img { width: 36px; height: 36px; }
.dsa-slot.empty .dsa-icon { border-color: var(--line); background: #0e0c0a; }
.dsa-slot .dsa-label { font-size: 10.5px; color: var(--muted); display: flex; gap: 6px;
  align-items: center; }
.dsa-slot .dsa-label .kept { color: var(--gold); }
.dsa-slot .dsa-name { font-size: 18px; margin: 1px 0 2px; }
.dsa-slot.empty .dsa-name { color: var(--faint); font-style: italic; }
.dsa-meta { font-size: 14px; color: var(--muted); }
.dsa-conf { display: flex; align-items: center; gap: 8px; margin-top: 6px; }
.dsa-conf b { font-weight: 400; font-size: 13px; color: var(--muted); width: 34px; }
.dsa-alts { font-size: 13.5px; color: var(--faint); margin-top: 4px; }
.dsa-spells { display: grid; gap: 8px;
  grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); }

/* Summary strip */
.dsa-stats { display: grid; gap: 14px;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); margin: 6px 0 4px; }
.dsa-stat .dsa-label { color: var(--muted); }
.dsa-stat .value { font-family: var(--serif); font-size: 26px; color: var(--text);
  margin: 2px 0 8px; }
.dsa-stat .value small { font-size: 16px; color: var(--muted); margin-left: 6px; }
.dsa-load { position: relative; height: 6px; background: var(--line); margin-top: 4px; }
.dsa-load > span { position: absolute; inset: 0 auto 0 0; background: var(--ember); }
.dsa-load > u { position: absolute; top: -3px; bottom: -3px; width: 1px;
  background: var(--faint); }
.dsa-ticks { display: flex; justify-content: space-between; font-family: var(--serif);
  font-size: 12.5px; color: var(--faint); margin-top: 5px; }
.dsa-pips { display: flex; gap: 5px; flex-wrap: wrap; margin-top: 6px; }
.dsa-pips i { width: 12px; height: 12px; border: 1px solid var(--line-strong);
  transform: rotate(45deg); }
.dsa-pips i.on { background: var(--gold); border-color: var(--gold); }

/* Boss */
.dsa-boss h3 { font-family: var(--caps); font-weight: 500; letter-spacing: .06em;
  font-size: 22px; margin: 2px 0 12px; color: var(--text); }
.dsa-boss .rows { display: grid; grid-template-columns: 110px 1fr; gap: 8px 14px;
  align-items: center; }
.dsa-boss .rows > span { font-family: var(--caps); font-size: 11px; letter-spacing: .14em;
  color: var(--muted); text-transform: uppercase; }
.dsa-boss .src { font-size: 13.5px; color: var(--faint); margin-top: 12px; }
.dsa-boss .src a { color: var(--muted); }

/* Lists of neighbours */
.dsa-list { list-style: none; padding: 0; margin: 0; font-family: var(--serif); }
.dsa-list li { display: grid; grid-template-columns: 40px 1fr 110px; gap: 12px;
  align-items: center; padding: 8px 0; border-bottom: 1px solid var(--line); }
.dsa-list .dsa-name { font-size: 17px; }
.dsa-list .dsa-type { font-size: 13.5px; }

/* Hover only where there is a mouse: on a phone a tap would leave the highlight stuck. */
@media (hover: hover) and (pointer: fine) {
  .stTabs [data-testid="stTab"]:hover p { color: var(--gold); }
  .dsa-table tr:hover td { background-color: rgba(196,166,108,0.05); }
  .dsa-sub a:hover, .dsa-boss .src a:hover { color: var(--text); }
}
.dsa-sub a, .dsa-boss .src a { transition: color 150ms ease; }

/* With "reduce motion" turned on in the system, nothing moves or grows: the same
   animations become plain fades (keyframes defined here replace the ones above). */
@media (prefers-reduced-motion: reduce) {
  @keyframes dsa-rise { from { opacity: 0; } }
  @keyframes dsa-settle { from { opacity: 0; } }
  @keyframes dsa-draw { from { opacity: 0; } }
}

@media (max-width: 640px) {
  [data-testid="stMain"] { background-size: 100% 440px, 100% 440px, auto 440px; }
  .dsa-hero { min-height: 190px; }
  .dsa-title { font-size: 32px; }
  .dsa-table .hide-sm { display: none; }
  .dsa-table td { padding: 10px 6px; }
  .dsa-match { min-width: 96px; gap: 8px; }
  .dsa-name { font-size: 17px; }
  .dsa-boss .rows { grid-template-columns: 1fr; gap: 4px; }
}
</style>
""".replace("__BACKGROUND__", BACKGROUND["url"])


def stagger(selector: str, count: int, start: int, step: int) -> str:
    """Delays so that the matches of ``selector`` (written with ``{n}``, the item's
    position) appear one after another: start + (n - 1) * step milliseconds. Items after
    ``count`` share the last delay, so a long list does not keep the reader waiting."""
    last = start + (count - 1) * step
    rules = [f"{selector.replace(':nth-child({n})', '')} {{ animation-delay: {last}ms; }}"]
    rules += [f"{selector.format(n=n)} {{ animation-delay: {start + (n - 1) * step}ms; }}"
              for n in range(1, count)]  # fmt: skip
    return "\n".join(rules)


def _intro_css() -> str:
    rows = ".dsa-table tbody tr:nth-child({n})"
    items = ".dsa-list li:nth-child({n})"
    spells = ".dsa-spells .dsa-slot:nth-child({n})"
    rules = [
        # The tabs follow the title, then each row, tile and bar comes in turn.
        '[data-testid="stTabs"] { animation: dsa-fade 500ms var(--ease-out) 200ms backwards; }',
        ".dsa-table tbody tr, .dsa-slot, .dsa-stat, .dsa-list li {"
        " animation: dsa-rise 420ms var(--ease-out) backwards; }",
        ".dsa-bar > span, .dsa-load > span { transform-origin: left;"
        " animation: dsa-draw 700ms var(--ease-out) backwards; }",
        ".dsa-pips i.on { animation: dsa-kindle 400ms ease backwards; }",
        stagger(rows, 10, 150, 40),
        stagger(rows + " .dsa-bar > span", 10, 270, 40),
        stagger(items, 8, 60, 40),
        stagger(items + " .dsa-bar > span", 8, 180, 40),
        stagger(spells, 10, 60, 40),
        stagger(spells + " .dsa-bar > span", 10, 180, 40),
        stagger(".dsa-stat:nth-child({n})", 2, 0, 60),
        ".dsa-load > span { animation-duration: 900ms; animation-delay: 120ms; }",
        stagger(".dsa-pips i.on:nth-child({n})", 10, 200, 60),
    ]
    # The equipment screen fills column by column, top to bottom (the first child of a
    # column is its label, so slots start at the second).
    for column in range(1, 4):
        for row in range(2, 6):
            delay = 60 + (column - 1) * 60 + (row - 2) * 50
            slot = f".dsa-column:nth-child({column}) .dsa-slot:nth-child({row})"
            rules.append(f"{slot} {{ animation-delay: {delay}ms; }}")
            rules.append(f"{slot} .dsa-bar > span {{ animation-delay: {delay + 120}ms; }}")
    return "<style>\n" + "\n".join(rules) + "\n</style>"


# The entrance played on the first view only (the app adds it to the first run of a
# session): results are rebuilt after every change in the sidebar, and a list that rises
# again each time a stat changes would get in the way.
INTRO_CSS = _intro_css()


def picture(url: str | None, size: int = 40) -> str:
    """An item's picture (a link to the wiki's image server), or nothing."""
    if not url:
        return ""
    return (f'<img src="{escape(url)}" alt="" loading="lazy" referrerpolicy="no-referrer" '
            f'width="{size}" height="{size}">')  # fmt: skip


def divider() -> str:
    """A thin rule with a small diamond in the middle (original ornament)."""
    return '<div class="dsa-divider" aria-hidden="true"><span></span></div>'


# ------------------------------------------------------------------ pieces ---


def header(title: str, subtitle_html: str) -> str:
    return (f'<div class="dsa-hero"><div class="dsa-overline">Dark Souls III</div>'
            f'<h1 class="dsa-title">{escape(title)}</h1><p class="dsa-sub">{subtitle_html}</p>'
            f"{divider()}</div>")  # fmt: skip


def section(title: str) -> str:
    return f'<div class="dsa-section"><span class="dsa-label">{escape(title)}</span></div>'


def note(text: str) -> str:
    return f'<p class="dsa-note">{escape(text)}</p>'


def chip(label: str, kind: str | None = None, extra: str | None = None) -> str:
    color = DAMAGE_COLORS.get(kind or "", "transparent")
    dot = f'<i style="background:{color}"></i>' if kind else ""
    tail = f" <em>{escape(extra)}</em>" if extra else ""
    return f'<span class="dsa-chip">{dot}{escape(label)}{tail}</span>'


def damage_chips(kinds: list[str]) -> str:
    return '<span class="dsa-chips">' + "".join(chip(k, k) for k in kinds) + "</span>"


def bar(share: float, gold: bool = False) -> str:
    width = max(0.0, min(1.0, share)) * 100
    kind = "dsa-bar gold" if gold else "dsa-bar"
    return f'<span class="{kind}"><span style="width:{width:.1f}%"></span></span>'


def weapon_table(rows: list[dict]) -> str:
    """Ranked weapons. Each row: name, type, score (0-1), top (score of the first row),
    missing ({stat: points}), infusions ([(name, probability)])."""
    body = []
    for rank, row in enumerate(rows, start=1):
        if row["missing"]:
            needs = ", ".join(f"{s[:3].title()} +{v}" for s, v in row["missing"].items())
            requirement = f'<span class="dsa-needs">needs {escape(needs)}</span>'
        else:
            requirement = '<span class="dsa-ok">wieldable</span>'
        infusions = (
            "".join(
                chip(name.title(), INFUSION_KIND.get(name, "physical"), f"{p:.0%}")
                for name, p in row["infusions"]
            )
            or '<span class="dsa-ok">not infusable</span>'
        )
        share = row["score"] / row["top"] if row["top"] else 0
        body.append(
            f'<tr data-weapon="{escape(row["name"])}">'
            f'<td class="dsa-rank">{rank}</td>'
            f'<td class="dsa-thumb"><span class="dsa-icon sm">{picture(row.get("image"), 36)}'
            "</span></td>"
            f'<td><div class="dsa-name">{escape(row["name"])}</div>'
            f'<div class="dsa-type">{escape(row["type"])} · {requirement}</div></td>'
            f'<td><div class="dsa-match">{bar(share)}<b class="dsa-num">{row["score"]:.1%}</b>'
            f"</div></td>"
            f'<td class="hide-sm"><span class="dsa-chips">{infusions}</span></td></tr>'
        )  # fmt: skip
    head = ('<tr><th></th><th></th><th>Weapon</th><th>Match</th>'
            '<th class="hide-sm">Infusions players pick</th></tr>')  # fmt: skip
    return f'<table class="dsa-table"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


def slot_tile(slot: str, label: str, name: str | None, detail: str, probability: float,
              locked: bool, alternatives: list[str], image: str | None = None) -> str:  # fmt: skip
    classes = "dsa-slot" + (" empty" if not name else "") + (" locked" if locked else "")
    kept = '<span class="kept">· kept</span>' if locked else ""
    shown = escape(name) if name else "Empty"
    meta = f'<div class="dsa-meta">{escape(detail)}</div>' if detail else ""
    if locked:
        confidence = ""
    elif not name:
        confidence = f'<div class="dsa-meta">left empty by the model ({probability:.0%})</div>'
    else:
        confidence = (f'<div class="dsa-conf">{bar(probability, gold=True)}'
                      f'<b class="dsa-num">{probability:.0%}</b></div>')  # fmt: skip
    alts = (f'<div class="dsa-alts">or {escape(", ".join(alternatives))}</div>'
            if alternatives else "")  # fmt: skip
    return (
        f'<div class="{classes}" data-slot="{slot}" data-item="{escape(name or "")}" '
        f'data-locked="{str(locked).lower()}">'
        f'<div class="dsa-icon">{picture(image, 44)}</div>'
        f'<div><div class="dsa-label">{escape(label)} {kept}</div>'
        f'<div class="dsa-name">{shown}</div>{meta}{confidence}{alts}</div></div>'
    )


def burden_stat(burden: float, weight: float, load: float) -> str:
    """Equip load with the game's roll thresholds (30%, 70%, 100%)."""
    if burden < 0.3:
        roll = "light roll"
    elif burden < 0.7:
        roll = "medium roll"
    elif burden <= 1.0:
        roll = "heavy roll"
    else:
        roll = "overloaded"
    fill = min(burden, 1.0) * 100
    ticks = "".join(f'<u style="left:{t}%"></u>' for t in (30, 70))
    return (
        '<div class="dsa-stat dsa-panel"><div class="dsa-label">Equip load</div>'
        f'<div class="value dsa-num">{burden:.0%}'
        f"<small>{weight:.1f} / {load:.1f} · {roll}</small></div>"
        f'<div class="dsa-load"><span style="width:{fill:.1f}%"></span>{ticks}</div>'
        '<div class="dsa-ticks"><span>0</span><span>30%</span><span>70%</span><span>100%</span>'
        "</div></div>"
    )  # fmt: skip


def attunement_stat(used: int, total: int) -> str:
    pips = "".join(f'<i class="{"on" if i < used else ""}"></i>' for i in range(max(total, 0)))
    if not total:
        pips = '<span class="dsa-ok">No attunement slot at this attunement</span>'
    return ('<div class="dsa-stat dsa-panel"><div class="dsa-label">Attunement slots</div>'
            f'<div class="value dsa-num">{used} <small>of {total} used</small></div>'
            f'<div class="dsa-pips">{pips}</div></div>')  # fmt: skip


def boss_panel(boss) -> str:
    """The boss summary (serving.BossSummary)."""
    rows = [("Deals", damage_chips(boss.deals))]
    for label, kinds in (("Weak to", boss.weak_to), ("Resists", boss.resistant_to),
                         ("Immune to", boss.immune_to)):  # fmt: skip
        if kinds:
            rows.append((label, damage_chips(kinds)))
    grid = "".join(f"<span>{label}</span><div>{chips}</div>" for label, chips in rows)
    return (
        f'<div class="dsa-panel dsa-boss" data-boss="{escape(boss.name)}">'
        f'<div class="dsa-label">Preparing for</div><h3>{escape(boss.name)}</h3>'
        f'<div class="rows">{grid}</div>'
        f'<div class="src">Boss data: <a href="{escape(boss.page)}" target="_blank">'
        "Dark Souls Wiki</a>, CC BY-SA 3.0</div></div>"
    )


def neighbour_list(items: list[dict]) -> str:
    rows = "".join(
        f'<li data-weapon="{escape(i["name"])}">'
        f'<span class="dsa-icon sm">{picture(i.get("image"), 36)}</span>'
        f'<div><div class="dsa-name">{escape(i["name"])}'
        f'</div><div class="dsa-type">{escape(i["weapon_type"])}</div></div>'
        f'<div class="dsa-match">{bar(i["similarity"], gold=True)}'
        f'<b class="dsa-num">{i["similarity"]:.2f}</b></div></li>'
        for i in items
    )  # fmt: skip
    return f'<ul class="dsa-list">{rows}</ul>'
